"""
Train SoilMoistureModel: temporal trunk, fine CNN encoder, U-Net decoder, soil-moisture
heads and an optional Landsat surface-temperature (LST) auxiliary head.

Usage:
    python train.py [--lr LR] [--batch-size N] [--n-layers N] [--run-name NAME]
                    [--max-stations N] [--warmup-steps N] [--huber-delta D]
                    [--log-every N] [--lambda-lst auto|FLOAT] [--fine-skips cnn|pool]
                    [--modality-dropout P]

Loss: L = L_sm + lambda * L_lst. With "auto", lambda tracks the ratio of the two gradient
norms at the shared 64-channel map. --lambda-lst 0 removes the thermal loss (the head is
still built and run, but gets no gradient).

Needs csvs/era5_stats18.json, driver_stats.json, fine_stats.json and lst_stats.json (plus
lst_dT_stats.json for --lst-target dT_pixel). Their hashes are stored in the checkpoint.

If {checkpoint_dir}/{run_name}/last.pt exists the run resumes from it, including RNG
streams, step counter and sampler order. Delete last.pt to start fresh.

Model selection, early stopping and the LR scheduler use the soil-moisture metric only,
so runs with different lambda stay comparable. W&B logging is optional.
"""

import argparse
import gc
import json
import math
import hashlib
import multiprocessing as mp
import os
import random
import shutil
import signal
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import psutil
except ImportError:
    psutil = None
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from splits_config import SM_CATEGORIES, TRAIN_YEARS
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

import torch.multiprocessing

from dataset import SoilMoistureDataset, SM_DEPTHS, parse_withhold
from model import (SoilMoistureModel, masked_huber_loss, lst_pattern_loss, lst_pattern_stats,
                   lst_level_loss, lst_level_stats, lst_level_summary,
                   lst_dT_pixel_loss, lst_dT_pixel_stats)

# ── Preemption handling ───────────────────────────────────────────────────────
# Set by the SIGTERM handler. Ranks receive SIGTERM at different times, so the flag is
# all-reduced (MAX) every CONFIG["preempt_check_every"] batches and all ranks stop together.
_preempted = False

def _handle_sigterm(signum, frame):
    global _preempted
    _preempted = True

class _Preempted(Exception):
    pass


# ── RNG state (resume reproducibility) ────────────────────────────────────────

def _capture_rng_state() -> dict:
    """Snapshot every RNG stream, so a resumed run replays the same augmentation."""
    return {
        "python": random.getstate(),
        "numpy" : np.random.get_state(),
        "torch" : torch.get_rng_state(),
        "cuda"  : torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _gather_rng_states(is_ddp: bool, world_size: int) -> list:
    """Return the RNG state of every rank as a list. Collective: call on all ranks.

    Ranks are seeded differently, so each rank's state is saved separately.
    """
    local = _capture_rng_state()
    if not is_ddp:
        return [local]
    out = [None] * world_size
    dist.all_gather_object(out, local)
    return out


def _restore_rng_state(states, rank: int, is_main: bool) -> None:
    """Restore this rank's saved RNG state. Failures only print a warning.

    Call before the first DataLoader iteration: persistent workers take their seeds from
    the parent's torch state at that point.
    """
    if not states:
        if is_main:
            print("  [resume] WARNING: checkpoint carries no RNG state "
                  "— the augmentation stream will differ from an "
                  "uninterrupted run.")
        return
    s = states[rank] if rank < len(states) else states[0]
    try:
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        if s.get("cuda") is not None and torch.cuda.is_available():
            # The device count can change between runs, and set_rng_state_all would raise.
            if len(s["cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(s["cuda"])
            elif is_main:
                print(f"  [resume] WARNING: saved CUDA RNG has {len(s['cuda'])} device "
                      f"states but this node exposes {torch.cuda.device_count()} — "
                      f"skipping CUDA RNG restore.")
    except Exception as e:                       # RNG restore is best effort
        if is_main:
            print(f"  [resume] WARNING: RNG restore failed ({e}) — continuing with the "
                  f"freshly seeded stream.")

# ── Sample-index wrapper (val de-duplication) ────────────────────────────────

class IndexedDataset(Dataset):
    """Passthrough wrapper that adds each item's dataset index as "sample_idx".

    The distributed val sampler pads shards with repeated samples. The index lets
    evaluation drop those duplicates after the gather.
    """
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        item["sample_idx"] = int(i)      # default_collate -> (B,) int64 tensor
        return item

    def __getitems__(self, indices):
        # Defined here so the DataLoader's batch fetch still adds sample_idx. Uses the inner
        # dataset's batch fetch (and its I/O thread pool) when available.
        items = (self.ds.__getitems__(list(indices)) if hasattr(self.ds, "__getitems__")
                 else [self.ds[i] for i in indices])
        for it, i in zip(items, indices):
            it["sample_idx"] = int(i)
        return items

    def __getattr__(self, name):
        # Forward other attributes to the wrapped dataset. The "ds" guard avoids infinite
        # recursion during unpickling, before __init__ has run.
        if name == "ds":
            raise AttributeError(name)
        return getattr(self.ds, name)


# ── Station-balanced samplers ────────────────────────────────────
# An epoch is at most K days per station, redrawn each epoch, so long records do not
# dominate and early stopping checks more often. The val subset is drawn once (fixed seed)
# so the selection metric is comparable across epochs.

def _by_station(samples) -> dict:
    groups: dict = {}
    for i, s in enumerate(samples):
        groups.setdefault(s["station_key"], []).append(i)
    return groups


class StationBalancedSampler(torch.utils.data.Sampler):
    """Each epoch: min(n, K) days per station without replacement, shuffled, then sharded.

    Deterministic in (seed, epoch), so a resumed run can reproduce the order. Truncated to
    a multiple of num_replicas so every rank has the same length.
    """

    def __init__(self, dataset, per_station: int, num_replicas: int = 1, rank: int = 0,
                 seed: int = 0):
        self.groups = list(_by_station(dataset.samples).values())
        self.k, self.W, self.rank, self.seed, self.epoch = int(per_station), num_replicas, rank, seed, 0
        n = sum(min(len(g), self.k) for g in self.groups)
        self.num_samples = n // self.W

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        idx = np.concatenate([np.asarray(g)[rng.permutation(len(g))[: self.k]] for g in self.groups])
        idx = idx[rng.permutation(len(idx))][: self.num_samples * self.W]
        return iter(idx[self.rank :: self.W].tolist())

    def __len__(self):
        return self.num_samples


class FixedSubsetDistributedSampler(torch.utils.data.Sampler):
    """Fixed per-station val subset (min(n, K) days, seed 0), sharded across ranks.

    Padded with repeated samples so every rank has the same length. evaluate() drops the
    padding using sample_idx.
    """

    def __init__(self, dataset, per_station: int, num_replicas: int = 1, rank: int = 0):
        rng = np.random.default_rng(0)
        idx = sorted(i for g in _by_station(dataset.samples).values()
                     for i in np.asarray(g)[rng.permutation(len(g))[: int(per_station)]].tolist())
        W = num_replicas
        n_pad = (-len(idx)) % W
        idx = idx + idx[:n_pad]
        self.idx = idx[rank::W]

    def set_epoch(self, epoch: int):
        pass

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


# ── CUDA prefetcher ───────────────────────────────────────────────────────────

class CudaPrefetcher:
    """Copy batch N+1 to the GPU while batch N is computed.

    Tensors arrive on `device`. Non-tensor fields pass through unchanged.
    """
    def __init__(self, loader, device):
        self._loader = loader
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._iter   = iter(loader)
        self._next   = None
        self._preload()

    def _preload(self):
        try:
            raw = next(self._iter)
        except StopIteration:
            self._next = None
            return
        with torch.cuda.stream(self._stream):
            self._next = {
                k: v.to(self._device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in raw.items()
            }

    def __iter__(self):
        return self

    def __next__(self):
        torch.cuda.current_stream(self._device).wait_stream(self._stream)
        batch = self._next
        if batch is None:
            raise StopIteration
        for v in batch.values():
            if isinstance(v, torch.Tensor):
                v.record_stream(torch.cuda.current_stream(self._device))
        self._preload()
        return batch

    def __len__(self):
        return len(self._loader)


# ── Config ────────────────────────────────────────────────────────────────────

PKG_DIR = Path(__file__).resolve().parent

CONFIG = {
    # Paths
    "splits_csv"    : os.environ.get("SOIL_STATION_CSV", str(PKG_DIR / "csvs" / "station_splits.csv")),
    # Normalisation constants for the 18 ERA5 driver columns read by dataset.py.
    "era5_stats"    : str(PKG_DIR / "csvs" / "era5_stats18.json"),
    # SIF/TWSA/soil normalisation and per-depth label means (head bias init). Required.
    "driver_stats"  : str(PKG_DIR / "csvs" / "driver_stats.json"),
    # TerraMind constants for the fine path, and sigma_ST for the thermal loss.
    # Hashed into the checkpoint with the two files above.
    "fine_stats"    : str(PKG_DIR / "csvs" / "fine_stats.json"),
    "lst_stats"     : str(PKG_DIR / "csvs" / "lst_stats.json"),
    # dT_pixel Huber knee and head bias, computed on the train set
    "lst_dT_stats"  : str(PKG_DIR / "csvs" / "lst_dT_stats.json"),
    # Each run saves checkpoints under {checkpoint_dir}/{run_name}/
    "checkpoint_dir": os.environ.get("TERRAMOISTURE_CHECKPOINTS", "checkpoints"),

    # Data
    # Both come from splits_config, which defines the out-of-time cut.
    "category_filter": list(SM_CATEGORIES),
    "years"          : list(TRAIN_YEARS),
    "seed"           : 42,

    # Training
    "batch_size"      : 128,
    "num_workers"     : 12,
    "val_num_workers" : 4,    # (12 train + 4 val workers) x 4 ranks = 64 CPUs
    "prefetch_factor" : 4,
    "max_epochs"      : 150,    # an epoch is <=K days per station (~200 steps)
    "lr"              : 2e-4,
    "weight_decay"    : 0.05,
    "lr_patience"     : 3,
    "lr_factor"       : 0.5,
    "grad_clip"       : 1.0,
    "early_stop_patience": 8,
    # Days per station per epoch (train, redrawn each epoch) and the fixed val
    # subset used for model selection. 0 = full pass / full val.
    "train_days_per_station": 180,
    "val_days_per_station"  : 120,
    # Linear LR warmup, in optimizer steps (not epochs). Damps the large early updates
    # before AdamW's second-moment estimate has settled.
    "warmup_steps"    : 1000,
    # Cadence, in batches, of the collective preempt check and the batch log line.
    "preempt_check_every": 25,
    "log_every"       : 50,
    # Metric for best.pt, early stopping and the LR scheduler. "ubrmse" = depth mean of the
    # station-mean ubRMSE. "huber_pooled" = pooled Huber training loss.
    "select_metric"   : "ubrmse",
    # Per val epoch, ratio of input gradients (fine imagery vs the rest) on one batch.
    # Near 0 means the decoder ignores the fine path.
    "input_grad_diag" : True,

    # Model
    "n_depths"      : 3,
    "d_model"       : 768,
    "n_heads"       : 12,
    "n_layers"      : 6,
    "drop_path_rate": 0.1,
    # Each of the three depth heads reads its own CLS row (fixed, not configurable).

    # Fine path. "cnn" = light CNN encoder. "pool" = masked pool + 1x1 conv (ablation).
    "fine_skips"      : "cnn",
    "fine_inputs"     : "bands",  # "indices" = NDVI, NDMI, VV, VH/VV (CR) instead of 10 S2 bands + VH
    "skip_zero_init"  : True,     # False = skip columns keep default init
    "modality_dropout": 0.2,    # per-sample P(zero S2 or S1 in the fine path), train only

    # Thermal auxiliary weight. "auto" = EMA(g_sm / g_lst) at the shared 64-channel map,
    # refreshed every lambda_every steps. A number fixes it. 0 removes the thermal loss.
    "lambda_lst"      : "auto",
    "lambda_every"    : 50,
    "lambda_clamp"    : 10.0,   # g_sm/g_lst ratio clamped to [seed/c, seed*c] around its first
                                # post-warmup value, then multiplied by lambda_frac
    "lambda_frac"     : 0.3,    # auto lambda = frac x (g_sm/g_lst): LST gradient at 30% of SM
    "lambda_ema"      : 0.9,
    "lst_delta"       : 1.0,    # Huber knee in units of sigma_ST (= 2.71 K)
    "lst_level_weight": 0.0,    # weight of the tile level term (LST - t2m_mean), 0 = pattern only
    "lst_units"       : "sigma", # "K" = head_lst predicts (LST - t2m) in Kelvin
    "lst_target"      : "pattern", # "dT_pixel" = per-pixel Huber on LST_obs - t2m_mean (K)
    "era5_dropout"    : 0.0,    # P(whole ERA5 window marked missing) per training sample
    "sif_twsa_dropout": 0.5,    # P(whole SIF / whole TWSA window dropped) per training sample
    "coarse_dropout"  : 0.0,    # P(all 160 m satellite tokens withheld) per training sample
    "static_dropout"  : 0.0,    # P(DEM, LULC, soil each withheld independently) per sample
    "coarse_dropout_mode": "all",  # "all" = S2+S1 together, "per_sensor" = independently
    "fine_group_dropout": 0.0,  # P(fine S2 and fine S1 zeroed together) per training sample
    "withhold"        : [],     # input groups withheld from every sample, train and eval
    "absence_probe"   : False,  # print natural whole-group absence q at startup (200 samples, rank 0)

    # Loss
    "loss_fn"   : "huber",
    "huber_delta": 0.05,        # m3/m3, above the sensor noise floor

    # Range penalty: lambda * mean over the (B, 3, 112, 112) SM map of
    # relu(lo - sm) + relu(sm - hi). Keeps the whole map in a physical range, since the
    # Huber loss sees only the station pixel. 0.0 = off. hi is one global ceiling
    # (peat soils can reach ~0.85).
    "lambda_range": 0.0,
    "sm_range_lo" : 0.0,
    "sm_range_hi" : 0.9,

    "per_depth_loss" : True,    # equal-weight Huber per depth, so 0-10 cm does not
                                # dominate the gradient

    # W&B
    "wandb_project": "terramoisture",
    "run_name"     : "terramoisture",
}

# ── Utilities ─────────────────────────────────────────────────────────────────

def setup_ddp():
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=7200))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int):
    """Seed each DataLoader worker independently so RNG state is not duplicated across workers."""
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def _fsync_save(obj, path):
    """Write a checkpoint atomically (temp file, fsync, rename, fsync the directory).

    A job killed mid-write leaves the previous file intact instead of a truncated one.
    """
    path = Path(path)
    tmp  = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)            # make the rename durable
    finally:
        os.close(dir_fd)


def _log_mem_snapshot(label: str, device, is_main: bool,
                      use_wandb: bool = False, epoch: int | None = None,
                      log_dict: dict | None = None):
    """Print a RAM/CPU/per-GPU VRAM snapshot, and add it to the W&B log_dict if given."""
    if not is_main:
        return
    lines = [f"\n=== Memory snapshot: {label} ==="]
    if psutil is not None:
        vm           = psutil.virtual_memory()
        ram_used_gb  = (vm.total - vm.available) / 1e9
        ram_total_gb = vm.total / 1e9
        cpu_pct      = psutil.cpu_percent(interval=0.1)
        lines.append(f"  RAM  used : {ram_used_gb:.1f} GB / {ram_total_gb:.1f} GB"
                     f"  ({100 * ram_used_gb / ram_total_gb:.0f}%)")
        lines.append(f"  CPU  util : {cpu_pct:.0f}%")
    else:
        lines.append(f"  RAM / CPU : psutil not installed")
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        resv  = torch.cuda.memory_reserved(i) / 1e9
        peak  = torch.cuda.max_memory_allocated(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        lines.append(f"  GPU {i} VRAM: {alloc:.1f} alloc / {resv:.1f} rsv /"
                     f" {peak:.1f} peak / {total:.0f} GB total")
    print("\n".join(lines))
    if use_wandb and epoch is not None and log_dict is not None:
        tag = label.replace(" ", "_")
        if psutil is not None:
            log_dict[f"mem/{tag}/ram_used_gb"] = ram_used_gb
            log_dict[f"mem/{tag}/cpu_pct"]     = cpu_pct
        log_dict[f"mem/{tag}/gpu0_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9


def _pearson_r(a, b) -> float:
    """Pearson r. Returns nan without a warning when either input has zero variance."""
    if len(a) < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den <= 0.0:
        return float("nan")
    return float((a * b).sum() / den)


def compute_metrics(preds, targets, station_keys, n_worst=5):
    """Pooled and per-station skill metrics per depth.

    preds, targets : (N, n_depths) arrays
    station_keys   : (N,) station identifiers
    Returns (global_metrics, per_station_metrics), the latter as
    {station: {depth: {MSE, RMSE, MAE, ubRMSE, anomRMSE, bias, r, R2, n}}}.

    ubRMSE removes each station's own mean first. r is the within-station correlation.
    R2 is skill against the station's own mean. anomRMSE equals ubRMSE (kept as an alias).
    Global rows add pooled within-station r/R2 and the unweighted station mean of r/R2.
    """
    station_keys = np.asarray(station_keys)
    metrics = {}
    per_station = {}  # station -> depth -> metrics

    for i, depth in enumerate(SM_DEPTHS):
        p = preds[:, i]
        t = targets[:, i]
        mask = ~(np.isnan(p) | np.isnan(t))
        if mask.sum() == 0:
            continue
        p, t, sk = p[mask], t[mask], station_keys[mask]
        bias   = float(np.mean(p - t))
        mae    = float(np.mean(np.abs(p - t)))
        mse    = float(np.mean((p - t) ** 2))

        p_anom = np.empty_like(p)
        t_anom = np.empty_like(t)
        ub_mask = np.zeros(len(p), dtype=bool)
        st_r_list, st_r2_list = [], []
        for station in np.unique(sk):
            sel = sk == station
            if sel.sum() < 2:
                continue
            p_anom[sel] = p[sel] - p[sel].mean()
            t_anom[sel] = t[sel] - t[sel].mean()
            ub_mask[sel] = True
            st_ubrmse = float(np.sqrt(np.mean((p_anom[sel] - t_anom[sel]) ** 2)))
            st_bias   = float(np.mean(p[sel] - t[sel]))
            st_mae    = float(np.mean(np.abs(p[sel] - t[sel])))
            st_mse    = float(np.mean((p[sel] - t[sel]) ** 2))
            st_r      = _pearson_r(p[sel], t[sel])
            # SS_tot uses the station's own label mean: R2 is skill over its climatology.
            ss_tot    = float(np.sum(t_anom[sel] ** 2))
            ss_res    = float(np.sum((p[sel] - t[sel]) ** 2))
            st_r2     = (1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
            if station not in per_station:
                per_station[station] = {}
            per_station[station][depth] = {"ubRMSE": st_ubrmse, "anomRMSE": st_ubrmse,
                                           "MAE": st_mae, "bias": st_bias,
                                           "MSE": st_mse, "RMSE": float(np.sqrt(st_mse)),
                                           "r": st_r, "R2": st_r2, "n": int(sel.sum())}
            if math.isfinite(st_r):
                st_r_list.append(st_r)
            if math.isfinite(st_r2):
                st_r2_list.append(st_r2)

        if ub_mask.any():
            ubrmse    = float(np.sqrt(np.mean((p_anom[ub_mask] - t_anom[ub_mask]) ** 2)))
            r_within  = _pearson_r(p_anom[ub_mask], t_anom[ub_mask])
            ss_tot_w  = float(np.sum(t_anom[ub_mask] ** 2))
            ss_res_w  = float(np.sum((p[ub_mask] - t[ub_mask]) ** 2))
            r2_within = (1.0 - ss_res_w / ss_tot_w) if ss_tot_w > 0 else float("nan")
        else:
            ubrmse = r_within = r2_within = float("nan")

        metrics[depth] = {
            "MSE": mse, "RMSE": float(np.sqrt(mse)), "MAE": mae,
            "ubRMSE": ubrmse, "anomRMSE": ubrmse, "bias": bias,
            "r_within" : r_within,
            "R2_within": r2_within,
            "r_station_mean" : float(np.mean(st_r_list))  if st_r_list  else float("nan"),
            "R2_station_mean": float(np.mean(st_r2_list)) if st_r2_list else float("nan"),
            "n_stations_scored": len(st_r_list),
        }
    return metrics, per_station


# ── Training loop ─────────────────────────────────────────────────────────────

def _compute_loss(pred, label, per_depth=False, return_breakdown=False, delta=0.05,
                  depth_weights=None):
    """Soil-moisture Huber loss at the station pixel (the thermal term is added elsewhere).

    pred  : model output dict or its "sm" map (B, 3, 112, 112)
    delta : Huber knee in m3/m3
    Returns (loss, tv) or, with return_breakdown, (loss, tv, depth_sum, depth_cnt).
    tv is always zero (kept for logging shape). depth_sum/depth_cnt are per-depth sums
    over the batch, to be accumulated and all-reduced by the caller.
    """
    if isinstance(pred, dict):
        pred = pred["sm"]
    if return_breakdown:
        loss, depth_sum, depth_cnt = masked_huber_loss(
            pred, label, delta=delta, per_depth=per_depth,
            depth_weights=depth_weights, return_breakdown=True)
        return loss, pred.new_zeros(1), depth_sum, depth_cnt
    return (masked_huber_loss(pred, label, delta=delta, per_depth=per_depth,
                              depth_weights=depth_weights),
            pred.new_zeros(1))


class LambdaLST:
    """Weight lambda in L = L_sm + lambda * L_lst.

    "auto": lambda = frac * EMA(g_sm) / EMA(g_lst), with g = ||dL / dz|| at the shared
    64 x 112 x 112 map z. Gradients are taken w.r.t. z (not parameters) so DDP is not
    triggered, and norms are all-reduced so all ranks use the same lambda. This balances
    the m3/m3 and sigma_ST loss scales. A number fixes lambda. 0 disables L_lst.
    """

    def __init__(self, spec, every: int = 50, beta: float = 0.9, hold_steps: int = 0,
                 clamp: float = 10.0, frac: float = 1.0):
        self.auto  = (str(spec) == "auto")
        self.value = 0.0 if self.auto else float(spec)
        self.every = max(1, int(every))
        self.beta  = float(beta)
        self.hold_steps = int(hold_steps)
        self.clamp = float(clamp)
        self.frac  = float(frac)     # LST pulls on z at frac x the SM pull
        self.n_updates = 0
        self.last_ratio = float("nan")
        self.ema_sm = self.ema_lst = 0.0
        self.seed_value = float("nan")

    @property
    def active(self) -> bool:
        return self.auto or self.value != 0.0

    def due(self, global_step: int) -> bool:
        # Auto lambda stays 0 during warmup, when the gradient ratio is not yet meaningful.
        # A fixed non-zero lambda is not changed, but the ratio is still logged every
        # `every` steps.
        if not self.auto:
            return self.value != 0.0 and global_step % self.every == 0
        if global_step < self.hold_steps:
            return False
        return self.n_updates == 0 or global_step % self.every == 0

    def update(self, l_sm, l_lst, z, ddp_active: bool) -> None:
        g_sm,  = torch.autograd.grad(l_sm,  z, retain_graph=True, allow_unused=True)
        g_lst, = torch.autograd.grad(l_lst, z, retain_graph=True, allow_unused=True)
        norms = torch.stack([
            (g_sm.float().norm()  if g_sm  is not None else z.new_zeros((), dtype=torch.float32)),
            (g_lst.float().norm() if g_lst is not None else z.new_zeros((), dtype=torch.float32)),
        ]).detach()
        if ddp_active:
            dist.all_reduce(norms, op=dist.ReduceOp.SUM)
        g_sm_v, g_lst_v = float(norms[0]), float(norms[1])
        # Skip if either norm is zero: no thermal pixel in the batch, or step 0 (SM heads
        # start with zero weights, so g_sm is 0).
        if g_lst_v <= 0.0 or g_sm_v <= 0.0 or not math.isfinite(g_sm_v / g_lst_v):
            return
        self.last_ratio = g_sm_v / g_lst_v
        if not self.auto:
            return                                  # fixed lambda: measure only
        # Ratio of separate EMAs (robust to one small g_lst), clamped to [seed/c, seed*c]
        # around the first value so lambda cannot grow without bound as g_lst shrinks.
        if self.n_updates == 0:
            self.ema_sm, self.ema_lst = g_sm_v, g_lst_v
        else:
            self.ema_sm  = self.beta * self.ema_sm  + (1.0 - self.beta) * g_sm_v
            self.ema_lst = self.beta * self.ema_lst + (1.0 - self.beta) * g_lst_v
        raw = self.ema_sm / self.ema_lst
        if self.n_updates == 0:
            self.seed_value = raw
        self.value = self.frac * min(max(raw, self.seed_value / self.clamp), self.seed_value * self.clamp)
        self.n_updates += 1

    def state_dict(self) -> dict:
        return {"auto": self.auto, "value": self.value, "n_updates": self.n_updates,
                "ema_sm": self.ema_sm, "ema_lst": self.ema_lst, "seed_value": self.seed_value}

    def load_state_dict(self, st: dict | None) -> None:
        if st and bool(st.get("auto")) == self.auto and self.auto:
            self.value, self.n_updates = float(st["value"]), int(st["n_updates"])
            self.ema_sm  = float(st.get("ema_sm", 0.0))
            self.ema_lst = float(st.get("ema_lst", 0.0))
            self.seed_value = float(st.get("seed_value", self.value))


def _per_depth_mean(depth_sum, depth_cnt) -> dict:
    """Per-depth sums and counts -> {depth: mean loss}, nan for depths with no data."""
    mean = (depth_sum / depth_cnt.clamp(min=1)).tolist()
    cnt  = depth_cnt.tolist()
    return {d: (mean[i] if cnt[i] > 0 else float("nan")) for i, d in enumerate(SM_DEPTHS)}


def _loss_aggregates(depth_sum, depth_cnt):
    """Per-depth Huber sums -> (pooled, depth_mean).

    pooled     = sum / count over all valid (sample, depth) pairs. Comparable across runs.
    depth_mean = unweighted mean over observed depths.
    """
    tot_s, tot_c = depth_sum.sum().item(), depth_cnt.sum().item()
    pooled = tot_s / tot_c if tot_c > 0 else float("nan")
    per_d  = [s / c for s, c in zip(depth_sum.tolist(), depth_cnt.tolist()) if c > 0]
    depth_mean = sum(per_d) / len(per_d) if per_d else float("nan")
    return pooled, depth_mean


def _inverse_frequency_weights(counts) -> list | None:
    """Per-depth observation counts -> fixed inverse-frequency loss weights.

    Computed once on the training set so a sample's weight does not depend on its batch.
    Normalised to mean 1 over observed depths. Unobserved depths get weight 0.
    """
    c = [float(x) for x in (counts.tolist() if hasattr(counts, "tolist") else counts)]
    inv = [(1.0 / x) if x > 0 else 0.0 for x in c]
    obs = [w for w in inv if w > 0]
    if not obs:
        return None
    m = sum(obs) / len(obs)
    return [w / m for w in inv]


def _ubrmse_selection(per_station) -> float:
    """Model-selection scalar: mean over depths of the station-mean ubRMSE.

    Each depth and each station gets equal weight. Returns nan if no station had enough
    samples (the caller then falls back to Huber).
    """
    if not per_station:
        return float("nan")
    per_depth = []
    for d in SM_DEPTHS:
        vals = [v[d]["ubRMSE"] for v in per_station.values()
                if d in v and math.isfinite(v[d]["ubRMSE"])]
        if vals:
            per_depth.append(sum(vals) / len(vals))
    return sum(per_depth) / len(per_depth) if per_depth else float("nan")


_NORM_TYPES = (torch.nn.LayerNorm, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
               torch.nn.BatchNorm3d, torch.nn.GroupNorm, torch.nn.InstanceNorm2d)

# Module types whose parameters are learned inputs or scales, not weight matrices.
# These are excluded from weight decay.
_NO_DECAY_TYPES = _NORM_TYPES + (torch.nn.Embedding, torch.nn.EmbeddingBag)


def _split_param_groups(model, raw_model):
    """Split parameters into (decay, no_decay) groups for AdamW.

    No decay for norm layers and embeddings (by module type, matched by id()), biases and
    depth_tokens. These are scales or learned inputs, and decay would shrink them toward
    zero or toward each other.
    """
    no_decay_ids = {id(p) for mod in raw_model.modules() if isinstance(mod, _NO_DECAY_TYPES)
                    for p in mod.parameters(recurse=False)}
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # "bias" without a dot also matches MultiheadAttention's in_proj_bias.
        is_no_decay = (id(p) in no_decay_ids or n.endswith("bias")
                       or n.endswith("depth_tokens"))
        (no_decay if is_no_decay else decay).append(p)
    return decay, no_decay


def _format_depth_line(depth: str, train_loss: float, val_loss: float, m: dict | None) -> str:
    """Format one per-depth log line. m=None means the depth has no val samples."""
    if m:
        rmse  = math.sqrt(m["MSE"]) if m.get("MSE") is not None and m["MSE"] >= 0 else float("nan")
        r_w   = m.get("r_within")
        r_str = f"  r={r_w:.3f}" if (r_w is not None and math.isfinite(r_w)) else ""
        stats = (f"MSE={m['MSE']:.4f}  RMSE={rmse:.4f}  MAE={m['MAE']:.4f}  "
                 f"ubRMSE={m['ubRMSE']:.4f}  bias={m['bias']:.4f}{r_str}")
    else:
        stats = "no val samples"
    return f"  {depth:>8s}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  {stats}"


def _scan_for_nan(tensors: dict, exclude=()) -> dict:
    """Return {key: [bad sample indices]} for float tensors containing NaN/Inf."""
    bad = {}
    for k, v in tensors.items():
        if k in exclude or v is None or not isinstance(v, torch.Tensor) or not v.is_floating_point():
            continue
        bad_mask = torch.isnan(v) | torch.isinf(v)
        if bad_mask.any():
            per_sample = bad_mask.reshape(v.shape[0], -1).any(dim=1)
            bad[k] = torch.where(per_sample)[0].tolist()
    return bad


def _report_nan(tag, batch, bad):
    for k, idx_list in bad.items():
        for i in idx_list[:5]:
            station = batch["station_key"][i] if "station_key" in batch else "?"
            year    = batch["year"][i].item()  if "year" in batch else "?"
            doy     = batch["doy"][i].item()   if "doy" in batch else "?"
            print(f"  [NaN DEBUG] {tag}: {k}[{i}] station={station} year={year} doy={doy}")


def make_resume_loader(full_loader, skip_batches, epoch):
    """Return a DataLoader that starts at batch skip_batches + 1 of `epoch`.

    Replays the sampler's index order and drops the first batches without loading data.
    """
    from torch.utils.data import Sampler as _Sampler

    class _IndexSampler(_Sampler):
        def __init__(self, idx): self._idx = idx
        def __iter__(self):      return iter(self._idx)
        def __len__(self):       return len(self._idx)

    ds  = full_loader.dataset
    bs  = full_loader.batch_size
    sam = full_loader.sampler          # DistributedSampler under DDP, RandomSampler otherwise

    # Ask the sampler for its own index order, so the replay matches whatever it issued.
    if hasattr(sam, "set_epoch"):
        sam.set_epoch(epoch)           # same permutation as the interrupted epoch
    indices = list(iter(sam))
    # The original loader uses drop_last=True, so drop the incomplete last batch.
    indices = indices[: len(indices) - (len(indices) % bs)]
    indices = indices[skip_batches * bs:]                           # skip without IO

    return DataLoader(
        ds,
        batch_size         = bs,
        sampler            = _IndexSampler(indices),
        num_workers        = full_loader.num_workers,
        pin_memory         = full_loader.pin_memory,
        drop_last          = False,
        worker_init_fn     = full_loader.worker_init_fn,
        persistent_workers = full_loader.persistent_workers,
        prefetch_factor    = full_loader.prefetch_factor if full_loader.num_workers > 0 else None,
    )


class WarmupPlateauLR:
    """Linear LR warmup combined with a separate ReduceLROnPlateau.

    base_lrs holds the plateau-controlled lr. param_group["lr"] is overwritten each step:
        set_step(s)           -> lr = base_lr * min(1, (s + 1) / warmup_steps)
        before_plateau_step() -> lr = base_lr (so the plateau factor applies once)
        after_plateau_step()  -> base_lr = lr (adopt the plateau's decision)
    `s` is the global optimizer step restored from the checkpoint, so a resumed run
    continues the warmup where it stopped.
    """

    def __init__(self, optimizer, warmup_steps: int):
        self.opt          = optimizer
        self.warmup_steps = max(int(warmup_steps), 0)
        self.base_lrs     = [pg["lr"] for pg in optimizer.param_groups]

    def sync_base_from_optimizer(self):
        """Adopt param_group lrs as the new bases (after a checkpoint restore)."""
        self.base_lrs = [pg["lr"] for pg in self.opt.param_groups]

    def factor(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / self.warmup_steps)

    def set_step(self, step: int) -> float:
        f = self.factor(step)
        for pg, base in zip(self.opt.param_groups, self.base_lrs):
            pg["lr"] = base * f
        return f

    def before_plateau_step(self):
        for pg, base in zip(self.opt.param_groups, self.base_lrs):
            pg["lr"] = base

    def after_plateau_step(self):
        self.sync_base_from_optimizer()


def sm_range_penalty(pred, lo=0.0, hi=0.9):
    """Linear hinge outside [lo, hi], averaged over every element of the SM map.

    Returns (penalty, n_out, n_all). Linear so small violations still get a gradient.
    Zero where the map is in range.
    """
    if isinstance(pred, dict):
        pred = pred["sm"]
    p = pred.float()
    v = F.relu(lo - p) + F.relu(p - hi)
    return v.mean(), (v > 0).sum().detach(), v.numel()


def train_one_epoch(model, loader, optimizer, device, grad_clip,
                     per_depth=False, max_batches=None,
                     debug_nan=False, skip_batches=0, mid_ckpt_every=500,
                     mid_ckpt_fn=None, huber_delta=0.05, depth_weights=None,
                     global_step=0, warmup=None, is_main=True, log_every=1,
                     ddp_active=False, preempt_check_every=25, use_wandb=False,
                     lam=None, sigma_st=1.0, lst_delta=1.0, lst_level_weight=0.0,
                     dT_sd=1.0, lvl_delta=1.0, lst_target="pattern",
                     lambda_range=0.0, sm_range=(0.0, 0.9)):
    """Train one epoch.

    skip_batches is the offset of a mid-epoch resume (the loader is already sliced).
    mid_ckpt_fn(batches_done) is called every mid_ckpt_every batches on every rank (it is
    a collective, only rank 0 writes).

    Returns (mean_loss, mean_tv, data_time, compute_time, depth_sum, depth_cnt,
             global_step, stats). mean_loss is the SM loss only. stats holds gradient-norm
    and thermal-loss summaries.
    """
    model.train()
    total_loss   = torch.zeros((), device=device)   # kept on device to avoid syncs
    total_tv     = torch.zeros((), device=device)
    lst_sum      = torch.zeros((), device=device)   # Σ (L_lst x cells), for a cell-weighted mean
    lst_cells    = torch.zeros((), device=device)
    lvl_sum      = torch.zeros((), device=device)   # Σ (L_level x n)
    lvl_n        = torch.zeros((), device=device)
    rng_sum      = torch.zeros((), device=device)   # Σ per-batch range penalty
    rng_out      = torch.zeros((), device=device)   # Σ out-of-range SM map elements
    rng_all      = torch.zeros((), device=device)   # Σ SM map elements
    # Pre-clip gradient norm statistics, for diagnosing divergence or stalled learning.
    total_gnorm  = torch.zeros((), device=device)
    max_gnorm    = torch.zeros((), device=device)
    n_clipped    = torch.zeros((), device=device)
    n_batches    = 0
    data_time    = 0.0
    compute_time = 0.0
    t_data_start = time.perf_counter()

    # Under DDP only the collective check can stop the run, so a cadence of 0 or less is
    # raised to 1.
    if ddp_active and preempt_check_every <= 0:
        preempt_check_every = 1

    # Per-depth Huber sums, all-reduced by the caller. Kept on device.
    n_depths     = len(SM_DEPTHS)
    depth_sum_acc = torch.zeros(n_depths, device=device)
    depth_cnt_acc = torch.zeros(n_depths, device=device)

    # The loader is already sliced by make_resume_loader. skip_batches is only an offset.
    if skip_batches > 0 and is_main:
        print(f"  [mid-epoch resume] resuming from batch {skip_batches + 1}")

    for batch in CudaPrefetcher(loader, device):
        if max_batches is not None and n_batches >= max_batches:
            break

        data_time += time.perf_counter() - t_data_start

        if debug_nan:
            bad_in = _scan_for_nan(batch, exclude={"label"})
            if bad_in:
                _report_nan(f"batch {n_batches+1:03d} INPUT", batch, bad_in)

        t_compute = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)

            if debug_nan:
                bad_out = _scan_for_nan({"sm": out["sm"], "lst": out["lst"]})
                if bad_out:
                    _report_nan(f"batch {n_batches+1:03d} OUTPUT", batch, bad_out)

            loss, tv, d_sum, d_cnt = _compute_loss(
                out, batch["label"], per_depth, return_breakdown=True, delta=huber_delta,
                depth_weights=depth_weights)

        depth_sum_acc += d_sum
        depth_cnt_acc += d_cnt

        # Thermal term, outside autocast (fp32). Skipped when lambda = 0.
        total = loss
        if lam is not None and lam.active and lst_target == "dT_pixel":
            # Per-pixel loss against LST_obs - t2m_mean (K), the only thermal term here.
            l_lst, n_cells = lst_dT_pixel_loss(out["lst"], batch["lst_obs"], batch["lst_t2m"],
                                               delta=lvl_delta, return_count=True)
            if lam.due(global_step):
                lam.update(loss, l_lst, out["z"], ddp_active)
            total = loss + lam.value * l_lst
            lst_sum   += l_lst.detach() * n_cells
            lst_cells += n_cells
        elif lam is not None and lam.active:
            l_lst, n_cells = lst_pattern_loss(out["lst"], batch["lst_obs"], sigma_st,
                                              delta=lst_delta, return_count=True)
            if lst_level_weight > 0:
                # Level term is part of L_lst, so lambda balances the full thermal loss.
                l_lvl, n_lvl = lst_level_loss(out["lst"], batch["lst_obs"], batch["lst_dT"],
                                              sigma_st, dT_sd, delta=lvl_delta, return_count=True)
                l_lst = l_lst + lst_level_weight * l_lvl
                lvl_sum += l_lvl.detach() * n_lvl
                lvl_n   += n_lvl
            if lam.due(global_step):
                lam.update(loss, l_lst, out["z"], ddp_active)
            total = loss + lam.value * l_lst
            lst_sum   += l_lst.detach() * n_cells
            lst_cells += n_cells
        else:
            # Keep head_lst in the graph with zero weight (DDP needs every parameter used).
            total = loss + 0.0 * out["lst"].float().sum()

        # Range penalty. Always measured for logging, added to the loss only if
        # lambda_range > 0 (otherwise computed without grad).
        with torch.set_grad_enabled(lambda_range > 0):
            l_rng, n_out, n_all = sm_range_penalty(out, *sm_range)
        rng_sum += l_rng.detach()
        rng_out += n_out
        rng_all += n_all
        if lambda_range > 0:
            total = total + lambda_range * l_rng

        # Warmup per optimizer step, from the global step counter.
        lr_factor = warmup.set_step(global_step) if warmup is not None else 1.0

        optimizer.zero_grad()
        total.backward()

        if debug_nan:
            bad_grad = any(p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                           for p in model.parameters())
            if bad_grad:
                print(f"  [NaN DEBUG] batch {n_batches+1:03d}: NaN/Inf in gradients")

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).detach()
        total_gnorm += gnorm
        max_gnorm    = torch.maximum(max_gnorm, gnorm)
        n_clipped   += (gnorm > grad_clip).float()
        optimizer.step()

        if debug_nan:
            bad_param = any(torch.isnan(p).any() for p in model.parameters())
            if bad_param:
                print(f"  [NaN DEBUG] batch {n_batches+1:03d}: NaN parameters after optimizer.step()")

        compute_time += time.perf_counter() - t_compute
        # Accumulate on device (no .item()) to avoid a host sync every batch.
        total_loss   += loss.detach()
        total_tv     += tv.detach().sum()
        n_batches    += 1
        global_step  += 1

        # Per-batch log on rank 0 only, every log_every batches.
        if is_main and (n_batches == 1 or log_every <= 1 or n_batches % log_every == 0):
            step_ms = 1000 * (data_time + compute_time) / n_batches
            _l, _g = loss.item(), gnorm.item()
            # Scientific notation, since the loss can fall below 1e-4.
            _lam = lam.value if (lam is not None and lam.active) else 0.0
            print(f"  batch {skip_batches + n_batches:04d}  loss_sm={_l:.3e}"
                  f"  total={total.item():.3e}  lambda={_lam:.3e}"
                  f"  gnorm={_g:.3f}  lr={optimizer.param_groups[0]['lr']:.3e}"
                  f"  wu={lr_factor:.2f}  step={step_ms:.0f}ms")
            # Step-level W&B, reusing the values already synced for the print. No explicit
            # step= (it would clash with the epoch-level logs). global_step is a metric.
            if use_wandb:
                # wandb is imported in main(), so import it here too (already loaded).
                import wandb
                wandb.log({"train/loss_step"     : _l,
                           "train/lambda_lst"    : _lam,
                           "train/gnorm_step"    : _g,
                           "train/lr"            : optimizer.param_groups[0]["lr"],
                           "train/warmup_factor" : lr_factor,
                           "train/step_ms"       : step_ms,
                           "global_step"         : global_step})

        # Mid-epoch checkpoint every N batches. Collective on all ranks (RNG gather).
        if mid_ckpt_fn is not None and mid_ckpt_every > 0 and n_batches % mid_ckpt_every == 0:
            mid_ckpt_fn(skip_batches + n_batches, global_step)

        # Preemption: all-reduce the SIGTERM flag so every rank stops on the same batch,
        # then save a mid-epoch checkpoint and exit.
        stop_now = _preempted
        if ddp_active and preempt_check_every > 0 and n_batches % preempt_check_every == 0:
            flag = torch.tensor([1.0 if _preempted else 0.0], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop_now = bool(flag.item() > 0)
        elif ddp_active:
            stop_now = False              # under DDP only the collective decides
        if stop_now:
            if ddp_active:
                dist.barrier()            # all ranks have finished the step
            if mid_ckpt_fn is not None:
                mid_ckpt_fn(skip_batches + n_batches, global_step)
            raise _Preempted()

        t_data_start = time.perf_counter()

    n = max(n_batches, 1)
    stats = {
        "grad_norm_mean": total_gnorm.item() / n,
        "grad_norm_max" : max_gnorm.item(),
        "clip_frac"     : n_clipped.item() / n,   # 1.0 = every step was clipped
        # Raw sums, reduced across ranks by the caller.
        "lst_sum"       : lst_sum.item(),
        "lst_cells"     : lst_cells.item(),
        "lst_level_sum" : lvl_sum.item(),
        "lst_level_n"   : lvl_n.item(),
        "range_sum"     : rng_sum.item(),          # sum of per-batch penalties
        "range_out"     : rng_out.item(),
        "range_all"     : rng_all.item(),
        "range_batches" : float(n_batches),
    }
    if lam is not None:
        stats["lambda_lst"]       = lam.value
        stats["lambda_raw_ratio"] = lam.last_ratio
    return (total_loss.item() / n, total_tv.item() / n, data_time, compute_time,
            depth_sum_acc, depth_cnt_acc, global_step, stats)


def input_grad_ratio(raw_model, batch, device, huber_delta, depth_weights=None):
    """Ratio of RMS input gradients of L_sm: fine imagery vs all other inputs.

    Near 0 means the SM map does not use the 20 m fine path. Gradients are taken w.r.t.
    inputs only (no parameter gradients), on one batch, soil-moisture loss only.
    """
    if not batch:
        return {}
    fine_keys = ("fine",)
    rest_keys = ("era5", "soil_patch", "sif", "twsa", "s2_pyr", "s1_pyr", "anchor_l12",
                 "dem_pyr", "lulc_pyr")
    b, leaves = dict(batch), {}
    for k in fine_keys + rest_keys:
        v = b.get(k)
        if not isinstance(v, torch.Tensor) or not v.is_floating_point():
            continue
        t = v.detach().to(device).float().requires_grad_(True)
        b[k], leaves[k] = t, t
    if not leaves:
        return {}

    was_training = raw_model.training
    raw_model.eval()          # dropout and drop-path off
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out  = raw_model(b)
            loss = masked_huber_loss(out["sm"], b["label"].to(device), delta=huber_delta,
                                     per_depth=depth_weights is not None,
                                     depth_weights=depth_weights)
        grads = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)
    finally:
        raw_model.train(was_training)

    res = {}
    for (k, t), g in zip(leaves.items(), grads):
        res[k] = (0.0 if g is None
                  else float(g.detach().float().norm().item() / max(t.numel() ** 0.5, 1.0)))
    fs = sum(res.get(k, 0.0) for k in fine_keys)
    rs = sum(res.get(k, 0.0) for k in rest_keys)
    res["fine_sum"] = fs
    res["rest_sum"] = rs
    res["ratio"]    = (fs / rs) if rs > 0 else float("nan")
    return res


class FineAblation:
    """Batch hook for --eval-fine-ablation. Replaces the fine-encoder inputs.

    Inputs: `fine` (20 m S2/S1/DEM stack with valid/age flags) and `lulc` (10 m).
    none    : unchanged.
    zero    : all channels 0 and lulc = LULC_PAD, as for a station with no imagery.
    shuffle : fine inputs taken from a different station (this or the previous batch).
    Targets are not changed.
    """

    def __init__(self, mode: str, seed: int = 0):
        from model import LULC_PAD
        self.mode, self.pad = mode, LULC_PAD
        self.gen  = np.random.default_rng(seed)
        self.prev = None
        self.n_swapped = self.n_kept = 0

    def __call__(self, batch):
        if self.mode == "none":
            return batch
        b = dict(batch)
        if self.mode == "zero":
            b["fine"] = torch.zeros_like(batch["fine"])
            b["lulc"] = torch.full_like(batch["lulc"], self.pad)
            return b
        keys = list(batch["station_key"])
        pf, pl, pk = batch["fine"], batch["lulc"], keys
        if self.prev is not None:
            pf = torch.cat([pf, self.prev[0]]); pl = torch.cat([pl, self.prev[1]]); pk = keys + self.prev[2]
        donors = []
        for i, k in enumerate(keys):
            cand = [j for j, kk in enumerate(pk) if kk != k]
            if cand:
                donors.append(cand[int(self.gen.integers(len(cand)))]); self.n_swapped += 1
            else:
                donors.append(i); self.n_kept += 1
        idx = torch.as_tensor(donors, device=pf.device)
        b["fine"], b["lulc"] = pf[idx], pl[idx]
        self.prev = (batch["fine"], batch["lulc"], keys)
        return b


def run_fine_ablation(raw_model, val_loader, device, world_size, rank, is_main, depth_weights,
                      ckpt_path):
    """Score val with the fine path intact, shuffled or zeroed (--eval-fine-ablation)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    if is_main:
        print(f"\n=== FINE-PATH ABLATION  ckpt={ckpt_path}  epoch={ckpt.get('epoch')} ===", flush=True)
    rows = []
    # (name, fine-path mode, flatten the 14x14 bottleneck to its tile mean)
    modes = (("none", "none", False), ("shuffle", "shuffle", False), ("zero", "zero", False),
             ("flat_coarse", "none", True), ("flat_both", "zero", True))
    for mode, fine_mode, flat in modes:
        hook = FineAblation(fine_mode, seed=rank)
        raw_model.flatten_bottleneck = flat
        diag = {}
        _, _, per_station, _, _ = evaluate(
            raw_model, val_loader, device, world_size=world_size, rank=rank,
            per_depth=CONFIG["per_depth_loss"], huber_delta=CONFIG["huber_delta"],
            depth_weights=depth_weights, diag_out=diag, sigma_st=CONFIG["lst_sig_eff"],
            lst_delta=CONFIG["lst_pat_delta"], dT_sd=CONFIG["lst_lvl_scale"],
            lvl_delta=CONFIG["lst_lvl_delta"], lst_target=CONFIG["lst_target"],
            batch_hook=hook)
        raw_model.flatten_bottleneck = False
        if not is_main:
            continue
        nan = float("nan")
        lp, ll, lx = diag.get("lst_pattern") or {}, diag.get("lst_level") or {}, diag.get("lst_px") or {}
        msd = diag.get("map_sd") or [nan] * len(SM_DEPTHS)
        rows.append((mode, _ubrmse_selection(per_station), msd[0],
                     lp.get("r_mean", nan), lp.get("rmse_K", nan), lp.get("skill", nan),
                     ll.get("rmse_K", nan), lx.get("rmse_K", nan), lx.get("r", nan),
                     diag.get("map_scale") or [(nan, nan, nan)] * len(SM_DEPTHS)))
        print(f"  [{mode:11s}] done  (rank-0 swapped {hook.n_swapped}, kept {hook.n_kept})", flush=True)
    if is_main:
        print("\n  mode         SELECT    mapSD0-10  pat_r  pat_RMSE  pat_skill  lvl_RMSE  px_RMSE  px_r")
        for m, s, sd, pr, pe, pk, le, xe, xr, _ in rows:
            print(f"  {m:11s}  {s:.5f}   {sd:.5f}   {pr:.3f}  {pe:.3f} K   {pk:.3f}     "
                  f"{le:.3f} K  {xe:.3f} K  {xr:.3f}")
        print("  pat_* = within-tile LST pattern (centred per scene); lvl = tile mean; px = per pixel dT.\n"
              "  A big drop under shuffle/zero = that output reads the 20 m path.\n"
              "  flat_coarse = 14x14 bottleneck replaced by its tile mean (160 m pattern removed, fine path intact);\n"
              "  flat_both = flat_coarse + fine zeroed (sanity: map should be ~flat).", flush=True)
        print("\n  SCALE SPLIT of the SM map (8x8 block = one 160 m token cell); SD in m3/m3, share = between/total variance")
        print("  mode         " + "   ".join(f"{d:>6s}: btwSD   inSD  share" for d in SM_DEPTHS))
        for r in rows:
            print(f"  {r[0]:11s}  " + "   ".join(f"      {b:.5f} {w:.5f} {f:5.3f}" for b, w, f in r[9]))
        print("  share ~1 = the map only varies between 160 m cells (coarse info drawn at 20 m).\n"
              "  Bilinear upsampling alone leaves some within-cell SD: compare inSD to the `zero` row.",
              flush=True)


@torch.no_grad()
def evaluate(model, loader, device, world_size=1, rank=0, max_batches=None, per_depth=False,
             huber_delta=0.05, depth_weights=None, diag_out=None, sigma_st=1.0,
             lst_delta=1.0, dT_sd=1.0, lvl_delta=1.0, lst_target="pattern", batch_hook=None):
    """Distributed evaluation. Every rank scores its shard, metrics are formed on rank 0.

    model      : the unwrapped (non-DDP) module
    batch_hook : optional callable(batch) -> batch applied before the forward
    diag_out   : optional dict filled in place with epoch-wide diagnostics, all-reduced
                 across ranks
    """
    model.eval()
    total_loss  = 0.0
    n_batches   = 0
    all_preds   = []
    all_targets = []
    all_station_keys = []
    all_idx     = []          # dataset indices, for de-duplicating the padded val shard


    n_depths      = len(SM_DEPTHS)
    depth_sum_acc = torch.zeros(n_depths, device=device)
    depth_cnt_acc = torch.zeros(n_depths, device=device)

    # ── Diagnostics (epoch-wide sums, all-reduced below) ─────────
    # Allocated up front so a rank with an empty shard still joins the all-reduce.
    #   depth_ctx   the three per-depth CLS outputs (depth-collapse check)
    #   map_sd      within-tile SD of each depth's 112x112 SM map. Near 0 = flat map
    #   lst         thermal pattern loss on val (loss x cells, cells)
    want_diag = diag_out is not None
    diag_dim  = getattr(model, "d_model", 768)
    diag_nd   = getattr(model, "n_depths", n_depths)
    ctx_acc   = torch.zeros(diag_nd, diag_dim, device=device)
    ctx_n_acc = torch.zeros(1, device=device)
    msd_acc   = torch.zeros(n_depths + 1, device=device)    # [:n] sum of SD per depth, [n] count
    scale_acc = torch.zeros(2, n_depths, device=device)     # [0] total var, [1] between-8x8-block var
    lst_acc   = torch.zeros(2, device=device)               # [0] loss*cells, [1] cells
    lst_pat   = torch.zeros(7, device=device)               # lst_pattern_stats sums (r, RMSE K, skill)
    lst_lvl   = torch.zeros(8, device=device)               # [0:6] lst_level_stats, [6] loss*n, [7] n
    lst_px    = torch.zeros(8, device=device)               # [0:6] dT_pixel stats, [6] loss*cells, [7] cells
    n_ctx_missing = 0

    for batch in CudaPrefetcher(loader, device):
        if max_batches is not None and n_batches >= max_batches:
            break
        if batch_hook is not None:
            batch = batch_hook(batch)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
            loss, _, d_sum, d_cnt = _compute_loss(
                out, batch["label"], per_depth=per_depth, return_breakdown=True,
                delta=huber_delta, depth_weights=depth_weights)
        depth_sum_acc += d_sum
        depth_cnt_acc += d_cnt
        total_loss += loss.item()
        n_batches  += 1

        sm = out["sm"].float()
        msd_acc[:n_depths] += sm.flatten(2).std(dim=2).sum(0)
        msd_acc[n_depths]  += sm.shape[0]
        # Scale split: each 8x8 block is one 160 m token cell (112 = 14 x 8).
        # Total variance = between-block + within-block.
        scale_acc[0] += sm.flatten(2).var(dim=2, unbiased=False).sum(0)
        scale_acc[1] += F.avg_pool2d(sm, 8).flatten(2).var(dim=2, unbiased=False).sum(0)
        if "lst_obs" in batch:
            l_lst, n_cells = lst_pattern_loss(out["lst"], batch["lst_obs"], sigma_st,
                                              delta=lst_delta, return_count=True)
            lst_acc[0] += l_lst.detach() * n_cells
            lst_acc[1] += n_cells
            lst_pat += lst_pattern_stats(out["lst"], batch["lst_obs"], sigma_st)
            if "lst_dT" in batch:
                # Level statistics are always measured, whatever the level weight.
                lst_lvl[:6] += lst_level_stats(out["lst"], batch["lst_obs"], batch["lst_dT"],
                                               sigma_st)
                l_lvl, n_lvl = lst_level_loss(out["lst"], batch["lst_obs"], batch["lst_dT"],
                                              sigma_st, dT_sd, delta=lvl_delta, return_count=True)
                lst_lvl[6] += l_lvl.detach() * n_lvl
                lst_lvl[7] += n_lvl
            if "lst_t2m" in batch:
                # Head output x sigma_st is in K in every unit mode (sigma_st = 1 for K units).
                _lst_K = out["lst"].float() * sigma_st
                lst_px[:6] += lst_dT_pixel_stats(_lst_K, batch["lst_obs"], batch["lst_t2m"])
                l_px, n_px = lst_dT_pixel_loss(_lst_K, batch["lst_obs"], batch["lst_t2m"],
                                               delta=dT_sd * lvl_delta, return_count=True)
                lst_px[6] += l_px.detach() * n_px
                lst_px[7] += n_px

        if want_diag:
            if n_batches == 1 and rank == 0:
                # Keep one batch for the input-gradient attribution afterwards.
                diag_out["_first_batch"] = {
                    k: (v.detach() if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
            ctx = getattr(model, "_last_depth_ctx",   None)
            ctn = getattr(model, "_last_depth_ctx_n", None)
            if ctx is None or ctn is None:
                n_ctx_missing += 1
            else:
                c = ctx.detach().float().to(ctx_acc.device)
                if c.shape != ctx_acc.shape:
                    raise RuntimeError(
                        f"[diag] _last_depth_ctx has shape {tuple(c.shape)}, expected "
                        f"{tuple(ctx_acc.shape)} = (n_depths, d_model) SUMMED over the "
                        f"batch."
                    )
                ctx_acc   += c
                ctx_n_acc += float(ctn)

        # The supervised value is the station pixel of each depth's map.
        all_preds.append(out["sm"][:, :, SoilMoistureModel.STATION_ROW,
                                   SoilMoistureModel.STATION_COL].float().cpu().numpy())
        all_targets.append(batch["label"].cpu().numpy())
        all_station_keys.extend(batch["station_key"])
        if "sample_idx" in batch:
            all_idx.append(batch["sample_idx"].cpu().numpy().reshape(-1))

    mean_loss = total_loss / max(n_batches, 1)

    # Unconditional collectives: every rank allocated these above.
    if world_size > 1:
        dist.all_reduce(msd_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(scale_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(lst_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(lst_pat, op=dist.ReduceOp.SUM)
        dist.all_reduce(lst_lvl, op=dist.ReduceOp.SUM)
        dist.all_reduce(lst_px, op=dist.ReduceOp.SUM)
        dist.all_reduce(ctx_acc,   op=dist.ReduceOp.SUM)
        dist.all_reduce(ctx_n_acc, op=dist.ReduceOp.SUM)
    if diag_out is not None:
        _n = float(msd_acc[n_depths])
        diag_out["map_sd"]        = ([float(v) / _n for v in msd_acc[:n_depths]] if _n > 0
                                     else [float("nan")] * n_depths)
        # Per depth: (between-cell SD, within-cell SD, between share of variance), sample-averaged.
        diag_out["map_scale"] = [
            (math.sqrt(b / _n), math.sqrt(max(t - b, 0.0) / _n), (b / t) if t > 0 else float("nan"))
            if _n > 0 else (float("nan"),) * 3
            for t, b in zip(scale_acc[0].tolist(), scale_acc[1].tolist())]
        diag_out["lst_loss"]      = (float(lst_acc[0] / lst_acc[1]) if lst_acc[1] > 0
                                     else float("nan"))
        diag_out["lst_cells"]     = float(lst_acc[1])
        _p = [float(v) for v in lst_pat]
        diag_out["lst_pattern"] = {
            "n_scenes"    : _p[0],
            "r_mean"      : _p[1] / _p[6] if _p[6] > 0 else float("nan"),
            "r_pos_frac"  : _p[2] / _p[6] if _p[6] > 0 else float("nan"),
            "rmse_K"      : math.sqrt(_p[3] / _p[4]) if _p[4] > 0 else float("nan"),
            "obs_sd_K"    : math.sqrt(_p[5] / _p[4]) if _p[4] > 0 else float("nan"),
            "skill"       : 1.0 - _p[3] / _p[5] if _p[5] > 0 else float("nan"),
        }
        diag_out["lst_level"] = lst_level_summary(lst_lvl[:6].tolist())
        diag_out["lst_level"]["loss"] = (float(lst_lvl[6] / lst_lvl[7]) if lst_lvl[7] > 0
                                         else float("nan"))
        diag_out["lst_px"] = lst_level_summary(lst_px[:6].tolist())
        diag_out["lst_px"]["loss"] = (float(lst_px[6] / lst_px[7]) if lst_px[7] > 0
                                      else float("nan"))
        diag_out["depth_ctx_sum"] = ctx_acc.cpu()
        diag_out["depth_ctx_n"]   = float(ctx_n_acc.item())
        diag_out["n_ctx_missing"] = n_ctx_missing
        diag_out["n_batches"]     = n_batches

    if world_size > 1:
        # Average loss across ranks (SUM then divide, more portable than ReduceOp.AVG).
        loss_t = torch.tensor(mean_loss, device=device)
        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        mean_loss = loss_t.item() / world_size

        # Per-depth accumulators are sums, divided by the global count later.
        dist.all_reduce(depth_sum_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(depth_cnt_acc, op=dist.ReduceOp.SUM)

        # Gather predictions from all ranks to rank 0 (variable-length safe via pickle)
        n_depths = len(SM_DEPTHS)
        local_preds   = np.concatenate(all_preds,   axis=0) if all_preds   else np.empty((0, n_depths))
        local_targets = np.concatenate(all_targets, axis=0) if all_targets else np.empty((0, n_depths))
        local_idx     = (np.concatenate(all_idx) if all_idx
                         else np.empty((0,), dtype=np.int64))
        gathered_preds   = [None] * world_size
        gathered_targets = [None] * world_size
        gathered_keys    = [None] * world_size
        gathered_idx     = [None] * world_size
        dist.all_gather_object(gathered_preds,   local_preds)
        dist.all_gather_object(gathered_targets, local_targets)
        dist.all_gather_object(gathered_keys,    all_station_keys)
        dist.all_gather_object(gathered_idx,     local_idx)

        if rank == 0:
            preds        = np.concatenate(gathered_preds,   axis=0)
            targets      = np.concatenate(gathered_targets, axis=0)
            station_keys = [k for keys in gathered_keys for k in keys]
            # Drop samples repeated by the sampler's shard padding, so metrics do not
            # depend on the number of GPUs.
            idx = np.concatenate(gathered_idx) if any(len(g) for g in gathered_idx) else None
            if idx is not None and len(idx) == len(preds):
                _, keep = np.unique(idx, return_index=True)   # first occurrence of each
                if len(keep) != len(idx):
                    keep = np.sort(keep)
                    preds        = preds[keep]
                    targets      = targets[keep]
                    station_keys = [station_keys[i] for i in keep]
            elif idx is None:
                print("  [val] WARNING: no sample_idx in the val batches — the padded "
                      "shard cannot be de-duplicated, so up to world_size-1 samples are "
                      "counted twice. Wrap the val dataset in IndexedDataset.")
            metrics, per_station = compute_metrics(preds, targets, station_keys)
        else:
            metrics, per_station = {}, {}
    else:
        # Guard against an empty val set (e.g. --max-val-batches 0).
        preds   = (np.concatenate(all_preds,   axis=0) if all_preds
                   else np.empty((0, n_depths)))
        targets = (np.concatenate(all_targets, axis=0) if all_targets
                   else np.empty((0, n_depths)))
        metrics, per_station = compute_metrics(preds, targets, all_station_keys)

    # Per-depth values are returned as sums, the caller forms the means.
    return mean_loss, metrics, per_station, depth_sum_acc, depth_cnt_acc


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── CLI overrides ─────────────────────────────────────────────────
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--batch-size",   type=int,   default=None)
    parser.add_argument("--n-layers",     type=int,   default=None)
    parser.add_argument("--run-name",     type=str,   default=None)
    parser.add_argument("--max-stations", type=int,   default=None,
                        help="Limit dataset to N stations (quick test mode)")
    parser.add_argument("--max-epochs",   type=int,   default=None,
                        help="Override max_epochs")
    parser.add_argument("--num-workers",     type=int, default=None,
                        help="Override DataLoader num_workers")
    parser.add_argument("--prefetch-factor", type=int, default=None,
                        help="Override DataLoader prefetch_factor")
    parser.add_argument("--max-train-batches", type=int, default=None,
                        help="Limit batches per training epoch (trial/debug mode)")
    parser.add_argument("--max-val-batches",   type=int, default=None,
                        help="Limit batches during validation (trial/debug mode)")
    parser.add_argument("--debug-nan", action="store_true",
                        help="Scan inputs/outputs/grads/params for NaN/Inf each batch (slow)")
    parser.add_argument("--per-depth-loss", action="store_true",
                        help="Equal-weight Huber per depth (vs. pooled baseline)")
    # ── Architecture / thermal aux ──────────────────────────────────────────
    parser.add_argument("--fine-skips", choices=["cnn", "pool"], default=None,
                        help="cnn: the light fine encoder (default). pool: masked pool + "
                             "1x1, the ablation")
    parser.add_argument("--no-skip-zero-init", action="store_true",
                        help="Do not zero the decoder skip columns at init, so the fine path is "
                             "used from step 0 (default: zeroed)")
    parser.add_argument("--fine-inputs", choices=["bands", "indices"], default=None,
                        help="bands: 10 S2 bands + VV/VH (default). indices: NDVI, NDMI, "
                             "VV, VH/VV in dB; converted on the device from the same cache")
    parser.add_argument("--modality-dropout", type=float, default=None,
                        help="Per-sample P(zero S2 or S1 in the fine path) in training (0.2)")
    parser.add_argument("--lambda-lst", type=str, default=None,
                        help="'auto' = EMA(g_sm/g_lst) at the shared map (default); a number "
                             "fixes it; 0 is the control (no thermal gradient at all)")
    parser.add_argument("--lst-level-weight", type=float, default=None,
                        help="Weight of the thermal LEVEL term (tile LST - t2m_mean, Huber on "
                             "dT / train SD) added to the pattern term inside L_lst (default 0)")
    parser.add_argument("--lst-units", choices=["sigma", "K"], default=None,
                        help="Units of the head_lst output. sigma (default) = sigma_ST units"
                             "; K = LST - t2m directly in Kelvin")
    parser.add_argument("--lst-target", choices=["pattern", "dT_pixel"], default=None,
                        help="Thermal target. pattern (default, + optional "
                             "--lst-level-weight) | dT_pixel = every valid cell against "
                             "LST_obs - t2m_mean, Huber in K; forces --lst-units K")
    parser.add_argument("--era5-dropout", type=float, default=None,
                        help="Per-sample P of dropping the WHOLE ERA5 window in training "
                             "(default 0; the 15%% per-day mask always applies)")
    parser.add_argument("--sif-twsa-dropout", type=float, default=None,
                        help="Per-sample P of dropping the whole SIF and (independently) the "
                             "whole TWSA window in training (default 0.5)")
    parser.add_argument("--coarse-dropout", type=float, default=None,
                        help="Per-sample P of withholding ALL 160 m satellite tokens (anchor -> "
                             "bottleneck, and the S2/S1 history) in training (default 0)")
    parser.add_argument("--static-dropout", type=float, default=None,
                        help="Per-sample P of withholding DEM, LULC and soil, each independently, "
                             "in the trunk AND the fine path (tied per group), in training (default 0)")
    parser.add_argument("--coarse-dropout-mode", choices=["all", "per_sensor"], default=None,
                        help="'all' (default) withholds S2+S1+anchor together with p = "
                             "--coarse-dropout; 'per_sensor' withholds S2 and S1 independently, "
                             "each with that p, and re-picks the anchor from the kept sensor")
    parser.add_argument("--fine-group-dropout", type=float, default=None,
                        help="Per-sample P of zeroing fine S2 AND fine S1 together in training "
                             "(default 0; the one-of --modality-dropout still applies)")
    parser.add_argument("--withhold", type=str, default=None,
                        help="Comma list of input groups withheld from EVERY sample in training "
                             "AND evaluation (stored in the checkpoint config): sat, fine, dem, lulc, "
                             "soil, era5, sif_twsa. Default: none")
    parser.add_argument("--absence-probe", action="store_true",
                        help="Print the natural whole-group absence q per player at startup (200 train samples)")
    parser.add_argument("--lambda-frac", type=float, default=None,
                        help="Auto lambda targets g_lst = frac x g_sm at the shared map "
                             "(default 0.3)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Parent folder for {run_name}/ (default CONFIG['checkpoint_dir']); "
                             "keeps ablation arms out of the main run folder")
    # Regularisation overrides (defaults live in CONFIG).
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="AdamW weight decay (default 0.05; bias/norm always excluded)")
    parser.add_argument("--drop-path-rate", type=float, default=None,
                        help="Stochastic depth rate, linearly scaled across layers (default 0.1)")
    parser.add_argument("--early-stop-patience", type=int, default=None,
                        help="Epochs without val improvement before stopping (default 8)")
    parser.add_argument("--train-days-per-station", type=int, default=None,
                        help="Days per station per epoch, redrawn each epoch; 0 = full pass")
    parser.add_argument("--val-days-per-station", type=int, default=None,
                        help="Fixed val subset per station for selection; 0 = full val")
    parser.add_argument("--lr-patience", type=int, default=None,
                        help="ReduceLROnPlateau patience in epochs (default 3)")
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="Linear LR warmup length in OPTIMIZER STEPS (default 1000). "
                             "0 disables warmup. "
                             "Driven by the global step counter, so a requeue resumes "
                             "mid-ramp instead of re-warming")
    parser.add_argument("--huber-delta", type=float, default=None,
                        help="Huber knee in m3/m3 (default 0.05), the point "
                             "where the loss turns linear, i.e. what counts as an outlier")
    parser.add_argument("--lambda-range", type=float, default=None,
                        help="Weight of the SM range penalty (default 0.0 = off"
                             "). Linear hinge outside [--sm-range-lo, --sm-range-hi], "
                             "mean over the whole SM map")
    parser.add_argument("--sm-range-lo", type=float, default=None,
                        help="Lower SM bound in m3/m3 (default 0.0)")
    parser.add_argument("--sm-range-hi", type=float, default=None,
                        help="Upper SM bound in m3/m3 (default 0.9, a global porosity "
                             "ceiling; peat observes ~0.85)")
    parser.add_argument("--log-every", type=int, default=None,
                        help="Batches between per-batch log lines, rank 0 only (default 50)")
    parser.add_argument("--select-metric", choices=["ubrmse", "huber_pooled"], default=None,
                        help="What best.pt, early stopping and ReduceLROnPlateau key off. "
                             "ubrmse (default) = depth-mean of station-mean ubRMSE, the "
                             "reported metric. huber_pooled = the pooled "
                             "training loss. Both are always logged")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="Also keep a weights-only copy of EVERY epoch as "
                             "epochs/epoch_NNN.pt (model + config + val metrics, no optimizer), so "
                             "any epoch can be chosen after the run. Loadable by --eval-fine-ablation "
                             "--eval-ckpt epochs/epoch_NNN.pt")
    parser.add_argument("--no-input-grad-diag", action="store_true",
                        help="Disable the once-per-epoch fine-vs-rest input-gradient ratio "
                             "(rank 0, one val batch). On by default")
    parser.add_argument("--eval-fine-ablation", action="store_true",
                        help="EVAL ONLY, writes nothing: load --eval-ckpt of --run-name and score "
                             "val three times -- fine path intact, shuffled across stations, "
                             "zeroed -- printing SM SELECT, map SD and the LST pattern/level/pixel "
                             "stats for each. Answers whether the 20 m path drives LST and SM")
    parser.add_argument("--eval-ckpt", default="best.pt",
                        help="checkpoint file inside the run's checkpoint dir for --eval-fine-ablation")
    args = parser.parse_args()

    if args.lr          is not None: CONFIG["lr"]         = args.lr
    if args.batch_size  is not None: CONFIG["batch_size"] = args.batch_size
    if args.n_layers    is not None: CONFIG["n_layers"]   = args.n_layers
    if args.run_name    is not None: CONFIG["run_name"]   = args.run_name
    if args.num_workers     is not None: CONFIG["num_workers"]     = args.num_workers
    if args.prefetch_factor is not None: CONFIG["prefetch_factor"] = args.prefetch_factor
    if args.max_epochs  is not None: CONFIG["max_epochs"] = args.max_epochs
    if args.per_depth_loss: CONFIG["per_depth_loss"] = True
    if args.fine_skips       is not None: CONFIG["fine_skips"]       = args.fine_skips
    if args.fine_inputs      is not None: CONFIG["fine_inputs"]      = args.fine_inputs
    if args.no_skip_zero_init: CONFIG["skip_zero_init"] = False
    if args.modality_dropout is not None: CONFIG["modality_dropout"] = args.modality_dropout
    if args.lambda_lst       is not None:
        # Validate early, before the datasets are built.
        if args.lambda_lst != "auto":
            float(args.lambda_lst)
        CONFIG["lambda_lst"] = args.lambda_lst
    if args.checkpoint_dir   is not None: CONFIG["checkpoint_dir"]   = args.checkpoint_dir
    if args.lst_level_weight is not None: CONFIG["lst_level_weight"] = args.lst_level_weight
    if args.lst_units        is not None: CONFIG["lst_units"]        = args.lst_units
    if args.lst_target       is not None: CONFIG["lst_target"]       = args.lst_target
    if args.era5_dropout     is not None: CONFIG["era5_dropout"]     = args.era5_dropout
    if args.sif_twsa_dropout is not None: CONFIG["sif_twsa_dropout"] = args.sif_twsa_dropout
    if args.coarse_dropout   is not None: CONFIG["coarse_dropout"]   = args.coarse_dropout
    if args.static_dropout   is not None: CONFIG["static_dropout"]   = args.static_dropout
    if args.coarse_dropout_mode is not None: CONFIG["coarse_dropout_mode"] = args.coarse_dropout_mode
    if args.fine_group_dropout  is not None: CONFIG["fine_group_dropout"]  = args.fine_group_dropout
    if args.withhold is not None: CONFIG["withhold"] = list(parse_withhold(args.withhold))
    if args.absence_probe: CONFIG["absence_probe"] = True
    if args.lambda_frac      is not None: CONFIG["lambda_frac"]      = args.lambda_frac
    if CONFIG["lst_target"] == "dT_pixel":
        CONFIG["lst_units"] = "K"                # target is in K, no sigma_ST scaling

    # Architecture tag checked by ckpt_utils when loading a checkpoint.
    CONFIG["arch"] = "s48"

    # Record the git commit in the checkpoint.
    try:
        import subprocess as _sp
        CONFIG["git_sha"] = _sp.check_output(["git", "rev-parse", "HEAD"],
                                             text=True, stderr=_sp.DEVNULL).strip()
        CONFIG["git_dirty"] = bool(_sp.check_output(["git", "status", "--porcelain"],
                                                    text=True, stderr=_sp.DEVNULL).strip())
    except Exception:
        CONFIG["git_sha"], CONFIG["git_dirty"] = "unknown", None

    # Hash the normalisation files into the checkpoint, so a model can be matched to the
    # constants it was trained with.
    for _key, _path in (("era5_stats", CONFIG["era5_stats"]),
                        ("driver_stats", str(Path(CONFIG["era5_stats"]).with_name(
                            "driver_stats.json"))),
                        ("fine_stats", CONFIG["fine_stats"]),
                        ("lst_stats",  CONFIG["lst_stats"]),
                        ("lst_dT_stats", CONFIG["lst_dT_stats"])):
        try:
            CONFIG[f"{_key}_sha"] = hashlib.sha256(
                Path(_path).read_bytes()).hexdigest()[:16]
        except Exception as _e:
            CONFIG[f"{_key}_sha"] = "unknown"
            # DDP is not initialised yet, so use torchrun's RANK variable.
            if int(os.environ.get("RANK", 0)) == 0:
                print(f"  [provenance] WARNING: could not hash {_path} ({_e}) — the "
                      f"checkpoint will not record which normalisation it was trained with.")
    if args.weight_decay        is not None: CONFIG["weight_decay"]        = args.weight_decay
    if args.drop_path_rate      is not None: CONFIG["drop_path_rate"]      = args.drop_path_rate
    if args.early_stop_patience is not None: CONFIG["early_stop_patience"] = args.early_stop_patience
    if args.lr_patience         is not None: CONFIG["lr_patience"]         = args.lr_patience
    if args.train_days_per_station is not None: CONFIG["train_days_per_station"] = args.train_days_per_station
    if args.val_days_per_station   is not None: CONFIG["val_days_per_station"]   = args.val_days_per_station
    if args.warmup_steps        is not None: CONFIG["warmup_steps"]        = args.warmup_steps
    if args.save_every_epoch: CONFIG["save_every_epoch"] = True
    if args.huber_delta         is not None: CONFIG["huber_delta"]         = args.huber_delta
    if args.lambda_range        is not None: CONFIG["lambda_range"]        = args.lambda_range
    if args.sm_range_lo         is not None: CONFIG["sm_range_lo"]         = args.sm_range_lo
    if args.sm_range_hi         is not None: CONFIG["sm_range_hi"]         = args.sm_range_hi
    if args.log_every           is not None: CONFIG["log_every"]           = args.log_every
    if args.select_metric       is not None: CONFIG["select_metric"]       = args.select_metric
    if args.no_input_grad_diag:              CONFIG["input_grad_diag"]     = False

    # sigma_ST scales the thermal residual. Stored in CONFIG, hence in every checkpoint.
    with open(CONFIG["lst_stats"]) as _f:
        CONFIG["sigma_st"] = float(json.load(_f)["sigma_ST"])

    is_ddp = "LOCAL_RANK" in os.environ
    if is_ddp:
        local_rank, rank, world_size = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = (rank == 0)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    set_seed(CONFIG["seed"] + rank)
    if is_main:
        print(f"Device: {device}  |  world_size: {world_size}")

    # One checkpoint subdirectory per run
    ckpt_dir = Path(CONFIG["checkpoint_dir"]) / CONFIG["run_name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────
    if is_main:
        print("Building datasets...")
    common_kwargs = dict(
        splits_csv       = CONFIG["splits_csv"],
        era5_stats_path  = CONFIG["era5_stats"],
        years            = CONFIG["years"],
        category_filter  = CONFIG["category_filter"],
    )
    # Val gets a fifth of the --max-stations cap.
    val_max_stations = max(1, args.max_stations // 5) if args.max_stations is not None else None
    # file_system sharing avoids running out of file descriptors. Set before workers start.
    torch.multiprocessing.set_sharing_strategy("file_system")

    # With the thermal term on, require LST targets in the training data.
    _lam_on = str(CONFIG["lambda_lst"]) == "auto" or float(CONFIG["lambda_lst"]) != 0.0
    train_dataset = SoilMoistureDataset(**common_kwargs, split_filter=["train"], training=True,
                                         max_stations=args.max_stations, require_lst=_lam_on,
                                         era5_dropout=CONFIG["era5_dropout"],
                                         sif_twsa_dropout=CONFIG["sif_twsa_dropout"],
                                         coarse_dropout=CONFIG["coarse_dropout"],
                                         static_dropout=CONFIG.get("static_dropout", 0.0),
                                         coarse_dropout_mode=CONFIG.get("coarse_dropout_mode", "all"),
                                         fine_group_dropout=CONFIG.get("fine_group_dropout", 0.0),
                                         withhold=CONFIG.get("withhold", []))
    # Thermal level target scale, from training samples only. Always computed so all runs
    # report the same val level metrics.
    CONFIG["dT_mu"], CONFIG["dT_sd"], _n_dT = train_dataset.lst_dT_stats()
    if is_main:
        print(f"  thermal level dT = LST_tile - t2m_mean over train: mean {CONFIG['dT_mu']:.3f} K, "
              f"sd {CONFIG['dT_sd']:.3f} K, n {_n_dT}")
    _dT_on = CONFIG["lst_level_weight"] > 0 or CONFIG["lst_target"] == "dT_pixel"
    if _dT_on and _lam_on and not (_n_dT > 100 and CONFIG["dT_sd"] > 0):
        raise RuntimeError(f"dT target on (level weight {CONFIG['lst_level_weight']}, target "
                           f"{CONFIG['lst_target']}) but only {_n_dT} "
                           f"training samples carry a dT target (sd {CONFIG['dT_sd']})")
    if not (CONFIG["dT_sd"] > 0):
        CONFIG["dT_sd"] = 1.0                    # val metric scale only, no level target
    # Thermal head units. "sigma": output x sigma_ST = K. "K": output is K, with the same
    # Huber knees expressed in K.
    if CONFIG["lst_units"] == "K":
        CONFIG["lst_sig_eff"], CONFIG["lst_pat_delta"] = 1.0, CONFIG["sigma_st"]
        CONFIG["lst_lvl_scale"], CONFIG["lst_lvl_delta"] = 1.0, CONFIG["dT_sd"]
    else:
        CONFIG["lst_sig_eff"], CONFIG["lst_pat_delta"] = CONFIG["sigma_st"], CONFIG["lst_delta"]
        CONFIG["lst_lvl_scale"], CONFIG["lst_lvl_delta"] = CONFIG["dT_sd"], 1.0
    CONFIG["dT_bias_init"] = CONFIG["dT_mu"]
    if CONFIG["lst_target"] == "dT_pixel":
        # Knee and head bias come from the full training set (csvs/lst_dT_stats.json),
        # not from the stations loaded in this run. The file is required.
        with open(CONFIG["lst_dT_stats"]) as _f:
            _ds = json.load(_f)
        CONFIG["dT_pixel_mean"], CONFIG["dT_pixel_sd"] = (float(_ds["dT_pixel_mean"]),
                                                          float(_ds["dT_pixel_sd"]))
        CONFIG["lst_lvl_delta"] = CONFIG["dT_pixel_sd"]          # Huber knee c, K
        CONFIG["dT_bias_init"]  = CONFIG["dT_pixel_mean"]
        if is_main:
            print(f"  dT_pixel (frozen, {Path(CONFIG['lst_dT_stats']).name}): knee c = "
                  f"{CONFIG['dT_pixel_sd']:.3f} K, head bias = {CONFIG['dT_pixel_mean']:.3f} K")
    if CONFIG["train_days_per_station"]:
        train_sampler = StationBalancedSampler(train_dataset, CONFIG["train_days_per_station"],
                                               num_replicas=world_size, rank=rank, seed=CONFIG["seed"])
    else:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                            shuffle=True, drop_last=True) if is_ddp else None

    # Val dataset on all ranks, split by the sampler. Wrapped in IndexedDataset so padded
    # duplicates can be dropped.
    val_dataset = IndexedDataset(
        SoilMoistureDataset(**common_kwargs, split_filter=["val"], training=False,
                            max_stations=val_max_stations,
                            withhold=CONFIG.get("withhold", [])))
    if CONFIG["val_days_per_station"]:
        val_sampler = FixedSubsetDistributedSampler(val_dataset, CONFIG["val_days_per_station"],
                                                    num_replicas=world_size, rank=rank)
    else:
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank,
                                          shuffle=False, drop_last=False) if is_ddp else None
    if is_main:
        print(f"  samplers: train {len(train_sampler) if train_sampler is not None else len(train_dataset)}"
              f"/rank per epoch ({CONFIG['train_days_per_station'] or 'all'} d/station), "
              f"val {len(val_sampler) if val_sampler is not None else len(val_dataset)}/rank "
              f"({CONFIG['val_days_per_station'] or 'all'} d/station, fixed)")

    # Every station in the split must load (not checked with --max-stations).
    if args.max_stations is None:
        for _name, _ds in (("train", train_dataset), ("val", val_dataset.ds)):
            _sk = getattr(_ds, "station_skips", None)
            if _sk is None:
                raise RuntimeError(f"{_name} dataset has no station_skips; cannot verify admission")
            if _sk:
                raise RuntimeError(f"{_name} dropped stations the split assigns: {_sk}. "
                                   f"Fix the data or demote them in station_splits.csv; do not train around it.")

    # The startup checks below draw random numbers. Save and restore the RNG state so they
    # do not change initialisation or loader seeds.
    _rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())

    # Static dropout check (rank 0): drop rate per static group, and that the fine DEM/LULC
    # are withheld exactly when the trunk group is.
    if is_main and CONFIG.get("static_dropout", 0.0) > 0:
        _n, _drop, _untied = 64, {"dem": 0, "lulc": 0, "soil": 0}, 0
        for _i in random.sample(range(len(train_dataset)), min(_n, len(train_dataset))):
            _s = train_dataset[_i]
            for _g in _drop:
                _drop[_g] += int(not bool(_s[f"{_g}_valid"]))
            _dem_off  = not bool(_s["dem_valid"])
            _lulc_off = not bool(_s["lulc_valid"])
            _untied += int(_dem_off and bool(_s["fine"][17:19].any()))
            _untied += int(_lulc_off and bool((_s["lulc"] != 10).any()))
        print(f"  [static-dropout check] p={CONFIG['static_dropout']}  withheld over {_n} train "
              f"samples: " + "  ".join(f"{g}={c / _n:.2f}" for g, c in _drop.items()) +
              f"  untied fine/trunk={_untied} (must be 0)")

    # Group dropout check (rank 0): withheld fraction per input group, and that each
    # withheld group is absent from the sample (including the anchor).
    if is_main and (CONFIG.get("coarse_dropout_mode", "all") == "per_sensor"
                    or CONFIG.get("fine_group_dropout", 0.0) > 0):
        _players = ("era5", "s2", "s1", "fine", "dem", "lulc", "soil", "sif", "twsa")
        _n, _cnt, _both, _bad = 200, dict.fromkeys(_players, 0), 0, []
        for _i in random.sample(range(len(train_dataset)), min(_n, len(train_dataset))):
            _s = train_dataset[_i]
            _d = train_dataset._last_drops
            for _g in _players:
                _cnt[_g] += int(bool(_d.get(_g, False)))
            _both += int(bool(_d.get("s2")) and bool(_d.get("s1")))
            _found, _orb = bool(_s["anchor_found"]), int(_s["anchor_orbit"])
            if _d.get("s2") and (bool(_s["s2_valid"].any()) or (_found and _orb == 0)):
                _bad.append((_i, "s2 withheld but S2 history/anchor present"))
            if _d.get("s1") and (bool(_s["s1_valid"].any()) or (_found and _orb in (1, 2))):
                _bad.append((_i, "s1 withheld but S1 history/anchor present"))
            if _d.get("fine") and bool(_s["fine"][0:17].any()):
                _bad.append((_i, "fine withheld but fine S2/S1 channels nonzero"))
        _m = min(_n, len(train_dataset))
        print(f"  [shap-ready check] withheld over {_m} train samples: "
              + "  ".join(f"{g}={c / _m:.2f}" for g, c in _cnt.items())
              + f"  s2&s1={_both / _m:.2f}  violations={len(_bad)} (must be 0)")
        if _bad:
            raise RuntimeError(f"dropout check failed: {_bad[:5]}")

    # Withhold check (rank 0): every withheld group is absent in train and val samples.
    # Skipped when nothing is withheld.
    if is_main and CONFIG.get("withhold"):
        from dataset import withheld_violations
        # Save and restore RNG state so this check does not change the run.
        _rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        _wbad = []
        for _name, _dsx in (("train", train_dataset), ("val", val_dataset.ds)):
            for _i in random.sample(range(len(_dsx)), min(100, len(_dsx))):
                _v = withheld_violations(_dsx[_i], CONFIG["withhold"])
                if _v:
                    _wbad.append((_name, _i, _v))
        print(f"  [withhold check] {CONFIG['withhold']} over <=100 train + <=100 val samples: "
              f"violations={len(_wbad)} (must be 0)")
        random.setstate(_rng[0]); np.random.set_state(_rng[1]); torch.set_rng_state(_rng[2])
        if _rng[3] is not None:
            torch.cuda.set_rng_state_all(_rng[3])
        if _wbad:
            raise RuntimeError(f"withhold check failed: {_wbad[:5]}")

    # Natural-absence probe (rank 0): q = fraction of train samples where a whole input group
    # is missing in the data, over samples not hit by training dropout.
    # Suggested dropout: p = (0.5 - q) / (1 - q), clipped to [0.3, 0.5].
    if is_main and CONFIG.get("absence_probe", False):
        _q_players = ("era5", "sat", "s2", "s1", "fine_s2", "fine_s1", "sif", "twsa")
        _qn, _qabs, _qkept = 200, dict.fromkeys(_q_players, 0), dict.fromkeys(_q_players, 0)
        for _i in random.sample(range(len(train_dataset)), min(_qn, len(train_dataset))):
            _s = train_dataset[_i]
            _d = train_dataset._last_drops
            _s2_none = not bool(_s["s2_valid"].any())
            _s1_none = not bool(_s["s1_valid"].any())
            _absent = {
                "era5":    not bool((_s["era5_doys"] > 0).any()),
                "sat":     _s2_none and _s1_none and not bool(_s["anchor_found"]),
                "s2":      _s2_none,
                "s1":      _s1_none,
                "fine_s2": not bool(_s["fine"][10].any()),     # fine s2_valid channel
                "fine_s1": not bool(_s["fine"][14].any()),     # fine s1_valid channel
                "sif":     not bool(_s["sif_valid"].any()),
                "twsa":    not bool(_s["twsa_valid"].any()),
            }
            _dropped = {
                "era5": _d.get("era5", False), "sat": _d.get("s2", False) or _d.get("s1", False),
                "s2": _d.get("s2", False), "s1": _d.get("s1", False),
                "fine_s2": _d.get("fine", False), "fine_s1": _d.get("fine", False),
                "sif": _d.get("sif", False), "twsa": _d.get("twsa", False),
            }
            for _g in _q_players:
                if not _dropped[_g]:
                    _qkept[_g] += 1
                    _qabs[_g] += int(_absent[_g])
        print("  [natural absence q] " + "  ".join(
            f"{g}={_qabs[g] / _qkept[g]:.3f}(n={_qkept[g]})" if _qkept[g] else f"{g}=n/a"
            for g in _q_players) + "  (statics: present by construction)")

    random.setstate(_rng_state[0]); np.random.set_state(_rng_state[1]); torch.set_rng_state(_rng_state[2])

    # Freeze Python objects before workers fork, so GC does not copy shared pages in
    # every worker.
    gc.freeze()

    train_loader = DataLoader(
        train_dataset,
        batch_size         = CONFIG["batch_size"],
        shuffle            = (train_sampler is None),
        sampler            = train_sampler,
        num_workers        = CONFIG["num_workers"],
        pin_memory         = True,
        drop_last          = True,
        worker_init_fn     = worker_init_fn,
        persistent_workers = True,    # no worker respawn at each epoch
        prefetch_factor    = CONFIG["prefetch_factor"] if CONFIG["num_workers"] > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size         = CONFIG["batch_size"],
        shuffle            = False,
        sampler            = val_sampler,
        num_workers        = CONFIG.get("val_num_workers", 2),
        pin_memory         = True,
        worker_init_fn     = worker_init_fn,
        persistent_workers = CONFIG.get("val_num_workers", 2) > 0,
        prefetch_factor    = CONFIG["prefetch_factor"] if CONFIG.get("val_num_workers", 2) > 0 else None,
    )

    # ── Head bias initialisation ──────────────────────────────────────
    # Start each depth head's bias at the training-set label mean, so the first steps are
    # not spent learning the offset. Required, no fallback to zero.
    driver_stats_path = Path(CONFIG["driver_stats"])
    if not driver_stats_path.exists():
        raise FileNotFoundError(
            f"{driver_stats_path} not found. It is shipped in csvs/ "
            f"and carries both the SIF/TWSA/soil normalisation dataset.py needs and the "
            f"per-depth label_mean used here for head bias init. Use the shipped "
            f"file (train split, {CONFIG['years'][0]}-"
            f"{CONFIG['years'][-1]})."
        )
    with open(driver_stats_path) as _f:
        _driver_stats = json.load(_f)
    _label_mean = _driver_stats.get("label_mean")
    if not isinstance(_label_mean, dict):
        raise KeyError(
            f"{driver_stats_path} has no 'label_mean' object — it was written by an older "
            f"driver-statistics script. Use the shipped csvs/driver_stats.json."
        )
    _missing = [d for d in SM_DEPTHS if d not in _label_mean]
    if _missing:
        raise KeyError(
            f"{driver_stats_path}['label_mean'] is missing depth(s) {_missing}; "
            f"SM_DEPTHS = {SM_DEPTHS}. Use the shipped csvs/driver_stats.json."
        )
    head_bias_init = [float(_label_mean[d]) for d in SM_DEPTHS]   # SM_DEPTHS order

    # ── Fixed per-depth loss weights ──────────────────────────────────
    # Constant per-depth weights, from label counts in driver_stats.json. If absent, they are
    # derived from epoch 1's counts (epoch 1 runs unweighted), saved to depth_weights.json
    # and stored in the checkpoint.
    depth_weights_list = None
    _label_count = _driver_stats.get("label_count") or _driver_stats.get("label_n")
    if isinstance(_label_count, dict) and all(d in _label_count for d in SM_DEPTHS):
        depth_weights_list = _inverse_frequency_weights(
            [float(_label_count[d]) for d in SM_DEPTHS])

    # ── Model ─────────────────────────────────────────────────────────
    if is_main:
        print("Building model...")
        print(f"  head_bias_init (from {driver_stats_path.name}): " +
              "  ".join(f"{d}={b:.4f}" for d, b in zip(SM_DEPTHS, head_bias_init)))
    model = SoilMoistureModel(
        n_depths         = CONFIG["n_depths"],
        d_model          = CONFIG["d_model"],
        n_heads          = CONFIG["n_heads"],
        n_layers         = CONFIG["n_layers"],
        drop_path_rate   = CONFIG.get("drop_path_rate", 0.1),
        head_bias_init   = head_bias_init,
        fine_skips       = CONFIG["fine_skips"],
        modality_dropout = CONFIG["modality_dropout"],
        fine_inputs      = CONFIG["fine_inputs"],
        skip_zero_init   = CONFIG.get("skip_zero_init", True),
    ).to(device)
    if ((CONFIG["lst_level_weight"] > 0 or CONFIG["lst_target"] == "dT_pixel")
            and math.isfinite(CONFIG["dT_bias_init"])):
        # head_lst predicts (LST - t2m) per cell. Start its bias at the training mean.
        with torch.no_grad():
            model.decoder.head_lst.bias.fill_(CONFIG["dT_bias_init"] / CONFIG["lst_sig_eff"])
    lam = LambdaLST(CONFIG["lambda_lst"], every=CONFIG["lambda_every"],
                    hold_steps=CONFIG["warmup_steps"], clamp=CONFIG["lambda_clamp"],
                    frac=CONFIG["lambda_frac"],
                    beta=CONFIG["lambda_ema"])

    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    raw_model = model.module if is_ddp else model
    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if is_main:
        print(f"Trainable parameters: {n_params:,}  (fine encoder "
              f"{sum(p.numel() for p in raw_model.fine_encoder.parameters()):,})")
        # Print the main config so the job log is self-contained.
        _echo = ["run_name", "fine_skips", "fine_inputs", "skip_zero_init", "modality_dropout", "lambda_lst", "sigma_st",
                 "per_depth_loss", "lr", "warmup_steps", "huber_delta", "lambda_range", "sm_range_lo", "sm_range_hi", "lst_delta",
                 "lst_target", "era5_dropout", "sif_twsa_dropout", "coarse_dropout", "static_dropout", "coarse_dropout_mode", "fine_group_dropout", "withhold", "lambda_frac", "lst_level_weight", "lst_units", "dT_mu", "dT_sd", "lst_pat_delta", "lst_lvl_delta", "dT_bias_init",
                 "batch_size", "weight_decay", "drop_path_rate",
                 "n_layers", "early_stop_patience", "lr_patience",
                 "select_metric", "input_grad_diag", "save_every_epoch", "git_sha",
                 "era5_stats_sha", "driver_stats_sha", "fine_stats_sha", "lst_stats_sha", "lst_dT_stats_sha"]
        print("CONFIG: " + "  ".join(f"{k}={CONFIG.get(k)}" for k in _echo))

    # ── Optimiser ─────────────────────────────────────────────────────
    decay_params, no_decay_params = _split_param_groups(model, raw_model)
    if is_main:
        print(f"Optimiser groups: {len(decay_params)} decayed, "
              f"{len(no_decay_params)} not decayed (norms, biases, depth_tokens, "
              f"all nn.Embedding)")
    optimizer = AdamW(
        [{"params": decay_params},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr           = CONFIG["lr"],
        weight_decay = CONFIG["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min",
        factor   = CONFIG["lr_factor"],
        patience = CONFIG["lr_patience"],
    )
    # Warmup on top of the plateau scheduler. Built before resume so its base lr can be
    # re-synced from the checkpoint.
    warmup = WarmupPlateauLR(optimizer, CONFIG["warmup_steps"])

    # ── Resume from checkpoint (automatic if last.pt exists) ──────────
    start_epoch       = 1
    best_val_loss     = float("inf")
    no_improve_count  = 0
    wandb_run_id      = None
    val_pending_epoch = None   # epoch whose training is done but val crashed last time
    saved_train_loss  = None
    saved_train_tv    = None
    global_step       = 0      # optimizer steps since the run began, drives warmup
    # Depth weights saved by an earlier launch of this run, if any.
    _dw_path = ckpt_dir / "depth_weights.json"
    if depth_weights_list is None and _dw_path.exists():
        try:
            depth_weights_list = json.loads(_dw_path.read_text())["weights"]
        except Exception as e:
            print(f"  [depth-weights] ignoring unreadable {_dw_path} ({e})")
    # Name of the selection metric, stored in each checkpoint and checked on resume.
    SELECTION_METRIC  = ("val_ubrmse_depth_mean" if CONFIG["select_metric"] == "ubrmse"
                         else "val_huber_pooled")

    ckpt_last = ckpt_dir / "last.pt"
    if ckpt_last.exists():
        if is_main:
            print(f"Checkpoint found — resuming from {ckpt_last}")
        ckpt = torch.load(ckpt_last, map_location=device, weights_only=False)
        # Thermal target, head units and fine inputs must match the checkpoint.
        _cc = ckpt.get("config", {}) or {}
        for _k, _dflt in (("lst_target", "pattern"), ("lst_units", "sigma"),
                          ("fine_inputs", "bands")):
            if _cc.get(_k, _dflt) != CONFIG[_k]:
                raise RuntimeError(f"resume mismatch: checkpoint {_k}={_cc.get(_k, _dflt)!r}, "
                                   f"this run {_k}={CONFIG[_k]!r}. Use a new --run-name.")
        # The withheld input groups must match too.
        if list(_cc.get("withhold", []) or []) != list(CONFIG.get("withhold", [])):
            raise RuntimeError(f"resume mismatch: checkpoint withhold={_cc.get('withhold', [])!r}, "
                               f"this run withhold={CONFIG.get('withhold', [])!r}. Use a new --run-name.")
        try:
            raw_model.load_state_dict(ckpt["model"])
        except RuntimeError as e:
            raise RuntimeError(
                f"Checkpoint key mismatch — architecture likely changed. "
                f"Delete {ckpt_last} to start fresh.\nOriginal error: {e}"
            ) from None
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError as e:
            # Parameter groups changed size. Keep the loaded weights and continue with
            # fresh Adam moments.
            if is_main:
                print(f"  [resume] optimizer state incompatible — continuing with fresh "
                      f"Adam moments (weights loaded fine). Reason: {e}")
        scheduler.load_state_dict(ckpt["scheduler"])

        # Loading the optimizer and scheduler restores their saved settings. Re-apply only
        # the CLI flags passed explicitly, so a decayed lr is otherwise kept.
        if args.lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = CONFIG["lr"]
        if args.weight_decay is not None:
            optimizer.param_groups[0]["weight_decay"] = CONFIG["weight_decay"]  # group 1 stays 0.0
        if args.lr_patience is not None:
            scheduler.patience = CONFIG["lr_patience"]
        # Adopt the restored lr as the warmup base.
        warmup.sync_base_from_optimizer()
        if is_main:
            print(f"  [resume] lr={optimizer.param_groups[0]['lr']:.3e}  "
                  f"wd={optimizer.param_groups[0]['weight_decay']}  "
                  f"lr_patience={scheduler.patience}  "
                  f"(explicit CLI flags re-applied; others kept from checkpoint)")
        best_val_loss    = ckpt["best_val_loss"]
        no_improve_count = ckpt["no_improve_count"]
        wandb_run_id     = ckpt.get("wandb_run_id")

        # If the checkpoint used a different selection metric, its best_val_loss is not
        # comparable, so reset it and the early-stopping counter.
        _ckpt_metric = ckpt.get("selection_metric")
        if _ckpt_metric != SELECTION_METRIC:
            if is_main:
                print(f"  [resume] WARNING: checkpoint selected on "
                      f"'{_ckpt_metric or 'val_loss (mean-of-batch-means)'}' but "
                      f"this run selects on '{SELECTION_METRIC}'. The two are not "
                      f"comparable, so best_val_loss and no_improve_count are RESET. "
                      f"best.pt on disk is from the old criterion until the next "
                      f"improvement overwrites it.")
            best_val_loss    = float("inf")
            no_improve_count = 0

        # Reuse the saved depth weights and lambda state.
        if ckpt.get("depth_weights") is not None:
            depth_weights_list = list(ckpt["depth_weights"])
        lam.load_state_dict(ckpt.get("lambda_lst"))

        # Restore each rank's RNG state before the loaders start their workers.
        _restore_rng_state(ckpt.get("rng"), rank, is_main)

        # Global optimizer step for warmup. If missing, estimate it from the epoch count.
        global_step = ckpt.get("global_step")
        if global_step is None:
            global_step = max(0, (ckpt["epoch"] - 1)) * len(train_loader)
            if is_main:
                print(f"  [resume] checkpoint predates global_step — estimating "
                      f"{global_step} from epoch {ckpt['epoch']} x {len(train_loader)} "
                      f"batches (warmup is {CONFIG['warmup_steps']} steps, so this only "
                      f"matters if the run died inside the first epoch)")

        if ckpt.get("val_pending"):
            # Training finished but validation did not: run validation only
            start_epoch       = ckpt["epoch"]
            val_pending_epoch = ckpt["epoch"]
            saved_train_loss  = ckpt.get("train_loss")
            saved_train_tv    = ckpt.get("train_tv")
            if is_main:
                print(f"  Resuming epoch {start_epoch} — training done, validation pending")
        else:
            start_epoch = ckpt["epoch"] + 1
            if is_main:
                print(f"  Resuming from epoch {start_epoch}  "
                      f"best_val_loss={best_val_loss:.4f}  no_improve={no_improve_count}")
    else:
        if is_main:
            print("No checkpoint found — starting fresh")

    # ── Mid-epoch checkpoint ──────────────────────────────────────────
    # Resume from the last mid-epoch save instead of repeating the whole epoch.
    skip_batches = 0
    mid_ckpt_path = ckpt_dir / "mid_epoch.pt"
    if mid_ckpt_path.exists() and not val_pending_epoch:
        mc = torch.load(mid_ckpt_path, map_location=device, weights_only=False)
        if mc.get("epoch") == start_epoch:
            raw_model.load_state_dict(mc["model"])
            _lr_before = [pg["lr"] for pg in optimizer.param_groups]
            try:
                optimizer.load_state_dict(mc["optimizer"])
            except ValueError as e:
                if is_main:
                    print(f"  [mid-epoch] optimizer state incompatible — fresh Adam "
                          f"moments. Reason: {e}")
            # mid_epoch.pt has no scheduler state, so keep the lr set by the resume above.
            for pg, lr in zip(optimizer.param_groups, _lr_before):
                pg["lr"] = lr
            warmup.sync_base_from_optimizer()
            skip_batches = mc.get("batches_done", 0)
            lam.load_state_dict(mc.get("lambda_lst"))
            # The mid-epoch checkpoint is more recent for step count and RNG state.
            if mc.get("global_step") is not None:
                global_step = mc["global_step"]
            _restore_rng_state(mc.get("rng"), rank, is_main)
            if is_main:
                print(f"  Mid-epoch checkpoint: epoch {start_epoch}, "
                      f"resuming from batch {skip_batches + 1}, lr={_lr_before[0]:.3e}, "
                      f"global_step={global_step}")

    if is_ddp:
        dist.barrier()

    # ── Eval-only fine-path ablation (before W&B and training, writes nothing) ──
    if args.eval_fine_ablation:
        _dw = (torch.tensor(depth_weights_list, device=device, dtype=torch.float32)
               if (CONFIG["per_depth_loss"] and depth_weights_list) else None)
        run_fine_ablation(raw_model, val_loader, device, world_size, rank, is_main, _dw,
                          ckpt_dir / args.eval_ckpt)
        if is_ddp:
            dist.barrier()
            dist.destroy_process_group()
        return

    # ── W&B ───────────────────────────────────────────────────────────
    use_wandb = False
    # Off unless WANDB_MODE=online is set, so a batch job never waits for a login.
    os.environ.setdefault("WANDB_MODE", "disabled")
    if is_main:
        try:
            import wandb
            wandb.init(
                project  = CONFIG["wandb_project"],
                name     = CONFIG["run_name"],
                id       = wandb_run_id,
                resume   = "allow",
                config   = {k: v for k, v in CONFIG.items()
                            if not k.endswith("_dir") and not k.endswith("_csv")
                            and not k.endswith("_stats") and k != "wandb_project"},
            )
            use_wandb = True
        except Exception as e:
            print(f"W&B disabled: {e}")

    # Device tensor form, rebuilt whenever depth_weights_list changes.
    depth_weights = (torch.tensor(depth_weights_list, device=device, dtype=torch.float32)
                     if (CONFIG["per_depth_loss"] and depth_weights_list) else None)
    if is_main:
        if not CONFIG["per_depth_loss"]:
            print("Per-depth loss OFF — depth_weights unused (pooled Huber).")
        elif depth_weights_list:
            print("Per-depth loss weights (fixed, inverse-frequency, mean 1): " +
                  "  ".join(f"{d}={w:.3f}" for d, w in zip(SM_DEPTHS, depth_weights_list)))
        else:
            print("Per-depth loss ON but no weight vector yet — epoch 1 runs UNWEIGHTED "
                  "(equivalent to pooled Huber); the weights are frozen from epoch 1's "
                  "observation counts and used from epoch 2 on. Epoch 1's loss is "
                  "therefore not comparable with epoch 2's.")

    # ── Memory snapshot (before first epoch) ─────────────────────────
    _log_mem_snapshot("job_start", device, is_main)

    # ── Training loop ─────────────────────────────────────────────────
    for epoch in range(start_epoch, CONFIG["max_epochs"] + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        torch.cuda.reset_peak_memory_stats(device)
        _log_mem_snapshot(f"epoch_{epoch:03d}_start", device, is_main)

        if epoch == val_pending_epoch:
            # Training for this epoch is already done: reuse the saved metrics and set empty
            # per-depth vectors for the logging below.
            train_loss = saved_train_loss or 0.0
            train_tv   = saved_train_tv   or 0.0
            data_time = compute_time = 0.0
            train_depth_sum = torch.zeros(len(SM_DEPTHS), device=device)
            train_depth_cnt = torch.zeros(len(SM_DEPTHS), device=device)
            train_stats     = {}
        else:
            # Mid-epoch checkpoint callback. Runs on every rank (the RNG gather is a
            # collective), only rank 0 writes.
            def _save_mid_ckpt(batches_done, gstep):
                rng = _gather_rng_states(is_ddp, world_size)
                if not is_main:
                    return
                _fsync_save({
                    "epoch"       : epoch,
                    "model"       : raw_model.state_dict(),
                    "optimizer"   : optimizer.state_dict(),
                    "batches_done": batches_done,
                    "global_step" : gstep,
                    "rng"         : rng,
                    "best_val_loss"   : best_val_loss,
                    "no_improve_count": no_improve_count,
                    "selection_metric": SELECTION_METRIC,
                    "depth_weights"   : depth_weights_list,
                    "lambda_lst"      : lam.state_dict(),
                    "config"          : CONFIG,
                    "wandb_run_id"    : wandb.run.id if use_wandb else None,
                }, mid_ckpt_path)

            _skip = skip_batches if epoch == start_epoch else 0
            if _skip > 0:
                if rank == 0:
                    print(f"  [mid-epoch resume] fast-forwarding to batch {_skip + 1} (zero IO)...")
                _loader = make_resume_loader(train_loader, _skip, epoch)
            else:
                _loader = train_loader

            try:
                (train_loss, train_tv, data_time, compute_time,
                 train_depth_sum, train_depth_cnt, global_step,
                 train_stats) = train_one_epoch(
                    model, _loader, optimizer, device, CONFIG["grad_clip"],
                    per_depth=CONFIG["per_depth_loss"],
                    max_batches=args.max_train_batches, debug_nan=args.debug_nan,
                    skip_batches = _skip,
                    mid_ckpt_every = 100,   # an epoch is about 200 steps
                    mid_ckpt_fn    = _save_mid_ckpt,
                    huber_delta    = CONFIG["huber_delta"],
                    depth_weights  = depth_weights,
                    global_step    = global_step,
                    warmup         = warmup,
                    is_main        = is_main,
                    log_every      = CONFIG["log_every"],
                    ddp_active     = is_ddp,
                    preempt_check_every = CONFIG["preempt_check_every"],
                    use_wandb      = use_wandb,
                    lam            = lam,
                    sigma_st       = CONFIG["lst_sig_eff"],
                    lst_delta      = CONFIG["lst_pat_delta"],
                    lst_level_weight = CONFIG["lst_level_weight"],
                    dT_sd          = CONFIG["lst_lvl_scale"],
                    lvl_delta      = CONFIG["lst_lvl_delta"],
                    lst_target     = CONFIG["lst_target"],
                    lambda_range   = CONFIG["lambda_range"],
                    sm_range       = (CONFIG["sm_range_lo"], CONFIG["sm_range_hi"]),
                )
            except _Preempted:
                # All ranks stop on the same batch after the checkpoint is saved.
                # destroy_process_group is best effort, since a peer may have exited.
                print(f"[preempt] rank {rank}: SIGTERM — checkpoint saved, exiting for requeue")
                if is_ddp:
                    try:
                        dist.destroy_process_group()
                    except Exception as e:
                        print(f"[preempt] rank {rank}: destroy_process_group: {e}")
                raise SystemExit(0)
            _log_mem_snapshot(f"epoch_{epoch:03d}_post_train", device, is_main)

            # Save a checkpoint before validation, so a val crash does not lose the epoch.
            # Reset lr to its un-warmed base first, so a resume does not adopt a warmup lr.
            warmup.before_plateau_step()
            _rng_states = _gather_rng_states(is_ddp, world_size)
            if is_main:
                _fsync_save({
                    "epoch"           : epoch,
                    "model"           : raw_model.state_dict(),
                    "optimizer"       : optimizer.state_dict(),
                    "scheduler"       : scheduler.state_dict(),
                    "train_loss"      : train_loss,
                    "train_tv"        : train_tv,
                    "val_loss"        : float("inf"),
                    "best_val_loss"   : best_val_loss,
                    "no_improve_count": no_improve_count,
                    "selection_metric": SELECTION_METRIC,
                    "depth_weights"   : depth_weights_list,
                    "lambda_lst"      : lam.state_dict(),
                    "global_step"     : global_step,
                    "rng"             : _rng_states,
                    "config"          : CONFIG,
                    "wandb_run_id"    : wandb.run.id if use_wandb else None,
                    "val_pending"     : True,
                }, ckpt_last)

        # All ranks evaluate their shard. Losses are all-reduced, predictions gathered to rank 0.
        val_diag = {}
        val_loss, metrics, per_station, val_depth_sum, val_depth_cnt = evaluate(
            model if not is_ddp else model.module,
            val_loader, device,
            world_size=world_size, rank=rank,
            max_batches=args.max_val_batches,
            per_depth=CONFIG["per_depth_loss"],
            huber_delta=CONFIG["huber_delta"],
            depth_weights=depth_weights,
            diag_out=val_diag,
            sigma_st=CONFIG["lst_sig_eff"],
            lst_delta=CONFIG["lst_pat_delta"],
            dT_sd=CONFIG["lst_lvl_scale"],
            lvl_delta=CONFIG["lst_lvl_delta"],
            lst_target=CONFIG["lst_target"],
        )

        # ── Fine-path attribution (rank 0, no collectives) ──────────────────────────
        # Input gradients only (DDP not involved). Failures only print a message.
        gr_diag = {}
        if CONFIG["input_grad_diag"] and is_main:
            try:
                gr_diag = input_grad_ratio(raw_model, val_diag.get("_first_batch"),
                                           device, CONFIG["huber_delta"],
                                           depth_weights=depth_weights)
            except Exception as e:
                print(f"  [diag] input-gradient attribution failed: {e}")
                gr_diag = {}
            optimizer.zero_grad(set_to_none=True)   # clear any stray gradients
            raw_model.train()                       # restore the state evaluate() left
        val_diag.pop("_first_batch", None)           # release the held batch's VRAM

        _log_mem_snapshot(f"epoch_{epoch:03d}_post_val", device, is_main)
        # Release cached but unused GPU memory each epoch.
        torch.cuda.empty_cache()
        if is_ddp and epoch != val_pending_epoch:
            # Average train_loss and train_tv on rank 0 (SUM then divide, more portable
            # than ReduceOp.AVG).
            t_loss = torch.tensor(train_loss, device=device)
            t_tv   = torch.tensor(train_tv,   device=device)
            dist.reduce(t_loss, dst=0, op=dist.ReduceOp.SUM)
            dist.reduce(t_tv,   dst=0, op=dist.ReduceOp.SUM)
            t_loss /= world_size
            t_tv   /= world_size
            # Per-depth sums and counts, all-reduced so every rank has them.
            dist.all_reduce(train_depth_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_depth_cnt, op=dist.ReduceOp.SUM)
            # Thermal and range sums, reduced the same way on every rank.
            _lst_t = torch.tensor([train_stats.get("lst_sum", 0.0),
                                   train_stats.get("lst_cells", 0.0),
                                   train_stats.get("lst_level_sum", 0.0),
                                   train_stats.get("lst_level_n", 0.0)], device=device)
            dist.all_reduce(_lst_t, op=dist.ReduceOp.SUM)
            (train_stats["lst_sum"], train_stats["lst_cells"],
             train_stats["lst_level_sum"], train_stats["lst_level_n"]) = _lst_t.tolist()
            _rng_t = torch.tensor([train_stats.get("range_sum", 0.0),
                                   train_stats.get("range_out", 0.0),
                                   train_stats.get("range_all", 0.0),
                                   train_stats.get("range_batches", 0.0)], device=device)
            dist.all_reduce(_rng_t, op=dist.ReduceOp.SUM)
            (train_stats["range_sum"], train_stats["range_out"],
             train_stats["range_all"], train_stats["range_batches"]) = _rng_t.tolist()
            if is_main:
                train_loss = t_loss.item()
                train_tv   = t_tv.item()
        # If no depth weights exist yet, fix them from this epoch's global counts. Done once,
        # then saved to disk and to the checkpoint.
        if (CONFIG["per_depth_loss"] and depth_weights is None
                and epoch != val_pending_epoch and float(train_depth_cnt.sum()) > 0):
            depth_weights_list = _inverse_frequency_weights(train_depth_cnt)
            if depth_weights_list:
                depth_weights = torch.tensor(depth_weights_list, device=device,
                                             dtype=torch.float32)
                if is_main:
                    _dw_path.write_text(json.dumps({
                        "weights": depth_weights_list,
                        "counts" : [float(c) for c in train_depth_cnt.tolist()],
                        "depths" : SM_DEPTHS,
                        "frozen_at_epoch": epoch,
                    }, indent=2))
                    print(f"  [depth-weights] frozen from epoch {epoch} counts "
                          f"{[int(c) for c in train_depth_cnt.tolist()]}: " +
                          "  ".join(f"{d}={w:.3f}"
                                    for d, w in zip(SM_DEPTHS, depth_weights_list)) +
                          f"  -> {_dw_path.name}. In effect from epoch {epoch + 1}.")

        train_depth_loss = _per_depth_mean(train_depth_sum, train_depth_cnt)
        val_depth_loss   = _per_depth_mean(val_depth_sum,   val_depth_cnt)
        train_pooled, train_depth_mean = _loss_aggregates(train_depth_sum, train_depth_cnt)
        val_pooled,   val_depth_mean   = _loss_aggregates(val_depth_sum,   val_depth_cnt)
        # The per-depth Huber sums still include the val padding repeats (at most
        # world_size - 1 samples). The ubRMSE metrics are de-duplicated.

        # ── Selection scalar ─────────────────────────────────────────────────────────
        # Station-mean ubRMSE, or val_pooled (Huber over all observations). val_loss is a
        # mean of batch means and is only logged.
        val_selection = val_pooled
        val_ubrmse_sel = float("nan")
        if CONFIG["select_metric"] == "ubrmse":
            # per_station exists only on rank 0, so compute there and broadcast (float64)
            # so every rank steps the scheduler with the same value.
            _sel_t = torch.tensor(
                [_ubrmse_selection(per_station) if is_main else 0.0],
                device=device, dtype=torch.float64)
            if is_ddp:
                dist.broadcast(_sel_t, src=0)
            val_ubrmse_sel = _sel_t.item()
            if math.isfinite(val_ubrmse_sel):
                val_selection = val_ubrmse_sel
            else:
                # val_pooled is all-reduced, so the fallback is identical on every rank.
                if is_main:
                    print("  [select] WARNING: station-mean ubRMSE is undefined this epoch "
                          "(no station had >=2 val samples at any depth) — falling back to "
                          "val_huber_pooled for selection and scheduling THIS EPOCH ONLY. "
                          "best_val_loss is now comparing two different quantities; treat "
                          "any best.pt written this epoch with suspicion.")
        # Step the plateau scheduler (same value on every rank). Skipped during warmup, so
        # the lr is not reduced before it reaches its full value.
        _in_warmup = global_step < CONFIG["warmup_steps"]
        if not _in_warmup:
            warmup.before_plateau_step()
            scheduler.step(val_selection)
            warmup.after_plateau_step()

        if is_main:
            peak_vram = torch.cuda.max_memory_allocated(device) / 1e9
            gpu_util  = (compute_time / max(data_time + compute_time, 1e-6)) * 100
            # 6 decimals, since the losses are small.
            print(f"\nEpoch {epoch:03d}  |  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
                  f"  data={data_time:.0f}s  compute={compute_time:.0f}s"
                  f"  gpu_util={gpu_util:.0f}%  peak_vram={peak_vram:.1f}GB")
            # Train loss includes training-time dropout, val does not.
            print(f"  {'gap':>8s}  val/train={val_loss / max(train_loss, 1e-12):.2f}x")
            if train_stats:
                # clip_frac near 1 means nearly every step was clipped.
                print(f"  {'grad':>8s}  mean={train_stats['grad_norm_mean']:.4f}"
                      f"  max={train_stats['grad_norm_max']:.4f}"
                      f"  clipped={100 * train_stats['clip_frac']:.0f}% of steps"
                      f"  (clip={CONFIG['grad_clip']})")
            # Loop over SM_DEPTHS so depths without val samples still show their train loss.
            for depth in SM_DEPTHS:
                print(_format_depth_line(depth, train_depth_loss[depth],
                                         val_depth_loss[depth], metrics.get(depth)))
            # pooled is comparable across runs. depth_mean averages the lines above.
            print(f"  {'pooled':>8s}  train={train_pooled:.6f}  val={val_pooled:.6f}"
                  f"   |  depth_mean  train={train_depth_mean:.6f}  val={val_depth_mean:.6f}")
            _tr_lst = (train_stats["lst_sum"] / train_stats["lst_cells"]
                       if train_stats.get("lst_cells") else float("nan"))
            print(f"  {'thermal':>8s}  train_lst={_tr_lst:.4f}"
                  f"  val_lst={val_diag.get('lst_loss', float('nan')):.4f}"
                  f"  (train_lst = the trained thermal loss, target={CONFIG['lst_target']}; "
                  f"val_lst = centred PATTERN Huber -- compare lst_px for dT_pixel; val cells="
                  f"{int(val_diag.get('lst_cells', 0))})"
                  f"  lambda={train_stats.get('lambda_lst', 0.0):.4e}"
                  f"  raw g_sm/g_lst={train_stats.get('lambda_raw_ratio', float('nan')):.4e}"
                  f"  push lst/sm={train_stats.get('lambda_lst', 0.0) / train_stats['lambda_raw_ratio'] if train_stats.get('lambda_raw_ratio', 0.0) and math.isfinite(train_stats['lambda_raw_ratio']) else float('nan'):.2f}"
                  f"   <-- NOT in the selection scalar")
            _rb = train_stats.get("range_batches", 0.0)
            print(f"  {'range':>8s}  train_pen={train_stats.get('range_sum', 0.0) / _rb if _rb else float('nan'):.3e}"
                  f"  out_of_range={train_stats.get('range_out', 0.0) / max(train_stats.get('range_all', 0.0), 1.0):.4%}"
                  f"  of SM map elements outside [{CONFIG['sm_range_lo']}, {CONFIG['sm_range_hi']}]"
                  f"  lambda_range={CONFIG['lambda_range']}   <-- NOT in the selection scalar")
            _lp = val_diag.get("lst_pattern")
            if _lp:
                # Spatial pattern (maps centred per scene). skill = 1 - err^2 / obs^2,
                # 0 = flat map, 1 = perfect.
                print(f"  {'lst_pat':>8s}  r={_lp['r_mean']:.3f}  r>0 in {100 * _lp['r_pos_frac']:.0f}%"
                      f"  RMSE={_lp['rmse_K']:.3f} K vs obs sd {_lp['obs_sd_K']:.3f} K"
                      f"  skill={_lp['skill']:.3f}  (val scenes={int(_lp['n_scenes'])})")
            _ll = val_diag.get("lst_level")
            if _ll and _ll.get("n", 0) >= 2:
                _tr_ll = (train_stats["lst_level_sum"] / train_stats["lst_level_n"]
                          if train_stats.get("lst_level_n") else float("nan"))
                # Tile level, pooled over val scenes, in K. skill is against the val mean.
                print(f"  {'lst_lvl':>8s}  r={_ll['r']:.3f}  RMSE={_ll['rmse_K']:.3f} K"
                      f"  bias={_ll['bias_K']:+.3f} K  skill={_ll['skill']:.3f}"
                      f"  loss train={_tr_ll:.4f} val={_ll['loss']:.4f}"
                      f"  (val scenes={int(_ll['n'])}, weight={CONFIG['lst_level_weight']})")
            _lx = val_diag.get("lst_px")
            if _lx and _lx.get("n", 0) >= 2:
                # Per pixel, LST - t2m_mean in K (the dT_pixel target), pooled over val pixels.
                print(f"  {'lst_px':>8s}  r={_lx['r']:.3f}  RMSE={_lx['rmse_K']:.3f} K"
                      f"  bias={_lx['bias_K']:+.3f} K  skill={_lx['skill']:.3f}"
                      f"  loss val={_lx['loss']:.4f}  (val cells={int(_lx['n'])}, "
                      f"target={CONFIG['lst_target']}, units={CONFIG['lst_units']})")
            print(f"  {'SELECT':>8s}  {SELECTION_METRIC}={val_selection:.6f}  <-- drives "
                  f"best.pt, early stopping and ReduceLROnPlateau."
                  f"   |  val_huber_pooled={val_pooled:.6f}"
                  f"  ubrmse_depth_mean={val_ubrmse_sel:.6f}"
                  f"  val_loss={val_loss:.6f} (mean-of-batch-means, batch-composition "
                  f"dependent — logged for continuity only)")
            # Within-station skill (near 0 for a model that only learns each station's mean).
            _wl = []
            for depth in SM_DEPTHS:
                m = metrics.get(depth)
                if not m:
                    continue
                _wl.append(f"{depth}: r={m['r_within']:.3f}/{m['r_station_mean']:.3f}"
                           f"  R2={m['R2_within']:.3f}/{m['R2_station_mean']:.3f}"
                           f"  anomRMSE={m['anomRMSE']:.4f}  (n_st={m['n_stations_scored']})")
            if _wl:
                print("  within-station  [pooled/station-mean]")
                for _line in _wl:
                    print(f"    {_line}")

            # Per-station ubRMSE for all depths, sorted by surface ubRMSE
            surface_depth = SM_DEPTHS[0]
            if per_station and surface_depth in next(iter(per_station.values()), {}):
                ranked = sorted(
                    per_station.items(),
                    key=lambda x: x[1].get(surface_depth, {}).get("ubRMSE", 0.0),
                    reverse=True,
                )
                # header
                depth_header = "  ".join(f"{d:>8s}" for d in SM_DEPTHS)
                print(f"\n  Per-station ubRMSE  [{depth_header}]")
                for depth in SM_DEPTHS:
                    ubs = [v[depth]["ubRMSE"] for _, v in ranked if depth in v]
                    if ubs:
                        print(f"    {depth:>8s}  station-mean={np.mean(ubs):.4f}  "
                              f"median={np.median(ubs):.4f}  pooled={metrics[depth]['ubRMSE']:.4f}")
                print()
                for st, v in ranked:
                    vals = "  ".join(
                        f"{v[d]['ubRMSE']:8.4f}" if d in v else f"{'N/A':>8s}"
                        for d in SM_DEPTHS
                    )
                    print(f"    {st:50s}  {vals}")

            # Write per-station metrics to CSV. The file is rewritten each epoch, replacing
            # any earlier rows for this epoch (a resumed validation re-runs it).
            if per_station:
                csv_path = ckpt_dir / "val_station_metrics.csv"
                rows = [
                    {"epoch": epoch, "station": st, "depth": d,
                     "ubRMSE": m["ubRMSE"], "anomRMSE": m["anomRMSE"],
                     "MAE": m["MAE"], "bias": m["bias"],
                     "MSE": m["MSE"], "RMSE": m["RMSE"],
                     "r": m["r"], "R2": m["R2"], "n": m["n"]}
                    for st, dv in per_station.items()
                    for d, m in dv.items()
                ]
                new_df = pd.DataFrame(rows)
                if csv_path.exists():
                    try:
                        old_df = pd.read_csv(csv_path)
                        # Drop all old rows of this epoch, then append the new ones.
                        old_df = old_df[old_df["epoch"] != epoch]
                        new_df = pd.concat([old_df, new_df], ignore_index=True)
                        new_df = new_df.drop_duplicates(
                            subset=["epoch", "station", "depth"], keep="last")
                    except Exception as e:
                        print(f"  [metrics-csv] could not merge existing {csv_path.name} "
                              f"({e}) — writing this epoch's rows only")
                new_df.to_csv(csv_path, index=False)

            # Fine-path diagnostics print whether or not W&B started.
            if gr_diag:
                print(f"  [diag] input-grad RMS  fine={gr_diag['fine_sum']:.3e}"
                      f"  rest={gr_diag['rest_sum']:.3e}"
                      f"  ratio={gr_diag['ratio']:.4f}   <-- ~0 means the SM loss is "
                      f"being minimised without reading the fine imagery at all")
            if val_diag.get("map_sd"):
                print("  [diag] within-tile SD of the 112x112 SM map  " +
                      "  ".join(f"{d}={s:.5f}" for d, s in zip(SM_DEPTHS, val_diag["map_sd"])) +
                      "   <-- ~0 means the 20 m map is flat")

            if use_wandb:
                log_dict = {
                    "epoch"        : epoch,
                    "train/loss"   : train_loss,
                    "train/tv"     : train_tv,
                    "val/loss"     : val_loss,
                    # The selection scalar, under its own name.
                    "val/selection": val_selection,
                    "val/selection_name": SELECTION_METRIC,
                    "val/ubrmse_depth_mean": val_ubrmse_sel,
                    "lr"           : optimizer.param_groups[0]["lr"],
                    "opt/global_step": global_step,
                    "opt/warmup_factor": warmup.factor(global_step),
                    "perf/data_s"  : data_time,
                    "perf/compute_s": compute_time,
                    "perf/gpu_util": gpu_util,
                    "perf/peak_vram_gb": peak_vram,
                }
                # Gradient-norm and thermal statistics from train_one_epoch.
                for _k, _v in train_stats.items():
                    log_dict[f"opt/{_k}"] = _v
                # opt/range_* are raw sums. These two are the means.
                log_dict["train/range_frac"] = (train_stats.get("range_out", 0.0)
                                                / max(train_stats.get("range_all", 0.0), 1.0))
                log_dict["train/range_pen"]  = (train_stats.get("range_sum", 0.0)
                                                / max(train_stats.get("range_batches", 0.0), 1.0))
                log_dict["train/lst_loss"] = _tr_lst
                log_dict["val/lst_loss"]   = val_diag.get("lst_loss", float("nan"))
                log_dict["val/lst_cells"]  = val_diag.get("lst_cells", 0.0)
                for _k, _v in (val_diag.get("lst_pattern") or {}).items():
                    log_dict[f"val/lst_pattern/{_k}"] = _v
                for _k, _v in (val_diag.get("lst_level") or {}).items():
                    log_dict[f"val/lst_level/{_k}"] = _v
                for _k, _v in (val_diag.get("lst_px") or {}).items():
                    log_dict[f"val/lst_px/{_k}"] = _v
                if train_stats.get("lst_level_n"):
                    log_dict["train/lst_level_loss"] = (train_stats["lst_level_sum"]
                                                         / train_stats["lst_level_n"])
                for depth, m in metrics.items():
                    log_dict[f"val/{depth}/ubRMSE"] = m["ubRMSE"]
                    log_dict[f"val/{depth}/MAE"]    = m["MAE"]
                    log_dict[f"val/{depth}/bias"]   = m["bias"]
                    log_dict[f"val/{depth}/MSE"]    = m["MSE"]
                    log_dict[f"val/{depth}/RMSE"]   = m["RMSE"]
                    # *_within: pooled over station-centred anomalies.
                    # *_station_mean: each station weighted equally.
                    log_dict[f"val/{depth}/anomRMSE"]        = m["anomRMSE"]
                    log_dict[f"val/{depth}/r_within"]        = m["r_within"]
                    log_dict[f"val/{depth}/R2_within"]       = m["R2_within"]
                    log_dict[f"val/{depth}/r_station_mean"]  = m["r_station_mean"]
                    log_dict[f"val/{depth}/R2_station_mean"] = m["R2_station_mean"]
                    log_dict[f"val/{depth}/n_stations"]      = m["n_stations_scored"]
                # Per-depth Huber loss, train and val.
                for depth in SM_DEPTHS:
                    log_dict[f"train/{depth}/loss"] = train_depth_loss[depth]
                    log_dict[f"val/{depth}/loss"]   = val_depth_loss[depth]
                _finite_val = [v for v in val_depth_loss.values() if math.isfinite(v)]
                if _finite_val:
                    log_dict["val/worst_depth_loss"] = max(_finite_val)
                # Aggregates from _loss_aggregates. huber_pooled is comparable across runs.
                log_dict["train/huber_pooled"]     = train_pooled
                log_dict["train/huber_depth_mean"] = train_depth_mean
                log_dict["val/huber_pooled"]       = val_pooled
                log_dict["val/huber_depth_mean"]   = val_depth_mean
                # Cosine similarity between the depth tokens. Values near 1 mean the three
                # depths query the same thing.
                with torch.no_grad():
                    dt  = F.normalize(raw_model.depth_tokens.float(), dim=-1)
                    cos = dt @ dt.T
                for a in range(len(SM_DEPTHS)):
                    for b in range(a + 1, len(SM_DEPTHS)):
                        log_dict[f"diag/depth_token_cos_{a}{b}"] = cos[a, b].item()

                # ── Fine-path attribution and map flatness ────────────────────────
                # (printed above, outside the W&B block)
                if gr_diag:
                    for _k, _v in gr_diag.items():
                        log_dict[f"diag/grad_{_k}"] = _v
                _msd = val_diag.get("map_sd")
                if _msd:
                    for _d, _s in zip(SM_DEPTHS, _msd):
                        log_dict[f"diag/map_sd_{_d}"] = _s

                # Cosine similarity between the transformer outputs for each depth slot,
                # averaged over val. Detects collapse of the depth outputs onto one vector.
                _ctx_n = val_diag.get("depth_ctx_n", 0.0)
                if _ctx_n > 0:
                    with torch.no_grad():
                        _dc = F.normalize(val_diag["depth_ctx_sum"].float() / _ctx_n, dim=-1)
                        _cc = _dc @ _dc.T
                    for a in range(len(SM_DEPTHS)):
                        for b in range(a + 1, len(SM_DEPTHS)):
                            log_dict[f"diag/depth_ctx_cos_{a}{b}"] = float(_cc[a, b])
                    log_dict["diag/depth_ctx_n"] = _ctx_n
                else:
                    print(f"  [diag] WARNING: depth-context sums were empty on "
                          f"{val_diag.get('n_ctx_missing', '?')}/"
                          f"{val_diag.get('n_batches', '?')} val batches — "
                          f"diag/depth_ctx_cos_* is NOT logged this epoch.")
                # Worst-5 stations per depth
                if per_station:
                    for depth in SM_DEPTHS:
                        worst = sorted(
                            [(st, v[depth]["ubRMSE"]) for st, v in per_station.items() if depth in v],
                            key=lambda x: x[1], reverse=True,
                        )[:5]
                        for i, (st, ub) in enumerate(worst, 1):
                            log_dict[f"val/{depth}/worst{i}_ubRMSE"]  = ub
                            log_dict[f"val/{depth}/worst{i}_station"]  = st
                _log_mem_snapshot(f"epoch_{epoch:03d}_post_val", device, is_main,
                                  use_wandb=True, epoch=epoch, log_dict=log_dict)
                wandb.log(log_dict)

        # ── Checkpoint after validation (replaces the val_pending checkpoint) ──
        # The RNG gather is a collective, so it runs on every rank.
        _rng_states = _gather_rng_states(is_ddp, world_size)
        if is_main:
            # best_val_loss holds the selection metric named in "selection_metric".
            # best.pt is written only on an improvement.
            _improved = val_selection < best_val_loss
            if _improved:
                best_val_loss    = val_selection
                no_improve_count = 0
            elif not _in_warmup:          # warmup epochs never count toward early stopping
                no_improve_count += 1

            state = {
                "epoch"           : epoch,
                "model"           : raw_model.state_dict(),
                "optimizer"       : optimizer.state_dict(),
                "scheduler"       : scheduler.state_dict(),
                "val_loss"        : val_loss,
                "val_pooled"      : val_pooled,
                "val_ubrmse_depth_mean": val_ubrmse_sel,
                "selection_metric": SELECTION_METRIC,
                "depth_weights"   : depth_weights_list,
                "lambda_lst"      : lam.state_dict(),
                "best_val_loss"   : best_val_loss,
                "no_improve_count": no_improve_count,
                "global_step"     : global_step,
                "rng"             : _rng_states,
                "config"          : CONFIG,
                "wandb_run_id"    : wandb.run.id if use_wandb else None,
                "val_pending"     : False,
            }
            _fsync_save(state, ckpt_last)
            if mid_ckpt_path.exists():
                mid_ckpt_path.unlink()

            if _improved:
                _fsync_save(state, ckpt_dir / "best.pt")
                print(f"  New best {SELECTION_METRIC}={best_val_loss:.6f} — checkpoint saved")

            # --save-every-epoch: weights only, so any epoch can be chosen after the run.
            if CONFIG.get("save_every_epoch"):
                (ckpt_dir / "epochs").mkdir(exist_ok=True)
                _fsync_save({k: state[k] for k in ("epoch", "model", "config", "val_loss",
                                                   "val_pooled", "val_ubrmse_depth_mean",
                                                   "selection_metric")}
                            | {"train_loss": train_loss},
                            ckpt_dir / "epochs" / f"epoch_{epoch:03d}.pt")
                print(f"  epoch weights saved -> epochs/epoch_{epoch:03d}.pt")

        # Broadcast the early-stop decision so all ranks stop together
        stop_flag = torch.tensor(
            int(is_main and no_improve_count >= CONFIG["early_stop_patience"]),
            device=device,
        )
        if is_ddp:
            dist.broadcast(stop_flag, src=0)
        if stop_flag.item():
            if is_main:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {CONFIG['early_stop_patience']} epochs)")
            break

    if is_main:
        if use_wandb:
            wandb.finish()
        print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
        print(f"Checkpoints: {ckpt_dir}")


    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
