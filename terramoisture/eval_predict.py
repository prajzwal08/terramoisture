"""
Write per-sample predictions for the held-out evaluation splits.

One GPU pass per split (OOS, OOT, OOST) writes a long-format parquet with one row per
(station, date, depth). Metrics and figures are then computed from these tables on the CPU.

Outputs to eval_output/:
    predictions_{oos,oot,oost}.parquet
    manifest.json                        run, checkpoint, epoch, split definitions, counts

Usage:
    python eval_predict.py --run-name RUN_NAME --ckpt best.pt
    python eval_predict.py --run-name RUN_NAME --splits val   # metric gate
    python eval_predict.py --run-name RUN_NAME --max-stations 5 --splits oos
"""
import argparse
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import SoilMoistureDataset, SM_DEPTHS, parse_withhold, withheld_violations
from model import SoilMoistureModel
from train import CudaPrefetcher
from ckpt_utils import load_checkpoint
from ablation import AblationDataset, MODALITIES     # modality shuffling
from splits_config import MIN_POST_CUT_DAYS, OOT_YEARS, SM_CATEGORIES, TRAIN_YEARS

PKG_DIR    = Path(__file__).resolve().parent
CKPT_ROOT  = Path(os.environ.get("TERRAMOISTURE_CHECKPOINTS", "checkpoints"))
SPLITS_CSV = PKG_DIR / "csvs" / "station_splits.csv"
# The 18-column ERA5 set, matching dataset.py ERA5_ARRAY = "era5/values18".
ERA5_STATS = PKG_DIR / "csvs" / "era5_stats18.json"
OUT_DIR    = Path("eval_output")

# "val" is not held out. It reproduces the training-time numbers as a check and is off by default.
# All year lists come from splits_config.
EVAL_SPLITS = {
    "oos":  dict(split_filter=["oos"],          years=list(TRAIN_YEARS)),
    "oot":  dict(split_filter=["train", "val"], years=list(OOT_YEARS)),
    "oost": dict(split_filter=["oos"],          years=list(OOT_YEARS)),
    "val":  dict(split_filter=["val"],          years=list(TRAIN_YEARS)),
    # A dense network spans all splits, so its station set comes from --pixel-csv.
    "network": dict(split_filter=["train", "val", "oos"],
                    years=list(TRAIN_YEARS)),
    # Unlabelled Netherlands grid tiles (split == "nl_grid"). Use with --splits-csv and
    # --predict-all-days.
    "nl_grid": dict(split_filter=["nl_grid"], years=list(TRAIN_YEARS) + list(OOT_YEARS)),
}

# Optional reference station counts per split (a mismatch prints a note). Empty: no check.
EXPECTED_STATIONS: dict[str, int] = {}


def _amp():
    """bf16 autocast on GPUs with native bf16 (compute capability 8 or higher), fp32 otherwise.

    Older GPUs such as the Colab T4 emulate bf16 slowly. The weights were trained in bf16, so fp16 is
    not used as a substitute.
    """
    native = torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=native)


def worker_init_fn(worker_id):
    np.random.seed(os.getpid() + worker_id)


def _git_sha() -> str | None:
    """Git commit of the code that made the predictions, or None."""
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _make_key(r) -> str:
    """station_key as used by dataset.py (the zarr directory name)."""
    if str(r["source_network"]) == "ISMN":
        return f"ISMN_{r['network']}_{r['station_name']}"
    return f"{r['source_network']}_{r['station_id']}"


@torch.no_grad()
def run_split(model, loader, device) -> dict:
    """Collect station-pixel predictions, targets and sample identity.

    The model outputs a (B, 3, 112, 112) SM map at 20 m with the station at pixel (56, 56).
    """
    srow, scol = SoilMoistureModel.STATION_ROW, SoilMoistureModel.STATION_COL
    preds, targets, keys, years, doys = [], [], [], [], []
    fwd_events = []      # CUDA events around model(batch): GPU forward time only

    t0, n_batches = time.time(), len(loader)
    for i, batch in enumerate(CudaPrefetcher(loader, device)):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        with _amp():
            mu = model(batch)["sm"]
        ev1.record()
        fwd_events.append((ev0, ev1))
        _p = mu[:, :, srow, scol]
        preds.append(_p.float().cpu().numpy())
        targets.append(batch["label"].float().cpu().numpy())
        keys.extend(batch["station_key"])
        years.append(np.asarray(batch["year"].cpu() if torch.is_tensor(batch["year"])
                                else batch["year"], dtype=np.int32))
        doys.append(np.asarray(batch["doy"].cpu() if torch.is_tensor(batch["doy"])
                               else batch["doy"], dtype=np.int32))

        if i % 200 == 0 and i:
            rate = (i + 1) / (time.time() - t0)
            eta  = (n_batches - i - 1) / max(rate, 1e-9) / 60
            print(f"    batch {i+1}/{n_batches}  {rate:.1f} b/s  ETA {eta:.1f} min",
                  flush=True)

    return dict(
        preds   = np.concatenate(preds,   axis=0),   # (N, n_depths)
        targets = np.concatenate(targets, axis=0),   # (N, n_depths)
        keys    = np.asarray(keys),                  # (N,)
        years   = np.concatenate(years,   axis=0),   # (N,)
        doys    = np.concatenate(doys,    axis=0),   # (N,)
        fwd_s   = _forward_seconds(fwd_events),
    )


@torch.no_grad()
def run_split_shap(model, loader, device, chunk: int = 4, save_coalitions: bool = False) -> dict:
    """Exact group Shapley values: run each batch under all 2^K coalitions of shap_groups.PLAYERS.

    `chunk` coalitions are stacked along the batch axis per forward pass.
    Returns run_split's fields (preds = f(all)) plus f_none (N, D), phi (K, N, D), pairwise
    interaction index sii (n_pairs, N, D), satellite observation state and, if
    save_coalitions, all coalition outputs coal (2^K, N, D).
    """
    from shap_groups import (PAIRS, PLAYERS, apply_absent, interaction_weight_matrix,
                             shapley_weight_matrix)
    srow, scol = SoilMoistureModel.STATION_ROW, SoilMoistureModel.STATION_COL
    K = len(PLAYERS)
    n_coal, full = 2 ** K, 2 ** K - 1
    W = shapley_weight_matrix(K).to(device)                                   # (K, 2^K) fp64
    Wi = interaction_weight_matrix(K).to(device)                              # (K(K-1)/2, 2^K) fp64
    siis, coals = [], []
    preds, f_nones, phis, targets, keys, years, doys = [], [], [], [], [], [], []
    obs_state = {k: [] for k in ("days_since_s2", "days_since_s1", "n_s2_30d", "n_s1_30d",
                                 "anchor_age", "anchor_found")}
    fwd_events, max_eff_err = [], 0.0

    t0, n_batches = time.time(), len(loader)
    for i, batch in enumerate(CudaPrefetcher(loader, device)):
        B = batch["era5"].shape[0]
        f = torch.empty(n_coal, B, len(SM_DEPTHS), device=device, dtype=torch.float64)
        for c0 in range(0, n_coal, chunk):
            masks = list(range(c0, min(c0 + chunk, n_coal)))
            parts = [apply_absent(batch, m) for m in masks]
            stacked = {k: (torch.cat([p[k] for p in parts], 0)
                           if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v)
                       for k, v in batch.items()}
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            with _amp():
                mu = model(stacked)["sm"][:, :, srow, scol]                     # (len(masks)*B, D)
            ev1.record()
            fwd_events.append((ev0, ev1))
            f[masks[0]:masks[-1] + 1] = mu.double().reshape(len(masks), B, -1)
        phi = torch.einsum("km,mbd->kbd", W, f)                               # (K, B, D)
        sii = torch.einsum("pm,mbd->pbd", Wi, f)                              # (n_pairs, B, D)
        if i == 0:
            # Check: the all-on coalition in a stacked forward must match the plain forward
            # up to bf16 noise.
            with _amp():
                plain = model(batch)["sm"][:, :, srow, scol].double()
            d_plain = (f[full] - plain).abs().max().item()
            print(f"    SHAP all-on vs plain forward: max |diff| {d_plain:.2e}", flush=True)
            if d_plain > 5e-3:
                raise RuntimeError(f"SHAP all-on coalition != plain forward ({d_plain:.2e})")
        # Efficiency (sum of phi = f(all) - f(none)) checks the weight matrix W, not the model.
        eff = (phi.sum(0) - (f[full] - f[0])).abs().max().item()
        max_eff_err = max(max_eff_err, eff)
        if eff > 1e-5:
            raise RuntimeError(f"SHAP efficiency violated in batch {i}: {eff:.2e}")

        preds.append(f[full].float().cpu().numpy())
        f_nones.append(f[0].float().cpu().numpy())
        phis.append(phi.float().cpu().numpy())
        siis.append(sii.float().cpu().numpy())
        if save_coalitions:
            coals.append(f.float().cpu().numpy())
        targets.append(batch["label"].float().cpu().numpy())
        keys.extend(batch["station_key"])
        years.append(np.asarray(batch["year"].cpu() if torch.is_tensor(batch["year"])
                                else batch["year"], dtype=np.int32))
        doys.append(np.asarray(batch["doy"].cpu() if torch.is_tensor(batch["doy"])
                               else batch["doy"], dtype=np.int32))
        # Satellite observation state (rel_pos 364 = day D), for reading phi_sat by staleness.
        for s in ("s2", "s1"):
            v, rp = batch[f"{s}_valid"].bool(), batch[f"{s}_rel_pos"].long()
            last = torch.where(v, rp, torch.full_like(rp, -1)).max(1).values
            obs_state[f"days_since_{s}"].append(
                torch.where(last >= 0, 364 - last, torch.full_like(last, -1)).cpu().numpy())
            obs_state[f"n_{s}_30d"].append((v & (rp >= 335)).sum(1).cpu().numpy())   # D-29 .. D
        obs_state["anchor_found"].append(batch["anchor_found"].bool().cpu().numpy())
        obs_state["anchor_age"].append(
            torch.where(batch["anchor_found"].bool(), 364 - batch["anchor_rel_pos"].long(),
                        torch.full_like(batch["anchor_rel_pos"].long(), -1)).cpu().numpy())

        if i % 50 == 0:
            rate = (i + 1) / (time.time() - t0)
            eta  = (n_batches - i - 1) / max(rate, 1e-9) / 60
            print(f"    shap batch {i+1}/{n_batches}  {rate:.2f} b/s  ETA {eta:.1f} min  "
                  f"max efficiency err {max_eff_err:.1e}", flush=True)

    return dict(
        preds   = np.concatenate(preds,   axis=0),            # (N, D) = f(all)
        f_none  = np.concatenate(f_nones, axis=0),            # (N, D) = base value
        phi     = np.concatenate(phis,    axis=1),            # (K, N, D)
        players = PLAYERS,
        sii     = np.concatenate(siis,    axis=1),            # (n_pairs, N, D)
        pairs   = PAIRS,
        coal    = np.concatenate(coals, axis=1) if save_coalitions else None,   # (2^K, N, D)
        targets = np.concatenate(targets, axis=0),
        keys    = np.asarray(keys),
        years   = np.concatenate(years,   axis=0),
        doys    = np.concatenate(doys,    axis=0),
        obs_state = {k: np.concatenate(v) for k, v in obs_state.items()},
        fwd_s   = _forward_seconds(fwd_events),
        max_eff_err = max_eff_err,
    )


def _forward_seconds(events) -> float:
    """Sum of CUDA-event times around every model(batch) call, in seconds."""
    torch.cuda.synchronize()
    return sum(a.elapsed_time(b) for a, b in events) / 1e3


# ---------------------------------------------------------------------------
# Multi-pixel readout
#
# The (B, n_depths, 112, 112) map at 20 m is supervised only at pixel (56, 56). In a dense
# network, tiles overlap, so one map also covers other stations. These are read from the
# same forward pass. CSV row/col are in the 224 x 10 m tile grid.
# ---------------------------------------------------------------------------
MAP_STRIDE = 2      # 224 @ 10 m -> 112 @ 20 m


class PixelMap:
    """Per-tile table of (row, col) readouts, padded to a fixed width K."""

    def __init__(self, df: pd.DataFrame):
        need = {"tile", "station", "row", "col"}
        missing = need - set(df.columns)
        if missing:
            raise SystemExit(f"--pixel-csv is missing column(s): {sorted(missing)}")

        self.tiles = sorted(df["tile"].unique())
        self.index = {t: i for i, t in enumerate(self.tiles)}
        n = len(self.tiles)
        self.K = int(df.groupby("tile").size().max())

        # Pad with the centre pixel. Padded entries are computed and then dropped by the mask.
        c = SoilMoistureModel.STATION_ROW
        self.rows  = np.full((n, self.K), c, np.int64)
        self.cols  = np.full((n, self.K), c, np.int64)
        self.valid = np.zeros((n, self.K), bool)
        self.meta: list[list[dict | None]] = [[None] * self.K for _ in range(n)]

        for tile, g in df.groupby("tile"):
            i = self.index[tile]
            for k, r in enumerate(g.itertuples()):
                self.rows[i, k]  = int(r.row) // MAP_STRIDE
                self.cols[i, k]  = int(r.col) // MAP_STRIDE
                self.valid[i, k] = True
                self.meta[i][k]  = {
                    "station":    str(r.station),
                    "row":        int(r.row),
                    "col":        int(r.col),
                    "offset_px":  int(getattr(r, "offset_px", 0)),
                    "is_centre":  bool(getattr(r, "is_centre", r.station == tile)),
                }

    def keys(self) -> list[str]:
        return list(self.tiles)


@torch.no_grad()
def run_split_pixels(model, loader, device, pmap: PixelMap) -> dict:
    """Like run_split, but reads K pixels per sample out of the same map."""
    rows_t = torch.from_numpy(pmap.rows).to(device)      # (n_tiles, K)
    cols_t = torch.from_numpy(pmap.cols).to(device)
    preds, tiles, years, doys = [], [], [], []
    fwd_events = []

    t0, n_batches = time.time(), len(loader)
    for i, batch in enumerate(CudaPrefetcher(loader, device)):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        with _amp():
            mu = model(batch)["sm"]                      # (B, D, 112, 112)
        ev1.record()
        fwd_events.append((ev0, ev1))
        B, D, H, W = mu.shape

        ti  = torch.as_tensor([pmap.index[k] for k in batch["station_key"]],
                              device=device)             # (B,)
        idx = rows_t[ti] * W + cols_t[ti]                 # (B, K) flat pixel index
        val = mu.reshape(B, D, H * W).gather(
            2, idx[:, None, :].expand(-1, D, -1))         # (B, D, K)

        preds.append(val.float().cpu().numpy())
        tiles.append(ti.cpu().numpy().astype(np.int32))
        years.append(np.asarray(batch["year"].cpu() if torch.is_tensor(batch["year"])
                                else batch["year"], dtype=np.int32))
        doys.append(np.asarray(batch["doy"].cpu() if torch.is_tensor(batch["doy"])
                               else batch["doy"], dtype=np.int32))

        if i % 200 == 0 and i:
            rate = (i + 1) / (time.time() - t0)
            eta  = (n_batches - i - 1) / max(rate, 1e-9) / 60
            print(f"    batch {i+1}/{n_batches}  {rate:.1f} b/s  ETA {eta:.1f} min",
                  flush=True)

    return dict(
        preds = np.concatenate(preds, axis=0),   # (N, D, K)
        tiles = np.concatenate(tiles, axis=0),   # (N,)
        years = np.concatenate(years, axis=0),
        doys  = np.concatenate(doys,  axis=0),
        fwd_s = _forward_seconds(fwd_events),
    )


def to_long_frame_pixels(res: dict, pmap: PixelMap) -> pd.DataFrame:
    """(N, D, K) -> one row per (tile, station, date, depth).

    Observations are not joined here. An off-centre readout belongs to another station,
    whose record is in that station's own zarr.
    """
    n_depths = res["preds"].shape[1]
    frames = []
    for i_tile, tile in enumerate(pmap.tiles):
        sel = res["tiles"] == i_tile
        if not sel.any():
            continue
        yrs, dys = res["years"][sel], res["doys"][sel]
        for k in range(pmap.K):
            m = pmap.meta[i_tile][k]
            if m is None:
                continue
            for d, depth in enumerate(SM_DEPTHS[:n_depths]):
                frames.append(pd.DataFrame({
                    "tile":      tile,
                    "station":   m["station"],
                    "row":       np.int16(m["row"]),
                    "col":       np.int16(m["col"]),
                    "offset_px": np.int16(m["offset_px"]),
                    "is_centre": m["is_centre"],
                    "year":      yrs,
                    "doy":       dys,
                    "depth":     depth,
                    "pred":      res["preds"][sel, d, k].astype(np.float32),
                }))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["date"] = (pd.to_datetime(df["year"].astype(str) + "-01-01")
                  + pd.to_timedelta(df["doy"] - 1, unit="D"))
    df["depth"]   = df["depth"].astype("category")
    df["tile"]    = df["tile"].astype("string")
    df["station"] = df["station"].astype("string")
    return df[["tile", "station", "row", "col", "offset_px", "is_centre",
               "year", "doy", "date", "depth", "pred"]]


def shap_extra_columns(res: dict) -> dict:
    """Per-(sample, depth) Shapley columns for to_long_frame(extra=...)."""
    extra = {"f_none": res["f_none"]}
    for k, p in enumerate(res["players"]):
        extra[f"phi_{p}"] = res["phi"][k]                     # (N, D)
    for n, (a, b) in enumerate(res.get("pairs", ())):         # pairwise interaction index
        extra[f"sii_{a}__{b}"] = res["sii"][n]                # (N, D)
    if res.get("coal") is not None:                           # all 2^K coalition outputs,
        for m in range(res["coal"].shape[0]):                 # bit i of m = PLAYERS[i] present
            extra[f"f_c{m:02d}"] = res["coal"][m]
    extra.update(res["obs_state"])                            # (N,) per-sample, broadcast to depths
    return extra


def to_long_frame(res: dict, split_name: str, train_split_map: dict,
                  keep_unobserved: bool = False, keep_all: bool = False,
                  extra: dict | None = None) -> pd.DataFrame:
    """Wide (N, n_depths) arrays -> long format, one row per (sample, depth).

    Rows with a NaN observation are dropped, unless:
    keep_unobserved: keep every day of each depth the station ever observes (for plots only).
    keep_all: keep every row at every depth, labelled or not.
    """
    n_samples, n_depths = res["preds"].shape
    frames = []
    for d, depth in enumerate(SM_DEPTHS[:n_depths]):
        obs = res["targets"][:, d]
        keep = ~np.isnan(obs)
        if keep_unobserved and keep.any():
            keep = np.isin(res["keys"], np.unique(res["keys"][keep]))
        if keep_all:
            keep = np.ones(n_samples, dtype=bool)
        if not keep.any():
            continue
        frames.append(pd.DataFrame({
            "station_key": res["keys"][keep],
            "year":        res["years"][keep],
            "doy":         res["doys"][keep],
            "depth":       depth,
            "pred":        res["preds"][keep, d].astype(np.float32),
            "obs":         obs[keep].astype(np.float32),
            **{name: (arr[keep, d] if arr.ndim == 2 else arr[keep])
               for name, arr in (extra or {}).items()},
        }))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # (year, doy) -> calendar date. doy is 1-indexed.
    df["date"] = (pd.to_datetime(df["year"].astype(str) + "-01-01")
                  + pd.to_timedelta(df["doy"] - 1, unit="D"))
    df["eval_split"]  = split_name
    df["train_split"] = df["station_key"].map(train_split_map).astype("string")
    df["depth"]       = df["depth"].astype("category")
    df["station_key"] = df["station_key"].astype("string")

    return df[["station_key", "year", "doy", "date", "depth",
               "pred", "obs", "eval_split", "train_split"] + list(extra or {})]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name",     default="terramoisture")
    p.add_argument("--ckpt",         default="terramoisture_v1.pt")
    p.add_argument("--batch-size",   type=int, default=128)
    p.add_argument("--num-workers",  type=int, default=8)
    p.add_argument("--splits",       nargs="+", default=["oos", "oot", "oost"],
                   choices=list(EVAL_SPLITS))
    p.add_argument("--max-stations", type=int, default=None,
                   help="Cap stations per split (quick-test mode)")
    p.add_argument("--out-dir",      default=str(OUT_DIR))
    # Station chunking: split a large split across parallel jobs to cut peak RAM and wall time.
    p.add_argument("--csv-start-idx", type=int, default=None,
                   help="First row of the split-filtered station CSV (inclusive)")
    p.add_argument("--csv-end-idx",   type=int, default=None,
                   help="Last row of the split-filtered station CSV (exclusive)")
    p.add_argument("--tag",           default=None,
                   help="Suffix for output files, e.g. --tag c0 -> "
                        "predictions_oot_c0.parquet")
    # Modality shuffling. Shuffling ERA5 serves as a positive control: it should change the metrics.
    p.add_argument("--ablate",      nargs="+", default=["none"],
                   help="one or more passes, each MODALITY or MODALITY:MODE (MODE = "
                        "cross_station | within_station, default --ablate-mode); 'none' = "
                        "the plain baseline pass. All passes share ONE dataset build per "
                        "split, e.g. --ablate none era5 sat era5:within_station")
    p.add_argument("--keep-unobserved", action="store_true",
                   help="keep predictions on days without an observation (obs NaN), for every "
                        "depth the station measures -- for time-series plots only; write to a "
                        "SEPARATE --out-dir, metrics must not read it")
    p.add_argument("--ablate-mode", default="cross_station",
                   choices=["cross_station", "within_station"],
                   help="cross_station: different site, same season (kills site "
                        "identity).  within_station: same site, different season "
                        "(kills temporal state)")
    p.add_argument("--seed",        type=int, default=0,
                   help="permutation seed -- run several, one shuffle can be lucky")
    # Multi-pixel readout. The CSV lists, per tile, every station inside that tile's 224x224 map.
    # --pixel-csv implies --splits network.
    p.add_argument("--pixel-csv", default=None,
                   help="read out every (row, col) in this table from each tile's "
                        "map, not just the centre pixel")
    p.add_argument("--pixel-tiles", nargs="*", default=None,
                   help="restrict --pixel-csv to these tiles (quick test)")
    p.add_argument("--station-flag", default=None,
                   help="restrict to stations flagged true in this station_splits.csv "
                        "column, e.g. ablation_oos (50 stratified OOS stations). The "
                        "ablation is a PAIRED comparison against the same stations in "
                        "the baseline parquet, so a subset costs power, not validity.")
    p.add_argument("--stations", nargs="+", default=None,
                   help="restrict to these station_keys (within the split), e.g. for a "
                        "continuous SHAP time series with --shap --predict-all-days")
    # Netherlands grid options. The defaults keep the standard behaviour.
    p.add_argument("--splits-csv", default=os.environ.get("SOIL_STATION_CSV", str(SPLITS_CSV)),
                   help="station_splits.csv to read (default: env SOIL_STATION_CSV, else "
                        "csvs/station_splits.csv)")
    p.add_argument("--years", default=None,
                   help="override every split's years, e.g. 2016-2025 or 2018,2019")
    p.add_argument("--predict-all-days", action="store_true",
                   help="every calendar day of --years inside each station's ERA5/S2 record, "
                        "labels optional (dataset predict_all_days); every row kept, obs NaN "
                        "where none; one parquet per station under <out-dir>/tiles/. Inference "
                        "only -- metrics must not read it")
    # Exact group Shapley values. Valid only if training used dropout for every player.
    p.add_argument("--shap", action="store_true",
                   help="run every batch under all 2^K coalitions of shap_groups.PLAYERS and "
                        "write shap_<split>.parquet (pred, obs, f_none, phi_<player> per depth, "
                        "satellite observation state). Costs 2^K forwards per sample")
    p.add_argument("--shap-chunk", type=int, default=4,
                   help="coalitions stacked per forward (batch x chunk rows); lower if OOM")
    p.add_argument("--shap-coalitions", action="store_true",
                   help="also write all 2^K coalition outputs f_c00..f_c31 per depth (bit i of "
                        "the index = shap_groups.PLAYERS[i] present), for offline re-analysis")
    args = p.parse_args()
    if args.predict_all_days and (args.pixel_csv or args.keep_unobserved
                                  or any(a != "none" for a in args.ablate)):
        raise SystemExit("--predict-all-days excludes --pixel-csv, --keep-unobserved, --ablate")
    if args.shap and (args.pixel_csv or any(a != "none" for a in args.ablate)):
        raise SystemExit("--shap excludes --pixel-csv, --ablate")
    if args.shap and args.predict_all_days and not args.stations:
        # Daily SHAP time series are for plots, so they are limited to named stations.
        raise SystemExit("--shap --predict-all-days needs --stations")
    if args.shap and args.shap_chunk not in (4, 8, 16, 32):
        # With a power-of-2 chunk of at least 4, S and S+{sat} (masks m and m|2) share one
        # forward, so phi_sat is exactly 0 when no satellite data is present.
        raise SystemExit("--shap-chunk must be 4, 8, 16 or 32")
    years_override = None
    if args.years:
        if "-" in args.years:
            lo, hi = (int(x) for x in args.years.split("-"))
            years_override = list(range(lo, hi + 1))
        else:
            years_override = [int(x) for x in args.years.split(",")]
    splits_csv = Path(args.splits_csv)
    if args.station_flag and (args.csv_start_idx is not None
                              or args.csv_end_idx is not None):
        raise SystemExit("--station-flag and --csv-start/end-idx are mutually exclusive")
    if args.stations and (args.station_flag or args.csv_start_idx is not None
                          or args.csv_end_idx is not None):
        raise SystemExit("--stations excludes --station-flag and --csv-start/end-idx")

    pmap = None
    if args.pixel_csv:
        if any(a != "none" for a in args.ablate):
            raise SystemExit("--pixel-csv and --ablate are not supported together")
        pix = pd.read_csv(args.pixel_csv)
        if args.pixel_tiles:
            pix = pix[pix["tile"].isin(args.pixel_tiles)]
            if pix.empty:
                raise SystemExit(f"no rows left after --pixel-tiles {args.pixel_tiles}")
        pmap = PixelMap(pix)
        args.splits = ["network"]
        print(f"Pixel readout: {len(pix)} (tile, station) pairs over "
              f"{len(pmap.tiles)} tiles, K={pmap.K}, "
              f"{int(pix['is_centre'].sum()) if 'is_centre' in pix else 0} centre / "
              f"{len(pix) - (int(pix['is_centre'].sum()) if 'is_centre' in pix else 0)}"
              f" off-centre")

    # Ablation passes. Each is tagged modality_mode_sSEED so it does not overwrite the baseline.
    ablations = []
    for a in args.ablate:
        if a == "none":
            ablations.append(None)
            continue
        mod, _, mode = a.partition(":")
        mode = mode or args.ablate_mode
        if mod not in MODALITIES:
            raise SystemExit(f"--ablate {a!r}: unknown modality {mod!r}; have {MODALITIES}")
        if mode not in ("cross_station", "within_station"):
            raise SystemExit(f"--ablate {a!r}: unknown mode {mode!r}")
        ablations.append((mod, mode))
    print("Passes:", ["baseline" if x is None else f"{x[0]}:{x[1]}" for x in ablations])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load on the CPU, move to the GPU after the CUDA check.
    ckpt_path = CKPT_ROOT / args.run_name / args.ckpt
    model, cfg, epoch = load_checkpoint(ckpt_path, torch.device("cpu"), allow_withhold=True)
    # Input groups withheld in training are withheld here too.
    withhold = list(parse_withhold(cfg.get("withhold", []) or []))
    if withhold:
        print(f"withhold (from checkpoint config): {withhold}")
        # Ablating a withheld modality would do nothing, so refuse it.
        _abl_needs = {"era5": {"era5"}, "s2": {"sat"}, "s1": {"sat"}, "sat160": {"sat"},
                      "fine": {"fine"}, "sat": {"sat", "fine"}, "dem": {"dem"}, "lulc": {"lulc"},
                      "soil": {"soil"}, "sif": {"sif_twsa"}, "twsa": {"sif_twsa"}}
        for abl in ablations:
            if abl is not None and abl[0] in _abl_needs and _abl_needs[abl[0]] <= set(withhold):
                raise SystemExit(f"--ablate {abl[0]}: withheld in this run ({withhold}); "
                                 f"the ablation would be a no-op")
        if args.shap:
            from shap_groups import PLAYERS
            print(f"SHAP note: players {[p for p in PLAYERS if p in withhold]} are withheld; "
                  f"their phi is 0 by construction")
    if args.shap:
        # A coalition is in distribution only if training dropped each player.
        _need = {"era5_dropout": "era5", "coarse_dropout": "sat", "static_dropout": "dem/lulc/soil"}
        _missing = [f"{k}={cfg.get(k, 0.0)} ({p})" for k, p in _need.items()
                    if not float(cfg.get(k, 0.0) or 0.0) > 0]
        if _missing:
            raise SystemExit(f"--shap on {args.run_name}: training never withheld "
                             f"{', '.join(_missing)}; those coalitions are out of distribution")
        if cfg.get("coarse_dropout_mode", "all") != "all":
            raise SystemExit("--shap: sat player assumes coarse_dropout_mode 'all' (S2+S1+anchor together)")
        print(f"SHAP validity: era5 {cfg['era5_dropout']}, coarse {cfg['coarse_dropout']}, "
              f"static {cfg['static_dropout']} -> all players seen absent in training")



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type != "cuda":
        raise SystemExit("CUDA required -- CudaPrefetcher and autocast assume a GPU")
    model = model.to(device)


    splits_df = pd.read_csv(splits_csv)
    train_split_map = dict(zip(splits_df.apply(_make_key, axis=1), splits_df["split"]))

    # Splits may run as separate jobs, so merge into an existing manifest.
    manifest_path = out_dir / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            print(f"  WARNING -- unreadable {manifest_path}, starting fresh")
    prior_splits = manifest.get("splits", {})

    manifest = {
        "run_name":        args.run_name,
        "checkpoint":      str(ckpt_path),
        "epoch":           int(epoch),
        "git_sha":         _git_sha(),
        "best_val_loss":   float(cfg.get("best_val_loss", float("nan")))
                           if isinstance(cfg.get("best_val_loss"), (int, float)) else None,
        "category_filter": cfg.get("category_filter", list(SM_CATEGORIES)),
        "depths":          SM_DEPTHS,
        "generated":       datetime.now().isoformat(timespec="seconds"),
        "max_stations":    args.max_stations,
        "splits":          dict(prior_splits),   # keep the other job's entries
    }
    if withhold:
        manifest["withhold"] = withhold          # absent = nothing withheld
    if args.predict_all_days or years_override or splits_csv != SPLITS_CSV:
        manifest.update({"splits_csv": str(splits_csv),
                         "predict_all_days": bool(args.predict_all_days),
                         "era5_stats": str(ERA5_STATS),
                         "driver_stats": str(ERA5_STATS.with_name("driver_stats.json")),
                         "env": {k: os.environ.get(k) for k in
                                 ("ZARR_ROOT", "RAW_ZARR_ROOT", "S48_CACHE_ROOT",
                                  "SOIL_STATION_CSV")}})

    for split_name in args.splits:
        scfg = dict(EVAL_SPLITS[split_name])
        if years_override:
            scfg["years"] = years_override
        print(f"\n{'='*66}")
        print(f"Split: {split_name.upper()}  filter={scfg['split_filter']}  "
              f"years={scfg['years'][0]}-{scfg['years'][-1]}")

        # The dataset holds per-station caches in RAM, so free the previous split first.
        ds = loader = res = df = None
        gc.collect()

        # Each station filter below writes a temporary CSV so the dataset loads only those stations.
        active_csv = str(splits_csv)
        sdf = splits_df
        # OOT/OOST stations need >= MIN_POST_CUT_DAYS labelled days after the cut, so each
        # station metric covers a full seasonal cycle. Not applied with --predict-all-days.
        if split_name in ("oot", "oost") and not args.predict_all_days:
            in_split = sdf["split"].isin(scfg["split_filter"])
            short = in_split & (sdf["oot_effective_days"].fillna(0) < MIN_POST_CUT_DAYS)
            sdf = sdf[~short]
            post_csv = out_dir / f"_postcut_{split_name}.csv"
            sdf.to_csv(post_csv, index=False)
            active_csv = str(post_csv)
            print(f"  post-cut filter: {int(short.sum())} of {int(in_split.sum())} rows "
                  f"below {MIN_POST_CUT_DAYS} d excluded")
        if pmap is not None:
            # The station set is the tile set.
            keys = sdf.apply(_make_key, axis=1)
            sub  = sdf[keys.isin(pmap.keys())]
            miss = set(pmap.keys()) - set(keys[keys.isin(pmap.keys())])
            if miss:
                print(f"  WARNING {len(miss)} tiles not in station_splits.csv: "
                      f"{sorted(miss)[:5]}")
            tile_csv = out_dir / f"_tiles_{split_name}.csv"
            sub.to_csv(tile_csv, index=False)
            active_csv = str(tile_csv)
            print(f"  Pixel-csv tiles: {len(sub)} stations "
                  f"({dict(sub['split'].value_counts())})")
        if args.station_flag:
            sub = sdf[sdf["split"].isin(scfg["split_filter"])]
            keep = sub[args.station_flag].astype(str).str.lower().isin(
                ["true", "1", "yes"])
            sub = sub[keep]
            flag_csv = out_dir / f"_flag_{split_name}_{args.station_flag}.csv"
            sub.to_csv(flag_csv, index=False)
            active_csv = str(flag_csv)
            print(f"  Station flag {args.station_flag}: {len(sub)} stations")
        if args.stations:
            sub = sdf[sdf["split"].isin(scfg["split_filter"])]
            sub = sub[sub.apply(_make_key, axis=1).isin(args.stations)]
            miss = set(args.stations) - set(sub.apply(_make_key, axis=1))
            if miss:
                raise SystemExit(f"--stations not in {split_name}: {sorted(miss)}")
            st_csv = out_dir / f"_stations_{split_name}.csv"
            sub.to_csv(st_csv, index=False)
            active_csv = str(st_csv)
            print(f"  Stations: {len(sub)} named")
        if args.csv_start_idx is not None or args.csv_end_idx is not None:
            sub = sdf[sdf["split"].isin(scfg["split_filter"])]
            lo  = args.csv_start_idx or 0
            hi  = args.csv_end_idx if args.csv_end_idx is not None else len(sub)
            sub = sub.iloc[lo:hi]
            chunk_csv = out_dir / f"_chunk_{split_name}_{lo}_{hi}.csv"
            sub.to_csv(chunk_csv, index=False)
            active_csv = str(chunk_csv)
            print(f"  Chunk rows [{lo}:{hi}] of {split_name} → {len(sub)} stations")

        t_init = time.time()
        ds = SoilMoistureDataset(
            splits_csv      = active_csv,
            era5_stats_path = str(ERA5_STATS),
            years           = scfg["years"],
            category_filter = cfg.get("category_filter", list(SM_CATEGORIES)),
            split_filter    = scfg["split_filter"],
            training        = False,
            max_stations    = args.max_stations,
            **({"predict_all_days": True} if args.predict_all_days else {}),
            **({"withhold": withhold} if withhold else {}),
        )
        init_s = time.time() - t_init
        # The dataset must withhold the same inputs as training.
        if list(getattr(ds, "withhold", ())) != withhold:
            raise SystemExit(f"checkpoint withhold={withhold} but the dataset applies "
                             f"{list(getattr(ds, 'withhold', ()))}; refusing to evaluate")
        if withhold and len(ds):
            for _i in sorted({0, len(ds) // 2, len(ds) - 1}):
                _bad = withheld_violations(ds[_i], withhold)
                if _bad:
                    raise SystemExit(f"sample {_i} still carries withheld {_bad}; refusing to evaluate")
        n_stations = len({s["station_key"] for s in ds.samples})
        expected   = EXPECTED_STATIONS.get(split_name)
        chunked    = args.csv_start_idx is not None or args.csv_end_idx is not None
        print(f"  {len(ds):,} samples | {n_stations} stations "
              f"(reference: {expected})")
        if (args.max_stations is None and not chunked
                and expected and abs(n_stations - expected) > 5):
            print(f"  NOTE -- {n_stations - expected:+d} vs the reference count. "
                  f"The reference is not an invariant, station_splits.csv may differ. "
                  f"Confirm the difference is an intended split change before "
                  f"reading the metrics.")

        if len(ds) == 0:
            print("  No samples -- skipping")
            continue

        base_ds = ds
        for abl in ablations:              # None = baseline pass, dataset built once
            if abl is None:
                ds, tag = base_ds, args.tag
            else:
                mod, mode = abl
                ds = AblationDataset(base_ds, mod, mode, args.seed, arm="s48")
                print(f"\n  ── ablation pass: {mod} / {mode} ──")
                print(ds.report())
                at = f"{mod}_{mode}_s{args.seed}"
                tag = f"{args.tag}_{at}" if args.tag else at

            loader = DataLoader(
                ds,
                batch_size         = args.batch_size,
                shuffle            = False,
                num_workers        = args.num_workers,
                pin_memory         = True,
                worker_init_fn     = worker_init_fn,
                persistent_workers = False,
                prefetch_factor    = 2 if args.num_workers > 0 else None,
            )
    
            t0 = time.time()
            if pmap is not None:
                res = run_split_pixels(model, loader, device, pmap)
                df  = to_long_frame_pixels(res, pmap)
                key_col = "station"
            elif args.shap:
                res = run_split_shap(model, loader, device, chunk=args.shap_chunk,
                                     save_coalitions=args.shap_coalitions)
                df  = to_long_frame(res, split_name, train_split_map,
                                    keep_unobserved=args.keep_unobserved,
                                    keep_all=args.predict_all_days,
                                    extra=shap_extra_columns(res))
                key_col = "station_key"
                print(f"  SHAP: players {list(res['players'])}, {2 ** len(res['players'])} "
                      f"coalitions, max efficiency error {res['max_eff_err']:.2e}")
            else:
                res = run_split(model, loader, device)
                df  = to_long_frame(res, split_name, train_split_map,
                                    keep_unobserved=args.keep_unobserved,
                                    keep_all=args.predict_all_days)
                key_col = "station_key"
            mins = (time.time() - t0) / 60
    
            if df.empty:
                print("  All observations NaN -- nothing written")
                continue
    
            n_nan_pred = int(df["pred"].isna().sum())
            if n_nan_pred:
                print(f"  WARNING -- {n_nan_pred} NaN predictions")
    
            suffix   = f"_{tag}" if tag else ""
            out_path = out_dir / f"{'shap' if args.shap else 'predictions'}_{split_name}{suffix}.parquet"
            if args.predict_all_days:
                # One sorted parquet per station or tile (date, depth, pred, obs), unclipped
                # (values can fall outside [0, 1]).
                tile_dir = out_dir / "tiles"
                tile_dir.mkdir(parents=True, exist_ok=True)
                for key, g in df.groupby("station_key", observed=True):
                    g = g.sort_values(["date", "depth"])
                    g.to_parquet(tile_dir / f"{key}.parquet", index=False, compression="snappy")
                out_path = tile_dir
                print(f"  per-tile parquets: {df['station_key'].nunique()} -> {tile_dir}")
            else:
                df.to_parquet(out_path, index=False, compression="snappy")
    
            print(f"  {len(df):,} rows | {df[key_col].nunique()} stations | "
                  f"{mins:.1f} min")
            print(f"  TIMING {split_name}{('_' + tag) if tag else ''}: dataset init {init_s:.0f} s | "
                  f"loop {mins*60:.0f} s ({len(ds)/max(mins*60,1e-9):.0f} samples/s incl. loading) | "
                  f"GPU forward {res['fwd_s']:.1f} s = {1e3*res['fwd_s']/max(len(ds),1):.3f} ms/sample "
                  f"(batch {args.batch_size}, {torch.cuda.get_device_name(0)})")
            if pmap is not None:
                print(f"  readouts: {df.groupby(['tile','station']).ngroups} "
                      f"(tile, station) pairs | "
                      f"centre {int(df.is_centre.sum()):,} rows / "
                      f"off-centre {int((~df.is_centre).sum()):,} rows")
            print(f"  rows per depth: "
                  f"{df.groupby('depth', observed=True).size().to_dict()}")
            print(f"  Saved: {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    
            manifest["splits"][f"{split_name}{suffix}"] = {
                "split_filter": scfg["split_filter"],
                "years":        [int(scfg["years"][0]), int(scfg["years"][-1])],
                "n_stations":   int(df[key_col].nunique()),
                "n_rows":       int(len(df)),
                "n_samples":    int(len(ds)),
                "rows_by_depth": {str(k): int(v) for k, v in
                                  df.groupby("depth", observed=True).size().items()},
                "nan_pred":     n_nan_pred,
                "minutes":      round(mins, 1),
                # Inference timing: dataset build, full loop with data loading, GPU forward (bf16).
                "timing": {
                    "gpu":                 torch.cuda.get_device_name(0),
                    "batch_size":          args.batch_size,
                    "num_workers":         args.num_workers,
                    "dataset_init_s":      round(init_s, 1),
                    "loop_s":              round(mins * 60, 1),
                    "gpu_forward_s":       round(res["fwd_s"], 2),
                    "n_samples":           int(len(ds)),
                    "samples_per_s_loop":  round(len(ds) / max(mins * 60, 1e-9), 1),
                    "ms_per_sample_gpu":   round(1e3 * res["fwd_s"] / max(len(ds), 1), 3),
                },
                **({"pixel_csv":   args.pixel_csv,
                    "n_readouts":  int(df.groupby(["tile", "station"]).ngroups),
                    "n_offcentre": int(df.groupby(["tile", "station"])
                                       .is_centre.first().eq(False).sum())}
                   if pmap is not None else {}),
            }

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest → {manifest_path}")
    print("\n=== DONE ===")
    for name, m in manifest["splits"].items():
        print(f"  {name:>5s}  {m['n_stations']:>4d} stations  "
              f"{m['n_rows']:>9,d} rows  {m['minutes']:>5.1f} min")


if __name__ == "__main__":
    main()
