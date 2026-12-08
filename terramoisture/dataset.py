"""
SoilMoistureDataset: one sample per (station, year, day-of-year).

Each sample holds pooled TerraMind token pyramids and the anchor scene's L12 tokens, the most
recent raw imagery at 20 m, daily drivers, and two targets: ISMN soil moisture at the station
and the Landsat surface temperature pattern at 100 m.

Four read-only stores:

  ZARR_ROOT   token store     era5/values18, sif, twsa, labels, soil
  CACHE_ROOT  model cache     built by prepare_s48_cache.py from ZARR_ROOT:
              {cat}/{station}/pyr.npz          pyramids (N,4,768), valid-token counts, dates,
                                               DEM/LULC pyramids
              {cat}/{station}/{orbit}_l12.npy  (N,196,768) fp16 anchor tokens
              {cat}/{station}/s2_cm.npy        (N_s2,224,224) u1 cloud classes per S2 date,
                                               255 where no mask exists
              The cache only re-chunks the token store for fast per-sample reads.
  RAW_ROOT    raw imagery     {station}.zarr  s2/data (N,12,224,224) i2 DN,
                              s1_{asc,desc}/data (N,2,224,224) f2 dB, dem/data,
                              lulc/data (Y,224,224) u1 TerraMind indices
  LST_ROOT    Landsat target  {cat}/{station}/LANDSAT_ST/{station}_lst22.npz,
                              built by a script not included in this release

"Most recent" means on or before day D. The Landsat scene on day D is a target, never an input.

Missing data is treated as invalid: an S2 date with no cloud mask, an orbit with no token mask,
a station with no QC source. Each such case is counted and printed at the end of __init__.
"""

import json
import os
import random
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

from splits_config import TRAIN_YEARS, category_of, station_dir_name

# Data stores. TERRAMOISTURE_DATA sets a common base directory. ZARR_ROOT, S48_CACHE_ROOT and
# RAW_ZARR_ROOT override single stores (for example a regional prediction grid).
DATA_BASE  = Path(os.environ.get("TERRAMOISTURE_DATA", "data"))
ZARR_ROOT  = Path(os.environ.get("ZARR_ROOT", str(DATA_BASE / "zarr")))
CACHE_ROOT_DEFAULT = DATA_BASE / "s48cache"
# S48_CACHE_ROOT can point at a /dev/shm copy of the cache for faster random reads.
CACHE_ROOT = Path(os.environ.get("S48_CACHE_ROOT", str(CACHE_ROOT_DEFAULT)))
RAW_ROOT   = Path(os.environ.get("RAW_ZARR_ROOT", str(DATA_BASE / "satellite_zarr")))
LST_ROOT   = DATA_BASE / "lst"
# A token store and its cache must be overridden together, so that a store is never paired
# with another store's cache.
if "ZARR_ROOT" in os.environ and "S48_CACHE_ROOT" not in os.environ:
    raise RuntimeError("ZARR_ROOT is set but S48_CACHE_ROOT is not. Set both.")
FINE_STATS_PATH = Path(__file__).resolve().parent / "csvs" / "fine_stats.json"

# torch.from_numpy warns on read-only memmaps. Those tensors are copied before use.
warnings.filterwarnings("ignore", message=".*not writable.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*non-writeable.*", category=UserWarning)

# ── Constants ────────────────────────────────────────────────────────────────

# 18 daily ERA5-Land features. Skin temperature is left out because it is close to the
# Landsat surface temperature target. Radiation and precipitation are daily sums (J m-2, m),
# which depend little on where the UTC day boundary falls.
ERA5_VARS = [
    "t2m_mean",  "t2m_min",  "t2m_max",
    "d2m_mean",  "d2m_min",  "d2m_max",
    "u10_mean",  "u10_min",  "u10_max",
    "v10_mean",  "v10_min",  "v10_max",
    "sp_mean",   "sp_min",   "sp_max",
    "tp_sum", "ssrd_sum", "strd_sum",
]  # 18 features

# Zarr array holding the 18 columns of ERA5_VARS, in that order. Pointing it at another
# array needs a matching ERA5_VARS, or the columns are misnamed without an error.
ERA5_ARRAY = "era5/values18"

SM_DEPTHS = ["0-10", "10-30", "30-100"]  # n_depths = 3

S2_BAND_INDICES = list(range(12))  # all 12 S2L2A bands (no B10)

PREC_IDX = ERA5_VARS.index("tp_sum")

# 14x14 token grid over a 224 px tile: patch k covers pixels [16k, 16k+16).
TOKEN_GRID    = 14
N_TOKENS      = TOKEN_GRID * TOKEN_GRID          # 196
STATION_TOKEN = (112 // 16) * TOKEN_GRID + (112 // 16)   # 105

MAX_S2 = 60
MAX_S1 = 40

HIST_ORBITS = ("s2", "s1_asc", "s1_desc")
ANCHOR_ORBIT_ID = {"s2": 0, "s1_asc": 1, "s1_desc": 2}

# ── Cloud-mask class table ───────────────────────────────────────────────────
# Classes of the SEnSeIv2-SegFormerB2 cloud mask (cloud_masking_inference.py). These are not
# Sentinel-2 SCL codes:
#
#     0   land / clear
#     1   water
#     2   snow / ice
#     3   thin cloud          <- bad
#     4   thick cloud         <- bad
#     5   cloud shadow        <- bad
#     255 nodata              <- bad
CM_BAD_CLASSES = [3, 4, 5, 255]

# Largest bad fraction of a 16x16 patch for a valid token (at most two bad pixels).
CM_MAX_BAD_FRAC = 0.01

# S1 orbit identity. Ascending and descending backscatter differ (incidence angle, look
# azimuth), so the orbit is passed to the model.
ORBIT_ASC, ORBIT_DESC = 0, 1
_ORBIT_ID = {"s1_asc": ORBIT_ASC, "s1_desc": ORBIT_DESC}

# labels/qc values. QC_NO_SOURCE marks a station whose source data had no QC flag.
QC_OBSERVED   = 0
QC_NO_SOURCE  = 255

# A soil channel that is NaN over the whole 74x74 patch is set to the dataset mean and
# flagged. Stations with more such channels than this are dropped.
MAX_DEAD_SOIL_CHANNELS = 2

# ── Fine imagery, must match the FINE_* layout in model.py ────
FINE_CH        = 19          # S2 10 bands + valid + age | S1 VV VH valid age orbit | DEM valid
FINE_S2        = slice(0, 12)    # 10 bands | s2_valid | s2_age
FINE_S1        = slice(12, 17)   # VV | VH | s1_valid | s1_age | orbit
FINE_DEM       = slice(17, 19)   # DEM | dem_valid
LULC_PAD       = 10          # TerraMind index 0 (nodata) and >9 map here
LST_N          = 22
LST_LEVEL_MIN_CELLS = 10     # min valid 100 m cells for a tile-mean (level) target
T2M_MEAN_IDX   = ERA5_VARS.index("t2m_mean")

# Input groups `withhold` removes from every sample, in training and evaluation.
# sat = 160 m S2/S1 history + anchor, fine = 20 m S2+S1, dem = tokens + fine DEM channels,
# lulc = tokens + 10 m LULC map,
# sif_twsa = both scarce drivers. Uses the same zeros and flags as the training dropout.
WITHHOLD_GROUPS = ("sat", "fine", "dem", "lulc", "soil", "era5", "sif_twsa")


def parse_withhold(value) -> tuple:
    """Parse "sat,dem" or ["sat", "dem"] into a tuple of groups. Empty gives ()."""
    if not value:
        return ()
    items = value.split(",") if isinstance(value, str) else list(value)
    out = tuple(dict.fromkeys(str(g).strip() for g in items if str(g).strip()))
    bad = [g for g in out if g not in WITHHOLD_GROUPS]
    if bad:
        raise ValueError(f"withhold: unknown group(s) {bad}; allowed {list(WITHHOLD_GROUPS)}")
    return out


def withheld_violations(sample: dict, groups) -> list:
    """Withheld `groups` that are still present in a sample. Empty list if none."""
    bad = []
    z = lambda k: not bool(torch.as_tensor(sample[k]).any())
    for g in parse_withhold(groups):
        if g == "sat":
            ok = (not bool(sample["anchor_found"])
                  and all(z(k) for k in ("anchor_l12", "anchor_rel_pos", "anchor_orbit",
                                         "s2_pyr", "s2_valid", "s2_doys", "s2_rel_pos",
                                         "s1_pyr", "s1_valid", "s1_doys", "s1_rel_pos", "s1_orbit")))
        elif g == "fine":
            ok = not bool(sample["fine"][FINE_S2].any()) and not bool(sample["fine"][FINE_S1].any())
        elif g == "dem":
            ok = z("dem_pyr") and not bool(sample["dem_valid"]) and not bool(sample["fine"][FINE_DEM].any())
        elif g == "lulc":
            ok = z("lulc_pyr") and not bool(sample["lulc_valid"]) and bool((sample["lulc"] == LULC_PAD).all())
        elif g == "soil":
            ok = z("soil_patch") and not bool(sample["soil_valid"])
        elif g == "era5":
            ok = z("era5") and z("era5_doys")
        else:                                         # sif_twsa
            ok = z("sif_valid") and z("twsa_valid")
        if not ok:
            bad.append(g)
    return bad


# ── Helpers ──────────────────────────────────────────────────────────────────

def _rel_pos(acq_doy: int, acq_year: int, target_doy: int, target_year: int) -> int:
    """Position in the 365-day window: 0 = oldest, 364 = target day. Leap-year safe."""
    acq_dt    = datetime(acq_year,    1, 1) + timedelta(days=acq_doy    - 1)
    target_dt = datetime(target_year, 1, 1) + timedelta(days=target_doy - 1)
    return 364 - (target_dt - acq_dt).days


def _window_datetimes(year: int, target_doy: int) -> tuple[datetime, datetime]:
    """(window_start, target_date) of the 365-day window, inclusive, leap-year safe."""
    target_date  = datetime(year, 1, 1) + timedelta(days=target_doy - 1)
    window_start = target_date - timedelta(days=364)
    return window_start, target_date


def _in_window(date_str: str, window_start: datetime, target_date: datetime) -> bool:
    """True if date_str (YYYYMMDD) falls in [window_start, target_date]."""
    try:
        dt = datetime.strptime(date_str[:8], "%Y%m%d")
        return window_start <= dt <= target_date
    except ValueError:
        return False



def _date_to_int(dt) -> int:
    """Convert datetime-like to YYYYMMDD int."""
    return dt.year * 10000 + dt.month * 100 + dt.day


def _window_ints(year: int, target_doy: int) -> tuple[int, int]:
    """Return (start_int, end_int) as YYYYMMDD ints for the 365-day rolling window."""
    ws, td = _window_datetimes(year, target_doy)
    return _date_to_int(ws), _date_to_int(td)



# ── Zarr helpers ─────────────────────────────────────────────────────────────

def _open_zarr(station_dir: Path, category: str) -> zarr.Group | None:
    """Open a station's token store, or None if it has no .complete marker."""
    path = ZARR_ROOT / category / station_dir.name
    if not (path / ".complete").exists():
        return None
    try:
        return zarr.open_consolidated(str(path), mode="r")
    except KeyError:
        return zarr.open_group(str(path), mode="r")


def _load_zarr_era5(zg: zarr.Group):
    """ERA5 as (values (N,18), date_ints, doys), or None."""
    if ERA5_ARRAY not in zg:
        return None
    return (
        zg[ERA5_ARRAY][:],
        zg["era5/date_ints"][:],
        zg["era5/doys"][:],
    )


def _load_zarr_sif(zg: zarr.Group):
    """SIF as (values (N,), date_ints, doys), or None."""
    if "sif/values" not in zg:
        return None
    return (
        zg["sif/values"][:],
        zg["sif/date_ints"][:],
        zg["sif/doys"][:],
    )


def _load_zarr_twsa(zg: zarr.Group):
    """TWSA as (values (N,), date_ints, doys), or None."""
    if "twsa/lwe" not in zg:
        return None
    return (
        zg["twsa/lwe"][:],
        zg["twsa/date_ints"][:],
        zg["twsa/doys"][:],
    )


def _load_zarr_labels(zg: zarr.Group, strict: bool = False):
    """Labels as (sm_np, depths, times, qc_np), or None.

    qc_np: 0 = observed, 1 = gap-filled, 2 = still missing, 255 = no QC source.
    qc may be longer than sm when sm was trimmed at the front. Its trailing columns are then
    used, which is valid only if the dates are a contiguous daily span. If they are not,
    `strict` raises, otherwise a warning is printed. A qc shorter than sm always raises.
    """
    if "labels/sm" not in zg:
        return None
    sm_np  = zg["labels/sm"][:]                        # (n_depths, n_days) float32
    depths = [str(d) for d in zg["labels/depths"][:]]
    dates  = [str(d) for d in zg["labels/dates"][:]]
    times  = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    qc_np  = zg["labels/qc"][:] if "labels/qc" in zg else None  # (n_depths, n_days) uint8

    if len(dates) != sm_np.shape[1]:
        raise ValueError(
            f"labels/dates has {len(dates)} entries but labels/sm has {sm_np.shape[1]} "
            f"columns in {getattr(zg.store, 'path', '<zarr>')} — the label block is "
            f"internally inconsistent, no alignment can be recovered."
        )
    if qc_np is not None and qc_np.shape[1] != sm_np.shape[1]:
        n_sm, n_qc = sm_np.shape[1], qc_np.shape[1]
        where = getattr(zg.store, 'path', '<zarr>')

        if n_qc < n_sm:
            # A shorter qc cannot be aligned with sm.
            raise ValueError(
                f"labels/qc has {n_qc} columns against {n_sm} in labels/sm ({where}). "
                f"qc is SHORTER than sm, so no trim can align them — the label block is "
                f"corrupt. Rebuild the label block for this station."
            )

        # qc is longer: the trailing slice aligns only if `dates` is a gapless daily span.
        contiguous = (len(times) >= 2
                      and (times[-1] - times[0]).days + 1 == len(times)
                      and bool((np.diff(times.values.astype("datetime64[D]")).astype(int) == 1).all()))
        if not contiguous:
            msg = (f"labels/qc has {n_qc} columns against {n_sm} in labels/sm ({where}) and "
                   f"labels/dates is NOT a contiguous daily span, so the front-trim that "
                   f"normally explains the difference cannot be verified. Refusing to guess "
                   f"the offset — a wrong guess trains gap-filled days as observed.")
            if strict:
                raise ValueError(msg)
            print(f"  [labels] WARNING: {msg}")

        qc_np = qc_np[:, -n_sm:]
    return sm_np, depths, times, qc_np


def _load_driver_stats(path):
    """Load driver_stats.json: mean/std for SIF, TWSA and the 21 soil channels, and label_mean.

    Raises if the file or any block is missing.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"driver stats not found at {p}. SIF, TWSA and the soil patch must be z-scored "
            f"exactly as ERA5 is. Use the shipped "
            f"csvs/driver_stats.json. Refusing to fall back to identity "
            f"normalisation."
        )
    with open(p) as f:
        st = json.load(f)
    for k in ("sif", "twsa", "soil"):
        if k not in st or "mean" not in st[k] or "std" not in st[k]:
            raise KeyError(
                f"{p} is missing a complete '{k}' block (needs 'mean' and 'std') — "
                f"use the shipped csvs/driver_stats.json."
            )
    # label_mean (per depth) initialises the output head biases in train.py.
    missing = [d for d in SM_DEPTHS if d not in st.get("label_mean", {})]
    if missing:
        raise KeyError(
            f"{p} is missing label_mean for {missing} (needs one entry per SM_DEPTHS "
            f"bin: {SM_DEPTHS}). Use the shipped csvs/driver_stats.json. train.py "
            f"reads this to initialise the per-depth head biases."
        )
    return st



# ── Pyramids and the model cache ─────────────────────────────────────────────

def _cpu_pyramid_pool(l12: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean of L12 tokens over four nested windows around the tile centre.

    l12:        (M, 196, 768) fp16
    token_mask: (M, 14, 14)   bool, True = valid patch
    returns:    (M, 4, 768)   fp32, centre 2x2 / 6x6 / 10x10 / 14x14 tokens
    """
    M, N_tok, D = l12.shape
    G    = int(N_tok ** 0.5)
    g    = l12.float().reshape(M, G, G, D)
    v    = token_mask.float().unsqueeze(-1)

    half   = G // 2
    widths = [max(1, G * (i + 1) // 8) for i in range(4)]

    def _pool(w):
        rs, re = half - w, half + w
        rg = g[:, rs:re, rs:re, :]
        rv = v[:, rs:re, rs:re, :]
        return (rg * rv).sum(dim=(1, 2)) / rv.sum(dim=(1, 2)).clamp(min=1)

    return torch.stack([_pool(w) for w in widths], dim=1)


def _cm_token_mask(cm: np.ndarray) -> np.ndarray:
    """(N, 224, 224) cloud classes -> (N, 14, 14) bool, True where a patch is clear enough."""
    n   = cm.shape[0]
    bad = np.isin(cm[:, :224, :224].reshape(n, 14, 16, 14, 16), CM_BAD_CLASSES).mean(axis=(2, 4))
    return bad <= CM_MAX_BAD_FRAC


def build_station_cache(zg: zarr.Group, out_dir: Path) -> dict:
    """Write one station's model cache from its token store (used by prepare_s48_cache.py).

    An acquisition is marked fully invalid if it is S2 without a cloud mask, S1 without a
    token mask, or has any non-finite token. Invalid acquisitions are never read.
    Returns a dict of counts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, rep = {}, {}

    cm_arr, cm_idx = None, {}
    if "cm/masks" in zg and "cm/dates" in zg:
        cm_arr = zg["cm/masks"][:]
        cm_idx = {str(d): i for i, d in enumerate(zg["cm/dates"][:])}

    for orbit in HIST_ORBITS:
        if f"{orbit}/l12" not in zg or f"{orbit}/dates" not in zg:
            continue
        dates = [str(d) for d in zg[f"{orbit}/dates"][:]]
        l12   = np.asarray(zg[f"{orbit}/l12"][:])                     # (N, 196, 768) f16
        N     = len(dates)
        if orbit == "s2":
            cm_al = np.full((N, 224, 224), 255, dtype=np.uint8)
            for i, d in enumerate(dates):
                j = cm_idx.get(d)
                if j is not None:
                    cm_al[i] = cm_arr[j, :224, :224]
            tm = _cm_token_mask(cm_al)
            np.save(out_dir / "s2_cm.npy", cm_al)
            rep["s2_no_cm"] = int(sum(d not in cm_idx for d in dates))
        elif f"{orbit}/token_mask" in zg:
            tm = np.asarray(zg[f"{orbit}/token_mask"][:]).astype(bool)
        else:
            tm = np.zeros((N, 14, 14), dtype=bool)
            rep[f"{orbit}_no_token_mask"] = N

        finite = np.isfinite(l12.reshape(N, -1)).all(axis=1)
        tm     = tm & finite[:, None, None]
        l12    = np.where(finite[:, None, None], l12, np.float16(0))
        rep[f"{orbit}_nonfinite"] = int((~finite).sum())

        pyr = np.empty((N, 4, 768), dtype=np.float16)
        for b0 in range(0, N, 64):
            b1 = min(b0 + 64, N)
            pyr[b0:b1] = _cpu_pyramid_pool(torch.from_numpy(l12[b0:b1]),
                                           torch.from_numpy(tm[b0:b1])).numpy()
        np.save(out_dir / f"{orbit}_l12.npy", l12)
        arrays[f"{orbit}_pyr"]       = pyr
        arrays[f"{orbit}_nvalid"]    = tm.reshape(N, -1).sum(1).astype(np.int16)
        arrays[f"{orbit}_date_ints"] = np.array([int(d[:8]) for d in dates], dtype=np.int32)
        rep[f"{orbit}_n"] = N

    for key in ("dem", "lulc"):
        tm_key = f"{key}_token_mask"
        ok = key in zg and tm_key in zg
        l12 = np.asarray(zg[key][:]) if key in zg else np.zeros((196, 768), np.float16)
        tm  = (np.asarray(zg[tm_key][:]).astype(bool) if ok else np.zeros((14, 14), bool))
        tm  = tm & bool(np.isfinite(l12).all())
        arrays[f"{key}_pyr"] = _cpu_pyramid_pool(
            torch.from_numpy(np.nan_to_num(l12))[None], torch.from_numpy(tm)[None]
        )[0].numpy().astype(np.float16)
        arrays[f"{key}_ok"] = np.array(bool(tm.any()))
        rep[f"{key}_ok"] = bool(tm.any())

    # pyr.npz is written last and renamed into place, so it marks a complete cache.
    tmp = out_dir / "pyr.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.rename(out_dir / "pyr.npz")
    return rep


def _load_station_cache(cache_dir: Path, fine: bool = True) -> dict | None:
    """Load a station cache: pyr.npz in memory, l12 and cloud masks as memmaps. None if absent."""
    p = cache_dir / "pyr.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        c = {k: z[k] for k in z.files}
    for orbit in HIST_ORBITS:
        f = cache_dir / f"{orbit}_l12.npy"
        if f"{orbit}_pyr" in c and f.exists():
            c[f"{orbit}_l12"] = np.load(f, mmap_mode="r")
    f = cache_dir / "s2_cm.npy"
    if f.exists():
        c["s2_cm"] = np.load(f, mmap_mode="r")
    if fine:
        _attach_fine(c, cache_dir)
    return c


def _fine_stats_sha() -> str:
    import hashlib
    return hashlib.sha256(FINE_STATS_PATH.read_bytes()).hexdigest()[:16]


def _attach_fine(c: dict, cache_dir: Path) -> None:
    """Attach precomputed fine inputs (prepare_fine_cache.py) if fine_meta.npz exists.

    Raises if they were built with a different fine_stats.json.
    """
    p = cache_dir / "fine_meta.npz"
    if not p.exists():
        return
    with np.load(p) as z:
        meta = {k: z[k] for k in z.files}
    if str(meta["fine_stats_sha"]) != _fine_stats_sha():
        raise RuntimeError(f"{p}: built with fine_stats sha {meta['fine_stats_sha']}, current "
                           f"{_fine_stats_sha()} — rerun prepare_fine_cache.py")
    cand = meta["s2_cand"].astype(np.int64)                      # (K, 3) date, raw_row, tok_row
    c["fine_s2_cands"] = [(int(d), int(r), int(t), k) for k, (d, r, t) in enumerate(cand)]
    if len(cand):
        c["fine_s2"] = np.load(cache_dir / "fine_s2.npy", mmap_mode="r")
    else:
        c["fine_s2"] = np.zeros((0, 11, 112, 112), np.float16)
    for key in ("s1_asc", "s1_desc"):
        c[f"fine_{key}_dates"] = meta[f"{key}_dates"].astype(np.int64)
        f = cache_dir / f"fine_{key}.npy"
        if len(c[f"fine_{key}_dates"]):
            c[f"fine_{key}"] = np.load(f, mmap_mode="r")
    c["fine_dem"]        = meta["dem"]
    c["fine_lulc_years"] = meta["lulc_years"].astype(np.int32)
    c["fine_lulc"]       = meta["lulc"]


def _int_to_date(d: int) -> datetime:
    return datetime(d // 10000, (d // 100) % 100, d % 100)


def _target_date(year: int, doy: int) -> datetime:
    return datetime(year, 1, 1) + timedelta(days=doy - 1)


def _candidates(cache: dict, orbits, start_int: int, end_int: int):
    """(date_int, orbit, idx, nvalid) for every usable acquisition in [start, end]."""
    out = []
    for orbit in orbits:
        di = cache.get(f"{orbit}_date_ints")
        if di is None:
            continue
        nv  = cache[f"{orbit}_nvalid"]
        idx = np.where((di >= start_int) & (di <= end_int) & (nv > 0))[0]
        out.extend((int(di[i]), orbit, int(i), int(nv[i])) for i in idx)
    return out


def load_history(cache: dict, orbits, year: int, doy: int, max_acq: int):
    """Pooled-pyramid history over the 365-day window ending on day D.

    Oldest first, padding at the end. Orbits are merged by date.
    Returns (pyr (T,4,768) fp16, doys (T,), valid (T,) bool, rel_pos (T,), orbit (T,) long).
    """
    start_int, end_int = _window_ints(year, doy)
    ent = sorted(_candidates(cache, orbits, start_int, end_int))[-max_acq:]
    pyr     = torch.zeros(max_acq, 4, 768, dtype=torch.float16)
    doys    = torch.zeros(max_acq, dtype=torch.long)
    rel_pos = torch.zeros(max_acq, dtype=torch.long)
    orbit   = torch.zeros(max_acq, dtype=torch.long)
    for k, (dint, orb, i, _) in enumerate(ent):
        dt = _int_to_date(dint)
        pyr[k]     = torch.from_numpy(np.array(cache[f"{orb}_pyr"][i]))
        doys[k]    = dt.timetuple().tm_yday
        rel_pos[k] = _rel_pos(doys[k].item(), dt.year, doy, year)
        orbit[k]   = _ORBIT_ID.get(orb, 0)
    return pyr, doys, doys > 0, rel_pos, orbit


def select_anchor(cache: dict, year: int, doy: int, orbits=HIST_ORBITS):
    """Pick the anchor scene: the most recent fully clear acquisition on or before D, else
    the most recent usable one. `orbits` limits the candidate sensors.

    Returns (l12 (196,768) fp16, rel_pos, orbit_id, found bool).
    """
    start_int, end_int = _window_ints(year, doy)
    cands = _candidates(cache, orbits, start_int, end_int)
    if not cands:
        return torch.zeros(196, 768, dtype=torch.float16), 0, 0, False
    clear = [c for c in cands if c[3] == N_TOKENS]
    dint, orb, i, _ = max(clear or cands, key=lambda c: (c[0], -ANCHOR_ORBIT_ID[c[1]]))
    dt  = _int_to_date(dint)
    l12 = torch.from_numpy(np.array(cache[f"{orb}_l12"][i]))
    return l12, _rel_pos(dt.timetuple().tm_yday, dt.year, doy, year), ANCHOR_ORBIT_ID[orb], True


# ── Fine imagery ─────────────────────────────────────────────────────────────

def _load_fine_stats(path: Path = FINE_STATS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — it carries the TerraMind normalisation "
                                f"constants for the fine path and is SHA'd into CONFIG.")
    st = json.loads(path.read_text())
    keep = st["s2"]["keep_idx"]
    return {
        "s2_keep": np.asarray(keep, dtype=np.int64),
        "s2_mean": np.asarray(st["s2"]["mean"], np.float32)[keep][:, None, None],
        "s2_std":  np.asarray(st["s2"]["std"],  np.float32)[keep][:, None, None],
        "s1_mean": np.asarray(st["s1"]["mean"], np.float32)[:, None, None],
        "s1_std":  np.asarray(st["s1"]["std"],  np.float32)[:, None, None],
        "dem_mean": float(st["dem"]["mean"][0]),
        "dem_std":  float(st["dem"]["std"][0]),
        "dem_nodata_below": float(st["dem"]["nodata_below_m"]),
        "max_age": float(st["max_age_days"]),
    }


_IO_POOL, _IO_POOL_KEY = None, None


def _io_pool(n: int):
    """One thread pool per process, since a pool inherited through fork has no threads."""
    global _IO_POOL, _IO_POOL_KEY
    key = (os.getpid(), n)
    if _IO_POOL_KEY != key:
        from concurrent.futures import ThreadPoolExecutor
        _IO_POOL, _IO_POOL_KEY = ThreadPoolExecutor(max_workers=n), key
    return _IO_POOL


DEM_ASINH_KNEE_M = 1.0   # fine DEM channel: asinh((elev - tile mean) / 1 m) / 4, clipped +/-2.5
DEM_ASINH_SCALE  = 4.0
DEM_ASINH_CLIP   = 2.5


def _pool2(x: np.ndarray, m: np.ndarray):
    """Masked 2x2 mean: (C,224,224) values + (224,224) valid -> (C,112,112), valid frac.

    Cells with no valid pixel are 0.0.
    """
    C  = x.shape[0]
    mf = m.astype(np.float32)
    s  = (x * mf).reshape(C, 112, 2, 112, 2).sum(axis=(2, 4))
    n  = mf.reshape(112, 2, 112, 2).sum(axis=(1, 3))
    out = np.where(n > 0, s / np.maximum(n, 1.0), 0.0).astype(np.float32)
    return out, (n / 4.0).astype(np.float32)


def _raw_dates(rg, key: str) -> np.ndarray:
    if rg is None or f"{key}/dates" not in rg:
        return np.zeros(0, dtype=np.int32)
    return np.array([int(bytes(d).decode()[:8]) if isinstance(d, (bytes, np.bytes_))
                     else int(str(d)[:8]) for d in rg[f"{key}/dates"][:]], dtype=np.int32)


# ── Fine per-scene processing, shared by build_fine and prepare_fine_cache.py ──────
# The cached and on-the-fly paths give bit-identical fp16 output.

def fine_s2_scene(x_raw, cm, fs: dict) -> np.ndarray:
    """Raw S2 (12,224,224) + cloud classes (224,224) -> (11,112,112) f32 at 20 m.

    10 z-scored bands then the valid fraction. Use only if [10].any().
    """
    out = np.zeros((11, 112, 112), dtype=np.float32)
    x = np.asarray(x_raw, dtype=np.float32)[fs["s2_keep"]]                   # (10,224,224)
    m = (x != 0).all(axis=0) & ~np.isin(np.asarray(cm), CM_BAD_CLASSES)
    x = (x - fs["s2_mean"]) / fs["s2_std"]
    pooled, frac = _pool2(x, m)
    out[0:10] = pooled
    out[10] = frac
    return out


def fine_s1_scene(x_raw, fs: dict) -> np.ndarray:
    """Raw S1 (2,224,224) dB -> (3,112,112) f32 at 20 m.

    z-scored VV, VH (2x2 mean in linear power) then the valid fraction. Use only if [2].any().
    """
    out = np.zeros((3, 112, 112), dtype=np.float32)
    x = np.asarray(x_raw, dtype=np.float32)
    m = np.isfinite(x).all(axis=0) & (x != 0).all(axis=0)
    lin = np.where(m, np.power(10.0, np.where(m, x, 0.0) / 10.0), 0.0)
    pooled, frac = _pool2(lin, m)
    if frac.any():
        db = 10.0 * np.log10(np.maximum(pooled, 1e-10))
        z = (db - fs["s1_mean"]) / fs["s1_std"]
        out[0:2] = np.where(frac > 0, z, 0.0)
        out[2] = frac
    return out


def fine_dem_static(x_raw, fs: dict) -> np.ndarray:
    """Raw DEM (224,224) m -> (2,112,112) f32: relief relative to the tile mean, then valid frac.

    asinh keeps small relief visible on flat tiles and compresses large relief. Absolute
    elevation reaches the model through the DEM tokens. Use only if [1].any().
    """
    out = np.zeros((2, 112, 112), dtype=np.float32)
    x = np.asarray(x_raw, dtype=np.float32)[None]
    m = np.isfinite(x[0]) & (x[0] > fs["dem_nodata_below"])
    if not np.any(x[0][m] != 0):
        m[:] = False                          # an all-zero raster is the fill value, not sea level
    pooled, frac = _pool2(np.where(m, x, 0.0), m)                # metres, masked 2x2 mean
    if frac.any():
        v = frac > 0
        rel = np.arcsinh((pooled[0] - pooled[0][v].mean()) / DEM_ASINH_KNEE_M) / DEM_ASINH_SCALE
        out[0] = np.where(v, np.clip(rel, -DEM_ASINH_CLIP, DEM_ASINH_CLIP), 0.0)
        out[1] = frac
    return out


def lulc_remap(a) -> np.ndarray:
    a = np.asarray(a)
    return np.where((a >= 1) & (a <= 9), a, LULC_PAD).astype(np.uint8)


def _pick_s2(dates_ok: list, nv, start_int: int, end_int: int):
    """Most recent S2 candidate in the window, fully clear preferred, or None.

    dates_ok: [(date_int, raw_row, tok_row[, storage_row])].
    """
    cands = [c for c in dates_ok if start_int <= c[0] <= end_int and nv[c[2]] > 0]
    if not cands:
        return None
    clear = [c for c in cands if nv[c[2]] == N_TOKENS]
    return max(clear or cands)


def _pick_s1(dates_by_key: dict, start_int: int, end_int: int):
    best = None
    for key in ("s1_asc", "s1_desc"):
        d = dates_by_key[key]
        sel = np.where((d >= start_int) & (d <= end_int))[0]
        if len(sel):
            ri = int(sel[np.argmax(d[sel])])
            cand = (int(d[ri]), -_ORBIT_ID[key], key, ri)
            best = cand if best is None or cand > best else best
    return best


def _pick_lulc_year(ly, year: int):
    before = np.where(ly < year)[0]
    yi = int(before[np.argmax(ly[before])]) if len(before) else int(np.argmin(ly))
    return yi, not len(before)


def build_fine(raw: dict | None, cache: dict, year: int, doy: int, fs: dict):
    """The 19-channel fine tensor at 20 m and the 10 m LULC raster for (station, day D).

    raw: {"zg", "s2", "s1_asc", "s1_desc" (date-int arrays), "lulc_years", "has_dem"} or None

    S2   most recent scene with a cloud mask in the 365-day window, fully clear preferred.
         Pixel valid = all kept bands non-zero and cloud class not in CM_BAD_CLASSES.
    S1   most recent pass of either orbit. Valid = finite and non-zero in both bands.
    DEM  static. Valid = finite and above the nodata floor.
    LULC latest year before D's year, else the earliest year available (`lulc_lookahead`).

    Uses the precomputed scenes from the station cache if present, else reads raw imagery.
    Both give the same output.

    Returns (fine (19,112,112) fp16, lulc (224,224) u1, info dict).
    """
    fine = np.zeros((FINE_CH, 112, 112), dtype=np.float32)
    lulc = np.full((224, 224), LULC_PAD, dtype=np.uint8)
    info = {"s2": False, "s1": False, "dem": False, "lulc": False, "lulc_lookahead": False}
    pre = "fine_s2" in cache
    if raw is None and not pre:
        return torch.from_numpy(fine.astype(np.float16)), torch.from_numpy(lulc), info
    start_int, end_int = _window_ints(year, doy)
    tdate = _target_date(year, doy)

    # ── S2 ──
    if pre:
        pick = _pick_s2(cache["fine_s2_cands"], cache["s2_nvalid"], start_int, end_int)
        # cands are (date, raw_row, tok_row, storage_row)
        s2 = None if pick is None else np.asarray(cache["fine_s2"][pick[3]], dtype=np.float32)
    else:
        s2_dates, pick, s2 = raw["s2"], None, None
        if len(s2_dates) and "s2_date_ints" in cache and "s2_cm" in cache:
            tok_idx = {int(d): i for i, d in enumerate(cache["s2_date_ints"])}
            ok = [(int(d), ri, tok_idx[int(d)]) for ri, d in enumerate(s2_dates) if int(d) in tok_idx]
            pick = _pick_s2(ok, cache["s2_nvalid"], start_int, end_int)
            if pick is not None:
                s2 = fine_s2_scene(raw["zg"]["s2/data"][pick[1]], cache["s2_cm"][pick[2]], fs)
    if s2 is not None and s2[10].any():
        fine[0:11] = s2
        fine[11]   = (s2[10] > 0) * (tdate - _int_to_date(pick[0])).days / fs["max_age"]
        info["s2"] = True

    # ── S1 ──
    s1_dates = ({k: cache[f"fine_{k}_dates"] for k in ("s1_asc", "s1_desc")} if pre
                else {k: raw[k] for k in ("s1_asc", "s1_desc")})
    best = _pick_s1(s1_dates, start_int, end_int)
    if best is not None:
        dint, _, key, ri = best
        s1 = (np.asarray(cache[f"fine_{key}"][ri], dtype=np.float32) if pre
              else fine_s1_scene(raw["zg"][f"{key}/data"][ri], fs))
        if s1[2].any():
            fine[12:15] = s1
            fine[15]    = (s1[2] > 0) * (tdate - _int_to_date(dint)).days / fs["max_age"]
            fine[16]    = (s1[2] > 0) * float(_ORBIT_ID[key])
            info["s1"]  = True

    # ── DEM ──
    dem = (np.asarray(cache["fine_dem"], dtype=np.float32) if pre
           else (fine_dem_static(raw["zg"]["dem/data"][0], fs) if raw["has_dem"] else None))
    if dem is not None and dem[1].any():
        fine[17:19] = dem
        info["dem"] = True

    # ── LULC ──
    ly = cache["fine_lulc_years"] if pre else raw["lulc_years"]
    if len(ly):
        yi, info["lulc_lookahead"] = _pick_lulc_year(ly, year)
        lulc = (np.asarray(cache["fine_lulc"][yi]) if pre else lulc_remap(raw["zg"]["lulc/data"][yi]))
        info["lulc"] = bool((lulc != LULC_PAD).any())

    return torch.from_numpy(fine.astype(np.float16)), torch.from_numpy(lulc), info


def _open_raw(dir_name: str) -> dict | None:
    """Open a station's raw imagery store and read its date tables. None if absent."""
    p = RAW_ROOT / f"{dir_name}.zarr"
    if not p.exists():
        return None
    try:
        rg = zarr.open_consolidated(str(p), mode="r")
    except KeyError:
        rg = zarr.open_group(str(p), mode="r")        # stores may lack .zmetadata
    return {
        "zg": rg,
        "s2": _raw_dates(rg, "s2") if "s2/data" in rg else np.zeros(0, np.int32),
        "s1_asc": _raw_dates(rg, "s1_asc") if "s1_asc/data" in rg else np.zeros(0, np.int32),
        "s1_desc": _raw_dates(rg, "s1_desc") if "s1_desc/data" in rg else np.zeros(0, np.int32),
        "lulc_years": (np.asarray(rg["lulc/years"][:], dtype=np.int32)
                       if "lulc/data" in rg and "lulc/years" in rg else np.zeros(0, np.int32)),
        "has_dem": "dem/data" in rg,
    }


def _load_lst22(cat: str, dir_name: str):
    """Landsat ST as ({date_int: row}, (n,22,22) f16 Kelvin), or None if absent."""
    p = LST_ROOT / cat / dir_name / "LANDSAT_ST" / f"{dir_name}_lst22.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        arr, dates = z["lst22"], z["dates"]
    return {int(d): i for i, d in enumerate(dates)}, arr

def _zeros_like(x):
    """New all-zero array or tensor with x's shape and dtype."""
    return torch.zeros_like(x) if isinstance(x, torch.Tensor) else np.zeros_like(x)


# ── Soil patch helpers ───────────────────────────────────────────────────────

def fill_soil_nans_with_validity(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaN pixels in a soil patch with their nearest valid neighbour.

    patch: (21, 74, 74) float32
    Returns (filled (21,74,74) float32, channel_valid (21,) bool). An all-NaN channel is set
    to 0.0 and flagged invalid. The caller sets it to the mean again after z-scoring.
    """
    out   = patch.astype(np.float32, copy=True)
    valid = np.ones(out.shape[0], dtype=bool)
    for c in range(out.shape[0]):
        mask = np.isnan(out[c])
        if not mask.any():
            continue
        if mask.all():
            out[c]   = 0.0
            valid[c] = False
            continue
        _, idx = distance_transform_edt(mask, return_indices=True)
        out[c] = out[c][tuple(idx)]
    return out, valid


def fill_soil_nans(patch: np.ndarray) -> np.ndarray:
    """Array-only wrapper around fill_soil_nans_with_validity."""
    return fill_soil_nans_with_validity(patch)[0]



# ── ERA5 rolling slicer (in-memory arrays) ────

def load_era5_rolling(cache_entry, year: int, target_doy: int):
    """Slice ERA5 to the 365-day window ending on the target day, right-aligned.

    cache_entry: (values (N,18) float32, date_ints (N,) int32, doys (N,) int32) or None
    Returns era5 (365, 18) float32, doys (365,) int64 (0 = padding) and rel_pos (365,) int64,
    the age of each row from its real date (364 = target day), so gaps do not shift it.
    """
    n = 365
    if cache_entry is None:
        return (np.zeros((n, len(ERA5_VARS)), dtype=np.float32),
                np.zeros(n, dtype=np.int64),
                np.zeros(n, dtype=np.int64))

    values, date_ints, doy_arr = cache_entry
    start_int, end_int = _window_ints(year, target_doy)
    mask = (date_ints >= start_int) & (date_ints <= end_int)

    era5_win  = values[mask]
    doys_win  = doy_arr[mask].astype(np.int64)
    dates_win = date_ints[mask]

    out_era5 = np.zeros((n, len(ERA5_VARS)), dtype=np.float32)
    out_doys = np.zeros(n, dtype=np.int64)
    out_rel  = np.zeros(n, dtype=np.int64)
    l = min(len(doys_win), n)
    if l == 0:
        return out_era5, out_doys, out_rel
    out_era5[-l:] = era5_win[-l:]
    out_doys[-l:] = doys_win[-l:]

    # Absolute day number per row. The window spans at most two calendar years.
    yrs  = (dates_win[-l:] // 10000).astype(np.int64)
    uy   = np.unique(yrs)
    base = np.array([datetime(int(y), 1, 1).toordinal() for y in uy], dtype=np.int64)
    abs_day    = base[np.searchsorted(uy, yrs)] + doys_win[-l:] - 1
    target_ord = (datetime(year, 1, 1) + timedelta(days=target_doy - 1)).toordinal()
    # 364 = target day, 0 = 364 days before. Padded slots stay 0 and have era5_doys == 0.
    out_rel[-l:] = np.clip(364 - (target_ord - abs_day), 0, 364)
    return out_era5, out_doys, out_rel



# ── SIF rolling slicer (no file I/O) ─────────────────────────────────────────

MAX_SIF  = 50
MAX_TWSA = 12


def load_sif_rolling(cache_entry, year: int, target_doy: int):
    """Last MAX_SIF SIF values in the 365-day window ending on the target day.

    Args:
        cache_entry: (values (N,) float32, date_ints (N,) int32, doys (N,) int32) or None
    Returns:
        vals    : (MAX_SIF, 1) float32
        doys    : (MAX_SIF,) long, absolute day-of-year (for circular_doy_pe)
        rel_pos : (MAX_SIF,) long, 0..364 rolling-window position (for rel_pos_emb)
        valid   : (MAX_SIF,) bool
    """
    vals    = torch.zeros(MAX_SIF, 1, dtype=torch.float32)
    doys    = torch.zeros(MAX_SIF, dtype=torch.long)
    rel_pos = torch.zeros(MAX_SIF, dtype=torch.long)
    valid   = torch.zeros(MAX_SIF, dtype=torch.bool)

    if cache_entry is None:
        return vals, doys, rel_pos, valid

    values, date_ints, doy_arr = cache_entry
    start_int, end_int = _window_ints(year, target_doy)
    mask = (date_ints >= start_int) & (date_ints <= end_int)

    win_vals  = values[mask]
    win_doys  = doy_arr[mask]
    win_dates = date_ints[mask]
    n_win = min(len(win_vals), MAX_SIF)
    win_vals  = win_vals[-n_win:]
    win_doys  = win_doys[-n_win:]
    win_dates = win_dates[-n_win:]

    vals[:n_win, 0] = torch.from_numpy(win_vals)
    doys[:n_win]    = torch.from_numpy(win_doys.astype(np.int64))
    valid[:n_win]   = True
    if n_win > 0:
        acq_years = (win_dates // 10000).astype(np.int32)
        target_dt = datetime(year, 1, 1) + timedelta(days=target_doy - 1)
        rp = np.array([
            364 - (target_dt - (datetime(int(acq_years[i]), 1, 1)
                                + timedelta(days=int(win_doys[i]) - 1))).days
            for i in range(n_win)
        ], dtype=np.int64)
        rel_pos[:n_win] = torch.from_numpy(rp)

    return vals, doys, rel_pos, valid


# ── TWSA rolling slicer (no file I/O) ────────────────────────────────────────

TWSA_AVAILABLE_AFTER_DAYS = 45   # GRACE month usable from time_start + 45 d


def _ints_to_dt64(a) -> np.ndarray:
    """YYYYMMDD ints -> datetime64[D] (vectorised)."""
    a = np.asarray(a, dtype=np.int64)
    ym = (np.asarray(a // 10000 - 1970, dtype="timedelta64[Y]") + np.datetime64("1970", "Y")
          ).astype("datetime64[M]") + np.asarray(a // 100 % 100 - 1, dtype="timedelta64[M]")
    return ym.astype("datetime64[D]") + np.asarray(a % 100 - 1, dtype="timedelta64[D]")


def load_twsa_rolling(cache_entry, year: int, target_doy: int):
    """Monthly TWSA values in the 365-day window that were available by the target day.

    Args:
        cache_entry: (values (N,) float32, date_ints (N,) int32, doys (N,) int32) or None
    Returns:
        vals    : (MAX_TWSA, 1) float32
        doys    : (MAX_TWSA,) long, absolute day-of-year (for circular_doy_pe)
        rel_pos : (MAX_TWSA,) long, 0..364 rolling-window position (for rel_pos_emb)
        valid   : (MAX_TWSA,) bool
    """
    vals    = torch.zeros(MAX_TWSA, 1, dtype=torch.float32)
    doys    = torch.zeros(MAX_TWSA, dtype=torch.long)
    rel_pos = torch.zeros(MAX_TWSA, dtype=torch.long)
    valid   = torch.zeros(MAX_TWSA, dtype=torch.bool)

    if cache_entry is None:
        return vals, doys, rel_pos, valid

    values, date_ints, doy_arr = cache_entry
    start_int, end_int = _window_ints(year, target_doy)
    # A GRACE monthly mean is stamped with its period start, so it is used only from
    # start + 45 d to avoid reading future storage.
    avail = _ints_to_dt64(date_ints) + np.timedelta64(TWSA_AVAILABLE_AFTER_DAYS, "D")
    mask = (date_ints >= start_int) & (avail <= _ints_to_dt64([end_int])[0])

    win_vals  = values[mask]
    win_doys  = doy_arr[mask]
    win_dates = date_ints[mask]
    n_win = min(len(win_vals), MAX_TWSA)
    win_vals  = win_vals[-n_win:]
    win_doys  = win_doys[-n_win:]
    win_dates = win_dates[-n_win:]

    vals[:n_win, 0] = torch.from_numpy(win_vals)
    doys[:n_win]    = torch.from_numpy(win_doys.astype(np.int64))
    valid[:n_win]   = True
    if n_win > 0:
        acq_years = (win_dates // 10000).astype(np.int32)
        target_dt = datetime(year, 1, 1) + timedelta(days=target_doy - 1)
        rp = np.array([
            364 - (target_dt - (datetime(int(acq_years[i]), 1, 1)
                                + timedelta(days=int(win_doys[i]) - 1))).days
            for i in range(n_win)
        ], dtype=np.int64)
        rel_pos[:n_win] = torch.from_numpy(rp)

    return vals, doys, rel_pos, valid



# ── Dataset ──────────────────────────────────────────────────────────────────

class SoilMoistureDataset(Dataset):
    """
    Soil moisture samples, one per (station, year, day-of-year).

    Args:
        splits_csv       : path to station_splits.csv
        era5_stats_path  : path to era5_stats18.json (shipped in csvs/)
        driver_stats_path: path to driver_stats.json (shipped in csvs/).
                           None = driver_stats.json next to era5_stats_path. Required.
        years            : years to include (default TRAIN_YEARS)
        min_obs          : minimum observed SM days per year
        category_filter  : categories to include, e.g. ["sm_only"] (None = all)
        split_filter     : splits to include, e.g. ["train"] (None = all)
        training         : apply ERA5 masking and the dropout options below.
                           Fine-path S2/S1 dropout is done in model.py.
        max_stations     : stop after this many stations with at least one sample (testing)
        era5_require_full_window
                         : admit a sample only if all 365 window days have ERA5 data
        require_lst      : raise if no sample has a Landsat ST target
        predict_all_days : inference only. One sample per calendar day with ERA5 and S2
                           coverage. Labels are optional: `label` is the observed value
                           where there is one, else NaN.
    """

    def __init__(
        self,
        splits_csv:      str,
        era5_stats_path: str,
        years=None,
        min_obs:         int        = 30,
        category_filter: list | None = None,
        split_filter:    list | None = None,
        training:        bool        = True,
        max_stations:    int | None  = None,
        driver_stats_path: str | None = None,
        era5_require_full_window: bool = False,
        require_lst:     bool        = False,
        era5_dropout:    float       = 0.0,
        sif_twsa_dropout: float      = 0.5,
        coarse_dropout:  float       = 0.0,
        static_dropout:  float       = 0.0,
        predict_all_days: bool       = False,
        coarse_dropout_mode: str     = "all",
        fine_group_dropout: float    = 0.0,
        withhold                     = (),
    ):
        self.training = training
        # Groups withheld from every sample, in training and evaluation (WITHHOLD_GROUPS).
        self.withhold = parse_withhold(withhold)
        self.predict_all_days = bool(predict_all_days)
        if self.predict_all_days and training:
            raise ValueError("predict_all_days is inference-only (no labels); pass training=False")
        # Training-only dropout probabilities, drawn per sample:
        # era5_dropout: hide the whole 365-day ERA5 window.
        self.era5_dropout = float(era5_dropout)
        # sif_twsa_dropout: hide SIF and TWSA, each independently.
        self.sif_twsa_dropout = float(sif_twsa_dropout)
        # coarse_dropout: hide all 160 m TerraMind tokens (anchor and S2/S1 history), so spatial
        # structure must come from the 20 m fine path.
        self.coarse_dropout = float(coarse_dropout)
        # static_dropout: hide DEM, LULC and soil, each independently, in both the token and
        # the fine path.
        self.static_dropout = float(static_dropout)
        # coarse_dropout_mode "per_sensor" hides S2 and S1 history independently and re-picks
        # the anchor from the kept sensor. "all" hides S2, S1 and the anchor together.
        # fine_group_dropout: hide both fine S2 and fine S1 together (model.py hides at most one).
        # Together these let every input group be absent in training, as needed for SHAP.
        if coarse_dropout_mode not in ("all", "per_sensor"):
            raise ValueError(f"coarse_dropout_mode must be 'all' or 'per_sensor', got {coarse_dropout_mode!r}")
        self.coarse_dropout_mode = coarse_dropout_mode
        self.fine_group_dropout = float(fine_group_dropout)
        # Groups dropped in the last __getitem__, for a startup check in train.py.
        self._last_drops = {}
        # Default to TRAIN_YEARS so the temporal holdout is never read by accident.
        self.years    = list(years) if years else list(TRAIN_YEARS)

        # ERA5 normalisation stats
        with open(era5_stats_path) as f:
            era5_stats = json.load(f)
        self._era5_means      = np.array(era5_stats["means"],  dtype=np.float32)
        self._era5_stds       = np.array(era5_stats["stds"],   dtype=np.float32)
        self._era5_log1p_prec = bool(era5_stats.get("log1p_precip", False))
        if len(self._era5_means) != len(ERA5_VARS):
            raise ValueError(
                f"{era5_stats_path} has {len(self._era5_means)} columns but {ERA5_ARRAY} has "
                f"{len(ERA5_VARS)}. This loader needs the 18-column "
                f"era5_stats18.json, not the 19-column era5_stats.json.")

        # SIF / TWSA / soil normalisation stats. Raises if absent.
        if driver_stats_path is None:
            driver_stats_path = Path(era5_stats_path).with_name("driver_stats.json")
        _ds = _load_driver_stats(driver_stats_path)
        self._sif_mean   = float(_ds["sif"]["mean"])
        self._sif_std    = float(_ds["sif"]["std"])
        self._twsa_mean  = float(_ds["twsa"]["mean"])
        self._twsa_std   = float(_ds["twsa"]["std"])
        self._soil_mean  = np.asarray(_ds["soil"]["mean"], dtype=np.float32)[:, None, None]
        self._soil_std   = np.asarray(_ds["soil"]["std"],  dtype=np.float32)[:, None, None]
        self.driver_stats = _ds

        self._fine_stats = _load_fine_stats()

        # Raise if a store root is missing or empty, rather than return an empty dataset.
        for root, what in ((ZARR_ROOT, "token store"), (CACHE_ROOT, "model cache")):
            if not root.exists() or not any(root.glob("*/*")):
                raise FileNotFoundError(
                    f"{what} root {root} is missing or empty. Check the path, or "
                    f"rebuild (prepare_s48_cache.py) before constructing the dataset.")

        splits = pd.read_csv(splits_csv)
        if category_filter is not None:
            splits = splits[splits.apply(category_of, axis=1).isin(category_filter)]
        if split_filter is not None:
            splits = splits[splits["split"].isin(split_filter)]

        self.samples = []

        # Per-station caches, filled once here and shared with DataLoader workers through fork.
        self._zarr_groups  : dict[Path, zarr.Group | None] = {}
        self._era5_cache   : dict[Path, tuple | None] = {}
        self._sif_cache    : dict[Path, tuple | None] = {}
        self._twsa_cache   : dict[Path, tuple | None] = {}
        self._label_cache  : dict[Path, tuple]        = {}
        self._static_cache : dict[Path, dict]         = {}
        self._cache        : dict[Path, dict]         = {}   # model cache (pyramids, l12, cm)
        self._raw          : dict[Path, dict | None]  = {}   # raw imagery handle + dates
        self._lst          : dict[Path, tuple | None] = {}   # (date->row, (n,22,22) f16)

        # ── Counters for the summary printed at the end ──────────────────────────
        skips        = Counter()
        sample_skips = Counter()
        era5_reject_by_station : dict[str, int] = defaultdict(int)
        n_dead_soil_ch = 0
        n_no_raw       = 0
        n_raw_missing  = Counter()        # modality -> stations whose raw store lacks it
        n_no_lst       = 0
        n_no_dem_pyr   = 0
        n_no_lulc_pyr  = 0
        admitted_dirs: set = set()
        rejected_dirs: set = set()
        pad_labels_ignored = Counter()    # predict_all_days: label blocks dropped, not stations

        for _, r in splits.iterrows():
            if max_stations is not None and len(admitted_dirs) >= max_stations:
                break

            cat      = category_of(r)
            dir_name = station_dir_name(r)
            sat_dir  = ZARR_ROOT / cat / dir_name

            if sat_dir in rejected_dirs:
                continue

            if not bool(r.get("soil_patch_ok", True)):
                skips["soil_patch_not_ok (splits_csv)"] += 1
                rejected_dirs.add(sat_dir)
                continue

            if sat_dir not in self._zarr_groups:
                zg = _open_zarr(sat_dir, cat)
                self._zarr_groups[sat_dir] = zg
                if zg is None:
                    skips["zarr_store_incomplete"] += 1
                    rejected_dirs.add(sat_dir)
                    continue

                cache = _load_station_cache(CACHE_ROOT / cat / dir_name)
                if cache is None:
                    skips["no_s48_cache (run prepare_s48_cache.py)"] += 1
                    self._zarr_groups[sat_dir] = None
                    rejected_dirs.add(sat_dir)
                    continue
                self._cache[sat_dir] = cache
                n_no_dem_pyr  += not bool(cache.get("dem_ok", False))
                n_no_lulc_pyr += not bool(cache.get("lulc_ok", False))

                raw = _open_raw(dir_name)
                self._raw[sat_dir] = raw
                if raw is None:
                    n_no_raw += 1
                else:
                    for k in ("s2", "s1_asc", "s1_desc", "lulc_years"):
                        n_raw_missing[k] += not len(raw[k])
                    n_raw_missing["dem"] += not raw["has_dem"]

                lst = _load_lst22(cat, dir_name)
                self._lst[sat_dir] = lst
                n_no_lst += lst is None

                self._era5_cache[sat_dir] = _load_zarr_era5(zg)

                # z-score SIF and TWSA once here.
                _sif = _load_zarr_sif(zg)
                if _sif is not None:
                    _sif = ((np.asarray(_sif[0], dtype=np.float32) - self._sif_mean)
                            / (self._sif_std + 1e-8), _sif[1], _sif[2])
                self._sif_cache[sat_dir] = _sif

                _tw = _load_zarr_twsa(zg)
                if _tw is not None:
                    _tw = ((np.asarray(_tw[0], dtype=np.float32) - self._twsa_mean)
                           / (self._twsa_std + 1e-8), _tw[1], _tw[2])
                self._twsa_cache[sat_dir] = _tw

                # ── Soil: fill, check for dead channels, z-score ────────────
                if "soil" in zg:
                    _soil_np, _soil_ok = fill_soil_nans_with_validity(zg["soil"][:])
                else:
                    _soil_np = np.zeros((21, 74, 74), dtype=np.float32)
                    _soil_ok = np.zeros(21, dtype=bool)
                _n_dead = int((~_soil_ok).sum())
                if _n_dead > MAX_DEAD_SOIL_CHANNELS:
                    skips[f"soil_{_n_dead}_dead_channels"] += 1
                    self._zarr_groups[sat_dir] = None
                    rejected_dirs.add(sat_dir)
                    continue
                n_dead_soil_ch += _n_dead
                _soil_np = (_soil_np - self._soil_mean) / (self._soil_std + 1e-8)
                # Set all-NaN channels to 0.0 after the z-score, which is the training mean.
                _soil_np[~_soil_ok] = 0.0
                self._static_cache[sat_dir] = {
                    "soil":     torch.from_numpy(np.ascontiguousarray(_soil_np)),
                    "dem_pyr":  torch.from_numpy(np.asarray(cache["dem_pyr"], np.float32)),
                    "lulc_pyr": torch.from_numpy(np.asarray(cache["lulc_pyr"], np.float32)),
                }

                # strict=True: raise if labels/qc cannot be aligned with labels/sm.
                try:
                    lc = _load_zarr_labels(zg, strict=True)
                except ValueError:
                    if self.predict_all_days:
                        # Labels are optional here: keep the station, drop its labels.
                        pad_labels_ignored["labels_length_mismatch"] += 1
                        lc = None
                    else:
                        skips["labels_length_mismatch (sm/dates/qc)"] += 1
                        self._zarr_groups[sat_dir] = None
                        rejected_dirs.add(sat_dir)
                        continue
                if lc is not None and self.predict_all_days and (
                        lc[3] is None or bool(np.all(lc[3] == QC_NO_SOURCE))):
                    pad_labels_ignored["labels_qc_absent_or_no_source"] += 1
                    lc = None
                if lc is not None:
                    # Without QC, gap-filled values cannot be told from observations: drop.
                    _qc = lc[3]
                    if _qc is None:
                        skips["labels_qc_absent"] += 1
                        self._zarr_groups[sat_dir] = None
                        rejected_dirs.add(sat_dir)
                        continue
                    if bool(np.all(_qc == QC_NO_SOURCE)):
                        skips["labels_qc_no_source_sentinel"] += 1
                        self._zarr_groups[sat_dir] = None
                        rejected_dirs.add(sat_dir)
                        continue
                    self._label_cache[sat_dir] = lc

            era5_entry = self._era5_cache.get(sat_dir)
            if era5_entry is None:
                skips["no_era5"] += 1
                self._zarr_groups[sat_dir] = None
                rejected_dirs.add(sat_dir)
                continue
            era5_date_ints  = era5_entry[1]
            era5_first_int  = int(era5_date_ints[0])
            era5_last_int   = int(era5_date_ints[-1])
            era5_start_year = era5_first_int // 10000
            era5_end_year   = era5_last_int  // 10000

            _s2_di = self._cache[sat_dir].get("s2_date_ints")
            if _s2_di is None or not len(_s2_di):
                skips["no_s2_dates"] += 1
                self._zarr_groups[sat_dir] = None
                rejected_dirs.add(sat_dir)
                continue
            s2_years = (int(_s2_di[0]) // 10000, int(_s2_di[-1]) // 10000)

            if self.predict_all_days:
                # Every calendar day, with the same year and ERA5 rules as the label path below.
                lc = self._label_cache.get(sat_dir)
                lab_idx = ({_date_to_int(t): i for i, t in enumerate(lc[2])}
                           if lc is not None else {})
                era5_day_set = set(int(d) for d in era5_date_ints)
                n_year_ok = 0
                for year in self.years:
                    if not (era5_start_year <= year <= era5_end_year):
                        sample_skips["year_outside_era5_record"] += 1
                        continue
                    if not (s2_years[0] <= year <= s2_years[1]):
                        sample_skips["year_outside_s2_record"] += 1
                        continue
                    for day in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"):
                        target_int = _date_to_int(day)
                        if not (era5_first_int <= target_int <= era5_last_int):
                            sample_skips["era5_target_day_outside_record"] += 1
                            era5_reject_by_station[dir_name] += 1
                            continue
                        if target_int not in era5_day_set:
                            sample_skips["pad_target_day_has_no_era5_row (kept)"] += 1
                        doy = day.day_of_year
                        ws_int, _ = _window_ints(year, int(doy))
                        if ws_int < era5_first_int:
                            sample_skips["era5_window_not_fully_covered"] += 1
                            if era5_require_full_window:
                                era5_reject_by_station[dir_name] += 1
                                continue
                        self.samples.append({
                            "sat_dir"    : sat_dir,
                            "year"       : year,
                            "doy"        : doy,
                            "time_idx"   : lab_idx.get(target_int, -1),   # -1 = no label row
                            "date_int"   : target_int,
                            "station_key": dir_name,
                        })
                        n_year_ok += 1
                if n_year_ok > 0:
                    admitted_dirs.add(sat_dir)
                else:
                    skips["no_sample_survived_year_filters"] += 1
                    rejected_dirs.add(sat_dir)
                continue

            if sat_dir not in self._label_cache:
                skips["no_sm_labels"] += 1
                self._zarr_groups[sat_dir] = None
                rejected_dirs.add(sat_dir)
                continue
            sm_np, depths, times, qc_np = self._label_cache[sat_dir]

            n_year_ok = 0
            for year in self.years:
                if not (era5_start_year <= year <= era5_end_year):
                    sample_skips["year_outside_era5_record"] += 1
                    continue
                if not (s2_years[0] <= year <= s2_years[1]):
                    sample_skips["year_outside_s2_record"] += 1
                    continue

                year_mask = times.year == year
                if not year_mask.any():
                    sample_skips["year_has_no_label_rows"] += 1
                    continue

                year_indices = np.where(year_mask)[0]
                assert qc_np is not None, (
                    f"{dir_name}: labels/qc is None after the QC admission check — the "
                    f"fail-closed guard in __init__ was bypassed.")
                # Observed values only (qc == 0), gap-filled days excluded.
                valid_days = np.any(qc_np[:, year_indices] == QC_OBSERVED, axis=0)
                if valid_days.sum() < min_obs:
                    sample_skips["year_below_min_obs"] += 1
                    continue

                for day_idx in np.where(valid_days)[0]:
                    doy = times[year_indices[day_idx]].day_of_year
                    # The target day must lie inside the ERA5 record.
                    target_int = _date_to_int(times[year_indices[day_idx]])
                    if not (era5_first_int <= target_int <= era5_last_int):
                        sample_skips["era5_target_day_outside_record"] += 1
                        era5_reject_by_station[dir_name] += 1
                        continue
                    ws_int, _ = _window_ints(year, int(doy))
                    if ws_int < era5_first_int:
                        sample_skips["era5_window_not_fully_covered"] += 1
                        if era5_require_full_window:
                            era5_reject_by_station[dir_name] += 1
                            continue

                    self.samples.append({
                        "sat_dir"    : sat_dir,
                        "year"       : year,
                        "doy"        : doy,
                        "time_idx"   : year_indices[day_idx],
                        "date_int"   : target_int,
                        "station_key": dir_name,
                    })
                    n_year_ok += 1

            if n_year_ok > 0:
                admitted_dirs.add(sat_dir)
            else:
                skips["no_sample_survived_year_filters"] += 1
                rejected_dirs.add(sat_dir)

        # ── Summary ────────────────────────────────────────────────────────────
        n_stations = len(set(s["station_key"] for s in self.samples))
        n_lst_samples = sum(
            1 for s in self.samples
            if self._lst.get(s["sat_dir"]) is not None and s["date_int"] in self._lst[s["sat_dir"]][0])
        self.n_lst_samples = n_lst_samples
        self.station_skips = dict(skips)          # stations dropped, by reason
        print(f"Dataset: {len(self.samples)} samples from {n_stations} stations; "
              f"{n_lst_samples} ({100.0 * n_lst_samples / max(1, len(self.samples)):.1f}%) "
              f"carry a Landsat ST target on their own day")

        if skips:
            print("  stations dropped, by reason:")
            for reason, n in skips.most_common():
                print(f"    {n:6d}  {reason}")
        if sample_skips:
            print("  station-years / samples dropped, by reason:")
            for reason, n in sample_skips.most_common():
                print(f"    {n:6d}  {reason}")

        if self.predict_all_days:
            print(f"  predict_all_days: {len(self.samples)} every-day samples; label blocks "
                  f"ignored (station kept): {dict(pad_labels_ignored) or 'none'}")

        n_era5_rej = sum(era5_reject_by_station.values())
        if n_era5_rej:
            worst = sorted(era5_reject_by_station.items(), key=lambda kv: -kv[1])[:20]
            print(f"  ERA5 coverage rejected {n_era5_rej} samples across "
                  f"{len(era5_reject_by_station)} stations"
                  f"{' (full-window mode ON)' if era5_require_full_window else ''}; worst:")
            for k, v in worst:
                print(f"    {v:6d}  {k}")

        print(f"  fine path: {n_no_raw} stations with no raw imagery store; raw store lacks "
              f"{dict(n_raw_missing)} (stations per modality) — those channels arrive zeroed "
              f"with valid = 0.")
        print(f"  statics: {n_no_dem_pyr} stations with no valid DEM pyramid, {n_no_lulc_pyr} "
              f"with no valid LULC pyramid; {n_dead_soil_ch} all-NaN soil channels zeroed.")
        print(f"  thermal: {n_no_lst} stations have no lst22 bundle.")
        if require_lst and n_lst_samples == 0:
            raise RuntimeError("require_lst=True but no admitted sample has a Landsat ST target "
                               "(Landsat targets are not included in this release), or the thermal head trains on "
                               "nothing.")

    def __len__(self):
        return len(self.samples)

    # Threads per DataLoader worker for building a batch, to overlap file reads.
    # 1 = sequential. Set after construction.
    io_threads: int = 1
    predict_all_days: bool = False     # class defaults for objects built via __new__
    coarse_dropout_mode: str = "all"
    fine_group_dropout: float = 0.0
    withhold: tuple = ()

    def __getitems__(self, indices):
        if self.io_threads <= 1 or len(indices) <= 1:
            return [self.__getitem__(i) for i in indices]
        return list(_io_pool(self.io_threads).map(self.__getitem__, indices))

    def _lst_dT(self, sat_dir, date_int: int, lst_obs) -> float:
        """Tile-mean LST minus t2m_mean on date_int (K).

        NaN if fewer than LST_LEVEL_MIN_CELLS cells are valid or ERA5 has no row for the day.
        """
        f = np.asarray(lst_obs, dtype=np.float32)
        v = np.isfinite(f)
        if v.sum() < LST_LEVEL_MIN_CELLS:
            return float("nan")
        return float(f[v].mean()) - self._t2m(sat_dir, date_int)

    def _t2m(self, sat_dir, date_int: int) -> float:
        """Raw ERA5-Land t2m_mean (K) on date_int from the cache, or NaN if there is no row."""
        era = self._era5_cache.get(sat_dir)
        if era is None:
            return float("nan")
        values, date_ints, _ = era
        k = int(np.searchsorted(date_ints, date_int))
        if k >= len(date_ints) or int(date_ints[k]) != int(date_int):
            return float("nan")
        return float(values[k, T2M_MEAN_IDX])

    def lst_dT_stats(self) -> tuple[float, float, int]:
        """(mean, std, n) of the dT target over this dataset's samples.

        Computed on the training set and stored with the checkpoint.
        """
        vals = []
        for s in self.samples:
            lst = self._lst.get(s["sat_dir"])
            if lst is None:
                continue
            row = lst[0].get(s["date_int"])
            if row is None:
                continue
            d = self._lst_dT(s["sat_dir"], s["date_int"], lst[1][row])
            if np.isfinite(d):
                vals.append(d)
        if len(vals) < 2:
            return float("nan"), float("nan"), len(vals)
        a = np.asarray(vals, dtype=np.float64)
        return float(a.mean()), float(a.std()), len(a)

    def __getitem__(self, idx):
        s       = self.samples[idx]
        sat_dir = s["sat_dir"]
        year    = s["year"]
        doy     = s["doy"]
        if self._zarr_groups.get(sat_dir) is None:
            raise RuntimeError(
                f"sample {idx} ({s['station_key']} {s['year']}-{s['doy']}) has no open zarr "
                f"group. __init__ only appends samples for stations it cached, so the group "
                f"was cleared after construction.")
        cache = self._cache[sat_dir]

        # ── Token inputs: pooled history and the anchor, on or before day D ──
        s2_pyr, s2_doys, s2_valid, s2_rel_pos, _ = load_history(cache, ("s2",), year, doy, MAX_S2)
        s1_pyr, s1_doys, s1_valid, s1_rel_pos, s1_orbit = load_history(
            cache, ("s1_asc", "s1_desc"), year, doy, MAX_S1)
        anchor_l12, anchor_rp, anchor_orbit, anchor_found = select_anchor(cache, year, doy)
        drops = {}
        if self.training and self.coarse_dropout > 0.0 and self.coarse_dropout_mode == "per_sensor":
            # S2 and S1 dropped independently. New zero arrays, never in place.
            drops["s2"] = random.random() < self.coarse_dropout
            drops["s1"] = random.random() < self.coarse_dropout
            if drops["s2"]:
                s2_pyr, s2_valid = _zeros_like(s2_pyr), _zeros_like(s2_valid)
            if drops["s1"]:
                s1_pyr, s1_valid = _zeros_like(s1_pyr), _zeros_like(s1_valid)
            if drops["s2"] and drops["s1"]:
                anchor_l12, anchor_rp, anchor_orbit, anchor_found = _zeros_like(anchor_l12), 0, 0, False
            elif drops["s2"] or drops["s1"]:
                # Re-pick the anchor from the kept sensor.
                kept = ("s1_asc", "s1_desc") if drops["s2"] else ("s2",)
                anchor_l12, anchor_rp, anchor_orbit, anchor_found = select_anchor(
                    cache, year, doy, orbits=kept)
        elif self.training and self.coarse_dropout > 0.0 and random.random() < self.coarse_dropout:
            # New zero arrays, never in place, since inputs may be views into a shared cache.
            # The anchor is zeroed, not only masked, matching select_anchor's not-found return.
            anchor_l12, anchor_rp, anchor_orbit, anchor_found = _zeros_like(anchor_l12), 0, 0, False
            s2_pyr, s2_valid = _zeros_like(s2_pyr), _zeros_like(s2_valid)
            s1_pyr, s1_valid = _zeros_like(s1_pyr), _zeros_like(s1_valid)
            drops["s2"] = drops["s1"] = True
        # Withhold after the dropout draws so the random stream is unchanged. Scene dates and
        # orbits are zeroed too, since cloud-free dates carry weather information.
        if "sat" in self.withhold:
            anchor_l12, anchor_rp, anchor_orbit, anchor_found = _zeros_like(anchor_l12), 0, 0, False
            s2_pyr, s2_valid = _zeros_like(s2_pyr), _zeros_like(s2_valid)
            s1_pyr, s1_valid = _zeros_like(s1_pyr), _zeros_like(s1_valid)
            s2_doys, s2_rel_pos = _zeros_like(s2_doys), _zeros_like(s2_rel_pos)
            s1_doys, s1_rel_pos, s1_orbit = (_zeros_like(s1_doys), _zeros_like(s1_rel_pos),
                                             _zeros_like(s1_orbit))
            drops["s2"] = drops["s1"] = True

        _static    = self._static_cache[sat_dir]
        soil_patch = _static["soil"]

        # ── Fine path: most recent raw imagery on or before day D ─────────
        fine, lulc, _ = build_fine(self._raw.get(sat_dir), cache, year, doy, self._fine_stats)
        # Fine-path dropout: S2 and S1 together. DEM and LULC belong to the static groups.
        if self.training and self.fine_group_dropout > 0.0:
            drops["fine"] = random.random() < self.fine_group_dropout
            if drops["fine"]:
                fine = fine.clone()
                fine[FINE_S2] = 0
                fine[FINE_S1] = 0
        if "fine" in self.withhold:                   # zeroes the s2/s1 valid flags too
            fine = fine.clone()
            fine[FINE_S2] = 0
            fine[FINE_S1] = 0
            drops["fine"] = True

        # Static dropout: new tensors, never in place on the cached statics.
        dem_pyr, lulc_pyr = _static["dem_pyr"], _static["lulc_pyr"]
        dem_valid = lulc_valid = soil_valid = True
        # Random draws first, then the withheld groups.
        _sd = self.training and self.static_dropout > 0.0
        _w  = self.withhold
        if (_sd and random.random() < self.static_dropout) or "dem" in _w:
            dem_pyr, dem_valid = _zeros_like(dem_pyr), False
            fine = fine.clone()
            fine[FINE_DEM] = 0                        # DEM | dem_valid
        if (_sd and random.random() < self.static_dropout) or "lulc" in _w:
            lulc_pyr, lulc_valid = _zeros_like(lulc_pyr), False
            lulc = torch.full_like(lulc, LULC_PAD)
        if (_sd and random.random() < self.static_dropout) or "soil" in _w:
            soil_patch, soil_valid = _zeros_like(soil_patch), False
        drops.update(dem=not dem_valid, lulc=not lulc_valid, soil=not soil_valid)

        # ── Thermal target: the Landsat scene on day D itself, or all-NaN ──
        lst_obs = torch.full((LST_N, LST_N), float("nan"), dtype=torch.float32)
        lst = self._lst.get(sat_dir)
        if lst is not None:
            row = lst[0].get(s["date_int"])
            if row is not None:
                lst_obs = torch.from_numpy(np.asarray(lst[1][row], dtype=np.float32))
        # Thermal level target: tile-mean LST minus raw ERA5-Land t2m_mean on day D (K).
        lst_dT = torch.tensor(self._lst_dT(sat_dir, s["date_int"], lst_obs), dtype=torch.float32)
        # Per-pixel target is lst_obs - lst_t2m. NaN on days without a scene.
        lst_t2m = torch.tensor(self._t2m(sat_dir, s["date_int"]) if lst is not None
                               and lst[0].get(s["date_int"]) is not None else float("nan"),
                               dtype=torch.float32)

        # ── ERA5: 365-day window ending on day D ─────
        era5_np, era5_doys_np, era5_rel_np = load_era5_rolling(
            self._era5_cache.get(sat_dir), year, doy)
        if self._era5_log1p_prec:
            era5_np[:, PREC_IDX] = np.log1p(era5_np[:, PREC_IDX].clip(0))
        era5_np   = (era5_np - self._era5_means) / (self._era5_stds + 1e-8)
        era5      = torch.from_numpy(era5_np)
        era5_doys = torch.from_numpy(era5_doys_np)
        era5_rel_pos = torch.from_numpy(era5_rel_np)

        if self.training:
            # Mark 15% of days as missing (doy 0 = padding in model.py). A zero value alone
            # would read as an average day.
            mask = (torch.rand(era5.shape[0]) < 0.15) & (era5_doys > 0)
            era5[mask] = 0.0
            era5_doys[mask] = 0
            if self.era5_dropout > 0.0 and random.random() < self.era5_dropout:
                era5.zero_()
                era5_doys.zero_()                  # doy 0 = padding, every row hidden
                drops["era5"] = True
        if "era5" in self.withhold:                # era5 is a fresh tensor (z-score above)
            era5.zero_()
            era5_doys.zero_()
            drops["era5"] = True

        sif_vals, sif_doys, sif_rel_pos, sif_valid = load_sif_rolling(
            self._sif_cache.get(sat_dir), year, doy)
        if (self.training and random.random() < self.sif_twsa_dropout) or "sif_twsa" in self.withhold:
            sif_valid[:] = False
            drops["sif"] = True

        twsa_vals, twsa_doys, twsa_rel_pos, twsa_valid = load_twsa_rolling(
            self._twsa_cache.get(sat_dir), year, doy)
        if (self.training and random.random() < self.sif_twsa_dropout) or "sif_twsa" in self.withhold:
            twsa_valid[:] = False
            drops["twsa"] = True
        self._last_drops = drops

        # ── ISMN labels: observed values only (qc == 0) ───────────────
        # With predict_all_days a day may have no label (time_idx -1), then the label is NaN.
        label = torch.full((len(SM_DEPTHS),), float("nan"), dtype=torch.float32)
        lc = (self._label_cache.get(sat_dir) if self.predict_all_days
              else self._label_cache[sat_dir])
        sm_np, depths, _, qc_np = lc if lc is not None and s["time_idx"] >= 0 else (None, (), None, None)
        for i, depth_str in enumerate(SM_DEPTHS):
            if depth_str in depths:
                d_idx = depths.index(depth_str)
                if qc_np[d_idx, s["time_idx"]] == QC_OBSERVED:
                    label[i] = float(sm_np[d_idx, s["time_idx"]])

        return {
            # ── Tokens: pooled pyramids (T,4,768) and the anchor L12 ──
            "s2_pyr"        : s2_pyr,            # (MAX_S2, 4, 768) fp16
            "s2_doys"       : s2_doys,           # (MAX_S2,) long
            "s2_valid"      : s2_valid,          # (MAX_S2,) bool
            "s2_rel_pos"    : s2_rel_pos,        # (MAX_S2,) long, 364 = day D
            "s1_pyr"        : s1_pyr,            # (MAX_S1, 4, 768) fp16
            "s1_doys"       : s1_doys,
            "s1_valid"      : s1_valid,
            "s1_rel_pos"    : s1_rel_pos,
            "s1_orbit"      : s1_orbit,          # (MAX_S1,) long, 0 = ASC, 1 = DESC
            "anchor_l12"    : anchor_l12,        # (196, 768) fp16
            "anchor_rel_pos": torch.tensor(anchor_rp, dtype=torch.long),
            "anchor_orbit"  : torch.tensor(anchor_orbit, dtype=torch.long),  # 0 S2, 1 asc, 2 desc
            "anchor_found"  : torch.tensor(bool(anchor_found)),  # False = zero map, key-padded in model.py
            "dem_pyr"       : dem_pyr,           # (4, 768) fp32
            "lulc_pyr"      : lulc_pyr,          # (4, 768) fp32
            # False = dropped or withheld (masked in model.py)
            "dem_valid"     : torch.tensor(dem_valid),
            "lulc_valid"    : torch.tensor(lulc_valid),
            "soil_valid"    : torch.tensor(soil_valid),

            # ── Fine path (FINE_* layout) ──
            "fine"          : fine,              # (19, 112, 112) fp16
            "lulc"          : lulc,              # (224, 224) uint8, LULC_PAD = nodata

            # ── Drivers ──
            "soil_patch"    : soil_patch,        # (21, 74, 74) fp32, NaN-free, z-scored
            "era5"          : era5,              # (365, 18) fp32, z-scored
            "era5_doys"     : era5_doys,         # (365,) long
            "era5_rel_pos"  : era5_rel_pos,      # (365,) long, row age, 364 = day D
            "sif"           : sif_vals,          # (MAX_SIF, 1) fp32, z-scored
            "sif_doys"      : sif_doys,
            "sif_rel_pos"   : sif_rel_pos,
            "sif_valid"     : sif_valid,
            "twsa"          : twsa_vals,         # (MAX_TWSA, 1) fp32, z-scored
            "twsa_doys"     : twsa_doys,
            "twsa_rel_pos"  : twsa_rel_pos,
            "twsa_valid"    : twsa_valid,

            # ── Targets and identity ──
            "label"         : label,             # (3,), NaN where the depth has no obs
            "lst_obs"       : lst_obs,           # (22, 22) Kelvin, all NaN without a scene
            "lst_dT"        : lst_dT,            # ()  K, tile LST - t2m_mean, or NaN
            "lst_t2m"       : lst_t2m,           # ()  K, raw t2m_mean on a scene day, else NaN
            "station_key"   : s["station_key"],
            "year"          : s["year"],
            "doy"           : s["doy"],
        }
