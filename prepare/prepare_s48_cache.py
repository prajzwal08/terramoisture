"""
prepare_s48_cache.py: build the per-station read cache used by the training loader.

The cache re-lays out the token store without computing new values. The token store's
chunking (32 acquisitions per chunk, one cloud-mask chunk per station) does not suit the
loader's per-sample reads.

Per station, into CACHE_ROOT/{cat}/{station}/ (dataset.build_station_cache):
  pyr.npz            pooled token pyramids (N,4,768) fp16, valid-token counts and dates for
                     s2 / s1_asc / s1_desc, plus DEM and LULC pyramids. Written last, so its
                     presence marks a complete station.
  {orbit}_l12.npy    (N,196,768) fp16, memory-mapped per sample for the anchor scene
  s2_cm.npy          (N_s2,224,224) u1 pixel cloud classes aligned to s2 dates, 255 = no mask

The token store is read only. Stations with a pyr.npz are skipped unless --force.

Usage:  python prepare_s48_cache.py [--limit 8] [--force]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1] / "terramoisture"
sys.path.insert(0, str(REPO))

from splits_config import ALL_CATEGORIES, category_of, station_dir_name  # noqa: E402
from dataset import CACHE_ROOT, ZARR_ROOT, _open_zarr, build_station_cache  # noqa: E402

# SOIL_STATION_CSV picks the station list. ZARR_ROOT and S48_CACHE_ROOT are read by dataset.py.
# If SOIL_STATION_CSV or ZARR_ROOT is set, the index is written beside the cache.
SPLITS_CSV = Path(os.getenv("SOIL_STATION_CSV", str(REPO / "csvs" / "station_splits.csv")))
OUT_INDEX  = REPO / "csvs" / "s48_cache_index.csv"
_NL_ENV    = any(os.getenv(k) for k in ("SOIL_STATION_CSV", "ZARR_ROOT"))
if _NL_ENV:
    OUT_INDEX = CACHE_ROOT / "s48_cache_index.csv"
# With SOIL_STATION_CSV set, outputs may not lie under a protected training root.
# Protected roots are separated by os.pathsep. Empty by default, which disables the check.
_TRAINING_ROOTS = tuple(Path(p) for p in os.environ.get("TERRAMOISTURE_PROTECTED_ROOTS", "").split(os.pathsep) if p)


def _assert_not_training(*paths) -> None:
    if not os.getenv("SOIL_STATION_CSV"):
        return
    for p in paths:
        rp = Path(p).resolve()
        for r in _TRAINING_ROOTS:
            rr = r.resolve()
            if rp == rr or rr in rp.parents:
                raise RuntimeError(f"SOIL_STATION_CSV is set but output {p} is under the training "
                                   f"root {r}; set separate output roots for this station list.")


_assert_not_training(CACHE_ROOT, OUT_INDEX)


def one_station(task: dict) -> dict:
    cat, folder = task["cat"], task["folder"]
    out = CACHE_ROOT / cat / folder
    rec = dict(folder=folder, cat=cat, status="OK", seconds=0.0)
    if (out / "pyr.npz").exists() and not task["force"]:
        rec["status"] = "SKIP_EXISTS"
        return rec
    t0 = time.time()
    zg = _open_zarr(ZARR_ROOT / cat / folder, cat)
    if zg is None:
        rec["status"] = "ZARR_INCOMPLETE"
        return rec
    try:
        rec.update(build_station_cache(zg, out))
    except Exception as e:                            # noqa: BLE001
        rec["status"] = f"FAIL:{type(e).__name__}:{str(e)[:80]}"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stations", nargs="*", default=None,
                    help="only these stations; combine with --force to rebuild")
    args = ap.parse_args()

    df = pd.read_csv(SPLITS_CSV)
    df["category"] = df.apply(category_of, axis=1)
    tasks, seen = [], set()
    for _, r in df[df["category"].isin(ALL_CATEGORIES)].iterrows():
        folder = station_dir_name(r)
        if args.stations and folder not in args.stations:
            continue
        if folder not in seen:
            seen.add(folder)
            tasks.append(dict(cat=r["category"], folder=folder, force=args.force))
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"Stations: {len(tasks)}  ->  {CACHE_ROOT}", flush=True)

    recs = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one_station, tasks, chunksize=1), 1):
            recs.append(r)
            if not r["status"].startswith(("OK", "SKIP")):
                print(f"  !! {r['status']:<40s} {r['folder']}", flush=True)
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    idx = pd.DataFrame(recs)
    print(f"\nstatus: {dict(Counter(idx['status'].str.split(':').str[0]))}")
    for col in sorted(c for c in idx.columns if c.endswith(("_n", "_no_cm", "_nonfinite",
                                                            "_no_token_mask"))):
        print(f"  {col:<24s} total {int(idx[col].fillna(0).sum()):>9,d}  "
              f"stations>0 {int((idx[col].fillna(0) > 0).sum()):>4d}")
    for col in ("dem_ok", "lulc_ok"):
        if col in idx:
            print(f"  {col:<24s} False at {int((idx[col] == False).sum())} stations")  # noqa: E712
    # A --stations run must not overwrite the all-station index with a subset.
    out = OUT_INDEX if not args.stations else OUT_INDEX.with_name("s48_cache_index.partial.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(out, index=False)
    print(f"wrote {out}")
    if _NL_ENV and not idx["status"].str.startswith(("OK", "SKIP")).all():
        return 1    # a failed station gives a non-zero exit code
    return 0


if __name__ == "__main__":
    sys.exit(main())
