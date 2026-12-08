#!/usr/bin/env python
"""
download_era5_radiation.py
==========================
Fetch daily ERA5-Land downward radiation sums (ssrd, strd) for every station.

Writes {station}/ERA5Land/rad_{year}.nc with `ssrd_sum` and `strd_sum` (J m-2).
`splice_era5_radiation.py` then adds them to the ERA5 array of the token store.

The `_hourly` (de-accumulated) bands are summed over 24 hours per UTC day.
Stations whose own ERA5-Land cell is ocean-masked use a fixed set of land
pixels within a 25 km buffer, averaged per hour before the daily sum.

Usage
-----
    python download_era5_radiation.py --stations A,B,C    # a few stations
    python download_era5_radiation.py                     # all stations
    python download_era5_radiation.py --data-root DIR     # a different station root

Station-years whose `rad_{year}.nc` exists are skipped.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_era5land_gee import (  # noqa: E402
    ERA5_BUFFER_M,
    GEE_PROJECT,
    GEE_SCALE,
    N_WORKERS,
    STRATEGY_BUFFER,
    STRATEGY_ERA5,
    STRATEGY_EXCLUDE,
    _gee_initialize,
    _gee_getregion_with_retry,
    _getregion_to_df,
    detect_strategy,
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_BASE   = Path(os.environ.get("TERRAMOISTURE_DATA", "data"))
DATA_ROOT   = Path(os.getenv("SOIL_DATA_ROOT", str(DATA_BASE / "stations")))
REPO_ROOT   = Path(__file__).resolve().parents[1] / "terramoisture"

# Station list
STATION_CSV = Path(os.getenv("SOIL_STATION_CSV", str(REPO_ROOT / "csvs" / "station_splits.csv")))

LOG_DIR  = DATA_ROOT / "logs"
LOG_FILE = REPO_ROOT / "csvs" / "era5_radiation_log.csv"

GEE_COLLECTION = "ECMWF/ERA5_LAND/HOURLY"

# De-accumulated hourly bands, J m-2 per hour
RAD_BANDS   = [
    "surface_solar_radiation_downwards_hourly",
    "surface_thermal_radiation_downwards_hourly",
]
RAD_SHORT   = ["ssrd", "strd"]
RAD_OUT     = ["ssrd_sum", "strd_sum"]

LOG_COLS = ["station_id", "year", "status", "strategy", "n_px", "n_days",
            "n_nan_days", "error_msg", "timestamp"]

# Fixed buffer pixels per STRATEGY_BUFFER station, saved so all years use the same set.
PIXEL_JSON = REPO_ROOT / "csvs" / "era5_buffer_pixels.json"

# One probe month per season: a pixel is kept only if it has data year-round.
PROBE_MONTHS = [(2021, 1), (2021, 4), (2021, 7), (2021, 10)]

_log_lock = threading.Lock()


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_DIR / "era5_radiation.log"),
        ],
    )


def append_log(row: dict) -> None:
    with _log_lock:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        header = not LOG_FILE.exists()
        pd.DataFrame([{c: row.get(c, "") for c in LOG_COLS}]).to_csv(
            LOG_FILE, mode="a", header=header, index=False
        )


# ============================================================
# STATIONS
# ============================================================

def load_stations() -> pd.DataFrame:
    """Stations from STATION_CSV, with folder name and output directory."""
    df = pd.read_csv(STATION_CSV)

    def _folder(r):
        if r["source_network"] != r["network"]:
            return f"{r['source_network']}_{r['network']}_{r['station_id']}"
        return f"{r['network']}_{r['station_id']}"

    def _dir(r):
        has_sm = str(r.get("has_soil_moisture", "False")).lower() == "true"
        has_fl = str(r.get("has_flux", "False")).lower() == "true"
        cat = "sm_and_flux" if (has_sm and has_fl) else ("sm_only" if has_sm else "flux_only")
        return DATA_ROOT / cat / r["folder"]

    df["folder"] = df.apply(_folder, axis=1)
    df["station_dir"] = df.apply(_dir, axis=1)
    return df.reset_index(drop=True)


def build_job_list(df: pd.DataFrame) -> tuple[list[dict], int]:
    """One job = one (station, year) with no `rad_{year}.nc` yet."""
    log = logging.getLogger(__name__)
    jobs, n_skipped = [], 0

    for _, row in df.iterrows():
        try:
            start_year = int(str(row["start_date"])[:4])
            end_year   = int(str(row["end_date"])[:4])
        except (ValueError, TypeError):
            log.warning(f"  {row['folder']}: unparseable date range, skipping station")
            continue

        era5_dir = Path(row["station_dir"]) / "ERA5Land"
        for year in range(start_year, end_year + 1):
            out = era5_dir / f"rad_{year}.nc"
            if out.exists():
                n_skipped += 1
                continue
            jobs.append({
                "folder":     row["folder"],
                "station_id": row["station_id"],
                "lat":        float(row["latitude"]),
                "lon":        float(row["longitude"]),
                "year":       year,
                "output_path": out,
            })
    return jobs, n_skipped


# ============================================================
# FETCH
# ============================================================

def _getregion_with_pixels(collection, geometry, scale: int) -> pd.DataFrame:
    """Like `_getregion_to_df`, but keeps a pixel id column `px` ("lon,lat").

    Needed for buffer queries, where the set of pixels with data can change from
    day to day.
    """
    raw = _gee_getregion_with_retry(collection, geometry, scale)
    if len(raw) <= 1:
        return pd.DataFrame(columns=["time", "px"] + RAD_SHORT)
    df = pd.DataFrame(raw[1:], columns=raw[0])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df["px"] = (df["longitude"].astype(float).round(4).astype(str) + ","
                + df["latitude"].astype(float).round(4).astype(str))
    df = df.rename(columns=dict(zip(RAD_BANDS, RAD_SHORT)))
    for c in RAD_SHORT:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["time", "px"] + RAD_SHORT]


def _buffer_collection(year: int, month: int):
    return (ee.ImageCollection(GEE_COLLECTION)
            .filterDate(_month_start(year, month), _month_end(year, month))
            .select(RAD_BANDS))


def resolve_buffer_pixels(folder: str, lat: float, lon: float) -> list[str]:
    """Return the 25 km buffer pixels that have data in every hour of PROBE_MONTHS.

    The result is cached in PIXEL_JSON so all years of a station use the same pixels.
    """
    log = logging.getLogger(__name__)
    cache = json.loads(PIXEL_JSON.read_text()) if PIXEL_JSON.exists() else {}
    if folder in cache:
        return cache[folder]["pixels"]

    geom = ee.Geometry.Point([lon, lat]).buffer(ERA5_BUFFER_M)
    keep: set[str] | None = None
    seen = 0
    for (y, m) in PROBE_MONTHS:
        df = _getregion_with_pixels(_buffer_collection(y, m), geom, GEE_SCALE)
        if df.empty:
            continue
        seen = max(seen, df["px"].nunique())
        frac = df.groupby("px")[RAD_SHORT].apply(lambda g: g.notna().all(axis=1).mean())
        good = set(frac[frac >= 1.0].index)
        keep = good if keep is None else (keep & good)

    pixels = sorted(keep or [])
    log.info(f"  {folder}: {len(pixels)} of {seen} buffer pixels valid year-round")
    if not pixels:
        raise RuntimeError(
            f"{folder}: no pixel in the 25 km buffer is valid across all probe "
            f"months. This station has no stable ERA5-Land footprint and must be "
            f"excluded rather than averaged over a shifting mask.")

    cache[folder] = {"pixels": pixels, "n_candidates": seen,
                     "probe_months": [f"{y}-{m:02d}" for y, m in PROBE_MONTHS],
                     "lat": lat, "lon": lon}
    PIXEL_JSON.write_text(json.dumps(cache, indent=2))
    return pixels


def _fetch_month_rad(lat: float, lon: float, year: int, month: int,
                     strategy: str, pixels: list[str] | None = None) -> pd.DataFrame:
    """One month of hourly radiation at (lat, lon), one row per hour."""
    if strategy == STRATEGY_EXCLUDE:
        return pd.DataFrame(columns=["time"] + RAD_SHORT)

    if strategy == STRATEGY_ERA5:
        # ECMWF/ERA5/HOURLY has only accumulated radiation bands, and
        # de-accumulation is not implemented here.
        raise RuntimeError(
            "STRATEGY_ERA5 (ECMWF/ERA5/HOURLY) has no *_hourly radiation bands. "
            "Manual de-accumulation is required before this station can be used. "
            "See the comment in download_era5_radiation.py."
        )

    collection = _buffer_collection(year, month)

    if strategy == STRATEGY_BUFFER:
        geometry = ee.Geometry.Point([lon, lat]).buffer(ERA5_BUFFER_M)
        df = _getregion_with_pixels(collection, geometry, GEE_SCALE)
        if pixels:
            df = df[df["px"].isin(pixels)]
        # Average the fixed pixel set to one row per hour.
        return df.groupby("time", as_index=False)[RAD_SHORT].mean()

    geometry = ee.Geometry.Point([lon, lat])
    raw = _gee_getregion_with_retry(collection, geometry, GEE_SCALE)
    return _getregion_to_df(raw, RAD_BANDS, RAD_SHORT)


def _month_start(year: int, month: int) -> str:
    return f"{year}-{month:02d}-01"


def _month_end(year: int, month: int) -> str:
    return f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"


def process_station_year(job: dict, strategy: str,
                         pixels: list[str] | None = None) -> dict:
    """Fetch one station-year, sum to daily values and write rad_{year}.nc."""
    log = logging.getLogger(__name__)
    out: Path = job["output_path"]
    result = {"station_id": job["folder"], "year": job["year"],
              "strategy": strategy, "n_px": len(pixels) if pixels else 1,
              "status": "error", "n_days": 0, "n_nan_days": 0,
              "error_msg": "", "timestamp": ""}

    tmp = out.with_suffix(".tmp.nc")
    try:
        if strategy == STRATEGY_EXCLUDE:
            result["status"] = "exclude"
            result["error_msg"] = "all ERA5 strategies returned NaN - ocean pixel"
            return result

        monthly = [_fetch_month_rad(job["lat"], job["lon"], job["year"], m,
                                    strategy, pixels)
                   for m in range(1, 13)]
        df = pd.concat(monthly, ignore_index=True).dropna(subset=["time"])

        if df.empty:
            result["status"] = "no_data"
            result["error_msg"] = "no rows returned for any month"
            return result

        # One row per hour, sorted by time
        df = df.groupby("time", as_index=True)[RAD_SHORT].mean().sort_index()

        # min_count=24: a day missing any hour becomes NaN, not a partial sum
        daily = pd.concat(
            [df[c].resample("1D").sum(min_count=24).rename(o)
             for c, o in zip(RAD_SHORT, RAD_OUT)],
            axis=1,
        )
        daily = daily[daily.index.year == job["year"]]
        if daily.empty:
            result["status"] = "no_data"
            result["error_msg"] = f"no rows fell inside {job['year']}"
            return result

        daily.index = daily.index.tz_localize(None)
        ds = xr.Dataset.from_dataframe(daily)
        for v, long in zip(RAD_OUT, ("surface solar radiation downwards daily sum",
                                     "surface thermal radiation downwards daily sum")):
            ds[v].attrs["units"] = "J m**-2"
            ds[v].attrs["long_name"] = long
        ds.attrs.update({
            "station_id": job["folder"],
            "latitude":   job["lat"],
            "longitude":  job["lon"],
            "strategy":   strategy,
            "source":     GEE_COLLECTION,
            "bands":      ", ".join(RAD_BANDS),
            "created":    datetime.now(timezone.utc).isoformat(),
        })

        out.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(str(tmp))
        tmp.rename(out)          # rename, so a partial file is never left behind

        n_nan = int(daily[RAD_OUT].isna().any(axis=1).sum())
        result["status"] = "done"
        result["n_days"] = int(len(daily))
        result["n_nan_days"] = n_nan
        log.info(f"  {job['folder']} {job['year']}: {len(daily)} days "
                 f"({n_nan} incomplete) [{strategy}, {result['n_px']} px]")

    except Exception as exc:
        result["error_msg"] = str(exc)[:300]
        log.error(f"  {job['folder']} {job['year']}: {exc}")
        for p in (tmp, out):
            if p.exists():
                p.unlink()
    finally:
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
        append_log(result)

    return result


# ============================================================
# STRATEGY RESOLUTION (once per station)
# ============================================================

def resolve_strategies(jobs: list[dict], workers: int) -> dict[str, str]:
    """Pick the fetch strategy once per station, not per station-year."""
    log = logging.getLogger(__name__)
    coords = {}
    for j in jobs:
        coords.setdefault(j["folder"], (j["lat"], j["lon"]))

    log.info(f"Resolving fetch strategy for {len(coords)} stations "
             f"({len(jobs)} station-years)…")

    out: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(detect_strategy, lat, lon): folder
                for folder, (lat, lon) in coords.items()}
        for fut in as_completed(futs):
            folder = futs[fut]
            try:
                out[folder] = fut.result()
            except Exception as exc:
                log.error(f"  strategy probe failed for {folder}: {exc}")
                out[folder] = STRATEGY_EXCLUDE

    counts = pd.Series(list(out.values())).value_counts().to_dict()
    log.info(f"Strategies: {counts}")
    return out


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stations", type=str, default=None,
                    help="comma-separated folder names")
    ap.add_argument("--stations-file", type=Path, default=None,
                    help="file with one folder name per line (alternative to --stations)")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="redirect everything to a new root: reads "
                         "{root}/station_splits.csv, writes {root}/{cat}/{folder}/ERA5Land/"
                         "rad_*.nc, logs + pinned-pixel json under {root}/logs/. "
                         "Default: DATA_ROOT and the repository csvs/ folder.")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the number of stations processed")
    ap.add_argument("--workers", type=int, default=N_WORKERS,
                    help=f"concurrent GEE calls (default {N_WORKERS}; raised "
                         f"values risk 429)")
    args = ap.parse_args()

    # --data-root moves the station CSV, outputs, log and buffer-pixel json.
    if args.data_root is not None:
        global DATA_ROOT, STATION_CSV, LOG_DIR, LOG_FILE, PIXEL_JSON
        DATA_ROOT   = args.data_root
        STATION_CSV = DATA_ROOT / "station_splits.csv"
        LOG_DIR     = DATA_ROOT / "logs"
        LOG_FILE    = LOG_DIR / "era5_radiation_log.csv"
        PIXEL_JSON  = LOG_DIR / "era5_buffer_pixels.json"

    setup_logging()
    log = logging.getLogger(__name__)

    _gee_initialize()
    log.info("GEE initialised")

    df = load_stations()
    log.info(f"Stations in {STATION_CSV.name}: {len(df)}")

    wanted = None
    if args.stations_file:
        wanted = {l.strip() for l in args.stations_file.read_text().splitlines() if l.strip()}
    elif args.stations:
        wanted = {s.strip() for s in args.stations.split(",") if s.strip()}
    if wanted is not None:
        df = df[df["folder"].isin(wanted)]
        missing = wanted - set(df["folder"])
        if missing:
            log.error(f"unknown station folders: {sorted(missing)}")
            return 1
    if args.limit:
        df = df.head(args.limit)
    log.info(f"Stations selected: {len(df)}")

    jobs, n_skipped = build_job_list(df)
    log.info(f"Station-years: {len(jobs)} to fetch, {n_skipped} already on disk")
    if not jobs:
        log.info("nothing to do")
        return 0

    strategies = resolve_strategies(jobs, args.workers)

    # Fix the buffer pixels of each STRATEGY_BUFFER station.
    pixels: dict[str, list[str]] = {}
    buffered = sorted({j["folder"] for j in jobs
                       if strategies[j["folder"]] == STRATEGY_BUFFER})
    if buffered:
        log.info(f"Resolving a fixed pixel footprint for {len(buffered)} "
                 f"buffer station(s)…")
        for folder in buffered:
            lat, lon = next((j["lat"], j["lon"]) for j in jobs if j["folder"] == folder)
            pixels[folder] = resolve_buffer_pixels(folder, lat, lon)

    t0 = datetime.now(timezone.utc)
    done = errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_station_year, j, strategies[j["folder"]],
                          pixels.get(j["folder"]))
                for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["status"] == "done":
                done += 1
            else:
                errors += 1
            if i % 100 == 0 or i == len(futs):
                el = (datetime.now(timezone.utc) - t0).total_seconds()
                log.info(f"[{i}/{len(futs)}] ok={done} problem={errors} "
                         f"elapsed={el / 60:.1f} min ({el / max(i, 1):.1f} s/job)")

    log.info(f"finished: {done} ok, {errors} problem, log -> {LOG_FILE}")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
