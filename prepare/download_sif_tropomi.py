"""
Download TROPOMI SIF (Solar-Induced Fluorescence) for all stations
from the S5P-PAL STAC API (collection: L2B_SIF___).

Each global daily L2B file is downloaded once and the soundings within 5 km of
every station are averaged.

Source: S5P-PAL portal  https://data-portal.s5p-pal.com
Collection: L2B_SIF___  (daily, valid cloud-free retrievals only)
Variables extracted:
  sif              <- SIF_743       (mW/m²/sr/nm, 743-758 nm window)
  sif_uncertainty  <- SIF_ERROR_743

Output per station per year:
  {station}/SIF/sif_{YYYY}.nc
  Variables: sif, sif_uncertainty, shape (time=N_valid_days,)

Coverage: April 2018 to present (about 1-4 weeks latency). No login needed.

Usage:
  python download_sif_tropomi.py
"""

import logging
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr
import pystac_client

# ============================================================
# CONFIGURATION
# ============================================================

DATA_BASE     = Path(os.environ.get("TERRAMOISTURE_DATA", "data"))
DATA_ROOT     = Path(os.getenv("SOIL_DATA_ROOT", str(DATA_BASE / "stations")))
STATION_CSV   = DATA_ROOT / "station_splits.csv"
LOG_DIR       = DATA_ROOT / "logs"

TEST_MODE     = False
TEST_STATION  = "ISMN_TWENTE_Hupsel"
TEST_DAYS     = 10   # limit days processed in test mode (SIF files are ~390 MB each)

STAC_URL       = "https://data-portal.s5p-pal.com/api/s5p-l2"
COLLECTION     = "L2B_SIF___"
SIF_START_DATE = date(2018, 4, 30)   # first available L2B file

SEARCH_RADIUS_DEG = 0.05   # ~5.5 km buffer around the station for the STAC bbox
EXTRACT_RADIUS_M  = 5000   # soundings within this distance are averaged

N_WORKERS    = 12   # concurrent day downloads
LATENCY_DAYS = 30   # assumed delay before a day's file is available

LOG_COLS = ["date", "n_stations_found", "status", "error_msg", "timestamp"]

# --keep-dir: download only, keeping each global file at {KEEP_DIR}/{YYYY}/.
KEEP_DIR: Path | None = None
# --from-local: extract from kept files {FROM_LOCAL}/{YYYY}/{YYYYMMDD}_*.nc, no network.
FROM_LOCAL: Path | None = None

# ============================================================
# LOGGING
# ============================================================

def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_DIR / "sif_download.log"),
        ],
    )

# ============================================================
# STATION LOADING
# ============================================================

REQUIRED_COLS = {"source_network", "network", "station_id", "latitude", "longitude",
                 "end_date", "has_soil_moisture", "has_flux"}

def load_stations() -> pd.DataFrame:
    df = pd.read_csv(STATION_CSV)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"station_splits.csv missing required columns: {sorted(missing)}")
    def _folder(r):
        if r["source_network"] != r["network"]:
            return f"{r['source_network']}_{r['network']}_{r['station_id']}"
        return f"{r['network']}_{r['station_id']}"
    df["station_id"] = df.apply(_folder, axis=1)
    def _dir(r):
        has_sm = str(r.get("has_soil_moisture", "False")).lower() == "true"
        has_fl = str(r.get("has_flux", "False")).lower() == "true"
        cat = "sm_and_flux" if (has_sm and has_fl) else ("sm_only" if has_sm else "flux_only")
        return DATA_ROOT / cat / r["station_id"]
    df["station_dir"] = df.apply(_dir, axis=1)
    # Keep stations whose record reaches the SIF period (2018 onwards)
    df["end_year"] = pd.to_datetime(df["end_date"].astype(str), format="%Y%m%d", errors="coerce").dt.year
    df = df[df["end_year"] >= 2018].reset_index(drop=True)
    logging.getLogger(__name__).info(f"Stations with SIF coverage: {len(df)}")
    return df

# ============================================================
# DATE RANGE UTILITIES
# ============================================================

def date_range(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


# ============================================================
# STAC SEARCH
# ============================================================

def get_l2b_url(catalog, day: date):
    """Return download URL for L2B file for the given day, or None."""
    day_str  = day.strftime("%Y-%m-%d")
    next_str = (day + timedelta(days=1)).strftime("%Y-%m-%d")
    items = list(catalog.search(
        collections=[COLLECTION],
        datetime=f"{day_str}T00:00:00Z/{next_str}T00:00:00Z",
        max_items=1,
    ).items())
    if not items:
        return None
    assets = items[0].assets
    if "product" in assets:
        return assets["product"].href
    return None

# ============================================================
# EXTRACTION
# ============================================================

def haversine_km(lat1, lon1, lat2_arr, lon2_arr):
    """Vectorised haversine distance (km) from (lat1, lon1) to arrays."""
    R = 6371.0
    dlat = np.radians(lat2_arr - lat1)
    dlon = np.radians(lon2_arr - lon1)
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2_arr)) * np.sin(dlon / 2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


def extract_stations_from_file(nc_path: Path, stations_df: pd.DataFrame, day: date) -> dict:
    """Average SIF within EXTRACT_RADIUS_M of each station for one daily L2B file.

    Returns {station_id: {sif, sif_uncertainty, date}} for stations with data.
    """
    results = {}
    try:
        sif_var = "SIF_743"
        unc_var = "SIF_ERROR_743"

        # L2B files store variables in the PRODUCT group
        with xr.open_dataset(nc_path, engine="netcdf4", group="PRODUCT") as ds:
            if sif_var not in ds:
                logging.getLogger(__name__).warning(
                    f"  No SIF_743 in {nc_path.name}/PRODUCT. Variables: {list(ds.data_vars)}"
                )
                return results

            # Flatten lat/lon/sif arrays
            lat_arr = ds["latitude"].values.ravel().astype(np.float32)
            lon_arr = ds["longitude"].values.ravel().astype(np.float32)
            sif_arr = ds[sif_var].values.ravel().astype(np.float32)
            unc_arr = ds[unc_var].values.ravel().astype(np.float32) if unc_var in ds else np.full_like(sif_arr, np.nan)

        # Valid pixels only (filter NaN and fill values)
        valid = np.isfinite(sif_arr) & np.isfinite(lat_arr) & np.isfinite(lon_arr)
        # First cut to the box around all stations, to shrink the arrays
        m = 2 * EXTRACT_RADIUS_M / 111_000.0 / max(0.1, np.cos(np.deg2rad(stations_df["latitude"].abs().max())))
        valid &= ((lat_arr >= stations_df["latitude"].min() - m) & (lat_arr <= stations_df["latitude"].max() + m) &
                  (lon_arr >= stations_df["longitude"].min() - m) & (lon_arr <= stations_df["longitude"].max() + m))
        if not valid.any():
            return results

        lat_v = lat_arr[valid]
        lon_v = lon_arr[valid]
        sif_v = sif_arr[valid]
        unc_v = unc_arr[valid]

        radius_km  = EXTRACT_RADIUS_M / 1000.0
        margin_deg = EXTRACT_RADIUS_M / 111_000.0  # degree margin (~0.045°)

        for row in stations_df.itertuples(index=False):
            sid  = row.station_id
            slat = float(row.latitude)
            slon = float(row.longitude)

            # Box pre-filter before the haversine distance
            bbox = (
                (lat_v >= slat - margin_deg) & (lat_v <= slat + margin_deg) &
                (lon_v >= slon - margin_deg) & (lon_v <= slon + margin_deg)
            )
            if not bbox.any():
                continue

            dist   = haversine_km(slat, slon, lat_v[bbox], lon_v[bbox])
            nearby = dist <= radius_km

            if not nearby.any():
                continue

            sif_bbox = sif_v[bbox]
            unc_bbox = unc_v[bbox]
            results[sid] = {
                "sif":             float(np.nanmean(sif_bbox[nearby])),
                "sif_uncertainty": float(np.nanmean(unc_bbox[nearby])),
                "date":            day,
            }

    except Exception as exc:
        logging.getLogger(__name__).warning(f"  Failed to extract from {nc_path.name}: {exc}")

    return results

# ============================================================
# DOWNLOAD WITH RETRY
# ============================================================

def _download(url: str, dest: Path, max_retries: int = 3, backoff_s: float = 15.0):
    """Stream-download url to dest, retrying 5xx and network errors with backoff.

    4xx errors are raised at once.
    """
    log = logging.getLogger(__name__)
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            return
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code < 500:
                raise  # 4xx client error, a retry will not help
            if attempt == max_retries - 1:
                raise
            wait = backoff_s * (2 ** attempt)
            log.warning(f"  Download attempt {attempt + 1} failed ({exc}); retrying in {wait:.0f}s")
            time.sleep(wait)
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt == max_retries - 1:
                raise
            wait = backoff_s * (2 ** attempt)
            log.warning(f"  Download attempt {attempt + 1} failed ({exc}); retrying in {wait:.0f}s")
            time.sleep(wait)

# ============================================================
# PER-DAY PROCESSING
# ============================================================

def process_day(day: date, catalog, stations_df: pd.DataFrame) -> dict:
    """Download one L2B file and extract SIF for all stations."""
    log = logging.getLogger(__name__)
    result = {
        "date":             day.isoformat(),
        "n_stations_found": 0,
        "status":           "no_data",
        "error_msg":        "",
        "timestamp":        datetime.now(timezone.utc).isoformat(),
    }

    if FROM_LOCAL is not None:
        files = sorted((FROM_LOCAL / f"{day.year}").glob(f"{day:%Y%m%d}_*.nc"))
        if not files:
            return result
        obs = extract_stations_from_file(files[0], stations_df, day)
        result.update(n_stations_found=len(obs), status="done", observations=obs)
        return result

    url = get_l2b_url(catalog, day)
    if url is None:
        return result

    if KEEP_DIR is not None:
        return keep_day(day, url, result)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        _download(url, tmp_path)

        # Extract all stations
        obs = extract_stations_from_file(tmp_path, stations_df, day)
        result["n_stations_found"] = len(obs)
        result["status"] = "done"

        # The caller collects these into per-station lists
        result["observations"] = obs

    except Exception as exc:
        result["error_msg"] = str(exc)
        result["status"]    = "error"
        log.error(f"  Day {day}: {exc}")
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return result

def keep_day(day: date, url: str, result: dict) -> dict:
    """--keep-dir mode: download the day's global file to KEEP_DIR/YYYY/.

    Non-empty existing files are skipped. The size is checked against Content-Length
    when the server sends it.
    """
    log = logging.getLogger(__name__)
    out_dir = KEEP_DIR / f"{day.year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # the server's basename is a bare UUID, so prefix the date: YYYYMMDD_<uuid>.nc
    dest = out_dir / f"{day:%Y%m%d}_{Path(url.split('?')[0]).name}.nc"
    result["file"] = str(dest)
    if dest.exists() and dest.stat().st_size > 0:
        result["status"] = "exists"
        result["bytes"] = dest.stat().st_size
        return result
    part = dest.with_name(dest.name + ".part")
    try:
        _download(url, part)
        try:
            expected = int(requests.head(url, timeout=60, allow_redirects=True).headers.get("Content-Length", 0))
        except Exception:
            expected = 0
        got = part.stat().st_size
        if got == 0 or (expected and got != expected):
            raise IOError(f"size mismatch: got {got}, expected {expected}")
        part.rename(dest)
        result["status"] = "done"
        result["bytes"] = got
    except Exception as exc:
        result["status"] = "error"
        result["error_msg"] = str(exc)
        log.error(f"  Day {day}: {exc}")
        part.unlink(missing_ok=True)
    return result


# ============================================================
# SAVE PER-STATION ANNUAL FILE
# ============================================================

def save_station_year(station_dir: Path, station_id: str, year: int, obs_list: list):
    """Save obs_list (dicts with date, sif, sif_uncertainty) to {station_dir}/SIF/sif_{year}.nc."""
    log = logging.getLogger(__name__)
    if not obs_list:
        return
    out_dir = station_dir / "SIF"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sif_{year}.nc"
    if out_path.exists():
        log.debug(f"  Skipping {out_path} (already exists)")
        return

    times = pd.DatetimeIndex([o["date"] for o in obs_list])
    sif   = np.array([o["sif"] for o in obs_list], dtype=np.float32)
    unc   = np.array([o["sif_uncertainty"] for o in obs_list], dtype=np.float32)

    ds = xr.Dataset(
        {
            "sif":             ("time", sif,  {"units": "mW m-2 sr-1 nm-1", "long_name": "SIF_743"}),
            "sif_uncertainty": ("time", unc,  {"units": "mW m-2 sr-1 nm-1", "long_name": "SIF_743_uncertainty"}),
        },
        coords={"time": times},
    )
    ds.attrs["station_id"] = station_id
    ds.attrs["source"]     = f"{STAC_URL} / {COLLECTION}"
    ds.attrs["created"]    = datetime.now(timezone.utc).isoformat()
    tmp_out = out_dir / f"sif_{year}.tmp.nc"
    ds.to_netcdf(str(tmp_out))
    ds.close()
    tmp_out.rename(out_path)

# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download TROPOMI SIF")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override DATA_ROOT (reads {root}/station_splits.csv).")
    parser.add_argument("--stations-file", type=Path, default=None,
                        help="File with one station_id per line to restrict processing.")
    parser.add_argument("--keep-dir", type=Path, default=None,
                        help="Download-only: keep every global L2B file under KEEP_DIR/YYYY/.")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="--keep-dir only: restrict to these calendar years (e.g. one array task per year).")
    parser.add_argument("--end-date", default=None, help="--keep-dir only: last day, YYYY-MM-DD.")
    parser.add_argument("--max-days", type=int, default=None, help="--keep-dir only: first N days (for testing).")
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    parser.add_argument("--from-local", type=Path, default=None,
                        help="Extract from kept global files (KEEP_DIR layout) instead of downloading.")
    args = parser.parse_args()

    if args.keep_dir is not None:
        return keep_main(args)

    if args.data_root is not None:
        global DATA_ROOT, LOG_DIR, STATION_CSV
        DATA_ROOT   = args.data_root
        STATION_CSV = DATA_ROOT / "station_splits.csv"   # rebind the import-time value
        LOG_DIR     = DATA_ROOT / "logs"
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    setup_logging()
    log = logging.getLogger(__name__)

    df = load_stations()
    if TEST_MODE:
        df = df[df["station_id"] == TEST_STATION].reset_index(drop=True)
        log.info(f"TEST_MODE: running on {len(df)} station(s), {TEST_DAYS} days only")
    elif args.stations_file:
        keep = {l.strip() for l in args.stations_file.read_text().splitlines() if l.strip()}
        df   = df[df["station_id"].isin(keep)].reset_index(drop=True)
        log.info(f"Filtered to {len(df)} station(s) from {args.stations_file}")

    # Date range: SIF start to today minus the latency (or --end-date)
    max_end = date.today() - timedelta(days=LATENCY_DAYS)
    if args.end_date:
        max_end = date.fromisoformat(args.end_date)
    if args.from_local is not None:
        global FROM_LOCAL
        FROM_LOCAL = args.from_local
        log.info(f"from-local: {FROM_LOCAL}  stations from {STATION_CSV}")
    start_d = SIF_START_DATE
    end_d   = max_end

    # station_id -> year -> list of obs dicts
    station_obs: dict[str, dict[int, list]] = {
        sid: {} for sid in df["station_id"]
    }
    station_dirs: dict[str, Path] = {
        row["station_id"]: Path(row["station_dir"]) for _, row in df.iterrows()
    }

    # The STAC client is not thread-safe, so each worker opens its own
    log.info(f"Processing SIF from {start_d} to {end_d}")

    all_days = list(date_range(start_d, end_d))
    if TEST_MODE:
        all_days = all_days[:TEST_DAYS]
    log.info(f"Total days: {len(all_days)}")

    # (station, year) pairs that still need data
    all_years = {d.year for d in all_days}
    needed: set[tuple[str, int]] = {
        (sid, yr)
        for sid in df["station_id"]
        for yr in all_years
        if not (station_dirs[sid] / "SIF" / f"sif_{yr}.nc").exists()
    }
    log.info(f"Station-year pairs still needing data: {len(needed)}")

    # Stations still needing data, per year
    year_to_active: dict[int, pd.DataFrame] = {
        yr: df[df["station_id"].apply(lambda s: (s, yr) in needed)].reset_index(drop=True)
        for yr in all_years
    }

    # Pending days per year, so each year is written as soon as it is complete
    year_pending: dict[int, set] = defaultdict(set)
    for d in all_days:
        year_pending[d.year].add(d)

    done = [0]

    def _process_one_day(day):
        catalog = pystac_client.Client.open(STAC_URL) if FROM_LOCAL is None else None
        active = year_to_active.get(day.year, pd.DataFrame())
        if active.empty:
            log.debug(f"  Day {day}: all stations already have sif_{day.year}.nc, skipping")
            return {"date": day.isoformat(), "status": "skip",
                    "n_stations_found": 0, "error_msg": "", "timestamp": ""}
        return process_day(day, catalog, active)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_to_day = {pool.submit(_process_one_day, d): d for d in all_days}

        for fut in as_completed(fut_to_day):
            day = fut_to_day[fut]
            try:
                result = fut.result()
            except Exception as exc:
                log.error(f"  Worker error {day}: {exc}")
                year_pending[day.year].discard(day)
                continue

            done[0] += 1
            if done[0] % 100 == 0:
                log.info(f"  [{done[0]}/{len(all_days)}] processed up to {day}")

            obs = result.get("observations", {})
            for sid, o in obs.items():
                yr = o["date"].year
                if yr not in station_obs[sid]:
                    station_obs[sid][yr] = []
                station_obs[sid][yr].append(o)

            # Write a year to disk once all its days are done
            year_pending[day.year].discard(day)
            if not year_pending[day.year]:
                yr = day.year
                log.info(f"  Year {yr} complete — flushing to disk...")
                for sid in df["station_id"]:
                    obs_list = station_obs[sid].pop(yr, [])
                    if obs_list:
                        save_station_year(
                            station_dirs[sid], sid, yr,
                            sorted(obs_list, key=lambda x: x["date"]),
                        )
                log.info(f"  Year {yr} flushed.")

    log.info("Done.")


def keep_main(args):
    """Download-only mode: keep the global daily files; one ledger CSV per run."""
    global KEEP_DIR
    KEEP_DIR = args.keep_dir
    (KEEP_DIR / "logs").mkdir(parents=True, exist_ok=True)
    tag = "_".join(map(str, args.years)) if args.years else "all"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(KEEP_DIR / "logs" / f"keep_{tag}.log")])
    log = logging.getLogger(__name__)

    end_d = date.fromisoformat(args.end_date) if args.end_date else date.today() - timedelta(days=LATENCY_DAYS)
    days = [d for d in date_range(SIF_START_DATE, end_d) if not args.years or d.year in args.years]
    if args.max_days:
        days = days[: args.max_days]
    log.info(f"keep mode: {len(days)} days {days[0]}..{days[-1]} -> {KEEP_DIR}  workers={args.workers}")

    def _one(day):
        catalog = pystac_client.Client.open(STAC_URL)
        return process_day(day, catalog, None)

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_one, d): d for d in days}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as exc:
                r = {"date": futs[fut].isoformat(), "status": "error", "error_msg": str(exc)}
            rows.append(r)
            if i % 25 == 0 or i == len(days):
                gb = sum(x.get("bytes", 0) for x in rows if x.get("status") == "done") / 1e9
                log.info(f"  [{i}/{len(days)}] {gb:.1f} GB new in {(time.time() - t0) / 60:.1f} min")

    led = pd.DataFrame(rows).sort_values("date")
    led_path = KEEP_DIR / "logs" / f"ledger_{tag}.csv"
    led.to_csv(led_path, index=False)
    counts = led["status"].value_counts().to_dict()
    log.info(f"status counts: {counts}   ledger -> {led_path}")
    if counts.get("error", 0):
        log.error(f"{counts['error']} day(s) FAILED - resubmit the same command to retry them")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
