"""
Split constants: temporal cut, tile geometry, station categories and split settings.

No file reads or side effects. Constants plus three pure helpers.
"""

from __future__ import annotations

# ── temporal ────────────────────────────────────────────────────────────────────
TRAIN_YEARS       = list(range(2016, 2023))   # 2016-2022 inclusive
OOT_YEARS         = [2023, 2024, 2025]        # out-of-time test years
OOT_CUT_DATE      = 20230101                  # YYYYMMDD, first day not used in training

# Minimum record on each side of the cut.
MIN_PRE_CUT_DAYS  = 365   # fewer: the station is treated as out-of-sample (oos)
MIN_POST_CUT_DAYS = 365   # fewer: no full seasonal cycle for the OOT metric

# ── tile geometry ───────────────────────────────────────────────────────────────
# Each station has its own tile centred on it, so B lies in A's tile when d < HALF_TILE_M.
TILE_M       = 2240.0
PATCH_M      = 160.0      # one TerraMind token: 16 px x 10 m
HALF_TILE_M  = TILE_M / 2.0
DUP_M        = 50.0       # stations closer than this across networks are the same site

# ── holdout populations ─────────────────────────────────────────────────────────
# Dutch stations (TWENTE) are held out of training because the model is applied to the
# Netherlands.
NL_NETWORKS = frozenset({"TWENTE"})

# flux_only files have no soil moisture variable, so only these categories give targets.
SM_CATEGORIES  = ["sm_only", "sm_and_flux"]
ALL_CATEGORIES = ["sm_only", "sm_and_flux", "flux_only"]

# ── split assignment settings ───────────────────────────────────────────────────
RANDOM_SEED        = 42
COLOC_THRESHOLD_KM = 3.0
OOS_FRACTION       = 0.20
VAL_FRACTION       = 0.10
ABLATION_FRACTION  = 0.20
MIN_CELL_SIZE      = 3
OOT_MIN_PRE_YEARS  = 1
ELEV_IMBALANCE_TOL = 0.10
FLUX_SM_OOS_TARGET = 15

# ── invariants, checked at import ───────────────────────────────────────────────
assert not (set(TRAIN_YEARS) & set(OOT_YEARS)), "train years and OOT years overlap"
assert max(TRAIN_YEARS) < OOT_CUT_DATE // 10000, "TRAIN_YEARS runs past OOT_CUT_DATE"
assert min(OOT_YEARS) == OOT_CUT_DATE // 10000, "OOT_YEARS does not start at the cut"


def _truthy(v) -> bool:
    """True for a bool True or the string 'true' (any case)."""
    return str(v).strip().lower() == "true"


def category_of(row) -> str:
    """Station category (sm_only, sm_and_flux or flux_only) from has_soil_moisture/has_flux."""
    sm = _truthy(row.get("has_soil_moisture", False))
    fl = _truthy(row.get("has_flux", False))
    return "sm_and_flux" if (sm and fl) else ("sm_only" if sm else "flux_only")


def station_dir_name(row) -> str:
    """Directory name for a station_splits.csv row.

    ISMN rows give ISMN_{network}_{station_name}, all others {source_network}_{station_id}.
    """
    if str(row["source_network"]) == "ISMN":
        return f"ISMN_{row['network']}_{row['station_name']}"
    return f"{row['source_network']}_{row['station_id']}"


def station_key(row) -> str:
    """Globally unique station key. `station_id` alone is not unique across source networks."""
    return f"{row['source_network']}|{row['network']}|{row['station_id']}"
