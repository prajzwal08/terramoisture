"""Modality shuffling: tests whether a modality contributes to the prediction.

One modality is swapped with another sample's, all other inputs unchanged. Shuffling,
unlike zeroing, keeps the input distribution and breaks only its link to the sample.

Donor rules:
    cross_station   different site, same season (within season_window days)
    within_station  same site, more than min_doy_gap days apart

Used by eval_predict.py via --ablate / --ablate-mode / --seed.
"""
import numpy as np
import torch

# Key map for the older patchwise architecture. All keys of a modality move together.
MODALITY_KEYS = {
    "s2":   ["s2_hist", "s2_hist_valid", "s2_doys", "s2_valid", "s2_rel_pos"],
    "s1":   ["s1_hist", "s1_hist_valid", "s1_doys", "s1_valid", "s1_rel_pos"],
    "dem":  ["dem_tok"],
    "lulc": ["lulc_tok"],
    # Positive control: shuffling ERA5 should change the prediction.
    "era5": ["era5", "era5_doys"],
}
MODALITY_KEYS["sat"] = (MODALITY_KEYS["s2"] + MODALITY_KEYS["s1"]
                        + MODALITY_KEYS["dem"] + MODALITY_KEYS["lulc"])

# ── Key map for the older pooled U-Net architecture ────────────────────────────────────────
# Checked strictly: every listed key must be present.
MODALITY_KEYS_UNET = {
    "s2":     ["s2_pyr", "s2_doys", "s2_valid", "s2_rel_pos"],
    "s1":     ["s1_pyr", "s1_doys", "s1_valid", "s1_rel_pos"],
    "dem":    ["dem_pyr"],
    "lulc":   ["lulc_pyr"],
    "era5":   ["era5", "era5_doys"],
    "sif":    ["sif",  "sif_doys",  "sif_rel_pos",  "sif_valid"],
    "twsa":   ["twsa", "twsa_doys", "twsa_rel_pos", "twsa_valid"],
    "anchor": ["anchor_l3", "anchor_l6", "anchor_l9", "anchor_l12",
               "anchor_rel_pos", "anchor_orbit"],
    "soil":   ["soil_patch"],
}
MODALITY_KEYS_UNET["sat"] = (MODALITY_KEYS_UNET["s2"] + MODALITY_KEYS_UNET["s1"]
                             + MODALITY_KEYS_UNET["dem"] + MODALITY_KEYS_UNET["lulc"]
                             + MODALITY_KEYS_UNET["anchor"])

# ── Key map for the released model (arch "s48") ───────────────────────────────────────────
# Keys of the SoilMoistureDataset item. A tuple (key, start, stop) swaps only those channels:
# `fine` holds S2 (0:12) | S1 (12:17) | DEM (17:19). Checked strictly: every key must exist.
_S2_160   = ["s2_pyr", "s2_doys", "s2_valid", "s2_rel_pos"]
_S1_160   = ["s1_pyr", "s1_doys", "s1_valid", "s1_rel_pos", "s1_orbit"]
_ANCHOR   = ["anchor_l12", "anchor_rel_pos", "anchor_orbit", "anchor_found"]
_FINE_IMG = [("fine", 0, 17)]                       # 20 m S2 + S1 channels, DEM kept
MODALITY_KEYS_S48 = {
    "era5":   ["era5", "era5_doys", "era5_rel_pos"],
    "s2":     _S2_160,                              # 160 m S2 history (anchor untouched)
    "s1":     _S1_160,                              # 160 m S1 history (anchor untouched)
    "sat160": _S2_160 + _S1_160 + _ANCHOR,          # every 160 m satellite token
    "fine":   _FINE_IMG,                            # 20 m imagery
    "sat":    _S2_160 + _S1_160 + _ANCHOR + _FINE_IMG,   # all satellite, 160 m + 20 m
    "dem":    ["dem_pyr", "dem_valid", ("fine", 17, 19)],
    "lulc":   ["lulc_pyr", "lulc_valid", "lulc"],   # 160 m tokens + the 10 m class map
    "soil":   ["soil_patch", "soil_valid"],
    "sif":    ["sif", "sif_doys", "sif_rel_pos", "sif_valid"],
    "twsa":   ["twsa", "twsa_doys", "twsa_rel_pos", "twsa_valid"],
}

KEY_MAPS = {"patchwise": MODALITY_KEYS, "unet": MODALITY_KEYS_UNET, "s48": MODALITY_KEYS_S48}
_STRICT_ARMS = {"unet", "s48"}

# Modalities allowed to match no key in a sample (none). All others must match at least one.
_OPTIONAL_MODALITIES: set[str] = set()

MODALITIES = sorted(set(MODALITY_KEYS) | set(MODALITY_KEYS_UNET) | set(MODALITY_KEYS_S48))


def build_donor_map(samples, mode: str, seed: int = 0, season_window: int = 15,
                    min_doy_gap: int = 60, max_tries: int = 40):
    """Pick a donor sample for each sample. Returns (donor index array, stats dict).

    Uses sample metadata only (station_key, doy), with rejection sampling. Samples without
    a valid donor keep themselves, and their count is reported in the stats.
    """
    rng = np.random.default_rng(seed)
    n = len(samples)
    doys = np.fromiter((s["doy"] for s in samples), dtype=np.int32, count=n)
    stations = np.array([s["station_key"] for s in samples])

    donor = np.arange(n, dtype=np.int64)
    n_fallback = 0

    if mode == "cross_station":
        buckets = {}
        for i, d in enumerate(doys):
            buckets.setdefault(int(d) // season_window, []).append(i)
        buckets = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}
        for i in range(n):
            pool = buckets[int(doys[i]) // season_window]
            if len(pool) < 2:
                n_fallback += 1
                continue
            for _ in range(max_tries):
                j = int(pool[rng.integers(len(pool))])
                if stations[j] != stations[i]:
                    donor[i] = j
                    break
            else:
                n_fallback += 1
    elif mode == "within_station":
        by_station = {}
        for i, k in enumerate(stations):
            by_station.setdefault(k, []).append(i)
        by_station = {k: np.asarray(v, dtype=np.int64) for k, v in by_station.items()}
        for i in range(n):
            pool = by_station[stations[i]]
            if len(pool) < 2:
                n_fallback += 1
                continue
            for _ in range(max_tries):
                j = int(pool[rng.integers(len(pool))])
                g = abs(int(doys[j]) - int(doys[i]))
                if min(g, 365 - g) > min_doy_gap:     # circular day-of-year distance
                    donor[i] = j
                    break
            else:
                n_fallback += 1
    else:
        raise ValueError(f"unknown mode {mode!r}")

    changed = donor != np.arange(n)
    gap = np.abs(doys[donor].astype(int) - doys.astype(int))
    gap = np.minimum(gap, 365 - gap)                                 # circular
    stats = {
        "mode": mode, "seed": seed, "n_samples": n,
        "n_fallback": int(n_fallback),
        "frac_donor_assigned": float(changed.mean()),
        "frac_donor_diff_station": float((stations[donor] != stations).mean()),
        "median_abs_doy_gap": float(np.median(gap)),
    }
    return donor, stats


class AblationDataset(torch.utils.data.Dataset):
    """Wraps SoilMoistureDataset and replaces one modality with a donor sample's.

    Donors come from the whole dataset, not from within a batch, because an unshuffled
    batch holds consecutive days of one station.
    """

    def __init__(self, base, modality: str, mode: str, seed: int = 0,
                 arm: str = "patchwise", **kw):
        if arm not in KEY_MAPS:
            raise ValueError(f"arm must be one of {sorted(KEY_MAPS)}, got {arm!r}")
        keys_map = KEY_MAPS[arm]
        if modality not in keys_map:
            raise ValueError(f"modality {modality!r} is not defined for arm {arm!r}; "
                             f"available: {sorted(keys_map)}")
        self.base = base
        self.arm = arm
        self.modality = modality
        self.keys = keys_map[modality]
        self.donor, self.stats = build_donor_map(base.samples, mode, seed, **kw)
        self.stats["modality"] = modality
        self.stats["arm"] = arm
        self.stats["keys"] = list(self.keys)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        j = int(self.donor[i])
        if j == i:
            return item                       # fallback: nothing to swap
        d = self.base[j]
        n_swapped = 0
        for k in self.keys:
            if isinstance(k, tuple):              # channel slice of a stacked tensor
                name, a, b = k
                if name in d and name in item:
                    t = item[name].clone()        # copy, so a cached array is not edited
                    t[a:b] = d[name][a:b]
                    item[name] = t
                    n_swapped += 1
            elif k in d:
                item[k] = d[k]
                n_swapped += 1
        if self.arm in _STRICT_ARMS and n_swapped != len(self.keys):
            # A modality moves as a whole or not at all.
            missing = [k for k in self.keys if (k[0] if isinstance(k, tuple) else k) not in d]
            raise KeyError(
                f"ablation '{self.modality}' (arm={self.arm}) swapped {n_swapped} of "
                f"{len(self.keys)} keys; missing {missing}. A partial swap is incoherence, "
                f"not absence — refusing. Sample keys: {sorted(d)[:12]}..."
            )
        if n_swapped == 0 and self.modality not in _OPTIONAL_MODALITIES:
            # A key list that matches nothing would silently ablate nothing.
            raise KeyError(
                f"ablation '{self.modality}' matched none of {self.keys} in the sample. "
                f"Sample keys: {sorted(d)[:12]}... MODALITY_KEYS is stale for this arch."
            )
        return item

    def report(self) -> str:
        s = self.stats
        return (f"  ablation: {s['modality']} ({len(s['keys'])} keys) "
                f"mode={s['mode']} seed={s['seed']}\n"
                f"    donors assigned {s['frac_donor_assigned']:.1%}, "
                f"fallback {s['n_fallback']}, "
                f"donor from a different station {s['frac_donor_diff_station']:.1%}, "
                f"median |Δdoy| {s['median_abs_doy_gap']:.0f} d")


# ── Effective resolution: block-average the within-tile spatial inputs ─────────────────
# Averages the spatially varying inputs (fine 20 m, lulc 10 m, soil_patch ~30 m, anchor_l12
# 160 m) to (112/b) x (112/b) blocks, removing detail below b * 20 m. Block size b is in 20 m
# map pixels and must divide 112. Grids already coarser are left alone. b = 1 is the identity.
_FINE_VALUE_VALID = ((0, 10, 10),    # S2 bands 0:10, masked by s2_valid (ch 10)
                     (12, 14, 14),   # S1 VV|VH 12:14, masked by s1_valid (ch 14)
                     (17, 18, 18))   # DEM 17,        masked by dem_valid (ch 18)
_LULC_NCLASS = 11                    # TerraMind indices 0..9 + LULC_PAD (10)


def _blocks(x: torch.Tensor, n: int) -> torch.Tensor:
    """(C, H, W) float -> each of n x n blocks replaced by its mean, same shape."""
    import torch.nn.functional as F
    H, W = x.shape[-2:]
    return F.interpolate(F.adaptive_avg_pool2d(x[None], n), size=(H, W), mode="nearest")[0]


def coarsen_item(item: dict, b: int) -> dict:
    """Return a copy of `item` whose spatial inputs hold no detail below b * 20 m."""
    if 112 % b:
        raise ValueError(f"block {b} must divide 112")
    n = 112 // b
    out = dict(item)

    fine = item["fine"].float().clone()                  # copy, so a cached array is not edited
    for a, z, v in _FINE_VALUE_VALID:
        val  = fine[v:v + 1]
        mv   = _blocks(val, n)
        mean = _blocks(fine[a:z] * val, n) / mv.clamp(min=1e-6)
        fine[a:z] = torch.where(mv > 0, mean, fine[a:z])   # an all-invalid block keeps its values
    out["fine"] = fine.to(item["fine"].dtype)

    lulc = item["lulc"].long()                           # (224, 224) class ids: block mode
    if b > 1:                                            # b = 1: the model pools 2x2 itself
        onehot = torch.nn.functional.one_hot(lulc.clamp(0, _LULC_NCLASS - 1),
                                             _LULC_NCLASS).permute(2, 0, 1).float()
        out["lulc"] = _blocks(onehot, n).argmax(0).to(item["lulc"].dtype)

    for key in ("soil_patch",):                          # (21, 74, 74)
        if n < item[key].shape[-1]:
            out[key] = _blocks(item[key].float(), n).to(item[key].dtype)

    a12 = item["anchor_l12"]                             # (196, 768) = 14 x 14 tokens
    if n < 14:
        g = a12.float().reshape(14, 14, -1).permute(2, 0, 1)
        out["anchor_l12"] = _blocks(g, n).permute(1, 2, 0).reshape(196, -1).to(a12.dtype)
    return out


class BlockAverageDataset(torch.utils.data.Dataset):
    """Wraps SoilMoistureDataset and block-averages each item's spatial inputs."""

    def __init__(self, base, block: int):
        if 112 % block:
            raise ValueError(f"block {block} must divide 112")
        self.base, self.block = base, block

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return coarsen_item(self.base[i], self.block)
