"""Exact group-Shapley values (SHAPformer-style) for SoilMoistureModel.

Players are input groups. An absent player gets the same inputs the training dropout
produces, so every coalition is in-distribution. All 2^K coalitions are evaluated, and

    phi = W @ f,     f: (2^K, B, n_depths) coalition outputs,  W: (K, 2^K) fixed weights,

with W[i, S] = +w(|S|-1) if i in S else -w(|S|),  w(s) = s! (K-1-s)! / K!.
Efficiency holds exactly: phi.sum(0) == f[all] - f[none].

Enumeration and weights follow SHAPformer (KIT-IAI, Nat. Commun. 2026,
github.com/KIT-IAI/SHAPformer, src/shap.py). The absent recipes are ours.
Always present: SIF, TWSA, fine S2/S1 imagery.
"""
from math import factorial

import torch

from model import FINE_DEM, LULC_PAD

PLAYERS = ("era5", "sat", "dem", "lulc", "soil")


# ── Absent recipes: each returns new tensors for the keys it changes ─────────────────────
# Each matches the corresponding training dropout in dataset.py.

def _absent_era5(b):
    # ERA5 and its day-of-year zeroed (doy 0 is key-padded in the model)
    return {"era5": torch.zeros_like(b["era5"]), "era5_doys": torch.zeros_like(b["era5_doys"])}


def _absent_sat(b):
    # No anchor scene and no S2/S1 history
    return {
        "anchor_l12":     torch.zeros_like(b["anchor_l12"]),
        "anchor_rel_pos": torch.zeros_like(b["anchor_rel_pos"]),
        "anchor_orbit":   torch.zeros_like(b["anchor_orbit"]),
        "anchor_found":   torch.zeros_like(b["anchor_found"]),
        "s2_pyr":   torch.zeros_like(b["s2_pyr"]),   "s2_valid": torch.zeros_like(b["s2_valid"]),
        "s1_pyr":   torch.zeros_like(b["s1_pyr"]),   "s1_valid": torch.zeros_like(b["s1_valid"]),
    }


def _absent_dem(b, fine):
    # DEM tokens, flag and fine DEM channels zeroed (edits `fine` in place)
    fine[:, FINE_DEM] = 0
    return {"dem_pyr": torch.zeros_like(b["dem_pyr"]), "dem_valid": torch.zeros_like(b["dem_valid"])}


def _absent_lulc(b):
    # LULC tokens and flag zeroed, 10 m LULC map set to nodata
    return {"lulc_pyr": torch.zeros_like(b["lulc_pyr"]), "lulc_valid": torch.zeros_like(b["lulc_valid"]),
            "lulc": torch.full_like(b["lulc"], LULC_PAD)}


def _absent_soil(b):
    # Soil patch and flag zeroed
    return {"soil_patch": torch.zeros_like(b["soil_patch"]),
            "soil_valid": torch.zeros_like(b["soil_valid"])}


def apply_absent(batch: dict, present_mask: int, players=PLAYERS) -> dict:
    """Shallow copy of `batch` with each player whose bit in `present_mask` is 0 made absent.

    Bit i set means players[i] is present. Input tensors are not modified.
    """
    out = dict(batch)
    absent = [p for i, p in enumerate(players) if not (present_mask >> i) & 1]
    if not absent:
        return out
    fine = None
    for p in absent:
        if p == "era5":
            out.update(_absent_era5(batch))
        elif p == "sat":
            out.update(_absent_sat(batch))
        elif p == "dem":
            fine = batch["fine"].clone() if fine is None else fine
            out.update(_absent_dem(batch, fine))
        elif p == "lulc":
            out.update(_absent_lulc(batch))
        elif p == "soil":
            out.update(_absent_soil(batch))
        else:
            raise KeyError(f"unknown player {p!r}; have {players}")
    if fine is not None:
        out["fine"] = fine
    return out


# ── Shapley weights ─────────────────────────────────────────────────────────────────────

def shapley_weight_matrix(k: int) -> torch.Tensor:
    """W (k, 2^k), float64: phi = W @ f gives the exact Shapley values."""
    w = [factorial(s) * factorial(k - 1 - s) / factorial(k) for s in range(k)]
    W = torch.zeros(k, 2 ** k, dtype=torch.float64)
    for m in range(2 ** k):
        size = bin(m).count("1")
        for i in range(k):
            W[i, m] = w[size - 1] if (m >> i) & 1 else -w[size]
    return W


PAIRS = tuple((PLAYERS[i], PLAYERS[j])
              for i in range(len(PLAYERS)) for j in range(i + 1, len(PLAYERS)))


def interaction_weight_matrix(k: int) -> torch.Tensor:
    """Wi (k(k-1)/2, 2^k), float64: I = Wi @ f gives the pairwise Shapley interaction index
    (Grabisch & Roubens 1999) for every pair i < j, rows in PAIRS order:

        I_ij = sum over S not containing i, j of  s! (k-2-s)! / (k-1)!
                                                  * [f(S+i+j) - f(S+i) - f(S+j) + f(S)]

    I_ij < 0 means redundancy, I_ij > 0 synergy. This is the full index, twice the
    off-diagonal SHAP interaction value of Lundberg et al. (2020).
    """
    w = [factorial(s) * factorial(k - 2 - s) / factorial(k - 1) for s in range(k - 1)]
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            r = torch.zeros(2 ** k, dtype=torch.float64)
            bi, bj = 1 << i, 1 << j
            for m in range(2 ** k):
                if m & bi or m & bj:
                    continue
                ws = w[bin(m).count("1")]
                r[m | bi | bj] += ws
                r[m | bi] -= ws
                r[m | bj] -= ws
                r[m] += ws
            rows.append(r)
    return torch.stack(rows)


def self_test(k: int = 5) -> None:
    """Exactness checks on synthetic games with known Shapley values (CPU, no model)."""
    W = shapley_weight_matrix(k)
    full, none = 2 ** k - 1, 0
    # Additive game f(S) = sum_{i in S} a_i  ->  phi_i = a_i exactly.
    a = torch.arange(1, k + 1, dtype=torch.float64)
    f = torch.tensor([sum(a[i] for i in range(k) if (m >> i) & 1) for m in range(2 ** k)],
                     dtype=torch.float64)
    assert torch.allclose(W @ f, a), "additive game failed"
    # Pure pairwise interaction between players 0 and 1 -> split equally, others 0.
    f = torch.tensor([1.0 if (m & 1) and (m & 2) else 0.0 for m in range(2 ** k)], dtype=torch.float64)
    phi = W @ f
    assert torch.allclose(phi[:2], torch.tensor([0.5, 0.5], dtype=torch.float64)) and phi[2:].abs().max() < 1e-12
    # Efficiency on a random game.
    f = torch.randn(2 ** k, dtype=torch.float64)
    assert abs(float((W @ f).sum() - (f[full] - f[none]))) < 1e-10, "efficiency failed"

    # Pairwise interaction index
    Wi = interaction_weight_matrix(k)
    assert Wi.shape == (k * (k - 1) // 2, 2 ** k)
    p01 = 0                                   # pair (0, 1) is row 0
    # Additive game -> no interaction.
    f = torch.tensor([sum(a[i] for i in range(k) if (m >> i) & 1) for m in range(2 ** k)],
                     dtype=torch.float64)
    assert (Wi @ f).abs().max() < 1e-12, "interaction: additive game not 0"
    # AND game on {0,1} (pure synergy) -> I_01 = +1, every other pair 0.
    f = torch.tensor([1.0 if (m & 1) and (m & 2) else 0.0 for m in range(2 ** k)], dtype=torch.float64)
    I = Wi @ f
    assert abs(float(I[p01]) - 1.0) < 1e-12 and I[1:].abs().max() < 1e-12, "interaction: AND game"
    # OR game on {0,1} (pure redundancy) -> I_01 = -1.
    f = torch.tensor([1.0 if (m & 1) or (m & 2) else 0.0 for m in range(2 ** k)], dtype=torch.float64)
    I = Wi @ f
    assert abs(float(I[p01]) + 1.0) < 1e-12 and I[1:].abs().max() < 1e-12, "interaction: OR game"
    # 3-player unanimity game on {0,1,2} -> I = 1/2 for each pair inside, 0 outside.
    f = torch.tensor([1.0 if (m & 7) == 7 else 0.0 for m in range(2 ** k)], dtype=torch.float64)
    I = Wi @ f
    inside = [n for n, (i, j) in enumerate((i, j) for i in range(k) for j in range(i + 1, k))
              if i < 3 and j < 3]
    for n in range(len(I)):
        want = 0.5 if n in inside else 0.0
        assert abs(float(I[n]) - want) < 1e-12, f"interaction: unanimity game row {n}"


if __name__ == "__main__":
    self_test()
    print("shap_groups self-test: OK (additive, interaction split, efficiency, "
          "pair interaction AND/OR/unanimity)")
