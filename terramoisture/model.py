"""
SoilMoistureModel: temporal transformer trunk, fine CNN encoder, U-Net decoder, two heads.

  Trunk: one temporal transformer over
    [ depth CLS x3 | DEM pyr x4 | LULC pyr x4 | soil x4 | anchor L12 x196 |
      S2 pyr x MAX_S2*4 | S1 pyr x MAX_S1*4 | ERA5 x365 | SIF x50 | TWSA x12 ]
    -> bottleneck (B, 768, 14, 14) @ 160 m from the 196 anchor rows
    -> context (B, 768), mean of the valid non-spatial, non-CLS rows
    -> depth_ctx (B, 3, 768), the three CLS rows

  Fine encoder: light CNN on the latest imagery on or before day D
    fine (B, 19, 112, 112) @ 20 m (S2 12 | S1 5 | DEM 2), lulc (B, 224, 224) @ 10 m
    -> E1 32 @112 (20 m), E2 64 @56 (40 m), E3 128 @28 (80 m)

  Decoder: 14 -> 28 -> 56 -> 112, each skip FiLM-modulated by `context`
    -> z (B, 64, 112, 112)

  Heads on z
    SM   one head per depth, FiLM'd by its CLS row -> (B, 3, 112, 112), station pixel (56, 56)
    LST  1x1 conv, 5x5 average pool -> (B, 1, 22, 22) LST map @ 100 m, in units of
         sigma_ST (K when lst_units='K'). In the default pattern mode only the within-tile
         pattern is trained, the tile level has no meaning.

  All normalisation layers are GroupNorm.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth: drop the entire layer residual with probability drop_prob."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        noise = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep).div_(keep)
        return x * noise


class DropPathTransformerLayer(nn.Module):
    """nn.TransformerEncoderLayer wrapped with stochastic depth on the combined residual."""
    def __init__(self, layer: nn.TransformerEncoderLayer, drop_prob: float = 0.0):
        super().__init__()
        self.layer = layer
        self.drop_path = DropPath(drop_prob)

    def forward(self, x: torch.Tensor, src_key_padding_mask=None) -> torch.Tensor:
        y = self.layer(x, src_key_padding_mask=src_key_padding_mask)
        if self.drop_path.drop_prob > 0.0:
            return x + self.drop_path(y - x)
        return y


# ── Positional encoding ──────────────────────────────────────────────────────

# Highest day-of-year harmonic. About 2-week resolution, below the daily Nyquist limit (182).
DOY_MAX_HARMONIC = 26

# Init scales for positional and modality embeddings. Driver tokens (MLP outputs, std ~0.2)
# are about 20x smaller than frozen TerraMind tokens (std ~4.7), so each gets its own scale.
EMB_INIT_STD      = 0.02    # driver tokens (era5, sif, twsa, soil)
HIST_EMB_INIT_STD = 1.0     # frozen TerraMind tokens (pyramids, anchor)


def circular_doy_pe(doys: torch.Tensor, dim: int = 768,
                    scale: float = EMB_INIT_STD) -> torch.Tensor:
    """Circular day-of-year encoding, periodic over a year so DOY 365 and DOY 1 are close.

    Integer harmonics, geometrically spaced in [1, DOY_MAX_HARMONIC]: periodic over a year,
    most channels at low frequencies, capped to avoid aliasing.

    doys: (N,) long, day of year in [1, 365]. Returns (N, dim) float, channel std ~ `scale`.
    """
    device = doys.device
    base   = 2.0 * math.pi / 365.25
    k      = torch.round(torch.exp(torch.linspace(
        0.0, math.log(DOY_MAX_HARMONIC), dim // 2, device=device))).float()   # (dim//2,)
    angles = doys.float().unsqueeze(1) * base * k                     # (N, dim//2)
    pe     = torch.zeros(len(doys), dim, device=device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    # sin/cos have RMS 1/sqrt(2), so rescale to std `scale`.
    return pe * (scale * math.sqrt(2.0))                               # (N, dim)


def _gn(c: int) -> nn.GroupNorm:
    """GroupNorm with at most 8 groups and at least 4 channels per group.

    Per-sample statistics, so train and eval behave the same at small per-GPU batch sizes.
    """
    return nn.GroupNorm(max(1, min(8, c // 4)), c)


# ── Fine imagery layout ─────────────────────────────────────────────────────
#
# `fine` is (19, 112, 112) at 20 m from dataset.py, normalised with TerraMind's constants,
# invalid pixels zeroed. Valid flags are separate channels, so missing data is explicit.

FINE_S2    = slice(0, 12)    # 10 bands (B01/B09 dropped) | s2_valid | s2_age
FINE_S1    = slice(12, 17)   # VV | VH | s1_valid | s1_age | orbit (0 asc, 1 desc)
FINE_DEM   = slice(17, 19)   # DEM | dem_valid
FINE_CH    = 19
FINE_VALID = {"s2": 10, "s1": 14, "dem": 18}     # absolute channel index of each flag

# Layout for fine_inputs="indices" (11 ch). FineEncoder converts the 19-ch tensor on the
# device after modality dropout, so the dataset is the same in both modes.
FINE_IDX_S2    = slice(0, 4)     # NDVI | NDMI | s2_valid | s2_age
FINE_IDX_S1    = slice(4, 9)     # VV z | CR (VH-VV dB, scaled) | valid | age | orbit
FINE_IDX_DEM   = slice(9, 11)    # DEM | dem_valid
FINE_IDX_CH    = 11
FINE_IDX_VALID = {"s2": 2, "s1": 6, "dem": 10}

# TerraMind normalisation constants (as in csvs/fine_stats.json), used to recover DN.
# Kept S2 bands: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12.
_S2_IDX  = {"B04": 2, "B08": 6, "B8A": 7, "B11": 8}
_S2_MEAN = {"B04": 1853.91,  "B08": 3083.234, "B8A": 3132.22,  "B11": 2424.884}
_S2_STD  = {"B04": 2134.138, "B08": 1871.918, "B8A": 1753.829, "B11": 1434.261}
S2_BOA_OFFSET = 1000.0           # processing baseline 4.0: 1000 DN = 0 reflectance
_S1_MEAN = (-10.93, -17.329)     # VV, VH dB
_S1_STD  = (4.391, 4.459)
CR_SHIFT, CR_SCALE = 6.4, 3.0    # fixed scaling: (CR + 6.4) / 3
_IDX_DEN_FLOOR = 200.0           # DN: index set to 0 where |a + b| < 0.02 reflectance,
                                 # so fp16 rounding is not amplified in near-zero ratios


def fine_to_indices(fine: torch.Tensor) -> torch.Tensor:
    """(B, 19, H, W) z-scored fine tensor -> (B, 11, H, W) index tensor.

    NDVI and NDMI from DN with the +1000 offset removed,
    CR = (VH_dB - VV_dB + CR_SHIFT) / CR_SCALE. Index channels are 0 where the modality is
    invalid, so dropped inputs stay missing.
    """
    f = fine.float()

    def dn(b):
        return f[:, _S2_IDX[b]] * _S2_STD[b] + _S2_MEAN[b] - S2_BOA_OFFSET

    def nd(a, b):
        num, den = a - b, a + b
        ok = den.abs() > _IDX_DEN_FLOOR
        return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)),
                           torch.zeros_like(den)).clamp(-1.0, 1.0)

    s2v = (f[:, FINE_VALID["s2"]] > 0).to(f.dtype)
    s1v = (f[:, FINE_VALID["s1"]] > 0).to(f.dtype)
    ndvi  = nd(dn("B08"), dn("B04")) * s2v
    ndmi  = nd(dn("B8A"), dn("B11")) * s2v
    vv_db = f[:, 12] * _S1_STD[0] + _S1_MEAN[0]
    vh_db = f[:, 13] * _S1_STD[1] + _S1_MEAN[1]
    cr    = (vh_db - vv_db + CR_SHIFT) / CR_SCALE * s1v
    return torch.stack([
        ndvi, ndmi, f[:, 10], f[:, 11],                     # S2
        f[:, 12] * s1v, cr, f[:, 14], f[:, 15], f[:, 16],   # S1
        f[:, 17], f[:, 18],                                 # DEM
    ], dim=1)


def fine_layout(fine_inputs: str = "bands") -> dict:
    if fine_inputs == "bands":
        return {"s2": FINE_S2, "s1": FINE_S1, "dem": FINE_DEM, "ch": FINE_CH, "valid": FINE_VALID}
    if fine_inputs == "indices":
        return {"s2": FINE_IDX_S2, "s1": FINE_IDX_S1, "dem": FINE_IDX_DEM, "ch": FINE_IDX_CH,
                "valid": FINE_IDX_VALID}
    raise ValueError(f"fine_inputs must be 'bands' or 'indices', got {fine_inputs!r}")

LULC_N_CLASSES = 10          # TerraMind LULC indices 0..9
LULC_PAD       = 10          # nodata, fixed zero embedding
LULC_EMB_DIM   = 8

ENC_CH = (32, 64, 128)       # E1 @112 (20 m), E2 @56 (40 m), E3 @28 (80 m)


def _masked_avg_pool(x: torch.Tensor, m: torch.Tensor, k: int) -> torch.Tensor:
    """Mean over valid pixels, pool(x*m) / pool(m), 0 where none are valid."""
    num = F.avg_pool2d(x * m, k)
    den = F.avg_pool2d(m, k)
    return num / den.clamp_min(1e-6) * (den > 0)


class _ConvBlock(nn.Module):
    """2 x (3x3 conv -> GroupNorm -> ReLU). `stride` applies to the first conv only.

    The decoder zero-initialises skip columns via `.net[0].weight`.
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _stem(in_ch: int, out_ch: int) -> nn.Sequential:
    """Per-modality stem without normalisation, so zeroed cloud/nodata pixels do not shift
    the statistics of clear pixels. Inputs are already normalised."""
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True))


def _stem_dem(in_ch: int, out_ch: int) -> nn.Sequential:
    """DEM stem without normalisation, which keeps the relief amplitude of each tile.
    Replicate padding avoids a false edge at the tile border."""
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="replicate"),
                         nn.ReLU(inplace=True))


class FineEncoder(nn.Module):
    """
    Light CNN on the latest imagery: one stem per modality, then three levels (~0.3 M params).

        S2 12 -> 16 | S1 5 -> 8 | DEM 2 -> 4 | LULC emb 8 @10 m -> 2x2 mean -> 4  = 32 @112
        E1 32 @112   E2 64 @56   E3 128 @28

    LULC is embedded at 10 m and then averaged to 20 m over valid pixels, so mixed pixels
    keep their class composition.

    fine_skips="pool" (ablation): masked average pooling of the raw channels to each scale,
    then a 1x1 conv, with no spatial neighbourhood.

    Modality dropout (training only): with probability `modality_dropout` per sample, zero
    all S2 or all S1 channels, including valid flag and age.
    """

    def __init__(self, fine_skips: str = "cnn", modality_dropout: float = 0.2,
                 fine_inputs: str = "bands"):
        super().__init__()
        if fine_skips not in ("cnn", "pool"):
            raise ValueError(f"fine_skips must be 'cnn' or 'pool', got {fine_skips!r}")
        self.fine_skips       = fine_skips
        self.modality_dropout = modality_dropout
        self.fine_inputs      = fine_inputs
        L = self.layout       = fine_layout(fine_inputs)   # "bands" 19 ch | "indices" 11 ch

        self.lulc_emb = nn.Embedding(LULC_N_CLASSES + 1, LULC_EMB_DIM, padding_idx=LULC_PAD)

        if fine_skips == "cnn":
            self.stem_s2   = _stem(L["s2"].stop - L["s2"].start, 16)
            self.stem_s1   = _stem(L["s1"].stop - L["s1"].start, 8)
            self.stem_dem  = _stem_dem(L["dem"].stop - L["dem"].start, 4)
            self.stem_lulc = _stem(LULC_EMB_DIM, 4)
            self.enc1 = _ConvBlock(32, ENC_CH[0])
            self.enc2 = _ConvBlock(ENC_CH[0], ENC_CH[1], stride=2)
            self.enc3 = _ConvBlock(ENC_CH[1], ENC_CH[2], stride=2)
        else:
            n_in = L["ch"] + LULC_EMB_DIM
            self.pool_proj = nn.ModuleList([nn.Conv2d(n_in, c, 1) for c in ENC_CH])

    def _drop_modality(self, fine: torch.Tensor) -> torch.Tensor:
        if not self.training or self.modality_dropout <= 0.0:
            return fine
        B = fine.shape[0]
        drop  = torch.rand(B, device=fine.device) < self.modality_dropout      # (B,)
        which = torch.rand(B, device=fine.device) < 0.5                        # True = S2
        keep  = torch.ones(B, FINE_CH, 1, 1, device=fine.device, dtype=fine.dtype)
        keep[:, FINE_S2] = (~(drop & which)).to(fine.dtype).view(B, 1, 1, 1)
        keep[:, FINE_S1] = (~(drop & ~which)).to(fine.dtype).view(B, 1, 1, 1)
        return fine * keep

    def _lulc_20m(self, lulc: torch.Tensor) -> torch.Tensor:
        """(B, 224, 224) long @ 10 m -> (B, 8, 112, 112) float @ 20 m, masked 2x2 mean."""
        e = self.lulc_emb(lulc).permute(0, 3, 1, 2)                    # (B, 8, 224, 224)
        m = (lulc != LULC_PAD).unsqueeze(1).to(e.dtype)                # (B, 1, 224, 224)
        return _masked_avg_pool(e, m, 2)

    def forward(self, fine: torch.Tensor, lulc: torch.Tensor):
        """Returns [E1 (B,32,112,112), E2 (B,64,56,56), E3 (B,128,28,28)]."""
        fine = self._drop_modality(fine.float())          # on the 19-ch tensor in both modes
        if self.fine_inputs == "indices":
            fine = fine_to_indices(fine)
        lulc = self._lulc_20m(lulc.long())
        L = self.layout

        if self.fine_skips == "cnn":
            x = torch.cat([
                self.stem_s2(fine[:, L["s2"]]),
                self.stem_s1(fine[:, L["s1"]]),
                self.stem_dem(fine[:, L["dem"]]),
                self.stem_lulc(lulc),
            ], dim=1)                                                  # (B, 32, 112, 112)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            return [e1, e2, e3]

        # pool: each modality is averaged over its own valid pixels only.
        x = torch.cat([fine, lulc], dim=1)                             # (B, 27, 112, 112)
        m = torch.ones_like(x[:, :1]).expand_as(x).clone()
        for name in ("s2", "s1", "dem"):
            v = L["valid"][name]
            m[:, L[name]] = fine[:, v:v + 1]
        m[:, L["ch"]:] = (lulc.abs().sum(1, keepdim=True) > 0).to(x.dtype)
        outs = []
        for k, proj in zip((1, 2, 4), self.pool_proj):
            outs.append(proj(x if k == 1 else _masked_avg_pool(x, m, k)))
        return outs


# ── Decoder ──────────────────────────────────────────────────────────────────

class FiLMLayer(nn.Module):
    """FiLM: scale and shift a feature map from a context vector. Starts as the identity."""

    def __init__(self, d_context: int, n_channels: int):
        super().__init__()
        self.proj = nn.Linear(d_context, 2 * n_channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.ones_(self.proj.bias[:n_channels])    # scale → 1 at init
        nn.init.zeros_(self.proj.bias[n_channels:])   # shift → 0 at init

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)  context: (B, d_context)
        params = self.proj(context)                               # (B, 2C)
        C      = x.shape[1]
        scale  = params[:, :C].unsqueeze(-1).unsqueeze(-1)       # (B, C, 1, 1)
        shift  = params[:, C:].unsqueeze(-1).unsqueeze(-1)
        return scale * x + shift


LST_POOL = 5                 # 112 @ 20 m -> 22 @ 100 m over pixels 0..109
LST_N    = 22


class UNetDecoder(nn.Module):
    """
    U-Net decoder 14 -> 28 -> 56 -> 112 (20 m), with fine encoder features as skips.

    Each stage's first conv sees [upsampled path | skip]. With skip_zero_init the skip
    weights start at zero, so training starts from the bottleneck-only decoder.
    """

    def __init__(
        self,
        in_ch:     int   = 768,
        dec_ch:    tuple = (512, 256, 128, 64),
        n_depths:  int   = 3,
        d_context: int   = 768,
        head_bias_init: list[float] | None = None,
        skip_zero_init: bool = True,
    ):
        super().__init__()
        c = dec_ch
        self.n_depths = n_depths

        self.bottle_proj = nn.Conv2d(in_ch, c[0], 1)
        self.film_skip   = nn.ModuleList([FiLMLayer(d_context, e) for e in ENC_CH[::-1]])

        self.up    = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = _ConvBlock(c[0] + ENC_CH[2], c[1], dropout=0.15)   # @28
        self.conv2 = _ConvBlock(c[1] + ENC_CH[1], c[2], dropout=0.15)   # @56
        self.conv3 = _ConvBlock(c[2] + ENC_CH[0], c[3], dropout=0.15)   # @112
        # Without skip_zero_init the skip columns keep the default init.
        if skip_zero_init:
            with torch.no_grad():
                for conv, c_path in ((self.conv1, c[0]), (self.conv2, c[1]), (self.conv3, c[2])):
                    conv.net[0].weight[:, c_path:].zero_()

        self.pre_head_drop = nn.Dropout(0.1)

        # One independent head per depth, each FiLM'd by its own CLS row.
        self.depth_film = nn.ModuleList([FiLMLayer(d_context, c[3]) for _ in range(n_depths)])
        self.heads      = nn.ModuleList([nn.Conv2d(c[3], 1, 1) for _ in range(n_depths)])
        # Zero weights and bias = train-set mean per depth, so each head starts at its mean.
        for h in self.heads:
            nn.init.zeros_(h.weight)
        if head_bias_init is not None:
            if len(head_bias_init) != n_depths:
                raise ValueError(f"head_bias_init needs {n_depths} values, "
                                 f"got {len(head_bias_init)}")
            with torch.no_grad():
                for h, b in zip(self.heads, head_bias_init):
                    h.bias.fill_(float(b))

        # Thermal head, reads z directly.
        self.head_lst = nn.Conv2d(c[3], 1, 1)

    def forward(self, bottleneck, skips, context, depth_ctx):
        # skips [E1 @112, E2 @56, E3 @28], context (B, d), depth_ctx (B, n_depths, d)
        e1, e2, e3 = skips
        x = self.bottle_proj(bottleneck)                                        # (B,512,14,14)
        x = self.conv1(torch.cat([self.up(x), self.film_skip[0](e3, context)], 1))  # @28
        x = self.conv2(torch.cat([self.up(x), self.film_skip[1](e2, context)], 1))  # @56
        z = self.conv3(torch.cat([self.up(x), self.film_skip[2](e1, context)], 1))  # @112
        x = self.pre_head_drop(z)

        # Heads run in fp32: bf16 precision (~1e-3 at SM = 0.5) is too coarse for the outputs.
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf, dcf = x.float(), depth_ctx.float()
            sm = torch.cat([self.heads[d](self.depth_film[d](xf, dcf[:, d, :]))
                            for d in range(self.n_depths)], dim=1)             # (B,3,112,112)
            lst_map = self.head_lst(xf)                                         # (B,1,112,112)
            n = LST_POOL * LST_N
            lst = F.avg_pool2d(lst_map[:, :, :n, :n], LST_POOL)                 # (B,1,22,22)
        return sm, lst, z


# ── Soil encoder ─────────────────────────────────────────────────────────────

class SoilEncoder(nn.Module):
    """
    Depthwise-separable CNN with a 4-scale spatial pyramid for the soil patch.

    Input (B, 21, 74, 74) @ 30 m, NaN-free. Output (B, 4, 768), four soil tokens.
      Block 1: DWConv 3x3 -> PWConv 21->32 -> GN -> GELU            (B, 32, 74, 74)
      Block 2: DWConv 3x3 stride 2 -> PWConv 32->64 -> GN -> GELU   (B, 64, 37, 37)
      Pyramid: centre 1x1 / 3x3 / 7x7 / full 37x37 mean -> Linear 64->768
    """
    IN_CH  = 21
    MID_CH = 32
    OUT_CH = 64

    def __init__(self, d_model: int = 768):
        super().__init__()
        c = self.OUT_CH
        self.block1 = nn.Sequential(
            nn.Conv2d(self.IN_CH,  self.IN_CH,  3, padding=1, groups=self.IN_CH,  bias=False),
            nn.Conv2d(self.IN_CH,  self.MID_CH, 1, bias=False),
            _gn(self.MID_CH),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(self.MID_CH, self.MID_CH, 3, stride=2, padding=1, groups=self.MID_CH, bias=False),
            nn.Conv2d(self.MID_CH, c,           1, bias=False),
            _gn(c),
            nn.GELU(),
        )
        self.proj = nn.ModuleList([nn.Linear(c, d_model) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x  = self.block1(x)                                         # (B, 32, 74, 74)
        x  = self.block2(x)                                         # (B, 64, 37, 37)
        cy = cx = 18                                                 # centre of 37×37
        # Cells are 60 m after the stride. A k x k window spans k*60 m and sees
        # (5 + 2(k-1)) * 30 m of input.
        t0 = x[:, :, cy:cy+1,   cx:cx+1  ].mean(dim=(-2, -1))     # 1×1   win 60 m,  RF 150 m
        t1 = x[:, :, cy-1:cy+2, cx-1:cx+2].mean(dim=(-2, -1))     # 3×3   win 180 m, RF 270 m
        t2 = x[:, :, cy-3:cy+4, cx-3:cx+4].mean(dim=(-2, -1))     # 7×7   win 420 m, RF 510 m
        t3 = x.mean(dim=(-2, -1))                                   # 37×37 win 2.22 km = full patch
        return torch.stack(
            [self.proj[i](t) for i, t in enumerate([t0, t1, t2, t3])], dim=1
        )                                                            # (B, 4, 768)


# ── Full model ───────────────────────────────────────────────────────────────

N_ERA5 = 18                  # ERA5-Land daily variables per day


class SoilMoistureModel(nn.Module):
    """
    Args:
        n_depths        : SM depth bins (3), SM_DEPTHS order
        d_model         : token dimension (768)
        n_heads         : attention heads (12)
        n_layers        : trunk transformer layers (6)
        head_bias_init  : per-depth initial SM head bias in m3/m3 (train-set label mean)
        fine_skips      : "cnn" (default) or "pool" (ablation)
        modality_dropout: per-sample probability of zeroing S2 or S1 in the fine path (train)

    forward(batch) -> dict
        sm   (B, 3, 112, 112)  soil moisture map @ 20 m, station pixel (56, 56)
        lst  (B, 1, 22, 22)    LST map @ 100 m, in units of sigma_ST (K when
                               lst_units='K'). In the default pattern mode only the
                               within-tile pattern is trained, the tile level has no meaning.
        z    (B, 64, 112, 112) shared feature map read by both heads
    """

    STATION_ROW = 56
    STATION_COL = 56

    def __init__(
        self,
        n_depths:         int   = 3,
        d_model:          int   = 768,
        n_heads:          int   = 12,
        n_layers:         int   = 6,
        drop_path_rate:   float = 0.1,
        head_bias_init:   list[float] | None = None,
        fine_skips:       str   = "cnn",
        modality_dropout: float = 0.2,
        fine_inputs:      str   = "bands",
        skip_zero_init:   bool  = True,
    ):
        super().__init__()
        self.d_model  = d_model
        self.n_depths = n_depths
        # Read by train.py and checkpoints. The per-depth heads always use the CLS rows.
        self.use_cls_depth = True

        # ── Driver encoders ───────────────────────────────────────────
        self.soil_encoder = SoilEncoder(d_model=d_model)
        self.era5_mlp = nn.Sequential(
            nn.Linear(N_ERA5, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, d_model))
        self.sif_mlp  = nn.Sequential(nn.Linear(1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, d_model))
        self.twsa_mlp = nn.Sequential(nn.Linear(1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, d_model))

        # ── Annotations ───────────────────────────────────────────────
        # Driver tokens (small init scale)
        self.soil_modality_emb = nn.Embedding(1, d_model)
        self.era5_modality_emb = nn.Embedding(1, d_model)
        self.sif_modality_emb  = nn.Embedding(1, d_model)
        self.twsa_modality_emb = nn.Embedding(1, d_model)
        self.rel_pos_emb       = nn.Embedding(365, d_model)   # days before D: era5, sif, twsa
        # TerraMind tokens (larger init scale)
        self.static_modality_emb  = nn.Embedding(2, d_model)  # DEM=0, LULC=1
        self.spatial_modality_emb = nn.Embedding(3, d_model)  # anchor: S2=0, S1 asc=1, desc=2
        # Satellite history: 0 = S2, 1 = S1 ascending, 2 = S1 descending. Ascending and
        # descending backscatter differ, so an orbit switch must not look like wetting.
        self.hist_modality_emb = nn.Embedding(3, d_model)
        self.scale_emb         = nn.Embedding(4, d_model)     # pyramid level
        self.rel_pos_emb_hist  = nn.Embedding(365, d_model)   # days before D: history, anchor
        self.spatial_row_emb   = nn.Embedding(14, d_model)
        self.spatial_col_emb   = nn.Embedding(14, d_model)

        for emb in (self.soil_modality_emb, self.era5_modality_emb,
                    self.sif_modality_emb, self.twsa_modality_emb, self.rel_pos_emb):
            nn.init.trunc_normal_(emb.weight, std=EMB_INIT_STD)
        for emb in (self.static_modality_emb, self.spatial_modality_emb, self.hist_modality_emb,
                    self.scale_emb, self.rel_pos_emb_hist,
                    self.spatial_row_emb, self.spatial_col_emb):
            nn.init.trunc_normal_(emb.weight, std=HIST_EMB_INIT_STD)

        # Day-of-year encoding as a fixed 367-row lookup table, not saved in the state_dict.
        self.register_buffer("doy_pe", circular_doy_pe(torch.arange(367), d_model),
                             persistent=False)

        # ── Depth CLS tokens ──────────────────────────────────────────
        # Random init so the three depth tokens start different.
        self.depth_tokens = nn.Parameter(torch.zeros(n_depths, d_model))
        nn.init.trunc_normal_(self.depth_tokens, std=0.02)

        # ── Temporal transformer ──────────────────────────────────────
        dpr = [drop_path_rate * i / max(n_layers - 1, 1) for i in range(n_layers)]
        self.transformer_layers = nn.ModuleList([
            DropPathTransformerLayer(
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                    dropout=0.1, batch_first=True, norm_first=True),
                drop_prob=dpr[i])
            for i in range(n_layers)
        ])
        self.transformer_norm = nn.LayerNorm(d_model)

        # ── Fine path + decoder ───────────────────────────────────────
        self.fine_encoder = FineEncoder(fine_skips=fine_skips,
                                        modality_dropout=modality_dropout,
                                        fine_inputs=fine_inputs)
        self.decoder = UNetDecoder(in_ch=d_model, n_depths=n_depths, d_context=d_model,
                                   head_bias_init=head_bias_init,
                                   skip_zero_init=skip_zero_init)

    # ── Sequence ─────────────────────────────────────────────────────────────

    def _anchor_tokens(self, batch: dict, device) -> torch.Tensor:
        """Anchor tokens (B, 196, 768): TerraMind L12 + 2-D position + sensor + age embeddings.

        The anchor is the latest clear scene on or before day D, else the latest scene.
        """
        tok   = batch["anchor_l12"].to(device).float()                        # (B, 196, 768)
        rows  = torch.arange(14, device=device)
        pe    = (self.spatial_row_emb(rows).unsqueeze(1) +
                 self.spatial_col_emb(rows).unsqueeze(0)).reshape(196, self.d_model)
        orbit = batch["anchor_orbit"].to(device).long().clamp(0, 2)            # (B,)
        age   = batch["anchor_rel_pos"].to(device).long().clamp(0, 364)        # (B,)
        return (tok + pe.unsqueeze(0)
                + self.spatial_modality_emb(orbit).unsqueeze(1)
                + self.rel_pos_emb_hist(age).unsqueeze(1))

    def _build_sequence(self, batch: dict):
        """
        [ CLS x3 | DEM x4 | LULC x4 | soil x4 | anchor x196 | S2 x MAX_S2*4 | S1 x MAX_S1*4 |
          ERA5 x365 | SIF | TWSA ]

        Returns (seq (B, T, d), pad (B, T) True = ignore, spatial_start int).
        """
        device = next(self.parameters()).device
        d      = self.d_model
        era5   = batch["era5"].to(device).float()
        B      = era5.shape[0]
        toks, pads = [], []

        def _nopad(n):
            return torch.zeros(B, n, device=device, dtype=torch.bool)

        # depth CLS prefix
        toks.append(self.depth_tokens.unsqueeze(0).expand(B, -1, -1))
        pads.append(_nopad(self.n_depths))

        scale_e  = self.scale_emb.weight                                       # (4, d)
        static_w = self.static_modality_emb.weight                             # (2, d)

        # Statics: DEM and LULC pyramids (pooled TerraMind L12), then soil. A group with
        # {name}_valid False is key-padded. Batches without the flags pad nothing.
        def _static_pad(name):
            v = batch.get(f"{name}_valid")
            return _nopad(4) if v is None else (~v.to(device).bool()).unsqueeze(1).expand(B, 4)

        for i, (key, name) in enumerate((("dem_pyr", "dem"), ("lulc_pyr", "lulc"))):
            toks.append(batch[key].to(device).float() + scale_e + static_w[i])
            pads.append(_static_pad(name))
        soil = self.soil_encoder(batch["soil_patch"].to(device).float())
        toks.append(soil + self.soil_modality_emb.weight)
        pads.append(_static_pad("soil"))

        # Anchor spatial tokens
        spatial_start = sum(t.shape[1] for t in toks)
        toks.append(self._anchor_tokens(batch, device))
        # With no scene, the anchor is zeros and is key-padded. Its rows still attend to
        # the drivers, so the bottleneck is built from context.
        if "anchor_found" in batch:
            pads.append((~batch["anchor_found"].to(device).bool()).unsqueeze(1).expand(B, 196))
        else:
            pads.append(_nopad(196))

        # Satellite history: pooled pyramids + age + pyramid level + sensor/orbit
        for key in ("s2", "s1"):
            pyr   = batch[f"{key}_pyr"].to(device).float()                    # (B, T, 4, d)
            T     = pyr.shape[1]
            rel   = self.rel_pos_emb_hist(
                batch[f"{key}_rel_pos"].to(device).long().reshape(-1).clamp(0, 364)
            ).reshape(B, T, 1, d)
            if key == "s2":
                mod = self.hist_modality_emb.weight[0].view(1, 1, 1, d)
            else:
                orb = batch["s1_orbit"].to(device).long().clamp(0, 1)          # (B, T)
                mod = self.hist_modality_emb(orb + 1).unsqueeze(2)             # (B, T, 1, d)
            toks.append((pyr + rel + scale_e.view(1, 1, 4, d) + mod).reshape(B, T * 4, d))
            valid = batch[f"{key}_valid"].to(device).bool()                    # (B, T)
            pads.append((~valid).unsqueeze(-1).expand(-1, -1, 4).reshape(B, T * 4))

        # ERA5: age from the actual row dates, not the slot index
        era5_doys = batch["era5_doys"].to(device).long()
        era5_rel  = batch["era5_rel_pos"].to(device).long().reshape(-1).clamp(0, 364)
        toks.append(self.era5_mlp(era5)
                    + self.doy_pe[era5_doys.reshape(-1).clamp(0, 366)].reshape(B, -1, d)
                    + self.rel_pos_emb(era5_rel).reshape(B, -1, d)
                    + self.era5_modality_emb.weight)
        pads.append(era5_doys == 0)

        # SIF and TWSA are sparse. Empty slots are masked, not skipped, so every MLP stays
        # in the graph (DDP runs without find_unused_parameters).
        for key, mlp, mod_emb in (("sif",  self.sif_mlp,  self.sif_modality_emb),
                                  ("twsa", self.twsa_mlp, self.twsa_modality_emb)):
            vals = batch[key].to(device).float()
            doys = batch[f"{key}_doys"].to(device).long()
            rel  = batch[f"{key}_rel_pos"].to(device).long()
            toks.append(mlp(vals)
                        + self.doy_pe[doys.reshape(-1).clamp(0, 366)].reshape(B, -1, d)
                        + self.rel_pos_emb(rel.reshape(-1).clamp(0, 364)).reshape(B, -1, d)
                        + mod_emb.weight)
            pads.append(~batch[f"{key}_valid"].to(device).bool())

        return torch.cat(toks, 1), torch.cat(pads, 1), spatial_start

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, batch: dict) -> dict:
        device = next(self.parameters()).device
        seq, pad, sp = self._build_sequence(batch)
        B = seq.shape[0]

        x = seq
        for layer in self.transformer_layers:
            x = layer(x, src_key_padding_mask=pad)
        ctx = self.transformer_norm(x)                                         # (B, T, d)

        depth_ctx = ctx[:, :self.n_depths, :]                                  # (B, 3, d)
        # Sum and count of the CLS outputs, used by train.py to check the depth rows differ.
        self._last_depth_ctx   = depth_ctx.detach().float().sum(0)            # (3, d)
        self._last_depth_ctx_n = B

        bottleneck = ctx[:, sp:sp + 196, :].reshape(B, 14, 14, self.d_model).permute(0, 3, 1, 2)
        if getattr(self, "flatten_bottleneck", False):
            # Ablation only: keep each tile's mean, remove its 160 m pattern.
            bottleneck = bottleneck.mean((2, 3), keepdim=True).expand_as(bottleneck).contiguous()

        # FiLM context: mean of valid rows, excluding the CLS prefix and the spatial block
        keep = (~pad).clone()
        keep[:, :self.n_depths] = False
        keep[:, sp:sp + 196]    = False
        kf      = keep.unsqueeze(-1).to(ctx.dtype)
        context = (ctx * kf).sum(1) / kf.sum(1).clamp_min(1.0)                # (B, d)

        skips = self.fine_encoder(batch["fine"].to(device), batch["lulc"].to(device))
        sm, lst, z = self.decoder(bottleneck, skips, context, depth_ctx)
        return {"sm": sm, "lst": lst, "z": z}


# ── Losses ───────────────────────────────────────────────────────────────────

def masked_huber_loss(
    sm_map:        torch.Tensor,   # (B, n_depths, 112, 112)
    label:         torch.Tensor,   # (B, n_depths), NaN where depth absent
    station_row:   int   = SoilMoistureModel.STATION_ROW,
    station_col:   int   = SoilMoistureModel.STATION_COL,
    delta:         float = 0.05,
    per_depth:     bool  = False,
    depth_weights: torch.Tensor | None = None,
    return_breakdown: bool = False,
):
    """Huber loss at the station pixel, ignoring depths with no observation.

    return_breakdown=True also returns detached per-depth (sum, count), shape (n_depths,),
    for accumulation across batches and ranks. The loss itself is unchanged.

    per_depth=True weights each valid (sample, depth) pair by a fixed caller-supplied
    depth weight (e.g. inverse depth frequency in the training set). Weights of 1 give the
    pooled loss.
    """
    pred = sm_map[:, :, station_row, station_col]                      # (B, n_depths)

    if return_breakdown:
        valid     = ~torch.isnan(label)
        lab       = torch.nan_to_num(label, nan=0.0)
        elem      = F.huber_loss(pred.detach(), lab, delta=delta, reduction="none")
        # torch.where rather than a product, so NaN at unlabelled depths does not propagate.
        depth_sum = torch.where(valid, elem, elem.new_zeros(())).sum(0).float()
        depth_cnt = valid.sum(0).float()

    mask = ~torch.isnan(label)
    if per_depth:
        w = (torch.ones_like(label) if depth_weights is None else
             depth_weights.to(device=label.device, dtype=label.dtype).expand_as(label))
        wm    = torch.where(mask, w, torch.zeros_like(w))
        # Mask the input as well as the output, so unlabelled depths give zero gradient, not NaN.
        elem  = F.huber_loss(torch.where(mask, pred, torch.zeros_like(pred)),
                             torch.nan_to_num(label, nan=0.0), delta=delta,
                             reduction="none")
        denom = wm.sum()
        # torch.where rather than a product, so NaN cannot reach the loss.
        loss  = (torch.where(mask, elem * wm, elem.new_zeros(())).sum() / denom) if denom > 0 else pred.sum() * 0.0
    else:
        loss = (F.huber_loss(pred[mask], label[mask], delta=delta, reduction="mean")
                if mask.any() else pred.sum() * 0.0)

    if return_breakdown:
        return loss, depth_sum, depth_cnt
    return loss


@torch.no_grad()
def lst_pattern_stats(lst_pred: torch.Tensor, lst_obs: torch.Tensor, sigma_st: float,
                      min_cells: int = 10) -> torch.Tensor:
    """Validation sums for the thermal spatial pattern, per scene.

    Both fields are centred over the scene's valid cells and scored in Kelvin. A scene
    needs at least min_cells valid cells.

    Returns float32 (7,) sums:
      [0] n_scenes  [1] sum r  [2] n scenes with r > 0  [3] sum sq err (K^2)
      [4] n cells   [5] sum obs anomaly^2 (K^2)  [6] n scenes where r is defined
    -> mean pattern r, frac r > 0, pattern RMSE (K), obs pattern sd (K),
       pattern skill = 1 - err^2/obs^2 (0 = no better than a flat map).
    """
    pred  = lst_pred[:, 0].float() * sigma_st                          # (B, 22, 22) K
    valid = torch.isfinite(lst_obs)
    keep  = valid.flatten(1).sum(1) >= min_cells                       # (B,)
    vf    = (valid & keep.view(-1, 1, 1)).float()
    cnt   = vf.flatten(1).sum(1).clamp_min(1.0)
    obs   = torch.nan_to_num(lst_obs.float(), nan=0.0)
    oc    = (obs  - ((obs  * vf).flatten(1).sum(1) / cnt).view(-1, 1, 1)) * vf
    pc    = (pred - ((pred * vf).flatten(1).sum(1) / cnt).view(-1, 1, 1)) * vf
    so, sp = (oc * oc).flatten(1).sum(1), (pc * pc).flatten(1).sum(1)
    ok    = keep & (so > 0) & (sp > 0)                                 # flat pred: r undefined
    r     = torch.where(ok, (oc * pc).flatten(1).sum(1) / (so * sp).sqrt().clamp_min(1e-12),
                        torch.zeros_like(so))
    err   = ((pc - oc) ** 2).flatten(1).sum(1)
    k     = keep.float()
    return torch.stack([k.sum(), r.sum(), (ok & (r > 0)).float().sum(), (err * k).sum(),
                        (cnt * k).sum(), (so * k).sum(), ok.float().sum()])


def lst_pattern_loss(
    lst_pred:  torch.Tensor,   # (B, 1, 22, 22) model output, units of sigma_ST
    lst_obs:   torch.Tensor,   # (B, 22, 22) Kelvin, NaN where no retrieval / no overpass
    sigma_st:  float,
    delta:     float = 1.0,
    min_cells: int   = 2,
    return_count: bool = False,
):
    """Pattern-only thermal loss: Huber on within-tile anomalies.

    Both fields are centred over the same valid cells, so the tile-level mean cancels.
    Anomalies are in units of sigma_ST (from lst_stats.json), so delta=1.0 is 1 sigma_ST.
    Samples with fewer than `min_cells` valid cells contribute nothing.

    Returns the mean over valid cells (0 if none), plus the cell count if return_count.
    """
    pred  = lst_pred[:, 0].float()                                     # (B, 22, 22)
    valid = torch.isfinite(lst_obs)
    n     = valid.flatten(1).sum(1)                                    # (B,)
    valid = valid & (n >= min_cells).view(-1, 1, 1)
    vf    = valid.to(pred.dtype)
    cnt   = vf.flatten(1).sum(1).clamp_min(1.0).view(-1, 1, 1)

    obs   = torch.nan_to_num(lst_obs.float(), nan=0.0) / sigma_st
    obs_c = obs  - (obs  * vf).flatten(1).sum(1).view(-1, 1, 1) / cnt
    prd_c = pred - (pred * vf).flatten(1).sum(1).view(-1, 1, 1) / cnt

    elem  = F.huber_loss(prd_c, obs_c, delta=delta, reduction="none")
    total = vf.sum()
    loss  = (torch.where(valid, elem, elem.new_zeros(())).sum() / total
             if total > 0 else pred.sum() * 0.0)
    if return_count:
        return loss, total.detach()
    return loss


def _lst_level_pred(lst_pred: torch.Tensor, lst_obs: torch.Tensor, sigma_st: float):
    """Predicted tile level in K: mean of pred * sigma_ST over the scene's valid cells."""
    pred = lst_pred[:, 0].float() * sigma_st                           # (B, 22, 22) K
    vf   = torch.isfinite(lst_obs).to(pred.dtype)
    cnt  = vf.flatten(1).sum(1).clamp_min(1.0)
    return (pred * vf).flatten(1).sum(1) / cnt                         # (B,)


def lst_level_loss(
    lst_pred: torch.Tensor,   # (B, 1, 22, 22) model output, units of sigma_ST
    lst_obs:  torch.Tensor,   # (B, 22, 22) Kelvin, NaN where no retrieval / no overpass
    dT_obs:   torch.Tensor,   # (B,) K, tile LST - t2m_mean, NaN where no target
    sigma_st: float,
    dT_sd:    float,
    delta:    float = 1.0,
    return_count: bool = False,
):
    """Thermal level loss: Huber on (pred level - dT_obs) / dT_sd, mean over samples.

    dT_sd (training-set SD of dT) puts the level on a unit scale. Samples without a level
    target contribute nothing.
    """
    ok   = torch.isfinite(dT_obs)
    lvl  = _lst_level_pred(lst_pred, lst_obs, sigma_st)
    res  = (lvl - torch.nan_to_num(dT_obs.float(), nan=0.0)) / dT_sd
    res  = torch.where(ok, res, res.new_zeros(()))                     # mask input: no NaN grad
    elem = F.huber_loss(res, torch.zeros_like(res), delta=delta, reduction="none")
    n    = ok.float().sum()
    loss = (torch.where(ok, elem, elem.new_zeros(())).sum() / n if n > 0
            else lst_pred.sum() * 0.0)
    if return_count:
        return loss, n.detach()
    return loss


def lst_level_stats(lst_pred: torch.Tensor, lst_obs: torch.Tensor, dT_obs: torch.Tensor,
                    sigma_st: float) -> torch.Tensor:
    """Validation sums for the thermal level.

    Returns float32 (6,): [0] n  [1] Σpred  [2] Σobs  [3] Σpred²  [4] Σobs²  [5] Σpred·obs  (K)
    -> pooled r, RMSE (K), bias (K), skill = 1 - MSE / var(obs).
    """
    ok  = torch.isfinite(dT_obs)
    p   = torch.where(ok, _lst_level_pred(lst_pred, lst_obs, sigma_st), 0.0)
    o   = torch.where(ok, dT_obs.float(), 0.0)
    return torch.stack([ok.float().sum(), p.sum(), o.sum(), (p * p).sum(), (o * o).sum(),
                        (p * o).sum()]).float()


def lst_dT_pixel_loss(
    lst_pred: torch.Tensor,   # (B, 1, 22, 22) model output, K: predicted LST - t2m per cell
    lst_obs:  torch.Tensor,   # (B, 22, 22) Kelvin, NaN where no retrieval / no overpass
    t2m:      torch.Tensor,   # (B,) K, raw ERA5-Land t2m_mean on the scene day, else NaN
    delta:    float,          # Huber knee, K
    return_count: bool = False,
):
    """Per-cell thermal loss: Huber in K against (LST_obs - t2m_mean), mean over valid cells."""
    pred  = lst_pred[:, 0].float()                                     # (B, 22, 22) K
    valid = torch.isfinite(lst_obs) & torch.isfinite(t2m).view(-1, 1, 1)
    tgt   = torch.nan_to_num(lst_obs.float(), nan=0.0) - torch.nan_to_num(
        t2m.float(), nan=0.0).view(-1, 1, 1)
    err   = torch.where(valid, pred - tgt, pred.new_zeros(()))         # mask input: no NaN grad
    elem  = F.huber_loss(err, torch.zeros_like(err), delta=delta, reduction="none")
    total = valid.float().sum()
    loss  = (torch.where(valid, elem, elem.new_zeros(())).sum() / total if total > 0
             else lst_pred.sum() * 0.0)
    if return_count:
        return loss, total.detach()
    return loss


def lst_dT_pixel_stats(lst_pred: torch.Tensor, lst_obs: torch.Tensor,
                       t2m: torch.Tensor) -> torch.Tensor:
    """Per-cell (LST - t2m) validation sums, float32 (6,): [0] n cells  [1] Σpred  [2] Σobs
    [3] Σpred²  [4] Σobs²  [5] Σpred·obs  (K) -> lst_level_summary gives r / RMSE / bias / skill."""
    valid = torch.isfinite(lst_obs) & torch.isfinite(t2m).view(-1, 1, 1)
    p = torch.where(valid, lst_pred[:, 0].float(), 0.0)
    o = torch.where(valid, torch.nan_to_num(lst_obs.float(), nan=0.0)
                    - torch.nan_to_num(t2m.float(), nan=0.0).view(-1, 1, 1), 0.0)
    return torch.stack([valid.float().sum(), p.sum(), o.sum(), (p * p).sum(), (o * o).sum(),
                        (p * o).sum()]).float()


def lst_level_summary(s) -> dict:
    """lst_level_stats sums -> {n, r, rmse_K, bias_K, skill}."""
    n, sp, so, spp, soo, spo = [float(v) for v in s]
    if n < 2:
        return {"n": n}
    mp, mo = sp / n, so / n
    vp, vo, cov = spp / n - mp * mp, soo / n - mo * mo, spo / n - mp * mo
    mse = (spp - 2 * spo + soo) / n
    return {"n": n, "r": cov / max(vp * vo, 1e-12) ** 0.5, "rmse_K": max(mse, 0.0) ** 0.5,
            "bias_K": mp - mo, "skill": 1.0 - mse / vo if vo > 0 else float("nan")}
