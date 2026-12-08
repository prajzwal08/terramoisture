"""Checkpoint compatibility utilities."""
import torch
from pathlib import Path
from model import SoilMoistureModel


def remap_checkpoint_keys(state_dict: dict) -> dict:
    """Rename state_dict keys from older checkpoints to the current module names.

      transformer.layers.X.*      -> transformer_layers.X.layer.*
      {era5,sif,twsa}_mlp.2.*     -> {era5,sif,twsa}_mlp.3.*  (Dropout added at index 2)
    """
    new_sd = {}
    for k, v in state_dict.items():
        # Transformer key rename
        if k.startswith("transformer.layers."):
            rest   = k[len("transformer.layers."):]
            idx, _, field = rest.partition(".")
            k = f"transformer_layers.{idx}.layer.{field}"
        # MLP index shift (Dropout inserted at position 2)
        for prefix in ("era5_mlp", "sif_mlp", "twsa_mlp"):
            old_pfx = f"{prefix}.2."
            if k.startswith(old_pfx):
                k = f"{prefix}.3." + k[len(old_pfx):]
                break
        new_sd[k] = v
    return new_sd


def load_checkpoint(ckpt_path: Path, device, allow_withhold: bool = False):
    """Load a SoilMoistureModel checkpoint strictly. Returns (model, config, epoch).

    Only checkpoints with config arch == "s48" (the tag train.py writes) are accepted.
    """
    print(f"Loading checkpoint: {ckpt_path}")
    # weights_only=True cannot run code hidden in a downloaded file. Checkpoints from your
    # own training runs may hold other objects and then fail to load. Set
    # TERRAMOISTURE_TRUST_CKPT=1 for files you trust.
    import os as _os
    _trust = _os.environ.get("TERRAMOISTURE_TRUST_CKPT") == "1"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=not _trust)
    cfg  = ckpt["config"]

    arch = cfg.get("arch")
    if arch != "s48":
        raise RuntimeError(
            f"{ckpt_path} is arch={arch!r}, not 's48'. "
            f"This module builds only the SoilMoistureModel architecture. "
            f"Load other architectures with their own code.")
    # A model trained with withheld inputs must be evaluated without them too. Pass
    # allow_withhold=True only if you also pass cfg['withhold'] to SoilMoistureDataset.
    if cfg.get("withhold") and not allow_withhold:
        raise RuntimeError(
            f"{ckpt_path} was trained with withhold={cfg['withhold']}; this caller would feed it "
            f"inputs it never saw. Use eval_predict.py, or pass allow_withhold=True AND "
            f"withhold=cfg['withhold'] to SoilMoistureDataset.")

    # Check that the normalisation files on disk match the hashes stored in the checkpoint.
    # Mismatches warn rather than raise.
    import hashlib as _hl
    _root = Path(__file__).resolve().parent / "csvs"
    _files = {
        "era5_stats":   cfg.get("era5_stats"),
        "driver_stats": cfg.get("driver_stats"),
        "fine_stats":   cfg.get("fine_stats"),
        "lst_stats":    cfg.get("lst_stats"),
    }
    for _name, _path in _files.items():
        _want = cfg.get(f"{_name}_sha")
        if not _want or _want == "unknown" or not _path:
            print(f"  [provenance] {ckpt_path.name} records no {_name}_sha/path — which "
                  f"constants it was trained with cannot be verified.")
            continue
        _p = Path(_path)
        if not _p.exists():
            _p = _root / _p.name
        try:
            _have = _hl.sha256(_p.read_bytes()).hexdigest()[:16]
        except Exception as _e:
            print(f"  [provenance] WARNING: cannot hash {_p} ({_e})")
            continue
        if _have != _want:
            print(f"  [provenance] *** MISMATCH *** {_name}: checkpoint trained with "
                  f"{_want}, {_p} on disk is {_have}. The model is being fed DIFFERENT "
                  f"constants than it was trained with; every number from this evaluation "
                  f"is suspect. Restore the matching file first.")

    model = SoilMoistureModel(
        n_depths         = cfg.get("n_depths", 3),
        d_model          = cfg.get("d_model",  768),
        n_heads          = cfg.get("n_heads",  12),
        n_layers         = cfg.get("n_layers", 6),
        drop_path_rate   = cfg.get("drop_path_rate", 0.0),
        fine_skips       = cfg.get("fine_skips", "cnn"),
        modality_dropout = cfg.get("modality_dropout", 0.2),
        fine_inputs      = cfg.get("fine_inputs", "bands"),
    ).to(device)

    # strict=True: a mismatched checkpoint fails rather than leaving weights uninitialised.
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    print(f"  arch={arch}  epoch {ckpt['epoch']}  "
          f"best_val_loss={ckpt.get('best_val_loss','N/A')}  sha={cfg.get('git_sha','?')[:8]}")
    return model, cfg, ckpt["epoch"]
