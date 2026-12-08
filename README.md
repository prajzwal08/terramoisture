# TerraMoisture

Daily root-zone soil moisture at 300 m from satellite foundation-model embeddings.

TerraMoisture estimates soil moisture at 0-10, 10-30 and 30-100 cm. It combines per-acquisition
TerraMind embeddings of Sentinel-1, Sentinel-2, elevation and land cover with ERA5-Land meteorology,
TROPOMI solar-induced fluorescence, GRACE terrestrial water storage and soil properties. The model was
trained on in-situ observations from the International Soil Moisture Network (ISMN), ICOS and
AmeriFlux for 2016-2022.

This repository contains the code and links to the trained weights and sample data used in:

> Khanal, P., Zeng, Y., Beckers, J., Cai, J., Su, Z. TerraMoisture: satellite foundation-model embeddings reveal
> global root-zone soil moisture dynamics across space and time. Submitted.

## Contents

```
terramoisture/            model, data loader, training and prediction
  model.py                SoilMoistureModel (temporal transformer, 20 m fine encoder, FiLM decoder)
  dataset.py              SoilMoistureDataset (reads the token store and the feature cache)
  train.py                training (single GPU or torchrun)
  eval_predict.py         prediction and evaluation, input-exchange and Shapley passes
  ablation.py             input exchange between stations and times
  shap_groups.py          predictor groups for the Shapley values
  splits_config.py        years and station sets (train, val, oos)
  ckpt_utils.py           checkpoint loading and checks
  csvs/                   normalisation statistics and the station list with splits
prepare/                  scripts used to prepare the training inputs (reference only)
notebooks/                Google Colab notebook
app/                      Streamlit dashboard of the Dutch in-situ comparison
scripts/train.sh          the training command of the released model
environment*.yml          conda environments (model, downloads, cloud masks)
requirements-colab.txt    packages for the Colab notebook
DATA_LICENSE.md           licences of the weights and data
CITATION.cff              citation metadata
```

## Quick start in Google Colab

| Notebook | Content | |
|---|---|---|
| `notebooks/01_sample_data.ipynb` | Run the released model on the sample data (2 Twente sites, 1 Raam site, 2018) and compare with the in-situ observations | [Open in Colab](https://colab.research.google.com/github/prajzwal08/terramoisture/blob/main/notebooks/01_sample_data.ipynb) |

The notebook needs a GPU runtime.

## Installation

```bash
git clone https://github.com/prajzwal08/terramoisture.git
cd terramoisture
conda env create -f environment.yml                # model, tokenisation, prediction
conda env create -f environment-download.yml       # input downloads
conda env create -f environment-cloudmask.yml      # Sentinel-2 cloud masks (SEnSeIv2)
```

Prediction and training need an NVIDIA GPU (`environment.yml` installs torch 2.6 built for CUDA 12.4). They do not run on a CPU.
Run the scripts from the repository root, for example `python terramoisture/eval_predict.py`.
SEnSeIv2 (GPL-3.0) is not part of this repository. `environment-cloudmask.yml` installs it from
its own repository.

## Weights and sample data

The weights and the sample data are archived as one file (`terramoisture_sample_v1.tar`, about
920 MB), attached to the GitHub release
[v1.0](https://github.com/prajzwal08/terramoisture/releases/tag/v1.0) (md5 99b2986ed6a6b3de35fe47faf7ef2f98). The archive contains the weights
(`weights/terramoisture_v1.pt`), the inputs of two Twente sites and one Raam site, and their in-situ
observations. `MANIFEST.csv` lists every file with its md5 checksum. The files unpack read-only.
Run `chmod -R u+w terramoisture_sample` before deleting the folder.

Inference is run on the sample data, either in the Colab notebook or locally:

```bash
export TERRAMOISTURE_DATA=/path/to/terramoisture_sample
python terramoisture/eval_predict.py --ckpt $TERRAMOISTURE_DATA/weights/terramoisture_v1.pt \
    --splits nl_grid --splits-csv $TERRAMOISTURE_DATA/station_splits.csv \
    --predict-all-days --years 2018-2018 --out-dir eval_output/sample --batch-size 32
```

`--ckpt` takes an absolute path, or a file name under `$TERRAMOISTURE_CHECKPOINTS/<--run-name>/`. The released weights load with `torch.load(weights_only=True)`.
A checkpoint from your own training run may need `TERRAMOISTURE_TRUST_CKPT=1`. Set it only for
files you trust.

| Variable | Meaning | Default |
|---|---|---|
| `TERRAMOISTURE_DATA` | base directory of the data stores | `data` |
| `ZARR_ROOT` | token and driver store (set together with `S48_CACHE_ROOT`) | `$TERRAMOISTURE_DATA/zarr` |
| `S48_CACHE_ROOT` | prepared model inputs | `$TERRAMOISTURE_DATA/s48cache` |
| `RAW_ZARR_ROOT` | raw imagery store | `$TERRAMOISTURE_DATA/satellite_zarr` |
| `TERRAMOISTURE_CHECKPOINTS` | checkpoint directory | `checkpoints` |
| `SOIL_STATION_CSV` | station list | `terramoisture/csvs/station_splits.csv` |

## Input preparation

The scripts in `prepare/` are the scripts used to download and preprocess the inputs of the training
stations. They are provided for reference and are not packaged to run end to end at a new location.
The order was:

| Step | Scripts | Source |
|---|---|---|
| Sentinel-2 L2A and Copernicus DEM | `download_s2_mpc.py` | Planetary Computer |
| Sentinel-1 RTC and land cover | `download_s1_lulc_mpc.py` | Planetary Computer |
| ERA5-Land and GRACE | `download_era5land_gee.py`, `download_era5_radiation.py` | Earth Engine |
| SIF | `download_sif_tropomi.py` | S5P-PAL |
| Soil properties | `download_soil_openlandmap.py` | OpenLandMap |
| Cloud masks | `cloud_masking_inference.py`, `filter_cloudy_tiles.py` | |
| Raw imagery store | `convert_satellite_to_zarr.py` | |
| TerraMind embeddings | `retokenize_satellite_zarr.py` (uses `precompute_terramind.py`) | |
| Token masks, ERA5 radiation | `compute_s1_dem_lulc_token_masks.py`, `splice_era5_radiation.py` | |
| Feature caches | `prepare_s48_cache.py`, `prepare_fine_cache.py` | |

## Training

The training data are not distributed. `terramoisture/csvs/station_splits.csv` lists every station
with its network, coordinates, period and set (train, val, oos), so the inputs can be obtained from the
original sources. The released model was trained with

```bash
bash scripts/train.sh            # 4 GPUs (NGPU=2 bash scripts/train.sh for 2)
```

The released weights are epoch 9 of this run. Weights & Biases logging is off unless
`WANDB_MODE=online` is set. The model code also contains a land-surface-temperature head. It is
switched off in the released configuration (`--lambda-lst 0`) and was not used in the paper.

## Not released

The code that produced the figures and tables of the paper (metrics, bootstrap tests, comparison
with ERA5-Land, SMAP, GSSM and SoMo.ml, gradient-boosted trees, Shapley summaries, resolution
analysis) is not part of this repository. Neither are the scripts that built the in-situ label files,
the token store and the normalisation statistics. The files they produced that the model needs
(statistics in `terramoisture/csvs/`, sample inputs in the release archive) are included.

## Dutch in-situ comparison

The model was applied to Dutch in-situ networks that were not used in training. The dashboard at
https://terramoisture.streamlit.app shows the Twente and Raam sites. To run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Citation

If you use this code or the weights, please cite the paper above (see also `CITATION.cff`).

## Acknowledgements

This work is supported by the Dutch Research Council (NWO), WUNDER project
(https://doi.org/10.61686/NFMNQ33870). The computations were carried out on the Dutch national
supercomputer Snellius, supported by SURF (grant EINF-17723).

## Licence

Code: MIT (`LICENSE`). Weights and data: see `DATA_LICENSE.md`.

Questions and problems: please open an issue on GitHub.
