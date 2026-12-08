#!/bin/bash
# Train the released TerraMoisture configuration (4 GPUs, batch 128 per GPU = 512).
# Other GPU counts: NGPU=2 bash scripts/train.sh. --batch-size is per GPU (128), so the global
# batch is 128 x NGPU. To keep 512 with fewer GPUs, raise --batch-size if GPU memory allows.
# Data stores are found through TERRAMOISTURE_DATA (or ZARR_ROOT + S48_CACHE_ROOT).
# Every epoch is saved under checkpoints/terramoisture/epochs/; the released weights are epoch 9.
set -euo pipefail
cd "$(dirname "$0")/.."

torchrun --nproc_per_node="${NGPU:-4}" terramoisture/train.py --run-name terramoisture \
    --lst-target dT_pixel --lambda-lst 0 \
    --era5-dropout 0.5 --coarse-dropout 0.3 --sif-twsa-dropout 0 \
    --n-layers 3 --fine-inputs bands --warmup-steps 200 --save-every-epoch \
    --static-dropout 0.3 --weight-decay 0.05 --max-epochs 10 --early-stop-patience 4 --lr-patience 2 \
    --lambda-range 2 --sm-range-lo 0.0 --sm-range-hi 0.9 "$@"
