#!/usr/bin/env bash
# VLM-first workflow on a contrast-enhanced mammography (CEM) dataset, end to end.
#   CEM_ROOT=/path/to/cem [EPOCHS=50] bash scripts/run_cem.sh
#
# The CEM dataset of the paper is not distributed; see scripts/prepare_cem.py for the folder
# layout your own data needs. The VLM sees the image only; the RCC uses the false-negative rate.
#
# Setup (once): install PyTorch with CUDA, then
#   pip install --no-deps "git+https://github.com/microsoft/LLaVA-Med.git@30697ca50b5c29a8e955c99330b259776aef27b9"
#   pip install -r requirements.txt
# Run from the repository root. All outputs go under $WORK; no data is stored in the repository.
#
# Steps: build metadata -> patient-level split (70% train / 15% calibration / 15% test)
#   -> LoRA fine-tuning of LLaVA-Med (last epoch is used) -> score calibration and test sets
#   -> build the calibration RCC, read the uncertainty threshold for each maximum acceptable
#      risk, and apply the workflow to the test set (results in $WORK/results).
set -euo pipefail

CEM_ROOT=${CEM_ROOT:?Set CEM_ROOT to the CEM image folder}
WORK=${WORK:-work/cem}
EPOCHS=${EPOCHS:-50}

python scripts/prepare_cem.py --cem-root "$CEM_ROOT" --out "$WORK/metadata.csv"
python scripts/make_splits.py --metadata "$WORK/metadata.csv" --out-dir "$WORK/splits"

python scripts/train.py --dataset cem \
    --train-csv "$WORK/splits/train.csv" \
    --output-dir "$WORK/checkpoints" --epochs "$EPOCHS"

python scripts/predict.py --dataset cem --checkpoint "$WORK/checkpoints/final" \
    --split calib="$WORK/splits/calib.csv" --split test="$WORK/splits/test.csv" \
    --output-dir "$WORK/predictions"

python scripts/run_workflow.py --dataset cem \
    --calib-predictions "$WORK/predictions/calib_predictions.csv" \
    --test-predictions "$WORK/predictions/test_predictions.csv" \
    --max-risk 0.05 0.10 0.20 \
    --output-dir "$WORK/results"
