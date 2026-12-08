#!/usr/bin/env bash
# Radiologist-first workflow on CBIS-DDSM (masses), end to end.
#   CBIS_ROOT=/path/to/cbis-ddsm [EPOCHS=50] bash scripts/run_cbis_ddsm.sh
#
# CBIS_ROOT is the JPEG release of CBIS-DDSM with csv/ and jpeg/ (see scripts/prepare_cbis_ddsm.py).
# The VLM sees the mammogram + radiologist descriptors; the RCC uses the error rate.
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

CBIS_ROOT=${CBIS_ROOT:?Set CBIS_ROOT to the folder containing csv/ and jpeg/}
WORK=${WORK:-work/cbis_ddsm}
EPOCHS=${EPOCHS:-50}

python scripts/prepare_cbis_ddsm.py --cbis-root "$CBIS_ROOT" --out "$WORK/metadata.csv"
python scripts/make_splits.py --metadata "$WORK/metadata.csv" --out-dir "$WORK/splits"

python scripts/train.py --dataset cbis_ddsm \
    --train-csv "$WORK/splits/train.csv" \
    --output-dir "$WORK/checkpoints" --epochs "$EPOCHS"

python scripts/predict.py --dataset cbis_ddsm --checkpoint "$WORK/checkpoints/final" \
    --split calib="$WORK/splits/calib.csv" --split test="$WORK/splits/test.csv" \
    --output-dir "$WORK/predictions"

python scripts/run_workflow.py --dataset cbis_ddsm \
    --calib-predictions "$WORK/predictions/calib_predictions.csv" \
    --test-predictions "$WORK/predictions/test_predictions.csv" \
    --max-risk 0.05 0.10 0.20 \
    --output-dir "$WORK/results"
