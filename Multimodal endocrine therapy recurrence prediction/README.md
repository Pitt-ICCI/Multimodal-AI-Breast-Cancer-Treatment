# Multimodal Recurrence Prediction under Endocrine Therapy

Cross-attention Transformer that fuses longitudinal mammograms (pre- and post-treatment exams, CC and MLO
views) with 15 clinical variables to predict breast cancer recurrence risk in patients receiving adjuvant
tamoxifen or aromatase inhibitors. Swin-L backbone, focal loss, 5-fold patient-level cross-validation.

L. Long, Z. Zhou, W. A. Berg, D. Arefan, S. Wu, "A Cross-Attention Transformer model for predicting
recurrence risk of breast cancer in patients receiving adjuvant Tamoxifen/Aromatase Inhibitors,"
Proc. SPIE 13411, Medical Imaging 2025: Imaging Informatics, 1341108 (2025). doi:10.1117/12.3049128

## Setup

Install PyTorch with CUDA for your system, then:

```bash
pip install -r requirements.txt
```

The ImageNet-pretrained Swin-L (`swin_large_patch4_window12_384`) is downloaded by `timm` on first use.

## Data

Run all commands from this folder. By default the code reads:

- `data/images/<group folder>/<Study ID>/{baseline,follow_up_1}/{CC,MLO}_<side>.jpg`, with group folders
  `No_Recurrence`, `Primary` (new primary cancer), `Local_Recurrence` and `Dist_Recurrence`;
- `data/clinical.xlsx`, one sheet per outcome group and one row per patient, with a `Study ID` column and the
  15 clinical variables.

Folder, sheet and column names are set in `src/mmrec/config.py`. Patients are matched by Study ID; patients
without a clinical row or without all four images are left out and listed.

## Usage

```bash
# Task 1 (recurrence-free vs new primary), images + clinical variables
PYTHONPATH=src python scripts/train_cv.py --name task1_multimodal --task 1 --inputs multimodal

# other input configurations and Task 2 (recurrence-free vs any recurrence)
PYTHONPATH=src python scripts/train_cv.py --name task1_image --task 1 --inputs image
PYTHONPATH=src python scripts/train_cv.py --name task1_clinical --task 1 --inputs clinical
PYTHONPATH=src python scripts/train_cv.py --name task2_multimodal --task 2 --inputs multimodal
```

Defaults: 10 epochs, AdamW (lr 1e-5, weight decay 1e-4), cosine schedule, batch size 2, focal loss
(alpha 0.25, gamma 2), 384 x 384 inputs with random flips and rotations. `--fold 0` runs one fold (folds can run
in parallel under the same `--name`); `PYTHONPATH=src python scripts/summarize.py runs/task1_multimodal`
then collects them. See `--help` for all options.

Outputs in `runs/<name>/`: `cohort.csv` (patients, labels, folds), `fold<k>/predictions.csv` (test-fold
probabilities from the final model), `fold<k>/history.csv`, and `results.csv` (test AUC per fold).

Tests (synthetic data): `PYTHONPATH=src python -m unittest discover tests`
