# Uncertainty Learning

Uncertainty-weighted learning for benign/malignant classification of CBIS-DDSM mass crops with a
heteroscedastic DenseNet-121, evaluated by 5-fold patient-wise cross-validation.

## Setup

```bash
pip install -r requirements.txt
```

Put the preprocessed data under `data/` (a pickled pandas DataFrame with columns `patient_id`,
`labels`, `processed_images`; default `data/full_mass_sample_cropradiomic.pkl`). Outputs go to
`experiments/`. Paths are set in `src/ddsm_uq/config.py`. Run all commands from this folder.

## Usage

1. Make the cross-validation splits:
   ```bash
   PYTHONPATH=src python scripts/make_splits.py
   ```
2. Train (one run = all 5 folds):
   ```bash
   PYTHONPATH=src python scripts/train_cv.py --name my_run --loss sigmoid --k 0.5 --t 25
   ```
   `--loss` is one of `bce`, `hetero`, `sigmoid`, `ratio`; `--fold 0` runs a single fold.
3. Evaluate:
   ```bash
   PYTHONPATH=src python scripts/evaluate_cv.py experiments/runs/my_run
   PYTHONPATH=src python scripts/compare_runs.py              # compare all runs
   ```

Tests: `PYTHONPATH=src python -m unittest discover tests`
