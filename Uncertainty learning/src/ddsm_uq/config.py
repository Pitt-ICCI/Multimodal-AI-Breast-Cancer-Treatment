"""Paths and defaults. Everything is relative to the project root."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"                    # symlink -> Uncertainty_learning/DDSM_data (read only)
EXP_DIR = PROJECT_ROOT / "experiments"

# Preprocessed CBIS-DDSM masses (224x224 CLAHE crops, labels: MALIGNANT=1, BENIGN*/=0), built at the
# top of Uncertainty_learning/DDSM_uncertainty.ipynb. Same 1696 rows as full_mass_train.pkl + full_mass_test.pkl.
DEFAULT_DATA = [DATA_DIR / "full_mass_sample_cropradiomic.pkl"]
DEFAULT_SPLITS = EXP_DIR / "splits" / "patientwise_seed42.csv"
RUNS_DIR = EXP_DIR / "runs"

SEED = 42
N_FOLDS = 5
VAL_FRAC = 0.15
