"""Create the patient-wise train/val/test split file (run once, on the login node).

    PYTHONPATH=src python scripts/make_splits.py
"""
import argparse
from pathlib import Path

from ddsm_uq import config
from ddsm_uq.data import load_dataframe
from ddsm_uq.splits import make_splits, save_splits, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", default=[str(p) for p in config.DEFAULT_DATA])
ap.add_argument("--out", default=str(config.DEFAULT_SPLITS))
ap.add_argument("--folds", type=int, default=config.N_FOLDS)
ap.add_argument("--val-frac", type=float, default=config.VAL_FRAC)
ap.add_argument("--seed", type=int, default=config.SEED)
ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
args = ap.parse_args()

out = Path(args.out)
if out.exists() and not args.force:
    raise SystemExit(f"{out} exists; pass --force to overwrite (this changes every fold)")
df = load_dataframe(args.data)
splits = make_splits(df["patient_id"].astype(str).values, df["labels"].values,
                     n_folds=args.folds, val_frac=args.val_frac, seed=args.seed)
out.parent.mkdir(parents=True, exist_ok=True)
save_splits(splits, out)
print(f"{len(df)} images, {df['patient_id'].nunique()} patients -> {out}")
print(summarize(splits).to_string(index=False))
