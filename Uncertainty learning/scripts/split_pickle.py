#!/usr/bin/env python
"""Patient-wise train / validation / test splits for a pickled pandas DataFrame.

All images of a patient stay in the same partition (no patient appears in two of
train / val / test), and partitions are stratified by label. This prevents the
leak where another view or another lesion of a test patient is seen in training.

Requirements: python >= 3.9, numpy, pandas, scikit-learn.

Usage
-----
# 5-fold cross-validation: each fold = test fold + (train, val) from the remaining patients
python split_pickle.py data.pkl --mode cv --folds 5 --val-frac 0.15 --out splits_cv.csv

# single split: ~70% train / 15% val / 15% test of patients
python split_pickle.py data.pkl --mode single --test-frac 0.15 --val-frac 0.15 --out splits_single.csv

# also write one pickle per partition (cv: fold{k}_{train,val,test}.pkl) into a directory
python split_pickle.py data.pkl --mode single --out splits_single.csv --write-pickles split_pkls/

Options --patient-col / --label-col set the column names (default: patient_id / labels).
Labels must be integer classes (e.g. 0 = benign, 1 = malignant).

Output CSV (one line per row of the pickle, same order):
    row, patient_id, label, role             (single)
    row, patient_id, label, test_fold, role_0 .. role_{K-1}   (cv)
with role in {train, val, test}. Use it as
    df = pd.read_pickle("data.pkl"); s = pd.read_csv("splits_cv.csv")
    train_df = df[s["role_0"].to_numpy() == "train"]

Reproducibility: the same seed gives the same split only with the same numpy / scikit-learn
versions (StratifiedGroupKFold's shuffling changed across versions). To use exactly our folds,
use the split CSV we send rather than regenerating it.

Note: only unpickle files from sources you trust (pickle can execute code on load).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TRAIN, VAL, TEST = "train", "val", "test"


def _holdout(labels, groups, frac, seed):
    """Indices of a patient-disjoint, label-stratified holdout of ~frac of the rows.

    StratifiedGroupKFold with round(1/frac) folds proposes candidate holdouts; the one whose
    positive rate is closest to the whole pool is taken (uses labels only).
    """
    n_splits = max(2, int(round(1.0 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cands = [ho for _, ho in sgkf.split(np.zeros(len(labels)), labels, groups)]
    return min(cands, key=lambda h: abs(labels[h].mean() - labels.mean()))


def split_cv(patient_ids, labels, n_folds=5, val_frac=0.15, seed=42):
    n = len(patient_ids)
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    test_fold = np.full(n, -1)
    for k, (_, te) in enumerate(outer.split(np.zeros(n), labels, patient_ids)):
        test_fold[te] = k

    out = pd.DataFrame({"row": np.arange(n), "patient_id": patient_ids, "label": labels,
                        "test_fold": test_fold})
    for k in range(n_folds):
        pool = np.where(test_fold != k)[0]
        va = pool[_holdout(labels[pool], patient_ids[pool], val_frac, seed + 1 + k)]
        role = np.full(n, TRAIN, dtype=object)
        role[test_fold == k] = TEST
        role[va] = VAL
        out[f"role_{k}"] = role
    return out


def split_single(patient_ids, labels, test_frac=0.15, val_frac=0.15, seed=42):
    n = len(patient_ids)
    te = _holdout(labels, patient_ids, test_frac, seed)
    pool = np.setdiff1d(np.arange(n), te)
    # val_frac is a fraction of all patients, so rescale it to the remaining pool
    va = pool[_holdout(labels[pool], patient_ids[pool], val_frac / (1.0 - test_frac), seed + 1)]
    role = np.full(n, TRAIN, dtype=object)
    role[te] = TEST
    role[va] = VAL
    return pd.DataFrame({"row": np.arange(n), "patient_id": patient_ids, "label": labels, "role": role})


def role_columns(splits):
    return ["role"] if "role" in splits else sorted(c for c in splits if c.startswith("role_"))


def check(splits):
    """Raise AssertionError on patient overlap between partitions or an empty partition."""
    pid = splits["patient_id"].to_numpy()
    for col in role_columns(splits):
        role = splits[col].to_numpy()
        sets = {r: set(pid[role == r]) for r in (TRAIN, VAL, TEST)}
        assert all(sets.values()), f"{col}: empty partition"
        assert not sets[TRAIN] & sets[VAL], f"{col}: patients shared by train and val"
        assert not sets[TRAIN] & sets[TEST], f"{col}: patients shared by train and test"
        assert not sets[VAL] & sets[TEST], f"{col}: patients shared by val and test"
    if "test_fold" in splits:
        assert (splits["test_fold"] >= 0).all()


def summary(splits):
    rows = []
    pid, y = splits["patient_id"].to_numpy(), splits["label"].to_numpy()
    for col in role_columns(splits):
        role = splits[col].to_numpy()
        for r in (TRAIN, VAL, TEST):
            m = role == r
            rows.append({"split": col, "part": r, "images": int(m.sum()),
                         "patients": len(set(pid[m])), "positive_%": round(100 * y[m].mean(), 1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", help="pickled pandas DataFrame, one row per image")
    ap.add_argument("--mode", choices=["cv", "single"], default="cv")
    ap.add_argument("--folds", type=int, default=5, help="cv: number of outer folds")
    ap.add_argument("--test-frac", type=float, default=0.15, help="single: fraction of patients in test")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="cv: fraction of each fold's training patients; single: fraction of all patients")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patient-col", default="patient_id")
    ap.add_argument("--label-col", default="labels")
    ap.add_argument("--out", required=True, help="output CSV with the partition of every row")
    ap.add_argument("--write-pickles", metavar="DIR", help="also write one pickle per partition into DIR")
    args = ap.parse_args()

    df = pd.read_pickle(args.pickle)
    for c in (args.patient_col, args.label_col):
        if c not in df.columns:
            raise SystemExit(f"column '{c}' not in {args.pickle}; columns: {list(df.columns)}")
    patient_ids = df[args.patient_col].astype(str).to_numpy()
    labels = df[args.label_col].astype(int).to_numpy()

    if args.mode == "cv":
        splits = split_cv(patient_ids, labels, args.folds, args.val_frac, args.seed)
    else:
        splits = split_single(patient_ids, labels, args.test_frac, args.val_frac, args.seed)
    check(splits)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out, index=False)
    print(f"{len(df)} rows, {len(set(patient_ids))} patients -> {out}")
    print(summary(splits).to_string(index=False))

    if args.write_pickles:
        d = Path(args.write_pickles)
        d.mkdir(parents=True, exist_ok=True)
        for col in role_columns(splits):
            prefix = "" if col == "role" else f"fold{col.split('_')[1]}_"
            role = splits[col].to_numpy()
            for r in (TRAIN, VAL, TEST):
                df[role == r].to_pickle(d / f"{prefix}{r}.pkl")
        print(f"partition pickles -> {d}/")


if __name__ == "__main__":
    main()
