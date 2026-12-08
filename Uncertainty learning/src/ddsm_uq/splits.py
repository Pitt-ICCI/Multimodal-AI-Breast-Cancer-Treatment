"""Patient-wise train / validation / test splits.

Outer loop: StratifiedGroupKFold over patients -> each image is in the test fold exactly once.
Inner split: inside the training patients of each outer fold, a further StratifiedGroupKFold
holds out ~val_frac of the patients as a validation set. The validation set is used for
checkpoint selection and as the reference set for post-hoc risk calibration; the test fold is
only touched once, for the final evaluation.

A patient never appears in more than one of {train, val, test} within a fold.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TRAIN, VAL, TEST = "train", "val", "test"


def make_splits(patient_ids, labels, n_folds=5, val_frac=0.15, seed=42):
    patient_ids = np.asarray(patient_ids)
    labels = np.asarray(labels).astype(int)
    n = len(patient_ids)

    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    test_fold = np.full(n, -1)
    for k, (_, te) in enumerate(outer.split(np.zeros(n), labels, patient_ids)):
        test_fold[te] = k

    out = pd.DataFrame({"row": np.arange(n), "patient_id": patient_ids, "label": labels, "test_fold": test_fold})
    n_inner = max(2, int(round(1.0 / val_frac)))
    for k in range(n_folds):
        tr = np.where(test_fold != k)[0]
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 1 + k)
        # of the n_inner candidate validation folds, take the one whose malignant rate is closest to
        # the training pool (labels only - no model or test information involved)
        cands = [va for _, va in inner.split(np.zeros(len(tr)), labels[tr], patient_ids[tr])]
        va = min(cands, key=lambda v: abs(labels[tr][v].mean() - labels[tr].mean()))
        role = np.full(n, TRAIN, dtype=object)
        role[test_fold == k] = TEST
        role[tr[va]] = VAL
        out[f"role_{k}"] = role

    check_splits(out)
    return out


def n_folds_of(splits):
    return sum(c.startswith("role_") for c in splits.columns)


def fold_indices(splits, k):
    role = splits[f"role_{k}"].to_numpy()
    return tuple(np.where(role == r)[0] for r in (TRAIN, VAL, TEST))


def check_splits(splits):
    """Raise AssertionError on any patient overlap or incomplete test coverage."""
    pid = splits["patient_id"].to_numpy()
    K = n_folds_of(splits)
    assert (splits["test_fold"] >= 0).all(), "some rows were never assigned to a test fold"
    for k in range(K):
        tr, va, te = fold_indices(splits, k)
        assert len(tr) and len(va) and len(te), f"fold {k}: empty partition"
        assert len(tr) + len(va) + len(te) == len(splits)
        s_tr, s_va, s_te = set(pid[tr]), set(pid[va]), set(pid[te])
        assert not s_tr & s_va, f"fold {k}: patients shared between train and val"
        assert not s_tr & s_te, f"fold {k}: patients shared between train and test"
        assert not s_va & s_te, f"fold {k}: patients shared between val and test"
        assert (splits["test_fold"].to_numpy()[te] == k).all()


def summarize(splits):
    rows = []
    y = splits["label"].to_numpy()
    pid = splits["patient_id"].to_numpy()
    for k in range(n_folds_of(splits)):
        for name, idx in zip((TRAIN, VAL, TEST), fold_indices(splits, k)):
            rows.append({"fold": k, "part": name, "images": len(idx), "patients": len(set(pid[idx])),
                         "malignant_%": round(100 * y[idx].mean(), 1)})
    return pd.DataFrame(rows)


def save_splits(splits, path):
    splits.to_csv(path, index=False)


def load_splits(path, df=None):
    """Load a split file; if the data frame is given, verify that it is row-aligned with it."""
    splits = pd.read_csv(path)
    check_splits(splits)
    if df is not None:
        if len(df) != len(splits):
            raise ValueError(f"split file has {len(splits)} rows but data has {len(df)}")
        if not (df["patient_id"].astype(str).to_numpy() == splits["patient_id"].astype(str).to_numpy()).all():
            raise ValueError("patient_id order in data does not match the split file "
                             "(load the pickles in the same order used for make_splits)")
        if not (df["labels"].astype(int).to_numpy() == splits["label"].to_numpy()).all():
            raise ValueError("labels in data do not match the split file")
    return splits
