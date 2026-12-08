"""Patient-level, label-stratified train / calibration / test split."""

from __future__ import annotations

from typing import Dict

import pandas as pd
from sklearn.model_selection import train_test_split


def patient_split(df: pd.DataFrame, train_frac: float = 0.7, calib_frac_of_heldout: float = 0.5,
                  seed: int = 42, patient_col: str = "patient_id",
                  label_col: str = "label") -> Dict[str, pd.DataFrame]:
    """Assign every patient to exactly one of train / calib / test.

    Patients are stratified by whether they have any positive (cancer) sample, so each
    subset has approximately the same cancer proportion. The held-out part
    (1 - train_frac) is divided between the calibration set (used only to build the
    RCC and pick the uncertainty threshold) and the test set (used only for metrics).
    """
    patient_label = df.groupby(patient_col)[label_col].max()
    patients = patient_label.index.to_numpy()

    train_p, held_p = train_test_split(
        patients, train_size=train_frac, random_state=seed, stratify=patient_label.to_numpy())
    calib_p, test_p = train_test_split(
        held_p, train_size=calib_frac_of_heldout, random_state=seed,
        stratify=patient_label.loc[held_p].to_numpy())

    out = {
        "train": df[df[patient_col].isin(set(train_p))],
        "calib": df[df[patient_col].isin(set(calib_p))],
        "test": df[df[patient_col].isin(set(test_p))],
    }
    sets = {k: set(v[patient_col]) for k, v in out.items()}
    assert not (sets["train"] & sets["calib"]) and not (sets["train"] & sets["test"]) \
        and not (sets["calib"] & sets["test"]), "patient overlap between splits"
    assert sum(len(v) for v in out.values()) == len(df)
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def split_summary(splits: Dict[str, pd.DataFrame], patient_col: str = "patient_id",
                  label_col: str = "label") -> dict:
    return {
        name: {
            "patients": int(d[patient_col].nunique()),
            "samples": int(len(d)),
            "positive_samples": int((d[label_col] == 1).sum()),
            "negative_samples": int((d[label_col] == 0).sum()),
        }
        for name, d in splits.items()
    }
