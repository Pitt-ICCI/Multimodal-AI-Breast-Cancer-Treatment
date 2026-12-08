"""The two collaboration workflows (paper Sec. 2.2 and 2.3) and evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

WORKFLOWS = ("radiologist_first", "vlm_first")


def radiologist_first(rad_positive, vlm_positive, accepted) -> np.ndarray:
    """Radiologist reads first. Suspicious cases stay positive. Cases read as negative
    are re-evaluated by the VLM, whose prediction is used only when it is accepted
    (low uncertainty); otherwise the radiologist's negative call stands."""
    rad = np.asarray(rad_positive).astype(int)
    vlm = np.asarray(vlm_positive).astype(int)
    acc = np.asarray(accepted).astype(bool)
    return np.where(rad == 1, 1, np.where(acc, vlm, 0))


def vlm_first(rad_positive, vlm_positive, accepted) -> np.ndarray:
    """VLM reads first. Accepted (low-uncertainty) predictions are used directly;
    the remaining cases are referred to the radiologist."""
    rad = np.asarray(rad_positive).astype(int)
    vlm = np.asarray(vlm_positive).astype(int)
    acc = np.asarray(accepted).astype(bool)
    return np.where(acc, vlm, rad)


def apply_workflow(name: str, rad_positive, vlm_positive, accepted) -> np.ndarray:
    if name == "radiologist_first":
        return radiologist_first(rad_positive, vlm_positive, accepted)
    if name == "vlm_first":
        return vlm_first(rad_positive, vlm_positive, accepted)
    raise ValueError(f"workflow must be one of {WORKFLOWS}")


def binary_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())

    def div(a, b):
        return a / b if b > 0 else float("nan")

    sens = div(tp, tp + fn)
    ppv = div(tp, tp + fp)
    return {
        "accuracy": div(tp + tn, len(y)),
        "sensitivity": sens,
        "specificity": div(tn, tn + fp),
        "ppv": ppv,
        "npv": div(tn, tn + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def score_metrics(y_true, y_score) -> dict:
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) < 2:
        return {"auc": float("nan"), "ap": float("nan")}
    return {"auc": float(roc_auc_score(y, y_score)),
            "ap": float(average_precision_score(y, y_score))}
