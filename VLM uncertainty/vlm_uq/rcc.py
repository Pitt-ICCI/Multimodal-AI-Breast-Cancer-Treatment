"""Risk-coverage curves and uncertainty-threshold selection on the calibration set.

Calibration cases are ordered by uncertainty. For every candidate uncertainty threshold u,
the risk is computed over the cases with uncertainty <= u (error rate for the
radiologist-first workflow, false-negative rate for the VLM-first workflow). The
threshold used on the test set is the uncertainty value at which this risk meets the
predefined maximum acceptable risk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RISKS = ("error", "fnr")


@dataclass
class RiskCoverageCurve:
    uncertainty: np.ndarray   # candidate uncertainty thresholds (calibration uncertainties, ascending)
    coverage: np.ndarray      # fraction of calibration cases with uncertainty <= that threshold
    risk: np.ndarray          # risk among calibration cases with uncertainty <= that threshold
    valid_cut: np.ndarray     # False where the next case has the same uncertainty (tied cases go together)


def risk_coverage_curve(uncertainty, y_true, y_pred, risk: str = "error") -> RiskCoverageCurve:
    """Risk of the accepted cases as the uncertainty threshold increases.

    risk="error": error rate among accepted samples.
    risk="fnr":   false-negative rate among accepted positives (FN / (TP + FN));
                  0 when no positive has been accepted yet.
    """
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {RISKS}")
    u = np.asarray(uncertainty, dtype=np.float64)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    order = np.argsort(u, kind="stable")
    u, y, p = u[order], y[order], p[order]
    n = len(u)
    k = np.arange(1, n + 1)

    if risk == "error":
        r = np.cumsum(p != y) / k
    else:
        positives = np.cumsum(y == 1)
        fn = np.cumsum((y == 1) & (p == 0))
        r = np.where(positives > 0, fn / np.maximum(positives, 1), 0.0)

    # Samples with equal uncertainty are accepted or rejected together.
    valid = np.ones(n, dtype=bool)
    valid[:-1] = u[:-1] < u[1:]
    return RiskCoverageCurve(uncertainty=u, coverage=k / n, risk=r, valid_cut=valid)


def select_threshold(curve: RiskCoverageCurve, max_risk: float) -> float:
    """Uncertainty threshold corresponding to `max_risk` on the calibration RCC.

    The largest calibration uncertainty u such that the risk among calibration cases with
    uncertainty <= u is <= max_risk. A test prediction is accepted when its uncertainty is
    <= the returned value; -inf means no prediction is accepted.
    """
    candidates = np.flatnonzero((curve.risk <= max_risk) & curve.valid_cut)
    if len(candidates) == 0:
        return float("-inf")
    return float(curve.uncertainty[candidates[-1]])


def aurc(curve: RiskCoverageCurve) -> float:
    """Area under the risk-coverage curve (mean risk over coverage levels)."""
    return float(np.mean(curve.risk))
