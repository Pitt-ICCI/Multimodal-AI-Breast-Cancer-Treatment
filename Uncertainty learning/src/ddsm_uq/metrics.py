"""Evaluation metrics, ported from DDSM_uncertainty_sigmoid.ipynb.

ECE is implemented here (equal-width bins on [0, 1]) instead of via netcal:
- `ece_toplabel(prob, label)` = netcal ECE fed with [1-p, p] (as in evaluate_model): confidence = max(p, 1-p).
- `ece_binary(pred, outcome)` = calibration of a predicted event probability against a 0/1 outcome
  (used for "risk" ECE: predicted error probability vs actual error).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.metrics import auc as trapz_auc
from sklearn.metrics import brier_score_loss, roc_auc_score


def _binned_gap(conf, hit, bins):
    conf, hit = np.asarray(conf, float).ravel(), np.asarray(hit, float).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            ece += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(ece)


def ece_toplabel(prob, label, bins=15):
    prob, label = np.asarray(prob, float), np.asarray(label).astype(int)
    pred = (prob >= 0.5).astype(int)
    return _binned_gap(np.maximum(prob, 1 - prob), pred == label, bins)


def ece_binary(pred_prob, outcome, bins=50):
    return _binned_gap(pred_prob, outcome, bins)


def fnr_ece(pred_fnr, is_fn, is_tp, bins=20):
    """ECE of a predicted false-negative rate against the observed FN / (FN + TP) per bin (original definition)."""
    pred_fnr, is_fn, is_tp = (np.asarray(a, float).ravel() for a in (pred_fnr, is_fn, is_tp))
    n = len(pred_fnr)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pred_fnr >= lo) & ((pred_fnr <= hi) if i == bins - 1 else (pred_fnr < hi))
        if not m.any():
            continue
        denom = is_fn[m].sum() + is_tp[m].sum()
        if denom > 0:
            ece += m.sum() / n * abs(is_fn[m].sum() / denom - pred_fnr[m].mean())
    return float(ece)


def classification_metrics(prob, label, ece_bins=15):
    return {"auc": float(roc_auc_score(label, prob)),
            "brier": float(brier_score_loss(label, prob)),
            "ece": ece_toplabel(prob, label, ece_bins)}


# ---------------------------------------------------------------- risk-coverage
COVERAGES = np.linspace(0.01, 1.0, 100)


def _outcomes(prob, label):
    pred = (np.asarray(prob) >= 0.5).astype(int)
    label = np.asarray(label).astype(int)
    return {"pred": pred,
            "correct": (pred == label).astype(float),
            "fn": ((pred == 0) & (label == 1)).astype(float),
            "tp": ((pred == 1) & (label == 1)).astype(float)}


def _curves(correct, fn, tp, coverages=COVERAGES):
    """Error rate and FN rate (FN / positives retained) when keeping the first k samples."""
    n = len(correct)
    risks, fnrs = [], []
    for c in coverages:
        k = max(int(c * n), 1)
        risks.append(1.0 - correct[:k].mean())
        pos = fn[:k].sum() + tp[:k].sum()
        fnrs.append(fn[:k].sum() / pos if pos > 0 else 0.0)
    return np.array(risks), np.array(fnrs)


def _cov_at(curve, thresholds, coverages=COVERAGES):
    out = []
    for t in thresholds:
        idx = np.where(curve <= t)[0]
        out.append(float(coverages[idx[-1]]) if len(idx) else 0.0)
    return out


def risk_coverage(prob, label, uncertainty):
    """Samples are retained in order of increasing uncertainty."""
    o = _outcomes(prob, label)
    order = np.argsort(uncertainty, kind="stable")
    risks, fnrs = _curves(o["correct"][order], o["fn"][order], o["tp"][order])
    ideal_risks, _ = _curves(np.sort(o["correct"])[::-1], np.zeros_like(o["fn"]), np.zeros_like(o["tp"]))
    # ideal FN ordering: TPs first, FNs last (same construction as the original)
    _, ideal_fnrs = _curves(np.ones_like(o["correct"]), np.sort(o["fn"]), np.sort(o["tp"])[::-1])
    aurc, ideal_aurc = trapz_auc(COVERAGES, risks), trapz_auc(COVERAGES, ideal_risks)
    fn_aurc, ideal_fn_aurc = trapz_auc(COVERAGES, fnrs), trapz_auc(COVERAGES, ideal_fnrs)
    er = _cov_at(risks, [0.0, 0.05, 0.10])
    fnc = _cov_at(fnrs, [0.0, 0.05, 0.10])
    summary = {"aurc": aurc, "eaurc": aurc - ideal_aurc, "fn_aurc": fn_aurc, "fn_eaurc": fn_aurc - ideal_fn_aurc,
               "cov@er0": er[0], "cov@er5": er[1], "cov@er10": er[2],
               "cov@fn0": fnc[0], "cov@fn5": fnc[1], "cov@fn10": fnc[2]}
    curves = {"coverage": COVERAGES, "risk": risks, "ideal_risk": ideal_risks, "fnr": fnrs, "ideal_fnr": ideal_fnrs}
    return {k: float(v) for k, v in summary.items()}, curves


# ---------------------------------------------------------------- risk calibration
def fit_temperature(logits, labels):
    """MLE temperature scaling on logits (replaces netcal TemperatureScaling(method='mcmc'))."""
    logits, labels = np.asarray(logits, float), np.asarray(labels, float)

    def nll(log_t):
        z = logits / np.exp(log_t)
        return np.mean(np.logaddexp(0, z) - labels * z)

    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


RISK_COLUMNS = ("sigmoid_risk", "ts_risk", "rcc_risk", "local_risk", "local_fnr")


def sample_risks(ref, ev, window=0.05):
    """Per-sample risk estimates for the evaluation set, calibrated on the reference set.

    ref: predictions on the calibration set (validation patients of this fold) - used to fit the
         temperature and to build the reference risk-coverage curve / local neighbourhoods.
    ev:  predictions on the evaluation set (test patients of this fold).
    Each is a dict with keys prob, mu, label, unc.

    Returns (dict of per-sample arrays for ev, temperature). Risk = estimated probability that the
    thresholded (p >= 0.5) prediction is wrong; local_fnr = estimated FN / (FN + TP) around the sample.
      sigmoid_risk  1 - max(p, 1-p) from the raw sigmoid
      ts_risk       same after temperature scaling fitted on ref
      rcc_risk      ref RCC error rate at the sample's uncertainty percentile within ref
      local_risk    ref error rate among ref samples with percentile within +- window
      local_fnr     ref FN rate among ref samples with percentile within +- window
    """
    r, e = _outcomes(ref["prob"], ref["label"]), _outcomes(ev["prob"], ev["label"])
    order = np.argsort(ref["unc"], kind="stable")
    risks, _ = _curves(r["correct"][order], r["fn"][order], r["tp"][order])

    T = fit_temperature(ref["mu"], ref["label"])
    p_ts = 1 / (1 + np.exp(-np.asarray(ev["mu"]) / T))

    n_ref = len(ref["unc"])
    pct = np.searchsorted(np.sort(ref["unc"]), ev["unc"], side="right") / n_ref
    ref_pct = rankdata(ref["unc"], method="average") / n_ref

    rcc, local, local_fnr = [], [], []
    for p in pct:
        idx = min(np.searchsorted(COVERAGES, p, side="right"), len(risks) - 1)
        rcc.append(risks[idx])
        lo, hi = max(p - window, 0.0), min(p + window, 1.0)
        m = (ref_pct >= lo) & (ref_pct <= hi)
        local.append(1.0 - r["correct"][m].mean() if m.any() else 0.5)
        denom = r["fn"][m].sum() + r["tp"][m].sum()
        local_fnr.append(r["fn"][m].sum() / denom if denom > 0 else 0.5)

    p = np.asarray(ev["prob"])
    out = {"unc_percentile": pct, "pred": e["pred"], "error": 1 - e["correct"], "fn": e["fn"], "tp": e["tp"],
           "sigmoid_risk": np.where(e["pred"] == 1, 1 - p, p),
           "ts_prob": p_ts,
           "ts_risk": np.where(e["pred"] == 1, 1 - p_ts, p_ts),
           "rcc_risk": np.array(rcc),
           "local_risk": np.array(local), "local_fnr": np.array(local_fnr)}
    return out, T


def risk_calibration(ref, ev, window=0.05):
    """ECE of each per-sample risk estimate (see `sample_risks`) on the evaluation set."""
    s, T = sample_risks(ref, ev, window)
    out = {"temperature": T}
    for c in RISK_COLUMNS[:-1]:
        out[f"ece_{c}"] = ece_binary(s[c], s["error"])
    out["ece_local_fnr"] = fnr_ece(s["local_fnr"], s["fn"], s["tp"], bins=20)
    return out, s


def uncertainty_score(pred, kind="auto"):
    """Score used to rank samples (low = keep first). log_var for heteroscedastic models,
    otherwise 1 - max(p, 1 - p)."""
    lv = np.asarray(pred["log_var"], float)
    if kind == "log_var" or (kind == "auto" and not np.isnan(lv).all()):
        return lv
    p = np.asarray(pred["prob"], float)
    return 1 - np.maximum(p, 1 - p)
