"""Run-level evaluation (used by scripts/evaluate_cv.py and scripts/compare_runs.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import classification_metrics, risk_calibration, risk_coverage, uncertainty_score

COLS = ("prob", "mu", "label", "log_var")


def load_pred(path, kind):
    df = pd.read_csv(path)
    d = {c: df[c].to_numpy() for c in COLS}
    d["unc"] = uncertainty_score(d, kind)
    return df, d


def nll(prob, label):
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    return float(-np.mean(label * np.log(p) + (1 - label) * np.log(1 - p)))


def evaluate_run(run, kind="auto", plots=True):
    rows = []
    for fd in sorted(run.glob("fold*"), key=lambda p: int(p.name[4:])):
        if not (fd / "predictions_test.csv").exists():
            print(f"  skip {run.name}/{fd.name}: no predictions")
            continue
        k = int(fd.name[4:])
        val_df, ref = load_pred(fd / "predictions_val.csv", kind)
        test_df, ev = load_pred(fd / "predictions_test.csv", kind)
        assert not set(val_df.patient_id) & set(test_df.patient_id), f"fold {k}: val/test patient overlap"

        m = {"fold": k, "n_val": len(val_df), "n_test": len(test_df)}
        vc = classification_metrics(ref["prob"], ref["label"])
        m.update({"val_auc": vc["auc"], "val_nll": nll(ref["prob"], ref["label"]), "val_brier": vc["brier"],
                  "val_ece": vc["ece"], "val_eaurc": risk_coverage(ref["prob"], ref["label"], ref["unc"])[0]["eaurc"]})
        m.update(classification_metrics(ev["prob"], ev["label"]))
        rc, curves = risk_coverage(ev["prob"], ev["label"], ev["unc"])
        m.update(rc)
        cal, per_sample = risk_calibration(ref, ev)
        m.update(cal)
        rows.append(m)

        out = test_df[["row", "patient_id", "label", "prob", "mu", "log_var"]].copy()
        out["uncertainty"] = ev["unc"]
        for c, v in per_sample.items():
            out[c] = v
        out.to_csv(fd / "risk_estimates_test.csv", index=False)

        if plots:
            fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
            axs[0].plot(curves["coverage"], curves["risk"], label="model")
            axs[0].plot(curves["coverage"], curves["ideal_risk"], label="ideal")
            axs[0].set(xlabel="Coverage", ylabel="Error rate", ylim=(0, 0.4), title=f"Risk-coverage, fold {k}")
            axs[1].plot(curves["coverage"], curves["fnr"], label="model")
            axs[1].plot(curves["coverage"], curves["ideal_fnr"], label="ideal")
            axs[1].set(xlabel="Coverage", ylabel="False negative rate", ylim=(0, 0.5), title=f"FN rate-coverage, fold {k}")
            for a in axs:
                a.grid(True)
                a.legend()
            fig.suptitle(run.name)
            fig.tight_layout()
            fig.savefig(run / f"rcc_fold{k}.png", dpi=120)
            plt.close(fig)

    if not rows:
        return None
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(run / "metrics_per_fold.csv", index=False)
    metrics = per_fold.drop(columns=["fold", "n_val", "n_test"])
    summary = pd.DataFrame({"mean": metrics.mean(), "std": metrics.std(ddof=0)})
    summary.attrs["n_folds"] = len(per_fold)
    summary.to_csv(run / "metrics_summary.csv")
    return summary
