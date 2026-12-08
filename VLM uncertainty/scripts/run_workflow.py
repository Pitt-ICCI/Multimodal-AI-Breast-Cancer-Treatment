"""Calibrate the uncertainty threshold and evaluate a collaboration workflow.

1. Build the risk-coverage curve (RCC) on the calibration predictions
   (error rate for cbis_ddsm, false-negative rate for cem).
2. For each predefined maximum acceptable risk, read the corresponding uncertainty
   value off the RCC: this is the uncertainty threshold.
3. On the test predictions, accept VLM predictions whose uncertainty is <= that
   threshold and combine them with the radiologist's reads according to the workflow.

The calibration set is used only for steps 1-2 and the test set only for step 3.
Runs on CPU in seconds.

    python scripts/run_workflow.py --dataset cbis_ddsm \
        --calib-predictions work/cbis_ddsm/predictions/calib_predictions.csv \
        --test-predictions work/cbis_ddsm/predictions/test_predictions.csv \
        --output-dir work/cbis_ddsm/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_uq.rcc import aurc, risk_coverage_curve, select_threshold  # noqa: E402
from vlm_uq.specs import DATASETS, get_spec  # noqa: E402
from vlm_uq.workflows import apply_workflow, binary_metrics, score_metrics  # noqa: E402

RISK_LABEL = {"error": "Error rate", "fnr": "False-negative rate"}
WORKFLOW_LABEL = {"radiologist_first": "Radiologist-first", "vlm_first": "VLM-first"}


def plot_rcc(curve, thresholds: dict, risk: str, path: Path) -> None:
    """Calibration RCC against uncertainty (left) and coverage (right), with each risk
    target and the uncertainty threshold it selects."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, x, xlabel in ((axes[0], curve.uncertainty, "Uncertainty (entropy)"),
                          (axes[1], curve.coverage, "Coverage")):
        ax.plot(x, curve.risk, lw=1.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(RISK_LABEL[risk])
        ax.set_ylim(0, 1.05)
    for target, tau in thresholds.items():
        cov = float(np.mean(curve.uncertainty <= tau)) if np.isfinite(tau) else 0.0
        for ax in axes:
            ax.axhline(target, ls="--", lw=0.8, color="grey")
        if np.isfinite(tau):
            axes[0].axvline(tau, ls=":", lw=0.8, color="grey")
            axes[0].annotate(f"{target:g}: u<={tau:.3f}", (tau, target), fontsize=7,
                             xytext=(3, 3), textcoords="offset points")
        axes[1].axvline(cov, ls=":", lw=0.8, color="grey")
    axes[1].set_xlim(0, 1)
    fig.suptitle(f"Calibration RCC ({RISK_LABEL[risk].lower()})")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS),
                    help="cbis_ddsm: radiologist-first workflow, error-rate RCC; "
                         "cem: VLM-first workflow, FNR-based RCC.")
    ap.add_argument("--calib-predictions", required=True, type=Path)
    ap.add_argument("--test-predictions", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--max-risk", type=float, nargs="+", default=[0.05, 0.10, 0.20],
                    help="Maximum acceptable risk(s); each selects one uncertainty threshold.")
    args = ap.parse_args()

    spec = get_spec(args.dataset)
    workflow, risk = spec.workflow, spec.risk

    calib = pd.read_csv(args.calib_predictions)
    test = pd.read_csv(args.test_predictions)
    overlap = set(calib["patient_id"]) & set(test["patient_id"])
    if overlap:
        raise SystemExit(f"{len(overlap)} patients appear in both calibration and test predictions.")

    # ---- calibration -------------------------------------------------------------
    curve = risk_coverage_curve(calib["uncertainty"], calib["label"], calib["vlm_positive"], risk)
    thresholds = {t: select_threshold(curve, t) for t in args.max_risk}

    # ---- test --------------------------------------------------------------------
    y = test["label"].to_numpy()
    rows = [
        {"method": "Radiologist", **binary_metrics(y, test["rad_positive"])},
        {"method": "VLM alone", **binary_metrics(y, test["vlm_positive"]),
         **score_metrics(y, test["p_pos"])},
    ]
    for target, tau in thresholds.items():
        accepted = test["uncertainty"].to_numpy() <= tau
        final = apply_workflow(workflow, test["rad_positive"], test["vlm_positive"], accepted)
        rows.append({
            "method": f"{WORKFLOW_LABEL[workflow]} (max {risk.upper() if risk == 'fnr' else 'error'} {target:g})",
            **binary_metrics(y, final),
            "max_risk": target,
            "uncertainty_threshold": tau,
            "calib_coverage": float(np.mean(calib["uncertainty"].to_numpy() <= tau)),
            "test_accepted": float(np.mean(accepted)),
        })
    results = pd.DataFrame(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "workflow_metrics.csv", index=False)
    (args.output_dir / "thresholds.json").write_text(json.dumps({
        "dataset": args.dataset, "workflow": workflow, "risk": risk,
        "calibration_samples": int(len(calib)), "test_samples": int(len(test)),
        "calibration_aurc": aurc(curve),
        "uncertainty_thresholds": {str(k): v for k, v in thresholds.items()},
    }, indent=2))
    plot_rcc(curve, thresholds, risk, args.output_dir / "calibration_rcc.png")

    show = ["method", "accuracy", "sensitivity", "specificity", "f1", "ppv", "npv"]
    extra = [c for c in ("uncertainty_threshold", "calib_coverage", "test_accepted") if c in results]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results[show + extra].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
