"""Evaluate a finished run from its saved predictions (no GPU needed).

    PYTHONPATH=src python scripts/evaluate_cv.py experiments/runs/NAME [experiments/runs/NAME2 ...]

Per fold:
  VALIDATION patients (for choosing settings such as k / t - never choose on test):
    val_auc, val_nll, val_brier, val_ece, val_eaurc
  TEST patients:
    - AUC, Brier, top-label ECE (15 bins)
    - risk-coverage: AURC, E-AURC, FN-AURC, FN-E-AURC, coverage at 0/5/10% error and FN rate
    - sample-level risk estimation: the fold's validation patients are the calibration set (temperature
      scaling + reference RCC + local neighbourhoods); every test image gets sigmoid / TS / RCC / RCC+-5% /
      local+-5% risk and local FN rate, saved to fold{k}/risk_estimates_test.csv, and their ECEs.
Writes metrics_per_fold.csv, metrics_summary.csv and rcc_fold{k}.png into each run dir.
"""
import argparse
from pathlib import Path

from ddsm_uq.evaluate import evaluate_run

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--uncertainty", choices=["auto", "log_var", "prob"], default="auto",
                help="ranking score: log_var (heteroscedastic) or 1-max(p,1-p); auto picks log_var if present")
ap.add_argument("--no-plots", action="store_true")
args = ap.parse_args()
for run in map(Path, args.runs):
    summary = evaluate_run(run, args.uncertainty, plots=not args.no_plots)
    if summary is None:
        print(f"{run.name}: no folds with predictions")
        continue
    print(f"{run.name}: {summary.attrs['n_folds']} folds")
    for name, r in summary.iterrows():
        print(f"  {name:18s} {r['mean']:.4f} ± {r['std']:.4f}")
