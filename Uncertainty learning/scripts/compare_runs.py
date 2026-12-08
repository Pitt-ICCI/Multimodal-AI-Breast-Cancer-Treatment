"""Evaluate several runs and put them in one table (mean ± std over folds).

    PYTHONPATH=src python scripts/compare_runs.py                       # every run under experiments/runs
    PYTHONPATH=src python scripts/compare_runs.py --glob 'uwl_*_val' bce_val hetero_val

Choose settings (k, t, ...) by the VALIDATION columns; the TEST columns are the reported result.
Writes --out (mean and std columns per metric) and <out>_table.csv (formatted).
"""
import argparse
from pathlib import Path

import pandas as pd

from ddsm_uq import config
from ddsm_uq.evaluate import evaluate_run

VAL = ["val_auc", "val_nll", "val_ece", "val_eaurc"]
TEST = ["auc", "brier", "ece", "aurc", "eaurc", "fn_aurc", "fn_eaurc"]
# largest coverage whose test error rate / FN rate (FN / positives retained) stays <= 0, 5, 10 %
COVERAGE = ["cov@er0", "cov@er5", "cov@er10", "cov@fn0", "cov@fn5", "cov@fn10"]
RISK = ["ece_sigmoid_risk", "ece_ts_risk", "ece_rcc_risk", "ece_local_risk", "ece_local_fnr"]

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*", help="run names or paths (default: all, or --glob)")
ap.add_argument("--glob", action="append", default=[], help="glob over experiments/runs (repeatable)")
ap.add_argument("--sort", default="val_nll", help="metric to sort by (lower is better unless it ends with auc/cov)")
ap.add_argument("--out", default=str(config.EXP_DIR / "comparison.csv"))
ap.add_argument("--min-folds", type=int, default=5, help="skip runs with fewer evaluated folds")
args = ap.parse_args()

runs = [Path(r) if Path(r).exists() else config.RUNS_DIR / r for r in args.runs]
for g in args.glob:
    runs += sorted(config.RUNS_DIR.glob(g))
if not runs:
    runs = sorted(p for p in config.RUNS_DIR.iterdir() if p.is_dir())
runs = list(dict.fromkeys(runs))

rows = []
for run in runs:
    s = evaluate_run(run, plots=False)
    if s is None or s.attrs["n_folds"] < args.min_folds:
        print(f"skip {run.name}: {0 if s is None else s.attrs['n_folds']} folds")
        continue
    row = {"run": run.name, "folds": s.attrs["n_folds"]}
    for m in s.index:
        row[m] = s.loc[m, "mean"]
        row[m + "_std"] = s.loc[m, "std"]
    rows.append(row)
if not rows:
    raise SystemExit("no complete runs")

df = pd.DataFrame(rows)
higher_better = args.sort.endswith("auc") or args.sort.startswith("cov")
df = df.sort_values(args.sort, ascending=not higher_better).reset_index(drop=True)
df.to_csv(args.out, index=False)

fmt = pd.DataFrame({"run": df["run"]})
for m in VAL + TEST + COVERAGE + RISK:
    if m in df:
        fmt[m] = [f"{a:.3f}±{b:.3f}" for a, b in zip(df[m], df[m + "_std"])]
fmt.to_csv(Path(args.out).with_name(Path(args.out).stem + "_table.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
for title, cols in (("VALIDATION (use these to choose settings)", VAL), ("TEST", TEST),
                    ("TEST coverage at error rate / FN rate <= 0, 5, 10 %", COVERAGE),
                    ("TEST sample-level risk ECE (calibrated on validation)", RISK)):
    print(f"\n== {title}  [sorted by {args.sort}]")
    print(fmt[["run"] + [c for c in cols if c in fmt]].to_string(index=False))
print(f"\n-> {args.out}")
