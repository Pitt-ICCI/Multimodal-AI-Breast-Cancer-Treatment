"""Test AUC per fold and mean (SD) of one or more runs, e.g. after running folds separately.

    PYTHONPATH=src python scripts/summarize.py runs/task1_multimodal [runs/task1_image ...]
"""
import argparse

from mmrec.train import summarize

ap = argparse.ArgumentParser()
ap.add_argument("run_dirs", nargs="+")
args = ap.parse_args()
for d in args.run_dirs:
    table, mean, sd = summarize(d)
    if table is None:
        print(f"{d}: no fold predictions")
        continue
    print(f"{d}\n{table.to_string(index=False)}\ntest AUC over {len(table)} fold(s): {mean:.4f} (SD {sd:.4f})\n")
