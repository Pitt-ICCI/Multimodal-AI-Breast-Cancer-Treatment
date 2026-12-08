"""Split a metadata CSV at the patient level into train / calib / test CSVs.

As in the paper: 70% of patients for fine-tuning, and the remaining 30% divided equally
into a calibration set (RCC + uncertainty threshold) and a test set. The split is
stratified by whether a patient has cancer, and all images of a patient stay together.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_uq.splits import patient_split, split_summary  # noqa: E402

SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.metadata)
    splits = patient_split(df, train_frac=0.7, calib_frac_of_heldout=0.5, seed=SEED)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(args.out_dir / f"{name}.csv", index=False)
    summary = split_summary(splits)
    summary["seed"] = SEED
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
