"""Build the contrast-enhanced mammography (CEM) metadata table used by the pipeline.

The CEM dataset in the paper is an institutional dataset and is not distributed.
To use your own CEM data, arrange the PNG images as:

    <cem_root>/DES/<view>/<category>/<file>.png

    DES      : dual-energy subtracted images
    view     : CC or MLO
    category : Cancer        biopsy-proven cancer                      (label 1, recalled)
               Noncancer     recalled, biopsy-proven benign            (label 0, recalled)
               False Recall  recalled, benign without biopsy           (label 0, recalled)
               Normal        negative examination                      (label 0, not recalled)

File names must start with the patient ID followed by an underscore and must contain the
laterality as "_L_" or "_R_" (e.g. <patientID>_1_L_CC_DES.png). The patient ID is what
keeps all images of a patient in the same split.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

CATEGORIES = {  # category folder -> (label, radiologist recalled the case)
    "Cancer": (1, 1),
    "Noncancer": (0, 1),
    "False Recall": (0, 1),
    "Normal": (0, 0),
}
VIEWS = ("CC", "MLO")
MODALITY = "DES"                 # dual-energy subtracted images, as in the paper
PATIENT_REGEX = r"^([^_]+)_"     # patient ID = file name up to the first underscore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cem-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="Output metadata CSV.")
    args = ap.parse_args()

    pattern = re.compile(PATIENT_REGEX)
    records, skipped = [], []
    for view in VIEWS:
        for category, (label, recalled) in CATEGORIES.items():
            folder = args.cem_root / MODALITY / view / category
            if not folder.is_dir():
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() != ".png":
                    continue
                m = pattern.search(f.name)
                side = "LEFT" if "_L_" in f.name else "RIGHT" if "_R_" in f.name else None
                if m is None or side is None:
                    skipped.append(f.name)
                    continue
                records.append({
                    "patient_id": m.group(1),
                    "image_path": str(f.resolve()),
                    "label": label,
                    "rad_positive": recalled,
                    "assessment": category,
                    "image_view": view,
                    "left_or_right_breast": side,
                })

    if skipped:
        print(f"Skipped {len(skipped)} files without a parsable patient ID or laterality, "
              f"e.g. {skipped[0]}")
    if not records:
        raise SystemExit(f"No images found under {args.cem_root / MODALITY}.")

    df = pd.DataFrame(records)
    df.insert(0, "sample_id", [f"cem_{i:05d}" for i in range(len(df))])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} images from {df['patient_id'].nunique()} patients to {args.out}")
    print(df["assessment"].value_counts().to_string())


if __name__ == "__main__":
    main()
