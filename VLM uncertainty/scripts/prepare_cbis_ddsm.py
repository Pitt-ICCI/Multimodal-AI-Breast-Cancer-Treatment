"""Build the CBIS-DDSM mass metadata table used by the pipeline.

Expects the JPEG release of CBIS-DDSM (e.g. the Kaggle dataset "CBIS-DDSM: Breast Cancer
Image Dataset"; original DICOM data at The Cancer Imaging Archive), laid out as:

    <cbis_root>/csv/mass_case_description_train_set.csv
    <cbis_root>/csv/mass_case_description_test_set.csv
    <cbis_root>/csv/dicom_info.csv
    <cbis_root>/jpeg/<SeriesInstanceUID>/<file>.jpg

The official train and test lists are pooled; the patient-level split is made
afterwards by make_splits.py. Each row is one annotated mass (an image with two masses
gives two rows that share the same image and descriptor text).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

MASS_CSVS = {
    "train": "mass_case_description_train_set.csv",
    "test": "mass_case_description_test_set.csv",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def full_mammogram_index(csv_dir: Path, jpeg_dir: Path) -> dict:
    """SeriesInstanceUID folder name -> JPEG path of the full mammogram."""
    info = pd.read_csv(csv_dir / "dicom_info.csv")
    info = info[info["SeriesDescription"] == "full mammogram images"]
    index = {}
    for p in info["image_path"].dropna():
        parts = Path(p).parts  # e.g. CBIS-DDSM/jpeg/<UID>/1-249.jpg
        index[parts[-2]] = str(jpeg_dir / parts[-2] / parts[-1])
    return index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cbis-root", required=True, type=Path,
                    help="Folder containing csv/ and jpeg/.")
    ap.add_argument("--out", required=True, type=Path, help="Output metadata CSV.")
    args = ap.parse_args()

    csv_dir, jpeg_dir = args.cbis_root / "csv", args.cbis_root / "jpeg"
    uid_to_jpeg = full_mammogram_index(csv_dir, jpeg_dir)

    frames = []
    for split, fname in MASS_CSVS.items():
        d = normalize_columns(pd.read_csv(csv_dir / fname))
        d["official_split"] = split
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)

    # Rows without shape/margin descriptors cannot be described to the model.
    df = df.dropna(subset=["mass_shape", "mass_margins"]).reset_index(drop=True)
    print(f"Dropped {n0 - len(df)} rows with missing mass shape/margin.")

    # Map the DICOM series of each full mammogram to its JPEG.
    series_uid = df["image_file_path"].astype(str).str.strip().str.split("/").str[2]
    df["image_path"] = series_uid.map(uid_to_jpeg)
    n_unmapped = int(df["image_path"].isna().sum())
    if n_unmapped:
        print(f"Dropped {n_unmapped} rows whose full mammogram was not found in dicom_info.csv.")
        df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    missing_files = [p for p in df["image_path"].unique() if not Path(p).exists()]
    if missing_files:
        print(f"WARNING: {len(missing_files)} image files do not exist, e.g. {missing_files[0]}",
              file=sys.stderr)

    df["label"] = (df["pathology"].str.upper() == "MALIGNANT").astype(int)
    # Radiologist call: BI-RADS 4-5 = suspicious (positive); 0-3 = negative.
    df["rad_positive"] = (df["assessment"].astype(float) >= 4).astype(int)

    # Lesion descriptors of every mass annotated on the same image.
    def lesion_text(group: pd.DataFrame) -> str:
        return ", ".join(
            f"mass {r.abnormality_id} has shape {str(r.mass_shape).lower()} "
            f"and margin {str(r.mass_margins).lower()}"
            for r in group.itertuples()
        )

    texts = df.groupby("image_path", sort=False).apply(lesion_text)
    df["lesion_text"] = df["image_path"].map(texts)
    df["num_masses"] = df.groupby("image_path")["image_path"].transform("size")

    df["sample_id"] = [f"ddsm_{i:05d}" for i in range(len(df))]
    cols = ["sample_id", "patient_id", "image_path", "label", "rad_positive",
            "assessment", "pathology", "breast_density", "left_or_right_breast", "image_view",
            "abnormality_id", "mass_shape", "mass_margins", "subtlety",
            "num_masses", "lesion_text", "official_split"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(args.out, index=False)

    print(f"Wrote {len(df)} rows ({df['image_path'].nunique()} images, "
          f"{df['patient_id'].nunique()} patients; {int(df['label'].sum())} malignant, "
          f"{int((df['label'] == 0).sum())} benign) to {args.out}")


if __name__ == "__main__":
    main()
