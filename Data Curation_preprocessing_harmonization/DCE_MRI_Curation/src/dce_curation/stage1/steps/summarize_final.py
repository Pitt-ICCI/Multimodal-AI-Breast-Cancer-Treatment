#!/usr/bin/env python3
"""Create canonical final outputs, a human-readable summary, and a reproduction check."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids


def _bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(True)
    return s.map(lambda x: str(x).strip().lower() in {"true", "1", "yes", "y"} if pd.notna(x) else True)


def _int(v: Any) -> int:
    return int(v) if pd.notna(v) else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--phase-dir", required=True)
    ap.add_argument("--final-dir", required=True)
    ap.add_argument("--expected-json", default="")
    ap.add_argument("--dataset-name", default="dataset")
    ap.add_argument("--dataset-layout", default="")
    args = ap.parse_args(argv)

    metadata_csv = Path(args.metadata_csv)
    predictions_csv = Path(args.predictions_csv)
    phase_dir = Path(args.phase_dir)
    final_dir = Path(args.final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)

    meta = read_csv_preserve_ids(metadata_csv, low_memory=False)
    pred = read_csv_preserve_ids(predictions_csv, low_memory=False)
    phase_results = read_csv_preserve_ids(phase_dir / "dce_phase_results_v46.csv", low_memory=False)
    profiles = read_csv_preserve_ids(phase_dir / "selected_dce_series_phase_profiles_v46.csv", low_memory=False)
    expected = json.loads(Path(args.expected_json).read_text(encoding="utf-8")) if args.expected_json else {}

    manual = _bool_series(pred["manual_review"])
    auto = ~manual

    # Count each logical locally available SeriesInstanceUID once.  num_dicom_effective
    # already contains the current-local duplicate/split handling used by the pipeline.
    m = meta.dropna(subset=["series_instance_uid"]).copy()
    m["num_dicom_effective"] = pd.to_numeric(m["num_dicom_effective"], errors="coerce")
    logical_exam_col = "exam_key" if "exam_key" in m.columns else "session"
    unique_uid = (
        m.groupby([logical_exam_col, "series_instance_uid"], as_index=False)["num_dicom_effective"]
        .max()
    )

    auto_pred = pred.loc[auto].copy()
    phase_auto = phase_results.loc[~_bool_series(phase_results["manual_review"])].copy()
    final_phase = pd.to_numeric(phase_auto["final_phase_count"], errors="coerce")

    metrics: Dict[str, int] = {
        "cohort_exams": len(pred),
        "unique_local_series": len(unique_uid),
        "total_dicom_images": _int(unique_uid["num_dicom_effective"].sum()),
        "automatic_dce_exams": int(auto.sum()),
        "manual_review_exams": int(manual.sum()),
        "axial_dce_exams": int((auto_pred["dce_orientation"] == "Axial").sum()),
        "sagittal_dce_exams": int((auto_pred["dce_orientation"] == "Sagittal").sum()),
        "automatic_single_series_targets": int((auto_pred["target_type"] == "single_series").sum()),
        "automatic_multi_series_targets": int((auto_pred["target_type"] == "series_group").sum()),
        "selected_dce_series_profiled": len(profiles),
        "phase_count_resolved_exams": int(final_phase.notna().sum()),
        "phase_count_4_to_6_exams": int(final_phase.between(4, 6, inclusive="both").sum()),
        "images_in_acquisition_present_series": int(profiles["images_in_acquisition"].notna().sum()),
        "images_in_acquisition_missing_series": int((profiles["images_in_acquisition_status"] == "Missing").sum()),
        "images_in_acquisition_inconsistent_series": int((profiles["images_in_acquisition_status"] == "Inconsistent").sum()),
    }

    checks = []
    for key, exp in expected.items():
        obs = metrics.get(key)
        checks.append({
            "metric": key,
            "observed": obs,
            "expected_validated_run": exp,
            "status": "PASS" if obs == exp else "DIFF",
        })
    if checks:
        checks_df = pd.DataFrame(checks)
    else:
        checks_df = pd.DataFrame([{
            "metric": "validated_reference",
            "observed": "not configured",
            "expected_validated_run": "not configured",
            "status": "NOT_APPLICABLE",
        }])
    checks_df.to_csv(final_dir / "reproduction_check.csv", index=False)

    # Canonical output tables. Keep a concise summary table plus the complete
    # audit tables so no information from the validated pipeline is discarded.
    phase_export = phase_results.copy()
    phase_export["Final status"] = phase_export["manual_review"].map(
        lambda x: "Manual review" if str(x).strip().lower() in {"true", "1", "yes"} else "Automatic"
    )
    clean_map = {
        "session": "Session",
        "Final status": "Final status",
        "target_type": "Target type",
        "confidence": "Confidence",
        "selected_series_descriptions": "Selected series description(s)",
        "selected_series_numbers": "Selected series number(s)",
        "selected_series_instance_uids": "Selected SeriesInstanceUID(s)",
        "selected_scan_ids": "Selected scan ID(s)",
        "selected_dicom_folders": "Selected DICOM folder(s)",
        "v45_resolution_rule": "Resolution rule",
        "review_reasons": "Review reason(s)",
        "rationale": "Rationale",
        "dce_orientation": "DCE Orientation",
        "phase_total_dicom_count": "Total DICOM Count",
        "phase_images_in_acquisition": "ImagesInAcquisition",
        "phase_images_in_acquisition_status": "ImagesInAcquisition Header Status",
        "phase_count_from_images_in_acquisition": "DICOM / ImagesInAcquisition",
        "phase_count_from_spatial_repetition": "Spatial Phase Count",
        "final_phase_count": "Final Phase Count",
        "final_phase_count_source": "Phase Count Source",
        "phase_count_qc": "Phase Count QC",
        "phase_qc_flags": "Phase QC Flags",
    }
    clean_cols = [c for c in clean_map if c in phase_export.columns]
    clean = phase_export[clean_cols].rename(columns=clean_map)
    clean.to_csv(final_dir / "dce_results.csv", index=False)
    clean.loc[clean["Final status"] == "Manual review"].to_csv(final_dir / "manual_review_cases.csv", index=False)
    shutil.copy2(phase_dir / "dce_phase_results_v46.csv", final_dir / "dce_results_full_audit.csv")
    shutil.copy2(predictions_csv, final_dir / "dce_identification_full_audit.csv")
    shutil.copy2(phase_dir / "selected_dce_series_phase_profiles_v46.csv", final_dir / "selected_series_phase_profiles.csv")
    shutil.copy2(phase_dir / "phase_count_distribution_v46.csv", final_dir / "phase_count_distribution.csv")
    shutil.copy2(phase_dir / "phase_qc_cases_v46.csv", final_dir / "phase_qc_cases.csv")

    lines = [
        "Final DCE-MRI pipeline summary",
        "==============================",
        f"Dataset: {args.dataset_name}",
        f"Dataset layout: {args.dataset_layout or 'unspecified'}",
        f"MRI examinations: {metrics['cohort_exams']:,}",
        f"Unique locally available MR series: {metrics['unique_local_series']:,}",
        f"Total DICOM images: {metrics['total_dicom_images']:,}",
        "",
        "DCE identification",
        f"  Automatic: {metrics['automatic_dce_exams']:,}",
        f"  Manual review: {metrics['manual_review_exams']:,}",
        f"  Axial automatic targets: {metrics['axial_dce_exams']:,}",
        f"  Sagittal automatic targets: {metrics['sagittal_dce_exams']:,}",
        f"  Automatic single-series targets: {metrics['automatic_single_series_targets']:,}",
        f"  Automatic multi-series targets: {metrics['automatic_multi_series_targets']:,}",
        "",
        "Temporal phase characterization",
        f"  Selected DCE series profiled: {metrics['selected_dce_series_profiled']:,}",
        f"  Phase counts resolved: {metrics['phase_count_resolved_exams']:,}",
        f"  Exams with 4-6 phases: {metrics['phase_count_4_to_6_exams']:,}",
        f"  ImagesInAcquisition present: {metrics['images_in_acquisition_present_series']:,}",
        f"  ImagesInAcquisition missing: {metrics['images_in_acquisition_missing_series']:,}",
        f"  ImagesInAcquisition inconsistent across headers: {metrics['images_in_acquisition_inconsistent_series']:,}",
        "",
        "Validated-run reproduction check" if expected else "Validated-run reproduction check: not configured for this dataset",
        checks_df.to_string(index=False),
        "",
        "Note: a validated-reference comparison is only meaningful when an expected-results JSON is configured for the same dataset.",
    ]
    summary = "\n".join(lines) + "\n"
    (final_dir / "pipeline_summary.txt").write_text(summary, encoding="utf-8")

    manifest = {
        "pipeline": "Final LLM-assisted DCE-MRI DICOM metadata pipeline",
        "dataset_name": args.dataset_name,
        "dataset_layout": args.dataset_layout,
        "metadata_input": str(metadata_csv),
        "identification_input": str(predictions_csv),
        "phase_output_dir": str(phase_dir),
        "metrics": metrics,
        "all_expected_metrics_match": bool((checks_df["status"] == "PASS").all()) if expected else None,
    }
    (final_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(summary)
    if expected:
        if (checks_df["status"] != "PASS").any():
            print("WARNING: one or more metrics differ from the configured validated reference run.")
        else:
            print("REPRODUCTION CHECK: all configured validated headline metrics match.")
    else:
        print("REPRODUCTION CHECK: not configured for this dataset.")


if __name__ == "__main__":
    main()
