#!/usr/bin/env python3
"""Structural validation for v4.6 DCE phase characterization."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, List

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids


def is_true(v: Any) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def split_semicolon(v: Any) -> List[str]:
    if v is None:
        return []
    try:
        if pd.isna(v):
            return []
    except Exception:
        pass
    return [x.strip() for x in str(v).split(";") if x.strip()]


def split_pipe(v: Any) -> List[str]:
    if v is None:
        return []
    try:
        if pd.isna(v):
            return []
    except Exception:
        pass
    return [x.strip() for x in str(v).split("|") if x.strip()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    pred = read_csv_preserve_ids(args.predictions_csv, low_memory=False)
    out_dir = Path(args.out_dir)
    exam = read_csv_preserve_ids(out_dir / "dce_phase_results_v46.csv", low_memory=False)
    prof = read_csv_preserve_ids(out_dir / "selected_dce_series_phase_profiles_v46.csv", low_memory=False)

    errors: List[str] = []
    if len(pred) != len(exam):
        errors.append(f"Exam row count changed: input={len(pred)}, output={len(exam)}")
    if "exam_key" in pred and "exam_key" in exam:
        if pred["exam_key"].astype(str).tolist() != exam["exam_key"].astype(str).tolist():
            errors.append("Exam order/key changed from v4.5")

    # v4.6 must never change selection or orientation fields.
    immutable = [
        "target_type", "manual_review", "selected_series_instance_uids", "selected_series_descriptions",
        "selected_series_numbers", "selected_scan_ids", "selected_dicom_folders", "dce_orientation",
    ]
    for c in immutable:
        if c in pred.columns and c in exam.columns:
            a = pred[c].fillna("").astype(str)
            b = exam[c].fillna("").astype(str)
            n = int((a != b).sum())
            if n:
                errors.append(f"v4.5 field changed unexpectedly: {c} ({n} rows)")

    auto = pred.loc[
        ~pred["manual_review"].apply(is_true)
        & pred["target_type"].astype(str).ne("no_target_found")
    ]
    expected_uids = []
    for v in auto["selected_series_instance_uids"]:
        expected_uids.extend(split_semicolon(v))
    expected_set = set(expected_uids)
    actual_set = set(prof["series_instance_uid"].dropna().astype(str))
    if len(expected_uids) != len(expected_set):
        errors.append("Duplicate selected SeriesInstanceUID detected in automatic v4.5 results")
    missing = expected_set - actual_set
    extra = actual_set - expected_set
    if missing:
        errors.append(f"Missing selected series profiles: {len(missing)}")
    if extra:
        errors.append(f"Unexpected extra series profiles: {len(extra)}")
    if prof["series_instance_uid"].astype(str).duplicated().any():
        errors.append("Duplicate SeriesInstanceUID rows in v4.6 profile output")

    # The phase profiler must use the exact physical copy selected in v4.5.
    # This matters when the same SeriesInstanceUID has duplicate local copies.
    expected_copy = {}
    for _, r in auto.iterrows():
        uids = split_semicolon(r.get("selected_series_instance_uids"))
        scans = split_semicolon(r.get("selected_scan_ids"))
        folders = split_pipe(r.get("selected_dicom_folders"))
        for i, uid in enumerate(uids):
            folder = folders[i] if len(folders) == len(uids) else ""
            scan = scans[i] if len(scans) == len(uids) else ""
            expected_copy[uid] = (folder, scan)

    copy_bad = 0
    for _, r in prof.iterrows():
        uid = str(r.get("series_instance_uid", "")).strip()
        exp_folder, exp_scan = expected_copy.get(uid, ("", ""))
        got_folder = str(r.get("dicom_folder", "")).strip()
        got_scan = str(r.get("scan_id", "")).strip()
        if exp_folder and got_folder != exp_folder:
            copy_bad += 1
            continue
        if exp_scan and got_scan != exp_scan:
            copy_bad += 1
    if copy_bad:
        errors.append(f"Phase profiles used a different physical copy than v4.5 selection: {copy_bad}")

    # Verify the DICOM-count / ImagesInAcquisition ratio where both inputs exist.
    ratio_bad = 0
    for _, r in prof.iterrows():
        try:
            n = float(r.get("total_dicom_count"))
            iia = float(r.get("images_in_acquisition"))
            got = float(r.get("phase_count_from_images_in_acquisition"))
        except Exception:
            continue
        if iia > 0 and math.isfinite(n) and math.isfinite(got):
            exp = n / iia
            if not math.isclose(exp, got, rel_tol=1e-9, abs_tol=1e-9):
                ratio_bad += 1
    if ratio_bad:
        errors.append(f"Incorrect TotalDICOM/ImagesInAcquisition calculations: {ratio_bad}")

    # Every resolved exam phase count must be a positive integer.
    bad_phase = 0
    vals = pd.to_numeric(exam["final_phase_count"], errors="coerce")
    for v in vals.dropna():
        if v < 1 or not math.isclose(v, round(v), abs_tol=1e-9):
            bad_phase += 1
    if bad_phase:
        errors.append(f"Invalid final phase counts: {bad_phase}")

    # Verify series-group aggregation.
    group_bad = 0
    prof_by_exam = {str(k): g for k, g in prof.groupby(prof["exam_key"].astype(str))}
    for _, r in exam.loc[(~exam["manual_review"].apply(is_true)) & exam["target_type"].eq("series_group")].iterrows():
        g = prof_by_exam.get(str(r["exam_key"]))
        if g is None:
            group_bad += 1
            continue
        comp = pd.to_numeric(g["final_series_phase_count"], errors="coerce")
        final = pd.to_numeric(pd.Series([r.get("final_phase_count")]), errors="coerce").iloc[0]
        if comp.notna().all() and pd.notna(final):
            if int(round(comp.sum())) != int(round(final)):
                group_bad += 1
    if group_bad:
        errors.append(f"Series-group phase aggregation mismatches: {group_bad}")

    auto_out = exam.loc[(~exam["manual_review"].apply(is_true)) & exam["target_type"].ne("no_target_found")].copy()
    resolved = pd.to_numeric(auto_out["final_phase_count"], errors="coerce").notna()
    within = pd.to_numeric(auto_out["final_phase_count"], errors="coerce").between(4, 6)

    print("v4.6 phase-characterization validation")
    print(f"Input exams:                              {len(pred):,}")
    print(f"Automatic identified DCE exams:          {len(auto):,}")
    print(f"Expected selected DCE series:             {len(expected_set):,}")
    print(f"Profiled selected DCE series:             {len(actual_set):,}")
    print(f"Resolved phase counts:                    {int(resolved.sum()):,}")
    print(f"Unresolved phase counts:                  {int((~resolved).sum()):,}")
    print(f"Resolved within expected 4-6:             {int((resolved & within).sum()):,}")
    print(f"Resolved outside 4-6:                     {int((resolved & ~within).sum()):,}")
    print(f"ImagesInAcquisition missing series:       {int(prof['images_in_acquisition'].isna().sum()):,}")
    print(f"ImagesInAcquisition inconsistent series:  {int(prof['images_in_acquisition_status'].eq('Inconsistent').sum()):,}")
    print(f"Ratio/spatial disagreements:              {int(prof['phase_qc_flags'].fillna('').str.contains('IMAGES_IN_ACQUISITION_DISAGREES_WITH_SPATIAL').sum()):,}")
    print(f"Structural validation errors:             {len(errors)}")

    if errors:
        print("\nVALIDATION FAILED")
        for e in errors:
            print(f"- {e}")
        raise SystemExit(1)
    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    main()
