#!/usr/bin/env python3
"""Second-pass DICOM header profiling for v4.2 manual-review exams.

No pixel data are read. The profiler examines temporal/spatial DICOM tags only for
series that could plausibly help resolve an uncertain exam. It is designed for a
Slurm CPU/I/O job, not a login node.
"""
from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids
from tqdm import tqdm
import pydicom
from dce_curation.inventory.dicom_utils import inventory_series_paths
from pydicom.datadict import tag_for_keyword

from dce_curation.stage1.temporal_common import clean_value, exam_key_from_meta, norm_text, row_candidate_status, to_float


TAG_KEYWORDS = [
    "SeriesInstanceUID", "ImagePositionPatient", "SliceLocation", "InstanceNumber",
    "TemporalPositionIdentifier", "NumberOfTemporalPositions", "AcquisitionNumber",
    "AcquisitionDate", "AcquisitionTime", "AcquisitionDateTime", "ContentTime",
    "TriggerTime", "ImageType",
]
TAGS = [tag_for_keyword(k) for k in TAG_KEYWORDS if tag_for_keyword(k) is not None]


def _all_files(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file())


def _parse_time_seconds(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    # DICOM TM HHMMSS.frac. Ignore date; within-series scans do not normally cross midnight.
    s = s.split("+")[0].split("-")[0]
    try:
        if "." in s:
            base, frac = s.split(".", 1)
            frac_s = float("0." + re_digits(frac)) if re_digits(frac) else 0.0
        else:
            base, frac_s = s, 0.0
        base = re_digits(base).rjust(6, "0")[-6:]
        h, m, sec = int(base[:2]), int(base[2:4]), int(base[4:6])
        return h * 3600 + m * 60 + sec + frac_s
    except Exception:
        return None


def re_digits(s: str) -> str:
    return "".join(ch for ch in str(s) if ch.isdigit())


def _round_position(v: Any) -> Optional[Tuple[float, float, float]]:
    try:
        vals = [float(x) for x in v]
        if len(vals) >= 3:
            return tuple(round(x, 3) for x in vals[:3])
    except Exception:
        return None
    return None


def _num(v: Any) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def profile_series(row: pd.Series, max_files: Optional[int] = None) -> Dict[str, Any]:
    folder = Path(str(row.get("dicom_folder", "")))
    files = inventory_series_paths(row)
    if files is None:
        files = _all_files(folder)
    n_meta = to_float(row.get("num_dicom_effective")) or to_float(row.get("num_dicom_actual")) or float(len(files))
    images_in_acq = to_float(row.get("images_in_acquisition"))
    metadata_phase_ratio = (n_meta / images_in_acq) if images_in_acq and images_in_acq >= 16 else None

    # Fast, still evidence-based path for very large dynamic series: when the DICOM
    # ImagesInAcquisition tag already implies repeated volumes, sample enough headers
    # across the complete series to confirm repeated spatial positions instead of reading
    # thousands of nearly identical headers. Final classification records that sampling
    # was used. Otherwise read all headers.
    auto_sample_limit = None
    if metadata_phase_ratio is not None and metadata_phase_ratio >= 1.75 and len(files) > 800:
        auto_sample_limit = min(800, max(240, int(images_in_acq * 2.5)))
    effective_limit = max_files if (max_files is not None and max_files > 0) else auto_sample_limit
    if effective_limit is not None and len(files) > effective_limit:
        idx = sorted(set(round(i * (len(files) - 1) / (effective_limit - 1)) for i in range(effective_limit))) if effective_limit > 1 else [0]
        read_files = [files[i] for i in idx]
        sampled = True
    else:
        read_files = files
        sampled = False

    positions: List[Tuple[float, float, float]] = []
    slice_locs: List[float] = []
    tpi: List[float] = []
    ntp: List[float] = []
    acq_nums: List[float] = []
    times: List[float] = []
    instance_nums: List[float] = []
    uid_mismatch = 0
    errors = 0

    expected_uid = str(row.get("series_instance_uid", "") or "")
    for p in read_files:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, specific_tags=TAGS, force=True)
        except Exception:
            errors += 1
            continue
        got_uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        # A physical Duke Series_* directory can occasionally contain files from
        # more than one logical SeriesInstanceUID.  Never let those foreign headers
        # contaminate temporal/spatial evidence for the expected logical series.
        if expected_uid and got_uid != expected_uid:
            uid_mismatch += 1
            continue
        pos = _round_position(getattr(ds, "ImagePositionPatient", None))
        if pos is not None:
            positions.append(pos)
        sl = _num(getattr(ds, "SliceLocation", None))
        if sl is not None:
            slice_locs.append(round(sl, 3))
        for attr, target in [
            ("TemporalPositionIdentifier", tpi),
            ("NumberOfTemporalPositions", ntp),
            ("AcquisitionNumber", acq_nums),
            ("InstanceNumber", instance_nums),
        ]:
            x = _num(getattr(ds, attr, None))
            if x is not None:
                target.append(x)
        tm = getattr(ds, "AcquisitionTime", None) or getattr(ds, "ContentTime", None)
        ts = _parse_time_seconds(tm)
        if ts is not None:
            times.append(ts)

    n_read = len(read_files) - errors - uid_mismatch
    # If a physical folder contains multiple logical UIDs, the folder-level metadata
    # count is not a valid phase numerator for this UID.  Use the matching-header
    # count for temporal evidence instead.
    if uid_mismatch > 0 and images_in_acq and images_in_acq >= 16:
        metadata_phase_ratio = (n_read / images_in_acq) if n_read > 0 else None
    # Prefer 3D positions; fall back to SliceLocation if ImagePositionPatient is unavailable.
    unique_positions = len(set(positions)) if positions else len(set(slice_locs))
    repetition_ratio = (n_read / unique_positions) if unique_positions > 0 else None
    unique_tpi = len(set(tpi))
    max_ntp = int(max(ntp)) if ntp else 0
    unique_acq = len(set(acq_nums))

    phase_evidence: List[float] = []
    evidence_source: List[str] = []
    if metadata_phase_ratio is not None and metadata_phase_ratio >= 1.75:
        phase_evidence.append(float(metadata_phase_ratio)); evidence_source.append("ImagesInAcquisitionRatio")
    if max_ntp >= 2:
        phase_evidence.append(float(max_ntp)); evidence_source.append("NumberOfTemporalPositions")
    if unique_tpi >= 2:
        phase_evidence.append(float(unique_tpi)); evidence_source.append("TemporalPositionIdentifier")
    # Repeated spatial locations are a vendor-neutral way to detect repeated 3D volumes.
    # Require enough slice locations to avoid tiny localizers or unusual single-slice acquisitions.
    if repetition_ratio is not None and unique_positions >= 16 and repetition_ratio >= 1.75:
        phase_evidence.append(float(repetition_ratio)); evidence_source.append("RepeatedSpatialPositions")
    phase_est = max(phase_evidence) if phase_evidence else 1.0

    direct_multiphase = bool(
        max_ntp >= 2
        or unique_tpi >= 2
        or (repetition_ratio is not None and unique_positions >= 16 and repetition_ratio >= 1.75)
    )
    strong_multiphase = bool(
        max_ntp >= 3
        or unique_tpi >= 3
        or (repetition_ratio is not None and unique_positions >= 16 and repetition_ratio >= 2.5)
    )

    time_span = None
    if times:
        lo, hi = min(times), max(times)
        span = hi - lo
        if span < 0:
            span += 24 * 3600
        time_span = span

    status = row_candidate_status(row)
    return {
        "exam_key": row.get("_exam_key_v43"),
        "session": row.get("session"),
        "study_instance_uid": row.get("study_instance_uid"),
        "series_instance_uid": row.get("series_instance_uid"),
        "series_number": row.get("series_number"),
        "scan_id": row.get("scan_id"),
        "dicom_folder": row.get("dicom_folder"),
        "series_description": row.get("series_description"),
        "protocol_name": row.get("protocol_name"),
        "sequence_name": row.get("sequence_name"),
        "manufacturer": row.get("manufacturer"),
        "manufacturer_model_name": row.get("manufacturer_model_name"),
        "mr_acquisition_type": row.get("mr_acquisition_type"),
        "image_type": row.get("image_type"),
        "series_time": row.get("series_time"),
        "acquisition_time_sample": row.get("acquisition_time"),
        "num_dicom_metadata": row.get("num_dicom_effective") if pd.notna(row.get("num_dicom_effective")) else row.get("num_dicom_actual"),
        "images_in_acquisition_metadata": row.get("images_in_acquisition"),
        "metadata_phase_ratio": metadata_phase_ratio,
        "data_quality_status": row.get("data_quality_status"),
        "orientation": status["orientation"],
        "candidate_exclusions": ";".join(status["exclusions"]),
        "non_orientation_exclusions": ";".join(status["non_orientation_exclusions"]),
        "candidate_warnings": ";".join(status["warnings"]),
        "explicit_dynamic_text": status["explicit_dynamic_text"],
        "vendor_dce_hint": status["vendor_dce_hint"],
        "original_primary": status["original_primary"],
        "dixon_water": status["dixon_water"],
        "dixon_fat": status["dixon_fat"],
        "folder_file_count": len(files),
        "profile_sampled": sampled,
        "profile_files_attempted": len(read_files),
        "profile_files_readable": n_read,
        "profile_read_errors": errors,
        "series_uid_mismatch_files": uid_mismatch,
        "unique_spatial_positions": unique_positions,
        "spatial_repetition_ratio": repetition_ratio,
        "unique_temporal_position_ids": unique_tpi,
        "max_number_of_temporal_positions": max_ntp,
        "unique_acquisition_numbers": unique_acq,
        "estimated_phase_count": phase_est,
        "direct_multiphase": direct_multiphase,
        "strong_multiphase": strong_multiphase,
        "multiphase_evidence_source": ";".join(evidence_source),
        "acquisition_time_span_seconds": time_span,
    }


def should_profile(row: pd.Series) -> bool:
    status = row_candidate_status(row)
    # Profile all axial series that survive non-orientation exclusions.
    if not status["non_orientation_exclusions"] and status["orientation"] in {"axial", "unknown"}:
        return True
    # Also profile sagittal source series when their own naming suggests DCE.
    # Sagittal is the only allowed non-axial fallback under the final target definition;
    # coronal acquisitions remain diagnostic/manual and are never auto-promoted.
    if (
        not status["non_orientation_exclusions"]
        and status["orientation"] == "sagittal"
        and (status["explicit_dynamic_text"] or status["vendor_dce_hint"])
    ):
        return True
    return False


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--manual-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-files-per-series", type=int, default=0,
                    help="0 reads all headers. A positive value uses systematic sampling; all headers is recommended for final results.")
    args = ap.parse_args(argv)

    meta = read_csv_preserve_ids(args.metadata_csv, low_memory=False)
    manual = read_csv_preserve_ids(args.manual_csv, low_memory=False)
    manual_keys = set(manual["exam_key"].astype(str))
    meta["_exam_key_v43"] = meta.apply(exam_key_from_meta, axis=1)

    m = meta.loc[meta["_exam_key_v43"].astype(str).isin(manual_keys)].copy()
    if "data_status" in m.columns:
        m = m.loc[m["data_status"].isin(["AVAILABLE", "AVAILABLE_FROM_VERIFY"])]
    if "modality" in m.columns:
        mod = m["modality"].astype("string").str.upper()
        m = m.loc[mod.eq("MR") | mod.isna()]
    if "verify_status" in m.columns:
        m = m.loc[~m["verify_status"].fillna("found").eq("excluded")]

    profile_rows = [r for _, r in m.iterrows() if should_profile(r)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "temporal_profiles_v43.csv"

    completed = set()
    existing_rows: List[Dict[str, Any]] = []
    if checkpoint.exists():
        old = read_csv_preserve_ids(checkpoint, low_memory=False)
        existing_rows = old.to_dict("records")
        completed = set(old["series_instance_uid"].dropna().astype(str))
        print(f"Resume: {len(completed):,} series already profiled")

    results = list(existing_rows)
    pending = [r for r in profile_rows if str(r.get("series_instance_uid", "")) not in completed]
    print(f"Manual exams: {len(manual_keys):,}")
    print(f"Series selected for temporal profiling: {len(profile_rows):,}")
    print(f"Pending series: {len(pending):,}")

    for i, r in enumerate(tqdm(pending, desc="Header-only temporal profiling"), 1):
        results.append(profile_series(r, max_files=(args.max_files_per_series or None)))
        if i % 20 == 0:
            pd.DataFrame(results).to_csv(checkpoint, index=False)
    prof = pd.DataFrame(results) if results else pd.DataFrame(columns=["exam_key", "series_instance_uid"])
    prof.to_csv(checkpoint, index=False)

    summary = [
        "v4.3 temporal-profile summary",
        f"Manual exams requested: {len(manual_keys):,}",
        f"Series profiled: {len(prof):,}",
        f"Exams with profiles: {prof['exam_key'].nunique() if not prof.empty else 0:,}",
        f"Direct multiphase series: {int(prof['direct_multiphase'].fillna(False).sum()) if not prof.empty else 0:,}",
        f"Strong multiphase series: {int(prof['strong_multiphase'].fillna(False).sum()) if not prof.empty else 0:,}",
        f"Read errors: {int(prof['profile_read_errors'].fillna(0).sum()) if not prof.empty else 0:,}",
        f"UID mismatches: {int(prof['series_uid_mismatch_files'].fillna(0).sum()) if not prof.empty else 0:,}",
    ]
    (out_dir / "temporal_profile_summary_v43.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"Output: {checkpoint}")


if __name__ == "__main__":
    main()
