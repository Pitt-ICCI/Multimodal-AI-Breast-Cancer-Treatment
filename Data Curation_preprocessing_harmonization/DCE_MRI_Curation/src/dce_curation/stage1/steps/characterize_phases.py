#!/usr/bin/env python3
"""v4.6 DCE phase characterization for the final v4.5 selections.

Purpose
-------
For every automatically selected DCE acquisition in v4.5, quantify the number of
DICOM images, inspect DICOM ImagesInAcquisition across the selected series, and
estimate the total number of temporal phases using repeated spatial positions as
an independent cross-check.

This is header-only. Pixel data are never decoded.

The script DOES NOT change any v4.5 DCE selection. It only appends phase/QC
information and writes a detailed one-row-per-selected-series profile table.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids
import pydicom
from dce_curation.inventory.dicom_utils import inventory_series_paths
from pydicom.datadict import tag_for_keyword
from tqdm import tqdm

PROFILE_VERSION = "dce_phase_v46_full_headers_copyaware_2026-09-04"

TAG_KEYWORDS = [
    "SeriesInstanceUID",
    "InstanceNumber",
    "ImagePositionPatient",
    "SliceLocation",
    "ImagesInAcquisition",
    "TemporalPositionIdentifier",
    "NumberOfTemporalPositions",
    "AcquisitionNumber",
    "AcquisitionTime",
    "ContentTime",
    "ImageType",
    "NumberOfFrames",
]
TAGS = [tag_for_keyword(k) for k in TAG_KEYWORDS if tag_for_keyword(k) is not None]


def is_true(v: Any) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def clean_str(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none"} else s


def to_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    try:
        return float(v)
    except Exception:
        return None


def split_semicolon(v: Any) -> List[str]:
    s = clean_str(v)
    return [x.strip() for x in s.split(";") if x.strip()] if s else []


def split_pipe(v: Any) -> List[str]:
    """Split fields serialized as ``a | b | c`` while preserving filesystem paths."""
    s = clean_str(v)
    return [x.strip() for x in s.split("|") if x.strip()] if s else []


def _norm_path(v: Any) -> str:
    s = clean_str(v)
    return os.path.normpath(s) if s else ""


def _aligned_value(values: Sequence[str], index: int, expected_len: int) -> str:
    """Return the value aligned with selected-series position ``index`` (0-based)."""
    if len(values) == expected_len and 0 <= index < len(values):
        return clean_str(values[index])
    if expected_len == 1 and len(values) == 1:
        return clean_str(values[0])
    return ""


def _all_files(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file())


def _num(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _positive_int(v: Any) -> Optional[int]:
    x = _num(v)
    if x is None or not math.isfinite(x) or x <= 0:
        return None
    return int(round(x))


def _round_position(v: Any) -> Optional[Tuple[float, float, float]]:
    try:
        vals = [float(x) for x in v]
        if len(vals) >= 3:
            return tuple(round(x, 3) for x in vals[:3])
    except Exception:
        return None
    return None


def _integer_if_close(v: Any, abs_tol: float = 0.15, rel_tol: float = 0.025) -> Optional[int]:
    x = _num(v)
    if x is None or not math.isfinite(x) or x < 0.5:
        return None
    r = int(round(x))
    tol = max(abs_tol, rel_tol * max(1, r))
    return r if abs(x - r) <= tol else None


def _mode_positive_int(values: Sequence[int]) -> Optional[int]:
    vals = [int(v) for v in values if v is not None and int(v) > 0]
    if not vals:
        return None
    counts = Counter(vals)
    # deterministic tie-break: most common, then smaller positive value
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _join_values(values: Iterable[Any], sep: str = " | ") -> str:
    out = []
    for v in values:
        if v is None:
            out.append("Missing")
        elif isinstance(v, float) and math.isnan(v):
            out.append("Missing")
        elif isinstance(v, float):
            out.append(f"{v:.3f}".rstrip("0").rstrip("."))
        else:
            out.append(str(v))
    return sep.join(out)


def _profile_one(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read all headers for one selected SeriesInstanceUID."""
    folder = Path(clean_str(payload.get("dicom_folder")))
    files = inventory_series_paths(payload)
    if files is None:
        files = _all_files(folder)
    expected_uid = clean_str(payload.get("series_instance_uid"))

    positions: List[Tuple[float, float, float]] = []
    slice_locs: List[float] = []
    iia_values: List[int] = []
    tpi_values: List[int] = []
    ntp_values: List[int] = []
    acq_values: List[int] = []
    frame_values: List[int] = []

    readable = 0
    matching_uid = 0
    read_errors = 0
    uid_mismatches = 0
    missing_uid = 0
    position_headers = 0

    for p in files:
        try:
            ds = pydicom.dcmread(
                str(p), stop_before_pixels=True, specific_tags=TAGS, force=True
            )
        except Exception:
            read_errors += 1
            continue

        got_uid = clean_str(getattr(ds, "SeriesInstanceUID", ""))
        if expected_uid:
            if not got_uid:
                missing_uid += 1
                continue
            if got_uid != expected_uid:
                uid_mismatches += 1
                continue

        readable += 1
        matching_uid += 1

        pos = _round_position(getattr(ds, "ImagePositionPatient", None))
        if pos is not None:
            positions.append(pos)
            position_headers += 1
        else:
            sl = _num(getattr(ds, "SliceLocation", None))
            if sl is not None:
                slice_locs.append(round(sl, 3))
                position_headers += 1

        iia = _positive_int(getattr(ds, "ImagesInAcquisition", None))
        if iia is not None:
            iia_values.append(iia)
        tpi = _positive_int(getattr(ds, "TemporalPositionIdentifier", None))
        if tpi is not None:
            tpi_values.append(tpi)
        ntp = _positive_int(getattr(ds, "NumberOfTemporalPositions", None))
        if ntp is not None:
            ntp_values.append(ntp)
        acq = _positive_int(getattr(ds, "AcquisitionNumber", None))
        if acq is not None:
            acq_values.append(acq)
        nf = _positive_int(getattr(ds, "NumberOfFrames", None))
        if nf is not None:
            frame_values.append(nf)

    # Current v4.1 local counts are authoritative for completeness. For the phase
    # formula, prefer the verified local DICOM count when present; retain the
    # independently read header count as a QC field.
    n_meta = to_float(payload.get("num_dicom_effective"))
    if n_meta is None:
        n_meta = to_float(payload.get("num_dicom_actual"))
    # For a mixed physical folder, folder-level metadata may count files belonging
    # to another SeriesInstanceUID.  Use the matching UID count as the logical-series
    # DICOM count in that case.
    if (uid_mismatches or missing_uid) and matching_uid > 0:
        total_dicom = matching_uid
    else:
        total_dicom = int(round(n_meta)) if n_meta is not None and n_meta > 0 else matching_uid

    iia_mode = _mode_positive_int(iia_values)
    iia_unique = sorted(set(iia_values))
    iia_coverage = (len(iia_values) / matching_uid) if matching_uid else 0.0
    iia_consistent = bool(iia_unique) and len(iia_unique) == 1
    if not iia_unique:
        iia_status = "Missing"
    elif len(iia_unique) > 1:
        iia_status = "Inconsistent"
    elif iia_coverage < 0.90:
        iia_status = "Sparse"
    else:
        iia_status = "Consistent"

    phase_iia = (total_dicom / iia_mode) if iia_mode and total_dicom > 0 else None
    phase_iia_int = _integer_if_close(phase_iia)

    if positions:
        unique_positions = len(set(positions))
        spatial_header_count = len(positions)
    else:
        unique_positions = len(set(slice_locs))
        spatial_header_count = len(slice_locs)
    phase_spatial = (spatial_header_count / unique_positions) if unique_positions >= 16 else None
    phase_spatial_int = _integer_if_close(phase_spatial)

    unique_tpi = len(set(tpi_values))
    max_ntp = max(ntp_values) if ntp_values else 0
    unique_acq = len(set(acq_values))

    flags: List[str] = []
    if not folder.exists():
        flags.append("MISSING_DICOM_FOLDER")
    if read_errors:
        flags.append("HEADER_READ_ERRORS")
    if uid_mismatches:
        flags.append("UID_MISMATCH_FILES")
    if missing_uid:
        flags.append("MISSING_UID_HEADERS")
    if n_meta is not None and matching_uid and abs(total_dicom - matching_uid) > 1:
        flags.append("DICOM_COUNT_DIFFERS_FROM_METADATA")
    if iia_status == "Missing":
        flags.append("IMAGES_IN_ACQUISITION_MISSING")
    elif iia_status == "Inconsistent":
        flags.append("IMAGES_IN_ACQUISITION_INCONSISTENT")
    elif iia_status == "Sparse":
        flags.append("IMAGES_IN_ACQUISITION_SPARSE")
    if phase_iia is not None and phase_iia_int is None:
        flags.append("IMAGES_IN_ACQUISITION_RATIO_NONINTEGER")
    if unique_positions < 16:
        flags.append("SPATIAL_PHASE_ESTIMATE_UNAVAILABLE")
    elif phase_spatial is not None and phase_spatial_int is None:
        flags.append("SPATIAL_PHASE_RATIO_NONINTEGER")

    # Final series-level phase estimate. Spatial repetition is preferred because it
    # directly counts repeated coverage of the same breast volume and includes the
    # pre-contrast volume. ImagesInAcquisition is retained as an additional
    # metadata-based estimate and is used when spatial information is unavailable.
    final_phase: Optional[int] = None
    source = "Unresolved"
    confidence = "low"

    if phase_spatial_int is not None:
        final_phase = phase_spatial_int
        if phase_iia_int is not None and phase_iia_int == final_phase:
            source = "Spatial repetition + ImagesInAcquisition agree"
        elif phase_iia_int is not None:
            source = "Spatial repetition (ImagesInAcquisition disagrees)"
            flags.append("IMAGES_IN_ACQUISITION_DISAGREES_WITH_SPATIAL")
        else:
            source = "Spatial repetition"
        confidence = "high" if spatial_header_count >= max(16, int(0.90 * matching_uid)) and read_errors == 0 else "medium"
    elif phase_iia_int is not None and iia_status in {"Consistent", "Sparse"}:
        final_phase = phase_iia_int
        source = "ImagesInAcquisition ratio"
        confidence = "medium" if iia_status == "Consistent" else "low"
    else:
        temporal_candidates = [v for v in [unique_tpi, max_ntp] if v and v >= 2]
        if temporal_candidates:
            # These tags may omit a separately stored pre-contrast volume, so use
            # them only when the two temporal fields agree or when only one exists.
            if unique_tpi >= 2 and max_ntp >= 2 and unique_tpi == max_ntp:
                final_phase = unique_tpi
                source = "Temporal position tags"
                confidence = "medium"
            elif len(set(temporal_candidates)) == 1:
                final_phase = temporal_candidates[0]
                source = "Temporal position tag fallback"
                confidence = "low"
            else:
                flags.append("TEMPORAL_TAGS_DISAGREE")

    # Temporal tags are supporting QC, not a hard rule, because in this dataset they
    # sometimes count post-contrast positions while spatial repetition also includes PRE.
    if final_phase is not None:
        for name, val in [("TemporalPositionIdentifier", unique_tpi), ("NumberOfTemporalPositions", max_ntp)]:
            if val >= 2 and val not in {final_phase, final_phase - 1, final_phase + 1}:
                flags.append(f"{name.upper()}_DIFFERS_FROM_FINAL")

    if final_phase is None:
        phase_qc = "Missing/Uncertain"
    elif 4 <= final_phase <= 6:
        phase_qc = "Expected 4–6"
    else:
        phase_qc = "Outside 4–6"

    return {
        "profile_version": PROFILE_VERSION,
        "exam_key": payload.get("exam_key"),
        "session": payload.get("session"),
        "dce_orientation": payload.get("dce_orientation"),
        "target_type": payload.get("target_type"),
        "series_group_index": payload.get("series_group_index"),
        "series_group_size": payload.get("series_group_size"),
        "series_instance_uid": expected_uid,
        "series_number": payload.get("series_number"),
        "scan_id": payload.get("scan_id"),
        "dicom_folder": str(folder),
        "selected_scan_id_v45": payload.get("selected_scan_id_v45"),
        "selected_dicom_folder_v45": payload.get("selected_dicom_folder_v45"),
        "series_description": payload.get("series_description"),
        "manufacturer": payload.get("manufacturer"),
        "manufacturer_model_name": payload.get("manufacturer_model_name"),
        "data_quality_status": payload.get("data_quality_status"),
        "local_expected_count_status": payload.get("local_expected_count_status"),
        "metadata_num_dicom_actual": payload.get("num_dicom_actual"),
        "metadata_num_dicom_effective": payload.get("num_dicom_effective"),
        "folder_file_count": len(files),
        "profile_readable_matching_dicom": matching_uid,
        "profile_read_errors": read_errors,
        "series_uid_mismatch_files": uid_mismatches,
        "missing_uid_headers": missing_uid,
        "total_dicom_count": total_dicom,
        "metadata_images_in_acquisition_sample": payload.get("images_in_acquisition"),
        "images_in_acquisition": iia_mode,
        "images_in_acquisition_unique_values": ";".join(str(v) for v in iia_unique),
        "images_in_acquisition_populated_headers": len(iia_values),
        "images_in_acquisition_coverage": iia_coverage,
        "images_in_acquisition_status": iia_status,
        "phase_count_from_images_in_acquisition": phase_iia,
        "phase_count_from_images_in_acquisition_rounded": phase_iia_int,
        "position_headers": spatial_header_count,
        "unique_spatial_positions": unique_positions,
        "phase_count_from_spatial_repetition": phase_spatial,
        "phase_count_from_spatial_repetition_rounded": phase_spatial_int,
        "unique_temporal_position_ids": unique_tpi,
        "max_number_of_temporal_positions": max_ntp,
        "unique_acquisition_numbers": unique_acq,
        "number_of_frames_values": ";".join(str(v) for v in sorted(set(frame_values))),
        "final_series_phase_count": final_phase,
        "phase_count_source": source,
        "phase_count_confidence": confidence,
        "phase_count_qc": phase_qc,
        "phase_qc_flags": ";".join(sorted(set(flags))),
    }


def build_selected_payloads(pred: pd.DataFrame, meta: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build one profiling payload per final selected logical series.

    A SeriesInstanceUID can legitimately have more than one physical copy in the
    metadata table.  v4.5 already records the exact selected scan/folder for each
    selected UID, so phase characterization must profile that physical copy rather
    than choosing an arbitrary duplicate by UID alone.
    """
    meta = meta.copy()
    meta["_uid"] = meta["series_instance_uid"].astype("string").fillna("").str.strip()
    meta["_folder_norm"] = meta.get("dicom_folder", pd.Series("", index=meta.index)).map(_norm_path)
    meta["_scan"] = meta.get("scan_id", pd.Series("", index=meta.index)).map(clean_str)
    if "num_dicom_actual" in meta.columns:
        meta["_n_actual_sort"] = pd.to_numeric(meta["num_dicom_actual"], errors="coerce").fillna(-1)
    else:
        meta["_n_actual_sort"] = -1
    if "num_dicom_effective" in meta.columns:
        meta["_n_eff_sort"] = pd.to_numeric(meta["num_dicom_effective"], errors="coerce").fillna(-1)
    else:
        meta["_n_eff_sort"] = meta["_n_actual_sort"]

    by_uid: Dict[str, pd.DataFrame] = {
        str(uid): g.copy() for uid, g in meta.loc[meta["_uid"].ne("")].groupby("_uid", sort=False)
    }

    payloads: List[Dict[str, Any]] = []
    missing: List[Tuple[str, str]] = []
    copy_mismatches: List[str] = []

    for _, pr in pred.iterrows():
        if is_true(pr.get("manual_review")) or clean_str(pr.get("target_type")) == "no_target_found":
            continue
        uids = split_semicolon(pr.get("selected_series_instance_uids"))
        if not uids:
            continue
        scans = split_semicolon(pr.get("selected_scan_ids"))
        folders = split_pipe(pr.get("selected_dicom_folders"))

        for pos, uid in enumerate(uids):
            candidates = by_uid.get(uid)
            if candidates is None or candidates.empty:
                missing.append((clean_str(pr.get("exam_key")), uid))
                continue

            expected_folder = _aligned_value(folders, pos, len(uids))
            expected_scan = _aligned_value(scans, pos, len(uids))
            chosen_pool = candidates

            # The final v4.5 folder is authoritative when present.  This is the
            # critical duplicate-copy safeguard: do not silently profile a different
            # physical copy that happens to share the same SeriesInstanceUID.
            if expected_folder:
                exact = candidates.loc[candidates["_folder_norm"].eq(_norm_path(expected_folder))]
                if exact.empty:
                    copy_mismatches.append(
                        f"{clean_str(pr.get('exam_key'))}:{uid}: selected folder not found in metadata: {expected_folder}"
                    )
                    continue
                chosen_pool = exact

            # scan_id is a secondary discriminator if more than one row remains.
            if expected_scan and len(chosen_pool) > 1:
                scan_exact = chosen_pool.loc[chosen_pool["_scan"].eq(expected_scan)]
                if not scan_exact.empty:
                    chosen_pool = scan_exact
            elif expected_scan and not expected_folder:
                scan_exact = candidates.loc[candidates["_scan"].eq(expected_scan)]
                if not scan_exact.empty:
                    chosen_pool = scan_exact

            # Deterministic tie-break only after honoring final selected copy.
            chosen_pool = chosen_pool.sort_values(
                ["_n_actual_sort", "_n_eff_sort", "_folder_norm"],
                ascending=[False, False, True],
                kind="stable",
            )
            mr = chosen_pool.iloc[0]

            payload = {k: mr.get(k) for k in meta.columns if not k.startswith("_")}
            payload.update({
                "exam_key": pr.get("exam_key"),
                "session": pr.get("session"),
                "dce_orientation": pr.get("dce_orientation"),
                "target_type": pr.get("target_type"),
                "series_group_index": pos + 1,
                "series_group_size": len(uids),
                "series_instance_uid": uid,
                "selected_scan_id_v45": expected_scan,
                "selected_dicom_folder_v45": expected_folder,
            })
            payloads.append(payload)

    if missing:
        sample = ", ".join(f"{e}:{u}" for e, u in missing[:5])
        raise RuntimeError(f"{len(missing)} selected SeriesInstanceUID(s) not found in metadata. Examples: {sample}")
    if copy_mismatches:
        sample = " | ".join(copy_mismatches[:5])
        raise RuntimeError(
            f"{len(copy_mismatches)} selected physical DICOM folder(s) from v4.5 were not found in metadata. "
            f"Examples: {sample}"
        )
    return payloads


def aggregate_exam_results(pred: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    by_exam: Dict[str, pd.DataFrame] = {
        str(k): g.sort_values("series_group_index") for k, g in profiles.groupby(profiles["exam_key"].astype(str), sort=False)
    }
    out_rows: List[Dict[str, Any]] = []

    for _, pr in pred.iterrows():
        row = pr.to_dict()
        key = clean_str(pr.get("exam_key"))
        manual = is_true(pr.get("manual_review"))
        no_target = clean_str(pr.get("target_type")) == "no_target_found"
        g = by_exam.get(key)

        phase_fields: Dict[str, Any] = {
            "phase_total_dicom_count": None,
            "phase_images_in_acquisition": "",
            "phase_images_in_acquisition_status": "",
            "phase_count_from_images_in_acquisition": "",
            "phase_count_from_spatial_repetition": "",
            "final_phase_count": None,
            "final_phase_count_source": "",
            "final_phase_count_confidence": "",
            "phase_count_qc": "",
            "phase_qc_flags": "",
        }

        if manual:
            if no_target:
                phase_fields["phase_count_qc"] = "No DCE source identified"
                phase_fields["final_phase_count_source"] = "Not applicable"
            else:
                phase_fields["phase_count_qc"] = "Manual review / DCE target uncertain"
                phase_fields["final_phase_count_source"] = "Not computed for unresolved selection"
        elif no_target:
            phase_fields["phase_count_qc"] = "No DCE source identified"
            phase_fields["final_phase_count_source"] = "Not applicable"
        elif g is None or g.empty:
            phase_fields["phase_count_qc"] = "Missing/Uncertain"
            phase_fields["final_phase_count_source"] = "No phase profile found"
            phase_fields["phase_qc_flags"] = "MISSING_SELECTED_SERIES_PROFILE"
        else:
            components = g["final_series_phase_count"].tolist()
            all_resolved = all(pd.notna(v) and float(v) >= 1 for v in components)
            total_dicom = pd.to_numeric(g["total_dicom_count"], errors="coerce").sum(min_count=1)
            phase_fields["phase_total_dicom_count"] = int(total_dicom) if pd.notna(total_dicom) else None
            phase_fields["phase_images_in_acquisition"] = _join_values(g["images_in_acquisition"].tolist())
            phase_fields["phase_images_in_acquisition_status"] = _join_values(g["images_in_acquisition_status"].tolist())
            phase_fields["phase_count_from_images_in_acquisition"] = _join_values(g["phase_count_from_images_in_acquisition"].tolist())
            phase_fields["phase_count_from_spatial_repetition"] = _join_values(g["phase_count_from_spatial_repetition"].tolist())

            flags = sorted({f for s in g["phase_qc_flags"].fillna("").astype(str) for f in s.split(";") if f})
            phase_fields["phase_qc_flags"] = ";".join(flags)

            if all_resolved:
                vals = [int(round(float(v))) for v in components]
                final = sum(vals)
                phase_fields["final_phase_count"] = final
                if len(vals) == 1:
                    phase_fields["final_phase_count_source"] = clean_str(g.iloc[0]["phase_count_source"])
                    phase_fields["final_phase_count_confidence"] = clean_str(g.iloc[0]["phase_count_confidence"])
                else:
                    phase_fields["final_phase_count_source"] = "Series-group sum: " + " + ".join(str(v) for v in vals)
                    confs = [clean_str(v) for v in g["phase_count_confidence"]]
                    rank = {"high": 3, "medium": 2, "low": 1, "": 0}
                    phase_fields["final_phase_count_confidence"] = min(confs, key=lambda x: rank.get(x, 0)) if confs else ""
                phase_fields["phase_count_qc"] = "Expected 4–6" if 4 <= final <= 6 else "Outside 4–6"
            else:
                phase_fields["phase_count_qc"] = "Missing/Uncertain"
                phase_fields["final_phase_count_source"] = "One or more selected series phase counts unresolved"
                phase_fields["final_phase_count_confidence"] = "low"

        row.update(phase_fields)
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def make_summary(exam_results: pd.DataFrame, profiles: pd.DataFrame) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
    auto = exam_results.loc[
        ~exam_results["manual_review"].astype(str).str.lower().isin(["true", "1", "yes"])
        & exam_results["target_type"].astype(str).ne("no_target_found")
    ].copy()
    auto["final_phase_count_num"] = pd.to_numeric(auto["final_phase_count"], errors="coerce")
    resolved = auto["final_phase_count_num"].notna()
    within = auto["final_phase_count_num"].between(4, 6, inclusive="both")

    lines = [
        "v4.6 DCE phase-characterization summary",
        f"Final v4.5 exams: {len(exam_results):,}",
        f"Automatic identified DCE exams analyzed: {len(auto):,}",
        f"Selected DCE series profiled: {len(profiles):,}",
        f"Phase count resolved: {int(resolved.sum()):,}",
        f"Phase count unresolved: {int((~resolved).sum()):,}",
        f"Within expected 4-6 phases: {int((resolved & within).sum()):,}",
        f"Outside 4-6 phases: {int((resolved & ~within).sum()):,}",
        f"ImagesInAcquisition present (series): {int(profiles['images_in_acquisition'].notna().sum()):,}/{len(profiles):,}",
        f"ImagesInAcquisition missing (series): {int(profiles['images_in_acquisition'].isna().sum()):,}",
        f"ImagesInAcquisition inconsistent (series): {int(profiles['images_in_acquisition_status'].eq('Inconsistent').sum()):,}",
        f"ImagesInAcquisition disagrees with spatial estimate (series): {int(profiles['phase_qc_flags'].fillna('').str.contains('IMAGES_IN_ACQUISITION_DISAGREES_WITH_SPATIAL').sum()):,}",
        "",
        "Phase-count distribution (automatic identified DCE exams):",
    ]

    dist = (
        auto.loc[resolved]
        .groupby(["dce_orientation", "final_phase_count_num"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"final_phase_count_num": "final_phase_count"})
        .sort_values(["dce_orientation", "final_phase_count"])
    )
    overall = (
        auto.loc[resolved]
        .groupby("final_phase_count_num")
        .size()
        .reset_index(name="count")
        .rename(columns={"final_phase_count_num": "final_phase_count"})
    )
    overall.insert(0, "dce_orientation", "All")
    dist_out = pd.concat([overall, dist], ignore_index=True)

    for _, r in overall.iterrows():
        lines.append(f"  {int(r['final_phase_count'])} phases: {int(r['count']):,}")

    lines.extend(["", "By orientation:"])
    for orient, g in auto.groupby("dce_orientation", dropna=False):
        n = len(g)
        res = g["final_phase_count_num"].notna()
        inr = g["final_phase_count_num"].between(4, 6, inclusive="both")
        lines.append(
            f"  {orient}: n={n:,}; resolved={int(res.sum()):,}; 4-6={int((res & inr).sum()):,}; outside={int((res & ~inr).sum()):,}"
        )

    qc_mask = (
        auto["phase_count_qc"].isin(["Outside 4–6", "Missing/Uncertain"])
        | auto["phase_qc_flags"].fillna("").ne("")
    )
    qc_cols = [
        "exam_key", "session", "dce_orientation", "target_type", "selected_series_descriptions",
        "selected_series_instance_uids", "phase_total_dicom_count", "phase_images_in_acquisition",
        "phase_images_in_acquisition_status", "phase_count_from_images_in_acquisition",
        "phase_count_from_spatial_repetition", "final_phase_count", "final_phase_count_source",
        "final_phase_count_confidence", "phase_count_qc", "phase_qc_flags",
    ]
    qc = auto.loc[qc_mask, [c for c in qc_cols if c in auto.columns]].copy()

    return "\n".join(lines) + "\n", dist_out, qc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reset", action="store_true", help="Delete an existing checkpoint and profile from scratch.")
    args = ap.parse_args(argv)

    pred = read_csv_preserve_ids(args.predictions_csv, low_memory=False)
    meta = read_csv_preserve_ids(args.metadata_csv, low_memory=False)
    payloads = build_selected_payloads(pred, meta)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_csv = out_dir / "selected_dce_series_phase_profiles_v46.csv"
    checkpoint_csv = out_dir / "selected_dce_series_phase_profiles_v46.checkpoint.csv"

    if args.reset:
        for p in [profile_csv, checkpoint_csv]:
            if p.exists():
                p.unlink()

    existing: List[Dict[str, Any]] = []
    done_uids: set[str] = set()
    resume_path = checkpoint_csv if checkpoint_csv.exists() else (profile_csv if profile_csv.exists() else None)
    if resume_path is not None:
        old = read_csv_preserve_ids(resume_path, low_memory=False)
        if not old.empty and "profile_version" in old.columns and set(old["profile_version"].dropna().astype(str)) == {PROFILE_VERSION}:
            existing = old.to_dict("records")
            done_uids = set(old["series_instance_uid"].dropna().astype(str))
            print(f"Resume: {len(done_uids):,} selected series already profiled from {resume_path.name}")
        elif not old.empty:
            raise RuntimeError("Existing v4.6 profile/checkpoint has a different profile_version. Re-run with --reset.")

    pending = [p for p in payloads if clean_str(p.get("series_instance_uid")) not in done_uids]
    print(f"Final v4.5 exams: {len(pred):,}")
    print(f"Automatic selected DCE series: {len(payloads):,}")
    print(f"Pending full-header profiles: {len(pending):,}")
    print(f"Workers: {max(1, args.workers)}")
    print("Pixel data: NOT READ")

    results = list(existing)
    workers = max(1, int(args.workers))
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_profile_one, p): p for p in pending}
            for i, fut in enumerate(tqdm(as_completed(futures), total=len(futures), desc="Selected DCE header profiles"), 1):
                payload = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:
                    # Preserve a row so the failure is visible and the job can finish.
                    results.append({
                        "profile_version": PROFILE_VERSION,
                        "exam_key": payload.get("exam_key"),
                        "session": payload.get("session"),
                        "dce_orientation": payload.get("dce_orientation"),
                        "target_type": payload.get("target_type"),
                        "series_group_index": payload.get("series_group_index"),
                        "series_group_size": payload.get("series_group_size"),
                        "series_instance_uid": payload.get("series_instance_uid"),
                        "series_number": payload.get("series_number"),
                        "scan_id": payload.get("scan_id"),
                        "dicom_folder": payload.get("dicom_folder"),
                        "series_description": payload.get("series_description"),
                        "phase_count_qc": "Missing/Uncertain",
                        "phase_count_confidence": "low",
                        "phase_count_source": "Profiling exception",
                        "phase_qc_flags": "PROFILE_EXCEPTION",
                        "profile_exception": repr(exc),
                    })
                if i % 10 == 0:
                    pd.DataFrame(results).to_csv(checkpoint_csv, index=False)

    profiles = pd.DataFrame(results) if results else pd.DataFrame(columns=[
        "exam_key", "session", "series_instance_uid", "series_description", "series_group_index",
        "final_series_phase_count", "images_in_acquisition", "images_in_acquisition_status", "phase_qc_flags",
    ])
    if not profiles.empty:
        profiles = profiles.sort_values(["session", "series_group_index", "series_number"], kind="stable")
    profiles.to_csv(profile_csv, index=False)
    if checkpoint_csv.exists():
        checkpoint_csv.unlink()

    exam_results = aggregate_exam_results(pred, profiles)
    exam_csv = out_dir / "dce_phase_results_v46.csv"
    exam_results.to_csv(exam_csv, index=False)

    summary_text, dist, qc = make_summary(exam_results, profiles)
    (out_dir / "phase_summary_v46.txt").write_text(summary_text)
    dist.to_csv(out_dir / "phase_count_distribution_v46.csv", index=False)
    qc.to_csv(out_dir / "phase_qc_cases_v46.csv", index=False)

    print("\n" + summary_text)
    print(f"Series profiles: {profile_csv}")
    print(f"Exam results:    {exam_csv}")
    print(f"Distribution:    {out_dir / 'phase_count_distribution_v46.csv'}")
    print(f"QC cases:        {out_dir / 'phase_qc_cases_v46.csv'}")
    print(f"Summary:         {out_dir / 'phase_summary_v46.txt'}")


if __name__ == "__main__":
    main()
