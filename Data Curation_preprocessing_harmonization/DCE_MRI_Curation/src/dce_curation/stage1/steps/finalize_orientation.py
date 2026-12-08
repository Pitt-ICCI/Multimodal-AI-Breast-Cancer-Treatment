#!/usr/bin/env python3
"""v4.5 orientation-aware DCE finalization.

Purpose
-------
The previous pipeline targeted original *axial* DCE only. v4.5 keeps every
confirmed axial result unchanged, but promotes a confirmed original sagittal
DCE acquisition to the final target when no axial DCE source was resolved.

This is a post-processing step only. It does not rerun Qwen and does not read
pixel data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

POSTPROCESS_VERSION = "v45_orientation_aware_dce_sagittal_only"
RULE_RECLASSIFIED = "SAGITTAL_DCE_FROM_CONFIRMED_NONAXIAL"
RULE_NEW_MANUAL = "SAGITTAL_DCE_MULTIPHASE_SELECTED"
RULE_UNCHANGED_AXIAL = "UNCHANGED_AXIAL_DCE"
RULE_UNRESOLVED = "UNRESOLVED_AFTER_V45"


def _safe_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except Exception:
        pass
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def _has_text(v: Any) -> bool:
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except Exception:
        pass
    s = str(v).strip()
    return bool(s and s.lower() not in {"nan", "none", "[]", "{}"})


def _to_float(v: Any) -> Optional[float]:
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


def _robust_temporal(p: pd.Series) -> bool:
    """Require actual repeated volumes, not just an inherited parent tag."""
    tpi = int(_to_float(p.get("unique_temporal_position_ids")) or 0)
    pos = int(_to_float(p.get("unique_spatial_positions")) or 0)
    rep = _to_float(p.get("spatial_repetition_ratio")) or 0.0
    return tpi >= 2 or (pos >= 16 and rep >= 1.75)


def _source_profile_base(p: pd.Series) -> bool:
    return (
        str(p.get("orientation", "")).lower() == "sagittal"
        and not _has_text(p.get("non_orientation_exclusions"))
        and str(p.get("data_quality_status", "")).upper() != "PARTIAL_DICOM_SERIES"
        and int(_to_float(p.get("profile_files_readable")) or 0) > 0
        and _safe_bool(p.get("original_primary"))
        and (_safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint")))
    )


def _profile_for_prior_confirmed_nonaxial(pe: pd.DataFrame, mdacc_direct: bool = False) -> Optional[pd.Series]:
    """Recover the unique sagittal source behind the legacy v4.3 rule.

    The v4.3 rule identifier is retained for compatibility, but the corrected
    semantics are sagittal-only. Re-check strong and robust temporal evidence
    here as defense in depth before converting the row to an automatic target.
    """
    candidates = [
        p for _, p in pe.iterrows()
        if _source_profile_base(p)
        and (
            _safe_bool(p.get("direct_multiphase")) if mdacc_direct
            else _safe_bool(p.get("strong_multiphase")) and _robust_temporal(p)
        )
    ]
    return candidates[0] if len(candidates) == 1 else None


def _profile_for_new_manual_promotion(pe: pd.DataFrame) -> Optional[pd.Series]:
    """Strict rule for newly promoting a previously manual case to sagittal DCE."""
    candidates = [
        p for _, p in pe.iterrows()
        if _source_profile_base(p)
        and _safe_bool(p.get("strong_multiphase"))
        and _robust_temporal(p)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _meta_for_profile(meta_exam: pd.DataFrame, p: pd.Series) -> Optional[pd.Series]:
    uid = str(p.get("series_instance_uid", "") or "")
    if not uid:
        return None
    rows = meta_exam.loc[meta_exam["series_instance_uid"].astype(str).eq(uid)]
    if rows.empty:
        return None
    scan_id = str(p.get("scan_id", "") or "")
    if "scan_id" in rows.columns and scan_id:
        exact = rows.loc[rows["scan_id"].astype(str).eq(scan_id)]
        if not exact.empty:
            return exact.iloc[0]
    return rows.iloc[0]


def _apply_sagittal_selection(
    base: Dict[str, Any],
    p: pd.Series,
    meta_row: Optional[pd.Series],
    rule: str,
    rationale: str,
) -> Dict[str, Any]:
    out = dict(base)
    uid = str(p.get("series_instance_uid", "") or "")
    series_number = p.get("series_number")
    desc = p.get("series_description")
    scan_id = p.get("scan_id")
    folder = p.get("dicom_folder")
    orientation = str(p.get("orientation", "sagittal") or "sagittal").strip().capitalize()

    num_dicom = None
    if meta_row is not None:
        num_dicom = meta_row.get("num_dicom_effective")
        if pd.isna(num_dicom):
            num_dicom = meta_row.get("num_dicom_actual")
    if num_dicom is None or (isinstance(num_dicom, float) and pd.isna(num_dicom)):
        num_dicom = p.get("num_dicom_metadata")

    out.update({
        # Cxx IDs were defined only for the axial candidate set. Do not invent a
        # fake C-ID for a formerly orientation-excluded sagittal source series.
        "selected_candidate_ids": "",
        "primary_candidate_id": "NONE",
        "selected_series_instance_uids": uid,
        "selected_series_numbers": series_number,
        "selected_series_descriptions": desc,
        "selected_scan_ids": scan_id,
        "selected_dicom_folders": folder,
        "primary_series_instance_uid": uid,
        "primary_series_number": series_number,
        "primary_series_description": desc,
        "primary_scan_id": scan_id,
        "primary_dicom_folder": folder,
        "primary_num_dicom_actual": num_dicom,
        "primary_derived_orientation": str(p.get("orientation", "sagittal") or "sagittal").lower(),
        "primary_precheck_warnings": "[]" if not _has_text(p.get("candidate_warnings")) else p.get("candidate_warnings"),
        "target_type": "single_series",
        "confidence": "high",
        "manual_review": False,
        "review_reasons": "",
        "rationale": rationale,
        "postprocess_version": POSTPROCESS_VERSION,
        "v45_resolution_rule": rule,
        "v45_resolution_rationale": rationale,
        "dce_orientation": orientation,
    })
    return out


def _set_orientation_for_unchanged(base: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    manual = _safe_bool(out.get("manual_review"))
    target_type = str(out.get("target_type", "") or "")

    if manual:
        if target_type == "no_target_found":
            orientation = "No DCE source identified"
        else:
            orientation = "Uncertain / manual review"
        out["v45_resolution_rule"] = RULE_UNRESOLVED
        out["v45_resolution_rationale"] = (
            "No additional orientation-aware DCE rule met the conservative automatic-selection criteria."
        )
    else:
        # All previously selected non-manual source targets entering this branch
        # are axial by construction; sagittal fallback is handled explicitly above.
        # Never carry a coronal orientation into an automatic result.
        orientation = "Axial"
        out["v45_resolution_rule"] = RULE_UNCHANGED_AXIAL
        out["v45_resolution_rationale"] = "Previously confirmed axial DCE result retained unchanged."

    out["dce_orientation"] = orientation
    out["postprocess_version"] = POSTPROCESS_VERSION
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--v44-predictions", required=True)
    ap.add_argument("--profiles-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mdacc-direct-sagittal", action="store_true")
    args = ap.parse_args(argv)

    meta = read_csv_preserve_ids(args.metadata_csv, low_memory=False)
    old = read_csv_preserve_ids(args.v44_predictions, low_memory=False)
    prof = read_csv_preserve_ids(args.profiles_csv, low_memory=False)

    prof_by = {k: g for k, g in prof.groupby(prof["exam_key"].astype(str), sort=False)}
    # v44 already contains one exam_key per prediction row. Session + StudyUID is
    # sufficient to recover the corresponding metadata rows.
    outrows = []
    reclassified_prior_nonaxial = 0
    newly_resolved_manual = 0

    for _, old_row in old.iterrows():
        base = old_row.to_dict()
        base["v44_manual_review"] = old_row.get("manual_review")
        base["v44_confidence"] = old_row.get("confidence")
        base["v44_review_reasons"] = old_row.get("review_reasons")

        key = str(old_row.get("exam_key", ""))
        session = str(old_row.get("session", ""))
        study_uid = str(old_row.get("study_instance_uid_local", ""))
        me = meta.loc[meta["session"].astype(str).eq(session)]
        if "study_instance_uid_local" in meta.columns and study_uid and study_uid.lower() != "nan":
            exact = me.loc[me["study_instance_uid_local"].astype(str).eq(study_uid)]
            if not exact.empty:
                me = exact
        pe = prof_by.get(key, pd.DataFrame())

        # 1) Convert previously confirmed sagittal-only DCE exams from
        # no_target_found into normal selected DCE rows.
        prior_nonax = (
            not _safe_bool(old_row.get("manual_review"))
            and str(old_row.get("target_type", "")) == "no_target_found"
            and str(old_row.get("v43_resolution_rule", "")) == "NONAXIAL_DCE_ONLY_CONFIRMED"
        )
        if prior_nonax and not pe.empty:
            p = _profile_for_prior_confirmed_nonaxial(pe, args.mdacc_direct_sagittal)
            if p is None:
                raise RuntimeError(f"Expected one unique complete original sagittal DCE source for {key}, but did not find one.")
            mr = _meta_for_profile(me, p)
            rationale = (
                "DICOM temporal profiling previously confirmed that no eligible original axial DCE source was present; "
                "the unique complete ORIGINAL/PRIMARY sagittal multiphase DCE acquisition is now reported as the final DCE target."
            )
            outrows.append(_apply_sagittal_selection(base, p, mr, RULE_RECLASSIFIED, rationale))
            reclassified_prior_nonaxial += 1
            continue

        # 2) Under the new orientation-aware target definition, a previously
        # manual exam can be automatically resolved when one unique complete
        # original sagittal DCE source has strict temporal proof.
        if _safe_bool(old_row.get("manual_review")) and not pe.empty:
            p = _profile_for_new_manual_promotion(pe)
            if p is not None:
                mr = _meta_for_profile(me, p)
                rationale = (
                    "A unique complete ORIGINAL/PRIMARY sagittal DCE acquisition is directly confirmed by strong temporal-header evidence; "
                    "the previously uncertain axial candidate is not required under the orientation-aware DCE target definition."
                )
                outrows.append(_apply_sagittal_selection(base, p, mr, RULE_NEW_MANUAL, rationale))
                newly_resolved_manual += 1
                continue

        # 3) Keep all other rows unchanged and add the new orientation field.
        outrows.append(_set_orientation_for_unchanged(base))

    final = pd.DataFrame(outrows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    final.to_csv(out / "dce_predictions_local_v45.csv", index=False)
    manual = final["manual_review"].fillna(True).astype(bool)
    final.loc[~manual].to_csv(out / "automatic_selection_cases_v45.csv", index=False)
    final.loc[manual].to_csv(out / "manual_review_cases_v45.csv", index=False)

    old_manual = old["manual_review"].fillna(True).astype(bool).to_numpy()
    newly = old_manual & (~manual.to_numpy())
    final.loc[newly].to_csv(out / "newly_resolved_from_v44_v45.csv", index=False)

    orientation_counts = final["dce_orientation"].fillna("").value_counts()
    target_counts = final["target_type"].fillna("").value_counts()
    summary = [
        "v4.5 orientation-aware DCE finalization summary",
        f"Exams: {len(final):,}",
        f"Automatic: {int((~manual).sum()):,}",
        f"Manual review: {int(manual.sum()):,}",
        f"Automatic-resolution rate: {100*(~manual).mean():.2f}%",
        f"Manual-review rate: {100*manual.mean():.2f}%",
        f"Former sagittal-only no_target_found rows converted: {reclassified_prior_nonaxial:,}",
        f"Newly resolved from v4.4 manual review: {newly_resolved_manual:,}",
        "",
        "DCE orientation:",
        orientation_counts.to_string(),
        "",
        "Target type:",
        target_counts.to_string(),
    ]
    (out / "v45_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("Main:", out / "dce_predictions_local_v45.csv")


if __name__ == "__main__":
    main()
