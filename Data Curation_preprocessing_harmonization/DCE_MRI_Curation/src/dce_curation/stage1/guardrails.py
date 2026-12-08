"""Deterministic candidate filtering and source-selection safeguards used after the initial Qwen pass.

This module is frozen from the validated deterministic guardrail implementation,
including PRE+DYNAMIC and DIXON WATER handling.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from dce_curation.inventory.config import LLM_FIELDS, POSITIVE_DYNAMIC_TERMS


# This deterministic pass predates the temporal-recovery addition of dynaviews.
VENDOR_DCE_SEQUENCE_TERMS = ("vibrant", "disco", "vibe", "twist", "thrive")

LOCALIZER_TERMS = ("localizer", "locator", "scout", "survey", "3 plane loc", "3pl loc")
T2_TERMS = (" t2", "t2 ", "stir")
DIFFUSION_TERMS = ("dwi", "diffusion", " adc", "adc ", "apparent diffusion", "dti")
SUBTRACTION_TERMS = ("subtraction", "subtract")
MIP_TERMS = ("mip", "maximum intensity", "projection images")
REFORMAT_TERMS = ("reformat", "mpr")
CAD_OUTPUT_TERMS = ("screen save", "screensave")


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _join_text(*values: Any) -> str:
    return " ".join(x for x in (_norm_text(v) for v in values) if x)


def _contains_any(text: str, terms: Tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def _parse_numeric_list(value: Any) -> Optional[List[float]]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    vals = value
    if isinstance(value, str):
        try:
            vals = ast.literal_eval(value)
        except Exception:
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value)
            vals = nums
    if not isinstance(vals, (list, tuple)):
        return None
    try:
        return [float(x) for x in vals]
    except Exception:
        return None


def derive_orientation(image_orientation_patient: Any) -> str:
    """Return axial/sagittal/coronal/unknown from DICOM ImageOrientationPatient."""
    vals = _parse_numeric_list(image_orientation_patient)
    if vals is None or len(vals) < 6:
        return "unknown"
    r = vals[:3]
    c = vals[3:6]
    normal = [
        r[1] * c[2] - r[2] * c[1],
        r[2] * c[0] - r[0] * c[2],
        r[0] * c[1] - r[1] * c[0],
    ]
    absn = [abs(x) for x in normal]
    m = max(absn)
    if m < 1e-6:
        return "unknown"
    axis = absn.index(m)
    if axis == 2:
        return "axial"
    if axis == 0:
        return "sagittal"
    return "coronal"


def _dynamic_text(item: Dict[str, Any]) -> str:
    """Series-level text used to describe the candidate itself."""
    return _join_text(item.get("series_description"), item.get("sequence_name"))


def _has_explicit_dynamic_text(item: Dict[str, Any]) -> bool:
    """Explicit DCE wording in SeriesDescription/SequenceName (DYN/DYNAMIC/DCE)."""
    text = " " + _dynamic_text(item) + " "
    return any(term in text for term in POSITIVE_DYNAMIC_TERMS)


def _has_multiphase_text(item: Dict[str, Any]) -> bool:
    """Explicit textual indication that one candidate contains multiple phases."""
    text = _dynamic_text(item)
    return bool(re.search(r"(?<![a-z0-9])(?:multi[-_ ]*phase|mph|mp)(?![a-z0-9])", text, flags=re.I))


def _has_dynamic_text(item: Dict[str, Any]) -> bool:
    """Strong series-level textual DCE evidence; vendor sequence names alone do not count."""
    return bool(_has_explicit_dynamic_text(item) or _has_multiphase_text(item))


def _vendor_dce_sequence_hint(item: Dict[str, Any]) -> bool:
    text = " " + _join_text(item.get("series_description"), item.get("sequence_name"), item.get("protocol_name")) + " "
    return any(term in text for term in VENDOR_DCE_SEQUENCE_TERMS)


def _protocol_dynamic_hint(item: Dict[str, Any]) -> bool:
    """Weaker hint only; protocol names can be shared by non-DCE series in the exam."""
    text = " " + _norm_text(item.get("protocol_name")) + " "
    return any(term in text for term in POSITIVE_DYNAMIC_TERMS + VENDOR_DCE_SEQUENCE_TERMS)


def _is_multiphase_temporal(item: Dict[str, Any]) -> bool:
    n = _to_float(item.get("number_of_temporal_positions"))
    return bool(n is not None and n >= 2)


def _has_strong_dce_evidence(item: Dict[str, Any]) -> bool:
    return bool(_has_dynamic_text(item) or _is_multiphase_temporal(item))


def _is_original_primary(item: Dict[str, Any]) -> bool:
    t = _norm_text(item.get("image_type"))
    return "original" in t and "primary" in t


def _dixon_context_text(item: Dict[str, Any]) -> str:
    return _join_text(item.get("series_description"), item.get("protocol_name"), item.get("sequence_name"), item.get("image_type"))


def _is_dixon_family(item: Dict[str, Any]) -> bool:
    return "dixon" in _dixon_context_text(item)


def _is_dixon_dynamic_context(item: Dict[str, Any]) -> bool:
    if not _is_dixon_family(item):
        return False
    text = " " + _join_text(item.get("series_description"), item.get("protocol_name"), item.get("sequence_name")) + " "
    return any(term in text for term in POSITIVE_DYNAMIC_TERMS)


def _is_dixon_water(item: Dict[str, Any]) -> bool:
    return _is_dixon_family(item) and "water" in _norm_text(item.get("image_type"))


def _is_dixon_fat(item: Dict[str, Any]) -> bool:
    return _is_dixon_family(item) and "fat" in _norm_text(item.get("image_type"))


def _is_dixon_water_dynamic(item: Dict[str, Any]) -> bool:
    return bool(_is_dixon_water(item) and _is_dixon_dynamic_context(item))


def _is_dixon_fat_dynamic(item: Dict[str, Any]) -> bool:
    return bool(_is_dixon_fat(item) and _is_dixon_dynamic_context(item))


def _has_subtraction_marker(*values: Any) -> bool:
    """Catch SUB as a token in descriptions/ImageType, including suffixes such as _SUB."""
    text = _join_text(*values)
    if any(term in text for term in SUBTRACTION_TERMS):
        return True
    return bool(re.search(r"(?<![a-z0-9])sub(?:tract(?:ion)?)?(?![a-z0-9])", text, flags=re.I))


def _available_rows(group: pd.DataFrame) -> pd.DataFrame:
    g = group.copy()
    if "data_status" in g.columns:
        g = g.loc[g["data_status"].isin({"AVAILABLE", "AVAILABLE_FROM_VERIFY"})]
    if "modality" in g.columns:
        modality = g["modality"].astype("string").str.upper()
        g = g.loc[modality.eq("MR") | modality.isna()]
    if "verify_status" in g.columns:
        # v4.1: current local availability takes priority over the historical verify snapshot.
        # A series that was previously marked "missing" but is now physically present must still
        # be considered.  Intentionally excluded verify rows remain excluded.
        g = g.loc[~g["verify_status"].fillna("found").eq("excluded")]
    return g


def candidate_precheck(row: pd.Series) -> Tuple[List[str], List[str], str]:
    """Return hard exclusion reasons, soft warnings, and derived orientation."""
    exclusions: List[str] = []
    warnings: List[str] = []

    orientation = derive_orientation(row.get("image_orientation_patient"))
    if orientation in {"sagittal", "coronal"}:
        exclusions.append("NON_AXIAL_ORIENTATION_%s" % orientation.upper())
    elif orientation == "unknown":
        warnings.append("ORIENTATION_UNKNOWN")

    desc = _norm_text(row.get("series_description"))
    protocol = _norm_text(row.get("protocol_name"))
    sequence = _norm_text(row.get("sequence_name"))
    derivation = _norm_text(row.get("derivation_description"))
    image_type = _norm_text(row.get("image_type"))
    series_text = " %s " % _join_text(desc, protocol, sequence, derivation, image_type)

    if _contains_any(series_text, LOCALIZER_TERMS):
        exclusions.append("LOCALIZER_SCOUT")
    if _contains_any(series_text, T2_TERMS):
        exclusions.append("T2_STIR")
    if _contains_any(series_text, DIFFUSION_TERMS) or "'adc'" in image_type or "'diffusion'" in image_type:
        exclusions.append("DIFFUSION_ADC")
    if _has_subtraction_marker(desc, derivation, image_type):
        exclusions.append("SUBTRACTION")
    if _contains_any(series_text, MIP_TERMS) or "'mip'" in image_type:
        exclusions.append("MIP_PROJECTION")
    if _contains_any(series_text, REFORMAT_TERMS):
        exclusions.append("REFORMAT_MPR")
    if _contains_any(series_text, CAD_OUTPUT_TERMS):
        exclusions.append("SCREEN_SAVE_OUTPUT")

    # Secondary processed images are not source acquisitions. Do not reject DERIVED alone,
    # because vendor DIXON WATER dynamic reconstructions may be the useful DCE series.
    if "secondary" in image_type and "processed" in image_type:
        exclusions.append("SECONDARY_PROCESSED")
    elif "derived" in image_type:
        item = {
            "series_description": row.get("series_description"),
            "protocol_name": row.get("protocol_name"),
            "sequence_name": row.get("sequence_name"),
            "image_type": row.get("image_type"),
        }
        if _is_dixon_water_dynamic(item):
            warnings.append("DIXON_WATER_DERIVED_ALLOWED")
        else:
            warnings.append("DERIVED_IMAGE")

    dixon_item = {
        "series_description": row.get("series_description"),
        "protocol_name": row.get("protocol_name"),
        "sequence_name": row.get("sequence_name"),
        "image_type": row.get("image_type"),
    }
    if _is_dixon_fat_dynamic(dixon_item):
        warnings.append("DIXON_FAT_DYNAMIC_LOWER_PRIORITY")

    # Current-local completeness is authoritative.  Historical num_missing/num_found values from
    # mdacc_verify are deliberately ignored here because the local data may have been completed
    # after that snapshot was created.
    if str(row.get("data_quality_status", "")).upper() == "PARTIAL_DICOM_SERIES":
        warnings.append("PARTIAL_DICOM_SERIES")

    # Keep order stable while removing duplicates.
    exclusions = list(dict.fromkeys(exclusions))
    warnings = list(dict.fromkeys(warnings))
    return exclusions, warnings, orientation


def _fingerprint_value(value: Any) -> str:
    v = _clean_value(value)
    if v is None:
        return ""
    if isinstance(v, float):
        return "%.6g" % v
    return _norm_text(v)


def _duplicate_fingerprint(item: Dict[str, Any]) -> Tuple[str, ...]:
    keys = [
        "series_number", "series_description", "protocol_name", "mr_acquisition_type",
        "scanning_sequence", "repetition_time", "echo_time", "flip_angle",
        "slice_thickness", "rows", "columns", "derived_orientation", "image_type",
        "temporal_position_identifier", "number_of_temporal_positions", "acquisition_number",
        "num_dicom_effective",
    ]
    return tuple(_fingerprint_value(item.get(k)) for k in keys)


def _candidate_lookup_from_row(row: pd.Series) -> Dict[str, Any]:
    return {
        "series_instance_uid": row.get("series_instance_uid"),
        "series_number": row.get("series_number"),
        "series_description": row.get("series_description"),
        "scan_id": row.get("scan_id"),
        "scan_folder": row.get("scan_folder"),
        "dicom_folder": row.get("dicom_folder"),
        "num_dicom_actual": row.get("num_dicom_actual"),
        "num_dicom_effective": row.get("num_dicom_effective"),
        "num_dicom_verify": row.get("num_dicom_verify"),
    }


def make_exam_candidates(group: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Create deidentified, guardrail-screened candidates for one examination."""
    g = _available_rows(group)
    if "series_number" in g.columns:
        g = g.assign(_sort_num=pd.to_numeric(g["series_number"], errors="coerce"))
        sort_cols = ["_sort_num"]
        if "series_description" in g.columns:
            sort_cols.append("series_description")
        g = g.sort_values(sort_cols, na_position="last")

    raw_entries: List[Tuple[pd.Series, Dict[str, Any], List[str], List[str], str]] = []
    excluded_safe: List[Dict[str, Any]] = []

    for raw_i, (_, row) in enumerate(g.iterrows(), start=1):
        item: Dict[str, Any] = {}
        for field in LLM_FIELDS:
            if field in row.index:
                val = _clean_value(row[field])
                if val is not None and val != "":
                    item[field] = val

        exclusions, warnings, orientation = candidate_precheck(row)
        item["derived_orientation"] = orientation
        item["precheck_warnings"] = warnings
        item["positive_dynamic_text"] = _has_dynamic_text(item)
        item["vendor_sequence_hint"] = _vendor_dce_sequence_hint(item)
        item["protocol_dynamic_hint"] = _protocol_dynamic_hint(item)
        item["temporal_multiphase"] = _is_multiphase_temporal(item)
        item["strong_dce_evidence"] = _has_strong_dce_evidence(item)
        raw_id = "R%02d" % raw_i

        if exclusions:
            excluded_safe.append({
                "raw_candidate_id": raw_id,
                "series_number": _clean_value(row.get("series_number")),
                "series_description": _clean_value(row.get("series_description")),
                "derived_orientation": orientation,
                "image_type": _clean_value(row.get("image_type")),
                "num_dicom_actual": _clean_value(row.get("num_dicom_actual")),
                "exclusion_reasons": exclusions,
            })
            continue
        raw_entries.append((row, item, exclusions, warnings, orientation))

    # Add exam-relative image-count signal before duplicate collapse.
    counts = []
    for _, item, _, _, _ in raw_entries:
        n = _to_float(item.get("num_dicom_effective")) or _to_float(item.get("num_dicom_actual")) or _to_float(item.get("num_dicom_verify"))
        if n is not None and n > 0:
            counts.append(n)
    median_count = float(pd.Series(counts).median()) if counts else 0.0

    grouped: Dict[Tuple[str, ...], List[Tuple[pd.Series, Dict[str, Any], List[str], List[str], str]]] = {}
    order: List[Tuple[str, ...]] = []
    for entry in raw_entries:
        fp = _duplicate_fingerprint(entry[1])
        if fp not in grouped:
            grouped[fp] = []
            order.append(fp)
        grouped[fp].append(entry)

    candidates: List[Dict[str, Any]] = []
    lookup: Dict[str, Dict[str, Any]] = {}
    duplicate_collapses: List[Dict[str, Any]] = []

    for i, fp in enumerate(order, start=1):
        entries = grouped[fp]
        # Prefer the copy with fewer missing DICOMs, then stable scan-id ordering.
        def rep_key(entry: Tuple[pd.Series, Dict[str, Any], List[str], List[str], str]) -> Tuple[float, str]:
            row = entry[0]
            miss = _to_float(row.get("num_missing"))
            return (miss if miss is not None else 0.0, str(row.get("scan_id", "")))

        entries = sorted(entries, key=rep_key)
        row, item, _, warnings, orientation = entries[0]
        cid = "C%02d" % i
        item = dict(item)
        item["candidate_id"] = cid
        item["duplicate_copy_count"] = len(entries)
        n = _to_float(item.get("num_dicom_effective")) or _to_float(item.get("num_dicom_actual")) or _to_float(item.get("num_dicom_verify")) or 0.0
        item["image_count_vs_exam_median"] = round(n / median_count, 2) if median_count > 0 else None
        candidates.append(item)

        dup_local = [_candidate_lookup_from_row(e[0]) for e in entries[1:]]
        lookup[cid] = _candidate_lookup_from_row(row)
        lookup[cid]["derived_orientation"] = orientation
        lookup[cid]["precheck_warnings"] = warnings
        lookup[cid]["duplicate_copy_count"] = len(entries)
        lookup[cid]["duplicate_equivalents"] = dup_local
        lookup[cid]["positive_dynamic_text"] = item.get("positive_dynamic_text", False)
        lookup[cid]["vendor_sequence_hint"] = item.get("vendor_sequence_hint", False)
        lookup[cid]["temporal_multiphase"] = item.get("temporal_multiphase", False)
        lookup[cid]["strong_dce_evidence"] = item.get("strong_dce_evidence", False)
        lookup[cid]["image_type"] = row.get("image_type")
        lookup[cid]["protocol_name"] = row.get("protocol_name")

        if len(entries) > 1:
            duplicate_collapses.append({
                "candidate_id": cid,
                "representative_scan_id": row.get("scan_id"),
                "duplicate_scan_ids": [e[0].get("scan_id") for e in entries[1:]],
                "series_description": row.get("series_description"),
            })

    canonical_group = find_deterministic_dce_group(candidates)
    precheck = {
        "num_available_mr_series": int(len(g)),
        "num_eligible_candidates": int(len(candidates)),
        "num_hard_excluded": int(len(excluded_safe)),
        "excluded_candidates": excluded_safe,
        "duplicate_collapses": duplicate_collapses,
        "canonical_pre_dynamic_group": (
            {
                "selected_candidate_ids": canonical_group["selected_candidate_ids"],
                "primary_candidate_id": canonical_group["primary_candidate_id"],
                "rule": canonical_group["deterministic_group_rule"],
            }
            if canonical_group is not None and canonical_group.get("deterministic_group_rule") == "PRE_PLUS_DYNAMIC" else None
        ),
        "canonical_dce_group": (
            {
                "selected_candidate_ids": canonical_group["selected_candidate_ids"],
                "primary_candidate_id": canonical_group["primary_candidate_id"],
                "rule": canonical_group["deterministic_group_rule"],
            }
            if canonical_group is not None else None
        ),
    }
    return candidates, lookup, precheck


def _is_pre_candidate(candidate: Dict[str, Any]) -> bool:
    """Return True for an explicit PRE/pre-contrast source candidate."""
    text = _dynamic_text(candidate)
    return bool(re.search(r"(?<![a-z0-9])pre(?:[-_ ]*contrast)?(?![a-z0-9])", text, flags=re.I))


def _dce_family_stem(candidate: Dict[str, Any]) -> str:
    """Normalize a DCE description so PRE and DYNAMIC companions share a family stem."""
    text = _norm_text(candidate.get("series_description"))
    # Remove phase words only; retain vendor/family terms such as VIBRANT/DISCO/VIBE.
    text = re.sub(r"(?<![a-z0-9])pre(?:[-_ ]*contrast)?(?![a-z0-9])", " ", text)
    text = re.sub(r"(?<![a-z0-9])post(?:[-_ ]*contrast)?(?![a-z0-9])", " ", text)
    text = re.sub(r"(?<![a-z0-9])dynamic(?![a-z0-9])", " ", text)
    text = re.sub(r"(?<![a-z0-9])dyn(?![a-z0-9])", " ", text)
    text = re.sub(r"(?<![a-z0-9])dce(?![a-z0-9])", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" _-+/")
    return text


def _numeric_close(a: Any, b: Any, rel_tol: float = 0.05, abs_tol: float = 1e-3) -> bool:
    av = _to_float(a)
    bv = _to_float(b)
    if av is None or bv is None:
        return True
    return math.isclose(av, bv, rel_tol=rel_tol, abs_tol=abs_tol)


def _list_close(a: Any, b: Any, rel_tol: float = 0.02, abs_tol: float = 1e-4) -> bool:
    av = _parse_numeric_list(a)
    bv = _parse_numeric_list(b)
    if av is None or bv is None:
        return True
    if len(av) != len(bv):
        return False
    return all(math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(av, bv))


def _pre_dynamic_geometry_compatible(pre: Dict[str, Any], dyn: Dict[str, Any]) -> bool:
    """Conservative geometry/protocol compatibility check for a split PRE + DYNAMIC pair."""
    if pre.get("derived_orientation") != "axial" or dyn.get("derived_orientation") != "axial":
        return False

    pre_type = _norm_text(pre.get("mr_acquisition_type"))
    dyn_type = _norm_text(dyn.get("mr_acquisition_type"))
    if pre_type and dyn_type and pre_type != dyn_type:
        return False

    pre_seq = _norm_text(pre.get("scanning_sequence"))
    dyn_seq = _norm_text(dyn.get("scanning_sequence"))
    if pre_seq and dyn_seq and pre_seq != dyn_seq:
        return False

    for key in ("rows", "columns"):
        a = _to_float(pre.get(key))
        b = _to_float(dyn.get(key))
        if a is not None and b is not None and int(round(a)) != int(round(b)):
            return False

    if not _numeric_close(pre.get("slice_thickness"), dyn.get("slice_thickness"), rel_tol=0.10, abs_tol=0.2):
        return False
    if not _list_close(pre.get("pixel_spacing"), dyn.get("pixel_spacing"), rel_tol=0.02, abs_tol=1e-3):
        return False

    # Keep sequence timing close when both are available. This helps avoid pairing a generic
    # pre-contrast T1 with a technically different dynamic acquisition.
    if not _numeric_close(pre.get("repetition_time"), dyn.get("repetition_time"), rel_tol=0.15, abs_tol=0.5):
        return False
    if not _numeric_close(pre.get("echo_time"), dyn.get("echo_time"), rel_tol=0.15, abs_tol=0.3):
        return False
    if not _numeric_close(pre.get("flip_angle"), dyn.get("flip_angle"), rel_tol=0.10, abs_tol=2.0):
        return False
    return True


def _candidate_image_count(candidate: Dict[str, Any]) -> float:
    return float(
        _to_float(candidate.get("num_dicom_effective"))
        or _to_float(candidate.get("num_dicom_actual"))
        or _to_float(candidate.get("num_dicom_verify"))
        or 0.0
    )


def _dixon_protocol_family(candidate: Dict[str, Any]) -> str:
    text = _norm_text(candidate.get("protocol_name"))
    text = re.sub(r"(?<![a-z0-9])pre(?![a-z0-9])", " ", text)
    text = re.sub(r"(?<![a-z0-9])post(?![a-z0-9])", " ", text)
    return re.sub(r"\s+", " ", text).strip(" _-+/")


def _dixon_group_candidate_ok(candidate: Dict[str, Any]) -> bool:
    if candidate.get("derived_orientation") != "axial":
        return False
    warnings = set(candidate.get("precheck_warnings") or [])
    if warnings.intersection({"PARTIAL_DICOM_SERIES", "ORIENTATION_UNKNOWN", "DERIVED_IMAGE"}):
        return False
    return bool(_is_dixon_water_dynamic(candidate))


def find_canonical_dixon_water_phase_group(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Detect DCE stored as separate DIXON WATER series for successive phases.

    This covers vendor layouts such as:
      AX DYNAMIC DIXON_W (acq 1), ... (acq 5)
    and:
      PRE, POST 1, ..., POST 5 with a shared dynamic-DIXON protocol.

    FAT/OPP/IN and subtraction companions are deliberately not included.
    """
    water = [c for c in candidates if _dixon_group_candidate_ok(c)]
    if len(water) < 3:
        return None

    # A canonical group must belong to one protocol family.
    families = {_dixon_protocol_family(c) for c in water if _dixon_protocol_family(c)}
    if len(families) != 1:
        return None

    numbered: List[Tuple[float, Dict[str, Any]]] = []
    for c in water:
        a = _to_float(c.get("acquisition_number"))
        if a is None:
            return None
        numbered.append((a, c))

    # Exactly one WATER source series per acquisition phase.
    acq_nums = [x[0] for x in numbered]
    if len(set(acq_nums)) != len(acq_nums) or len(set(acq_nums)) < 3:
        return None

    base = numbered[0][1]
    if any(not _pre_dynamic_geometry_compatible(base, c) for _, c in numbered[1:]):
        return None

    counts = [_candidate_image_count(c) for _, c in numbered]
    positive_counts = [x for x in counts if x > 0]
    if len(positive_counts) != len(numbered):
        return None
    # Split phase volumes should have approximately the same slice/image count.
    if max(positive_counts) > 1.15 * min(positive_counts):
        return None

    numbered.sort(key=lambda x: (x[0], _to_float(x[1].get("series_number")) or 1e12))
    selected = [c for _, c in numbered]
    selected_ids = [c["candidate_id"] for c in selected]
    primary = selected[-1]
    return {
        "selected_candidate_ids": selected_ids,
        "primary_candidate_id": primary["candidate_id"],
        "target_type": "series_group",
        "confidence": "high",
        "manual_review": False,
        "alternative_candidate_ids": [],
        "rationale": (
            "Deterministic DIXON WATER phase rule: multiple geometry-compatible axial WATER "
            "source series with unique acquisition numbers form the split DCE time series; "
            "FAT/other Dixon components are excluded."
        ),
        "deterministic_group_rule": "DIXON_WATER_PHASES",
        "group_override_applied": True,
    }


def _explicit_phase_number(candidate: Dict[str, Any]) -> Optional[int]:
    text = str(candidate.get("series_description", "") or "")
    m = re.search(r"(?i)(?:^|[\\/_ -])ph(?:ase)?\s*0*(\d+)(?:$|[\\/_ -])", text)
    if m is None:
        # Also support compact forms such as "Ph1/ax dynamic".
        m = re.search(r"(?i)\bph\s*0*(\d+)\b", text)
    return int(m.group(1)) if m else None


def _duke_ordinal_pass_number(candidate: Dict[str, Any]) -> Optional[int]:
    """Return 1,2,3,... for Duke-style ``ax dyn 1st/2nd/3rd pass`` source series."""
    text = str(candidate.get("series_description", "") or "")
    # Keep this intentionally narrow so intervention series such as
    # ``ax dyn clip placement`` / ``needle placement`` are not grouped.
    patterns = [
        (1, r"(?i)\b1(?:st)?\s*pass\b"),
        (2, r"(?i)\b2(?:nd)?\s*pass\b"),
        (3, r"(?i)\b3(?:rd)?\s*pass\b"),
        (4, r"(?i)\b4(?:th)?\s*pass\b"),
        (5, r"(?i)\b5(?:th)?\s*pass\b"),
        (6, r"(?i)\b6(?:th)?\s*pass\b"),
    ]
    for n, pat in patterns:
        if re.search(pat, text):
            return n
    return None


def find_duke_pre_ordinal_pass_group(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Detect Duke DCE stored as PRE + ordinal post-contrast pass series.

    Typical Duke source layout::

        ax dyn pre
        ax dyn 1st pass
        ax dyn 2nd pass
        ax dyn 3rd pass

    A small number of Duke studies contain repeated PRE/first-pass attempts before
    the final usable acquisition.  The rule therefore identifies a unique *latest
    valid episode*: pass numbers must be contiguous from 1, geometry and local image
    counts must match, SeriesNumber must increase, and no new PRE may appear between
    the chosen first and last pass.  This lets an aborted earlier PRE/first-pass pair
    be ignored without hard-coding SeriesNumber values.  Missing pass 1 or multiple
    equally valid episodes remain manual.
    """
    source: List[Dict[str, Any]] = []
    for c in candidates:
        if c.get("derived_orientation") != "axial":
            continue
        if not _is_original_primary(c):
            continue
        warnings = set(c.get("precheck_warnings") or [])
        if warnings.intersection({"PARTIAL_DICOM_SERIES", "ORIENTATION_UNKNOWN", "DERIVED_IMAGE"}):
            continue
        if not _has_explicit_dynamic_text(c):
            continue
        desc = str(c.get("series_description", "") or "")
        if re.search(r"(?i)\b(?:clip|needle)\s+placement\b", desc):
            continue
        source.append(c)

    pres: List[Dict[str, Any]] = []
    pass_by_num: Dict[int, List[Dict[str, Any]]] = {}
    for c in source:
        desc = str(c.get("series_description", "") or "")
        pn = _duke_ordinal_pass_number(c)
        if pn is not None:
            pass_by_num.setdefault(pn, []).append(c)
            continue
        if re.search(r"(?i)\bax\s+dyn(?:amic)?\s+pre\b", desc):
            pres.append(c)

    if not pres or 1 not in pass_by_num:
        return None
    max_contig = 0
    while (max_contig + 1) in pass_by_num:
        max_contig += 1
    if max_contig < 2:
        return None
    # If later numbered passes exist after a gap, the available acquisition is
    # incomplete/ambiguous and should not be auto-grouped.
    if any(n > max_contig for n in pass_by_num):
        return None

    def sn(c: Dict[str, Any]) -> Optional[float]:
        return _to_float(c.get("series_number"))

    episodes: List[List[Dict[str, Any]]] = []
    for p1 in pass_by_num[1]:
        p1_sn = sn(p1)
        if p1_sn is None:
            continue
        pre_opts = [p for p in pres if sn(p) is not None and float(sn(p)) < p1_sn]
        if not pre_opts:
            continue
        pre = max(pre_opts, key=lambda c: float(sn(c)))

        chosen = [pre, p1]
        last_sn = p1_sn
        ok = True
        for n in range(2, max_contig + 1):
            opts = [c for c in pass_by_num[n] if sn(c) is not None and float(sn(c)) > last_sn]
            if not opts:
                ok = False
                break
            # Choose the earliest next ordinal pass after the previous one.
            nxt = min(opts, key=lambda c: float(sn(c)))
            chosen.append(nxt)
            last_sn = float(sn(nxt))
        if not ok:
            continue

        # A new PRE between pass1 and the final pass marks a restarted acquisition;
        # the earlier episode is not the complete source DCE sequence.
        if any(sn(p) is not None and p1_sn < float(sn(p)) < last_sn for p in pres):
            continue
        if any(not _pre_dynamic_geometry_compatible(pre, c) for c in chosen[1:]):
            continue
        counts = [_candidate_image_count(c) for c in chosen]
        if any(n <= 0 for n in counts) or max(counts) > 1.15 * min(counts):
            continue
        episodes.append(chosen)

    if not episodes:
        return None
    # Keep only the latest valid episode. If two candidates begin at the exact same
    # SeriesNumber, that is genuinely ambiguous and remains manual.
    episodes.sort(key=lambda ep: float(sn(ep[1]) or -1))
    latest_start = sn(episodes[-1][1])
    latest = [ep for ep in episodes if sn(ep[1]) == latest_start]
    if len(latest) != 1:
        return None
    selected = latest[0]

    return {
        "selected_candidate_ids": [c["candidate_id"] for c in selected],
        "primary_candidate_id": selected[0]["candidate_id"],
        "target_type": "series_group",
        "confidence": "high",
        "manual_review": False,
        "alternative_candidate_ids": [],
        "rationale": (
            "Deterministic Duke split-DCE rule: one axial ORIGINAL/PRIMARY PRE volume "
            "followed by contiguous geometry-compatible ordinal post-contrast pass volumes "
            "forms the complete source DCE acquisition; restarted earlier attempts and "
            "subtraction/MIP companions are excluded."
        ),
        "deterministic_group_rule": "DUKE_PRE_PLUS_ORDINAL_PASSES",
        "group_override_applied": True,
    }


def find_canonical_phase_split_group(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Detect a source DCE acquisition stored as one base volume plus Ph1..PhN series.

    This rule is vendor-neutral and intentionally conservative. It requires a unique
    non-phase dynamic base, at least two contiguous phase-labeled source series,
    compatible acquisition geometry, similar local image counts, and phase/TPI
    consistency when TemporalPositionIdentifier is present.
    """
    source = []
    for c in candidates:
        if c.get("derived_orientation") != "axial":
            continue
        if not _is_original_primary(c):
            continue
        warnings = set(c.get("precheck_warnings") or [])
        if warnings.intersection({"PARTIAL_DICOM_SERIES", "ORIENTATION_UNKNOWN", "DERIVED_IMAGE"}):
            continue
        if not _has_dynamic_text(c):
            continue
        source.append(c)

    phase = []
    for c in source:
        pn = _explicit_phase_number(c)
        if pn is None:
            continue
        tpi = _to_float(c.get("temporal_position_identifier"))
        if tpi is not None and int(round(tpi)) != pn:
            return None
        phase.append((pn, c))

    if len(phase) < 2:
        return None
    nums = sorted(pn for pn, _ in phase)
    if len(nums) != len(set(nums)) or nums != list(range(1, max(nums) + 1)):
        return None

    phase_candidates = [c for _, c in phase]
    bases = [c for c in source if _explicit_phase_number(c) is None]
    compatible_bases = []
    for base in bases:
        if all(_pre_dynamic_geometry_compatible(base, c) for c in phase_candidates):
            compatible_bases.append(base)
    if not compatible_bases:
        return None
    if len(compatible_bases) == 1:
        base = compatible_bases[0]
    else:
        # Some external exports retain an earlier base/repeat series before the
        # actual split-phase acquisition.  When SeriesNumber is available, select
        # the unique nearest compatible base immediately preceding Ph1.
        phase1 = next((c for pn, c in phase if pn == 1), None)
        phase1_sn = _to_float(phase1.get("series_number")) if phase1 is not None else None
        preceding = [
            c for c in compatible_bases
            if phase1_sn is not None and _to_float(c.get("series_number")) is not None
            and float(_to_float(c.get("series_number"))) < float(phase1_sn)
        ]
        if not preceding:
            return None
        preceding.sort(key=lambda c: float(_to_float(c.get("series_number")) or -1))
        best_sn = _to_float(preceding[-1].get("series_number"))
        best = [c for c in preceding if _to_float(c.get("series_number")) == best_sn]
        if len(best) != 1:
            return None
        base = best[0]

    members = [base] + phase_candidates
    counts = [_candidate_image_count(c) for c in members]
    if any(n <= 0 for n in counts):
        return None
    if max(counts) > 1.15 * min(counts):
        return None

    # Series numbering is supporting consistency evidence when present.
    base_sn = _to_float(base.get("series_number"))
    phase_sns = [_to_float(c.get("series_number")) for c in phase_candidates]
    if base_sn is not None and all(x is not None for x in phase_sns):
        if not all(base_sn < x for x in phase_sns if x is not None):
            return None

    phase.sort(key=lambda x: x[0])
    selected = [base] + [c for _, c in phase]
    return {
        "selected_candidate_ids": [c["candidate_id"] for c in selected],
        "primary_candidate_id": base["candidate_id"],
        "target_type": "series_group",
        "confidence": "high",
        "manual_review": False,
        "alternative_candidate_ids": [],
        "rationale": (
            "Deterministic split-phase DCE rule: one geometry-compatible axial source base volume "
            "followed by contiguous Ph1..PhN source volumes forms the complete DCE acquisition."
        ),
        "deterministic_group_rule": "BASE_PLUS_NUMBERED_PHASES",
        "group_override_applied": True,
    }


def find_canonical_dixon_water_pre_dynamic_pair(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Detect a DIXON WATER PRE volume plus one larger multiphase DYNAMIC WATER series."""
    water = [c for c in candidates if _dixon_group_candidate_ok(c)]
    pre = [c for c in water if _is_pre_candidate(c)]
    dyn = [c for c in water if not _is_pre_candidate(c)]
    if len(pre) != 1:
        return None

    p = pre[0]
    p_family = _dixon_protocol_family(p)
    eligible: List[Dict[str, Any]] = []
    p_n = _candidate_image_count(p)
    for d in dyn:
        if p_family and _dixon_protocol_family(d) != p_family:
            continue
        if not _pre_dynamic_geometry_compatible(p, d):
            continue
        d_n = _candidate_image_count(d)
        if not (_is_multiphase_temporal(d) or (p_n > 0 and d_n >= 2.0 * p_n)):
            continue
        eligible.append(d)

    if len(eligible) != 1:
        return None
    d = eligible[0]
    return {
        "selected_candidate_ids": [p["candidate_id"], d["candidate_id"]],
        "primary_candidate_id": d["candidate_id"],
        "target_type": "series_group",
        "confidence": "high",
        "manual_review": False,
        "alternative_candidate_ids": [],
        "rationale": (
            "Deterministic DIXON WATER PRE + DYNAMIC rule: the axial WATER PRE source and its "
            "geometry-compatible larger/multiphase WATER dynamic companion form the complete DCE acquisition."
        ),
        "deterministic_group_rule": "DIXON_WATER_PRE_PLUS_DYNAMIC",
        "group_override_applied": True,
    }


def find_canonical_pre_dynamic_group(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Find exactly one clear split axial PRE + DYNAMIC source pair.

    This is intentionally narrow. It only fires when:
    - one candidate explicitly contains PRE/pre-contrast terminology;
    - one distinct candidate contains DCE/dynamic terminology;
    - their normalized SeriesDescription family is identical;
    - geometry/acquisition parameters are compatible;
    - neither member has partial/count-mismatch/orientation warnings;
    - the DYNAMIC member is multiphase or has more images than PRE.
    """
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pre in candidates:
        if not _is_pre_candidate(pre):
            continue
        pre_stem = _dce_family_stem(pre)
        if not pre_stem:
            continue
        pre_warn = set(pre.get("precheck_warnings") or [])
        if pre_warn.intersection({"PARTIAL_DICOM_SERIES", "ORIENTATION_UNKNOWN"}):
            continue

        for dyn in candidates:
            if dyn["candidate_id"] == pre["candidate_id"]:
                continue
            if _is_pre_candidate(dyn) or not _has_strong_dce_evidence(dyn):
                continue
            if _dce_family_stem(dyn) != pre_stem:
                continue
            dyn_warn = set(dyn.get("precheck_warnings") or [])
            if dyn_warn.intersection({"PARTIAL_DICOM_SERIES", "ORIENTATION_UNKNOWN"}):
                continue
            if not _pre_dynamic_geometry_compatible(pre, dyn):
                continue

            pre_n = _to_float(pre.get("num_dicom_effective")) or _to_float(pre.get("num_dicom_actual")) or _to_float(pre.get("num_dicom_verify")) or 0.0
            dyn_n = _to_float(dyn.get("num_dicom_effective")) or _to_float(dyn.get("num_dicom_actual")) or _to_float(dyn.get("num_dicom_verify")) or 0.0
            if not (_is_multiphase_temporal(dyn) or (pre_n > 0 and dyn_n > pre_n)):
                continue
            pairs.append((pre, dyn))

    # Ambiguous multiple pairings are not auto-grouped.
    if len(pairs) != 1:
        return None

    pre, dyn = pairs[0]
    return {
        "selected_candidate_ids": [pre["candidate_id"], dyn["candidate_id"]],
        "primary_candidate_id": dyn["candidate_id"],
        "target_type": "series_group",
        "confidence": "high",
        "manual_review": False,
        "alternative_candidate_ids": [],
        "rationale": (
            "Deterministic PRE + DYNAMIC rule: a unique axial PRE source series and a "
            "geometry-compatible multiphase DYNAMIC companion form the complete DCE acquisition."
        ),
        "deterministic_group_rule": "PRE_PLUS_DYNAMIC",
        "group_override_applied": True,
    }


def find_deterministic_dce_group(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return a narrow, deterministic series group when one acquisition structure is unambiguous."""
    for fn in (
        find_canonical_dixon_water_phase_group,
        find_canonical_dixon_water_pre_dynamic_pair,
        find_canonical_pre_dynamic_group,
    ):
        out = fn(candidates)
        if out is not None:
            return out
    return None


def _heuristic_score(candidate: Dict[str, Any], median_n: float) -> float:
    score = 0.0
    if candidate.get("derived_orientation") == "axial":
        score += 4.0
    elif candidate.get("derived_orientation") == "unknown":
        score -= 1.0

    if _has_dynamic_text(candidate):
        score += 4.0
    elif _protocol_dynamic_hint(candidate):
        # ProtocolName can be shared across several series, so it is only a weak hint.
        score += 1.0
    if _is_multiphase_temporal(candidate):
        score += 3.0
    if str(candidate.get("mr_acquisition_type", "")).upper() == "3D":
        score += 1.5
    if _is_original_primary(candidate):
        score += 1.5
    if _is_dixon_water_dynamic(candidate):
        score += 1.0

    if _is_dixon_fat_dynamic(candidate):
        score -= 2.0
    elif _vendor_dce_sequence_hint(candidate) and not _has_strong_dce_evidence(candidate):
        # Sequence-family name alone is supporting evidence, not enough for eligibility.
        score += 0.25

    contrast = _norm_text(candidate.get("contrast_bolus_agent"))
    if contrast and contrast not in {"no", "none", "0", "false"}:
        score += 0.5

    try:
        n = float(candidate.get("num_dicom_effective") or candidate.get("num_dicom_actual") or candidate.get("num_dicom_verify") or 0)
        if median_n > 0 and n >= 3.0 * median_n:
            score += 2.0
        elif median_n > 0 and n >= 1.5 * median_n:
            score += 1.0
    except Exception:
        pass

    warnings = set(candidate.get("precheck_warnings") or [])
    if "PARTIAL_DICOM_SERIES" in warnings:
        score -= 1.0
    if "DERIVED_IMAGE" in warnings and "DIXON_WATER_DERIVED_ALLOWED" not in warnings:
        score -= 1.0
    return score


def heuristic_selection(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Transparent metadata baseline after the same hard candidate filters."""
    canonical_group = find_deterministic_dce_group(candidates)
    if canonical_group is not None:
        out = dict(canonical_group)
        out["heuristic_ranking"] = []
        out["rationale"] = "Transparent deterministic DCE metadata-group baseline."
        return out

    counts = []
    for c in candidates:
        try:
            counts.append(float(c.get("num_dicom_effective") or c.get("num_dicom_actual") or c.get("num_dicom_verify") or 0))
        except Exception:
            pass
    median_n = float(pd.Series(counts).median()) if counts else 0.0
    scored = [(c["candidate_id"], _heuristic_score(c, median_n)) for c in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Require actual DCE evidence, not merely axial/3D/original status.
    eligible_by_evidence = {
        c["candidate_id"]: bool(_has_strong_dce_evidence(c))
        for c in candidates
    }
    scored_with_evidence = [x for x in scored if eligible_by_evidence.get(x[0], False)]
    if not scored_with_evidence or scored_with_evidence[0][1] <= 0:
        return {
            "selected_candidate_ids": [], "primary_candidate_id": "NONE",
            "target_type": "no_target_found", "confidence": "low",
            "manual_review": True, "alternative_candidate_ids": [],
            "rationale": "No eligible axial candidate had sufficient explicit dynamic/temporal evidence.",
            "heuristic_ranking": scored,
        }

    top = scored_with_evidence[0]
    second_score = scored_with_evidence[1][1] if len(scored_with_evidence) > 1 else -999
    margin = top[1] - second_score
    conf = "high" if top[1] >= 8 and margin >= 2 else ("medium" if margin >= 1 else "low")
    return {
        "selected_candidate_ids": [top[0]],
        "primary_candidate_id": top[0],
        "target_type": "single_series",
        "confidence": conf,
        "manual_review": conf == "low",
        "alternative_candidate_ids": [x[0] for x in scored_with_evidence[1:3] if x[1] > 0],
        "rationale": "Transparent guardrail-aware metadata baseline.",
        "heuristic_ranking": scored,
    }


def _clear_canonical_group(selected: List[Dict[str, Any]]) -> bool:
    """Accept without automatic review only a deterministic group reproduced from selected members."""
    if len(selected) < 2:
        return False
    canonical = find_deterministic_dce_group(selected)
    if canonical is None:
        return False
    return set(canonical.get("selected_candidate_ids", [])) == {c.get("candidate_id") for c in selected}


def apply_safety_review(
    selection: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    heuristic: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Calibrate LLM output using deterministic post-selection safety rules."""
    out = dict(selection)
    cdict = {c["candidate_id"]: c for c in candidates}
    selected_ids = out.get("selected_candidate_ids", [])
    selected = [cdict[x] for x in selected_ids if x in cdict]
    primary_id = out.get("primary_candidate_id", "NONE")
    primary = cdict.get(primary_id)
    review_reasons: List[str] = []

    if not selected or primary is None:
        out["manual_review"] = True
        out["confidence"] = "low"
        review_reasons.append("NO_RELIABLE_TARGET")
    else:
        # Although non-axial series should have been filtered, retain this post-check.
        if primary.get("derived_orientation") != "axial":
            review_reasons.append("PRIMARY_NOT_CONFIRMED_AXIAL")

        deterministic_rule = str(out.get("deterministic_group_rule", "") or "")

        # High-confidence auto-acceptance needs explicit dynamic/multiphase evidence.
        # A deterministic multi-series rule can establish this at the group level.
        if not deterministic_rule and not _has_strong_dce_evidence(primary):
            if _vendor_dce_sequence_hint(primary):
                review_reasons.append("PRIMARY_VENDOR_SEQUENCE_ONLY_NO_MULTIPHASE_EVIDENCE")
            else:
                review_reasons.append("PRIMARY_LACKS_EXPLICIT_DCE_EVIDENCE")

        p_warnings = set(primary.get("precheck_warnings") or [])
        if "PARTIAL_DICOM_SERIES" in p_warnings:
            review_reasons.append("PRIMARY_PARTIAL_DICOM_SERIES")
        if "ORIENTATION_UNKNOWN" in p_warnings:
            review_reasons.append("PRIMARY_ORIENTATION_UNKNOWN")
        if "DERIVED_IMAGE" in p_warnings and "DIXON_WATER_DERIVED_ALLOWED" not in p_warnings:
            review_reasons.append("PRIMARY_NONCANONICAL_DERIVED_IMAGE")

        # Never auto-accept a FAT Dixon component when a matching WATER dynamic candidate exists.
        if _is_dixon_fat_dynamic(primary) or "DIXON_FAT_DYNAMIC_LOWER_PRIORITY" in p_warnings:
            if any(_is_dixon_water_dynamic(c) for c in candidates if c["candidate_id"] != primary_id):
                review_reasons.append("FAT_DIXON_SELECTED_WHEN_WATER_AVAILABLE")

        if len(selected) > 1:
            if deterministic_rule == "BASE_PLUS_NUMBERED_PHASES":
                if find_canonical_phase_split_group(selected) is None:
                    review_reasons.append("NONCANONICAL_SERIES_GROUP")
            elif deterministic_rule == "DUKE_PRE_PLUS_ORDINAL_PASSES":
                if find_duke_pre_ordinal_pass_group(selected) is None:
                    review_reasons.append("NONCANONICAL_SERIES_GROUP")
            elif not _clear_canonical_group(selected):
                review_reasons.append("NONCANONICAL_SERIES_GROUP")

    if heuristic is not None:
        h_primary = heuristic.get("primary_candidate_id", "NONE")
        l_primary = out.get("primary_candidate_id", "NONE")
        out["heuristic_primary_candidate_id"] = h_primary
        out["llm_heuristic_agree"] = bool(h_primary == l_primary and h_primary != "NONE")
        # IMPORTANT revision: NONE-vs-selected is also disagreement.
        if h_primary != l_primary:
            review_reasons.append("LLM_HEURISTIC_DISAGREEMENT")
    else:
        out["llm_heuristic_agree"] = None

    if review_reasons:
        out["manual_review"] = True
        if out.get("confidence") == "high":
            out["confidence"] = "medium"
        if "NO_RELIABLE_TARGET" in review_reasons:
            out["confidence"] = "low"
    out["review_reasons"] = list(dict.fromkeys(review_reasons))
    return out


def _map_selection(selection: Dict[str, Any], lookup: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    selected_ids = selection.get("selected_candidate_ids", [])
    selected_local = [lookup[x] for x in selected_ids if x in lookup]
    primary_id = selection.get("primary_candidate_id", "NONE")
    primary = lookup.get(primary_id, {})
    alternatives = [lookup[x] for x in selection.get("alternative_candidate_ids", []) if x in lookup]

    duplicate_equivalents: List[Dict[str, Any]] = []
    for x in selected_ids:
        if x in lookup:
            duplicate_equivalents.extend(lookup[x].get("duplicate_equivalents", []))

    return {
        "selected_series_instance_uids": ";".join(str(x.get("series_instance_uid", "")) for x in selected_local),
        "selected_series_numbers": ";".join(str(x.get("series_number", "")) for x in selected_local),
        "selected_series_descriptions": " | ".join(str(x.get("series_description", "")) for x in selected_local),
        "selected_scan_ids": ";".join(str(x.get("scan_id", "")) for x in selected_local),
        "selected_dicom_folders": " | ".join(str(x.get("dicom_folder", "")) for x in selected_local),
        "primary_series_instance_uid": primary.get("series_instance_uid"),
        "primary_series_number": primary.get("series_number"),
        "primary_series_description": primary.get("series_description"),
        "primary_scan_id": primary.get("scan_id"),
        "primary_dicom_folder": primary.get("dicom_folder"),
        "primary_num_dicom_actual": primary.get("num_dicom_actual"),
        "primary_derived_orientation": primary.get("derived_orientation"),
        "primary_precheck_warnings": json.dumps(primary.get("precheck_warnings", []), ensure_ascii=False),
        "primary_duplicate_copy_count": primary.get("duplicate_copy_count"),
        "alternative_series_local": alternatives,
        "selected_duplicate_equivalents": duplicate_equivalents,
    }
