"""Local Hugging Face selection of the original axial DCE breast MRI source acquisition.

This module contains the exact prompt and selection behavior used for the validated
full-cohort LLM pass. Candidates are prefiltered using DICOM metadata, the local
Qwen model returns a constrained JSON decision, and uncertain cases can abstain.
No external API is called.
"""
from __future__ import annotations

import ast
import gc
from importlib.resources import files
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids
from tqdm import tqdm

from dce_curation.inventory.config import LLM_FIELDS


# The archived initial pass treats these vendor names as positive metadata hints.
# The subsequent deterministic policy uses a separate, narrower explicit-term list.
POSITIVE_DYNAMIC_TERMS = (
    "dynamic", " dyn", "dyn ", "dce", "vibrant", "disco", "vibe", "twist", "thrive",
)

PROMPT_VERSION = "local_qwen_dce_v41_current_local_truth"

SYSTEM_PROMPT = files("dce_curation.prompts").joinpath("qwen-v41-system.txt").read_text(encoding="utf-8")


LOCALIZER_TERMS = ("localizer", "locator", "scout", "survey", "3 plane loc", "3pl loc")
T2_TERMS = (" t2", "t2 ", "stir")
DIFFUSION_TERMS = ("dwi", "diffusion", " adc", "adc ", "apparent diffusion", "dti")
SUBTRACTION_TERMS = ("subtraction", "subtract", "sub_", " sub ")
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


def _has_dynamic_text(item: Dict[str, Any]) -> bool:
    """Strong textual evidence: DCE terminology in the series description/sequence itself."""
    text = " " + _dynamic_text(item) + " "
    return any(term in text for term in POSITIVE_DYNAMIC_TERMS)


def _protocol_dynamic_hint(item: Dict[str, Any]) -> bool:
    """Weaker hint only; protocol names can be shared by non-DCE series in the exam."""
    text = " " + _norm_text(item.get("protocol_name")) + " "
    return any(term in text for term in POSITIVE_DYNAMIC_TERMS)


def _is_multiphase_temporal(item: Dict[str, Any]) -> bool:
    n = _to_float(item.get("number_of_temporal_positions"))
    return bool(n is not None and n >= 2)


def _is_original_primary(item: Dict[str, Any]) -> bool:
    t = _norm_text(item.get("image_type"))
    return "original" in t and "primary" in t


def _is_dixon_water_dynamic(item: Dict[str, Any]) -> bool:
    t = _norm_text(item.get("image_type"))
    desc = _dynamic_text(item)
    return "dixon" in t and "water" in t and _has_dynamic_text(item) and "fat" not in desc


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
    if _contains_any(series_text, SUBTRACTION_TERMS) or "subtract" in image_type:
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

    if "dixon" in image_type and "fat" in image_type and any(term in series_text for term in POSITIVE_DYNAMIC_TERMS):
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
        item["protocol_dynamic_hint"] = _protocol_dynamic_hint(item)
        item["temporal_multiphase"] = _is_multiphase_temporal(item)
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
        lookup[cid]["temporal_multiphase"] = item.get("temporal_multiphase", False)
        lookup[cid]["image_type"] = row.get("image_type")
        lookup[cid]["protocol_name"] = row.get("protocol_name")

        if len(entries) > 1:
            duplicate_collapses.append({
                "candidate_id": cid,
                "representative_scan_id": row.get("scan_id"),
                "duplicate_scan_ids": [e[0].get("scan_id") for e in entries[1:]],
                "series_description": row.get("series_description"),
            })

    canonical_group = find_canonical_pre_dynamic_group(candidates)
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
            if canonical_group is not None else None
        ),
    }
    return candidates, lookup, precheck


def make_user_prompt(candidates: List[Dict[str, Any]]) -> str:
    return (
        "All candidates below belong to the same breast MRI examination and already passed hard safety filters. "
        "Identify the original AXIAL DCE source acquisition. If no candidate provides adequate DCE evidence, return no_target_found.\n\n"
        + json.dumps(candidates, ensure_ascii=False, indent=2)
    )


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object even if the model accidentally adds surrounding text."""
    cleaned = _strip_code_fence(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("No valid JSON object found in model output.")


def normalize_selection(raw: Dict[str, Any], valid_ids: List[str]) -> Dict[str, Any]:
    valid = set(valid_ids)
    selected = raw.get("selected_candidate_ids", [])
    if isinstance(selected, str):
        selected = [selected]
    selected = [str(x) for x in selected if str(x) in valid]

    alternatives = raw.get("alternative_candidate_ids", [])
    if isinstance(alternatives, str):
        alternatives = [alternatives]
    alternatives = [str(x) for x in alternatives if str(x) in valid and str(x) not in selected]

    primary = str(raw.get("primary_candidate_id", "") or "")
    if primary not in valid:
        primary = selected[0] if selected else "NONE"
    if primary != "NONE" and primary not in selected:
        selected = [primary] + selected

    target_type = str(raw.get("target_type", "single_series"))
    if target_type not in {"single_series", "series_group", "no_target_found"}:
        target_type = "single_series" if selected else "no_target_found"

    confidence = str(raw.get("confidence", "low")).lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"

    manual_review = bool(raw.get("manual_review", False))
    rationale = str(raw.get("rationale", "")).strip()

    if not selected:
        primary = "NONE"
        target_type = "no_target_found"
        confidence = "low"
        manual_review = True
    elif target_type == "no_target_found":
        target_type = "series_group" if len(selected) > 1 else "single_series"
    if len(selected) > 1:
        target_type = "series_group"

    return {
        "selected_candidate_ids": selected,
        "primary_candidate_id": primary,
        "target_type": target_type,
        "confidence": confidence,
        "manual_review": manual_review,
        "alternative_candidate_ids": alternatives,
        "rationale": rationale,
    }


def _exam_key(row: pd.Series) -> str:
    explicit = row.get("exam_key")
    if pd.notna(explicit) and str(explicit).strip():
        return str(explicit)
    study = row.get("study_instance_uid")
    if pd.notna(study) and str(study).strip():
        return "%s|%s" % (row.get("session", ""), study)
    return str(row.get("session", ""))


def _append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_completed(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("exam_key"):
                    done.add(obj["exam_key"])
            except Exception:
                continue
    return done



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
            if _is_pre_candidate(dyn) or not _has_dynamic_text(dyn):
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


def enforce_canonical_pre_dynamic_group(
    selection: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Override an LLM single-series answer only when the canonical split pair is unambiguous."""
    canonical = find_canonical_pre_dynamic_group(candidates)
    if canonical is None:
        out = dict(selection)
        out.setdefault("deterministic_group_rule", "")
        out.setdefault("group_override_applied", False)
        return out

    out = dict(selection)
    # Preserve the raw model's choice in explicit audit fields before deterministic correction.
    out["llm_selected_before_group_rule"] = list(out.get("selected_candidate_ids", []))
    out["llm_primary_before_group_rule"] = out.get("primary_candidate_id", "NONE")
    out.update(canonical)
    return out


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

    image_type = _norm_text(candidate.get("image_type"))
    if "dixon" in image_type and "fat" in image_type:
        score -= 1.0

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
    canonical_group = find_canonical_pre_dynamic_group(candidates)
    if canonical_group is not None:
        out = dict(canonical_group)
        out["heuristic_ranking"] = []
        out["rationale"] = "Transparent deterministic PRE + DYNAMIC metadata baseline."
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
        c["candidate_id"]: bool(_has_dynamic_text(c) or _is_multiphase_temporal(c))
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


def _clear_pre_dynamic_group(selected: List[Dict[str, Any]]) -> bool:
    """Accept without automatic review only a simple complementary PRE + DYNAMIC group."""
    if len(selected) != 2:
        return False
    canonical = find_canonical_pre_dynamic_group(selected)
    return canonical is not None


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

        # High-confidence auto-acceptance needs explicit dynamic or temporal evidence.
        if not (_has_dynamic_text(primary) or _is_multiphase_temporal(primary)):
            review_reasons.append("PRIMARY_LACKS_EXPLICIT_DCE_EVIDENCE")

        p_warnings = set(primary.get("precheck_warnings") or [])
        if "PARTIAL_DICOM_SERIES" in p_warnings:
            review_reasons.append("PRIMARY_PARTIAL_DICOM_SERIES")
        if "ORIENTATION_UNKNOWN" in p_warnings:
            review_reasons.append("PRIMARY_ORIENTATION_UNKNOWN")
        if "DIXON_FAT_DYNAMIC_LOWER_PRIORITY" in p_warnings:
            # If a WATER dynamic candidate exists, FAT selection deserves review.
            if any(_is_dixon_water_dynamic(c) for c in candidates if c["candidate_id"] != primary_id):
                review_reasons.append("FAT_DIXON_SELECTED_WHEN_WATER_AVAILABLE")

        if len(selected) > 1 and not _clear_pre_dynamic_group(selected):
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


class LocalTransformersSelector:
    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "auto",
        max_new_tokens: int = 320,
        local_files_only: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local LLM packages are missing. Activate the project venv and install requirements."
            ) from exc

        self.torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.model_path = str(model_path)

        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be one of: auto, cuda, cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False.")

        use_cuda = torch.cuda.is_available() if device == "auto" else (device == "cuda")
        dtype = torch.float16 if use_cuda else torch.float32

        print("Loading local model: %s" % self.model_path)
        print("  CUDA available: %s" % torch.cuda.is_available())
        if torch.cuda.is_available():
            print("  GPU: %s" % torch.cuda.get_device_name(0))
            try:
                gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                print("  GPU memory: %.1f GB" % gb)
            except Exception:
                pass
        print("  Inference dtype: %s" % dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=local_files_only,
            use_fast=True,
        )
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "local_files_only": local_files_only,
        }
        if use_cuda:
            load_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        if not use_cuda:
            self.model.to("cpu")
        self.model.eval()

        # Qwen's bundled generation_config contains sampling parameters. We use greedy,
        # deterministic generation, so clear them once to avoid repetitive warnings.
        try:
            self.model.generation_config.do_sample = False
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        except Exception:
            pass

    def _input_device(self):
        try:
            return self.model.device
        except Exception:
            for p in self.model.parameters():
                if p.device.type != "meta":
                    return p.device
            return self.torch.device("cpu")

    def select(self, candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(candidates)},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        device = self._input_device()
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = generated[0][prompt_len:]
        output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        parsed = extract_json_object(output_text)
        normalized = normalize_selection(parsed, [c["candidate_id"] for c in candidates])
        return normalized, output_text

    def close(self) -> None:
        try:
            del self.model
            del self.tokenizer
        except Exception:
            pass
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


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


def run_selection(
    metadata_csv: Union[str, Path],
    out_dir: Union[str, Path],
    provider: str = "local",
    model_path: Optional[Union[str, Path]] = None,
    device: str = "auto",
    limit_exams: Optional[int] = None,
    overwrite: bool = False,
    max_new_tokens: int = 320,
    local_files_only: bool = True,
    replay_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Path]:
    """Run local LLM, heuristic, or dry-run selection one examination at a time."""
    if provider not in {"local", "heuristic", "dry_run"}:
        raise ValueError("provider must be local, heuristic, or dry_run")

    df = read_csv_preserve_ids(metadata_csv, low_memory=False)
    if "session" not in df.columns:
        raise ValueError("Metadata table must contain a 'session' column.")
    df["exam_key"] = df.apply(_exam_key, axis=1)
    exam_keys = list(dict.fromkeys(df["exam_key"].astype(str).tolist()))
    if limit_exams is not None:
        exam_keys = exam_keys[:limit_exams]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_jsonl = out / ("dce_predictions_%s.jsonl" % provider)
    requests_jsonl = out / "llm_requests_technical_only.jsonl"
    precheck_jsonl = out / "candidate_precheck_audit.jsonl"

    if overwrite:
        for p in [results_jsonl, requests_jsonl, precheck_jsonl]:
            if p.exists():
                p.unlink()

    selector = None
    if replay_path is not None:
        from .replay import Replay
        selector = Replay(replay_path)
    elif provider == "local":
        if model_path is None:
            raise ValueError("model_path is required for provider='local'.")
        model_path = Path(model_path)
        if local_files_only and not model_path.exists():
            raise FileNotFoundError(
                "Local model directory not found: %s\nSupply a local model directory." % model_path
            )
        selector = LocalTransformersSelector(
            model_path=model_path,
            device=device,
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
        )

    completed = _load_completed(results_jsonl)
    try:
        for key in tqdm(exam_keys, desc="Selecting target DCE series"):
            if key in completed:
                continue
            group = df.loc[df["exam_key"].eq(key)]
            candidates, lookup, precheck = make_exam_candidates(group)
            base = {
                "exam_key": key,
                "session": str(group.iloc[0].get("session", "")),
                "study_instance_uid_local": group.iloc[0].get("study_instance_uid"),
                "num_candidates": len(candidates),
                "num_available_mr_series": precheck["num_available_mr_series"],
                "num_hard_excluded": precheck["num_hard_excluded"],
                "provider": provider,
                "model_path": str(model_path) if model_path is not None else None,
                "prompt_version": PROMPT_VERSION,
                "inference_mode": "response_replay" if replay_path else provider,
                "inference_status": "OK" if candidates else "NO_ELIGIBLE_CANDIDATES",
            }

            precheck_record = {
                "exam_key": key,
                "session": str(group.iloc[0].get("session", "")),
                **precheck,
            }
            _append_jsonl(precheck_jsonl, precheck_record)

            request = {
                "exam_key": key,
                "system_prompt": SYSTEM_PROMPT,
                "candidates": candidates,
                "hard_excluded_summary": precheck["excluded_candidates"],
            }
            _append_jsonl(requests_jsonl, request)

            if provider == "dry_run":
                continue

            heuristic = heuristic_selection(candidates) if candidates else {
                "primary_candidate_id": "NONE",
                "selected_candidate_ids": [],
                "target_type": "no_target_found",
                "confidence": "low",
                "manual_review": True,
                "alternative_candidate_ids": [],
                "rationale": "No eligible candidates after deterministic hard filters.",
                "heuristic_ranking": [],
            }

            if not candidates:
                selection = {
                    "selected_candidate_ids": [], "primary_candidate_id": "NONE",
                    "target_type": "no_target_found", "confidence": "low",
                    "manual_review": True, "alternative_candidate_ids": [],
                    "rationale": "No eligible axial MR series candidates remained after deterministic hard filters.",
                }
                raw_output = ""
            elif provider == "heuristic":
                selection = heuristic
                raw_output = ""
            else:
                try:
                    selection, raw_output = selector.select(candidates)  # type: ignore
                except Exception as exc:
                    base["inference_status"] = "FAILED"
                    selection = {
                        "selected_candidate_ids": [], "primary_candidate_id": "NONE",
                        "target_type": "no_target_found", "confidence": "low",
                        "manual_review": True, "alternative_candidate_ids": [],
                        "rationale": "Local LLM failed: %s: %s" % (type(exc).__name__, exc),
                    }
                    raw_output = ""

            if provider == "local":
                selection = enforce_canonical_pre_dynamic_group(selection, candidates)
                selection = apply_safety_review(selection, candidates, heuristic)
            else:
                selection.setdefault("review_reasons", [])

            result = dict(base)
            result.update(selection)
            result.update(_map_selection(selection, lookup))
            result["duplicate_collapses"] = precheck["duplicate_collapses"]
            result["hard_excluded_candidates"] = precheck["excluded_candidates"]
            result["canonical_pre_dynamic_group"] = precheck.get("canonical_pre_dynamic_group")
            result["raw_model_output"] = raw_output
            _append_jsonl(results_jsonl, result)
    finally:
        if selector is not None:
            selector.close()

    if provider == "dry_run":
        return pd.DataFrame(), requests_jsonl

    rows: List[Dict[str, Any]] = []
    if results_jsonl.exists():
        with results_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                obj["selected_candidate_ids"] = ";".join(obj.get("selected_candidate_ids", []))
                obj["alternative_candidate_ids"] = ";".join(obj.get("alternative_candidate_ids", []))
                obj["review_reasons"] = ";".join(obj.get("review_reasons", []))
                for json_col in [
                    "alternative_series_local", "selected_duplicate_equivalents",
                    "duplicate_collapses", "hard_excluded_candidates", "canonical_pre_dynamic_group",
                    "llm_selected_before_group_rule",
                ]:
                    obj[json_col] = json.dumps(obj.get(json_col, []), ensure_ascii=False)
                rows.append(obj)

    predictions = pd.DataFrame(rows)
    csv_path = out / ("dce_predictions_%s.csv" % provider)
    predictions.to_csv(csv_path, index=False)

    if not predictions.empty and "manual_review" in predictions.columns:
        review_path = out / "manual_review_cases.csv"
        automatic_path = out / "automatic_selection_cases.csv"
        predictions.loc[predictions["manual_review"].fillna(True)].to_csv(review_path, index=False)
        predictions.loc[~predictions["manual_review"].fillna(True)].to_csv(automatic_path, index=False)

    return predictions, csv_path
