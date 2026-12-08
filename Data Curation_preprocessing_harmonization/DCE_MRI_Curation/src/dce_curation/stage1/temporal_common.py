from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from . import temporal_candidates as sel


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value).strip().lower())


def clean_value(value: Any) -> Any:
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


def to_float(value: Any) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def exam_key_from_meta(row: pd.Series) -> str:
    explicit = row.get("exam_key")
    if pd.notna(explicit) and str(explicit).strip():
        return str(explicit)
    study = row.get("study_instance_uid")
    if pd.notna(study) and str(study).strip():
        return f"{row.get('session', '')}|{study}"
    return str(row.get("session", ""))


def split_semicolon(value: Any) -> List[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    return [x for x in str(value).split(";") if x]


def parse_jsonish(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (list, dict, tuple)):
        return value
    s = str(value).strip()
    if not s:
        return None
    for fn in (lambda x: __import__("json").loads(x), ast.literal_eval):
        try:
            return fn(s)
        except Exception:
            pass
    return None


def canonical_description_family(value: Any) -> str:
    """Normalize series naming while retaining sequence-family identity.

    The goal is protocol-template matching, not broad keyword classification.
    Phase counters and generic contrast-phase words are removed, while DIXON/WATER,
    VIBRANT/DISCO/VIBE/dynaVIEWS and acquisition-family words remain.
    """
    s = norm_text(value)
    if not s:
        return ""
    s = s.replace("+ c", "+c")
    s = re.sub(r"\b(?:pre[-_ ]*contrast|precontrast|pre)\b", " ", s)
    s = re.sub(r"\b(?:post[-_ ]*contrast|postcontrast|post)\s*\d*\b", " ", s)
    s = re.sub(r"\b(?:phase|ph)\s*\d+\b", " ", s)
    s = re.sub(r"\b(?:first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th)\s+post(?:\s+contrast)?\b", " ", s)
    s = re.sub(r"\b\d+(?:st|nd|rd|th)?\s+post(?:\s+contrast)?\b", " ", s)
    s = re.sub(r"(?<![a-z])\d+(?![a-z])", " ", s)
    s = re.sub(r"[_:/()\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def technical_signature(row: pd.Series) -> Dict[str, Any]:
    return {
        "mr_acquisition_type": norm_text(row.get("mr_acquisition_type")),
        "rows": to_float(row.get("rows")),
        "columns": to_float(row.get("columns")),
        "repetition_time": to_float(row.get("repetition_time")),
        "echo_time": to_float(row.get("echo_time")),
        "flip_angle": to_float(row.get("flip_angle")),
        "slice_thickness": to_float(row.get("slice_thickness")),
    }


def close_numeric(a: Any, b: Any, rel: float = 0.08, abs_tol: float = 1e-3) -> bool:
    aa, bb = to_float(a), to_float(b)
    if aa is None or bb is None:
        return False
    return math.isclose(aa, bb, rel_tol=rel, abs_tol=abs_tol)


def signature_match_count(row: pd.Series, template_row: pd.Series) -> Tuple[int, int]:
    """Return matching and comparable fields for a protocol-template technical signature."""
    fields = [
        ("mr_acquisition_type", "mode"),
        ("rows", "median"),
        ("columns", "median"),
        ("repetition_time", "median"),
        ("echo_time", "median"),
        ("flip_angle", "median"),
        ("slice_thickness", "median"),
    ]
    matches = comparable = 0
    for field, kind in fields:
        tv = template_row.get(f"{field}_{kind}")
        rv = row.get(field)
        if kind == "mode":
            rvs, tvs = norm_text(rv), norm_text(tv)
            if rvs and tvs:
                comparable += 1
                matches += int(rvs == tvs)
        else:
            if to_float(rv) is not None and to_float(tv) is not None:
                comparable += 1
                matches += int(close_numeric(rv, tv, rel=0.10, abs_tol=0.05))
    return matches, comparable


def row_candidate_status(row: pd.Series) -> Dict[str, Any]:
    exclusions, warnings, orientation = sel.candidate_precheck(row)
    non_orientation_exclusions = [x for x in exclusions if not x.startswith("NON_AXIAL_ORIENTATION_")]
    item = {
        "series_description": row.get("series_description"),
        "protocol_name": row.get("protocol_name"),
        "sequence_name": row.get("sequence_name"),
        "image_type": row.get("image_type"),
        "number_of_temporal_positions": row.get("number_of_temporal_positions"),
    }
    return {
        "orientation": orientation,
        "exclusions": exclusions,
        "non_orientation_exclusions": non_orientation_exclusions,
        "warnings": warnings,
        "explicit_dynamic_text": bool(sel._has_dynamic_text(item)),
        "vendor_dce_hint": bool(sel._vendor_dce_sequence_hint(item)),
        "strong_one_row_dce": bool(sel._has_strong_dce_evidence(item)),
        "original_primary": bool(sel._is_original_primary(item)),
        "dixon_water": bool(sel._is_dixon_water(item)),
        "dixon_fat": bool(sel._is_dixon_fat(item)),
    }


def series_uid_index(meta: pd.DataFrame) -> Dict[str, pd.Series]:
    out: Dict[str, pd.Series] = {}
    for _, r in meta.iterrows():
        uid = str(r.get("series_instance_uid", "") or "")
        if uid and uid != "nan" and uid not in out:
            out[uid] = r
    return out


def selected_primary_metadata(pred_row: pd.Series, uid_index: Dict[str, pd.Series]) -> Optional[pd.Series]:
    uid = str(pred_row.get("primary_series_instance_uid", "") or "")
    if uid and uid != "nan":
        return uid_index.get(uid)
    return None


def protocol_key_from_row(row: pd.Series) -> Tuple[str, str, str, str]:
    return (
        norm_text(row.get("manufacturer")),
        norm_text(row.get("manufacturer_model_name")),
        norm_text(row.get("magnetic_field_strength")),
        norm_text(row.get("protocol_name")),
    )


def protocol_key_text(key: Sequence[str]) -> str:
    return "||".join(str(x) for x in key)
