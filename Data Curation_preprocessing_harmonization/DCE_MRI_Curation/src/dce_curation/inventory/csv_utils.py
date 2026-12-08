"""CSV helpers that preserve DICOM and pipeline identifiers exactly.

DICOM UIDs are character strings, not numeric measurements. Some valid UIDs in
external cohorts have forms such as ``1.<long digits>``. Pandas can otherwise
infer these as floating-point values when reading CSV files, which loses digits
and can break cross-stage joins. This module forces identifier-like columns to
remain raw strings while leaving quantitative columns available for normal
numeric inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd


_EXACT_IDENTIFIER_COLUMNS = {
    "exam_key",
    "session",
    "subject",
    "patient_id",
    "scan_id",
    "source_subject",
    "source_study_folder",
    "source_series_folder",
    "source_container",
    "source_chunk",
}


def _identifier_column(name: object) -> bool:
    n = str(name).strip().lower()
    return (
        n in _EXACT_IDENTIFIER_COLUMNS
        or "uid" in n
        or n.endswith("_id")
        or n.endswith("_ids")
    )


def _identity(value: str) -> str:
    return value


def read_csv_preserve_ids(path: Union[str, Path], **kwargs: Any) -> pd.DataFrame:
    """Read a CSV without numeric coercion of identifier-like columns.

    Identifier fields are passed through a raw-string converter. This preserves
    every UID digit and represents an empty identifier as ``""`` rather than a
    nullable scalar, which is compatible with the pipeline's existing checks.
    Quantitative fields retain pandas' normal type inference.
    """
    path = Path(path)
    header = pd.read_csv(path, nrows=0)

    supplied_converters = kwargs.pop("converters", None)
    converters: Dict[str, Any] = dict(supplied_converters or {})
    for col in header.columns:
        if _identifier_column(col) and col not in converters:
            converters[col] = _identity

    # If a caller supplied dtype entries for the same columns, pandas gives the
    # converter precedence. This is intentional for identifiers.
    return pd.read_csv(path, converters=converters or None, **kwargs)
