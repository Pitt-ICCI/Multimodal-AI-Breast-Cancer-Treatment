"""DICOM helper functions.

The pipeline reads only DICOM headers. Pixel data are never decoded.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

import pydicom
from pydicom.dataset import Dataset
try:
    from pydicom.multival import MultiValue
except ImportError:  # pragma: no cover
    MultiValue = tuple  # type: ignore

from .config import BINARY_VRS, DICOM_FIELDS, PHI_KEYWORDS


def _to_python(value: Any) -> Any:
    """Convert common pydicom values to JSON/CSV-friendly Python values."""
    if value is None:
        return None

    # MultiValue and other sequence-like pydicom values.
    if isinstance(value, (list, tuple, MultiValue)):
        return [_to_python(v) for v in value]

    # Avoid importing every pydicom value class explicitly.
    if hasattr(value, "real") and hasattr(value, "imag") and not isinstance(value, (str, bytes)):
        try:
            return float(value)
        except Exception:
            pass

    if isinstance(value, bytes):
        return None

    # PersonName, UID, DSfloat, IS, DA, TM, DT, etc. serialize well as strings.
    try:
        if isinstance(value, (int, float, bool)):
            return value
    except Exception:
        pass

    return str(value)


def safe_get(ds: Dataset, keyword: str) -> Any:
    """Read one DICOM keyword safely."""
    try:
        return _to_python(ds.get(keyword, None))
    except Exception:
        return None


def read_header(path: Path) -> Dataset:
    """Read a DICOM object without reading/decoding PixelData."""
    return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)


def list_series_files(dicom_dir: Path) -> list[Path]:
    """Return all regular files below a DICOM directory.

    In the XNAT layout provided for this project, the DICOM directory is expected
    to contain DICOM objects only. Recursive listing also handles nested files.
    """
    if not dicom_dir.exists() or not dicom_dir.is_dir():
        return []

    all_files = sorted(
        p for p in dicom_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    )
    # XNAT normally stores these with .dcm extensions. Prefer those when present
    # so an unrelated XML/text file is not counted as a DICOM image. If a site
    # stores extensionless DICOM objects, fall back to all regular files.
    dcm_files = [p for p in all_files if p.suffix.lower() == ".dcm"]
    return dcm_files if dcm_files else all_files


def find_readable_sample(files: Iterable[Path], max_attempts: int = 50) -> Tuple[Optional[Path], Optional[Dataset], Optional[str]]:
    """Find and read the first usable DICOM header from a series."""
    last_error: Optional[str] = None
    for i, path in enumerate(files):
        if i >= max_attempts:
            break
        try:
            ds = read_header(path)
            # A minimal sanity check. force=True can parse non-DICOM files, so require
            # at least one normal DICOM identity field.
            if ds.get("SOPClassUID", None) is None and ds.get("SeriesInstanceUID", None) is None:
                last_error = f"Parsed {path.name}, but no SOPClassUID/SeriesInstanceUID was found."
                continue
            return path, ds, None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return None, None, last_error or "No readable DICOM file found."


def extract_curated_metadata(ds: Dataset) -> dict[str, Any]:
    """Extract the project-specific metadata allowlist."""
    return {output_name: safe_get(ds, keyword) for keyword, output_name in DICOM_FIELDS.items()}


def _dataset_to_dict(ds: Dataset, remove_phi: bool = True, include_private: bool = False) -> dict[str, Any]:
    """Recursively serialize non-pixel DICOM metadata.

    This is an optional local audit artifact. Binary values are omitted. By
    default obvious direct identifiers are omitted as well.
    """
    out: dict[str, Any] = {}
    for elem in ds:
        if elem.keyword in {"PixelData", "FloatPixelData", "DoubleFloatPixelData"}:
            continue
        if elem.VR in BINARY_VRS:
            continue
        if elem.tag.is_private and not include_private:
            continue
        if remove_phi and elem.keyword in PHI_KEYWORDS:
            continue

        key = elem.keyword or str(elem.tag)
        try:
            if elem.VR == "SQ":
                out[key] = [_dataset_to_dict(item, remove_phi=remove_phi, include_private=include_private) for item in elem.value]
            else:
                out[key] = _to_python(elem.value)
        except Exception:
            out[key] = str(elem.value)
    return out


def full_header_json(ds: Dataset, remove_phi: bool = True, include_private: bool = False) -> str:
    """Return a JSON string containing optional full non-pixel header metadata."""
    return json.dumps(
        _dataset_to_dict(ds, remove_phi=remove_phi, include_private=include_private),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def inventory_series_paths(record: Any) -> Optional[list[Path]]:
    """Return the exact logical-series paths when the portable adapter supplied them."""
    source = record.get("instance_path_list")
    if not isinstance(source, str) or not source:
        return None
    return [Path(path) for path in json.loads(Path(source).read_text(encoding="utf-8"))]
