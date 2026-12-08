"""Dataset-specific DICOM discovery adapters.

Each adapter discovers physical DICOM series folders and converts them to the
same series-level metadata schema used by the downstream DCE pipeline. DICOM
StudyInstanceUID and SeriesInstanceUID are treated as the authoritative logical
identifiers; filesystem folder names are retained only as locators.
"""
from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import pydicom
from pydicom.datadict import tag_for_keyword
from tqdm import tqdm

from .dicom_utils import extract_curated_metadata, find_readable_sample


SUPPORTED_LAYOUTS = ("upmc_recursive", "duke")


def _direct_dicom_files(folder: Path, names: Iterable[str] | None = None) -> List[Path]:
    if names is None:
        try:
            names = [p.name for p in folder.iterdir() if p.is_file()]
        except OSError:
            return []
    dcm = sorted(folder / n for n in names if str(n).lower().endswith(".dcm"))
    if dcm:
        return dcm
    # Fallback for extensionless DICOM exports. Keep this narrow: only regular files
    # directly in the physical series folder are considered.
    try:
        return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    except OSError:
        return []


def discover_upmc_series(root: Path) -> List[Tuple[Path, Dict[str, str]]]:
    """Discover UPMC physical series directories by finding terminal .dcm folders.

    The UPMC storage hierarchy is not used to infer examination identity. A typical
    path is ``<chunk>/<container>/<series-folder>/*.dcm``; StudyInstanceUID from the
    DICOM header defines the examination.
    """
    found: List[Tuple[Path, Dict[str, str]]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dcm_names = [n for n in filenames if n.lower().endswith(".dcm")]
        if not dcm_names:
            continue
        folder = Path(dirpath)
        rel = folder.relative_to(root)
        parts = rel.parts
        locator = {
            "source_layout": "upmc_recursive",
            "source_partition": parts[0] if len(parts) >= 1 else "",
            "source_container": parts[-2] if len(parts) >= 2 else "",
            "source_series_folder": parts[-1] if parts else folder.name,
            "source_relative_path": str(rel),
        }
        found.append((folder, locator))
        # A physical series folder is terminal for this adapter.
        dirnames[:] = []
    return found


def discover_duke_series(root: Path) -> List[Tuple[Path, Dict[str, str]]]:
    """Discover Duke breast-MRI series folders from C1 and C2 MR partitions."""
    found: List[Tuple[Path, Dict[str, str]]] = []
    for batch in sorted([*root.glob("C1MR_*"), *root.glob("C2MR_*")]):
        if not batch.is_dir():
            continue
        for subject in sorted(p for p in batch.iterdir() if p.is_dir()):
            for study in sorted(p for p in subject.glob("Study_*") if p.is_dir()):
                for series in sorted(p for p in study.glob("Series_*") if p.is_dir()):
                    files = _direct_dicom_files(series)
                    if not files:
                        continue
                    found.append((series, {
                        "source_layout": "duke",
                        "source_partition": batch.name,
                        "source_subject": subject.name,
                        "source_study_folder": study.name,
                        "source_series_folder": series.name,
                        "source_relative_path": str(series.relative_to(root)),
                    }))
    return found


UID_TAGS = [tag_for_keyword(k) for k in ("StudyInstanceUID", "SeriesInstanceUID") if tag_for_keyword(k) is not None]


def _uid_pair(path: Path) -> Optional[Tuple[str, str]]:
    """Read only Study/Series UID from one DICOM object."""
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=UID_TAGS, force=True)
    except Exception:
        return None
    study = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    series = str(getattr(ds, "SeriesInstanceUID", "") or "").strip()
    if not study or not series:
        return None
    return study, series


def _even_sample(files: List[Path], n: int = 17) -> List[Path]:
    """Systematically sample a physical folder to detect mixed logical DICOM UIDs."""
    if len(files) <= n:
        return files
    idx = sorted(set(round(i * (len(files) - 1) / (n - 1)) for i in range(n)))
    return [files[i] for i in idx]


def _build_logical_record(
    folder: Path,
    locator: Dict[str, str],
    logical_files: List[Path],
    *,
    mixed_folder: bool,
    uid_group_count: int,
    physical_file_count: int,
) -> Dict[str, object]:
    base: Dict[str, object] = {
        **locator,
        "scan_id": locator.get("source_series_folder", folder.name),
        "scan_folder": str(folder),
        "dicom_folder": str(folder),
        "sample_dicom_path": None,
        "num_dicom_actual": len(logical_files),
        "physical_folder_file_count": physical_file_count,
        "source_mixed_uid_folder": bool(mixed_folder),
        "source_uid_group_count": int(uid_group_count),
        "metadata_source": "local_dicom_header",
        "read_error": None,
    }
    if not logical_files:
        base["data_status"] = "EMPTY_DICOM_FOLDER"
        return base

    sample, ds, error = find_readable_sample(logical_files)
    if sample is None or ds is None:
        base["data_status"] = "NO_READABLE_DICOM"
        base["read_error"] = error
        return base

    base["sample_dicom_path"] = str(sample)
    base["sample_dicom_name"] = sample.name
    base["data_status"] = "AVAILABLE"
    base.update(extract_curated_metadata(ds))

    study_uid = str(base.get("study_instance_uid") or "").strip()
    series_uid = str(base.get("series_instance_uid") or "").strip()
    if not study_uid or study_uid.lower() == "nan":
        base["data_status"] = "MISSING_STUDY_INSTANCE_UID"
    if not series_uid or series_uid.lower() == "nan":
        base["data_status"] = "MISSING_SERIES_INSTANCE_UID"

    if locator.get("source_layout") == "duke":
        base["session"] = f"{locator.get('source_subject','')}/{locator.get('source_study_folder','')}"
    else:
        base["session"] = study_uid or locator.get("source_container", folder.parent.name)
    base["exam_key"] = study_uid or str(base["session"])
    return base


def _process_physical_series(folder: Path, locator: Dict[str, str]) -> List[Dict[str, object]]:
    """Convert one physical folder into one or more logical DICOM-series rows.

    UPMC and Duke require different discovery strategies:

    * UPMC ``upmc_recursive`` folders are container-like in practice and commonly
      hold many logical StudyInstanceUID/SeriesInstanceUID pairs.  Every DICOM
      header is therefore UID-scanned and the folder is always split by the
      authoritative (StudyInstanceUID, SeriesInstanceUID) pair.  Sampling is not
      used because rare UID groups can be missed even by evenly spaced sampling.
    * Duke ``Series_*`` folders are usually true physical series folders.  Duke
      retains the cheaper 17-file UID sample and only performs a full scan when
      the sample indicates a mixed-UID folder.
    """
    files = _direct_dicom_files(folder)
    if not files:
        return [_build_logical_record(
            folder, locator, [], mixed_folder=False, uid_group_count=0, physical_file_count=0
        )]

    source_layout = str(locator.get("source_layout", "") or "").strip().lower()
    force_full_uid_scan = source_layout == "upmc_recursive"

    if not force_full_uid_scan:
        sample_pairs = {
            pair for pair in (_uid_pair(p) for p in _even_sample(files, 17))
            if pair is not None
        }
        if len(sample_pairs) <= 1:
            return [_build_logical_record(
                folder, locator, files, mixed_folder=False, uid_group_count=1, physical_file_count=len(files)
            )]

    groups: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
    unreadable_uid_headers = 0
    for f in files:
        pair = _uid_pair(f)
        if pair is None:
            unreadable_uid_headers += 1
            continue
        groups[pair].append(f)

    if not groups:
        row = _build_logical_record(
            folder, locator, files, mixed_folder=False, uid_group_count=0, physical_file_count=len(files)
        )
        row["read_error"] = "Full UID scan found no readable Study/Series UID pairs."
        row["uid_group_unreadable_file_count"] = unreadable_uid_headers
        return [row]

    rows: List[Dict[str, object]] = []
    n_groups = len(groups)
    mixed_folder = n_groups > 1
    for (study_uid, series_uid), logical_files in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        row = _build_logical_record(
            folder,
            locator,
            logical_files,
            mixed_folder=mixed_folder,
            uid_group_count=n_groups,
            physical_file_count=len(files),
        )
        # The UID-only grouping is authoritative.  The representative header should
        # agree, but retain these identifiers even if a malformed sample disagrees.
        row["study_instance_uid"] = study_uid
        row["series_instance_uid"] = series_uid
        row["exam_key"] = study_uid
        row["session"] = study_uid if source_layout == "upmc_recursive" else row.get("session")
        row["uid_group_unreadable_file_count"] = unreadable_uid_headers
        rows.append(row)
    return rows


def _finalize_generic_metadata(records: List[Dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df

    required = [
        "session", "exam_key", "study_instance_uid", "series_instance_uid",
        "series_description", "series_number", "modality", "num_dicom_actual",
        "data_status", "scan_id", "scan_folder", "dicom_folder",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = pd.NA

    # Current local data are authoritative for non-MDACC adapters. The effective count
    # is the largest physical copy for a logical StudyUID + SeriesUID; this avoids
    # double-counting duplicated exports while retaining duplicate-copy audit columns.
    actual = pd.to_numeric(df["num_dicom_actual"], errors="coerce")
    df["_actual_numeric"] = actual
    valid = df["study_instance_uid"].notna() & df["series_instance_uid"].notna()
    grouped = (
        df.loc[valid]
        .groupby(["study_instance_uid", "series_instance_uid"], dropna=False)["_actual_numeric"]
        .agg(["count", "max", "sum"])
        .rename(columns={
            "count": "series_uid_local_copy_count",
            "max": "series_uid_num_dicom_actual_max",
            "sum": "series_uid_num_dicom_actual_sum",
        })
        .reset_index()
    )
    df = df.merge(grouped, how="left", on=["study_instance_uid", "series_instance_uid"])
    df["num_dicom_effective"] = pd.to_numeric(df["series_uid_num_dicom_actual_max"], errors="coerce")
    df["num_expected"] = pd.NA
    df["local_expected_count_status"] = "EXPECTED_UNKNOWN"
    df["local_expected_count_match"] = pd.NA
    df["dicom_count_match"] = pd.NA
    df["verify_match"] = pd.NA
    df["verify_snapshot_partial"] = False
    df["verify_snapshot_count_match"] = pd.NA
    df["verify_snapshot_status_conflict"] = False
    df["verify_snapshot_note"] = ""
    df["data_quality_status"] = "COMPLETE"
    issue = ~df["data_status"].astype("string").eq("AVAILABLE")
    df.loc[issue, "data_quality_status"] = "LOCAL_DATA_ISSUE"
    df["requires_data_retrieval"] = issue
    df["data_quality_reason"] = ""
    df.loc[issue, "data_quality_reason"] = df.loc[issue, "data_status"].astype(str)
    df = df.drop(columns=["_actual_numeric"], errors="ignore")
    return df


def extract_generic_metadata(root: Path, layout: str, workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported generic dataset layout: {layout}")
    if layout == "upmc_recursive":
        discovered = discover_upmc_series(root)
    else:
        discovered = discover_duke_series(root)

    if not discovered:
        raise RuntimeError(f"No physical DICOM series directories were discovered for layout={layout} under {root}")

    records: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(_process_physical_series, folder, locator): folder for folder, locator in discovered}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Reading {layout} series headers"):
            folder = futures[fut]
            try:
                records.extend(fut.result())
            except Exception as exc:
                records.append({
                    "session": str(folder.parent),
                    "exam_key": str(folder.parent),
                    "scan_id": folder.name,
                    "scan_folder": str(folder),
                    "dicom_folder": str(folder),
                    "num_dicom_actual": 0,
                    "data_status": "SERIES_PROCESSING_ERROR",
                    "read_error": f"{type(exc).__name__}: {exc}",
                    "metadata_source": "local_dicom_header",
                    "source_layout": layout,
                })

    series = _finalize_generic_metadata(records)
    empty = series.loc[series["requires_data_retrieval"].fillna(False)].copy()

    # For non-MDACC layouts this file is a local-discovery audit rather than a verify-table audit.
    audit_cols = [
        "exam_key", "session", "study_instance_uid", "series_instance_uid", "series_number",
        "series_description", "scan_id", "dicom_folder", "num_dicom_actual", "num_dicom_effective",
        "series_uid_local_copy_count", "data_status", "data_quality_status", "source_layout",
        "source_partition", "source_subject", "source_study_folder", "source_series_folder",
        "source_relative_path", "physical_folder_file_count", "source_mixed_uid_folder",
        "source_uid_group_count", "uid_group_unreadable_file_count", "read_error",
    ]
    audit = series[[c for c in audit_cols if c in series.columns]].copy()
    return series, empty, audit
