"""Build one-row-per-series MRI metadata tables from the XNAT folder tree.

Revision v3 adds:
- partial-series data quality flags based on mdacc_verify.csv
- a retrieval flag/reason for missing or incomplete data
- limited-session audit scoping so test audits only cover the tested sessions
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids
from tqdm import tqdm


VERIFY_RENAME = {
    "series_description": "series_description_verify",
    "series_number": "series_number_verify",
    "status": "verify_status",
    "num_dicom": "num_dicom_verify",
}


def load_verify_mr(verify_csv: Union[str, Path]) -> pd.DataFrame:
    """Load mdacc_verify.csv and retain only MR rows."""
    df = read_csv_preserve_ids(verify_csv, low_memory=False)
    required = {
        "subject", "session", "study_instance_uid", "series_instance_uid",
        "modality", "series_description", "series_number", "status", "num_dicom",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Verify CSV is missing required columns: %s" % sorted(missing))

    mr = df.loc[df["modality"].astype(str).str.upper().eq("MR")].copy()
    mr["session"] = mr["session"].astype("string")
    mr["series_instance_uid"] = mr["series_instance_uid"].astype("string")
    return mr


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(pd.NA, index=df.index, dtype="Float64")


def _apply_series_uid_local_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Add current-local count summaries at SeriesInstanceUID level.

    A SeriesInstanceUID can occasionally appear in more than one XNAT scan folder.  We therefore
    assess completeness using the best current-local evidence across all folders for that UID:
    one complete copy is sufficient; otherwise split folders can be combined when their total
    reaches the expected count.
    """
    out = df.copy()
    if out.empty:
        for col in [
            "series_uid_local_copy_count", "series_uid_num_dicom_actual_max",
            "series_uid_num_dicom_actual_sum", "num_dicom_effective",
        ]:
            out[col] = pd.Series(dtype="float64")
        return out

    actual = pd.to_numeric(out.get("num_dicom_actual"), errors="coerce")
    out["_actual_numeric"] = actual

    valid_uid = out.get("series_instance_uid", pd.Series(pd.NA, index=out.index)).notna()
    keys = ["session", "series_instance_uid"]
    grouped = (
        out.loc[valid_uid]
        .groupby(keys, dropna=False)["_actual_numeric"]
        .agg(["count", "max", "sum"])
        .rename(columns={
            "count": "series_uid_local_copy_count",
            "max": "series_uid_num_dicom_actual_max",
            "sum": "series_uid_num_dicom_actual_sum",
        })
        .reset_index()
    )
    out = out.merge(grouped, how="left", on=keys)

    expected = _numeric_series(out, "num_expected")
    max_n = _numeric_series(out, "series_uid_num_dicom_actual_max")
    sum_n = _numeric_series(out, "series_uid_num_dicom_actual_sum")

    effective = max_n.copy()
    # If no single folder is complete but multiple folders together reach the expected count,
    # use the combined count.  This handles genuinely split exports without double-counting
    # ordinary duplicate copies when one complete copy is already present.
    split_needed = expected.notna() & max_n.notna() & max_n.lt(expected) & sum_n.notna() & sum_n.ge(expected)
    effective.loc[split_needed] = sum_n.loc[split_needed]
    # If all folders together are still incomplete, sum is the best estimate of what is locally present.
    still_incomplete_multi = (
        expected.notna() & max_n.notna() & max_n.lt(expected)
        & sum_n.notna() & sum_n.lt(expected)
        & _numeric_series(out, "series_uid_local_copy_count").gt(1)
    )
    effective.loc[still_incomplete_multi] = sum_n.loc[still_incomplete_multi]
    out["num_dicom_effective"] = effective
    out = out.drop(columns=["_actual_numeric"], errors="ignore")
    return out


def _add_verify_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Assess current local completeness while retaining the old verify table as audit context.

    Revision v4.1 intentionally does *not* treat an old ``verify_status=missing`` or an old
    ``num_found`` count as proof that data are currently missing.  Current local DICOM presence
    and ``num_expected`` are the source of truth for retrieval decisions.
    """
    out = df.copy()
    if "num_dicom_effective" not in out.columns:
        out = _apply_series_uid_local_counts(out)

    expected = _numeric_series(out, "num_expected")
    found_old = _numeric_series(out, "num_found")
    missing_old = _numeric_series(out, "num_missing")
    actual_effective = _numeric_series(out, "num_dicom_effective")
    old_verify_count = _numeric_series(out, "num_dicom_verify")

    old_partial = missing_old.fillna(0).gt(0) | (
        expected.notna() & found_old.notna() & expected.gt(found_old)
    )
    out["verify_snapshot_partial"] = old_partial

    data_status = out.get("data_status", pd.Series("", index=out.index)).astype("string")
    local_available = data_status.eq("AVAILABLE")
    verify_only_available = data_status.eq("AVAILABLE_FROM_VERIFY")
    local_issue = ~(local_available | verify_only_available | data_status.eq("VERIFY_EXCLUDED"))

    out["local_expected_count_status"] = "EXPECTED_UNKNOWN"
    out.loc[~local_available, "local_expected_count_status"] = "NO_CURRENT_LOCAL_COUNT"
    comparable = local_available & expected.notna() & actual_effective.notna()
    out.loc[comparable & actual_effective.lt(expected), "local_expected_count_status"] = "INCOMPLETE"
    out.loc[comparable & actual_effective.eq(expected), "local_expected_count_status"] = "MATCHES_EXPECTED"
    out.loc[comparable & actual_effective.gt(expected), "local_expected_count_status"] = "EXCEEDS_EXPECTED"

    out["local_expected_count_match"] = pd.NA
    out.loc[comparable, "local_expected_count_match"] = actual_effective.loc[comparable].ge(expected.loc[comparable])

    # Keep old verify discrepancies for audit, but do not convert them into retrieval failures.
    old_count_comparable = local_available & actual_effective.notna() & old_verify_count.notna()
    out["verify_snapshot_count_match"] = pd.NA
    out.loc[old_count_comparable, "verify_snapshot_count_match"] = (
        actual_effective.loc[old_count_comparable] == old_verify_count.loc[old_count_comparable]
    )
    # Backward-compatible main count flag now reflects CURRENT local completeness, not the stale
    # verify snapshot count.  The historical comparison remains in verify_snapshot_count_match.
    out["dicom_count_match"] = out["local_expected_count_match"]
    verify_status = out.get("verify_status", pd.Series(pd.NA, index=out.index)).astype("string")
    out["verify_snapshot_status_conflict"] = local_available & verify_status.isin(["missing", "excluded"])

    out["data_quality_status"] = "COMPLETE"
    out.loc[local_issue, "data_quality_status"] = "LOCAL_DATA_ISSUE"
    verify_excluded_local = local_available & verify_status.eq("excluded")
    out.loc[verify_excluded_local, "data_quality_status"] = "VERIFY_EXCLUDED"
    incomplete = comparable & actual_effective.lt(expected) & ~verify_excluded_local
    out.loc[incomplete & ~local_issue, "data_quality_status"] = "PARTIAL_DICOM_SERIES"

    if "verify_match" in out.columns:
        unmatched = out["verify_match"].eq(False) & local_available & ~incomplete
        out.loc[unmatched, "data_quality_status"] = "VERIFY_UID_UNMATCHED"
    else:
        unmatched = pd.Series(False, index=out.index)

    # Retrieval is strictly about current local data availability/completeness.
    out["requires_data_retrieval"] = out["data_quality_status"].isin([
        "LOCAL_DATA_ISSUE", "PARTIAL_DICOM_SERIES",
    ])

    reasons = []
    notes = []
    for _, row in out.iterrows():
        reason_parts = []
        note_parts = []
        status = str(row.get("data_quality_status", ""))
        if status == "LOCAL_DATA_ISSUE":
            reason_parts.append(str(row.get("data_status", "LOCAL_DATA_ISSUE")))
        elif status == "PARTIAL_DICOM_SERIES":
            ne = row.get("num_expected")
            na = row.get("num_dicom_effective")
            reason_parts.append("current local series is incomplete")
            if pd.notna(na) and pd.notna(ne):
                reason_parts.append("local=%s/%s expected" % (na, ne))
        elif status == "VERIFY_UID_UNMATCHED":
            note_parts.append("local SeriesInstanceUID is not present in mdacc_verify.csv")

        vs = str(row.get("verify_status", ""))
        if bool(row.get("verify_snapshot_status_conflict", False)):
            note_parts.append("old verify_status=%s but current local series is present" % vs)
        vscm = row.get("verify_snapshot_count_match")
        try:
            if pd.notna(vscm) and not bool(vscm):
                note_parts.append("old verify count differs from current local count")
        except Exception:
            pass
        if bool(row.get("verify_snapshot_partial", False)) and status == "COMPLETE":
            note_parts.append("old verify snapshot was incomplete; current local count is sufficient")

        reasons.append("; ".join(reason_parts))
        notes.append("; ".join(dict.fromkeys(note_parts)))
    out["data_quality_reason"] = reasons
    out["verify_snapshot_note"] = notes
    return out

def build_verify_only_table(verify_csv: Union[str, Path]) -> pd.DataFrame:
    """Create a fast baseline table using mdacc_verify.csv only."""
    mr = load_verify_mr(verify_csv)
    out = mr.rename(columns=VERIFY_RENAME).copy()
    out["series_description"] = out["series_description_verify"]
    out["series_number"] = out["series_number_verify"]
    out["num_dicom_actual"] = pd.NA
    out["data_status"] = out["verify_status"].map(
        {"found": "AVAILABLE_FROM_VERIFY", "missing": "VERIFY_MISSING", "excluded": "VERIFY_EXCLUDED"}
    ).fillna("VERIFY_OTHER")
    out["metadata_source"] = "mdacc_verify.csv"
    out["verify_match"] = out["verify_status"].notna()
    out["dicom_count_match"] = pd.NA
    return _add_verify_quality_flags(out)


def _empty_record(session: str, scan_id: Optional[str], scan_folder: Path, status: str, error: Optional[str] = None) -> dict:
    return {
        "session": session,
        "scan_id": scan_id,
        "scan_folder": str(scan_folder),
        "dicom_folder": str(scan_folder / "DICOM") if scan_id is not None else None,
        "sample_dicom_path": None,
        "num_dicom_actual": 0,
        "data_status": status,
        "read_error": error,
        "metadata_source": "local_dicom_header",
    }


def _process_scan(session: str, scan_folder: Path, save_full_header: bool, include_private: bool) -> dict:
    """Process one XNAT SCANS/<scan_id> folder."""
    from .dicom_utils import (
        extract_curated_metadata,
        find_readable_sample,
        full_header_json,
        list_series_files,
    )

    scan_id = scan_folder.name
    dicom_dir = scan_folder / "DICOM"

    if not dicom_dir.exists():
        return _empty_record(session, scan_id, scan_folder, "MISSING_DICOM_FOLDER")
    if not dicom_dir.is_dir():
        return _empty_record(session, scan_id, scan_folder, "DICOM_PATH_NOT_DIRECTORY")

    files = list_series_files(dicom_dir)
    if not files:
        return _empty_record(session, scan_id, scan_folder, "EMPTY_DICOM_FOLDER")

    sample_path, ds, error = find_readable_sample(files)
    if ds is None or sample_path is None:
        rec = _empty_record(session, scan_id, scan_folder, "NO_READABLE_DICOM", error)
        rec["num_dicom_actual"] = len(files)
        return rec

    rec = {
        "session": session,
        "scan_id": scan_id,
        "scan_folder": str(scan_folder),
        "dicom_folder": str(dicom_dir),
        "sample_dicom_path": str(sample_path),
        "sample_dicom_name": sample_path.name,
        "num_dicom_actual": len(files),
        "data_status": "AVAILABLE",
        "read_error": None,
        "metadata_source": "local_dicom_header",
    }
    rec.update(extract_curated_metadata(ds))

    if save_full_header:
        rec["full_header_json"] = full_header_json(
            ds,
            remove_phi=True,
            include_private=include_private,
        )
    return rec


def _scan_one_session(session: str, root: Path, save_full_header: bool, include_private: bool, workers_per_session: int = 1) -> list[dict]:
    session_path = root / session
    if not session_path.exists():
        return [_empty_record(session, None, session_path, "MISSING_SESSION_FOLDER")]

    scans_dir = session_path / "SCANS"
    if not scans_dir.exists():
        return [_empty_record(session, None, scans_dir, "MISSING_SCANS_FOLDER")]

    scan_dirs = sorted((p for p in scans_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    if not scan_dirs:
        return [_empty_record(session, None, scans_dir, "EMPTY_SCANS_FOLDER")]

    return [_process_scan(session, scan_dir, save_full_header, include_private) for scan_dir in scan_dirs]


def _merge_verify(actual: pd.DataFrame, verify_mr: pd.DataFrame) -> pd.DataFrame:
    """Merge actual series with mdacc_verify using session + SeriesInstanceUID."""
    verify_cols = [
        "subject", "session", "study_instance_uid", "series_instance_uid",
        "series_description", "series_number", "status", "num_dicom",
        "num_expected", "num_found", "num_missing", "num_secondary",
        "num_duplicates", "num_nested", "num_in_catalog",
    ]
    verify_small = verify_mr[[c for c in verify_cols if c in verify_mr.columns]].copy()
    verify_small = verify_small.rename(columns=VERIFY_RENAME)

    merged = actual.merge(
        verify_small,
        how="left",
        on=["session", "series_instance_uid"],
        suffixes=("", "_verify_extra"),
    )

    if "series_description_verify" in merged.columns:
        if "series_description" not in merged.columns:
            merged["series_description"] = pd.NA
        merged["series_description"] = merged["series_description"].where(
            merged["series_description"].notna(), merged["series_description_verify"]
        )
    if "series_number_verify" in merged.columns:
        if "series_number" not in merged.columns:
            merged["series_number"] = pd.NA
        merged["series_number"] = merged["series_number"].where(
            merged["series_number"].notna(), merged["series_number_verify"]
        )

    merged["verify_match"] = merged["verify_status"].notna() if "verify_status" in merged.columns else False
    if "num_dicom_verify" in merged.columns:
        a = pd.to_numeric(merged["num_dicom_actual"], errors="coerce")
        b = pd.to_numeric(merged["num_dicom_verify"], errors="coerce")
        merged["dicom_count_match"] = (a == b).where(a.notna() & b.notna(), pd.NA)
    else:
        merged["dicom_count_match"] = pd.NA

    return _add_verify_quality_flags(merged)


def _join_unique(values: pd.Series) -> str:
    vals = []
    for value in values.dropna():
        text = str(value)
        if text and text not in vals:
            vals.append(text)
    return ";".join(vals)


def _aggregate_local_for_audit(actual: pd.DataFrame) -> pd.DataFrame:
    """Collapse local scan-folder duplicates to one row per session + SeriesInstanceUID."""
    local_cols = [
        "session", "series_instance_uid", "scan_id", "scan_folder",
        "dicom_folder", "num_dicom_actual", "data_status",
    ]
    work = actual.copy()
    for col in local_cols:
        if col not in work.columns:
            work[col] = pd.NA
    work = work.loc[work["series_instance_uid"].notna(), local_cols].copy()
    if work.empty:
        return pd.DataFrame(columns=[
            "session", "series_instance_uid", "local_copy_count", "local_scan_ids",
            "local_scan_folders", "local_dicom_folders", "local_data_statuses",
            "num_dicom_actual_max", "num_dicom_actual_sum",
        ])

    work["_actual"] = pd.to_numeric(work["num_dicom_actual"], errors="coerce")
    grouped = work.groupby(["session", "series_instance_uid"], dropna=False)
    local = grouped.agg(
        local_copy_count=("scan_id", "size"),
        local_scan_ids=("scan_id", _join_unique),
        local_scan_folders=("scan_folder", _join_unique),
        local_dicom_folders=("dicom_folder", _join_unique),
        local_data_statuses=("data_status", _join_unique),
        num_dicom_actual_max=("_actual", "max"),
        num_dicom_actual_sum=("_actual", "sum"),
    ).reset_index()
    return local


def build_verify_vs_local_audit(verify_mr: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Create exactly one audit row per MR SeriesInstanceUID in mdacc_verify.csv.

    Current local presence and expected counts drive retrieval decisions.  Old verify ``status`` and
    ``num_found`` remain visible as historical audit fields but do not override complete local data.
    """
    local = _aggregate_local_for_audit(actual)
    audit = verify_mr.merge(
        local,
        how="left",
        on=["session", "series_instance_uid"],
        validate="one_to_one",
    )

    has_local = audit["local_copy_count"].notna()
    audit["local_presence"] = pd.NA
    audit.loc[has_local, "local_presence"] = "AVAILABLE"
    audit.loc[~has_local & audit["status"].eq("excluded"), "local_presence"] = "NOT_EXPECTED_EXCLUDED"
    audit.loc[~has_local & audit["status"].eq("missing"), "local_presence"] = "VERIFY_MARKED_MISSING"
    audit["local_presence"] = audit["local_presence"].fillna("SERIES_UID_NOT_FOUND_LOCALLY")

    expected = pd.to_numeric(audit.get("num_expected"), errors="coerce")
    max_n = pd.to_numeric(audit.get("num_dicom_actual_max"), errors="coerce")
    sum_n = pd.to_numeric(audit.get("num_dicom_actual_sum"), errors="coerce")
    copy_n = pd.to_numeric(audit.get("local_copy_count"), errors="coerce")

    effective = max_n.copy()
    split_needed = has_local & expected.notna() & max_n.notna() & max_n.lt(expected) & sum_n.notna() & sum_n.ge(expected)
    effective.loc[split_needed] = sum_n.loc[split_needed]
    still_incomplete_multi = (
        has_local & expected.notna() & max_n.notna() & max_n.lt(expected)
        & sum_n.notna() & sum_n.lt(expected) & copy_n.gt(1)
    )
    effective.loc[still_incomplete_multi] = sum_n.loc[still_incomplete_multi]
    audit["num_dicom_actual_effective"] = effective

    audit["local_count_aggregation"] = "single_or_max_copy"
    audit.loc[split_needed, "local_count_aggregation"] = "sum_split_folders"
    audit.loc[still_incomplete_multi, "local_count_aggregation"] = "sum_incomplete_split_folders"
    audit.loc[~has_local, "local_count_aggregation"] = "no_local_series"

    audit["local_expected_count_status"] = "EXPECTED_UNKNOWN"
    audit.loc[~has_local, "local_expected_count_status"] = "NOT_LOCAL"
    comparable = has_local & expected.notna() & effective.notna()
    audit.loc[comparable & effective.lt(expected), "local_expected_count_status"] = "INCOMPLETE"
    audit.loc[comparable & effective.eq(expected), "local_expected_count_status"] = "MATCHES_EXPECTED"
    audit.loc[comparable & effective.gt(expected), "local_expected_count_status"] = "EXCEEDS_EXPECTED"
    audit["local_expected_count_match"] = pd.NA
    audit.loc[comparable, "local_expected_count_match"] = effective.loc[comparable].ge(expected.loc[comparable])

    old_verify_count = pd.to_numeric(audit.get("num_dicom"), errors="coerce")
    audit["verify_snapshot_count_match"] = pd.NA
    old_count_comparable = has_local & effective.notna() & old_verify_count.notna()
    audit.loc[old_count_comparable, "verify_snapshot_count_match"] = (
        effective.loc[old_count_comparable] == old_verify_count.loc[old_count_comparable]
    )
    # Backward-compatible main count flag now reflects current-local completeness.
    audit["dicom_count_match"] = audit["local_expected_count_match"]

    missing_old = pd.to_numeric(audit.get("num_missing"), errors="coerce")
    found_old = pd.to_numeric(audit.get("num_found"), errors="coerce")
    audit["verify_snapshot_partial"] = missing_old.fillna(0).gt(0) | (
        expected.notna() & found_old.notna() & expected.gt(found_old)
    )
    audit["verify_snapshot_status_conflict"] = has_local & audit["status"].isin(["missing", "excluded"])

    # Intentionally excluded verify rows are never retrieval failures.
    incomplete_local = comparable & effective.lt(expected)
    absent_needed = ~has_local & ~audit["status"].eq("excluded")
    audit["requires_data_retrieval"] = (~audit["status"].eq("excluded")) & (incomplete_local | absent_needed)

    reasons = []
    for _, row in audit.iterrows():
        if not bool(row.get("requires_data_retrieval", False)):
            reasons.append("")
            continue
        if str(row.get("local_presence", "")) != "AVAILABLE":
            if str(row.get("status", "")) == "missing":
                reasons.append("verify-marked missing series is still absent locally")
            else:
                reasons.append("verify-listed series is not found locally")
            continue
        reasons.append(
            "current local series incomplete: local=%s / expected=%s"
            % (row.get("num_dicom_actual_effective"), row.get("num_expected"))
        )
    audit["retrieval_reason"] = reasons
    return audit

def extract_metadata_mdacc(
    root_dir: Union[str, Path],
    verify_csv: Union[str, Path],
    workers: int = 4,
    limit_sessions: Optional[int] = None,
    save_full_header: bool = False,
    include_private: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete metadata extraction for all selected MRI sessions."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError("Root data directory does not exist: %s" % root)

    verify_mr = load_verify_mr(verify_csv)
    sessions = sorted(verify_mr["session"].dropna().astype(str).unique())
    if limit_sessions is not None:
        sessions = sessions[:limit_sessions]

    # IMPORTANT: all merging/audit operations below use exactly the same session scope.
    # This prevents limited test runs from reporting every unprocessed cohort session as missing.
    selected_session_set = set(sessions)
    verify_scope = verify_mr.loc[verify_mr["session"].astype(str).isin(selected_session_set)].copy()

    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {
            ex.submit(_scan_one_session, session, root, save_full_header, include_private): session
            for session in sessions
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Scanning MRI sessions"):
            session = futures[fut]
            try:
                records.extend(fut.result())
            except Exception as exc:
                records.append(
                    _empty_record(
                        session,
                        None,
                        root / session,
                        "SESSION_PROCESSING_ERROR",
                        "%s: %s" % (type(exc).__name__, exc),
                    )
                )

    actual = pd.DataFrame(records)
    for col in ["series_instance_uid", "study_instance_uid", "series_description", "series_number"]:
        if col not in actual.columns:
            actual[col] = pd.NA

    series_metadata = _merge_verify(actual, verify_scope)

    # Keep the historical filename empty_folder_report.csv for compatibility, but
    # include any row requiring data retrieval, including partially missing series.
    empty_report = series_metadata.loc[
        series_metadata["requires_data_retrieval"].fillna(False)
    ].copy()

    audit = build_verify_vs_local_audit(verify_scope, actual)
    return series_metadata, empty_report, audit



def extract_metadata(
    root_dir: Union[str, Path],
    verify_csv: Optional[Union[str, Path]] = None,
    workers: int = 4,
    limit_sessions: Optional[int] = None,
    save_full_header: bool = False,
    include_private: bool = False,
    dataset_layout: str = "mdacc_xnat",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract standardized metadata for a supported dataset layout.

    ``mdacc_xnat`` preserves the validated XNAT + verification-table workflow.
    ``upmc_recursive`` and ``duke`` discover local DICOM series directly and use
    DICOM StudyInstanceUID/SeriesInstanceUID as logical identifiers.
    """
    layout = str(dataset_layout).strip().lower()
    if layout == "mdacc_xnat":
        if verify_csv is None or not str(verify_csv).strip():
            raise ValueError("verify_csv is required for dataset_layout='mdacc_xnat'")
        return extract_metadata_mdacc(
            root_dir=root_dir,
            verify_csv=verify_csv,
            workers=workers,
            limit_sessions=limit_sessions,
            save_full_header=save_full_header,
            include_private=include_private,
        )
    if limit_sessions is not None:
        raise ValueError("limit_sessions is currently supported only for mdacc_xnat")
    if save_full_header or include_private:
        raise ValueError("full-header export is not enabled by the generic dataset adapters")
    from .dataset_loaders import extract_generic_metadata
    return extract_generic_metadata(Path(root_dir), layout=layout, workers=workers)

def build_field_coverage(series_metadata: pd.DataFrame) -> pd.DataFrame:
    """Summarize how often each metadata field is populated."""
    rows = []
    n = len(series_metadata)
    for col in series_metadata.columns:
        values = series_metadata[col]
        non_missing = int(values.notna().sum())
        non_empty = int(values.dropna().astype(str).str.strip().ne("").sum())
        try:
            unique_nonempty = int(values.dropna().astype(str).str.strip().replace("", pd.NA).nunique(dropna=True))
        except Exception:
            unique_nonempty = pd.NA
        rows.append({
            "field": col,
            "rows": n,
            "non_missing_count": non_missing,
            "non_empty_count": non_empty,
            "coverage_pct": round((100.0 * non_empty / n), 2) if n else 0.0,
            "unique_non_empty": unique_nonempty,
        })
    return pd.DataFrame(rows).sort_values(["coverage_pct", "field"], ascending=[False, True])


def build_series_description_summary(series_metadata: pd.DataFrame) -> pd.DataFrame:
    """Count common MRI SeriesDescription values in the extracted local data."""
    if "series_description" not in series_metadata.columns:
        return pd.DataFrame(columns=["series_description", "count"])
    return (
        series_metadata.groupby("series_description", dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )


def save_tables(
    series_metadata: pd.DataFrame,
    empty_report: pd.DataFrame,
    audit: pd.DataFrame,
    out_dir: Union[str, Path],
    prefix: str = "",
    write_excel: bool = True,
) -> dict[str, Path]:
    """Save pipeline tables and return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pfx = "%s_" % prefix if prefix else ""

    paths = {
        "series_csv": out / ("%sseries_metadata.csv" % pfx),
        "empty_csv": out / ("%sempty_folder_report.csv" % pfx),
        "audit_csv": out / ("%sverify_vs_local_audit.csv" % pfx),
        "coverage_csv": out / ("%smetadata_field_coverage.csv" % pfx),
        "description_csv": out / ("%sseries_description_counts.csv" % pfx),
        "retrieval_csv": out / ("%sdata_retrieval_report.csv" % pfx),
    }
    coverage = build_field_coverage(series_metadata)
    description_summary = build_series_description_summary(series_metadata)
    if "requires_data_retrieval" in audit.columns:
        retrieval_report = audit.loc[audit["requires_data_retrieval"].fillna(False)].copy()
    else:
        retrieval_report = audit.iloc[0:0].copy()

    series_metadata.to_csv(paths["series_csv"], index=False)
    empty_report.to_csv(paths["empty_csv"], index=False)
    audit.to_csv(paths["audit_csv"], index=False)
    coverage.to_csv(paths["coverage_csv"], index=False)
    description_summary.to_csv(paths["description_csv"], index=False)
    retrieval_report.to_csv(paths["retrieval_csv"], index=False)

    if write_excel:
        xlsx = out / ("%smetadata_tables.xlsx" % pfx)
        with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
            excel_series = series_metadata.drop(columns=["full_header_json"], errors="ignore")
            excel_series.to_excel(writer, sheet_name="series_metadata", index=False)
            empty_report.drop(columns=["full_header_json"], errors="ignore").to_excel(
                writer, sheet_name="empty_folder_report", index=False
            )
            audit.to_excel(writer, sheet_name="verify_vs_local_audit", index=False)
            coverage.to_excel(writer, sheet_name="field_coverage", index=False)
            description_summary.to_excel(writer, sheet_name="series_descriptions", index=False)
            retrieval_report.to_excel(writer, sheet_name="data_retrieval_report", index=False)
        paths["xlsx"] = xlsx

    return paths
