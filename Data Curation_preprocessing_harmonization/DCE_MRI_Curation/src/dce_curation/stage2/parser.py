"""Historical temporal phase assignment and curated metadata parsing."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from bisect import bisect_left
from decimal import Decimal, InvalidOperation
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import pydicom
    from pydicom.datadict import tag_for_keyword
except Exception:  # header fallback is optional until needed
    pydicom = None
    tag_for_keyword = None


CURATED_NEEDED = [
    "FilePath", "AccessionNumber", "PatientID", "SeriesNumber", "StudyDate",
    "SeriesTime", "SeriesDescription", "StudyDescription", "Manufacturer",
    "ManufacturerModelName", "SliceThickness", "PixelSpacing_1", "PixelSpacing_2",
    "ImagesInAcquisition", "AcquisitionNumber", "numScansInSeries", "RepetitionTime",
    "StudyInstanceUID", "SeriesInstanceUID",
]

HEADER_KEYWORDS = [
    "SeriesInstanceUID", "InstanceNumber", "ImagePositionPatient", "SliceLocation",
    "TemporalPositionIdentifier", "NumberOfTemporalPositions", "AcquisitionNumber",
    "AcquisitionTime", "ContentTime", "SeriesTime", "ImagesInAcquisition",
]


def clean(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none", "nat"} else s


def to_int(v: Any) -> Optional[int]:
    s = clean(v)
    if not s:
        return None
    try:
        x = float(s)
        if not math.isfinite(x):
            return None
        return int(round(x))
    except Exception:
        return None


def to_float(v: Any) -> Optional[float]:
    s = clean(v)
    if not s:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def phase_label(n: Optional[int]) -> str:
    if n is None:
        return "UNRESOLVED"
    return "PRE" if n == 0 else f"POST_{n}"


def parse_tm_seconds(v: Any) -> Optional[float]:
    """Parse DICOM TM-like values such as 44929, 044929, 182820.892000."""
    s = clean(v).replace(":", "")
    if not s:
        return None
    try:
        if "." in s:
            main, frac = s.split(".", 1)
            frac_sec = float("0." + re.sub(r"\D", "", frac)) if frac else 0.0
        else:
            main, frac_sec = s, 0.0
        main = re.sub(r"\D", "", main)
        if not main:
            return None
        main = main.zfill(6)
        hh, mm, ss = int(main[-6:-4]), int(main[-4:-2]), int(main[-2:])
        if hh > 23 or mm > 59 or ss > 60:
            return None
        return hh * 3600 + mm * 60 + ss + frac_sec
    except Exception:
        return None


def circular_time_key(times: Dict[str, Optional[float]]) -> Dict[str, float]:
    """Normalize a set of clock times across a possible midnight rollover."""
    vals = [x for x in times.values() if x is not None]
    if not vals:
        return {k: float("inf") for k in times}
    span = max(vals) - min(vals)
    out: Dict[str, float] = {}
    if span > 12 * 3600:
        for k, x in times.items():
            out[k] = float("inf") if x is None else (x + 24 * 3600 if x < 12 * 3600 else x)
    else:
        out = {k: (float("inf") if x is None else x) for k, x in times.items()}
    return out


def parse_explicit_phase(desc: Any) -> Optional[int]:
    """Extract explicit temporal phase from a series description when present."""
    s = clean(desc).lower()
    if not s:
        return None
    if re.search(r"\bpre(?:[-_ ]?contrast)?\b", s) or re.search(r"\bdyn(?:amic)?\s*pre\b", s):
        return 0
    patterns = [
        r"\bph(?:ase)?\s*[_/-]?\s*(\d+)\b",
        r"\bpost\s*[_/-]?\s*(\d+)\b",
        r"\b(\d+)(?:st|nd|rd|th)\s*pass\b",
        r"\bpass\s*(\d+)\b",
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return int(m.group(1))
    return None


def balanced_partition(counts: Sequence[int], tolerance: float = 0.15) -> bool:
    vals = [int(x) for x in counts if x is not None]
    if not vals:
        return False
    med = sorted(vals)[len(vals) // 2]
    if med <= 0:
        return False
    return max(abs(x - med) for x in vals) <= max(2, tolerance * med)


def ordinal_map(values: Iterable[Any]) -> Dict[str, int]:
    nums: List[Tuple[float, str]] = []
    strs: List[str] = []
    for v in values:
        s = clean(v)
        if not s:
            continue
        try:
            nums.append((float(s), s))
        except Exception:
            strs.append(s)
    if nums and not strs:
        ordered = [s for _, s in sorted(set(nums), key=lambda z: (z[0], z[1]))]
    else:
        ordered = sorted(set([s for _, s in nums] + strs))
    return {v: i for i, v in enumerate(ordered)}


def infer_storage_pattern(series_phase_counts: Sequence[int]) -> str:
    vals = [v for v in series_phase_counts if v is not None and v > 0]
    if not vals:
        return "UNRESOLVED"
    if len(vals) == 1:
        return "ALL_PHASES_COMBINED_SINGLE_SERIES" if vals[0] > 1 else "SINGLE_PHASE_ONLY"
    if all(v == 1 for v in vals):
        return "ALREADY_SPLIT_BY_SERIES"
    if sum(v > 1 for v in vals) == 1 and any(v == 1 for v in vals):
        return "MIXED_SPLIT_AND_COMBINED"
    return "MULTIPLE_COMBINED_SERIES"


def load_finalized_selections(xlsx_paths: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    finals, details = [], []
    for p in xlsx_paths:
        p = str(p)
        fr = pd.read_excel(p, sheet_name="Final Results", dtype=str).fillna("")
        de = pd.read_excel(p, sheet_name="Phase Details", dtype=str).fillna("")
        fr["SourceWorkbook"] = os.path.basename(p)
        de["SourceWorkbook"] = os.path.basename(p)
        finals.append(fr)
        details.append(de)
    final = pd.concat(finals, ignore_index=True)
    detail = pd.concat(details, ignore_index=True)

    # Keep only finalized automatic selections. Manual-review/no-target rows are QC output only.
    auto = final[(final["Final status"] == "Automatic") & (final["Target Type"] != "no_target_found")].copy()
    keep = ["Session", "Target Type", "DCE Orientation", "Final Phase Count", "Phase Count Source",
            "Phase Count QC", "Resolution rule", "Confidence", "SourceWorkbook"]
    auto_small = auto[keep].drop_duplicates(subset=["Session"], keep="last")
    detail = detail.merge(auto_small, on=["Session", "SourceWorkbook"], how="inner", suffixes=("", "_exam"))

    detail["SeriesExpectedPhases"] = detail["Final Series Phase Count"].map(to_int)
    detail["ExamExpectedPhases"] = detail["Final Phase Count"].map(to_int)
    detail["GroupIndexInt"] = detail["Group Index"].map(to_int)
    detail["GroupSizeInt"] = detail["Group Size"].map(to_int)
    detail["SeriesInstanceUID"] = detail["SeriesInstanceUID"].map(clean)

    # Storage pattern is determined from the phase-characterization results already produced by the old pipeline.
    patt = {}
    for sess, g in detail.groupby("Session", sort=False):
        patt[sess] = infer_storage_pattern(g["SeriesExpectedPhases"].tolist())
    detail["StoragePattern"] = detail["Session"].map(patt)

    # Safety: a SeriesInstanceUID should point to only one finalized exam.
    dup = detail.groupby("SeriesInstanceUID")["Session"].nunique()
    bad = dup[dup > 1]
    if len(bad):
        raise RuntimeError(f"{len(bad)} SeriesInstanceUID(s) appear in more than one finalized exam; cannot safely join.")

    return final, auto, detail


def build_upmc_uid_alias_map(
    curated_csv: str,
    selected_full_uids: set[str],
    chunksize: int,
    tolerance: Decimal = Decimal("1e-12"),
):
    """
    Build a mapping:

        shortened curated CSV SeriesInstanceUID
            ->
        full SeriesInstanceUID from finalized UPMC Excel

    UPMC curated metadata historically stored SeriesInstanceUIDs after
    floating-point conversion, so the string values have lost precision.

    We recover the correspondence using Decimal nearest-neighbor matching
    with a strict tolerance. Ambiguous matches and collisions are rejected.
    """

    csv_uids = set()

    for chunk in pd.read_csv(
        curated_csv,
        dtype=str,
        usecols=["SeriesInstanceUID"],
        chunksize=chunksize,
        low_memory=False,
        keep_default_na=False,
    ):
        for uid in chunk["SeriesInstanceUID"].tolist():
            uid = clean(uid)
            if uid:
                csv_uids.add(uid)

    numeric_csv = []

    for uid in csv_uids:
        try:
            numeric_csv.append((Decimal(uid), uid))
        except InvalidOperation:
            continue

    numeric_csv.sort(key=lambda x: x[0])
    values = [x[0] for x in numeric_csv]

    short_to_full = {}
    unmatched = []

    for full_uid in sorted(selected_full_uids):

        try:
            target = Decimal(full_uid)
        except InvalidOperation:
            unmatched.append(full_uid)
            continue

        pos = bisect_left(values, target)

        candidates = []

        if pos < len(numeric_csv):
            candidates.append(numeric_csv[pos])

        if pos > 0:
            candidates.append(numeric_csv[pos - 1])

        if not candidates:
            unmatched.append(full_uid)
            continue

        candidates.sort(
            key=lambda x: abs(x[0] - target)
        )

        best_value, short_uid = candidates[0]
        best_diff = abs(best_value - target)

        # Require a unique nearest match.
        if len(candidates) > 1:
            second_diff = abs(candidates[1][0] - target)

            if second_diff == best_diff:
                unmatched.append(full_uid)
                continue

        # Reject anything that is not just floating-point precision loss.
        if best_diff > tolerance:
            unmatched.append(full_uid)
            continue

        # Safety check: one shortened UID must map to exactly one full UID.
        if short_uid in short_to_full:
            if short_to_full[short_uid] != full_uid:
                raise RuntimeError(
                    "UPMC UID collision: curated UID "
                    f"{short_uid} maps to both "
                    f"{short_to_full[short_uid]} and {full_uid}"
                )

        short_to_full[short_uid] = full_uid

    return short_to_full, unmatched


def load_selected_curated(
    curated_csv: str,
    selected_uids: set[str],
    chunksize: int,
    uid_alias_map=None,
) -> pd.DataFrame:
    # Determine which expected columns really exist without loading the large file.
    header = pd.read_csv(curated_csv, nrows=0)
    present = [c for c in CURATED_NEEDED if c in header.columns]
    required = {"FilePath", "SeriesInstanceUID"}
    missing = required - set(present)
    if missing:
        raise RuntimeError(f"Curated CSV is missing required columns: {sorted(missing)}")

    parts: List[pd.DataFrame] = []
    for chunk in pd.read_csv(
        curated_csv, dtype=str, usecols=present, chunksize=chunksize,
        low_memory=False, keep_default_na=False
    ):
        mask = chunk["SeriesInstanceUID"].astype(str).isin(selected_uids)

        if mask.any():
            selected = chunk.loc[mask].copy()

            # UPMC only:
            # preserve the shortened UID stored in Jonah's curated CSV,
            # then restore SeriesInstanceUID to the original full UID from
            # the finalized DCE-identification Excel workbook.
            if uid_alias_map:
                selected["OriginalSeriesInstanceUID"] = (
                    selected["SeriesInstanceUID"].astype(str)
                )

                selected["SeriesInstanceUID"] = (
                    selected["OriginalSeriesInstanceUID"]
                    .map(uid_alias_map)
                    .fillna("")
                )

            parts.append(selected)

    if not parts:
        cols = list(present)

        if uid_alias_map:
            cols.append("OriginalSeriesInstanceUID")

        return pd.DataFrame(columns=cols)

    return pd.concat(parts, ignore_index=True)


def _tag_list():
    if pydicom is None or tag_for_keyword is None:
        return None
    keywords = list(HEADER_KEYWORDS)
    if "InstanceCreationTime" not in keywords:
        keywords.append("InstanceCreationTime")
    return [tag_for_keyword(k) for k in keywords if tag_for_keyword(k) is not None]


def _position_key(v: Any, slice_location: Any = None) -> str:
    try:
        vals = [float(x) for x in v]
        if len(vals) >= 3:
            return "IPP:" + ",".join(f"{x:.3f}" for x in vals[:3])
    except Exception:
        pass
    sl = to_float(slice_location)
    if sl is not None:
        return f"SL:{sl:.3f}"
    return ""


def read_one_header(path: str, expected_uid: str = "") -> Dict[str, Any]:
    rec = {
        "FilePath": path, "HeaderReadOK": False, "HeaderUIDMatch": False,
        "HeaderSeriesUID": "", "InstanceNumber": "", "PositionKey": "",
        "TemporalPositionIdentifier": "", "NumberOfTemporalPositions": "",
        "HeaderAcquisitionNumber": "", "AcquisitionTime": "", "ContentTime": "",
        "HeaderSeriesTime": "", "InstanceCreationTime": "",
        "ImagesInAcquisitionHeader": "", "HeaderError": "",
    }
    if pydicom is None:
        rec["HeaderError"] = "pydicom_not_available"
        return rec
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=_tag_list(), force=True)
        rec["HeaderReadOK"] = True
        uid = clean(getattr(ds, "SeriesInstanceUID", ""))
        rec["HeaderSeriesUID"] = uid
        rec["HeaderUIDMatch"] = (not expected_uid) or (uid == expected_uid)
        rec["InstanceNumber"] = clean(getattr(ds, "InstanceNumber", ""))
        rec["PositionKey"] = _position_key(
            getattr(ds, "ImagePositionPatient", None), getattr(ds, "SliceLocation", None)
        )
        rec["TemporalPositionIdentifier"] = clean(getattr(ds, "TemporalPositionIdentifier", ""))
        rec["NumberOfTemporalPositions"] = clean(getattr(ds, "NumberOfTemporalPositions", ""))
        rec["HeaderAcquisitionNumber"] = clean(getattr(ds, "AcquisitionNumber", ""))
        rec["AcquisitionTime"] = clean(getattr(ds, "AcquisitionTime", ""))
        rec["ContentTime"] = clean(getattr(ds, "ContentTime", ""))
        rec["HeaderSeriesTime"] = clean(getattr(ds, "SeriesTime", ""))
        rec["InstanceCreationTime"] = clean(getattr(ds, "InstanceCreationTime", ""))
        rec["ImagesInAcquisitionHeader"] = clean(getattr(ds, "ImagesInAcquisition", ""))
    except Exception as e:
        rec["HeaderError"] = f"{type(e).__name__}:{e}"
    return rec


def read_headers(df: pd.DataFrame, uid: str, workers: int) -> pd.DataFrame:
    paths = df["FilePath"].astype(str).tolist()
    if pydicom is None:
        raise RuntimeError("DICOM header fallback was required, but pydicom is not installed.")
    if workers <= 1:
        rows = [read_one_header(p, uid) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(lambda p: read_one_header(p, uid), paths))
    return pd.DataFrame(rows)


@dataclass
class SeriesAssignment:
    labels: pd.Series
    method: str
    confidence: str
    flags: List[str]
    header_df: Optional[pd.DataFrame] = None


def assign_by_curated_acquisition_number(df: pd.DataFrame, expected: int) -> Optional[SeriesAssignment]:
    if "AcquisitionNumber" not in df.columns or expected <= 1:
        return None
    vals = df["AcquisitionNumber"].map(clean)
    populated = vals.ne("")
    coverage = populated.mean() if len(vals) else 0.0
    uniques = vals[populated].unique().tolist()
    if coverage < 0.95 or len(uniques) != expected:
        return None
    counts = vals[populated].value_counts().tolist()
    amap = ordinal_map(uniques)
    labels = vals.map(lambda x: amap.get(x) if x else None)
    flags: List[str] = []
    # AcquisitionNumber is a strong GROUPING cue when it partitions the series into
    # the expected number of similarly sized volumes, but its numeric value/order is
    # not assumed to equal the temporal phase. Until header time/TPI confirms the
    # ordering, confidence is medium rather than high.
    conf = "medium"
    if not balanced_partition(counts):
        flags.append("ACQNUM_PHASE_COUNTS_UNBALANCED")
    return SeriesAssignment(labels, "CURATED_ACQUISITION_NUMBER_ORDINAL_UNVERIFIED", conf, flags)


def verify_curated_acq_order_with_representative_headers(
    df: pd.DataFrame, assignment: SeriesAssignment, uid: str
) -> SeriesAssignment:
    """Verify/order AcquisitionNumber groups using one DICOM header per group.

    This keeps the common fast path cheap (roughly one header read per phase), while
    avoiding the unsafe assumption that AcquisitionNumber's numeric order is always
    temporal order.
    """
    if pydicom is None or "AcquisitionNumber" not in df.columns:
        return assignment
    vals = df["AcquisitionNumber"].map(clean)
    groups = [x for x in vals.unique().tolist() if x]
    reps: List[Dict[str, Any]] = []
    for g in groups:
        sub = df[vals == g]
        if sub.empty:
            continue
        rec = read_one_header(clean(sub.iloc[0].get("FilePath")), uid)
        rec["CuratedAcquisitionNumber"] = g
        reps.append(rec)
    if len(reps) != len(groups) or not all(r.get("HeaderReadOK") and r.get("HeaderUIDMatch") for r in reps):
        assignment.flags.append("ACQNUM_ORDER_NOT_HEADER_VERIFIED")
        return assignment

    # Prefer explicit TemporalPositionIdentifier when available.
    #
    # Important GE/VIBRANT pattern:
    #   - one complete stack has no TPI / NumberOfTemporalPositions
    #   - subsequent dynamic stacks have TPI = 1..K
    #   - NumberOfTemporalPositions = K on those dynamic stacks
    #
    # In that situation, the no-TPI stack is the separate PRE volume and
    # TPI 1..K correspond to POST_1..POST_K. Do NOT fall back to per-slice
    # AcquisitionTime ordering because slice-level times can overlap heavily
    # across reconstructed temporal volumes.
    tpi = {
        r["CuratedAcquisitionNumber"]:
        clean(r.get("TemporalPositionIdentifier"))
        for r in reps
    }

    tpi_vals = [v for v in tpi.values() if v]

    order_map: Optional[Dict[str, int]] = None
    method_suffix = ""

    # Case 1: every acquisition group has a distinct TPI.
    if (
        len(tpi_vals) == len(groups)
        and len(set(tpi_vals)) == len(groups)
    ):
        tmap = ordinal_map(tpi_vals)
        order_map = {
            g: tmap[tpi[g]]
            for g in groups
        }
        method_suffix = "TPI"

    else:
        # Case 2: one separate PRE stack has no TPI, while the remaining
        # acquisition groups are dynamic TPI 1..K.
        missing_tpi_groups = [
            g for g in groups
            if not tpi.get(g)
        ]

        present_tpi_groups = [
            g for g in groups
            if tpi.get(g)
        ]

        partial_tpi_pre_detected = False

        if (
            len(missing_tpi_groups) == 1
            and len(present_tpi_groups) == len(groups) - 1
        ):
            tpi_int = {
                g: to_int(tpi[g])
                for g in present_tpi_groups
            }

            expected_dynamic_tpi = list(
                range(1, len(groups))
            )

            contiguous_tpi = (
                all(v is not None for v in tpi_int.values())
                and sorted(tpi_int.values())
                == expected_dynamic_tpi
            )

            rep_by_group = {
                r["CuratedAcquisitionNumber"]: r
                for r in reps
            }

            # NumberOfTemporalPositions should equal the number of
            # post-contrast dynamic volumes.
            ntp_values = [
                to_int(
                    rep_by_group[g].get(
                        "NumberOfTemporalPositions"
                    )
                )
                for g in present_tpi_groups
            ]

            ntp_support = (
                all(v is not None for v in ntp_values)
                and set(ntp_values)
                == {len(groups) - 1}
            )

            # The separate PRE stack should also precede the TPI stacks
            # in InstanceNumber space when InstanceNumber is available.
            pre_group = missing_tpi_groups[0]

            pre_instance = to_int(
                rep_by_group[pre_group].get(
                    "InstanceNumber"
                )
            )

            post_instances = [
                to_int(
                    rep_by_group[g].get(
                        "InstanceNumber"
                    )
                )
                for g in present_tpi_groups
            ]

            instance_support = (
                pre_instance is not None
                and all(
                    v is not None
                    for v in post_instances
                )
                and pre_instance < min(post_instances)
            )

            if (
                contiguous_tpi
                and ntp_support
                and instance_support
            ):
                order_map = {
                    pre_group: 0
                }

                for g in present_tpi_groups:
                    order_map[g] = tpi_int[g]

                method_suffix = "PRE_PLUS_TPI"
                partial_tpi_pre_detected = True

        if partial_tpi_pre_detected:
            assignment.flags.append(
                "ACQNUM_PARTIAL_TPI_SEPARATE_PRE_DETECTED"
            )

        else:
            times_raw: Dict[str, Optional[float]] = {}
            for r in reps:
                g = r["CuratedAcquisitionNumber"]
                tm = (
                    r.get("AcquisitionTime")
                    or r.get("ContentTime")
                )
                times_raw[g] = parse_tm_seconds(tm)

            norm = circular_time_key(times_raw)

            finite = [
                v for v in norm.values()
                if math.isfinite(v)
            ]

            if (
                len(finite) == len(groups)
                and len(set(finite)) == len(groups)
            ):
                ordered = [
                    g for g, _ in sorted(
                        norm.items(),
                        key=lambda kv: kv[1]
                    )
                ]

                order_map = {
                    g: i
                    for i, g in enumerate(ordered)
                }

                method_suffix = "TIME"

    if order_map is None:
        assignment.flags.append("ACQNUM_GROUPING_VALID_ORDER_UNVERIFIED")
        return assignment

    assignment.labels = vals.map(lambda x: order_map.get(x) if x else None)
    assignment.method = f"CURATED_ACQUISITION_NUMBER_GROUPS_HEADER_{method_suffix}_ORDER"
    if "ACQNUM_PHASE_COUNTS_UNBALANCED" not in assignment.flags:
        assignment.confidence = "high"
    assignment.flags.append("ACQNUM_GROUPING_HEADER_ORDER_VERIFIED")
    return assignment


def assign_by_header_temporal_tags(h: pd.DataFrame, expected: int) -> Optional[SeriesAssignment]:
    if expected <= 1:
        return None
    vals = h["TemporalPositionIdentifier"].map(clean)
    ok = h["HeaderReadOK"].astype(bool) & h["HeaderUIDMatch"].astype(bool)
    populated = ok & vals.ne("")
    coverage = populated.mean() if len(h) else 0.0
    uniques = vals[populated].unique().tolist()
    if coverage >= 0.90 and len(uniques) == expected:
        mp = ordinal_map(uniques)
        labels = vals.map(lambda x: mp.get(x) if x else None)
        counts = labels.dropna().value_counts().tolist()
        flags = [] if balanced_partition(counts) else ["TPI_PHASE_COUNTS_UNBALANCED"]
        conf = "high" if not flags and coverage >= 0.98 else "medium"
        return SeriesAssignment(labels, "HEADER_TEMPORAL_POSITION_IDENTIFIER", conf, flags, h)
    return None


def assign_by_header_acquisition_number(h: pd.DataFrame, expected: int) -> Optional[SeriesAssignment]:
    vals = h["HeaderAcquisitionNumber"].map(clean)
    ok = h["HeaderReadOK"].astype(bool) & h["HeaderUIDMatch"].astype(bool)
    populated = ok & vals.ne("")
    coverage = populated.mean() if len(h) else 0.0
    uniques = vals[populated].unique().tolist()
    if coverage >= 0.95 and len(uniques) == expected:
        mp = ordinal_map(uniques)
        labels = vals.map(lambda x: mp.get(x) if x else None)
        counts = labels.dropna().value_counts().tolist()
        flags = [] if balanced_partition(counts) else ["HEADER_ACQNUM_PHASE_COUNTS_UNBALANCED"]
        conf = "high" if not flags else "medium"
        return SeriesAssignment(labels, "HEADER_ACQUISITION_NUMBER_ORDINAL", conf, flags, h)
    return None


def _temporal_sort_tuple(row: pd.Series) -> Tuple[float, float, float, float, str]:
    tm = parse_tm_seconds(row.get("AcquisitionTime"))
    if tm is None:
        tm = parse_tm_seconds(row.get("ContentTime"))
    tpi = to_float(row.get("TemporalPositionIdentifier"))
    acq = to_float(row.get("HeaderAcquisitionNumber"))
    inst = to_float(row.get("InstanceNumber"))
    return (
        tm if tm is not None else float("inf"),
        tpi if tpi is not None else float("inf"),
        acq if acq is not None else float("inf"),
        inst if inst is not None else float("inf"),
        clean(row.get("FilePath")),
    )


def assign_by_spatial_cycles(h: pd.DataFrame, expected: int) -> Optional[SeriesAssignment]:
    if expected <= 1:
        return None
    ok = h["HeaderReadOK"].astype(bool) & h["HeaderUIDMatch"].astype(bool)
    pos = h["PositionKey"].map(clean)
    valid = ok & pos.ne("")
    coverage = valid.mean() if len(h) else 0.0
    if coverage < 0.85:
        return None
    counts = pos[valid].value_counts()
    if counts.empty:
        return None
    complete_positions = set(counts[counts == expected].index)
    complete_fraction = len(complete_positions) / len(counts)
    if complete_fraction < 0.75:
        return None

    labels = pd.Series([None] * len(h), index=h.index, dtype=object)
    # Rank repeated occurrences at each complete spatial position by temporal metadata.
    for pk in complete_positions:
        idx = h.index[valid & (pos == pk)].tolist()
        idx = sorted(idx, key=lambda i: _temporal_sort_tuple(h.loc[i]))
        if len(idx) == expected:
            for rank, i in enumerate(idx):
                labels.loc[i] = rank

    flags: List[str] = []
    # Learn deterministic tag->rank mappings from complete positions to rescue files at
    # incomplete positions when a small number of slices is missing.
    for col in ["TemporalPositionIdentifier", "HeaderAcquisitionNumber"]:
        mapping: Dict[str, set] = defaultdict(set)
        for i in h.index:
            if labels.loc[i] is None:
                continue
            v = clean(h.at[i, col])
            if v:
                mapping[v].add(int(labels.loc[i]))
        stable = {v: next(iter(rs)) for v, rs in mapping.items() if len(rs) == 1}
        if stable:
            for i in h.index:
                if labels.loc[i] is None:
                    v = clean(h.at[i, col])
                    if v in stable:
                        labels.loc[i] = stable[v]

    unresolved = labels.isna().sum()
    if unresolved:
        flags.append(f"SPATIAL_CYCLE_UNRESOLVED_FILES={unresolved}")
    if complete_fraction < 0.95:
        flags.append(f"INCOMPLETE_SPATIAL_POSITIONS={1-complete_fraction:.3f}")

    assigned = labels.dropna().astype(int)
    if assigned.empty or assigned.nunique() != expected:
        return None
    phase_counts = assigned.value_counts().sort_index().tolist()
    if not balanced_partition(phase_counts, tolerance=0.20):
        flags.append("SPATIAL_PHASE_COUNTS_UNBALANCED")
    conf = "high" if not flags and coverage >= 0.95 else "medium"
    return SeriesAssignment(labels, "HEADER_REPEATED_SPATIAL_CYCLES", conf, flags, h)



def assign_by_header_pre_plus_tpi_expected3_override(
    h: pd.DataFrame,
    expected: int,
) -> Optional[SeriesAssignment]:
    """
    Narrow override for cases where the finalized phase-count estimate says 3,
    but DICOM headers unambiguously encode:

        Acq 1 -> PRE      (no TPI / no NTP)
        Acq 2 -> POST_1   (TPI=1, NTP=3)
        Acq 3 -> POST_2   (TPI=2, NTP=3)
        Acq 4 -> POST_3   (TPI=3, NTP=3)

    This represents 1 PRE + 3 POST phases = 4 total temporal phases.
    Trigger only when every readable/selected DICOM follows the exact pattern.
    """
    if expected != 3 or h.empty:
        return None

    ok = (
        h["HeaderReadOK"].astype(bool)
        & h["HeaderUIDMatch"].astype(bool)
    )

    # Require every selected file to have a valid matching header.
    if not ok.all():
        return None

    acq = h["HeaderAcquisitionNumber"].map(
        lambda x: to_int(clean(x))
    )
    tpi = h["TemporalPositionIdentifier"].map(
        lambda x: to_int(clean(x))
    )
    ntp = h["NumberOfTemporalPositions"].map(
        lambda x: to_int(clean(x))
    )

    # AcquisitionNumber must be populated everywhere and be exactly 1..4.
    if acq.isna().any():
        return None

    if set(acq.astype(int).unique().tolist()) != {1, 2, 3, 4}:
        return None

    # PRE: Acq 1 must have no TPI and no NTP.
    g1 = acq == 1

    if not g1.any():
        return None

    if tpi[g1].notna().any():
        return None

    if ntp[g1].notna().any():
        return None

    # POST phases: exact Acq -> TPI relationship and NTP=3.
    for acq_num, expected_tpi in [(2, 1), (3, 2), (4, 3)]:
        g = acq == acq_num

        if not g.any():
            return None

        if tpi[g].isna().any() or ntp[g].isna().any():
            return None

        if not (tpi[g].astype(int) == expected_tpi).all():
            return None

        if not (ntp[g].astype(int) == 3).all():
            return None

    phase_map = {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
    }

    labels = acq.map(phase_map)

    return SeriesAssignment(
        labels,
        "HEADER_PRE_PLUS_TPI_EXPECTED3_TO_4_OVERRIDE",
        "high",
        [
            "EXPECTED_PHASE_COUNT_3_OVERRIDDEN_BY_HEADER_PRE_PLUS_3_POST"
        ],
        h,
    )


def assign_combined_series(
    df: pd.DataFrame,
    expected: int,
    uid: str,
    workers: int,
    use_header_fallback: bool,
) -> SeriesAssignment:
    if expected <= 1:
        return SeriesAssignment(pd.Series([0] * len(df), index=df.index), "SERIES_LEVEL_SINGLE_PHASE", "high", [])

    # Fast path: exactly the evidence advisor mentioned, but treated as an ordinal
    # grouping rather than assuming AcquisitionNumber equals phase number.
    a = assign_by_curated_acquisition_number(df, expected)
    if a is not None and use_header_fallback:
        a = verify_curated_acq_order_with_representative_headers(df, a, uid)
        if a.confidence == "high":
            return a

    if not use_header_fallback:
        if a is not None:
            return a
        return SeriesAssignment(pd.Series([None] * len(df), index=df.index), "UNRESOLVED", "low", ["HEADER_FALLBACK_DISABLED"])

    h = read_headers(df, uid, workers)
    # align headers back to df row order (read_headers preserves input order)
    h.index = df.index
    read_fail = int((~h["HeaderReadOK"].astype(bool)).sum())
    uid_bad = int((h["HeaderReadOK"].astype(bool) & ~h["HeaderUIDMatch"].astype(bool)).sum())

    # Very narrow override: the old finalized phase-count estimator may report
    # 3 when headers unambiguously encode PRE + three POST phases.
    header_override = assign_by_header_pre_plus_tpi_expected3_override(
        h,
        expected,
    )

    if header_override is not None:
        return header_override

    for fn in (assign_by_header_temporal_tags, assign_by_header_acquisition_number, assign_by_spatial_cycles):
        out = fn(h, expected)
        if out is not None:
            if read_fail:
                out.flags.append(f"HEADER_READ_FAILURES={read_fail}")
            if uid_bad:
                out.flags.append(f"HEADER_UID_MISMATCHES={uid_bad}")
            # If curated AcquisitionNumber produced a medium-confidence partition and
            # the header method agrees exactly, upgrade confidence.
            if a is not None:
                aa = a.labels
                bb = out.labels
                both = aa.notna() & bb.notna()
                if both.any() and (aa[both].astype(int) == bb[both].astype(int)).mean() >= 0.99:
                    out.flags.append("CURATED_ACQNUM_CONFIRMED_BY_HEADER")
                    if out.labels.notna().mean() >= 0.98:
                        out.confidence = "high"
            return out

    if a is not None:
        a.flags.extend(["HEADER_FALLBACK_DID_NOT_PROVIDE_STRONGER_PARTITION"])
        if read_fail:
            a.flags.append(f"HEADER_READ_FAILURES={read_fail}")
        return a

    return SeriesAssignment(
        pd.Series([None] * len(df), index=df.index),
        "UNRESOLVED", "low",
        ["NO_RELIABLE_PHASE_PARTITION", f"HEADER_READ_FAILURES={read_fail}", f"HEADER_UID_MISMATCHES={uid_bad}"],
        h,
    )


def series_block_order(exam_rows: pd.DataFrame, series_meta: pd.DataFrame, workers: int) -> Tuple[List[str], Dict[str, int], List[str]]:
    """Return selected series ordered in temporal sequence plus any explicit phase anchors."""
    flags: List[str] = []
    uids = series_meta["SeriesInstanceUID"].tolist()
    explicit: Dict[str, int] = {}
    for _, r in series_meta.iterrows():
        p = parse_explicit_phase(r.get("Series Description"))
        if p is not None:
            explicit[r["SeriesInstanceUID"]] = p

    # If all one-phase series have an unambiguous complete explicit labeling, trust it.
    all_single = all((to_int(x) or 0) == 1 for x in series_meta["SeriesExpectedPhases"])
    if all_single:
        # common pattern: base "ax dynamic" plus Ph1/Ph2/...; infer the single unlabeled base as PRE.
        unanchored = [u for u in uids if u not in explicit]
        if len(unanchored) == 1 and set(explicit.values()) == set(range(1, len(uids))):
            explicit[unanchored[0]] = 0
        if len(explicit) == len(uids) and len(set(explicit.values())) == len(uids):
            ordered = [u for u, _ in sorted(explicit.items(), key=lambda kv: kv[1])]
            return ordered, explicit, flags

    # For already-split one-phase-per-series exams, AcquisitionNumber can be
    # a strong temporal-order signal, but only under a strict consistency check.
    #
    # Trust it ONLY when:
    #   1) every DICOM row in every selected series has a numeric AcquisitionNumber,
    #   2) AcquisitionNumber is constant within each series,
    #   3) the series-level values are unique, and
    #   4) the values are exactly 1..N.
    #
    # This avoids assuming AcquisitionNumber is generally reliable while safely
    # handling cases where it clearly encodes the separated temporal phases.
    if all_single:
        acq_by_uid: Dict[str, int] = {}
        acq_order_valid = True

        for uid in uids:
            g = exam_rows[
                exam_rows["SeriesInstanceUID"] == uid
            ]

            vals: List[int] = []

            for x in g.get(
                "AcquisitionNumber",
                pd.Series(dtype=str)
            ).tolist():

                sx = clean(x)

                if not sx:
                    acq_order_valid = False
                    break

                v = to_int(sx)

                if v is None:
                    acq_order_valid = False
                    break

                vals.append(v)

            if not acq_order_valid:
                break

            # Require every row to contribute a valid value and require the
            # AcquisitionNumber to be constant throughout this series.
            if len(vals) != len(g) or len(set(vals)) != 1:
                acq_order_valid = False
                break

            acq_by_uid[uid] = vals[0]

        if (
            acq_order_valid
            and len(acq_by_uid) == len(uids)
            and len(set(acq_by_uid.values())) == len(uids)
            and set(acq_by_uid.values()) == set(range(1, len(uids) + 1))
        ):
            ordered = sorted(
                uids,
                key=lambda u: acq_by_uid[u],
            )

            flags.append(
                "SERIES_ORDER_USED_CONSECUTIVE_ACQNUM_1_TO_N"
            )

            return ordered, explicit, flags

    # Narrow fallback for a rare already-split pattern:
    #
    #     AcquisitionNumber = [1, 1, 2, ..., N-1]
    #
    # Do NOT generally trust duplicate AcquisitionNumber values. Accept this
    # pattern only when:
    #   * every selected series is one phase,
    #   * AcquisitionNumber is constant within every series,
    #   * the only duplication is exactly two series with AcquisitionNumber 1,
    #   * all selected series contain the same number of DICOM files,
    #   * every DICOM header can be read and matches the expected series UID,
    #   * InstanceCreationTime is available for every series, and
    #   * ordering by InstanceCreationTime yields exactly [1,1,2,...,N-1].
    #
    # This handles a rare Siemens-style separated PRE/POST sequence while
    # avoiding a general assumption that AcquisitionNumber is always reliable.
    if (
        all_single
        and acq_order_valid
        and len(acq_by_uid) == len(uids)
        and len(uids) >= 3
        and sorted(acq_by_uid.values())
            == [1, 1] + list(range(2, len(uids)))
    ):
        creation_time_by_uid: Dict[str, float] = {}
        dicom_count_by_uid: Dict[str, int] = {}
        duplicate_acq1_valid = True

        for uid in uids:
            g = exam_rows[
                exam_rows["SeriesInstanceUID"] == uid
            ].copy()

            dicom_count_by_uid[uid] = len(g)

            if g.empty:
                duplicate_acq1_valid = False
                break

            h = read_headers(
                g,
                uid,
                workers,
            )

            if (
                len(h) != len(g)
                or not h["HeaderReadOK"].astype(bool).all()
                or not h["HeaderUIDMatch"].astype(bool).all()
            ):
                duplicate_acq1_valid = False
                break

            creation_times = []

            for x in h.get(
                "InstanceCreationTime",
                pd.Series(dtype=str),
            ).tolist():

                t = parse_tm_seconds(clean(x))

                if t is not None:
                    creation_times.append(t)

            if not creation_times:
                duplicate_acq1_valid = False
                break

            # Use the earliest DICOM creation time as a conservative
            # series-level creation-time anchor.
            creation_time_by_uid[uid] = min(
                creation_times
            )

        equal_nonzero_counts = (
            len(dicom_count_by_uid) == len(uids)
            and bool(dicom_count_by_uid)
            and min(dicom_count_by_uid.values()) > 0
            and len(set(dicom_count_by_uid.values())) == 1
        )

        if (
            duplicate_acq1_valid
            and equal_nonzero_counts
            and len(creation_time_by_uid) == len(uids)
        ):
            norm_creation = circular_time_key(
                creation_time_by_uid
            )

            finite_creation = all(
                math.isfinite(
                    norm_creation.get(
                        uid,
                        float("inf"),
                    )
                )
                for uid in uids
            )

            unique_creation = (
                len(set(norm_creation.values()))
                == len(uids)
            )

            if finite_creation and unique_creation:
                creation_order = sorted(
                    uids,
                    key=lambda uid:
                        norm_creation[uid],
                )

                acquisition_sequence = [
                    acq_by_uid[uid]
                    for uid in creation_order
                ]

                expected_sequence = (
                    [1, 1]
                    + list(
                        range(
                            2,
                            len(uids),
                        )
                    )
                )

                if acquisition_sequence == expected_sequence:
                    flags.append(
                        "SERIES_ORDER_USED_DUPLICATE_ACQ1_WITH_INSTANCE_CREATION_TIME"
                    )

                    return (
                        creation_order,
                        explicit,
                        flags,
                    )

    # Use curated SeriesTime as the general ordering signal.
    series_times: Dict[str, Optional[float]] = {}
    series_numbers: Dict[str, float] = {}
    for uid in uids:
        g = exam_rows[exam_rows["SeriesInstanceUID"] == uid]
        st = next((clean(x) for x in g.get("SeriesTime", pd.Series(dtype=str)).tolist() if clean(x)), "")
        series_times[uid] = parse_tm_seconds(st)
        sn = next((to_float(x) for x in g.get("SeriesNumber", pd.Series(dtype=str)).tolist() if to_float(x) is not None), None)
        series_numbers[uid] = sn if sn is not None else float("inf")

    norm_times = circular_time_key(series_times)
    # If times are missing or tied, cheaply inspect one representative DICOM header per series.
    finite = [x for x in norm_times.values() if math.isfinite(x)]
    tied = len(finite) != len(set(finite))
    missing = len(finite) < len(uids)
    if (tied or missing) and pydicom is not None:
        hdr_times: Dict[str, Optional[float]] = {}
        for uid in uids:
            g = exam_rows[exam_rows["SeriesInstanceUID"] == uid]
            fp = clean(g.iloc[0].get("FilePath")) if len(g) else ""
            rec = read_one_header(fp, uid) if fp else {}
            tm = rec.get("AcquisitionTime") or rec.get("HeaderSeriesTime") or rec.get("ContentTime")
            hdr_times[uid] = parse_tm_seconds(tm)
        if any(x is not None for x in hdr_times.values()):
            hdr_norm = circular_time_key(hdr_times)
            for uid in uids:
                if math.isfinite(hdr_norm[uid]):
                    norm_times[uid] = hdr_norm[uid]
            flags.append("SERIES_ORDER_USED_REPRESENTATIVE_DICOM_TIME")

    # PRE anchors get priority; otherwise use time, then series number, then existing group index.
    group_index = {
        r["SeriesInstanceUID"]: (to_int(r.get("GroupIndexInt")) or 10**9)
        for _, r in series_meta.iterrows()
    }
    ordered = sorted(
        uids,
        key=lambda u: (
            0 if explicit.get(u) == 0 else 1,
            norm_times.get(u, float("inf")),
            series_numbers.get(u, float("inf")),
            group_index.get(u, 10**9),
        ),
    )
    if all(not math.isfinite(norm_times.get(u, float("inf"))) for u in uids):
        flags.append("SERIES_ORDER_NO_TIME_USED_SERIESNUMBER_GROUPINDEX")
    return ordered, explicit, flags


def label_exam(
    exam_df: pd.DataFrame,
    series_meta: pd.DataFrame,
    workers: int,
    use_header_fallback: bool,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
    session = clean(series_meta.iloc[0]["Session"])
    expected_exam = to_int(series_meta.iloc[0]["ExamExpectedPhases"])
    storage = clean(series_meta.iloc[0]["StoragePattern"])
    ordered_uids, explicit, order_flags = series_block_order(exam_df, series_meta, workers)

    # Compute phase offsets for each series block.
    meta_by_uid = {r["SeriesInstanceUID"]: r for _, r in series_meta.iterrows()}
    offsets: Dict[str, int] = {}
    running = 0
    all_single = all((to_int(meta_by_uid[u]["SeriesExpectedPhases"]) or 0) == 1 for u in ordered_uids)
    complete_explicit = all_single and len(explicit) == len(ordered_uids) and len(set(explicit.values())) == len(ordered_uids)
    if complete_explicit:
        offsets = {u: explicit[u] for u in ordered_uids}
    else:
        for uid in ordered_uids:
            offsets[uid] = running
            running += to_int(meta_by_uid[uid]["SeriesExpectedPhases"]) or 0

    out_parts: List[pd.DataFrame] = []
    series_qc: List[Dict[str, Any]] = []
    exam_flags = list(order_flags)

    for uid in ordered_uids:
        sdf = exam_df[exam_df["SeriesInstanceUID"] == uid].copy()
        m = meta_by_uid[uid]
        exp_series = to_int(m["SeriesExpectedPhases"]) or 0
        if exp_series <= 0:
            local = SeriesAssignment(pd.Series([None] * len(sdf), index=sdf.index), "UNRESOLVED", "low", ["MISSING_EXPECTED_SERIES_PHASE_COUNT"])
        else:
            local = assign_combined_series(sdf, exp_series, uid, workers, use_header_fallback)
        offset = offsets.get(uid, 0)
        global_labels = local.labels.map(lambda x: None if x is None or pd.isna(x) else int(x) + offset)

        sdf["DCE_Session"] = session
        sdf["DCE_Storage_Pattern"] = storage
        sdf["DCE_Exam_Expected_Phases"] = expected_exam if expected_exam is not None else ""
        sdf["DCE_Series_Expected_Phases"] = exp_series
        sdf["DCE_Series_Phase_Offset"] = offset
        sdf["DCE_Local_Phase_Number"] = local.labels.map(lambda x: "" if x is None or pd.isna(x) else int(x))
        sdf["DCE_Phase_Number"] = global_labels.map(lambda x: "" if x is None or pd.isna(x) else int(x))
        sdf["DCE_Phase_Label"] = global_labels.map(lambda x: phase_label(None if x is None or pd.isna(x) else int(x)))
        sdf["Phase_Assignment_Method"] = local.method
        sdf["Phase_Confidence"] = local.confidence
        sdf["Phase_QC_Flags"] = ";".join(sorted(set(local.flags)))
        sdf["Selected_DCE"] = 1
        out_parts.append(sdf)

        assigned = global_labels.dropna().astype(int)
        series_qc.append({
            "Session": session,
            "SeriesInstanceUID": uid,
            "SeriesDescription": clean(m.get("Series Description")),
            "StoragePattern": storage,
            "ExpectedSeriesPhases": exp_series,
            "GlobalPhaseOffset": offset,
            "FileCount": len(sdf),
            "AssignedFileCount": int(global_labels.notna().sum()),
            "UnresolvedFileCount": int(global_labels.isna().sum()),
            "AssignedGlobalPhases": ";".join(map(str, sorted(assigned.unique().tolist()))) if len(assigned) else "",
            "AssignmentMethod": local.method,
            "Confidence": local.confidence,
            "QCFlags": ";".join(sorted(set(local.flags))),
        })
        exam_flags.extend(local.flags)

    out = pd.concat(out_parts, ignore_index=False).sort_index() if out_parts else exam_df.iloc[0:0].copy()
    assigned_num = pd.to_numeric(out.get("DCE_Phase_Number", pd.Series(dtype=str)), errors="coerce")
    observed = sorted(set(int(x) for x in assigned_num.dropna().tolist()))
    unresolved_files = int(assigned_num.isna().sum())

    # Preserve the finalized Excel expectation for provenance, but allow a
    # narrowly validated DICOM-header override to define the effective phase
    # count used for QC.
    phase_count_override_flag = (
        "EXPECTED_PHASE_COUNT_3_OVERRIDDEN_BY_HEADER_PRE_PLUS_3_POST"
    )

    effective_expected_exam = expected_exam

    if phase_count_override_flag in exam_flags:
        effective_expected_exam = 4

    if (
        effective_expected_exam is not None
        and observed
        and observed != list(range(effective_expected_exam))
    ):
        exam_flags.append(
            f"OBSERVED_PHASES={observed}_EXPECTED_0_TO_{effective_expected_exam-1}"
        )

    sum_series_expected = sum(
        to_int(x) or 0
        for x in series_meta["SeriesExpectedPhases"]
    )

    # The finalized series-level count remains the original provenance value
    # (3 in the narrowly overridden cases), so do not flag that expected
    # discrepancy when the header override has already been validated.
    if (
        expected_exam is not None
        and sum_series_expected != expected_exam
        and phase_count_override_flag not in exam_flags
    ):
        exam_flags.append(
            f"SERIES_PHASE_SUM={sum_series_expected}_EXAM_EXPECTED={expected_exam}"
        )

    # Patient/study identifiers come from the curated dataset, not from path parsing.
    first = out.iloc[0] if len(out) else exam_df.iloc[0]
    exam_qc = {
        "Session": session,
        "PatientID": clean(first.get("PatientID")),
        "AccessionNumber": clean(first.get("AccessionNumber")),
        "StudyDate": clean(first.get("StudyDate")),
        "StudyInstanceUID": clean(first.get("StudyInstanceUID")),
        "StoragePattern": storage,
        "SelectedSeriesCount": len(ordered_uids),
        "ExpectedExamPhases": expected_exam if expected_exam is not None else "",
        "EffectiveExpectedExamPhases": (
            effective_expected_exam
            if effective_expected_exam is not None
            else ""
        ),
        "SumSeriesExpectedPhases": sum_series_expected,
        "ObservedAssignedPhases": ";".join(map(str, observed)),
        "SelectedDICOMFiles": len(out),
        "UnresolvedFiles": unresolved_files,
        "ExamStatus": (
            "PASS"
            if unresolved_files == 0
            and not any(
                (
                    ("EXPECTED" in f)
                    or ("UNRESOLVED" in f)
                    or ("NO_RELIABLE" in f)
                )
                and f != phase_count_override_flag
                for f in exam_flags
            )
            else "REVIEW"
        ),
        "QCFlags": ";".join(sorted(set(exam_flags))),
    }
    return out, series_qc, exam_qc
