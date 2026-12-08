"""Stage 2 input reconciliation and table export around the historical parser."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from dce_curation.stage2 import parser


INVENTORY_KEY_COLUMNS = ("FilePath", "OriginalFilePath")


def read_csv(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def require(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")


def selected_groups(selection=None, series_profiles=None, workbooks=None):
    if workbooks:
        finals, automatic, details = parser.load_finalized_selections(workbooks)
        if finals["Session"].duplicated().any():
            raise ValueError("Duplicate exam keys across Stage 1 workbooks")
        for column in ("SeriesExpectedPhases", "ExamExpectedPhases"):
            details[column] = details[column].map(parser.to_int)
    else:
        finals = read_csv(selection)
        if "Target Type" in finals:
            finals = finals.rename(columns={"Target Type": "Target type"})
        require(finals, ["Session", "Final status", "Target type", "Final Phase Count", "Selected SeriesInstanceUID(s)"])
        if "ExamKey" not in finals:
            finals["ExamKey"] = finals["Session"]
        if finals["ExamKey"].duplicated().any() or finals["ExamKey"].eq("").any():
            raise ValueError("Stage 1 must have unique, nonblank exam keys")
        automatic = finals.loc[finals["Final status"].str.casefold().eq("automatic")
                               & finals["Target type"].ne("no_target_found")]
        profiles = read_csv(series_profiles)
        require(profiles, ["exam_key", "series_instance_uid", "series_description",
                           "series_group_index", "final_series_phase_count"])
        profiles = profiles.rename(columns={
            "exam_key": "Session", "series_instance_uid": "SeriesInstanceUID",
            "series_description": "Series Description", "series_group_index": "GroupIndexInt",
            "final_series_phase_count": "SeriesExpectedPhases",
        })
        details = profiles.merge(
            automatic[["ExamKey", "Final Phase Count"]].rename(
                columns={"ExamKey": "Session", "Final Phase Count": "ExamExpectedPhases"}),
            on="Session", how="inner", validate="many_to_one"
        )
        for column in ("SeriesExpectedPhases", "ExamExpectedPhases"):
            details[column] = details[column].map(parser.to_int)
        if "StudyInstanceUID" in automatic:
            details["SelectionStudyUID"] = details["Session"].map(automatic.set_index("ExamKey")["StudyInstanceUID"])
        details["StoragePattern"] = details.groupby("Session", sort=False)["SeriesExpectedPhases"].transform(
            lambda values: parser.infer_storage_pattern([parser.to_int(v) for v in values])
        )

    key = "Session" if workbooks else "ExamKey"
    actual = details.groupby("Session", sort=False)["SeriesInstanceUID"].agg(set).to_dict()
    for _, row in automatic.iterrows():
        uid_set = {uid.strip() for uid in row["Selected SeriesInstanceUID(s)"].split(";") if uid.strip()}
        if not uid_set or uid_set != actual.get(row[key]):
            raise ValueError("Finalized selection and its per-series profiles disagree")
    if details["SeriesInstanceUID"].duplicated().any() or details["SeriesInstanceUID"].eq("").any():
        raise ValueError("Selected series UIDs must be unique and nonblank within a cohort")
    return finals.loc[~finals.index.isin(automatic.index)], details


def reconcile(inventory, details, *, alias_path, path_roots, shortened_uid, chunksize,
              inventory_key="FilePath"):
    if inventory_key not in INVENTORY_KEY_COLUMNS:
        raise ValueError("Unsupported curated inventory key column")
    uids = set(details["SeriesInstanceUID"])
    uid_map = None
    if shortened_uid:
        uid_map, _ = parser.build_upmc_uid_alias_map(inventory, uids, chunksize)
    header = read_csv(inventory, nrows=0)
    require(header, ["FilePath", inventory_key, "SeriesInstanceUID", "StudyInstanceUID"])
    optional = {inventory_key, "CurrentFilePath", "SOPInstanceUID", *parser.HEADER_KEYWORDS}
    usecols = header.columns.intersection(set(parser.CURATED_NEEDED) | optional).tolist()
    frames = []
    for chunk in read_csv(inventory, usecols=usecols, chunksize=chunksize):
        match = chunk["SeriesInstanceUID"].isin(uid_map.keys() if uid_map is not None else uids)
        part = chunk.loc[match].copy()
        if uid_map is not None:
            part["SeriesInstanceUID"] = part["SeriesInstanceUID"].map(uid_map)
        if len(part):
            frames.append(part)
    hit = pd.concat(frames, ignore_index=True) if frames else header[usecols].copy()

    if hit[inventory_key].eq("").any() or hit[inventory_key].duplicated().any():
        raise ValueError(f"Selected inventory has blank or duplicate {inventory_key} keys")
    key_set = set(hit[inventory_key])
    selected_key_rows = sum(
        int(chunk[inventory_key].isin(key_set).sum())
        for chunk in read_csv(inventory, usecols=[inventory_key], chunksize=chunksize)
    ) if key_set else 0
    if selected_key_rows != len(key_set):
        raise ValueError(f"A selected {inventory_key} key also occurs on another inventory row")
    physical = hit.get("CurrentFilePath", hit["FilePath"]).replace("", pd.NA).fillna(hit["FilePath"])
    if alias_path:
        aliases = read_csv(alias_path)
        require(aliases, ["FilePath", "CurrentFilePath"])
        for name in ("FilePath", "CurrentFilePath"):
            if aliases[name].eq("").any() or aliases[name].duplicated().any():
                raise ValueError("Alias map must be one-to-one and nonblank")
        mapped = hit[inventory_key].map(aliases.set_index("FilePath")["CurrentFilePath"])
        physical = mapped.fillna(physical)
    if path_roots:
        old, new = map(Path, path_roots)
        physical = physical.map(lambda key: str(new / Path(key).relative_to(old))
                                if Path(key).is_relative_to(old) else key)
    if physical.duplicated().any():
        raise ValueError("More than one selected FilePath maps to the same physical path")
    hit["OriginalFilePath"] = hit[inventory_key]
    hit["FilePath"] = physical
    return hit


def existing_source_paths(paths):
    """Check physical sources by directory to avoid one metadata lookup per image."""
    by_parent = defaultdict(lambda: defaultdict(set))
    for key in paths:
        path = Path(key)
        if path.name:
            by_parent[path.parent][path.name].add(key)

    found = set()
    for parent, wanted in by_parent.items():
        if len(wanted) == 1:
            name, keys = next(iter(wanted.items()))
            if (parent / name).is_file():
                found.update(keys)
            continue
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    if entry.name in wanted and entry.is_file():
                        found.update(wanted[entry.name])
        except (FileNotFoundError, NotADirectoryError):
            continue
        except PermissionError:
            # A directory may be searchable even when listing it is restricted.
            for name, keys in wanted.items():
                if (parent / name).is_file():
                    found.update(keys)
    return found


def run_stage2(output: Path, inventory: Path, *, workers, selection=None, series_profiles=None,
               workbooks=None, alias_path=None, path_roots=None, shortened_uid=False, chunksize=500_000,
               inventory_key="FilePath"):
    excluded, details = selected_groups(selection, series_profiles, workbooks)
    excluded.to_csv(output / "excluded_exams.csv", index=False)
    curated = reconcile(inventory, details, alias_path=alias_path, path_roots=path_roots,
                        shortened_uid=shortened_uid, chunksize=chunksize, inventory_key=inventory_key)
    keys = details[["Session", "SeriesInstanceUID"]]
    curated = curated.merge(keys, on="SeriesInstanceUID", how="inner", validate="many_to_one")
    if "SelectionStudyUID" in details and not shortened_uid:
        expected = curated["SeriesInstanceUID"].map(details.set_index("SeriesInstanceUID")["SelectionStudyUID"])
        mismatch = expected.ne("") & expected.ne(curated["StudyInstanceUID"])
        if mismatch.any():
            raise ValueError(f"{int(mismatch.sum())} inventory rows disagree with the selected StudyInstanceUID")
    elif not shortened_uid:
        if curated.groupby("Session")["StudyInstanceUID"].nunique().gt(1).any():
            raise ValueError("One legacy exam maps to multiple inventory StudyInstanceUID values")
        if curated.groupby("StudyInstanceUID")["Session"].nunique().gt(1).any():
            raise ValueError("One inventory StudyInstanceUID maps to multiple legacy exams")
    missing = details.loc[~details["SeriesInstanceUID"].isin(curated["SeriesInstanceUID"])]
    missing.to_csv(output / "missing_series.csv", index=False)

    selected_paths = curated.groupby("Session", sort=False).indices
    exams, series = [], []
    columns = [
        "FilePath", "CurrentFilePath", "SOPInstanceUID", "PatientID", "AccessionNumber",
        "StudyDate", "StudyInstanceUID", "SeriesInstanceUID", "SeriesNumber",
        "DCE_Session", "DCE_Storage_Pattern", "DCE_Exam_Expected_Phases",
        "DCE_Effective_Expected_Phases", "DCE_Phase_Number", "DCE Phase Number",
        "DCE_Phase_Label", "Phase_Confidence", "Phase_Assignment_Method", "Phase_QC_Flags", "ExamStatus",
    ]
    output_csv = output / "phase_labels.csv"
    pd.DataFrame(columns=columns).to_csv(output_csv, index=False)
    for session, meta in details.groupby("Session", sort=False):
        rows = curated.iloc[selected_paths.get(session, [])]
        if rows.empty:
            exams.append({"Session": session, "ExamStatus": "REVIEW",
                          "StoragePattern": meta.iloc[0]["StoragePattern"],
                          "ExpectedExamPhases": meta.iloc[0]["ExamExpectedPhases"],
                          "SelectedDICOMFiles": 0, "UnresolvedFiles": 0,
                          "QCFlags": "NO_SELECTED_UID_ROWS_FOUND_IN_CURATED_CSV"})
            continue
        labeled, series_qc, exam_qc = parser.label_exam(rows, meta, workers, use_header_fallback=True)
        absent = set(meta["SeriesInstanceUID"]) - set(rows["SeriesInstanceUID"])
        missing_source = ~labeled["FilePath"].isin(existing_source_paths(labeled["FilePath"]))
        if absent or missing_source.any():
            flags = [exam_qc["QCFlags"]] if exam_qc["QCFlags"] else []
            if absent:
                flags.append(f"MISSING_SELECTED_SERIES={len(absent)}")
            if missing_source.any():
                flags.append(f"MISSING_LOCAL_SOURCE_FILES={int(missing_source.sum())}")
                labeled["DCE_Phase_Number"] = labeled["DCE_Phase_Number"].astype(object)
                labeled.loc[missing_source, "DCE_Phase_Number"] = ""
                labeled.loc[missing_source, "DCE_Phase_Label"] = "UNRESOLVED"
                labeled.loc[missing_source, "Phase_Confidence"] = "low"
                labeled.loc[missing_source, "Phase_Assignment_Method"] = "UNRESOLVED_MISSING_SOURCE"
                labeled.loc[missing_source, "Phase_QC_Flags"] += ";MISSING_LOCAL_SOURCE_FILE"
            observed = sorted(set(int(value) for value in labeled["DCE_Phase_Number"] if value != ""))
            exam_qc.update(ExamStatus="REVIEW", QCFlags=";".join(flags),
                           ObservedAssignedPhases=";".join(map(str, observed)),
                           UnresolvedFiles=int(labeled["DCE_Phase_Number"].eq("").sum()))
            for entry in series_qc:
                group = labeled.loc[labeled["SeriesInstanceUID"].eq(entry["SeriesInstanceUID"]), "DCE_Phase_Number"]
                assigned = group[group.ne("")]
                entry.update(AssignedFileCount=len(assigned), UnresolvedFileCount=len(group) - len(assigned),
                             AssignedGlobalPhases=";".join(map(str, sorted(set(map(int, assigned))))))
        exam_qc["ObservedPhaseCount"] = len([n for n in exam_qc["ObservedAssignedPhases"].split(";") if n])
        labeled["CurrentFilePath"] = labeled["FilePath"]
        labeled["FilePath"] = labeled["OriginalFilePath"]
        labeled["DCE_Effective_Expected_Phases"] = exam_qc["EffectiveExpectedExamPhases"]
        labeled["DCE Phase Number"] = labeled["DCE_Phase_Number"]
        labeled["ExamStatus"] = exam_qc["ExamStatus"]
        labeled.reindex(columns=columns, fill_value="").to_csv(output_csv, index=False, mode="a", header=False)
        exams.append(exam_qc)
        series.extend(series_qc)

    pd.DataFrame(exams or [{"Session": "", "ExamStatus": ""}]).iloc[:len(exams)].to_csv(
        output / "exam_qc.csv", index=False)
    pd.DataFrame(series or [{"Session": "", "SeriesInstanceUID": ""}]).iloc[:len(series)].to_csv(
        output / "series_qc.csv", index=False)
    summary = {
        "automatic_exams": len(exams), "pass_exams": sum(e["ExamStatus"] == "PASS" for e in exams),
        "review_exams": sum(e["ExamStatus"] == "REVIEW" for e in exams),
        "selected_records": sum(e["SelectedDICOMFiles"] for e in exams),
        "unresolved_records": sum(e["UnresolvedFiles"] for e in exams),
        "missing_series": len(missing), "unique_selected_filepath_keys": len(curated),
        "shortened_uid_recovery": shortened_uid, "inventory_key_column": inventory_key,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
