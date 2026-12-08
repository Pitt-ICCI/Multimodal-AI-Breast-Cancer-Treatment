"""Recursive classic MR DICOM inventory and portable series adapter."""
from __future__ import annotations

import csv
import json
import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pydicom
from pydicom.uid import MRImageStorage

from dce_curation.inventory.dataset_loaders import _build_logical_record, _finalize_generic_metadata
from dce_curation.stage2.parser import CURATED_NEEDED, HEADER_KEYWORDS, _position_key, clean

INSTANCE_FIELDS = tuple(dict.fromkeys(
    ["FilePath", "CurrentFilePath", "SOPInstanceUID", *CURATED_NEEDED, *HEADER_KEYWORDS,
     "PixelSpacing", "ImageOrientationPatient", "InstanceCreationTime", "TriggerTime", "PositionKey"]
))
TAGS = sorted((set(INSTANCE_FIELDS) - {
    "FilePath", "CurrentFilePath", "PixelSpacing_1", "PixelSpacing_2", "numScansInSeries", "PositionKey"
}) | {"Modality", "SOPClassUID", "NumberOfFrames"})


def scan(root: Path, output: Path, *, build_series: bool = False):
    """Write instance metadata and optionally the Stage 1 series table and path lists."""
    groups = defaultdict(list)
    physical_counts = Counter()
    audit = Counter()
    seen_paths, seen_sops = set(), set()
    with (output / "instance_metadata.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, INSTANCE_FIELDS)
        writer.writeheader()
        for directory, subdirs, names in os.walk(root):
            subdirs.sort()
            for name in sorted(names):
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    audit["skipped_non_regular"] += 1
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=TAGS, force=True)
                except (OSError, ValueError, EOFError, TypeError, NotImplementedError):
                    audit["unreadable"] += 1
                    continue
                if clean(ds.get("Modality")) != "MR":
                    audit["non_mr_or_non_dicom"] += 1
                    continue
                if clean(ds.get("SOPClassUID")) != str(MRImageStorage) or clean(ds.get("NumberOfFrames")) not in ("", "1"):
                    audit["unsupported_mr_storage"] += 1
                    continue
                study = clean(ds.get("StudyInstanceUID"))
                series = clean(ds.get("SeriesInstanceUID"))
                sop = clean(ds.get("SOPInstanceUID"))
                if not study or not series:
                    audit["missing_study_or_series_uid"] += 1
                    continue
                group = (study, series)
                physical_counts[group] += 1
                path_key = str(path)
                if path_key in seen_paths or (sop and (*group, sop) in seen_sops):
                    audit["duplicate_paths_or_sops"] += 1
                    continue
                seen_paths.add(path_key)
                if sop:
                    seen_sops.add((*group, sop))
                else:
                    audit["missing_sop_uid"] += 1
                record = {key: clean(ds.get(key)) for key in INSTANCE_FIELDS if key in TAGS}
                spacing = ds.get("PixelSpacing", [])
                if len(spacing) == 2:
                    record.update(PixelSpacing_1=clean(spacing[0]), PixelSpacing_2=clean(spacing[1]))
                record.update(FilePath=path_key, CurrentFilePath=path_key,
                              PositionKey=_position_key(ds.get("ImagePositionPatient"), ds.get("SliceLocation")))
                writer.writerow(record)
                audit["logical_instances"] += 1
                if build_series:
                    groups[group].append(path)
    (output / "inventory_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if not audit["logical_instances"]:
        raise ValueError("No supported classic MR DICOM instances with study and series UIDs were found")
    if not build_series:
        return
    lists = output / "instance_paths"
    lists.mkdir()
    records = []
    for index, (group, paths) in enumerate(groups.items()):
        study, series = group
        path_list = lists / f"{index}.json"
        path_list.write_text(json.dumps([str(path) for path in paths]), encoding="utf-8")
        row = _build_logical_record(paths[0].parent, {"source_layout": "generic", "source_series_folder": series},
                                    paths, mixed_folder=False, uid_group_count=1,
                                    physical_file_count=physical_counts[group])
        row.update(session=study, exam_key=study, study_instance_uid=study, series_instance_uid=series,
                   scan_id=series, instance_path_list=str(path_list),
                   num_dicom_physical=physical_counts[group])
        records.append(row)
    metadata = _finalize_generic_metadata(records)
    metadata["data_quality_status"] = "LOCAL_COMPLETENESS_UNVERIFIED"
    metadata.to_csv(output / "series_metadata.csv", index=False)
