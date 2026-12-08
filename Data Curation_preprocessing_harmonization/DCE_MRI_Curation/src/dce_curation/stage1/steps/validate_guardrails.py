#!/usr/bin/env python3
"""Deterministic sanity checks for v4.2 DCE selection outputs."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1.temporal_candidates import derive_orientation


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--metadata-csv", required=True)
    args = ap.parse_args(argv)

    pred = read_csv_preserve_ids(args.predictions_csv, low_memory=False)
    meta = read_csv_preserve_ids(args.metadata_csv, low_memory=False)
    auto = pred.loc[~pred["manual_review"].fillna(True)].copy()

    problems = []
    if pred["exam_key"].nunique() != len(pred):
        problems.append("duplicate exam_key rows")
    if not auto.empty and not auto["confidence"].eq("high").all():
        problems.append("automatic selections with non-high confidence")
    if not auto.empty and not auto["primary_derived_orientation"].eq("axial").all():
        problems.append("automatic selections with non-axial primary")
    if "llm_heuristic_agree" in auto.columns and not auto["llm_heuristic_agree"].fillna(False).all():
        problems.append("automatic selections with LLM/heuristic disagreement")

    uid_meta = meta.dropna(subset=["series_instance_uid"]).drop_duplicates("series_instance_uid").set_index("series_instance_uid")
    bad_selected = []
    bad_pattern = re.compile(r"(?i)(subtraction|subtract|_sub\b|\bsub\b|\bmip\b|\bdwi\b|\badc\b|\bt2\b|\bstir\b)")
    for _, row in auto.iterrows():
        uids = [] if pd.isna(row.get("selected_series_instance_uids")) else str(row.get("selected_series_instance_uids")).split(";")
        for uid in uids:
            if uid not in uid_meta.index:
                bad_selected.append((row.get("session"), uid, "UID_NOT_IN_METADATA"))
                continue
            mr = uid_meta.loc[uid]
            ori = derive_orientation(mr.get("image_orientation_patient"))
            text = f"{mr.get('series_description', '')} {mr.get('image_type', '')}"
            if ori != "axial" or bad_pattern.search(text):
                bad_selected.append((row.get("session"), uid, ori, mr.get("series_description")))
    if bad_selected:
        problems.append(f"{len(bad_selected)} invalid selected series among automatic cases")

    desc = auto.get("primary_series_description", pd.Series(index=auto.index, dtype="string")).astype("string").fillna("")
    vendor = desc.str.contains(r"\b(?:vibrant|vibe|thrive|twist)\b", case=False, regex=True, na=False)
    strong = desc.str.contains(r"\b(?:dynamic|dyn|dce|mp|mph|multiphase)\b", case=False, regex=True, na=False)
    weak_vendor_auto = auto.loc[vendor & ~strong & auto["target_type"].eq("single_series")]
    if len(weak_vendor_auto):
        problems.append(f"{len(weak_vendor_auto)} vendor-sequence-only automatic selections")

    fat_auto = auto.loc[desc.str.contains(r"dixon[_ -]?f\b|\bfat\b", case=False, regex=True, na=False)]
    if len(fat_auto):
        problems.append(f"{len(fat_auto)} FAT Dixon primaries among automatic selections")

    print("v4.2 validation summary")
    print("  exams:", len(pred))
    print("  automatic:", len(auto))
    print("  manual review:", int(pred["manual_review"].fillna(True).sum()))
    print("  target types:", pred["target_type"].value_counts().to_dict())
    print("  confidence:", pred["confidence"].value_counts().to_dict())
    print("  automatic invalid selected series:", len(bad_selected))
    print("  automatic vendor-only single series:", len(weak_vendor_auto))
    print("  automatic FAT Dixon primary:", len(fat_auto))

    if problems:
        print("VALIDATION FAILED")
        for p in problems:
            print(" -", p)
        raise SystemExit(2)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
