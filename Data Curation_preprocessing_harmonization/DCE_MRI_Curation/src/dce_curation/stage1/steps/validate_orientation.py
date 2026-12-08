#!/usr/bin/env python3
from __future__ import annotations

import argparse
from typing import Any, Optional
import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

RULE_RECLASSIFIED = "SAGITTAL_DCE_FROM_CONFIRMED_NONAXIAL"
RULE_NEW_MANUAL = "SAGITTAL_DCE_MULTIPHASE_SELECTED"


def _safe_bool(v: Any) -> bool:
    if isinstance(v, bool): return v
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return str(v).strip().lower() in {"1","true","yes","y"}


def _has_text(v: Any) -> bool:
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    s=str(v).strip()
    return bool(s and s.lower() not in {"nan","none","[]","{}"})


def _to_float(v: Any) -> Optional[float]:
    try:
        if pd.isna(v): return None
    except Exception: pass
    try: return float(v)
    except Exception: return None


def _robust_temporal(p: pd.Series) -> bool:
    tpi=int(_to_float(p.get("unique_temporal_position_ids")) or 0)
    pos=int(_to_float(p.get("unique_spatial_positions")) or 0)
    rep=_to_float(p.get("spatial_repetition_ratio")) or 0.0
    return tpi>=2 or (pos>=16 and rep>=1.75)


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--v44-predictions", required=True)
    ap.add_argument("--v45-predictions", required=True)
    ap.add_argument("--profiles-csv", required=True)
    args=ap.parse_args(argv)

    old=read_csv_preserve_ids(args.v44_predictions,low_memory=False)
    new=read_csv_preserve_ids(args.v45_predictions,low_memory=False)
    prof=read_csv_preserve_ids(args.profiles_csv,low_memory=False)
    prof_idx={str(r.get("series_instance_uid")):r for _,r in prof.iterrows() if pd.notna(r.get("series_instance_uid"))}

    errors=[]
    if len(old)!=len(new): errors.append(f"row count changed: {len(old)} -> {len(new)}")
    if new["exam_key"].astype(str).duplicated().any(): errors.append("duplicate exam_key in v4.5")
    if set(old["exam_key"].astype(str)) != set(new["exam_key"].astype(str)): errors.append("exam_key set changed")

    old_by={str(r["exam_key"]):r for _,r in old.iterrows()}
    new_by={str(r["exam_key"]):r for _,r in new.iterrows()}

    # Every previously confirmed axial automatic selection must be frozen exactly.
    changed_axial=[]
    for key,o in old_by.items():
        if _safe_bool(o.get("manual_review")): continue
        if str(o.get("target_type",""))=="no_target_found": continue
        n=new_by[key]
        if str(o.get("selected_series_instance_uids","") or "") != str(n.get("selected_series_instance_uids","") or ""):
            changed_axial.append(key); continue
        if str(n.get("dce_orientation","")) != "Axial": changed_axial.append(key)
    if changed_axial: errors.append(f"previous automatic axial selections changed: {len(changed_axial)}")

    # Validate every new sagittal automatic selection against temporal headers.
    invalid_sag=[]
    for _,n in new.loc[(~new["manual_review"].fillna(True).astype(bool)) & new["dce_orientation"].astype(str).eq("Sagittal")].iterrows():
        uid=str(n.get("primary_series_instance_uid","") or "")
        p=prof_idx.get(uid)
        if p is None:
            invalid_sag.append((n.get("exam_key"),"missing temporal profile")); continue
        common=(
            str(p.get("orientation",""))=="sagittal"
            and not _has_text(p.get("non_orientation_exclusions"))
            and str(p.get("data_quality_status","")).upper()!="PARTIAL_DICOM_SERIES"
            and int(_to_float(p.get("profile_files_readable")) or 0)>0
            and _safe_bool(p.get("original_primary"))
            and (_safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint")))
        )
        rule=str(n.get("v45_resolution_rule",""))
        if rule==RULE_RECLASSIFIED:
            ok=common and _safe_bool(p.get("direct_multiphase"))
        elif rule==RULE_NEW_MANUAL:
            ok=common and _safe_bool(p.get("strong_multiphase")) and _robust_temporal(p)
        else:
            ok=False
        if not ok: invalid_sag.append((n.get("exam_key"),rule))
    if invalid_sag: errors.append(f"invalid sagittal automatic selections: {len(invalid_sag)}")

    # No automatic row should still be no_target_found after orientation-aware conversion.
    auto=~new["manual_review"].fillna(True).astype(bool)
    auto_no_target=int((auto & new["target_type"].astype(str).eq("no_target_found")).sum())
    if auto_no_target: errors.append(f"automatic no_target_found rows remain: {auto_no_target}")

    # All automatic selected targets need concrete series identity/folder.
    invalid_auto=0
    for _,r in new.loc[auto].iterrows():
        if not _has_text(r.get("selected_series_instance_uids")) or not _has_text(r.get("selected_dicom_folders")):
            invalid_auto += 1
    if invalid_auto: errors.append(f"automatic rows missing selected series/folder: {invalid_auto}")

    allowed={"Axial","Sagittal","No DCE source identified","Uncertain / manual review"}
    bad_orientation=int((~new["dce_orientation"].astype(str).isin(allowed)).sum())
    if bad_orientation: errors.append(f"invalid dce_orientation values: {bad_orientation}")

    manual=new["manual_review"].fillna(True).astype(bool)
    print("v4.5 validation summary")
    print("  exams:",len(new))
    print("  automatic:",int((~manual).sum()))
    print("  manual review:",int(manual.sum()))
    print("  axial automatic:",int((auto & new["dce_orientation"].astype(str).eq("Axial")).sum()))
    print("  sagittal automatic:",int((auto & new["dce_orientation"].astype(str).eq("Sagittal")).sum()))
    print("  invalid prior axial changes:",len(changed_axial))
    print("  invalid sagittal automatic selections:",len(invalid_sag))
    print("  automatic no_target_found remaining:",auto_no_target)
    print("  automatic missing selected series/folder:",invalid_auto)
    print("  invalid orientation values:",bad_orientation)
    if errors:
        print("VALIDATION FAILED")
        for e in errors: print(" -",e)
        raise SystemExit(1)
    print("VALIDATION PASSED")

if __name__=="__main__": main()
