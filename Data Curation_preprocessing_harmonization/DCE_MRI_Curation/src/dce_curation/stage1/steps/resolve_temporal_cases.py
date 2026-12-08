#!/usr/bin/env python3
"""Resolve v4.2 manual-review exams using direct DICOM temporal evidence + protocol templates.

Automatic promotion is evidence-tiered:
A) direct temporal proof of an axial multiphase source acquisition;
B) a deterministic split-phase source group;
C) confirmed non-axial multiphase DCE with all plausible axial source candidates proven single-phase -> no axial target;
D) optional very-strong protocol-template match plus technical signature and Qwen's existing choice.

Tier D is deliberately marked separately so it can be validated as a pseudo-label-derived rule.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1 import temporal_candidates as sel
from dce_curation.stage1.temporal_common import (
    canonical_description_family, exam_key_from_meta, norm_text, protocol_key_from_row,
    protocol_key_text, row_candidate_status, series_uid_index, signature_match_count,
    split_semicolon, to_float,
)

POSTPROCESS_VERSION = "v43_temporal_protocol_resolver"


def _safe_bool(v: Any) -> bool:
    if isinstance(v, bool): return v
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return str(v).strip().lower() in {"1","true","yes","y"}


def _has_text(v: Any) -> bool:
    """True only for a genuinely non-empty CSV/text value; NaN counts as empty."""
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except Exception:
        pass
    return bool(str(v).strip())


def _series_time_seconds(v: Any) -> Optional[float]:
    if v is None: return None
    try:
        if pd.isna(v): return None
    except Exception: pass
    s = re.sub(r"[^0-9.]", "", str(v))
    if not s: return None
    try:
        if "." in s: base, frac = s.split(".",1); frac=float("0."+frac)
        else: base, frac = s, 0.0
        base = base.rjust(6,"0")[-6:]
        return int(base[:2])*3600+int(base[2:4])*60+int(base[4:6])+frac
    except Exception: return None


def _geometry_key(r: pd.Series) -> Tuple[str, str, str, str, str, str]:
    def q(x: Any, nd: int=3) -> str:
        f=to_float(x); return "" if f is None else f"{f:.{nd}f}"
    return (
        norm_text(r.get("mr_acquisition_type")), q(r.get("rows"),0), q(r.get("columns"),0),
        q(r.get("repetition_time"),2), q(r.get("echo_time"),2), q(r.get("flip_angle"),1),
    )




def _candidate_id_map(meta_exam: pd.DataFrame) -> Dict[str, str]:
    try:
        _, lookup, _ = sel.make_exam_candidates(meta_exam)
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for cid, info in lookup.items():
        uid = str(info.get("series_instance_uid", "") or "")
        if uid and uid != "nan": out[uid] = cid
        for dup in info.get("duplicate_equivalents", []) or []:
            duid = str(dup.get("series_instance_uid", "") or "")
            if duid and duid != "nan": out[duid] = cid
    return out

def _lookup_meta_for_exam(meta_exam: pd.DataFrame) -> Dict[str, pd.Series]:
    return {str(r.get("series_instance_uid")): r for _,r in meta_exam.iterrows() if pd.notna(r.get("series_instance_uid"))}


def _valid_axial_profile(p: pd.Series) -> bool:
    return (
        str(p.get("orientation")) == "axial"
        and not _has_text(p.get("non_orientation_exclusions"))
        and str(p.get("data_quality_status", "")).upper() != "PARTIAL_DICOM_SERIES"
        and int(to_float(p.get("profile_files_readable")) or 0) > 0
    )


def _direct_axial(p: pd.Series) -> bool:
    # Tier-A auto-resolution needs BOTH robust temporal proof and DCE-specific context.
    # Some non-DCE research/calibration sequences (e.g., Asset/CEST/Qmap/MRE) can repeat
    # spatial locations and therefore look "multiphase" structurally. Requiring strong
    # multiphase evidence plus explicit/vendor DCE semantics prevents those false promotions.
    return (
        _valid_axial_profile(p)
        and _safe_bool(p.get("strong_multiphase"))
        and (_safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint")))
    )


def _confirmed_sagittal_dce(p: pd.Series, mdacc_direct: bool = False) -> bool:
    """Strict evidence gate for the only permitted non-axial fallback.

    A sagittal candidate must be a readable, complete ORIGINAL/PRIMARY source
    acquisition with DCE semantics. MDACC retains its archived direct
    multiphase criterion. Other profiles use the stricter historical test
    for strong temporal evidence.
    """
    return (
        str(p.get("orientation")) == "sagittal"
        and not _has_text(p.get("non_orientation_exclusions"))
        and str(p.get("data_quality_status", "")).upper() != "PARTIAL_DICOM_SERIES"
        and int(to_float(p.get("profile_files_readable")) or 0) > 0
        and _safe_bool(p.get("original_primary"))
        and _safe_bool(p.get("direct_multiphase" if mdacc_direct else "strong_multiphase"))
        and (_safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint")))
    )


def _split_phase_group(prof_exam: pd.DataFrame, meta_idx: Dict[str,pd.Series]) -> Optional[List[str]]:
    """Detect >=3 separate single-volume axial source series forming a temporal acquisition."""
    candidates=[]
    for _,p in prof_exam.iterrows():
        if not _valid_axial_profile(p) or _safe_bool(p.get("direct_multiphase")):
            continue
        if not (_safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint"))):
            continue
        uid=str(p.get("series_instance_uid")); r=meta_idx.get(uid)
        if r is None: continue
        fam=canonical_description_family(r.get("series_description"))
        # PRE/POST descriptors may normalize to empty; protocol + geometry can still bind them.
        key=(norm_text(r.get("protocol_name")), _geometry_key(r), fam)
        candidates.append((key,uid,r,p))
    if not candidates: return None
    groups: Dict[Any,List[Any]]={}
    for item in candidates: groups.setdefault(item[0],[]).append(item)
    valid=[]
    for key,items in groups.items():
        if len(items)<3: continue
        times=[]
        for _,uid,r,p in items:
            t=_series_time_seconds(r.get("series_time"))
            if t is None: t=_series_time_seconds(r.get("acquisition_time"))
            if t is not None: times.append(t)
        if len(times)>=2:
            span=max(times)-min(times)
            if span<0: span+=86400
            if span>3600: continue
        # Require either explicit dynamic naming in at least one member, or >=4 repeated vendor-family phases.
        explicit=sum(_safe_bool(x[3].get("explicit_dynamic_text")) for x in items)
        vendor=sum(_safe_bool(x[3].get("vendor_dce_hint")) for x in items)
        if explicit<1 and vendor<4: continue
        valid.append(items)
    if len(valid)!=1: return None
    items=valid[0]
    items.sort(key=lambda x: (_series_time_seconds(x[2].get("series_time")) or 0, to_float(x[2].get("series_number")) or 0))
    return [x[1] for x in items]


def _template_for_exam(meta_exam: pd.DataFrame, templates: pd.DataFrame) -> Optional[pd.Series]:
    # Use the modal protocol key among available source-like series; in most exams ProtocolName is shared.
    keys=[]
    for _,r in meta_exam.iterrows():
        status=row_candidate_status(r)
        if status["non_orientation_exclusions"]: continue
        keys.append(protocol_key_text(protocol_key_from_row(r)))
    if not keys: return None
    key=pd.Series(keys).mode().iloc[0]
    m=templates.loc[templates["protocol_key"].astype(str).eq(str(key))]
    return m.iloc[0] if len(m) else None


def _very_strong_template_candidate(meta_exam: pd.DataFrame, prof_exam: pd.DataFrame, template: pd.Series, old_row: pd.Series, mdacc_direct: bool = False) -> Optional[str]:
    if not _safe_bool(template.get("very_strong_template")): return None
    # Never let pseudo-label templates override actual temporal conflict.
    if any(_confirmed_sagittal_dce(p, mdacc_direct) for _,p in prof_exam.iterrows()): return None
    direct_ax=[p for _,p in prof_exam.iterrows() if _direct_axial(p)]
    if direct_ax: return None
    target_family=str(template.get("top_target_family", "") or "")
    if not target_family: return None
    matches=[]
    for _,r in meta_exam.iterrows():
        status=row_candidate_status(r)
        if status["orientation"]!="axial" or status["non_orientation_exclusions"]: continue
        if str(r.get("data_quality_status","")).upper()=="PARTIAL_DICOM_SERIES": continue
        if canonical_description_family(r.get("series_description"))!=target_family: continue
        mc, comp=signature_match_count(r, template)
        if comp>=4 and mc/comp>=0.8:
            matches.append((str(r.get("series_instance_uid")), mc, comp, r))
    if len(matches)!=1: return None
    uid=matches[0][0]
    # Require existing Qwen to have independently selected the same UID. This makes the template an
    # independent cohort-level corroboration rather than a blind override.
    if str(old_row.get("primary_series_instance_uid", "") or "") != uid: return None
    return uid


def _apply_selection(base: Dict[str,Any], uids: List[str], meta_idx: Dict[str,pd.Series], cid_map: Dict[str,str], target_type: str,
                     confidence: str, rule: str, rationale: str, manual: bool=False) -> Dict[str,Any]:
    out=dict(base)
    rows=[meta_idx[u] for u in uids if u in meta_idx]
    primary=rows[-1] if rows else None
    cids=[]
    for u in uids:
        cid=cid_map.get(u)
        if cid and cid not in cids: cids.append(cid)
    out.update({
        "selected_candidate_ids":";".join(cids),
        "primary_candidate_id": (cids[-1] if cids else "NONE"),
        "selected_series_instance_uids":";".join(uids),
        "selected_series_numbers":";".join(str(r.get("series_number", "")) for r in rows),
        "selected_series_descriptions":" | ".join(str(r.get("series_description", "")) for r in rows),
        "selected_scan_ids":";".join(str(r.get("scan_id", "")) for r in rows),
        "selected_dicom_folders":" | ".join(str(r.get("dicom_folder", "")) for r in rows),
        "primary_series_instance_uid": primary.get("series_instance_uid") if primary is not None else None,
        "primary_series_number": primary.get("series_number") if primary is not None else None,
        "primary_series_description": primary.get("series_description") if primary is not None else None,
        "primary_scan_id": primary.get("scan_id") if primary is not None else None,
        "primary_dicom_folder": primary.get("dicom_folder") if primary is not None else None,
        "primary_num_dicom_actual": primary.get("num_dicom_effective") if primary is not None else None,
        "target_type":target_type, "confidence":confidence, "manual_review":manual,
        "review_reasons":"" if not manual else out.get("review_reasons", ""),
        "v43_resolution_rule":rule, "v43_resolution_rationale":rationale,
        "postprocess_version":POSTPROCESS_VERSION,
    })
    return out


def resolve(meta: pd.DataFrame, pred42: pd.DataFrame, profiles: pd.DataFrame, templates: pd.DataFrame,
            allow_template_auto: bool=True, mdacc_direct: bool=False) -> pd.DataFrame:
    meta=meta.copy(); meta["_exam_key_v43"]=meta.apply(exam_key_from_meta,axis=1)
    prof_by={k:g for k,g in profiles.groupby(profiles["exam_key"].astype(str), sort=False)} if not profiles.empty else {}
    rows=[]
    for _,old in pred42.iterrows():
        key=str(old["exam_key"]); base=old.to_dict(); base["v42_manual_review"]=old.get("manual_review")
        base["v42_confidence"]=old.get("confidence"); base["v42_review_reasons"]=old.get("review_reasons")
        base.setdefault("v43_resolution_rule", "UNCHANGED_V42")
        base.setdefault("v43_resolution_rationale", "")
        if not _safe_bool(old.get("manual_review")):
            base["postprocess_version"]=POSTPROCESS_VERSION
            rows.append(base); continue
        me=meta.loc[meta["_exam_key_v43"].astype(str).eq(key)]
        idx=_lookup_meta_for_exam(me); cid_map=_candidate_id_map(me); pe=prof_by.get(key, pd.DataFrame())
        resolved=None

        # A: unique direct multiphase axial source series.
        direct=[p for _,p in pe.iterrows() if _direct_axial(p)]
        if len(direct)==1:
            uid=str(direct[0].get("series_instance_uid"))
            resolved=_apply_selection(base,[uid],idx,cid_map,"single_series","high","DIRECT_AXIAL_MULTIPHASE",
                "Header-only DICOM profiling directly demonstrates repeated temporal volumes in one eligible axial source series.")

        # B: multiple separate single-volume source series form one clear temporal group.
        if resolved is None:
            group=_split_phase_group(pe,idx)
            if group:
                resolved=_apply_selection(base,group,idx,cid_map,"series_group","high","SPLIT_AXIAL_PHASE_GROUP",
                    "Three or more geometry-compatible axial source series form a unique ordered dynamic phase group.")

        # C: prove that one unique complete sagittal DCE acquisition exists while
        # all plausible axial candidates are single-volume. Coronal is not an
        # automatic fallback. The legacy rule identifier is retained for output
        # compatibility, but its semantics are now sagittal-only.
        if resolved is None and not pe.empty:
            sagittal=[p for _,p in pe.iterrows() if _confirmed_sagittal_dce(p, mdacc_direct)]
            axial_plaus=[p for _,p in pe.iterrows() if _valid_axial_profile(p)]
            axial_direct=[p for p in axial_plaus if _safe_bool(p.get("direct_multiphase"))]
            axial_profile_complete=bool(axial_plaus) and all(int(to_float(p.get("profile_files_readable")) or 0)>0 for p in axial_plaus)
            axial_single=bool(axial_plaus) and all((to_float(p.get("estimated_phase_count")) or 1.0)<1.75 for p in axial_plaus)
            # Do not conclude "no axial target" when two or more axial dynamic/vendor-family
            # source series could themselves be a split temporal acquisition that is not yet
            # sufficiently structured for automatic grouping.
            axial_dynamic_like=[p for p in axial_plaus if _safe_bool(p.get("explicit_dynamic_text")) or _safe_bool(p.get("vendor_dce_hint"))]
            possible_axial_split = len(axial_dynamic_like) >= 2
            if len(sagittal)==1 and not axial_direct and axial_profile_complete and axial_single and not possible_axial_split:
                resolved=_apply_selection(base,[],idx,cid_map,"no_target_found","high","NONAXIAL_DCE_ONLY_CONFIRMED",
                    "DICOM temporal profiling confirms one unique complete ORIGINAL/PRIMARY sagittal multiphase DCE acquisition; all eligible axial source candidates are single-volume and no plausible axial split acquisition remains.")
                resolved["primary_series_instance_uid"]=None; resolved["primary_series_description"]=None

        # D: very strong cohort-derived protocol template + exact technical match + existing Qwen concordance.
        # This pseudo-label-derived promotion rule was validated on MDACC.  Do not
        # use it to auto-promote external generic-layout datasets (Duke/UPMC), where
        # protocol naming can make a single post-contrast phase look deceptively
        # similar to the cohort template.  External datasets remain evidence-driven
        # by direct temporal profiling and deterministic split-series rules.
        source_layouts=set(me.get("source_layout", pd.Series(dtype="string")).dropna().astype(str))
        generic_external=bool(source_layouts.intersection({"duke","upmc_recursive","generic"}))
        if resolved is None and allow_template_auto and not generic_external:
            templ=_template_for_exam(me,templates) if not templates.empty else None
            if templ is not None:
                uid=_very_strong_template_candidate(me,pe,templ,old,mdacc_direct)
                if uid:
                    resolved=_apply_selection(base,[uid],idx,cid_map,"single_series","high","VERY_STRONG_PROTOCOL_TEMPLATE_QWEN_CONCORDANCE",
                        f"Very-strong protocol template (n={int(templ.get('n_reference_exams',0))}, purity={float(templ.get('target_family_purity',0)):.3f}) matches one technically compatible axial source series and agrees with the existing Qwen primary selection.")

        if resolved is None:
            base["postprocess_version"]=POSTPROCESS_VERSION
            base["v43_resolution_rule"]="UNRESOLVED_AFTER_TEMPORAL_TEMPLATE"
            base["v43_resolution_rationale"]="No v4.3 evidence tier met the conservative automatic-resolution criteria."
            rows.append(base)
        else:
            rows.append(resolved)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--metadata-csv",required=True)
    ap.add_argument("--v42-predictions",required=True)
    ap.add_argument("--profiles-csv",required=True)
    ap.add_argument("--templates-csv",required=True)
    ap.add_argument("--out-dir",required=True)
    ap.add_argument("--disable-template-auto",action="store_true")
    ap.add_argument("--mdacc-direct-sagittal", action="store_true")
    args=ap.parse_args(argv)
    meta=read_csv_preserve_ids(args.metadata_csv,low_memory=False)
    p42=read_csv_preserve_ids(args.v42_predictions,low_memory=False)
    prof=read_csv_preserve_ids(args.profiles_csv,low_memory=False)
    templ=read_csv_preserve_ids(args.templates_csv,low_memory=False)
    final=resolve(meta,p42,prof,templ,allow_template_auto=not args.disable_template_auto,
                  mdacc_direct=args.mdacc_direct_sagittal)
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    final.to_csv(out/"dce_predictions_local_v43.csv",index=False)
    manual=final["manual_review"].fillna(True).astype(bool)
    final.loc[~manual].to_csv(out/"automatic_selection_cases_v43.csv",index=False)
    final.loc[manual].to_csv(out/"manual_review_cases_v43.csv",index=False)
    newly=(p42["manual_review"].fillna(True).astype(bool).to_numpy()) & (~manual.to_numpy())
    final.loc[newly].to_csv(out/"newly_resolved_from_v42_v43.csv",index=False)
    rule_counts=final.loc[newly,"v43_resolution_rule"].value_counts()
    summary=[
        "v4.3 temporal + protocol resolver summary",
        f"Exams: {len(final):,}",
        f"Automatic: {int((~manual).sum()):,}",
        f"Manual review: {int(manual.sum()):,}",
        f"Newly resolved from v4.2 manual: {int(newly.sum()):,}",
        f"Manual-review rate: {100*manual.mean():.2f}%",
        "", "New v4.3 automatic-resolution rules:", rule_counts.to_string() if len(rule_counts) else "NONE",
    ]
    (out/"v43_summary.txt").write_text("\n".join(summary)+"\n")
    print("\n".join(summary)); print(f"Main: {out/'dce_predictions_local_v43.csv'}")

if __name__=="__main__": main()
