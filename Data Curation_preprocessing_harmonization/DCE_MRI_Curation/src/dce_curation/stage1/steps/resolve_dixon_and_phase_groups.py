#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1 import temporal_candidates as sel
from dce_curation.stage1.temporal_common import exam_key_from_meta, norm_text, row_candidate_status, to_float

POSTPROCESS_VERSION='v44_dixon_phase_resolver'


def _safe_bool(v: Any) -> bool:
    if isinstance(v,bool): return v
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return str(v).strip().lower() in {'1','true','yes','y'}

def _has_text(v: Any) -> bool:
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return bool(str(v).strip())

def _phase_num(desc: Any) -> Optional[int]:
    m=re.search(r'(?i)\bph\s*0*(\d+)\b', str(desc or ''))
    return int(m.group(1)) if m else None

def _q(v: Any, nd:int=4) -> str:
    f=to_float(v)
    return '' if f is None else f'{f:.{nd}f}'

def _fingerprint(r: pd.Series) -> Tuple[str,...]:
    return (
        norm_text(r.get('protocol_name')), norm_text(r.get('manufacturer')), norm_text(r.get('manufacturer_model_name')),
        norm_text(r.get('mr_acquisition_type')), _q(r.get('rows'),0), _q(r.get('columns'),0),
        _q(r.get('repetition_time'),4), _q(r.get('echo_time'),4), _q(r.get('flip_angle'),2),
        _q(r.get('slice_thickness'),3), str(r.get('pixel_spacing','')),
    )

def _eligible_axial_profile(p: pd.Series) -> bool:
    return (
        str(p.get('orientation'))=='axial'
        and not _has_text(p.get('non_orientation_exclusions'))
        and str(p.get('data_quality_status','')).upper()!='PARTIAL_DICOM_SERIES'
        and int(to_float(p.get('profile_files_readable')) or 0)>0
    )

def _robust_temporal(p: pd.Series) -> bool:
    # NumberOfTemporalPositions alone can be inherited by a phase-split child series.
    # Require actual multiple TemporalPositionIdentifiers OR repeated spatial volumes.
    tpi=int(to_float(p.get('unique_temporal_position_ids')) or 0)
    pos=int(to_float(p.get('unique_spatial_positions')) or 0)
    rep=to_float(p.get('spatial_repetition_ratio')) or 0.0
    return tpi>=2 or (pos>=16 and rep>=1.75)

def _robust_direct_dce(p: pd.Series) -> bool:
    return (
        _eligible_axial_profile(p)
        and _robust_temporal(p)
        and _safe_bool(p.get('strong_multiphase'))
        and (_safe_bool(p.get('explicit_dynamic_text')) or _safe_bool(p.get('vendor_dce_hint')))
    )

def _candidate_id_map(meta_exam: pd.DataFrame) -> Dict[str,str]:
    try:
        _, lookup, _ = sel.make_exam_candidates(meta_exam)
    except Exception:
        return {}
    out={}
    for cid,info in lookup.items():
        uid=str(info.get('series_instance_uid','') or '')
        if uid and uid!='nan': out[uid]=cid
        for dup in info.get('duplicate_equivalents',[]) or []:
            duid=str(dup.get('series_instance_uid','') or '')
            if duid and duid!='nan': out[duid]=cid
    return out

def _apply_selection(base: Dict[str,Any], uids: List[str], meta_idx: Dict[str,pd.Series], cid_map: Dict[str,str],
                     rule: str, rationale: str, primary_uid: Optional[str]=None) -> Dict[str,Any]:
    out=dict(base)
    rows=[meta_idx[u] for u in uids if u in meta_idx]
    if primary_uid is None: primary_uid=uids[0] if uids else None
    primary=meta_idx.get(primary_uid) if primary_uid else None
    cids=[]
    for u in uids:
        cid=cid_map.get(u)
        if cid and cid not in cids: cids.append(cid)
    pcid=cid_map.get(primary_uid,'NONE') if primary_uid else 'NONE'
    out.update({
        'selected_candidate_ids':';'.join(cids), 'primary_candidate_id':pcid,
        'selected_series_instance_uids':';'.join(uids),
        'selected_series_numbers':';'.join(str(r.get('series_number','')) for r in rows),
        'selected_series_descriptions':' | '.join(str(r.get('series_description','')) for r in rows),
        'selected_scan_ids':';'.join(str(r.get('scan_id','')) for r in rows),
        'selected_dicom_folders':' | '.join(str(r.get('dicom_folder','')) for r in rows),
        'primary_series_instance_uid':primary_uid,
        'primary_series_number': primary.get('series_number') if primary is not None else None,
        'primary_series_description': primary.get('series_description') if primary is not None else None,
        'primary_scan_id': primary.get('scan_id') if primary is not None else None,
        'primary_dicom_folder': primary.get('dicom_folder') if primary is not None else None,
        'primary_num_dicom_actual': primary.get('num_dicom_effective') if primary is not None else None,
        'primary_derived_orientation':'axial' if primary is not None else None,
        'target_type':'single_series' if len(uids)==1 else 'series_group',
        'confidence':'high','manual_review':False,'review_reasons':'',
        'postprocess_version':POSTPROCESS_VERSION,
        'v44_resolution_rule':rule,'v44_resolution_rationale':rationale,
    })
    return out

def _paired_dixon_water(pe: pd.DataFrame, meta_idx: Dict[str,pd.Series]) -> Optional[str]:
    direct=[p for _,p in pe.iterrows() if _robust_direct_dce(p)]
    if len(direct)!=2: return None
    water=[p for p in direct if _safe_bool(p.get('dixon_water'))]
    fat=[p for p in direct if _safe_bool(p.get('dixon_fat'))]
    if len(water)!=1 or len(fat)!=1: return None
    wu=str(water[0].get('series_instance_uid')); fu=str(fat[0].get('series_instance_uid'))
    if wu not in meta_idx or fu not in meta_idx: return None
    if _fingerprint(meta_idx[wu]) != _fingerprint(meta_idx[fu]): return None
    # Confirm parallel reconstructions have the same spatial/temporal dimensions.
    checks=['num_dicom_metadata','unique_spatial_positions','unique_temporal_position_ids']
    for c in checks:
        a=to_float(water[0].get(c)); b=to_float(fat[0].get(c))
        if a is None or b is None or abs(a-b)>0.01: return None
    pa=to_float(water[0].get('estimated_phase_count')); pb=to_float(fat[0].get('estimated_phase_count'))
    if pa is None or pb is None or abs(pa-pb)>0.05: return None
    return wu

def _phase_group_with_base(pe: pd.DataFrame, meta_idx: Dict[str,pd.Series]) -> Optional[List[str]]:
    # Phase-child series are single spatial volumes even when NumberOfTemporalPositions describes the parent acquisition.
    c=[]
    for _,p in pe.iterrows():
        if not _eligible_axial_profile(p): continue
        if not (_safe_bool(p.get('explicit_dynamic_text')) or _safe_bool(p.get('vendor_dce_hint'))): continue
        pn=_phase_num(p.get('series_description'))
        if pn is None: continue
        if _robust_temporal(p): continue
        uid=str(p.get('series_instance_uid')); r=meta_idx.get(uid)
        if r is None: continue
        c.append((uid,pn,p,r))
    if len(c)<3: return None

    # Prefer WATER component when DIXON phase children are present; never include FAT.
    water=[x for x in c if _safe_bool(x[2].get('dixon_water'))]
    if len(water)>=3:
        chosen=water; is_water=True
    else:
        chosen=[x for x in c if not _safe_bool(x[2].get('dixon_fat'))]; is_water=False
    if len(chosen)<3: return None
    fps={_fingerprint(x[3]) for x in chosen}
    if len(fps)!=1: return None
    nums=[x[1] for x in chosen]
    if len(nums)!=len(set(nums)): return None
    nums_sorted=sorted(nums)
    if nums_sorted != list(range(1,max(nums_sorted)+1)): return None

    # If DIXON, require matching FAT phase children as corroboration.
    if is_water:
        fat=[x for x in c if _safe_bool(x[2].get('dixon_fat'))]
        fat_nums=sorted(x[1] for x in fat)
        if fat_nums != nums_sorted: return None
        if any(_fingerprint(x[3]) != next(iter(fps)) for x in fat): return None

    # Find the unique nearest preceding, non-phase base series with identical acquisition fingerprint.
    phase_series_numbers=[to_float(x[3].get('series_number')) for x in chosen]
    phase_series_numbers=[x for x in phase_series_numbers if x is not None]
    if not phase_series_numbers: return None
    first_num=min(phase_series_numbers)
    bases=[]
    for _,p in pe.iterrows():
        if not _eligible_axial_profile(p): continue
        if _phase_num(p.get('series_description')) is not None: continue
        if not (_safe_bool(p.get('explicit_dynamic_text')) or _safe_bool(p.get('vendor_dce_hint'))): continue
        if is_water and not _safe_bool(p.get('dixon_water')): continue
        if (not is_water) and _safe_bool(p.get('dixon_fat')): continue
        uid=str(p.get('series_instance_uid')); r=meta_idx.get(uid)
        if r is None or _fingerprint(r)!=next(iter(fps)): continue
        sn=to_float(r.get('series_number'))
        if sn is None or sn>=first_num: continue
        bases.append((sn,uid,r,p))
    if not bases: return None
    bases.sort(key=lambda x:x[0])
    base_uid=bases[-1][1]

    chosen.sort(key=lambda x:x[1])
    return [base_uid]+[x[0] for x in chosen]

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--metadata-csv',required=True)
    ap.add_argument('--v43-predictions',required=True)
    ap.add_argument('--profiles-csv',required=True)
    ap.add_argument('--out-dir',required=True)
    args=ap.parse_args(argv)
    meta=read_csv_preserve_ids(args.metadata_csv,low_memory=False); p43=read_csv_preserve_ids(args.v43_predictions,low_memory=False); prof=read_csv_preserve_ids(args.profiles_csv,low_memory=False)
    meta=meta.copy(); meta['_exam_key_v44']=meta.apply(exam_key_from_meta,axis=1)
    prof_by={k:g for k,g in prof.groupby(prof['exam_key'].astype(str),sort=False)}
    outrows=[]
    for _,old in p43.iterrows():
        base=old.to_dict(); base['v43_manual_review']=old.get('manual_review'); base['v43_confidence']=old.get('confidence'); base['v43_review_reasons']=old.get('review_reasons')
        base.setdefault('v44_resolution_rule','UNCHANGED_V43'); base.setdefault('v44_resolution_rationale','')
        if not _safe_bool(old.get('manual_review')):
            base['postprocess_version']=POSTPROCESS_VERSION; outrows.append(base); continue
        key=str(old.get('exam_key')); me=meta.loc[meta['_exam_key_v44'].astype(str).eq(key)]
        idx={str(r.get('series_instance_uid')):r for _,r in me.iterrows() if pd.notna(r.get('series_instance_uid'))}
        cid_map=_candidate_id_map(me); pe=prof_by.get(key,pd.DataFrame())
        resolved=None
        if not pe.empty:
            wu=_paired_dixon_water(pe,idx)
            if wu:
                resolved=_apply_selection(base,[wu],idx,cid_map,'DIXON_WATER_MULTIPHASE_PREFERRED',
                    'DICOM headers show exactly one WATER and one FAT reconstruction of the same complete axial multiphase DCE acquisition; the technically matched WATER reconstruction is selected and FAT is excluded.',primary_uid=wu)
        if resolved is None and not pe.empty:
            grp=_phase_group_with_base(pe,idx)
            if grp:
                resolved=_apply_selection(base,grp,idx,cid_map,'PHASE_GROUP_WITH_BASE',
                    'A technically matched pre/base volume followed by contiguous phase-labeled axial DCE volumes forms a complete split DCE acquisition; WATER phases are preferred for DIXON and FAT phases are excluded.',primary_uid=grp[0])
        if resolved is None:
            base['postprocess_version']=POSTPROCESS_VERSION; base['v44_resolution_rule']='UNRESOLVED_AFTER_V44'; base['v44_resolution_rationale']='No v4.4 DIXON-pair or phase-group criterion was met.'; outrows.append(base)
        else: outrows.append(resolved)
    final=pd.DataFrame(outrows); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    final.to_csv(out/'dce_predictions_local_v44.csv',index=False)
    manual=final['manual_review'].fillna(True).astype(bool)
    final.loc[~manual].to_csv(out/'automatic_selection_cases_v44.csv',index=False)
    final.loc[manual].to_csv(out/'manual_review_cases_v44.csv',index=False)
    oldmanual=p43['manual_review'].fillna(True).astype(bool).to_numpy(); newly=oldmanual & (~manual.to_numpy())
    final.loc[newly].to_csv(out/'newly_resolved_from_v43_v44.csv',index=False)
    counts=final.loc[newly,'v44_resolution_rule'].value_counts()
    summary=['v4.4 DIXON/phase-group post-processing summary',f'Exams: {len(final):,}',f'Automatic: {int((~manual).sum()):,}',f'Manual review: {int(manual.sum()):,}',f'Newly resolved from v4.3 manual: {int(newly.sum()):,}',f'Manual-review rate: {100*manual.mean():.2f}%','', 'New v4.4 rules:', counts.to_string() if len(counts) else 'NONE']
    (out/'v44_summary.txt').write_text('\n'.join(summary)+'\n'); print('\n'.join(summary))
    print('Main:',out/'dce_predictions_local_v44.csv')

if __name__=='__main__': main()
