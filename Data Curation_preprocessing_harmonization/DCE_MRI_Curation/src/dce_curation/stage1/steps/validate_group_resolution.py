#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
from typing import Any, Optional, Tuple
import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids
from dce_curation.stage1.temporal_common import exam_key_from_meta, norm_text, to_float, row_candidate_status


def _b(v:Any)->bool:
    if isinstance(v,bool): return v
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return str(v).strip().lower() in {'1','true','yes','y'}

def _has(v:Any)->bool:
    if v is None:return False
    try:
        if pd.isna(v):return False
    except Exception:pass
    return bool(str(v).strip())

def _phase(desc:Any)->Optional[int]:
    m=re.search(r'(?i)\bph\s*0*(\d+)\b',str(desc or ''))
    return int(m.group(1)) if m else None

def _q(v:Any,nd:int=4)->str:
    f=to_float(v); return '' if f is None else f'{f:.{nd}f}'

def _fp(r:pd.Series)->Tuple[str,...]:
    return (norm_text(r.get('protocol_name')),norm_text(r.get('manufacturer')),norm_text(r.get('manufacturer_model_name')),
            norm_text(r.get('mr_acquisition_type')),_q(r.get('rows'),0),_q(r.get('columns'),0),_q(r.get('repetition_time'),4),
            _q(r.get('echo_time'),4),_q(r.get('flip_angle'),2),_q(r.get('slice_thickness'),3),str(r.get('pixel_spacing','')))

def _robust(p:pd.Series)->bool:
    tpi=int(to_float(p.get('unique_temporal_position_ids')) or 0); pos=int(to_float(p.get('unique_spatial_positions')) or 0); rep=to_float(p.get('spatial_repetition_ratio')) or 0
    return tpi>=2 or (pos>=16 and rep>=1.75)

def _uids(v:Any):
    if v is None:return []
    try:
        if pd.isna(v):return []
    except Exception:pass
    return [x for x in str(v).split(';') if x]

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--metadata-csv',required=True)
    ap.add_argument('--profiles-csv',required=True)
    ap.add_argument('--v43-predictions',required=True)
    ap.add_argument('--v44-predictions',required=True)
    args=ap.parse_args(argv)
    meta=read_csv_preserve_ids(args.metadata_csv,low_memory=False); prof=read_csv_preserve_ids(args.profiles_csv,low_memory=False); p43=read_csv_preserve_ids(args.v43_predictions,low_memory=False); p44=read_csv_preserve_ids(args.v44_predictions,low_memory=False)
    meta['_exam_key']=meta.apply(exam_key_from_meta,axis=1)
    midx={str(r.get('series_instance_uid')):r for _,r in meta.iterrows() if pd.notna(r.get('series_instance_uid'))}
    pidx={str(r.get('series_instance_uid')):r for _,r in prof.iterrows() if pd.notna(r.get('series_instance_uid'))}
    assert len(p44)==len(p43), f'exam count changed: v43={len(p43)}, v44={len(p44)}'
    assert p43['exam_key'].nunique()==len(p43), 'duplicate exam_key in v4.3'
    assert p44['exam_key'].nunique()==len(p44), 'duplicate exam_key in v4.4'
    assert set(p43['exam_key'].astype(str))==set(p44['exam_key'].astype(str)), 'exam-key set changed from v4.3 to v4.4'
    assert p44.exam_key.nunique()==len(p44), 'duplicate exam_key in v44'
    j=p43[['exam_key','manual_review','selected_series_instance_uids','target_type']].merge(p44[['exam_key','manual_review','selected_series_instance_uids','target_type','v44_resolution_rule']],on='exam_key',suffixes=('_43','_44'),validate='one_to_one')
    old_auto=~j.manual_review_43.fillna(True).astype(bool)
    changed_old_auto=j.loc[old_auto & ((j.selected_series_instance_uids_43.fillna('')!=j.selected_series_instance_uids_44.fillna('')) | (j.target_type_43!=j.target_type_44))]
    assert len(changed_old_auto)==0, 'v44 changed pre-existing v43 automatic selection(s)'
    newly=j[j.manual_review_43.fillna(True).astype(bool) & ~j.manual_review_44.fillna(True).astype(bool)]
    assert set(newly.v44_resolution_rule.unique()) <= {'DIXON_WATER_MULTIPHASE_PREFERRED','PHASE_GROUP_WITH_BASE'}

    invalid_selected=[]; invalid_pair=[]; invalid_group=[]
    for _,r in p44.loc[~p44.manual_review.fillna(True).astype(bool)].iterrows():
        for uid in _uids(r.get('selected_series_instance_uids')):
            m=midx.get(uid)
            if m is None: invalid_selected.append((r.exam_key,uid,'missing metadata')); continue
            st=row_candidate_status(m)
            if st['orientation']!='axial' or st['non_orientation_exclusions'] or str(m.get('data_quality_status','')).upper()=='PARTIAL_DICOM_SERIES':
                invalid_selected.append((r.exam_key,uid,'invalid selected source'))
    for _,r in p44.loc[p44.v44_resolution_rule.eq('DIXON_WATER_MULTIPHASE_PREFERRED')].iterrows():
        us=_uids(r.selected_series_instance_uids)
        if len(us)!=1: invalid_pair.append((r.exam_key,'selected count')); continue
        sp=pidx.get(us[0])
        if sp is None or not _b(sp.get('dixon_water')) or _b(sp.get('dixon_fat')) or not _robust(sp): invalid_pair.append((r.exam_key,'selected not robust WATER')); continue
        pe=prof[prof.exam_key.astype(str).eq(str(r.exam_key))]
        fat=pe[pe.dixon_fat.apply(_b)]
        fat=fat[[(_robust(x) and _b(x.get('strong_multiphase')) and (_b(x.get('explicit_dynamic_text')) or _b(x.get('vendor_dce_hint'))) and (not _has(x.get('non_orientation_exclusions'))) and str(x.get('orientation'))=='axial') for _,x in fat.iterrows()]] if len(fat) else fat
        if len(fat)!=1: invalid_pair.append((r.exam_key,'no unique FAT peer')); continue
        fm=midx.get(str(fat.iloc[0].series_instance_uid)); wm=midx.get(us[0])
        if fm is None or wm is None or _fp(fm)!=_fp(wm): invalid_pair.append((r.exam_key,'fingerprint mismatch'))
    for _,r in p44.loc[p44.v44_resolution_rule.eq('PHASE_GROUP_WITH_BASE')].iterrows():
        us=_uids(r.selected_series_instance_uids); rows=[midx.get(u) for u in us]
        if len(us)<4 or any(x is None for x in rows): invalid_group.append((r.exam_key,'group size/metadata')); continue
        fps={_fp(x) for x in rows}
        if len(fps)!=1: invalid_group.append((r.exam_key,'fingerprint mismatch')); continue
        nums=[_phase(x.get('series_description')) for x in rows[1:]]
        if nums!=list(range(1,len(nums)+1)): invalid_group.append((r.exam_key,'noncontiguous phases')); continue
        if _phase(rows[0].get('series_description')) is not None: invalid_group.append((r.exam_key,'base has phase label')); continue
        if any('FAT' in str(x.get('series_description','')).upper() for x in rows): invalid_group.append((r.exam_key,'FAT selected'))
    assert not invalid_selected, f'invalid automatic selected series: {invalid_selected[:5]}'
    assert not invalid_pair, f'invalid DIXON pair rule: {invalid_pair[:5]}'
    assert not invalid_group, f'invalid phase group rule: {invalid_group[:5]}'
    manual=p44.manual_review.fillna(True).astype(bool)
    print('v4.4 validation summary')
    print('  exams:',len(p44)); print('  automatic:',int((~manual).sum())); print('  manual review:',int(manual.sum())); print('  newly resolved:',len(newly))
    print('  invalid automatic selected series:',len(invalid_selected)); print('  invalid DIXON pair rules:',len(invalid_pair)); print('  invalid phase group rules:',len(invalid_group)); print('VALIDATION PASSED')
if __name__=='__main__':main()
