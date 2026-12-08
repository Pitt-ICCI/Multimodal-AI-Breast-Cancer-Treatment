#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1.temporal_common import exam_key_from_meta, row_candidate_status, split_semicolon

def _bool(v):
    if isinstance(v, bool): return v
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return str(v).strip().lower() in {'1','true','yes','y'}

def _has_text(v):
    if v is None: return False
    try:
        if pd.isna(v): return False
    except Exception: pass
    return bool(str(v).strip())


def main(argv=None) -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions-csv',required=True)
    ap.add_argument('--metadata-csv',required=True)
    ap.add_argument('--profiles-csv',required=True)
    ap.add_argument("--mdacc-direct-sagittal", action="store_true")
    args=ap.parse_args(argv)
    pred=read_csv_preserve_ids(args.predictions_csv,low_memory=False)
    meta=read_csv_preserve_ids(args.metadata_csv,low_memory=False)
    prof=read_csv_preserve_ids(args.profiles_csv,low_memory=False)
    if pred['exam_key'].nunique()!=len(pred): raise RuntimeError('duplicate exam_key in v4.3')
    # Dataset-independent cohort integrity check.  The original MDACC validator used a
    # fixed cohort size (1,726); external datasets must instead preserve the exam keys
    # represented by the current metadata table.
    meta_exam_keys = {str(exam_key_from_meta(r)) for _, r in meta.iterrows()}
    pred_exam_keys = set(pred['exam_key'].dropna().astype(str))
    if pred_exam_keys != meta_exam_keys:
        missing = sorted(meta_exam_keys - pred_exam_keys)[:10]
        extra = sorted(pred_exam_keys - meta_exam_keys)[:10]
        raise RuntimeError(
            f'exam-key set changed between metadata and v4.3: '
            f'metadata={len(meta_exam_keys)}, predictions={len(pred_exam_keys)}, '
            f'missing_examples={missing}, extra_examples={extra}'
        )
    uid_meta={str(r.series_instance_uid):r for _,r in meta.iterrows() if pd.notna(r.series_instance_uid)}
    prof_idx={str(r.series_instance_uid):r for _,r in prof.iterrows() if pd.notna(r.series_instance_uid)}
    invalid=[]; bad_direct=[]; bad_notarget=[]; bad_template=[]
    auto=pred.loc[~pred['manual_review'].fillna(True).astype(bool)]
    for _,p in auto.iterrows():
        rule=str(p.get('v43_resolution_rule','') or '')
        uids=split_semicolon(p.get('selected_series_instance_uids'))
        for uid in uids:
            r=uid_meta.get(uid)
            if r is None:
                invalid.append((p.exam_key,uid,'UID_NOT_IN_METADATA')); continue
            st=row_candidate_status(r)
            if st['orientation']!='axial' or st['non_orientation_exclusions']:
                invalid.append((p.exam_key,uid,','.join(st['exclusions'])))
            if str(r.get('data_quality_status','')).upper()=='PARTIAL_DICOM_SERIES':
                invalid.append((p.exam_key,uid,'PARTIAL_DICOM_SERIES'))
        if rule=='DIRECT_AXIAL_MULTIPHASE':
            duid = uids[0] if len(uids)==1 else ''
            pr = prof_idx.get(duid) if duid else None
            dce_hint = False if pr is None else (_bool(pr.get('explicit_dynamic_text',False)) or _bool(pr.get('vendor_dce_hint',False)))
            if (len(uids)!=1 or pr is None or not _bool(pr.get('strong_multiphase',False)) or not dce_hint):
                bad_direct.append(p.exam_key)
        if rule=='NONAXIAL_DCE_ONLY_CONFIRMED':
            pe=prof.loc[prof.exam_key.astype(str).eq(str(p.exam_key))].copy()
            if not pe.empty:
                pe['_no_nonorient_excl'] = ~pe['non_orientation_exclusions'].apply(_has_text)
                pe['_dce_hint'] = pe['explicit_dynamic_text'].apply(_bool) | pe['vendor_dce_hint'].apply(_bool)
                pe['_direct'] = pe['direct_multiphase'].apply(_bool)
                pe['_strong'] = pe['strong_multiphase'].apply(_bool)
                pe['_original'] = pe['original_primary'].apply(_bool)
                pe['_complete'] = pe['data_quality_status'].fillna('').astype(str).str.upper().ne('PARTIAL_DICOM_SERIES')
                pe['_readable'] = pd.to_numeric(pe['profile_files_readable'], errors='coerce').fillna(0).gt(0)
                evidence=pe['_direct'] if args.mdacc_direct_sagittal else pe['_strong']
                sagittal=pe[(pe.orientation=='sagittal') & pe['_no_nonorient_excl'] & evidence & pe['_dce_hint'] & pe['_original'] & pe['_complete'] & pe['_readable']]
                axial_direct=pe[(pe.orientation=='axial') & pe['_no_nonorient_excl'] & pe['_direct']]
            else:
                sagittal=pe; axial_direct=pe
            if len(sagittal)!=1 or not axial_direct.empty or str(p.get('target_type'))!='no_target_found':
                bad_notarget.append(p.exam_key)
        if rule=='VERY_STRONG_PROTOCOL_TEMPLATE_QWEN_CONCORDANCE':
            if len(uids)!=1 or str(p.get('v42_manual_review','')).lower() not in {'true','1'}:
                bad_template.append(p.exam_key)
    print('v4.3 validation summary')
    print('  exams:',len(pred))
    print('  automatic:',len(auto))
    print('  manual review:',int(pred.manual_review.fillna(True).astype(bool).sum()))
    print('  newly resolved:',int((pred.get('v42_manual_review',False).fillna(False).astype(bool) & ~pred.manual_review.fillna(True).astype(bool)).sum()))
    print('  invalid automatic selected series:',len(invalid))
    print('  invalid DIRECT_AXIAL_MULTIPHASE rules:',len(bad_direct))
    print('  invalid NONAXIAL_DCE_ONLY rules:',len(bad_notarget))
    print('  invalid template rules:',len(bad_template))
    if invalid or bad_direct or bad_notarget or bad_template:
        print('invalid examples:',(invalid+[(x,'','BAD_DIRECT') for x in bad_direct]+[(x,'','BAD_NOTARGET') for x in bad_notarget])[:20])
        raise RuntimeError('VALIDATION FAILED')
    print('VALIDATION PASSED')

if __name__=='__main__': main()
