#!/usr/bin/env python3
"""Post-hoc audit of VTaC B2 three-seed channel ablation; exploratory Validation only.

Usage:
  python B2_채널제거_결과검증_v0.1.0.py \
    --summary ablation_summary.json --events channel_ablation_events.csv --out output_dir
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ('II','V','PLETH')
STATUS_SUPPORTED='scorable'
STATUS_UNSUPPORTED='unsupported_no_ecg_after_ablation'
STATUS_MISSING='already_missing'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(args):
    summary = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    rows = pd.read_csv(args.events,dtype={'event':str,'record':str,'drop_channel':str,'status':str,'original_mask':str})
    required={'event','record','label','drop_channel','status','baseline_mean_score','ablated_mean_score','abs_score_change','prediction_flip','original_mask'}
    assert required <= set(rows.columns), f'Missing fields: {required-set(rows.columns)}'
    assert summary['status']=='completed_development_validation_only'
    assert summary['test_used'] is False
    assert summary['n_validation']==490
    assert len(rows)==490*3
    assert rows.drop_channel.isin(CHANNELS).all()
    assert rows.duplicated(['event','drop_channel']).sum()==0
    assert rows.event.nunique()==490
    assert rows.groupby('event').drop_channel.nunique().eq(3).all()
    assert rows.groupby('event').label.nunique().eq(1).all()
    assert rows.groupby('event').original_mask.nunique().eq(1).all()
    assert rows.groupby('event').baseline_mean_score.apply(lambda x:x.max()-x.min()).max()<1e-12
    assert rows.label.isin([0,1]).all()
    assert rows.status.isin([STATUS_SUPPORTED,STATUS_UNSUPPORTED,STATUS_MISSING]).all()
    assert rows.baseline_mean_score.between(0,1).all()
    assert rows.original_mask.isin(['111','110','101','100']).all()
    sc=rows.loc[rows.status==STATUS_SUPPORTED].copy()
    out_of_scope=rows.loc[rows.status!=STATUS_SUPPORTED]
    assert sc[['ablated_mean_score','abs_score_change','prediction_flip']].notna().all().all()
    assert out_of_scope[['ablated_mean_score','abs_score_change','prediction_flip']].isna().all().all()
    assert sc.ablated_mean_score.between(0,1).all()
    assert np.allclose(sc.abs_score_change,np.abs(sc.ablated_mean_score-sc.baseline_mean_score),atol=1e-7)
    sc['before_pred']=sc.baseline_mean_score.ge(.5).astype(int)
    sc['after_pred']=sc.ablated_mean_score.ge(.5).astype(int)
    assert np.array_equal(sc.prediction_flip.astype(int).values,(sc.before_pred!=sc.after_pred).astype(int).values)
    assert set(summary['channels'])==set(CHANNELS)
    bychannel=[]
    for ch in CHANNELS:
        all_ch=rows[rows.drop_channel==ch]
        s=sc[sc.drop_channel==ch]
        b=summary['channels'][ch]
        status_counts=all_ch.status.value_counts().to_dict()
        assert b['scorable']==len(s)
        assert b['unsupported_after_ablation']==status_counts.get(STATUS_UNSUPPORTED,0)
        assert b['already_missing']==status_counts.get(STATUS_MISSING,0)
        assert b['score_flip_at_diagnostic_threshold']==int(s.prediction_flip.sum())
        assert abs(b['mean_absolute_score_change']-s.abs_score_change.mean())<2e-8
        tp_b=int(((s.label==1)&(s.before_pred==1)).sum())
        fn_b=int(((s.label==1)&(s.before_pred==0)).sum())
        fp_b=int(((s.label==0)&(s.before_pred==1)).sum())
        tn_b=int(((s.label==0)&(s.before_pred==0)).sum())
        tp_a=int(((s.label==1)&(s.after_pred==1)).sum())
        fn_a=int(((s.label==1)&(s.after_pred==0)).sum())
        fp_a=int(((s.label==0)&(s.after_pred==1)).sum())
        tn_a=int(((s.label==0)&(s.after_pred==0)).sum())
        bychannel.append({'drop_channel':ch,'n_scorable':len(s),
            'n_unsupported':status_counts.get(STATUS_UNSUPPORTED,0),
            'n_already_missing':status_counts.get(STATUS_MISSING,0),
            'mean_absolute_score_change':s.abs_score_change.mean(),
            'mean_signed_score_change':(s.ablated_mean_score-s.baseline_mean_score).mean(),
            'flip_count':int(s.prediction_flip.sum()),'flip_rate_scorable':s.prediction_flip.mean(),
            'TP_baseline':tp_b,'FN_baseline':fn_b,'FP_baseline':fp_b,'TN_baseline':tn_b,
            'TP_ablated':tp_a,'FN_ablated':fn_a,'FP_ablated':fp_a,'TN_ablated':tn_a,
            'FN_change':fn_a-fn_b,'FP_change':fp_a-fp_b,
            'VT_correct_to_FN':int(((s.label==1)&(s.before_pred==1)&(s.after_pred==0)).sum()),
            'VT_FN_to_correct':int(((s.label==1)&(s.before_pred==0)&(s.after_pred==1)).sum())})
    counts=pd.DataFrame(bychannel)
    events=rows.drop_duplicates('event').copy().sort_values('event')
    assert len(events)==490
    assert len(events[events.label==1])==140 and len(events[events.label==0])==350
    events['baseline_pred_0p5']=events.baseline_mean_score.ge(.5).astype(int)
    events['baseline_FN']=events.label.eq(1)&events.baseline_pred_0p5.eq(0)
    events['baseline_FP']=events.label.eq(0)&events.baseline_pred_0p5.eq(1)
    flipped=set(sc.loc[sc.prediction_flip.eq(1),'event'])
    unsupported=set(rows.loc[rows.status==STATUS_UNSUPPORTED,'event'])
    events['any_prediction_flip']=events.event.isin(flipped)
    events['any_no_ecg_after_ablation']=events.event.isin(unsupported)
    events['exploratory_review_candidate']=events.any_prediction_flip|events.any_no_ecg_after_ablation
    events=events[['event','record','label','original_mask','baseline_mean_score','baseline_pred_0p5',
        'baseline_FN','baseline_FP','any_prediction_flip','any_no_ecg_after_ablation','exploratory_review_candidate']]
    assert events.baseline_FN.sum()==15 and events.baseline_FP.sum()==44
    flag=events.exploratory_review_candidate
    report={
        'version':'0.1.0','source':'B2 frozen B1-full ensemble, development Validation only',
        'verification_status':'PASS','original_summary_sha256':digest(args.summary),
        'original_ablation_events_sha256':digest(args.events),
        'n_events':490,'n_scenarios':len(rows),'n_scorable':len(sc),
        'n_already_missing':int((rows.status==STATUS_MISSING).sum()),
        'n_unsupported_after_ablation':int((rows.status==STATUS_UNSUPPORTED).sum()),
        'baseline_threshold':0.5,'baseline_FN':15,'baseline_FP':44,
        'channel_detail':bychannel,
        'exploratory_review_rule':'any scorable channel removal flips ensemble prediction at 0.5 OR any available-channel removal leaves no fixed ECG',
        'review_candidates':int(flag.sum()),'review_fraction':float(flag.mean()),
        'review_candidate_actual_true':int((flag&events.label.eq(1)).sum()),
        'review_candidate_actual_false':int((flag&events.label.eq(0)).sum()),
        'any_flip_events':len(flipped),'no_ecg_unsupported_events':len(unsupported),
        'flag_intersection':len(flipped&unsupported),
        'baseline_FN_flagged':int((flag&events.baseline_FN).sum()),
        'baseline_FN_not_flagged':int((~flag&events.baseline_FN).sum()),
        'baseline_FP_flagged':int((flag&events.baseline_FP).sum()),
        'baseline_FP_not_flagged':int((~flag&events.baseline_FP).sum()),
        'baseline_correct_flagged':int((flag&~(events.baseline_FP|events.baseline_FN)).sum()),
        'warning':'Post-hoc same-validation diagnostic; not prospective review policy, not clinical sensitivity. Artificial ablation and threshold 0.5 are exploratory. Test not touched.'
    }
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    counts.to_csv(out/'B2_채널제거_채널별오분류변화_v0.1.0.csv',index=False,encoding='utf-8-sig')
    events.to_csv(out/'B2_검토후보_490건_추적_v0.1.0.csv',index=False,encoding='utf-8-sig')
    (out/'B2_채널제거_검증요약_v0.1.0.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('channel_detail','warning')},ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--summary',required=True)
    ap.add_argument('--events',required=True)
    ap.add_argument('--out',required=True)
    run(ap.parse_args())
