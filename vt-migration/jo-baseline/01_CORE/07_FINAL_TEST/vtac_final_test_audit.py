#!/usr/bin/env python3
"""Independent post-hoc audit of frozen VTaC official-Test output. Read-only inputs.
No Test inference, parameter search, checkpoint training or policy tuning here.
"""
from __future__ import annotations
import json, hashlib, csv, math
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

BASE=Path('/mnt/data')
DEST=BASE/'vtac_final_test_review_v1.0.0'
DEST.mkdir(exist_ok=True)
NAMES=['test_final_summary.json','test_final_manifest.json','test_predictions.csv',
       'test_policy_events.csv','test_ablation_events.csv','test_channel_sensitivity.csv',
       'test_exclusions.csv','test_reviewed_fn.csv','test_unreviewed_fn.csv']
S=json.loads((BASE/'test_final_summary.json').read_text(encoding='utf-8'))
M=json.loads((BASE/'test_final_manifest.json').read_text(encoding='utf-8'))
assert S['status']=='FROZEN_FINAL_OFFICIAL_TEST_EVALUATED_ONCE'
assert M['status']=='COMPLETED_SINGLE_FROZEN_TEST'
assert M['test_evaluated'] and M['test_rerun_for_model_tuning_allowed'] is False

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
hash_results={name:{'expected':v,'actual':sha(BASE/name),'match':v==sha(BASE/name)} for name,v in M['output_hashes'].items()}
assert len(hash_results)==8 and all(x['match'] for x in hash_results.values())
pd_read=lambda name,**kwargs:pd.read_csv(BASE/name,**kwargs)
preds=pd_read('test_predictions.csv',dtype={'event':str,'record':str,'mask':str})
pol=pd_read('test_policy_events.csv',dtype={'event':str,'record':str,'original_mask':str})
abl=pd_read('test_ablation_events.csv',dtype={'event':str,'record':str,'original_mask':str})
excl=pd_read('test_exclusions.csv',dtype={'event':str,'record':str})
reviewed=pd_read('test_reviewed_fn.csv',dtype={'event':str,'record':str,'original_mask':str})
unreviewed=pd_read('test_unreviewed_fn.csv',dtype={'event':str,'record':str,'original_mask':str})
channel=pd_read('test_channel_sensitivity.csv')
off=pd_read('vtac_events.csv',dtype={'event':str,'record':str})
valS=json.loads((BASE/'consistent_validation_summary.json').read_text(encoding='utf-8'))
valP=pd_read('consistent_validation_policy_events.csv',dtype={'event':str,'record':str})
assert len(preds)==len(pol)==476 and len(abl)==476*3 and len(excl)==6
assert preds.event.is_unique and pol.event.is_unique and excl.event.is_unique
assert set(preds.event)==set(pol.event)
assert not set(preds.event)&set(excl.event)
assert set(preds.event)|set(excl.event)==set(off.loc[off.split=='test','event'])
assert len(off.loc[off.split=='test'])==482
assert not set(off.loc[off.split=='test','record']) & set(off.loc[off.split!='test','record'])
assert len(off.loc[off.split=='test','record'].unique())==226
assert len(preds.record.unique())==224
assert not set(pol.event)&set(valP.event)
assert all((off.loc[off.split=='test'].set_index('event').loc[preds.event,'final_decision'].astype(int).to_numpy())==preds.label.to_numpy())
assert all((off.loc[off.split=='test'].set_index('event').loc[excl.event,'final_decision'].astype(int).to_numpy())==0)
assert len(abl.drop_duplicates(['event','drop_channel']))==len(abl)
assert set(abl.drop_channel)=={'II','V','PLETH'}
assert set(abl.event)==set(preds.event)
assert not pol[['event','record']].isna().any().any()

pr=preds.set_index('event')
po=pol.set_index('event')
assert (pr.loc[po.index,'label'].to_numpy()==po.label.to_numpy()).all()
assert (pr.loc[po.index,'record'].to_numpy()==po.record.to_numpy()).all()
assert (pr.loc[po.index,'mask'].to_numpy()==po.original_mask.to_numpy()).all()
assert np.max(np.abs(pr.loc[po.index,'score_mean'].to_numpy()-po.baseline_score.to_numpy()))<1e-9
assert (pr.loc[po.index,'pred_at_0_5'].to_numpy()==po.baseline_pred.to_numpy()).all()
assert (preds.pred_at_0_5.to_numpy()==(preds.score_mean.to_numpy()>=.5).astype(int)).all()
assert (po.baseline_fn.to_numpy()==((po.label==1)&(po.baseline_pred==0)).astype(int).to_numpy()).all()
assert (po.baseline_fp.to_numpy()==((po.label==0)&(po.baseline_pred==1)).astype(int).to_numpy()).all()
assert np.max(np.abs(po.margin.to_numpy()-np.abs(po.baseline_score.to_numpy()-.5)))<1e-9

# The policy must not have been reoptimized on Test.
frozen={'use_flip':False,'delta_threshold':.35,'margin_threshold':.12,
        'unsupported_is_review':True,'base_threshold':.5}
assert S['frozen_policy']==M['policy_unchanged']==frozen
assert sha(BASE/'vtac_events.csv')==M['official_events_sha256']
assert all(m['checkpoint_sha256']==M['checkpoint_sha256_by_seed'][str(m['seed'])] for m in S['checkpoint_references'])
assert all(m['scaler_sha256']==M['quality_scaler_sha256'] for m in S['checkpoint_references'])
assert M['checkpoint_sha256_by_seed']=={str(m['seed']):m['checkpoint_sha256'] for m in valS['checkpoints']}
assert M['quality_scaler_sha256']==valS['quality_scaler_sha256']
assert M['policy_config_sha256']==valS['policy_config_sha256']

# Recompute per-event perturbation summaries and classification flips.
feature=[]
for eid,g in abl.groupby('event'):
 row=po.loc[eid]
 assert len(g)==3 and (g['record']==row['record']).all() and (g.label==row.label).all()
 assert (g.original_mask==row.original_mask).all()
 assert np.max(np.abs(g.baseline_mean_score.to_numpy()-row.baseline_score))<1e-9
 scored=g[g.status=='scorable']
 if len(scored):
  assert np.max(np.abs((scored.baseline_mean_score-scored.ablated_mean_score).abs()-scored.abs_score_change))<1e-9
  flips=((scored.baseline_mean_score>=.5)!=(scored.ablated_mean_score>=.5)).astype(int)
  assert np.array_equal(flips.to_numpy(),scored.prediction_flip.to_numpy().astype(int))
  maxd=float(scored.abs_score_change.max())
 else:
  maxd=0.0
 unsupported=int((g.status=='unsupported_no_ecg_after_ablation').any())
 flip=int((scored.prediction_flip==1).any())
 assert abs(maxd-float(row.max_delta))<1e-9
 assert unsupported==int(row.unsupported)
 assert flip==int(row.any_flip)
 policy=(maxd>=.35) or (float(row.margin)<=.12) or bool(unsupported)
 assert int(policy)==int(row.review_candidate)
 feature.append({'event':eid,'record':row.record,'label':int(row.label),
                 'baseline_score':float(row.baseline_score),'baseline_fn':int(row.baseline_fn),
                 'review_candidate':int(row.review_candidate),'max_delta':maxd,
                 'margin':float(row.margin),'any_flip':flip,'unsupported':unsupported,
                 'trigger_delta':int(maxd>=.35),'trigger_margin':int(row.margin<=.12),
                 'trigger_unsupported':unsupported})
feat=pd.DataFrame(feature).sort_values('event')
assert set(reviewed.event)==set(po[(po.baseline_fn==1)&(po.review_candidate==1)].index)
assert set(unreviewed.event)==set(po[(po.baseline_fn==1)&(po.review_candidate==0)].index)
assert len(reviewed)==7 and len(unreviewed)==4
assert set(reviewed.event).isdisjoint(set(unreviewed.event))

TP=int(((preds.label==1)&(preds.pred_at_0_5==1)).sum())
TN=int(((preds.label==0)&(preds.pred_at_0_5==0)).sum())
FP=int(((preds.label==0)&(preds.pred_at_0_5==1)).sum())
FN=int(((preds.label==1)&(preds.pred_at_0_5==0)).sum())
model_metrics={'tp':TP,'tn':TN,'fp':FP,'fn':FN,'roc_auc':roc_auc_score(preds.label,preds.score_mean),
               'average_precision':average_precision_score(preds.label,preds.score_mean),
               'sensitivity':TP/(TP+FN),'specificity':TN/(TN+FP),
               'precision':TP/(TP+FP),'f1':2*TP/(2*TP+FP+FN)}
for k,v in model_metrics.items():
 assert abs(S['classification'][k]-v)<1e-12,(k,S['classification'][k],v)
review_flag=po.review_candidate.eq(1)
policy_metrics={
 'review_count':int(review_flag.sum()),
 'review_fraction':float(review_flag.mean()),
 'baseline_fn':FN,
 'fn_reviewed':int((review_flag & po.baseline_fn.eq(1)).sum()),
 'fn_unreviewed':int((~review_flag & po.baseline_fn.eq(1)).sum()),
 'fn_capture_fraction':float((review_flag & po.baseline_fn.eq(1)).sum()/FN),
 'fp_reviewed':int((review_flag & po.baseline_fp.eq(1)).sum()),
 'originally_correct_reviewed':int((review_flag & po.baseline_fn.eq(0)&po.baseline_fp.eq(0)).sum()),
 'nonreviewed_count':int((~review_flag).sum()),
 'review_TRUE':int(po.loc[review_flag,'label'].sum()),
 'review_FALSE':int((1-po.loc[review_flag,'label']).sum()),
}
for k,v in policy_metrics.items():
 assert abs(S['review_policy_metrics'][k]-v)<1e-12,(k,S['review_policy_metrics'][k],v)
assert policy_metrics['review_count']>0.4*len(po)
assert (excl.exclusion_reason=='no_usable_fixed_ecg_ii_or_v').all()
assert S['excluded_labels']=={'TRUE':0,'FALSE':6}
assert set(excl.status)=={'excluded'} and not excl['error'].notna().any()

ch_stats=[]
for ch,g in abl.groupby('drop_channel'):
 statuses=g.status.value_counts().to_dict()
 scored=g[g.status=='scorable']
 fp_prev=int(((scored.label==0)&(scored.baseline_mean_score>=.5)).sum())
 fp_aft=int(((scored.label==0)&(scored.ablated_mean_score>=.5)).sum())
 fn_prev=int(((scored.label==1)&(scored.baseline_mean_score<.5)).sum())
 fn_aft=int(((scored.label==1)&(scored.ablated_mean_score<.5)).sum())
 vals={'channel':ch,'total_events':len(g),'scorable':len(scored),
       'already_missing':int(statuses.get('already_missing',0)),
       'unsupported':int(statuses.get('unsupported_no_ecg_after_ablation',0)),
       'mean_abs_score_change':float(scored.abs_score_change.mean()),
       'prediction_flip':int(scored.prediction_flip.sum()),
       'baseline_fn_on_matched':fn_prev,'ablated_fn_on_matched':fn_aft,
       'baseline_fp_on_matched':fp_prev,'ablated_fp_on_matched':fp_aft}
 compare=channel[channel.channel==ch].iloc[0]
 for k,v in vals.items():
  if k=='channel':continue
  assert abs(float(compare[k])-v)<1e-9,(ch,k,compare[k],v)
 ch_stats.append(vals)
for z in S['channel_ablation']:
 assert any(all((abs(v[k]-z[k])<1e-9) if isinstance(v[k],float) else (v[k]==z[k]) for k in v if k!='channel') for v in ch_stats if v['channel']==z['channel'])

# Summarize the test artifacts: no clinical decisions were made.
per_mask=[]
for mask,g in po.groupby('original_mask'):
 per_mask.append({'mask_II_V_PLETH':mask,'n':len(g),'true_VT':int(g.label.sum()),
                  'false_VT':int((g.label==0).sum()),
                  'TP':int(((g.label==1)&(g.baseline_pred==1)).sum()),
                  'FN':int(((g.label==1)&(g.baseline_pred==0)).sum()),
                  'FP':int(((g.label==0)&(g.baseline_pred==1)).sum()),
                  'TN':int(((g.label==0)&(g.baseline_pred==0)).sum()),
                  'flagged':int(g.review_candidate.sum())})
mask_df=pd.DataFrame(per_mask).sort_values('mask_II_V_PLETH')
mask_df.to_csv(DEST/'Test_입력채널가용성별_성능_v1.0.0.csv',index=False,encoding='utf-8-sig')
reason=feat.groupby(['trigger_delta','trigger_margin','trigger_unsupported'],dropna=False).agg(
 n=('event','size'),review_count=('review_candidate','sum'),
 fn=('baseline_fn','sum'),fn_reviewed=('baseline_fn',lambda x:0)).reset_index()
reason['fn_reviewed']=[int(((feat.trigger_delta==r.trigger_delta)&(feat.trigger_margin==r.trigger_margin)&(feat.trigger_unsupported==r.trigger_unsupported)&feat.baseline_fn.eq(1)&feat.review_candidate.eq(1)).sum()) for _,r in reason.iterrows()]
reason.to_csv(DEST/'Test_검토사유_중복조합별집계_v1.0.0.csv',index=False,encoding='utf-8-sig')
fntr=feat[feat.baseline_fn==1].copy()
fntr['review_status']=fntr.review_candidate.map({1:'additional_review',0:'no_additional_review'})
fntr.to_csv(DEST/'Test_FN11건_추적표_v1.0.0.csv',index=False,encoding='utf-8-sig')

# Comparison is descriptive only: validation was consulted during development.
VC=valS['validation_metrics_development_only']['baseline_classification']
VP=valS['validation_metrics_development_only']['policy']
comparison=[
 {'metric':'official_total','Validation_development':495,'Test_heldout':482},
 {'metric':'eligible','Validation_development':490,'Test_heldout':476},
 {'metric':'excluded','Validation_development':5,'Test_heldout':6},
 {'metric':'ROC_AUC','Validation_development':VC['roc_auc'],'Test_heldout':S['classification']['roc_auc']},
 {'metric':'average_precision','Validation_development':VC['average_precision'],'Test_heldout':S['classification']['average_precision']},
 {'metric':'sensitivity','Validation_development':VC['sensitivity'],'Test_heldout':S['classification']['sensitivity']},
 {'metric':'specificity','Validation_development':VC['specificity'],'Test_heldout':S['classification']['specificity']},
 {'metric':'TP','Validation_development':VC['tp'],'Test_heldout':TP},
 {'metric':'FN','Validation_development':VC['fn'],'Test_heldout':FN},
 {'metric':'FP','Validation_development':VC['fp'],'Test_heldout':FP},
 {'metric':'TN','Validation_development':VC['tn'],'Test_heldout':TN},
 {'metric':'review_count','Validation_development':VP['review_count'],'Test_heldout':policy_metrics['review_count']},
 {'metric':'review_fraction','Validation_development':VP['review_fraction'],'Test_heldout':policy_metrics['review_fraction']},
 {'metric':'FN_reviewed','Validation_development':VP['fn_reviewed'],'Test_heldout':policy_metrics['fn_reviewed']},
 {'metric':'FN_unreviewed','Validation_development':VP['fn_unreviewed'],'Test_heldout':policy_metrics['fn_unreviewed']},
 {'metric':'FN_capture_fraction','Validation_development':VP['fn_capture_fraction'],'Test_heldout':policy_metrics['fn_capture_fraction']},
]
comp=pd.DataFrame(comparison)
comp.to_csv(DEST/'Validation_vs_Test_동일모델_정책비교_v1.0.0.csv',index=False,encoding='utf-8-sig')

# 95% Wilson intervals for orientation only, treating event observations as binomial.
# Correlated events per ICU record violate independence, so do not claim exact inferential validity.
from statsmodels.stats.proportion import proportion_confint
uncertainty=[]
for name,k,n in [('coverage',476,482),('sensitivity',TP,TP+FN),('specificity',TN,TN+FP),
                 ('precision',TP,TP+FP),('review_fraction',209,476),('fn_review_capture',7,11)]:
 low,high=proportion_confint(k,n,method='wilson')
 uncertainty.append({'metric':name,'numerator':k,'denominator':n,'rate':k/n,
                     'wilson_low_descriptive':low,'wilson_high_descriptive':high})
pd.DataFrame(uncertainty).to_csv(DEST/'Test_비율추정_참고구간_v1.0.0.csv',index=False,encoding='utf-8-sig')

results={
 'audit_status':'PASS',
 'note':'Post-hoc read-only independent CSV and hash validation; not a second model inference',
 'source_test_run_status':S['status'],
 'source_manifest_status':M['status'],
 'test_read_or_reexecuted_by_this_audit':False,
 'model_or_policy_recalibrated':False,
 'checkpoints_contents_independently_available':False,
 'checkpoint_hashes_identical_to_prior_validation_run':True,
 'output_hashes_8_of_8_verified':len(hash_results),
 'source_outputs':hash_results,
 'official_482_matched':True,
 'eligible_n':len(preds),'excluded_n':len(excl),'preprocess_errors':S['errors'],
 'official_test_label_positive':int((off[(off.split=='test')].final_decision).sum()),
 'eligible_positive':int(preds.label.sum()),
 'eligible_record_count':int(preds.record.nunique()),
 'total_official_test_records':int(off[off.split=='test'].record.nunique()),
 'record_overlap_train_val':0,
 'metrics':model_metrics,
 'policy_metrics':policy_metrics,
 'mask_summary':per_mask,
 'policy_trigger_counts':{
   'max_delta_ge_0.35':int(feat.trigger_delta.sum()),
   'margin_le_0.12':int(feat.trigger_margin.sum()),
   'unsupported_channel_removal':int(feat.trigger_unsupported.sum()),
   'any_flip_diagnostic_only':int(feat.any_flip.sum()),
   'any_flip_no_review':int(((feat.any_flip==1)&(feat.review_candidate==0)).sum()),
 },
 'channel_ablation':ch_stats,
 'reviewed_FN_events':sorted(reviewed.event.tolist()),
 'unreviewed_FN_events':sorted(unreviewed.event.tolist()),
 'calibration_review_budget_fraction':.40,
 'test_review_fraction_over_budget':float(policy_metrics['review_fraction']-.4),
 'excluded_labels':S['excluded_labels'],
 'audit_limitations':[
  'The source final evaluation was completed on the PC; raw pretrained weight files and Test waveform NPZ are not re-inferred here.',
  'The source manifest hashes match uploaded outputs, and stored checkpoint hashes match prior frozen records; this is not an independent bitwise measurement of original PC checkpoints.',
  'Selection / evaluation and report are observational, not clinical alarm triage or alarm silencing.',
  'The 40% review share was a calibration-period budget and is exceeded on held-out Test.',
  'No threshold selection, re-training or re-evaluation on held-out Test occurred.'
 ]
}
(DEST/'Test_결과검증_독립요약_v1.0.0.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')

# Make publication-ready figures from the final frozen outputs, without optimizing any parameters.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_candidates=['NanumSquare','Noto Sans CJK KR','UnDotum']
fonts={f.name for f in font_manager.fontManager.ttflist}
for f in font_candidates:
 if f in fonts:
  plt.rcParams['font.family']=f;break
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(6.5,5.0))
cm=np.array([[TN,FP],[FN,TP]])
img=ax.imshow(cm,cmap='Blues')
for i in range(2):
 for j in range(2):
  v=int(cm[i,j]); ax.text(j,i,f'{v}',ha='center',va='center',fontsize=22,fontweight='bold',color='white' if v>150 else '#1b2734')
ax.set_xticks([0,1],['비VT 예측','VT 예측']);ax.set_yticks([0,1],['실제 비VT','실제 VT'])
ax.set_title('최종 Test 476건: B1-full 혼동행렬',pad=18,fontsize=14)
ax.set_xlabel('모델 예측');ax.set_ylabel('실제 라벨')
fig.tight_layout();fig.savefig(DEST/'Test_혼동행렬_v1.0.0.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.6,4.2))
xs=['전체 Test VT 미탐지','검토 대상으로 표시','미검토 상태']
vals=[11,7,4]
ax.bar(xs,vals,color=['#7c91a9','#4d93c6','#d78c62'])
for i,v in enumerate(vals):ax.text(i,v+.25,str(v)+'건',ha='center',va='bottom',fontsize=12)
ax.set_ylim(0,13);ax.set_ylabel('실제 VT 오분류 건수');ax.set_title('B2 보류 정책: 미탐지 VT 11건의 분류',fontsize=14,pad=16)
ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(DEST/'Test_FN_검토후보_분해_v1.0.0.png',dpi=180);plt.close(fig)

print(json.dumps({'status':results['audit_status'],'output_hashes':len(hash_results),'output_dir':str(DEST),
 'metrics':{k:round(float(v),6) for k,v in model_metrics.items()},'policy':policy_metrics,
 'policy_triggers':results['policy_trigger_counts'],'record_overlap':0},ensure_ascii=False,indent=2))
