#!/usr/bin/env python3
"""VTaC 1.1 final single Test release: frozen B1-full 3 seeds + B2 extra-review policy.

User approved freeze 2026-11-22. This tool has TWO explicit steps:
  prepare: verify approved freeze hashes & 2-line Test preprocessing release, no Test waveform access.
  evaluate: audit COMPLETED separately processed 482-event Test cohort, evaluate once, preserve exclusions.
No fitting, checkpoint selection or policy optimization. Outputs are research only; never silence alarms.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from datetime import datetime,timezone
from pathlib import Path
import sys

VERSION='1.0.0'
EXPECTED = {
 'preprocess':'6b54213cff184eb858dfc8c05c33a5e3be60757abf72a33fbbf2f55463bc8854',
 'release':'7e956210cf31bea9b0d9abefbf6ad5352c65f97e21648e56740e80a94bc091d9',
 'patch':'4b36f8cf7cb068640b2e0616b897d2be456a0d026c39edd45ce8e5d123b1c7ec',
 'b0':'087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc',
 'b1':'8ea5a0ee5b3b451459ee3aefbff06338a353d13249b8d8a116f4c8a84b03bce4',
 'b2':'8174b2d6975fa5f75f45a15d6c9162776845d496b6ddba72f65c47205d25aab8',
 'policy':'f13201b2a8bac16e049a8ec6fc0f242ebe1d5aaca7ad780c7b1bdddcf5509de8',
 'consistent':'feefd04c36673777dd5fb4b8c68a0c7caa5e40e4716fa6f1e7cd13657cddc98a',
 'official':'164e9ad007bad897efe1e69a934941285d198da4e7c7d7b0ae7254ba61a65e7f',
 'policy_config':'fab18775f67e8d07fd7c633a60932a63d923aeedceafb16ddc6631ab6f536ca6',
 'split':'4062253cb0d7bbe77996c24020e0ec9fd274b97fb1461f5c77022097515df511',
 'calibration_summary':'1a1b74a70a167d452dba17ed724aeccc019befb47f869456dc40a53e5decc403',
 'scaler':'a28801642ee30e985d4701ece5ab563e2df2553f66d891d6082fc3e942c4cc46',
 'freeze_manifest':'38745cf3b2e85ce2c6b6393363f09c92499e8803d80ad6c28ab17e1dfdef9326',
}
SEEDS=[42,52,62]
CHECKPOINTS={42:'3b71e42747d834989e8141d17b05a01e8f738702658156c9588a9c9958bec10c',
52:'6eab1649467ff358b089a719f4c02813750a3e2c1e14cb495db15a5a2dc80236',
62:'8815d21cb31ee13ba6e87d8daf3966188943290ae3c560156d8b7f3d9a9eb744'}
POLICY={'use_flip':False,'delta_threshold':0.35,'margin_threshold':0.12,'unsupported_is_review':True,'base_threshold':0.5}
RELEASE_NAME='vtac_preprocess_v1.0.2_TEST_RELEASE.py'
SOURCE_GUARD='if args.split not in ("train", "val"):'
TARGET_GUARD='if args.split not in ("test",):'
SOURCE_ARG='p.add_argument("--split", choices=["train", "val"], default="train", help="test split deliberately unavailable")'
TARGET_ARG='p.add_argument("--split", choices=["test"], default="test", help="test-only controlled release; run only after signed freeze")'

def sha(path:Path)->str:
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def ensure(condition:bool,msg:str)->None:
 if not condition:raise ValueError(msg)

def check(path:Path,value:str,name:str):
 ensure(Path(path).is_file(),f'Missing {name}: {path}')
 observed=sha(path)
 ensure(observed==value,f'{name} SHA mismatch: expected {value}, observed {observed}')
 return observed

def load_json(path:Path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path:Path,obj):
 path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def rows_from(path:Path):
 with Path(path).open('r',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def save_csv(path:Path,rows:list[dict],columns:list[str]):
 with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=columns,extrasaction='raise');w.writeheader();w.writerows(rows)

def module(path:Path,name:str):
 spec=importlib.util.spec_from_file_location(name,str(path))
 ensure(spec is not None and spec.loader is not None,f'Unable to import {path}')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def two_line_release(original:bytes)->bytes:
 text=original.decode('utf-8')
 for t in (SOURCE_GUARD,SOURCE_ARG):ensure(text.count(t)==1,f'Original split anchor not unique: {t}')
 modified=text.replace(SOURCE_GUARD,TARGET_GUARD).replace(SOURCE_ARG,TARGET_ARG)
 a=text.splitlines();b=modified.splitlines()
 ensure(len(a)==len(b) and sum(v!=w for v,w in zip(a,b))==2,'Not exactly 2 split-related lines changed')
 return modified.encode('utf-8')

def ensure_freeze(freeze_manifest:Path,freeze_summary:Path):
 check(freeze_manifest,EXPECTED['freeze_manifest'],'frozen candidate manifest')
 f=load_json(freeze_manifest);s=load_json(freeze_summary)
 ensure(s.get('freeze_candidate_manifest_sha256')==sha(freeze_manifest),'Freeze summary SHA discrepancy')
 ensure(s.get('status')=='READY_FOR_HUMAN_FREEZE_APPROVAL_NOT_AUTHORIZED_FOR_TEST','Unexpected freeze preflight status')
 ensure(s.get('checked_source_file_count')==21 and s.get('checked_checkpoint_count')==3 and s.get('test_used') is False,
        'Freeze preflight counts / Test usage invalid')
 ensure(f.get('status')=='READY_FOR_HUMAN_FREEZE_APPROVAL_NOT_AUTHORIZED_FOR_TEST' and f.get('test_read_or_executed') is False,
        'Freeze source test state unexpected')
 ensure(f.get('planned_test_official_events')==482 and f.get('policy')==POLICY,'Freeze Test count/policy mismatch')
 for m in f['locked_models']:
  ensure(CHECKPOINTS[m['seed']]==m['sha256'],'Checkpoint freeze manifest does not match')
 ensure(f['source_preprocess_sha256']==EXPECTED['preprocess'] and
        f['proposed_release_sha256']==EXPECTED['release'] and
        f['release_patch_sha256']==EXPECTED['patch'], 'Test release source/patch SHA mismatch')
 return f

def prepare(args):
 for attr in ('original_preprocess','patch','freeze_manifest','freeze_summary','official_events'):
  ensure(getattr(args,attr).is_file(),f'Missing input: {attr}')
 ensure_freeze(args.freeze_manifest,args.freeze_summary)
 check(args.original_preprocess,EXPECTED['preprocess'],'original preprocess')
 check(args.patch,EXPECTED['patch'],'approved 2-line patch')
 check(args.official_events,EXPECTED['official'],'official events CSV')
 code=two_line_release(args.original_preprocess.read_bytes())
 ensure(hashlib.sha256(code).hexdigest()==EXPECTED['release'],'Frozen Test release target SHA differs')
 # The source/patch equivalence is checked by the pinned hashes and exactly-two-line diff.
 # Do not inspect any Test waveform or Test label distribution in this phase.
 out=args.out.resolve();ensure(not out.exists(),f'Prepared release folder exists: {out}')
 ensure(not (out==args.original_preprocess.parent),'Refuse output equal to original source directory')
 out.mkdir(parents=True,exist_ok=False)
 released=out/RELEASE_NAME;released.write_bytes(code)
 lock={'schema_version':VERSION,'status':'USER_APPROVED_FROZEN_FOR_ONE_FINAL_TEST','approval':{
       'authorized_by':'project_user_in_chat','date':'2026-11-22','scope':'B1-full and B2 policy, final official Test single evaluation',
       'team_or_institutional_approval_not_claimed':True},
       'source_preprocess_sha256':EXPECTED['preprocess'],'patch_sha256':EXPECTED['patch'],
       'released_preprocess_sha256':sha(released),'freeze_candidate_manifest_sha256':sha(args.freeze_manifest),
       'freeze_preflight_summary_sha256':sha(args.freeze_summary),'official_events_sha256':sha(args.official_events),
       'calibration_reference':{'seeds':SEEDS,'checkpoints':CHECKPOINTS,'policy':POLICY,'scaler_sha256':EXPECTED['scaler']},
       'planned_test_events':482,'test_waveform_accessed_during_prepare':False,
       'note':'User approval records research experiment authorization, not any clinical deployment authorization.'}
 write_json(out/'test_release_lock.json',lock)
 print('[TEST PREPARE] APPROVED FREEZE RECORD WRITTEN; NO TEST WAVES OPENED',out,flush=True)
 return lock

def per_channel_summary(ablation_rows):
 out=[]
 for ch in ('II','V','PLETH'):
  selected=[r for r in ablation_rows if r['drop_channel']==ch]
  good=[r for r in selected if r['status']=='scorable']
  before=Counter();after=Counter();deltas=[];flips=0
  for r in good:
   y=int(r['label']);b=float(r['baseline_mean_score']);s=float(r['ablated_mean_score']);d=abs(b-s)
   assert math.isfinite(d)
   before['fn']+=int(y==1 and b<.5);after['fn']+=int(y==1 and s<.5)
   before['fp']+=int(y==0 and b>=.5);after['fp']+=int(y==0 and s>=.5)
   deltas.append(d);flips+=int((b>=.5)!=(s>=.5))
  out.append({'channel':ch,'total_events':len(selected),'scorable':len(good),
              'already_missing':sum(r['status']=='already_missing' for r in selected),
              'unsupported':sum(r['status']=='unsupported_no_ecg_after_ablation' for r in selected),
              'mean_abs_score_change':sum(deltas)/len(deltas) if deltas else None,
              'prediction_flip':flips,'baseline_fn_on_matched':before['fn'],'ablated_fn_on_matched':after['fn'],
              'baseline_fp_on_matched':before['fp'],'ablated_fp_on_matched':after['fp']})
 return out

def check_official_splits(official:dict[str,dict]):
 sets={k:{r['record'] for r in official.values() if r['split']==k} for k in ('train','val','test')}
 counts=Counter(r['split'] for r in official.values())
 ensure(counts=={'train':4060,'val':495,'test':482},f'Official unexpected split counts: {counts}')
 ensure(not (sets['test'] & (sets['train'] | sets['val'])),'Test record overlaps Train/Validation!')
 ensure(not (sets['train'] & sets['val']),'Train record overlaps Validation!')
 return {name:len(records) for name,records in sets.items()}

def evaluate(args):
 import numpy as np
 import torch
 # Hash and authorization checks must run BEFORE any Test NPZ is opened.
 lockpath=args.release_dir/'test_release_lock.json'
 ensure(lockpath.is_file(),'Frozen release lock missing. Run prepare first.')
 lock=load_json(lockpath)
 ensure(lock.get('status')=='USER_APPROVED_FROZEN_FOR_ONE_FINAL_TEST' and lock['approval']['authorized_by']=='project_user_in_chat',
        'Test freeze not approved')
 ensure(lock['planned_test_events']==482 and lock['calibration_reference']['policy']==POLICY,'Release lock frozen policy changed')
 check(args.release_dir/RELEASE_NAME,EXPECTED['release'],'Test-only preprocess release')
 ensure(lock['released_preprocess_sha256']==EXPECTED['release'],'Locked release hash changed')
 for k in ('b0','b1','b2','policy','consistent'):
  check(getattr(args,k+'_script'),EXPECTED[k],k+' script')
 check(args.official_events,EXPECTED['official'],'official events')
 ensure(lock['official_events_sha256']==sha(args.official_events),'Release official provenance changed')
 ensure(args.test_run.resolve()!=args.train_run.resolve() and args.test_run.resolve()!=args.val_run.resolve(),
        'Test folder collides with Train/Validation folder')
 ensure(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
 out=args.out.expanduser().resolve();ensure(not out.exists(),f'Test evaluation output exists: {out}')
 b0=module(args.b0_script,'vtac_b0_final_test')
 b1=module(args.b1_script,'vtac_b1_final_test')
 b2=module(args.b2_script,'vtac_b2_final_test')
 pm=module(args.policy_script,'vtac_policy_final_test')
 consistent=module(args.consistent_script,'vtac_consistent_final_test')
 official=b0.official_index(args.official_events)
 records_per_split=check_official_splits(official)
 # Full Train/Val NPZ audit and frozen calibration provenance (source code/metadata only).
 pdoc,split,seeds,scaler=consistent.inspect_calibration(args.calibration_run,args.official_events,
                             args.b0_script,args.b1_script,args.b2_script,pm)
 ensure(seeds==SEEDS and pdoc['chosen_policy']==POLICY,'Policy or model seed mismatch')
 ensure(sha(args.calibration_run/'policy_config.json')==EXPECTED['policy_config'] and
        sha(args.calibration_run/'split_manifest.json')==EXPECTED['split'] and
        sha(args.calibration_run/'calibration_summary.json')==EXPECTED['calibration_summary'] and
        sha(args.calibration_run/'quality_scaler.json')==EXPECTED['scaler'],'Frozen policy/provenance/scaler hash changed')
 audit,issues,train,val=b0.audit_both(args.train_run,args.val_run,args.official_events)
 ensure(not issues,f'Train/Validation NPZ audit failure: {issues[:2]} total={len(issues)}')
 ensure(len(train)==4006 and len(val)==490,'Train/Val cohort changed')
 consistent.validate_split(train,val,args.calibration_run/'train_group_split.csv',split)
 checkpoints=consistent.verify_checkpoint_metadata(args.calibration_run,pdoc['provenance']['models'],SEEDS,
                                                     EXPECTED['scaler'],b1,torch.device(args.device))
 for rec in checkpoints:ensure(rec['checkpoint_sha256']==CHECKPOINTS[rec['seed']],'Checkpoint approved SHA mismatch')
 # Test manifest check precedes any Test analysis. Exact source and counts are mandatory.
 ensure((args.test_run/'run_manifest.json').is_file() and (args.test_run/'summary.json').is_file(),
        'Missing Test preprocess manifest/summary')
 tmanifest=load_json(args.test_run/'run_manifest.json')
 ensure(tmanifest.get('script_sha256')==EXPECTED['release'],'Test preprocessing was NOT from frozen two-line release')
 ensure(tmanifest.get('events_csv_sha256')==EXPECTED['official'],'Test preprocessing used different event labels')
 ensure(tmanifest.get('input_event_count')==482,'Test preprocessing not complete (must 482)')
 test_stats,test_issues,test=b0.audit_run(args.test_run,'test',official)
 ensure(not test_issues,f'Test audit errors: {test_issues[:4]} total={len(test_issues)}')
 summary=load_json(args.test_run/'summary.json')
 n_test=int(summary.get('events_requested',-1));n_ok=int(summary.get('events_ok',-1));n_exc=int(summary.get('events_excluded',-1));n_err=int(summary.get('events_failed',-1))
 ensure(n_test==482 and n_ok+n_exc+n_err==482 and n_err==0 and n_ok==len(test),
        f'Test cohort invalid: {n_test=} {n_ok=} {n_exc=} {n_err=}')
 ensure(n_ok>0,'No eligible Test events')
 ensure({r['record'] for r in test}.isdisjoint({r['record'] for r in train+val}),'Eligible Test record leak')
 quality_test,quality_audit=b1.quality_audit(args.test_run,test,'test')
 ensure(quality_audit['metric_rows']==482*3 and quality_audit['eligible_events']==n_ok,'Test quality coverage mismatch')
 quality_test=b1.add_scaled(quality_test,scaler,'full')
 # This is the SINGLE frozen Test score pass; no threshold tuning and no training.
 ablation=pm.infer_calibration(b1,b2,quality_test,SEEDS,args.calibration_run,torch.device(args.device),args.batch_size)
 events=pm.flatten_ablation(ablation,n_ok)
 ensure(len(events)==n_ok and {r['event'] for r in events}=={r['event'] for r in test},'Test flattened event mismatch')
 label=np.asarray([int(r['label']) for r in events],dtype=int)
 scores=np.asarray([float(r['baseline_score']) for r in events],dtype=float)
 met=b0.metrics(label,scores)
 policy=pm.policy_metrics(events,POLICY)
 ensure(met['fn']==policy['baseline_fn'] and met['fp']==policy['baseline_fp'],'Confusion matrix and policy mismatch')
 scored=[{**r,'review_candidate':int(pm.flagged(r,POLICY)),
          'action':'additional_manual_review_candidate' if pm.flagged(r,POLICY) else 'no_additional_review_flag'} for r in events]
 misses=[r for r in scored if int(r['baseline_fn'])==1]
 missed_reviewed=[r for r in misses if r['review_candidate']==1]
 missed_unreviewed=[r for r in misses if r['review_candidate']==0]
 ensure(len(missed_reviewed)==policy['fn_reviewed'] and len(missed_unreviewed)==policy['fn_unreviewed'],
        'Missing VT capture totals disagree')
 excluded=[r for r in rows_from(args.test_run/'preprocess_event_summary.csv') if r['status']=='excluded']
 ensure(len(excluded)==n_exc,'Test excluded audit count mismatch')
 excl_counts=Counter(r['final_decision'].upper() for r in excluded)
 ensure(set(excl_counts)<= {'TRUE','FALSE'},'Bad exclusion labels')
 channel=per_channel_summary(ablation)
 # Create output ONLY after all audits and model/policy invariants pass.
 out.mkdir(parents=True,exist_ok=False)
 ab_fields=['event','record','label','drop_channel','status','baseline_mean_score','ablated_mean_score',
            'abs_score_change','prediction_flip','original_mask']
 save_csv(out/'test_ablation_events.csv',ablation,ab_fields)
 cols=list(scored[0]);save_csv(out/'test_policy_events.csv',scored,cols)
 save_csv(out/'test_reviewed_fn.csv',missed_reviewed,cols)
 save_csv(out/'test_unreviewed_fn.csv',missed_unreviewed,cols)
 save_csv(out/'test_exclusions.csv',excluded,list(excluded[0]) if excluded else list(rows_from(args.test_run/'preprocess_event_summary.csv')[0]))
 save_csv(out/'test_channel_sensitivity.csv',channel,list(channel[0]))
 baseline=[{'event':r['event'],'record':r['record'],'label':r['label'],
           'score_mean':r['baseline_score'],'pred_at_0_5':r['baseline_pred'],
           'mask':r['original_mask']} for r in events]
 save_csv(out/'test_predictions.csv',baseline,list(baseline[0]))
 report={'status':'FROZEN_FINAL_OFFICIAL_TEST_EVALUATED_ONCE','created_utc':datetime.now(timezone.utc).isoformat(),
         'official_total_test':482,'eligible':n_ok,'excluded':n_exc,'errors':n_err,'coverage':n_ok/482,
         'excluded_labels':{'TRUE':excl_counts.get('TRUE',0),'FALSE':excl_counts.get('FALSE',0)},
         'test_record_count':records_per_split['test'],'preprocess_audit':test_stats,
         'quality_audit':quality_audit,'classification':met,'review_policy_metrics':policy,
         'channel_ablation':channel,'frozen_policy':POLICY,'checkpoint_references':checkpoints,
         'source':{'freeze_lock_sha256':sha(lockpath),'test_preprocess_release_sha256':EXPECTED['release'],
                   'test_preprocess_manifest_sha256':sha(args.test_run/'run_manifest.json'),
                   'test_preprocess_event_summary_sha256':sha(args.test_run/'preprocess_event_summary.csv'),
                   'official_events_sha256':EXPECTED['official'],'scaler_sha256':EXPECTED['scaler'],
                   'policy_config_sha256':EXPECTED['policy_config'],'split_manifest_sha256':EXPECTED['split']},
         'caveats':['Development decisions previously informed by Validation; this is the first official held-out Test run.',
                    'Weighted-BCE sigmoid scores are not calibrated clinical probabilities.',
                    'Zero-mask ablation is artificial, not actual sensor malfunction.',
                    'No flag does NOT authorize silencing VT alarms; no clinical safety or deployment claim.',
                    'Excluded events remain outside eligible-only classification metrics; report coverage.']}
 write_json(out/'test_final_summary.json',report)
 manifest={'status':'COMPLETED_SINGLE_FROZEN_TEST','evaluator_sha256':sha(Path(__file__).resolve()),
           'test_preprocess_release_sha256':EXPECTED['release'],
           'input_test_manifest_sha256':sha(args.test_run/'run_manifest.json'),
           'official_events_sha256':EXPECTED['official'],
           'freeze_release_lock_sha256':sha(lockpath),
           'checkpoint_sha256_by_seed':{str(s):CHECKPOINTS[s] for s in SEEDS},
           'quality_scaler_sha256':EXPECTED['scaler'], 'policy_config_sha256':EXPECTED['policy_config'],
           'policy_unchanged':POLICY,
           'output_hashes':{x.name:sha(x) for x in out.iterdir() if x.is_file()},
           'test_evaluated':True,'test_rerun_for_model_tuning_allowed':False}
 write_json(out/'test_final_manifest.json',manifest)
 print('[OFFICIAL FINAL TEST] COMPLETED; do not change model or policy',out,flush=True)
 print('[RESULT] Eligible',n_ok,'Excluded',n_exc,'FN',met['fn'],'FP',met['fp'],
       'Review',policy['review_count'],'FN reviewed',policy['fn_reviewed'],'FN unreviewed',policy['fn_unreviewed'],flush=True)
 return report

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 prep=sub.add_parser('prepare',help='Approve exact 2-line release and create frozen package; no Test waveform read')
 for key in ['original_preprocess','patch','freeze_manifest','freeze_summary','official_events','out']:
  prep.add_argument('--'+key.replace('_','-'),type=Path,required=True)
 test=sub.add_parser('evaluate',help='Audit frozen Test preprocess output and run single fixed classification+review pass')
 for key in ['release_dir','test_run','train_run','val_run','calibration_run','official_events',
             'b0_script','b1_script','b2_script','policy_script','consistent_script','out']:
  test.add_argument('--'+key.replace('_','-'),type=Path,required=True)
 test.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 test.add_argument('--batch-size',type=int,default=32)
 args=p.parse_args(argv)
 if args.command=='evaluate' and args.batch_size<1:p.error('Batch size must be >=1')
 try:return prepare(args) if args.command=='prepare' else evaluate(args)
 except (OSError,ValueError,KeyError,TypeError,RuntimeError,AssertionError,ImportError,IndexError,FileExistsError) as e:
  print('[FROZEN TEST ERROR]',type(e).__name__,str(e),file=sys.stderr)
  raise SystemExit(2)

if __name__=='__main__':main()
