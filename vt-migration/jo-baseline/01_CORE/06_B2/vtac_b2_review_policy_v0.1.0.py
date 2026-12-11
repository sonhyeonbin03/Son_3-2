#!/usr/bin/env python3
"""VTaC B2 review/abstain research policy, Train-calibrated & Validation-applied.

This software NEVER silences clinical alarms or asserts an auto-release decision.
calibrate: groupwise Train FIT/CHECKPOINT/POLICY-CAL split, 3 newly trained B1-full
          reference models, frozen channel ablation on POLICY-CAL only, grid search
          within a budget fixed in this implementation before this calibration run; no Validation predictions used.
evaluate: apply SAVED fixed policy to existing Validation B2 results (not tune).
No Test file is read. Pre-existing full B1 checkpoints were Validation-selected:
Validation is still development-only, NOT an independent unbiased final estimate.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,random,sys,uuid
from collections import Counter, defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

VERSION='0.1.0'
CHANNELS=('II','V','PLETH')
EXPECTED_B0='087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc'
EXPECTED_B1='8ea5a0ee5b3b451459ee3aefbff06338a353d13249b8d8a116f4c8a84b03bce4'
EXPECTED_B2='8174b2d6975fa5f75f45a15d6c9162776845d496b6ddba72f65c47205d25aab8'
STATUSES={'scorable','already_missing','unsupported_no_ecg_after_ablation'}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()

def loadmodule(path,name,expected):
 path=Path(path)
 if sha(path)!=expected:raise ValueError(f'Code hash mismatch {path.name} expected={expected} actual={sha(path)}')
 spec=importlib.util.spec_from_file_location(name,str(path));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 return mod

def read_csv(path):
 with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows,cols):
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)

def write_json(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def group_split(rows,seed=2026):
 """Disjoint record groups, target 65% fit, 15% checkpoint, 20% policy-cal.

    Select among deterministic random group splits based on size and label balance.
    No hyperparameter uses the Validation outcomes.
 """
 if not rows:raise ValueError('No events')
 ids=[r['event'] for r in rows]
 if len(set(ids))!=len(ids):raise ValueError('Duplicate event')
 byrecord=defaultdict(list)
 for row in rows:byrecord[row['record']].append(row)
 groups=sorted(byrecord)
 if len(groups)<30:raise ValueError('Too few independent record groups')
 N=len(rows);total_true=sum(int(r['label']) for r in rows);prev=total_true/N
 target={'fit':.65,'checkpoint':.15,'calibration':.20}
 best=None
 for trial in range(64):
  rng=random.Random(seed+trial)
  shuffled=groups.copy();rng.shuffle(shuffled)
  assignments={};counts=Counter()
  for record in shuffled:
   size=len(byrecord[record]);remaining={p:target[p]*N-counts[p] for p in target}
   # largest current remaining deficit, counts events not records
   role=max(target,key=lambda p:(remaining[p],p))
   assignments[record]=role;counts[role]+=size
  stats={}
  feasible=True
  for p in target:
   subset=[r for r in rows if assignments[r['record']]==p]
   n=len(subset);k=sum(int(r['label']) for r in subset)
   stats[p]={'n':n,'true':k,'false':n-k,'prevalence':k/n if n else None,'records':len({r['record'] for r in subset})}
   if n<30 or k<10 or n-k<10:feasible=False
  if not feasible:continue
  objective=sum(abs(stats[p]['n']/N-target[p]) for p in target)+sum(abs(stats[p]['prevalence']-prev) for p in target)*2
  if best is None or objective<best[0]:best=(objective,assignments,stats,trial)
 if best is None:raise ValueError('Unable to form balanced, disjoint Train partitions')
 _,assignments,stats,trial=best
 out={p:[r for r in rows if assignments[r['record']]==p] for p in target}
 if sum(map(len,out.values()))!=len(rows):raise AssertionError('Split count changed')
 pairs=[(p,{r['record'] for r in out[p]}) for p in target]
 if any(a[1]&b[1] for i,a in enumerate(pairs) for b in pairs[i+1:]):raise AssertionError('Record leakage')
 return out,{'strategy':'record-group holdout; 64 deterministic candidate splits; rank by size/prevalence balance',
             'seed':seed,'selection_trial':trial,'target_fraction':target,'stats':stats,'n':N,'n_records':len(groups)}


def flatten_ablation(rows, expected_n=None):
 """Strict B2-style CSV verification, return 1 row per event with policy features.

    Does not assume scores are calibrated probabilities. Empty numeric fields only
    allowed when scenario is not scorable.
 """
 if not rows:raise ValueError('Empty ablation CSV')
 by=defaultdict(dict)
 for r in rows:
  event=r['event'];ch=r['drop_channel'];status=r['status']
  if ch not in CHANNELS or status not in STATUSES:raise ValueError(f'Unknown B2 channel/status {event}/{ch}/{status}')
  if ch in by[event]:raise ValueError(f'Duplicate {event}/{ch}')
  if not event or not r.get('record'):raise ValueError('Missing event/record')
  by[event][ch]=r
 if expected_n is not None and len(by)!=expected_n:raise ValueError(f'Wrong number of events {len(by)} vs {expected_n}')
 flat=[]
 for event,channels in sorted(by.items()):
  if set(channels)!=set(CHANNELS):raise ValueError(f'Channel rows missing {event}')
  r0=channels['II'];record=r0['record'];label=int(r0['label']);b=float(r0['baseline_mean_score']);mask=r0['original_mask']
  if label not in (0,1) or not math.isfinite(b) or not 0<=b<=1 or len(mask)!=3 or any(c not in '01' for c in mask):
   raise ValueError(f'Invalid baseline/label/mask {event}')
  if sum(int(c) for c in mask[:2])<1:raise ValueError(f'Original ECG absent {event}')
  any_flip=False;unsupported=False;deltas=[]
  for ci,ch in enumerate(CHANNELS):
   r=channels[ch]
   if r['record']!=record or int(r['label'])!=label or r['original_mask']!=mask or abs(float(r['baseline_mean_score'])-b)>1e-6:
    raise ValueError(f'Contradictory per-event rows {event}/{ch}')
   status=r['status'];present=mask[ci]=='1'
   expected_status=('already_missing' if not present else 'unsupported_no_ecg_after_ablation' if ci<2 and sum(int(c) for c in mask[:2])==1 else 'scorable')
   if status!=expected_status:raise ValueError(f'Unexpected B2 status {event}/{ch}: {status} expected={expected_status}')
   if status=='scorable':
    a=float(r['ablated_mean_score']);delta=abs(a-b)
    if not (math.isfinite(a) and 0<=a<=1) or abs(delta-float(r['abs_score_change']))>2e-6:raise ValueError(f'Bad B2 delta {event}/{ch}')
    flip=int((a>=.5)!=(b>=.5))
    if flip!=int(r['prediction_flip']):raise ValueError(f'Incorrect flip {event}/{ch}')
    any_flip|=bool(flip);deltas.append(delta)
   elif status=='unsupported_no_ecg_after_ablation':
    unsupported=True
    if r.get('ablated_mean_score') or r.get('abs_score_change') or r.get('prediction_flip'):raise ValueError('Unsupported must have blank score')
   else:
    if r.get('ablated_mean_score') or r.get('abs_score_change') or r.get('prediction_flip'):raise ValueError('Missing must have blank score')
  flat.append({'event':event,'record':record,'label':label,'baseline_score':b,'baseline_pred':int(b>=.5),
               'baseline_fn':int(label==1 and b<.5),'baseline_fp':int(label==0 and b>=.5),
               'original_mask':mask,'max_delta':max(deltas) if deltas else 0.0,
               'margin':abs(b-.5),'any_flip':int(any_flip),'unsupported':int(unsupported)})
 return flat


def flagged(row,policy):
 return bool(row['unsupported'] or
             (policy['use_flip'] and row['any_flip']) or
             row['max_delta']>=policy['delta_threshold'] or
             row['margin']<=policy['margin_threshold'])


def policy_metrics(events,policy):
 n=len(events); reviewed=[r for r in events if flagged(r,policy)];nfn=sum(r['baseline_fn'] for r in events)
 fnrev=sum(r['baseline_fn'] for r in reviewed);positive=sum(r['label'] for r in reviewed)
 fpall=sum(r['baseline_fp'] for r in events)
 out={'total_events':n,'review_count':len(reviewed),'review_fraction':len(reviewed)/n,
      'review_TRUE':positive,'review_FALSE':len(reviewed)-positive,
      'baseline_fn':nfn,'fn_reviewed':fnrev,'fn_unreviewed':nfn-fnrev,
      'fn_capture_fraction':fnrev/nfn if nfn else None,
      'baseline_fp':fpall,'fp_reviewed':sum(r['baseline_fp'] for r in reviewed),
      'originally_correct_reviewed':sum((1-r['baseline_fn']-r['baseline_fp']) for r in reviewed),
      'nonreviewed_count':n-len(reviewed),'nonreviewed_predicted_false':sum((not flagged(r,policy)) and not r['baseline_pred'] for r in events),
      'nonreviewed_fn_count':nfn-fnrev}
 return out


def candidates():
 # Fixed candidate grid before NEW calibration run. Its feature family was motivated by earlier Validation exploration.
 for flip in (False,True):
  for delta in (.08,.12,.18,.25,.35,1.01):
   for margin in (0.0,.04,.08,.12):
    yield {'use_flip':flip,'delta_threshold':delta,'margin_threshold':margin,'unsupported_is_review':True,'base_threshold':.5}


def choose_policy(events,review_budget=.4):
 if not 0<review_budget<1:raise ValueError('review budget out of range')
 scored=[]
 for p in candidates():
  metrics=policy_metrics(events,p)
  # optimize FN capture first, then fewer review, then simpler flip gate
  scored.append((p,metrics))
 eligible=[(p,m) for p,m in scored if m['review_fraction']<=review_budget]
 status='within_predeclared_budget' if eligible else 'NO_CANDIDATE_WITHIN_BUDGET'
 chosen=sorted(eligible if eligible else scored,
               key=lambda t:(-t[1]['fn_reviewed'],t[1]['review_count'],int(t[0]['use_flip']),t[0]['delta_threshold'],t[0]['margin_threshold']))[0]
 return chosen,scored,status


def infer_calibration(b1,b2,rows,seeds,ckroot,device,batch_size):
 import torch
 d=torch.device(device)
 events=[]
 for row in rows:
  with np.load(row['path'],allow_pickle=False) as z:
   x=z['x'].astype(np.float32).copy();mask=z['mask'].astype(np.float32).copy()
  q=row['quality'].astype(np.float32).copy()
  if x.shape!=(3,2500) or q.shape!=(3,5) or mask.shape!=(3,) or not np.isfinite(x).all() or not np.isfinite(q).all():
   raise ValueError(f'Bad calibration NPZ {row["event"]}')
  events.append({'event':row['event'],'record':row['record'],'label':int(row['label']),'x':x,'m':mask,'q':q})
 scenarios={'baseline':[(r['x'],r['m'],r['q']) for r in events]};statuses={}
 for i,ch in enumerate(CHANNELS):
  combos=[];positions=[];status=[]
  for j,r in enumerate(events):
   combo,tag=b2.dropped(r['x'],r['m'],r['q'],i)
   status.append(tag)
   if combo is not None:combos.append(combo);positions.append(j)
  scenarios[ch]=(combos,positions);statuses[ch]=status
 preds=defaultdict(list)
 for seed in seeds:
  path=ckroot/f'seed_{seed}'/'best_model.pt'
  ck=torch.load(path,map_location=d,weights_only=True)
  if int(ck['seed'])!=seed or ck['quality_mode']!='full':raise ValueError('Wrong calibration checkpoint metadata')
  model=b1.build_network().to(d);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
  preds['baseline'].append(b2.forward_scores(model,scenarios['baseline'],d,batch_size))
  for ch in CHANNELS:
   v,pos=scenarios[ch]
   arr=np.full(len(events),np.nan)
   arr[pos]=b2.forward_scores(model,v,d,batch_size)
   preds[ch].append(arr)
 base=np.stack(preds['baseline']).mean(axis=0)
 out=[]
 for ch in CHANNELS:
  scores=np.stack(preds[ch]);valid=np.isfinite(scores).all(axis=0)
  means=np.full(len(events),np.nan);means[valid]=scores[:,valid].mean(axis=0)
  for j,r in enumerate(events):
   value=float(means[j]) if valid[j] else None
   out.append({'event':r['event'],'record':r['record'],'label':r['label'],'drop_channel':ch,'status':statuses[ch][j],
               'baseline_mean_score':f'{float(base[j]):.10f}',
               'ablated_mean_score':f'{value:.10f}' if value is not None else '',
               'abs_score_change':f'{abs(value-base[j]):.10f}' if value is not None else '',
               'prediction_flip':int((base[j]>=.5)!=(value>=.5)) if value is not None else '',
               'original_mask':''.join(str(int(c)) for c in r['m'])})
 return out


def calibrate(args):
 import torch
 if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
 device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
 b0=loadmodule(args.b0_script,'vtac_b0_policy',EXPECTED_B0)
 b1=loadmodule(args.b1_script,'vtac_b1_policy',EXPECTED_B1)
 b2=loadmodule(args.b2_script,'vtac_b2_policy',EXPECTED_B2)
 audit,issues,train,val=b0.audit_both(args.train_run,args.val_run,args.official_events)
 if issues:raise ValueError(f'Train/Validation NPZ audit failed: {len(issues)}')
 if len(train)!=4006 or len(val)!=490:raise ValueError('Unexpected cohort count')
 train,qaudit=b1.quality_audit(args.train_run,train,'train')
 subsets,split_summary=group_split(train,args.split_seed)
 output=args.out.expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
 split_rows=[]
 for role,rows in subsets.items():
  split_rows.extend({'event':r['event'],'record':r['record'],'label':r['label'],'role':role} for r in rows)
 write_csv(output/'train_group_split.csv',sorted(split_rows,key=lambda r:r['event']),['event','record','label','role'])
 split_summary.update({'source_train_id':audit['train']['source_run_id'],'source_train_quality_sha256':qaudit['quality_file_sha256'],
                       'split_assignments_sha256':sha(output/'train_group_split.csv')})
 write_json(output/'split_manifest.json',split_summary)
 scaler=b1.fit_train_scaler(subsets['fit'])
 scaler['note']='FIT-only Train internal subset; CHECKPOINT and POLICY-CAL completely excluded from scaler fitting'
 write_json(output/'fit_only_quality_scaler.json',scaler)
 fit=b1.add_scaled(subsets['fit'],scaler,'full')
 check=b1.add_scaled(subsets['checkpoint'],scaler,'full')
 calibration=b1.add_scaled(subsets['calibration'],scaler,'full')
 seeds=[int(x) for x in args.seeds.split(',')]
 if len(seeds)!=3 or len(set(seeds))!=3:raise ValueError('Expected 3 distinct seeds')
 models=[]
 for seed in seeds:
  run=output/f'seed_{seed}';run.mkdir()
  # trusted b1.train_seed saves scaler hash relative to run.parent/quality_scaler.json
  if not (output/'quality_scaler.json').exists():
   write_json(output/'quality_scaler.json',scaler)
  model=b1.train_seed(b0,fit,check,seed,args.epochs,args.batch_size,args.lr,torch.device(device),run,'full',scaler)
  models.append({'seed':seed,'checkpoint_sha256':sha(run/'best_model.pt'),'best_epoch':model['best_epoch'],
                 'model_checkpoint_selection':f'CHECKPOINT partition n={len(check)} only'})
 outrows=infer_calibration(b1,b2,calibration,seeds,output,device,args.batch_size)
 outpath=output/'train_calibration_ablation_events.csv'
 write_csv(outpath,outrows,['event','record','label','drop_channel','status','baseline_mean_score','ablated_mean_score','abs_score_change','prediction_flip','original_mask'])
 features=flatten_ablation(outrows,len(calibration))
 selected,cands,selection_status=choose_policy(features,args.review_budget)
 policy,met=selected
 write_csv(output/'calibration_candidates.csv',
           [{**p,**m,'within_budget':int(m['review_fraction']<=args.review_budget)} for p,m in cands],
           [*list(cands[0][0]),*list(cands[0][1]),'within_budget'])
 provenance={'policy_version':VERSION,'fit_model':'New 3-seed B1-full models trained ONLY on internal Train FIT; best checkpoint selected on CHECKPOINT; policy selected on POLICY-CAL',
  'split_manifest_sha256':sha(output/'split_manifest.json'),'calibration_ablation_sha256':sha(outpath),
  'official_events_sha256':sha(args.official_events),'b0_code_sha256':EXPECTED_B0,'b1_code_sha256':EXPECTED_B1,'b2_code_sha256':EXPECTED_B2,
  'seeds':seeds,'epochs':args.epochs,'models':models,'validation_used_for_policy_selection':False,'test_used':False}
 policy_doc={'status':'TRAIN_INTERNAL_CALIBRATION_COMPLETE','chosen_policy':policy,'policy_selection_status':selection_status,
             'maximum_review_fraction':args.review_budget,'calibration_metrics_optimistically_selected':met,
             'policy_semantics':'Research-only EXTRA REVIEW; nonreviewed does not mean safe for auto alarm silence',
             'notes':['Candidate feature family was informed by prior exploratory Validation analyses; this is not a prospectively blinded hypothesis.',
                      'Chosen by optimization on Train calibration partition; calibration metrics not independently validated.',
                      'Existing B1-full Validation-selected checkpoints differ from these Train-only calibration models; thresholds may not transfer.',
                      'External evaluation limited to development Validation, never claim unbiased Test or clinical safety.'],
             'provenance':provenance}
 write_json(output/'policy_config.json',policy_doc)
 write_json(output/'calibration_summary.json',{'status':'CALIBRATED','policy_selection_status':selection_status,
             'split':split_summary,'candidate_count':len(cands),'selected':policy,'selected_calibration_metrics':met,
             'calibration_event_count':len(features),'calibration_label_counts':dict(Counter(int(r['label']) for r in features)),
             'created_utc':datetime.now(timezone.utc).isoformat()})
 print('[B2 POLICY] CALIBRATION COMPLETE',output,selection_status,'chosen=',policy,'metrics=',met,flush=True)


def evaluate(args):
 policy_doc=json.loads(Path(args.policy).read_text(encoding='utf-8'))
 if (policy_doc.get('status')!='TRAIN_INTERNAL_CALIBRATION_COMPLETE' or
     policy_doc.get('policy_selection_status')!='within_predeclared_budget' or
     policy_doc.get('provenance',{}).get('validation_used_for_policy_selection') is not False):
  raise ValueError('Not a Train-only calibrated policy')
 policy=policy_doc['chosen_policy']
 if set(policy)!={'use_flip','delta_threshold','margin_threshold','unsupported_is_review','base_threshold'} or policy['base_threshold']!=.5 or policy['unsupported_is_review'] is not True:
  raise ValueError('Unexpected policy schema')
 validation_file=Path(args.validation_ablation)
 ablation_summary=json.loads(Path(args.ablation_summary).read_text(encoding='utf-8'))
 if ablation_summary.get('n_validation')!=490 or ablation_summary.get('test_used') is not False or ablation_summary.get('model')!='B1-full frozen three-seed ensemble':
  raise ValueError('Requires existing B1-full Validation 490 B2 ablation output, Test must be unused')
 events=flatten_ablation(read_csv(validation_file),490)
 if dict(Counter(int(r['label']) for r in events))!={0:350,1:140}:raise ValueError('Unexpected Validation labels')
 checked={ch:{'scorable':0,'unsupported_after_ablation':0,'already_missing':0} for ch in CHANNELS}
 for r in read_csv(validation_file):
  if r['status']=='scorable':checked[r['drop_channel']]['scorable']+=1
  elif r['status']=='unsupported_no_ecg_after_ablation':checked[r['drop_channel']]['unsupported_after_ablation']+=1
  else:checked[r['drop_channel']]['already_missing']+=1
 for ch in CHANNELS:
  for k in checked[ch]:
   if checked[ch][k]!=ablation_summary['channels'][ch][k]:raise ValueError(f'B2 original summary mismatch: {ch}/{k}')
 metrics=policy_metrics(events,policy)
 out=args.out.expanduser().resolve();out.mkdir(parents=True,exist_ok=False)
 detail=[{**r,'review_candidate':int(flagged(r,policy)),
          'action':'additional_manual_review_candidate' if flagged(r,policy) else 'no_additional_review_flag'} for r in events]
 write_csv(out/'validation_policy_events.csv',detail,list(detail[0]))
 write_json(out/'validation_policy_summary.json',{'status':'APPLIED_FROZEN_TRAIN_POLICY_TO_DEVELOPMENT_VALIDATION',
  'policy_config_sha256':sha(args.policy),'validation_ablation_sha256':sha(validation_file),
  'ablation_summary_sha256':sha(args.ablation_summary),'chosen_policy':policy,
  'metrics_development_validation_only':metrics,'validation_checkpoint_selection_used':True,
  'warning':['Validation was used to select underlying B1-full checkpoints. NOT an unbiased external Test.',
             'Threshold transfer between internally trained calibration model and original full B1 models may shift performance.',
             'Flag is extra review only. Unflagged alarms are NOT authorized for automatic silencing.',
             'Original Validation excluded 5 events remain outside the evaluated 490; not silently counted as safe.'],
  'test_used':False,'created_utc':datetime.now(timezone.utc).isoformat()})
 print('[B2 POLICY] DEVELOPMENT VALIDATION APPLY COMPLETE',out,metrics,flush=True)


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 sp=p.add_subparsers(dest='mode',required=True)
 c=sp.add_parser('calibrate',help='Train new reference models exclusively within official Train and calibrate abstention policy')
 for n in ('b0-script','b1-script','b2-script','train-run','val-run','official-events','out'):
  c.add_argument('--'+n,type=Path,required=True)
 c.add_argument('--seeds',default='42,52,62');c.add_argument('--epochs',type=int,default=24)
 c.add_argument('--batch-size',type=int,default=32);c.add_argument('--lr',type=float,default=.001)
 c.add_argument('--device',choices=['auto','cpu','cuda'],default='cpu')
 c.add_argument('--split-seed',type=int,default=2026)
 c.add_argument('--review-budget',type=float,default=.4)
 e=sp.add_parser('evaluate',help='Use policy chosen above, apply ONCE to existing Validation B2 ablation output')
 for n in ('policy','validation-ablation','ablation-summary','out'):
  e.add_argument('--'+n,type=Path,required=True)
 args=p.parse_args(argv)
 if args.mode=='calibrate' and (args.epochs<1 or args.batch_size<1 or not 0<args.lr<1 or not 0<args.review_budget<1):
  p.error('Invalid hyperparameters')
 try:
  (calibrate if args.mode=='calibrate' else evaluate)(args)
 except (OSError,ValueError,KeyError,RuntimeError,ImportError,AssertionError,TypeError,IndexError) as ex:
  print('[B2 POLICY ERROR]',type(ex).__name__,str(ex),file=sys.stderr);sys.exit(2)

if __name__=='__main__':main()
