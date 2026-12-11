#!/usr/bin/env python3
"""B2 (research-only) leave-one-available-channel-out inference on frozen B1-full checkpoints.

- Uses *existing* B1-full 3-seed checkpoints and Train-fitted quality_scaler.json.
- Audits original Train and Validation via trusted B0, B1 APIs; never touches Test.
- For each available channel, zero waveform / mask / quality together.
- If no fixed ECG II/V remains, outputs 'unsupported' instead of a score.
- Diagnostic scores are NOT calibrated probabilities and no clinical alarm is silenced.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

VERSION='0.1.0'; CHANNELS=('II','V','PLETH')

def sha(path:Path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()

def load_module(path:Path,name:str):
 spec=importlib.util.spec_from_file_location(name,path)
 if not spec or not spec.loader:raise ValueError('Unable to load reference script')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 return mod

def dropped(x:np.ndarray,mask:np.ndarray,quality:np.ndarray,channel:int):
 """Return new tensors and status; never pass an invalid no-ECG input to the network."""
 if x.shape!=(3,2500) or mask.shape!=(3,) or quality.shape!=(3,5):raise ValueError('Input shape mismatch')
 if channel not in (0,1,2):raise ValueError('Channel index invalid')
 if mask[channel] not in (0,1):raise ValueError('Mask must be binary')
 if not mask[channel]:return None,'already_missing'
 m=mask.copy();m[channel]=0
 if not any(m[:2]):return None,'unsupported_no_ecg_after_ablation'
 y=x.copy();q=quality.copy()
 y[channel,:]=0;q[channel,:]=0
 return (y,m,q),'scorable'

def read_scaler(path:Path,b1):
 s=json.loads(path.read_text(encoding='utf-8'))
 if s.get('fit_split')!='train' or s.get('channels')!=list(CHANNELS) or s.get('features')!=list(b1.FEATURES):
  raise ValueError('Not a compatible Train-fitted B1 quality scaler')
 if len(s.get('parameters',[]))!=3:raise ValueError('Invalid scaler')
 return s

def forward_scores(model,inputs,device,batch_size):
 import torch
 if not inputs:return np.array([],dtype=float)
 scores=[]
 with torch.inference_mode():
  for pos in range(0,len(inputs),batch_size):
   block=inputs[pos:pos+batch_size]
   x=torch.from_numpy(np.stack([z[0] for z in block])).to(device)
   m=torch.from_numpy(np.stack([z[1] for z in block])).to(device)
   q=torch.from_numpy(np.stack([z[2] for z in block])).to(device)
   p=torch.sigmoid(model(x,m,q)).cpu().numpy()
   scores.extend(float(z) for z in p)
 return np.asarray(scores,dtype=np.float64)

def write_csv(path,rows,fields):
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def run(args):
 import torch
 b0file=args.b0_script.resolve();b1file=args.b1_script.resolve()
 for path in [b0file,b1file,args.train_run,args.val_run,args.official_events,args.b1_run]:
  if not path.exists():raise FileNotFoundError(path)
 manifest=json.loads((args.b1_run/'run_manifest.json').read_text(encoding='utf-8'))
 if manifest.get('status')!='trained_all_seeds' or manifest.get('quality_mode')!='full':
  raise ValueError('Frozen B1-full 3-seed manifest required')
 if sha(b0file)!=manifest.get('b0_code_sha256') or sha(b1file)!=manifest.get('b1_code_sha256'):
  raise ValueError('Code hash mismatch with trained manifest')
 if sha(args.official_events)!=manifest.get('official_events_sha256'):
  raise ValueError('Official-events file mismatch')
 b0=load_module(b0file,'vtac_b0_b2_reference')
 b1=load_module(b1file,'vtac_b1_b2_reference')
 audit,issues,train,val=b0.audit_both(args.train_run,args.val_run,args.official_events)
 if issues:raise ValueError(f'Train/Validation audit failed: {len(issues)} issues')
 if len(train)!=4006 or len(val)!=490:raise ValueError('Unexpected cohort sizes')
 if audit['train']['source_run_id']!=manifest.get('train_run_id') or audit['val']['source_run_id']!=manifest.get('val_run_id'):
  raise ValueError('Preprocess run identity mismatch')
 val,val_meta=b1.quality_audit(args.val_run,val,'val')
 if val_meta['quality_file_sha256']!=manifest.get('val_quality_sha256'):
  raise ValueError('Validation quality CSV mismatch')
 scaler_file=args.b1_run/'quality_scaler.json'
 if sha(scaler_file)!=manifest.get('scaler_sha256'):raise ValueError('Quality scaler SHA256 mismatch')
 scaler=read_scaler(scaler_file,b1)
 val=b1.add_scaled(val,scaler,'full')
 events=[]
 for row in val:
  with np.load(row['path'],allow_pickle=False) as z:
   x=z['x'].astype(np.float32).copy();mask=z['mask'].astype(np.float32).copy()
  q=row['quality'].astype(np.float32).copy()
  if not np.array_equal(mask,np.array(row['mask'],dtype=np.float32)):raise ValueError('NPZ mask mismatch')
  if not np.all(np.isfinite(x)) or not np.all(np.isfinite(q)):raise ValueError('Nonfinite input')
  events.append({'event':row['event'],'record':row['record'],'label':int(row['label']),'x':x,'m':mask,'q':q})
 event_keys=[(r['event'],r['record'],r['label']) for r in events]
 scenarios={'baseline':[(r['x'],r['m'],r['q']) for r in events]}
 status={}
 for ci,ch in enumerate(CHANNELS):
  input_rows=[];positions=[];tags=[]
  for idx,r in enumerate(events):
   combo,state=dropped(r['x'],r['m'],r['q'],ci)
   tags.append(state)
   if combo is not None:input_rows.append(combo);positions.append(idx)
  scenarios[ch]=(input_rows,positions)
  status[ch]=tags
 dev=torch.device(args.device)
 if dev.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA not available')
 seeds=[int(x) for x in manifest['seeds']]
 if len(set(seeds))!=len(seeds) or len(seeds)!=3:raise ValueError('Expected three unique seed models')
 preds={mode:[] for mode in ('baseline',*CHANNELS)}
 for seed in seeds:
  p=args.b1_run/f'seed_{seed}'/'best_model.pt'
  if not p.is_file() or sha(p)!=manifest['completed'][str(seed)]['checkpoint_sha256']:
   raise ValueError(f'Invalid checkpoint checksum: seed {seed}')
  ck=torch.load(p,map_location=dev,weights_only=True)
  if ck.get('quality_mode')!='full' or int(ck.get('seed',-1))!=seed or ck.get('scaler_sha256')!=manifest['scaler_sha256']:
   raise ValueError('Checkpoint metadata mismatch')
  model=b1.build_network().to(dev);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
  baseline=forward_scores(model,scenarios['baseline'],dev,args.batch_size)
  if len(baseline)!=len(events):raise ValueError('Baseline length mismatch')
  preds['baseline'].append(baseline)
  for ch in CHANNELS:
   batch,positions=scenarios[ch]
   values=forward_scores(model,batch,dev,args.batch_size)
   arr=np.full(len(events),np.nan,dtype=np.float64)
   arr[positions]=values
   preds[ch].append(arr)
 baseline=np.stack(preds['baseline'])
 base_mean=np.mean(baseline,axis=0)
 ref_file=args.b1_run/'prediction_stability.csv'
 if ref_file.is_file():
  with ref_file.open('r',encoding='utf-8-sig',newline='') as f:ref={r['event']:r for r in csv.DictReader(f)}
  if set(ref)!={r['event'] for r in events}:raise ValueError('Reference B1 baseline prediction cohort mismatch')
  max_diff=max(abs(float(ref[r['event']]['score_mean'])-float(base_mean[i])) for i,r in enumerate(events))
  if max_diff>2e-5:raise ValueError(f'Baseline scores differ from saved B1-full validation predictions: {max_diff}')
 else:max_diff=None
 rows=[];summary={}
 for ch in CHANNELS:
  ablated=np.stack(preds[ch]); valid=np.isfinite(ablated).all(axis=0)
  delta=np.full(len(events),np.nan,dtype=float)
  means=np.full(len(events),np.nan,dtype=float)
  means[valid]=ablated[:,valid].mean(axis=0)
  delta[valid]=abs(base_mean[valid]-means[valid])
  summary[ch]={'scorable':int(valid.sum()),'unsupported_after_ablation':status[ch].count('unsupported_no_ecg_after_ablation'),
               'already_missing':status[ch].count('already_missing'),
               'mean_absolute_score_change':float(np.nanmean(delta)) if valid.any() else None,
               'score_flip_at_diagnostic_threshold':int(np.sum((base_mean[valid]>=args.threshold)!=(means[valid]>=args.threshold))),
               'diagnostic_threshold':args.threshold}
  for i,r in enumerate(events):
   rows.append({'event':r['event'],'record':r['record'],'label':r['label'],'drop_channel':ch,'status':status[ch][i],
                'baseline_mean_score':round(float(base_mean[i]),8),
                'ablated_mean_score':round(float(means[i]),8) if valid[i] else '',
                'abs_score_change':round(float(delta[i]),8) if valid[i] else '',
                'prediction_flip':int((base_mean[i]>=args.threshold)!=(means[i]>=args.threshold)) if valid[i] else '',
                'original_mask':''.join(str(int(v)) for v in r['m'])})
 out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
 write_csv(out/'channel_ablation_events.csv',rows,['event','record','label','drop_channel','status','baseline_mean_score','ablated_mean_score','abs_score_change','prediction_flip','original_mask'])
 report={'version':VERSION,'status':'completed_development_validation_only','model':'B1-full frozen three-seed ensemble',
  'n_validation':len(events),'seed_list':seeds,'source_preprocess_val_id':audit['val']['source_run_id'],
  'b1_manifest_sha256':sha(args.b1_run/'run_manifest.json'),'baseline_match_max_difference':max_diff,
  'threshold_is_exploratory':True,'channels':summary,'test_used':False,
  'cautions':['Zero-mask channel ablation is an artificial perturbation, not real sensor malfunction',
              'Unsupported input after removing final ECG is routed to review, not scored',
              'Validation used for model checkpoint selection; no clinical safety claims',
              'No alarm was actually silenced and no review policy was clinically validated'],
  'created_utc':datetime.now(timezone.utc).isoformat()}
 (out/'ablation_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print('[B2] COMPLETED DEVELOPMENT ABLATION:',out,summary)
 return report

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('b0-script','b1-script','train-run','val-run','official-events','b1-run','out'):
  p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
 p.add_argument('--batch-size',type=int,default=32)
 p.add_argument('--threshold',type=float,default=0.5,help='Exploratory score cutpoint only; NOT a validated operating threshold')
 args=p.parse_args()
 if args.batch_size<1 or not 0<=args.threshold<=1:p.error('Invalid batch-size/threshold')
 try:run(args)
 except (OSError,ValueError,ImportError,RuntimeError,KeyError) as e:
  print('[B2 ERROR]',type(e).__name__,str(e),file=sys.stderr);sys.exit(2)
if __name__=='__main__':main()
