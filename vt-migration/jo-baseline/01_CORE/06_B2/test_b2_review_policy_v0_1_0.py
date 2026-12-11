"""Policy logic & real-CSV regression tests; NOT clinical/independent evaluation."""
import importlib.util,sys,unittest,tempfile,json,os
from pathlib import Path

SCRIPT=Path(__file__).resolve().parents[1]/'vtac_b2_review_policy_v0.1.0.py'
spec=importlib.util.spec_from_file_location('b2_policy_tested',SCRIPT)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def event_rows(e='E0',label=1,baseline=.30,mask='111',statuses=None,scores=None):
 statuses=statuses or ['scorable']*3
 scores=scores or [.70,.32,.31]
 result=[]
 for ch,stat,s in zip(m.CHANNELS,statuses,scores):
  valid=stat=='scorable'
  result.append({'event':e,'record':e.split('_')[0],'label':str(label),'drop_channel':ch,
                 'status':stat,'baseline_mean_score':str(baseline),
                 'ablated_mean_score':str(s) if valid else '',
                 'abs_score_change':str(abs(s-baseline)) if valid else '',
                 'prediction_flip':str(int((baseline>=.5)!=(s>=.5))) if valid else '',
                 'original_mask':mask})
 return result

class PolicyTests(unittest.TestCase):
 def test_single_event(self):
  result=m.flatten_ablation(event_rows())
  self.assertEqual(len(result),1)
  self.assertEqual(result[0]['baseline_fn'],1)
  self.assertEqual(result[0]['any_flip'],1)
  self.assertAlmostEqual(result[0]['max_delta'],.4)
 def test_unsupported_is_mandatory(self):
  data=event_rows(mask='101',statuses=['unsupported_no_ecg_after_ablation','already_missing','scorable'],scores=[0,0,.33])
  r=m.flatten_ablation(data)[0]
  self.assertEqual(r['unsupported'],1)
  self.assertTrue(m.flagged(r,{'use_flip':False,'delta_threshold':1.01,'margin_threshold':0}))
 def test_missing_channel_not_unsupported(self):
  data=event_rows(mask='110',statuses=['scorable','scorable','already_missing'],scores=[.34,.35,0])
  self.assertFalse(m.flatten_ablation(data)[0]['unsupported'])
 def test_reject_duplicates(self):
  data=event_rows()
  with self.assertRaises(ValueError):m.flatten_ablation(data+data[:1])
 def test_reject_missing_channel_row(self):
  with self.assertRaises(ValueError):m.flatten_ablation(event_rows()[:2])
 def test_reject_forged_flip(self):
  data=event_rows();data[0]['prediction_flip']='0'
  with self.assertRaises(ValueError):m.flatten_ablation(data)
 def test_reject_bad_mask(self):
  data=event_rows(mask='001')
  with self.assertRaises(ValueError):m.flatten_ablation(data)
 def test_reject_inconsistent_label(self):
  data=event_rows();data[1]['label']='0'
  with self.assertRaises(ValueError):m.flatten_ablation(data)
 def test_quality_rule(self):
  r=m.flatten_ablation(event_rows())[0]
  self.assertTrue(m.flagged(r,{'use_flip':False,'delta_threshold':.2,'margin_threshold':0}))
  self.assertFalse(m.flagged(r,{'use_flip':False,'delta_threshold':.8,'margin_threshold':0}))
 def test_group_disjoint(self):
  rows=[{'event':f'rec_{i}_{j}','record':f'rec_{i}','label':(i+j)%2} for i in range(200) for j in range(2)]
  parts,summary=m.group_split(rows,2026)
  self.assertEqual(sum(map(len,parts.values())),400)
  keys=[{r['record'] for r in part} for part in parts.values()]
  self.assertFalse(keys[0]&keys[1]);self.assertFalse(keys[1]&keys[2]);self.assertFalse(keys[0]&keys[2])
 def test_group_deterministic(self):
  rows=[{'event':f'{i}_{j}','record':str(i),'label':(i+j)%2} for i in range(200) for j in range(2)]
  a,_=m.group_split(rows);b,_=m.group_split(rows)
  self.assertEqual([[x['event'] for x in a[k]] for k in a],[[x['event'] for x in b[k]] for k in b])
 def test_calibration_selection_budget(self):
  ev=m.flatten_ablation(event_rows('R1',1)+event_rows('R2',0,baseline=.9,scores=[.91,.92,.92]))
  chosen,grid,status=m.choose_policy(ev,review_budget=.75)
  self.assertEqual(len(grid),48)
  self.assertLessEqual(chosen[1]['review_fraction'],.75)
 def test_policy_capture_fn(self):
  ev=m.flatten_ablation(event_rows('R1',1)+event_rows('R2',0,baseline=.9,scores=[.91,.92,.92]))
  rule={'use_flip':True,'delta_threshold':1.01,'margin_threshold':0}
  res=m.policy_metrics(ev,rule)
  self.assertEqual((res['review_count'],res['baseline_fn'],res['fn_reviewed'],res['fn_unreviewed']),(1,1,1,0))
 def test_output_is_not_safe_action(self):
  self.assertFalse(any('auto_silence' in name for name in m.policy_metrics(m.flatten_ablation(event_rows()),
   {'use_flip':True,'delta_threshold':1.01,'margin_threshold':0})))
 def test_reject_nonfit_policy_validation(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td)
   bad={'status':'NO_TRAIN_CALIBRATION','chosen_policy':{},'provenance':{'validation_used_for_policy_selection':False}}
   (root/'policy.json').write_text(json.dumps(bad))
   import argparse
   with self.assertRaises(ValueError):m.evaluate(argparse.Namespace(policy=root/'policy.json',validation_ablation=root/'not_used',ablation_summary=root/'not_used',out=root/'out'))

 def test_synthetic_b1_forward_ablation_integration(self):
  # Uses random synthetic waveforms and random-weight B1 networks, never original patient NPZs.
  import numpy as np,torch
  root=Path(__file__).resolve().parents[1]
  b1_path=Path(os.getenv('VTAC_B1_SCRIPT', '/mnt/data/b2_policy_work/ref/01_버전별작업/5. B1 품질 인식 모델/vtac_b1_v1.0.0.py'))
  b2_path=Path(os.getenv('VTAC_B2_SCRIPT', '/mnt/data/b2_policy_work/ref/01_버전별작업/6. B2 채널 제거 및 보류 정책/vtac_b2_channel_ablation_v0.1.0.py'))
  if not b1_path.exists():b1_path=Path.home()/'Downloads'/'vtac_b1_v1.0.0.py'
  if not b2_path.exists():b2_path=Path.home()/'Downloads'/'vtac_b2_channel_ablation_v0.1.0.py'
  if not b1_path.exists() or not b2_path.exists():self.skipTest('Reference source not mounted for integration smoke test')
  b1=m.loadmodule(b1_path,'b1_smoke',m.EXPECTED_B1)
  b2=m.loadmodule(b2_path,'b2_smoke',m.EXPECTED_B2)
  with tempfile.TemporaryDirectory() as td:
   d=Path(td);rr=[]
   for i,mask in enumerate([(1,1,1),(1,0,1),(1,1,0)]):
    x=np.random.default_rng(100+i).normal(size=(3,2500)).astype(np.float32)
    for j,v in enumerate(mask):
     if v==0:x[j,:]=0
    np.savez_compressed(d/f'E{i}.npz',x=x,mask=np.asarray(mask,dtype=np.float32))
    rr.append({'event':f'E{i}','record':f'R{i}','label':i%2,'path':d/f'E{i}.npz','quality':np.zeros((3,5),dtype=np.float32)})
   for seed in (42,52,62):
    run=d/f'seed_{seed}';run.mkdir()
    torch.manual_seed(seed)
    model=b1.build_network()
    torch.save({'state_dict':model.state_dict(),'quality_mode':'full','seed':seed},run/'best_model.pt')
   outputs=m.infer_calibration(b1,b2,rr,[42,52,62],d,'cpu',2)
   self.assertEqual(len(outputs),9)
   flatten=m.flatten_ablation(outputs,3)
   self.assertEqual(sum(x['unsupported'] for x in flatten),1)
   self.assertEqual({r['event'] for r in flatten},{'E0','E1','E2'})

 def test_original_validation_regression(self):
  # Real source provided by user; verifies preexisting reported *exploratory* 180/490, FN 11/15.
  src=Path('/mnt/data/channel_ablation_events.csv')
  if not src.exists():self.skipTest('Original Validation file not mounted')
  events=m.flatten_ablation(m.read_csv(src),490)
  rule={'use_flip':True,'delta_threshold':1.01,'margin_threshold':0}
  met=m.policy_metrics(events,rule)
  self.assertEqual((met['review_count'],met['baseline_fn'],met['fn_reviewed']),(180,15,11))

if __name__=='__main__':unittest.main()
