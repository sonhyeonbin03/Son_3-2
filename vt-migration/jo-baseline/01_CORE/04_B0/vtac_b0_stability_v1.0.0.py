#!/usr/bin/env python3
"""VTaC B0 stability: orchestrate UNMODIFIED v1.0.0 B0 and audit multi-seed runs.

`run` invokes the original vtac_b0_v1.0.0.py, which re-audits every Train/Val
NPZ before each run. It does NOT use the protected Test partition. `summarize`
compares independent-seed predictions without running a new model.

Only validation-development statistics. Scores are not calibrated clinical probabilities.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_VERSION = '1.0.0'
BASE_SHA256 = '087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc'
PREPROCESS = '1.0.2'
TRAIN_RUN_ID = 'run_20261117T015638Z_74e8607a'
VAL_RUN_ID = 'run_20261117T022516Z_ebc0c005'
OUTPUT_COLUMNS = ['event','record','label','score_mean','score_sd','score_min','score_max',
                  'positive_votes','prediction_disagreement','wrong_votes','fn_votes','fp_votes']


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save_json(p: Path, obj: dict):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False), encoding='utf-8')


def load_csv(p: Path) -> list[dict]:
    with p.open('r',encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def save_csv(p: Path, rows: list[dict], columns: list[str]):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)


def validate_seeds(text: str) -> list[int]:
    try: seeds=[int(t.strip()) for t in text.split(',')]
    except ValueError as e: raise ValueError('Seeds must be comma-separated integers') from e
    if len(seeds)<2 or len(set(seeds)) != len(seeds) or any(x<0 or x>=2**32 for x in seeds):
        raise ValueError('Use at least two UNIQUE seeds in [0,2**32)')
    return seeds


def validate_source(path: Path):
    if not path.is_file(): raise FileNotFoundError(f'B0 script missing: {path}')
    actual=sha256(path)
    if actual != BASE_SHA256:
        raise ValueError(f'B0 v1.0.0 code hash mismatch: expected {BASE_SHA256}, got {actual}.\n'
                         'Use unmodified original vtac_b0_v1.0.0.py; do not silently compare changed models.')


def ensure_input_paths(args):
    for name in ('train_run','val_run'):
        p=getattr(args,name)
        for f in ('summary.json','run_manifest.json','preprocess_event_summary.csv'):
            if not (p/f).is_file(): raise FileNotFoundError(f'{name} missing {f}: {p}')
    if not args.official_events.is_file(): raise FileNotFoundError(str(args.official_events))
    train_manifest=load_json(args.train_run/'run_manifest.json')
    val_manifest=load_json(args.val_run/'run_manifest.json')
    if train_manifest.get('run_id')!=TRAIN_RUN_ID or val_manifest.get('run_id')!=VAL_RUN_ID:
        raise ValueError('Unexpected Train/Validation run IDs: reproducibility contract violated')
    if sha256(args.official_events)!=train_manifest.get('events_csv_sha256') or sha256(args.official_events)!=val_manifest.get('events_csv_sha256'):
        raise ValueError('Official events SHA does not match preprocessing inputs')


def run_training(args):
    validate_source(args.b0_script)
    ensure_input_paths(args)
    seeds=validate_seeds(args.seeds)
    if not (1 <= args.epochs <= 500 and 1 <= args.batch_size <= 4096 and 0 < args.lr < 1):
        raise ValueError('Invalid epochs/batch-size/learning rate')
    if args.resume:
        work=args.resume.expanduser().resolve()
        registry_path=work/'stability_manifest.json'
        if not registry_path.is_file(): raise FileNotFoundError(f'Cannot resume: {registry_path}')
        registry=load_json(registry_path)
    else:
        work=args.out.expanduser().resolve()/('stability_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        work.mkdir(parents=True,exist_ok=False)
        registry={'tool_version':TOOL_VERSION,'status':'running',
                  'b0_code_sha256':BASE_SHA256,'b0_script_path':str(args.b0_script.resolve()),
                  'official_events_sha256':sha256(args.official_events),
                  'train_run_id':TRAIN_RUN_ID,'val_run_id':VAL_RUN_ID,
                  'epochs':args.epochs,'batch_size':args.batch_size,'learning_rate':args.lr,
                  'device':args.device,'seeds':seeds,'completed':{},'failures':[],
                  'created_at_utc':datetime.now(timezone.utc).isoformat(),
                  'notice':'Development Validation only; Test untouched. Scores not calibrated.'}
        save_json(work/'stability_manifest.json',registry)
    for k,val in [('epochs',args.epochs),('batch_size',args.batch_size),('learning_rate',args.lr),('device',args.device),('seeds',seeds)]:
        if registry.get(k)!=val:raise ValueError(f'Resume arguments differ for {k}')
    if registry.get('b0_code_sha256')!=BASE_SHA256 or registry.get('official_events_sha256')!=sha256(args.official_events):
        raise ValueError('Cannot resume with changed B0 code or official events')
    print(f'[STABILITY] folder={work}',flush=True)
    for seed in seeds:
        key=str(seed)
        prior=registry.get('completed',{}).get(key)
        if prior:
            result=work/prior['relative_output_dir']
            if result.joinpath('training_summary.json').is_file() and sha256(result/'training_summary.json')==prior['summary_sha256']:
                print(f'[STABILITY] skip verified seed {seed}',flush=True);continue
            raise ValueError(f'Completed seed {seed} changed. Do not overwrite; inspect {result}')
        per_seed=work/f'seed_{seed}'
        per_seed.mkdir(exist_ok=True)
        before={x.name for x in per_seed.iterdir() if x.is_dir()}
        cmd=[sys.executable,str(args.b0_script),'train','--train-run',str(args.train_run),
             '--val-run',str(args.val_run),'--official-events',str(args.official_events),
             '--out',str(per_seed),'--epochs',str(args.epochs), '--batch-size',str(args.batch_size),
             '--lr',str(args.lr),'--seed',str(seed),'--device',args.device]
        log_path=work/f'seed_{seed}_console.log'
        print(f'[STABILITY] seed={seed} epochs={args.epochs}',flush=True)
        with log_path.open('w',encoding='utf-8') as log:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding='utf-8',errors='replace',bufsize=1) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line); log.flush(); print(line,end='',flush=True)
                rc=proc.wait()
        after=[x for x in per_seed.iterdir() if x.is_dir() and x.name not in before]
        if rc != 0 or len(after) != 1 or not (after[0]/'training_summary.json').is_file():
            registry['status']='interrupted';registry['failures'].append({'seed':seed,'exit_code':rc,'new_folder_count':len(after),
                                   'log':log_path.name})
            save_json(work/'stability_manifest.json',registry)
            raise RuntimeError(f'Seed {seed} failed; see {log_path}. Resume after fixing the cause.')
        result=after[0];summary=load_json(result/'training_summary.json'); audit=load_json(result/'audit_summary.json')
        if summary.get('seed') != seed or summary.get('status')!='trained' or audit.get('audit_status')!='PASS' or audit.get('total_issues')!=0:
            raise ValueError(f'Unexpected result for seed={seed}: {result}')
        registry['completed'][key]={'relative_output_dir':str(result.relative_to(work)),
                                    'summary_sha256':sha256(result/'training_summary.json'),
                                    'predictions_sha256':sha256(result/'validation_predictions.csv'),
                                    'best_model_sha256':sha256(result/'best_model.pt')}
        save_json(work/'stability_manifest.json',registry)
    registry['status']='trained_all_seeds';save_json(work/'stability_manifest.json',registry)
    print('[STABILITY] all seeds trained; aggregating...',flush=True)
    summary=summarize(work)
    print('[STABILITY] VALIDATION development summary:',work/'stability_summary.json',flush=True)
    print('[STABILITY] ROC-AUC mean=',summary['metrics']['roc_auc']['mean'],flush=True)


def numeric_stats(values: list[float]) -> dict:
    return {'mean':round(statistics.mean(values),8),'sd_sample':round(statistics.stdev(values),8) if len(values)>1 else None,
            'min':round(min(values),8),'max':round(max(values),8),'n':len(values)}


def combine_seed_results(items: list[tuple[int,dict,dict,list[dict],dict]], manifest: dict) -> tuple[dict,list[dict],list[dict]]:
    """Strict aggregation. Tests can pass small mocked training outputs here."""
    if len(items)<2:raise ValueError('Stability assessment needs >=2 complete seeds')
    seeds=[seed for seed,*_ in items]
    if len(seeds)!=len(set(seeds)):raise ValueError('Duplicate seed results')
    first_map=None;expected_events=None;hashes=None
    per=[];data_maps={}
    for seed, s, a, predictions, history in items:
        if s.get('status')!='trained' or s.get('version')!='1.0.0' or s.get('seed')!=seed:
            raise ValueError(f'Invalid model summary for seed {seed}')
        if a.get('audit_status')!='PASS' or a.get('total_issues')!=0 or a.get('code_sha256')!=BASE_SHA256:
            raise ValueError(f'Audit mismatch for seed {seed}')
        if (s.get('train_count'),s.get('val_count'),s.get('train_run_id'),s.get('val_run_id'))!=(4006,490,TRAIN_RUN_ID,VAL_RUN_ID):
            raise ValueError('Unexpected data cohort or run provenance')
        if s.get('epochs_requested')!=manifest['epochs'] or s.get('batch_size')!=manifest['batch_size'] or s.get('learning_rate')!=manifest['learning_rate']:
            raise ValueError('Hyperparameters differ between seeds')
        key=(a['official_events_sha256'],a['train']['event_csv_sha256'],a['val']['event_csv_sha256'],a['train']['manifest_sha256'],a['val']['manifest_sha256'])
        if hashes is None:hashes=key
        elif hashes != key:raise ValueError('Audit source files changed across seeds')
        seq={}
        for p in predictions:
            ev=p['event']; score=float(p['score_true']);label=int(p['label'])
            if not math.isfinite(score) or not 0<=score<=1 or label not in (0,1):raise ValueError('Bad prediction value')
            if int(p['pred_0p5'])!=int(score>=.5):
                # rounded CSV score can be 0.5 extremely rarely; reject ambiguity rather than infer.
                raise ValueError(f'Prediction threshold mismatch for {ev}')
            if ev in seq:raise ValueError(f'Duplicate event predictions {ev}')
            seq[ev]={'record':p['record'],'label':label,'score':score}
        if len(seq)!=490:raise ValueError(f'Seed {seed} expected 490 predictions, found {len(seq)}')
        signature={ev:(p['record'],p['label']) for ev,p in seq.items()}
        if first_map is None:first_map=signature;expected_events=sorted(signature)
        elif signature!=first_map:raise ValueError(f'Validation prediction events/records/labels differ, seed {seed}')
        data_maps[seed]=seq
        met=s['validation_metrics_development_only']
        row={'seed':seed,'best_epoch':s['best_epoch'],'best_validation_weighted_bce':s['best_validation_weighted_bce'],
             'model_sha256':s['checkpoint_sha256']}
        for m in ('roc_auc','average_precision','f1','sensitivity','specificity','balanced_accuracy','precision','tp','tn','fp','fn'):
            row[m]=met.get(m)
        if row['best_epoch'] < 1 or row['best_epoch']>manifest['epochs']:raise ValueError('Invalid best epoch')
        if len(history)!=manifest['epochs']:raise ValueError('Incomplete epoch history')
        per.append(row)
    mnames=('roc_auc','average_precision','f1','sensitivity','specificity','balanced_accuracy','precision','fp','fn','best_epoch','best_validation_weighted_bce')
    output_metrics={m:numeric_stats([float(row[m]) for row in per]) for m in mnames}
    event_rows=[]
    for event in expected_events:
        original=data_maps[seeds[0]][event]
        scores=[data_maps[s][event]['score'] for s in seeds]
        label=original['label'];votes=[int(x>=.5) for x in scores]
        event_rows.append({'event':event,'record':original['record'],'label':label,
                           'score_mean':round(statistics.mean(scores),8),
                           'score_sd':round(statistics.stdev(scores),8),
                           'score_min':min(scores),'score_max':max(scores),
                           'positive_votes':sum(votes),
                           'prediction_disagreement':int(len(set(votes))>1),
                           'wrong_votes':sum(v!=label for v in votes),
                           'fn_votes':sum(label==1 and v==0 for v in votes),
                           'fp_votes':sum(label==0 and v==1 for v in votes)})
    summary={'status':'completed','tool_version':TOOL_VERSION,'baseline_model_version':'1.0.0',
             'notice':'Development Validation metrics only. Validation used for model selection. Test not used.',
             'score_note':'Weighted BCE sigmoid scores are not calibrated clinical probabilities.',
             'source_train_run':TRAIN_RUN_ID,'source_val_run':VAL_RUN_ID,
             'seeds':seeds,'seed_count':len(seeds),'epochs':manifest['epochs'],
             'train_count':4006,'val_count':490,'metrics':output_metrics,
             'best_epoch_on_last_epoch_count':sum(r['best_epoch']==manifest['epochs'] for r in per),
             'discordant_events':sum(r['prediction_disagreement'] for r in event_rows),
             'actual_vt_missed_by_all_seeds':sum(r['label']==1 and r['fn_votes']==len(seeds) for r in event_rows),
             'actual_vt_missed_in_any_seed':sum(r['label']==1 and r['fn_votes']>0 for r in event_rows),
             'false_alerts_flagged_by_all_seeds':sum(r['label']==0 and r['fp_votes']==len(seeds) for r in event_rows),
             'audit_source_identical_across_seeds':True,'input_checksums':list(hashes)}
    return summary,per,event_rows


def summarize(folder: Path):
    folder=folder.expanduser().resolve();manifest=load_json(folder/'stability_manifest.json')
    seeds=manifest['seeds'];completed=manifest.get('completed',{})
    missing=[s for s in seeds if str(s) not in completed]
    if missing:raise ValueError(f'Seeds not finished: {missing}; resume run')
    items=[]
    for seed in seeds:
        r=completed[str(seed)];place=folder/r['relative_output_dir']
        for name in ('training_summary.json','validation_predictions.csv','epoch_history.csv','audit_summary.json'):
            if not (place/name).is_file():raise FileNotFoundError(f'{name} missing for seed {seed}')
        if sha256(place/'training_summary.json')!=r['summary_sha256'] or sha256(place/'validation_predictions.csv')!=r['predictions_sha256']:
            raise ValueError(f'Seed {seed} file changed since completion')
        if sha256(place/'best_model.pt')!=r['best_model_sha256']:
            raise ValueError(f'Seed {seed} checkpoint altered')
        items.append((seed,load_json(place/'training_summary.json'),load_json(place/'audit_summary.json'),
                      load_csv(place/'validation_predictions.csv'),load_csv(place/'epoch_history.csv')))
    result,per,events=combine_seed_results(items,manifest)
    result['aggregation_code_sha256']=sha256(Path(__file__).resolve())
    result['created_at_utc']=datetime.now(timezone.utc).isoformat()
    save_json(folder/'stability_summary.json',result)
    cols=['seed','best_epoch','best_validation_weighted_bce','roc_auc','average_precision','f1','sensitivity',
          'specificity','balanced_accuracy','precision','tp','tn','fp','fn','model_sha256']
    save_csv(folder/'per_seed_metrics.csv',per,cols)
    save_csv(folder/'prediction_stability.csv',events,OUTPUT_COLUMNS)
    return result


def parser():
    p=argparse.ArgumentParser(description='VTaC B0 v1.0.0 stability pilot: fixed data, 3 seeds, extended epochs (development only)')
    sp=p.add_subparsers(dest='action',required=True)
    x=sp.add_parser('run')
    x.add_argument('--b0-script',type=Path,required=True)
    x.add_argument('--train-run',type=Path,required=True)
    x.add_argument('--val-run',type=Path,required=True)
    x.add_argument('--official-events',type=Path,required=True)
    x.add_argument('--out',type=Path,required=True)
    x.add_argument('--epochs',type=int,default=24)
    x.add_argument('--batch-size',type=int,default=32)
    x.add_argument('--lr',type=float,default=.001)
    x.add_argument('--seeds',default='42,52,62')
    x.add_argument('--device',choices=('auto','cpu','cuda'),default='cpu')
    x.add_argument('--resume',type=Path,default=None)
    y=sp.add_parser('summarize');y.add_argument('--run-folder',type=Path,required=True)
    return p


def main():
    args=parser().parse_args()
    try:
        if args.action=='run':run_training(args)
        else:
            result=summarize(args.run_folder)
            print(f'[STABILITY] summarized {result["seed_count"]} seeds; AUC = {result["metrics"]["roc_auc"]["mean"]}')
        return 0
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as ex:
        print('[STABILITY ERROR]',ex,file=sys.stderr);return 2


if __name__=='__main__': raise SystemExit(main())
