#!/usr/bin/env python3
"""VTaC B0 fixed-lead 1D CNN: strict NPZ audit + Train/Val-only learning.

Input: v1.0.2 preprocessing run folders, NOT raw annotated_waveforms.
Protected test split is never read for training or model selection.

Audit: python vtac_b0_v1.0.0.py audit --train-run ... --official-events ... --out ...
Train: python vtac_b0_v1.0.0.py train --train-run ... --val-run ... --official-events ... --out ...

No classification performance is implied until a real training run completes.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

VERSION = '1.0.0'
PREPROCESS_VERSION = '1.0.2'
CHANNELS = ('II', 'V', 'PLETH')
SHAPE = (3, 2500)
POSITIVE = 'TRUE'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def new_output(root: Path) -> Path:
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('b0_%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    dest = root / run_id
    dest.mkdir(exist_ok=False)
    return dest


def verify_npz(path: Path, row: dict, split: str) -> list[str]:
    """Check full array contents; do not deserialize pickles."""
    problems: list[str] = []
    if not path.is_file():
        return ['npz_missing']
    try:
        with np.load(path, allow_pickle=False) as z:
            needed = {'x', 'mask', 'event', 'channels', 'split'}
            if not needed.issubset(set(z.files)):
                return ['npz_missing_keys:' + ','.join(sorted(needed - set(z.files)))]
            x, mask = z['x'], z['mask']
            if x.shape != SHAPE: problems.append(f'bad_shape:{x.shape}')
            if x.dtype != np.float32: problems.append(f'bad_dtype:{x.dtype}')
            if mask.shape != (3,): problems.append(f'bad_mask_shape:{mask.shape}')
            if not np.all(np.isfinite(x)): problems.append('nonfinite_samples')
            if float(np.max(np.abs(x))) > 8.0001: problems.append('outside_clip_range')
            if str(z['event'].item()) != row['event']: problems.append('event_mismatch')
            if tuple(map(str, z['channels'].tolist())) != CHANNELS: problems.append('channel_order_mismatch')
            if str(z['split'].item()) != split: problems.append('npz_split_mismatch')
            if mask.shape == (3,):
                mv = [int(v) for v in mask.tolist()]
                if any(v not in (0, 1) for v in mv): problems.append('nonbinary_mask')
                expected = [int(row[k]) for k in ('ecg_ii_mask', 'ecg_v_mask', 'ppg_mask')]
                if mv != expected: problems.append(f'mask_csv_mismatch:{mv}!={expected}')
                if not any(mv[:2]): problems.append('no_usable_ecg_in_saved_npz')
                for i, valid in enumerate(mv):
                    if not valid and not np.all(x[i] == 0): problems.append(f'masked_channel_nonzero:{i}')
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as ex:
        problems.append('npz_unreadable:' + type(ex).__name__ + ':' + str(ex)[:150])
    return problems


def official_index(path: Path) -> dict[str, dict]:
    rows = read_csv(path)
    required = {'record','event','split','final_decision'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Official events CSV must contain record,event,split,final_decision')
    out: dict[str, dict] = {}
    for row in rows:
        event = row['event'].strip()
        if event in out: raise ValueError(f'Duplicate official event {event}')
        out[event] = row
    return out


def audit_run(folder: Path, expected_split: str, official: dict[str, dict] | None) -> tuple[dict, list[dict], list[dict]]:
    """Return counts, audit issues, eligible item descriptors. No implicit skipping."""
    folder = folder.expanduser().resolve()
    summary_path = folder / 'preprocess_event_summary.csv'
    manifest_path = folder / 'run_manifest.json'
    result_path = folder / 'summary.json'
    if not all(p.is_file() for p in (summary_path, manifest_path, result_path)):
        raise FileNotFoundError(f'Missing run CSV/manifest/summary in {folder}')
    summary = json.loads(result_path.read_text(encoding='utf-8-sig'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    rows = read_csv(summary_path)
    issues: list[dict] = []
    good: list[dict] = []
    seen = set()

    def issue(event: str, code: str, detail: str = ''):
        issues.append({'split': expected_split, 'event': event, 'code': code, 'detail': detail})

    if manifest.get('run_id') != summary.get('run_id'):
        issue('*', 'run_id_mismatch')
    if summary.get('version') != PREPROCESS_VERSION:
        issue('*', 'unsupported_preprocess_version', str(summary.get('version')))
    if summary.get('split') != expected_split:
        issue('*', 'run_split_mismatch', str(summary.get('split')))
    if summary.get('channels') != list(CHANNELS):
        issue('*', 'run_channel_order_mismatch')
    if summary.get('sample_rate_hz') != 250.0 or summary.get('window_seconds') != [290, 300]:
        issue('*', 'run_window_mismatch')
    if manifest.get('input_event_count') != len(rows):
        issue('*', 'row_count_manifest_mismatch')
    if summary.get('events_requested') != len(rows):
        issue('*', 'row_count_summary_mismatch')
    if official is not None:
        expected_official = {k for k, r in official.items() if r['split'] == expected_split}
        observed = {r['event'] for r in rows}
        for missing in sorted(expected_official - observed): issue(missing, 'official_event_missing_from_run')
        for extra in sorted(observed - expected_official): issue(extra, 'event_not_in_official_split')
    counts = Counter(r['status'] for r in rows)
    for status, summary_key in [('ok','events_ok'),('excluded','events_excluded'),('error','events_failed')]:
        if counts[status] != summary.get(summary_key):
            issue('*', 'status_count_mismatch', f'{status}:{counts[status]} vs {summary.get(summary_key)}')
    for row in rows:
        event = row['event']
        if event in seen:
            issue(event, 'duplicate_event_summary'); continue
        seen.add(event)
        if row.get('record') != event.split('_', 1)[0]: issue(event, 'record_name_mismatch')
        if row['split'] != expected_split: issue(event, 'row_split_mismatch')
        label = row.get('final_decision','').strip().upper()
        if label not in {'TRUE','FALSE'}: issue(event, 'invalid_label', label)
        if official is not None:
            o = official.get(event)
            if o is None:
                issue(event, 'event_not_official')
            else:
                if o['record'] != row['record'] or o['split'] != expected_split:
                    issue(event, 'official_record_or_split_mismatch')
                if o['final_decision'].strip().upper() != label:
                    issue(event, 'label_mismatch_official')
        status = row['status']
        if status == 'ok':
            if str(row.get('ok','')).lower() != 'true': issue(event,'ok_flag_mismatch')
            rel = Path(row.get('npz',''))
            if len(rel.parts) != 2 or rel.parts[0] != 'events' or rel.name != event + '.npz':
                issue(event, 'unsafe_npz_path', str(rel)); continue
            path = folder / rel
            for p in verify_npz(path, row, expected_split): issue(event, p)
            good.append({'event':event, 'record':row['record'], 'split':expected_split,
                         'label':int(label=='TRUE'), 'path':path, 'mask':tuple(int(row[k]) for k in
                         ('ecg_ii_mask', 'ecg_v_mask', 'ppg_mask'))})
        elif status == 'excluded':
            if row.get('exclusion_reason','') != 'no_usable_fixed_ecg_ii_or_v':
                issue(event, 'unexpected_exclusion_reason', row.get('exclusion_reason',''))
            if int(row.get('ecg_ii_mask','0')) or int(row.get('ecg_v_mask','0')):
                issue(event, 'excluded_with_ecg_usable')
            if row.get('npz',''):
                issue(event, 'excluded_has_npz_ref')
        elif status == 'error':
            issue(event, 'preprocessing_error', row.get('error', ''))
        else:
            issue(event, 'invalid_status', status)

    declared = set(r['event'] + '.npz' for r in rows if r['status']=='ok')
    event_dir = folder / 'events'
    actual = set(f.name for f in event_dir.glob('*.npz')) if event_dir.is_dir() else set()
    for orphan in sorted(actual - declared): issue(orphan, 'unexpected_npz_file')
    result = {'run_folder': str(folder), 'source_run_id': summary.get('run_id'),
              'split': expected_split, 'preprocess_version':summary.get('version'),
              'events_total':len(rows), 'status_counts': dict(counts),
              'labels_eligible':dict(Counter('TRUE' if v['label'] else 'FALSE' for v in good)),
              'eligible_npz_count':len(good), 'issue_count':len(issues),
              'issues_by_code':dict(Counter(x['code'] for x in issues)),
              'manifest_sha256':digest(manifest_path),'event_csv_sha256':digest(summary_path)}
    return result, issues, good


def audit_both(train_run: Path, val_run: Path | None, official_events: Path | None):
    official = official_index(official_events) if official_events else None
    train_stats, errors, train = audit_run(train_run, 'train', official)
    stats = {'train':train_stats}
    val: list[dict] = []
    if val_run is not None:
        val_stats, val_errors, val = audit_run(val_run, 'val', official)
        stats['val'] = val_stats
        errors += val_errors
        train_records={x['record'] for x in train}
        val_records={x['record'] for x in val}
        for record in sorted(train_records & val_records):
            errors.append({'split':'both','event':'*','code':'train_val_record_leak','detail':record})
        train_events={x['event'] for x in train}
        for event in sorted(train_events & {x['event'] for x in val}):
            errors.append({'split':'both','event':event,'code':'train_val_event_leak','detail':''})
    stats['total_issues']=len(errors)
    stats['audit_status']='PASS' if not errors else 'FAIL'
    return stats,errors,train,val


def build_network():
    import torch
    from torch import nn
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(
                nn.Conv1d(1,16,kernel_size=15,stride=2,padding=7),nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(16,32,kernel_size=9,stride=2,padding=4),nn.ReLU(),
                nn.AdaptiveAvgPool1d(1))
        def forward(self, x):return self.net(x).flatten(1)
    class B0(nn.Module):
        def __init__(self):
            super().__init__()
            self.branches=nn.ModuleList([Branch() for _ in range(3)])
            self.head=nn.Sequential(nn.Linear(3*32+3,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
        def forward(self,x,mask):
            if x.ndim != 3 or x.shape[1:] != SHAPE:
                raise ValueError(f'input shape must be batch,3,2500; received {tuple(x.shape)}')
            feats=[self.branches[i](x[:,i:i+1,:])*mask[:,i:i+1] for i in range(3)]
            return self.head(torch.cat(feats+[mask],dim=1)).flatten()
    return B0()


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score, average_precision_score
    labels=np.asarray(labels, dtype=int);scores=np.asarray(scores,dtype=float)
    predictions=(scores>=.5).astype(int)
    tp=int(np.sum((labels==1)&(predictions==1)))
    tn=int(np.sum((labels==0)&(predictions==0)))
    fp=int(np.sum((labels==0)&(predictions==1)))
    fn=int(np.sum((labels==1)&(predictions==0)))
    div=lambda a,b:float(a/b) if b else None
    return {'n':int(len(labels)),'true_count':int(labels.sum()),'false_count':int((1-labels).sum()),
            'threshold':.5, 'tp':tp,'tn':tn,'fp':fp,'fn':fn,
            'sensitivity':div(tp,tp+fn),'specificity':div(tn,tn+fp),
            'precision':div(tp,tp+fp),'f1':div(2*tp,2*tp+fp+fn),
            'balanced_accuracy':(div(tp,tp+fn)+div(tn,tn+fp))/2 if tp+fn and tn+fp else None,
            'roc_auc':float(roc_auc_score(labels,scores)) if len(set(labels))==2 else None,
            'average_precision':float(average_precision_score(labels,scores)) if labels.sum()>0 else None}


def train_model(train: list[dict], val: list[dict], args, output: Path) -> dict:
    import torch
    from torch.utils.data import Dataset, DataLoader
    class NPZDataset(Dataset):
        def __init__(self, rows):self.rows=rows
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):
            row=self.rows[i]
            with np.load(row['path'],allow_pickle=False) as z:
                x=z['x'].astype(np.float32,copy=False)
                mask=z['mask'].astype(np.float32,copy=False)
            return torch.from_numpy(x.copy()), torch.from_numpy(mask.copy()), torch.tensor(float(row['label']),dtype=torch.float32)
    if not train or not val: raise ValueError('Both audited train and val sets must contain eligible NPZ')
    if len({r['label'] for r in train}) != 2 or len({r['label'] for r in val}) != 2:
        raise ValueError('Train and Validation must each include both classes')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA not available')
    model=build_network().to(device)
    weights={0:sum(r['label']==0 for r in train),1:sum(r['label']==1 for r in train)}
    pos_weight=weights[0]/weights[1]
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight,dtype=torch.float32,device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-3)
    loader=DataLoader(NPZDataset(train),batch_size=args.batch_size,shuffle=True,num_workers=0)
    vloader=DataLoader(NPZDataset(val),batch_size=args.batch_size,shuffle=False,num_workers=0)
    history=[];best=float('inf');best_epoch=0
    best_file=output/'best_model.pt'
    for ep in range(1,args.epochs+1):
        model.train();running=0;count=0
        for x,m,y in loader:
            x,m,y=x.to(device),m.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred=model(x,m);loss=loss_fn(pred,y)
            loss.backward();optimizer.step()
            running+=loss.item()*len(y);count+=len(y)
        model.eval();vrunning=0;vcount=0;scores=[];actual=[]
        with torch.no_grad():
            for x,m,y in vloader:
                x,m,y=x.to(device),m.to(device),y.to(device)
                logits=model(x,m);l=loss_fn(logits,y)
                vrunning+=l.item()*len(y);vcount+=len(y)
                scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                actual.extend(y.cpu().numpy().astype(int).tolist())
        val_loss=vrunning/vcount
        met=metrics(np.asarray(actual),np.asarray(scores))
        history.append({'epoch':ep,'train_weighted_bce':round(running/count,7),
                        'val_weighted_bce':round(val_loss,7),'val_roc_auc':met['roc_auc'],
                        'val_average_precision':met['average_precision']})
        print(f'[B0] epoch={ep}/{args.epochs} train_bce={running/count:.5f} val_bce={val_loss:.5f} val_auc={met["roc_auc"]:.4f}')
        if val_loss<best:
            best=val_loss;best_epoch=ep
            torch.save({'state_dict':model.state_dict(),'model_version':VERSION,'preprocess_version':PREPROCESS_VERSION,
                        'channels':CHANNELS,'input_shape':SHAPE,'best_epoch':ep,
                        'train_counts':weights,'pos_weight':pos_weight,'seed':args.seed},best_file)
    ckpt=torch.load(best_file,map_location=device,weights_only=True)
    model.load_state_dict(ckpt['state_dict']);model.eval()
    probs=[];ys=[]
    with torch.no_grad():
        for x,m,y in vloader:
            z=model(x.to(device),m.to(device))
            probs.extend(torch.sigmoid(z).cpu().numpy().tolist())
            ys.extend(y.numpy().astype(int).tolist())
    val_metrics=metrics(np.asarray(ys),np.asarray(probs))
    write_csv(output/'epoch_history.csv',history,['epoch','train_weighted_bce','val_weighted_bce','val_roc_auc','val_average_precision'])
    preds=[{'event':row['event'],'record':row['record'],'label':row['label'],
            'score_true':round(p,8),'pred_0p5':int(p>=.5)} for row,p in zip(val,probs)]
    write_csv(output/'validation_predictions.csv',preds,['event','record','label','score_true','pred_0p5'])
    return {'status':'trained','version':VERSION,'device':str(device),'epochs_requested':args.epochs,
            'best_epoch':best_epoch,'best_validation_weighted_bce':best,
            'pos_weight_train_only':pos_weight,'train_count':len(train),'val_count':len(val),
            'train_labels':{'true':weights[1],'false':weights[0]},
            'validation_metrics_development_only':val_metrics,
            'validation_warning':'Validation used for checkpoint selection, not an independent final test. Test split untouched.',
            'checkpoint_sha256':digest(best_file),
            'torch_version':torch.__version__,'seed':args.seed,'batch_size':args.batch_size,
            'learning_rate':args.lr,'model_output_note':'Sigmoid score from weighted BCE; NOT a calibrated VT probability.'}


def main() -> int:
    p=argparse.ArgumentParser(description='VTaC B0 1D-CNN audit and Train/Val-only development (no test)')
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('audit','train'):
        x=sub.add_parser(mode)
        x.add_argument('--train-run',type=Path,required=True)
        x.add_argument('--val-run',type=Path,required=(mode=='train'))
        x.add_argument('--official-events',type=Path,required=True,
                       help='vtac_events.csv from dataset audit, with official train/val/test split and final_decision')
        x.add_argument('--out',type=Path,required=True)
        if mode=='train':
            x.add_argument('--epochs',type=int,default=12)
            x.add_argument('--batch-size',type=int,default=32)
            x.add_argument('--lr',type=float,default=1e-3)
            x.add_argument('--seed',type=int,default=42)
            x.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=p.parse_args()
    if args.mode=='train' and (args.epochs<=0 or args.batch_size<=0 or not 0<args.lr<1):
        p.error('epochs, batch-size must be positive; lr must be between 0 and 1')
    try:
        stats,issues,train,val=audit_both(args.train_run,args.val_run,args.official_events)
        target=new_output(args.out)
        stats.update({'model_script_version':VERSION,'mode':args.mode,'audit_run_id':target.name,'timestamp_utc':utc_now(),
                      'code_sha256':digest(Path(__file__).resolve()),
                      'official_events_sha256':digest(args.official_events.expanduser().resolve())})
        (target/'audit_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
        write_csv(target/'audit_issues.csv',issues,['split','event','code','detail'])
        if issues:
            print(f'[AUDIT] FAIL {len(issues)} issues, see: {target}',file=sys.stderr)
            return 2
        print(f'[AUDIT] PASS train={len(train)} val={len(val)} output={target}')
        if args.mode=='train':
            result=train_model(train,val,args,target)
            result['train_run_id']=stats['train']['source_run_id']
            result['val_run_id']=stats['val']['source_run_id']
            result['audit_summary_sha256']=digest(target/'audit_summary.json')
            (target/'training_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print('[MODEL] development metrics saved:',target/'training_summary.json')
        return 0
    except (ValueError,FileNotFoundError,OSError) as e:
        print('[B0 ERROR]',e,file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
