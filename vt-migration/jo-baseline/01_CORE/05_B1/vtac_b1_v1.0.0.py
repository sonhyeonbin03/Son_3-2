#!/usr/bin/env python3
"""VTaC B1-A quality-feature fusion 1D CNN, development Train/Val only.

Reads B0 v1.0.0 trusted audit from --b0-script, and v1.0.2 channel metrics.
Training quality scaler fitted exclusively on eligible Train channel values.
No Test data is read; Validation is used for checkpoint selection only.

Usage:
 python vtac_b1_v1.0.0.py audit --b0-script ... --train-run ... --val-run ... --official-events ... --out ...
 python vtac_b1_v1.0.0.py train --b0-script ... --train-run ... --val-run ... --official-events ... --out ... --seeds 42,52,62 --epochs 24
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, random, sys, uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

VERSION='1.0.0'
B0_SHA256='087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc'
CHANNELS=('II','V','PLETH')
FEATURES=('finite_fraction','max_missing_run_s','max_flatline_run_s','outlier_fraction','clip_fraction')
MASK_FIELDS=('ecg_ii_mask','ecg_v_mask','ppg_mask')
SHAPE=(3,2500)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def stamp():return datetime.now(timezone.utc).isoformat()

def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save_csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def save_json(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def open_b0(path):
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(path)
    actual=sha256(path)
    if actual!=B0_SHA256:raise ValueError(f'B0 script SHA256 mismatch: {actual}, expected: {B0_SHA256}')
    spec=importlib.util.spec_from_file_location('vtac_b0_reference_100',str(path))
    if spec is None or spec.loader is None: raise ValueError('Cannot import B0 reference script')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    if mod.VERSION!='1.0.0' or tuple(mod.CHANNELS)!=CHANNELS:raise ValueError('Wrong B0 reference API')
    return mod

def quality_audit(run_folder,items,expected_split):
    """No silent metric misjoin, including excluded records. Return raw eligible Q arrays."""
    summary=read_csv(Path(run_folder)/'preprocess_event_summary.csv')
    expected={r['event']:r for r in summary}
    if len(expected)!=len(summary):raise ValueError('Repeated event IDs in event summary')
    if any(r.get('split')!=expected_split for r in summary):raise ValueError('Quality source split mismatch')
    quality_path=Path(run_folder)/'preprocess_channel_metrics.csv'
    if not quality_path.is_file():raise FileNotFoundError(quality_path)
    quality=read_csv(quality_path)
    idx={}
    for row in quality:
        event=row.get('event','');channel=row.get('target_channel','')
        if event not in expected:raise ValueError(f'Unexpected quality event {event}')
        if channel not in CHANNELS:raise ValueError(f'Unexpected target channel {channel} ({event})')
        key=(event,channel)
        if key in idx:raise ValueError(f'Duplicate quality key: {key}')
        idx[key]=row
    expected_keys={(event,ch) for event in expected for ch in CHANNELS}
    if set(idx)!=expected_keys:
        missing=sorted(expected_keys-set(idx));excess=sorted(set(idx)-expected_keys)
        raise ValueError(f'Channel metrics coverage mismatch missing={missing[:3]}, excess={excess[:3]}')
    for event,ev in expected.items():
        for ci,ch in enumerate(CHANNELS):
            qrow=idx[event,ch]
            try:
                present=int(qrow['mask']);ref=int(ev[MASK_FIELDS[ci]])
            except (KeyError,TypeError,ValueError) as e:raise ValueError(f'Invalid quality mask {event}/{ch}: {e}') from e
            if present not in (0,1) or present!=ref:raise ValueError(f'Quality mask mismatch {event}/{ch}: {present}!={ref}')
            if present:
                for feature in FEATURES:
                    try:v=float(qrow[feature])
                    except (KeyError,TypeError,ValueError) as e:raise ValueError(f'Invalid quality value {event}/{ch}/{feature}: {e}') from e
                    if not np.isfinite(v):raise ValueError(f'Nonfinite quality value {event}/{ch}/{feature}')
                    if (feature.endswith('fraction') and not (0<=v<=1)) or (feature.endswith('_s') and not (0<=v<=10.0001)):
                        raise ValueError(f'Out-of-domain quality value {event}/{ch}/{feature}={v}')
    good=[]
    for row in items:
        event=row['event'];q=np.zeros((3,len(FEATURES)),dtype=np.float32)
        if expected[event]['status']!='ok':raise ValueError('Eligible event unexpectedly excluded')
        for ci,ch in enumerate(CHANNELS):
            if int(expected[event][MASK_FIELDS[ci]]):
                q[ci,:]=[float(idx[event,ch][feature]) for feature in FEATURES]
        m=np.asarray(row['mask'],dtype=np.float32)
        if not np.array_equal(m,np.asarray([int(expected[event][k]) for k in MASK_FIELDS],dtype=np.float32)):
            raise ValueError(f'Audited eligible mask changed: {event}')
        good.append({**row,'quality_raw':q})
    return good,{'split':expected_split,'quality_file_sha256':sha256(quality_path),'metric_rows':len(quality),
                 'audited_events':len(expected),'eligible_events':len(good),'feature_names':list(FEATURES)}

def fit_train_scaler(train):
    """Per-channel Train-only winsorization (1st/99th pct) + z-score; no Validation fit."""
    if not train:raise ValueError('Empty Train')
    params=[]
    for ci in range(3):
        selected=[r['quality_raw'][ci] for r in train if r['mask'][ci]]
        if not selected:raise ValueError(f'No Train values for {CHANNELS[ci]}')
        arr=np.stack(selected).astype(float)
        entries=[]
        for fi,feature in enumerate(FEATURES):
            lo=float(np.quantile(arr[:,fi],.01));hi=float(np.quantile(arr[:,fi],.99))
            v=np.clip(arr[:,fi],lo,hi)
            mean=float(np.mean(v));std=float(np.std(v))
            if std<1e-6:std=1.0
            entries.append({'feature':feature,'low_train_p01':lo,'high_train_p99':hi,'mean_train':mean,'std_train':std})
        params.append(entries)
    return {'version':VERSION,'fit_split':'train','channels':list(CHANNELS),'features':list(FEATURES),
            'parameters':params,'standardized_clip':8.0,'mask_zero_policy':'all_quality_features_zero_after_scaling',
            'note':'Statistics fit solely on eligible Train channels (mask=1).'}

def apply_scaler(quality_raw,mask,scaler):
    q=np.asarray(quality_raw,dtype=np.float32);mask=np.asarray(mask,dtype=np.float32)
    if q.shape!=(3,len(FEATURES)) or mask.shape!=(3,):raise ValueError('Bad quality/mask shape')
    out=np.zeros_like(q,dtype=np.float32)
    for ci in range(3):
        if mask[ci]:
            for fi,par in enumerate(scaler['parameters'][ci]):
                v=np.clip(float(q[ci,fi]),par['low_train_p01'],par['high_train_p99'])
                out[ci,fi]=np.float32(np.clip((v-par['mean_train'])/par['std_train'],-8,8))
    if not np.all(np.isfinite(out)):raise ValueError('Scaled quality contains nonfinite values')
    return out

def add_scaled(items,scaler,quality_mode):
    if quality_mode not in ('full','zero'):raise ValueError(quality_mode)
    out=[]
    for row in items:
        q=apply_scaler(row['quality_raw'],row['mask'],scaler)
        if quality_mode=='zero':q=np.zeros_like(q)
        out.append({**row,'quality':q})
    return out

def build_network():
    import torch
    from torch import nn
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Conv1d(1,16,kernel_size=15,stride=2,padding=7),nn.ReLU(),
                                   nn.MaxPool1d(kernel_size=2),nn.Conv1d(16,32,kernel_size=9,stride=2,padding=4),
                                   nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        def forward(self,x):return self.net(x).flatten(1)
    class B1(nn.Module):
        def __init__(self):
            super().__init__()
            self.branches=nn.ModuleList([Branch() for _ in range(3)])
            self.head=nn.Sequential(nn.Linear(3*32+3+3*len(FEATURES),64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
        def forward(self,x,mask,quality):
            if x.ndim!=3 or tuple(x.shape[1:])!=SHAPE:raise ValueError('Waveform must have shape (batch,3,2500)')
            if mask.ndim!=2 or tuple(mask.shape[1:])!=(3,):raise ValueError('Mask must have shape (batch,3)')
            if quality.ndim!=3 or tuple(quality.shape[1:])!=(3,len(FEATURES)):raise ValueError('Quality must have shape (batch,3,5)')
            feats=[self.branches[i](x[:,i:i+1,:])*mask[:,i:i+1] for i in range(3)]
            q=(quality*mask.unsqueeze(2)).flatten(1)
            return self.head(torch.cat(feats+[mask,q],dim=1)).flatten()
    return B1()

def train_seed(b0,train,val,seed,epochs,batch_size,lr,device,run,quality_mode,scaler):
    import torch
    from torch.utils.data import Dataset,DataLoader
    class D(Dataset):
        def __init__(self,rows):self.rows=rows
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):
            r=self.rows[i]
            with np.load(r['path'],allow_pickle=False) as z:
                x=z['x'].astype(np.float32,copy=False).copy();m=z['mask'].astype(np.float32,copy=False).copy()
            return torch.from_numpy(x),torch.from_numpy(m),torch.from_numpy(r['quality'].copy()),torch.tensor(float(r['label']),dtype=torch.float32)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=build_network().to(device)
    counts={0:sum(r['label']==0 for r in train),1:sum(r['label']==1 for r in train)}
    w=counts[0]/counts[1]
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w,dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-3)
    loader=DataLoader(D(train),batch_size=batch_size,shuffle=True,num_workers=0)
    vloader=DataLoader(D(val),batch_size=batch_size,shuffle=False,num_workers=0)
    best=float('inf');best_epoch=0;history=[];ckpath=run/'best_model.pt'
    for epoch in range(1,epochs+1):
        model.train();tl=0.;n=0
        for x,m,q,y in loader:
            x,m,q,y=[a.to(device) for a in (x,m,q,y)]
            opt.zero_grad(set_to_none=True);logit=model(x,m,q);l=loss_fn(logit,y);l.backward();opt.step()
            tl+=l.item()*len(y);n+=len(y)
        model.eval();vl=0.;vn=0;probs=[];ys=[]
        with torch.no_grad():
            for x,m,q,y in vloader:
                x,m,q,y=[a.to(device) for a in (x,m,q,y)]
                logit=model(x,m,q);l=loss_fn(logit,y)
                vl+=l.item()*len(y);vn+=len(y)
                probs.extend(torch.sigmoid(logit).cpu().numpy().tolist())
                ys.extend(y.cpu().numpy().astype(int).tolist())
        vloss=vl/vn;met=b0.metrics(np.asarray(ys),np.asarray(probs))
        history.append({'epoch':epoch,'train_weighted_bce':round(tl/n,7),'val_weighted_bce':round(vloss,7),
                        'val_roc_auc':met['roc_auc'],'val_average_precision':met['average_precision']})
        print(f'[B1 seed={seed}] {epoch}/{epochs} train_BCE={tl/n:.5f} val_BCE={vloss:.5f} AUC={met["roc_auc"]:.4f}',flush=True)
        if vloss<best:
            best=vloss;best_epoch=epoch
            torch.save({'state_dict':model.state_dict(),'model_version':VERSION,'b0_reference_sha256':B0_SHA256,
                        'channels':CHANNELS,'features':FEATURES,'quality_mode':quality_mode,'best_epoch':epoch,
                        'seed':seed,'pos_weight':w,'scaler_sha256':sha256(run.parent/'quality_scaler.json')},ckpath)
    ck=torch.load(ckpath,map_location=device,weights_only=True)
    model.load_state_dict(ck['state_dict']);model.eval();scores=[];labels=[]
    with torch.no_grad():
        for x,m,q,y in vloader:
            output=model(x.to(device),m.to(device),q.to(device))
            scores.extend(torch.sigmoid(output).cpu().numpy().tolist());labels.extend(y.numpy().astype(int).tolist())
    metrics=b0.metrics(np.asarray(labels),np.asarray(scores))
    preds=[{'event':r['event'],'record':r['record'],'label':r['label'],'score_true':round(float(score),8),
            'pred_0p5':int(score>=.5)} for r,score in zip(val,scores)]
    save_csv(run/'validation_predictions.csv',preds,['event','record','label','score_true','pred_0p5'])
    save_csv(run/'epoch_history.csv',history,['epoch','train_weighted_bce','val_weighted_bce','val_roc_auc','val_average_precision'])
    summary={'status':'trained','version':VERSION,'seed':seed,'best_epoch':best_epoch,'best_validation_weighted_bce':best,
             'model_sha256':sha256(ckpath),'train_count':len(train),'val_count':len(val),'quality_mode':quality_mode,
             'batch_size':batch_size,'learning_rate':lr,'epochs_requested':epochs,'pos_weight_train_only':w,
             'validation_metrics_development_only':metrics,'warning':'Validation used to select checkpoint. Test untouched. Scores not calibrated.'}
    save_json(run/'training_summary.json',summary)
    return summary

def aggregate(seed_summaries,pred_csvs,root):
    if not seed_summaries:return
    sorted_seeds=sorted(seed_summaries)
    per=[];joint={}
    for seed in sorted_seeds:
        t=seed_summaries[seed];met=t['validation_metrics_development_only']
        per.append({'seed':seed,'best_epoch':t['best_epoch'],'best_validation_weighted_bce':t['best_validation_weighted_bce'],
                    **{key:met[key] for key in ['roc_auc','average_precision','f1','sensitivity','specificity','balanced_accuracy','precision','tp','tn','fp','fn']},
                    'model_sha256':t['model_sha256']})
        rows=read_csv(pred_csvs[seed]);assert len(rows)==490
        for r in rows:
            e=r['event'];key=(r['record'],int(r['label']));s=float(r['score_true'])
            if e not in joint:joint[e]={'key':key,'scores':[]}
            if joint[e]['key']!=key:raise ValueError(f'Contradictory labels between seeds {e}')
            joint[e]['scores'].append(s)
    if len(joint)!=490 or any(len(r['scores'])!=len(sorted_seeds) for r in joint.values()):raise ValueError('Inconsistent event sets across B1 seeds')
    predictions=[]
    for e,info in sorted(joint.items()):
        vals=np.asarray(info['scores']);label=info['key'][1];votes=int(np.sum(vals>=.5))
        wrong=(len(vals)-votes) if label else votes
        predictions.append({'event':e,'record':info['key'][0],'label':label,'score_mean':float(vals.mean()),
                            'score_sd':float(vals.std(ddof=1)) if len(vals)>1 else 0.,
                            'score_min':float(vals.min()),'score_max':float(vals.max()),'positive_votes':votes,
                            'prediction_disagreement':int(0<votes<len(vals)),'wrong_votes':wrong,
                            'fn_votes':wrong if label else 0,'fp_votes':wrong if not label else 0})
    save_csv(root/'per_seed_metrics.csv',per,list(per[0]))
    save_csv(root/'prediction_stability.csv',predictions,list(predictions[0]))
    nums=['roc_auc','average_precision','f1','sensitivity','specificity','balanced_accuracy','precision','fp','fn','best_epoch']
    summary={'status':'completed','version':VERSION,'seed_count':len(sorted_seeds),'seeds':sorted_seeds,
             'metrics':{key:{'mean':float(np.mean([r[key] for r in per])),
                             'sd_sample':float(np.std([r[key] for r in per],ddof=1)) if len(per)>1 else 0.} for key in nums},
             'discordant_events':sum(r['prediction_disagreement'] for r in predictions),
             'actual_vt_missed_by_all_seeds':sum(r['fn_votes']==len(sorted_seeds) for r in predictions),
             'actual_vt_missed_in_any_seed':sum(r['fn_votes']>0 for r in predictions),
             'false_alerts_flagged_by_all_seeds':sum(r['fp_votes']==len(sorted_seeds) for r in predictions),
             'warning':'Development Validation only; scores are not calibrated; Test untouched.'}
    save_json(root/'stability_summary.json',summary)
    return summary

def main(argv=None):
    p=argparse.ArgumentParser(description='VTaC B1-A quality fusion Train/Validation development')
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ['audit','train']:
        q=sub.add_parser(mode)
        for name in ('b0-script','train-run','val-run','official-events','out'):
            q.add_argument('--'+name,type=Path,required=True)
        if mode=='train':
            q.add_argument('--seeds',default='42,52,62')
            q.add_argument('--epochs',type=int,default=24)
            q.add_argument('--batch-size',type=int,default=32)
            q.add_argument('--lr',type=float,default=.001)
            q.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
            q.add_argument('--quality-mode',choices=['full','zero'],default='full')
    args=p.parse_args(argv)
    if args.mode=='train':
        seeds=[int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if not seeds or len(set(seeds))!=len(seeds) or any(x<0 for x in seeds) or args.epochs<=0 or args.batch_size<=0 or not (0<args.lr<1):
            p.error('Invalid seeds/epochs/batch-size/lr')
    try:
        b0=open_b0(args.b0_script)
        summary,issues,train,val=b0.audit_both(args.train_run,args.val_run,args.official_events)
        if issues:raise ValueError(f'B0 NPZ/official audit failed: {len(issues)} issues, first {issues[:3]}')
        train,train_q=quality_audit(args.train_run,train,'train')
        val,val_q=quality_audit(args.val_run,val,'val')
        if len(train)!=4006 or len(val)!=490:raise ValueError(f'Unexpected cohort sizes: {len(train)} train, {len(val)} val')
        if {r['label'] for r in train}!={0,1} or {r['label'] for r in val}!={0,1}:raise ValueError('Both splits need both labels')
        scaler=fit_train_scaler(train)
        outroot=args.out.expanduser().resolve();outroot.mkdir(parents=True,exist_ok=True)
        name=datetime.now(timezone.utc).strftime('b1_%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8]
        run=outroot/name;run.mkdir(exist_ok=False)
        save_json(run/'quality_scaler.json',scaler)
        audit={'status':'PASS','train_count':len(train),'val_count':len(val),'preprocess_train_id':summary['train']['source_run_id'],
               'preprocess_val_id':summary['val']['source_run_id'],'official_events_sha256':sha256(args.official_events),
               'b0_code_sha256':B0_SHA256,'b1_code_sha256':sha256(Path(__file__).resolve()),
               'train_quality':train_q,'val_quality':val_q,'scaler_sha256':sha256(run/'quality_scaler.json'),
               'quality_features':list(FEATURES),'timestamp_utc':stamp(),'test_used':False}
        save_json(run/'quality_audit_summary.json',audit)
        print(f'[B1 AUDIT] PASS train={len(train)} val={len(val)} output={run}',flush=True)
        if args.mode=='audit':return 0
        import torch
        device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
        if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        train=add_scaled(train,scaler,args.quality_mode);val=add_scaled(val,scaler,args.quality_mode)
        manifest={'status':'running','b1_code_sha256':audit['b1_code_sha256'],'b0_code_sha256':B0_SHA256,
                  'official_events_sha256':audit['official_events_sha256'],'train_quality_sha256':train_q['quality_file_sha256'],
                  'val_quality_sha256':val_q['quality_file_sha256'],'scaler_sha256':audit['scaler_sha256'],
                  'train_run_id':audit['preprocess_train_id'],'val_run_id':audit['preprocess_val_id'],
                  'quality_mode':args.quality_mode,'seeds':seeds,'epochs':args.epochs,'batch_size':args.batch_size,
                  'learning_rate':args.lr,'device':str(device),'completed':{},'failures':[],
                  'warning':'Development Validation only; Test untouched. Clinical probabilities not calibrated.'}
        save_json(run/'run_manifest.json',manifest)
        summaries={};preds={}
        for seed in seeds:
            child=run/('seed_'+str(seed));child.mkdir(exist_ok=False)
            try:
                s=train_seed(b0,train,val,seed,args.epochs,args.batch_size,args.lr,device,child,args.quality_mode,scaler)
                summaries[seed]=s;preds[seed]=child/'validation_predictions.csv'
                manifest['completed'][str(seed)]={'checkpoint_sha256':s['model_sha256'],'best_epoch':s['best_epoch'],
                                                   'summary_sha256':sha256(child/'training_summary.json'),
                                                   'predictions_sha256':sha256(preds[seed])}
            except Exception as ex:
                manifest['failures'].append({'seed':seed,'error':repr(ex)});save_json(run/'run_manifest.json',manifest)
                raise
            save_json(run/'run_manifest.json',manifest)
        a=aggregate(summaries,preds,run)
        manifest['status']='trained_all_seeds';manifest['created_at_utc']=stamp()
        save_json(run/'run_manifest.json',manifest)
        print('[B1] completed:',run,'mean_auc=',a['metrics']['roc_auc']['mean'])
        return 0
    except (ValueError,RuntimeError,FileNotFoundError,OSError,ImportError,AssertionError) as ex:
        print('[B1 ERROR]',type(ex).__name__,str(ex),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
