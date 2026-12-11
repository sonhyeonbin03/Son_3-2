#!/usr/bin/env python3
"""Exploratory matched-sensitivity comparison of three-seed MEAN scores.

Input: three prediction_stability.csv files from B0, B1-zero, B1-full.
NO Test data; thresholds are selected and assessed on the SAME development Validation cohort.
This is a retrospective operating-point study, NOT independent validation or clinical calibration.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

VERSION="0.1.0"
MODELS=("B0","B1-zero","B1-full")
REQUIRED={"event","record","label","score_mean","positive_votes"}

def digest(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return h.hexdigest()

def load(path:Path)->dict:
    with path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    if not rows or not REQUIRED.issubset(rows[0]): raise ValueError(f"Input columns missing or file empty: {path}")
    result={}
    for row in rows:
        e=row["event"]
        if e in result:raise ValueError(f"duplicate event: {e}")
        lab=int(row["label"]);score=float(row["score_mean"]);votes=int(row["positive_votes"])
        if lab not in (0,1) or not math.isfinite(score) or not (0<=score<=1) or not (0<=votes<=3):
            raise ValueError(f"invalid label/score/votes: {e}")
        if row['record'] != e.split('_')[0]: raise ValueError(f"record mismatch: {e}")
        result[e]={'event':e,'record':row['record'],'label':lab,'score_mean':score,'positive_votes':votes}
    return result

def check_cohorts(groups:dict):
    reference=groups[MODELS[0]]
    if len(reference)!=490 or sum(x['label'] for x in reference.values())!=140:raise ValueError("Expected eligible Validation 490; 140 TRUE")
    for key,data in groups.items():
        if set(data)!=set(reference): raise ValueError(f"Event set mismatch: {key}")
        for e,ref in reference.items():
            if data[e]['label']!=ref['label'] or data[e]['record']!=ref['record']:
                raise ValueError(f"Label or record mismatch: {key} {e}")

def evaluate(rows:dict,threshold:float,goal:float)->tuple[dict,list]:
    ordered=[rows[e] for e in sorted(rows)]
    y=np.asarray([r['label'] for r in ordered],dtype=int)
    scores=np.asarray([r['score_mean'] for r in ordered],dtype=float)
    pred=scores>=threshold
    tp=int(np.sum(pred&(y==1)));fn=int(np.sum((~pred)&(y==1)))
    fp=int(np.sum(pred&(y==0)));tn=int(np.sum((~pred)&(y==0)))
    result={'target_sensitivity':goal,'threshold':float(threshold),'tp':tp,'fn':fn,'fp':fp,'tn':tn,
            'sensitivity':tp/(tp+fn) if tp+fn else None,'specificity':tn/(tn+fp) if tn+fp else None,'false_positive_rate':fp/(fp+tn) if fp+tn else None,
            'precision':tp/(tp+fp) if tp+fp else None,'n':len(y)}
    return result,[{'event':r['event'],'record':r['record'],'label':r['label'],
                    'score_mean':r['score_mean'],'prediction':int(p)} for r,p in zip(ordered,pred)]

def threshold_for_sensitivity(rows:dict,target:float):
    if not 0<target<=1:raise ValueError('Target sensitivity must be in (0,1]')
    pos=np.asarray(sorted((r['score_mean'] for r in rows.values() if r['label']==1),reverse=True))
    if not len(pos):raise ValueError('No positive cases')
    # Highest threshold that reaches the required number of true positives; tie-safe (>=).
    required=math.ceil(target*len(pos)-1e-12)
    return float(pos[required-1])

def save_csv(path:Path,rows:list[dict],columns:list[str]):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

def run(paths:dict,out:Path,targets:list[float]):
    groups={name:load(paths[name]) for name in MODELS}
    check_cohorts(groups)
    out.mkdir(parents=True,exist_ok=False)
    from sklearn.metrics import roc_auc_score, average_precision_score
    rank=[]
    for name in MODELS:
        ordered=[groups[name][e] for e in sorted(groups[name])]
        y=np.asarray([r['label'] for r in ordered],dtype=int)
        sc=np.asarray([r['score_mean'] for r in ordered],dtype=float)
        rank.append({'model':name,'score_type':'3seed_score_mean',
                     'ensemble_roc_auc':float(roc_auc_score(y,sc)),
                     'ensemble_average_precision':float(average_precision_score(y,sc)),
                     'n':len(ordered)})
    save_csv(out/'ensemble_rank_metrics.csv',rank,['model','score_type','ensemble_roc_auc','ensemble_average_precision','n'])
    lines=[];events=[];matched={}
    for t in targets:
        for name in MODELS:
            cutoff=threshold_for_sensitivity(groups[name],t)
            result,pred=evaluate(groups[name],cutoff,t)
            result.update({'model':name,'score_type':'3seed_score_mean','selection_split':'val','evaluation_split':'same_val'})
            lines.append(result)
            events.extend([{'model':name,'target_sensitivity':t,'threshold':cutoff,**row} for row in pred])
        subset=[v for v in lines if v['target_sensitivity']==t]
        matched[str(t)]={v['model']:{'fp':v['fp'],'fn':v['fn'],'threshold':v['threshold']} for v in subset}
    save_csv(out/'operating_points.csv',lines,['model','target_sensitivity','threshold','tp','fn','fp','tn','sensitivity','specificity','false_positive_rate','precision','n','score_type','selection_split','evaluation_split'])
    save_csv(out/'matched_predictions.csv',events,['model','target_sensitivity','threshold','event','record','label','score_mean','prediction'])
    summary={'version':VERSION,'status':'completed_exploratory','cohort':'development_Validation','n':490,'positive':140,'negative':350,
             'score':'3-seed mean sigmoid score; not clinically calibrated','targets':targets,'matched':matched,'ensemble_rank_metrics':rank,
             'input_sha256':{k:digest(paths[k]) for k in MODELS},
             'warning':'Thresholds were FIT and EVALUATED on the SAME Validation cohort; estimates are optimistic and not independent. No Test data used.',
             'single_seed_thresholds_available':False,'created_utc':datetime.now(timezone.utc).isoformat()}
    (out/'operating_point_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['b0','b1-zero','b1-full']:
        p.add_argument('--'+flag,required=True,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--targets',default='0.90,0.95,0.98,1.00')
    a=p.parse_args();targets=[float(t.strip()) for t in a.targets.split(',')]
    if len(set(targets))!=len(targets) or targets!=sorted(targets):p.error('Targets must be unique ascending')
    r=run({'B0':a.b0,'B1-zero':a.b1_zero,'B1-full':a.b1_full},a.out,targets)
    print('[MATCHED-SENSITIVITY] COMPLETED (EXPLORATORY ONLY)',r['matched'])
if __name__=='__main__':main()
