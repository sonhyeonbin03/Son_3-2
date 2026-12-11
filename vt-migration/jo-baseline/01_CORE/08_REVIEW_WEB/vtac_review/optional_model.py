"""Optional single-event exploratory inference with hashes of the finalized B1 3-seed model.

Never writes official predictions. Disabled unless *all* locked checkpoints and scaler are present.
Temporal occlusion is a perturbation experiment, NOT clinical explanation or real sensor failure.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

EXPECTED_B1='8ea5a0ee5b3b451459ee3aefbff06338a353d13249b8d8a116f4c8a84b03bce4'
EXPECTED_SCALER='a28801642ee30e985d4701ece5ab563e2df2553f66d891d6082fc3e942c4cc46'
EXPECTED_CKPT={42:'3b71e42747d834989e8141d17b05a01e8f738702658156c9588a9c9958bec10c',
               52:'6eab1649467ff358b089a719f4c02813750a3e2c1e14cb495db15a5a2dc80236',
               62:'8815d21cb31ee13ba6e87d8daf3966188943290ae3c560156d8b7f3d9a9eb744'}
CHANNELS=('II','V','PLETH')
FEATURES=('finite_fraction','max_missing_run_s','max_flatline_run_s','outlier_fraction','clip_fraction')


def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1048576),b''):h.update(c)
    return h.hexdigest()


def default_calibration_root():
    import os
    return Path(os.environ.get('VTAC_CALIBRATION_ROOT',str(Path.home()/'Downloads'/'vtac_b2_policy_output'/'calibration_seed2026_v0.1.0')))


def verify_model_files(calibration_root:Path, ref_code:Path):
    root=Path(calibration_root).expanduser()
    if digest(ref_code)!=EXPECTED_B1:raise ValueError('원본 B1 코드 SHA256 불일치')
    if not root.is_dir():raise FileNotFoundError('보정 실행 폴더가 없습니다')
    sc=root/'quality_scaler.json'
    if not sc.is_file() or digest(sc)!=EXPECTED_SCALER:raise ValueError('동결 품질 스케일러 SHA256 불일치')
    for seed,expected in EXPECTED_CKPT.items():
        p=root/f'seed_{seed}'/'best_model.pt'
        if not p.is_file() or digest(p)!=expected:
            raise ValueError(f'동결 모델 seed={seed} 체크포인트 누락 또는 해시 불일치')
    return sc


class FrozenModel:
    def __init__(self,calibration_root:Path,reference_code:Path):
        import torch
        self.calibration_root=Path(calibration_root).expanduser()
        scaler_path=verify_model_files(self.calibration_root,Path(reference_code))
        self.scaler=json.loads(scaler_path.read_text('utf-8-sig'))
        spec=importlib.util.spec_from_file_location('vtac_frozen_b1_reference',reference_code)
        if spec is None or spec.loader is None:raise RuntimeError('B1 참조 코드 로드 실패')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.mod=mod
        self.models=[]
        for seed in (42,52,62):
            ck=torch.load(self.calibration_root/f'seed_{seed}'/'best_model.pt',map_location='cpu',weights_only=True)
            if int(ck['seed'])!=seed or ck.get('scaler_sha256')!=EXPECTED_SCALER or ck.get('quality_mode')!='full':
                raise ValueError('체크포인트 내 학습 정보 불일치')
            model=mod.build_network();model.load_state_dict(ck['state_dict']);model.eval();self.models.append(model)
        self.torch=torch
        self._quality_cache=None

    def _raw_quality(self,test_root:Path,event:str,mask:np.ndarray)->np.ndarray:
        import pandas as pd
        test_root=Path(test_root)
        quality_file=test_root/'preprocess_channel_metrics.csv'
        if not quality_file.is_file():raise FileNotFoundError('preprocess_channel_metrics.csv 필요')
        if self._quality_cache is None or self._quality_cache[0]!=str(test_root):
            raw=pd.read_csv(quality_file,dtype={'event':str})
            if raw.duplicated(['event','target_channel']).any():raise ValueError('품질 데이터 중복')
            self._quality_cache=(str(test_root),raw.set_index(['event','target_channel']))
        df=self._quality_cache[1]
        q=np.zeros((3,5),np.float32)
        for ci,ch in enumerate(CHANNELS):
            if (event,ch) not in df.index:raise ValueError('품질 데이터 누락')
            v=df.loc[event,ch]
            if int(v['mask'])!=int(mask[ci]):raise ValueError('품질 채널 마스크 불일치')
            if mask[ci]:
                row=np.array([float(v[k]) for k in FEATURES],np.float32)
                if not np.isfinite(row).all():raise ValueError('비정상 품질 지표')
                q[ci,:]=row
        return self.mod.apply_scaler(q,mask,self.scaler)

    def _scores(self,x:np.ndarray,mask:np.ndarray,quality:np.ndarray,batch:int=32)->np.ndarray:
        torch=self.torch
        n=len(x);scores=[]
        with torch.no_grad():
            for model in self.models:
                parts=[]
                for i in range(0,n,batch):
                    xx=torch.from_numpy(x[i:i+batch].copy().astype(np.float32))
                    mm=torch.from_numpy(mask[i:i+batch].copy().astype(np.float32))
                    qq=torch.from_numpy(quality[i:i+batch].copy().astype(np.float32))
                    parts.append(torch.sigmoid(model(xx,mm,qq)).numpy())
                scores.append(np.concatenate(parts))
        return np.mean(np.stack(scores),axis=0)

    def analyze_event(self,w,test_root:Path,reference_score:float)->dict:
        """Cross-check baseline against frozen official result BEFORE any exploratory inference."""
        q=self._raw_quality(Path(test_root),w.event,w.mask)
        baseline=float(self._scores(w.x[None],w.mask[None],q[None])[0])
        if abs(baseline-reference_score)>2e-3:
            raise ValueError(f'동결 모델 재현 실패: 현재={baseline:.6f}, 공식={reference_score:.6f}')
        return {'score':baseline,'quality':q}

    def condition_scores(self,w,q,reference_score:float):
        conditions=[('전체 신호',()),('PPG 제외',(2,)),('ECG II 제외',(0,)),('ECG V 제외',(1,)),
                    ('ECG II + PPG 제외',(0,2)),('ECG V + PPG 제외',(1,2))]
        names=[];xs=[];ms=[];qs=[];status=[]
        for name,drops in conditions:
            if drops and any(not w.mask[k] for k in drops):continue
            mask=w.mask.copy();wave=w.x.copy();qual=q.copy()
            for k in drops:mask[k]=0;wave[k]=0;qual[k,:]=0
            if not mask[:2].any():
                status.append({'condition':name,'status':'ECG 소실로 판단 불가','score':None,'flip':None});continue
            names.append(name);xs.append(wave);ms.append(mask);qs.append(qual)
        scores=self._scores(np.stack(xs),np.stack(ms),np.stack(qs))
        vals=[]
        for name,score in zip(names,scores):
            vals.append({'condition':name,'status':'분석 가능','score':float(score),
                         'flip':(float(score)>=.5)!=(reference_score>=.5)})
        return vals+status

    def temporal_occlusion(self,w,q,reference_score:float):
        starts=np.arange(0,2251,125,dtype=np.int32)  # 19 windows, 1s, stride 0.5s
        xs=[];ms=[];qs=[];meta=[]
        for c in range(3):
            if not w.mask[c]:continue
            for start in starts:
                wave=w.x.copy();wave[c,start:start+250]=0.0
                xs.append(wave);ms.append(w.mask.copy());qs.append(q.copy());meta.append((c,int(start)))
        scores=self._scores(np.stack(xs),np.stack(ms),np.stack(qs))
        records=[]
        for (c,start),score in zip(meta,scores):
            direction=reference_score-float(score) if reference_score>=.5 else float(score)-reference_score
            records.append({'channel':CHANNELS[c],'t0':start/250-10.,'t1':(start+250)/250-10.,
                            'perturbed_score':float(score),'decision_support':direction,
                            'prediction_flip':(float(score)>=.5)!=(reference_score>=.5)})
        return records
