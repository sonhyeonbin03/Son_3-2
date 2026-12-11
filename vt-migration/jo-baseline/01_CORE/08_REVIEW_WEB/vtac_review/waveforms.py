"""Use only the real frozen Test preprocessing NPZ, never synthetic patient waveforms."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np

EVENT = re.compile(r'^[a-zA-Z0-9]{6}_[0-9]{4}$')
CHANNELS = ('ECG II','ECG V','PPG')
SAMPLE_RATE = 250


@dataclass
class Waveform:
    event: str
    x: np.ndarray
    mask: np.ndarray
    t: np.ndarray
    path: Path


def default_test_root() -> Path:
    from os import environ
    return Path(environ.get('VTAC_NPZ_ROOT', str(Path.home() / 'Downloads' / 'vtac_test_preprocess_output' / 'test_20261122_frozen_v1_0_0')))


def validate_run_root(path: Path):
    path = Path(path).expanduser()
    if not path.is_dir(): raise FileNotFoundError('Test 전처리 폴더가 없습니다')
    if not (path/'run_manifest.json').is_file():raise ValueError('run_manifest.json 없는 폴더입니다')
    import json
    manifest=json.loads((path/'run_manifest.json').read_text(encoding='utf-8-sig'))
    if manifest.get('script_sha256') != '7e956210cf31bea9b0d9abefbf6ad5352c65f97e21648e56740e80a94bc091d9':
        raise ValueError('동결된 Test 전처리 코드가 아닙니다')
    return path


def load_waveform(root:Path,event:str,mask_text:str='') -> Waveform:
    if not EVENT.fullmatch(event):raise ValueError('잘못된 이벤트 ID')
    root=validate_run_root(Path(root))
    path=root/'events'/(event+'.npz')
    if not path.is_file():raise FileNotFoundError('해당 경보의 Test NPZ 파일이 없습니다')
    with np.load(path,allow_pickle=False) as z:
        if not {'x','mask','event','split'} <= set(z.files):raise ValueError('NPZ 키 구성 오류')
        x=np.asarray(z['x'],dtype=np.float32).copy()
        mask=np.asarray(z['mask'],dtype=np.uint8).copy()
        recorded_event=str(z['event'].item());recorded_split=str(z['split'].item())
    if recorded_event!=event or recorded_split!='test':raise ValueError('NPZ ID 또는 split 불일치')
    if x.shape!=(3,2500) or mask.shape!=(3,) or not np.all(np.isfinite(x)):
        raise ValueError('전처리 파형 차원 또는 유한성 검사 실패')
    if not set(mask.tolist())<={0,1}:raise ValueError('비정상 마스크')
    if sum(mask[:2])==0:raise ValueError('사용 가능한 ECG 없음')
    if mask_text and ''.join(str(int(a)) for a in mask) != mask_text:
        raise ValueError('공식 예측 기록과 NPZ 채널 마스크 불일치')
    t=np.arange(2500,dtype=np.float32)/SAMPLE_RATE-10.0
    return Waveform(event,x,mask,t,path)


def waveform_figure(w:Waveform, mode:str='static', downsample:int=2):
    import plotly.graph_objects as go
    fig=go.Figure()
    colors=['#14b8a6','#818cf8','#f59e0b']
    idx=np.arange(0,2500,max(1,int(downsample)))
    available=[k for k in range(3) if w.mask[k]]
    if mode=='playback':
        idx0=idx[idx<=90]
    else:
        idx0=idx
    for k in available:
        fig.add_trace(go.Scattergl(x=w.t[idx0],y=w.x[k,idx0]+k*12,
                    name=CHANNELS[k],line=dict(color=colors[k],width=1.4),mode='lines',
                    hovertemplate='%{x:.2f}s | normalized: %{customdata:.2f}<extra>'+CHANNELS[k]+'</extra>',
                    customdata=w.x[k,idx0]))
    fig.update_layout(height=360,margin=dict(l=18,r=20,t=10,b=26),
                      xaxis=dict(title='경보 기준 시간 (초)',range=[-10,0],gridcolor='rgba(128,128,128,.12)'),
                      yaxis=dict(title='전처리 정규화 파형 (채널별 수직 분리)',showticklabels=False,gridcolor='rgba(128,128,128,.12)'),
                      legend=dict(orientation='h',y=1.13),template='plotly_dark',uirevision=w.event)
    fig.add_vline(x=0,line_dash='dash',line_color='#f97316',annotation_text='경보 시점')
    if mode=='playback':
        frames=[]
        for i,end in enumerate(np.linspace(100,2500,30,dtype=int)):
            cur=idx[idx<end]
            frames.append(go.Frame(name=str(i), data=[go.Scattergl(x=w.t[cur],y=w.x[k,cur]+k*12,
                         mode='lines',line=dict(color=colors[k],width=1.4)) for k in available],
                         traces=list(range(len(available)))))
        fig.frames=frames
        fig.update_layout(updatemenus=[dict(type='buttons',direction='left',x=0.01,y=1.25,
                        buttons=[dict(label='▶ 재생',method='animate',args=[None,{'frame':{'duration':180,'redraw':True},'fromcurrent':True,'transition':{'duration':0}}]),
                                 dict(label='⏸ 일시정지',method='animate',args=[[None],{'frame':{'duration':0,'redraw':False},'mode':'immediate'}]),
                                 dict(label='↺ 처음부터',method='animate',args=[['0'],{'frame':{'duration':0,'redraw':True},'mode':'immediate'}])])])
    return fig
