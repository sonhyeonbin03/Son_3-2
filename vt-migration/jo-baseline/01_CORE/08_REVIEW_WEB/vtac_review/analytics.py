"""Deterministic display-only calculations from frozen results."""
from __future__ import annotations
from collections import Counter
import numpy as np
import pandas as pd

CHANNEL_NAMES={'II':'ECG II','V':'ECG V','PLETH':'PPG'}

def reason_tags(row):
    if not bool(row.get('eligible',True)):return ['전처리 제외']
    tags=[]
    if int(row.get('unsupported',0)):tags.append('마지막 ECG 제거 시 분류 불가')
    if float(row.get('max_delta',0))>=.35:tags.append('점수 변화 ≥ 0.35')
    if float(row.get('margin',1))<=.12:tags.append('판단 기준 0.5 근접')
    return tags


def single_drop_table(ablation:pd.DataFrame,base_score:float)->pd.DataFrame:
    rows=[{'입력 조건':'전체 신호 사용','상태':'기준','VT 점수':float(base_score),
           '판단 반전':False,'점수 변화':0.0}]
    for ch in ('II','V','PLETH'):
        found=ablation.loc[ablation.drop_channel==ch]
        if len(found)!=1:raise ValueError('채널 제거 결과가 중복·누락되었습니다')
        r=found.iloc[0]
        status=str(r.status)
        score=float(r.ablated_mean_score) if status=='scorable' else float('nan')
        rows.append({'입력 조건':f'{CHANNEL_NAMES[ch]} 제외','상태':status,
                     'VT 점수':score,'판단 반전':bool(r.prediction_flip) if status=='scorable' else False,
                     '점수 변화':float(r.abs_score_change) if status=='scorable' else float('nan')})
    return pd.DataFrame(rows)


def ablation_figure(data:pd.DataFrame,threshold:float=.5):
    import plotly.graph_objects as go
    colors=['#14b8a6' if i==0 else '#f59e0b' if b else '#818cf8' for i,b in enumerate(data['판단 반전'])]
    fig=go.Figure(go.Bar(x=data['VT 점수'],y=data['입력 조건'],orientation='h',
                         marker_color=colors,text=[f'{v:.3f}' if np.isfinite(v) else '분류 불가/이미 없음' for v in data['VT 점수']],
                         textposition='outside'))
    fig.add_vline(x=threshold,line_dash='dash',line_color='#f97316',annotation_text='분류 기준 0.5',annotation_position='top left')
    fig.update_layout(height=255,margin=dict(l=10,r=35,t=28,b=14),xaxis=dict(range=[0,1.11],title='고정 모델 출력 점수 (임상 확률 아님)'),
                      yaxis=dict(autorange='reversed'),template='plotly_dark',showlegend=False)
    return fig


def confusion_figure(summary:dict):
    import plotly.graph_objects as go
    m=summary['classification']
    matrix=[[int(m['tn']),int(m['fp'])],[int(m['fn']),int(m['tp'])]]
    fig=go.Figure(go.Heatmap(z=matrix,x=['비VT 예측','VT 예측'],y=['비VT 실제','VT 실제'],
                             text=matrix,texttemplate='%{text}',colorscale=[[0,'#0f172a'],[1,'#0d9488']],
                             showscale=False,textfont={'size':22}))
    fig.update_layout(height=275,margin=dict(l=10,r=10,t=12,b=20),template='plotly_dark',yaxis=dict(autorange='reversed'))
    return fig


def available_breakdown(events:pd.DataFrame)->pd.DataFrame:
    eligible=events.loc[events.eligible].copy()
    eligible['채널 조합']=eligible.original_mask.astype(str).map({'111':'II+V+PPG','110':'II+V','101':'II+PPG','011':'V+PPG','100':'II만','010':'V만','001':'PPG만'}).fillna(eligible.original_mask)
    agg=eligible.groupby('채널 조합',dropna=False).agg(경보수=('event','size'),검토후보=('review_candidate','sum'),FN=('baseline_fn','sum'),FP=('baseline_fp','sum')).reset_index()
    return agg.sort_values('경보수',ascending=False)
