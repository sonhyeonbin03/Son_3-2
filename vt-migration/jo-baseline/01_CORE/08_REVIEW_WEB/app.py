"""VTaC Review Web 1.0.0 — frozen official Test result viewer + separate human notes.
Not a medical device. No patient live-data feed. No training, no test re-evaluation.
"""
from __future__ import annotations
import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from vtac_review.data_store import load_test_bundle
from vtac_review.analytics import reason_tags,single_drop_table,ablation_figure,confusion_figure,available_breakdown
from vtac_review.waveforms import default_test_root,load_waveform,waveform_figure
from vtac_review.storage import ReviewRepository,STATUSES,ASSESSMENTS,CONFIDENCES
from vtac_review.optional_model import default_calibration_root,FrozenModel

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'frozen_test'
REF_CODE=ROOT/'references'/'vtac_b1_v1.0.0.py'
DB=Path(os.getenv('VTAC_REVIEW_DB',str(ROOT/'review_data'/'reviews.db')))
THRESHOLD=0.5

st.set_page_config(page_title='VTaC · Alarm Review',page_icon='🫀',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1470px}
[data-testid="stMetric"]{border:1px solid rgba(145,160,177,.17);padding:14px 16px;border-radius:13px;background:rgba(103,115,142,.055)}
[data-testid="stSidebar"]{border-right:1px solid rgba(145,160,177,.16)}
h1{letter-spacing:-.04em}h2,h3{letter-spacing:-.025em}
.vtac-kicker{font-size:12px;letter-spacing:.10em;font-weight:800;color:#0d9488;margin-bottom:7px}
.vtac-note{font-size:13px;opacity:.75}
.vtac-box{padding:13px 15px;border:1px solid rgba(145,160,177,.23);border-radius:11px;margin:7px 0}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_bundle():return load_test_bundle(DATA)

@st.cache_resource(show_spinner=False)
def get_repo(path:str):return ReviewRepository(Path(path))

@st.cache_data(show_spinner=False,max_entries=100)
def cached_wave(root:str,event:str,mask:str):return load_waveform(Path(root),event,mask)

@st.cache_resource(show_spinner='동결 모델 체크포인트 검증 중...')
def get_model(root:str):return FrozenModel(Path(root),REF_CODE)

try:
    bundle=get_bundle()
except Exception as exc:
    st.error('최종 Test 원본 검증 실패. 데이터가 수정됐거나 파일이 누락됐습니다.');st.exception(exc);st.stop()
try:
    repo=get_repo(str(DB))
except Exception as exc:
    st.error('피드백 DB를 열 수 없습니다.');st.exception(exc);st.stop()

st.sidebar.markdown('### <span style="color:#0d9488">♥</span> VTaC Review',unsafe_allow_html=True)
st.sidebar.caption('Research / Offline Review · v1.0.0')
page=st.sidebar.radio('화면 이동',['대시보드','경보 검토','검토 기록','연결 및 연구 정보'],label_visibility='collapsed')
st.sidebar.divider()
st.sidebar.markdown('**연구 데이터**')
st.sidebar.caption('VTaC 1.1 · 공식 Test · 동결 평가 1회')
st.sidebar.success('결과 SHA256 검증 통과')
st.sidebar.caption('482건 / 평가 476건 / 전처리 제외 6건')
st.sidebar.info('의료기기 아님 · 경보 자동 해제 금지',icon='ℹ️')


def metric(label,value,help=None):st.metric(label,value,help=help)


def page_title(kicker,title,sub):
    st.markdown(f'<div class="vtac-kicker">{kicker}</div>',unsafe_allow_html=True)
    st.title(title)
    st.caption(sub)


def summary_page():
    s=bundle.summary;c=s['classification'];p=s['review_policy_metrics']
    page_title('FROZEN TEST / RESEARCH DASHBOARD','심실빈맥 경보 검토 대시보드',
               '2026-11-22 공식 Test 최초 동결 평가 · 임상 성능 및 안전성 검증이 아닌 연구용 결과')
    cols=st.columns(5)
    for col,label,val in zip(cols,['전체 경보','평가 가능','민감도','ROC-AUC','검토 후보'],
                             [f"{s['official_total_test']:,}",f"{s['eligible']:,}",f"{c['sensitivity']*100:.2f}%",f"{c['roc_auc']:.4f}",f"{p['review_count']} ({p['review_fraction']*100:.1f}%)"]):
        with col:metric(label,val)
    left,right=st.columns([1.12,1],gap='large')
    with left:
        st.subheader('경보 분류 혼동행렬')
        st.plotly_chart(confusion_figure(s),use_container_width=True,config={'displayModeBar':False})
        st.caption(f"TP {c['tp']} · TN {c['tn']} · FP {c['fp']} · FN {c['fn']} / 평가 대상 476건")
    with right:
        st.subheader('추가 검토 정책의 실제 부담')
        values=[p['review_count'],p['nonreviewed_count']]
        fig=go.Figure(go.Pie(labels=['추가 검토 표시','표시 안 함'],values=values,hole=.67,
                             marker_colors=['#0d9488','#475569'],textinfo='label+percent'))
        fig.update_layout(height=275,margin=dict(l=5,r=5,t=8,b=10),template='plotly_dark',showlegend=False)
        st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        st.warning(f"실제 VT 미탐지 {p['baseline_fn']}건 중 **{p['fn_reviewed']}건만 추가 검토 표시** · 미검토 FN **{p['fn_unreviewed']}건**")
    st.divider()
    a,b=st.columns(2,gap='large')
    with a:
        st.subheader('채널별 제거 영향')
        z=bundle.sensitivity.copy();z['제거 채널']=z.channel.map({'II':'ECG II','V':'ECG V','PLETH':'PPG'})
        fig=go.Figure(go.Bar(y=z['제거 채널'],x=z['prediction_flip'],orientation='h',
                             text=z['prediction_flip'],textposition='outside',marker_color=['#0d9488','#f59e0b','#64748b']))
        fig.update_layout(height=225,margin=dict(l=10,r=30,t=8,b=25),template='plotly_dark',
                          xaxis_title='예측 반전 건수 (분류 가능 쌍만)',yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        st.caption('실제 센서 고장이 아니라 신호를 인위적으로 제거한 탐색 실험')
    with b:
        st.subheader('입력 채널 가용성')
        st.dataframe(available_breakdown(bundle.events),hide_index=True,use_container_width=True)
        st.caption('전처리 제외 6건은 성능 계산에서 제외되며 전체 데이터 범위에는 포함됨')
    st.divider()
    st.subheader('미탐지 사례 조사로 이동')
    if st.button('경보 검토 화면에서 FN 사례 보기',type='primary'):
        st.session_state['focus_fn']=True
        st.info('좌측 메뉴에서 「경보 검토」를 선택하고, 상태를 「미탐지 FN」으로 설정해 주세요.')


def filter_events():
    d=bundle.events.copy()
    c1,c2,c3,c4=st.columns([1.5,1,1.1,1.0])
    with c1: term=st.text_input('경보/기록 ID 검색',placeholder='예: 004f0c 또는 _2475')
    with c2:state=st.selectbox('분류 상태',['전체','미탐지 FN','거짓 양성 FP','정분류 TP','정분류 TN','전처리 제외'],index=1 if st.session_state.get('focus_fn',False) else 0)
    with c3:review_only=st.checkbox('추가 검토 표시만')
    with c4:unreviewed_fn=st.checkbox('미검토 FN만')
    if term:d=d[d.event.str.contains(term,case=False,regex=False)|d.record.str.contains(term,case=False,regex=False)]
    if state!='전체':d=d[d.state==state]
    if review_only:d=d[(d.review_candidate==1)&d.eligible]
    if unreviewed_fn:d=d[(d.baseline_fn==1)&(d.review_candidate==0)]
    return d


def review_page():
    page_title('CASE REVIEW / FIXED PREDICTIONS','개별 경보 검토',
               '공식 Test 결과에서 경보를 선택합니다. 웹의 검토 메모는 모델 점수나 공식 성능을 변경하지 않습니다.')
    found=filter_events()
    st.caption(f'검색 결과: {len(found)}건 / 전체 482건 · 실제 VT 라벨은 연구용 정답 정보')
    if found.empty:
        st.info('조건에 맞는 경보가 없습니다.');return
    display=found[['event','record','state','reference_label','original_mask','baseline_score','review_candidate']].copy()
    display.columns=['Event ID','Record','분류','정답 라벨','채널 마스크','AI 점수','추가 검토']
    st.dataframe(display,hide_index=True,use_container_width=True,height=240,
                 column_config={'AI 점수':st.column_config.NumberColumn(format='%.4f'),
                                '추가 검토':st.column_config.CheckboxColumn()})
    options=found.event.tolist()
    current=st.session_state.get('chosen_event')
    idx=options.index(current) if current in options else 0
    event=st.selectbox('상세 분석할 Event ID',options,index=idx)
    st.session_state['chosen_event']=event
    row=bundle.event_row(event)
    st.divider()
    title_left,title_right=st.columns([2,1])
    with title_left:st.subheader(f"{row['event']} · Record {row['record']}")
    with title_right:
        st.markdown('**검토 상태**')
        st.write('🟠 추가 검토 표시' if row['eligible'] and int(row['review_candidate']) else '⚪ 추가 검토 미표시' if row['eligible'] else '⚪ 입력 제외')
    if not row['eligible']:
        r=bundle.exclusions.loc[bundle.exclusions.event==event].iloc[0]
        st.error('이 경보는 고정 ECG를 사용할 수 없어 모델로 분류하지 않았습니다.')
        st.caption(f"제외 사유: {r.exclusion_reason}; 공식 Test 성능에는 포함되지 않았습니다.")
        feedback_panel(event,row,repo)
        return
    c=st.columns(4)
    c[0].metric('AI VT 점수',f"{row['baseline_score']:.4f}",help='가중 BCE 출력. 임상적 VT 확률 아님')
    c[1].metric('AI 분류','VT 의심' if int(row['baseline_pred']) else '비VT 의심')
    c[2].metric('실제 라벨',row['reference_label'])
    c[3].metric('검증 분류',row['state'])
    tags=reason_tags(row)
    if tags:st.warning('추가 검토 표시 근거: '+' · '.join(tags))
    else:st.caption('현재 동결 정책에서는 추가 검토 표시 없음. 이는 안전한 자동 경보 해제를 뜻하지 않습니다.')
    st.subheader('1. 실제 전처리 입력 파형')
    pathroot=st.text_input('Test 전처리 실행 폴더 (NPZ 경로)',value=str(default_test_root()),key='npz_root')
    wave=None
    try:
        wave=cached_wave(pathroot,event,str(row['original_mask']))
    except (FileNotFoundError,ValueError,OSError) as exc:
        st.info(f'파형 연결 필요: {exc}  — 아래 점수·보류·검토 기록은 파형 없이도 사용할 수 있어.')
    if wave is not None:
        c1,c2=st.columns([1,1])
        with c1:mode=st.radio('보기 방식',['정적 보기','저장 파형 재생'],horizontal=True)
        with c2:show_absent=st.checkbox('사용 불가 채널 정보 표시',value=True)
        if mode=='저장 파형 재생':st.info('이 재생은 저장된 과거 10초 파형이며 실시간 환자 모니터링이 아닙니다.')
        st.plotly_chart(waveform_figure(wave,'playback' if mode=='저장 파형 재생' else 'static'),
                        use_container_width=True,config={'displaylogo':False})
        if show_absent:
            st.caption('전처리 정규화 파형 · -10초부터 경보 시점(0초) · 불가 채널: '+
                       (', '.join(ch for ch,a in zip(['ECG II','ECG V','PPG'],wave.mask) if not a) or '없음'))
    else:st.caption('Test 파형은 패키지에 포함하지 않았어. 본인 PC의 공식 Test 전처리 NPZ를 연결하면 표시됩니다.')
    st.subheader('2. 입력 채널 하나씩 제거한 고정 실험 결과')
    drop=single_drop_table(bundle.drop_rows(event),float(row['baseline_score']))
    st.plotly_chart(ablation_figure(drop),use_container_width=True,config={'displayModeBar':False})
    st.dataframe(drop,hide_index=True,use_container_width=True,
                 column_config={'VT 점수':st.column_config.NumberColumn(format='%.4f'),'점수 변화':st.column_config.NumberColumn(format='%.4f')})
    st.caption('단일 채널 제거 3개는 공식 Test 실행 시 저장한 결과를 표시하며 다시 모델 추론하지 않습니다.')
    st.subheader('3. 선택형 연구 탐색 분석 (기본 OFF)')
    st.caption('실제 동결 체크포인트가 연결되어야 추가 조합 및 시간 구간 분석이 가능합니다. 공식 Test 평가 수치는 재계산·변경하지 않습니다.')
    advanced=st.checkbox('동결 모델을 이용한 추가 탐색 분석 활성화',value=False,key=f'advanced_{event}')
    if advanced:
        if wave is None:st.warning('먼저 이 Event의 실제 Test NPZ를 연결해야 합니다.')
        else:advanced_analysis(event,wave,float(row['baseline_score']),pathroot)
    st.subheader('4. 검토자 의견')
    feedback_panel(event,row,repo)


def advanced_analysis(event,wave,score,pathroot):
    calroot=st.text_input('정책 보정 실행 폴더 (모델 3개·스케일러)',value=str(default_calibration_root()))
    st.caption('SHA256으로 시드 42/52/62 체크포인트와 FIT 품질 스케일러를 검증합니다.')
    if st.button('동결 모델 연결 및 기준 점수 검증',key=f'connect_{event}'):
        try:
            model=get_model(calroot)
            verification=model.analyze_event(wave,Path(pathroot),score)
            st.session_state['verified_model']=(event,str(Path(calroot).expanduser().resolve()),verification['score'])
            st.success(f"기준 점수 재현 성공: {verification['score']:.6f}")
        except Exception as exc:st.error(f'연결 실패: {exc}')
    verified=st.session_state.get('verified_model')
    if not verified or verified[0]!=event or verified[1]!=str(Path(calroot).expanduser().resolve()):
        st.info('아직 이 이벤트에서 기준 점수 재현 검증이 완료되지 않았습니다.');return
    if st.button('시간 민감도·다중 채널 조합 계산',key=f'temporal_{event}'):
        try:
            model=get_model(calroot)
            ver=model.analyze_event(wave,Path(pathroot),score)
            st.session_state['analysis_result']=(event,model.condition_scores(wave,ver['quality'],score),
                                                   model.temporal_occlusion(wave,ver['quality'],score))
        except Exception as exc:st.error(f'추가 탐색 분석 실패: {exc}')
    result=st.session_state.get('analysis_result')
    if not result or result[0]!=event:return
    _,combos,temporal=result
    st.markdown('**추가 입력 조합 탐색 (공식 Test 지표에 포함되지 않음)**')
    st.dataframe(pd.DataFrame(combos),hide_index=True,use_container_width=True,
                 column_config={'score':st.column_config.NumberColumn(format='%.4f')})
    st.markdown('**시간 구간 1초 마스킹 민감도 (0.5초 간격)**')
    df=pd.DataFrame(temporal);df['중심 시각']=(df.t0+df.t1)/2
    fig=go.Figure()
    for ch,group in df.groupby('channel',sort=False):
        fig.add_trace(go.Scatter(x=group['중심 시각'],y=group.decision_support,mode='lines+markers',name=ch,
                                 customdata=group.perturbed_score,hovertemplate='%{x:.1f}s / 결정 지지 변화 %{y:.3f}<br>마스킹 점수 %{customdata:.3f}<extra>'+ch+'</extra>'))
    fig.update_layout(height=330,template='plotly_dark',margin=dict(l=10,r=10,t=10,b=15),
                      xaxis_title='경보 기준 시간 (초)',yaxis_title='현재 판단을 약화시키는 방향의 점수 차이')
    st.plotly_chart(fig,use_container_width=True)
    st.caption('0으로 마스킹한 특정 시간창에서 출력 변화가 큼을 의미할 뿐, 임상적 설명·인과관계·센서 장애 증명이 아닙니다.')


def feedback_panel(event,row,repo):
    record=str(row['record'])
    old=repo.get(event,record) or {}
    with st.form(f'feedback_form_{(record,event)!r}',clear_on_submit=False):
        c1,c2,c3=st.columns(3)
        with c1:status=st.selectbox('검토 상태',STATUSES,index=STATUSES.index(old.get('status','미검토')))
        with c2:assessment=st.selectbox('검토 의견',ASSESSMENTS,index=ASSESSMENTS.index(old.get('assessment','판정 보류')))
        with c3:confidence=st.selectbox('판단 확신도',CONFIDENCES,index=CONFIDENCES.index(old.get('confidence','선택 안 함')))
        note=st.text_area('검토 메모',value=old.get('note',''),height=90,max_chars=3000,
                          placeholder='실제 파형에서 관찰된 사항을 기록하세요. 개인정보는 기입하지 마세요.')
        retrain=st.checkbox('향후 별도 모델 개선 후보로 표시 (자동 재학습 아님)',value=bool(old.get('retrain_candidate',0)))
        if st.form_submit_button('검토 내용 저장',type='primary'):
            try:
                repo.save(event,record,status,assessment,confidence,note,retrain)
                st.success('검토 내용이 별도 SQLite DB에 저장되었습니다. 공식 Test/모델에는 반영되지 않습니다.')
            except Exception as exc:st.error(str(exc))
    hist=repo.history(event,record)
    if hist:
        with st.expander(f'검토 변경 이력 ({len(hist)}회)'):
            st.dataframe(pd.DataFrame(hist),hide_index=True,use_container_width=True)


def feedback_page():
    page_title('REVIEWER LOG / LOCAL ONLY','검토 기록 관리',
               '이 데이터는 로컬 SQLite에만 저장되며, 공식 Test 결과나 모델을 변경하지 않습니다.')
    rows=repo.all_reviews()
    c1,c2,c3=st.columns(3)
    c1.metric('저장된 검토',len(rows))
    c2.metric('검토 완료',sum(r['status']=='검토 완료' for r in rows))
    c3.metric('개선 후보',sum(int(r['retrain_candidate']) for r in rows))
    if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else:st.info('저장된 검토가 없습니다. 「경보 검토」 화면에서 첫 검토를 저장해 보세요.')
    left,right=st.columns(2)
    with left:st.download_button('모든 검토 기록 CSV 다운로드',repo.export_csv(),file_name='vtac_review_feedback.csv',mime='text/csv')
    with right:st.download_button('개선 후보만 CSV 다운로드',repo.export_csv(True),file_name='vtac_review_candidates.csv',mime='text/csv')
    st.caption('CSV는 UTF-8 BOM으로 저장됩니다. 검토 후보를 표시해도 재학습은 자동 실행되지 않습니다.')


def info_page():
    page_title('DATA & PROVENANCE','데이터 연결 및 연구 정보','프로젝트 설정과 최종 평가의 무결성·범위를 확인합니다.')
    s=bundle.summary
    st.success('동결 공식 Test 결과 원본 8개 파일 SHA256 검증 통과')
    col1,col2=st.columns(2)
    with col1:
        st.markdown('#### 동결 모델 · 보류 정책')
        st.json({'모델':'B1-full, seed 42/52/62 mean ensemble',
                 '경보 기준':0.5,'검토 delta_threshold':s['frozen_policy']['delta_threshold'],
                 '검토 margin_threshold':s['frozen_policy']['margin_threshold'],
                 'use_flip':s['frozen_policy']['use_flip'],
                 '마지막 ECG 제거':'검토 후보','평가':'Test 482건 / 유효 476건 / 제외 6건'})
    with col2:
        st.markdown('#### 데이터 연결 경로')
        st.code('Test NPZ:\n'+str(default_test_root())+'\n\nFrozen checkpoints:\n'+str(default_calibration_root()),language='text')
        st.caption('경로는 「경보 검토」 화면에서 사용자 PC 환경에 맞게 변경 가능')
        st.markdown('#### 원본 Test Manifest')
        st.json({'status':bundle.manifest['status'],'evaluator_sha256':bundle.manifest['evaluator_sha256'],
                 'policy_config_sha256':bundle.manifest['policy_config_sha256'],
                 'test_rerun_for_model_tuning_allowed':bundle.manifest['test_rerun_for_model_tuning_allowed']})
    st.divider()
    st.markdown('#### 해석 범위')
    st.info('이 웹은 연구용 오프라인 결과 검토 도구입니다. 점수는 임상적 VT 확률이 아니고, 추가 검토 표시가 없더라도 경보를 자동 해제하면 안 됩니다.')
    st.write('공식 Test의 최초 평가 결과는 고정된 CSV/JSON을 읽기 전용으로 로딩합니다. 새 웹 자체가 새로운 임상 검증을 수행하는 것은 아닙니다.')
    st.write('검토 저장 DB:',str(repo.path))

if page=='대시보드':summary_page()
elif page=='경보 검토':review_page()
elif page=='검토 기록':feedback_page()
else:info_page()
