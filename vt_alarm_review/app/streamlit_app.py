"""심실빈맥 경보 검토 보조 시스템 (VT Review Prototype v1.0.0)

실행 (vt_alarm_review 폴더에서):
    cd D:\\홍성우\\설계\\3-2설계\\vt_alarm_review
    C:\\Users\\KonYang\\miniconda3\\python.exe -m streamlit run app/streamlit_app.py
(streamlit이 PATH에 있으면: streamlit run app/streamlit_app.py)

UI 모델: 고정된 B1 checkpoint 한 개(seed 2027). 모델·q·threshold는 수정하지 않는다. B2 자동 보류는 사용하지 않고 입력 제외 비교만 검토용 정보로 제공한다.
"""
import sys, json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from app.config import app_config as C
from app.services import vtac_loader as L, inference_service as I, analysis_service as A
from app.storage.review_repository import ReviewRepository, StorageError
from app.components.alarm_list import render_alarm_list
from app.components.waveform_view import render_waveform
from app.components.analysis_panel import render_analysis, render_signal_state, render_details
from app.components.input_exclusion_panel import render_input_exclusion
from app.components.review_panel import render_review

st.set_page_config(page_title="심실빈맥 경보 검토 보조 시스템", page_icon="🫀", layout="wide")
st.markdown("""<style>
.block-container{padding-top:4.5rem;max-width:1400px}
h1,h2,h3,h4{color:#0f3d3e}
.vt-banner{border-bottom:2px solid #0f766e;padding:4px 0 8px 0;margin-bottom:10px;overflow:visible}
.vt-title{font-size:28px;font-weight:700;color:#0f3d3e;line-height:1.4;margin:0}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:290px;max-width:340px;width:310px}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="모델을 불러오는 중…")
def get_model(): return I.load_model()


@st.cache_data(show_spinner=False)
def get_meta(): return L.load_metadata()


@st.cache_data(show_spinner=False)
def get_truth(): return L.load_ground_truth()


@st.cache_data(show_spinner=False)
def get_demo(): return pd.read_csv(C.DEMO_CSV) if C.DEMO_CSV.exists() else None


@st.cache_resource
def get_repo(): return ReviewRepository()


@st.cache_data(show_spinner="분석 중…", max_entries=24)
def run_analysis(event, bundle_key):
    meta = get_meta(); row = L.lookup_record(meta, event); return A.analyze_event(row, get_model())


def model_info(b): return dict(seed=b.seed, threshold=b.threshold, checkpoint_hash=b.checkpoint_hash)


st.markdown("<div class='vt-banner'><div class='vt-title'>심실빈맥 경보 검토 보조 시스템</div></div>", unsafe_allow_html=True)
st.write("저장된 VT 경보의 파형과 AI 분석 결과, 입력 신호 변화에 따른 판단 변화를 함께 확인합니다.")

try: bundle = get_model()
except I.ModelUnavailable as e: st.error(f"분석 불가: {e}"); st.stop()
try: meta = get_meta()
except Exception as e: st.error(f"분석 불가: 경보 목록을 불러오지 못했습니다 ({type(e).__name__}: {e})"); st.stop()
try: repo = get_repo()
except StorageError as e: st.error(f"검토 기록 저장소를 열 수 없습니다: {e}"); st.stop()

chosen, query, show_gt = render_alarm_list(st, meta, repo, get_demo(), get_truth, device_text=f"계산 장치: {'GPU(CUDA)' if bundle.device == 'cuda' else 'CPU'}")

with st.sidebar.expander("모델 상세 정보"):
    st.write(f"**사용 모델**: B1 품질 융합 모델  \n**화면 시연용 모델 파일**: seed {bundle.seed}  \n**판단 기준값**: {bundle.threshold:.4f} (검증 데이터에서 정해진 값)  \n**파라미터 수**: {bundle.n_params:,}")
    st.caption(f"모델 파일 `{Path(bundle.checkpoint_path).name}` · 해시 `{bundle.checkpoint_hash[:12]}…` · 선택 학습 단계 {bundle.best_epoch}")
    st.info(C.MODEL_NOTE_KO)
    try:
        s = json.load(open(C.FINAL_TEST_SUMMARY, encoding="utf-8"))["B1"]; names = dict(auroc="AUROC", auprc="AUPRC", sensitivity="민감도", specificity="특이도", f1="F1")
        st.markdown("**공식 3-seed Test 결과 (평균 ± 표준편차)**"); st.table(pd.DataFrame([{names[k]: f"{v['mean']:.4f} ± {v['std']:.4f}" for k, v in s.items() if k in names}], index=["B1 모델 (경보 479건)"]).T)
        st.caption("위 값은 seed 3개 전체의 결과이며, 이 화면에서 쓰는 단일 seed의 성능이 아닙니다.")
    except Exception: st.caption("공식 Test 요약을 불러오지 못했습니다.")
    st.caption("자동 보류 기능은 검증에서 추가 가치가 확인되지 않아 사용하지 않습니다. 입력 제외 비교는 검토용 참고 정보입니다.")

with st.expander("사용 방법", expanded=(chosen is None and not query)):
    st.markdown("1. 왼쪽에서 검토할 경보를 선택합니다.\n2. 경보 발생 직전 10초의 ECG·PPG 파형을 확인합니다.\n3. AI가 경보를 어느 쪽으로 판단했는지 확인합니다.\n4. 입력 신호를 제외했을 때 판단이 바뀌는지 확인합니다.\n5. 검토자의 판단과 의견을 저장합니다.\n\n신호 상태(양호·보통·낮음)는 3~4번 사이에서 함께 확인합니다.")

if query and not (meta.event == query).any() and chosen is None:
    st.error(f"분석 불가: 존재하지 않는 경보 ID입니다 ({query})."); st.caption(C.DISCLAIMER); st.stop()
if chosen is None: st.info("왼쪽 경보 목록에서 한 줄을 선택하거나 경보 ID를 검색해 주세요."); st.caption(C.DISCLAIMER); st.stop()

row = L.lookup_record(meta, chosen)
an = run_analysis(chosen, bundle.checkpoint_hash)
if an.get("ok"):
    logged = st.session_state.setdefault("logged_events", set())
    analysis_key = (chosen, bundle.checkpoint_hash)
    if analysis_key not in logged:
        try: repo.add_analysis(chosen, an["record"], an, model_info(bundle)); logged.add(analysis_key)
        except StorageError as e: st.warning(f"분석 기록을 저장하지 못했습니다: {e}")

if show_gt: st.caption(f"[개발·평가용] 공식 label: **{get_truth().get(chosen, '?')}** — 검토 판단에 사용하지 마세요.")
if not an.get("ok"):
    st.error(an["error"] or "분석 불가")
    if "raw" in an and "pre" in an: an.setdefault("q", [0, 0, 0]); render_waveform(st, an)
    st.caption(C.DISCLAIMER); st.stop()

st.markdown("#### 경보 정보")
st.markdown(f"<div style='border:1px solid #cbd5e1;border-radius:10px;padding:10px 16px;display:flex;gap:40px;flex-wrap:wrap'><div><span style='font-size:13px;color:#475569'>경보 ID</span><br><span style='font-size:18px;font-weight:600'>{an['event']}</span></div>"
            f"<div><span style='font-size:13px;color:#475569'>기록 ID</span><br><span style='font-size:18px'>{an['record']}</span></div></div>", unsafe_allow_html=True)
render_waveform(st, an)
render_analysis(st, an)
render_signal_state(st, an)
render_input_exclusion(st, an)
render_details(st, an, model_info(bundle))
st.divider(); render_review(st, an, repo, model_info(bundle))
st.caption("ⓘ " + C.DISCLAIMER)
