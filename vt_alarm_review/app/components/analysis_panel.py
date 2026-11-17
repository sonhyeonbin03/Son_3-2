"""AI 분석 결과(단순) · 신호 상태(양호/보통/낮음/신호 없음) · 상세 정보(q, 구성 요소, 판단 기준값, 모델 반영 비중)."""
import plotly.graph_objects as go
from app.config import app_config as C

COMPONENT_KO = dict(finite="유효 샘플 비율", longconst="장시간 동일값", flat="평탄 구간", extreme="포화·반복값", drift="기저선 흔들림", hf="고주파 잡음", puls="PPG 맥파 규칙성")


def render_analysis(st, an):
    st.markdown("#### AI 분석 결과")
    state = an["base_state"]
    st.markdown(f"<div style='border:1px solid #0f766e;border-radius:10px;padding:16px 20px;background:#f0fdfa'>"
                f"<div style='font-size:30px;font-weight:700;color:#0f766e'>{C.STATE_KO[state]}</div>"
                f"<div style='font-size:14px;color:#334155;margin-top:4px'>모델 점수: {an['base_score']:.3f}</div></div>", unsafe_allow_html=True)
    st.write(C.STATE_DESC_KO[state])
    if abs(an["base_score"] - an["threshold"]) < C.BOUNDARY_MARGIN: st.info("판단 기준에 가까운 결과입니다. 파형과 입력 신호 변화를 함께 확인해 주세요.")
    st.caption("모델 점수는 VT 확률을 의미하지 않습니다. 이 결과는 의료 진단이 아닌 저장된 경보 검토를 위한 보조 정보입니다.")


def signal_state_text(an, k):
    if an["a"][k] <= 0: return "신호 없음"
    return "사용 가능 · " + C.quality_label(float(an["q"][k]))


def render_signal_state(st, an):
    st.markdown("#### 신호 상태")
    cols = st.columns(3)
    for k in range(3):
        txt = signal_state_text(an, k); cols[k].markdown(f"<div style='border:1px solid #cbd5e1;border-radius:8px;padding:10px 12px'><div style='font-size:13px;color:#475569'>{C.CH_LABELS[k]}</div><div style='font-size:18px;font-weight:600;color:#0f3d3e'>{txt}</div></div>", unsafe_allow_html=True)
    st.caption("신호 상태는 파형의 기술적 상태(끊김·흔들림·잡음 등)를 나타냅니다. VT 여부를 의미하지 않습니다.")
    with st.expander("신호 상세 보기"):
        for k, ch in enumerate(C.CH_NAMES):
            comps = an["components"].get(ch)
            if not comps: st.write(f"**{C.CH_LABELS[k]}**: {an['reasons'][k] or '신호 없음'}"); continue
            st.write(f"**{C.CH_LABELS[k]}** 품질 지표 q = {an['q'][k]:.2f}")
            st.dataframe([{"항목": COMPONENT_KO[n], "측정값": round(float(v[0]), 4), "점수(0~1)": round(float(v[1]), 3)} for n, v in comps.items()], hide_index=True, width="stretch")
        st.caption(C.Q_NOTE + " 점수 0은 매우 나쁨, 1은 정상이며 품질 지표는 항목 점수의 평균(기하평균)입니다.")


def render_details(st, an, model_info):
    with st.expander("상세 정보 보기"):
        st.write(f"**판단 기준값**: {an['threshold']:.4f}  \n<small>모델 점수가 이 값 이상이면 'VT 경보 지지', 미만이면 '오경보 의심'으로 표시합니다 (검증 데이터에서 정해진 값).</small>", unsafe_allow_html=True)
        w = an["gate_weights"]; st.write("**모델 반영 비중**")
        fig = go.Figure(go.Bar(x=[round(float(x), 3) for x in w], y=C.CH_LABELS, orientation="h", marker_color="#0f766e", text=[f"{x:.2f}" for x in w], textposition="auto"))
        fig.update_layout(height=170, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 1]), plot_bgcolor="white"); st.plotly_chart(fig, width="stretch", key=f"gate_{an['event']}")
        st.caption(C.GATE_NOTE); st.caption(C.SCORE_NOTE)
