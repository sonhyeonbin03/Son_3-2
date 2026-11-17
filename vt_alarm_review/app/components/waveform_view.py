"""동기화 ECG/PPG 파형 (Plotly). x축: 경보 시점 = 0초, -10 ~ 0초 (내부 데이터는 record [290 s, 300 s))."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from app.config import app_config as C

TEAL = "#0f766e"; GREY = "#64748b"
UNAVAILABLE = "신호 없음"


def waveform_figure(an, view="원본 신호"):
    raw_view = view == "원본 신호"; x = np.arange(C.N_SAMP) / C.FS - C.WIN_SEC; titles = []
    for k in range(3):
        if an["a"][k] > 0: titles.append(f"{C.CH_LABELS[k]}  ·  사용 가능" + (f"  ·  단위: {an['units'][k]}" if raw_view and an["units"][k] else ("" if raw_view else "  ·  정규화 값")))
        else: titles.append(f"{C.CH_LABELS[k]}  ·  {UNAVAILABLE}")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=titles)
    for k in range(3):
        if an["a"][k] > 0:
            y = an["raw"][k] if raw_view else an["pre"][k]
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEAL, width=1), name=C.CH_LABELS[k], showlegend=False, hovertemplate="%{x:.2f}초<br>%{y:.4g}<extra></extra>"), row=k + 1, col=1)
        else:
            why = an["reasons"][k] or "사용할 수 없는 신호입니다"; ax = "" if k == 0 else str(k + 1)
            fig.add_annotation(text=f"{UNAVAILABLE}<br><span style='font-size:11px'>{why}</span>", xref=f"x{ax} domain", yref=f"y{ax} domain", x=0.5, y=0.5, showarrow=False, font=dict(color=GREY, size=14))
            fig.update_yaxes(visible=False, row=k + 1, col=1)
    fig.update_xaxes(range=[-C.WIN_SEC, 0], title_text="경보 발생 전 시간(초)", row=3, col=1, showgrid=True, gridcolor="#e2e8f0", zeroline=False)
    for r in (1, 2): fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0", row=r, col=1)
    fig.update_xaxes(tickvals=[-10, -8, -6, -4, -2, 0], ticktext=["-10", "-8", "-6", "-4", "-2", "0 (경보)"])
    for r in (1, 2, 3): fig.add_vline(x=0, line_dash="dash", line_color="#b45309", line_width=1.5, row=r, col=1, **(dict(annotation_text="경보 발생", annotation_position="top left", annotation_font=dict(size=12, color="#b45309")) if r == 1 else {}))
    fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0")
    fig.update_layout(height=560, margin=dict(l=50, r=20, t=40, b=40), plot_bgcolor="white", paper_bgcolor="white", font=dict(color="#0f172a"))
    for a_ in fig.layout.annotations:
        if a_.xref == "paper": a_.update(font=dict(size=12, color="#0f172a"), xanchor="left", x=0.0)
    return fig


def render_waveform(st, an):
    st.markdown("#### 파형 확인 — 경보 발생 전 10초 신호")
    st.info("ECG II와 ECG V는 심장의 전기 활동을 서로 다른 방향에서 측정한 신호이며, PPG는 맥박에 따른 말초 혈류 변화를 측정한 신호입니다.")
    st.markdown("아래 그래프는 **VT 경보가 발생하기 직전 10초**의 신호입니다.<br><span style='font-size:14px;color:#475569'>-10초: 경보 발생 10초 전 &nbsp;·&nbsp; 0초: VT 경보 발생 시점</span>", unsafe_allow_html=True)
    view = st.radio("표시 방식", ["원본 신호", "전처리 신호"], horizontal=True, key="wave_view", help="원본 신호: 기록된 그대로의 파형 / 전처리 신호: 모델에 입력되는 형태로 필터링·정규화한 파형")
    st.plotly_chart(waveform_figure(an, view), width="stretch", key=f"wave_{an['event']}_{view}")
    st.caption("신호가 없는 항목은 빈 칸으로 표시하며 가짜 파형을 그리지 않습니다.")
