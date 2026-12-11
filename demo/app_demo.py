"""클론만으로 여는 검토 화면 데모 (Streamlit).

    streamlit run demo/app_demo.py

앱 1.3.0과 같은 계산 코어(vt_review: 전처리·고정 B0·입력 제외·시간 구간 영향)를 쓰고,
화면은 포함된 val 경보 1건에 맞춰 간소화했다. 경보 목록·검토 기록 저장·기록 재생이 있는
전체 앱은 VTaC 1.1 원본이 필요하다 (README 12장).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_demo  # noqa: E402
from vt_review.data import CHANNELS, read_event  # noqa: E402
from vt_review.metadata import load_catalog  # noqa: E402
from vt_review.occlusion import temporal_occlusion  # noqa: E402

LABELS = {"II": "ECG II", "V": "ECG V", "PLETH": "PPG"}
STATES = {"alarm_support": "VT 경보 지지", "suspected_false_alarm": "오경보 의심", "defer": "판단 보류"}


@st.cache_resource
def model_bundle():
    return run_demo.load_fixed_model()


@st.cache_data
def sample(_preprocessing):
    row, pre, mask = run_demo.load_sample(_preprocessing)
    rows, _ = load_catalog(run_demo.DATA_ROOT)
    raw = read_event(run_demo.DATA_ROOT, rows[0], _preprocessing)["raw"]
    return row, pre, mask, raw


@st.cache_data
def combination_table():
    return run_demo.run()["combinations"]


@st.cache_data
def occlusion(_model, pre, mask, baseline, key):
    return temporal_occlusion(_model, pre, mask, np.ones(3, dtype=np.float32), {"baseline": baseline})


st.set_page_config(page_title="VT ReviewDesk 데모", layout="wide")
model, preprocessing, threshold, info = model_bundle()
row, pre, natural_mask, raw = sample(preprocessing)

st.title("VT ReviewDesk 1.3.0 · 클론 데모")
st.caption(f"검증(val) 경보 `{row['event']}` · 공식 라벨 {'실제 VT' if row['target'] else '오경보'} · "
           f"고정 B0 seed {info['seed']} · 가중치 SHA256 `{info['checkpoint_sha256'][:12]}…` 확인 · "
           f"임계값 {threshold:.4f} · 연구용 점수이며 진단이 아닙니다.")

st.sidebar.header("비교할 입력")
kept = [name for i, name in enumerate(CHANNELS)
        if natural_mask[i] and st.sidebar.checkbox(LABELS[name], value=True, key=f"use_{name}")]
mask = np.array([name in kept for name in CHANNELS])
baseline = st.sidebar.selectbox("구간 대체 기준값", ["zero", "channel_median", "linear"])

left, right = st.columns([1, 2])
with left:
    full, gate = run_demo.score(model, pre, natural_mask)
    st.metric("전체 입력 점수", f"{full:.4f}", STATES["alarm_support" if full >= threshold else "suspected_false_alarm"],
              delta_color="off")
    if not mask[:2].any():
        st.warning("ECG가 하나도 없으면 점수를 내지 않습니다 (판단 보류).")
        selected = None
    else:
        selected, _ = run_demo.score(model, pre, mask)
        st.metric("선택 조합 점수", f"{selected:.4f}",
                  f"{STATES['alarm_support' if selected >= threshold else 'suspected_false_alarm']} · Δ {selected - full:+.4f}",
                  delta_color="off")
    st.markdown("**입력 조합 표**")
    table = combination_table()
    st.dataframe([{"입력": c["inputs"], "점수": round(c["score"], 4), "판정": STATES[c["state"]]} for c in table],
                 hide_index=True, width="stretch")
    st.caption("게이트 가중치(전체 입력): " + " · ".join(f"{LABELS[n]} {w:.3f}" for n, w in zip(CHANNELS, gate)))

with right:
    t = np.arange(2500) / 250 - 10
    result = occlusion(model, pre, mask, baseline, tuple(mask.tolist())) if selected is not None else None
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                           subplot_titles=[LABELS[n] for n in CHANNELS])
    for i, name in enumerate(CHANNELS):
        figure.add_trace(go.Scatter(x=t, y=raw[i], line=dict(width=1, color="#444" if mask[i] else "#bbb"),
                                    name=LABELS[name], showlegend=False), row=i + 1, col=1)
        if result is not None and result["channel_maps"][i]["values"] is not None:
            values = np.asarray(result["channel_maps"][i]["values"])
            low, high = np.nanmin(raw[i]), np.nanmax(raw[i])
            figure.add_trace(go.Heatmap(x=t, y=[low, high], z=[values, values], zmid=0, colorscale="RdBu_r",
                                        opacity=0.35, showscale=i == 0, colorbar=dict(title="Δscore")),
                             row=i + 1, col=1)
    figure.update_layout(height=620, margin=dict(l=10, r=10, t=30, b=10))
    figure.update_xaxes(title_text="경보 기준 시간(초)", row=3, col=1)
    st.plotly_chart(figure, width="stretch")
    if result is not None:
        st.caption(f"시간 구간 영향: 1초 창·0.5초 간격으로 {result['perturbation_count']}번 대체. "
                   "빨강(+)은 그 구간이 점수를 높이는 쪽, 파랑(−)은 낮추는 쪽입니다. 임상 원인이 아닙니다.")
