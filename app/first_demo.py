"""EMG · PPG · IMU 신호와 융합 가중치 — 저장 데이터 기반 연구 시연 (Streamlit 1차 시연 앱).

실행(프로젝트 루트에서): python -m streamlit run app\\first_demo.py
새 학습·Test 평가·SQI/필터 튜닝 없음. 원본 데이터·checkpoint·기존 결과는 읽기 전용이다.
"""
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference as inf

MODS = inf.MODALITIES                      # 모델 내부 순서 [EMG, IMU, PPG]
ORDER = inf.DISPLAY_ORDER                  # 화면 순서 [EMG, PPG, IMU]
IDX = {m: i for i, m in enumerate(MODS)}   # 이름 -> 모델 내부 위치
STATE_KO = {"normal": "정상", "noise": "Gaussian 잡음", "missing": "결손"}
COLORS = {"EMG": "#c0392b", "PPG": "#1f77b4", "IMU": "#27864a"}

st.set_page_config(page_title="EMG·PPG·IMU 융합 가중치 시연", layout="wide")


@st.cache_resource(show_spinner="validation 210개 window 로딩·전처리 중 (저장된 통계 사용, 최초 1회)")
def get_ctx():
    return inf.load_context()


@st.cache_resource(show_spinner=False)
def get_clean(_ctx):
    return inf.clean_results(_ctx)


def fmt(x, nd=4, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{x:.1f}%" if pct else f"{x:.{nd}f}"


# ---------------- 세션 상태 / 프리셋 ----------------
for m in MODS:
    st.session_state.setdefault(f"state_{m}", "normal")
    st.session_state.setdefault(f"sigma_{m}", 0.5)
st.session_state.setdefault("seed", 101)
st.session_state.setdefault("history", [])


def set_preset(states=None, sigmas=None):
    for m in MODS:
        st.session_state[f"state_{m}"] = (states or {}).get(m, "normal")
        st.session_state[f"sigma_{m}"] = (sigmas or {}).get(m, 0.5)


PRESETS = {"모두 정상": ({}, {}), "PPG 잡음 0.5": ({"PPG": "noise"}, {"PPG": 0.5}), "PPG 잡음 1.0": ({"PPG": "noise"}, {"PPG": 1.0}),
           "EMG 결손": ({"EMG": "missing"}, {}), "PPG 결손": ({"PPG": "missing"}, {}), "IMU 결손": ({"IMU": "missing"}, {}),
           "모두 결손": ({m: "missing" for m in MODS}, {})}

ctx = get_ctx()
clean = get_clean(ctx)

# ---------------- 헤더 ----------------
st.title("EMG · PPG · IMU 신호와 융합 가중치")
st.caption("저장 데이터 시연 · PPG 근사 정렬 · Clean 학습 모델")
with st.expander("실험 정보 · 해석 한계"):
    st.markdown(
        "- 저장 데이터 기반 연구 시연이며 실시간 측정·의료 진단이 아니다.\n"
        "- PPG는 종료 시점 일치를 가정한 **근사 정렬**이며 검증되지 않았다.\n"
        "- 현재 모델은 **Clean 학습 모델**이라 잡음·결손은 학습 분포 밖 입력이다. 합성 조건이며 실제 센서 고장이 아니다.\n"
        "- 잡음은 필터·정규화 **후** 입력에 더한다(08/09와 동일). sigma는 정규화 입력 단위이며 물리적 고장 강도가 아니다.\n"
        "- q_PPG_band는 0.5~8 Hz 밖 에너지 비율 기반 대리 점수이며 정확도 확률·일반적 품질이 아니다. 학습 후 추가한 품질 항이며 정식 M3가 아니다.\n"
        "- EMG/IMU 품질은 아직 계산하지 않는다(계산상 q=1을 품질 100점으로 보지 않는다).\n"
        "- Availability는 입력이 융합에 참여하는지 여부이며 신호 품질·PPG 시간 동기화와 별개다.\n"
        "- 화면 파형은 모델 입력(필터·정규화 후)이며 표시 채널 선택은 모델 입력을 바꾸지 않는다.\n"
        "- 가중치는 내부 융합 비중이다. 모델 내부 순서 [EMG, IMU, PPG]를 이름으로 매핑해 표시한다.")

# ---------------- 사이드바 ----------------
with st.sidebar:
    st.header("빠른 설정")
    st.button("Clean으로 초기화", on_click=set_preset, width="stretch", type="primary")
    pcols = st.columns(2)
    for k, (name, (s_, g_)) in enumerate(PRESETS.items()):
        pcols[k % 2].button(name, on_click=set_preset, args=(s_, g_), key=f"preset_{name}", width="stretch")
    st.caption("프리셋은 설정만 바꾸며 전체 평가는 자동 실행되지 않는다.")
    st.header("센서 상태")
    for m in ORDER:
        st.radio(m, list(STATE_KO), format_func=lambda k: STATE_KO[k], key=f"state_{m}", horizontal=True)
        if st.session_state[f"state_{m}"] == "noise":
            st.slider(f"{m} 잡음 sigma", 0.0, 1.0, step=0.05, key=f"sigma_{m}")
    with st.expander("고급 설정 (seed)"):
        st.number_input("잡음 seed", min_value=0, max_value=10**6, step=1, key="seed")
    st.header("모델")
    variant = st.radio("모델 변형", list(inf.VARIANTS), format_func=lambda k: inf.VARIANTS[k], index=0, key="variant")
    if variant == "G3_q1":
        st.caption("q=1: 계산된 PPG 품질 점수가 융합에 **반영되지 않는다**.")
    else:
        st.caption("같은 G3 + 기존 q_PPG_band (학습 후 추가한 품질 항).")

states = {m: st.session_state[f"state_{m}"] for m in MODS}
# 잡음 상태가 아닌 센서의 sigma는 계산에 쓰지 않는다(0으로 고정).
sigmas = {m: (float(st.session_state.get(f"sigma_{m}", 0.5)) if states[m] == "noise" else 0.0) for m in MODS}
seed = int(st.session_state["seed"])
any_noise = any(s == "noise" for s in states.values())
if any_noise or any(s == "missing" for s in states.values()):
    st.warning("현재 조건은 **탐색용 손상 조건**이다(합성 잡음·입력 제거). 실제 센서 고장 데이터가 아니다.")


def cfg_snapshot():
    return {"states": dict(states), "sigma": {m: (sigmas[m] if states[m] == "noise" else None) for m in MODS}, "seed": seed if any_noise else None}


tabA, tabB = st.tabs(["A. 개별 window 시연", "B. validation 강건성 평가"])

# =========================================================== A
with tabA:
    vdf = ctx.val_df
    c1, c2, c3 = st.columns(3)
    subjects = sorted(vdf["subject_num"].unique())
    subj = c1.selectbox("Subject", subjects, format_func=lambda s: f"S{int(s):02d}", key="sel_subject")
    tasks = sorted(vdf[vdf["subject_num"] == subj]["task_order"].unique())
    task = c2.selectbox("Trial (task_order)", tasks, format_func=lambda t: f"{t} · {inf.TASK_NAMES[t]}", key="sel_task",
                        help="manifest의 task_order 식별자이며 실제 수행 순서를 뜻하지 않는다.")
    sub = vdf[(vdf["subject_num"] == subj) & (vdf["task_order"] == task)].sort_values("t_sec")
    tsec = c3.selectbox("RPE 기록 시점", sub["t_sec"].tolist(), format_func=lambda t: f"{int(t) // 60:02d}:{int(t) % 60:02d}  (t={int(t)} s)", key="sel_t")
    row = sub[sub["t_sec"] == tsec].iloc[0]
    wid = row["window_id"]
    i = ctx.wids.index(wid)
    st.caption(f"window ID: `{wid}` · 입력 구간: RPE 기록 시점 직전 10초 · 선택지는 Fold 1 validation 210개(Subject 3·10·19·29·31)에서만 구성")

    X, av = inf.build_inputs(ctx, states, sigmas, seed, idx=i)
    res = inf.run_variants(ctx, X, av)
    r = res[variant]
    cr = clean[variant]
    avail_vec = av[0].numpy()
    all_missing = not avail_vec.any()
    t_axis = lambda n: np.linspace(-inf.WIN_SEC, 0, n, endpoint=False)  # noqa: E731
    left, right = st.columns([65, 35], gap="large")
    SHADES = {"EMG": ["#c0392b", "#e67e22", "#8e2b20", "#e74c3c"], "IMU": ["#1e7a46", "#4caf72", "#14532d"], "PPG": ["#1f77b4"]}

    def trace_plot(title, series, key):
        """series: [(label, clean_y, cur_y, color)] — 모델 입력(필터·정규화 후)을 표시. 선택 채널은 표시만 바꾼다."""
        fig = go.Figure()
        for label, cy, uy, col in series:
            if uy is not None and not np.array_equal(cy, uy):
                fig.add_trace(go.Scattergl(x=t_axis(len(cy)), y=cy, mode="lines", name=f"{label} (Clean)", line=dict(color="#b0b0b0", width=1)))
                fig.add_trace(go.Scattergl(x=t_axis(len(uy)), y=uy, mode="lines", name=f"{label} (현재 조건)", line=dict(color=col, width=1)))
            else:
                fig.add_trace(go.Scattergl(x=t_axis(len(cy)), y=cy, mode="lines", name=label, line=dict(color=col, width=1)))
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="RPE 직전 10초 (s, 0 = RPE 기록 시점)", yaxis_title="정규화 입력",
                          legend=dict(orientation="h", y=1.18, x=0))
        st.plotly_chart(fig, width="stretch", key=key)

    with left:
        st.markdown(f"##### <span style='color:{COLORS['EMG']}'>■</span> EMG", unsafe_allow_html=True)
        if states["EMG"] == "missing":
            st.error("EMG 결손 — 입력 없음(0 파형으로 표시하지 않음). 모델에서 제외된다.")
        else:
            chs = st.multiselect("표시 채널 (표시만 바꿈, 모델 입력은 6채널 그대로)", inf.EMG_NAMES, default=inf.EMG_NAMES[:1], key="emg_ch")
            ser = [(c, ctx.X_CLEAN["EMG"][i, inf.EMG_NAMES.index(c)].numpy(), X["EMG"][0, inf.EMG_NAMES.index(c)].numpy(), SHADES["EMG"][n % 4]) for n, c in enumerate(chs[:4])]
            if ser:
                trace_plot("EMG", ser, "plot_emg")
        st.markdown(f"##### <span style='color:{COLORS['PPG']}'>■</span> PPG  <small>(시간축은 종료 시점 일치 가정에 따른 근사)</small>", unsafe_allow_html=True)
        if states["PPG"] == "missing":
            st.error("PPG 결손 — 입력 없음(0 파형으로 표시하지 않음). 모델에서 제외된다.")
        else:
            trace_plot("PPG", [("PPG", ctx.X_CLEAN["PPG"][i, 0].numpy(), X["PPG"][0, 0].numpy(), COLORS["PPG"])], "plot_ppg")
        st.markdown(f"##### <span style='color:{COLORS['IMU']}'>■</span> IMU", unsafe_allow_html=True)
        if states["IMU"] == "missing":
            st.error("IMU 결손 — 입력 없음(0 파형으로 표시하지 않음). 모델에서 제외된다.")
        else:
            d1, d2, d3 = st.columns(3)
            pos = d1.selectbox("위치", inf.IMU_POSITIONS, key="imu_pos")
            kind = d2.selectbox("센서", inf.IMU_KINDS, key="imu_kind")
            axes = d3.multiselect("축 (표시만 바꿈)", list("xyz"), default=list("xyz"), key="imu_axes")
            ser = []
            for a in axes:
                k = (inf.IMU_POSITIONS.index(pos) * 3 + inf.IMU_KINDS.index(kind)) * 3 + "xyz".index(a)
                ser.append((f"{pos} {kind}_{a}", ctx.X_CLEAN["IMU"][i, k].numpy(), X["IMU"][0, k].numpy(), SHADES["IMU"]["xyz".index(a)]))
            if ser:
                trace_plot("IMU", ser, "plot_imu")

    with right:
        st.markdown("##### Signal Quality")
        qa, qb, qc = st.columns(3)
        qa.markdown("**EMG**"); qa.markdown("미산출")
        qc.markdown("**IMU**"); qc.markdown("미산출")
        qb.markdown("**PPG**")
        if states["PPG"] == "missing":
            qb.markdown("N/A")
        else:
            qv = float(res["q_ppg"][0])
            st.markdown(f"**PPG 대역 품질 지표**  \n<span style='font-size:1.6rem;color:{COLORS['PPG']}'>q = {qv:.3f}</span>", unsafe_allow_html=True)
            st.progress(min(max(qv, 0.0), 1.0))
            st.caption("대역 기반 대리 점수 · 정확도 확률 아님" + (" · **융합 미반영**(q=1 모델)" if variant == "G3_q1" else ""))
        st.markdown("##### Availability")
        st.markdown("  ".join(f"<span style='color:{COLORS[m]}'>**{m}**</span> {'✓ 사용' if avail_vec[IDX[m]] else '✗ 결손'}" for m in ORDER), unsafe_allow_html=True)
        st.caption("신호 품질과 별개인 입력 존재 여부(PPG ✓는 시간 동기화 증거가 아님)")

        st.markdown("##### Fusion Weight")
        if all_missing:
            st.error("모든 센서 입력 없음 — **판단 보류**. 융합 가중치·분류를 계산하지 않는다.")
        else:
            cur = [float(r["alpha"][0, IDX[m]]) * 100 for m in ORDER]
            cln = [float(cr["alpha"][i, IDX[m]]) * 100 for m in ORDER]
            for m, v, c in zip(ORDER, cur, cln):
                st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:baseline'><span style='color:{COLORS[m]};font-weight:600'>{m}</span>"
                            f"<span><span style='font-size:1.7rem;font-weight:700;color:{COLORS[m]}'>{v:.1f}%</span> "
                            f"<span style='font-size:0.8rem;color:#888'>Clean {c:.1f}%</span></span></div>", unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_bar(y=ORDER, x=cur, orientation="h", name="현재 조건", marker_color=[COLORS[m] for m in ORDER], width=0.5)
            fig.add_bar(y=ORDER, x=cln, orientation="h", name="Clean(보조)", marker_color="#d0d0d0", width=0.25)
            fig.update_layout(height=190, barmode="overlay", xaxis=dict(range=[0, 100], title="%"), yaxis=dict(autorange="reversed"),
                              margin=dict(l=10, r=10, t=5, b=10), legend=dict(orientation="h", y=1.25, x=0))
            st.plotly_chart(fig, width="stretch", key="plot_alpha")
            st.caption("**내부 융합 비중이며 인과적 중요도나 성능 기여율이 아닙니다.** (모델: " + inf.VARIANTS[variant] + ", 같은 모델의 Clean과 비교) 표시 합계는 반올림으로 100%와 다를 수 있음.")

        st.markdown("##### Actual RPE")
        st.metric("실제 기록된 Borg RPE (6–20)", f"{row['rpe_value']:g}")
        st.caption(f"{row['task_order']} · {int(tsec) // 60:02d}:{int(tsec) % 60:02d} 시점의 원본 기록값(보간·예측값 아님). 연구 내 운영 구간: {row['label']}")
        with st.expander("모델 출력(참고, 시연의 핵심 아님)"):
            if all_missing:
                st.write("판단 보류 (출력 없음)")
            else:
                p = r["probs"][0]
                st.write(f"예측 클래스: {inf.CLASS_ORDER[int(r['pred'][0])]} · 확률 Low {p[0]:.2f} / Moderate {p[1]:.2f} / High {p[2]:.2f} (Clean 학습 모델의 탐색 출력이며 검증된 진단이 아님)")

# =========================================================== B
with tabB:
    st.markdown("현재 사이드바 조건을 **버튼을 누른 시점에 고정**해 validation 210개 전체에 적용한다. 슬라이더 변경만으로는 평가하지 않는다.")
    st.caption("단일 fold(5 subjects) validation 탐색이다. 공식 Test 결과·통계적 유의성·실제 센서 고장 강건성이 아니며, 유리한 조건을 공식 설정으로 채택하지 않는다.")
    now = cfg_snapshot()

    def cfg_text(c):
        parts = []
        for m in ORDER:
            s = c["states"][m]
            parts.append(f"{m}: {STATE_KO[s]}" + (f" (σ={c['sigma'][m]:g})" if s == "noise" else ""))
        return " · ".join(parts) + (f" · seed {c['seed']}" if c["seed"] is not None else "")

    st.write("**현재 설정:** " + cfg_text(now))
    if st.button("현재 조건으로 validation 210개 평가", type="primary"):
        with st.spinner("210개 평가 중..."):
            res_all, summ = inf.evaluate(ctx, states, sigmas, seed, clean)
            run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            run_dir = inf.APP_RUNS / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            config = {"run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"), "kind": "validation exploration (공식 Test 결과 아님)",
                      "dataset": "Fold 1(0-based 0) validation 기본 집합 210개", "window_ids": ctx.wids, "subjects": sorted(int(s) for s in ctx.val_df["subject_num"].unique()),
                      "checkpoint": str(inf.CKPT_PATH), "checkpoint_sha256": ctx.ckpt_sha256, "model_state_hash": ctx.state_hash,
                      "settings": now, "noise": {"where": "필터·정규화 후 입력(08/09와 동일)", "rule": "SHA-256(window_id|모달리티|seed) -> numpy default_rng -> standard_normal x sigma", "applied_to_modalities": [m for m in MODS if states[m] == "noise"]},
                      "missing": "정규화 입력 0 + availability 0 (softmax 전 마스킹), 전체 결손이면 판단 보류",
                      "quality": {"variant_qPPG": "z_PPG = g_PPG + log(q_PPG_band), r_ref=%.12g, T=1, beta=1, EMG/IMU q=1" % ctx.r_ref, "variant_q1": "q=1 (기존 G3)"},
                      "ppg_alignment": "종료 시점 일치 가정(근사, 검증 안 됨)", "model_note": "Clean 학습 모델, 재학습·튜닝 없음"}
            with open(run_dir / "config.json", "w", encoding="utf-8") as fh:
                json.dump(config, fh, ensure_ascii=False, indent=1)
            with open(run_dir / "metrics.json", "w", encoding="utf-8") as fh:
                json.dump(summ, fh, ensure_ascii=False, indent=1)
            wl = pd.DataFrame({"window_id": ctx.wids, "subject": ctx.val_df["subject_num"].to_numpy(), "task_order": ctx.val_df["task_order"].to_numpy(),
                               "t_sec": ctx.val_df["t_sec"].to_numpy(), "actual_rpe": ctx.val_df["rpe_value"].to_numpy(), "true_class": ctx.val_df["label"].to_numpy(),
                               "q_PPG_band": res_all["q_ppg"]})
            name_of = lambda p: "ABSTAIN" if p < 0 else inf.CLASS_ORDER[int(p)]  # noqa: E731
            for v in inf.VARIANTS:
                wl[f"{v}_clean_pred"] = [name_of(p) for p in clean[v]["pred"]]
                wl[f"{v}_pred"] = [name_of(p) for p in res_all[v]["pred"]]
                for m in MODS:
                    wl[f"{v}_alpha_{m}"] = res_all[v]["alpha"][:, IDX[m]]
                for k, cn in enumerate(inf.CLASS_ORDER):
                    wl[f"{v}_prob_{cn}"] = res_all[v]["probs"][:, k]
            wl.to_csv(run_dir / "window_level.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame([{"variant": v, "clean_macro_f1": s["clean"]["macro_f1"], "cond_macro_f1": s["cond"]["macro_f1"], "drop": s["drop"], "retention_pct": s["retention_pct"],
                           "balanced_accuracy": s["cond"]["balanced_accuracy"], "qwk": s["cond"]["qwk"], "n_pred_changed": s["n_pred_changed"], "coverage": s["cond"]["coverage"]}
                          for v, s in summ.items()]).to_csv(run_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
            st.session_state["last_eval"] = {"cfg": now, "summary": summ, "run_id": run_id, "run_dir": str(run_dir)}
            st.session_state["history"].append({"run_id": run_id, "설정": cfg_text(now), **{f"{v} 조건 Macro F1": fmt(s["cond"]["macro_f1"]) for v, s in summ.items()}})

    ev = st.session_state.get("last_eval")
    if ev is None:
        st.info("아직 평가 결과가 없다. 위 버튼을 누르면 현재 설정이 고정되어 평가된다.")
    else:
        if ev["cfg"] != now:
            st.warning("⚠ 아래 결과는 **이전 설정**의 결과다. 현재 사이드바 설정과 다르므로 갱신이 필요하다.")
        st.write("**결과의 평가 설정:** " + cfg_text(ev["cfg"]))
        st.caption(f"run ID `{ev['run_id']}` · 저장: `{ev['run_dir']}` · validation 탐색 결과(공식 Test 아님)")
        summ = ev["summary"]
        rows = []
        for v, s in summ.items():
            c, k = s["clean"], s["cond"]
            rows.append({"모델 변형": inf.VARIANTS[v], "window/subject": f"{s['n_windows']}/{s['n_subjects']}", "Clean Macro F1": fmt(c["macro_f1"]), "조건 Macro F1": fmt(k["macro_f1"]),
                         "감소폭(Clean−조건)": fmt(s["drop"]), "유지율(%)": fmt(s["retention_pct"], pct=True), "Balanced Acc (Clean→조건)": f"{fmt(c['balanced_accuracy'])} → {fmt(k['balanced_accuracy'])}",
                         "QWK (Clean→조건)": f"{fmt(c['qwk'])} → {fmt(k['qwk'])}", "예측 변경 수/비율": "N/A" if s["n_pred_changed"] is None else f"{s['n_pred_changed']} / {s['pred_changed_fraction'] * 100:.1f}%",
                         "coverage": fmt(k["coverage"], 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("감소폭 = Clean F1 − 조건 F1, 유지율 = 조건 F1 / Clean F1 × 100 (자르지 않음, 음수·100% 초과 가능). 유지율만으로 강건성을 판단하지 말고 절대 성능을 함께 본다. "
                   "각 변형은 자신의 Clean 결과와 비교하며 두 변형은 동일한 손상 입력을 받는다.")
        if all(s["cond"]["coverage"] == 0 for s in summ.values()):
            st.error("모든 센서가 결손이라 판단 보류 — coverage 0, 분류 지표는 N/A (임의 예측으로 계산하지 않음).")
        st.markdown("**평균 융합 가중치 (조건 적용 후, 210개 평균)**")
        st.dataframe(pd.DataFrame([{"모델 변형": inf.VARIANTS[v], **{m: fmt(s["mean_alpha"][m]) for m in ORDER}} for v, s in summ.items()]), hide_index=True, width="stretch")
        for v, s in summ.items():
            with st.expander(f"클래스별 성능 · confusion matrix — {inf.VARIANTS[v]}"):
                if s["cond"]["per_class"] is None:
                    st.write("N/A (판단 보류가 있어 분류 지표를 계산하지 않음)")
                    continue
                pc = pd.DataFrame(s["cond"]["per_class"]); pcc = pd.DataFrame(s["clean"]["per_class"])
                st.dataframe(pc.merge(pcc[["class", "f1"]], on="class", suffixes=("", " (Clean)")).rename(columns={"f1": "f1 (조건)"}), hide_index=True, width="stretch")
                cc = st.columns(2)
                for col, (ttl, cm) in zip(cc, (("Clean", s["clean"]["confusion"]), ("현재 평가 조건", s["cond"]["confusion"]))):
                    f = go.Figure(go.Heatmap(z=cm, x=inf.CLASS_ORDER, y=inf.CLASS_ORDER, text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
                    f.update_layout(height=280, title=dict(text=ttl, font=dict(size=13)), xaxis_title="예측", yaxis_title="실제", yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=30))
                    col.plotly_chart(f, width="stretch", key=f"cm_{v}_{ttl}")
    if st.session_state["history"]:
        with st.expander(f"이번 세션 평가 이력 ({len(st.session_state['history'])}건, 탐색 이력이며 공식 설정 아님)"):
            st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, width="stretch")
