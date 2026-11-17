"""04_vt_b1_quality_fusion.ipynb 생성기 (공식 B1 = B0 + 실제 channel quality q, 준비 단계).
B0 Notebook(03_vt_b0_basic_fusion.ipynb)의 코드 셀 소스를 그대로 가져와(데이터·전처리·모델·dropout 동일성 보장) q 관련 셀만 새로 추가한다."""
import json, re, os
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
RUNFLAG = "True" if os.environ.get("VT_RUN_B1Q") == "1" else "False"
B0NB = json.load(open(ROOT / "03_vt_b0_basic_fusion.ipynb", encoding="utf-8"))
B0SRC = ["".join(c["source"]) for c in B0NB["cells"] if c["cell_type"] == "code"]
def pick(marker):
    m = [s for s in B0SRC if marker in s]; assert len(m) == 1, (marker, len(m)); return m[0]

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 04. 공식 B1 — B0 + 실제 channel quality q (준비 단계)

**기준 문서**: `VT_경보검토보조_팀공유_주제제안서_v1.0.1.hwpx`. **B1 = B0와 동일한 구조·데이터·학습 조건 + 실제 channel quality q.** B0와 B1 사이에서 바뀌는 것은 **quality tensor 하나뿐**이다(B0: 모든 available channel에서 `ones`, B1: 실제 q, availability 0이면 q = 0).

**q의 정의**: "해당 10초 channel이 *기술적으로 분석 가능한 품질*인지 나타내는 0~1 범위의 신호 상태 지표". 진단 확률이 아니다. q가 높다고 True VT라는 뜻이 아니고, q가 낮다고 False VT라는 뜻도 아니다. 모델 예측·라벨·VT 형태 자체는 q 계산에 쓰지 않는다.

**B0에서 그대로 가져온 것(코드 셀 소스를 B0 Notebook에서 복사)**: event inclusion(`a_II + a_V ≥ 1`), II/V/PLETH `[290 s, 300 s)` 250 Hz, ECG/PPG 전처리와 E0 Train-only 정규화, availability 판정(PPG flat 포함), 모델 클래스(shared ECG encoder + PPG encoder + embedding 64 + 같은 gate + 같은 head, 31,778 params), AdamW lr 1e-3 wd 1e-2 batch 64 max 60 patience 8 AMP, seeds 2026/2027/2028, Validation AUPRC checkpoint 선택, channel dropout(0.15/0.15/0.15, ECG 최소 1개), noise augmentation 없음. B0 checkpoint·결과는 읽기만 한다.

**Hard availability와 soft quality는 분리**: `a`는 기존 hard unusable 정의로만 0이 된다. q가 낮다는 이유로 `a`를 0으로 바꾸지 않는다. q 통계는 available channel만 대상으로 하고, availability와 quality를 하나의 값으로 합치지 않는다. Train 중 channel dropout으로 꺼진 channel은 `a = 0`, `q = 0`이다(입력 tensor도 0).

**Test 정책**: `TEST_EVALUATION_ENABLED = False`. 이 단계는 q 설계·감사·fairness 검증·GPU smoke까지이며 B1 본 학습은 하지 않는다(`RUN_B1_FULL_TRAINING = False`). q 설계에는 Train의 라벨 무관 통계만 쓰고 Validation 성능으로 q를 조정하지 않는다(Validation은 분포 감사에만 사용).
""")

md("## 1. 설정 (B0 Notebook의 설정 셀 + B1 경로)")
cfg = pick("RUN_B0_FULL_TRAINING      =")
cfg = re.sub(r"RUN_B0_FULL_TRAINING\s+= \w+\s+#[^\n]*", "RUN_B1_FULL_TRAINING      = False   # True일 때만 B1 3-seed 본 학습 (Validation 전용)", cfg)
old_dirs = 'RES, CKPT, FIG = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion", PROJ / "figures" / "b0_basic_fusion"'
assert old_dirs in cfg
cfg = cfg.replace(old_dirs, 'B0RES, B0CKPT = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion"       # B0 (수정 금지, 읽기만)\n'
                  'RES, CKPT, FIG = PROJ / "results" / "b1_quality_fusion", PROJ / "checkpoints" / "b1_quality_fusion", PROJ / "figures" / "b1_quality_fusion"')
assert "RUN_B1_FULL_TRAINING" in cfg and "RUN_B0" not in cfg
cfg = cfg.replace("RUN_B1_FULL_TRAINING      = False", "RUN_B1_FULL_TRAINING      = " + RUNFLAG)
code(cfg)
md("## 2. Event metadata / 3. 원신호 window 읽기 / 4. usable 판정 (B0와 동일 코드)")
code(pick("ev = pd.read_csv(E0RES")); code(pick("N = len(ev); RAW")); code(pick("fin = np.isfinite(RAW)"))
md("## 5. 전처리 (B0와 동일 코드: ECG = E0 그대로, PPG = 0.5–8 Hz + median/MAD + ±10 clip)")
code(pick("def fill_nf(x)"))
md("## 6. B0 dataset 요약 · DS 텐서 (B0와 동일 코드)")
code(pick('SPL = ["train"')); code(pick("def split_t(sp)"))

md("""
## 7. Channel quality q — 정의

각 *available* channel(II, V, PLETH)의 `[290, 300)` **raw window**(non-finite만 선형 보간한 값; 전처리 필터·정규화 이전)에서 기술 품질 component를 계산해 0(매우 나쁨) ~ 1(정상) subscore로 바꾸고, **동일 가중 geometric mean**으로 결합한다: `q = exp(mean_c log(max(s_c, 0.01)))`. 아무 component도 가중치 튜닝에 쓰이지 않는다. Geometric mean은 하나의 심각한 defect(`s = 0` → 0.01로 floor)가 있으면 전체 q를 크게 낮추되(6개 component 중 하나가 0이면 q ≈ 0.46, 둘이면 ≈ 0.21) 0으로 만들지는 않는다. `a = 0`인 channel은 `q = 0`으로 저장하고 q 통계에서 제외한다.

| component | 정의 | subscore 매핑 | 매핑 기준 |
|---|---|---|---|
| finite_ratio | finite sample 비율 | `clip((r − 0.90)/0.10, 0, 1)` | 고정(기존 hard 규칙 10%와 일치) |
| long_constant_ratio | 1초(250 sample) 이상 *정확히 같은 값*이 이어진 구간의 sample 비율 | `1 − clip(r/0.5, 0, 1)` | 고정 |
| flatness | 10개 1초 segment 중 `ptp ≤ 1e-3 × window ptp`인 비율 | `1 − clip(r/0.5, 0, 1)` | 고정 |
| extreme_repeat | 최댓값 또는 최솟값이 반복되는 sample 비율(clipping/포화) | `1 − clip((r − 0.01)/0.09, 0, 1)` | 고정 |
| baseline_drift_ratio | `P(<0.5 Hz) / P(≤ F_hi)` (ECG F_hi = 40 Hz, PPG 8 Hz; Welch nperseg 1024) | `1 − clip((x − p50)/(p99 − p50), 0, 1)` | **Train** 해당 channel의 p50/p99 |
| hf_noise_ratio | ECG `P(>40 Hz)/P(≥0.5 Hz)`, PPG `P(>8 Hz)/P(≥0.5 Hz)` | 위와 동일 | **Train** p50/p99 |
| pulsatility (PPG만) | 0.5–8 Hz 대역 전력 중 지배 주파수 f0(0.5–4 Hz)와 2·f0 주변 ±0.3 Hz의 비율(spectral concentration) | `clip((x − p01)/(p50 − p01), 0, 1)` | **Train** p01/p50 |

*절대 amplitude는 어떤 component에도 쓰지 않는다*(모든 값이 비율 또는 window 내 상대량). 따라서 ECG의 큰 진폭, PPG의 NU/mV 단위 자체는 q에 직접 들어가지 않는다(단, 정확히 같은 값의 반복·포화 같은 양자화 현상은 단위별로 다를 수 있어 8절에서 단위 의존성을 점검한다). PPG의 pulsatility는 불규칙한 맥파(실제 부정맥 포함)를 낮게 평가할 수 있어 True VT 보호 검사(9절)에서 라벨별로 확인한다. 매핑 상수는 Train의 라벨 무관 분포 또는 고정값이며, Validation/Test 분포나 성능으로 정하지 않는다.
""")
code(r'''
FHI = {0: 40.0, 1: 40.0, 2: 8.0}
def run_const_ratio(x, L=250):
    ch = np.r_[True, np.diff(x) != 0, True]; idx = np.flatnonzero(ch); lens = np.diff(idx); return float(lens[lens >= L].sum() / len(x))
def raw_feats(X, k):
    """X: (n,T) 보간된 raw window (float64) → component DataFrame"""
    n = len(X); Xd = X - X.mean(1, keepdims=True); f, P = welch(Xd, fs=FS, nperseg=1024, axis=1); fhi = FHI[k]
    seg = X.reshape(n, 10, -1); sp = seg.max(2) - seg.min(2); wp = (X.max(1) - X.min(1))[:, None]
    d = dict(longconst=[run_const_ratio(x) for x in X], flat=(sp <= 1e-3 * wp).mean(1), extreme=[max((x == x.max()).mean(), (x == x.min()).mean()) for x in X],
             drift=P[:, f < 0.5].sum(1) / np.maximum(P[:, f <= fhi].sum(1), 1e-30), hf=P[:, f > fhi].sum(1) / np.maximum(P[:, f >= 0.5].sum(1), 1e-30))
    if k == 2:
        band = (f >= 0.5) & (f <= 8); f0s = f[(f >= 0.5) & (f <= 4)]; f0 = f0s[np.argmax(P[:, (f >= 0.5) & (f <= 4)], 1)]
        near = (np.abs(f[None, :] - f0[:, None]) <= 0.3) | (np.abs(f[None, :] - 2 * f0[:, None]) <= 0.3)
        d["puls"] = (P * (near & band[None, :])).sum(1) / np.maximum(P[:, band].sum(1), 1e-30)
    return pd.DataFrame(d)
t = time.time(); FE = {}; nfin_all = (~np.isfinite(RAW)).sum(-1)
for k in range(3):
    idx = np.flatnonzero(inc & A[:, k]); X = np.stack([fill_nf(RAW[i, k]) for i in idx]); df = raw_feats(X, k)
    df.insert(0, "finite", 1 - nfin_all[idx, k] / N_SAMP); df.index = idx; FE[k] = df
print(f"component 계산 {time.time()-t:.0f}s |", {CH_NAMES[k]: len(FE[k]) for k in FE})

# Train-only 매핑 통계 (라벨 무관)
trn = (ev.split == "train").values; QST = {}
for k in range(3):
    tr_idx = [i for i in FE[k].index if trn[i]]; d = FE[k].loc[tr_idx]
    QST[CH_NAMES[k]] = dict(n_train_windows=len(tr_idx), drift=dict(p50=float(d.drift.quantile(.5)), p99=float(d.drift.quantile(.99))), hf=dict(p50=float(d.hf.quantile(.5)), p99=float(d.hf.quantile(.99))))
    if k == 2: QST[CH_NAMES[k]]["puls"] = dict(p01=float(d.puls.quantile(.01)), p50=float(d.puls.quantile(.5)))
def subscores(d, name):
    st = QST[name]; hi = lambda x, a, b: 1 - np.clip((x - a) / max(b - a, 1e-12), 0, 1)
    s = pd.DataFrame(index=d.index)
    s["finite"] = np.clip((d.finite - 0.90) / 0.10, 0, 1); s["longconst"] = 1 - np.clip(d.longconst / 0.5, 0, 1); s["flat"] = 1 - np.clip(d.flat / 0.5, 0, 1)
    s["extreme"] = 1 - np.clip((d.extreme - 0.01) / 0.09, 0, 1); s["drift"] = hi(d.drift, st["drift"]["p50"], st["drift"]["p99"]); s["hf"] = hi(d.hf, st["hf"]["p50"], st["hf"]["p99"])
    if "puls" in d: s["puls"] = np.clip((d.puls - st["puls"]["p01"]) / max(st["puls"]["p50"] - st["puls"]["p01"], 1e-12), 0, 1)
    return s
SUB, Q = {}, np.zeros((N, 3), np.float32)
for k in range(3):
    s = subscores(FE[k], CH_NAMES[k]); SUB[k] = s; q = np.exp(np.log(np.clip(s.values, 0.01, 1)).mean(1)); Q[FE[k].index, k] = q.astype(np.float32); SUB[k]["q"] = q
assert (Q[~A] == 0).all() and (Q[inc][A[inc]] > 0).all() and (Q <= 1).all()
for sp in SPL: DS[sp]["q"] = torch.from_numpy(Q[((ev.split == sp) & ev.in_B0).values])
json.dump(dict(train_only_statistics=QST, note="drift/hf/puls 매핑에만 Train 분포 사용; 나머지 component는 고정 상수. Validation/Test 분포·라벨·성능은 사용하지 않음"), open(RES / "quality_train_stats.json", "w"), indent=2)
json.dump(dict(definition="technical signal-state index in [0,1]; NOT a diagnostic probability", computed_on="raw [290,300) window, non-finite linearly interpolated (before filtering/normalization)", channels=CH_NAMES,
               components_ecg=["finite", "longconst", "flat", "extreme", "drift", "hf"], components_ppg=["finite", "longconst", "flat", "extreme", "drift", "hf", "puls"],
               combine="equal-weight geometric mean of subscores, each floored at 0.01", unavailable="a=0 -> q=0; excluded from q statistics", mapping_constants=dict(finite=[0.90, 1.0], longconst_zero_at=0.5, flat_rule="segment ptp<=1e-3*window ptp, zero_at=0.5", extreme=[0.01, 0.10], drift_hf="1 at Train p50 -> 0 at Train p99", puls="0 at Train p01 -> 1 at Train p50"),
               not_used=["label", "model prediction", "absolute amplitude", "PPG unit", "Validation/Test statistics"], availability_rule_unchanged="a=0 only by B0 hard-unusable definition"), open(RES / "quality_config.json", "w"), indent=2)
print(json.dumps(QST, indent=1)[:900])
pd.concat([SUB[k].assign(channel=CH_NAMES[k], event=ev.event.values[SUB[k].index], split=ev.split.values[SUB[k].index], label=ev.label.values[SUB[k].index]) for k in range(3)]).to_csv(RES / "quality_components_by_event.csv", index=False)
''')

md("""
## 8. Quality audit — Train / Validation q 분포 (available channel만)
Validation은 분포 감사에만 쓰며 q 설계에는 쓰지 않았다(매핑 통계는 위에서 Train만으로 고정). PPG는 단위(NU/mV)별 q도 확인한다.
""")
code(r'''
def qdf(split):
    rows = []
    for k in range(3):
        for i in FE[k].index:
            if ev.split[i] == split: rows.append((i, CH_NAMES[k], float(Q[i, k]), int(ev.label[i]), ev.ppg_unit[i] if k == 2 else ""))
    return pd.DataFrame(rows, columns=["i", "channel", "q", "label", "unit"])
QD = {sp: qdf(sp) for sp in ("train", "validation")}
agg = lambda g: pd.Series(dict(n=len(g), mean=g.q.mean(), std=g.q.std(), median=g.q.median(), p05=g.q.quantile(.05), p25=g.q.quantile(.25), p75=g.q.quantile(.75), p95=g.q.quantile(.95)))
QS = pd.concat({sp: QD[sp].groupby("channel").apply(agg) for sp in QD}, names=["split", "channel"]).reset_index(); QS.to_csv(RES / "quality_summary.csv", index=False)
print(QS.round(4).to_string(index=False))
print("\n[PPG q by unit]"); print(pd.concat({sp: QD[sp][QD[sp].channel == "PLETH"].groupby("unit").apply(agg) for sp in QD}, names=["split", "unit"]).round(4).to_string())
fig, axs = plt.subplots(2, 3, figsize=(13, 5.5))
for r_, sp in enumerate(("train", "validation")):
    for c_, ch in enumerate(CH_NAMES):
        axs[r_, c_].hist(QD[sp][QD[sp].channel == ch].q, bins=40, range=(0, 1)); axs[r_, c_].set_title(f"{sp} | {ch} q (available only)", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "quality_distribution_by_channel.png", dpi=100); plt.show()
''')

md("""
## 9. Label shortcut 검사 · True VT 보호 검사 · quality-only diagnostic
**q가 라벨 단서가 되는가**: channel별 True/False q 분포, q 단독 AUROC, component별 AUROC(≈0.5이어야 함), 그리고 `q_II, q_V, q_PPG, a_II, a_V, a_PPG`만 쓰는 Logistic Regression(Train 학습, Validation 평가; 공식 B1 아님)을 availability-only와 비교한다. **True VT 보호**: Train True VT에서 q 분포·낮은 q 비율·component별 subscore를 False와 비교하고, q가 낮은 True VT를 시각 확인한다. 정상적으로 읽을 수 있는 True VT가 반복적으로 q가 낮다면 q 정의를 *waveform 논리로* 수정해야 한다(Validation 성능을 보고 조정하지 않는다).
""")
code(r'''
rows = []
for sp in QD:
    for ch in CH_NAMES:
        g = QD[sp][QD[sp].channel == ch]
        for lb in (1, 0): gg = g[g.label == lb]; rows.append(dict(split=sp, channel=ch, label="True" if lb else "False", n=len(gg), mean_q=gg.q.mean(), median_q=gg.q.median(), frac_q_lt_0p5=(gg.q < 0.5).mean(), frac_q_lt_0p3=(gg.q < 0.3).mean(),
                                                                single_q_AUROC_for_True=roc_auc_score(g.label, g.q) if g.label.nunique() > 1 else np.nan))
QL = pd.DataFrame(rows); QL.to_csv(RES / "quality_by_label.csv", index=False); print(QL.round(4).to_string(index=False))
print("\n[component subscore별 단독 AUROC for True (Train; 0.5 = 라벨 정보 없음)]")
cr = []
for k in range(3):
    s = SUB[k]; lab_k = ev.label.values[s.index]; tr_ = trn[s.index]
    for c in s.columns: cr.append(dict(channel=CH_NAMES[k], component=c, AUROC_train=roc_auc_score(lab_k[tr_], s[c].values[tr_]), mean_True=s[c].values[tr_ & (lab_k == 1)].mean(), mean_False=s[c].values[tr_ & (lab_k == 0)].mean()))
CR = pd.DataFrame(cr); print(CR.round(4).to_string(index=False)); CR.to_csv(RES / "quality_component_vs_label_train.csv", index=False)
fig, axs = plt.subplots(2, 3, figsize=(13, 5.5))
for r_, sp in enumerate(("train", "validation")):
    for c_, ch in enumerate(CH_NAMES):
        g = QD[sp][QD[sp].channel == ch]; axs[r_, c_].boxplot([g[g.label == 0].q, g[g.label == 1].q], tick_labels=["False", "True"], showfliers=True); axs[r_, c_].set_title(f"{sp} | {ch} q by label", fontsize=9); axs[r_, c_].set_ylim(0, 1.02)
plt.tight_layout(); plt.savefig(FIG / "quality_true_vs_false.png", dpi=100); plt.show()
# PPG unit dependence (Train)
g = QD["train"][QD["train"].channel == "PLETH"]; print("\nPPG q: NU vs mV (Train) mean %.3f vs %.3f | NU-vs-mV AUROC(q→mV) %.3f" % (g[g.unit == "NU"].q.mean(), g[g.unit == "mV"].q.mean(), roc_auc_score((g.unit == "mV").astype(int), g.q)))

# quality-only / availability-only diagnostic (공식 B1 아님)
from sklearn.linear_model import LogisticRegression
def feat_qa(d, with_q=True): return np.c_[d["q"].numpy(), d["a"].numpy()] if with_q else d["a"].numpy()
ytr_, yva_ = DS["train"]["y"].numpy().astype(int), DS["validation"]["y"].numpy().astype(int); DIAG = {}
for nm, wq in (("quality+availability", True), ("availability_only", False)):
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(feat_qa(DS["train"], wq), ytr_); pv = lr.predict_proba(feat_qa(DS["validation"], wq))[:, 1]
    DIAG[nm] = dict(val_auroc=float(roc_auc_score(yva_, pv)), val_auprc=float(average_precision_score(yva_, pv)), coef=lr.coef_[0].round(4).tolist())
b0av = json.load(open(B0RES / "b0_availability_only_diagnostic.json"))
DIAG["b0_saved_availability_only_reference"] = dict(val_auroc=b0av["val_auroc"], val_auprc=b0av["val_auprc"]); DIAG["val_prevalence"] = float(yva_.mean())
DIAG["inputs_quality_plus_availability"] = ["q_II", "q_V", "q_PPG", "a_II", "a_V", "a_PPG"]; DIAG["note"] = "진단용이며 공식 B1이 아님. Train 학습·Validation 평가. amplitude/unit/component 개별값 미사용"
json.dump(DIAG, open(RES / "quality_only_diagnostic.json", "w"), indent=2); print("\n", json.dumps({k: v for k, v in DIAG.items() if k != "note"}, indent=1))
''')

md("""
## 10. 낮은 q 사례 시각 검사 (Train)
낮은 q True VT / False VT 각각 q가 가장 낮은 (event, channel) 8건의 raw 파형을 그린다. 확인할 것: 낮은 q가 실제 technical defect(flat, 포화, drift, 잡음, 접촉 불량)를 반영하는가, 읽을 수 있는 VT 형태를 bad quality로 오판하지 않는가.
""")
code(r'''
tt = np.arange(N_SAMP) / FS
def low_q(label, n=8):
    rows = [(i, k, Q[i, k]) for k in range(3) for i in FE[k].index if trn[i] and ev.label[i] == label]; rows.sort(key=lambda r: r[2]); out = []
    for i, k, q in rows[:n]: s = SUB[k].loc[i].drop("q"); out.append((i, k, q, s.idxmin(), s.round(2).to_dict()))
    return out
def plot_low(rows, title, fname):
    fig, axs = plt.subplots(len(rows), 1, figsize=(12, 1.9 * len(rows)), sharex=True)
    for ax, (i, k, q, w, s) in zip(axs, rows):
        ax.plot(tt, fill_nf(RAW[i, k]), lw=0.6); ax.set_title(f"{ev.event[i]} | {'True' if ev.label[i] else 'False'} VT | {CH_NAMES[k]} | q={q:.2f} | worst component={w}", fontsize=7, loc="left")
    fig.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(FIG / fname, dpi=95); plt.show()
LT, LF = low_q(1), low_q(0)
for nm, L in (("True VT", LT), ("False VT", LF)):
    print(f"[Train 낮은 q {nm} 8건]")
    for i, k, q, w, s in L: print(f"  {ev.event[i]} {CH_NAMES[k]:5s} q={q:.3f} worst={w:9s} subscores={s} | other-channel q={[round(float(Q[i, c]), 2) for c in range(3)]}")
plot_low(LT, "Train: lowest-q TRUE VT (channel-level)", "low_quality_true_vt_examples.png"); plot_low(LF, "Train: lowest-q FALSE VT (channel-level)", "low_quality_false_vt_examples.png")
lowfrac = QL[(QL.split == "train")][["channel", "label", "n", "frac_q_lt_0p5", "frac_q_lt_0p3"]]; print("\n[Train q<0.5 / q<0.3 비율 by label]"); print(lowfrac.round(4).to_string(index=False))
''')

md("""
## 11. B1 model · B0/B1 동일성 자동 검사
B1 model은 B0와 같은 클래스(`B0BasicFusion`)를 쓰고 `quality` 인자에 실제 q를 넘긴다 — 구조 차이가 있을 수 없다. 그래도 다음을 코드로 검사한다: event ID·availability mask·전처리 설정·architecture(state_dict 이름/shape, repr)·parameter 수(31,778)·dropout 확률·optimizer 설정·seed, 그리고 *B0 checkpoint를 B1 pipeline에서 q=1로 평가했을 때 B0가 저장한 Validation 확률을 재현하는지*, *B1 학습 함수에 q를 1로 강제하면 B0 epoch-1 history를 재현하는지*(학습 루프 동일성).
""")
code(pick("def conv_blk").split('json.dump(dict(model="B0BasicFusion"')[0])
code(pick("def channel_dropout"))
code(pick("def set_seed").split("def train_one")[0] + r'''
@torch.no_grad()
def predict_q(model, d, dev, amp, force_ones=False):
    model.eval(); lo, ws = [], []
    for j in batch_iter(d, 256, False):
        a = d["a"][j].to(dev); q = torch.ones_like(a) if force_ones else d["q"][j].to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and dev == "cuda"):
            lg, w = model(d["ii"][j].to(dev), d["v"][j].to(dev), d["ppg"][j].to(dev), a, q)
        lo.append(lg.float().cpu()); ws.append(w.float().cpu())
    return torch.cat(lo), torch.cat(ws)

class B1QualityFusion(B0BasicFusion): pass          # 구조는 B0와 동일; 차이는 forward에 넘기는 quality 값뿐

def train_one(seed, max_epochs, out=None, verbose=True, force_ones=False):
    """out=(ckpt_dir, res_dir) 이면 저장. force_ones=True는 'q=1이면 B0 학습 루프를 재현하는가' 검증 전용."""
    dev = CFG["device"]; Tr, Va = DS["train"], DS["validation"]; set_seed(seed); gen = torch.Generator().manual_seed(seed); gen_drop = torch.Generator().manual_seed(seed + 1000)
    model = B1QualityFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"] and dev == "cuda")
    hist, best, bad, best_state, best_ep = [], -1, 0, None, 0
    for ep in range(1, max_epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0; c_drop, c_nat, ecg0 = torch.zeros(3), torch.zeros(3), 0
        for j in batch_iter(Tr, CFG["batch_size"], True, gen):
            a = channel_dropout(Tr["a"][j], gen_drop)                                   # B0와 동일한 Train 전용 synthetic channel dropout
            c_drop += (Tr["a"][j] - a).sum(0); c_nat += Tr["a"][j].sum(0); ecg0 += int((((a[:, 0] + a[:, 1]) == 0) & ((Tr["a"][j][:, 0] + Tr["a"][j][:, 1]) >= 1)).sum())
            xi, xv, xp = (Tr[k][j] * a[:, c].view(-1, 1, 1) for c, k in enumerate(("ii", "v", "ppg")))
            q = a.clone() if force_ones else Tr["q"][j] * a                              # B0: 1(available) / B1: 실제 q (꺼진 channel은 q=0)
            xi, xv, xp, a, q, yb = xi.to(dev), xv.to(dev), xp.to(dev), a.to(dev), q.to(dev), Tr["y"][j].to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"): lg, _ = model(xi, xv, xp, a, q); loss = crit(lg.float(), yb)
            assert torch.isfinite(loss), "non-finite loss"
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(yb); n += len(yb)
        lg, _ = predict_q(model, Va, dev, CFG["amp"], force_ones); assert torch.isfinite(lg).all()
        vl = crit(lg.to(dev), Va["y"].to(dev)).item(); rep = val_report(lg, Va["y"])
        row = dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_auroc=rep["auroc"], val_auprc=rep["auprc"], drop_II=float(c_drop[0] / c_nat[0]), drop_V=float(c_drop[1] / c_nat[1]), drop_PPG=float(c_drop[2] / c_nat[2]), ecg_zero_events=ecg0, sec=time.time() - t0); hist.append(row)
        if verbose: print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if row[CFG["select_metric"]] > best:
            best, bad, best_ep = row[CFG["select_metric"]], 0, ep; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(best_state); lg, w = predict_q(model, Va, dev, CFG["amp"], force_ones); rep = val_report(lg, Va["y"])
    rep.update(best_epoch=best_ep, stop_epoch=ep, early_stopped=bool(bad >= CFG["patience"]), max_epochs=max_epochs, seed=seed)
    if out:
        ck_dir, rs_dir = out; thr = rep["at_val_opt"]["thr"]; pr_ = torch.sigmoid(lg).numpy()
        torch.save(dict(state_dict=best_state, seed=seed, best_epoch=best_ep, val_auprc=rep["auprc"], val_auroc=rep["auroc"], val_opt_threshold=thr, quality="actual rule-based q (a=0 -> q=0)",
                        quality_config=json.load(open(RES / "quality_config.json")), quality_train_stats=json.load(open(RES / "quality_train_stats.json")), cfg=dict(CFG)), Path(ck_dir) / f"b1_quality_seed{seed}_best.pt")
        pd.DataFrame(hist).to_csv(Path(rs_dir) / f"b1_training_history_seed{seed}.csv", index=False)
        pd.DataFrame(dict(event=Va["event"], record=Va["record"], label=Va["y"].numpy().astype(int), logit=lg.numpy(), prob=pr_, pred_0p5=(pr_ >= 0.5).astype(int), pred_val_opt=(pr_ >= thr).astype(int), threshold_val_opt=thr,
                          a_II=Va["a"][:, 0].numpy(), a_V=Va["a"][:, 1].numpy(), a_PPG=Va["a"][:, 2].numpy(), q_II=Va["q"][:, 0].numpy(), q_V=Va["q"][:, 1].numpy(), q_PPG=Va["q"][:, 2].numpy(),
                          w_II=w[:, 0].numpy(), w_V=w[:, 1].numpy(), w_PPG=w[:, 2].numpy())).to_csv(Path(rs_dir) / f"b1_validation_predictions_seed{seed}.csv", index=False)
        json.dump(rep, open(Path(rs_dir) / f"b1_seed{seed}_val_report.json", "w"), indent=2, default=float)
    return model, hist, rep
''')

code(r'''
dev = CFG["device"]; npar = lambda m: sum(p.numel() for p in m.parameters())
m_b0, m_b1 = B0BasicFusion(), B1QualityFusion(); N_B0, N_B1 = npar(m_b0), npar(m_b1); print("params B0", N_B0, "| B1", N_B1)
B0MC = json.load(open(B0RES / "model_config.json")); B0PC = json.load(open(B0RES / "preprocessing_config.json")); B0EA = pd.read_csv(B0RES / "event_availability.csv")
chk = {}
chk["dataset_events_identical"] = bool((B0EA.event.values == ev.event.values).all() and (B0EA.in_B0.values == ev.in_B0.values).all() and all(len(DS[sp]["y"]) == int(cov.loc[sp, "included"]) for sp in SPL))
chk["availability_masks_identical"] = bool((B0EA[["a_II", "a_V", "a_PPG"]].values == A.astype(int)).all())
b0val = pd.read_csv(B0RES / "b0_validation_predictions_seed2026.csv"); chk["validation_event_order_identical"] = bool((b0val.event.values == DS["validation"]["event"]).all())
chk["preprocessing_config_identical"] = bool(B0PC["ecg"]["band"] == list(ECG_BAND) and B0PC["ecg"]["order"] == ECG_ORDER and B0PC["ecg"]["clip"] == ECG_CLIP and B0PC["ecg"]["norm_stats"] == ECG_NORM
                                             and B0PC["ppg"]["band"] == list(PPG_BAND) and B0PC["ppg"]["order"] == PPG_ORDER and B0PC["ppg"]["clip"] == PPG_CLIP and B0PC["window"].startswith("[290 s, 300 s)") and B0PC["inclusion"] == "a_II + a_V >= 1")
ck0 = torch.load(B0CKPT / "b0_basic_seed2026_best.pt", map_location="cpu", weights_only=False); sd1 = m_b1.state_dict()
chk["architecture_identical_state_dict_shapes"] = bool(list(ck0["state_dict"].keys()) == list(sd1.keys()) and all(ck0["state_dict"][k].shape == sd1[k].shape for k in sd1))
chk["architecture_identical_repr"] = bool(repr(m_b0) == repr(m_b1).replace("B1QualityFusion", "B0BasicFusion")); chk["parameter_count_identical_31778"] = bool(N_B0 == N_B1 == 31778 == B0MC["n_params"])
chk["gate_input_dim_68_identical"] = bool(m_b1.gate[0].in_features == 68 == m_b0.gate[0].in_features)
tcfg = B0MC["training"]; chk["training_config_identical"] = bool(all(tcfg[k] == CFG[k] for k in ("batch_size", "lr", "optimizer", "weight_decay", "max_epochs", "patience", "amp")) and abs(tcfg["pos_weight"] - CFG["pos_weight"]) < 1e-9 and tcfg["seeds"] == SEEDS)
chk["channel_dropout_identical"] = bool(B0MC["channel_dropout"]["p_ecg"] == P_DROP_ECG == 0.15 and B0MC["channel_dropout"]["p_ppg"] == P_DROP_PPG == 0.15)
chk["noise_augmentation_off"] = bool(B0MC["noise_augmentation"] is False and not NOISE_AUGMENTATION_ENABLED)
# B0 checkpoint를 B1 pipeline(q=1)에서 평가 → B0 저장 Validation 확률 재현
mb = B1QualityFusion().to(dev); mb.load_state_dict(ck0["state_dict"]); lg0, _ = predict_q(mb, DS["validation"], dev, CFG["amp"], force_ones=True)
dmax = float(np.abs(torch.sigmoid(lg0).numpy() - b0val.prob.values).max()); chk["b0_checkpoint_reproduced_on_b1_pipeline_max_abs_prob_diff"] = dmax; chk["b0_checkpoint_reproduced_ok"] = bool(dmax < 2e-3)
# B1 학습 루프에 q=1을 강제하면 B0 epoch-1 history 재현?
_, h1, _ = train_one(SEEDS[0], 1, out=None, verbose=False, force_ones=True); h0 = pd.read_csv(B0RES / "b0_training_history_seed2026.csv").iloc[0]
d_ep = dict(train_loss=abs(h1[0]["train_loss"] - h0.train_loss), val_loss=abs(h1[0]["val_loss"] - h0.val_loss), val_auroc=abs(h1[0]["val_auroc"] - h0.val_auroc)); chk["training_loop_with_q_ones_reproduces_b0_epoch1_abs_diff"] = d_ep; chk["training_loop_reproduced_ok"] = bool(max(d_ep.values()) < 2e-3)
Qv = DS["validation"]["q"].numpy(); Av = DS["validation"]["a"].numpy()
chk["q_zero_iff_unavailable"] = bool(((Q == 0) == (~A)).all() or ((Q[inc] == 0) == (~A[inc])).all()); chk["q_range_0_1"] = bool((Q >= 0).all() and (Q <= 1).all())
chk["only_difference"] = "quality tensor (B0: ones on available channels; B1: actual rule-based q, 0 on unavailable/dropped channels)"
print(json.dumps(chk, indent=1, default=str)); json.dump(chk, open(RES / "b0_b1_fairness_check.json", "w"), indent=2, default=str)
assert all(v for k, v in chk.items() if isinstance(v, bool)), "fairness check 실패"
''')

md("""
## 12. B1 초기 gate sanity test
untrained B1에서 `a = 0` channel의 weight가 정확히 0인지, available 합이 1인지, NaN/inf가 없는지 확인한다. 동일 입력·동일 availability에서 q를 `[1,1,1]` / `[1,1,0.1]`로 바꿔 넣으면 forward가 정상 동작하고 *q 값이 gate 입력(마지막에서 세 번째 묶음의 65번째 feature)으로 실제 전달되는지*를 forward hook으로 확인한다. untrained gate에서 q가 낮다고 weight가 낮아질 필요는 없다(그 관계는 학습 결과).
""")
code(r'''
torch.manual_seed(0); mt = B1QualityFusion().to(dev).eval(); san = []; cap = {}
mt.gate.register_forward_hook(lambda m, i, o: cap.__setitem__("gin", i[0].detach().cpu())); Bt = 4
for mk in ([1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0]):
    a = torch.tensor([mk] * Bt, dtype=torch.float32, device=dev); xi, xv, xp = (torch.randn(Bt, 1, N_SAMP, device=dev) * a[:, k].view(-1, 1, 1) for k in range(3)); qv = torch.tensor([[0.9, 0.5, 0.2]] * Bt, device=dev) * a
    with torch.no_grad(): lg, w = mt(xi, xv, xp, a, qv)
    wn = w.cpu().numpy(); un = np.array(mk) == 0; q_in_gate = bool(torch.allclose(cap["gin"][:, :, EMB], qv.cpu()))
    san.append(dict(mask=str(mk), weights=np.round(wn[0], 4).tolist(), sum=round(float(wn[0].sum()), 6), unavailable_weight_exact_zero=bool((wn[:, un] == 0).all()), finite=bool(np.isfinite(wn).all() and torch.isfinite(lg).all()), q_reaches_gate=q_in_gate))
SAN = pd.DataFrame(san); print(SAN.to_string(index=False)); assert SAN.apply(lambda r: r.unavailable_weight_exact_zero and r.finite and r.q_reaches_gate and abs(r["sum"] - 1) < 1e-5, axis=1).all()
a = torch.ones(Bt, 3, device=dev); xi, xv, xp = (torch.randn(Bt, 1, N_SAMP, device=dev) for _ in range(3)); outs = {}
for nm, qv in (("q=[1,1,1]", [1, 1, 1.0]), ("q=[1,1,0.1]", [1, 1, 0.1])):
    with torch.no_grad(): lg, w = mt(xi, xv, xp, a, torch.tensor([qv] * Bt, device=dev)); outs[nm] = (lg.cpu().numpy(), w.cpu().numpy()[0].round(4).tolist())
    assert np.isfinite(outs[nm][0]).all() and np.allclose(sum(outs[nm][1]), 1, atol=1e-3)
print("동일 입력·availability, q만 변경 (untrained gate):", {k: v[1] for k, v in outs.items()}, "| logit이 q에 따라 변함:", bool(not np.allclose(outs["q=[1,1,1]"][0], outs["q=[1,1,0.1]"][0])))
san_json = SAN.to_dict("records")
''')

md("## 13. GPU smoke test (Train/Validation, 실제 q 사용, 저장 안 함)")
code(r'''
assert CFG["device"] == "cuda"; torch.cuda.reset_peak_memory_stats(); set_seed(SEEDS[0]); Tr, Va = DS["train"], DS["validation"]
j = next(batch_iter(Tr, CFG["batch_size"], True, torch.Generator().manual_seed(0))); a = channel_dropout(Tr["a"][j], torch.Generator().manual_seed(1)); q = Tr["q"][j] * a
xi, xv, xp = (Tr[k][j] * a[:, c].view(-1, 1, 1) for c, k in enumerate(("ii", "v", "ppg")))
print("II", tuple(xi.shape), "| V", tuple(xv.shape), "| PPG", tuple(xp.shape), "| availability", tuple(a.shape), "| quality", tuple(q.shape), "| q range (available)", (float(q[a > 0].min()), float(q[a > 0].max())), "| q on dropped/unavailable all 0:", bool((q[a == 0] == 0).all()))
assert tuple(xi.shape) == (CFG["batch_size"], 1, N_SAMP) and tuple(a.shape) == tuple(q.shape) == (CFG["batch_size"], 3)
model = B1QualityFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda")
xi, xv, xp, a_g, q_g = xi.to(dev), xv.to(dev), xp.to(dev), a.to(dev), q.to(dev); model.train()
with torch.autocast(device_type="cuda", dtype=torch.float16): lg, w = model(xi, xv, xp, a_g, q_g); loss = crit(lg.float(), Tr["y"][j].to(dev))
scaler.scale(loss).backward(); scaler.unscale_(opt); gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9); gfin = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
gate_q_grad = float(model.gate[0].weight.grad[:, EMB].abs().sum()); scaler.step(opt); scaler.update()
lv, wv = predict_q(model, Va, dev, True); wv_np = wv.numpy(); av = Va["a"].numpy()
SMOKE = dict(cuda=torch.cuda.get_device_name(0), amp_dtype="float16", logits_shape=tuple(lg.shape), gate_weights_shape=tuple(w.shape), loss=float(loss), loss_finite=bool(torch.isfinite(loss)), logits_finite=bool(torch.isfinite(lg).all()), grads_finite=bool(gfin and torch.isfinite(gnorm)),
             gate_q_input_receives_gradient=bool(gate_q_grad > 0), val_n=len(lv), val_logits_finite=bool(torch.isfinite(lv).all()), val_gate_sum_to_1=bool(np.allclose(wv_np.sum(1), 1.0, atol=1e-5)), val_unavailable_weight_zero=bool((wv_np[av == 0] == 0).all()),
             val_gate_finite=bool(np.isfinite(wv_np).all()), train_gate_unavailable_zero=bool((w.detach().cpu().numpy()[a.numpy() == 0] == 0).all()), peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20)
print(SMOKE); assert all(SMOKE[k] for k in ("loss_finite", "logits_finite", "grads_finite", "gate_q_input_receives_gradient", "val_logits_finite", "val_gate_sum_to_1", "val_unavailable_weight_zero", "val_gate_finite", "train_gate_unavailable_zero"))
''')

md("## 14. 1 epoch 시간 + 저장 경로 dry-run (임시 폴더, 프로젝트 결과/체크포인트에 쓰지 않음)")
code(r'''
import tempfile
torch.cuda.reset_peak_memory_stats(); _, hist1, _ = train_one(SEEDS[0], 1, out=None, verbose=True); EPOCH_SEC = hist1[0]["sec"]; PEAK_MB = max(torch.cuda.max_memory_allocated() / 2**20, SMOKE["peak_vram_mb"])
print(f"1 epoch ≈ {EPOCH_SEC:.1f}s | peak VRAM {PEAK_MB:.0f} MB | 최대 60 epoch 3 seed 상한 ≈ {3*EPOCH_SEC:.1f} min")
with tempfile.TemporaryDirectory() as td:                                  # checkpoint/prediction 저장 경로 동작 검증
    _, _, rp = train_one(SEEDS[0], 1, out=(td, td), verbose=False); fs = sorted(p.name for p in Path(td).iterdir()); print("dry-run 저장 파일:", fs)
    ckd = torch.load(Path(td) / "b1_quality_seed2026_best.pt", map_location="cpu", weights_only=False); assert {"state_dict", "val_opt_threshold", "quality_config", "best_epoch", "val_auprc"} <= set(ckd)
    pd_ = pd.read_csv(Path(td) / "b1_validation_predictions_seed2026.csv"); assert len(pd_) == len(DS["validation"]["y"]) and pd_[["q_II", "q_V", "q_PPG", "w_II", "w_V", "w_PPG"]].notna().all().all()
json.dump(dict(smoke=SMOKE, gate_sanity=san_json, epoch_sec=EPOCH_SEC, peak_vram_mb=PEAK_MB, n_params_b1=N_B1, n_params_b0=N_B0, pos_weight=CFG["pos_weight"],
               flags=dict(RUN_B1_FULL_TRAINING=RUN_B1_FULL_TRAINING, TEST_EVALUATION_ENABLED=TEST_EVALUATION_ENABLED, NOISE_AUGMENTATION_ENABLED=NOISE_AUGMENTATION_ENABLED)), open(RES / "smoke_test.json", "w"), indent=2, default=str)
''')

md("""
## 15. B1 본 학습 (`RUN_B1_FULL_TRAINING = True`일 때만, Validation 전용)
사전 고정 3 seed를 모두 학습·보고한다. 같은 seed·같은 Validation event에서 B0와 짝지어 비교한다(record 단위 군집 부트스트랩 95% 구간). threshold 규칙은 B0와 같다(Validation F1 최대). Test는 평가하지 않는다.
""")
code(r'''
def cluster_bootstrap_delta(y, p_new, p_old, records, n_boot=1000, seed=0):
    rs = np.random.RandomState(seed); recs = pd.Series(records); groups = {r: np.flatnonzero((recs == r).values) for r in recs.unique()}; keys = list(groups)
    d = dict(d_auroc=roc_auc_score(y, p_new) - roc_auc_score(y, p_old), d_auprc=average_precision_score(y, p_new) - average_precision_score(y, p_old)); ba, bp = [], []
    for _ in range(n_boot):
        ii = np.concatenate([groups[keys[k]] for k in rs.randint(0, len(keys), len(keys))]); yy = y[ii]
        if yy.min() == yy.max(): continue
        ba.append(roc_auc_score(yy, p_new[ii]) - roc_auc_score(yy, p_old[ii])); bp.append(average_precision_score(yy, p_new[ii]) - average_precision_score(yy, p_old[ii]))
    d.update(auroc_ci=tuple(np.percentile(ba, [2.5, 97.5])), auprc_ci=tuple(np.percentile(bp, [2.5, 97.5]))); return d
# paired 비교 함수 자기검증: B0 예측 vs B0 예측 → Δ = 0
_y = b0val.label.values; _t = cluster_bootstrap_delta(_y, b0val.prob.values, b0val.prob.values, DS["validation"]["record"], n_boot=50); assert abs(_t["d_auroc"]) < 1e-12 and abs(_t["d_auprc"]) < 1e-12
if RUN_B1_FULL_TRAINING:
    rows, REP, PRED, HIST = [], {}, {}, {}; t_all = time.time()
    for s_ in SEEDS:
        print(f"=== B1 seed {s_} ==="); _, hist, rep = train_one(s_, CFG["max_epochs"], out=(CKPT, RES), verbose=False); REP[s_] = rep; HIST[s_] = pd.DataFrame(hist); PRED[s_] = pd.read_csv(RES / f"b1_validation_predictions_seed{s_}.csv"); be = rep["best_epoch"]
        for tag, key in (("0.5", "at_0p5"), ("val_opt", "at_val_opt")): rows.append(dict(seed=s_, threshold_type=tag, best_epoch=be, stop_epoch=rep["stop_epoch"], best_at_max_epoch=be == CFG["max_epochs"], auroc=rep["auroc"], auprc=rep["auprc"], **rep[key]))
    M = pd.DataFrame(rows); M.to_csv(RES / "b1_validation_metrics_by_seed.csv", index=False); mv = M[M.threshold_type == "val_opt"]; print(M.round(4).to_string(index=False))
    summ = {c: dict(mean=float(mv[c].mean()), std=float(mv[c].std(ddof=1))) for c in ["auroc", "auprc", "f1", "sensitivity", "specificity", "precision", "thr"]}; summ["total_train_sec"] = time.time() - t_all
    pc = []
    for s_ in SEEDS:
        b0p = pd.read_csv(B0RES / f"b0_validation_predictions_seed{s_}.csv"); assert (b0p.event.values == PRED[s_].event.values).all(); dl = cluster_bootstrap_delta(b0p.label.values, PRED[s_].prob.values, b0p.prob.values, DS["validation"]["record"])
        pc.append(dict(seed=s_, b0_auroc=roc_auc_score(b0p.label, b0p.prob), b1_auroc=REP[s_]["auroc"], d_auroc=dl["d_auroc"], d_auroc_lo=dl["auroc_ci"][0], d_auroc_hi=dl["auroc_ci"][1], b0_auprc=average_precision_score(b0p.label, b0p.prob), b1_auprc=REP[s_]["auprc"], d_auprc=dl["d_auprc"], d_auprc_lo=dl["auprc_ci"][0], d_auprc_hi=dl["auprc_ci"][1]))
    PC = pd.DataFrame(pc); PC.to_csv(RES / "b0_vs_b1_validation_paired.csv", index=False); print("\n[Validation 같은 event·같은 seed 짝 비교: B1 − B0]"); print(PC.round(4).to_string(index=False))
    json.dump(summ, open(RES / "b1_validation_summary.json", "w"), indent=2, default=float)
else:
    print("RUN_B1_FULL_TRAINING = False — B1 본 학습은 실행하지 않음 (paired 비교 함수는 B0-vs-B0 자기검증 통과).")
''')

md("""
## 15-1. B1 Validation 분석 (`RUN_B1_FULL_TRAINING = True`일 때만; q 정의는 동결, 결과를 보고 수정하지 않는다)
B0 vs B1 짝 비교(같은 seed·같은 Validation event), quality-only와의 비교, q 수준별·PPG 단위별 층화, True VT 보호·False VT 이득 사례, gate 변화, availability pattern별 비교, threshold/score 분포, overfitting. q 수준 구간은 **Train의 event 수준 q 분포에서 이미 고정할 수 있는 분위수**(p10, p50)로 정의한다: low = q < Train p10, mid = p10 ≤ q < p50, high = q ≥ p50 (event 수준 q = available channel의 평균 q 또는 최솟값). 표본이 부족한 군(True 또는 False가 10건 미만)은 AUROC/AUPRC를 계산하지 않고 건수·혼동행렬만 보고한다. 결과는 확정적 우월성의 증거가 아니라 Validation 관찰이다.
""")
code(r"""
if RUN_B1_FULL_TRAINING:
    from scipy.stats import spearmanr, pearsonr
    Va = DS["validation"]; yv = Va["y"].numpy().astype(int); rec = Va["record"]; qv, av = Va["q"].numpy(), Va["a"].numpy()
    B0P = {s_: pd.read_csv(B0RES / f"b0_validation_predictions_seed{s_}.csv") for s_ in SEEDS}
    for s_ in SEEDS: assert (B0P[s_].event.values == PRED[s_].event.values).all() and (B0P[s_].label.values == yv).all()
    gi = pd.Series(np.arange(N), index=ev.event).loc[Va["event"]].values; unit = ev.ppg_unit.values[gi]
    pat = np.array([f"{int(x[0])}/{int(x[1])}/{int(x[2])}" for x in av]); thr0 = {s_: float(B0P[s_].threshold_val_opt.iloc[0]) for s_ in SEEDS}; thr1 = {s_: float(PRED[s_].threshold_val_opt.iloc[0]) for s_ in SEEDS}
    D = {s_: PRED[s_].prob.values - B0P[s_].prob.values for s_ in SEEDS}; mean_d = np.mean([D[s_] for s_ in SEEDS], 0)

    # ---------- 3-seed summary / threshold / score 분포 ----------
    mv = M[M.threshold_type == "val_opt"].set_index("seed"); m5 = M[M.threshold_type == "0.5"].set_index("seed")
    print("[B1 Validation, val-opt threshold]"); print(mv[["best_epoch", "stop_epoch", "auroc", "auprc", "thr", "sensitivity", "specificity", "precision", "f1", "tp", "fn", "fp", "tn"]].round(4).to_string())
    print("[B1 Validation, thr 0.5]"); print(m5[["f1", "sensitivity", "specificity", "precision", "tp", "fn", "fp", "tn"]].round(4).to_string())
    b1sum = {c: dict(mean=float(mv[c].mean()), std=float(mv[c].std(ddof=1))) for c in ["auroc", "auprc", "f1", "sensitivity", "specificity", "precision", "thr"]}
    b1sum["thr_stats"] = dict(min=float(mv.thr.min()), max=float(mv.thr.max()), per_seed={str(k): float(v) for k, v in mv.thr.items()}); b1sum["f1_at_0p5"] = dict(mean=float(m5.f1.mean()), std=float(m5.f1.std(ddof=1)))
    b1sum["b0_thr"] = {str(k): v for k, v in thr0.items()}; b1sum["b0_thr_mean_std"] = [float(np.mean(list(thr0.values()))), float(np.std(list(thr0.values()), ddof=1))]
    b1sum["score_quantiles_p10_50_90"] = {str(s_): dict(b0=np.quantile(B0P[s_].prob, [.1, .5, .9]).round(4).tolist(), b1=np.quantile(PRED[s_].prob, [.1, .5, .9]).round(4).tolist()) for s_ in SEEDS}
    b1sum["total_train_sec"] = summ["total_train_sec"]; b1sum["flags"] = dict(TEST_EVALUATION_ENABLED=TEST_EVALUATION_ENABLED, RUN_B1_FULL_TRAINING=RUN_B1_FULL_TRAINING)
    print("\n[3-seed B1 val-opt] " + " | ".join(f"{c} {v['mean']:.4f}±{v['std']:.4f}" for c, v in b1sum.items() if isinstance(v, dict) and "mean" in v and c in ("auroc", "auprc", "f1", "sensitivity", "specificity")))
    print("threshold B1 per seed", {k: round(v, 4) for k, v in b1sum["thr_stats"]["per_seed"].items()}, "mean %.4f std %.4f | B0 per seed %s mean %.4f std %.4f" % (mv.thr.mean(), mv.thr.std(ddof=1), {k: round(v, 4) for k, v in thr0.items()}, *b1sum["b0_thr_mean_std"]))
    print("score quantiles (p10/p50/p90):", b1sum["score_quantiles_p10_50_90"])

    # ---------- B0 vs B1 paired ----------
    rows = []
    for s_ in SEEDS:
        p0, p1 = B0P[s_].prob.values, PRED[s_].prob.values; f0, f1_ = metrics_at(yv, p0, thr0[s_]), metrics_at(yv, p1, thr1[s_]); g0, g1 = metrics_at(yv, p0, 0.5), metrics_at(yv, p1, 0.5)
        rows.append(dict(seed=s_, b0_auroc=roc_auc_score(yv, p0), b1_auroc=roc_auc_score(yv, p1), b0_auprc=average_precision_score(yv, p0), b1_auprc=average_precision_score(yv, p1), b0_f1_valopt=f0["f1"], b1_f1_valopt=f1_["f1"], b0_f1_0p5=g0["f1"], b1_f1_0p5=g1["f1"],
                         b0_sens=f0["sensitivity"], b1_sens=f1_["sensitivity"], b0_spec=f0["specificity"], b1_spec=f1_["specificity"]))
    PCMP = pd.DataFrame(rows)
    for m in ("auroc", "auprc", "f1_valopt", "f1_0p5", "sens", "spec"): PCMP[f"d_{m}"] = PCMP[f"b1_{m}"] - PCMP[f"b0_{m}"]
    mean_row = PCMP.drop(columns="seed").mean().to_dict(); mean_row["seed"] = "mean"; PCMP = pd.concat([PCMP, pd.DataFrame([mean_row])], ignore_index=True); PCMP.to_csv(RES / "b0_vs_b1_paired_comparison.csv", index=False); print("\n[B0 vs B1 paired, 같은 seed·같은 Validation event]"); print(PCMP.round(4).to_string(index=False))
    def boot_mean(P1, P0, n_boot=1000, seed=0):
        rs = np.random.RandomState(seed); recs = pd.Series(rec); groups = {r: np.flatnonzero((recs == r).values) for r in recs.unique()}; keys = list(groups); da, dp = [], []
        for _ in range(n_boot):
            ii = np.concatenate([groups[keys[k]] for k in rs.randint(0, len(keys), len(keys))]); yy = yv[ii]
            if yy.min() == yy.max(): continue
            da.append(np.mean([roc_auc_score(yy, P1[s_][ii]) - roc_auc_score(yy, P0[s_][ii]) for s_ in SEEDS])); dp.append(np.mean([average_precision_score(yy, P1[s_][ii]) - average_precision_score(yy, P0[s_][ii]) for s_ in SEEDS]))
        return np.percentile(da, [2.5, 97.5]), np.percentile(dp, [2.5, 97.5])
    ca, cp = boot_mean({s_: PRED[s_].prob.values for s_ in SEEDS}, {s_: B0P[s_].prob.values for s_ in SEEDS})
    BOOT = dict(method="record-cluster bootstrap (1000 resamples, RandomState(0)), same Validation events, same seeds; Validation only", n_records=int(len(set(rec))),
                per_seed=[dict(seed=int(r.seed), d_auroc=float(r.d_auroc), d_auprc=float(r.d_auprc), auroc_ci=[float(r.d_auroc_lo), float(r.d_auroc_hi)], auprc_ci=[float(r.d_auprc_lo), float(r.d_auprc_hi)],
                                auroc_ci_includes_0=bool(r.d_auroc_lo <= 0 <= r.d_auroc_hi), auprc_ci_includes_0=bool(r.d_auprc_lo <= 0 <= r.d_auprc_hi)) for r in PC.itertuples()],
                three_seed_mean=dict(d_auroc=float(PCMP.iloc[-1].d_auroc), d_auprc=float(PCMP.iloc[-1].d_auprc), auroc_ci=ca.tolist(), auprc_ci=cp.tolist(), auroc_ci_includes_0=bool(ca[0] <= 0 <= ca[1]), auprc_ci_includes_0=bool(cp[0] <= 0 <= cp[1])),
                caveat="Validation 관찰이며 통계적 확정적 우월성이 아님; 같은 Validation set을 threshold 선택에도 썼다")
    json.dump(BOOT, open(RES / "b0_vs_b1_bootstrap.json", "w"), indent=2); print("\n[bootstrap]"); print(json.dumps(BOOT["per_seed"], default=float)[:900]); print("3-seed mean:", BOOT["three_seed_mean"])

    # ---------- quality-only vs B1 ----------
    qo = json.load(open(RES / "quality_only_diagnostic.json"))["quality+availability"]; print("\n[quality+availability only] Val AUROC %.4f AUPRC %.4f | B1 3-seed AUROC %.4f AUPRC %.4f | B0 %.4f %.4f" % (qo["val_auroc"], qo["val_auprc"], b1sum["auroc"]["mean"], b1sum["auprc"]["mean"], PCMP.iloc[-1].b0_auroc, PCMP.iloc[-1].b0_auprc))
    b1sum["quality_only_reference"] = qo; json.dump(b1sum, open(RES / "b1_validation_summary.json", "w"), indent=2, default=float)

    # ---------- 공통 비교 helper ----------
    def cmp_rows(mask, base):
        out = []
        for s_ in SEEDS:
            y = yv[mask]; p0, p1 = B0P[s_].prob.values[mask], PRED[s_].prob.values[mask]; r = dict(base, seed=s_, n=int(mask.sum()), n_true=int(y.sum()), n_false=int(len(y) - y.sum()))
            if y.sum() >= 10 and len(y) - y.sum() >= 10:
                r.update(b0_auroc=roc_auc_score(y, p0), b1_auroc=roc_auc_score(y, p1), b0_auprc=average_precision_score(y, p0), b1_auprc=average_precision_score(y, p1)); r["d_auroc"], r["d_auprc"] = r["b1_auroc"] - r["b0_auroc"], r["b1_auprc"] - r["b0_auprc"]
            for tag, p, t in (("b0", p0, thr0[s_]), ("b1", p1, thr1[s_])):
                pr = p >= t; r.update({f"{tag}_tp": int((pr & (y == 1)).sum()), f"{tag}_fn": int((~pr & (y == 1)).sum()), f"{tag}_fp": int((pr & (y == 0)).sum()), f"{tag}_tn": int((~pr & (y == 0)).sum()), f"{tag}_mean_score": float(p.mean()) if len(p) else np.nan})
            out.append(r)
        return out
    def add_mean(df, keys):
        num = df.drop(columns=["seed"]).groupby(keys, sort=False).mean(numeric_only=True).reset_index(); num["seed"] = "mean"; return pd.concat([df, num], ignore_index=True)

    # ---------- q 수준별 ----------
    Tr_ = DS["train"]; tq, ta = Tr_["q"].numpy(), Tr_["a"].numpy(); schemes = {}
    schemes["q_mean(available 평균)"] = ((qv.sum(1) / av.sum(1)), (tq.sum(1) / ta.sum(1))); schemes["q_min(available 최소)"] = (np.where(av > 0, qv, 9).min(1), np.where(ta > 0, tq, 9).min(1))
    qrows = []
    for nm, (vq, tq_) in schemes.items():
        c10, c50 = np.quantile(tq_, [0.10, 0.50]); grp = np.where(vq < c10, "low", np.where(vq < c50, "mid", "high")); print(f"[{nm}] Train 분위수 p10 {c10:.4f}, p50 {c50:.4f} (Validation 구간은 이 값으로 고정)")
        for g in ("low", "mid", "high"): qrows += cmp_rows(grp == g, dict(scheme=nm, group=g, cut_p10=float(c10), cut_p50=float(c50)))
    QSA = add_mean(pd.DataFrame(qrows), ["scheme", "group"]); QSA.to_csv(RES / "b1_quality_stratified_analysis.csv", index=False)
    show = ["scheme", "group", "seed", "n", "n_true", "n_false", "b0_auroc", "b1_auroc", "d_auroc", "b0_auprc", "b1_auprc", "d_auprc", "b0_fn", "b1_fn", "b0_fp", "b1_fp"]
    print(QSA[show].round(3).to_string(index=False))

    # ---------- PPG 단위별 ----------
    urows = []
    for g, mk in (("NU", (av[:, 2] == 1) & (unit == "NU")), ("mV", (av[:, 2] == 1) & (unit == "mV")), ("PPG_unavailable", av[:, 2] == 0)):
        qq = qv[mk, 2][av[mk, 2] > 0]
        for r in cmp_rows(mk, dict(unit=g, q_ppg_mean=float(qq.mean()) if len(qq) else np.nan, q_ppg_median=float(np.median(qq)) if len(qq) else np.nan)): urows.append(r)
    UNA = add_mean(pd.DataFrame(urows), ["unit"]); UNA.to_csv(RES / "b1_ppg_unit_analysis.csv", index=False); print("\n[PPG 단위별]"); print(UNA[["unit", "seed", "n", "n_true", "n_false", "q_ppg_mean", "q_ppg_median", "b0_auroc", "b1_auroc", "d_auroc", "b0_auprc", "b1_auprc", "d_auprc"]].round(3).to_string(index=False))

    # ---------- True VT 보호 / False VT 이득 ----------
    ZONE = lambda i: (lambda k: (CH_NAMES[k], SUB[k].loc[gi[i]].drop("q").idxmin()))(int(np.argmin(np.where(av[i] > 0, qv[i], 9))))
    def case_table(idx):
        rows = []
        for i in idx:
            ch, comp = ZONE(i); r = dict(event=Va["event"][i], record=rec[i], label=int(yv[i]), pattern=pat[i], ppg_unit=unit[i], a_II=av[i, 0], a_V=av[i, 1], a_PPG=av[i, 2], q_II=qv[i, 0], q_V=qv[i, 1], q_PPG=qv[i, 2], min_q_channel=ch, worst_component=comp, mean_delta_score=mean_d[i])
            for s_ in SEEDS: r.update({f"b0_s{s_}": B0P[s_].prob.values[i], f"b1_s{s_}": PRED[s_].prob.values[i], f"d_s{s_}": D[s_][i], f"flip_s{s_}": f"B0:{int(B0P[s_].prob.values[i] >= thr0[s_])}→B1:{int(PRED[s_].prob.values[i] >= thr1[s_])}"})
            rows.append(r)
        return pd.DataFrame(rows)
    ti = np.flatnonzero(yv == 1); tw = ti[np.argsort(mean_d[ti])][:15]; TV = case_table(tw); TV.to_csv(RES / "b1_true_vt_protection_cases.csv", index=False)
    fi = np.flatnonzero((yv == 0) & (np.mean([B0P[s_].prob.values for s_ in SEEDS], 0) >= 0.5)); fw = fi[np.argsort(mean_d[fi])][:15]; FV = case_table(fw); FV.to_csv(RES / "b1_false_vt_benefit_cases.csv", index=False)
    flip = lambda lab, f_: {s_: int((((B0P[s_].prob.values >= thr0[s_]) == f_[0]) & ((PRED[s_].prob.values >= thr1[s_]) == f_[1]) & (yv == lab)).sum()) for s_ in SEEDS}
    print("\n[True VT 판정 이동 (val-opt thr)] TP→FN:", flip(1, (True, False)), "| FN→TP:", flip(1, (False, True)), "| True 140건 중 mean Δscore<-0.1:", int((mean_d[ti] < -0.1).sum()), "<-0.2:", int((mean_d[ti] < -0.2).sum()), "| >+0.1:", int((mean_d[ti] > 0.1).sum()))
    print("[False VT 판정 이동] FP→TN:", flip(0, (True, False)), "| TN→FP:", flip(0, (False, True)), "| False 중 mean Δscore<-0.1:", int((mean_d[yv == 0] < -0.1).sum()), "| >+0.1:", int((mean_d[yv == 0] > 0.1).sum()))
    print("Δscore와 q_min Spearman: True %.3f | False %.3f" % (spearmanr(mean_d[ti], np.where(av[ti] > 0, qv[ti], 9).min(1))[0], spearmanr(mean_d[yv == 0], np.where(av[yv == 0] > 0, qv[yv == 0], 9).min(1))[0]))
    cols = ["event", "pattern", "q_II", "q_V", "q_PPG", "min_q_channel", "worst_component", "mean_delta_score", "b0_s2026", "b1_s2026", "b0_s2027", "b1_s2027", "b0_s2028", "b1_s2028"]
    print("\n[True VT 중 B1에서 점수가 가장 내려간 15건]"); print(TV[cols].round(3).to_string(index=False)); print("\n[False VT 중 B1에서 점수가 가장 내려간 15건 (B0 평균 점수 ≥ 0.5)]"); print(FV[cols].round(3).to_string(index=False))
    print("worst-10 True의 min q 중앙값 %.3f vs 전체 True min q 중앙값 %.3f" % (np.median(np.where(av[tw[:10]] > 0, qv[tw[:10]], 9).min(1)), np.median(np.where(av[ti] > 0, qv[ti], 9).min(1))))
    fig, axs = plt.subplots(4, 3, figsize=(14, 8), sharex=True); t_ = np.arange(N_SAMP) / FS
    for r_, i in enumerate(tw[:4]):
        for k in range(3):
            if av[i, k] > 0: axs[r_, k].plot(t_, fill_nf(RAW[gi[i], k]), lw=0.5)
            axs[r_, k].set_title(f"{Va['event'][i]} {CH_NAMES[k]} q={qv[i, k]:.2f} (Δ={mean_d[i]:+.2f})", fontsize=7, loc="left")
    plt.tight_layout(); plt.savefig(FIG / "b1_true_vt_protection_cases.png", dpi=90); plt.show()

    # ---------- gate 변화 ----------
    grows = []; a111 = pat == "1/1/1"
    for s_ in SEEDS:
        for tag, d_ in (("B0", B0P[s_]), ("B1", PRED[s_])):
            r = dict(seed=s_, model=tag, subset="1/1/1", n=int(a111.sum())); r.update({f"w_{c}_{st}": getattr(d_[f"w_{c}"][a111], st)() for c in ("II", "V", "PPG") for st in ("mean", "median")})
            for k, c in enumerate(("II", "V", "PPG")):
                for nm, mk in (("all_avail", av[:, k] > 0), ("in_111", a111)):
                    r[f"spearman_q_w_{c}_{nm}"] = spearmanr(qv[mk, k], d_[f"w_{c}"].values[mk])[0]; r[f"pearson_q_w_{c}_{nm}"] = pearsonr(qv[mk, k], d_[f"w_{c}"].values[mk])[0]
            grows.append(r)
    GA = pd.DataFrame(grows); GA.to_csv(RES / "b1_gate_weight_analysis.csv", index=False)
    print("\n[gate weight, [1,1,1] subset (n=%d), 모델 내부의 상대적 fusion weight]" % a111.sum()); print(GA.groupby("model")[[c for c in GA.columns if c.startswith("w_")]].mean().round(4).T.to_string())
    print(GA[["seed", "model"] + [c for c in GA.columns if c.startswith("w_") and c.endswith("mean")]].round(4).to_string(index=False))
    print("\n[Spearman(q, w), 전체 available / [1,1,1] subset] (관찰만; q가 낮으면 weight도 낮아야 한다고 강제하지 않았다)")
    print(GA[["seed", "model"] + [c for c in GA.columns if c.startswith("spearman")]].round(3).to_string(index=False)); print("3-seed mean:"); print(GA.groupby("model")[[c for c in GA.columns if c.startswith("spearman")]].mean().round(3).T.to_string())

    # ---------- availability pattern별 ----------
    prow = []
    for pt in ["1/1/1", "1/1/0", "1/0/1", "1/0/0", "0/1/1", "0/1/0"]: prow += cmp_rows(pat == pt, dict(pattern=pt))
    PAT1 = add_mean(pd.DataFrame(prow), ["pattern"]); PAT1.to_csv(RES / "b1_pattern_analysis.csv", index=False); print("\n[availability pattern별 B0 vs B1 (val-opt thr)]"); print(PAT1[["pattern", "seed", "n", "n_true", "n_false", "b0_auroc", "b1_auroc", "d_auroc", "b0_auprc", "b1_auprc", "d_auprc", "b0_tp", "b1_tp", "b0_fn", "b1_fn", "b0_fp", "b1_fp", "b0_tn", "b1_tn"]].round(3).to_string(index=False))

    # ---------- overfitting / dropout ----------
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.3))
    for s_ in SEEDS:
        h = HIST[s_]; axs[0].plot(h.epoch, h.train_loss, label=f"{s_}"); axs[1].plot(h.epoch, h.val_loss, label=f"{s_}"); axs[2].plot(h.epoch, h.val_auprc, label=f"{s_}"); axs[1].axvline(REP[s_]["best_epoch"], ls=":", lw=0.7, color="gray")
    for ax, t in zip(axs, ("B1 Train loss", "B1 Validation loss", "B1 Validation AUPRC")): ax.set_title(t); ax.set_xlabel("epoch"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "b1_training_curves.png", dpi=100); plt.show()
    ov = []
    for s_ in SEEDS:
        h = HIST[s_]; be = REP[s_]["best_epoch"]; post = h[h.epoch > be]
        ov.append(dict(seed=s_, best_epoch=be, stop_epoch=REP[s_]["stop_epoch"], best_at_max_epoch=be == CFG["max_epochs"], val_loss_at_best=h.val_loss[be - 1], val_loss_min=h.val_loss.min(), val_loss_min_epoch=int(h.val_loss.idxmin() + 1), val_loss_at_stop=h.val_loss.iloc[-1],
                       post_best_val_loss_mean=float(post.val_loss.mean()) if len(post) else np.nan, train_loss_at_best=h.train_loss[be - 1], train_loss_at_stop=h.train_loss.iloc[-1], auprc_post_best_max=float(post.val_auprc.max()) if len(post) else np.nan,
                       drop_II=h.drop_II.mean(), drop_V=h.drop_V.mean(), drop_PPG=h.drop_PPG.mean(), ecg_zero_events=int(h.ecg_zero_events.sum())))
    OVD = pd.DataFrame(ov); OVD.to_csv(RES / "b1_overfitting_check.csv", index=False); print("\n[overfitting / dropout]"); print(OVD.round(4).to_string(index=False))
    assert all(np.isfinite(PRED[s_][["logit", "prob", "w_II", "w_V", "w_PPG"]].values).all() for s_ in SEEDS), "NaN/inf"; assert (OVD.ecg_zero_events == 0).all()
""")

md("## 16. Test 잠금 확인 (개수·shape만)")
code(r'''
assert not TEST_EVALUATION_ENABLED, "공식 Test 평가는 이 단계에서 켜지 않는다"
d = DS["test"]; print("Test loader(개수·shape만): n", len(d["y"]), "| True", int(d["y"].sum()), "| False", int(len(d["y"]) - d["y"].sum()), "| ii", tuple(d["ii"].shape), "ppg", tuple(d["ppg"].shape), "a", tuple(d["a"].shape), "q", tuple(d["q"].shape), "— forward/지표/threshold 없음")
print("[B1 READINESS] RUN_B1_FULL_TRAINING:", RUN_B1_FULL_TRAINING, "| TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED, "| params", N_B1, "| fairness checks passed | smoke OK | epoch %.1fs peak %.0f MB" % (EPOCH_SEC, PEAK_MB))
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
out = ROOT / "04_vt_b1_quality_fusion.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
