"""03_vt_ecg_ppg_fixed_fusion.ipynb 생성기 (B1: ECG II+V + PPG(PLETH) fixed late fusion, 준비 단계)."""
import os
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
RUNFLAG = "True" if os.environ.get("VT_RUN_B1") == "1" else "False"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n").replace("__RUNFLAG__", RUNFLAG)))

md("""
# 03. B1 — ECG(II+V) + PPG(PLETH) Fixed Fusion (준비 단계)

**핵심 질문**: ECG II+V에 PPG/PLETH를 추가하는 것만으로 B0 ECG-only보다 VT 분류가 *같은 event에서* 실제로 개선되는가?

**B0 → B1에서 바뀌는 것은 PPG branch 추가 하나뿐**이다. VTaC v1.1 공식 split, `[290 s, 300 s)` 250 Hz 10초, ECG II+V 전처리·Train-only 정규화(B0 고정값 그대로), optimizer(AdamW lr 1e-3, wd 1e-2), batch 64, max epoch 60, patience 8, AMP, seed [2026, 2027, 2028], checkpoint 선택(Validation AUPRC), threshold 규칙(Validation F1 최대)은 B0와 동일하다.

**이번 B1 clean 실험의 입력 조건**: II, V, PLETH가 모두 usable한 event만 사용한다(PPG 결손을 0으로 채우지 않는다). 결손 대응은 이후 단계의 몫이다.

**쓰지 않는 것**: SQI, quality-aware gate, masked softmax, modality/channel dropout, availability mask, abstention, input exclusion 분석, 합성 손상, 학습형 가중치. PPG unit·품질 정보는 classifier 입력으로 넣지 않는다.

**공정 비교 원칙**: B1 subset은 B0 subset(II+V usable)의 부분집합이다. B0 vs B1 직접 비교는 반드시 **같은 II+V+PLETH 공통 event 집합**에서, 같은 event끼리 짝지어(paired) 한다. B0의 기존 Test 440건 결과(최종 고정 baseline)는 그대로 보존한다.

**Test 정책**: 이 Notebook의 준비 단계에서 Test는 개수 확인과 loader 구성까지만 한다 (`TEST_EVALUATION_ENABLED = False`). B1 본 학습도 `RUN_B1_FULL_TRAINING = False`가 기본값이다.
""")

md("## 1. 설정")
code(r'''
import json, time, math, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
import wfdb
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

RUN_B1_FULL_TRAINING    = __RUNFLAG__   # True일 때만 B1 3-seed 본 학습 (Validation 전용)
TEST_EVALUATION_ENABLED = False         # B1 Test는 구조 확정 후 별도 단계에서 한 번만. 이 Notebook에서는 켜지 않는다.

PROJ  = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
VTAC  = PROJ / "data" / "vtac_v1_1" / "vtac-1.1"; ANN = VTAC / "annotated_waveforms"        # 읽기 전용
AUDIT = PROJ / "audit_outputs" / "01_vt_data_audit"
B0RES = PROJ / "results" / "b0_ecg"; B0CKPT = PROJ / "checkpoints" / "b0_ecg" / "max60"        # B0 (수정 금지, 읽기만)
RES, CKPT, FIG = PROJ / "results" / "b1_fixed_fusion", PROJ / "checkpoints" / "b1_fixed_fusion", PROJ / "figures" / "b1_fixed_fusion"
for p in (RES, CKPT, FIG): p.mkdir(parents=True, exist_ok=True)

FS, WIN_SEC, T0_SEC = 250, 10.0, 300.0                       # VTaC v1.1 dataset-defined alarm onset = 300 s
N_SAMP = int(WIN_SEC * FS); SAMPFROM, SAMPTO = int((T0_SEC - WIN_SEC) * FS), int(T0_SEC * FS)
ECG_LEADS = ["II", "V"]; PPG_NAME = "PLETH"
B0PRE = json.load(open(B0RES / "preprocess_train_stats.json"))      # B0에서 Train으로 고정한 ECG 전처리/정규화 (그대로 재사용)
ECG_NORM, ECG_BAND, ECG_ORDER, ECG_CLIP = B0PRE["norm"], B0PRE["bandpass_hz"], B0PRE["bp_order"], B0PRE["clip_z"]
MAX_NONFINITE_FRAC = B0PRE["max_nonfinite_frac"]                     # 10% (ECG와 같은 규칙을 PPG에도 적용)
PPG_BAND, PPG_ORDER, PPG_CLIP = (0.5, 8.0), 4, 10.0                   # 5절의 PPG audit 근거로 고정

SEEDS = [2026, 2027, 2028]
CFG = dict(device="cuda" if torch.cuda.is_available() else "cpu", batch_size=64, lr=1e-3, optimizer="AdamW", weight_decay=1e-2,
           max_epochs=60, patience=8, amp=True, num_workers=0, select_metric="val_auprc", pos_weight=None)       # B0와 동일
print("device:", CFG["device"], "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("B0 ECG norm:", ECG_NORM, "| ECG band", ECG_BAND)
''')

md("""
## 2. 라벨·B0 event metadata 로드
B0 Notebook이 저장한 `event_metadata.csv`(공식 split, 라벨, B0 II+V usable `in_b0`, 기존 audit 결함 flag)를 그대로 쓴다. 원본 CSV는 읽기만 한다.
""")
code(r'''
ev = pd.read_csv(B0RES / "event_metadata.csv")
ev["in_b0"] = ev["in_b0"].fillna(False).astype(bool)
print(ev.groupby("split")[["in_b0"]].agg(["size", "sum"]))
lab = pd.read_csv(VTAC / "event_labels.csv"); chk = ev.merge(lab[["event", "decision"]], on="event")
assert (chk.label == chk.decision.astype(str).str.lower().map({"true": 1, "false": 0})).all() and len(chk) == 5037
cand = ev[ev.in_b0].reset_index(drop=True)                       # B0 subset (4,622) 안에서만 PPG 검사
print("B0 subset:", len(cand))
''')

md("""
## 3. ECG II·V 와 PPG(PLETH) 10초 window 읽기 (신호 이름 기준)
경보 이후 sample은 읽지 않는다(`sampto = 75000`, 끝 제외). 값은 물리 단위로 읽고 non-finite를 그대로 보존한다. PLETH 단위는 헤더에서 읽는다.
""")
code(r'''
def read_ch(r, names):
    rec = wfdb.rdrecord(str(ANN / r.record / r.event), sampfrom=SAMPFROM, sampto=SAMPTO, channel_names=names, physical=True)
    assert rec.fs == FS and rec.p_signal.shape == (N_SAMP, len(names)); return rec.p_signal.T.astype(np.float32), list(rec.units)
t = time.time()
ECG_RAW = np.empty((len(cand), 2, N_SAMP), np.float32); has_ppg = np.zeros(len(cand), bool)
for i, r in enumerate(cand.itertuples()):
    ECG_RAW[i], _ = read_ch(r, ECG_LEADS); has_ppg[i] = PPG_NAME in wfdb.rdheader(str(ANN / r.record / r.event)).sig_name
cand["ppg_in_header"] = has_ppg
PPG_RAW = np.full((len(cand), N_SAMP), np.nan, np.float32); units = [""] * len(cand)
for i in np.flatnonzero(has_ppg):
    x, u = read_ch(cand.iloc[i], [PPG_NAME]); PPG_RAW[i] = x[0]; units[i] = u[0]
cand["ppg_unit"] = units
print(f"read {time.time()-t:.1f}s | ECG {ECG_RAW.shape} | PPG {PPG_RAW.shape} | PPG header present among B0 subset: {int(has_ppg.sum())}/{len(cand)}")
''')

md("""
## 4. II+V+PLETH common subset (B1 clean)
PPG usable = 10초 window에서 완전 non-finite가 아니고 값이 변함(감사와 동일), 그리고 B0와 같은 규칙(channel non-finite 비율 ≤ 10%이면 선형 보간, 초과 시 제외)을 PPG에도 그대로 적용한다. ECG는 이미 B0 subset 조건을 통과했다.
""")
code(r'''
fin = np.isfinite(PPG_RAW); nf = (~fin).sum(1)
ptp = np.where(nf < N_SAMP, np.nanmax(np.where(fin, PPG_RAW, -np.inf), 1) - np.nanmin(np.where(fin, PPG_RAW, np.inf), 1), 0.0)
cand["ppg_nf"], cand["ppg_ptp_raw"] = nf, ptp
cand["ppg_usable_raw"] = cand.ppg_in_header & (nf < N_SAMP) & (ptp > 0)
cand["in_b1"] = cand.ppg_usable_raw & (nf / N_SAMP <= MAX_NONFINITE_FRAC)
print("PPG header 있음 → usable → in_b1:", int(cand.ppg_in_header.sum()), int(cand.ppg_usable_raw.sum()), int(cand.in_b1.sum()), "| 보간 적용 PPG:", int((cand.in_b1 & (nf > 0)).sum()))

tot = ev.groupby("split")["label"].agg(total="size", total_true="sum")
b0 = ev[ev.in_b0].groupby("split")["label"].agg(b0="size", b0_true="sum")
b1 = cand[cand.in_b1].groupby("split")["label"].agg(b1="size", b1_true="sum")
cov = tot.join(b0).join(b1).loc[["train", "validation", "test"]]
cov["b1_false"] = cov.b1 - cov.b1_true; cov["b0_false"] = cov.b0 - cov.b0_true
cov["cov_b0_%"] = (100 * cov.b0 / cov.total).round(1); cov["cov_b1_%"] = (100 * cov.b1 / cov.total).round(1); cov["b1_of_b0_%"] = (100 * cov.b1 / cov.b0).round(1)
for k in ("total", "b0", "b1"): cov[f"true_rate_{k}_%"] = (100 * cov[f"{k}_true" if k != "total" else "total_true"] / cov[k]).round(1)
print(cov[["total", "b0", "b1", "cov_b0_%", "cov_b1_%", "b1_of_b0_%", "b1_true", "b1_false", "true_rate_total_%", "true_rate_b0_%", "true_rate_b1_%"]].to_string())
drop = cand[~cand.in_b1]; print("\nB0에는 있으나 B1에서 빠진 event(split별 True/False):"); print(pd.crosstab(drop.split, drop.label))
cand.drop(columns=[]).to_csv(RES / "b1_subset_flags.csv", index=False)
''')

md("""
### 4-1. B0 vs B1 직접 비교용 공통 집합 정의
**공통 집합 = B1 subset = {II usable ∧ V usable ∧ PLETH usable}** (B0 subset의 부분집합). B0-common은 *ECG만 입력으로 쓰되 이 집합의 event에서만 평가*한 B0이고, B1은 같은 event에서 ECG+PPG를 쓴다. 기존 B0 Test 440건 결과는 별도 baseline 결과로 유지하며, B1과의 직접 비교에는 쓰지 않는다. 점수 비교는 반드시 **같은 event끼리 짝지은(paired)** 차이로 하고, 기록(record) 단위 군집 부트스트랩으로 불확실성을 본다.
""")
code(r'''
common = cand[cand.in_b1][["event", "record", "split", "label"]].reset_index(drop=True)
common.to_csv(RES / "common_subset_events.csv", index=False)
print(common.groupby("split")["label"].agg(n="size", true="sum"))
''')

md("""
## 5. PPG 단위·진폭 감사 (Train 기준으로 결정)
""")
code(r'''
m1 = cand.in_b1.values; trm = (cand.split == "train").values & m1; vam = (cand.split == "validation").values & m1
print("PLETH 단위 × split (B1 subset):"); print(pd.crosstab(cand[m1].ppg_unit, cand[m1].split).reindex(columns=["train", "validation", "test"]))
print("\nPLETH 단위 × 라벨 (Train / Validation):")
for nm, mk in (("train", trm), ("validation", vam)):
    ct = pd.crosstab(cand[mk].ppg_unit, cand[mk].label); ct["True_rate_%"] = (100 * ct[1] / ct.sum(1)).round(1); print(nm); print(ct)
fillv = lambda x: np.where(np.isfinite(x), x, np.nanmean(x))
print("\nTrain 진폭 분포 (raw window 값):")
for u in ["NU", "mV"]:
    idx = np.flatnonzero(trm & (cand.ppg_unit == u).values); v = np.stack([fillv(PPG_RAW[i]) for i in idx])
    lvl, sd = np.median(v, 1), v.std(1); ptpv = np.ptp(v, 1); mad = np.median(np.abs(v - np.median(v)))*1.4826
    print(f"[{u}] n={len(idx)} | window median level pct1/50/99: {np.percentile(lvl,[1,50,99]).round(2)} | window std pct1/50/99: {np.percentile(sd,[1,50,99]).round(3)} | ptp pct1/50/99/max: {np.percentile(ptpv,[1,50,99]).round(2)} {ptpv.max():.1f}")
    print(f"     pooled std {v.std():.3f} vs robust(MAD) std {mad:.3f}  (비율 {v.std()/max(mad,1e-9):.1f}배)")
''')

md("""
## 6. PPG 파형 감사 (Train): 대표 window, 스펙트럼, 포화·flat
True/False × NU/mV × 정상/잡음 대표 window를 직접 본 뒤, 중앙값 PSD로 baseline drift·주파수 대역·고주파 잡음을, 값 반복 비율로 포화·clipping을 확인한다. 필터 선택에는 Test를 쓰지 않고 Validation 성능 탐색도 하지 않는다.
""")
code(r'''
qs = pd.read_csv(AUDIT / "channel_quality_stats.csv"); qp = qs[qs.name == PPG_NAME].set_index("event")
cand["ppg_noisy"] = [bool(qp.loc[e, ["flat_full", "run_ge_1s", "extreme_gt5pct", "near_zero"]].any()) if e in qp.index else False for e in cand.event]
def fill_nf(x):
    x = x.copy(); mk = ~np.isfinite(x)
    if mk.any(): x[mk] = np.interp(np.flatnonzero(mk), np.flatnonzero(~mk), x[~mk])
    return x
rng = np.random.RandomState(0); picks = []
for lb in (1, 0):
    for u in ("NU", "mV"):
        for nz in (False, True):
            g = cand[trm & (cand.label == lb).values & (cand.ppg_unit == u).values & (cand.ppg_noisy == nz).values]
            if len(g): picks.append((lb, u, nz, int(rng.choice(g.index))))
fig, axs = plt.subplots(len(picks), 1, figsize=(12, 1.7 * len(picks)), sharex=True); tt = np.arange(N_SAMP) / FS
for ax, (lb, u, nz, i) in zip(np.atleast_1d(axs), picks):
    ax.plot(tt, fill_nf(PPG_RAW[i]), lw=0.7); ax.set_title(f"{'True' if lb else 'False'} VT | {u} | {'noisy/defect' if nz else 'normal'} | {cand.event[i]}", fontsize=8, loc="left")
plt.tight_layout(); plt.savefig(FIG / "ppg_raw_examples_train.png", dpi=110); plt.show()

idx_tr = np.flatnonzero(trm); Xt_raw = np.stack([fill_nf(PPG_RAW[i]) for i in idx_tr]); Xt = Xt_raw - Xt_raw.mean(1, keepdims=True)
f, P = welch(Xt, fs=FS, nperseg=1024, axis=1); tot_p = P.sum(1, keepdims=True); ok = (tot_p[:, 0] > 0)
Pn = P[ok] / tot_p[ok]; Pm = np.median(Pn, 0)
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.semilogy(f, Pm); [ax.axvline(v, color="gray", ls="--", lw=0.7) for v in PPG_BAND]; ax.set_xlim(0, 30); ax.set_xlabel("Hz"); ax.set_ylabel("median normalized PSD (Train)")
plt.tight_layout(); plt.savefig(FIG / "ppg_psd_train.png", dpi=110); plt.show()
for a, b in [(0, 0.5), (0.5, 8), (8, 15), (15, 40), (40, 125)]: print(f"에너지 비율(중앙값 PSD) {a}-{b} Hz: {Pm[(f>=a)&(f<b)].sum():.4f}")
lo = (f >= 0.4) & (f <= 5); dom = f[lo][np.argmax(P[:, lo], 1)]
print("dominant frequency (0.4-5 Hz) 퍼센타일 5/25/50/75/95:", np.percentile(dom, [5, 25, 50, 75, 95]).round(2), "Hz  (≈ 맥박수 %.0f bpm 중앙값)" % (60 * np.median(dom)))
rep_frac = np.array([max((x == x.max()).mean(), (x == x.min()).mean()) for x in Xt_raw])
print("포화/clipping 지표(최댓값 또는 최솟값 반복 비율) 퍼센타일 50/90/99:", np.percentile(rep_frac, [50, 90, 99]).round(4), "| 5% 초과 window:", f"{(rep_frac>0.05).mean():.3f}")
''')

md("""
### 선택한 PPG 전처리·정규화 (고정)
**전처리**: ① 선형 보간(≤10%, ECG와 같은 규칙) → ② 4차 Butterworth **0.5–8 Hz 대역통과**(`sosfiltfilt`, 10초 window 안의 데이터만 사용) → ③ **window 단위 z-score**(해당 window의 표준편차로 나눔, 평균 0) → ④ ±10σ clip.

**근거**: (a) 위 PSD/dominant frequency에서 맥파 기본 성분은 약 1–2 Hz(맥박수 대역)이고 에너지가 0.5–8 Hz에 집중하며, 0.5 Hz 미만은 호흡·baseline drift, 8 Hz 이상은 고주파 잡음이므로 이 대역이 맥파 형태(기본 + 몇 개 고조파)를 보존하면서 drift와 잡음을 줄인다. (b) PPG는 *절대 진폭이 생리적 의미를 갖지 않는* 상대 신호이고, 단위가 NU(0–1 근방, 중앙 수준 약 0.5)와 mV(중앙 수준 약 4–5, 일부 극단값 수백~천 단위)로 혼재하며 라벨 비율은 두 단위에서 비슷하다. 위 5절에서 mV의 pooled std가 robust std보다 크게 부풀어 있어 *단위별 Train-only 정규화*는 극단 window에 끌려가고 단위 정보가 입력에 남는다. 반면 window 단위 정규화는 단위·진폭 차이를 입력에서 제거해 NU/mV 혼재 문제와 단위가 라벨 단서가 되는 경로를 함께 줄인다(맥파의 *형태*와 *주기성*만 남음). (c) 두 방식을 Validation 성능으로 비교·탐색하지 않고 위 근거로 하나만 고정한다. 절대 진폭/단위 정보 손실은 의도된 설계이며, 이후 단계에서 필요하면 별도 입력으로 다룬다.
""")
code(r'''
SOS_PPG = butter(PPG_ORDER, PPG_BAND, btype="band", fs=FS, output="sos")
def preprocess_ppg(x):                                   # x: (T,) raw → (T,) float32
    y = sosfiltfilt(SOS_PPG, fill_nf(x)); sd = y.std()
    return np.clip(y / max(sd, 1e-8), -PPG_CLIP, PPG_CLIP).astype(np.float32)
SOS_ECG = butter(ECG_ORDER, ECG_BAND, btype="band", fs=FS, output="sos")
def preprocess_ecg(x):                                   # x: (2,T) raw → B0와 동일 (보간 → 대역통과 → Train 통계 z-score → clip)
    y = sosfiltfilt(SOS_ECG, np.stack([fill_nf(c) for c in x]), axis=1)
    for k, n in enumerate(ECG_LEADS): y[k] = (y[k] - ECG_NORM[n]["mean"]) / ECG_NORM[n]["std"]
    return np.clip(y, -ECG_CLIP, ECG_CLIP).astype(np.float32)
XE = np.zeros((len(cand), 2, N_SAMP), np.float32); XP = np.zeros((len(cand), 1, N_SAMP), np.float32)
for i in np.flatnonzero(cand.in_b1.values): XE[i] = preprocess_ecg(ECG_RAW[i]); XP[i, 0] = preprocess_ppg(PPG_RAW[i])
mb = cand.in_b1.values
print("전처리 후 NaN/inf:", int((~np.isfinite(XE[mb])).sum()), int((~np.isfinite(XP[mb])).sum()))
for u in ["NU", "mV"]:
    mk = trm & (cand.ppg_unit == u).values; print(f"[{u}] 전처리 후 PPG std(window 평균) {XP[mk].std(2).mean():.3f}, |z|>5 비율 {(np.abs(XP[mk])>5).mean():.4f}")
''')

md("""
## 7. Dataset·모델 (ECG branch = B0 구조 재사용, PPG 소형 encoder, concat fixed fusion)
- ECG input `(B, 2, 2500)` [II, V], PPG input `(B, 1, 2500)` [PLETH].
- ECG encoder = B0의 `features`(Conv-BN-ReLU-Pool ×3) + global average pooling → 64차원. 구조는 B0와 동일(채널 수·kernel 포함)하며 B0 checkpoint를 불러오지 않고 처음부터 학습한다.
- PPG encoder = 같은 구성의 경량 Conv1D(입력 채널만 1) + GAP → 64차원.
- Fusion = `concat(64 ECG, 64 PPG)` → Linear(128, 32) → ReLU → Dropout(0.3) → Linear(32, 1). 학습형 품질 가중치·SQI·mask 없음.
""")
code(r'''
def split_t(sp):
    mk = ((cand.split == sp) & cand.in_b1).values
    return torch.from_numpy(XE[mk]), torch.from_numpy(XP[mk]), torch.from_numpy(cand.label.values[mk].astype(np.float32)), cand.event.values[mk], cand.record.values[mk]
Etr, Ptr, ytr, evtr, rctr = split_t("train"); Eva, Pva, yva, evva, rcva = split_t("validation"); Ete, Pte, yte, evte, rcte = split_t("test")
print("Train", tuple(Etr.shape), tuple(Ptr.shape), "| Val", tuple(Eva.shape), tuple(Pva.shape), "| Test(loader/개수만)", tuple(Ete.shape), tuple(Pte.shape))
assert len(Ete) == int(cov.loc["test", "b1"]) and Etr.shape[1:] == (2, N_SAMP) and Ptr.shape[1:] == (1, N_SAMP)

def conv_blk(i, o, k, p): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p))
class B0CNN(nn.Module):                                   # B0 (평가 전용 재현. 학습 B0 checkpoint 로드에 사용)
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv_blk(2, 16, 7, 4), conv_blk(16, 32, 7, 4), conv_blk(32, 64, 5, 2))
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(self, x): return self.head(self.features(x).mean(-1)).squeeze(-1)
class B1FixedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.ecg = nn.Sequential(conv_blk(2, 16, 7, 4), conv_blk(16, 32, 7, 4), conv_blk(32, 64, 5, 2))   # B0 ECG encoder와 동일
        self.ppg = nn.Sequential(conv_blk(1, 16, 7, 4), conv_blk(16, 32, 7, 4), conv_blk(32, 64, 5, 2))   # PPG encoder (입력 채널 1)
        self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(self, xe, xp): return self.head(torch.cat([self.ecg(xe).mean(-1), self.ppg(xp).mean(-1)], 1)).squeeze(-1)
npar = lambda m: sum(p.numel() for p in m.parameters())
N_B0, N_B1 = npar(B0CNN()), npar(B1FixedFusion()); _b1 = B1FixedFusion()
print(_b1); print(f"B0 params {N_B0:,} | B1 params {N_B1:,} (+{N_B1-N_B0:,}, ×{N_B1/N_B0:.2f}) | ECG enc {npar(_b1.ecg):,} PPG enc {npar(_b1.ppg):,} head {npar(_b1.head):,}")
print("주의: B1은 B0보다 파라미터가 많아 성능 차이의 일부가 모델 크기 때문일 수 있다 (PPG 입력 효과와 분리되지 않음).")

n_pos, n_neg = float(ytr.sum()), float(len(ytr) - ytr.sum()); CFG["pos_weight"] = n_neg / n_pos
print(f"B1 common-subset Train-only pos_weight = {n_neg:.0f}/{n_pos:.0f} = {CFG['pos_weight']:.4f}  (B0 값 2.3357을 복사하지 않고 재계산)")
''')

md("""
## 8. 학습·평가 함수 (B0와 동일 규칙)
epoch 선택·early stopping: Validation AUPRC (patience 8, max 60). threshold: 고정 0.5 / Validation F1 최대(`precision_recall_curve` 후보 중 argmax F1, 동률은 첫 번째)를 구분. 모든 함수는 Validation까지만 접근한다.
""")
code(r'''
def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
def batches(tensors, bs, shuffle, gen=None):
    n = len(tensors[0]); idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs): j = idx[i:i + bs]; yield tuple(t[j] for t in tensors)
@torch.no_grad()
def predict(model, inputs, dev, amp, uses_ppg=True):          # inputs: (E, P) 또는 (E,)
    model.eval(); out = []
    for b in batches(inputs, 256, False):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and dev == "cuda"):
            out.append((model(b[0].to(dev), b[1].to(dev)) if uses_ppg else model(b[0].to(dev))).float().cpu())
    return torch.cat(out)
def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return dict(thr=float(thr), tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), sensitivity=sens, specificity=spec, f1=2 * prec * sens / max(prec + sens, 1e-12))
def val_report(logits, y):
    p = torch.sigmoid(logits).numpy(); y = y.numpy().astype(int)
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12); k = int(np.nanargmax(f1[:-1]))
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), at_0p5=metrics_at(y, p, 0.5), at_val_opt=metrics_at(y, p, th[k]))

def train_one(seed, max_epochs, save=None, verbose=True):
    dev = CFG["device"]; set_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = B1FixedFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"] and dev == "cuda")
    hist, best, bad, best_state = [], -1, 0, None
    for ep in range(1, max_epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0
        for xe, xp, yb in batches((Etr, Ptr, ytr), CFG["batch_size"], True, gen):
            xe, xp, yb = xe.to(dev), xp.to(dev), yb.to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"): loss = crit(model(xe, xp).float(), yb)
            assert torch.isfinite(loss), "non-finite loss"
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(xe); n += len(xe)
        lg = predict(model, (Eva, Pva), dev, CFG["amp"]); assert torch.isfinite(lg).all()
        vl = crit(lg.to(dev), yva.to(dev)).item(); rep = val_report(lg, yva)
        row = dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_auroc=rep["auroc"], val_auprc=rep["auprc"], sec=time.time() - t0); hist.append(row)
        if verbose: print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if row[CFG["select_metric"]] > best:
            best, bad, best_ep = row[CFG["select_metric"]], 0, ep; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(best_state); lg = predict(model, (Eva, Pva), dev, CFG["amp"]); rep = val_report(lg, yva)
    rep.update(best_epoch=best_ep, stop_epoch=ep, early_stopped=bool(bad >= CFG["patience"]), max_epochs=max_epochs, seed=seed)
    if save:
        torch.save(dict(state_dict=best_state, cfg=dict(CFG), ecg_norm=ECG_NORM, ppg_pre=dict(band=PPG_BAND, order=PPG_ORDER, clip=PPG_CLIP, norm="per-window z-score"), seed=seed, best_epoch=best_ep,
                        val_opt_threshold=rep["at_val_opt"]["thr"]), CKPT / f"b1_seed{seed}_best.pt")
        pd.DataFrame(hist).to_csv(RES / f"b1_seed{seed}_history.csv", index=False)
        pd.DataFrame(dict(event=evva, record=rcva, label=yva.numpy().astype(int), logit=lg.numpy(), prob=torch.sigmoid(lg).numpy())).to_csv(RES / f"b1_seed{seed}_val_predictions.csv", index=False)
        json.dump(rep, open(RES / f"b1_seed{seed}_val_report.json", "w"), indent=2, default=float)
    return model, hist, rep
''')

md("## 9. GPU smoke test (Train/Validation만, 저장 안 함)")
code(r'''
assert CFG["device"] == "cuda"; dev = CFG["device"]; torch.cuda.reset_peak_memory_stats(); set_seed(SEEDS[0])
xe, xp, yb = next(batches((Etr, Ptr, ytr), CFG["batch_size"], True, torch.Generator().manual_seed(0)))
print("ECG batch", tuple(xe.shape), "| PPG batch", tuple(xp.shape), "| y", tuple(yb.shape), "| finite:", bool(torch.isfinite(xe).all() and torch.isfinite(xp).all()))
assert tuple(xe.shape) == (CFG["batch_size"], 2, N_SAMP) and tuple(xp.shape) == (CFG["batch_size"], 1, N_SAMP)
model = B1FixedFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda")
xe_g, xp_g = xe.to(dev), xp.to(dev); print("CUDA transfer OK:", xe_g.device, xp_g.device)
with torch.autocast(device_type="cuda", dtype=torch.float16): out = model(xe_g, xp_g); loss = crit(out.float(), yb.to(dev))
scaler.scale(loss).backward(); gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9); scaler.step(opt); scaler.update()
lg = predict(model, (Eva, Pva), dev, True)
SMOKE = dict(cuda=torch.cuda.get_device_name(0), amp_dtype="float16", out_shape=tuple(out.shape), loss=float(loss), grad_norm_finite=bool(torch.isfinite(gnorm)),
             val_logits_finite=bool(torch.isfinite(lg).all()), val_n=len(lg), peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20)
print(SMOKE); assert SMOKE["grad_norm_finite"] and SMOKE["val_logits_finite"] and math.isfinite(SMOKE["loss"])
''')

md("## 10. 1 epoch 시간 측정 (seed 1개, 저장 안 함)")
code(r'''
torch.cuda.reset_peak_memory_stats()
_, hist1, _ = train_one(SEEDS[0], max_epochs=1, save=None, verbose=True)
EPOCH_SEC = hist1[0]["sec"]; PEAK_MB = torch.cuda.max_memory_allocated() / 2**20
print(f"1 epoch ≈ {EPOCH_SEC:.1f}s | peak VRAM {PEAK_MB:.0f} MB | 상한 60 epoch 1 seed ≈ {EPOCH_SEC*60/60:.2f} min, 3 seed ≈ {3*EPOCH_SEC*60/60:.2f} min (early stopping 시 더 짧음)")
json.dump(dict(smoke=SMOKE, epoch_sec=EPOCH_SEC, peak_vram_mb=PEAK_MB, n_params_b1=N_B1, n_params_b0=N_B0, pos_weight=CFG["pos_weight"]), open(RES / "smoke_test.json", "w"), indent=2, default=str)
''')

md("""
## 11. B0 checkpoint를 공통 subset에서 평가하는 준비 (Validation만)
고정된 B0 checkpoint(`checkpoints/b0_ecg/max60/`, 수정 없음)를 **B1과 같은 II+V+PLETH 공통 event**의 ECG 입력(II, V)으로 평가한다. 입력 ECG 전처리는 B0와 같고 PPG는 쓰지 않는다. 각 seed의 B0 threshold는 B0 Validation에서 정해진 값을 그대로 쓴다. **Test는 실행하지 않는다.**
""")
code(r'''
def load_b0(seed):
    ck = torch.load(B0CKPT / f"b0_seed{seed}_best.pt", map_location="cpu", weights_only=False)
    assert abs(ck["norm"]["II"]["std"] - ECG_NORM["II"]["std"]) < 1e-9 and abs(ck["norm"]["V"]["mean"] - ECG_NORM["V"]["mean"]) < 1e-9, "ECG 정규화가 B0와 다름"
    m = B0CNN().to(CFG["device"]); m.load_state_dict(ck["state_dict"]); return m, float(ck["val_opt_threshold"])
def b0_predict(seed, E):
    m, thr = load_b0(seed); return torch.sigmoid(predict(m, (E,), CFG["device"], CFG["amp"], uses_ppg=False)).numpy(), thr
rows_b0c = []; B0_COMMON_VAL = {}
yv = yva.numpy().astype(int)
for s_ in SEEDS:
    p, thr = b0_predict(s_, Eva); B0_COMMON_VAL[s_] = (p, thr)
    rows_b0c.append(dict(seed=s_, n=len(yv), auroc=roc_auc_score(yv, p), auprc=average_precision_score(yv, p), **metrics_at(yv, p, thr)))
    pd.DataFrame(dict(event=evva, record=rcva, label=yv, prob=p)).to_csv(RES / f"b0_on_common_val_predictions_seed{s_}.csv", index=False)
B0C = pd.DataFrame(rows_b0c); B0C.to_csv(RES / "b0_on_common_validation.csv", index=False)
print(f"[B0 ECG-only, B1 공통 Validation subset n={len(yv)} (True {int(yv.sum())})]"); print(B0C.round(4).to_string(index=False))
print("3-seed mean AUROC %.4f ± %.4f | AUPRC %.4f ± %.4f" % (B0C.auroc.mean(), B0C.auroc.std(ddof=1), B0C.auprc.mean(), B0C.auprc.std(ddof=1)))
old = {s_: json.load(open(B0RES / "max60" / f"b0_seed{s_}_val_report.json")) for s_ in SEEDS}
print("참고: B0 자기 Validation subset(446건) AUROC/AUPRC:", {s_: (round(v["auroc"], 4), round(v["auprc"], 4)) for s_, v in old.items()})

def cluster_bootstrap_delta(y, p_new, p_old, records, n_boot=1000, seed=0):
    """같은 event끼리 짝지은 (new - old) AUROC/AUPRC 차이와 record 단위 군집 부트스트랩 95% 구간."""
    rs = np.random.RandomState(seed); recs = pd.Series(records); groups = {r: np.flatnonzero((recs == r).values) for r in recs.unique()}; keys = list(groups)
    d = dict(d_auroc=roc_auc_score(y, p_new) - roc_auc_score(y, p_old), d_auprc=average_precision_score(y, p_new) - average_precision_score(y, p_old)); ba, bp = [], []
    for _ in range(n_boot):
        ii = np.concatenate([groups[keys[k]] for k in rs.randint(0, len(keys), len(keys))]); yy = y[ii]
        if yy.min() == yy.max(): continue
        ba.append(roc_auc_score(yy, p_new[ii]) - roc_auc_score(yy, p_old[ii])); bp.append(average_precision_score(yy, p_new[ii]) - average_precision_score(yy, p_old[ii]))
    d.update(auroc_ci=tuple(np.percentile(ba, [2.5, 97.5])), auprc_ci=tuple(np.percentile(bp, [2.5, 97.5]))); return d
print("paired 비교 함수 준비 완료 (B1 본 학습 후 사용)")
''')

md("""
## 12. PPG shortcut 진단 (Train/Validation, 분류기 입력 아님)
B1 clean subset에서는 모두 PPG usable이라 *availability* shortcut은 사라진다. 다만 PPG 단위·진폭·flat·포화 같은 신호 품질 artifact가 라벨 단서일 수 있어, True/False별 분포를 기록하고 각 기술 통계량 *단독*의 AUROC(0.5에서 얼마나 떨어지는가)를 본다. 이 값들은 B1 입력에 넣지 않는다.
""")
code(r'''
def rep_frac_raw(x): x = fill_nf(x); return max((x == x.max()).mean(), (x == x.min()).mean())
d = cand[m1].copy(); ii = np.flatnonzero(m1)
d["unit_mV"] = (d.ppg_unit == "mV").astype(int)
d["log_raw_ptp"] = np.log10(d.ppg_ptp_raw.clip(lower=1e-9)); d["raw_rep_frac"] = [rep_frac_raw(PPG_RAW[i]) for i in ii]
d["nonfinite_frac"] = d.ppg_nf / N_SAMP; d["ppg_defect_flag"] = d.ppg_noisy.astype(int)
d["ppg_filt_std_over_raw_ptp"] = [float(sosfiltfilt(SOS_PPG, fill_nf(PPG_RAW[i])).std() / max(cand.ppg_ptp_raw[i], 1e-9)) for i in ii]
desc = ["unit_mV", "log_raw_ptp", "raw_rep_frac", "nonfinite_frac", "ppg_defect_flag", "ppg_filt_std_over_raw_ptp"]
rows = []
for sp in ("train", "validation"):
    g = d[d.split == sp]
    for c in desc:
        rows.append(dict(split=sp, descriptor=c, mean_True=g[g.label == 1][c].mean(), mean_False=g[g.label == 0][c].mean(), single_feature_AUROC=roc_auc_score(g.label, g[c]) if g[c].nunique() > 1 else np.nan))
SH = pd.DataFrame(rows); SH.to_csv(RES / "ppg_shortcut_diagnostic.csv", index=False); print(SH.round(4).to_string(index=False))
print("\nPPG 결함 flag(audit 정의) × label (B1 subset):"); print(pd.crosstab([d.split, d.ppg_defect_flag], d.label))
''')

md("""
## 13. B1 본 학습 (`RUN_B1_FULL_TRAINING = True`일 때만, Validation 전용)
사전 고정 3 seed를 모두 학습·보고한다. 학습 후 Validation 공통 subset에서 **같은 seed끼리** B0(ECG-only)와 B1을 paired 비교한다(record 단위 군집 부트스트랩 95% 구간). Test는 평가하지 않는다.
""")
code(r'''
if RUN_B1_FULL_TRAINING:
    rows, B1_VAL = [], {}
    for s_ in SEEDS:
        print(f"=== B1 seed {s_} (max_epochs={CFG['max_epochs']}) ==="); _, _, rep = train_one(s_, CFG["max_epochs"], save=True, verbose=False)
        rows.append(dict(seed=s_, best_epoch=rep["best_epoch"], stop_epoch=rep["stop_epoch"], early_stopped=rep["early_stopped"], best_at_max_epoch=rep["best_epoch"] == CFG["max_epochs"],
                         val_auroc=rep["auroc"], val_auprc=rep["auprc"], **{f"valopt_{k}": v for k, v in rep["at_val_opt"].items()}, **{f"thr0.5_{k}": v for k, v in rep["at_0p5"].items()}))
        B1_VAL[s_] = pd.read_csv(RES / f"b1_seed{s_}_val_predictions.csv")
    summ = pd.DataFrame(rows); summ.to_csv(RES / "b1_val_summary_3seeds.csv", index=False); print(summ.round(4).to_string(index=False))
    prow = []
    for s_ in SEEDS:
        assert (B1_VAL[s_].event.values == evva).all()
        dlt = cluster_bootstrap_delta(yv, B1_VAL[s_].prob.values, B0_COMMON_VAL[s_][0], rcva)
        prow.append(dict(seed=s_, b0_auroc=B0C.set_index("seed").auroc[s_], b1_auroc=B1_VAL[s_].pipe(lambda x: roc_auc_score(x.label, x.prob)), d_auroc=dlt["d_auroc"], d_auroc_lo=dlt["auroc_ci"][0], d_auroc_hi=dlt["auroc_ci"][1],
                         b0_auprc=B0C.set_index("seed").auprc[s_], b1_auprc=B1_VAL[s_].pipe(lambda x: average_precision_score(x.label, x.prob)), d_auprc=dlt["d_auprc"], d_auprc_lo=dlt["auprc_ci"][0], d_auprc_hi=dlt["auprc_ci"][1]))
    PC = pd.DataFrame(prow); PC.to_csv(RES / "b0_vs_b1_validation_paired.csv", index=False); print("\n[Validation 공통 subset, 같은 seed 짝 비교: B1 − B0]"); print(PC.round(4).to_string(index=False))
    print("3-seed mean ΔAUROC %.4f | ΔAUPRC %.4f" % (PC.d_auroc.mean(), PC.d_auprc.mean()))
else:
    print("RUN_B1_FULL_TRAINING = False — B1 본 학습은 실행하지 않음.")
''')

md("## 14. Test 잠금 확인")
code(r'''
assert not TEST_EVALUATION_ENABLED, "B1 Test 평가는 이 Notebook 단계에서 켜지 않는다"
print("Test loader(개수만): total", len(Ete), "| True", int(yte.sum()), "| False", int(len(yte) - yte.sum()), "— forward/지표 계산 없음")
''')

md("## 15. 준비 상태 요약")
code(r'''
print("[B1 READINESS]  RUN_B1_FULL_TRAINING:", RUN_B1_FULL_TRAINING, "| TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED)
print(cov[["total", "b0", "b1", "cov_b1_%", "b1_true", "b1_false"]].to_string())
print("ECG (B,2,2500) / PPG (B,1,2500) | params B0", N_B0, "B1", N_B1, "| pos_weight", round(CFG["pos_weight"], 4)); print("smoke:", SMOKE); print(f"epoch {EPOCH_SEC:.1f}s, peak {PEAK_MB:.0f} MB")
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
out = ROOT / "03_vt_ecg_ppg_fixed_fusion.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
