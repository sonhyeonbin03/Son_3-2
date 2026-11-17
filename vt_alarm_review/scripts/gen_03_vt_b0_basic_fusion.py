"""03_vt_b0_basic_fusion.ipynb 생성기 (공식 B0: ECG II/V + PPG, availability mask + channel dropout + learned gate, q=1 상수. 준비 단계)."""
import os
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
RUNFLAG = "True" if os.environ.get("VT_RUN_B0F") == "1" else "False"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n").replace("__RUNFLAG__", RUNFLAG)))

md("""
# 03. 공식 B0 — Basic Missing-aware Fusion (준비 단계)

**기준 문서**: `VT_경보검토보조_팀공유_주제제안서_v1.0.1.hwpx`(팀 최종안). 모델 명칭: **E0** = ECG II+V reference baseline(완료, `02_vt_ecg_baseline.ipynb`, 동결) / **B0** = 이 Notebook / **B1** = B0 + 실제 신호 품질 q / **B2** = B1 고정 + 입력 제외 재분석 + 판단 보류 + 3상태.

**B0 목적**: 신호 품질 q를 쓰지 않은 상태에서, ECG II/V와 선택적 PPG(PLETH)를 *availability mask*와 *learned gate*로 융합하는 missing-aware 기본 모델.

**입력**: 논리 채널 3개 — 0 = ECG II, 1 = ECG V, 2 = PPG PLETH. 구간 `[290 s, 300 s)`, 250 Hz, 채널당 2,500 sample(VTaC v1.1 dataset-defined alarm onset = 300 s). ECG fallback(II 대신 III 등)은 쓰지 않는다.

**Event 포함 규칙**: `a_II + a_V ≥ 1` (II 또는 V 중 하나라도 실제 10초 window에서 usable). PPG는 선택 입력이라 없어도 포함한다. II·V가 모두 unusable이면 PPG가 있어도 제외한다(PPG-only 판단은 정상 경로가 아님). E0와 달리 clean-common subset이 아니다.

**Quality q (B0)**: 모든 available channel에서 `q_i = 1.0` 상수. 이는 신호 품질이 완벽하다는 뜻이 **아니라** "품질 정보를 classifier(gate)에 제공하지 않는 control condition"이라는 뜻이다. B1은 이 구조에서 q만 실제 값으로 바뀐다.

**쓰지 않는 것**: SQI, 실제 q, B1/B2, abstention, input exclusion 분석, noise augmentation(`NOISE_AUGMENTATION_ENABLED = False`, B1에서도 유지), UI.

**E0와의 역할 구분**: E0는 II+V clean common subset·joint ECG CNN·missing-aware 아님. B0는 더 넓은 event subset·PPG·mask·channel dropout·learned gate가 *동시에* 다르다. 따라서 **E0 vs B0 차이를 곧바로 "PPG 효과"라고 해석하지 않는다.** E0는 단순 ECG-only reference로만 쓰고, 품질 q의 효과는 **B0 vs B1**(같은 architecture·데이터·dropout·seed)로 평가한다.

**Test 정책**: B0/B1/B2의 공식 Test는 구조·정책이 Validation에서 고정된 뒤 마지막에 일괄 평가한다. 이 Notebook은 Test의 개수·availability pattern·loader shape까지만 확인한다(`TEST_EVALUATION_ENABLED = False`). `RUN_B0_FULL_TRAINING = False`가 기본값이다.
""")

md("## 1. 설정 — 스위치, 경로, E0에서 고정된 설정 읽기")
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

RUN_B0_FULL_TRAINING      = __RUNFLAG__   # True일 때만 B0 3-seed 본 학습 (Validation 전용)
TEST_EVALUATION_ENABLED   = False         # 공식 Test는 B0/B1/B2 구조·정책 확정 후 일괄 평가. 이 Notebook에서는 켜지 않는다.
NOISE_AUGMENTATION_ENABLED = False        # B0/B1 main 실험에서는 추가 합성 잡음 증강을 쓰지 않는다 (B1에도 동일 유지).

PROJ  = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
VTAC  = PROJ / "data" / "vtac_v1_1" / "vtac-1.1"; ANN = VTAC / "annotated_waveforms"        # 읽기 전용
AUDIT = PROJ / "audit_outputs" / "01_vt_data_audit"
E0RES = PROJ / "results" / "b0_ecg"           # legacy directory name (현재 모델명 = E0). 읽기만 한다.
RES, CKPT, FIG = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion", PROJ / "figures" / "b0_basic_fusion"
CACHE = PROJ / "cache"
for p in (RES, CKPT, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)

FS, WIN_SEC, T0_SEC = 250, 10.0, 300.0
N_SAMP = int(WIN_SEC * FS); SAMPFROM, SAMPTO = int((T0_SEC - WIN_SEC) * FS), int(T0_SEC * FS)
CH_NAMES = ["II", "V", "PLETH"]                # channel 0/1/2 (고정; fallback 없음)

E0PRE = json.load(open(E0RES / "preprocess_train_stats.json"))          # E0에서 Train으로 고정한 ECG 전처리/정규화 (그대로 재사용)
ECG_NORM, ECG_BAND, ECG_ORDER, ECG_CLIP = E0PRE["norm"], E0PRE["bandpass_hz"], E0PRE["bp_order"], E0PRE["clip_z"]
MAX_NONFINITE_FRAC = E0PRE["max_nonfinite_frac"]                           # 0.10
E0CFG = json.load(open(E0RES / "test_evaluation_record.json"))["config"]    # E0 실제 training config
print("E0 config (읽은 값):", {k: E0CFG[k] for k in ("batch_size", "lr", "optimizer", "weight_decay", "max_epochs", "patience", "amp", "select_metric")})
SEEDS = [2026, 2027, 2028]
CFG = dict(device="cuda" if torch.cuda.is_available() else "cpu", batch_size=E0CFG["batch_size"], lr=E0CFG["lr"], optimizer=E0CFG["optimizer"],
           weight_decay=E0CFG["weight_decay"], max_epochs=E0CFG["max_epochs"], patience=E0CFG["patience"], amp=E0CFG["amp"], select_metric="val_auprc", pos_weight=None)
assert (CFG["batch_size"], CFG["lr"], CFG["max_epochs"], CFG["patience"], CFG["amp"]) == (64, 1e-3, 60, 8, True)

# PPG (E0 ECG와 별도): 0.5-8 Hz 4차 Butterworth → window median 제거 → 1.4826*MAD 스케일 → ±PPG_CLIP clip
PPG_BAND, PPG_ORDER, PPG_CLIP, PPG_REL_FLOOR = (0.5, 8.0), 4, 10.0, 1e-4
# channel dropout (Train 전용)
P_DROP_ECG, P_DROP_PPG = 0.15, 0.15
EMB = 64
print("device:", CFG["device"], "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("E0 ECG norm 재사용:", ECG_NORM, "| band", ECG_BAND, "order", ECG_ORDER, "clip", ECG_CLIP)
''')

md("""
## 2. Event metadata와 라벨
E0 Notebook이 저장한 `event_metadata.csv`(공식 split, 최종 라벨, record)를 쓴다. `val`은 표시용으로만 `validation`이다. 라벨은 원본 `event_labels.csv`와 다시 대조한다.
""")
code(r'''
ev = pd.read_csv(E0RES / "event_metadata.csv")
lab = pd.read_csv(VTAC / "event_labels.csv"); chk = ev.merge(lab[["event", "decision"]], on="event")
assert (chk.label == chk.decision.astype(str).str.lower().map({"true": 1, "false": 0})).all() and len(chk) == len(ev) == 5037
ev = ev[["event", "record", "split", "label", "in_b0"]].rename(columns={"in_b0": "in_E0"}).reset_index(drop=True); ev["in_E0"] = ev["in_E0"].fillna(False).astype(bool)
print(ev.groupby("split").label.agg(n="size", true="sum"))
''')

md("""
## 3. II / V / PLETH 10초 window 읽기 (신호 이름 기준, fallback 없음)
경보 이후 sample은 읽지 않는다(`sampto = 75000`, 끝 제외). 물리 단위로 읽고 non-finite를 보존한다. 헤더에 없는 채널은 NaN 행으로 두고 *header 존재 여부*와 *window usable 여부*를 구분한다. 첫 실행 결과는 `cache/`에 저장해 재실행을 빠르게 한다(원본은 수정하지 않는다).
""")
code(r'''
N = len(ev); RAW = np.full((N, 3, N_SAMP), np.nan, np.float32); in_hdr = np.zeros((N, 3), bool); ppg_unit = np.array([""] * N, dtype=object)
cache_f = CACHE / "b0_basic_raw_win.npz"
if cache_f.exists():
    z = np.load(cache_f, allow_pickle=True); assert list(z["event"]) == list(ev.event); RAW, in_hdr, ppg_unit = z["RAW"], z["in_hdr"], z["ppg_unit"]; print("cache 로드:", cache_f.name)
else:
    t = time.time()
    for i, r in enumerate(ev.itertuples()):
        base = str(ANN / r.record / r.event); hdr = wfdb.rdheader(base); names = [n for n in CH_NAMES if n in hdr.sig_name]
        for k, n in enumerate(CH_NAMES): in_hdr[i, k] = n in names
        if not names: continue
        rec = wfdb.rdrecord(base, sampfrom=SAMPFROM, sampto=SAMPTO, channel_names=names, physical=True)
        assert rec.fs == FS and rec.p_signal.shape == (N_SAMP, len(names))
        for j, n in enumerate(names):
            RAW[i, CH_NAMES.index(n)] = rec.p_signal[:, j]
            if n == "PLETH": ppg_unit[i] = rec.units[j]
    np.savez(cache_f, RAW=RAW, in_hdr=in_hdr, ppg_unit=ppg_unit, event=ev.event.values); print(f"read {time.time()-t:.0f}s → cache 저장")
print("RAW", RAW.shape, "| header 존재 II/V/PLETH:", in_hdr.sum(0).tolist())
''')

md("""
## 4. 채널별 usable 판정 → availability mask 후보
기존 01 audit 정의를 그대로 재사용한다: window가 전부 non-finite가 아니고 `ptp > 0`, 그리고 E0와 같은 non-finite 규칙(비율 ≤ 10% → 결정적 선형 보간, 초과 → 해당 *channel*을 unavailable). 단, E0는 이 조건을 만족하지 못하면 event 전체를 제외했지만, B0는 다른 ECG가 살아 있으면 **그 channel만 mask = 0**으로 처리한다. PPG의 flat/near-flat 판정은 전처리 단계(5절)에서 추가로 적용된다.
""")
code(r'''
fin = np.isfinite(RAW); nf = (~fin).sum(-1)                                             # (N,3)
mx = np.where(fin, RAW, -np.inf).max(-1); mn = np.where(fin, RAW, np.inf).min(-1); ptp = np.where(nf < N_SAMP, mx - mn, 0.0)
A_raw = in_hdr & (nf < N_SAMP) & (ptp > 0) & (nf / N_SAMP <= MAX_NONFINITE_FRAC)           # (N,3) bool
print("header 존재 vs window usable:", {n: (int(in_hdr[:, k].sum()), int(A_raw[:, k].sum())) for k, n in enumerate(CH_NAMES)})
print("non-finite 보간 적용(usable & nf>0):", {n: int((A_raw[:, k] & (nf[:, k] > 0)).sum()) for k, n in enumerate(CH_NAMES)})
print("header 있으나 unusable(비율>10% 또는 flat/전부 NaN):", {n: int((in_hdr[:, k] & ~A_raw[:, k]).sum()) for k, n in enumerate(CH_NAMES)})
ev["in_B0"] = (A_raw[:, 0] | A_raw[:, 1])
# E0 subset(II+V 모두 usable)와의 정합성: E0 = II ∧ V
print("E0 subset 재현(II∧V):", int((A_raw[:, 0] & A_raw[:, 1]).sum()), "vs E0 저장값", int(ev.in_E0.sum()), "| 일치:", bool(((A_raw[:, 0] & A_raw[:, 1]) == ev.in_E0.values).all()))
print("II xor V (B0에서 새로 포함되는 단일 ECG event):", int((A_raw[:, 0] ^ A_raw[:, 1]).sum()), "| II,V 모두 unusable(제외):", int((~A_raw[:, 0] & ~A_raw[:, 1]).sum()),
      "(그 중 PPG usable:", int((~A_raw[:, 0] & ~A_raw[:, 1] & A_raw[:, 2]).sum()), ")")
''')

md("""
## 5. 전처리 (ECG = E0 그대로, PPG = 별도)
**ECG II/V (E0와 동일, 변경 금지)**: 선형 보간(≤10%) → 4차 Butterworth 0.5–40 Hz `sosfiltfilt`([290, 300) window 내부만) → E0가 Train으로 고정한 lead별 z-score 통계(`preprocess_train_stats.json`) → ±10σ clip. 다시 적합하거나 Test를 보고 수정하지 않는다. 각 ECG 채널은 독립적으로 처리되므로 II 단독/V 단독 event도 E0와 똑같이 처리된다.

**PPG(PLETH)**: ① 선형 보간(≤10%, 같은 규칙) → ② 4차 Butterworth 0.5–8 Hz `sosfiltfilt` → ③ window median 제거 → ④ `1.4826 × MAD`로 나눔(window 단위 robust scaling) → ⑤ ±10 clip(안정성용). NU(0–1 근방)와 mV(수 단위, 극단값 큼)의 단위가 섞여 있으므로 *전역 raw mean/std 하나는 쓰지 않고*, window 단위 정규화로 단위·절대 진폭 차이를 입력에서 제거한다(맥파 형태·주기성만 남김).
**MAD 특수 처리**: 필터 후 신호의 표준편차 또는 MAD가 원신호 ptp의 `1e-4` 미만으로 지나치게 작으면 → 표준편차까지 그렇게 작으면 flat/near-flat로 보고 `a_PPG = 0`; 표준편차는 정상인데 MAD만 작으면 *std fallback*(표준편차로 정규화)을 쓰고 건수를 기록한다.

Unavailable channel의 tensor는 all zeros로 채우고 availability mask를 반드시 함께 전달한다.
""")
code(r'''
def fill_nf(x):
    x = x.astype(np.float64).copy(); mk = ~np.isfinite(x)
    if mk.any(): x[mk] = np.interp(np.flatnonzero(mk), np.flatnonzero(~mk), x[~mk])
    return x
SOS_ECG = butter(ECG_ORDER, ECG_BAND, btype="band", fs=FS, output="sos"); SOS_PPG = butter(PPG_ORDER, PPG_BAND, btype="band", fs=FS, output="sos")
def pre_ecg(x, lead):
    y = (sosfiltfilt(SOS_ECG, fill_nf(x)) - ECG_NORM[lead]["mean"]) / ECG_NORM[lead]["std"]
    return np.clip(y, -ECG_CLIP, ECG_CLIP).astype(np.float32)
def pre_ppg(x, raw_ptp):
    """returns (signal, status) status ∈ {'mad','std_fallback','flat'}"""
    y = sosfiltfilt(SOS_PPG, fill_nf(x)); y = y - np.median(y); mad = 1.4826 * np.median(np.abs(y)); sd = y.std(); floor = PPG_REL_FLOOR * raw_ptp
    if sd < floor: return None, "flat"
    scale, st = (mad, "mad") if mad >= floor else (sd, "std_fallback")
    z = y / scale; return np.clip(z, -PPG_CLIP, PPG_CLIP).astype(np.float32), st

A = A_raw.copy(); X_II = np.zeros((N, 1, N_SAMP), np.float32); X_V = np.zeros((N, 1, N_SAMP), np.float32); X_P = np.zeros((N, 1, N_SAMP), np.float32)
ppg_status = np.array([""] * N, dtype=object); ppg_clip_frac = np.zeros(N)
t = time.time()
for i in np.flatnonzero(ev.in_B0.values):
    if A_raw[i, 0]: X_II[i, 0] = pre_ecg(RAW[i, 0], "II")
    if A_raw[i, 1]: X_V[i, 0] = pre_ecg(RAW[i, 1], "V")
for i in np.flatnonzero(A_raw[:, 2]):                      # PPG는 B0 포함 여부와 무관하게 분석(통계용); 최종 입력은 포함 event만 사용
    z, st = pre_ppg(RAW[i, 2], ptp[i, 2]); ppg_status[i] = st
    if z is None: A[i, 2] = False
    else:
        X_P[i, 0] = z; ppg_clip_frac[i] = float((np.abs(z) >= PPG_CLIP).mean())
print(f"전처리 {time.time()-t:.0f}s")
inc = ev.in_B0.values
for nm, X in (("II", X_II), ("V", X_V), ("PPG", X_P)): assert np.isfinite(X[inc]).all(), nm
assert (X_II[~A[:, 0]] == 0).all() and (X_V[~A[:, 1]] == 0).all() and (X_P[~A[:, 2]] == 0).all()    # unavailable → all zeros
st_cnt = pd.Series(ppg_status[A_raw[:, 2] & inc]).value_counts().to_dict()
print("PPG 처리 상태(B0 포함 event 중 PPG raw-usable):", st_cnt, "| flat → a_PPG=0:", int(((A_raw[:, 2]) & ~A[:, 2] & inc).sum()), "| std fallback:", st_cnt.get("std_fallback", 0))
print("PPG |z|≥10 clip 비율(포함·available window 평균): %.5f" % ppg_clip_frac[inc & A[:, 2]].mean())
ev["a_II"], ev["a_V"], ev["a_PPG"] = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2].astype(int)
ev["ppg_unit"] = ppg_unit; ev["ppg_status"] = ppg_status
ev["pattern"] = ["II=%d,V=%d,PPG=%d" % tuple(r) for r in ev[["a_II", "a_V", "a_PPG"]].values]
''')

md("""
## 6. B0 dataset 요약 — coverage, 라벨, availability pattern
최종 availability는 PPG flat 판정까지 반영한 값이다. 각 pattern의 Train/Validation/Test 건수와 True/False를 낸다(Test는 *개수만*, prediction 없음).
""")
code(r'''
SPL = ["train", "validation", "test"]
tot = ev.groupby("split").label.agg(total="size", total_true="sum"); inc_df = ev[ev.in_B0]
b0 = inc_df.groupby("split").label.agg(included="size", true="sum"); cov = tot.join(b0).loc[SPL]
cov["false"] = cov.included - cov.true; cov["coverage_%"] = (100 * cov.included / cov.total).round(1); cov["true_rate_%"] = (100 * cov.true / cov.included).round(1)
print(cov.to_string())
pos_tr, neg_tr = int(cov.loc["train", "true"]), int(cov.loc["train", "false"]); CFG["pos_weight"] = neg_tr / pos_tr
print(f"\nB0 Train-only pos_weight = N_false/N_true = {neg_tr}/{pos_tr} = {CFG['pos_weight']:.4f}   (E0의 2.3357을 복사하지 않고 B0 Train 라벨에서 재계산)")

rows = []
for pt, g in ev.groupby("pattern"):
    row = dict(pattern=pt, included=bool(g.in_B0.iloc[0]))
    for sp in SPL:
        gg = g[g.split == sp]; n_inc = int(cov.loc[sp, "included"]) if g.in_B0.iloc[0] else int(tot.loc[sp, "total"])
        row.update({f"{sp}_n": len(gg), f"{sp}_true": int(gg.label.sum()), f"{sp}_false": int(len(gg) - gg.label.sum()), f"{sp}_%": round(100 * len(gg) / n_inc, 2)})
    rows.append(row)
PAT = pd.DataFrame(rows).sort_values(["included", "train_n"], ascending=[False, False]); PAT.to_csv(RES / "availability_patterns.csv", index=False)
for sp in SPL:
    print(f"\n[{sp}] availability pattern (포함 event 기준 %, 제외 pattern은 split 전체 기준)")
    print(PAT[["pattern", "included", f"{sp}_n", f"{sp}_%", f"{sp}_true", f"{sp}_false"]].to_string(index=False))
# PPG 결손 vs 라벨: 선택 효과/shortcut 주의
g = inc_df[inc_df.split == "train"]; print("\nTrain 포함 event: PPG available True rate %.3f vs PPG missing True rate %.3f" % (g[g.a_PPG == 1].label.mean(), g[g.a_PPG == 0].label.mean()))
ev[["event", "record", "split", "label", "in_E0", "in_B0", "a_II", "a_V", "a_PPG", "ppg_unit", "ppg_status", "pattern"]].to_csv(RES / "event_availability.csv", index=False)
''')

md("""
## 7. PPG preprocessing sanity audit (Train only)
B0 포함·PPG available인 **Train** event만 본다. True/False × NU/mV × clean/noisy 대표 window의 raw / 필터+robust 정규화 후 파형, raw 중앙값 PSD, 단위 요약을 확인한다. Validation/Test 성능으로 필터를 바꾸지 않는다. 0.5–8 Hz가 명백히 부적절하면(window별 대역 에너지 비율의 중앙값이 0.5 이하) 다른 filter를 임의로 고르지 않고 *중단*한다(아래 assert).
""")
code(r'''
qs = pd.read_csv(AUDIT / "channel_quality_stats.csv"); qp = qs[qs.name == "PLETH"].set_index("event")
ev["ppg_noisy_audit"] = [bool(qp.loc[e, ["flat_full", "run_ge_1s", "extreme_gt5pct", "near_zero"]].any()) if e in qp.index else False for e in ev.event]
trm = ((ev.split == "train") & ev.in_B0 & (ev.a_PPG == 1)).values
rng = np.random.RandomState(0); picks = []
for lb in (1, 0):
    for u in ("NU", "mV"):
        for nz in (False, True):
            g = ev[trm & (ev.label == lb).values & (ev.ppg_unit == u).values & (ev.ppg_noisy_audit == nz).values]
            if len(g): picks.append((lb, u, nz, int(rng.choice(g.index))))
fig, axs = plt.subplots(len(picks), 2, figsize=(14, 1.7 * len(picks)), sharex=True); tt = np.arange(N_SAMP) / FS
for ax2, (lb, u, nz, i) in zip(axs, picks):
    ax2[0].plot(tt, fill_nf(RAW[i, 2]), lw=0.7); ax2[1].plot(tt, X_P[i, 0], lw=0.7, color="C1")
    ax2[0].set_title(f"raw | {'True' if lb else 'False'} | {u} | {'noisy' if nz else 'clean'} | {ev.event[i]}", fontsize=7, loc="left"); ax2[1].set_title("0.5-8 Hz + median/MAD (model input)", fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(FIG / "ppg_raw_vs_filtered_train.png", dpi=100); plt.show()

idx = np.flatnonzero(trm); Xr = np.stack([fill_nf(RAW[i, 2]) for i in idx]); Xr = Xr - Xr.mean(1, keepdims=True)
f, P = welch(Xr, fs=FS, nperseg=1024, axis=1); ok = P.sum(1) > 0; Pn = P[ok] / P[ok].sum(1, keepdims=True); Pm = np.median(Pn, 0)
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.semilogy(f, Pm); [ax.axvline(v, color="gray", ls="--", lw=0.7) for v in PPG_BAND]; ax.set_xlim(0, 30); ax.set_xlabel("Hz"); ax.set_ylabel("median normalized PSD (Train raw)")
plt.tight_layout(); plt.savefig(FIG / "ppg_psd_train.png", dpi=100); plt.show()
band_e = {f"{a}-{b}Hz": float(np.median(Pn[:, (f >= a) & (f < b)].sum(1))) for a, b in [(0, 0.5), (0.5, 8), (8, 15), (15, 125)]}; print("window별 대역 에너지 비율의 중앙값(Train raw):", {k: round(v, 4) for k, v in band_e.items()})
lo = (f >= 0.4) & (f <= 5); dom = f[lo][np.argmax(P[:, lo], 1)]; print("dominant freq(0.4–5 Hz) 퍼센타일 5/25/50/75/95:", np.percentile(dom, [5, 25, 50, 75, 95]).round(2), "Hz")
assert band_e["0.5-8Hz"] > 0.5, "0.5–8 Hz 대역이 부적절해 보임: 임의로 filter를 바꾸지 말고 중단·보고"
Zt = X_P[idx, 0]; print("모델 입력 PPG(Train): window std 평균 %.3f | |z|>5 비율 %.4f | |z|≥10(clip) 비율 %.5f" % (Zt.std(1).mean(), (np.abs(Zt) > 5).mean(), (np.abs(Zt) >= PPG_CLIP).mean()))
# 단위 요약 (B0 포함 event, split별)
fl = lambda s: ev[ev.in_B0 & (ev.a_PPG == 1)]
ut = ev[ev.in_B0 & (ev.a_PPG == 1)].groupby(["split", "ppg_unit"]).label.agg(n="size", true="sum").reset_index(); ut["true_rate_%"] = (100 * ut.true / ut.n).round(1)
amp = []
for u in ("NU", "mV"):
    ii = np.flatnonzero(trm & (ev.ppg_unit == u).values); v = np.array([fill_nf(RAW[i, 2]) for i in ii]); p_ = np.ptp(v, 1)
    amp.append(dict(unit=u, n_train=len(ii), raw_level_median=float(np.median(v.mean(1))), raw_window_std_median=float(np.median(v.std(1))), raw_ptp_median=float(np.median(p_)), raw_ptp_p99=float(np.percentile(p_, 99)), raw_ptp_max=float(p_.max())))
UA = pd.DataFrame(amp); print(ut.to_string(index=False)); print(UA.round(3).to_string(index=False))
ut.to_csv(RES / "ppg_unit_summary.csv", index=False)
json.dump(dict(band_energy_median_psd=band_e, dominant_freq_pct_5_25_50_75_95=np.percentile(dom, [5, 25, 50, 75, 95]).tolist(), unit_amplitude_train=UA.to_dict("records"),
               status_counts_b0_included_ppg_raw_usable=st_cnt, flat_to_unavailable=int(((A_raw[:, 2]) & ~A[:, 2] & inc).sum()), std_fallback=int(st_cnt.get("std_fallback", 0)),
               clip_frac_mean=float(ppg_clip_frac[inc & A[:, 2]].mean()), train_input_window_std_mean=float(Zt.std(1).mean())), open(RES / "ppg_preprocessing_audit.json", "w"), indent=2, default=float)
''')

md("""
## 8. Dataset 텐서와 모델 입력 API
Batch 구성: `ecg_ii (B,1,2500)`, `ecg_v (B,1,2500)`, `ppg (B,1,2500)`, `availability (B,3)`, `label (B)`, `event_id`. 채널 순서 0 = II, 1 = V, 2 = PLETH. `forward(ecg_ii, ecg_v, ppg, availability, quality)` → `(logit, gate_weights (B,3))`. B0에서 `quality = ones_like(availability)`.
""")
code(r'''
def split_t(sp):
    mk = ((ev.split == sp) & ev.in_B0).values
    return dict(ii=torch.from_numpy(X_II[mk]), v=torch.from_numpy(X_V[mk]), ppg=torch.from_numpy(X_P[mk]), a=torch.from_numpy(A[mk].astype(np.float32)),
                y=torch.from_numpy(ev.label.values[mk].astype(np.float32)), event=ev.event.values[mk], record=ev.record.values[mk])
DS = {sp: split_t(sp) for sp in SPL}
for sp in SPL: d = DS[sp]; print(sp, "ii", tuple(d["ii"].shape), "v", tuple(d["v"].shape), "ppg", tuple(d["ppg"].shape), "availability", tuple(d["a"].shape), "n", len(d["y"]), "True", int(d["y"].sum()))
for sp in SPL: assert len(DS[sp]["y"]) == int(cov.loc[sp, "included"]) and ((DS[sp]["a"][:, 0] + DS[sp]["a"][:, 1]) >= 1).all()
assert abs((DS["train"]["y"] == 0).sum().item() / DS["train"]["y"].sum().item() - CFG["pos_weight"]) < 1e-9
''')

md("""
## 9. 모델 — shared ECG encoder + PPG encoder + availability-aware learned gate
- **ECG encoder (II, V 공유 weight)**: Conv1d(1→16,k7)-BN-ReLU-MaxPool4 → Conv1d(16→32,k7)-BN-ReLU-MaxPool4 → Conv1d(32→64,k5)-BN-ReLU-MaxPool2 → Global Average Pooling → 64차원. II와 V는 같은 encoder를 통과한다(weight sharing).
- **PPG encoder**: 같은 구성의 별도 encoder (입력 1채널) → 64차원. ECG/PPG embedding 차원 = 64.
- **Unavailable channel은 encoder에 넣지 않는다**: mask = 0인 channel의 (all-zero) 입력은 encoder로 보내지 않고 embedding을 0으로 둔다. 0 파형이 BatchNorm 통계를 오염시키거나 정상 신호처럼 쓰이는 것을 막기 위함이다.
- **Gate**: `gate_input_i = concat(e_i, q_i, one-hot channel id(3))` → `Linear(68,16) – ReLU – Linear(16,1)` (세 channel에 같은 MLP; channel id는 II/V/PPG를 구분하는 channel embedding 역할). `a_i = 0`이면 score를 −1e9로 마스킹한 뒤 softmax, 이후 `a_i`를 곱하고 가용 합으로 재정규화 → unavailable weight = 정확히 0, available 합 = 1. (모든 channel이 unavailable이면 weight 전부 0이며 B0 데이터에서는 발생하지 않는다.) Gate 계산은 AMP 밖 float32.
- **Fusion**: `z = Σ_i w_i e_i` → `Linear(64,32) – ReLU – Dropout(0.3) – Linear(32,1)` → VT logit.
- 이 gate·fusion 구조는 B1에서 그대로 재사용하며, B0와 B1의 차이는 `q` 입력값뿐이다.
""")
code(r'''
def conv_blk(i, o, k, p): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p))
class Enc(nn.Module):
    def __init__(self): super().__init__(); self.f = nn.Sequential(conv_blk(1, 16, 7, 4), conv_blk(16, 32, 7, 4), conv_blk(32, EMB, 5, 2))
    def forward(self, x): return self.f(x).mean(-1)
class B0BasicFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.ecg_enc, self.ppg_enc = Enc(), Enc()
        self.gate = nn.Sequential(nn.Linear(EMB + 1 + 3, 16), nn.ReLU(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(EMB, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        self.register_buffer("chan_id", torch.eye(3))
    def embed(self, ecg_ii, ecg_v, ppg, a):
        B = a.shape[0]; E = torch.zeros(B, 3, EMB, device=a.device, dtype=torch.float32)
        m0, m1, m2 = a[:, 0] > 0, a[:, 1] > 0, a[:, 2] > 0
        xe = torch.cat([ecg_ii[m0], ecg_v[m1]], 0)                                  # shared ECG encoder: II와 V를 한 번에 통과
        if len(xe):
            ee = self.ecg_enc(xe).float(); n0 = int(m0.sum()); E[m0, 0] = ee[:n0]; E[m1, 1] = ee[n0:]
        if m2.any(): E[m2, 2] = self.ppg_enc(ppg[m2]).float()
        return E
    def forward(self, ecg_ii, ecg_v, ppg, availability, quality):
        a = availability.float(); E = self.embed(ecg_ii, ecg_v, ppg, a)
        with torch.autocast(device_type="cuda", enabled=False):
            gin = torch.cat([E.float(), quality.float().unsqueeze(-1), self.chan_id.unsqueeze(0).expand(a.shape[0], -1, -1)], -1)
            s = self.gate(gin).squeeze(-1).masked_fill(a <= 0, -1e9); w = torch.softmax(s, -1) * (a > 0).float()
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
            z = (w.unsqueeze(-1) * E).sum(1)
        return self.head(z).squeeze(-1), w
npar = lambda m: sum(p.numel() for p in m.parameters())
_m = B0BasicFusion(); N_PARAMS = npar(_m); print(_m)
PARAM_PARTS = dict(ecg_encoder_shared=npar(_m.ecg_enc), ppg_encoder=npar(_m.ppg_enc), gate=npar(_m.gate), head=npar(_m.head)); print("params:", N_PARAMS, PARAM_PARTS)
print("참고: E0 16,497 params (joint 2-ch ECG CNN). B0는 PPG encoder·gate 때문에 더 크며 E0와 단순 비교하지 않는다.")
json.dump(dict(model="B0BasicFusion", channels=CH_NAMES, window=[SAMPFROM, SAMPTO], fs=FS, emb_dim=EMB, ecg_encoder="shared (II,V), Conv(1-16-32-64,k7/7/5)+BN+ReLU+MaxPool(4/4/2)+GAP", ppg_encoder="Conv(1-16-32-64,k7/7/5)+BN+ReLU+MaxPool(4/4/2)+GAP",
               gate="Linear(68,16)-ReLU-Linear(16,1) on concat(e_i,q_i,onehot3); masked softmax (a=0 -> weight exactly 0)", head="Linear(64,32)-ReLU-Dropout0.3-Linear(32,1)", quality="B0: q=1 constant for every channel",
               n_params=N_PARAMS, param_parts=PARAM_PARTS, unavailable_channels_skip_encoder=True, noise_augmentation=NOISE_AUGMENTATION_ENABLED, pos_weight=CFG["pos_weight"], training=dict(CFG, seeds=SEEDS),
               channel_dropout=dict(p_ecg=P_DROP_ECG, p_ppg=P_DROP_PPG, constraint="a_II + a_V >= 1 always")), open(RES / "model_config.json", "w"), indent=2, default=str)
json.dump(dict(window="[290 s, 300 s) @250 Hz = 2500 samples", channels=CH_NAMES, usable="header present & not all non-finite & ptp>0 & nonfinite<=10% (linear interpolation) on the actual window", inclusion="a_II + a_V >= 1",
               ecg=dict(band=ECG_BAND, order=ECG_ORDER, filter="sosfiltfilt within window", norm="E0 train-only per-lead z-score (reused from results/b0_ecg/preprocess_train_stats.json; legacy dir name)", norm_stats=ECG_NORM, clip=ECG_CLIP),
               ppg=dict(band=PPG_BAND, order=PPG_ORDER, normalization="window median removal + 1.4826*MAD scaling (std fallback if MAD<1e-4*raw_ptp but std ok; flat if std<1e-4*raw_ptp -> a_PPG=0)", clip=PPG_CLIP, units="NU/mV mixed; absolute amplitude removed per window"),
               unavailable_tensor="all zeros + availability mask", quality_q="1.0 (control condition; no real quality info)"), open(RES / "preprocessing_config.json", "w"), indent=2, default=float)
''')

md("""
## 10. Gate sanity test (mask별)
available weight 합 = 1, unavailable weight = **정확히 0**, NaN/inf 없음을 mask별로 확인한다. 추가로 unavailable channel의 *입력 내용*을 무작위 잡음으로 바꿔도 출력이 바뀌지 않는지(mask 격리) 확인한다.
""")
code(r'''
dev = CFG["device"]; torch.manual_seed(0); mt = B0BasicFusion().to(dev).eval()
masks = [[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0]]; Bt = 4; san = []
for mk in masks:
    a = torch.tensor([mk] * Bt, dtype=torch.float32, device=dev); xi, xv, xp = (torch.randn(Bt, 1, N_SAMP, device=dev) * a[:, k].view(-1, 1, 1) for k in range(3))
    with torch.no_grad(): lg, w = mt(xi, xv, xp, a, torch.ones_like(a))
    wn = w.cpu().numpy(); un = np.array(mk) == 0
    ok = np.isfinite(wn).all() and np.isfinite(lg.cpu().numpy()).all() and np.allclose(wn.sum(1), 1.0, atol=1e-6) and (wn[:, un] == 0).all()
    xi2, xv2, xp2 = (torch.where(a[:, k].view(-1, 1, 1) > 0, x, torch.randn_like(x) * 5) for k, x in enumerate((xi, xv, xp)))
    with torch.no_grad(): lg2, _ = mt(xi2, xv2, xp2, a, torch.ones_like(a))
    iso = bool(torch.allclose(lg, lg2, atol=1e-5))
    san.append(dict(mask=str(mk), weights=np.round(wn[0], 4).tolist(), sum=round(float(wn[0].sum()), 6), unavailable_weight_exact_zero=bool((wn[:, un] == 0).all()), finite=bool(np.isfinite(wn).all()), mask_isolation=iso, ok=bool(ok and iso)))
SAN = pd.DataFrame(san); print(SAN.to_string(index=False)); assert SAN.ok.all()
''')

md("""
## 11. Training-time channel dropout (Train 전용)
**자연 결손 mask를 먼저 적용한 뒤** 그 위에서 synthetic dropout을 적용한다: ECG(II, V) 각 channel을 독립적으로 `p = 0.15`, PPG를 `p = 0.15`로 dropout. 자연적으로 unavailable인 channel은 그대로 0이다. **II와 V가 둘 다 사라지는 경우는 허용하지 않는다**: 독립 dropout 결과 두 ECG가 모두 꺼지면, 원래 available이던 ECG 중 하나를 (seed 연동 난수로) 복원한다. 자연 상태에서 ECG가 하나뿐이면 그 ECG는 dropout하지 않는다. 따라서 `[0,0,1]`, `[0,0,0]`은 생성되지 않는다. dropout 난수는 `torch.Generator(seed + 1000)`로 실험 seed와 결정적으로 연결한다. Validation/Test에는 적용하지 않는다.
""")
code(r'''
def channel_dropout(a_nat, gen):
    """a_nat (B,3) float {0,1} → synthetic dropout 적용 mask. 항상 a_II + a_V >= 1 (a_nat에서 그랬다면)."""
    B = a_nat.shape[0]; u = torch.rand(B, 3, generator=gen); a_new = a_nat * (u >= torch.tensor([P_DROP_ECG, P_DROP_ECG, P_DROP_PPG])).float()
    both_off = (a_new[:, 0] + a_new[:, 1] == 0) & (a_nat[:, 0] + a_nat[:, 1] >= 1)
    if both_off.any():
        coin = torch.rand(B, generator=gen) < 0.5                                       # 둘 다 원래 available이면 II/V 중 하나를 무작위 복원
        pick = torch.where(a_nat[:, 0] == 0, torch.ones(B, dtype=torch.long), torch.where(a_nat[:, 1] == 0, torch.zeros(B, dtype=torch.long), coin.long()))   # 0→II, 1→V
        for b in torch.nonzero(both_off).flatten().tolist(): a_new[b, int(pick[b])] = 1.0
    return a_new
# unit test: Train 자연 mask 위에서 반복 적용
at = DS["train"]["a"]; g1, g2 = torch.Generator().manual_seed(2026 + 1000), torch.Generator().manual_seed(2026 + 1000)
r1 = torch.stack([channel_dropout(at, g1) for _ in range(200)]); r2 = torch.stack([channel_dropout(at, g2) for _ in range(200)])
assert torch.equal(r1, r2), "seed 연동 결정성 실패"
assert ((r1[..., 0] + r1[..., 1]) >= 1).all(), "ECG 모두 사라짐 발생"
assert (r1 <= at.unsqueeze(0)).all(), "자연 결손 channel이 복원됨"
bad = ((r1[..., 0] + r1[..., 1]) == 0) & ((at[:, 0] + at[:, 1] >= 1).unsqueeze(0)); assert not bad.any()
both = (at[:, 0] == 1) & (at[:, 1] == 1) & (at[:, 2] == 1)
print("자연 [1,1,1] event에서 실제 dropout 후 pattern 비율(200 draw):"); pt = pd.Series([str(tuple(int(v) for v in x)) for x in r1[:, both].reshape(-1, 3).tolist()]).value_counts(normalize=True).round(4); print(pt.to_string())
print("실효 drop 비율 (자연 [1,1,1]): II %.4f V %.4f PPG %.4f (지정 p=0.15; ECG는 '둘 다 꺼짐 금지' 규칙 때문에 약간 낮음)" % tuple((1 - r1[:, both].reshape(-1, 3).mean(0)).tolist()))
print("[0,0,1] / [0,0,0] 생성 건수:", int((((r1[..., 0] + r1[..., 1]) == 0) & (at[:, 0] + at[:, 1] >= 1).unsqueeze(0)).sum()), "| 결정성: OK | 자연 결손 유지: OK")
''')

md("""
## 12. 학습·평가 함수 (E0와 동일 규칙)
epoch 선택·early stopping은 Validation AUPRC(patience 8, max 60). threshold는 고정 0.5 / Validation F1 최대(`precision_recall_curve` 후보 argmax, 동률은 첫 번째)를 구분한다. 학습 batch에서만 channel dropout을 적용하고 입력 tensor도 새 mask로 0 처리한다. 평가 함수는 Validation까지만 호출한다. B0 loss: `BCEWithLogitsLoss(pos_weight)`, oversampling 없음.
""")
code(r'''
def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
def batch_iter(d, bs, shuffle, gen=None):
    n = len(d["y"]); idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs): yield idx[i:i + bs]
@torch.no_grad()
def predict(model, d, dev, amp):
    model.eval(); lo, ws = [], []
    for j in batch_iter(d, 256, False):
        a = d["a"][j].to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and dev == "cuda"):
            lg, w = model(d["ii"][j].to(dev), d["v"][j].to(dev), d["ppg"][j].to(dev), a, torch.ones_like(a))
        lo.append(lg.float().cpu()); ws.append(w.float().cpu())
    return torch.cat(lo), torch.cat(ws)
def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return dict(thr=float(thr), tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), sensitivity=sens, specificity=spec, precision=prec, f1=2 * prec * sens / max(prec + sens, 1e-12))
def val_report(logits, y):
    p = torch.sigmoid(logits).numpy(); y = y.numpy().astype(int)
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12); k = int(np.nanargmax(f1[:-1]))
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), at_0p5=metrics_at(y, p, 0.5), at_val_opt=metrics_at(y, p, th[k]))

def train_one(seed, max_epochs, save=None, verbose=True):
    dev = CFG["device"]; Tr, Va = DS["train"], DS["validation"]; set_seed(seed); gen = torch.Generator().manual_seed(seed); gen_drop = torch.Generator().manual_seed(seed + 1000)
    model = B0BasicFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"] and dev == "cuda")
    hist, best, bad, best_state, best_ep = [], -1, 0, None, 0
    for ep in range(1, max_epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0; c_drop, c_nat, ecg0 = torch.zeros(3), torch.zeros(3), 0
        for j in batch_iter(Tr, CFG["batch_size"], True, gen):
            a = channel_dropout(Tr["a"][j], gen_drop)                                   # Train 전용 synthetic channel dropout (자연 mask 위)
            c_drop += (Tr["a"][j] - a).sum(0); c_nat += Tr["a"][j].sum(0); ecg0 += int((((a[:, 0] + a[:, 1]) == 0) & ((Tr["a"][j][:, 0] + Tr["a"][j][:, 1]) >= 1)).sum())
            xi, xv, xp = (Tr[k][j] * a[:, c].view(-1, 1, 1) for c, k in enumerate(("ii", "v", "ppg")))
            xi, xv, xp, a, yb = xi.to(dev), xv.to(dev), xp.to(dev), a.to(dev), Tr["y"][j].to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"): lg, _ = model(xi, xv, xp, a, torch.ones_like(a)); loss = crit(lg.float(), yb)
            assert torch.isfinite(loss), "non-finite loss"
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(yb); n += len(yb)
        lg, _ = predict(model, Va, dev, CFG["amp"]); assert torch.isfinite(lg).all()
        vl = crit(lg.to(dev), Va["y"].to(dev)).item(); rep = val_report(lg, Va["y"])
        row = dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_auroc=rep["auroc"], val_auprc=rep["auprc"], drop_II=float(c_drop[0] / c_nat[0]), drop_V=float(c_drop[1] / c_nat[1]), drop_PPG=float(c_drop[2] / c_nat[2]), ecg_zero_events=ecg0, sec=time.time() - t0); hist.append(row)
        if verbose: print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if row[CFG["select_metric"]] > best:
            best, bad, best_ep = row[CFG["select_metric"]], 0, ep; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(best_state); lg, w = predict(model, Va, dev, CFG["amp"]); rep = val_report(lg, Va["y"])
    rep.update(best_epoch=best_ep, stop_epoch=ep, early_stopped=bool(bad >= CFG["patience"]), max_epochs=max_epochs, seed=seed)
    if save:
        torch.save(dict(state_dict=best_state, seed=seed, best_epoch=best_ep, val_auprc=rep["auprc"], val_auroc=rep["auroc"], val_opt_threshold=rep["at_val_opt"]["thr"], quality="q=1 constant",
                        preprocessing_config=json.load(open(RES / "preprocessing_config.json")), model_config=json.load(open(RES / "model_config.json")), cfg=dict(CFG)), CKPT / f"b0_basic_seed{seed}_best.pt")
        pd.DataFrame(hist).to_csv(RES / f"b0_training_history_seed{seed}.csv", index=False)
        thr = rep["at_val_opt"]["thr"]; pr_ = torch.sigmoid(lg).numpy()
        pdf = pd.DataFrame(dict(event=Va["event"], record=Va["record"], label=Va["y"].numpy().astype(int), logit=lg.numpy(), prob=pr_, pred_0p5=(pr_ >= 0.5).astype(int), pred_val_opt=(pr_ >= thr).astype(int), threshold_val_opt=thr,
                                a_II=Va["a"][:, 0].numpy(), a_V=Va["a"][:, 1].numpy(), a_PPG=Va["a"][:, 2].numpy(), w_II=w[:, 0].numpy(), w_V=w[:, 1].numpy(), w_PPG=w[:, 2].numpy()))
        pdf.to_csv(RES / f"b0_validation_predictions_seed{seed}.csv", index=False); json.dump(rep, open(RES / f"b0_basic_seed{seed}_val_report.json", "w"), indent=2, default=float)
    return model, hist, rep
''')

md("## 13. GPU smoke test (Train/Validation만, 저장 안 함)")
code(r'''
assert CFG["device"] == "cuda"; dev = CFG["device"]; torch.cuda.reset_peak_memory_stats(); set_seed(SEEDS[0]); Tr, Va = DS["train"], DS["validation"]
j = next(batch_iter(Tr, CFG["batch_size"], True, torch.Generator().manual_seed(0))); a_nat = Tr["a"][j]; a = channel_dropout(a_nat, torch.Generator().manual_seed(1))
xi, xv, xp = (Tr[k][j] * a[:, c].view(-1, 1, 1) for c, k in enumerate(("ii", "v", "ppg")))
print("II", tuple(xi.shape), "| V", tuple(xv.shape), "| PPG", tuple(xp.shape), "| availability", tuple(a.shape), "| quality", tuple(torch.ones_like(a).shape), "| y", tuple(Tr["y"][j].shape))
assert tuple(xi.shape) == tuple(xv.shape) == tuple(xp.shape) == (CFG["batch_size"], 1, N_SAMP) and tuple(a.shape) == (CFG["batch_size"], 3)
model = B0BasicFusion().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda")
xi, xv, xp, a_g = xi.to(dev), xv.to(dev), xp.to(dev), a.to(dev); q = torch.ones_like(a_g); print("CUDA transfer OK:", xi.device)
model.train()
with torch.autocast(device_type="cuda", dtype=torch.float16): lg, w = model(xi, xv, xp, a_g, q); loss = crit(lg.float(), Tr["y"][j].to(dev))
scaler.scale(loss).backward(); scaler.unscale_(opt); gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9); gfin = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
scaler.step(opt); scaler.update()
lv, wv = predict(model, Va, dev, True); wv_np = wv.numpy(); av = Va["a"].numpy()
SMOKE = dict(cuda=torch.cuda.get_device_name(0), amp_dtype="float16", logits_shape=tuple(lg.shape), gate_weights_shape=tuple(w.shape), loss=float(loss), loss_finite=bool(torch.isfinite(loss)),
             logits_finite=bool(torch.isfinite(lg).all()), grads_finite=bool(gfin and torch.isfinite(gnorm)), val_n=len(lv), val_logits_finite=bool(torch.isfinite(lv).all()),
             val_gate_sum_to_1=bool(np.allclose(wv_np.sum(1), 1.0, atol=1e-5)), val_unavailable_weight_zero=bool((wv_np[av == 0] == 0).all()), val_gate_finite=bool(np.isfinite(wv_np).all()),
             train_gate_unavailable_zero=bool((w.detach().cpu().numpy()[a.numpy() == 0] == 0).all()), peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20)
print(SMOKE); assert all(SMOKE[k] for k in ("loss_finite", "logits_finite", "grads_finite", "val_logits_finite", "val_gate_sum_to_1", "val_unavailable_weight_zero", "val_gate_finite", "train_gate_unavailable_zero"))
''')

md("## 14. 1 epoch 시간 측정 (seed 1개, 저장 안 함)")
code(r'''
torch.cuda.reset_peak_memory_stats()
_, hist1, _ = train_one(SEEDS[0], max_epochs=1, save=None, verbose=True)
EPOCH_SEC = hist1[0]["sec"]; PEAK_MB = max(torch.cuda.max_memory_allocated() / 2**20, SMOKE["peak_vram_mb"])
print(f"1 epoch ≈ {EPOCH_SEC:.1f}s | peak VRAM {PEAK_MB:.0f} MB | 최대 60 epoch 1 seed ≈ {EPOCH_SEC:.1f} min, 3 seed ≈ {3*EPOCH_SEC:.1f} min (상한; early stopping 시 더 짧음)")
json.dump(dict(smoke=SMOKE, gate_sanity=san, epoch_sec=EPOCH_SEC, peak_vram_mb=PEAK_MB, n_params=N_PARAMS, pos_weight=CFG["pos_weight"]), open(RES / "smoke_test.json", "w"), indent=2, default=str)
json.dump(dict(coverage=cov.reset_index().to_dict("records"), pos_weight=CFG["pos_weight"], b0_train_true=pos_tr, b0_train_false=neg_tr, ppg_status_counts=st_cnt,
               inclusion_rule="a_II + a_V >= 1", E0_subset_reproduced=bool(((A_raw[:, 0] & A_raw[:, 1]) == ev.in_E0.values).all()), n_params=N_PARAMS,
               flags=dict(RUN_B0_FULL_TRAINING=RUN_B0_FULL_TRAINING, TEST_EVALUATION_ENABLED=TEST_EVALUATION_ENABLED, NOISE_AUGMENTATION_ENABLED=NOISE_AUGMENTATION_ENABLED)), open(RES / "dataset_summary.json", "w"), indent=2, default=str)
''')

md("""
## 15. B0 본 학습 (`RUN_B0_FULL_TRAINING = True`일 때만, Validation 전용)
사전 고정 3 seed(2026, 2027, 2028)를 모두 학습·보고한다. Test는 평가하지 않는다. Validation predictions에는 availability·gate weight가 함께 저장된다.
""")
code(r'''
if RUN_B0_FULL_TRAINING:
    from sklearn.linear_model import LogisticRegression
    t_all = time.time(); rows, HIST, PRED, REP = [], {}, {}, {}
    for s_ in SEEDS:
        print(f"=== B0 seed {s_} (max_epochs={CFG['max_epochs']}) ==="); t_s = time.time(); _, hist, rep = train_one(s_, CFG["max_epochs"], save=True, verbose=False)
        HIST[s_], REP[s_] = pd.DataFrame(hist), rep; PRED[s_] = pd.read_csv(RES / f"b0_validation_predictions_seed{s_}.csv"); h = HIST[s_]; be = rep["best_epoch"]
        print(f"  best {be} stop {rep['stop_epoch']} early_stopped {rep['early_stopped']} | {time.time()-t_s:.0f}s | val AUROC {rep['auroc']:.4f} AUPRC {rep['auprc']:.4f}")
        for tag, key in (("0.5", "at_0p5"), ("val_opt", "at_val_opt")):
            rows.append(dict(seed=s_, threshold_type=tag, best_epoch=be, stop_epoch=rep["stop_epoch"], early_stopped=rep["early_stopped"], best_at_max_epoch=be == CFG["max_epochs"],
                             train_loss_at_best=h.train_loss[be - 1], val_loss_at_best=h.val_loss[be - 1], auroc=rep["auroc"], auprc=rep["auprc"], **rep[key]))
    TRAIN_SEC = time.time() - t_all
    M = pd.DataFrame(rows); M.to_csv(RES / "b0_validation_metrics_by_seed.csv", index=False)
    cols = ["seed", "best_epoch", "stop_epoch", "auroc", "auprc", "thr", "sensitivity", "specificity", "precision", "f1", "tp", "fn", "fp", "tn"]
    for tag in ("val_opt", "0.5"): print(f"\n=== Validation @ threshold {tag} ===" + ("  [주 결과]" if tag == "val_opt" else "  [참고]")); print(M[M.threshold_type == tag][cols].round(4).to_string(index=False))
    mv = M[M.threshold_type == "val_opt"]; m5 = M[M.threshold_type == "0.5"]
    ms = lambda d, c: dict(mean=float(d[c].mean()), std=float(d[c].std(ddof=1)))
    summary = dict(val_opt={c: ms(mv, c) for c in ["auroc", "auprc", "f1", "sensitivity", "specificity", "precision"]}, thr0p5={c: ms(m5, c) for c in ["f1", "sensitivity", "specificity", "precision"]},
                   threshold=dict(mean=float(mv.thr.mean()), std=float(mv.thr.std(ddof=1)), min=float(mv.thr.min()), max=float(mv.thr.max()), per_seed=dict(zip(map(str, SEEDS), mv.thr.tolist())), note="seed별 threshold를 유지; 평균은 참고용"),
                   best_epochs=dict(zip(map(str, SEEDS), mv.best_epoch.tolist())), stop_epochs=dict(zip(map(str, SEEDS), mv.stop_epoch.tolist())), any_best_at_max_epoch=bool(mv.best_at_max_epoch.any()),
                   total_train_sec=TRAIN_SEC, n_val=int(len(PRED[SEEDS[0]])), flags=dict(TEST_EVALUATION_ENABLED=TEST_EVALUATION_ENABLED))
    print("\n[3-seed Validation, val-opt threshold, mean ± std(ddof=1)]")
    for c, v in summary["val_opt"].items(): print(f"  {c}: {v['mean']:.4f} ± {v['std']:.4f}")
    print("  threshold:", {k: round(v, 4) for k, v in summary["threshold"].items() if k in ("mean", "std", "min", "max")}, "| 전체 학습 시간 %.1fs" % TRAIN_SEC)

    # ---- 학습 곡선 / overfitting ----
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.3))
    for s_ in SEEDS:
        h = HIST[s_]; axs[0].plot(h.epoch, h.train_loss, label=f"train {s_}"); axs[1].plot(h.epoch, h.val_loss, label=f"val {s_}"); axs[2].plot(h.epoch, h.val_auprc, label=f"{s_}")
        axs[1].axvline(REP[s_]["best_epoch"], ls=":", lw=0.7, color="gray")
    for ax, t in zip(axs, ("Train loss", "Validation loss", "Validation AUPRC")): ax.set_title(t); ax.set_xlabel("epoch"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "b0_training_curves.png", dpi=100); plt.show()
    ov = []
    for s_ in SEEDS:
        h = HIST[s_]; be = REP[s_]["best_epoch"]; post = h[h.epoch > be]
        ov.append(dict(seed=s_, best_epoch=be, stop_epoch=REP[s_]["stop_epoch"], val_loss_at_best=h.val_loss[be - 1], val_loss_min=h.val_loss.min(), val_loss_min_epoch=int(h.val_loss.idxmin() + 1), val_loss_at_stop=h.val_loss.iloc[-1],
                       post_best_val_loss_mean=float(post.val_loss.mean()) if len(post) else np.nan, train_loss_at_best=h.train_loss[be - 1], train_loss_at_stop=h.train_loss.iloc[-1], auprc_at_best=h.val_auprc[be - 1],
                       auprc_std_epochs_5_to_best=float(h.val_auprc[4:be].std()) if be > 5 else np.nan, auprc_post_best_max=float(post.val_auprc.max()) if len(post) else np.nan))
    OV = pd.DataFrame(ov); print("\n[Overfitting 확인]"); print(OV.round(4).to_string(index=False)); OV.to_csv(RES / "b0_overfitting_check.csv", index=False)

    # ---- synthetic dropout 실제 비율 ----
    dr = pd.DataFrame([dict(seed=s_, drop_II=HIST[s_].drop_II.mean(), drop_V=HIST[s_].drop_V.mean(), drop_PPG=HIST[s_].drop_PPG.mean(), ecg_zero_events_total=int(HIST[s_].ecg_zero_events.sum())) for s_ in SEEDS])
    print("\n[Train synthetic dropout 실제 비율 (자연 available 중 꺼진 비율, 전 epoch 평균)]"); print(dr.round(4).to_string(index=False)); dr.to_csv(RES / "b0_synthetic_dropout_rates.csv", index=False)
    assert (dr.ecg_zero_events_total == 0).all(), "ECG 0개 상태 생성됨"

    # ---- availability-only diagnostic (공식 B0 아님) ----
    Tr, Va = DS["train"], DS["validation"]; feat = lambda d: np.c_[d["a"].numpy(), (d["a"][:, 0] + d["a"][:, 1]).numpy()]
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(feat(Tr), Tr["y"].numpy().astype(int)); pv = lr.predict_proba(feat(Va))[:, 1]; yv_ = Va["y"].numpy().astype(int)
    AO = dict(inputs=["a_II", "a_V", "a_PPG", "n_ecg"], model="LogisticRegression(C=1, class_weight=balanced), Train 학습·Validation 평가", val_auroc=float(roc_auc_score(yv_, pv)), val_auprc=float(average_precision_score(yv_, pv)),
              val_prevalence=float(yv_.mean()), coef=dict(zip(["a_II", "a_V", "a_PPG", "n_ecg"], lr.coef_[0].round(4).tolist())), note="진단용 baseline이며 공식 B0가 아님; quality/flat/amplitude/unit 미사용")
    json.dump(AO, open(RES / "b0_availability_only_diagnostic.json", "w"), indent=2); print("\n[availability-only Validation] AUROC %.4f AUPRC %.4f (prevalence %.3f) coef %s" % (AO["val_auroc"], AO["val_auprc"], AO["val_prevalence"], AO["coef"]))
    summary["availability_only"] = AO; summary["b0_minus_availability_only"] = dict(d_auroc=summary["val_opt"]["auroc"]["mean"] - AO["val_auroc"], d_auprc=summary["val_opt"]["auprc"]["mean"] - AO["val_auprc"])
    print("B0 3-seed 평균 − availability-only: ΔAUROC %.4f ΔAUPRC %.4f" % (summary["b0_minus_availability_only"]["d_auroc"], summary["b0_minus_availability_only"]["d_auprc"]))

    # ---- availability pattern별 Validation 분석 (val-opt threshold, seed별) ----
    pat_rows = []; PATS = ["1/1/1", "1/1/0", "1/0/1", "1/0/0", "0/1/1", "0/1/0"]
    for s_ in SEEDS:
        d = PRED[s_].copy(); d["pat"] = d.a_II.astype(int).astype(str) + "/" + d.a_V.astype(int).astype(str) + "/" + d.a_PPG.astype(int).astype(str)
        for pt in PATS:
            g = d[d.pat == pt]; nt, nfa = int(g.label.sum()), int(len(g) - g.label.sum())
            row = dict(seed=s_, pattern=pt, n=len(g), n_true=nt, n_false=nfa, mean_score=float(g.prob.mean()) if len(g) else np.nan, pred_true=int(g.pred_val_opt.sum()), pred_false=int(len(g) - g.pred_val_opt.sum()))
            tp = int(((g.label == 1) & (g.pred_val_opt == 1)).sum()); fn = nt - tp; fp = int(((g.label == 0) & (g.pred_val_opt == 1)).sum()); tn = nfa - fp; row.update(tp=tp, fn=fn, fp=fp, tn=tn)
            if nt >= 5: row["sensitivity"] = tp / nt
            if nfa >= 5: row["specificity"] = tn / nfa
            if nt >= 5 and nfa >= 5: row["f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
            if nt >= 10 and nfa >= 10: row["auroc"] = roc_auc_score(g.label, g.prob)
            pat_rows.append(row)
    PA = pd.DataFrame(pat_rows); PA.to_csv(RES / "b0_validation_pattern_analysis.csv", index=False)
    print("\n[Validation availability pattern별 (val-opt threshold; 표본<5(class별)면 해당 metric 미계산)]"); print(PA.round(3).to_string(index=False))

    # ---- gate weight 분석 (모델 내부의 상대적 fusion weight) ----
    gw = []
    for s_ in SEEDS:
        d = PRED[s_].copy(); d["pat"] = d.a_II.astype(int).astype(str) + "/" + d.a_V.astype(int).astype(str) + "/" + d.a_PPG.astype(int).astype(str)
        for pt in PATS:
            for lbn, g in (("all", d[d.pat == pt]), ("True", d[(d.pat == pt) & (d.label == 1)]), ("False", d[(d.pat == pt) & (d.label == 0)])):
                if len(g): gw.append(dict(seed=s_, pattern=pt, label=lbn, n=len(g), **{f"w_{k}_{st}": getattr(g[f"w_{k}"], st)() for k in ("II", "V", "PPG") for st in ("mean", "median")}))
    GW = pd.DataFrame(gw); GW.to_csv(RES / "b0_gate_weight_summary.csv", index=False)
    a111 = GW[(GW.pattern == "1/1/1")]; print("\n[all-available 1/1/1 gate weight (모델 내부의 상대적 fusion weight)]"); print(a111[["seed", "label", "n", "w_II_mean", "w_V_mean", "w_PPG_mean", "w_II_median", "w_V_median", "w_PPG_median"]].round(4).to_string(index=False))
    print("3-seed 평균 (1/1/1, all):", a111[a111.label == "all"][["w_II_mean", "w_V_mean", "w_PPG_mean"]].mean().round(4).to_dict())
    print("3-seed 평균 True:", a111[a111.label == "True"][["w_II_mean", "w_V_mean", "w_PPG_mean"]].mean().round(4).to_dict(), "| False:", a111[a111.label == "False"][["w_II_mean", "w_V_mean", "w_PPG_mean"]].mean().round(4).to_dict())
    summary["gate_all_available_mean"] = a111[a111.label == "all"][["w_II_mean", "w_V_mean", "w_PPG_mean"]].mean().to_dict(); summary["synthetic_dropout"] = dr.to_dict("records")
    json.dump(summary, open(RES / "b0_validation_summary.json", "w"), indent=2, default=float)
    assert all(np.isfinite(PRED[s_][["logit", "prob", "w_II", "w_V", "w_PPG"]].values).all() for s_ in SEEDS), "NaN/inf"
else:
    print("RUN_B0_FULL_TRAINING = False — B0 본 학습은 실행하지 않음.")
''')

md("## 16. Test 잠금 확인 (개수·loader shape만)")
code(r'''
assert not TEST_EVALUATION_ENABLED, "공식 Test 평가는 이 Notebook 단계에서 켜지 않는다"
d = DS["test"]; print("Test loader(개수·shape만): n", len(d["y"]), "| True", int(d["y"].sum()), "| False", int(len(d["y"]) - d["y"].sum()), "| ii", tuple(d["ii"].shape), "ppg", tuple(d["ppg"].shape), "a", tuple(d["a"].shape), "— forward/지표/threshold 없음")
''')

md("## 17. 준비 상태 요약")
code(r'''
print("[B0 READINESS] RUN_B0_FULL_TRAINING:", RUN_B0_FULL_TRAINING, "| TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED, "| NOISE_AUGMENTATION_ENABLED:", NOISE_AUGMENTATION_ENABLED)
print(cov[["total", "included", "coverage_%", "true", "false"]].to_string()); print("params", N_PARAMS, "| pos_weight", round(CFG["pos_weight"], 4), "| gate sanity ok:", bool(SAN.ok.all()))
print(f"smoke OK | epoch {EPOCH_SEC:.1f}s | peak {PEAK_MB:.0f} MB")
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
out = ROOT / "03_vt_b0_basic_fusion.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
