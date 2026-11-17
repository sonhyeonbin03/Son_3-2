"""02_vt_ecg_baseline.ipynb 생성기 (B0: ECG II+V 전용 1D-CNN baseline 준비)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
import os
RUNFLAG = "True" if os.environ.get("VT_RUN_FULL") == "1" else "False"
TESTFLAG = "True" if os.environ.get("VT_TEST") == "1" else "False"
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n").replace("__RUNFLAG__", RUNFLAG).replace("__TESTFLAG__", TESTFLAG)))

md("""
# 02. B0 — ECG II + V 전용 1D-CNN baseline (준비 단계)

**목적**: VTaC 공통 ECG `II`, `V` 10초(`[290 s, 300 s)`)만으로 True VT / False VT를 가르는 가장 단순하고 재현 가능한 딥러닝 baseline B0를 *공정하게 학습할 준비가 되었는지* 확인한다.

**B0에 쓰지 않는 것**: PPG, ABP, SQI/quality score, availability mask, modality·channel dropout, learned gate, masked softmax, abstention, input exclusion, 품질 이상 flag, header availability feature. 다른 lead로 대체(fallback)하거나 0으로 채우지 않는다.

**Test 정책**: Test는 *개수 검증*(coverage, class 분포)과 loader 구성까지만 한다. Test 신호로 어떤 규칙·hyperparameter도 정하지 않고 Test 성능은 계산하지 않는다 (`TEST_EVALUATION_ENABLED = False`).

**이 Notebook의 기본 동작** (`RUN_B0_FULL_TRAINING = False`): 데이터 검사 → common subset → 전처리 확인 → GPU smoke test → 1 epoch 시간 측정 → availability-only 진단. 본 학습은 스위치를 True로 바꿔야 시작한다.

VT와 WSD4의 데이터·scaler·checkpoint·metric은 섞지 않는다 (CLAUDE.md VT-6).
""")

md("## 1. 설정 (모든 하이퍼파라미터·스위치를 한 곳에)")
code(r'''
import json, time, math, warnings, ast
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
import wfdb
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
import matplotlib
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=UserWarning)

# ---- 안전 스위치 ----
TEST_EVALUATION_ENABLED = __TESTFLAG__   # B0 구조·budget 고정 후 Test를 한 번만 평가(15절). 평가 후에는 test_evaluation_record.json이 재계산을 막는다.
RUN_B0_FULL_TRAINING    = __RUNFLAG__   # True일 때만 3-seed 본 학습 실행

# ---- 경로 ----
PROJ   = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
VTAC   = PROJ / "data" / "vtac_v1_1" / "vtac-1.1"          # 읽기 전용
ANN    = VTAC / "annotated_waveforms"
AUDIT  = PROJ / "audit_outputs" / "01_vt_data_audit"
RES    = PROJ / "results" / "b0_ecg"
CKPT   = PROJ / "checkpoints" / "b0_ecg"
FIG    = PROJ / "figures" / "b0_ecg"
CACHE  = PROJ / "cache"
for p in (RES, CKPT, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)

# ---- 데이터 규약 ----
FS, T0_SEC, WIN_SEC = 250, 300.0, 10.0           # VTaC v1.1 dataset-defined alarm onset = 300 s
SAMPFROM, SAMPTO, N_SAMP = int((T0_SEC-WIN_SEC)*FS), int(T0_SEC*FS), int(WIN_SEC*FS)   # 72500, 75000, 2500
LEADS = ["II", "V"]                               # channel order: 0 = II, 1 = V (WFDB signal name으로 선택)
MAX_NONFINITE_FRAC = 0.10                         # 5절에서 Train 관찰에 근거해 정한 값 (모든 split에 동일 적용)
BANDPASS_HZ, BP_ORDER = (0.5, 40.0), 4            # 7절 근거
CLIP_Z = 10.0                                     # 8절 근거

# ---- 학습 설정 ----
SEEDS = [2026, 2027, 2028]                        # 사전 고정 3 seed. smoke test는 SEEDS[0] 하나만 사용
CFG = dict(
    device="cuda" if torch.cuda.is_available() else "cpu",
    batch_size=64, lr=1e-3, optimizer="AdamW", weight_decay=1e-2,
    max_epochs=60, patience=8, amp=True, num_workers=0,   # 데이터가 메모리 상주 텐서라 DataLoader worker 불필요
    select_metric="val_auprc",                            # 사전 지정: epoch 선택·early stopping 기준 (Validation AUPRC, 높을수록 좋음)
    pos_weight=None,                                      # 9절에서 Train label로 계산
)
# 40 epoch run(이전 실험)은 results/b0_ecg/ , checkpoints/b0_ecg/ 최상위에 보존. 60 epoch run은 하위 폴더에 따로 저장.
RUN_TAG = "max60"
RES_RUN, CKPT_RUN = RES / RUN_TAG, CKPT / RUN_TAG
for p in (RES_RUN, CKPT_RUN): p.mkdir(parents=True, exist_ok=True)
print("device:", CFG["device"], "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", "| torch", torch.__version__)
print("window samples:", SAMPFROM, "->", SAMPTO, "(", N_SAMP, ")")
''')

md("""
## 2. 라벨·공식 split 로드
원본 CSV를 읽기만 한다. split 이름 `val`은 표시용으로만 `validation`으로 바꾼다.
""")
code(r'''
lab = pd.read_csv(VTAC/"event_labels.csv"); spl = pd.read_csv(VTAC/"benchmark_data_split.csv")
lab["label"] = lab["decision"].astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
assert lab["label"].notna().all() and lab["event"].is_unique
spl["split"] = spl["split"].str.strip().str.lower().replace({"val": "validation"})
ev = spl.merge(lab[["event", "label"]], on="event", how="left"); assert ev["label"].notna().all() and len(ev) == 5037
ev["label"] = ev["label"].astype(int)
print(ev.groupby("split")["label"].agg(events="size", true="sum").assign(false=lambda d: d.events-d.true))

# 헤더에서 II/V 존재 여부 (신호 이름 기준)
def header_names(r):
    return tuple(wfdb.rdheader(str(ANN/r.record/r.event)).sig_name)
ev["sig_name"] = [header_names(r) for r in ev.itertuples()]
ev["hdr_II_V"] = ev["sig_name"].map(lambda t: "II" in t and "V" in t)
print("header에 II·V 둘 다 있는 event:", int(ev.hdr_II_V.sum()), "/", len(ev))
''')

md("""
## 3. II·V 10초 window 읽기 (신호 이름 기준)
`wfdb.rdrecord(channel_names=["II","V"])`로 읽어 channel 0 = II, 1 = V를 고정한다. 읽은 raw 값(물리 단위)을 non-finite 그대로 보존한다. 경보 이후 sample은 읽지 않는다 (`sampto = 75000`, 끝 제외).
""")
code(r'''
cand = ev[ev.hdr_II_V].reset_index(drop=True)
cache_npy, cache_idx = CACHE/"b0_raw_IIV.npy", CACHE/"b0_raw_IIV_index.csv"
t = time.time()
if cache_npy.exists() and cache_idx.exists() and list(pd.read_csv(cache_idx).event) == list(cand.event):
    RAW = np.load(cache_npy); UNITS = pd.read_csv(cache_idx)["units"].tolist()
else:
    RAW = np.full((len(cand), 2, N_SAMP), np.nan, np.float32); UNITS = []
    for i, r in enumerate(cand.itertuples()):
        rec = wfdb.rdrecord(str(ANN/r.record/r.event), sampfrom=SAMPFROM, sampto=SAMPTO, channel_names=LEADS, physical=True)
        assert rec.fs == FS and rec.p_signal.shape == (N_SAMP, 2), (r.event, rec.p_signal.shape)
        RAW[i] = rec.p_signal.T; UNITS.append("|".join(rec.units))
    np.save(cache_npy, RAW); cand.assign(units=UNITS)[["event", "units"]].to_csv(cache_idx, index=False)
cand["units"] = UNITS
print("RAW", RAW.shape, RAW.dtype, f"({time.time()-t:.1f}s)  | inf:", int(np.isinf(RAW).sum()))
''')

md("""
## 4. ECG 단위 감사 (Train / Validation)
""")
code(r'''
fin = np.isfinite(RAW); nonfin = (~fin).sum(2)                       # (N, 2)
ptp = np.nanmax(np.where(fin, RAW, -np.inf), 2) - np.nanmin(np.where(fin, RAW, np.inf), 2)
cand["usable_raw"] = ((nonfin < N_SAMP) & (ptp > 0)).all(1)         # 감사와 동일: 완전 non-finite 아님 & 값이 변함
cand["nonfin_II"], cand["nonfin_V"] = nonfin[:, 0], nonfin[:, 1]
tv = cand.split.isin(["train", "validation"]).values
print("unit별 event 수 (Train+Validation, II|V):"); print(cand[tv].groupby(["split", "units"]).size())
for k, n in enumerate(LEADS):
    for sp in ["train", "validation"]:
        m = (cand.split == sp).values & cand.usable_raw.values
        v = RAW[m][:, k][np.isfinite(RAW[m][:, k])]
        print(f"{n} {sp:10s} amplitude(mV) 1/50/99/99.9 pct:", np.round(np.percentile(v, [1, 50, 99, 99.9]), 3), "| min/max:", np.round([v.min(), v.max()], 2))
assert cand[tv].units.nunique() == 1, "단위가 섞여 있음 — 별도 처리 필요"
''')

md("""
## 5. 부분 non-finite 현황 → 처리 규칙 (Train 관찰로만 결정)
완전히 non-finite거나 값이 변하지 않는 channel은 *usable이 아님*(B0 common subset 제외). 일부만 non-finite인 event를 **Train에서 먼저** 확인하고, 규칙은 Train 관찰만으로 정한다. Validation/Test 값은 규칙 결정에 쓰지 않는다 (아래 표에서 Train 행만 근거).
""")
code(r'''
def gap_lengths(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1); return (e - s).tolist()
part = cand[cand.usable_raw & ((cand.nonfin_II > 0) | (cand.nonfin_V > 0))].copy()
part["gaps_II"] = [gap_lengths(~fin[i, 0]) for i in part.index]; part["gaps_V"] = [gap_lengths(~fin[i, 1]) for i in part.index]
print("[Train] 부분 non-finite event:")
print(part[part.split == "train"][["event", "label", "nonfin_II", "nonfin_V", "gaps_II", "gaps_V"]].to_string(index=False))
''')
md("""
**Train 관찰**: 부분 non-finite는 소수이고, 대부분 64 sample(≈0.26 s) 길이의 짧은 내부 gap이며 한 event(`a97a20_0137`)는 2,251/2,500 sample(90%)이 비어 있다.
**규칙 (결정적, 모든 split 동일 적용)**: channel별 non-finite 비율이 `MAX_NONFINITE_FRAC = 10%` 이하이면 해당 channel을 선형 보간(`np.interp`, 가장자리는 가장 가까운 유한값)한다. 10%를 넘으면 그 event는 B0 common subset에서 **제외**한다(대체·0 채움 없음). 임계값은 Train의 gap 분포(짧은 gap 대 90% 결손)가 뚜렷이 갈리는 점에 근거하며 Validation/Test 성능이나 분포로 조정하지 않는다.
""")
code(r'''
cand["nonfin_frac_max"] = np.maximum(cand.nonfin_II, cand.nonfin_V) / N_SAMP
cand["in_b0"] = cand.usable_raw & (cand.nonfin_frac_max <= MAX_NONFINITE_FRAC)
cand["interpolated"] = cand.in_b0 & (np.maximum(cand.nonfin_II, cand.nonfin_V) > 0)
print("usable_raw → in_b0 제외(비율>10%):", int((cand.usable_raw & ~cand.in_b0).sum()), "| 보간 적용 event:", int(cand.interpolated.sum()))
print(cand.groupby("split")[["usable_raw", "in_b0", "interpolated"]].sum())

def fill_nonfinite(x):                         # x: (2, T)
    x = x.copy()
    for c in range(x.shape[0]):
        m = ~np.isfinite(x[c])
        if m.any(): x[c, m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), x[c, ~m])
    return x
''')

md("""
## 6. B0 II+V common subset: coverage와 class 분포
coverage 분모 = 해당 split의 전체 라벨 event. 제외된 event도 사유와 함께 `event_metadata.csv`에 보존한다.
""")
code(r'''
tot = ev.groupby("split")["label"].agg(total="size", total_true="sum").assign(total_false=lambda d: d.total - d.total_true)
sub = cand[cand.in_b0].groupby("split")["label"].agg(b0="size", b0_true="sum").assign(b0_false=lambda d: d.b0 - d.b0_true)
cov = tot.join(sub).loc[["train", "validation", "test"]]
cov["coverage_%"] = (100 * cov.b0 / cov.total).round(1)
cov["true_rate_all_%"] = (100 * cov.total_true / cov.total).round(1); cov["true_rate_b0_%"] = (100 * cov.b0_true / cov.b0).round(1)
print(cov.to_string())
print("\n전체:", int(cov.b0.sum()), "/", int(cov.total.sum()), f"({100*cov.b0.sum()/cov.total.sum():.1f}%)  True-rate all {100*cov.total_true.sum()/cov.total.sum():.1f}% → subset {100*cov.b0_true.sum()/cov.b0.sum():.1f}%")

# 제외 사유 + 사후 분석용 metadata (모델 입력 아님)
qs = pd.read_csv(AUDIT/"channel_quality_stats.csv")
ecg_q = qs[qs.kind == "ECG"].groupby("event").agg(any_ecg_flat=("flat_full", "any"), any_ecg_nonfinite=("has_nonfinite", "any"),
                                                 any_ecg_run_ge_1s=("run_ge_1s", "any"), any_ecg_extreme=("extreme_gt5pct", "any"), any_ecg_near_zero=("near_zero", "any")).reset_index()
meta = ev.drop(columns=["sig_name"]).merge(cand[["event", "usable_raw", "in_b0", "interpolated", "nonfin_frac_max"]], on="event", how="left").merge(ecg_q, on="event", how="left")
meta["exclusion_reason"] = np.select([~meta.hdr_II_V, meta.usable_raw == False, (meta.usable_raw == True) & (meta.in_b0 == False)],
                                     ["header에 II/V 없음", "II 또는 V가 window 내 완전 non-finite/상수", f"non-finite 비율>{MAX_NONFINITE_FRAC:.0%}"], "")
meta.to_csv(RES/"event_metadata.csv", index=False)
print(meta[meta.split != "test"].exclusion_reason.replace("", "(포함)").value_counts().to_string())
''')

md("""
## 7. 전처리 후보 감사 → 하나의 공통 전처리 고정
Train에서 True/False × (정상 품질 / 잡음·결함) raw window를 직접 보고, Train 전체의 중앙값 PSD로 baseline wander·전원 잡음 필요성을 본다. 필터는 **Test 성능을 보고 정하지 않고, Validation 반복 탐색도 하지 않는다.**
""")
code(r'''
tr = cand[(cand.split == "train") & cand.in_b0].reset_index().merge(meta[["event", "any_ecg_flat", "any_ecg_run_ge_1s", "any_ecg_extreme"]], on="event")
tr["noisy"] = tr.any_ecg_flat | tr.any_ecg_run_ge_1s | tr.any_ecg_extreme
print("Train 결함 flag(flat/1초 동일값/극단값 반복) × label:"); print(pd.crosstab(tr.label, tr.noisy))
rng = np.random.RandomState(0); picks = []
for lb in (1, 0):
    for nz in (False, True):
        g = tr[(tr.label == lb) & (tr.noisy == nz)]; picks += [(lb, nz, int(i)) for i in rng.choice(g["index"].values, min(2, len(g)), replace=False)]
fig, axs = plt.subplots(len(picks), 2, figsize=(14, 2.0 * len(picks)), sharex=True)
tt = np.arange(N_SAMP) / FS
for ax_row, (lb, nz, i) in zip(axs, picks):
    x = fill_nonfinite(RAW[i])
    for k, ax in enumerate(ax_row):
        ax.plot(tt, x[k], lw=0.6); ax.set_ylabel(f"{LEADS[k]} (mV)", fontsize=7)
    ax_row[0].set_title(f"{'True' if lb else 'False'} VT | {'noisy/defect' if nz else 'clean-ish'} | {cand.event[i]}", fontsize=8, loc="left")
axs[-1][0].set_xlabel("s (290→300)"); axs[-1][1].set_xlabel("s (290→300)")
plt.tight_layout(); plt.savefig(FIG/"raw_examples_train.png", dpi=110); plt.show()
''')
code(r'''
trm = (cand.split == "train") & cand.in_b0
Xtr_raw = np.stack([fill_nonfinite(x) for x in RAW[trm.values]])
f, P = welch(Xtr_raw, fs=FS, nperseg=512, axis=2); Pm = np.median(P, 0)
fig, ax = plt.subplots(figsize=(7, 3.2))
for k in range(2): ax.semilogy(f, Pm[k], label=LEADS[k])
for fr in (0.5, 40): ax.axvline(fr, color="gray", ls="--", lw=0.7)
ax.set_xlim(0, 125); ax.set_xlabel("Hz"); ax.set_ylabel("median PSD (Train)"); ax.legend(); plt.tight_layout(); plt.savefig(FIG/"psd_train_raw.png", dpi=110); plt.show()
band = lambda a, b, k: float(Pm[k, (f >= a) & (f < b)].sum())
for k, n in enumerate(LEADS):
    print(f"{n}: 에너지 비율  <0.5Hz {band(0,0.5,k)/band(0,125,k):.3f} | 0.5-40Hz {band(0.5,40,k)/band(0,125,k):.3f} | >40Hz {band(40,125,k)/band(0,125,k):.4f}",
          f"| PSD(60Hz)/PSD(55Hz) {Pm[k,np.argmin(abs(f-60))]/Pm[k,np.argmin(abs(f-55))]:.2f}, PSD(50Hz)/PSD(45Hz) {Pm[k,np.argmin(abs(f-50))]/Pm[k,np.argmin(abs(f-45))]:.2f}")
''')
md("""
**선택한 공통 전처리 (고정)**: ① 선형 보간(5절) → ② 4차 Butterworth **0.5–40 Hz 대역통과**(`sosfiltfilt`, 10초 window 안의 데이터만 사용, 경보 이후 sample 사용 없음) → ③ Train-only z-score(8절) → ④ ±10σ clip.

**근거(신호 특성 + 문헌 관행)**: (a) 저주파 baseline drift 제거를 위해 ≥0.5 Hz 고역통과가 ECG 모니터링의 통상 기준이다. (b) VT·QRS·T 에너지는 대부분 40 Hz 이하이고 근전도·전원 잡음은 그보다 높아, 40 Hz 저역통과가 전원 잡음(50/60 Hz) 영역을 함께 줄이므로 **별도 notch는 두지 않는다**(위 PSD에서 전원 대역 성분이 선택 대역 밖에 있음을 확인). (c) 후보를 여러 개 비교·탐색하지 않고 하나만 고정한다. 필터 효과의 성능 비교는 하지 않는다.
""")
code(r'''
SOS = butter(BP_ORDER, BANDPASS_HZ, btype="band", fs=FS, output="sos")
def preprocess_window(x):          # x: (2, T) raw mV (non-finite 포함 가능) → 필터링된 (2, T) float32, 정규화 전
    return sosfiltfilt(SOS, fill_nonfinite(x), axis=1).astype(np.float32)
XF = np.zeros_like(RAW)
for i in np.flatnonzero(cand.in_b0.values): XF[i] = preprocess_window(RAW[i])
print("filtered finite:", bool(np.isfinite(XF[cand.in_b0.values]).all()))
''')

md("""
## 8. Train-only 정규화
II, V 각각 Train subset의 평균·표준편차(전체 sample 풀링)를 계산하고 Validation/Test에는 그대로 적용한다. Train에서 극단 amplitude(|z|>10)가 소수 존재하므로 정규화 후 ±10σ로 clip한다(clip 임계는 Train 분포 관찰로 정하고 고정).
""")
code(r'''
trm = ((cand.split == "train") & cand.in_b0).values
NORM = {LEADS[k]: dict(mean=float(XF[trm][:, k].mean()), std=float(XF[trm][:, k].std())) for k in range(2)}
print(NORM)
z_tr = np.stack([(XF[trm][:, k] - NORM[LEADS[k]]["mean"]) / NORM[LEADS[k]]["std"] for k in range(2)], 1)
print("Train |z|>10 비율:", [float((np.abs(z_tr[:, k]) > CLIP_Z).mean()) for k in range(2)], "| max|z|:", [float(np.abs(z_tr[:, k]).max()) for k in range(2)])
def normalize(xf):                 # xf: (N,2,T) → Train 통계 적용 후 clip
    out = np.empty_like(xf)
    for k in range(2): out[:, k] = (xf[:, k] - NORM[LEADS[k]]["mean"]) / NORM[LEADS[k]]["std"]
    return np.clip(out, -CLIP_Z, CLIP_Z).astype(np.float32)
json.dump(dict(norm=NORM, bandpass_hz=BANDPASS_HZ, bp_order=BP_ORDER, clip_z=CLIP_Z, max_nonfinite_frac=MAX_NONFINITE_FRAC, leads=LEADS, fit_split="train", n_fit_events=int(trm.sum())),
          open(RES/"preprocess_train_stats.json", "w"), indent=2)

XN = np.zeros_like(XF); m_b0 = cand.in_b0.values; XN[m_b0] = normalize(XF[m_b0])
print("정규화 후 NaN/inf:", int((~np.isfinite(XN[m_b0])).sum()), "| Train mean/std per lead:", XN[trm].mean((0, 2)).round(3), XN[trm].std((0, 2)).round(3))
print("Validation mean/std per lead (Train 통계 적용):", XN[((cand.split=="validation")&cand.in_b0).values].mean((0, 2)).round(3), XN[((cand.split=="validation")&cand.in_b0).values].std((0, 2)).round(3))
''')

md("""
## 9. Dataset 구성, 모델, Train-only `pos_weight`
- 입력 `(B, 2, 2500)`, channel 0 = II, 1 = V. 증강 없음.
- class 불균형은 **Train label만으로 계산한 `pos_weight`** 하나로 처리(oversampling 병행 안 함).
- Test는 *텐서 구성과 개수 검증까지만* 하고 어떤 forward도 하지 않는다.
""")
code(r'''
def split_arrays(sp):
    m = ((cand.split == sp) & cand.in_b0).values
    return torch.from_numpy(XN[m]), torch.from_numpy(cand.label.values[m].astype(np.float32)), cand.event.values[m]
Xtr, ytr, etr = split_arrays("train"); Xva, yva, eva = split_arrays("validation"); Xte, yte, ete = split_arrays("test")
print("Train", tuple(Xtr.shape), "Val", tuple(Xva.shape), "Test(loader 검증만)", tuple(Xte.shape))
assert Xtr.shape[1:] == (2, N_SAMP) and len(Xte) == int(cov.loc["test", "b0"])
n_pos, n_neg = float(ytr.sum()), float(len(ytr) - ytr.sum())
CFG["pos_weight"] = n_neg / n_pos
print(f"Train-only pos_weight = n_false/n_true = {n_neg:.0f}/{n_pos:.0f} = {CFG['pos_weight']:.4f}")

class B0CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o, k, p): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p))
        self.features = nn.Sequential(blk(2, 16, 7, 4), blk(16, 32, 7, 4), blk(32, 64, 5, 2))   # 2500 → 625 → 156 → 78
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(self, x):
        return self.head(self.features(x).mean(-1)).squeeze(-1)           # global average pooling → logit
_m = B0CNN(); N_PARAMS = sum(p.numel() for p in _m.parameters())
print(_m); print("parameters:", N_PARAMS)
''')

md("""
## 10. 학습·평가 함수
- epoch 선택·early stopping 기준(사전 지정): **Validation AUPRC**(patience 8). Validation loss, AUROC도 함께 기록.
- threshold는 두 가지를 구분해 보고: **고정 0.5** / **Validation에서 F1을 최대화하는 threshold**(Validation으로만 선택). 모델 selection에는 threshold-dependent 지표를 쓰지 않는다.
- Test는 이 함수들에서 접근하지 않는다.
""")
code(r'''
def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def batches(X, y, bs, shuffle, gen=None):
    idx = torch.randperm(len(X), generator=gen) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]; yield X[j], y[j]

@torch.no_grad()
def predict(model, X, y, dev, amp):
    model.eval(); logits = []
    for xb, _ in batches(X, y, 256, False):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and dev == "cuda"):
            logits.append(model(xb.to(dev, non_blocking=True)).float().cpu())
    return torch.cat(logits)

def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    return dict(thr=float(thr), tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), sensitivity=sens, specificity=spec, f1=2 * prec * sens / max(prec + sens, 1e-12))

def val_report(logits, y):
    p = torch.sigmoid(logits).numpy(); y = y.numpy().astype(int)
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12); k = int(np.nanargmax(f1[:-1]))
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), at_0p5=metrics_at(y, p, 0.5), at_val_opt=metrics_at(y, p, th[k]))

def train_one(seed, max_epochs, save=None, verbose=True):
    dev = CFG["device"]; set_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = B0CNN().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda", enabled=CFG["amp"] and dev == "cuda")
    hist, best, bad, best_state = [], -1, 0, None
    for ep in range(1, max_epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0
        for xb, yb in batches(Xtr, ytr, CFG["batch_size"], True, gen):
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"):
                loss = crit(model(xb).float(), yb)
            assert torch.isfinite(loss), "non-finite loss"
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(xb); n += len(xb)
        lg = predict(model, Xva, yva, dev, CFG["amp"]); assert torch.isfinite(lg).all()
        vl = crit(lg.to(dev), yva.to(dev)).item(); rep = val_report(lg, yva)
        row = dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_auroc=rep["auroc"], val_auprc=rep["auprc"], sec=time.time() - t0); hist.append(row)
        if verbose: print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if row[CFG["select_metric"]] > best:
            best, bad = row[CFG["select_metric"]], 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; best_ep = ep
        else:
            bad += 1
            if bad >= CFG["patience"]: break
    model.load_state_dict(best_state); lg = predict(model, Xva, yva, dev, CFG["amp"]); rep = val_report(lg, yva); rep.update(best_epoch=best_ep, stop_epoch=ep, early_stopped=bool(bad >= CFG["patience"]), max_epochs=max_epochs, seed=seed)
    if save:
        torch.save(dict(state_dict=best_state, cfg={k: v for k, v in CFG.items()}, norm=NORM, seed=seed, best_epoch=best_ep, val_opt_threshold=rep["at_val_opt"]["thr"]), CKPT_RUN / f"b0_seed{seed}_best.pt")
        pd.DataFrame(hist).to_csv(RES_RUN / f"b0_seed{seed}_history.csv", index=False)
        pd.DataFrame(dict(event=eva, label=yva.numpy().astype(int), logit=lg.numpy())).to_csv(RES_RUN / f"b0_seed{seed}_val_predictions.csv", index=False)
        json.dump(rep, open(RES_RUN / f"b0_seed{seed}_val_report.json", "w"), indent=2, default=float)
    return model, hist, rep
''')

md("""
## 11. GPU smoke test (Train/Validation만)
CUDA 인식, AMP, batch shape, forward/BCE/backward/optimizer step, validation forward, NaN/inf, peak VRAM. 결과는 저장하지 않는다(checkpoint 미저장).
""")
code(r'''
assert CFG["device"] == "cuda", "CUDA 없음"
dev = CFG["device"]; torch.cuda.reset_peak_memory_stats(); set_seed(SEEDS[0])
xb, yb = next(batches(Xtr, ytr, CFG["batch_size"], True, torch.Generator().manual_seed(0)))
print("batch:", tuple(xb.shape), tuple(yb.shape), xb.dtype, "| finite:", bool(torch.isfinite(xb).all()))
assert tuple(xb.shape) == (CFG["batch_size"], 2, N_SAMP)
model = B0CNN().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(CFG["pos_weight"], device=dev)); scaler = torch.amp.GradScaler("cuda")
with torch.autocast(device_type="cuda", dtype=torch.float16):
    out = model(xb.to(dev)); loss = crit(out.float(), yb.to(dev))
scaler.scale(loss).backward(); gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9); scaler.step(opt); scaler.update()
lg = predict(model, Xva, yva, dev, True)
SMOKE = dict(cuda=torch.cuda.get_device_name(0), amp_dtype="float16", out_shape=tuple(out.shape), loss=float(loss), grad_norm_finite=bool(torch.isfinite(gnorm)),
             val_logits_finite=bool(torch.isfinite(lg).all()), val_n=len(lg), peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20)
print(SMOKE)
assert SMOKE["grad_norm_finite"] and SMOKE["val_logits_finite"] and math.isfinite(SMOKE["loss"])
''')

md("""
## 12. 1 epoch 시간 측정 (seed 1개, 저장 안 함)
""")
code(r'''
torch.cuda.reset_peak_memory_stats(); t = time.time()
_, hist1, rep1 = train_one(SEEDS[0], max_epochs=1, save=None, verbose=True)
EPOCH_SEC = hist1[0]["sec"]; PEAK_MB = torch.cuda.max_memory_allocated() / 2**20
est_epochs = CFG["max_epochs"]
print(f"1 epoch ≈ {EPOCH_SEC:.1f}s | peak VRAM {PEAK_MB:.0f} MB | 상한({est_epochs} epoch) 1 seed ≈ {EPOCH_SEC*est_epochs/60:.1f} min, 3 seed ≈ {3*EPOCH_SEC*est_epochs/60:.1f} min (early stopping 시 더 짧음)")
json.dump(dict(smoke=SMOKE, epoch_sec=EPOCH_SEC, peak_vram_mb=PEAK_MB, n_params=N_PARAMS, pos_weight=CFG["pos_weight"], seed=SEEDS[0]), open(RES_RUN / "smoke_test.json", "w"), indent=2, default=str)
''')

md("""
## 13. Availability-only 진단 baseline (shortcut diagnostic — B0 CNN과 별개)
"파형을 보지 않고 신호가 *존재/사용 가능한지*만으로 label을 얼마나 맞히는가". 입력은 **II usable, V usable, PPG usable, usable ECG count** 네 개뿐(품질 severity·flatline 등 직접 defect feature 없음). 로지스틱 회귀, Train 적합 → Validation 평가. 정의는 감사(01)와 같은 *window 유효성*(완전 non-finite 아님 & 값이 변함)이며 B0 subset이 아니라 **split 전체 event**에 대해 계산한다. Test에는 적용하지 않는다. 이는 VT 분류 성능이 아니라 shortcut 진단이다.
""")
code(r'''
qs["usable"] = (qs.nonfinite_frac < 1.0) & (qs.ptp > 0)
u = qs[qs.usable].groupby("event")["name"].apply(set)
d = ev[["event", "split", "label"]].copy(); S = d.event.map(u).map(lambda s: s if isinstance(s, set) else set())
d["II_usable"] = S.map(lambda s: "II" in s).astype(int); d["V_usable"] = S.map(lambda s: "V" in s).astype(int)
d["PPG_usable"] = S.map(lambda s: "PLETH" in s).astype(int)
d["n_ecg_usable"] = S.map(lambda s: len(s - {"PLETH", "ABP"}))
FEATS = ["II_usable", "V_usable", "PPG_usable", "n_ecg_usable"]
dtr, dva = d[d.split == "train"], d[d.split == "validation"]
lr = LogisticRegression(max_iter=1000).fit(dtr[FEATS], dtr.label)
res = {}
for nm, dd in (("train", dtr), ("validation", dva)):
    p = lr.predict_proba(dd[FEATS])[:, 1]; res[nm] = dict(auroc=roc_auc_score(dd.label, p), auprc=average_precision_score(dd.label, p), prevalence=float(dd.label.mean()))
print(pd.DataFrame(res).T.round(4)); print("계수:", dict(zip(FEATS, lr.coef_[0].round(3))), "| 고유 예측값 수(Val):", len(np.unique(lr.predict_proba(dva[FEATS])[:, 1].round(6))))
json.dump(dict(features=FEATS, results=res, note="shortcut diagnostic only; not a VT classifier"), open(RES / "availability_only_diagnostic.json", "w"), indent=2)
''')

md("""
## 14. 본 학습 (`RUN_B0_FULL_TRAINING = True`일 때만)
**training budget 변경 기록**: 첫 3-seed run(max 40 epoch)에서 seed 2028의 best epoch가 40, seed 2026이 36으로 상한에 걸려, Test를 열기 전에 `max_epochs`만 40 → 60으로 바꿔 3 seed를 다시 학습했다(구조·lr·batch·optimizer·weight decay·patience 8·선택 기준·pos_weight·전처리·정규화·subset·AMP 불변). 40 epoch 결과는 `results/b0_ecg/`, `checkpoints/b0_ecg/` 최상위와 `02_vt_ecg_baseline_run_max40.ipynb`에 보존하고, 60 epoch 결과는 `results/b0_ecg/max60/`, `checkpoints/b0_ecg/max60/`에 저장한다.
**Validation-optimal threshold 규칙(3 seed 동일)**: Validation 예측으로 `precision_recall_curve`의 후보 threshold 중 **F1이 최대**인 값을 고른다(동률이면 첫 번째). seed마다 규칙을 바꾸지 않으며 각 seed의 threshold는 해당 checkpoint에 `val_opt_threshold`로 함께 저장한다. seed 간 평균 threshold는 사용하지 않는다.
사전 고정 3 seed를 모두 학습·보고한다(좋은 seed만 고르지 않는다). 저장: `checkpoints/b0_ecg/`(ignore됨), `results/b0_ecg/`. **Test는 평가하지 않는다.**
""")
code(r'''
if RUN_B0_FULL_TRAINING:
    rows = []
    for s_ in SEEDS:
        print(f"=== seed {s_} (max_epochs={CFG['max_epochs']}) ==="); _, _, rep = train_one(s_, CFG["max_epochs"], save=True)
        rows.append(dict(seed=s_, best_epoch=rep["best_epoch"], stop_epoch=rep["stop_epoch"], early_stopped=rep["early_stopped"], best_at_max_epoch=rep["best_epoch"] == CFG["max_epochs"],
                         val_auroc=rep["auroc"], val_auprc=rep["auprc"],
                         **{f"thr0.5_{k}": v for k, v in rep["at_0p5"].items()}, **{f"valopt_{k}": v for k, v in rep["at_val_opt"].items()}))
    summ = pd.DataFrame(rows); summ.to_csv(RES_RUN / "b0_val_summary_3seeds.csv", index=False)
    show = ["seed", "best_epoch", "stop_epoch", "early_stopped", "best_at_max_epoch", "val_auroc", "val_auprc", "thr0.5_sensitivity", "thr0.5_specificity", "thr0.5_f1", "valopt_thr", "valopt_sensitivity", "valopt_specificity", "valopt_f1"]
    print(summ[show].round(4).to_string(index=False))
    # 3 seed 안정성 (std = 표본 표준편차, ddof=1). 서로 다른 seed의 threshold를 평균해 새 threshold로 쓰지 않는다.
    stab = pd.DataFrame({m: [summ[m].mean(), summ[m].std(ddof=1), summ[m].min(), summ[m].max()] for m in ["val_auroc", "val_auprc", "valopt_f1", "valopt_thr", "thr0.5_f1"]}, index=["mean", "std", "min", "max"])
    print(stab.round(4).to_string()); stab.to_csv(RES_RUN / "b0_val_stability_3seeds.csv")
    print("max epoch에 best가 걸린 seed:", summ.loc[summ.best_at_max_epoch, "seed"].tolist() or "없음")
    # 가용성-only 진단과 비교 (shortcut 단독 설명 여부 점검; 가능성이 완전히 배제됐다는 뜻은 아님)
    cmp_ = pd.DataFrame({"AUROC": [summ.val_auroc.mean(), res["validation"]["auroc"]], "AUPRC": [summ.val_auprc.mean(), res["validation"]["auprc"]]}, index=["B0 (3-seed mean)", "availability-only"])
    print(cmp_.round(4).to_string())
    # 40 epoch run과의 연속성 점검 (정보용): 같은 seed의 처음 40 epoch history가 재현되는가
    for s_ in SEEDS:
        old = RES / f"b0_seed{s_}_history.csv"
        if old.exists():
            o, n_ = pd.read_csv(old), pd.read_csv(RES_RUN / f"b0_seed{s_}_history.csv"); k = min(len(o), len(n_), 40)
            print(f"seed {s_}: 처음 {k} epoch val_auprc 최대 절대차 vs 40-epoch run = {np.abs(o.val_auprc[:k].values - n_.val_auprc[:k].values).max():.2e}")
else:
    print("RUN_B0_FULL_TRAINING = False — 본 학습은 실행하지 않음. (smoke test와 1 epoch 시간 측정까지만 수행됨)")
''')

exec(open(ROOT / "scripts" / "gen_02_test_section.py", encoding="utf-8").read())

md("""
## 16. 준비 상태 요약
""")
code(r'''
print("[B0 READINESS]")
print("TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED, "| RUN_B0_FULL_TRAINING:", RUN_B0_FULL_TRAINING)
print(cov[["total", "b0", "coverage_%", "b0_true", "b0_false"]].to_string())
print("input shape (B,2,2500), channels", LEADS, "| params", N_PARAMS, "| pos_weight", round(CFG["pos_weight"], 4))
print("smoke:", SMOKE); print(f"epoch {EPOCH_SEC:.1f}s, peak {PEAK_MB:.0f} MB")
print("availability-only Val AUROC/AUPRC:", round(res["validation"]["auroc"], 4), round(res["validation"]["auprc"], 4))
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
out = ROOT / "02_vt_ecg_baseline.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
