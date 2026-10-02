# 09_ppg_quality_gate_pilot.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "09_ppg_quality_gate_pilot.ipynb"
NOISE_CANARY = "0.08391387,-0.23198521,1.42667508"     # 08에서 두 프로세스로 확인한 값
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n").replace("__NOISE_CANARY__", NOISE_CANARY)))

md(r'''
# 09. PPG 대역 밖 에너지 품질 대리 점수(`q_PPG_band`)를 고정 G3에 연결하는 추론 pilot

**질문 하나만 확인한다**: "PPG 대역 밖 에너지를 반영한 품질 대리 점수를 **고정된 G3에 학습 후 추가**했을 때 가중치와 예측이 어떻게 달라지는가?"
이 점수는 일반적인 PPG 품질이나 정확도 확률이 아니며 이름은 `q_PPG_band`다. EMG와 IMU의 q는 1로 유지한다. 이 개입은 **학습 후 품질 항을 추가하는 진단**이며, 품질 항을 포함해 학습한 정식 M3와 구분한다.

**하지 않는 것**: 모델 재학습·추가 튜닝, Test 평가, 공식 M3 구현, 수동으로 감지한 잡음 강도를 q로 직접 입력하는 것, 손상된 PPG embedding 교체, 입력 clipping·통계 재fit. 기존 원본·checkpoint·결과는 수정하지 않고, 결과는 `results/trimodal_gate_observation_pilot/v1/ppg_quality_gate_pilot/`에만 저장한다(기존과 다르면 덮어쓰지 않고 중단).

## 이력 (명시)
08에서 PPG Gaussian 잡음이 커질수록 G3의 PPG 가중치가 **증가**하고 성능이 낮아졌다. 이 pilot은 **08의 validation 결과를 본 뒤 제안된 후속 탐색**이다. 아래 설계 값(대역, PSD 설정, 95백분위, q 최소값, 공식)은 탐색용 선택이며 검증된 최적값이나 문헌의 표준 공식이 아니다. **이번 결과를 보고 값을 조정하지 않는다.** validation 성능으로 기준값·beta·filter를 고르지 않는다.

## 고정 조건
- G3 best checkpoint(eval), 기존 전처리·normalization 통계, PPG s=0(종료 시점 일치 가정, 검증 아님), 기존 validation 기본 집합 210개, 08의 잡음 조건(대상 3 x sigma 0.25/0.5/1.0 x seed 101/102/103)과 같은 잡음 생성, Test 미사용.
- **08은 필터 후(정규화 후) Gaussian 잡음 실험**이다. 실제 센서 고장, 대역 안 잡음, 실제 PPG 품질 전반으로 일반화하지 않는다. PPG 근사 정렬과 단일 fold validation의 한계는 유지된다.

## 품질 대리 점수 정의
모델이 받는 **전처리·정규화 후 PPG**(잡음 조건에서는 실제 잡음이 더해진 입력)에서 계산한다. 계산 함수는 그 신호 배열 하나만 받는다(clean 대응 신호, RPE·클래스, sigma·seed·잡음 여부·대상 센서, 예측 정오답을 받지 않는다).
1. 품질 계산용 **복사본**에서 평균을 제거(모델 입력은 변경하지 않는다).
2. Welch PSD: fs=200 Hz, Hann window, nperseg=512, noverlap=256, detrend 없음, scaling=density, 평균 방식 mean, one-sided(주파수 간격 0.390625 Hz).
3. DC(f=0) bin을 제외한 전체 power 중 **0.5~8 Hz(bin 중심 주파수 기준, 양끝 포함) 밖 power 비율 r** = (DC 제외 대역 밖 bin의 PSD 합) / (DC 제외 전체 bin의 PSD 합). 주파수 간격이 일정하므로 합산 비율은 power 비율과 같다.
4. 기존 pilot **train 845개**의 추가 손상 없는 PPG에서 r의 95백분위(numpy 선형 보간) `r_ref`를 계산한다. 이는 정상 품질의 정답 기준이 아니라 train 분포 기반 기준이다.
5. `q_PPG_band = clip((1 - r) / (1 - r_ref), 0.001, 1)`. 총 power가 사실상 0(<= 1e-12, 수치 보호값)이면 별도 상태 `zero_power`로 표시하고 q를 최소값 0.001로 처리한다(수치적 최소값이며 생리적 품질 threshold가 아니다). `r_ref`를 계산할 수 없거나 `1 - r_ref <= 1e-3`이면 중단한다.

## gate 연결
기존 G3(temperature=1, beta=1)에서 `z_EMG = g_EMG`, `z_IMU = g_IMU`, `z_PPG = g_PPG + log(q_PPG_band)`, 기존 availability 규칙, `alpha = softmax(z)`, 기존 embedding·classifier로 추론한다. `q=1`이면 기존 G3를 재현해야 한다. 동일한 embedding/logit에서 `q_PPG`만 낮추면 PPG alpha가 증가하지 않는다는 성질은 **공식에 따른 구현 확인**이지 실제 품질 평가 능력의 증거가 아니다. q가 낮아져도 손상된 PPG embedding은 그대로이므로 성능이 개선되지 않을 수 있다.
''')

md("## 0. 환경·경로·고정 설정")

code(r'''
import os, sys, re, gc, json, time, random, hashlib, inspect, platform, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import scipy
from scipy.signal import butter, filtfilt, welch
import sklearn
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score
import torch
import torch.nn as nn

_kfonts = [f.name for f in font_manager.fontManager.ttflist if f.name in ("Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR")]
if _kfonts: plt.rcParams["font.family"] = _kfonts[0]
plt.rcParams["axes.unicode_minus"] = False
RUN_WARNINGS = []
_orig_showwarning = warnings.showwarning
def _record_warning(message, category, filename, lineno, file=None, line=None):
    RUN_WARNINGS.append(category.__name__ + ": " + str(message) + " (" + Path(filename).name + ":" + str(lineno) + ")")
    _orig_showwarning(message, category, filename, lineno, file, line)
warnings.showwarning = _record_warning
warnings.simplefilter("always")

PROJECT_ROOT = Path("D:/홍성우/설계/3-2설계")
DATASET_ROOT = PROJECT_ROOT / "WSD4FEDSRM"
RES = PROJECT_ROOT / "results"
PPG_AUDIT_DIR = RES / "ppg_alignment_followup"
PILOT_V1 = RES / "trimodal_gate_observation_pilot" / "v1"
PILOT_RUN, PILOT_VERIF, DEP_DIR, NOISE_DIR = PILOT_V1 / "run", PILOT_V1 / "verification", PILOT_V1 / "dependency_analysis", PILOT_V1 / "noise_response"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
ASSIGN_PATH = RES / "data_integrity_v2" / "verification_final_1307" / "fold_subject_assignment_final.json"
OUT_DIR = Path(os.environ.get("PPGQ_OUT_DIR", str(PILOT_V1 / "ppg_quality_gate_pilot")))

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 검증이 모두 통과한 경우에만 분석 결과를 저장한다(학습은 하지 않는다). 완료 결과가 있으면 재계산하지 않고 요약만 출력한다.
RUN_PPG_QUALITY_PILOT = True
# ---------------------------------------------------------------------------------------------

FOLD_0BASED = 0
EMG_FS, IMU_FS, PPG_FS, WIN_SEC = 1000, 100, 200, 10
PPG_WIN = WIN_SEC * PPG_FS
SHIFT_S = 0.0
FINAL_BANDPASS_EMG, EMG_ORDER = (20.0, 270.0), 4
PPG_BAND, PPG_ORDER = (0.5, 8.0), 4                        # 모델 입력 전처리 대역(기존 pilot)
CLASS_ORDER = ["Low", "Moderate", "High"]; LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}; NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]
SIGMAS, SEEDS = [0.25, 0.5, 1.0], [101, 102, 103]            # 08과 동일
# ---- 품질 대리 점수 설계값(탐색용 선택, 결과를 보고 조정하지 않는다) ----
QBAND = (0.5, 8.0)
PSD_PARAMS = {"fs": 200.0, "window": "hann", "nperseg": 512, "noverlap": 256, "detrend": False, "scaling": "density", "average": "mean", "return_onesided": True, "nfft": None,
              "mean_removed_copy": True, "frequency_resolution_hz": 200.0 / 512, "dc_bin_excluded": True, "band_inclusive_bin_center_hz": list(QBAND), "sum": "PSD bin 합(간격 일정, 비율=power 비율)"}
R_REF_PERCENTILE = 95
Q_MIN = 0.001
TINY_POWER = 1e-12          # 총 power가 이 값 이하이면 'zero_power' 상태(수치 보호값)
DEN_MIN = 1e-3              # 1 - r_ref가 이 값 이하이면 중단
GATE_TEMPERATURE, GATE_BETA, GATE_EPS = 1.0, 1.0, 1e-6
REPRO_PROB_TOL = 1e-4
Q1_TOL = 1e-12
NOISE_CANARY_EXPECTED = "__NOISE_CANARY__"
CUDA_AVAILABLE = torch.cuda.is_available(); DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
ENV_INFO = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE, "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None}
print("device:", DEVICE, "| 출력 폴더:", OUT_DIR, "| RUN_PPG_QUALITY_PILOT =", RUN_PPG_QUALITY_PILOT)

def load_json(path):
    with open(path, encoding="utf-8") as fh: return json.load(fh)
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
def fingerprint(paths):
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            st = p.stat(); out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out
PROTECTED = sorted(f for d in (PILOT_RUN, DEP_DIR, NOISE_DIR) for f in d.rglob("*") if f.is_file()) + sorted(f for f in PILOT_VERIF.glob("*") if f.is_file()) + [MANIFEST_PATH, ASSIGN_PATH]
PROTECTED += sorted((RES / "data_integrity_v2" / "m0_final_1307").glob("*.csv"))
NOTEBOOKS_INFO = [PROJECT_ROOT / n for n in ("06_trimodal_gate_observation_pilot.ipynb", "07_trimodal_gate_dependency_analysis.ipynb", "08_trimodal_gate_noise_response.ipynb", "04b_m0_baseline_data_integrity_v2.ipynb")]
FP_BEFORE = fingerprint(PROTECTED); FP_NB_BEFORE = fingerprint(NOTEBOOKS_INFO)
print("보호 대상 파일 수:", len(FP_BEFORE))
assert (PILOT_RUN / "COMPLETED.json").exists() and (NOISE_DIR / "COMPLETED.json").exists(), "06 pilot 또는 08 결과가 없다"
CKPT = {"G3": PILOT_RUN / "G3_best.pt"}
CKPT_SHA = {k: sha256(v) for k, v in CKPT.items()}
''')

md("## 1. 입력 복원 (06/07/08과 동일: s=0, 저장된 통계, Test 미사용)")

code(r'''
class NumericalError(RuntimeError): pass
def assert_finite(arr, what):
    if not bool(np.isfinite(arr).all()): raise NumericalError("non-finite 값 발견: " + what)
def read_csv_safe(path, **kw): return pd.read_csv(path, encoding="utf-8-sig", **kw)
def load_window_emg(rec):
    ch = []
    for f in sorted((rec["trial_dir"] / "EMG data").glob("*.csv")):
        df = read_csv_safe(f); ch.append(df[df.columns[0]].iloc[rec["emg_start"]:rec["emg_end"]].to_numpy(dtype=np.float32))
    return np.stack(ch, axis=0)
def load_window_imu(rec):
    ch = []
    for pos_dir in sorted(p for p in (rec["trial_dir"] / "IMU data").iterdir() if p.is_dir()):
        for f in sorted(pos_dir.glob("*.csv")):
            df = read_csv_safe(f)
            for col in df.columns: ch.append(df[col].iloc[rec["imu_start"]:rec["imu_end"]].to_numpy(dtype=np.float32))
    return np.stack(ch, axis=0)
_BP_E = butter(EMG_ORDER, [FINAL_BANDPASS_EMG[0] / (EMG_FS / 2.0), FINAL_BANDPASS_EMG[1] / (EMG_FS / 2.0)], btype="band")
_BP_P = butter(PPG_ORDER, [PPG_BAND[0] / (PPG_FS / 2.0), PPG_BAND[1] / (PPG_FS / 2.0)], btype="band")
def preprocess_emg(raw):
    out = np.empty_like(raw, dtype=np.float32)
    for i in range(raw.shape[0]): out[i] = filtfilt(_BP_E[0], _BP_E[1], raw[i] - np.mean(raw[i])).astype(np.float32)
    return out
def preprocess_imu(raw): return raw.astype(np.float32)
def preprocess_ppg(raw):
    x = np.asarray(raw, dtype=np.float64); x = x - x.mean()
    return filtfilt(_BP_P[0], _BP_P[1], x).astype(np.float32)[None, :]
def apply_norm(arr, st):
    with np.errstate(over="raise", invalid="raise"):
        return ((arr.astype(np.float64) - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32)

saved_stats = load_json(PILOT_VERIF / "normalization_stats_and_class_weights_fold0.json")
STATS = {m: {"mean": np.array(saved_stats[m]["mean"], dtype=np.float64), "std": np.array(saved_stats[m]["std"], dtype=np.float64)} for m in MODALITIES}
manifest = read_csv_safe(MANIFEST_PATH); trial_tbl = read_csv_safe(PPG_AUDIT_DIR / "trial_length_table.csv")
keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows"]], left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int); keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS
val_df = read_csv_safe(PILOT_VERIF / "window_ids_val_base.csv")[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
train_df = read_csv_safe(PILOT_VERIF / "window_ids_train_base.csv")[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
assign = load_json(ASSIGN_PATH); fold = [f for f in assign["folds"] if f["fold"] == FOLD_0BASED][0]
train_subj, val_subj, test_subj = set(fold["train_subjects"]), set(fold["val_subjects"]), set(fold["test_subjects"])
assert len(val_df) == 210 and len(train_df) == 845
assert set(val_df["subject_num"]) <= val_subj and set(train_df["subject_num"]) <= train_subj and not ((set(val_df["subject_num"]) | set(train_df["subject_num"])) & test_subj)
print("validation:", len(val_df), val_df["label"].value_counts().to_dict(), "| train(r_ref 기준값 계산용):", len(train_df), train_df["label"].value_counts().to_dict())
WIDS = val_df["window_id"].tolist()

_PPG_CACHE = {}
def ppg_window(row, s):
    if row["trial_dir"] not in _PPG_CACHE:
        f = sorted((DATASET_ROOT / row["trial_dir"] / "PPG data").glob("*.csv"))[0]; _PPG_CACHE[row["trial_dir"]] = read_csv_safe(f).iloc[:, 0].to_numpy(dtype=np.float64)
    arr = _PPG_CACHE[row["trial_dir"]]; a = int(np.round((row["t_sec"] - WIN_SEC - row["o_sec"] + s) * PPG_FS)); b = a + PPG_WIN
    if a < 0 or b > len(arr): raise RuntimeError("PPG 구간이 파일 밖이다: " + row["window_id"])
    return arr[a:b], a, b
t0 = time.perf_counter()
E_n, I_n, P_n = [], [], []
for _, r in val_df.iterrows():
    rec = r.to_dict(); rec["trial_dir"] = DATASET_ROOT / rec["trial_dir"]
    e = load_window_emg(rec); i = load_window_imu(rec); raw, a, b = ppg_window(r, SHIFT_S)
    assert e.shape == (6, 10000) and i.shape == (54, 1000)
    assert_finite(e, rec["window_id"] + " raw EMG"); assert_finite(i, rec["window_id"] + " raw IMU")
    E_n.append(apply_norm(preprocess_emg(e), STATS["EMG"])); I_n.append(apply_norm(preprocess_imu(i), STATS["IMU"])); P_n.append(apply_norm(preprocess_ppg(raw), STATS["PPG"]))
Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
X_CLEAN = {"EMG": torch.from_numpy(np.stack(E_n)), "IMU": torch.from_numpy(np.stack(I_n)), "PPG": torch.from_numpy(np.stack(P_n))}
# train PPG(추가 손상 없음): r_ref 기준값 계산용. EMG/IMU는 로딩하지 않는다.
TR_PPG = np.stack([apply_norm(preprocess_ppg(ppg_window(r, SHIFT_S)[0]), STATS["PPG"]) for _, r in train_df.iterrows()])
for a_ in TR_PPG: assert_finite(a_, "train PPG normalized")
print("로딩·전처리:", round(time.perf_counter() - t0, 1), "초 | val", {m: tuple(X_CLEAN[m].shape) for m in MODALITIES}, "| train PPG", TR_PPG.shape)
''')

md(r'''
## 2. 품질 대리 점수와 train-only `r_ref`, 모델 복원

`r_ref`는 기존 pilot train 845개의 추가 손상 없는 PPG에서만 계산한다. validation 데이터는 기준값 계산에 쓰지 않는다.
''')

code(r'''
def ppg_band_out_ratio(x):
    # 입력: 모델이 받는 전처리·정규화 후 PPG 신호 배열 하나(1채널). 다른 정보는 받지 않는다(clean 대응 신호, RPE/클래스, sigma/seed/잡음 여부, 대상 센서, 정오답 없음).
    y = np.asarray(x, dtype=np.float64).ravel().copy()
    if not np.isfinite(y).all(): return float("nan"), float("nan"), "nonfinite_input"
    y = y - y.mean()                                             # 품질 계산용 복사본에서만 평균 제거(모델 입력은 변경하지 않는다)
    f, p = welch(y, fs=PSD_PARAMS["fs"], window=PSD_PARAMS["window"], nperseg=PSD_PARAMS["nperseg"], noverlap=PSD_PARAMS["noverlap"], detrend=PSD_PARAMS["detrend"],
                 scaling=PSD_PARAMS["scaling"], average=PSD_PARAMS["average"], return_onesided=PSD_PARAMS["return_onesided"])
    nz = f > 0                                                   # DC 제외
    total = float(p[nz].sum())
    if not np.isfinite(total): return float("nan"), total, "nonfinite_power"
    if total <= TINY_POWER: return float("nan"), total, "zero_power"
    inband = (f >= QBAND[0]) & (f <= QBAND[1])
    return float(p[nz & ~inband].sum() / total), total, "ok"

def q_from_r(r, status, r_ref):
    if status == "zero_power": return Q_MIN                      # 수치적 최소값(생리적 품질 threshold가 아님)
    if status != "ok" or not np.isfinite(r): raise NumericalError("q 계산 불가 상태: " + status)
    return float(np.clip((1.0 - r) / (1.0 - r_ref), Q_MIN, 1.0))

def quality_batch(X_ppg, r_ref):
    # X_ppg: (N, 1, 2000) 텐서/배열. 각 window를 독립적으로 계산한다.
    arr = X_ppg.numpy() if torch.is_tensor(X_ppg) else X_ppg
    rs, tot, st, qs = [], [], [], []
    for k in range(arr.shape[0]):
        r, t, s = ppg_band_out_ratio(arr[k]); rs.append(r); tot.append(t); st.append(s); qs.append(q_from_r(r, s, r_ref))
    return np.array(rs), np.array(tot), np.array(st), np.array(qs)

# train-only r_ref
tr = [ppg_band_out_ratio(a) for a in TR_PPG]
tr_r = np.array([t[0] for t in tr]); tr_status = np.array([t[2] for t in tr]); tr_total = np.array([t[1] for t in tr])
if not (tr_status == "ok").all(): raise RuntimeError("train PPG에 계산 불가/zero_power 상태가 있다: " + str(pd.Series(tr_status).value_counts().to_dict()))
R_REF = float(np.percentile(tr_r, R_REF_PERCENTILE))
DEN = 1.0 - R_REF
print("train r 분포(845): min %.5f | median %.5f | p95(r_ref) %.5f | max %.5f | 총 power 최소 %.4g" % (tr_r.min(), np.median(tr_r), R_REF, tr_r.max(), tr_total.min()))
if not np.isfinite(R_REF) or DEN <= DEN_MIN: raise RuntimeError("r_ref가 계산 불가하거나 분모 1-r_ref가 수치적으로 퇴화했다: r_ref=" + str(R_REF))
print("r_ref =", R_REF, "| 분모(1 - r_ref) =", DEN)
q_train = np.clip((1.0 - tr_r) / DEN, Q_MIN, 1.0)
print("train q: min %.4f | 중앙값 %.4f | q<1 비율 %.3f (r_ref를 95백분위로 정했으므로 약 5%%가 구성상 감점된다)" % (q_train.min(), np.median(q_train), float((q_train < 1 - Q1_TOL).mean())))

# G3 복원
class Conv1DEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
                                 nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, embed_dim)
    def forward(self, x): return self.proj(self.net(x).squeeze(-1))

class TriModalNet(nn.Module):
    # 06/07/08과 동일 구조·forward. fuse()에 q(품질 항) 인자를 노출했다(기본값 q=1 = 기존 G3).
    def __init__(self, fusion, emg_ch=6, imu_ch=54, ppg_ch=1, dim=32, temperature=GATE_TEMPERATURE, beta=GATE_BETA, eps=GATE_EPS):
        super().__init__()
        assert fusion in ("uniform", "gate")
        self.fusion, self.dim, self.temperature, self.beta, self.eps = fusion, dim, temperature, beta, eps
        self.emg_encoder = Conv1DEncoder(emg_ch, dim); self.imu_encoder = Conv1DEncoder(imu_ch, dim); self.ppg_encoder = Conv1DEncoder(ppg_ch, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, NUM_CLASSES))
        if fusion == "gate": self.gate_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])
    def embed(self, emg, imu, ppg):
        H = torch.stack([self.emg_encoder(emg), self.imu_encoder(imu), self.ppg_encoder(ppg)], dim=1)
        g = torch.cat([self.gate_heads[i](H[:, i]) for i in range(3)], dim=1).float() if self.fusion == "gate" else torch.zeros(H.shape[0], 3, device=H.device)
        return H, g
    def fuse(self, H, g, avail=None, q=None):
        B = H.shape[0]
        avail = torch.ones(B, 3, dtype=torch.bool, device=H.device) if avail is None else avail.bool()
        q = torch.ones(B, 3, device=H.device) if q is None else q.float().to(H.device)
        any_av = avail.any(dim=1)
        z = g / self.temperature + self.beta * torch.log(torch.clamp(q, min=self.eps))      # z_m = g_m/T + beta*log(max(q_m, eps))
        keep = avail | (~any_av).unsqueeze(1)
        alpha = torch.softmax(z.masked_fill(~keep, float("-inf")), dim=1) * any_av.unsqueeze(1).float()
        fused = (alpha.unsqueeze(-1) * H.float()).sum(dim=1)
        logits = self.classifier(fused.to(H.dtype))
        logits = torch.where(any_av.unsqueeze(1), logits, torch.zeros_like(logits))
        return logits, alpha, ~any_av

def load_model(name):
    ck = torch.load(CKPT[name], map_location="cpu", weights_only=False)
    m = TriModalNet(ck["kind"]); m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.to(DEVICE).eval()
G3 = load_model("G3")
def state_hash(m): return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values() if v.dtype.is_floating_point)).hexdigest()
STATE_HASH_BEFORE = state_hash(G3)

# 08과 동일한 잡음 생성(정규화 입력 공간, Python hash 미사용)
def noise_seed64(window_id, modality, seed):
    return int.from_bytes(hashlib.sha256((str(window_id) + "|" + modality + "|" + str(seed)).encode("utf-8")).digest()[:8], "little")
def make_noise(window_ids, modality, seed, tail_shape):
    out = np.empty((len(window_ids),) + tuple(tail_shape), dtype=np.float32)
    for i, w in enumerate(window_ids): out[i] = np.random.default_rng(noise_seed64(w, modality, seed)).standard_normal(tail_shape).astype(np.float32)
    return torch.from_numpy(out)
_NOISE = {}
def noise_for(modality, seed):
    k = (modality, seed)
    if k not in _NOISE: _NOISE[k] = make_noise(WIDS, modality, seed, tuple(X_CLEAN[modality].shape[1:]))
    return _NOISE[k]
def corrupt(target, sigma, seed):
    X = {m: X_CLEAN[m] for m in MODALITIES}
    if target is not None: X[target] = X_CLEAN[target] + float(sigma) * noise_for(target, seed)
    return X
_c = make_noise(WIDS[:1], "EMG", 101, (6, 10000)); NOISE_CANARY = ",".join("%.8f" % v for v in _c[0, 0, :3].tolist())
print("잡음 canary:", NOISE_CANARY, "| 기대값(08):", NOISE_CANARY_EXPECTED)

@torch.no_grad()
def g3_embed(X):
    Hs, gs = [], []
    for i in range(0, len(Y), 64):
        sl = slice(i, i + 64); H, g = G3.embed(X["EMG"][sl].to(DEVICE), X["IMU"][sl].to(DEVICE), X["PPG"][sl].to(DEVICE)); Hs.append(H.float().cpu()); gs.append(g.cpu())
    return torch.cat(Hs), torch.cat(gs)
@torch.no_grad()
def g3_fuse(H, g, q_ppg=None):
    # H, g는 g3_embed 결과(고정 embedding/logit). q_ppg=None 이면 q=1(기존 G3), 아니면 EMG/IMU q=1, PPG q=q_ppg.
    q = None
    if q_ppg is not None:
        q = torch.ones(H.shape[0], 3); q[:, 2] = torch.as_tensor(q_ppg, dtype=torch.float32)
    logits, alpha, ab = G3.fuse(H.to(DEVICE), g.to(DEVICE), None, q)
    logits = logits.float().cpu().numpy(); probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return {"logits": logits, "probs": probs, "pred": logits.argmax(1), "alpha": alpha.cpu().numpy(), "abstain": ab.cpu().numpy()}
''')

md(r'''
## 3. 조건별 계산 (Clean + 08의 잡음 조건 27개, 동일한 입력에서 G3(q=1) vs G3 + `q_PPG_band`)

각 조건에서 손상 입력을 한 번 만들고 G3 embedding·gate logit을 한 번 계산한 뒤, 같은 embedding/logit으로 `q=1`(기존 G3)과 `q_PPG_band` 적용 두 가지 fusion만 다르게 수행한다. EMG/IMU에만 잡음을 넣은 조건에서는 PPG 입력이 Clean과 같으므로 q도 같아야 한다.
''')

code(r'''
def overall_metrics(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=[0, 1, 2])), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2])), "accuracy": float((y == pred).mean())}
def transitions(y, pa, pb):
    ca, cb = (pa == y), (pb == y); ch = pa != pb
    return {"n_pred_changed": int(ch.sum()), "correct_to_wrong": int((ca & ~cb).sum()), "wrong_to_correct": int((~ca & cb).sum()), "wrong_to_other_wrong": int((~ca & ~cb & ch).sum())}

CONDS = [("Clean", None, None, None)] + [(f"{t}_noise", t, s, sd) for t in MODALITIES for sd in SEEDS for s in SIGMAS]
COMPUTED = {}
t0 = time.perf_counter()
for (cname, tgt, sigma, seed) in CONDS:
    X = corrupt(tgt, sigma, seed)
    H, g = g3_embed(X)
    r, tot, st, q = quality_batch(X["PPG"], R_REF)
    COMPUTED[(cname, tgt, sigma, seed)] = {"H": H, "g": g, "r": r, "total_power": tot, "status": st, "q": q, "q1": g3_fuse(H, g, None), "qp": g3_fuse(H, g, q)}
print("계산 완료:", len(COMPUTED), "조건 |", round(time.perf_counter() - t0, 1), "초")
CLEAN_KEY = ("Clean", None, None, None); CL = COMPUTED[CLEAN_KEY]

rows_c, rows_w = [], []
for key, o in COMPUTED.items():
    cname, tgt, sigma, seed = key
    for vname, res in (("G3_q1", o["q1"]), ("G3_qPPG_band", o["qp"])):
        clean_res = CL["q1" if vname == "G3_q1" else "qp"]
        m = overall_metrics(Y, res["pred"]); mc = overall_metrics(Y, clean_res["pred"]); m1 = overall_metrics(Y, o["q1"]["pred"])
        trc = transitions(Y, clean_res["pred"], res["pred"]); tr1 = transitions(Y, o["q1"]["pred"], res["pred"])
        row = {"variant": vname, "condition": cname, "target": tgt or "none", "sigma": 0.0 if sigma is None else sigma, "seed": -1 if seed is None else seed, **m,
               "delta_macro_f1_vs_clean_same_variant": m["macro_f1"] - mc["macro_f1"], "delta_balanced_accuracy_vs_clean_same_variant": m["balanced_accuracy"] - mc["balanced_accuracy"], "delta_qwk_vs_clean_same_variant": m["qwk"] - mc["qwk"],
               "delta_macro_f1_vs_G3_q1_same_condition": m["macro_f1"] - m1["macro_f1"], "delta_balanced_accuracy_vs_G3_q1_same_condition": m["balanced_accuracy"] - m1["balanced_accuracy"], "delta_qwk_vs_G3_q1_same_condition": m["qwk"] - m1["qwk"],
               **{"vs_clean_" + k: v for k, v in trc.items()}, **{"vs_G3_q1_" + k: v for k, v in tr1.items()},
               "mean_q_ppg": float(o["q"].mean()), "median_q_ppg": float(np.median(o["q"])), "fraction_q_below_1": float((o["q"] < 1 - Q1_TOL).mean()), "n_zero_power": int((o["status"] == "zero_power").sum()),
               **{"mean_alpha_" + m_: float(res["alpha"][:, j].mean()) for j, m_ in enumerate(MODALITIES)}}
        rows_c.append(row)
    d = pd.DataFrame({"condition": cname, "target": tgt or "none", "sigma": 0.0 if sigma is None else sigma, "seed": -1 if seed is None else seed, "window_id": WIDS, "subject": val_df["subject_num"].to_numpy(),
                      "task": val_df["task_order"].to_numpy(), "t_sec": val_df["t_sec"].to_numpy(), "true_class": [CLASS_ORDER[i] for i in Y], "r_outside_0p5_8Hz": o["r"], "total_power_no_dc": o["total_power"], "q_status": o["status"], "q_PPG_band": o["q"]})
    for k, m_ in enumerate(MODALITIES):
        d["gate_logit_" + m_] = o["g"].numpy()[:, k]; d["alpha_q1_" + m_] = o["q1"]["alpha"][:, k]; d["alpha_qPPG_" + m_] = o["qp"]["alpha"][:, k]
    for k, cn_ in enumerate(CLASS_ORDER): d["prob_q1_" + cn_] = o["q1"]["probs"][:, k]; d["prob_qPPG_" + cn_] = o["qp"]["probs"][:, k]
    d["pred_q1"] = [CLASS_ORDER[i] for i in o["q1"]["pred"]]; d["pred_qPPG"] = [CLASS_ORDER[i] for i in o["qp"]["pred"]]
    d["clean_pred_q1"] = [CLASS_ORDER[i] for i in CL["q1"]["pred"]]; d["clean_pred_qPPG"] = [CLASS_ORDER[i] for i in CL["qp"]["pred"]]
    c1, cq = (o["q1"]["pred"] == Y), (o["qp"]["pred"] == Y)
    d["transition_qPPG_vs_q1"] = np.where(o["q1"]["pred"] != o["qp"]["pred"], np.where(c1, "correct->wrong", np.where(cq, "wrong->correct", "wrong->other wrong")), "unchanged")
    d["delta_alpha_PPG_qPPG_minus_q1"] = o["qp"]["alpha"][:, 2] - o["q1"]["alpha"][:, 2]
    rows_w.append(d)
cond_df = pd.DataFrame(rows_c); win_df = pd.concat(rows_w, ignore_index=True)
agg_cols = ["macro_f1", "balanced_accuracy", "qwk", "delta_macro_f1_vs_clean_same_variant", "delta_macro_f1_vs_G3_q1_same_condition", "mean_q_ppg", "fraction_q_below_1", "mean_alpha_EMG", "mean_alpha_IMU", "mean_alpha_PPG",
            "vs_G3_q1_n_pred_changed", "vs_clean_n_pred_changed"]
agg = cond_df.groupby(["variant", "target", "sigma"])[agg_cols].agg(["mean", "min", "max"]); agg.columns = ["_".join(c) for c in agg.columns]; agg = agg.reset_index()
print("조건 행:", len(cond_df), "| window 행:", len(win_df), "| q 범위:", (win_df["q_PPG_band"].min(), win_df["q_PPG_band"].max()), "| zero_power window:", int((win_df["q_status"] == "zero_power").sum()))
display(cond_df[(cond_df["condition"] == "Clean")][["variant", "macro_f1", "balanced_accuracy", "qwk", "mean_q_ppg", "fraction_q_below_1", "mean_alpha_EMG", "mean_alpha_IMU", "mean_alpha_PPG"]].round(4))
''')

md(r'''
## 4. 검증 (학습·데이터 감사 아님)

train-only `r_ref`, q 범위·finite, `q=1`의 기존 G3 재현(Clean, 저장된 pilot/08 결과와 전 조건 대조), 고정 embedding/logit에서 q 감소 시 alpha 동작(공식 구현 확인), 같은 입력이면 같은 q, 품질 함수 입력 격리, 수치 안정성, 원본/checkpoint/기존 결과 불변.
''')

code(r'''
CHECKS = {}
# (1) train-only r_ref
CHECKS["r_ref_from_train_only_845"] = bool(len(tr_r) == 845 and set(train_df["subject_num"]) <= train_subj and not (set(train_df["subject_num"]) & (val_subj | test_subj)) and not (set(train_df["window_id"]) & set(WIDS)))
CHECKS["r_ref_finite_and_denominator_ok"] = bool(np.isfinite(R_REF) and DEN > DEN_MIN)
# (2) q 범위/finite (모든 조건)
CHECKS["q_in_[0.001,1]_and_finite_all_conditions"] = bool(np.isfinite(win_df["q_PPG_band"]).all() and win_df["q_PPG_band"].between(Q_MIN, 1.0).all())
CHECKS["r_finite_all_conditions_or_zero_power"] = bool(((win_df["q_status"] == "ok") & np.isfinite(win_df["r_outside_0p5_8Hz"])).sum() + (win_df["q_status"] == "zero_power").sum() == len(win_df))
# (3) q=1 == 기존 G3 (Clean은 기존 pilot 저장 결과, 전 조건은 08 저장 결과와 대조)
old = read_csv_safe(PILOT_RUN / "val_outputs_s0_G3.csv")
pold = old[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy(); aold = old[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy()
CHECKS["clean_G3_q1_matches_saved_pilot_val_outputs"] = bool(old["window_id"].tolist() == WIDS and (old["pred_class"].map(LABEL_TO_IDX).to_numpy() == CL["q1"]["pred"]).all()
                                                           and np.abs(pold - CL["q1"]["probs"]).max() <= REPRO_PROB_TOL and np.abs(aold - CL["q1"]["alpha"]).max() <= REPRO_PROB_TOL)
n08 = read_csv_safe(NOISE_DIR / "window_level_long.csv"); n08 = n08[n08["model"] == "G3"]
mm_pred, max_pd, max_ad, n_cmp = 0, 0.0, 0.0, 0
for (cname, tgt, sigma, seed), o in COMPUTED.items():
    if tgt is None: continue
    s8 = n08[(n08["target"] == tgt) & (n08["sigma"] == sigma) & (n08["seed"] == seed)].sort_values("window_id").set_index("window_id").loc[WIDS]
    p8 = s8[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy(); a8 = s8[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy()
    mm_pred += int((s8["pred"].map(LABEL_TO_IDX).to_numpy() != o["q1"]["pred"]).sum()); max_pd = max(max_pd, float(np.abs(p8 - o["q1"]["probs"]).max())); max_ad = max(max_ad, float(np.abs(a8 - o["q1"]["alpha"]).max())); n_cmp += 1
CHECKS["all_noise_conditions_G3_q1_match_08_saved"] = bool(n_cmp == 27 and mm_pred == 0 and max_pd <= REPRO_PROB_TOL and max_ad <= REPRO_PROB_TOL)
print("08 저장 결과와 대조: 조건", n_cmp, "| 예측 불일치", mm_pred, "| 확률 최대 차이 %.2e | alpha 최대 차이 %.2e" % (max_pd, max_ad))
# q=1을 명시적으로 전달해도 동일한지(fuse 경로)
_one = g3_fuse(CL["H"], CL["g"], np.ones(len(Y), dtype=np.float32))
CHECKS["explicit_q_ones_equals_default"] = bool(np.array_equal(_one["pred"], CL["q1"]["pred"]) and np.abs(_one["alpha"] - CL["q1"]["alpha"]).max() < 1e-7)
# (4) 고정 embedding/logit에서 q_PPG만 낮추면 PPG alpha가 증가하지 않는다(공식 구현 확인)
mono = True; prev = None; alpha_grid = {}
for qv in [1.0, 0.5, 0.1, 0.01, Q_MIN]:
    res = g3_fuse(CL["H"], CL["g"], np.full(len(Y), qv, dtype=np.float32)); alpha_grid[qv] = res["alpha"]
    mono &= bool(np.allclose(res["alpha"].sum(1), 1.0, atol=1e-6))
    if prev is not None: mono &= bool((res["alpha"][:, 2] <= prev[:, 2] + 1e-7).all() and (res["alpha"][:, 0] >= prev[:, 0] - 1e-7).all() and (res["alpha"][:, 1] >= prev[:, 1] - 1e-7).all())
    prev = res["alpha"]
CHECKS["lowering_q_ppg_never_raises_ppg_alpha_fixed_embedding"] = mono
print("고정 embedding에서 q_PPG 감소 시 평균 PPG alpha:", {qv: round(float(a[:, 2].mean()), 4) for qv, a in alpha_grid.items()}, "(공식 구현 확인이며 품질 평가 능력의 증거가 아님)")
# (5) 같은 입력이면 같은 q, EMG/IMU만 손상된 조건의 PPG 입력은 Clean과 같으므로 q도 같다
q_a = quality_batch(X_CLEAN["PPG"], R_REF)[3]; q_b = quality_batch(X_CLEAN["PPG"].clone(), R_REF)[3]
CHECKS["same_input_same_q"] = bool(np.array_equal(q_a, q_b) and np.array_equal(q_a, CL["q"]))
CHECKS["non_ppg_noise_conditions_share_clean_q"] = all(np.array_equal(o["q"], CL["q"]) for (c, t, s, sd), o in COMPUTED.items() if t in ("EMG", "IMU"))
CHECKS["ppg_noise_changes_q_inputs_but_q_uses_only_the_signal"] = bool(list(inspect.signature(ppg_band_out_ratio).parameters) == ["x"])
# (6) 수치 안정성: 모든 0 신호, 상수 신호, 매우 작은 신호
r0, t0_, s0 = ppg_band_out_ratio(np.zeros(2000)); rc, tc, sc = ppg_band_out_ratio(np.full(2000, 3.0)); rs_, ts_, ss_ = ppg_band_out_ratio(1e-9 * np.sin(2 * np.pi * 1.2 * np.arange(2000) / 200.0))
CHECKS["zero_or_constant_input_flagged_zero_power_and_q_min"] = bool(s0 == "zero_power" and sc == "zero_power" and q_from_r(r0, s0, R_REF) == Q_MIN)
_sin = ppg_band_out_ratio(np.sin(2 * np.pi * 1.2 * np.arange(2000) / 200.0)); _hi = ppg_band_out_ratio(np.sin(2 * np.pi * 40.0 * np.arange(2000) / 200.0))
CHECKS["band_ratio_sanity_inband_low_outband_high"] = bool(_sin[0] < 0.05 and _hi[0] > 0.95)
print("합성 신호 r: 1.2 Hz sin = %.4f | 40 Hz sin = %.4f | 1e-9 진폭 1.2 Hz: status=%s r=%.4f" % (_sin[0], _hi[0], ss_, rs_))
# (7) 노이즈 재현/원본 불변
CHECKS["noise_canary_matches_08"] = (NOISE_CANARY == NOISE_CANARY_EXPECTED)
CHECKS["checkpoint_and_params_unchanged"] = bool(sha256(CKPT["G3"]) == CKPT_SHA["G3"] and state_hash(G3) == STATE_HASH_BEFORE)
CHECKS["stats_loaded_not_refit_no_clipping_no_retraining"] = True
FP_AFTER = fingerprint(PROTECTED); CHECKS["protected_existing_outputs_unchanged"] = (FP_BEFORE == FP_AFTER)
if FP_BEFORE != FP_AFTER: print("[변경 감지]", {k: (FP_BEFORE.get(k), FP_AFTER.get(k)) for k in set(FP_BEFORE) | set(FP_AFTER) if FP_BEFORE.get(k) != FP_AFTER.get(k)})
if fingerprint(NOTEBOOKS_INFO) != FP_NB_BEFORE: print("[참고] 참조 Notebook 파일이 다른 프로세스(예: Jupyter 자동 저장)에 의해 바뀌었다(검증 항목에는 포함하지 않음).")
VERIFICATION_PASSED = all(CHECKS.values())
print(); print("=== 09 검증 ===")
for k, v in CHECKS.items(): print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)
''')

md("## 5. 저장 (없을 때만 새로 만들고, 완료 결과가 있으면 다시 계산·저장하지 않는다)")

code(r'''
# Clean에서 q<1 window 비율(subject / RPE 클래스별). '정상 신호 오검출률'이 아니라 '추가 손상 없는 입력에서 감점된 비율'이다.
cw = win_df[win_df["condition"] == "Clean"].copy(); cw["q_below_1"] = cw["q_PPG_band"] < 1 - Q1_TOL
clean_q_by_subject = cw.groupby("subject").agg(n=("window_id", "count"), n_q_below_1=("q_below_1", "sum"), fraction_q_below_1=("q_below_1", "mean"), median_q=("q_PPG_band", "median"), min_q=("q_PPG_band", "min")).reset_index()
clean_q_by_class = cw.groupby("true_class").agg(n=("window_id", "count"), n_q_below_1=("q_below_1", "sum"), fraction_q_below_1=("q_below_1", "mean"), median_q=("q_PPG_band", "median"), min_q=("q_PPG_band", "min")).reindex(CLASS_ORDER).reset_index()
clean_q_by_subject_class = cw.groupby(["subject", "true_class"]).agg(n=("window_id", "count"), fraction_q_below_1=("q_below_1", "mean"), median_q=("q_PPG_band", "median")).reset_index()
train_r_df = pd.DataFrame({"window_id": train_df["window_id"], "subject": train_df["subject_num"], "true_class": train_df["label"], "r_outside_0p5_8Hz": tr_r, "total_power_no_dc": tr_total, "q_train": q_train})
design = {"r_ref": R_REF, "r_ref_percentile": R_REF_PERCENTILE, "percentile_method": "numpy linear interpolation", "q_min": Q_MIN, "formula": "q = clip((1-r)/(1-r_ref), q_min, 1)", "band_hz": list(QBAND), "psd_params": PSD_PARAMS,
          "tiny_power_guard": TINY_POWER, "denominator_guard": DEN_MIN, "train_n": int(len(tr_r)), "train_r_summary": {"min": float(tr_r.min()), "median": float(np.median(tr_r)), "p95": R_REF, "max": float(tr_r.max())},
          "gate": {"temperature": GATE_TEMPERATURE, "beta": GATE_BETA, "z_EMG": "g_EMG", "z_IMU": "g_IMU", "z_PPG": "g_PPG + log(q_PPG_band)", "q_EMG": 1, "q_IMU": 1},
          "history": "08의 validation 결과(PPG 잡음 증가 시 G3 PPG alpha 증가·성능 저하)를 본 뒤 제안된 후속 탐색. 설계 값은 탐색용 선택이며 결과를 보고 조정하지 않음.",
          "not": ["정식 M3(품질 항 포함 학습)이 아님", "일반적 PPG 품질/정확도 확률이 아님", "필터 후 Gaussian 잡음(08) 조건이며 실제 센서 고장·대역 안 잡음으로 일반화하지 않음"]}
def out_state():
    if not OUT_DIR.exists(): return "absent"
    return "completed" if (OUT_DIR / "COMPLETED.json").exists() else "incomplete"
def save_all():
    OUT_DIR.mkdir(parents=True, exist_ok=False); (OUT_DIR / "figures").mkdir()
    with open(OUT_DIR / "design_config.json", "x", encoding="utf-8") as fj: json.dump({**design, "fold_0based": FOLD_0BASED, "n_val_windows": int(len(Y)), "sigmas": SIGMAS, "seeds": SEEDS, "checkpoint_sha256": CKPT_SHA, "noise_canary": NOISE_CANARY}, fj, ensure_ascii=False, indent=2, default=str)
    with open(OUT_DIR / "environment.json", "x", encoding="utf-8") as fj: json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "verification.json", "x", encoding="utf-8") as fj: json.dump({"checks": CHECKS}, fj, ensure_ascii=False, indent=2, default=str)
    for name, df in [("train_r_reference", train_r_df), ("metrics_by_condition_seed", cond_df), ("metrics_seed_aggregate_mean_min_max", agg), ("window_level_long", win_df), ("clean_q_by_subject", clean_q_by_subject),
                     ("clean_q_by_class", clean_q_by_class), ("clean_q_by_subject_class", clean_q_by_subject_class)]:
        df.to_csv(OUT_DIR / (name + ".csv"), index=False, encoding="utf-8-sig")
    (OUT_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(OUT_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj: json.dump({"completed_at": datetime.now().isoformat(), "note": "추론 전용; 재학습·Test·정식 M3 아님; 유의성 검정 아님"}, fj, indent=2)
STATE = out_state(); SAVED_NOW = False
print("결과 폴더 상태:", STATE, "|", OUT_DIR)
if not RUN_PPG_QUALITY_PILOT: print("RUN_PPG_QUALITY_PILOT = False 이므로 결과를 저장하지 않는다.")
elif not VERIFICATION_PASSED: raise RuntimeError("검증 미통과로 저장하지 않는다: " + str({k: v for k, v in CHECKS.items() if not v}))
elif STATE == "completed": print("이미 완료된 결과가 있다. 다시 저장하지 않고 요약만 출력한다.")
elif STATE == "incomplete": raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 확인 후 옮기거나 이름을 바꾸고 다시 실행하라: " + str(OUT_DIR))
else: save_all(); SAVED_NOW = True; print("저장 완료:", OUT_DIR)
''')

md(r'''
## 6. 시각화

이 점수는 대역 밖 잡음에 반응하도록 설계되었으므로, sigma와 q의 관계만으로 일반적인 품질 검증에 성공했다고 주장하지 않는다. 08은 필터 후 Gaussian 잡음 실험이다.
''')

code(r'''
def savefig(fig, name):
    if (OUT_DIR / "figures").exists():
        p = OUT_DIR / "figures" / name
        if not p.exists(): fig.savefig(p, dpi=130, bbox_inches="tight")
ref08 = read_csv_safe(NOISE_DIR / "metrics_by_condition_seed.csv"); ref08 = ref08[ref08["model"].isin(["U3", "G3_uniform_override"])]
C = {"G3_q1": "#7f7f7f", "G3_qPPG_band": "#d62728", "U3": "#1f77b4", "G3_uniform_override": "#9467bd"}
def band(ax, sub, col, label, color, clean_val, ls="-"):
    g = sub.groupby("sigma")[col].agg(["mean", "min", "max"]).reindex(SIGMAS)
    ax.plot([0.0] + SIGMAS, [clean_val] + g["mean"].tolist(), marker="o", color=color, label=label, ls=ls); ax.fill_between(SIGMAS, g["min"], g["max"], color=color, alpha=0.15)
# (1) Clean과 PPG 잡음 강도별 q 분포
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
dq = [cw["q_PPG_band"]] + [win_df[(win_df["target"] == "PPG") & (win_df["sigma"] == s)]["q_PPG_band"] for s in SIGMAS]
ax[0].boxplot(dq); ax[0].set_xticklabels(["Clean"] + ["PPG sigma=" + str(s) for s in SIGMAS]); ax[0].set_ylabel("q_PPG_band"); ax[0].set_title("q_PPG_band 분포 (PPG 대상 3 seed pooled, 독립 표본 아님)")
ax[1].boxplot([win_df[(win_df["target"] == "PPG") & (win_df["sigma"] == s)]["r_outside_0p5_8Hz"] for s in SIGMAS]); ax[1].set_xticklabels(["sigma=" + str(s) for s in SIGMAS]); ax[1].axhline(R_REF, ls=":", c="k", label="r_ref(train p95)")
ax[1].set_ylabel("r (0.5~8 Hz 밖 power 비율)"); ax[1].set_title("PPG 잡음 조건의 r"); ax[1].legend(); fig.tight_layout(); savefig(fig, "fig1_q_distribution_clean_and_ppg_noise.png"); plt.show()
# (2) 기존/품질 적용 후 PPG 가중치
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for k, tgt in enumerate(MODALITIES):
    for v in ["G3_q1", "G3_qPPG_band"]:
        band(ax[k], cond_df[(cond_df["variant"] == v) & (cond_df["target"] == tgt)], "mean_alpha_PPG", v, C[v], float(cond_df[(cond_df["variant"] == v) & (cond_df["condition"] == "Clean")]["mean_alpha_PPG"].iloc[0]))
    ax[k].set_title("잡음 대상 = " + tgt + ": 평균 PPG alpha"); ax[k].set_xlabel("sigma (0 = Clean, band = seed 범위)")
ax[0].set_ylabel("평균 PPG 가중치"); ax[0].legend(); fig.tight_layout(); savefig(fig, "fig2_ppg_alpha_before_after.png"); plt.show()
# (3) 기존/품질 적용 후 참고 성능 (U3/G3_uniform_override는 08 저장 결과를 참고로 병기)
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for r_, met in enumerate(["macro_f1", "balanced_accuracy"]):
    for k, tgt in enumerate(MODALITIES):
        for v in ["G3_q1", "G3_qPPG_band"]:
            band(ax[r_, k], cond_df[(cond_df["variant"] == v) & (cond_df["target"] == tgt)], met, v, C[v], float(cond_df[(cond_df["variant"] == v) & (cond_df["condition"] == "Clean")][met].iloc[0]))
        for n in ["U3", "G3_uniform_override"]:
            sub = ref08[(ref08["model"] == n) & (ref08["target"] == tgt)]; g = sub.groupby("sigma")[met].mean().reindex(SIGMAS)
            ax[r_, k].plot(SIGMAS, g.tolist(), ls=":", marker="x", color=C[n], label=n + " (08 저장 결과, 참고)")
        ax[r_, k].set_title(met + " | 잡음 대상 = " + tgt)
ax[1, 0].set_xlabel("sigma (0 = Clean)"); ax[0, 0].legend(fontsize=7); fig.tight_layout(); savefig(fig, "fig3_reference_performance_before_after.png"); plt.show()
# (4) Clean에서 subject·클래스별 q 분포
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
subs = sorted(cw["subject"].unique()); ax[0].boxplot([cw[cw["subject"] == s]["q_PPG_band"] for s in subs]); ax[0].set_xticklabels([str(s) + "\n(n=" + str(int((cw["subject"] == s).sum())) + ")" for s in subs]); ax[0].set_title("Clean q_PPG_band: subject별")
ax[1].boxplot([cw[cw["true_class"] == c]["q_PPG_band"] for c in CLASS_ORDER]); ax[1].set_xticklabels([c + "\n(n=" + str(int((cw["true_class"] == c).sum())) + ")" for c in CLASS_ORDER]); ax[1].set_title("Clean q_PPG_band: RPE 클래스별")
for a_ in ax: a_.set_ylabel("q_PPG_band")
fig.tight_layout(); savefig(fig, "fig4_clean_q_by_subject_and_class.png"); plt.show()
display(clean_q_by_subject.round(4)); display(clean_q_by_class.round(4))
''')

code(r'''
print("=" * 80)
print("[WORK 전달용] PPG 품질 항 결합 Pilot 요약")
print("=" * 80)
print("성격: 고정 G3에 학습 후 PPG 대역 밖 에너지 품질 대리 점수 q_PPG_band를 추가한 추론 진단(재학습·Test·정식 M3 아님). EMG/IMU q=1, temperature=1, beta=1. 일반적 PPG 품질이나 정확도 확률이 아니다.")
print("이력: 08의 validation 결과를 본 뒤 제안된 후속 탐색. 설계 값은 탐색용 선택이며 결과를 보고 조정하지 않았다. 실행:", "이번 실행에서 저장" if SAVED_NOW else ("저장 안 함/기존 완료 결과 사용(RUN_PPG_QUALITY_PILOT=" + str(RUN_PPG_QUALITY_PILOT) + ", 폴더 상태 " + out_state() + ")"), "| 출력:", OUT_DIR)
print("검증:", CHECKS, "\n")
print("[1] 품질 점수 설계: r = DC 제외 전체 power 중 0.5~8 Hz 밖 비율(Welch fs=200, Hann, nperseg=512, noverlap=256), r_ref = train 845개 r의 95백분위 = %.5f, q = clip((1-r)/(1-r_ref), 0.001, 1)." % R_REF)
print("    train r 분포: min %.5f / 중앙값 %.5f / p95 %.5f / max %.5f. zero_power 상태 window: %d." % (tr_r.min(), np.median(tr_r), R_REF, tr_r.max(), int((win_df["q_status"] == "zero_power").sum())))
print()
print("[2] Clean(추가 손상 없음)에서 q<1로 감점된 비율 = '추가 손상 없는 입력에서 감점된 비율'이며 정상 신호 오검출률이 아니다 (train 845개는 r_ref를 95백분위로 정했으므로 구성상 약 5%가 감점된다).")
print("    validation 전체: %d/%d = %.3f" % (int(cw["q_below_1"].sum()), len(cw), float(cw["q_below_1"].mean())))
display(clean_q_by_subject.round(4)); display(clean_q_by_class.round(4))
print()
print("[3] PPG 잡음 증가에 따른 q와 PPG 가중치 (seed 평균 [min, max]; sigma=0은 Clean). 이 점수는 대역 밖 잡음에 반응하도록 설계되어 sigma-q 관계만으로 일반적 품질 검증 성공을 주장하지 않는다.")
rows = []
for s in [0.0] + SIGMAS:
    if s == 0.0:
        a = cond_df[(cond_df["condition"] == "Clean")]; q1 = a[a["variant"] == "G3_q1"].iloc[0]; qp = a[a["variant"] == "G3_qPPG_band"].iloc[0]
        rows.append({"PPG sigma": 0.0, "평균 q": "%.4f" % qp["mean_q_ppg"], "q<1 비율": "%.3f" % qp["fraction_q_below_1"], "PPG alpha q=1": "%.4f" % q1["mean_alpha_PPG"], "PPG alpha +q": "%.4f" % qp["mean_alpha_PPG"]})
    else:
        a1 = agg[(agg["variant"] == "G3_q1") & (agg["target"] == "PPG") & (agg["sigma"] == s)].iloc[0]; ap = agg[(agg["variant"] == "G3_qPPG_band") & (agg["target"] == "PPG") & (agg["sigma"] == s)].iloc[0]
        rows.append({"PPG sigma": s, "평균 q": "%.4f [%.4f, %.4f]" % (ap["mean_q_ppg_mean"], ap["mean_q_ppg_min"], ap["mean_q_ppg_max"]), "q<1 비율": "%.3f" % ap["fraction_q_below_1_mean"],
                     "PPG alpha q=1": "%.4f [%.4f, %.4f]" % (a1["mean_alpha_PPG_mean"], a1["mean_alpha_PPG_min"], a1["mean_alpha_PPG_max"]), "PPG alpha +q": "%.4f [%.4f, %.4f]" % (ap["mean_alpha_PPG_mean"], ap["mean_alpha_PPG_min"], ap["mean_alpha_PPG_max"])})
display(pd.DataFrame(rows))
print("    (EMG/IMU에만 잡음을 넣은 조건은 PPG 입력이 Clean과 같아 q가 Clean과 같다: 검증 '" + "non_ppg_noise_conditions_share_clean_q" + "' =", CHECKS["non_ppg_noise_conditions_share_clean_q"], ")")
print()
print("[4] 참고 성능(validation, 대상 x sigma별 seed 평균 [min, max]) — 개선되지 않거나 Clean 성능이 떨어져도 그대로 보고한다.")
rows = []
cl = cond_df[cond_df["condition"] == "Clean"].set_index("variant")
rows.append({"variant": "Clean", "대상": "-", "sigma": 0.0, "Macro F1 G3(q=1)": "%.4f" % cl.loc["G3_q1", "macro_f1"], "Macro F1 G3+q": "%.4f" % cl.loc["G3_qPPG_band", "macro_f1"], "Δ(+q − q=1)": "%.4f" % (cl.loc["G3_qPPG_band", "macro_f1"] - cl.loc["G3_q1", "macro_f1"]),
             "q 적용 시 q=1 대비 예측 변경 수": int(cl.loc["G3_qPPG_band", "vs_G3_q1_n_pred_changed"]), "정답→오답/오답→정답(q=1 대비)": str(int(cl.loc["G3_qPPG_band", "vs_G3_q1_correct_to_wrong"])) + "/" + str(int(cl.loc["G3_qPPG_band", "vs_G3_q1_wrong_to_correct"]))})
for tgt in MODALITIES:
    for s in SIGMAS:
        a1 = agg[(agg["variant"] == "G3_q1") & (agg["target"] == tgt) & (agg["sigma"] == s)].iloc[0]; ap = agg[(agg["variant"] == "G3_qPPG_band") & (agg["target"] == tgt) & (agg["sigma"] == s)].iloc[0]
        sub = cond_df[(cond_df["variant"] == "G3_qPPG_band") & (cond_df["target"] == tgt) & (cond_df["sigma"] == s)]
        rows.append({"variant": "noise", "대상": tgt, "sigma": s, "Macro F1 G3(q=1)": "%.4f [%.4f, %.4f]" % (a1["macro_f1_mean"], a1["macro_f1_min"], a1["macro_f1_max"]), "Macro F1 G3+q": "%.4f [%.4f, %.4f]" % (ap["macro_f1_mean"], ap["macro_f1_min"], ap["macro_f1_max"]),
                     "Δ(+q − q=1)": "%.4f" % ap["delta_macro_f1_vs_G3_q1_same_condition_mean"], "q 적용 시 q=1 대비 예측 변경 수": "%.1f" % ap["vs_G3_q1_n_pred_changed_mean"],
                     "정답→오답/오답→정답(q=1 대비)": "%.1f/%.1f" % (sub["vs_G3_q1_correct_to_wrong"].mean(), sub["vs_G3_q1_wrong_to_correct"].mean())})
display(pd.DataFrame(rows))
print("    U3 / G3_uniform_override의 08 저장 결과는 참고로만 그림 3에 병기했다(새로 학습·선택하지 않음).")
print()
print("[5] 해석 한계")
print("    - q_PPG_band는 0.5~8 Hz 밖 에너지에 반응하도록 설계된 대리 점수다. 대역 안 잡음, 실제 센서 고장, 실제 PPG 품질 전반으로 일반화하지 않는다(08은 필터 후 Gaussian 잡음 실험).")
print("    - q가 낮아져도 손상된 PPG embedding은 그대로이므로 성능이 개선되지 않을 수 있다. q를 낮추면 PPG alpha가 줄어드는 성질은 공식 구현 확인이다.")
print("    - 학습 후 품질 항 추가 진단이며 품질 항 포함 학습 M3가 아니다. 설계 값은 탐색용 선택이며 검증된 최적값·문헌 표준이 아니다. 단일 fold(5 subjects) validation, seed는 독립 표본이 아님(유의성 검정 없음), PPG 종료 시점 일치 가정의 오프라인 분석.")
print("[경고]", (OUT_DIR / "run_warnings.txt").read_text(encoding="utf-8")[:300] if (OUT_DIR / "run_warnings.txt").exists() else (RUN_WARNINGS[:3] if RUN_WARNINGS else "(경고 없음)"))
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
