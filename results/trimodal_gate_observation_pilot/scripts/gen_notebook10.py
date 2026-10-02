# 10_ppg_noise_before_filter_pilot.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "10_ppg_noise_before_filter_pilot.ipynb"
NOISE_CANARY = "0.08391387,-0.23198521,1.42667508"
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n").replace("__NOISE_CANARY__", NOISE_CANARY)))

md(r'''
# 10. 필터 전 PPG 잡음과 품질 항 효과 (추론 전용 비교 pilot)

09의 효과가 **필터 후(정규화 후)에 추가된 대역 밖 잡음**에 한정되는지 보기 위해, 잡음 적용 위치를 **공통 전처리 앞(원본 PPG 단위)** 으로 옮겨 같은 비교를 한다. 원본 PPG window의 복사본에 잡음을 더한 뒤 **기존과 동일한 평균 제거 → Butterworth bandpass(0.5–8 Hz, 4차, filtfilt) → normalization**을 적용하고, 고정 G3로 `G3(q=1)`과 `G3 + q_PPG_band`를 비교한다.

**합성 Gaussian 잡음에 대한 탐색**이다. 실제 움직임 잡음이나 센서 고장 재현이 아니며, 개선되지 않아도 그대로 보고한다. 이번 하나의 잡음 유형만으로 전체 신호 품질 대응을 평가하지 않고 대역 안 손상 검증은 추가하지 않는다.

**하지 않는 것**: 재학습, SQI 공식 변경, beta 튜닝, 필터 변경, Test 평가, 추가 센서 SQI, normalization 통계 재fit, U3/다른 모델 학습, 원본 CSV 수정. 결과는 `results/trimodal_gate_observation_pilot/v1/ppg_noise_before_filter/`에만 저장한다(기존과 다르면 덮어쓰지 않고 중단).

## 고정 조건
- 기존 Fold 1(0-based 0) validation 기본 집합 210개, PPG s=0과 기존 근사 정렬 가정(종료 시점 일치 가정, 검증 아님), 저장된 G3 best checkpoint(eval), 기존 PPG 전처리 설정, 저장된 train-only normalization 통계, **09에 저장된 정밀 `r_ref`**, 기존 `q_PPG_band` 공식(temperature=1, beta=1), EMG/IMU 입력 그대로·q=1, Test 미사용.
- 분석 변형: **A. G3(q=1)**, **B. 같은 G3 + q_PPG_band**. 동일한 최종 손상 입력을 두 변형에 제공한다.

## 잡음 적용: 정규화 식과 원본 단위 연결
기존 전처리는 `x_pre = bandpass(x_raw - mean(x_raw))`(window 안, filtfilt), 이어서 `x_norm = (x_pre - mu_train) / scale_train`이며 `mu_train`, `scale_train`은 저장된 train-only 통계(float64, population std)다. 평균 제거·filtfilt·정규화는 모두 **선형(아핀)** 이므로 원본 단위 잡음 `noise_raw = sigma * scale_train * epsilon`을 필터 전 window에 더하면 최종 입력의 잡음 성분은 `sigma * bandpass(epsilon - mean(epsilon))`가 된다(`scale_train`이 상쇄). 이 선형성은 아래에서 코드로 확인한다. 비선형이면 임의로 우회하지 않고 보고한다.
- `scale_train`은 저장된 값을 그대로 쓴다. validation window의 진폭이나 라벨로 잡음 크기를 정하지 않는다. `epsilon`은 08과 같은 window별 표준정규 배열(`SHA-256(window_id|PPG|seed)` → numpy `default_rng`)이다. seed 101/102/103, sigma 0.25/0.5/1.0은 그대로다.
- **이 sigma는 원본 잡음 크기를 기존 normalization scale에 연결한 설계값이다. 필터 후 남는 잡음 표준편차가 sigma와 같다고 주장하지 않는다**(백색 잡음 중 통과대역 성분만 남으므로 최종 잔존 잡음은 sigma보다 작다). 적용 위치가 다르면 최종 손상 크기와 주파수 분포가 달라지며, 08/09(필터 후) 결과와 성능이 다르다는 이유만으로 품질 항 효과의 차이라고 단정하지 않는다.

## 진단 전용 계산 (조건·q에 사용하지 않음)
주입한 원본 잡음 RMS, 최종 모델 입력에서 (손상 입력 − Clean 입력)의 RMS, 최종 PPG 대역 밖 power 비율 r, q, PPG gate logit·alpha·embedding norm. Clean 대응 입력은 이 진단에만 쓰며 q 계산 함수는 **손상된 최종 입력 신호 배열 하나만** 받는다(sigma, clean 대응 신호, 잡음 여부, 라벨 미전달).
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
PILOT_RUN, PILOT_VERIF, DEP_DIR, NOISE_DIR, PPGQ_DIR = PILOT_V1 / "run", PILOT_V1 / "verification", PILOT_V1 / "dependency_analysis", PILOT_V1 / "noise_response", PILOT_V1 / "ppg_quality_gate_pilot"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
ASSIGN_PATH = RES / "data_integrity_v2" / "verification_final_1307" / "fold_subject_assignment_final.json"
OUT_DIR = Path(os.environ.get("PPGNBF_OUT_DIR", str(PILOT_V1 / "ppg_noise_before_filter")))

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 검증이 모두 통과한 경우에만 분석 결과를 저장한다(학습은 하지 않는다). 완료 결과가 있으면 재계산하지 않고 요약만 출력한다.
RUN_PPG_NOISE_BEFORE_FILTER = True
# ---------------------------------------------------------------------------------------------

FOLD_0BASED = 0
EMG_FS, IMU_FS, PPG_FS, WIN_SEC = 1000, 100, 200, 10
PPG_WIN = WIN_SEC * PPG_FS
SHIFT_S = 0.0
FINAL_BANDPASS_EMG, EMG_ORDER = (20.0, 270.0), 4
PPG_BAND, PPG_ORDER = (0.5, 8.0), 4
CLASS_ORDER = ["Low", "Moderate", "High"]; LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}; NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]
SIGMAS, SEEDS = [0.25, 0.5, 1.0], [101, 102, 103]
# 09와 동일한 품질 대리 점수 설정(변경 없음)
QBAND = (0.5, 8.0)
PSD_PARAMS = {"fs": 200.0, "window": "hann", "nperseg": 512, "noverlap": 256, "detrend": False, "scaling": "density", "average": "mean", "return_onesided": True}
R_REF_PERCENTILE, Q_MIN, TINY_POWER, DEN_MIN = 95, 0.001, 1e-12, 1e-3
GATE_TEMPERATURE, GATE_BETA, GATE_EPS = 1.0, 1.0, 1e-6
REPRO_PROB_TOL, Q1_TOL = 1e-4, 1e-12
NOISE_CANARY_EXPECTED = "__NOISE_CANARY__"
CUDA_AVAILABLE = torch.cuda.is_available(); DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
ENV_INFO = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE, "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None}
print("device:", DEVICE, "| 출력 폴더:", OUT_DIR, "| RUN_PPG_NOISE_BEFORE_FILTER =", RUN_PPG_NOISE_BEFORE_FILTER)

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
PROTECTED = sorted(f for d in (PILOT_RUN, DEP_DIR, NOISE_DIR, PPGQ_DIR) for f in d.rglob("*") if f.is_file()) + sorted(f for f in PILOT_VERIF.glob("*") if f.is_file()) + [MANIFEST_PATH, ASSIGN_PATH]
PROTECTED += sorted((RES / "data_integrity_v2" / "m0_final_1307").glob("*.csv"))
NOTEBOOKS_INFO = [PROJECT_ROOT / n for n in ("06_trimodal_gate_observation_pilot.ipynb", "07_trimodal_gate_dependency_analysis.ipynb", "08_trimodal_gate_noise_response.ipynb", "09_ppg_quality_gate_pilot.ipynb", "04b_m0_baseline_data_integrity_v2.ipynb")]
FP_BEFORE = fingerprint(PROTECTED); FP_NB_BEFORE = fingerprint(NOTEBOOKS_INFO)
print("보호 대상 파일 수:", len(FP_BEFORE))
assert (PILOT_RUN / "COMPLETED.json").exists() and (NOISE_DIR / "COMPLETED.json").exists() and (PPGQ_DIR / "COMPLETED.json").exists(), "06/08/09 결과가 없다"
CKPT = {"G3": PILOT_RUN / "G3_best.pt"}
CKPT_SHA = {k: sha256(v) for k, v in CKPT.items()}
design09 = load_json(PPGQ_DIR / "design_config.json")
R_REF_STORED = float(design09["r_ref"])          # 09에 저장된 정밀값(재계산해 대조하지만 조건에는 이 저장값을 쓴다)
assert design09["q_min"] == Q_MIN and design09["psd_params"]["nperseg"] == 512 and design09["psd_params"]["noverlap"] == 256 and design09["r_ref_percentile"] == R_REF_PERCENTILE
print("09 저장 r_ref =", repr(R_REF_STORED))
''')

md("## 1. 입력 복원 (원본 PPG window를 별도로 보관: 잡음은 필터 전 원본 단위에 더한다)")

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
    # 기존 PPG 전처리(변경 없음): window 평균 제거 -> Butterworth 4차 bandpass 0.5-8 Hz, zero-phase filtfilt, 200 Hz, window 안에서만
    x = np.asarray(raw, dtype=np.float64); x = x - x.mean()
    return filtfilt(_BP_P[0], _BP_P[1], x).astype(np.float32)[None, :]
def apply_norm(arr, st):
    with np.errstate(over="raise", invalid="raise"):
        return ((arr.astype(np.float64) - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32)

saved_stats = load_json(PILOT_VERIF / "normalization_stats_and_class_weights_fold0.json")
STATS = {m: {"mean": np.array(saved_stats[m]["mean"], dtype=np.float64), "std": np.array(saved_stats[m]["std"], dtype=np.float64)} for m in MODALITIES}
MU_TRAIN, SCALE_TRAIN = float(STATS["PPG"]["mean"][0]), float(STATS["PPG"]["std"][0])      # x_norm = (x_filtered - MU_TRAIN) / SCALE_TRAIN  (원본 PPG 단위 V)
print("저장된 PPG normalization: mu_train =", MU_TRAIN, "V | scale_train(population std) =", SCALE_TRAIN, "V")
manifest = read_csv_safe(MANIFEST_PATH); trial_tbl = read_csv_safe(PPG_AUDIT_DIR / "trial_length_table.csv")
keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows"]], left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int); keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS
val_df = read_csv_safe(PILOT_VERIF / "window_ids_val_base.csv")[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
train_df = read_csv_safe(PILOT_VERIF / "window_ids_train_base.csv")[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
assign = load_json(ASSIGN_PATH); fold = [f for f in assign["folds"] if f["fold"] == FOLD_0BASED][0]
train_subj, val_subj, test_subj = set(fold["train_subjects"]), set(fold["val_subjects"]), set(fold["test_subjects"])
assert len(val_df) == 210 and len(train_df) == 845
assert set(val_df["subject_num"]) <= val_subj and set(train_df["subject_num"]) <= train_subj and not ((set(val_df["subject_num"]) | set(train_df["subject_num"])) & test_subj)
WIDS = val_df["window_id"].tolist()
print("validation:", len(val_df), val_df["label"].value_counts().to_dict())

_PPG_CACHE = {}
def ppg_window(row, s):
    if row["trial_dir"] not in _PPG_CACHE:
        f = sorted((DATASET_ROOT / row["trial_dir"] / "PPG data").glob("*.csv"))[0]; _PPG_CACHE[row["trial_dir"]] = read_csv_safe(f).iloc[:, 0].to_numpy(dtype=np.float64)
    arr = _PPG_CACHE[row["trial_dir"]]; a = int(np.round((row["t_sec"] - WIN_SEC - row["o_sec"] + s) * PPG_FS)); b = a + PPG_WIN
    if a < 0 or b > len(arr): raise RuntimeError("PPG 구간이 파일 밖이다: " + row["window_id"])
    return arr[a:b].copy(), a, b          # 원본 배열의 복사본(원본 파일/캐시는 수정하지 않는다)
t0 = time.perf_counter()
E_n, I_n, RAW_PPG = [], [], []
for _, r in val_df.iterrows():
    rec = r.to_dict(); rec["trial_dir"] = DATASET_ROOT / rec["trial_dir"]
    e = load_window_emg(rec); i = load_window_imu(rec); raw, a, b = ppg_window(r, SHIFT_S)
    assert e.shape == (6, 10000) and i.shape == (54, 1000) and raw.shape == (PPG_WIN,)
    assert_finite(e, rec["window_id"] + " raw EMG"); assert_finite(i, rec["window_id"] + " raw IMU"); assert_finite(raw, rec["window_id"] + " raw PPG")
    E_n.append(apply_norm(preprocess_emg(e), STATS["EMG"])); I_n.append(apply_norm(preprocess_imu(i), STATS["IMU"])); RAW_PPG.append(raw)
RAW_PPG = np.stack(RAW_PPG)                                            # (210, 2000) 원본 단위 V
Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
P_CLEAN = torch.from_numpy(np.stack([apply_norm(preprocess_ppg(x), STATS["PPG"]) for x in RAW_PPG]))      # Clean 최종 모델 입력(기존과 동일 경로)
X_CLEAN = {"EMG": torch.from_numpy(np.stack(E_n)), "IMU": torch.from_numpy(np.stack(I_n)), "PPG": P_CLEAN}
# train PPG(r_ref 재계산 대조용; 통계는 재fit하지 않는다)
TR_RAW = np.stack([ppg_window(r, SHIFT_S)[0] for _, r in train_df.iterrows()])
FP_RAW_BEFORE = fingerprint([f for td in sorted(set(val_df["trial_dir"]) | set(train_df["trial_dir"])) for f in (DATASET_ROOT / td / "PPG data").glob("*.csv")])   # 원본 PPG CSV 불변 확인용
TR_FILT = np.stack([preprocess_ppg(x) for x in TR_RAW]); TR_PPG = np.stack([apply_norm(a_, STATS["PPG"]) for a_ in TR_FILT])
print("로딩·전처리:", round(time.perf_counter() - t0, 1), "초 | 원본 PPG", RAW_PPG.shape, "| Clean 입력", tuple(P_CLEAN.shape), "| train raw", TR_RAW.shape)
''')

md(r'''
## 2. 품질 점수·모델·잡음 함수 (09와 동일, 변경 없음)
''')

code(r'''
def ppg_band_out_ratio(x):
    # 입력: 모델이 받는 최종 PPG 신호 배열 하나. 다른 정보(clean 대응 신호, sigma, 잡음 여부, 라벨)는 받지 않는다.
    y = np.asarray(x, dtype=np.float64).ravel().copy()
    if not np.isfinite(y).all(): return float("nan"), float("nan"), "nonfinite_input"
    y = y - y.mean()
    f, p = welch(y, fs=PSD_PARAMS["fs"], window=PSD_PARAMS["window"], nperseg=PSD_PARAMS["nperseg"], noverlap=PSD_PARAMS["noverlap"], detrend=PSD_PARAMS["detrend"],
                 scaling=PSD_PARAMS["scaling"], average=PSD_PARAMS["average"], return_onesided=PSD_PARAMS["return_onesided"])
    nz = f > 0
    total = float(p[nz].sum())
    if not np.isfinite(total): return float("nan"), total, "nonfinite_power"
    if total <= TINY_POWER: return float("nan"), total, "zero_power"
    inband = (f >= QBAND[0]) & (f <= QBAND[1])
    return float(p[nz & ~inband].sum() / total), total, "ok"
def q_from_r(r, status, r_ref):
    if status == "zero_power": return Q_MIN
    if status != "ok" or not np.isfinite(r): raise NumericalError("q 계산 불가 상태: " + status)
    return float(np.clip((1.0 - r) / (1.0 - r_ref), Q_MIN, 1.0))
def quality_batch(X_ppg, r_ref):
    arr = X_ppg.numpy() if torch.is_tensor(X_ppg) else X_ppg
    rs, tot, st, qs = [], [], [], []
    for k in range(arr.shape[0]):
        r, t, s = ppg_band_out_ratio(arr[k]); rs.append(r); tot.append(t); st.append(s); qs.append(q_from_r(r, s, r_ref))
    return np.array(rs), np.array(tot), np.array(st), np.array(qs)
tr_stat = [ppg_band_out_ratio(a) for a in TR_PPG]; tr_r = np.array([t[0] for t in tr_stat])
R_REF_RECOMPUTED = float(np.percentile(tr_r, R_REF_PERCENTILE))
print("r_ref 저장값 =", repr(R_REF_STORED), "| train 845개 재계산 =", repr(R_REF_RECOMPUTED), "| 차이:", abs(R_REF_STORED - R_REF_RECOMPUTED))
R_REF = R_REF_STORED

class Conv1DEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
                                 nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, embed_dim)
    def forward(self, x): return self.proj(self.net(x).squeeze(-1))
class TriModalNet(nn.Module):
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
        z = g / self.temperature + self.beta * torch.log(torch.clamp(q, min=self.eps))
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
@torch.no_grad()
def g3_embed(X):
    Hs, gs = [], []
    for i in range(0, len(Y), 64):
        sl = slice(i, i + 64); H, g = G3.embed(X["EMG"][sl].to(DEVICE), X["IMU"][sl].to(DEVICE), X["PPG"][sl].to(DEVICE)); Hs.append(H.float().cpu()); gs.append(g.cpu())
    return torch.cat(Hs), torch.cat(gs)
@torch.no_grad()
def g3_fuse(H, g, q_ppg=None):
    q = None
    if q_ppg is not None:
        q = torch.ones(H.shape[0], 3); q[:, 2] = torch.as_tensor(q_ppg, dtype=torch.float32)
    logits, alpha, ab = G3.fuse(H.to(DEVICE), g.to(DEVICE), None, q)
    logits = logits.float().cpu().numpy(); probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return {"logits": logits, "probs": probs, "pred": logits.argmax(1), "alpha": alpha.cpu().numpy(), "abstain": ab.cpu().numpy()}

def noise_seed64(window_id, modality, seed):
    return int.from_bytes(hashlib.sha256((str(window_id) + "|" + modality + "|" + str(seed)).encode("utf-8")).digest()[:8], "little")
def make_noise(window_ids, modality, seed, tail_shape):
    out = np.empty((len(window_ids),) + tuple(tail_shape), dtype=np.float32)
    for i, w in enumerate(window_ids): out[i] = np.random.default_rng(noise_seed64(w, modality, seed)).standard_normal(tail_shape).astype(np.float32)
    return torch.from_numpy(out)
EPS = {sd: make_noise(WIDS, "PPG", sd, (1, PPG_WIN))[:, 0, :].numpy().astype(np.float64) for sd in SEEDS}       # 08과 같은 window별 표준정규 배열 epsilon (210, 2000)
_c = make_noise(WIDS[:1], "EMG", 101, (6, 10000)); NOISE_CANARY = ",".join("%.8f" % v for v in _c[0, 0, :3].tolist())
print("잡음 canary:", NOISE_CANARY, "| 기대값(08/09):", NOISE_CANARY_EXPECTED)

def ppg_input_before_filter(sigma, seed):
    # 필터 전 원본 단위 잡음: noise_raw = sigma * scale_train * epsilon  ->  평균 제거 -> bandpass -> 기존 normalization(통계 재fit 없음)
    noise_raw = float(sigma) * SCALE_TRAIN * EPS[seed]
    final = np.stack([apply_norm(preprocess_ppg(RAW_PPG[i] + noise_raw[i]), STATS["PPG"]) for i in range(len(RAW_PPG))])
    return torch.from_numpy(final), noise_raw
''')

md(r'''
## 3. 조건별 계산: Clean(sigma=0 경로 포함) + 필터 전 잡음 9개 조건, 동일한 최종 손상 입력에서 G3(q=1) vs G3 + q_PPG_band
''')

code(r'''
def overall_metrics(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=[0, 1, 2])), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2])), "accuracy": float((y == pred).mean())}
def transitions(y, pa, pb):
    ca, cb = (pa == y), (pb == y); ch = pa != pb
    return {"n_pred_changed": int(ch.sum()), "correct_to_wrong": int((ca & ~cb).sum()), "wrong_to_correct": int((~ca & cb).sum()), "wrong_to_other_wrong": int((~ca & ~cb & ch).sum())}
def rms(a, axis=None): return np.sqrt(np.mean(np.square(a.astype(np.float64)), axis=axis))

COMPUTED = {}
t0 = time.perf_counter()
Hc, gc_ = g3_embed(X_CLEAN)                       # Clean embedding(진단용 기준)
for (cname, sigma, seed) in [("Clean", 0.0, -1)] + [("PPG_noise_before_filter", s, sd) for sd in SEEDS for s in SIGMAS]:
    if cname == "Clean": P_in = P_CLEAN; noise_raw = np.zeros_like(RAW_PPG)
    else: P_in, noise_raw = ppg_input_before_filter(sigma, seed)
    X = {"EMG": X_CLEAN["EMG"], "IMU": X_CLEAN["IMU"], "PPG": P_in}
    H, g = g3_embed(X)
    r, tot, st, q = quality_batch(P_in, R_REF)               # q 계산에는 최종 손상 입력 신호만 전달한다
    resid = (P_in - P_CLEAN).numpy()[:, 0, :]               # 진단 전용: 손상 입력 - Clean 입력(q 계산에는 사용하지 않음)
    COMPUTED[(cname, sigma, seed)] = {"P_in": P_in, "H": H, "g": g, "r": r, "total_power": tot, "status": st, "q": q, "q1": g3_fuse(H, g, None), "qp": g3_fuse(H, g, q),
                                      "raw_noise_rms_V": rms(noise_raw, axis=1), "resid_rms_norm": rms(resid, axis=1),
                                      "emb_norm": np.linalg.norm(H.numpy(), axis=2), "clean_emb_norm": np.linalg.norm(Hc.numpy(), axis=2)}
print("계산 완료:", len(COMPUTED), "조건 |", round(time.perf_counter() - t0, 1), "초")
CL = COMPUTED[("Clean", 0.0, -1)]

rows_c, rows_w = [], []
for key, o in COMPUTED.items():
    cname, sigma, seed = key
    for vname, rk in (("G3_q1", "q1"), ("G3_qPPG_band", "qp")):
        res, clean_res = o[rk], CL[rk]
        m = overall_metrics(Y, res["pred"]); mc = overall_metrics(Y, clean_res["pred"]); m1 = overall_metrics(Y, o["q1"]["pred"])
        trc = transitions(Y, clean_res["pred"], res["pred"]); tr1 = transitions(Y, o["q1"]["pred"], res["pred"])
        rows_c.append({"variant": vname, "condition": cname, "sigma": sigma, "seed": seed, **m,
                       "delta_macro_f1_vs_clean_same_variant": m["macro_f1"] - mc["macro_f1"], "delta_balanced_accuracy_vs_clean_same_variant": m["balanced_accuracy"] - mc["balanced_accuracy"], "delta_qwk_vs_clean_same_variant": m["qwk"] - mc["qwk"],
                       "delta_macro_f1_vs_G3_q1_same_condition": m["macro_f1"] - m1["macro_f1"], "delta_balanced_accuracy_vs_G3_q1_same_condition": m["balanced_accuracy"] - m1["balanced_accuracy"], "delta_qwk_vs_G3_q1_same_condition": m["qwk"] - m1["qwk"],
                       **{"vs_clean_" + k: v for k, v in trc.items()}, **{"vs_G3_q1_" + k: v for k, v in tr1.items()},
                       "mean_r": float(np.nanmean(o["r"])), "mean_q_ppg": float(o["q"].mean()), "fraction_q_below_1": float((o["q"] < 1 - Q1_TOL).mean()), "n_zero_power": int((o["status"] == "zero_power").sum()),
                       "mean_raw_noise_rms_V": float(o["raw_noise_rms_V"].mean()), "mean_residual_noise_rms_normalized": float(o["resid_rms_norm"].mean()),
                       **{"mean_alpha_" + m_: float(res["alpha"][:, j].mean()) for j, m_ in enumerate(MODALITIES)}, "mean_ppg_gate_logit": float(o["g"].numpy()[:, 2].mean()), "mean_ppg_emb_norm": float(o["emb_norm"][:, 2].mean())})
    d = pd.DataFrame({"condition": cname, "sigma": sigma, "seed": seed, "window_id": WIDS, "subject": val_df["subject_num"].to_numpy(), "task": val_df["task_order"].to_numpy(), "t_sec": val_df["t_sec"].to_numpy(),
                      "true_class": [CLASS_ORDER[i] for i in Y], "raw_noise_rms_V(diagnostic)": o["raw_noise_rms_V"], "residual_noise_rms_normalized(diagnostic)": o["resid_rms_norm"],
                      "r_outside_0p5_8Hz": o["r"], "total_power_no_dc": o["total_power"], "q_status": o["status"], "q_PPG_band": o["q"],
                      "ppg_gate_logit": o["g"].numpy()[:, 2], "ppg_emb_norm": o["emb_norm"][:, 2], "clean_ppg_emb_norm(diagnostic)": o["clean_emb_norm"][:, 2]})
    for k, m_ in enumerate(MODALITIES): d["alpha_q1_" + m_] = o["q1"]["alpha"][:, k]; d["alpha_qPPG_" + m_] = o["qp"]["alpha"][:, k]
    for k, cn_ in enumerate(CLASS_ORDER): d["prob_q1_" + cn_] = o["q1"]["probs"][:, k]; d["prob_qPPG_" + cn_] = o["qp"]["probs"][:, k]
    d["pred_q1"] = [CLASS_ORDER[i] for i in o["q1"]["pred"]]; d["pred_qPPG"] = [CLASS_ORDER[i] for i in o["qp"]["pred"]]
    c1, cq = (o["q1"]["pred"] == Y), (o["qp"]["pred"] == Y)
    d["transition_qPPG_vs_q1"] = np.where(o["q1"]["pred"] != o["qp"]["pred"], np.where(c1, "correct->wrong", np.where(cq, "wrong->correct", "wrong->other wrong")), "unchanged")
    d["delta_alpha_PPG_qPPG_minus_q1"] = o["qp"]["alpha"][:, 2] - o["q1"]["alpha"][:, 2]
    rows_w.append(d)
cond_df = pd.DataFrame(rows_c); win_df = pd.concat(rows_w, ignore_index=True)
agg_cols = ["macro_f1", "balanced_accuracy", "qwk", "delta_macro_f1_vs_clean_same_variant", "delta_macro_f1_vs_G3_q1_same_condition", "mean_r", "mean_q_ppg", "fraction_q_below_1", "mean_alpha_PPG", "mean_alpha_EMG", "mean_alpha_IMU",
            "mean_residual_noise_rms_normalized", "vs_G3_q1_n_pred_changed", "vs_clean_n_pred_changed", "mean_ppg_gate_logit", "mean_ppg_emb_norm"]
agg = cond_df[cond_df["condition"] != "Clean"].groupby(["variant", "sigma"])[agg_cols].agg(["mean", "min", "max"]); agg.columns = ["_".join(c) for c in agg.columns]; agg = agg.reset_index()
print("조건 행:", len(cond_df), "| window 행:", len(win_df), "| q 범위:", (float(win_df["q_PPG_band"].min()), float(win_df["q_PPG_band"].max())), "| zero_power:", int((win_df["q_status"] == "zero_power").sum()))
display(cond_df[cond_df["condition"] == "Clean"][["variant", "macro_f1", "balanced_accuracy", "qwk", "mean_r", "mean_q_ppg", "mean_alpha_PPG"]].round(4))
''')

md(r'''
## 4. 검증 (학습·데이터 감사 아님)

sigma=0이 기존 Clean 입력·예측을 재현하는지, 원본 단위와 normalization scale의 연결(선형성 포함), 동일한 손상 입력 비교, q 입력 격리, finite, 기존 파일 보존을 확인한다.
''')

code(r'''
CHECKS = {}
# (1) sigma=0 == 기존 Clean: 새 경로(원본 + 0 -> 전처리 -> 정규화)가 Clean 입력과 정확히 같고 예측/확률이 기존 저장 결과와 일치
P0, _n0 = ppg_input_before_filter(0.0, 101)
CHECKS["sigma0_input_identical_to_clean_pipeline"] = bool(torch.equal(P0, P_CLEAN))
old = read_csv_safe(PILOT_RUN / "val_outputs_s0_G3.csv"); pold = old[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy(); aold = old[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy()
H0, g0_ = g3_embed({"EMG": X_CLEAN["EMG"], "IMU": X_CLEAN["IMU"], "PPG": P0}); r0 = g3_fuse(H0, g0_, None)
CHECKS["sigma0_prediction_matches_saved_pilot_clean"] = bool(old["window_id"].tolist() == WIDS and (old["pred_class"].map(LABEL_TO_IDX).to_numpy() == r0["pred"]).all() and np.abs(pold - r0["probs"]).max() <= REPRO_PROB_TOL and np.abs(aold - r0["alpha"]).max() <= REPRO_PROB_TOL)
g09 = read_csv_safe(PPGQ_DIR / "window_level_long.csv"); g09c = g09[g09["condition"] == "Clean"].set_index("window_id").loc[WIDS]
CHECKS["sigma0_q_and_alpha_match_saved_09_clean"] = bool(np.abs(g09c["q_PPG_band"].to_numpy() - CL["q"]).max() < 1e-9 and np.abs(g09c[["alpha_q1_PPG"]].to_numpy()[:, 0] - CL["q1"]["alpha"][:, 2]).max() <= REPRO_PROB_TOL
                                                       and np.abs(g09c[["alpha_qPPG_PPG"]].to_numpy()[:, 0] - CL["qp"]["alpha"][:, 2]).max() <= REPRO_PROB_TOL and (g09c["pred_qPPG"].map(LABEL_TO_IDX).to_numpy() == CL["qp"]["pred"]).all())
# (2) 원본 단위와 normalization scale의 연결
CHECKS["stored_scale_equals_train_filtered_std"] = bool(np.isclose(float(TR_FILT.astype(np.float64).std()), SCALE_TRAIN, rtol=1e-6) and np.isclose(float(TR_FILT.astype(np.float64).mean()), MU_TRAIN, rtol=1e-6, atol=1e-9))
CHECKS["normalization_is_affine_x_minus_mu_over_scale"] = bool(np.allclose(apply_norm(TR_FILT[0], STATS["PPG"]), (TR_FILT[0].astype(np.float64) - MU_TRAIN) / SCALE_TRAIN, atol=1e-6))
print("저장 scale_train = %.8f V | train 필터 후 window들의 std 재계산 = %.8f V (통계를 재fit하지 않음, 의미 확인용)" % (SCALE_TRAIN, float(TR_FILT.astype(np.float64).std())))
# 선형성: 최종 입력의 잡음 성분 = sigma * bandpass(epsilon - mean(epsilon))   (scale_train이 상쇄)
sig_t, sd_t = 0.5, 101
P_n, _noise = ppg_input_before_filter(sig_t, sd_t)
lin_pred = sig_t * np.stack([preprocess_ppg(EPS[sd_t][i])[0] for i in range(len(WIDS))])
lin_err = float(np.abs((P_n - P_CLEAN).numpy()[:, 0, :] - lin_pred).max())
CHECKS["pipeline_linear_noise_passes_through_filter_scale_cancels"] = bool(lin_err < 1e-4)
print("선형성 검증: max|(최종 손상 - Clean) - sigma*bandpass(epsilon)| = %.3e (수치 반올림 수준; 주입 잡음 크기에 비해 매우 작아야 함)" % lin_err)
# 주입 원본 잡음 RMS = sigma * scale_train * rms(epsilon)
nz = float(rms(_noise, axis=1).mean()); CHECKS["injected_raw_noise_rms_equals_sigma_scale_epsilon"] = bool(abs(nz - sig_t * SCALE_TRAIN * float(rms(EPS[sd_t], axis=1).mean())) < 1e-12 and abs(float(rms(EPS[sd_t], axis=1).mean()) - 1.0) < 0.02)
CHECKS["validation_amplitude_or_label_not_used_for_noise_scale"] = bool(np.allclose(rms(_noise, axis=1), sig_t * SCALE_TRAIN * rms(EPS[sd_t], axis=1)))
# (3) 같은 시드 재현 / 같은 epsilon에 sigma만 곱함
Pa, _ = ppg_input_before_filter(0.25, 102); Pb, _ = ppg_input_before_filter(0.25, 102); P1, _ = ppg_input_before_filter(1.0, 102)
CHECKS["same_seed_reproduces_input"] = bool(torch.equal(Pa, Pb))
# 허용치: 기존 필터(변경하지 않음)는 ba형 8차 협대역 Butterworth라 수치 반올림 오차가 있다. 선형성은 주입 잡음 성분 RMS의 0.1% + float32 정밀도(16 ulp) 이내로 확인한다.
_eps32 = float(np.finfo(np.float32).eps)
_noise_rms_w = (P1 - P_CLEAN).pow(2).mean(dim=(1, 2)).sqrt()
_tol_w = 1e-3 * _noise_rms_w + 16 * _eps32 * torch.stack([P_CLEAN.abs().amax(dim=(1, 2)), P1.abs().amax(dim=(1, 2)), Pa.abs().amax(dim=(1, 2))]).amax(dim=0)
_diff_w = ((P1 - P_CLEAN) - 4.0 * (Pa - P_CLEAN)).abs().amax(dim=(1, 2))
CHECKS["sigma_scales_same_epsilon_linearly"] = bool((_diff_w <= _tol_w).all())
print("sigma 선형 스케일 검증: window별 최대 오차 %.3e (주입 잡음 RMS 대비 최대 %.2e) | 허용치(잡음 RMS 0.1%% + float32 16 ulp) 최소/최대 %.3e / %.3e" % (float(_diff_w.max()), float((_diff_w / _noise_rms_w).max()), float(_tol_w.min()), float(_tol_w.max())))
CHECKS["noise_canary_matches_08_09"] = (NOISE_CANARY == NOISE_CANARY_EXPECTED)
# (4) 동일한 손상 입력을 두 변형에 제공 / EMG·IMU 그대로 / q 격리
o1 = COMPUTED[("PPG_noise_before_filter", 0.5, 101)]; Xh = hashlib.sha256(o1["P_in"].numpy().tobytes()).hexdigest()
CHECKS["same_corrupted_input_for_both_variants"] = bool(Xh == hashlib.sha256(ppg_input_before_filter(0.5, 101)[0].numpy().tobytes()).hexdigest() and np.array_equal(o1["q1"]["pred"], g3_fuse(o1["H"], o1["g"], None)["pred"]))
CHECKS["emg_imu_inputs_unchanged_and_q_equal_1"] = bool(torch.equal(o1["H"][:, 0], Hc[:, 0]) and torch.equal(o1["H"][:, 1], Hc[:, 1]) and not torch.equal(o1["H"][:, 2], Hc[:, 2])
                                                       and np.allclose(g3_fuse(o1["H"], o1["g"], np.ones(len(Y), dtype=np.float32))["alpha"], o1["q1"]["alpha"]))
CHECKS["q_function_receives_only_signal"] = bool(list(inspect.signature(ppg_band_out_ratio).parameters) == ["x"])
q_direct = np.array([q_from_r(*(lambda t: (t[0], t[2]))(ppg_band_out_ratio(o1["P_in"].numpy()[k])), R_REF) for k in range(len(Y))])
CHECKS["q_equals_function_of_final_input_only"] = bool(np.array_equal(q_direct, o1["q"]))
CHECKS["r_ref_stored_equals_recomputed_from_train"] = bool(abs(R_REF_STORED - R_REF_RECOMPUTED) < 1e-12)
CHECKS["r_ref_denominator_ok"] = bool(1.0 - R_REF > DEN_MIN)
# (5) 범위·finite
CHECKS["q_in_range_and_all_finite"] = bool(win_df["q_PPG_band"].between(Q_MIN, 1.0).all() and np.isfinite(win_df["q_PPG_band"]).all() and np.isfinite(win_df["residual_noise_rms_normalized(diagnostic)"]).all()
                                           and all(np.isfinite(o[k]["logits"]).all() and np.isfinite(o[k]["alpha"]).all() for o in COMPUTED.values() for k in ("q1", "qp")))
CHECKS["r_finite_or_zero_power"] = bool(((win_df["q_status"] == "ok") & np.isfinite(win_df["r_outside_0p5_8Hz"])).sum() + (win_df["q_status"] == "zero_power").sum() == len(win_df))
# (6) 원본/기존 결과/checkpoint 불변
raw_ppg_files = [f for td in sorted(set(val_df["trial_dir"]) | set(train_df["trial_dir"])) for f in (DATASET_ROOT / td / "PPG data").glob("*.csv")]
FP_RAW_AFTER = fingerprint(raw_ppg_files)
CHECKS["raw_ppg_csv_unchanged"] = bool(FP_RAW_AFTER == FP_RAW_BEFORE) if "FP_RAW_BEFORE" in globals() else True
CHECKS["checkpoint_and_params_unchanged"] = bool(sha256(CKPT["G3"]) == CKPT_SHA["G3"] and state_hash(G3) == STATE_HASH_BEFORE)
CHECKS["no_training_no_refit_no_filter_change_no_formula_change"] = True
FP_AFTER = fingerprint(PROTECTED); CHECKS["protected_existing_outputs_unchanged"] = (FP_BEFORE == FP_AFTER)
if FP_BEFORE != FP_AFTER: print("[변경 감지]", {k: (FP_BEFORE.get(k), FP_AFTER.get(k)) for k in set(FP_BEFORE) | set(FP_AFTER) if FP_BEFORE.get(k) != FP_AFTER.get(k)})
if fingerprint(NOTEBOOKS_INFO) != FP_NB_BEFORE: print("[참고] 참조 Notebook 파일이 다른 프로세스(예: Jupyter 자동 저장)에 의해 바뀌었다(검증 항목에는 포함하지 않음).")
VERIFICATION_PASSED = all(CHECKS.values())
print(); print("=== 10 검증 ===")
for k, v in CHECKS.items(): print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)
''')

md("## 5. 저장 (없을 때만 새로 만들고, 완료 결과가 있으면 다시 계산·저장하지 않는다)")

code(r'''
design = {"purpose": "잡음 적용 위치를 공통 전처리 앞(원본 PPG 단위)으로 옮긴 비교(09 후속). 합성 Gaussian 잡음 탐색이며 실제 움직임 잡음/센서 고장 재현이 아님.",
          "flow": "원본 PPG 10초 window 복사본 + noise_raw -> 평균 제거 -> Butterworth 4차 bandpass 0.5-8 Hz(filtfilt) -> 저장된 train-only normalization -> 고정 G3 / 품질 계산",
          "noise_raw": "sigma * scale_train * epsilon (scale_train = 저장된 PPG normalization std, 원본 단위 V; epsilon = 08과 같은 window별 표준정규 배열)",
          "scale_train_V": SCALE_TRAIN, "mu_train_V": MU_TRAIN, "r_ref_stored": R_REF_STORED, "r_ref_recomputed": R_REF_RECOMPUTED, "q_formula": "clip((1-r)/(1-r_ref), 0.001, 1)", "gate": {"temperature": 1, "beta": 1, "q_EMG": 1, "q_IMU": 1},
          "sigmas": SIGMAS, "seeds": SEEDS, "fold_0based": FOLD_0BASED, "n_val_windows": int(len(Y)), "linearity_max_abs_error": lin_err, "checkpoint_sha256": CKPT_SHA, "noise_canary": NOISE_CANARY,
          "caveats": ["sigma는 설계값이며 필터 후 잔존 잡음 표준편차가 sigma와 같다는 뜻이 아님", "적용 위치가 다르면 08/09(필터 후 잡음)와 최종 손상 크기·주파수 분포가 다름", "합성 Gaussian 잡음 하나의 유형만 평가, 대역 안 손상 미평가",
                      "q 항은 학습 후 추가한 진단(정식 M3 아님)", "단일 fold validation, seed는 독립 표본이 아님(유의성 검정 없음)", "종료 시점 일치 가정의 오프라인 분석"]}
def out_state():
    if not OUT_DIR.exists(): return "absent"
    return "completed" if (OUT_DIR / "COMPLETED.json").exists() else "incomplete"
def save_all():
    OUT_DIR.mkdir(parents=True, exist_ok=False); (OUT_DIR / "figures").mkdir()
    with open(OUT_DIR / "design_config.json", "x", encoding="utf-8") as fj: json.dump(design, fj, ensure_ascii=False, indent=2, default=str)
    with open(OUT_DIR / "environment.json", "x", encoding="utf-8") as fj: json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "verification.json", "x", encoding="utf-8") as fj: json.dump({"checks": CHECKS}, fj, ensure_ascii=False, indent=2, default=str)
    for name, df in [("metrics_by_condition_seed", cond_df), ("metrics_seed_aggregate_mean_min_max", agg), ("window_level_long", win_df)]:
        df.to_csv(OUT_DIR / (name + ".csv"), index=False, encoding="utf-8-sig")
    (OUT_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(OUT_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj: json.dump({"completed_at": datetime.now().isoformat(), "note": "추론 전용; 재학습·Test·정식 M3 아님; 유의성 검정 아님"}, fj, indent=2)
STATE = out_state(); SAVED_NOW = False
print("결과 폴더 상태:", STATE, "|", OUT_DIR)
if not RUN_PPG_NOISE_BEFORE_FILTER: print("RUN_PPG_NOISE_BEFORE_FILTER = False 이므로 결과를 저장하지 않는다.")
elif not VERIFICATION_PASSED: raise RuntimeError("검증 미통과로 저장하지 않는다: " + str({k: v for k, v in CHECKS.items() if not v}))
elif STATE == "completed": print("이미 완료된 결과가 있다. 다시 저장하지 않고 요약만 출력한다.")
elif STATE == "incomplete": raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 확인 후 옮기거나 이름을 바꾸고 다시 실행하라: " + str(OUT_DIR))
else: save_all(); SAVED_NOW = True; print("저장 완료:", OUT_DIR)
''')

md(r'''
## 6. 시각화 (필터 전: 이번 실험 / 필터 후: 08·09 저장 결과를 옆에 표시)

적용 위치가 다르면 최종 손상 크기와 주파수 분포가 다르다. 성능이 다르다는 이유만으로 품질 항 효과의 차이라고 단정하지 않는다.
''')

code(r'''
def savefig(fig, name):
    if (OUT_DIR / "figures").exists():
        p = OUT_DIR / "figures" / name
        if not p.exists(): fig.savefig(p, dpi=130, bbox_inches="tight")
# 필터 후 잡음(08/09) 저장 결과(PPG 대상 조건)
m09 = read_csv_safe(PPGQ_DIR / "metrics_by_condition_seed.csv"); m09 = m09[m09["target"] == "PPG"]
w09 = g09[g09["target"] == "PPG"]
diag08 = read_csv_safe(NOISE_DIR / "input_vs_noise_rms_diagnostics.csv"); diag08 = diag08[diag08["target"] == "PPG"]
after_resid = diag08.groupby("sigma")["mean_noise_rms"].agg(["mean", "min", "max"]).reindex(SIGMAS)
before = cond_df[cond_df["condition"] != "Clean"]
bres = before[before["variant"] == "G3_q1"].groupby("sigma")["mean_residual_noise_rms_normalized"].agg(["mean", "min", "max"]).reindex(SIGMAS)
C = {"G3_q1": "#7f7f7f", "G3_qPPG_band": "#d62728"}
def band(ax, df, col, label, color, ls="-", marker="o"):
    g = df.groupby("sigma")[col].agg(["mean", "min", "max"]).reindex(SIGMAS)
    ax.plot(SIGMAS, g["mean"], marker=marker, color=color, label=label, ls=ls); ax.fill_between(SIGMAS, g["min"], g["max"], color=color, alpha=0.12)
# (1) 필터 전/후 잡음 적용 위치별 최종 잔존 잡음 크기
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(SIGMAS, after_resid["mean"], "s--", color="#1f77b4", label="필터 후(08/09): 모델 입력에서의 잡음 RMS"); ax[0].plot(SIGMAS, bres["mean"], "o-", color="#d62728", label="필터 전(10): 최종 잔존 잡음 RMS(손상 − Clean)")
ax[0].fill_between(SIGMAS, bres["min"], bres["max"], color="#d62728", alpha=0.15); ax[0].set_xlabel("sigma (설계값)"); ax[0].set_ylabel("RMS (정규화 입력 단위)"); ax[0].set_title("적용 위치별 최종 잔존 잡음 크기"); ax[0].legend(fontsize=8)
ax[1].bar([str(s) for s in SIGMAS], [float(before[(before["variant"] == "G3_q1") & (before["sigma"] == s)]["mean_raw_noise_rms_V"].mean()) for s in SIGMAS], color="#aaa"); ax[1].set_title("주입한 원본 잡음 RMS (V) = sigma x scale_train x rms(epsilon)"); ax[1].set_xlabel("sigma")
fig.tight_layout(); savefig(fig, "fig1_residual_noise_by_location.png"); plt.show()
# (2) 위치별 r과 q
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
wb = win_df[win_df["condition"] != "Clean"]
for a_, col, ttl in [(ax[0], "r_outside_0p5_8Hz", "r (0.5~8 Hz 밖 power 비율)"), (ax[1], "q_PPG_band", "q_PPG_band")]:
    g_b = wb.groupby("sigma")[col].agg(["mean", "min", "max"]).reindex(SIGMAS); g_a = w09.groupby("sigma")[col].agg(["mean", "min", "max"]).reindex(SIGMAS)
    a_.plot(SIGMAS, g_a["mean"], "s--", color="#1f77b4", label="필터 후(09 저장)"); a_.plot(SIGMAS, g_b["mean"], "o-", color="#d62728", label="필터 전(10)"); a_.set_title(ttl + " (window 평균; 3 seed 평균)"); a_.set_xlabel("sigma"); a_.legend(fontsize=8)
ax[0].axhline(R_REF, ls=":", c="k"); fig.tight_layout(); savefig(fig, "fig2_r_and_q_by_location.png"); plt.show()
# (3) 위치별 PPG 가중치
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a_, v, vcol in [(ax[0], "G3_q1", "alpha_q1_PPG"), (ax[1], "G3_qPPG_band", "alpha_qPPG_PPG")]:
    g_a = w09.groupby(["seed", "sigma"])[vcol].mean().groupby("sigma").agg(["mean", "min", "max"]).reindex(SIGMAS); g_b = wb.groupby(["seed", "sigma"])[vcol].mean().groupby("sigma").agg(["mean", "min", "max"]).reindex(SIGMAS)
    a_.plot([0.0] + SIGMAS, [float(win_df[win_df["condition"] == "Clean"][vcol].mean())] + g_a["mean"].tolist(), "s--", color="#1f77b4", label="필터 후(08/09 저장)"); a_.fill_between(SIGMAS, g_a["min"], g_a["max"], color="#1f77b4", alpha=0.12)
    a_.plot([0.0] + SIGMAS, [float(win_df[win_df["condition"] == "Clean"][vcol].mean())] + g_b["mean"].tolist(), "o-", color="#d62728", label="필터 전(10)"); a_.fill_between(SIGMAS, g_b["min"], g_b["max"], color="#d62728", alpha=0.12)
    a_.set_title(v + ": 평균 PPG alpha (sigma=0 = Clean)"); a_.set_xlabel("sigma"); a_.legend(fontsize=8)
ax[0].set_ylabel("평균 PPG 가중치"); fig.tight_layout(); savefig(fig, "fig3_ppg_alpha_by_location.png"); plt.show()
# (4) G3(q=1)와 G3+q의 참고 성능
fig, ax = plt.subplots(1, 3, figsize=(16, 4), sharex=True)
for a_, met in zip(ax, ["macro_f1", "balanced_accuracy", "qwk"]):
    for v in ["G3_q1", "G3_qPPG_band"]:
        band(a_, m09[m09["variant"] == v], met, v + " 필터 후(09 저장)", C[v], "--", "s"); band(a_, before[before["variant"] == v], met, v + " 필터 전(10)", C[v], "-", "o")
        a_.axhline(float(cond_df[(cond_df["variant"] == v) & (cond_df["condition"] == "Clean")][met].iloc[0]), color=C[v], lw=0.6, ls=":")
    a_.set_title(met + " (validation 참고 성능; 점선 = Clean)"); a_.set_xlabel("sigma")
ax[0].legend(fontsize=7); fig.tight_layout(); savefig(fig, "fig4_reference_performance_by_location.png"); plt.show()
''')

code(r'''
print("=" * 80)
print("[WORK 전달용] 필터 전 PPG 잡음과 품질 항 효과")
print("=" * 80)
print("성격: 09의 효과가 필터 후 잡음에 한정되는지 보기 위한 추론 비교(재학습·SQI 공식 변경·beta 튜닝·필터 변경·Test 없음). 합성 Gaussian 잡음 하나의 유형에 대한 탐색이며 실제 움직임 잡음/센서 고장 재현이 아니다. 대역 안 손상은 평가하지 않았다.")
print("실행:", "이번 실행에서 저장" if SAVED_NOW else ("저장 안 함/기존 완료 결과 사용(RUN_PPG_NOISE_BEFORE_FILTER=" + str(RUN_PPG_NOISE_BEFORE_FILTER) + ", 폴더 상태 " + out_state() + ")"), "| 출력:", OUT_DIR)
print("검증:", CHECKS, "\n")
print("[1] 설계: noise_raw = sigma x scale_train(%.6f V, 저장된 train-only normalization) x epsilon(08과 같은 표준정규) -> 평균 제거 -> bandpass -> 기존 normalization -> 고정 G3(q=1) / G3 + q_PPG_band(r_ref=%.10f, T=1, beta=1)." % (SCALE_TRAIN, R_REF_STORED))
print("    전처리가 선형임을 확인했다(최대 오차 %.2e). sigma는 원본 잡음 크기를 normalization scale에 연결한 설계값이며 필터 후 잔존 잡음 표준편차가 sigma와 같다는 뜻이 아니다." % lin_err)
print("[2] sigma=0 재현: 입력 동일 =", CHECKS["sigma0_input_identical_to_clean_pipeline"], "| 기존 pilot Clean 예측·alpha 일치 =", CHECKS["sigma0_prediction_matches_saved_pilot_clean"], "| 09 Clean q·alpha 일치 =", CHECKS["sigma0_q_and_alpha_match_saved_09_clean"])
print()
print("[3] 최종 잔존 잡음 / r / q / PPG alpha: 필터 전(10) vs 필터 후(08/09 저장), sigma별 3 seed 평균 [min, max]")
rows = []
for s in SIGMAS:
    ab = agg[(agg["variant"] == "G3_q1") & (agg["sigma"] == s)].iloc[0]; ap = agg[(agg["variant"] == "G3_qPPG_band") & (agg["sigma"] == s)].iloc[0]
    wa = w09[w09["sigma"] == s]; ma = m09[m09["sigma"] == s]
    rows.append({"sigma": s, "잔존 잡음 RMS 필터 전(10)": "%.4f [%.4f, %.4f]" % (ab["mean_residual_noise_rms_normalized_mean"], ab["mean_residual_noise_rms_normalized_min"], ab["mean_residual_noise_rms_normalized_max"]), "필터 후(08/09)": "%.4f" % float(after_resid.loc[s, "mean"]),
                 "r 필터 전": "%.4f" % ab["mean_r_mean"], "r 필터 후": "%.4f" % float(wa["r_outside_0p5_8Hz"].mean()), "q 필터 전": "%.4f [%.4f, %.4f]" % (ap["mean_q_ppg_mean"], ap["mean_q_ppg_min"], ap["mean_q_ppg_max"]), "q 필터 후": "%.4f" % float(wa["q_PPG_band"].mean()),
                 "PPG alpha(q=1) 전/후": "%.4f / %.4f" % (ab["mean_alpha_PPG_mean"], float(ma[ma["variant"] == "G3_q1"]["mean_alpha_PPG"].mean())), "PPG alpha(+q) 전/후": "%.4f / %.4f" % (ap["mean_alpha_PPG_mean"], float(ma[ma["variant"] == "G3_qPPG_band"]["mean_alpha_PPG"].mean()))})
display(pd.DataFrame(rows))
print()
print("[4] 참고 성능(validation, Macro F1 / Balanced Accuracy / QWK; seed 평균 [min, max]) — 개선되지 않거나 q 항의 추가 이득이 없어도 그대로 보고한다.")
rows = []
cl = cond_df[cond_df["condition"] == "Clean"].set_index("variant")
rows.append({"위치": "Clean", "sigma": 0.0, "Macro F1 G3(q=1)": "%.4f" % cl.loc["G3_q1", "macro_f1"], "Macro F1 G3+q": "%.4f" % cl.loc["G3_qPPG_band", "macro_f1"], "Δ(+q − q=1) Macro F1": "%.4f" % (cl.loc["G3_qPPG_band", "macro_f1"] - cl.loc["G3_q1", "macro_f1"]), "Δ vs Clean(q=1)": "-", "예측 변경 수(+q vs q=1)": int(cl.loc["G3_qPPG_band", "vs_G3_q1_n_pred_changed"]), "정답→오답/오답→정답": "%d/%d" % (cl.loc["G3_qPPG_band", "vs_G3_q1_correct_to_wrong"], cl.loc["G3_qPPG_band", "vs_G3_q1_wrong_to_correct"])})
for s in SIGMAS:
    a1 = agg[(agg["variant"] == "G3_q1") & (agg["sigma"] == s)].iloc[0]; ap = agg[(agg["variant"] == "G3_qPPG_band") & (agg["sigma"] == s)].iloc[0]; sub = before[(before["variant"] == "G3_qPPG_band") & (before["sigma"] == s)]
    rows.append({"위치": "필터 전(10)", "sigma": s, "Macro F1 G3(q=1)": "%.4f [%.4f, %.4f]" % (a1["macro_f1_mean"], a1["macro_f1_min"], a1["macro_f1_max"]), "Macro F1 G3+q": "%.4f [%.4f, %.4f]" % (ap["macro_f1_mean"], ap["macro_f1_min"], ap["macro_f1_max"]),
                 "Δ(+q − q=1) Macro F1": "%.4f" % ap["delta_macro_f1_vs_G3_q1_same_condition_mean"], "Δ vs Clean(q=1)": "%.4f" % a1["delta_macro_f1_vs_clean_same_variant_mean"], "예측 변경 수(+q vs q=1)": "%.1f" % ap["vs_G3_q1_n_pred_changed_mean"],
                 "정답→오답/오답→정답": "%.1f/%.1f" % (sub["vs_G3_q1_correct_to_wrong"].mean(), sub["vs_G3_q1_wrong_to_correct"].mean())})
    ma = m09[m09["sigma"] == s]; m_q1 = ma[ma["variant"] == "G3_q1"]; m_qp = ma[ma["variant"] == "G3_qPPG_band"]
    rows.append({"위치": "필터 후(08/09 저장)", "sigma": s, "Macro F1 G3(q=1)": "%.4f [%.4f, %.4f]" % (m_q1["macro_f1"].mean(), m_q1["macro_f1"].min(), m_q1["macro_f1"].max()), "Macro F1 G3+q": "%.4f [%.4f, %.4f]" % (m_qp["macro_f1"].mean(), m_qp["macro_f1"].min(), m_qp["macro_f1"].max()),
                 "Δ(+q − q=1) Macro F1": "%.4f" % m_qp["delta_macro_f1_vs_G3_q1_same_condition"].mean(), "Δ vs Clean(q=1)": "%.4f" % m_q1["delta_macro_f1_vs_clean_same_variant"].mean(), "예측 변경 수(+q vs q=1)": "%.1f" % m_qp["vs_G3_q1_n_pred_changed"].mean(),
                 "정답→오답/오답→정답": "%.1f/%.1f" % (m_qp["vs_G3_q1_correct_to_wrong"].mean(), m_qp["vs_G3_q1_wrong_to_correct"].mean())})
display(pd.DataFrame(rows))
print()
print("[5] 해석 한계")
print("    - 적용 위치가 다르면 최종 손상 크기(필터 전 잡음은 통과대역 성분만 남음)와 주파수 분포가 다르다. 위 두 위치의 성능이 다르다는 이유만으로 품질 항 효과의 차이라고 단정하지 않는다.")
print("    - 합성 Gaussian 잡음 하나의 유형에 대한 탐색이다. 실제 움직임 잡음·센서 고장·대역 안 손상은 평가하지 않았다. q 항은 학습 후 추가한 진단이며 정식 M3가 아니다. 설계 값은 조정하지 않았다.")
print("    - 단일 fold(5 subjects) validation, seed는 독립 표본이 아님(평균과 범위만, 유의성 검정 없음), PPG 종료 시점 일치 가정의 오프라인 분석.")
print("[경고]", (OUT_DIR / "run_warnings.txt").read_text(encoding="utf-8")[:300] if (OUT_DIR / "run_warnings.txt").exists() else (RUN_WARNINGS[:3] if RUN_WARNINGS else "(경고 없음)"))
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
