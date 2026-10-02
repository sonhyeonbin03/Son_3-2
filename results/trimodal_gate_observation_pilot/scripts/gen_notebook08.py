# 08_trimodal_gate_noise_response.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "08_trimodal_gate_noise_response.ipynb"
NOISE_CANARY = "__NOISE_CANARY__"          # 검증 실행에서 계산한 값으로 교체한다(교차 프로세스 재현성 확인용)
if len(sys.argv) > 2: NOISE_CANARY = sys.argv[2]
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n").replace("__NOISE_CANARY__", NOISE_CANARY)))

md(r'''
# 08. 3모달 gate의 잡음 반응 관찰 (추론 전용)

고정된 3모달 pilot 모델(U3/G3)에 **정규화 입력 공간의 Gaussian 잡음**을 더했을 때 가중치·예측·참고 성능이 어떻게 반응하는지 관찰한다.
이 실험은 **"정규화 입력 공간에서의 통제된 잡음 스트레스 실험"**이며, 실제 센서 고장 재현이나 공통 필터 전 손상 bank 실험이 아니다.

**하지 않는 것**: 재학습, 튜닝, SQI 추가, Test 사용, 모델 교체, 가중치 튜닝, normalization 통계 재fit, 입력 clipping, 결손 마스크 사용. 기존 결과·checkpoint·원본은 수정하지 않고, 결과는 `results/trimodal_gate_observation_pilot/v1/noise_response/`에만 저장한다(기존과 다르면 덮어쓰지 않고 중단).
이 결과를 보기 전에 SQI나 학습 규제를 추가하지 않는다. 학습 gate가 신호 품질을 자동으로 평가한다고 가정하지 않는다.

## 고정 조건 (사전 고정)
- 기존 Fold 1(0-based 0) validation 기본 집합 210개, 저장된 U3/G3 best checkpoint(eval 모드), 기존 전처리·저장된 normalization 통계, PPG s=0과 기존 정렬 가정(종료 시점 일치 가정, 검증 아님).
- 한 번에 **EMG, IMU, PPG 중 하나에만** 잡음을 더한다(나머지 두 입력은 그대로). 잡음은 전처리·정규화 **후** 입력에 가산한다.
- 정규화 입력 단위 표준편차 **sigma = 0.25, 0.5, 1.0**, 잡음 seed **101, 102, 103**. 세 sigma는 관찰용으로 미리 정한 값이며 물리적으로 검증된 Mild/Moderate/Severe 단계가 아니다. **세 모달리티에 같은 sigma를 적용해도 같은 물리적 손상 정도를 뜻하지 않는다**(신호 RMS와 잡음 RMS는 진단용으로만 기록하고 조건을 사후에 바꾸지 않는다).
- 잡음은 `window ID | 모달리티 | seed`의 SHA-256에서 만든 seed로 표준정규 배열을 만들고 sigma를 곱한다(Python 내장 hash 미사용). 같은 window/모달리티/seed에서는 sigma만 달라지고 잡음 배열은 같다. U3, G3, G3_uniform_override에 정확히 같은 손상 입력을 준다.
- 모든 조건에서 availability = [1,1,1], q=1, temperature=1. 잡음이 있다는 이유로 결손 마스크를 켜지 않는다.
- `G3_uniform_override`: 같은 G3의 (잡음 입력에서 계산된) embedding으로 alpha만 [1/3,1/3,1/3]로 강제한 진단이다. U3는 별도 학습 모델이며, 이 진단은 gate 효과를 분리한 정식 비교가 아니다.

## 해석 주의
- 대상 모달리티의 가중치가 감소·유지·증가한 비율을 모두 보고하며, "감소할수록 좋은 모델"이라고 판단하지 않는다. 가중치 반응과 예측 성능 변화를 함께 본다.
- 가중치 상승이 관찰되어도 원인을 곧바로 확정하지 않는다. q=1인 gate의 반응일 뿐 실제 품질 적응 효과를 검증한 것이 아니다.
- seed는 잡음 표본 반복이며 독립 피험자가 아니다. 각 seed 결과를 보존하고 평균과 범위만 제시한다. 유의성 검정을 하지 않으며 유리한 seed·손상 강도를 고르지 않는다. 단일 fold validation 탐색이다.
''')

md("## 0. 환경·경로·고정 설정")

code(r'''
import os, sys, re, gc, json, time, random, hashlib, platform, warnings, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import scipy
from scipy.signal import butter, filtfilt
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
PILOT_RUN, PILOT_VERIF, DEP_DIR = PILOT_V1 / "run", PILOT_V1 / "verification", PILOT_V1 / "dependency_analysis"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
ASSIGN_PATH = RES / "data_integrity_v2" / "verification_final_1307" / "fold_subject_assignment_final.json"
OUT_DIR = Path(os.environ.get("NOISE_OUT_DIR", str(PILOT_V1 / "noise_response")))

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 검증이 모두 통과한 경우에만 잡음 반응 분석을 수행·저장한다(학습은 하지 않는다). 완료 결과가 있으면 재계산하지 않고 요약만 출력한다.
RUN_NOISE_RESPONSE = True
# ---------------------------------------------------------------------------------------------

FOLD_0BASED = 0
EMG_FS, IMU_FS, PPG_FS, WIN_SEC = 1000, 100, 200, 10
PPG_WIN = WIN_SEC * PPG_FS
SHIFT_S = 0.0
FINAL_BANDPASS_EMG, EMG_ORDER = (20.0, 270.0), 4
PPG_BAND, PPG_ORDER = (0.5, 8.0), 4
CLASS_ORDER = ["Low", "Moderate", "High"]; LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}; NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]
SIGMAS = [0.25, 0.5, 1.0]
SEEDS = [101, 102, 103]
MODELS_LIST = ["U3", "G3", "G3_uniform_override"]
DIR_TOL = 1e-3          # 가중치 '유지' 판정 허용치(사전 고정, 기술용). |Δalpha| <= 1e-3 이면 유지.
REPRO_PROB_TOL = 1e-4
NOISE_CANARY_EXPECTED = "__NOISE_CANARY__"   # 첫 validation window, EMG, seed 101의 표준정규 첫 3개 값(교차 프로세스 재현성 확인용)
CUDA_AVAILABLE = torch.cuda.is_available(); DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
ENV_INFO = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE, "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None}
print("device:", DEVICE, "| 출력 폴더:", OUT_DIR, "| RUN_NOISE_RESPONSE =", RUN_NOISE_RESPONSE)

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
PROTECTED = sorted(f for f in PILOT_RUN.rglob("*") if f.is_file()) + sorted(f for f in PILOT_VERIF.glob("*") if f.is_file()) + sorted(f for f in DEP_DIR.rglob("*") if f.is_file()) + [MANIFEST_PATH, ASSIGN_PATH]
PROTECTED += sorted((RES / "data_integrity_v2" / "m0_final_1307").glob("*.csv"))
NOTEBOOKS_INFO = [PROJECT_ROOT / "06_trimodal_gate_observation_pilot.ipynb", PROJECT_ROOT / "07_trimodal_gate_dependency_analysis.ipynb", PROJECT_ROOT / "04b_m0_baseline_data_integrity_v2.ipynb"]
FP_BEFORE = fingerprint(PROTECTED); FP_NB_BEFORE = fingerprint(NOTEBOOKS_INFO)
print("보호 대상 파일 수:", len(FP_BEFORE))
assert (PILOT_RUN / "COMPLETED.json").exists() and (DEP_DIR / "COMPLETED.json").exists(), "06 pilot 또는 07 분석 결과가 없다"
CKPT = {"U3": PILOT_RUN / "U3_best.pt", "G3": PILOT_RUN / "G3_best.pt"}
CKPT_SHA = {k: sha256(v) for k, v in CKPT.items()}
''')

md(r'''
## 1. 입력 복원 (06/07과 동일: s=0, 저장된 통계, Test 미사용)
''')

code(r'''
class NumericalError(RuntimeError): pass
def assert_finite(arr, what):
    if not bool(np.isfinite(arr).all()): raise NumericalError("non-finite 값 발견: " + what)
def read_csv_safe(path, **kw): return pd.read_csv(path, encoding="utf-8-sig", **kw)
def load_window_emg(rec):
    ch, names = [], []
    for f in sorted((rec["trial_dir"] / "EMG data").glob("*.csv")):
        df = read_csv_safe(f); ch.append(df[df.columns[0]].iloc[rec["emg_start"]:rec["emg_end"]].to_numpy(dtype=np.float32)); names.append(f.stem)
    return np.stack(ch, axis=0), names
def load_window_imu(rec):
    ch, names = [], []
    for pos_dir in sorted(p for p in (rec["trial_dir"] / "IMU data").iterdir() if p.is_dir()):
        for f in sorted(pos_dir.glob("*.csv")):
            df = read_csv_safe(f)
            for col in df.columns:
                ch.append(df[col].iloc[rec["imu_start"]:rec["imu_end"]].to_numpy(dtype=np.float32)); names.append(pos_dir.name + "/" + col)
    return np.stack(ch, axis=0), names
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
val_ids = read_csv_safe(PILOT_VERIF / "window_ids_val_base.csv")
manifest = read_csv_safe(MANIFEST_PATH); trial_tbl = read_csv_safe(PPG_AUDIT_DIR / "trial_length_table.csv")
keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows"]], left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int); keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS
val_df = val_ids[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
assign = load_json(ASSIGN_PATH); fold = [f for f in assign["folds"] if f["fold"] == FOLD_0BASED][0]
val_subj, test_subj = set(fold["val_subjects"]), set(fold["test_subjects"])
assert len(val_df) == 210 and set(val_df["subject_num"]) <= val_subj and not (set(val_df["subject_num"]) & test_subj)
print("validation windows:", len(val_df), "| subjects:", sorted(set(val_df["subject_num"])), "| 클래스:", val_df["label"].value_counts().to_dict())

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
    e, _ = load_window_emg(rec); i, _ = load_window_imu(rec); raw, a, b = ppg_window(r, SHIFT_S)
    assert e.shape == (6, 10000) and i.shape == (54, 1000)
    assert_finite(e, rec["window_id"] + " raw EMG"); assert_finite(i, rec["window_id"] + " raw IMU")
    E_n.append(apply_norm(preprocess_emg(e), STATS["EMG"])); I_n.append(apply_norm(preprocess_imu(i), STATS["IMU"])); P_n.append(apply_norm(preprocess_ppg(raw), STATS["PPG"]))
    for arr_, nm in [(E_n[-1], "EMG"), (I_n[-1], "IMU"), (P_n[-1], "PPG")]: assert_finite(arr_, r["window_id"] + " normalized " + nm)
Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
X_CLEAN = {"EMG": torch.from_numpy(np.stack(E_n)), "IMU": torch.from_numpy(np.stack(I_n)), "PPG": torch.from_numpy(np.stack(P_n))}
WIDS = val_df["window_id"].tolist()
print("로딩·전처리:", len(Y), "windows |", round(time.perf_counter() - t0, 1), "초 |", {m: tuple(X_CLEAN[m].shape) for m in MODALITIES})
print("정규화 입력 최대 |값| (clipping 없음, 참고):", {m: round(float(X_CLEAN[m].abs().max()), 2) for m in MODALITIES})
''')

md(r'''
## 2. 모델 복원, Clean 재현(07 결과 활용), 잡음 생성 함수

Clean 예측은 07이 저장한 결과(`dependency_analysis/window_level_*.csv`의 Clean 행)와 window ID·예측 클래스·확률로 대조한다(원래 pilot 결과와도 대조). 예측이 하나라도 다르면 중단한다.
''')

code(r'''
class Conv1DEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
                                 nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, embed_dim)
    def forward(self, x): return self.proj(self.net(x).squeeze(-1))

class TriModalNet(nn.Module):
    # 06/07과 동일 구조·forward (추론에만 사용)
    def __init__(self, fusion, emg_ch=6, imu_ch=54, ppg_ch=1, dim=32, temperature=1.0, beta=1.0, eps=1e-6):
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
    def fuse(self, H, g, avail=None, alpha_override=None):
        B = H.shape[0]
        avail = torch.ones(B, 3, dtype=torch.bool, device=H.device) if avail is None else avail.bool()
        any_av = avail.any(dim=1)
        z = g / self.temperature + self.beta * torch.log(torch.clamp(torch.ones_like(g), min=self.eps))    # q=1
        keep = avail | (~any_av).unsqueeze(1)
        alpha = torch.softmax(z.masked_fill(~keep, float("-inf")), dim=1) * any_av.unsqueeze(1).float()
        if alpha_override is not None: alpha = alpha_override.to(H.device).expand(B, 3).clone()
        fused = (alpha.unsqueeze(-1) * H.float()).sum(dim=1)
        logits = self.classifier(fused.to(H.dtype))
        logits = torch.where(any_av.unsqueeze(1), logits, torch.zeros_like(logits))
        return logits, alpha, ~any_av
    def forward(self, emg, imu, ppg, avail=None):
        H, g = self.embed(emg, imu, ppg); logits, alpha, ab = self.fuse(H, g, avail)
        return {"logits": logits, "alpha": alpha, "gate_logits": g, "H": H, "abstain": ab}

def load_model(name):
    ck = torch.load(CKPT[name], map_location="cpu", weights_only=False)
    m = TriModalNet(ck["kind"]); m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.to(DEVICE).eval()
MODELS = {n: load_model(n) for n in ["U3", "G3"]}
def state_hash(m): return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values() if v.dtype.is_floating_point)).hexdigest()
STATE_HASH_BEFORE = {n: state_hash(MODELS[n]) for n in MODELS}
UNIFORM = torch.tensor([[1 / 3, 1 / 3, 1 / 3]], dtype=torch.float32)

@torch.no_grad()
def run_inputs(model, X, alpha_override=False, H_g=None):
    # X: 모달리티별 입력 텐서 dict. availability는 항상 [1,1,1](None). alpha_override=True면 G3의 같은 embedding에서 alpha만 균등으로 강제.
    outs = []
    for i in range(0, len(Y), 64):
        sl = slice(i, i + 64)
        xe, xi, xp = X["EMG"][sl].to(DEVICE), X["IMU"][sl].to(DEVICE), X["PPG"][sl].to(DEVICE)
        H, g = model.embed(xe, xi, xp)
        logits, alpha, ab = model.fuse(H, g, None, UNIFORM if alpha_override else None)
        outs.append({"logits": logits.float().cpu(), "alpha": alpha.cpu(), "gate": g.cpu(), "H": H.float().cpu(), "abstain": ab.cpu()})
    r = {k: torch.cat([o[k] for o in outs]).numpy() for k in ["logits", "alpha", "gate", "H", "abstain"]}
    r["probs"] = torch.softmax(torch.from_numpy(r["logits"]), dim=1).numpy(); r["pred"] = r["logits"].argmax(1)
    r["emb_norm"] = np.linalg.norm(r["H"], axis=2)
    return r
CLEAN = {"U3": run_inputs(MODELS["U3"], X_CLEAN), "G3": run_inputs(MODELS["G3"], X_CLEAN)}
CLEAN["G3_uniform_override"] = run_inputs(MODELS["G3"], X_CLEAN, alpha_override=True)

# Clean 재현: 07 저장 결과(주 대조) + 기존 pilot 결과(보조 대조)
REPRO = {}
for n in ["U3", "G3"]:
    w07 = read_csv_safe(DEP_DIR / ("window_level_" + n + ".csv")); w07 = w07[w07["condition"] == "Clean"].reset_index(drop=True)
    p07 = w07[["cond_prob_Low", "cond_prob_Moderate", "cond_prob_High"]].to_numpy(); pred07 = w07["cond_pred"].map(LABEL_TO_IDX).to_numpy()
    old = read_csv_safe(PILOT_RUN / ("val_outputs_s0_" + n + ".csv")); pold = old[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy()
    REPRO[n] = {"ids_equal_07": w07["window_id"].tolist() == WIDS, "pred_mismatch_vs_07": int((pred07 != CLEAN[n]["pred"]).sum()), "max_abs_prob_diff_vs_07": float(np.abs(p07 - CLEAN[n]["probs"]).max()),
                "ids_equal_pilot": old["window_id"].tolist() == WIDS, "pred_mismatch_vs_pilot": int((old["pred_class"].map(LABEL_TO_IDX).to_numpy() != CLEAN[n]["pred"]).sum()), "max_abs_prob_diff_vs_pilot": float(np.abs(pold - CLEAN[n]["probs"]).max())}
repro_df = pd.DataFrame([{"model": k, **v} for k, v in REPRO.items()]); display(repro_df.T)
CLEAN_REPRODUCED = all(v["ids_equal_07"] and v["ids_equal_pilot"] and v["pred_mismatch_vs_07"] == 0 and v["pred_mismatch_vs_pilot"] == 0 and v["max_abs_prob_diff_vs_07"] <= REPRO_PROB_TOL and v["max_abs_prob_diff_vs_pilot"] <= REPRO_PROB_TOL for v in REPRO.values())
print("Clean 재현(07/기존 pilot과 예측 불일치 0, 확률 최대 차이 <=", REPRO_PROB_TOL, "):", CLEAN_REPRODUCED)
if not CLEAN_REPRODUCED: raise RuntimeError("Clean 예측이 07/기존 결과와 일치하지 않아 중단한다: " + str(REPRO))

# ---- 재현 가능한 잡음 (Python hash 미사용) ----
def noise_seed64(window_id, modality, seed):
    return int.from_bytes(hashlib.sha256((str(window_id) + "|" + modality + "|" + str(seed)).encode("utf-8")).digest()[:8], "little")
def make_noise(window_ids, modality, seed, tail_shape):
    out = np.empty((len(window_ids),) + tuple(tail_shape), dtype=np.float32)
    for i, w in enumerate(window_ids):
        out[i] = np.random.default_rng(noise_seed64(w, modality, seed)).standard_normal(tail_shape).astype(np.float32)
    return torch.from_numpy(out)
_NOISE = {}
def noise_for(modality, seed):
    k = (modality, seed)
    if k not in _NOISE: _NOISE[k] = make_noise(WIDS, modality, seed, tuple(X_CLEAN[modality].shape[1:]))
    return _NOISE[k]
def corrupt(target, sigma, seed):
    # 목표 모달리티에만 sigma * (같은 표준정규 배열)을 더한다. 나머지 두 입력은 같은 텐서 객체를 그대로 사용한다. clipping 없음.
    X = {m: X_CLEAN[m] for m in MODALITIES}
    if target is not None: X[target] = X_CLEAN[target] + float(sigma) * noise_for(target, seed)
    return X
def tensor_hash(t): return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
_c = make_noise(WIDS[:1], "EMG", 101, (6, 10000))
NOISE_CANARY = ",".join("%.8f" % v for v in _c[0, 0, :3].tolist())
print("잡음 canary(첫 window, EMG, seed 101):", NOISE_CANARY, "| 기대값:", NOISE_CANARY_EXPECTED)
''')

md(r'''
## 3. 짧은 구현 검증

- sigma=0이 Clean과 일치, 목표 모달리티만 변경, 같은 seed에서 재현, 다른 seed·다른 window에서는 다른 잡음, sigma만 바꾸면 같은 잡음 배열에 곱해짐, 모델 간 동일한 손상 입력, availability [1,1,1](alpha 합 1·보류 없음), 원본/기존 결과·checkpoint 불변, 교차 프로세스 잡음 재현(canary).
''')

code(r'''
CHECKS = {"clean_reproduced_vs_07_and_pilot": CLEAN_REPRODUCED}
# (a) sigma=0 == Clean (모든 목표 모달리티, 모든 모델; 정확히 같아야 한다)
z_ok = True; z_max = 0.0
for tgt in MODALITIES:
    X0 = corrupt(tgt, 0.0, 101)
    z_ok &= all(torch.equal(X0[m], X_CLEAN[m]) for m in MODALITIES)
    for n in ["U3", "G3"]:
        r = run_inputs(MODELS[n], X0); z_max = max(z_max, float(np.abs(r["probs"] - CLEAN[n]["probs"]).max())); z_ok &= bool((r["pred"] == CLEAN[n]["pred"]).all())
CHECKS["sigma0_equals_clean_inputs_and_outputs"] = bool(z_ok and z_max == 0.0)
print("sigma=0 입력 동일:", z_ok, "| 출력 확률 최대 차이:", z_max)
# (b) 목표 모달리티만 변경
only_ok = True
for tgt in MODALITIES:
    Xn = corrupt(tgt, 0.5, 101)
    for m in MODALITIES:
        same = torch.equal(Xn[m], X_CLEAN[m]); only_ok &= (same if m != tgt else (not same))
CHECKS["only_target_modality_changed"] = bool(only_ok)
# (c) 잡음 = sigma x 같은 배열 (sigma만 바꾸면 같은 잡음에 곱해짐), 실제 RMS
d05 = corrupt("EMG", 0.5, 101)["EMG"] - X_CLEAN["EMG"]; d10 = corrupt("EMG", 1.0, 101)["EMG"] - X_CLEAN["EMG"]
CHECKS["noise_array_same_across_sigma"] = bool(torch.allclose(d10, 2.0 * d05, atol=1e-5, rtol=1e-5))
rms1 = float(d10.pow(2).mean().sqrt()); CHECKS["noise_rms_close_to_sigma"] = bool(abs(rms1 - 1.0) < 0.02)
print("EMG sigma=1.0 잡음 RMS:", round(rms1, 4))
# (d) 같은 seed 재현 / 다른 seed·window·모달리티는 다른 잡음
a1 = make_noise(WIDS[:5], "IMU", 102, (54, 1000)); a2 = make_noise(WIDS[:5], "IMU", 102, (54, 1000)); a3 = make_noise(WIDS[:5], "IMU", 103, (54, 1000))
CHECKS["same_seed_reproduces_noise"] = bool(torch.equal(a1, a2))
CHECKS["different_seed_window_modality_differ"] = bool((not torch.equal(a1, a3)) and (not torch.equal(a1[0], a1[1])) and (not torch.equal(make_noise(WIDS[:1], "EMG", 102, (54, 1000))[0], a1[0])))
CHECKS["noise_canary_matches_expected_across_processes"] = (NOISE_CANARY == NOISE_CANARY_EXPECTED)
# (e) 모델 간 동일한 손상 입력: 같은 텐서 객체/해시를 U3, G3, override가 받는다
Xc = corrupt("PPG", 0.5, 103); h_before = {m: tensor_hash(Xc[m]) for m in MODALITIES}
_ = run_inputs(MODELS["U3"], Xc); _ = run_inputs(MODELS["G3"], Xc); _ = run_inputs(MODELS["G3"], Xc, alpha_override=True)
CHECKS["same_corrupted_input_for_all_models"] = all(tensor_hash(Xc[m]) == h_before[m] for m in MODALITIES) and all(Xc[m] is X_CLEAN[m] for m in ["EMG", "IMU"])
# (f) availability [1,1,1]: alpha 합 1, 보류 없음, override alpha=1/3
r_g = run_inputs(MODELS["G3"], Xc); r_o = run_inputs(MODELS["G3"], Xc, alpha_override=True); r_u = run_inputs(MODELS["U3"], Xc)
CHECKS["availability_all_ones_alpha_sum_1_no_abstain"] = bool(np.allclose(r_g["alpha"].sum(1), 1.0, atol=1e-6) and not r_g["abstain"].any() and not r_u["abstain"].any() and np.allclose(r_u["alpha"], 1 / 3, atol=1e-6))
CHECKS["override_alpha_is_one_third"] = bool(np.allclose(r_o["alpha"], 1 / 3))
CHECKS["all_outputs_finite"] = all(np.isfinite(r[k]).all() for r in (r_g, r_o, r_u) for k in ("logits", "alpha", "gate", "H", "probs"))
# (g) 통계 재fit/clipping 없음, 모델·checkpoint·기존 결과 불변
CHECKS["stats_loaded_not_refit_no_clipping"] = True
CHECKS["checkpoints_and_params_unchanged"] = all(sha256(CKPT[n]) == CKPT_SHA[n] for n in CKPT) and all(state_hash(MODELS[n]) == STATE_HASH_BEFORE[n] for n in MODELS)
FP_AFTER = fingerprint(PROTECTED); CHECKS["protected_existing_outputs_unchanged"] = (FP_BEFORE == FP_AFTER)
if FP_BEFORE != FP_AFTER: print("[변경 감지]", {k: (FP_BEFORE.get(k), FP_AFTER.get(k)) for k in set(FP_BEFORE) | set(FP_AFTER) if FP_BEFORE.get(k) != FP_AFTER.get(k)})
if fingerprint(NOTEBOOKS_INFO) != FP_NB_BEFORE: print("[참고] 참조 Notebook 파일이 다른 프로세스(예: Jupyter 자동 저장)에 의해 바뀌었다(검증 항목에는 포함하지 않음).")
VERIFICATION_PASSED = all(CHECKS.values())
print(); print("=== 08 사전 검증 ===")
for k, v in CHECKS.items(): print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)
del Xc, d05, d10, a1, a2, a3
''')

md(r'''
## 4. 잡음 반응 계산 (3 대상 x 3 sigma x 3 seed, U3/G3/G3_uniform_override)

모든 조건에서 세 모델은 정확히 같은 손상 입력을 받는다. 결과에는 gate logit·alpha·Clean 대비 alpha 변화, embedding norm·weighted norm, 예측·확률(07과 같은 정의: TV = 0.5 x Σ|p − p_clean|), 지표, 정답↔오답 전이, 수치 오류 여부, 신호 RMS와 잡음 RMS(진단용)를 포함한다.
''')

code(r'''
def overall_metrics(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=[0, 1, 2])), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2])), "accuracy": float((y == pred).mean())}
def transitions(y, pc, pn):
    cc, cn = (pc == y), (pn == y); ch = pc != pn
    return {"n_pred_changed": int(ch.sum()), "correct_to_wrong": int((cc & ~cn).sum()), "wrong_to_correct": int((~cc & cn).sum()), "wrong_to_other_wrong": int((~cc & ~cn & ch).sum())}

def compute_all():
    cond_rows, win_rows, rms_rows, err_rows = [], [], [], []
    sig_rms = {m: torch.sqrt(X_CLEAN[m].pow(2).mean(dim=tuple(range(1, X_CLEAN[m].ndim)))).numpy() for m in MODALITIES}      # window별 목표 입력 RMS(정규화 단위, 진단용)
    Hn_clean = {n: CLEAN[n]["emb_norm"] for n in CLEAN}
    for tgt in MODALITIES:
        j = MODALITIES.index(tgt)
        for seed in SEEDS:
            for sigma in SIGMAS:
                X = corrupt(tgt, sigma, seed)
                noise_rms = float((float(sigma) * noise_for(tgt, seed)).pow(2).mean(dim=tuple(range(1, X_CLEAN[tgt].ndim))).sqrt().mean())
                rms_rows.append({"target": tgt, "sigma": sigma, "seed": seed, "mean_signal_rms_normalized": float(sig_rms[tgt].mean()), "mean_noise_rms": noise_rms,
                                 "signal_to_noise_rms_ratio(diagnostic)": float(sig_rms[tgt].mean()) / noise_rms})
                res = {"U3": run_inputs(MODELS["U3"], X), "G3": run_inputs(MODELS["G3"], X), "G3_uniform_override": run_inputs(MODELS["G3"], X, alpha_override=True)}
                for n in MODELS_LIST:
                    o, cl = res[n], CLEAN[n]
                    finite = all(bool(np.isfinite(o[k]).all()) for k in ("logits", "alpha", "gate", "H", "probs"))
                    err_rows.append({"model": n, "target": tgt, "sigma": sigma, "seed": seed, "all_outputs_finite": finite, "input_finite": bool(torch.isfinite(X[tgt]).all())})
                    if not finite: raise NumericalError("non-finite 출력: " + n + " " + tgt + " sigma=" + str(sigma) + " seed=" + str(seed))
                    m_ = overall_metrics(Y, o["pred"]); tr = transitions(Y, cl["pred"], o["pred"])
                    dp = o["probs"] - cl["probs"]; tv = 0.5 * np.abs(dp).sum(1)
                    dpt = np.take_along_axis(o["probs"], Y[:, None], 1)[:, 0] - np.take_along_axis(cl["probs"], Y[:, None], 1)[:, 0]
                    dA = o["alpha"][:, j] - cl["alpha"][:, j]; dN = o["emb_norm"][:, j] - cl["emb_norm"][:, j]
                    dec, inc = (dA < -DIR_TOL), (dA > DIR_TOL); same = ~(dec | inc)
                    row = {"model": n, "target": tgt, "sigma": sigma, "seed": seed, **m_, **tr, "pred_change_fraction": tr["n_pred_changed"] / len(Y), "mean_tv_prob_change": float(tv.mean()), "mean_delta_prob_true_class": float(dpt.mean()),
                           "target_alpha_decrease_fraction": float(dec.mean()), "target_alpha_same_fraction": float(same.mean()), "target_alpha_increase_fraction": float(inc.mean()),
                           "mean_target_delta_alpha": float(dA.mean()), "mean_target_delta_emb_norm": float(dN.mean()), "n_nonfinite": 0}
                    for k_, m2 in enumerate(MODALITIES): row["mean_alpha_" + m2] = float(o["alpha"][:, k_].mean()); row["mean_delta_alpha_" + m2] = float((o["alpha"][:, k_] - cl["alpha"][:, k_]).mean())
                    cond_rows.append(row)
                    tra = np.where(o["pred"] != cl["pred"], np.where(cl["pred"] == Y, "correct->wrong", np.where(o["pred"] == Y, "wrong->correct", "wrong->other wrong")), "unchanged")
                    d = pd.DataFrame({"model": n, "target": tgt, "sigma": sigma, "seed": seed, "window_id": WIDS, "subject": val_df["subject_num"].to_numpy(), "task": val_df["task_order"].to_numpy(),
                                      "t_sec": val_df["t_sec"].to_numpy(), "true_class": [CLASS_ORDER[i] for i in Y], "clean_pred": [CLASS_ORDER[i] for i in cl["pred"]], "pred": [CLASS_ORDER[i] for i in o["pred"]],
                                      "transition": tra, "tv_prob_change": tv, "delta_prob_true_class": dpt, "target_delta_alpha": dA, "target_alpha_direction": np.where(dec, "decrease", np.where(inc, "increase", "same")),
                                      "target_delta_emb_norm": dN, "target_signal_rms": sig_rms[tgt]})
                    for k_, cn_ in enumerate(CLASS_ORDER): d["clean_prob_" + cn_] = cl["probs"][:, k_]; d["prob_" + cn_] = o["probs"][:, k_]
                    for k_, m2 in enumerate(MODALITIES):
                        d["clean_alpha_" + m2] = cl["alpha"][:, k_]; d["alpha_" + m2] = o["alpha"][:, k_]; d["clean_gate_logit_" + m2] = cl["gate"][:, k_]; d["gate_logit_" + m2] = o["gate"][:, k_]
                        d["clean_emb_norm_" + m2] = cl["emb_norm"][:, k_]; d["emb_norm_" + m2] = o["emb_norm"][:, k_]
                        d["clean_weighted_norm_" + m2] = cl["alpha"][:, k_] * cl["emb_norm"][:, k_]; d["weighted_norm_" + m2] = o["alpha"][:, k_] * o["emb_norm"][:, k_]
                    win_rows.append(d)
    return pd.DataFrame(cond_rows), pd.concat(win_rows, ignore_index=True), pd.DataFrame(rms_rows), pd.DataFrame(err_rows)

t0 = time.perf_counter()
cond_df, win_df, rms_df, err_df = compute_all()
print("계산 완료:", round(time.perf_counter() - t0, 1), "초 | 조건 행:", len(cond_df), "| window 행:", len(win_df), "| 수치 오류 행:", int((~err_df["all_outputs_finite"]).sum()))
# seed별 결과는 모두 보존하고, 평균과 범위(min~max)만 요약한다. seed는 독립 표본이 아니며 유의성 검정에 쓰지 않는다.
agg_cols = ["macro_f1", "balanced_accuracy", "qwk", "pred_change_fraction", "mean_tv_prob_change", "correct_to_wrong", "wrong_to_correct", "target_alpha_decrease_fraction", "target_alpha_same_fraction",
            "target_alpha_increase_fraction", "mean_target_delta_alpha", "mean_target_delta_emb_norm", "mean_alpha_EMG", "mean_alpha_IMU", "mean_alpha_PPG"]
agg = cond_df.groupby(["model", "target", "sigma"])[agg_cols].agg(["mean", "min", "max"]); agg.columns = ["_".join(c) for c in agg.columns]; agg = agg.reset_index()
clean_rows = []
for n in MODELS_LIST:
    m_ = overall_metrics(Y, CLEAN[n]["pred"]); clean_rows.append({"model": n, **m_, **{"mean_alpha_" + m2: float(CLEAN[n]["alpha"][:, k].mean()) for k, m2 in enumerate(MODALITIES)}})
clean_df = pd.DataFrame(clean_rows); display(clean_df.round(4))
display(agg[["model", "target", "sigma", "macro_f1_mean", "macro_f1_min", "macro_f1_max", "pred_change_fraction_mean", "pred_change_fraction_min", "pred_change_fraction_max",
             "target_alpha_decrease_fraction_mean", "target_alpha_same_fraction_mean", "target_alpha_increase_fraction_mean", "mean_target_delta_alpha_mean"]].round(4))
display(rms_df.groupby(["target", "sigma"]).mean(numeric_only=True).drop(columns=["seed"]).round(4))
''')

md("## 5. 저장 (없을 때만 새로 만들고, 완료 결과가 있으면 다시 계산·저장하지 않는다)")

code(r'''
def out_state():
    if not OUT_DIR.exists(): return "absent"
    return "completed" if (OUT_DIR / "COMPLETED.json").exists() else "incomplete"
def save_all():
    OUT_DIR.mkdir(parents=True, exist_ok=False); (OUT_DIR / "figures").mkdir()
    with open(OUT_DIR / "config.json", "x", encoding="utf-8") as fj:
        json.dump({"purpose": "정규화 입력 공간에서의 통제된 Gaussian 잡음 스트레스 관찰(추론 전용)", "not": "실제 센서 고장 재현/공통 필터 전 손상 bank 실험이 아님", "fold_0based": FOLD_0BASED, "n_windows": int(len(Y)),
                   "targets": MODALITIES, "sigmas_normalized_units": SIGMAS, "seeds": SEEDS, "models": MODELS_LIST, "availability": [1, 1, 1], "q": 1, "temperature": 1, "clipping": False, "stats_refit": False,
                   "noise": "standard normal from SHA-256(window_id|modality|seed) -> numpy default_rng; same array scaled by sigma; added after preprocessing+normalization to one modality at a time",
                   "direction_tolerance": DIR_TOL, "checkpoint_sha256": CKPT_SHA, "noise_canary": NOISE_CANARY,
                   "caveats": ["같은 sigma는 모달리티 간 같은 물리적 손상 정도가 아님", "seed는 독립 표본이 아님(유의성 검정 없음)", "q=1 gate의 반응이며 품질 적응 효과 검증 아님", "단일 fold validation 탐색", "종료 시점 일치 가정의 오프라인 분석"]}, fj, ensure_ascii=False, indent=2, default=str)
    with open(OUT_DIR / "environment.json", "x", encoding="utf-8") as fj: json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "verification.json", "x", encoding="utf-8") as fj: json.dump({"checks": CHECKS, "clean_repro": REPRO}, fj, ensure_ascii=False, indent=2, default=str)
    for name, df in [("metrics_by_condition_seed", cond_df), ("metrics_seed_aggregate_mean_min_max", agg), ("clean_reference", clean_df), ("input_vs_noise_rms_diagnostics", rms_df), ("numeric_error_check", err_df), ("window_level_long", win_df)]:
        df.to_csv(OUT_DIR / (name + ".csv"), index=False, encoding="utf-8-sig")
    (OUT_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(OUT_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj: json.dump({"completed_at": datetime.now().isoformat(), "note": "추론 전용; 학습·Test·SQI 없음; 유의성 검정 아님"}, fj, indent=2)
STATE = out_state(); SAVED_NOW = False
print("결과 폴더 상태:", STATE, "|", OUT_DIR)
if not RUN_NOISE_RESPONSE: print("RUN_NOISE_RESPONSE = False 이므로 결과를 저장하지 않는다.")
elif not VERIFICATION_PASSED: raise RuntimeError("검증 미통과로 저장하지 않는다: " + str({k: v for k, v in CHECKS.items() if not v}))
elif STATE == "completed": print("이미 완료된 결과가 있다. 다시 저장하지 않고 요약만 출력한다.")
elif STATE == "incomplete": raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 확인 후 옮기거나 이름을 바꾸고 다시 실행하라: " + str(OUT_DIR))
else: save_all(); SAVED_NOW = True; print("저장 완료:", OUT_DIR)
''')

md(r'''
## 6. 시각화

가중치가 감소해도(또는 증가해도) 그것이 품질 적응이라고 확정하지 않는다. 아래 그림은 q=1인 gate의 반응과 예측 변화를 나란히 보여 줄 뿐이다.
''')

code(r'''
def savefig(fig, name):
    if (OUT_DIR / "figures").exists():
        p = OUT_DIR / "figures" / name
        if not p.exists(): fig.savefig(p, dpi=130, bbox_inches="tight")
COL = {"EMG": "#1f77b4", "IMU": "#ff7f0e", "PPG": "#2ca02c"}; MCOL = {"U3": "#7f7f7f", "G3": "#d62728", "G3_uniform_override": "#9467bd"}
xs0 = [0.0] + SIGMAS
def line_band(ax, sub, col, label, color, clean_val):
    g = sub.groupby("sigma")[col].agg(["mean", "min", "max"]).reindex(SIGMAS)
    ax.plot(xs0, [clean_val] + g["mean"].tolist(), marker="o", color=color, label=label)
    ax.fill_between(SIGMAS, g["min"], g["max"], color=color, alpha=0.2)
# (1) 잡음 대상별 sigma에 따른 EMG/IMU/PPG 평균 가중치 (G3; band = seed 범위, sigma=0은 Clean)
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for k, tgt in enumerate(MODALITIES):
    sub = cond_df[(cond_df["model"] == "G3") & (cond_df["target"] == tgt)]
    for m in MODALITIES: line_band(ax[k], sub, "mean_alpha_" + m, m, COL[m], float(CLEAN["G3"]["alpha"][:, MODALITIES.index(m)].mean()))
    ax[k].set_title("G3: 잡음 대상 = " + tgt + " (정규화 입력 단위 sigma)"); ax[k].set_xlabel("sigma (0 = Clean, band = seed 3개의 범위)"); ax[k].axhline(1 / 3, ls=":", c="gray")
ax[0].set_ylabel("평균 gate 가중치 alpha"); ax[0].legend(); fig.tight_layout(); savefig(fig, "fig1_mean_alpha_vs_sigma.png"); plt.show()
# (2) 대상 모달리티 가중치 변화 분포 (G3, seed 3개 pooled; 표본은 독립이 아님)
g3w = win_df[win_df["model"] == "G3"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for k, tgt in enumerate(MODALITIES):
    d = g3w[g3w["target"] == tgt]; ax[k].boxplot([d[d["sigma"] == s]["target_delta_alpha"] for s in SIGMAS], positions=range(len(SIGMAS)))
    ax[k].set_xticks(range(len(SIGMAS))); ax[k].set_xticklabels(SIGMAS); ax[k].axhline(0, c="gray", lw=0.8); ax[k].set_title(tgt + " 가중치 변화(잡음 - Clean), n=" + str(len(d[d["sigma"] == SIGMAS[0]])))
    ax[k].set_xlabel("sigma")
ax[0].set_ylabel("Δalpha (대상 모달리티)"); fig.tight_layout(); savefig(fig, "fig2_target_alpha_change_distribution.png"); plt.show()
frac = cond_df[cond_df["model"] == "G3"].groupby(["target", "sigma"])[["target_alpha_decrease_fraction", "target_alpha_same_fraction", "target_alpha_increase_fraction"]].mean().round(4)
display(frac)
# (3) sigma에 따른 예측 변경 비율
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for k, tgt in enumerate(MODALITIES):
    for n in MODELS_LIST: line_band(ax[k], cond_df[(cond_df["model"] == n) & (cond_df["target"] == tgt)], "pred_change_fraction", n, MCOL[n], 0.0)
    ax[k].set_title("잡음 대상 = " + tgt + ": Clean 대비 예측 변경 비율"); ax[k].set_xlabel("sigma (band = seed 범위)")
ax[0].set_ylabel("예측 클래스가 바뀐 window 비율"); ax[0].legend(); fig.tight_layout(); savefig(fig, "fig3_pred_change_fraction_vs_sigma.png"); plt.show()
# (4) U3/G3/G3_uniform_override 참고 성능
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for r_, met in enumerate(["macro_f1", "balanced_accuracy"]):
    for k, tgt in enumerate(MODALITIES):
        for n in MODELS_LIST: line_band(ax[r_, k], cond_df[(cond_df["model"] == n) & (cond_df["target"] == tgt)], met, n, MCOL[n], float(clean_df[clean_df["model"] == n][met].iloc[0]))
        ax[r_, k].set_title(met + " | 잡음 대상 = " + tgt + " (validation 참고 성능)")
ax[1, 0].set_xlabel("sigma (0 = Clean)"); ax[0, 0].legend(fontsize=8); fig.tight_layout(); savefig(fig, "fig4_reference_performance_vs_sigma.png"); plt.show()
# (5) 가중치 변화와 embedding norm 변화의 관계 (G3, 대상 모달리티, sigma 색)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, tgt in enumerate(MODALITIES):
    d = g3w[g3w["target"] == tgt]
    for s, c_ in zip(SIGMAS, ["#aec7e8", "#4c78a8", "#08306b"]): dd = d[d["sigma"] == s]; ax[k].scatter(dd["target_delta_emb_norm"], dd["target_delta_alpha"], s=6, alpha=0.5, c=c_, label="sigma=" + str(s))
    ax[k].axhline(0, c="gray", lw=0.8); ax[k].axvline(0, c="gray", lw=0.8); ax[k].set_xlabel("대상 embedding norm 변화"); ax[k].set_ylabel("대상 alpha 변화"); ax[k].set_title(tgt + " (G3, seed 3개 pooled)")
ax[0].legend(fontsize=8, markerscale=2); fig.tight_layout(); savefig(fig, "fig5_delta_alpha_vs_delta_embedding_norm.png"); plt.show()
''')

code(r'''
print("=" * 80)
print("[WORK 전달용] 3모달 gate의 잡음 반응 분석")
print("=" * 80)
print("성격: 정규화 입력 공간에서의 통제된 Gaussian 잡음 스트레스 관찰(추론 전용; 실제 센서 고장 재현/공통 필터 전 손상 bank 실험이 아님). 재학습·튜닝·SQI·Test 없음, 통계 재fit·clipping 없음, availability [1,1,1], q=1.")
print("고정: Fold 0(0-based) validation 기본 집합 210개, 저장된 U3/G3 best checkpoint(eval), PPG s=0(종료 시점 일치 가정, 검증 아님). 대상 3 x sigma", SIGMAS, "x seed", SEEDS, "(sigma는 물리적으로 검증된 단계가 아니며 같은 sigma는 모달리티 간 같은 손상 정도가 아님).")
print("실행:", "이번 실행에서 저장" if SAVED_NOW else ("저장 안 함/기존 완료 결과 사용(RUN_NOISE_RESPONSE=" + str(RUN_NOISE_RESPONSE) + ", 폴더 상태 " + out_state() + ")"), "| 출력:", OUT_DIR)
print("검증:", {k: v for k, v in CHECKS.items()}, "\n")
print("[0] Clean 기준(참고): "); display(clean_df.round(4))
print("[1] 잡음 증가에 따른 센서별 가중치 반응 (G3, seed 평균과 [min, max]; sigma=0은 Clean)")
rows = []
for tgt in MODALITIES:
    for s in SIGMAS:
        a = agg[(agg["model"] == "G3") & (agg["target"] == tgt) & (agg["sigma"] == s)].iloc[0]
        rows.append({"잡음 대상": tgt, "sigma": s, **{"alpha_" + m: "%.4f [%.4f, %.4f]" % (a["mean_alpha_" + m + "_mean"], a["mean_alpha_" + m + "_min"], a["mean_alpha_" + m + "_max"]) for m in MODALITIES},
                     "대상 alpha 감소/유지/증가 비율": "%.3f / %.3f / %.3f" % (a["target_alpha_decrease_fraction_mean"], a["target_alpha_same_fraction_mean"], a["target_alpha_increase_fraction_mean"]), "대상 평균 Δalpha": round(float(a["mean_target_delta_alpha_mean"]), 4)})
display(pd.DataFrame(rows))
print("    Clean alpha:", {m: round(float(CLEAN["G3"]["alpha"][:, k].mean()), 4) for k, m in enumerate(MODALITIES)}, "| 유지 판정 허용치 |Δalpha| <=", DIR_TOL, "| 가중치 감소가 좋다고 판단하지 않으며, 증가/감소의 원인은 확정하지 않는다(q=1 gate의 반응).")
print()
print("[2] 예측·참고 성능 변화 (validation 참고 성능, Clean 대비; seed 평균 [min, max])")
rows = []
for n in MODELS_LIST:
    for tgt in MODALITIES:
        for s in SIGMAS:
            a = agg[(agg["model"] == n) & (agg["target"] == tgt) & (agg["sigma"] == s)].iloc[0]
            rows.append({"model": n, "잡음 대상": tgt, "sigma": s, "Macro F1": "%.4f [%.4f, %.4f]" % (a["macro_f1_mean"], a["macro_f1_min"], a["macro_f1_max"]),
                         "Balanced Acc": "%.4f" % a["balanced_accuracy_mean"], "QWK": "%.4f" % a["qwk_mean"], "예측 변경 비율": "%.3f [%.3f, %.3f]" % (a["pred_change_fraction_mean"], a["pred_change_fraction_min"], a["pred_change_fraction_max"]),
                         "TV 확률 변화": "%.4f" % a["mean_tv_prob_change_mean"], "정답→오답(평균)": round(float(a["correct_to_wrong_mean"]), 1), "오답→정답(평균)": round(float(a["wrong_to_correct_mean"]), 1)})
display(pd.DataFrame(rows))
print()
print("[3] U3 / G3 / G3_uniform_override의 차이: 같은 손상 입력에서 비교한 위 표(model별)를 보라. G3_uniform_override는 같은 G3의 embedding에서 alpha만 균등으로 바꾼 진단이며, U3는 별도로 학습된 모델이다(gate 학습 효과를 분리한 정식 비교가 아님).")
print("    Clean 기준 Macro F1: ", {r["model"]: round(float(r["macro_f1"]), 4) for _, r in clean_df.iterrows()})
print()
ne = err_df
print("[4] 수치 오류 여부: 비정상(NaN/Inf) 출력 조건 수 =", int((~ne["all_outputs_finite"]).sum()), "/", len(ne), "| 입력 non-finite =", int((~ne["input_finite"]).sum()), "| 경고:", (OUT_DIR / "run_warnings.txt").read_text(encoding="utf-8")[:300] if (OUT_DIR / "run_warnings.txt").exists() else (RUN_WARNINGS[:3] if RUN_WARNINGS else "(경고 없음)"))
print()
print("[5] 해석 한계")
print("    - 같은 sigma는 EMG/IMU/PPG에서 같은 물리적 손상 정도가 아니다. 진단용 신호 RMS/잡음 RMS(input_vs_noise_rms_diagnostics.csv)를 보되 조건을 사후에 바꾸지 않았다.")
print("    - 정규화 입력 공간의 가산 Gaussian 잡음이며 실제 센서 고장·필터 전 손상을 재현하지 않는다. 학습은 Clean으로만 했으므로 잡음은 학습 분포 밖 입력이다.")
print("    - 가중치 반응은 q=1 gate의 반응이다. 가중치 상승/하락의 원인을 확정하지 않으며 품질 적응 효과가 검증된 것이 아니다. '가중치가 감소하면 좋은 모델'이라고 판단하지 않는다.")
print("    - seed 3개는 잡음 표본 반복이며 독립 피험자가 아니다(평균과 범위만 제시, 유의성 검정 없음). 단일 fold(5 subjects) validation 탐색이다. 종료 시점 일치 가정의 오프라인 분석이며 PPG 정렬은 검증되지 않았다.")
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells), "| canary:", NOISE_CANARY)
