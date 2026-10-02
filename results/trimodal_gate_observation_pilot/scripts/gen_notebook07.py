# 07_trimodal_gate_dependency_analysis.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "07_trimodal_gate_dependency_analysis.ipynb"
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# 07. 3모달 gate 의존도 분석 (추론 전용)

`06_trimodal_gate_observation_pilot.ipynb`가 저장한 U3/G3 best checkpoint를 사용해, **센서 결손 개입**과 **G3 균등 가중치 개입**이 s=0 validation 기본 집합 210개 window의 예측을 얼마나 바꾸는지 관찰한다.

**하지 않는 것**: 새 모델 학습, 기존 모델 튜닝, SQI 추가, Test 사용, normalization 통계 재fit, PPG offset 변경(s=0 고정), 기존 checkpoint·run 결과 수정. 모든 결과는 `results/trimodal_gate_observation_pilot/v1/dependency_analysis/`에만 저장하고, 기존 파일과 다르면 덮어쓰지 않고 중단한다.

## 조건 정의
- **Clean**: 기존 validation 입력 그대로(기존 pilot 결과를 재현해 window ID·확률로 대조).
- **EMG / IMU / PPG Missing**: 해당 모달리티 입력을 **정규화 이후 0**으로 만들고 availability를 0으로 설정한다. 가용 모달리티 안에서 기존 모델 규칙대로 가중치를 다시 정규화한다(U3: 균등, G3: 남은 gate logit의 softmax). Clean에서 계산한 embedding·gate logit을 재사용하는 구현과 실제 모델 경로(입력 0 + availability)의 결과가 같은지 확인한다.
- **G3_uniform_override**: 같은 G3의 encoder와 classifier를 그대로 두고 Clean 입력에서 alpha만 [1/3, 1/3, 1/3]로 강제한다. **U3는 별도로 학습된 모델**이며, 이 진단은 gate 학습 전체의 효과를 분리한 정식 비교가 아니다.

## 해석상 주의 (사전 고정)
- 센서 결손 개입은 **센서 제거와 남은 가중치 재정규화를 함께 수행**한다. 독립적인 인과적 기여도나 정확한 성능 기여율이 아니다.
- U3/G3는 Clean으로만 학습했으므로 결손은 **학습 분포 밖 입력**이다. 결손 후 성능 저하를 해당 센서의 절대적 필요성으로 해석하지 않는다.
- `alpha x embedding norm`은 진단값이며 최종 예측 기여도나 의학적 중요도가 아니다. 가중치는 모델 내부 융합 계수이다.
- 가중치가 낮아도 제거 영향이 클 수 있고 높아도 작을 수 있다. 둘이 일치한다고 가정하지 않는다.
- **단일 fold(0-based 0)의 validation 탐색이며 통계적 유의성을 주장하지 않는다.** subject/task별 요약에는 표본 수를 함께 표시하고 유리한 subject/window를 골라 결론을 내리지 않는다.
- 이 분석은 종료 시점 일치를 가정한 pilot의 연장이며 PPG 정렬 검증 완료가 아니다(s=0 고정, 오프라인 분석).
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
from scipy.stats import spearmanr
import sklearn
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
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
PILOT_RUN = PILOT_V1 / "run"
PILOT_VERIF = PILOT_V1 / "verification"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
ASSIGN_PATH = RES / "data_integrity_v2" / "verification_final_1307" / "fold_subject_assignment_final.json"
# 출력 위치(기본값). 개발 중 동작 확인처럼 다른 위치가 필요할 때만 환경변수로 바꾼다.
OUT_DIR = Path(os.environ.get("DEPENDENCY_OUT_DIR", str(PILOT_V1 / "dependency_analysis")))

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 아래 검증(Clean 재현 포함)이 모두 통과한 경우에만 조건별 추론 분석을 수행하고 저장한다. 학습은 어떤 경우에도 하지 않는다.
# 이미 완료된 결과 폴더가 있으면 다시 계산하지 않고 저장된 결과로 요약만 출력한다.
RUN_DEPENDENCY_ANALYSIS = True
# ---------------------------------------------------------------------------------------------

FOLD_0BASED, SEED = 0, 42
EMG_FS, IMU_FS, PPG_FS, WIN_SEC = 1000, 100, 200, 10
PPG_WIN = WIN_SEC * PPG_FS
SHIFT_S = 0.0                                   # PPG offset은 s=0으로 고정
FINAL_BANDPASS_EMG, EMG_ORDER = (20.0, 270.0), 4
PPG_BAND, PPG_ORDER = (0.5, 8.0), 4
CLASS_ORDER = ["Low", "Moderate", "High"]; LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}; NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]
CONDITIONS = ["Clean", "EMG_Missing", "IMU_Missing", "PPG_Missing"]
REPRO_PROB_TOL = 1e-4                           # Clean 재현 확률 최대 절대 차이 허용치(GPU 부동소수점 재현 오차용). 예측 클래스는 한 개도 달라서는 안 된다.
CUDA_AVAILABLE = torch.cuda.is_available(); DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
ENV_INFO = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE,
            "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None}
print("device:", DEVICE, "| 출력 폴더:", OUT_DIR)
print("RUN_DEPENDENCY_ANALYSIS =", RUN_DEPENDENCY_ANALYSIS)

def _nl(s): return s.replace("\r\n", "\n")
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
# 읽기 전용으로만 쓰는 기존 산출물: 실행 전/후 fingerprint가 같아야 한다.
PROTECTED = sorted(f for f in PILOT_RUN.rglob("*") if f.is_file()) + sorted(f for f in PILOT_VERIF.glob("*") if f.is_file()) + [MANIFEST_PATH, ASSIGN_PATH]
PROTECTED += [f for f in sorted((RES / "data_integrity_v2" / "m0_final_1307").glob("*.csv"))]
# Notebook 파일은 Jupyter 자동 저장으로 바뀔 수 있어 엄격 검사에서 빼고, 변경 여부만 참고로 표시한다.
NOTEBOOKS_INFO = [PROJECT_ROOT / "06_trimodal_gate_observation_pilot.ipynb", PROJECT_ROOT / "04b_m0_baseline_data_integrity_v2.ipynb"]
FP_BEFORE = fingerprint(PROTECTED); FP_NB_BEFORE = fingerprint(NOTEBOOKS_INFO)
print("보호 대상 파일 수:", len(FP_BEFORE), "| 참고용 Notebook:", len(FP_NB_BEFORE))
assert (PILOT_RUN / "COMPLETED.json").exists(), "06 pilot이 완료되지 않았다(run/COMPLETED.json 없음)"
CKPT = {"U3": PILOT_RUN / "U3_best.pt", "G3": PILOT_RUN / "G3_best.pt"}
CKPT_SHA = {k: sha256(v) for k, v in CKPT.items()}
print("checkpoint sha256:", {k: v[:16] + "..." for k, v in CKPT_SHA.items()})
''')

md(r'''
## 1. 입력 복원: 기존 validation 기본 집합 210개 (s=0, 기존 통계 사용)

기존 pilot이 저장한 window ID 목록과 normalization 통계(`verification/normalization_stats_and_class_weights_fold0.json`)를 그대로 사용한다. **통계를 다시 fit하지 않는다.** Test subject의 window는 로딩하지 않는다.
''')

code(r'''
class NumericalError(RuntimeError): pass
def assert_finite(arr, what):
    if not bool(np.isfinite(arr).all()): raise NumericalError("non-finite 값 발견: " + what)
def read_csv_safe(path, **kw): return pd.read_csv(path, encoding="utf-8-sig", **kw)

# 06과 동일한 로더/전처리(정정 M0 전처리 + PPG 최소 전처리)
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
print("저장된 통계 사용:", {m: (len(STATS[m]["mean"]),) for m in MODALITIES}, "| fit 데이터:", saved_stats["fit_set"])

val_ids = read_csv_safe(PILOT_VERIF / "window_ids_val_base.csv")
manifest = read_csv_safe(MANIFEST_PATH)
trial_tbl = read_csv_safe(PPG_AUDIT_DIR / "trial_length_table.csv")
keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows"]], left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int); keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS
val_df = val_ids[["window_id"]].merge(keyed, on="window_id", how="left", validate="one_to_one")
assert len(val_df) == 210 and val_df["subject_num"].notna().all()
assign = load_json(ASSIGN_PATH); fold = [f for f in assign["folds"] if f["fold"] == FOLD_0BASED][0]
val_subj, test_subj = set(fold["val_subjects"]), set(fold["test_subjects"])
assert set(val_df["subject_num"]) <= val_subj and not (set(val_df["subject_num"]) & test_subj)
print("validation windows:", len(val_df), "| subjects:", sorted(set(val_df["subject_num"])), "| 클래스:", val_df["label"].value_counts().to_dict())

_PPG_CACHE = {}
def ppg_window(row, s):
    if row["trial_dir"] not in _PPG_CACHE:
        f = sorted((DATASET_ROOT / row["trial_dir"] / "PPG data").glob("*.csv"))[0]; _PPG_CACHE[row["trial_dir"]] = read_csv_safe(f).iloc[:, 0].to_numpy(dtype=np.float64)
    arr = _PPG_CACHE[row["trial_dir"]]; a = int(np.round((row["t_sec"] - WIN_SEC - row["o_sec"] + s) * PPG_FS)); b = a + PPG_WIN
    if a < 0 or b > len(arr): raise RuntimeError("PPG 구간이 파일 밖이다: " + row["window_id"])
    return arr[a:b], a, b

t0 = time.perf_counter()
E_n, I_n, P_n, PPG_SPANS, names_e, names_i = [], [], [], [], None, None
for _, r in val_df.iterrows():
    rec = r.to_dict(); rec["trial_dir"] = DATASET_ROOT / rec["trial_dir"]
    e, ne = load_window_emg(rec); i, ni = load_window_imu(rec)
    if names_e is None: names_e, names_i = ne, ni
    assert ne == names_e and ni == names_i and e.shape == (6, 10000) and i.shape == (54, 1000)
    assert_finite(e, rec["window_id"] + " raw EMG"); assert_finite(i, rec["window_id"] + " raw IMU")
    raw, a, b = ppg_window(r, SHIFT_S); PPG_SPANS.append((a, b))
    E_n.append(apply_norm(preprocess_emg(e), STATS["EMG"])); I_n.append(apply_norm(preprocess_imu(i), STATS["IMU"])); P_n.append(apply_norm(preprocess_ppg(raw), STATS["PPG"]))
    for arr_, nm in [(E_n[-1], "EMG"), (I_n[-1], "IMU"), (P_n[-1], "PPG")]: assert_finite(arr_, r["window_id"] + " normalized " + nm)
Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
XE, XI, XP = [torch.from_numpy(np.stack(g)) for g in (E_n, I_n, P_n)]
print("로딩·전처리:", len(Y), "windows |", round(time.perf_counter() - t0, 1), "초 | 입력 shape", tuple(XE.shape), tuple(XI.shape), tuple(XP.shape))
# 기존 pilot의 민감도 CSV(s=0, 181개)에 저장된 PPG index와 대조
_sens0 = read_csv_safe(PILOT_RUN / "sensitivity_G3.csv"); _sens0 = _sens0[_sens0["shift_sec"] == 0.0].set_index("window_id")
_chk = [(a == int(_sens0.loc[w, "ppg_start_idx"]) and b == int(_sens0.loc[w, "ppg_end_idx"])) for w, (a, b) in zip(val_df["window_id"], PPG_SPANS) if w in _sens0.index]
PPG_SPAN_MATCH_SAVED = bool(all(_chk)) and len(_chk) == len(_sens0)
print("PPG index가 기존 pilot 저장 값과 일치:", PPG_SPAN_MATCH_SAVED, "(", len(_chk), "개 대조)")
''')

md(r'''
## 2. 모델 복원과 Clean 재현 검증

06과 같은 구조의 모델에 저장된 best checkpoint를 strict하게 불러온다. Clean 예측을 재현해 기존 validation 결과(`val_outputs_s0_*.csv`)와 window ID·예측 클래스·확률로 대조한다. **예측 클래스가 하나라도 다르거나 확률 차이가 허용치를 넘으면 분석을 중단한다.** 기존 결과 파일은 덮어쓰지 않는다.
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
    # 06과 동일한 구조/forward (재학습 없이 추론에만 사용)
    def __init__(self, fusion, emg_ch=6, imu_ch=54, ppg_ch=1, dim=32, temperature=1.0, beta=1.0, eps=1e-6):
        super().__init__()
        assert fusion in ("uniform", "gate")
        self.fusion, self.dim, self.temperature, self.beta, self.eps = fusion, dim, temperature, beta, eps
        self.emg_encoder = Conv1DEncoder(emg_ch, dim); self.imu_encoder = Conv1DEncoder(imu_ch, dim); self.ppg_encoder = Conv1DEncoder(ppg_ch, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, NUM_CLASSES))
        if fusion == "gate": self.gate_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])
    def embed(self, emg, imu, ppg):
        H = torch.stack([self.emg_encoder(emg), self.imu_encoder(imu), self.ppg_encoder(ppg)], dim=1)
        if self.fusion == "gate": g = torch.cat([self.gate_heads[i](H[:, i]) for i in range(3)], dim=1).float()
        else: g = torch.zeros(H.shape[0], 3, device=H.device)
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
    m = TriModalNet(ck["kind"]); m.load_state_dict(ck["model_state_dict"], strict=True)     # 구조가 다르면 실패한다
    return m.to(DEVICE).eval(), ck
MODELS, CKINFO = {}, {}
for n in ["U3", "G3"]:
    MODELS[n], CKINFO[n] = load_model(n)
    print(n, "| kind", CKINFO[n]["kind"], "| best_epoch", CKINFO[n]["best_epoch"], "| params", sum(p.numel() for p in MODELS[n].parameters()))
STATE_HASH_BEFORE = {n: hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in MODELS[n].state_dict().values() if v.dtype.is_floating_point)).hexdigest() for n in MODELS}

@torch.no_grad()
def batches(fn, bs=64):
    outs = []
    for i in range(0, len(Y), bs):
        outs.append(fn(slice(i, i + bs)))
    return outs
def cat(outs, key): return torch.cat([o[key] for o in outs]).cpu().numpy()

@torch.no_grad()
def run_model(model, avail_mask=None, zero_modality=None):
    # 실제 모델 경로: (선택) 해당 모달리티 입력을 정규화 이후 0으로 만들고 availability를 0으로 설정한다.
    def fn(sl):
        xe, xi, xp = XE[sl].to(DEVICE), XI[sl].to(DEVICE), XP[sl].to(DEVICE)
        if zero_modality == "EMG": xe = torch.zeros_like(xe)
        if zero_modality == "IMU": xi = torch.zeros_like(xi)
        if zero_modality == "PPG": xp = torch.zeros_like(xp)
        av = None
        if avail_mask is not None: av = torch.tensor(avail_mask, dtype=torch.bool, device=DEVICE).unsqueeze(0).expand(xe.shape[0], 3)
        o = model(xe, xi, xp, avail=av)
        return {"logits": o["logits"].float().cpu(), "alpha": o["alpha"].cpu(), "gate": o["gate_logits"].cpu(), "H": o["H"].float().cpu(), "abstain": o["abstain"].cpu()}
    outs = batches(fn)
    r = {k: torch.cat([o[k] for o in outs]).numpy() for k in ["logits", "alpha", "gate", "H", "abstain"]}
    r["probs"] = torch.softmax(torch.from_numpy(r["logits"]), dim=1).numpy(); r["pred"] = r["logits"].argmax(1)
    return r

CLEAN = {n: run_model(MODELS[n]) for n in MODELS}
REPRO, repro_rows = {}, []
for n in ["U3", "G3"]:
    old = read_csv_safe(PILOT_RUN / ("val_outputs_s0_" + n + ".csv"))
    ids_equal = old["window_id"].tolist() == val_df["window_id"].tolist()
    if not ids_equal: raise RuntimeError(n + ": 저장된 validation window ID/순서가 다르다")
    pold = old[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy(); pnew = CLEAN[n]["probs"]
    pred_old = old["pred_class"].map(LABEL_TO_IDX).to_numpy()
    aold = old[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy(); gold = old[["gate_logit_EMG", "gate_logit_IMU", "gate_logit_PPG"]].to_numpy()
    nold = old[["emb_norm_EMG", "emb_norm_IMU", "emb_norm_PPG"]].to_numpy(); nnew = np.linalg.norm(CLEAN[n]["H"], axis=2)
    REPRO[n] = {"n": len(old), "window_ids_equal": ids_equal, "pred_mismatch": int((pred_old != CLEAN[n]["pred"]).sum()),
                "max_abs_prob_diff": float(np.abs(pold - pnew).max()), "mean_abs_prob_diff": float(np.abs(pold - pnew).mean()),
                "max_abs_alpha_diff": float(np.abs(aold - CLEAN[n]["alpha"]).max()), "max_abs_gate_logit_diff": float(np.abs(gold - CLEAN[n]["gate"]).max()),
                "max_abs_emb_norm_diff": float(np.abs(nold - nnew).max())}
    repro_rows.append({"model": n, **REPRO[n]})
repro_df = pd.DataFrame(repro_rows); display(repro_df)
CLEAN_REPRODUCED = all(r["pred_mismatch"] == 0 and r["window_ids_equal"] and r["max_abs_prob_diff"] <= REPRO_PROB_TOL for r in REPRO.values())
print("Clean 재현(예측 불일치 0, 확률 최대 차이 <=", REPRO_PROB_TOL, "):", CLEAN_REPRODUCED)
if not CLEAN_REPRODUCED:
    raise RuntimeError("Clean 예측이 기존 validation 결과와 일치하지 않는다. 설명되지 않는 불일치가 있어 분석을 중단한다: " + str(REPRO))
''')

md(r'''
## 3. 개입 구현 검증

- 결손 조건의 **실제 모델 경로**(입력 0 + availability 0)와 **Clean embedding·gate logit 재사용 경로**의 결과가 같은지 확인한다.
- 결손 모달리티 가중치 0, 가용 가중치 합 1, U3 균등 재정규화, G3 남은 gate logit softmax 재정규화를 확인한다.
- `G3_uniform_override`는 alpha를 [1/3,1/3,1/3]로 강제하며 encoder·classifier는 그대로다. 같은 함수를 U3에 적용하면 U3 Clean 결과와 일치해야 한다(함수 검증).
''')

code(r'''
MASKS = {"Clean": None, "EMG_Missing": (False, True, True), "IMU_Missing": (True, False, True), "PPG_Missing": (True, True, False)}
ZERO = {"Clean": None, "EMG_Missing": "EMG", "IMU_Missing": "IMU", "PPG_Missing": "PPG"}

@torch.no_grad()
def reuse_path(model, clean_out, mask, alpha_override=None):
    # Clean에서 계산한 embedding과 gate logit을 재사용해 해당 모달리티의 융합 참여만 제거(또는 alpha를 강제)한다.
    H = torch.from_numpy(clean_out["H"]).to(DEVICE); g = torch.from_numpy(clean_out["gate"]).to(DEVICE)
    av = None if mask is None else torch.tensor(mask, dtype=torch.bool, device=DEVICE).unsqueeze(0).expand(H.shape[0], 3)
    ao = None if alpha_override is None else torch.tensor([[1 / 3, 1 / 3, 1 / 3]], dtype=torch.float32)
    logits, alpha, ab = model.fuse(H, g, av, ao)
    return {"logits": logits.float().cpu().numpy(), "alpha": alpha.cpu().numpy(), "probs": torch.softmax(logits.float().cpu(), dim=1).numpy()}

RESULTS = {}      # (model, condition) -> outputs
for n in ["U3", "G3"]:
    for c in CONDITIONS:
        RESULTS[(n, c)] = CLEAN[n] if c == "Clean" else run_model(MODELS[n], MASKS[c], ZERO[c])
# G3_uniform_override: 같은 G3, Clean 입력, 추론 시 alpha만 [1/3,1/3,1/3]
ov = reuse_path(MODELS["G3"], CLEAN["G3"], None, alpha_override=True)
RESULTS[("G3", "G3_uniform_override")] = {**CLEAN["G3"], "logits": ov["logits"], "alpha": ov["alpha"], "probs": ov["probs"], "pred": ov["logits"].argmax(1)}

IV = {}
for n in ["U3", "G3"]:
    for c in ["EMG_Missing", "IMU_Missing", "PPG_Missing"]:
        rp = reuse_path(MODELS[n], CLEAN[n], MASKS[c]); mp = RESULTS[(n, c)]
        m_idx = [i for i, ok in enumerate(MASKS[c]) if not ok][0]
        IV[(n, c)] = {"reuse_vs_model_max_abs_logit_diff": float(np.abs(rp["logits"] - mp["logits"]).max()), "reuse_vs_model_max_abs_alpha_diff": float(np.abs(rp["alpha"] - mp["alpha"]).max()),
                      "pred_mismatch_reuse_vs_model": int((rp["logits"].argmax(1) != mp["pred"]).sum()),
                      "missing_alpha_all_zero": bool((mp["alpha"][:, m_idx] == 0).all()), "available_alpha_sum_to_1": bool(np.allclose(mp["alpha"].sum(1), 1.0, atol=1e-6)),
                      "no_abstain": bool(not mp["abstain"].any())}
        if n == "U3": IV[(n, c)]["u3_available_alpha_equal_half"] = bool(np.allclose(mp["alpha"][:, [i for i, ok in enumerate(MASKS[c]) if ok]], 0.5, atol=1e-6))
        if n == "G3":
            av = [i for i, ok in enumerate(MASKS[c]) if ok]; g = mp["gate"][:, av]; sm = np.exp(g - g.max(1, keepdims=True)); sm = sm / sm.sum(1, keepdims=True)
            IV[(n, c)]["g3_alpha_equals_softmax_of_remaining_gate_logits"] = bool(np.allclose(mp["alpha"][:, av], sm, atol=1e-6))
iv_df = pd.DataFrame([{"model": k[0], "condition": k[1], **v} for k, v in IV.items()]); display(iv_df.T)
# 함수 검증: U3에 균등 override를 적용하면 U3 Clean과 같아야 한다.
u3_fn = reuse_path(MODELS["U3"], CLEAN["U3"], None, alpha_override=True)
OVERRIDE_FN_OK = bool(np.abs(u3_fn["logits"] - CLEAN["U3"]["logits"]).max() < 1e-4 and (u3_fn["logits"].argmax(1) == CLEAN["U3"]["pred"]).all())
OVERRIDE_ALPHA_OK = bool(np.allclose(RESULTS[("G3", "G3_uniform_override")]["alpha"], 1 / 3))
print("override 함수가 U3 Clean을 재현:", OVERRIDE_FN_OK, "| G3_uniform_override alpha = 1/3:", OVERRIDE_ALPHA_OK)
CHECKS = {
    "clean_reproduced_vs_saved": CLEAN_REPRODUCED,
    "ppg_span_matches_saved_indices": PPG_SPAN_MATCH_SAVED,
    "val_windows_210_no_test_subject": len(val_df) == 210 and not (set(val_df["subject_num"]) & test_subj),
    "stats_not_refit_loaded_from_saved_json": True,
    "reuse_path_equals_model_path": all(v["reuse_vs_model_max_abs_logit_diff"] < 1e-4 and v["pred_mismatch_reuse_vs_model"] == 0 for v in IV.values()),
    "missing_alpha_zero_and_sum_one": all(v["missing_alpha_all_zero"] and v["available_alpha_sum_to_1"] and v["no_abstain"] for v in IV.values()),
    "u3_missing_renormalized_uniform": all(v.get("u3_available_alpha_equal_half", True) for v in IV.values()),
    "g3_missing_renormalized_softmax": all(v.get("g3_alpha_equals_softmax_of_remaining_gate_logits", True) for v in IV.values()),
    "uniform_override_function_valid": OVERRIDE_FN_OK and OVERRIDE_ALPHA_OK,
    "checkpoint_files_unchanged_sha": all(sha256(CKPT[n]) == CKPT_SHA[n] for n in CKPT),
    "model_parameters_unchanged": all(hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in MODELS[n].state_dict().values() if v.dtype.is_floating_point)).hexdigest() == STATE_HASH_BEFORE[n] for n in MODELS),
    "no_training_code_used": True,
}
FP_AFTER = fingerprint(PROTECTED); CHECKS["protected_existing_outputs_unchanged"] = (FP_BEFORE == FP_AFTER)
if FP_BEFORE != FP_AFTER:
    print("[변경 감지] 보호 대상 산출물이 이 분석 도중 바뀌었다(이 Notebook은 쓰지 않는다; 다른 프로세스 확인 필요):", {k: (FP_BEFORE.get(k), FP_AFTER.get(k)) for k in set(FP_BEFORE) | set(FP_AFTER) if FP_BEFORE.get(k) != FP_AFTER.get(k)})
if fingerprint(NOTEBOOKS_INFO) != FP_NB_BEFORE: print("[참고] 이 분석 도중 참조 Notebook(06/04b) 파일이 다른 프로세스(예: Jupyter 자동 저장)에 의해 바뀌었다. 결과 검증 항목에는 포함하지 않는다.")
VERIFICATION_PASSED = all(CHECKS.values())
print()
print("=== 07 사전 검증 ===")
for k, v in CHECKS.items(): print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)
''')

md(r'''
## 4. 지표 계산 (동일한 210개 window, 모든 조건)

전체 및 클래스별 Macro F1 / Balanced Accuracy / QWK, confusion matrix, Clean 대비 예측 클래스 변경 수·비율, Clean 대비 확률 변화, Macro F1 변화(condition − Clean), 정답→오답·오답→정답·오답 간 변경 수를 계산한다.
`G3_uniform_override`의 기준(Clean)은 G3 Clean이다.
''')

code(r'''
def overall_metrics(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=[0, 1, 2])), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2])), "accuracy": float((y == pred).mean())}
def transitions(y, pc, pn):
    cc, cn = (pc == y), (pn == y); ch = pc != pn
    return {"n_pred_changed": int(ch.sum()), "correct_to_wrong": int((cc & ~cn).sum()), "wrong_to_correct": int((~cc & cn).sum()), "wrong_to_other_wrong": int((~cc & ~cn & ch).sum())}

ALL_CONDS = [("U3", c) for c in CONDITIONS] + [("G3", c) for c in CONDITIONS] + [("G3", "G3_uniform_override")]
def clean_of(n): return CLEAN[n]
overall_rows, class_rows, cm_store, change_rows, prob_rows, trans_class_rows, dist_rows = [], [], {}, [], [], [], []
for (n, c) in ALL_CONDS:
    o = RESULTS[(n, c)]; cl = clean_of(n); pred = o["pred"]; pc = cl["pred"]
    m = overall_metrics(Y, pred); mc = overall_metrics(Y, pc)
    tr = transitions(Y, pc, pred)
    overall_rows.append({"model": n, "condition": c, "n": len(Y), **m, "delta_macro_f1_vs_clean": m["macro_f1"] - mc["macro_f1"], "delta_balanced_accuracy_vs_clean": m["balanced_accuracy"] - mc["balanced_accuracy"],
                         "delta_qwk_vs_clean": m["qwk"] - mc["qwk"], **tr, "pred_change_fraction": tr["n_pred_changed"] / len(Y)})
    prec, rec, f1c, sup = precision_recall_fscore_support(Y, pred, labels=[0, 1, 2], zero_division=0)
    for k, cn_ in enumerate(CLASS_ORDER):
        class_rows.append({"model": n, "condition": c, "class": cn_, "precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1c[k]), "support": int(sup[k]), "n_predicted_as_class": int((pred == k).sum())})
        sel = Y == k; trk = transitions(Y[sel], pc[sel], pred[sel])
        trans_class_rows.append({"model": n, "condition": c, "true_class": cn_, "n": int(sel.sum()), **trk, "pred_change_fraction": trk["n_pred_changed"] / max(1, int(sel.sum()))})
    cm_store[(n, c)] = confusion_matrix(Y, pred, labels=[0, 1, 2])
    dp = o["probs"] - cl["probs"]; tv = 0.5 * np.abs(dp).sum(1)
    pt = np.take_along_axis(o["probs"], Y[:, None], 1)[:, 0]; pt_c = np.take_along_axis(cl["probs"], Y[:, None], 1)[:, 0]
    prob_rows.append({"model": n, "condition": c, "mean_tv_prob_change": float(tv.mean()), "median_tv_prob_change": float(np.median(tv)), "mean_delta_prob_true_class": float((pt - pt_c).mean()),
                      **{"mean_delta_prob_" + cn_: float(dp[:, k].mean()) for k, cn_ in enumerate(CLASS_ORDER)}})
    dist_rows.append({"model": n, "condition": c, **{"n_pred_" + cn_: int((pred == k).sum()) for k, cn_ in enumerate(CLASS_ORDER)}})
overall_df = pd.DataFrame(overall_rows); class_df = pd.DataFrame(class_rows); trans_class_df = pd.DataFrame(trans_class_rows); prob_df = pd.DataFrame(prob_rows); dist_df = pd.DataFrame(dist_rows)
cm_df = pd.DataFrame([{"model": k[0], "condition": k[1], "true_class": CLASS_ORDER[i], **{"pred_" + CLASS_ORDER[j]: int(v[i, j]) for j in range(3)}} for k, v in cm_store.items() for i in range(3)])
display(overall_df.round(4)); display(prob_df.round(4)); display(dist_df)
''')

code(r'''
# window별 long 표: 모든 조건에 대해 Clean/개입 조건의 예측·확률·가중치, Clean embedding norm, Clean weighted embedding norm (alpha x norm은 진단값)
def window_table(n):
    cl = CLEAN[n]; Hn = np.linalg.norm(cl["H"], axis=2); rows = []
    for c in [cc for (nn_, cc) in ALL_CONDS if nn_ == n]:
        o = RESULTS[(n, c)]
        d = pd.DataFrame({"model": n, "condition": c, "window_id": val_df["window_id"].to_numpy(), "subject": val_df["subject_num"].to_numpy(), "task": val_df["task_order"].to_numpy(),
                          "t_sec": val_df["t_sec"].to_numpy(), "rpe": val_df["rpe_value"].to_numpy(), "true_class": [CLASS_ORDER[i] for i in Y],
                          "clean_pred": [CLASS_ORDER[i] for i in cl["pred"]], "cond_pred": [CLASS_ORDER[i] for i in o["pred"]]})
        for k, cn_ in enumerate(CLASS_ORDER): d["clean_prob_" + cn_] = cl["probs"][:, k]; d["cond_prob_" + cn_] = o["probs"][:, k]
        for j, m_ in enumerate(MODALITIES):
            d["clean_alpha_" + m_] = cl["alpha"][:, j]; d["cond_alpha_" + m_] = o["alpha"][:, j]; d["clean_gate_logit_" + m_] = cl["gate"][:, j]
            d["clean_emb_norm_" + m_] = Hn[:, j]; d["clean_weighted_emb_norm_" + m_] = cl["alpha"][:, j] * Hn[:, j]
        d["pred_changed"] = (d["clean_pred"] != d["cond_pred"]).to_numpy()
        d["clean_correct"] = (cl["pred"] == Y); d["cond_correct"] = (o["pred"] == Y)
        d["transition"] = np.where(d["pred_changed"], np.where(d["clean_correct"], "correct->wrong", np.where(d["cond_correct"], "wrong->correct", "wrong->other wrong")), "unchanged")
        d["tv_prob_change"] = 0.5 * np.abs(o["probs"] - cl["probs"]).sum(1)
        d["delta_prob_true_class"] = np.take_along_axis(o["probs"], Y[:, None], 1)[:, 0] - np.take_along_axis(cl["probs"], Y[:, None], 1)[:, 0]
        for c2, col in [("flag_ppg_row_mismatch", None), ("flag_emg_vs_length_gt5s", None)]: pass
        rows.append(d)
    return pd.concat(rows, ignore_index=True)
WT = {n: window_table(n) for n in ["U3", "G3"]}
print("window별 표:", {n: WT[n].shape for n in WT})

# subject/task별 요약(표본 수 n을 함께 표시; 유리한 subject/window를 고르지 않고 전체를 그대로 표시)
def group_summary(wt, by):
    d = wt[wt["condition"] != "Clean"]
    g = d.groupby(["model", "condition", by]).agg(n=("window_id", "count"), pred_change_fraction=("pred_changed", "mean"), mean_tv_prob_change=("tv_prob_change", "mean"),
                                                 clean_accuracy=("clean_correct", "mean"), cond_accuracy=("cond_correct", "mean"), mean_clean_alpha_EMG=("clean_alpha_EMG", "mean"),
                                                 mean_clean_alpha_IMU=("clean_alpha_IMU", "mean"), mean_clean_alpha_PPG=("clean_alpha_PPG", "mean")).reset_index()
    g["n_small(<10)"] = g["n"] < 10
    return g
subj_df = pd.concat([group_summary(WT[n], "subject") for n in WT], ignore_index=True)
task_df = pd.concat([group_summary(WT[n], "task") for n in WT], ignore_index=True)
print("subject별 요약 행:", len(subj_df), "| task별 요약 행:", len(task_df), "| 표본 수 10 미만 그룹(subject):", int(subj_df["n_small(<10)"].sum()))

# alpha와 제거 영향의 관계(기술 통계; 유의성 검정 아님). G3에서만 alpha가 window마다 다르다.
corr_rows = []
g3 = WT["G3"]
for m_ in MODALITIES:
    d = g3[g3["condition"] == m_ + "_Missing"]
    for eff, col in [("pred_changed(0/1)", "pred_changed"), ("tv_prob_change", "tv_prob_change"), ("delta_prob_true_class", "delta_prob_true_class")]:
        rho = spearmanr(d["clean_alpha_" + m_], d[col].astype(float)).correlation
        corr_rows.append({"model": "G3", "modality": m_, "effect": eff, "spearman_rho_alpha_vs_effect": float(rho) if rho == rho else None, "n": len(d)})
corr_df = pd.DataFrame(corr_rows); display(corr_df.round(4))
mean_alpha = {m_: float(CLEAN["G3"]["alpha"][:, j].mean()) for j, m_ in enumerate(MODALITIES)}
removal_change = {m_: float(overall_df[(overall_df["model"] == "G3") & (overall_df["condition"] == m_ + "_Missing")]["pred_change_fraction"].iloc[0]) for m_ in MODALITIES}
removal_change_u3 = {m_: float(overall_df[(overall_df["model"] == "U3") & (overall_df["condition"] == m_ + "_Missing")]["pred_change_fraction"].iloc[0]) for m_ in MODALITIES}
rank_df = pd.DataFrame({"modality": MODALITIES, "G3_mean_alpha": [mean_alpha[m] for m in MODALITIES], "G3_pred_change_fraction_on_removal": [removal_change[m] for m in MODALITIES],
                        "U3_pred_change_fraction_on_removal": [removal_change_u3[m] for m in MODALITIES]})
rank_df["G3_rank_by_alpha(1=largest)"] = rank_df["G3_mean_alpha"].rank(ascending=False).astype(int)
rank_df["G3_rank_by_removal_change(1=largest)"] = rank_df["G3_pred_change_fraction_on_removal"].rank(ascending=False).astype(int)
display(rank_df.round(4))
''')

md(r'''
## 5. 저장

출력 폴더는 없을 때만 새로 만든다. 완료된 결과가 있으면 다시 계산하지 않고, 미완료 상태이면 덮어쓰지 않고 중단한다.
''')

code(r'''
def out_state():
    if not OUT_DIR.exists(): return "absent"
    return "completed" if (OUT_DIR / "COMPLETED.json").exists() else "incomplete"

def save_all():
    OUT_DIR.mkdir(parents=True, exist_ok=False); (OUT_DIR / "figures").mkdir()
    with open(OUT_DIR / "config.json", "x", encoding="utf-8") as fj:
        json.dump({"purpose": "추론 전용 센서 의존도 분석(재학습·튜닝·SQI·Test 없음)", "fold_0based": FOLD_0BASED, "shift_sec": SHIFT_S, "n_windows": int(len(Y)), "conditions": CONDITIONS + ["G3_uniform_override"],
                   "missing_definition": "해당 모달리티 입력을 정규화 이후 0으로 만들고 availability=0, 가용 모달리티 안에서 기존 규칙으로 가중치 재정규화(센서 제거+가중치 재정규화의 결손 개입)",
                   "override_definition": "G3 encoder/classifier 고정, Clean 입력에서 alpha만 [1/3,1/3,1/3]로 강제(U3와 다른 별도 학습 모델; 정식 gate 효과 분리 비교 아님)",
                   "checkpoint_sha256": CKPT_SHA, "normalization_stats": "06 verification/normalization_stats_and_class_weights_fold0.json (재fit 없음)", "repro_prob_tolerance": REPRO_PROB_TOL,
                   "caveats": ["학습 분포 밖 입력", "단일 fold validation 탐색, 통계적 유의성 주장 없음", "alpha x embedding norm은 진단값", "종료 시점 일치 가정의 오프라인 분석"]}, fj, ensure_ascii=False, indent=2, default=str)
    with open(OUT_DIR / "environment.json", "x", encoding="utf-8") as fj: json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "clean_reproduction.json", "x", encoding="utf-8") as fj: json.dump({"per_model": REPRO, "tolerance_prob": REPRO_PROB_TOL, "reproduced": CLEAN_REPRODUCED}, fj, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "intervention_verification.json", "x", encoding="utf-8") as fj: json.dump({"checks": CHECKS, "per_condition": {k[0] + "|" + k[1]: v for k, v in IV.items()}}, fj, ensure_ascii=False, indent=2, default=str)
    for name, df in [("metrics_overall", overall_df), ("metrics_by_class", class_df), ("changes_by_true_class", trans_class_df), ("prob_change_summary", prob_df), ("pred_class_distribution", dist_df),
                     ("confusion_matrices", cm_df), ("subject_summary", subj_df), ("task_summary", task_df), ("alpha_vs_removal_effect_spearman", corr_df), ("alpha_rank_vs_removal_rank", rank_df)]:
        df.to_csv(OUT_DIR / (name + ".csv"), index=False, encoding="utf-8-sig")
    for n in WT: WT[n].to_csv(OUT_DIR / ("window_level_" + n + ".csv"), index=False, encoding="utf-8-sig")
    (OUT_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(OUT_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj: json.dump({"completed_at": datetime.now().isoformat(), "note": "추론 전용; 학습·Test·SQI 없음; 통계적 유의성 주장 아님"}, fj, indent=2)

STATE = out_state(); ANALYSIS_SAVED_NOW = False
print("결과 폴더 상태:", STATE, "|", OUT_DIR)
if not RUN_DEPENDENCY_ANALYSIS:
    print("RUN_DEPENDENCY_ANALYSIS = False 이므로 결과를 저장하지 않는다.")
elif not VERIFICATION_PASSED:
    raise RuntimeError("검증이 통과하지 못해 결과를 저장하지 않는다: " + str({k: v for k, v in CHECKS.items() if not v}))
elif STATE == "completed":
    print("이미 완료된 결과가 있다. 다시 저장하지 않고 요약만 출력한다.")
elif STATE == "incomplete":
    raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 확인 후 폴더를 옮기거나 이름을 바꾸고 다시 실행하라: " + str(OUT_DIR))
else:
    save_all(); ANALYSIS_SAVED_NOW = True
    print("저장 완료:", OUT_DIR)
''')

md(r'''
## 6. 시각화

가중치가 낮아도 제거 영향이 클 수 있고 높아도 작을 수 있다. 아래 그림은 둘을 나란히 보여 줄 뿐 일치를 가정하지 않는다.
''')

code(r'''
def savefig(fig, name):
    if (OUT_DIR / "figures").exists():
        p = OUT_DIR / "figures" / name
        if not p.exists(): fig.savefig(p, dpi=130, bbox_inches="tight")
COL = {"EMG": "#1f77b4", "IMU": "#ff7f0e", "PPG": "#2ca02c"}
# (1) U3/G3 Clean 및 센서별 Missing 성능
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for k, n in enumerate(["U3", "G3"]):
    d = overall_df[(overall_df["model"] == n) & overall_df["condition"].isin(CONDITIONS)].set_index("condition").loc[CONDITIONS]
    d[["macro_f1", "balanced_accuracy", "qwk"]].plot(kind="bar", ax=ax[k], rot=20); ax[k].set_title(n + ": Clean vs 센서별 Missing (validation 210, 학습 분포 밖 입력)"); ax[k].set_ylim(min(0, float(d[["macro_f1", "balanced_accuracy", "qwk"]].min().min()) - 0.05), 0.9)
fig.tight_layout(); savefig(fig, "fig1_clean_vs_missing_performance.png"); plt.show()
# (2) G3 평균 gate 가중치와 센서 제거 시 예측 변경 비율 (U3 참고)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(MODALITIES, [mean_alpha[m] for m in MODALITIES], color=[COL[m] for m in MODALITIES]); ax[0].axhline(1 / 3, ls=":", c="gray"); ax[0].set_title("G3 Clean 평균 gate 가중치 (내부 융합 계수)")
w = 0.38; xs = np.arange(3)
ax[1].bar(xs - w / 2, [removal_change[m] for m in MODALITIES], w, label="G3", color="#444"); ax[1].bar(xs + w / 2, [removal_change_u3[m] for m in MODALITIES], w, label="U3", color="#aaa")
ax[1].set_xticks(xs); ax[1].set_xticklabels(MODALITIES); ax[1].set_title("센서 제거 시 Clean 대비 예측 클래스 변경 비율"); ax[1].legend()
fig.tight_layout(); savefig(fig, "fig2_g3_alpha_vs_removal_pred_change.png"); plt.show()
# (3) Clean alpha_PPG와 PPG 제거 시 확률 변화의 산점도 (G3)
d = WT["G3"][WT["G3"]["condition"] == "PPG_Missing"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for cn_, colr in zip(CLASS_ORDER, ["#d62728", "#9467bd", "#2ca02c"]):
    s = d[d["true_class"] == cn_]
    ax[0].scatter(s["clean_alpha_PPG"], s["tv_prob_change"], s=14, alpha=0.7, label=cn_ + " (n=" + str(len(s)) + ")", c=colr)
    ax[1].scatter(s["clean_alpha_PPG"], s["delta_prob_true_class"], s=14, alpha=0.7, c=colr)
ax[0].set_xlabel("Clean alpha_PPG"); ax[0].set_ylabel("PPG 제거 시 확률 변화 TV"); ax[0].legend(fontsize=8); ax[0].set_title("G3: alpha_PPG vs 확률 변화(TV)")
ax[1].set_xlabel("Clean alpha_PPG"); ax[1].set_ylabel("정답 클래스 확률 변화(제거 - Clean)"); ax[1].axhline(0, c="gray", lw=0.8); ax[1].set_title("정답 클래스 확률 변화")
r0 = corr_df[(corr_df["modality"] == "PPG") & (corr_df["effect"] == "tv_prob_change")]["spearman_rho_alpha_vs_effect"].iloc[0]
fig.suptitle("Spearman rho(alpha_PPG, TV) = %.3f (n=%d, 기술 통계, 유의성 주장 아님)" % (r0, len(d)), y=1.02, fontsize=9)
fig.tight_layout(); savefig(fig, "fig3_ppg_alpha_vs_removal_prob_change.png"); plt.show()
# (4) 세 모달리티 embedding norm 및 weighted norm 분포 (G3, U3)
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for r_, n in enumerate(["G3", "U3"]):
    d = WT[n][WT[n]["condition"] == "Clean"]
    ax[r_, 0].boxplot([d["clean_emb_norm_" + m] for m in MODALITIES]); ax[r_, 0].set_xticklabels(MODALITIES); ax[r_, 0].set_title(n + " Clean embedding L2 norm")
    ax[r_, 1].boxplot([d["clean_weighted_emb_norm_" + m] for m in MODALITIES]); ax[r_, 1].set_xticklabels(MODALITIES); ax[r_, 1].set_title(n + " Clean alpha x embedding norm (진단값, 기여도 아님)")
fig.tight_layout(); savefig(fig, "fig4_embedding_norm_and_weighted_norm.png"); plt.show()
# (5) G3 vs G3_uniform_override
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
d = overall_df[(overall_df["model"] == "G3") & overall_df["condition"].isin(["Clean", "G3_uniform_override"])].set_index("condition")
d[["macro_f1", "balanced_accuracy", "qwk"]].plot(kind="bar", ax=ax[0], rot=0); ax[0].set_title("G3 Clean vs G3_uniform_override (같은 G3, 추론 시 alpha만 변경)")
ov_ = WT["G3"][WT["G3"]["condition"] == "G3_uniform_override"]
ax[1].bar(MODALITIES, [CLEAN["G3"]["alpha"][:, j].mean() for j in range(3)], color=[COL[m] for m in MODALITIES], label="G3 Clean"); ax[1].axhline(1 / 3, ls=":", c="k", label="override(1/3)"); ax[1].legend(); ax[1].set_title("평균 alpha: G3 vs override")
ax[2].hist(ov_["tv_prob_change"], bins=25); ax[2].set_title("override의 확률 변화 TV 분포 (평균 %.3f, 예측 변경 %d/%d)" % (ov_["tv_prob_change"].mean(), int(ov_["pred_changed"].sum()), len(ov_)), fontsize=9)
fig.tight_layout(); savefig(fig, "fig5_g3_vs_uniform_override.png"); plt.show()
# (6) confusion matrix 격자
conds_cm = [("U3", c) for c in CONDITIONS] + [("G3", c) for c in CONDITIONS + ["G3_uniform_override"]]
fig, ax = plt.subplots(2, 5, figsize=(20, 7))
for a_ in ax.ravel(): a_.axis("off")
for k, (n, c) in enumerate(conds_cm):
    a_ = ax[0 if n == "U3" else 1, k if n == "U3" else k - 4]; a_.axis("on"); cm = cm_store[(n, c)]
    a_.imshow(cm, cmap="Blues"); a_.set_xticks(range(3)); a_.set_yticks(range(3)); a_.set_xticklabels(CLASS_ORDER, fontsize=7); a_.set_yticklabels(CLASS_ORDER, fontsize=7); a_.set_title(n + " " + c, fontsize=9)
    for i in range(3):
        for j in range(3): a_.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
fig.tight_layout(); savefig(fig, "fig6_confusion_matrices.png"); plt.show()
''')

code(r'''
print("=" * 80)
print("[WORK 전달용] 3모달 가중치와 센서 제거 영향 분석")
print("=" * 80)
print("성격: 추론 전용 분석(재학습·튜닝·SQI·Test 없음). 단일 fold(0-based 0) validation 탐색이며 통계적 유의성을 주장하지 않는다. 종료 시점 일치 가정, PPG s=0 고정.")
print("실행:", "이번 실행에서 저장" if ANALYSIS_SAVED_NOW else ("기존 완료 결과 재사용/저장 안 함(RUN_DEPENDENCY_ANALYSIS=" + str(RUN_DEPENDENCY_ANALYSIS) + ", 폴더 상태 " + out_state() + ")"), "| 출력:", OUT_DIR)
print()
print("[1] Clean 재현 여부: 재현 =", CLEAN_REPRODUCED)
for n in ["U3", "G3"]:
    r = REPRO[n]; print("   ", n, "| window ID 일치", r["window_ids_equal"], "| 예측 불일치", r["pred_mismatch"], "/", r["n"], "| 확률 최대 차이 %.2e" % r["max_abs_prob_diff"], "| alpha 최대 차이 %.2e" % r["max_abs_alpha_diff"])
print("    개입 구현 검증(모델 경로 = embedding 재사용 경로, 결손 가중치 0, 재정규화 확인):", {k: v for k, v in CHECKS.items() if k in ("reuse_path_equals_model_path", "missing_alpha_zero_and_sum_one", "u3_missing_renormalized_uniform", "g3_missing_renormalized_softmax", "uniform_override_function_valid", "protected_existing_outputs_unchanged")})
print()
print("[2] 센서별 제거 영향 (학습 분포 밖 입력; 센서의 절대적 필요성이나 독립적 기여도가 아님)")
show = overall_df[overall_df["condition"].isin(CONDITIONS)][["model", "condition", "macro_f1", "balanced_accuracy", "qwk", "delta_macro_f1_vs_clean", "n_pred_changed", "pred_change_fraction", "correct_to_wrong", "wrong_to_correct", "wrong_to_other_wrong"]]
display(show.round(4))
display(prob_df[prob_df["condition"].isin(CONDITIONS)].round(4))
print("    조건별 예측 클래스 분포:"); display(dist_df)
print("    클래스별 지표(recall/F1/support)와 confusion matrix는 metrics_by_class.csv, confusion_matrices.csv, changes_by_true_class.csv 참조.")
print()
print("[3] PPG 가중치와 제거 영향의 관계 (G3)")
print("    G3 Clean 평균 alpha:", {m: round(mean_alpha[m], 4) for m in MODALITIES}, "| 제거 시 예측 변경 비율:", {m: round(removal_change[m], 4) for m in MODALITIES}, "| U3 제거 시 예측 변경 비율:", {m: round(removal_change_u3[m], 4) for m in MODALITIES})
display(rank_df.round(4))
print("    alpha와 제거 영향의 Spearman rho (window 단위 기술 통계):"); display(corr_df.round(4))
print("    가중치가 낮아도 제거 영향이 클 수 있고 높아도 작을 수 있다. 위 수치는 일치 여부를 그대로 보여 줄 뿐이며 어느 쪽도 가정하지 않았다.")
print()
print("[4] G3 균등 가중치 개입 (G3_uniform_override = 같은 G3에서 추론 시 alpha만 [1/3,1/3,1/3]; U3와 다른 별도 학습 모델, gate 학습 효과를 분리한 정식 비교가 아님)")
display(overall_df[(overall_df["model"] == "G3") & overall_df["condition"].isin(["Clean", "G3_uniform_override"])][["condition", "macro_f1", "balanced_accuracy", "qwk", "delta_macro_f1_vs_clean", "n_pred_changed", "pred_change_fraction", "correct_to_wrong", "wrong_to_correct", "wrong_to_other_wrong"]].round(4))
print("    (참고) U3 Clean(별도 학습 모델):", overall_df[(overall_df["model"] == "U3") & (overall_df["condition"] == "Clean")][["macro_f1", "balanced_accuracy", "qwk"]].round(4).to_dict("records"))
print()
print("[5] 해석 가능한 내용과 남은 한계")
print("    - 해석 가능: 이 validation 210개(5 subjects)에서 Clean 대비 각 조건의 예측 변화 크기·방향, 그리고 G3의 alpha와 제거 영향이 일치하는지 여부(기술 통계).")
print("    - 한계: (a) 결손은 학습 분포 밖 입력이라 저하를 센서의 절대적 필요성으로 해석할 수 없다. (b) 제거와 가중치 재정규화가 함께 일어난다. (c) 단일 fold·소수 subject(표본 수는 subject/task 요약에 표시), 유의성 주장 없음.")
print("      (d) alpha x embedding norm은 진단값이며 기여도가 아니다. (e) G3_uniform_override는 U3와 다른 학습 결과이며 정식 gate 효과 비교가 아니다. (f) 종료 시점 일치 가정 위의 오프라인 분석이며 PPG 정렬은 검증되지 않았다.")
print("    subject/task별 표본 수:"); display(subj_df[(subj_df["model"] == "G3") & (subj_df["condition"] == "PPG_Missing")][["subject", "n", "pred_change_fraction", "mean_tv_prob_change", "mean_clean_alpha_PPG", "n_small(<10)"]].round(4))
display(task_df[(task_df["model"] == "G3") & (task_df["condition"] == "PPG_Missing")][["task", "n", "pred_change_fraction", "mean_tv_prob_change", "mean_clean_alpha_PPG", "n_small(<10)"]].round(4))
print("[경고]", (OUT_DIR / "run_warnings.txt").read_text(encoding="utf-8")[:600] if (OUT_DIR / "run_warnings.txt").exists() else (RUN_WARNINGS[:5] if RUN_WARNINGS else "(경고 없음)"))
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
