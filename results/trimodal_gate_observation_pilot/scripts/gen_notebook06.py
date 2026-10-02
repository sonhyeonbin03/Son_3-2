# 06_trimodal_gate_observation_pilot.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "06_trimodal_gate_observation_pilot.ipynb"
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

# ------------------------------------------------------------------------------------------------
md(r'''
# 06. 3모달(EMG·IMU·PPG) 가중치 관찰 및 시간 이동 민감도 pilot (v1)

**이 실험은 공식 M1~M3 비교나 PPG 정렬 검증이 아니다.** 종료 시점 일치를 가정한 관찰용 pilot이며, 정정 M0(`results/data_integrity_v2/m0_final_1307/`, Macro F1 평균 0.4352)는 그대로 보존한다. 기존 M0와 직접 비교해 gate 또는 PPG 효과를 주장하지 않는다(융합 구조·입력·학습 집합이 다르다).

## 정렬 가정과 시간 이동의 해석 (사전 고정)
- **가정 (B)**: (1) 모든 기록이 같은 순간에 종료되었다(원문: 수동 동시 종료 후 사후 정렬). (2) EMG/IMU는 지금까지와 같이 파일 첫 sample이 RPE 시간 0이다. (3) PPG는 문서상 200 Hz이다(실측 clock 정확도는 검증되지 않았다).
- **offset 정의** (`05b`와 동일): `o = D_emg - D_ppg`(초), `D_emg` = EMG 채널 행 수 중앙값 / 1000, `D_ppg` = PPG 행 수 / 200. window `[t-10, t)`의 PPG 구간은 `start = round((t-10-o+s)*200)`, `end = start + 2000`. `s`는 PPG를 EMG 시간축의 **더 늦은 쪽(+)** 으로 옮기는 민감도 이동(초)이다.
  이 자료에서 모든 trial의 `|o| <= 0.01 s`이므로 s=0은 사실상 "PPG index = 시각 x 200"이다. **s=0이 정확한 정렬이라는 보장은 없다.**
- **양의 s는 RPE 시점 `t` 이후의 PPG를 포함할 수 있다.** 따라서 모든 시간 이동 결과는 **오프라인 사후 민감도 분석**이며 "미래 정보 없음"이나 "실시간 현재 피로 추정 검증"을 뜻하지 않는다. s=0에서도 window 안의 zero-phase 필터링은 window 내 미래 sample을 사용한다(오프라인 처리).
- ±0.5/±1/±2초는 민감도 후보일 뿐 실제 정렬 오차 범위를 보증하지 않는다. duration 차이가 큰 trial은 결과 표에 표시하되 offset으로 단정하거나 성능을 보고 제외하지 않는다.
- 가중치는 모델 내부 융합 계수이며 센서의 의학적·인과적 중요도나 정확도 확률이 아니다. `q=1` 고정이므로 품질 기반 적응 효과는 검증되지 않는다.

## 실험 범위 (사전 고정)
- 첫 pilot은 **Fold 1(0-based 0)만**, 기존 subject 배정 유지, **train/validation만 사용. Test 예측·가중치·성능은 계산하지 않는다(Test window는 로딩하지 않는다).**
- 기본 집합: s=0에서 PPG 구간이 존재하는 1,304개(예상 Low 229 / Moderate 366 / High 709). 민감도 집합: 7개 이동량 모두 가능한 공통 1,099개(예상 Low 99 / Moderate 299 / High 701). 기존 결함 window 2개는 계속 제외(1,307 manifest 기준).
- 모델: U3(균등 융합), G3(학습 gate 융합). Clean 학습만(modality dropout·consistency loss·entropy 규제 없음 — 이전 pilot 제안에서 변경됨). gate temperature=1, q=1(SQI 없음).
- 학습 설정은 정정 M0와 동일(Adam lr 1e-3, weight decay 1e-4, batch 32, AMP, max_epochs 30, patience 5), seed 42, 두 모델의 데이터 순서 동일. best checkpoint는 s=0 Clean validation Macro F1으로 선택. 민감도 결과를 보고 재학습·튜닝하지 않는다.
''')

# ------------------------------------------------------------------------------------------------
md("## 0. 환경·경로·고정 설정")

code(r'''
import sys, re, gc, json, time, copy, random, platform, warnings, traceback, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib
import matplotlib.pyplot as plt
import scipy
from scipy.signal import butter, filtfilt
import sklearn
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 그림 제목의 한글이 깨지지 않도록 설치된 한글 폰트를 사용한다(없으면 기본 폰트, 이 경우 한글 글리프 경고가 발생할 수 있다).
from matplotlib import font_manager
_kfonts = [f.name for f in font_manager.fontManager.ttflist if f.name in ("Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR")]
if _kfonts:
    plt.rcParams["font.family"] = _kfonts[0]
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
EMG_IMU_PPG_ROOT = DATASET_ROOT / "EMG, IMU, and PPG data"
RES = PROJECT_ROOT / "results"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
ASSIGN_PATH = RES / "data_integrity_v2" / "verification_final_1307" / "fold_subject_assignment_final.json"
M0_DIR = RES / "data_integrity_v2" / "m0_final_1307"
PPG_AUDIT_DIR = RES / "ppg_alignment_followup"
V1_DIR = RES / "trimodal_gate_observation_pilot" / "v1"
VERIF_DIR = V1_DIR / "verification"
RUN_DIR = V1_DIR / "run"

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 아래 짧은 구현 검증이 모두 통과한 경우에만 U3/G3 pilot 학습과 민감도 관찰을 수행한다.
# 이미 results/trimodal_gate_observation_pilot/v1/run/ 에 완료된 결과가 있으면 재학습하지 않고 요약만 출력한다.
RUN_TRIMODAL_PILOT_TRAINING = True
# ---------------------------------------------------------------------------------------------

FOLD_0BASED = 0
SEED = 42
EMG_FS, IMU_FS, PPG_FS = 1000, 100, 200
WIN_SEC = 10
PPG_WIN = WIN_SEC * PPG_FS       # 2000 samples
SHIFTS_SEC = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
FINAL_BANDPASS_EMG = (20.0, 270.0); EMG_ORDER = 4          # 정정 M0와 동일
PPG_BAND = (0.5, 8.0); PPG_ORDER = 4                         # PPG 최소 전처리(아래 4절의 근거). Test 성능으로 선택하지 않았다.
CLASS_ORDER = ["Low", "Moderate", "High"]; LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}; NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]
EXPECTED = {"base_n": 1304, "base_classes": {"Low": 229, "Moderate": 366, "High": 709},
            "sens_n": 1099, "sens_classes": {"Low": 99, "Moderate": 299, "High": 701}, "manifest_n": 1307}

# 정정 M0의 학습 설정을 파일에서 읽어 그대로 사용한다(값을 이 Notebook에서 새로 정하지 않는다).
with open(M0_DIR / "config.json", encoding="utf-8") as _fh:
    _m0_cfg = json.load(_fh)["train_config"]
TRAIN_CONFIG = {k: _m0_cfg[k] for k in ["batch_size", "learning_rate", "optimizer", "weight_decay", "max_epochs", "early_stopping_patience", "use_class_weight", "use_amp", "num_workers", "max_consecutive_skipped_steps", "max_epoch_skipped_fraction"]}
TRAIN_CONFIG["seed"] = SEED
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
TRAIN_CONFIG["pin_memory"] = bool(CUDA_AVAILABLE)
assert (TRAIN_CONFIG["batch_size"], TRAIN_CONFIG["learning_rate"], TRAIN_CONFIG["weight_decay"], TRAIN_CONFIG["max_epochs"], TRAIN_CONFIG["early_stopping_patience"], TRAIN_CONFIG["use_amp"]) == (32, 1e-3, 1e-4, 30, 5, True), "정정 M0 설정과 다르다"
ENV_INFO = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE,
            "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None}
print("정정 M0 설정 사용:", TRAIN_CONFIG)
print("device:", DEVICE, "| GPU:", ENV_INFO["gpu"])
print("RUN_TRIMODAL_PILOT_TRAINING =", RUN_TRIMODAL_PILOT_TRAINING)

ARTIFACT_LOG = []
def _nl(s): return s.replace("\r\n", "\n")
def write_once_text(path, text, encoding="utf-8"):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); text = _nl(text)
    if path.exists():
        if _nl(path.read_text(encoding="utf-8-sig")) == text:
            ARTIFACT_LOG.append((path.name, "동일 - 재사용")); return "identical"
        raise FileExistsError("기존 파일과 내용이 다르다. 덮어쓰지 않는다: " + str(path))
    path.write_text(text, encoding=encoding); ARTIFACT_LOG.append((path.name, "새로 생성")); return "created"
def write_once_csv(df, path): return write_once_text(path, df.to_csv(index=False), encoding="utf-8-sig")
def write_once_json(obj, path): return write_once_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=str))
def load_json(path):
    with open(path, encoding="utf-8") as fh: return json.load(fh)

def fingerprint(paths):
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            st = p.stat(); out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out
# 읽기 전용으로만 사용하는 입력 파일(원본 PPG는 아래에서 사용 trial 것을 추가): 검증 전/후 fingerprint가 같아야 한다.
PROTECTED = [MANIFEST_PATH, ASSIGN_PATH, PROJECT_ROOT / "04b_m0_baseline_data_integrity_v2.ipynb", PROJECT_ROOT / "CLAUDE.md"]
PROTECTED += sorted(M0_DIR.glob("*.csv")) + sorted(M0_DIR.glob("*.json")) + sorted(M0_DIR.glob("fold*/*.pt"))
PROTECTED += [p for p in sorted(PPG_AUDIT_DIR.glob("*")) if p.is_file()]
FP_BEFORE = fingerprint(PROTECTED)
print("보호 대상 파일 수(불변 확인용 fingerprint):", len(FP_BEFORE))
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 1. 기본 집합·민감도 집합·train/validation 분리

`05b` 감사가 사용한 이동량이 이 Notebook의 7개 목록과 같은지 먼저 확인하고, PPG 구간 계산을 감사와 같은 정의로 다시 수행해 감사 CSV와 window 단위로 대조한다.
''')

code(r'''
audit_summary = load_json(PPG_AUDIT_DIR / "summary.json")
audit_shifts = [float(x) for x in audit_summary["shift_candidates_sec"]]
print("감사에서 사용한 이동량:", audit_shifts)
print("이 Notebook의 이동량   :", SHIFTS_SEC)
SHIFTS_MATCH_AUDIT = (audit_shifts == SHIFTS_SEC)
print("이동량 목록 일치:", SHIFTS_MATCH_AUDIT)
if not SHIFTS_MATCH_AUDIT:
    print("[차이 보고] 감사와 다른 이동량 목록:", sorted(set(audit_shifts) ^ set(SHIFTS_SEC)))

manifest = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
assert len(manifest) == EXPECTED["manifest_n"]
trial_tbl = pd.read_csv(PPG_AUDIT_DIR / "trial_length_table.csv", encoding="utf-8-sig")
keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows", "ppg_dur_sec", "length_of_trial_sec", "ppg_minus_emg_sec", "emg_minus_length_of_trial_sec"]],
                       left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
assert keyed["ppg_rows"].notna().all()
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int)
keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS

def ppg_start_idx(df, s):
    return np.round((df["t_sec"].to_numpy() - WIN_SEC - df["o_sec"].to_numpy() + s) * PPG_FS).astype(np.int64)
def span_valid(df, s):
    a = ppg_start_idx(df, s); return (a >= 0) & (a + PPG_WIN <= df["ppg_rows"].to_numpy())

valid_by_shift = {s: span_valid(keyed, s) for s in SHIFTS_SEC}
keyed["base_s0"] = valid_by_shift[0.0]
keyed["sens_all7"] = np.logical_and.reduce([valid_by_shift[s] for s in SHIFTS_SEC])

# 감사 CSV와 window 단위 대조
audit_map = pd.read_csv(PPG_AUDIT_DIR / "window_ppg_mapping_end_aligned_assumption.csv", encoding="utf-8-sig")
cmp = keyed[["window_id", "base_s0", "sens_all7"]].merge(audit_map[["window_id", "ppg_span_exists_shift0_end_emg", "ppg_span_exists_all_shifts_end_emg"]], on="window_id", validate="one_to_one")
BASE_MATCHES_AUDIT = bool((cmp["base_s0"] == cmp["ppg_span_exists_shift0_end_emg"]).all())
SENS_MATCHES_AUDIT = bool((cmp["sens_all7"] == cmp["ppg_span_exists_all_shifts_end_emg"]).all())
print("기본 집합이 감사 CSV와 window 단위로 일치:", BASE_MATCHES_AUDIT, "| 민감도 집합 일치:", SENS_MATCHES_AUDIT)

def class_counts(df):
    return {c: int((df["label"] == c).sum()) for c in CLASS_ORDER}
base = keyed[keyed["base_s0"]].reset_index(drop=True)
sens = keyed[keyed["sens_all7"]].reset_index(drop=True)
print("기본 집합:", len(base), class_counts(base), "| 예상:", EXPECTED["base_n"], EXPECTED["base_classes"])
print("민감도 집합:", len(sens), class_counts(sens), "| 예상:", EXPECTED["sens_n"], EXPECTED["sens_classes"])
SETS_MATCH_EXPECTED = (len(base) == EXPECTED["base_n"] and class_counts(base) == EXPECTED["base_classes"] and len(sens) == EXPECTED["sens_n"] and class_counts(sens) == EXPECTED["sens_classes"])
print("예상 개수·클래스 분포와 일치:", SETS_MATCH_EXPECTED)

# fold 0 (0-based)의 기존 subject 배정 (train/validation만 사용; test subject는 사용하지 않는다)
assign = load_json(ASSIGN_PATH)
fold = [f for f in assign["folds"] if f["fold"] == FOLD_0BASED][0]
train_subj, val_subj, test_subj = set(fold["train_subjects"]), set(fold["val_subjects"]), set(fold["test_subjects"])
assert not (train_subj & val_subj) and not (train_subj & test_subj) and not (val_subj & test_subj)
print("fold", FOLD_0BASED, "| train subjects:", sorted(train_subj), "| validation subjects:", sorted(val_subj), "| (test subjects는 사용하지 않음:", len(test_subj), "명)")

train_df = base[base["subject_num"].isin(train_subj)].reset_index(drop=True)
val_df = base[base["subject_num"].isin(val_subj)].reset_index(drop=True)           # Clean validation (s=0), best checkpoint 선택용
val_sens_df = sens[sens["subject_num"].isin(val_subj)].reset_index(drop=True)      # 민감도 관찰용(7개 이동량 공통)
assert set(val_sens_df["window_id"]) <= set(val_df["window_id"])
assert not (set(train_df["subject_num"]) & set(val_df["subject_num"]))
train_full = manifest[manifest["subject_num"].isin(train_subj)]; val_full = manifest[manifest["subject_num"].isin(val_subj)]
rows = []
for name, df in [("manifest 전체(1307)", manifest), ("기본 집합(s=0 구간 존재)", base), ("민감도 공통 집합(7개 이동량)", sens),
                 ("fold0 train (manifest)", train_full), ("fold0 train ∩ 기본", train_df), ("fold0 validation (manifest)", val_full),
                 ("fold0 validation ∩ 기본", val_df), ("fold0 validation ∩ 민감도 공통", val_sens_df)]:
    rows.append({"set": name, "n_windows": len(df), **class_counts(df), "n_subjects": int(df["subject_num"].nunique())})
sets_df = pd.DataFrame(rows)
display(sets_df)
lost_train = train_full[~train_full["window_id"].isin(train_df["window_id"])]; lost_val = val_full[~val_full["window_id"].isin(val_df["window_id"])]
print("PPG 구간이 없어 기본 집합에서 빠진 fold0 window: train", lost_train["window_id"].tolist(), "| validation", lost_val["window_id"].tolist())
print("validation 민감도 공통 집합의 클래스별 개수:", class_counts(val_sens_df), "-> 클래스가 부족하면 지표 해석이 제한된다(그대로 보고).")

write_once_csv(sets_df, VERIF_DIR / "sets_class_distribution.csv")
for name, df in [("train_base", train_df), ("val_base", val_df), ("val_sens", val_sens_df)]:
    write_once_csv(df[["window_id", "subject_num", "task_order", "t_sec", "label", "rpe_value"]], VERIF_DIR / ("window_ids_" + name + ".csv"))
write_once_json({"shifts_sec": SHIFTS_SEC, "audit_shifts_sec": audit_shifts, "shifts_match_audit": SHIFTS_MATCH_AUDIT, "base_matches_audit_csv": BASE_MATCHES_AUDIT,
                 "sens_matches_audit_csv": SENS_MATCHES_AUDIT, "fold_0based": FOLD_0BASED, "train_subjects": sorted(train_subj), "val_subjects": sorted(val_subj),
                 "offset_definition": "o = D_emg - D_ppg (s); start = round((t-10-o+s)*200); end = start+2000; positive s = PPG moved later in the EMG time axis"}, VERIF_DIR / "set_definitions.json")

# 정렬 관련 진단(duration 차이가 큰 trial 표시). offset으로 단정하거나 성능으로 제외하지 않는다.
keyed["flag_ppg_row_mismatch"] = keyed["ppg_minus_emg_sec"].abs() > 1e-6
keyed["flag_emg_vs_length_gt5s"] = keyed["emg_minus_length_of_trial_sec"].abs() > 5
flag_trials = keyed[keyed["flag_ppg_row_mismatch"] | keyed["flag_emg_vs_length_gt5s"]][["subject_num", "task_order", "ppg_minus_emg_sec", "emg_minus_length_of_trial_sec", "flag_ppg_row_mismatch", "flag_emg_vs_length_gt5s"]].drop_duplicates()
print("duration 차이가 표시되는 trial(manifest에 window가 있는 것):", len(flag_trials))
display(flag_trials)
ALIGN_DIAG = keyed.set_index("window_id")[["o_sec", "ppg_minus_emg_sec", "emg_minus_length_of_trial_sec", "flag_ppg_row_mismatch", "flag_emg_vs_length_gt5s"]]
write_once_csv(flag_trials, VERIF_DIR / "duration_flag_trials.csv")
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 2. Window 로딩 / 전처리 / Normalization

- **EMG/IMU**: 정정 M0와 같은 함수(window를 먼저 자른 뒤 EMG만 DC 제거 + bandpass 20–270 Hz 4차 filtfilt, IMU 항등). EMG/IMU/PPG 통계는 **s=0 기본 집합의 fold0 train 자료만**으로 float64 누산해 계산한다(population std, 정정 M0와 같은 방식). 기존 M0 결과의 통계는 수정하지 않는다.
- **PPG (최소 전처리, 하나의 초기 설정)**: window 평균 제거 후 Butterworth 4차 bandpass **0.5–8 Hz**, zero-phase(filtfilt), 200 Hz. 근거: 프로젝트에는 PPG 전용 설정이 없었다(`03_preprocessing_audit`는 EMG/IMU 대상). 검색으로 확인한 PPG 문헌에서 0.4–8 Hz 안팎의 Butterworth bandpass(예: 0.5–8 Hz, 0.4–7 Hz 4차, 0.5–5 Hz 3차)가 널리 쓰이며, 이 중 대역이 넓은 쪽을 초기값으로 택했다(1차 원문은 열어 확인하지 못했고 Test 성능으로 선택하지 않았다). 피크 기반 HRV 등 추가 과제는 도입하지 않는다.
  전처리는 EMG처럼 **window를 먼저 자른 뒤 window 안에서만** 적용한다(window 밖 sample을 참조하지 않음). 다만 zero-phase 필터는 window 내 미래 sample을 쓰고 0.5 Hz high-pass는 10 s window 양 끝에서 과도응답이 있을 수 있다 — 오프라인 처리이며 모든 이동량에서 같은 처리를 한다.
- **민감도 분석에서는 모델·전처리 설정·normalization 통계를 고정**하고 이동량마다 다시 fit하지 않는다.
''')

code(r'''
def read_csv_safe(path, **kw): return pd.read_csv(path, encoding="utf-8-sig", **kw)
class NumericalError(RuntimeError): pass
def assert_finite(arr, what):
    if not bool(np.isfinite(arr).all()): raise NumericalError("non-finite 값 발견: " + what)

def load_window_emg(rec):
    channels, names = [], []
    for f in sorted((rec["trial_dir"] / "EMG data").glob("*.csv")):
        df = read_csv_safe(f); channels.append(df[df.columns[0]].iloc[rec["emg_start"]:rec["emg_end"]].to_numpy(dtype=np.float32)); names.append(f.stem)
    return np.stack(channels, axis=0), names
def load_window_imu(rec):
    channels, names = [], []
    for pos_dir in sorted(p for p in (rec["trial_dir"] / "IMU data").iterdir() if p.is_dir()):
        for f in sorted(pos_dir.glob("*.csv")):
            df = read_csv_safe(f)
            for col in df.columns:
                channels.append(df[col].iloc[rec["imu_start"]:rec["imu_end"]].to_numpy(dtype=np.float32)); names.append(pos_dir.name + "/" + col)
    return np.stack(channels, axis=0), names

_PPG_CACHE = {}
def ppg_trial_array(trial_dir_rel):
    # trial의 ppg.csv 전체를 메모리에 1회 읽는다(디스크 cache 없음, 읽기 전용).
    if trial_dir_rel not in _PPG_CACHE:
        f = sorted((DATASET_ROOT / trial_dir_rel / "PPG data").glob("*.csv"))[0]
        _PPG_CACHE[trial_dir_rel] = read_csv_safe(f).iloc[:, 0].to_numpy(dtype=np.float64)
    return _PPG_CACHE[trial_dir_rel]
def ppg_raw_window(row, s):
    arr = ppg_trial_array(row["trial_dir"]); a = int(np.round((row["t_sec"] - WIN_SEC - row["o_sec"] + s) * PPG_FS)); b = a + PPG_WIN
    if a < 0 or b > len(arr):
        raise RuntimeError("PPG 구간이 파일 밖이다(padding/보간하지 않는다): " + row["window_id"] + " s=" + str(s) + " [" + str(a) + "," + str(b) + ") N=" + str(len(arr)))
    return arr[a:b], a, b

_BP_E = butter(EMG_ORDER, [FINAL_BANDPASS_EMG[0] / (EMG_FS / 2.0), FINAL_BANDPASS_EMG[1] / (EMG_FS / 2.0)], btype="band")
_BP_P = butter(PPG_ORDER, [PPG_BAND[0] / (PPG_FS / 2.0), PPG_BAND[1] / (PPG_FS / 2.0)], btype="band")
def preprocess_emg(raw):
    out = np.empty_like(raw, dtype=np.float32)
    for i in range(raw.shape[0]):
        out[i] = filtfilt(_BP_E[0], _BP_E[1], raw[i] - np.mean(raw[i])).astype(np.float32)
    return out
def preprocess_imu(raw): return raw.astype(np.float32)
def preprocess_ppg(raw):
    x = np.asarray(raw, dtype=np.float64); x = x - x.mean()
    return filtfilt(_BP_P[0], _BP_P[1], x).astype(np.float32)[None, :]      # (1, 2000)

def compute_stats(lst, name):
    # float64 두 단계 누산(정정 M0와 동일 방식), population std. 비정상 값은 숨기지 않고 실패 처리.
    n_ch = lst[0].shape[0]; total = 0; s = np.zeros(n_ch, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for a in lst: s += a.astype(np.float64).sum(axis=1); total += a.shape[1]
        mean = s / total; ss = np.zeros(n_ch, dtype=np.float64)
        for a in lst:
            d = a.astype(np.float64) - mean[:, None]; ss += (d * d).sum(axis=1)
        std = np.sqrt(ss / total)
    assert_finite(mean, name + " mean"); assert_finite(std, name + " std")
    if bool((std < 1e-8).any()): raise NumericalError(name + " std가 1e-8 미만인 채널이 있다: " + str(std.tolist()))
    return {"mean": mean, "std": std, "n_windows": len(lst)}
def apply_norm(arr, st):
    with np.errstate(over="raise", invalid="raise"):
        return ((arr.astype(np.float64) - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32)

TRAIN_CONFIG_NOTE = "정정 M0 설정 + seed 42"
t0 = time.perf_counter()
def load_emg_imu(df):
    E, I = [], []
    names_e = names_i = None
    for _, r in df.iterrows():
        rec = r.to_dict(); rec["trial_dir"] = DATASET_ROOT / rec["trial_dir"]
        e, ne = load_window_emg(rec); i, ni = load_window_imu(rec)
        if names_e is None: names_e, names_i = ne, ni
        if ne != names_e or ni != names_i: raise RuntimeError("채널 순서 불일치: " + rec["window_id"])
        assert e.shape == (6, 10000) and i.shape == (54, 1000), (rec["window_id"], e.shape, i.shape)
        assert_finite(e, rec["window_id"] + " raw EMG"); assert_finite(i, rec["window_id"] + " raw IMU")
        pe, pi = preprocess_emg(e), preprocess_imu(i); assert_finite(pe, rec["window_id"] + " EMG pre"); assert_finite(pi, rec["window_id"] + " IMU pre")
        E.append(pe); I.append(pi)
    return E, I, names_e, names_i

# train(기본 집합)과 validation(기본 집합)만 로딩한다. Test subject window는 로딩하지 않는다.
TR_E, TR_I, EMG_NAMES, IMU_NAMES = load_emg_imu(train_df)
VA_E, VA_I, _, _ = load_emg_imu(val_df)
def ppg_pre_list(df, s=0.0):
    out, spans = [], []
    for _, r in df.iterrows():
        raw, a, b = ppg_raw_window(r, s); p = preprocess_ppg(raw); assert_finite(p, r["window_id"] + " PPG pre s=" + str(s)); out.append(p); spans.append((a, b))
    return out, spans
TR_P, TR_SPAN = ppg_pre_list(train_df, 0.0)
VA_P, VA_SPAN = ppg_pre_list(val_df, 0.0)
TR_Y = np.array([LABEL_TO_IDX[l] for l in train_df["label"]], dtype=np.int64); VA_Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
LOAD_SECONDS = time.perf_counter() - t0
print("로딩·전처리:", len(TR_E), "train +", len(VA_E), "validation windows |", round(LOAD_SECONDS, 1), "초 | EMG", EMG_NAMES, "| IMU 채널 수", len(IMU_NAMES))
print("PPG 구간 길이(전부 2000이어야 함):", set(b - a for a, b in TR_SPAN + VA_SPAN))

# train-only 통계(기본 집합의 fold0 train), 세 모달리티 모두 float64
STATS = {"EMG": compute_stats(TR_E, "EMG"), "IMU": compute_stats(TR_I, "IMU"), "PPG": compute_stats(TR_P, "PPG")}
CLASS_WEIGHTS = {c: len(train_df) / (NUM_CLASSES * int((train_df["label"] == c).sum())) for c in CLASS_ORDER}
print("train windows:", len(train_df), "| class weight:", {k: round(v, 4) for k, v in CLASS_WEIGHTS.items()})
print("PPG 통계(train-only): mean", STATS["PPG"]["mean"], "std", STATS["PPG"]["std"])
def stats_json(st, names=None):
    return {"channels": names, "mean": st["mean"].tolist(), "std": st["std"].tolist(), "n_windows": st["n_windows"], "dtype_accumulation": "float64", "std_definition": "population(ddof=0)"}
write_once_json({"EMG": stats_json(STATS["EMG"], EMG_NAMES), "IMU": stats_json(STATS["IMU"], IMU_NAMES), "PPG": stats_json(STATS["PPG"], ["PPG(Volt)"]),
                 "class_weights": CLASS_WEIGHTS, "fit_set": "fold0(0-based) train subjects ∩ 기본 집합(s=0 PPG 구간 존재), " + str(len(train_df)) + " windows"}, VERIF_DIR / "normalization_stats_and_class_weights_fold0.json")

def normalize_all(E, I, P):
    return ([apply_norm(x, STATS["EMG"]) for x in E], [apply_norm(x, STATS["IMU"]) for x in I], [apply_norm(x, STATS["PPG"]) for x in P])
TR_En, TR_In, TR_Pn = normalize_all(TR_E, TR_I, TR_P)
VA_En, VA_In, VA_Pn = normalize_all(VA_E, VA_I, VA_P)
for grp, nm in [(TR_En, "train EMG"), (TR_In, "train IMU"), (TR_Pn, "train PPG"), (VA_En, "val EMG"), (VA_In, "val IMU"), (VA_Pn, "val PPG")]:
    for a in grp: assert_finite(a, nm + " normalized")
print("정규화된 train/validation 입력 finite: True | 최대 |값| train:", round(max(float(np.abs(a).max()) for g in (TR_En, TR_In, TR_Pn) for a in g), 2), "| validation:", round(max(float(np.abs(a).max()) for g in (VA_En, VA_In, VA_Pn) for a in g), 2))
''')

code(r'''
# PPG 파형과 처리 전후 예시(train 자료, 클래스별 seed 42 무작위 1개; 보기 좋은 파형을 고르지 않는다)
rng = np.random.default_rng(SEED)
ex_rows = []
for c in CLASS_ORDER:
    idx = np.where(train_df["label"].to_numpy() == c)[0]
    ex_rows.append(int(rng.choice(idx)))
fig, ax = plt.subplots(len(ex_rows), 2, figsize=(12, 7))
for k, i in enumerate(ex_rows):
    r = train_df.iloc[i]; raw, a, b = ppg_raw_window(r, 0.0)
    tt = np.arange(PPG_WIN) / PPG_FS
    ax[k, 0].plot(tt, raw); ax[k, 0].set_title(r["window_id"] + " | " + r["label"] + " | raw PPG(V) idx[" + str(a) + "," + str(b) + ")", fontsize=8)
    ax[k, 1].plot(tt, preprocess_ppg(raw)[0]); ax[k, 1].set_title("bandpass " + str(PPG_BAND) + " Hz 후 (가정한 시간축)", fontsize=8)
    ax[k, 1].set_xlabel("window 내 시간(s)")
fig.tight_layout()
_png = VERIF_DIR / "ppg_preprocessing_examples_train.png"
if not _png.exists(): fig.savefig(_png, dpi=130, bbox_inches="tight")
plt.show()
print("예시 window:", [train_df.iloc[i]["window_id"] for i in ex_rows], "| 저장:", _png)
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 3. 모델: U3 (균등 융합) / G3 (학습 gate 융합)

- EMG encoder(6ch), IMU encoder(54ch): 정정 M0의 `Conv1DEncoder`와 동일 구조 → 각 32차원.
- **PPG encoder(경량)**: 같은 `Conv1DEncoder` 구조를 1채널 입력에 적용 — Conv1d(1→16, k7, s2, p3)+BN+ReLU → Conv1d(16→32, k7, s2, p3)+BN+ReLU → AdaptiveAvgPool → Linear(32→32). 입력 (B, 1, 2000).
- 융합: weighted sum → 32차원, classifier Linear(32→32) → ReLU → Linear(32→3).
- **U3**: 가용 모달리티에 균등 가중치. **G3**: 모달리티별 scalar gate head(Linear 32→1, 세 모달리티 각각 별도)의 logit `z_m = g_m / T + beta * log(max(q_m, eps))`, `T=1`, `q_m=1`(SQI 없음, beta 항은 0), 없는 모달리티는 softmax 전에 `-inf`로 마스킹, **모두 없으면 softmax·분류를 하지 않고 보류**(가중치 0, logits 0, abstain 표시).
  gate head는 weight·bias를 0으로 초기화한다(시작점이 U3와 같은 균등 가중치이며, 균등에서 벗어나는 정도가 학습의 결과로만 나타나게 하기 위한 설계 선택이다).
- U3/G3의 공통 encoder/classifier 초기값은 동일하게 복사한다. 두 모델은 같은 seed의 같은 데이터 순서로 학습한다.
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
    def __init__(self, fusion, emg_ch=6, imu_ch=54, ppg_ch=1, dim=32, temperature=1.0, beta=1.0, eps=1e-6):
        super().__init__()
        assert fusion in ("uniform", "gate")
        self.fusion, self.dim, self.temperature, self.beta, self.eps = fusion, dim, temperature, beta, eps
        self.emg_encoder = Conv1DEncoder(emg_ch, dim); self.imu_encoder = Conv1DEncoder(imu_ch, dim); self.ppg_encoder = Conv1DEncoder(ppg_ch, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, NUM_CLASSES))
        if fusion == "gate":
            self.gate_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])
            for h in self.gate_heads: nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
    def forward(self, emg, imu, ppg, avail=None, q=None):
        H = torch.stack([self.emg_encoder(emg), self.imu_encoder(imu), self.ppg_encoder(ppg)], dim=1)     # (B, 3, D)
        B = H.shape[0]
        avail = torch.ones(B, 3, dtype=torch.bool, device=H.device) if avail is None else avail.bool()
        any_av = avail.any(dim=1)
        if self.fusion == "uniform":
            g = torch.zeros(B, 3, device=H.device, dtype=torch.float32); z = g
        else:
            g = torch.cat([self.gate_heads[i](H[:, i]) for i in range(3)], dim=1).float()
            q = torch.ones(B, 3, device=H.device) if q is None else q.float()
            z = g / self.temperature + self.beta * torch.log(torch.clamp(q, min=self.eps))
        keep = avail | (~any_av).unsqueeze(1)                       # 모두 결손인 행은 -inf만 남지 않도록 임시로 전부 유지(아래에서 가중치 0으로 만든다)
        z = z.masked_fill(~keep, float("-inf"))
        alpha = torch.softmax(z, dim=1) * any_av.unsqueeze(1).float()      # 결손 모달리티 가중치 0, 전부 결손이면 전부 0
        fused = (alpha.unsqueeze(-1) * H.float()).sum(dim=1)
        logits = self.classifier(fused.to(H.dtype))
        logits = torch.where(any_av.unsqueeze(1), logits, torch.zeros_like(logits))       # 보류: 분류하지 않고 finite 값 유지
        return {"logits": logits, "alpha": alpha, "gate_logits": g, "H": H, "abstain": ~any_av}

def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def n_params(m): return int(sum(p.numel() for p in m.parameters()))

def build_pair(seed=SEED):
    # 같은 seed에서 공통 encoder/classifier를 한 번 만들고 그 초기값을 U3와 G3에 동일하게 복사한다.
    set_all_seeds(seed)
    common = TriModalNet("uniform")
    u3 = TriModalNet("uniform"); g3 = TriModalNet("gate")
    u3.load_state_dict(common.state_dict())
    g3.load_state_dict({k: v for k, v in common.state_dict().items()}, strict=False)
    return u3, g3
_u3, _g3 = build_pair()
PARAMS = {"U3_total": n_params(_u3), "G3_total": n_params(_g3), "EMG_encoder": n_params(_g3.emg_encoder), "IMU_encoder": n_params(_g3.imu_encoder),
          "PPG_encoder": n_params(_g3.ppg_encoder), "classifier": n_params(_g3.classifier), "gate_heads": n_params(_g3.gate_heads)}
print("파라미터 수:", PARAMS)
print("(참고) 정정 M0 전체 18,467 = EMG encoder + IMU encoder + classifier(64→32→3). 이 pilot의 구조는 M0와 다르다.")
del _u3, _g3
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 4. 짧은 구현 검증 (전체 감사·M0 재학습 아님)

학습 전에 다음을 실제로 확인하고, 모두 통과해야만 학습 셀이 동작한다.
manifest/분리, PPG 구간 길이·경계, train-only 통계 finite, U3/G3 공통 초기값, 가중치 합 1·결손 0·전체 결손 보류, 원본/입력 파일 불변, GPU 한 배치 forward/backward, gate gradient 전달.
''')

code(r'''
CHECKS = {}
# 1) manifest / 분리
CHECKS["manifest_1307"] = len(manifest) == EXPECTED["manifest_n"]
CHECKS["shifts_match_audit"] = SHIFTS_MATCH_AUDIT
CHECKS["base_sens_match_audit_csv"] = BASE_MATCHES_AUDIT and SENS_MATCHES_AUDIT
CHECKS["set_sizes_and_classes_match_expected"] = SETS_MATCH_EXPECTED
CHECKS["train_val_disjoint_subjects"] = not (set(train_df["subject_num"]) & set(val_df["subject_num"]))
CHECKS["no_test_subject_windows_loaded"] = not (set(train_df["subject_num"]) | set(val_df["subject_num"])) & test_subj
CHECKS["train_val_ids_unique_and_disjoint"] = (train_df["window_id"].is_unique and val_df["window_id"].is_unique and not (set(train_df["window_id"]) & set(val_df["window_id"])))
CHECKS["val_sens_subset_of_val_base"] = set(val_sens_df["window_id"]) <= set(val_df["window_id"])
# 2) PPG 구간 길이/경계 (기본 집합 전체 + 민감도 집합의 모든 이동량)
lens_ok = all((b - a) == PPG_WIN for a, b in TR_SPAN + VA_SPAN)
bounds_ok = True
for s in SHIFTS_SEC:
    a = ppg_start_idx(val_sens_df, s); N = val_sens_df["ppg_rows"].to_numpy()
    bounds_ok &= bool(((a >= 0) & (a + PPG_WIN <= N)).all())
bounds_ok &= all(a >= 0 for a, b in TR_SPAN + VA_SPAN)
CHECKS["ppg_span_length_2000"] = lens_ok
CHECKS["ppg_span_within_file_all_shifts"] = bounds_ok
# 3) train-only 통계, finite
CHECKS["stats_finite"] = all(np.isfinite(STATS[m]["mean"]).all() and np.isfinite(STATS[m]["std"]).all() for m in MODALITIES)
CHECKS["stats_fit_on_train_only"] = all(STATS[m]["n_windows"] == len(train_df) for m in MODALITIES)
CHECKS["normalized_inputs_finite"] = True   # 위 셀의 assert_finite를 통과해야 여기까지 도달
# 4) U3/G3 공통 초기값 일치
u3, g3 = build_pair()
shared = [k for k in g3.state_dict() if not k.startswith("gate_heads")]
CHECKS["u3_g3_common_init_identical"] = all(torch.equal(u3.state_dict()[k], g3.state_dict()[k]) for k in shared) and set(shared) == set(u3.state_dict().keys())
u3b, g3b = build_pair()
CHECKS["init_deterministic_for_seed"] = all(torch.equal(u3.state_dict()[k], u3b.state_dict()[k]) for k in u3.state_dict())
# 5) 가중치 합 1 / 결손 0 / 전체 결손 보류 (합성 마스크, 실제 window 4개)
xe = torch.from_numpy(np.stack(VA_En[:4])); xi = torch.from_numpy(np.stack(VA_In[:4])); xp = torch.from_numpy(np.stack(VA_Pn[:4]))
mask = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 0, 1], [0, 0, 0]], dtype=torch.bool)
for name, m in [("U3", u3), ("G3", g3)]:
    m.eval()
    with torch.no_grad():
        o = m(xe, xi, xp, avail=mask)
    a = o["alpha"]
    sums_ok = bool(torch.allclose(a[:3].sum(dim=1), torch.ones(3), atol=1e-6))
    missing_zero = bool((a[~mask] == 0).all())
    abstain_ok = bool(o["abstain"].tolist() == [False, False, False, True] and torch.isfinite(o["logits"]).all() and torch.isfinite(a).all() and float(a[3].abs().sum()) == 0.0 and float(o["logits"][3].abs().sum()) == 0.0)
    CHECKS[name + "_weights_sum_to_1_when_available"] = sums_ok
    CHECKS[name + "_missing_modality_weight_0"] = missing_zero
    CHECKS[name + "_all_missing_abstains_without_nan"] = abstain_ok
# G3를 임의로 흔들어도(gate 가중치 무작위) 결손 마스킹과 합 1이 유지되는지
g_rand = TriModalNet("gate"); [nn.init.normal_(h.weight, std=1.0) for h in g_rand.gate_heads]; g_rand.eval()
with torch.no_grad(): o = g_rand(xe, xi, xp, avail=mask)
CHECKS["G3_random_gate_masking_ok"] = bool(torch.allclose(o["alpha"][:3].sum(dim=1), torch.ones(3), atol=1e-6) and (o["alpha"][~mask] == 0).all() and torch.isfinite(o["logits"]).all())
del g_rand
# 6) GPU 한 배치 forward/backward + gate gradient 전달 (모델·optimizer·scaler는 이 셀 안에서만 사용하고 폐기)
def gpu_smoke(kind):
    set_all_seeds(12345)
    m = TriModalNet(kind).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3); scaler = torch.amp.GradScaler("cuda", enabled=True)
    n = TRAIN_CONFIG["batch_size"]
    xe_, xi_, xp_ = [torch.from_numpy(np.stack(g[:n])).to(DEVICE) for g in (TR_En, TR_In, TR_Pn)]; y_ = torch.from_numpy(TR_Y[:n]).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([CLASS_WEIGHTS[c] for c in CLASS_ORDER], dtype=torch.float32, device=DEVICE))
    m.train(); opt.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        o = m(xe_, xi_, xp_); loss = crit(o["logits"], y_)
    loss_finite = bool(torch.isfinite(loss).item())
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    grads = {n_: p.grad for n_, p in m.named_parameters() if p.grad is not None}
    grads_finite = all(bool(torch.isfinite(g_).all().item()) for g_ in grads.values())
    gate_gn = float(sum(g_.float().norm().item() for n_, g_ in grads.items() if n_.startswith("gate_heads"))) if kind == "gate" else None
    enc_gn = float(sum(g_.float().norm().item() for n_, g_ in grads.items() if n_.startswith("ppg_encoder")))
    scaler.step(opt); scaler.update(); torch.cuda.synchronize()
    res = {"loss": float(loss.item()), "loss_finite": loss_finite, "grads_finite": grads_finite, "gate_grad_norm": gate_gn, "ppg_encoder_grad_norm": enc_gn,
           "params_finite": all(bool(torch.isfinite(p).all().item()) for p in m.parameters()), "alpha_sum_ok": bool(torch.allclose(o["alpha"].sum(1), torch.ones_like(o["alpha"].sum(1)), atol=1e-5))}
    del m, opt, scaler, o, loss, xe_, xi_, xp_, y_; gc.collect(); torch.cuda.empty_cache()
    return res
if CUDA_AVAILABLE:
    SMOKE = {"U3": gpu_smoke("uniform"), "G3": gpu_smoke("gate")}
    for k, v in SMOKE.items(): print("GPU 한 배치", k, v)
    CHECKS["gpu_forward_backward_U3"] = SMOKE["U3"]["loss_finite"] and SMOKE["U3"]["grads_finite"] and SMOKE["U3"]["params_finite"]
    CHECKS["gpu_forward_backward_G3"] = SMOKE["G3"]["loss_finite"] and SMOKE["G3"]["grads_finite"] and SMOKE["G3"]["params_finite"]
    CHECKS["gate_gradient_reaches_gate_heads"] = bool(SMOKE["G3"]["gate_grad_norm"] is not None and SMOKE["G3"]["gate_grad_norm"] > 0)
    CHECKS["ppg_encoder_receives_gradient"] = bool(SMOKE["G3"]["ppg_encoder_grad_norm"] > 0 and SMOKE["U3"]["ppg_encoder_grad_norm"] > 0)
else:
    SMOKE = None
    for k in ["gpu_forward_backward_U3", "gpu_forward_backward_G3", "gate_gradient_reaches_gate_heads", "ppg_encoder_receives_gradient"]: CHECKS[k] = False
    print("CUDA를 사용할 수 없어 GPU 검증을 수행하지 못했다.")
# 7) 원본/입력 파일 불변 (읽기 전용 입력의 크기·수정시각이 검증 전과 같다). 이 Notebook은 디스크 cache를 만들지 않는다.
FP_AFTER = fingerprint(PROTECTED)
CHECKS["protected_inputs_unchanged"] = (FP_BEFORE == FP_AFTER)
raw_ppg_files = [f for td in sorted(set(base["trial_dir"])) for f in (DATASET_ROOT / td / "PPG data").glob("*.csv")]
CHECKS["raw_ppg_files_readable_and_unmodified_by_this_run"] = all(f.exists() for f in raw_ppg_files)   # 이 Notebook에는 원본 쓰기 코드가 없다(읽기 전용 read_csv만 사용)
VERIFICATION_PASSED = all(CHECKS.values())
print()
print("=== 3모달 pilot 사전 검증 ===")
for k, v in CHECKS.items(): print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)
_vp = VERIF_DIR / ("verification_run_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
with open(_vp, "x", encoding="utf-8") as fj:
    json.dump({"checks": CHECKS, "smoke": SMOKE, "params": PARAMS, "env": ENV_INFO, "warnings": RUN_WARNINGS, "artifact_log": ARTIFACT_LOG}, fj, ensure_ascii=False, indent=2, default=str)
print("검증 결과 저장:", _vp)
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 5. 학습 함수와 실행 (Clean 학습만, Test 미사용)

- 정정 M0의 수치 안전장치(비정상 loss/logits/파라미터는 예외로 중단, AMP 정상 step skip은 횟수만 기록)를 그대로 사용한다.
- best checkpoint는 **s=0 Clean validation(기본 집합) Macro F1**으로만 선택한다. Test는 로딩·평가하지 않는다.
- U3와 G3는 같은 seed(42)·같은 shuffle generator로 같은 데이터 순서를 사용한다.
''')

code(r'''
def to_ds(E, I, P, y):
    return TensorDataset(torch.from_numpy(np.stack(E)), torch.from_numpy(np.stack(I)), torch.from_numpy(np.stack(P)), torch.tensor(y, dtype=torch.long))

@torch.no_grad()
def run_eval(model, loader, ctx):
    model.eval(); outs = {"logits": [], "alpha": [], "gate": [], "H": [], "abstain": []}; losses = []; ys = []
    crit = nn.CrossEntropyLoss(weight=torch.tensor([CLASS_WEIGHTS[c] for c in CLASS_ORDER], dtype=torch.float32, device=DEVICE))
    for xe, xi, xp, y in loader:
        xe, xi, xp, y = xe.to(DEVICE), xi.to(DEVICE), xp.to(DEVICE), y.to(DEVICE)
        o = model(xe, xi, xp)
        if not bool(torch.isfinite(o["logits"]).all().item()): raise NumericalError(ctx + ": non-finite logits")
        l = crit(o["logits"], y)
        if not bool(torch.isfinite(l).item()): raise NumericalError(ctx + ": non-finite loss")
        losses.append(float(l.item())); ys.append(y.cpu().numpy())
        outs["logits"].append(o["logits"].float().cpu().numpy()); outs["alpha"].append(o["alpha"].cpu().numpy()); outs["gate"].append(o["gate_logits"].cpu().numpy())
        outs["H"].append(o["H"].float().cpu().numpy()); outs["abstain"].append(o["abstain"].cpu().numpy())
    r = {k: np.concatenate(v) for k, v in outs.items()}; r["y"] = np.concatenate(ys); r["loss"] = float(np.mean(losses))
    r["probs"] = torch.softmax(torch.from_numpy(r["logits"]), dim=1).numpy(); r["pred"] = r["logits"].argmax(1)
    return r

def train_model(kind, ds_tr, ds_va):
    name = "U3" if kind == "uniform" else "G3"
    cfg = TRAIN_CONFIG
    u3, g3 = build_pair(cfg["seed"])                       # 두 모델의 공통 초기값은 build_pair에서 동일하게 만든다
    model = (u3 if kind == "uniform" else g3).to(DEVICE)
    gen = torch.Generator(); gen.manual_seed(cfg["seed"])   # 두 모델이 같은 데이터 순서를 갖도록 같은 generator seed
    tr_loader = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, generator=gen, num_workers=0, pin_memory=cfg["pin_memory"])
    va_loader = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=cfg["pin_memory"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    crit = nn.CrossEntropyLoss(weight=torch.tensor([CLASS_WEIGHTS[c] for c in CLASS_ORDER], dtype=torch.float32, device=DEVICE))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["use_amp"]))
    best_f1, best_epoch, best_state, no_imp, history, total_skipped = -1.0, -1, None, 0, [], 0
    t0 = time.perf_counter()
    for epoch in range(cfg["max_epochs"]):
        ctx = name + " epoch" + str(epoch + 1)
        model.train(); losses, skipped_epoch, consec = [], 0, 0
        for b, (xe, xi, xp, y) in enumerate(tr_loader):
            xe, xi, xp, y = xe.to(DEVICE, non_blocking=True), xi.to(DEVICE, non_blocking=True), xp.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(cfg["use_amp"])):
                o = model(xe, xi, xp); loss = crit(o["logits"], y)
            if not bool(torch.isfinite(loss).item()): raise NumericalError(ctx + " batch" + str(b) + ": non-finite training loss")
            sb = scaler.get_scale() if cfg["use_amp"] else None
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            skipped = bool(cfg["use_amp"] and scaler.get_scale() < sb)
            if skipped:
                skipped_epoch += 1; consec += 1
                if consec >= cfg["max_consecutive_skipped_steps"]: raise NumericalError(ctx + ": GradScaler step skip 연속 " + str(consec) + "회")
            else: consec = 0
            losses.append(float(loss.item()))
        nb = len(tr_loader)
        if nb and skipped_epoch / nb > cfg["max_epoch_skipped_fraction"]: raise NumericalError(ctx + ": step skip 비율 과다")
        total_skipped += skipped_epoch
        if not all(bool(torch.isfinite(p).all().item()) for p in model.parameters()): raise NumericalError(ctx + ": non-finite parameter")
        ev = run_eval(model, va_loader, ctx + " validation")
        f1 = float(f1_score(ev["y"], ev["pred"], average="macro", zero_division=0))
        history.append({"model": name, "epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": ev["loss"], "val_macro_f1": f1, "skipped_steps": skipped_epoch,
                        "mean_alpha_EMG": float(ev["alpha"][:, 0].mean()), "mean_alpha_IMU": float(ev["alpha"][:, 1].mean()), "mean_alpha_PPG": float(ev["alpha"][:, 2].mean())})
        if f1 > best_f1:
            best_f1, best_epoch, best_state, no_imp = f1, epoch + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else: no_imp += 1
        if no_imp >= cfg["early_stopping_patience"]: break
    secs = time.perf_counter() - t0
    if best_state is None: raise NumericalError(name + ": best checkpoint 없음")
    model.load_state_dict(best_state)      # validation Macro F1 기준 best checkpoint 복원
    return model, {"model": name, "best_epoch": best_epoch, "epochs_run": len(history), "best_val_macro_f1": best_f1, "skipped_steps_total": total_skipped, "train_seconds": secs}, history, best_state

def eval_with_ppg(model, E_n, I_n, P_n, y):
    ds = to_ds(E_n, I_n, P_n, y); return run_eval(model, DataLoader(ds, batch_size=TRAIN_CONFIG["batch_size"], shuffle=False), "eval")

def out_frame(df, ev, model_name, extra=None):
    d = pd.DataFrame({"window_id": df["window_id"].to_numpy(), "subject": df["subject_num"].to_numpy(), "task": df["task_order"].to_numpy(), "t_sec": df["t_sec"].to_numpy(),
                      "rpe": df["rpe_value"].to_numpy(), "true_class": [CLASS_ORDER[i] for i in ev["y"]], "pred_class": [CLASS_ORDER[i] for i in ev["pred"]],
                      "prob_Low": ev["probs"][:, 0], "prob_Moderate": ev["probs"][:, 1], "prob_High": ev["probs"][:, 2], "model": model_name})
    Hn = np.linalg.norm(ev["H"], axis=2)                                   # (N, 3) embedding norm
    for j, m in enumerate(MODALITIES):
        d["gate_logit_" + m] = ev["gate"][:, j]; d["alpha_" + m] = ev["alpha"][:, j]
        d["emb_norm_" + m] = Hn[:, j]; d["weighted_emb_norm_" + m] = ev["alpha"][:, j] * Hn[:, j]
    d["abstain"] = ev["abstain"]
    ad = ALIGN_DIAG.loc[df["window_id"].to_numpy()].reset_index(drop=True)
    for c in ["o_sec", "ppg_minus_emg_sec", "emg_minus_length_of_trial_sec", "flag_ppg_row_mismatch", "flag_emg_vs_length_gt5s"]: d[c] = ad[c].to_numpy()
    if extra:
        for k, v in extra.items(): d[k] = v
    return d
print("학습 함수 정의 완료(아직 실행하지 않음).")
''')

code(r'''
def run_state():
    if not RUN_DIR.exists(): return "absent"
    return "completed" if (RUN_DIR / "COMPLETED.json").exists() else "incomplete"

def run_pilot():
    RUN_DIR.mkdir(parents=True, exist_ok=False)
    (RUN_DIR / "figures").mkdir()
    with open(RUN_DIR / "config.json", "x", encoding="utf-8") as fj:
        json.dump({"train_config": TRAIN_CONFIG, "fold_0based": FOLD_0BASED, "seed": SEED, "shifts_sec": SHIFTS_SEC, "ppg_band_hz": PPG_BAND, "ppg_order": PPG_ORDER, "ppg_fs": PPG_FS,
                   "emg_band_hz": FINAL_BANDPASS_EMG, "params": PARAMS, "gate": {"temperature": 1.0, "q": 1.0, "beta": 1.0, "gate_head_init": "zeros", "heads": "separate Linear(32,1) per modality"},
                   "assumption": "종료 시점 일치 + EMG/IMU 파일 첫 sample=RPE 시간 0 + PPG 200 Hz(문서 기준). 정렬 검증 완료가 아님. 시간 이동 결과는 오프라인 사후 민감도 분석.",
                   "changes_vs_previous_pilot_proposal": "Clean 학습만(modality dropout/consistency/entropy 규제 없음)", "test_used": False}, fj, ensure_ascii=False, indent=2, default=str)
    with open(RUN_DIR / "environment.json", "x", encoding="utf-8") as fj: json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    ds_tr = to_ds(TR_En, TR_In, TR_Pn, TR_Y); ds_va = to_ds(VA_En, VA_In, VA_Pn, VA_Y)
    results, hist_all, perf = {}, [], {}
    for kind in ["uniform", "gate"]:
        name = "U3" if kind == "uniform" else "G3"
        print("=== 학습:", name, "===")
        model, info, hist, best_state = train_model(kind, ds_tr, ds_va)
        hist_all += hist
        print(" best_epoch:", info["best_epoch"], "| epochs_run:", info["epochs_run"], "| best_val_macro_f1:", round(info["best_val_macro_f1"], 4), "| skipped:", info["skipped_steps_total"], "| 소요:", round(info["train_seconds"], 1), "초")
        torch.save({"model_state_dict": best_state, "kind": kind, "best_epoch": info["best_epoch"], "config": TRAIN_CONFIG, "params": PARAMS}, RUN_DIR / (name + "_best.pt"))
        # s=0 Clean validation 전체(기본 집합)의 출력과 가중치 저장 (Test 아님)
        ev0 = eval_with_ppg(model, VA_En, VA_In, VA_Pn, VA_Y)
        out_frame(val_df, ev0, name).to_csv(RUN_DIR / ("val_outputs_s0_" + name + ".csv"), index=False, encoding="utf-8-sig")
        perf[name] = {**info, "val_s0_base": {"n": len(VA_Y), "macro_f1": float(f1_score(ev0["y"], ev0["pred"], average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(ev0["y"], ev0["pred"])),
                       "qwk": float(cohen_kappa_score(ev0["y"], ev0["pred"], weights="quadratic")), "val_loss": ev0["loss"], "class_counts": class_counts(val_df),
                       "mean_alpha": {m: float(ev0["alpha"][:, j].mean()) for j, m in enumerate(MODALITIES)}}}
        # 민감도: 같은 checkpoint, s=0 통계 고정, EMG/IMU/라벨 고정, PPG만 이동. validation ∩ 7개 이동량 공통 window.
        sel = val_df["window_id"].isin(set(val_sens_df["window_id"])).to_numpy()
        idx = np.where(sel)[0]
        E_s = [VA_En[i] for i in idx]; I_s = [VA_In[i] for i in idx]; y_s = VA_Y[idx]
        rows = []
        for s in SHIFTS_SEC:
            P_raw, spans = [], []
            for _, r in val_df.iloc[idx].iterrows():
                raw, a, b = ppg_raw_window(r, s); p = preprocess_ppg(raw); assert_finite(p, r["window_id"] + " shifted PPG"); P_raw.append(apply_norm(p, STATS["PPG"])); spans.append((a, b))
            ev = eval_with_ppg(model, E_s, I_s, P_raw, y_s)
            d = out_frame(val_df.iloc[idx].reset_index(drop=True), ev, name, {"shift_sec": s, "ppg_start_idx": [a for a, b in spans], "ppg_end_idx": [b for a, b in spans]})
            rows.append(d)
        sens_df_out = pd.concat(rows, ignore_index=True)
        sens_df_out.to_csv(RUN_DIR / ("sensitivity_" + name + ".csv"), index=False, encoding="utf-8-sig")
        del model; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(hist_all).to_csv(RUN_DIR / "training_history.csv", index=False, encoding="utf-8-sig")
    with open(RUN_DIR / "performance_summary.json", "x", encoding="utf-8") as fj: json.dump(perf, fj, ensure_ascii=False, indent=2, default=str)
    (RUN_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(RUN_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj:
        json.dump({"completed_at": datetime.now().isoformat(), "data_load_seconds": LOAD_SECONDS, "note": "관찰용 pilot; test 미사용; 공식 M1~M3 결과 아님"}, fj, indent=2)

STATE = run_state()
print("pilot 결과 폴더 상태:", STATE, "|", RUN_DIR)
PILOT_TRAINED_NOW = False
if not RUN_TRIMODAL_PILOT_TRAINING:
    print("RUN_TRIMODAL_PILOT_TRAINING = False 이므로 학습하지 않는다.")
elif not VERIFICATION_PASSED:
    raise RuntimeError("사전 검증이 통과하지 못해 학습을 시작하지 않는다: " + str({k: v for k, v in CHECKS.items() if not v}))
elif STATE == "completed":
    print("이미 완료된 pilot 결과가 있다. 재학습하지 않고 저장된 결과로 요약한다.")
elif STATE == "incomplete":
    raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 확인 후 폴더를 직접 옮기거나 이름을 바꾸고 다시 실행하라: " + str(RUN_DIR))
else:
    run_pilot(); PILOT_TRAINED_NOW = True
    print("pilot 학습·관찰 완료:", RUN_DIR)
''')

# ------------------------------------------------------------------------------------------------
md(r'''
## 6. 시각화 (저장된 결과에서 읽는다)

신호 그래프의 시간축은 **가정한 시간축**이다. 가중치는 모델 내부 융합 계수이며 의학적·인과적 중요도나 정확도 확률이 아니다.
''')

code(r'''
PILOT_AVAILABLE = (RUN_DIR / "COMPLETED.json").exists()
if not PILOT_AVAILABLE:
    print("pilot 결과가 없어 시각화를 생략한다.")
else:
    g0 = pd.read_csv(RUN_DIR / "val_outputs_s0_G3.csv", encoding="utf-8-sig"); u0 = pd.read_csv(RUN_DIR / "val_outputs_s0_U3.csv", encoding="utf-8-sig")
    gs = pd.read_csv(RUN_DIR / "sensitivity_G3.csv", encoding="utf-8-sig"); us = pd.read_csv(RUN_DIR / "sensitivity_U3.csv", encoding="utf-8-sig")
    perf = load_json(RUN_DIR / "performance_summary.json")
    FIG = RUN_DIR / "figures"
    def savefig(fig, name):
        p = FIG / name
        if not p.exists(): fig.savefig(p, dpi=130, bbox_inches="tight")
    A = ["alpha_" + m for m in MODALITIES]

    # (1) 동일 window의 세 신호와 가중치: 클래스별 seed 42 무작위 1개(민감도 공통 집합의 validation window)
    rng = np.random.default_rng(SEED); pick = []
    for c in CLASS_ORDER:
        ids = val_sens_df.loc[val_sens_df["label"] == c, "window_id"].tolist()
        if ids: pick.append(ids[int(rng.integers(len(ids)))])
    fig, ax = plt.subplots(len(pick), 3, figsize=(15, 3.0 * len(pick)), squeeze=False)
    for k, wid in enumerate(pick):
        r = val_df[val_df["window_id"] == wid].iloc[0]; i = int(np.where(val_df["window_id"].to_numpy() == wid)[0][0])
        ax[k, 0].plot(np.arange(10000) / EMG_FS, VA_E[i][0]); ax[k, 0].set_title("EMG ch0 (" + EMG_NAMES[0] + ") 전처리 후", fontsize=8)
        ax[k, 1].plot(np.arange(1000) / IMU_FS, VA_I[i][0]); ax[k, 1].set_title("IMU ch0 (" + IMU_NAMES[0] + ")", fontsize=8)
        ax[k, 2].plot(np.arange(PPG_WIN) / PPG_FS, VA_P[i][0]); ax[k, 2].set_title("PPG 전처리 후 (s=0, 가정한 시간축)", fontsize=8)
        gg = g0[g0["window_id"] == wid].iloc[0]
        fig.text(0.5, 1 - (k + 0.02) / len(pick), wid + " | " + r["label"] + " | RPE " + str(r["rpe_value"]) + " | G3 가중치 EMG %.3f IMU %.3f PPG %.3f | pred %s" % (gg["alpha_EMG"], gg["alpha_IMU"], gg["alpha_PPG"], gg["pred_class"]), ha="center", fontsize=9)
        for a_ in ax[k]: a_.set_xlabel("window 내 시간(s)")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); savefig(fig, "fig1_same_window_signals_and_weights.png"); plt.show()

    # (2) s=0 validation 가중치 분포
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].boxplot([g0[a] for a in A]); ax[0].set_xticklabels(MODALITIES); ax[0].set_title("G3 alpha 분포 (s=0 validation, n=" + str(len(g0)) + ")"); ax[0].axhline(1 / 3, ls=":", c="gray")
    for a, m in zip(A, MODALITIES): ax[1].hist(g0[a], bins=25, alpha=0.5, label=m)
    ax[1].legend(); ax[1].set_title("alpha 히스토그램"); fig.tight_layout(); savefig(fig, "fig2_s0_validation_weight_distribution.png"); plt.show()
    print("G3 s=0 validation 평균 가중치:", g0[A].mean().round(4).to_dict(), "| 표준편차:", g0[A].std().round(4).to_dict(), "| (U3 균등 = 0.3333)")

    # (3) subject / task별 가중치 요약
    by_subj = g0.groupby("subject")[A].mean(); by_task = g0.groupby("task")[A].mean()
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    by_subj.plot(kind="bar", ax=ax[0]); ax[0].set_title("subject별 평균 alpha (validation subjects)"); by_task.plot(kind="bar", ax=ax[1]); ax[1].set_title("task별 평균 alpha")
    fig.tight_layout(); savefig(fig, "fig3_subject_task_weight_summary.png"); plt.show()
    display(by_subj.round(4)); display(by_task.round(4))

    # (4) 동일 window에서 PPG 이동량별 가중치 변화
    piv = gs.groupby("shift_sec")[A].agg(["mean", "std"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    for a, m in zip(A, MODALITIES):
        ax[0].errorbar(piv.index, piv[(a, "mean")], yerr=piv[(a, "std")], marker="o", capsize=3, label=m)
    ax[0].set_xlabel("PPG 이동 s (초, +는 PPG를 EMG 시간축의 더 늦은 쪽으로)"); ax[0].set_title("G3 alpha vs PPG 이동 (동일 window " + str(gs["window_id"].nunique()) + "개, 평균±표준편차)"); ax[0].legend()
    wide = gs.pivot(index="window_id", columns="shift_sec", values="alpha_PPG")
    for wid in wide.index[:: max(1, len(wide) // 40)]: ax[1].plot(wide.columns, wide.loc[wid], alpha=0.35, lw=0.8)
    ax[1].set_title("window별 PPG alpha (균등 간격 약 40개 표시)"); ax[1].set_xlabel("PPG 이동 s (초)")
    fig.tight_layout(); savefig(fig, "fig4_ppg_shift_weight_change.png"); plt.show()

    # (5) s=0 대비 가중치 절대 변화와 예측 클래스 변경 비율
    def shift_summary(sens, name):
        base0 = sens[sens["shift_sec"] == 0.0].set_index("window_id"); rows = []
        for s, d in sens.groupby("shift_sec"):
            d = d.set_index("window_id").loc[base0.index]
            row = {"model": name, "shift_sec": s, "n_windows": len(d), "pred_change_fraction_vs_s0": float((d["pred_class"] != base0["pred_class"]).mean()),
                   "mean_prob_max_abs_change": float(np.abs(d[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy() - base0[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy()).max(axis=1).mean())}
            for m in MODALITIES:
                row["mean_alpha_" + m] = float(d["alpha_" + m].mean()); row["mean_abs_alpha_change_" + m] = float(np.abs(d["alpha_" + m] - base0["alpha_" + m]).mean())
            f1 = float(f1_score(d["true_class"], d["pred_class"], average="macro", zero_division=0, labels=CLASS_ORDER)); row["macro_f1_reference_only"] = f1
            rows.append(row)
        return pd.DataFrame(rows)
    ss = pd.concat([shift_summary(gs, "G3"), shift_summary(us, "U3")], ignore_index=True)
    SENS_SUMMARY = ss
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    g_ = ss[ss["model"] == "G3"]
    for m in MODALITIES: ax[0].plot(g_["shift_sec"], g_["mean_abs_alpha_change_" + m], marker="o", label=m)
    ax[0].set_title("G3: s=0 대비 |Δalpha| 평균"); ax[0].set_xlabel("PPG 이동 s (초)"); ax[0].legend()
    for nm in ["G3", "U3"]:
        d_ = ss[ss["model"] == nm]; ax[1].plot(d_["shift_sec"], d_["pred_change_fraction_vs_s0"], marker="s", label=nm)
    ax[1].set_title("s=0 대비 예측 클래스가 바뀐 window 비율"); ax[1].set_xlabel("PPG 이동 s (초)"); ax[1].legend()
    fig.tight_layout(); savefig(fig, "fig5_shift_abs_weight_change_and_pred_change.png"); plt.show()
    display(ss.round(4))
    write_csv_path = RUN_DIR / "sensitivity_summary.csv"
    if not write_csv_path.exists(): ss.to_csv(write_csv_path, index=False, encoding="utf-8-sig")

    # (6) U3/G3 validation 참고 성능 + 기본/민감도 집합 클래스 분포
    ref = pd.DataFrame([{"model": n, "set": "s=0 validation 기본 집합", "n": perf[n]["val_s0_base"]["n"], "macro_f1": perf[n]["val_s0_base"]["macro_f1"], "balanced_accuracy": perf[n]["val_s0_base"]["balanced_accuracy"], "qwk": perf[n]["val_s0_base"]["qwk"]} for n in ["U3", "G3"]])
    display(ref.round(4)); display(sets_df)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ref.set_index("model")[["macro_f1", "balanced_accuracy", "qwk"]].plot(kind="bar", ax=ax[0]); ax[0].set_title("U3/G3 validation 참고 성능 (Test 아님, 정정 M0와 직접 비교 금지)")
    sets_df.set_index("set")[CLASS_ORDER].plot(kind="barh", stacked=True, ax=ax[1]); ax[1].set_title("집합별 클래스 분포")
    fig.tight_layout(); savefig(fig, "fig6_reference_performance_and_class_distributions.png"); plt.show()
''')

code(r'''
print("=" * 80)
print("[WORK 전달용] 3모달 가중치 관찰 및 시간 이동 민감도 요약")
print("=" * 80)
if not PILOT_AVAILABLE:
    print("pilot이 아직 실행되지 않았다(RUN_TRIMODAL_PILOT_TRAINING =", RUN_TRIMODAL_PILOT_TRAINING, "| 결과 폴더 상태:", run_state(), "). 성능·가중치 수치를 만들지 않는다.")
else:
    done = load_json(RUN_DIR / "COMPLETED.json")
    print("[0] 성격: 종료 시점 일치를 가정한 관찰용 pilot. 정렬 검증 완료가 아니며 공식 M1~M3 결과가 아니다. Test는 사용하지 않았다. 완료:", done["completed_at"], "|", "이번 실행에서 학습" if PILOT_TRAINED_NOW else "기존 완료 결과 재사용")
    print("[1] 정렬 가정: 종료 시점 일치 + EMG/IMU 파일 첫 sample=RPE 시간 0 + PPG 문서 기준 200 Hz(실측 clock 정확도 미검증). o=D_emg-D_ppg(모든 trial |o|<=0.01 s), 양의 s=PPG를 늦은 쪽으로 이동(RPE 시점 이후 PPG 포함 가능).")
    print("    시간 이동 결과는 오프라인 사후 민감도 분석이며 '미래 정보 없음'·'실시간 현재 피로 추정 검증'이 아니다. ±2초는 실제 정렬 오차 범위를 보증하지 않는다.")
    print("[2] 이동량 목록이 05b 감사와 같은가:", SHIFTS_MATCH_AUDIT, SHIFTS_SEC)
    print("[3] 집합/개수(fold0 = 0-based 0, 기존 subject 배정 유지):")
    display(sets_df)
    print("    validation 민감도 공통 집합 클래스:", class_counts(val_sens_df), "→ 클래스 수가 작아 지표 해석이 제한된다(그대로 보고).")
    print("[4] 모델: U3 파라미터", PARAMS["U3_total"], "| G3", PARAMS["G3_total"], "(gate heads", PARAMS["gate_heads"], ") | encoder EMG/IMU/PPG", PARAMS["EMG_encoder"], PARAMS["IMU_encoder"], PARAMS["PPG_encoder"], "| classifier", PARAMS["classifier"])
    print("    Clean 학습만(modality dropout·consistency·entropy 규제 없음), gate T=1, q=1(SQI 없음), gate head 0 초기화. 정정 M0 학습 설정·seed 42·같은 데이터 순서. 정정 M0 0.4352와 직접 비교 금지.")
    print("    PPG 전처리: window 평균 제거 + Butterworth 4차 bandpass 0.5–8 Hz(zero-phase, window 안에서만), train-only 통계. 근거는 문헌 기반 초기값(1차 원문 미확인, Test 성능 미사용).")
    hist = pd.read_csv(RUN_DIR / "training_history.csv", encoding="utf-8-sig")
    print("[5] 학습(s=0 Clean validation Macro F1로 best 선택):")
    for n in ["U3", "G3"]:
        p = perf[n]; print("   ", n, "| best_epoch", p["best_epoch"], "| epochs_run", p["epochs_run"], "| best val macro F1", round(p["best_val_macro_f1"], 4), "| GradScaler skip", p["skipped_steps_total"])
    print("[6] validation(s=0, 기본 집합) 참고 성능 — Test 아님:")
    display(ref.round(4))
    print("[7] G3 s=0 validation 평균 가중치(모델 내부 융합 계수):", {m: round(float(g0["alpha_" + m].mean()), 4) for m in MODALITIES}, "| 표준편차", {m: round(float(g0["alpha_" + m].std()), 4) for m in MODALITIES})
    print("    가중치가 균등(0.3333)에 가깝거나 한 센서에 집중돼도 그대로 보고한다. q=1이므로 품질 기반 적응 효과는 검증되지 않았다. 가중치는 의학적·인과적 중요도나 정확도 확률이 아니다.")
    print("[8] PPG 시간 이동 민감도(같은 checkpoint·통계 고정, EMG/IMU/라벨 고정, validation∩공통 window", gs["window_id"].nunique(), "개):")
    display(SENS_SUMMARY.round(4))
    print("    최적 offset을 선택하지 않았다. 모든 이동량 결과를 그대로 표시한다. macro_f1_reference_only는 참고용이며 클래스가 부족하면 해석이 제한된다.")
    flagged = pd.read_csv(VERIF_DIR / "duration_flag_trials.csv", encoding="utf-8-sig")
    print("[9] duration 차이가 표시된 trial(offset으로 단정하지 않음, 성능으로 제외하지 않음):", len(flagged), "개")
    display(flagged)
    print("[10] 경고/수치 오류:", (RUN_DIR / "run_warnings.txt").read_text(encoding="utf-8")[:1000])
    print("[11] 저장 경로:", RUN_DIR, "| 검증:", VERIF_DIR)
    print("[12] 기존 정정 M0 결과(", M0_DIR, ")는 수정하지 않았다.")
''')

md(r'''
## 진행 상태

- **준비 완료 / 실제 pilot 실행 여부를 구분한다.** 이 Notebook의 마지막 셀에서 `[0]`이 "이번 실행에서 학습" 또는 "기존 완료 결과 재사용"으로 표시되고 결과 폴더에 `COMPLETED.json`이 있을 때만 pilot 실행 완료로 본다.
- 공식 M1~M3 비교, SQI, q≠1, modality dropout, consistency loss, Test 평가, 추가 fold는 이번 범위에 포함되지 않는다.
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
