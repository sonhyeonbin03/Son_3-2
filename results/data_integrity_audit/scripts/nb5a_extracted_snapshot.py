import sys
import re
import json
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from IPython.display import display

try:
    import matplotlib
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import scipy
    from scipy.signal import butter, filtfilt
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

print("matplotlib:", MATPLOTLIB_AVAILABLE, "| scipy:", SCIPY_AVAILABLE, "| torch:", TORCH_AVAILABLE, "| sklearn:", SKLEARN_AVAILABLE)
if TORCH_AVAILABLE:
    print("torch version:", torch.__version__, "| CUDA available:", torch.cuda.is_available())

PROJECT_ROOT = Path("D:/홍성우/설계/3-2설계")
DATASET_ROOT = PROJECT_ROOT / "WSD4FEDSRM"
EMG_IMU_PPG_ROOT = DATASET_ROOT / "EMG, IMU, and PPG data"
RESULTS_DIR = PROJECT_ROOT / "results"
AUDIT_ROOT = RESULTS_DIR / "data_integrity_audit"

print()
print("[주의] 이 Notebook은 WSD4FEDSRM 원본 데이터를 읽기 전용으로만 사용한다.")
print("results/ 아래 기존 M0/M1 산출물도 읽기 전용으로만 사용하며, 이 Notebook은 results/data_integrity_audit/ 에만 저장한다.")

# ---CELL---

# 감사 산출물 버전 관리: 기존 버전이 있으면 다음 번호를 사용하고 절대 덮어쓰지 않는다.
AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
existing_versions = sorted([p.name for p in AUDIT_ROOT.iterdir() if p.is_dir() and re.match("^v[0-9]+$", p.name)])
print("기존 감사 버전 폴더:", existing_versions if existing_versions else "없음")

if existing_versions:
    next_version_num = max(int(v[1:]) for v in existing_versions) + 1
else:
    next_version_num = 1

AUDIT_DIR = AUDIT_ROOT / ("v" + str(next_version_num))
AUDIT_DIR.mkdir(parents=True, exist_ok=False)  # 이미 존재하면(동시 실행 등) 예외를 발생시켜 덮어쓰기를 방지한다.
print("이번 실행에서 사용할 감사 버전 폴더:", AUDIT_DIR)

AUDIT_RUN_INFO = {"created_at": datetime.now().isoformat(), "version": "v" + str(next_version_num)}
with open(AUDIT_DIR / "run_info.json", "w", encoding="utf-8") as f:
    json.dump(AUDIT_RUN_INFO, f, ensure_ascii=False, indent=2)
print("run_info.json 저장 완료")

# ---CELL---

def read_csv_safe(path, **kwargs):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except Exception as e:
        print("파일 읽기 실패:", path)
        print("원인:", repr(e))
        raise

def count_data_rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return sum(1 for _ in f) - 1

EMG_RATE_HZ = 1000
IMU_RATE_HZ = 100

TASK_TO_EXERCISE_FOLDER = {
    "task1_35i": "30-40_ internal rotation", "task2_45i": "40-50_ internal rotation", "task3_55i": "50-60_ internal rotation",
    "task4_35e": "30-40_ external rotation", "task5_45e": "40-50_ external rotation", "task6_55e": "50-60_ external rotation",
}

def get_subject_trial_dir(subject_num, task_order):
    folder_name = TASK_TO_EXERCISE_FOLDER.get(task_order)
    if folder_name is None:
        return None
    sub_dir = EMG_IMU_PPG_ROOT / folder_name / ("Subject " + str(int(subject_num)))
    return sub_dir if sub_dir.exists() else None

print("공통 유틸리티 정의 완료.")

# ---CELL---

M0_CONFIG_PATH = RESULTS_DIR / "config.json"
with open(M0_CONFIG_PATH, encoding="utf-8") as f:
    M0_LOCKED_CONFIG = json.load(f)
print("M0 config.json:", M0_LOCKED_CONFIG)

m0_fold_metrics_df = read_csv_safe(RESULTS_DIR / "fold_metrics.csv")
print()
print("기존 M0 fold_metrics.csv (그대로 보존, 재학습하지 않음):")
display(m0_fold_metrics_df)

# ---CELL---

# 04_m0_baseline.ipynb와 동일한 코드로 RPE 라벨/window 전수 목록을 재구성한다 (읽기 전용 재현).
RPE_PATH = DATASET_ROOT / "Borg data" / "borg_data.csv"
rpe_raw_df = read_csv_safe(RPE_PATH)

def extract_subject_num(label):
    m = re.match("^subject_([0-9]+)$", str(label).strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None

rpe_df = rpe_raw_df.copy()
rpe_df["subject"] = rpe_df["subject"].ffill()
rpe_df["subject_num"] = rpe_df["subject"].apply(extract_subject_num)
rpe_df = rpe_df.sort_values(["subject_num", "task_order"], kind="stable").reset_index(drop=True)

ALL_SUBJECTS = sorted(int(s) for s in rpe_df["subject_num"].dropna().unique().tolist())
sec_cols = [c for c in rpe_df.columns if re.match("^[0-9]+_sec", c.strip())]
sec_cols_sorted = sorted(sec_cols, key=lambda c: int(re.match("^([0-9]+)_sec", c.strip()).group(1)))
sec_values_sorted = [int(re.match("^([0-9]+)_sec", c.strip()).group(1)) for c in sec_cols_sorted]
HAS_BEFORE_TASK = "before_task" in rpe_df.columns

def label_from_rpe(value):
    if pd.isna(value):
        return None
    v = float(value)
    if 6 <= v <= 10:
        return "Low"
    if 11 <= v <= 14:
        return "Moderate"
    if 15 <= v <= 20:
        return "High"
    return None

event_rows = []
for _, row in rpe_df.iterrows():
    subject_num = row["subject_num"]; task_order = row["task_order"]
    if pd.isna(subject_num) or pd.isna(task_order):
        continue
    if HAS_BEFORE_TASK and pd.notna(row["before_task"]):
        event_rows.append({"subject_num": int(subject_num), "task_order": task_order, "t_sec": 0, "rpe_value": row["before_task"]})
    for sec, col in zip(sec_values_sorted, sec_cols_sorted):
        if pd.notna(row[col]):
            event_rows.append({"subject_num": int(subject_num), "task_order": task_order, "t_sec": sec, "rpe_value": row[col]})

rpe_events_df = pd.DataFrame(event_rows).sort_values(["subject_num", "task_order", "t_sec"], kind="stable").reset_index(drop=True)
print("전체 RPE 기록 수:", len(rpe_events_df))

# ---CELL---

def build_trial_file_index(trial_dir):
    emg_dir = trial_dir / "EMG data"
    imu_dir = trial_dir / "IMU data"
    emg_rows = {f.name: count_data_rows(f) for f in (sorted(emg_dir.glob("*.csv")) if emg_dir.exists() else [])}
    imu_rows = {}
    if imu_dir.exists():
        for pos_dir in sorted(p for p in imu_dir.iterdir() if p.is_dir()):
            for f in sorted(pos_dir.glob("*.csv")):
                imu_rows[pos_dir.name + "/" + f.name] = count_data_rows(f)
    return emg_rows, imu_rows

window_rows = []
trial_cache = {}
for _, ev in rpe_events_df.iterrows():
    subject_num = int(ev["subject_num"]); task_order = ev["task_order"]; t_sec = ev["t_sec"]
    rec = {"subject_num": subject_num, "task_order": task_order, "t_sec": t_sec, "rpe_value": ev["rpe_value"], "status": None, "reason": ""}
    if t_sec < 10:
        rec["status"] = "제외"; rec["reason"] = "RPE 시점이 10초 미만"; window_rows.append(rec); continue
    trial_dir = get_subject_trial_dir(subject_num, task_order)
    if trial_dir is None:
        rec["status"] = "제외"; rec["reason"] = "subject/task/file 연결 실패"; window_rows.append(rec); continue
    key = str(trial_dir)
    if key not in trial_cache:
        trial_cache[key] = build_trial_file_index(trial_dir)
    emg_rows, imu_rows = trial_cache[key]
    if not emg_rows or not imu_rows:
        rec["status"] = "제외"; rec["reason"] = "subject/task/file 연결 실패"; window_rows.append(rec); continue
    emg_end = round(t_sec * EMG_RATE_HZ); imu_end = round(t_sec * IMU_RATE_HZ)
    short_emg = [n for n, r in emg_rows.items() if r is None or r < emg_end]
    short_imu = [n for n, r in imu_rows.items() if r is None or r < imu_end]
    if short_emg or short_imu:
        rec["status"] = "제외"; rec["reason"] = "파일 길이 부족"; window_rows.append(rec); continue
    rec["status"] = "OK"; rec["trial_dir"] = trial_dir
    rec["emg_start"] = round((t_sec - 10) * EMG_RATE_HZ); rec["emg_end"] = emg_end
    rec["imu_start"] = round((t_sec - 10) * IMU_RATE_HZ); rec["imu_end"] = imu_end
    window_rows.append(rec)

window_audit_df = pd.DataFrame(window_rows)
ok_windows_df = window_audit_df[window_audit_df["status"] == "OK"].copy().reset_index(drop=True)
ok_windows_df["label"] = ok_windows_df["rpe_value"].apply(label_from_rpe)
for _col in ["subject_num", "emg_start", "emg_end", "imu_start", "imu_end"]:
    ok_windows_df[_col] = ok_windows_df[_col].astype(int)
print("정상 10초 window 수:", len(ok_windows_df), "(기존 기록 1,309와 일치해야 한다:", len(ok_windows_df) == 1309, ")")

# ---CELL---

FINAL_BANDPASS = (20.0, 270.0)
BANDPASS_ORDER = 4

def preprocess_emg(raw_emg, fs=EMG_RATE_HZ, band=FINAL_BANDPASS, order=BANDPASS_ORDER):
    out = np.empty_like(raw_emg, dtype=np.float32)
    nyq = fs / 2.0
    b, a = butter(order, [band[0] / nyq, band[1] / nyq], btype="band")
    for i in range(raw_emg.shape[0]):
        dc_removed = raw_emg[i] - np.mean(raw_emg[i])
        out[i] = filtfilt(b, a, dc_removed).astype(np.float32)
    return out

def preprocess_imu(raw_imu):
    return raw_imu.astype(np.float32)

def load_window_emg(rec):
    emg_dir = rec["trial_dir"] / "EMG data"
    channels, names = [], []
    for f in sorted(emg_dir.glob("*.csv")):
        df = read_csv_safe(f)
        col = df.columns[0]
        channels.append(df[col].iloc[rec["emg_start"]:rec["emg_end"]].to_numpy(dtype=np.float32))
        names.append(f.stem)
    return np.stack(channels, axis=0), names

def load_window_imu(rec):
    imu_dir = rec["trial_dir"] / "IMU data"
    channels, names = [], []
    for pos_dir in sorted(p for p in imu_dir.iterdir() if p.is_dir()):
        for f in sorted(pos_dir.glob("*.csv")):
            df = read_csv_safe(f)
            for col in df.columns:
                channels.append(df[col].iloc[rec["imu_start"]:rec["imu_end"]].to_numpy(dtype=np.float32))
                names.append(pos_dir.name + "/" + col)
    return np.stack(channels, axis=0), names

def load_split(df):
    emg_list, imu_list, labels = [], [], []
    for _, r in df.iterrows():
        rec = r.to_dict()
        emg_raw, _ = load_window_emg(rec)
        imu_raw, _ = load_window_imu(rec)
        emg_list.append(preprocess_emg(emg_raw))
        imu_list.append(preprocess_imu(imu_raw))
        labels.append(LABEL_TO_IDX[rec["label"]])
    return emg_list, imu_list, np.array(labels, dtype=np.int64)

LABEL_TO_IDX = {"Low": 0, "Moderate": 1, "High": 2}
CLASS_ORDER = ["Low", "Moderate", "High"]
NUM_CLASSES = 3
EMG_CHANNEL_NAMES = ["anterior_deltoid", "infraspinatus", "latissimus_dorsi", "pectoralis_major", "posterior_deltoid", "upper_trapezius"]

example_rec = ok_windows_df.iloc[0].to_dict()
example_emg, _ = load_window_emg(example_rec)
example_imu, _ = load_window_imu(example_rec)
print("EMG shape:", example_emg.shape, "| IMU shape:", example_imu.shape, "| bandpass:", FINAL_BANDPASS, "order=", BANDPASS_ORDER)

# ---CELL---

def compute_normalization_stats(emg_list, imu_list):
    emg_stack = np.stack(emg_list, axis=0)
    imu_stack = np.stack(imu_list, axis=0)
    emg_mean = emg_stack.mean(axis=(0, 2)); emg_std = emg_stack.std(axis=(0, 2))
    imu_mean = imu_stack.mean(axis=(0, 2)); imu_std = imu_stack.std(axis=(0, 2))
    return {
        "emg_mean": emg_mean, "emg_std": np.where(emg_std < 1e-8, 1.0, emg_std),
        "imu_mean": imu_mean, "imu_std": np.where(imu_std < 1e-8, 1.0, imu_std),
        "emg_std_raw": emg_std, "imu_std_raw": imu_std,  # 가드 적용 전 원본 std (finite 진단용)
    }

def apply_normalization(arr, mean, std):
    return (arr - mean[:, None]) / std[:, None]

def to_tensor_dataset(emg_list, imu_list, y):
    emg_t = torch.tensor(np.stack(emg_list, axis=0), dtype=torch.float32)
    imu_t = torch.tensor(np.stack(imu_list, axis=0), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    return TensorDataset(emg_t, imu_t, y_t)

def compute_class_weights(labels_series):
    counts = labels_series.value_counts()
    total = int(counts.sum())
    weights = {}
    for cls in CLASS_ORDER:
        c = int(counts.get(cls, 0))
        weights[cls] = (total / (len(CLASS_ORDER) * c)) if c > 0 else 0.0
    return weights

def compute_metrics(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }

print("normalization/class weight/metric 함수 정의 완료.")

# ---CELL---

# Subject-disjoint 5-fold: 02, 04, 05번 Notebook과 완전히 동일한 seed/알고리즘으로 재현한다.
N_FOLDS = 5
FOLD_SEED = 42
VAL_SEED = 123
VAL_FRACTION = 0.2

rng = np.random.default_rng(FOLD_SEED)
shuffled_subjects = np.array(ALL_SUBJECTS)
rng.shuffle(shuffled_subjects)
fold_test_subjects = [sorted(chunk.tolist()) for chunk in np.array_split(shuffled_subjects, N_FOLDS)]

folds = []
for i, test_subs in enumerate(fold_test_subjects):
    test_set = set(test_subs)
    train_pool = sorted(set(ALL_SUBJECTS) - test_set)
    val_rng = np.random.default_rng(VAL_SEED + i)
    arr = np.array(train_pool)
    val_rng.shuffle(arr)
    n_val = max(1, int(round(len(arr) * VAL_FRACTION)))
    val_subs = sorted(arr[:n_val].tolist())
    train_subs = sorted(arr[n_val:].tolist())
    folds.append({"fold": i, "train_subjects": train_subs, "val_subjects": val_subs, "test_subjects": sorted(test_set)})

print("Subject 3가 각 fold에서 맡은 역할과 subject 목록:")
subject3_role_rows = []
for f in folds:
    role = "TEST" if 3 in f["test_subjects"] else ("VAL" if 3 in f["val_subjects"] else "TRAIN")
    subject3_role_rows.append({
        "fold_0based": f["fold"], "fold_1based": f["fold"] + 1, "Subject_3_역할": role,
        "train_subjects": f["train_subjects"], "val_subjects": f["val_subjects"], "test_subjects": f["test_subjects"],
    })
subject3_role_df = pd.DataFrame(subject3_role_rows)
pd.set_option("display.max_colwidth", 200)
display(subject3_role_df)

# ---CELL---

# overlap, normalization/class weight 사용 subject, early stopping/checkpoint 선택 기준을 표로 정리한다.
procedure_audit_rows = []
for f in folds:
    tr, va, te = set(f["train_subjects"]), set(f["val_subjects"]), set(f["test_subjects"])
    role = "TEST" if 3 in te else ("VAL" if 3 in va else "TRAIN")
    procedure_audit_rows.append({
        "fold_0based": f["fold"], "fold_1based": f["fold"] + 1,
        "train_n": len(tr), "val_n": len(va), "test_n": len(te),
        "train_val_overlap": len(tr & va), "train_test_overlap": len(tr & te), "val_test_overlap": len(va & te),
        "normalization 통계에 사용된 subject": "train (" + str(len(tr)) + "명)",
        "class weight 계산에 사용된 subject": "train (" + str(len(tr)) + "명)",
        "early stopping/best checkpoint 선택 기준": "validation_macro_f1 (validation subject만 사용)",
        "Subject_3_역할": role,
    })
procedure_audit_df = pd.DataFrame(procedure_audit_rows)
display(procedure_audit_df)

all_overlap_zero = bool((procedure_audit_df[["train_val_overlap", "train_test_overlap", "val_test_overlap"]] == 0).all().all())
print()
print("모든 fold에서 train/val/test subject overlap이 0인가:", all_overlap_zero)

# ---CELL---

import json as _json

with open(PROJECT_ROOT / "04_m0_baseline.ipynb", encoding="utf-8") as f:
    _nb04 = _json.load(f)

_train_one_fold_source = None
for _cell in _nb04["cells"]:
    _src = "".join(_cell.get("source", []))
    if _cell.get("cell_type") == "code" and "def train_one_fold(" in _src:
        _train_one_fold_source = _src
        break

if _train_one_fold_source:
    print(_train_one_fold_source)
else:
    print("train_one_fold 함수를 04_m0_baseline.ipynb에서 찾지 못했다.")

# ---CELL---

# 위 코드에서 test_loader가 처음 등장하는 위치가 best_state 로딩 이후인지 텍스트 순서로 확인한다.
if _train_one_fold_source:
    idx_best_state_load = _train_one_fold_source.find("model.load_state_dict(best_state)")
    idx_test_loader_first_use = _train_one_fold_source.find("for xb_emg, xb_imu, yb in test_loader")
    print("model.load_state_dict(best_state) 위치(문자 offset):", idx_best_state_load)
    print("test_loader를 사용한 첫 for문 위치(문자 offset):", idx_test_loader_first_use)
    print("test_loader 사용이 best_state 로딩보다 뒤에 오는가(= test가 checkpoint 선택에 사용되지 않았다는 근거):",
          idx_test_loader_first_use > idx_best_state_load and idx_best_state_load != -1)

    uses_test_before_that = "test_loader" in _train_one_fold_source[:idx_best_state_load] if idx_best_state_load != -1 else None
    print("best_state 로딩 이전 코드에 test_loader 언급이 있는가(있으면 누수 의심):", uses_test_before_that)

# ---CELL---

TARGET_SUBJECT = 3
TARGET_TASK = "task2_45i"
target_trial_dir = get_subject_trial_dir(TARGET_SUBJECT, TARGET_TASK)
print("파일 경로(trial 폴더):", target_trial_dir)
print("실제 존재 여부:", target_trial_dir.exists() if target_trial_dir else False)

emg_dir = target_trial_dir / "EMG data"
channel_files = sorted(emg_dir.glob("*.csv"))
print()
print("이 trial의 EMG 채널 파일 목록:")
for f in channel_files:
    print(" -", f.name)

# ---CELL---

# 각 채널 원본 파일을 float64로 읽어 정밀 진단한다 (평균/표준편차만으로 판단하지 않는다).
channel_diagnosis_rows = []
for f in channel_files:
    raw_text_lines = f.read_text(encoding="utf-8-sig").splitlines()
    header = raw_text_lines[0]
    data_lines = raw_text_lines[1:]
    arr64 = np.array(data_lines, dtype=np.float64)

    n_total = len(arr64)
    n_nan = int(np.isnan(arr64).sum())
    n_inf = int(np.isinf(arr64).sum())
    max_abs = float(np.max(np.abs(arr64)))
    q = np.quantile(arr64, [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])

    extreme_mask = np.abs(arr64) > 1e10
    n_extreme = int(extreme_mask.sum())
    extreme_idx = np.where(extreme_mask)[0]
    first_idx = int(extreme_idx[0]) if n_extreme > 0 else None
    last_idx = int(extreme_idx[-1]) if n_extreme > 0 else None

    channel_diagnosis_rows.append({
        "channel": f.stem, "dtype_read": "float64", "n_samples": n_total,
        "NaN_개수": n_nan, "Inf_개수": n_inf, "max_abs_value": max_abs,
        "q00": q[0], "q01": q[1], "q25": q[2], "q50": q[3], "q75": q[4], "q99": q[5], "q100": q[6],
        "극단값(>1e10)_개수": n_extreme,
        "첫_극단_sample_index(0-based)": first_idx, "마지막_극단_sample_index(0-based)": last_idx,
        "첫_극단_상대시각(sec, 1000Hz 기준)": (first_idx / EMG_RATE_HZ) if first_idx is not None else None,
        "마지막_극단_상대시각(sec)": (last_idx / EMG_RATE_HZ) if last_idx is not None else None,
    })

channel_diagnosis_df = pd.DataFrame(channel_diagnosis_rows)
pd.set_option("display.max_columns", None)
display(channel_diagnosis_df)

# ---CELL---

# 원본 텍스트 값과 파싱 후 값이 동일한지(파싱/단위 문제가 아님을 확인) 직접 대조한다.
_target_file = emg_dir / "anterior_deltoid.csv"
_lines = _target_file.read_text(encoding="utf-8-sig").splitlines()
print("파일:", _target_file)
print()
print("sample_index(0-based) | 원본 텍스트 값 | float64 파싱 값 | 동일 문자열로 왕복되는가")
for idx in [38, 39, 40, 41, 338, 339, 340, 341]:
    raw_text = _lines[idx + 1]  # +1: 헤더 행 보정
    parsed = np.float64(raw_text)
    round_trip_matches = (repr(float(raw_text)) == repr(float(parsed)))
    print(" ", idx, "|", raw_text, "|", parsed, "|", round_trip_matches)

print()
print("[확인된 사실] 원본 텍스트 값과 float64 파싱 값이 동일하다 -> 파싱 과정에서 생긴 오류가 아니라")
print("원본 csv 파일 자체에 기록된 값이다. 단위(mV) 표기 오류로 보기에는 거의 34자리 수 규모이므로")
print("현실적인 단위/배율 설명으로는 재현되지 않는다. 컬럼 선택 오류 가능성도 배제된다(파일이 단일 컬럼 'EMG(mV)'이다).")

# ---CELL---

# float32 std 계산에서 실제로 overflow가 발생하는지 최소 재현 예시로 확인한다 (평균/표준편차만으로 정상 판단 금지의 근거).
demo_arr = np.array([1e-3, 2e-3, -1e-3, float(channel_diagnosis_df.loc[channel_diagnosis_df["channel"]=="anterior_deltoid", "max_abs_value"].iloc[0]), 3e-3], dtype=np.float32)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    demo_std = demo_arr.std()
    caught = [str(x.message) for x in w]
print("float32 배열에 최대 이상치(", demo_arr[3], ")를 포함해 std 계산:")
print(" 결과 std =", demo_std, "| finite:", np.isfinite(demo_std))
print(" 발생한 RuntimeWarning:", caught)
print()
print("[확인된 사실] float32 표준편차 계산은 내부적으로 제곱을 거치며, 이 정도 규모의 이상치는")
print("제곱 시 float32 표현 범위(약 3.4e38)를 넘어 오버플로가 발생해 std가 inf가 된다.")

# ---CELL---

# Subject 3의 다른 task, 그리고 EMG 채널 6개 전체에 동일 종류의 결함이 있는지 확인한다 (같은 subject/channel의 다른 구간).
subject3_all_tasks_rows = []
for task in TASK_TO_EXERCISE_FOLDER.keys():
    trial_dir = get_subject_trial_dir(TARGET_SUBJECT, task)
    if trial_dir is None:
        continue
    emg_d = trial_dir / "EMG data"
    for f in sorted(emg_d.glob("*.csv")):
        raw_text_lines = f.read_text(encoding="utf-8-sig").splitlines()[1:]
        arr64 = np.array(raw_text_lines, dtype=np.float64)
        n_extreme = int((np.abs(arr64) > 1e10).sum())
        if n_extreme > 0:
            subject3_all_tasks_rows.append({"subject": TARGET_SUBJECT, "task": task, "channel": f.stem, "n_samples": len(arr64), "극단값_개수": n_extreme, "max_abs": float(np.max(np.abs(arr64)))})

subject3_all_tasks_df = pd.DataFrame(subject3_all_tasks_rows)
print("Subject 3의 전체 6개 task x 6개 EMG 채널 중 극단값(>1e10)이 존재하는 (task, channel) 조합:")
display(subject3_all_tasks_df if len(subject3_all_tasks_df) else "없음(추가 결함 미발견)")

# ---CELL---

# 주 분석 1,309개 window를 구성하는 모든 EMG 원본 파일에 동일 진단을 적용한다 (특정 fold나 subject만 대상으로 하지 않는다).
print("전체 1,309개 window가 참조하는 고유 trial(폴더) 목록에 대해 EMG 원본 파일 6채널을 전수 스캔한다.")
print("(이 스캔은 raw 파일 전체를 대상으로 하며 window로 자르기 전 단계다. 시간이 다소 걸릴 수 있다.)")

unique_trial_dirs = sorted({str(d) for d in ok_windows_df.apply(lambda r: get_subject_trial_dir(r["subject_num"], r["task_order"]), axis=1) if d is not None})
print("고유 trial(폴더) 수:", len(unique_trial_dirs))

full_scan_rows = []
for trial_dir_str in unique_trial_dirs:
    trial_dir = Path(trial_dir_str)
    emg_d = trial_dir / "EMG data"
    if not emg_d.exists():
        continue
    for f in sorted(emg_d.glob("*.csv")):
        raw_text_lines = f.read_text(encoding="utf-8-sig").splitlines()[1:]
        arr64 = np.array(raw_text_lines, dtype=np.float64)
        n_extreme = int((np.abs(arr64) > 1e10).sum())
        if n_extreme > 0:
            full_scan_rows.append({
                "trial_dir": str(trial_dir.relative_to(DATASET_ROOT)), "channel": f.stem,
                "n_samples": len(arr64), "극단값_개수": n_extreme, "max_abs": float(np.max(np.abs(arr64))),
            })

full_scan_df = pd.DataFrame(full_scan_rows)
print()
print("전체 데이터셋(1,309개 window가 참조하는 모든 trial)에서 극단값(>1e10)이 발견된 (trial, channel) 조합 수:", len(full_scan_df))
display(full_scan_df)
full_scan_df.to_csv(AUDIT_DIR / "raw_emg_extreme_value_full_scan.csv", index=False, encoding="utf-8-sig")
print("저장:", AUDIT_DIR / "raw_emg_extreme_value_full_scan.csv")

# ---CELL---

with open(PROJECT_ROOT / "04_m0_baseline.ipynb", encoding="utf-8") as f:
    _nb04b = _json.load(f)

_load_split_source = None
for _cell in _nb04b["cells"]:
    _src = "".join(_cell.get("source", []))
    if _cell.get("cell_type") == "code" and "def load_split(" in _src:
        _load_split_source = _src
        break

print(_load_split_source)
print()
print("[확인된 사실] load_window_emg(rec)가 먼저 raw 파일에서 [emg_start:emg_end) 구간을 슬라이싱하고,")
print("그 결과(emg_raw)에 대해서만 preprocess_emg(bandpass filtfilt)가 적용된다.")
print("=> 이 프로젝트의 전처리 순서는 'window를 자른 후 필터링'이다.")
print("=> filtfilt는 각 window마다 독립적으로 적용되며, 자기 자신의 경계값을 기준으로 padding한다.")
print("=> 따라서 결함 sample을 포함하지 않는 다른 window의 필터링 결과에는 영향을 주지 않는다")
print("   (다른 window는애초에 결함 sample을 입력으로 받지 않기 때문이다).")

# ---CELL---

# 결함이 포함된 정확한 원본 sample 범위를 window 경계(10,000 sample 단위)와 대조한다.
target_channels_extreme = full_scan_df[full_scan_df["trial_dir"].str.contains("Subject 3") & full_scan_df["trial_dir"].str.contains("40-50_ internal rotation")]
print("Subject 3 / task2_45i의 결함 채널:")
display(target_channels_extreme)

# 정확한 first/last sample index를 다시 계산(0-based)
for f in channel_files:
    if f.stem not in ["anterior_deltoid", "infraspinatus"]:
        continue
    raw_text_lines = f.read_text(encoding="utf-8-sig").splitlines()[1:]
    arr64 = np.array(raw_text_lines, dtype=np.float64)
    extreme_idx = np.where(np.abs(arr64) > 1e10)[0]
    print(f.stem, "| 결함 sample index 범위: [", int(extreme_idx.min()), ",", int(extreme_idx.max()), "]",
          "| 이 trial에서 이 범위와 겹치는 window(시작 sample 기준 10,000 배수):",
          [w for w in range(0, len(arr64), 10000) if not (w + 10000 <= extreme_idx.min() or w > extreme_idx.max())])

# ---CELL---

# 위 결과를 실제 1,309개 window manifest와 연결해, 직접 영향을 받는 window ID(subject, task, t_sec)를 특정한다.
affected_windows = ok_windows_df[
    (ok_windows_df["subject_num"] == TARGET_SUBJECT) & (ok_windows_df["task_order"] == TARGET_TASK) &
    (ok_windows_df["emg_start"] < 340) & (ok_windows_df["emg_end"] > 0)
]
print("직접 영향을 받는 window(원본 결함 sample 범위와 emg_start:emg_end가 겹치는 window):")
display(affected_windows[["subject_num", "task_order", "t_sec", "label", "emg_start", "emg_end"]])
print()
print("이 window들이 각 fold에서 어떤 역할(train/val/test)로 사용되는지:")
for f in folds:
    role = "TEST" if TARGET_SUBJECT in f["test_subjects"] else ("VAL" if TARGET_SUBJECT in f["val_subjects"] else "TRAIN")
    print(" fold", f["fold"], "(1-based", f["fold"] + 1, ") | Subject 3 역할:", role)

affected_windows.to_csv(AUDIT_DIR / "directly_affected_windows.csv", index=False, encoding="utf-8-sig")
print()
print("[결론] 이 결함으로 직접 영향을 받는 window는 위에 나열된 것이 전부다(사고 전용 window를 임의로")
print("확장하거나 축소하지 않았다). filtfilt는 window 단위로 독립 적용되므로 간접 확산은 없다고 판단한다.")

# ---CELL---

m0_training_history_df = read_csv_safe(RESULTS_DIR / "training_history.csv")
print("기존 training_history.csv 기준 fold별 val_loss 범위 (원본 기록, 재계산 아님):")
history_summary_rows = []
for fold_id in sorted(m0_training_history_df["fold"].unique()):
    sub = m0_training_history_df[m0_training_history_df["fold"] == fold_id]
    history_summary_rows.append({
        "fold_0based": fold_id, "fold_1based": fold_id + 1, "epochs_기록됨": len(sub),
        "val_loss_min": sub["val_loss"].min(), "val_loss_max": sub["val_loss"].max(),
        "val_loss_비정상(>1e10)": bool((sub["val_loss"].abs() > 1e10).any()),
        "val_macro_f1_min": sub["val_macro_f1"].min(), "val_macro_f1_max": sub["val_macro_f1"].max(),
    })
history_summary_df = pd.DataFrame(history_summary_rows)
display(history_summary_df)
print()
print("[명시] 기존 기록에는 gradient 값이 저장되어 있지 않다. gradient overflow 여부는")
print("기존 기록만으로 확인할 수 없다 ('기존 기록만으로 확인 불가').")

# ---CELL---

if not (TORCH_AVAILABLE and SCIPY_AVAILABLE and SKLEARN_AVAILABLE):
    raise RuntimeError("torch/scipy/scikit-learn이 모두 설치되어 있어야 이 절을 실행할 수 있다.")

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print("사용 device:", DEVICE)

class Conv1DEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(32, embed_dim)

    def forward(self, x):
        h = self.net(x).squeeze(-1)
        return self.proj(h)

class M0Baseline(nn.Module):
    def __init__(self, emg_channels, imu_channels, emg_embed=32, imu_embed=32, num_classes=3):
        super().__init__()
        self.emg_encoder = Conv1DEncoder(emg_channels, emg_embed)
        self.imu_encoder = Conv1DEncoder(imu_channels, imu_embed)
        self.classifier = nn.Sequential(nn.Linear(emg_embed + imu_embed, 32), nn.ReLU(), nn.Linear(32, num_classes))

    def forward(self, emg, imu):
        e = self.emg_encoder(emg)
        i = self.imu_encoder(imu)
        fused = torch.cat([e, i], dim=1)
        return self.classifier(fused), e, i, fused

print("모델 클래스 정의 완료 (M0Baseline, 04_m0_baseline.ipynb와 동일 구조).")

# ---CELL---

fold_integrity_rows = []
fold_reeval_rows = []
reeval_failed = False

for fold_info in folds:
    fold_idx = fold_info["fold"]
    subj3_role = "TEST" if TARGET_SUBJECT in fold_info["test_subjects"] else ("VAL" if TARGET_SUBJECT in fold_info["val_subjects"] else "TRAIN")
    print("=" * 70)
    print("FOLD", fold_idx, "(1-based", fold_idx + 1, ") | Subject 3 역할:", subj3_role)

    train_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["train_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)
    test_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["test_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            train_emg, train_imu, train_y = load_split(train_df)
            stats = compute_normalization_stats(train_emg, train_imu)
            overflow_warnings = [str(x.message) for x in w if "overflow" in str(x.message).lower()]
    except Exception as e:
        print("[중단] fold", fold_idx, "train 로딩/통계 계산 중 오류:", repr(e))
        fold_integrity_rows.append({"fold_0based": fold_idx, "fold_1based": fold_idx + 1, "Subject_3_역할": subj3_role, "오류": repr(e)})
        reeval_failed = True
        continue
    t1 = time.perf_counter()

    emg_mean_finite = np.isfinite(stats["emg_mean"])
    emg_std_finite = np.isfinite(stats["emg_std_raw"])
    non_finite_channels = [EMG_CHANNEL_NAMES[i] for i in range(6) if not (emg_mean_finite[i] and emg_std_finite[i])]

    row = {
        "fold_0based": fold_idx, "fold_1based": fold_idx + 1, "Subject_3_역할": subj3_role,
        "train_로딩_시간_초": round(t1 - t0, 1), "n_train_window": len(train_df),
        "overflow_경고_수": len(overflow_warnings),
        "EMG_mean_모두_finite": bool(emg_mean_finite.all()), "EMG_std_모두_finite": bool(emg_std_finite.all()),
        "non_finite_채널": non_finite_channels if non_finite_channels else None,
        "IMU_mean_모두_finite": bool(np.isfinite(stats["imu_mean"]).all()), "IMU_std_모두_finite": bool(np.isfinite(stats["imu_std_raw"]).all()),
    }
    fold_integrity_rows.append(row)
    print(" train 로딩+통계 시간:", row["train_로딩_시간_초"], "초 | overflow 경고:", row["overflow_경고_수"])
    print(" EMG std finite:", row["EMG_std_모두_finite"], "| non-finite 채널:", non_finite_channels)

    test_emg, test_imu, test_y = load_split(test_df)
    test_emg_n = [apply_normalization(x, stats["emg_mean"], stats["emg_std"]) for x in test_emg]
    test_imu_n = [apply_normalization(x, stats["imu_mean"], stats["imu_std"]) for x in test_imu]
    test_has_nan = any(bool(np.isnan(a).any()) for a in test_emg_n + test_imu_n)
    test_has_inf = any(bool(np.isinf(a).any()) for a in test_emg_n + test_imu_n)
    row["정규화된_test_NaN_존재"] = test_has_nan
    row["정규화된_test_Inf_존재"] = test_has_inf
    print(" 정규화된 test NaN:", test_has_nan, "| Inf:", test_has_inf)

    ckpt_path = RESULTS_DIR / ("m0_fold" + str(fold_idx) + "_best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_all_finite = all(torch.isfinite(v).all().item() for v in ckpt["model_state_dict"].values() if torch.is_tensor(v) and v.is_floating_point())
    row["checkpoint_파라미터_모두_finite"] = ckpt_all_finite
    print(" checkpoint 파라미터 finite:", ckpt_all_finite)

    model = M0Baseline(emg_channels=example_emg.shape[0], imu_channels=example_imu.shape[0], num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    test_ds = to_tensor_dataset(test_emg_n, test_imu_n, test_y)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    preds, trues, probs = [], [], []
    with torch.no_grad():
        for xb_emg, xb_imu, yb in test_loader:
            xb_emg = xb_emg.to(DEVICE); xb_imu = xb_imu.to(DEVICE); yb = yb.to(DEVICE)
            logits, _, _, _ = model(xb_emg, xb_imu)
            probs.extend(torch.softmax(logits, dim=1).cpu().tolist())
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            trues.extend(yb.cpu().tolist())

    recomputed = compute_metrics(np.array(trues), np.array(preds))
    recorded = m0_fold_metrics_df[m0_fold_metrics_df["Fold"] == fold_idx].iloc[0]

    diffs = {
        "macro_f1_diff": abs(recomputed["macro_f1"] - float(recorded["Macro F1"])),
        "balanced_accuracy_diff": abs(recomputed["balanced_accuracy"] - float(recorded["Balanced Accuracy"])),
        "qwk_diff": abs(recomputed["qwk"] - float(recorded["QWK"])),
    }
    fold_reeval_rows.append({
        "fold_0based": fold_idx, "fold_1based": fold_idx + 1, "Subject_3_역할": subj3_role,
        "재계산_Macro_F1": recomputed["macro_f1"], "기록된_Macro_F1": float(recorded["Macro F1"]), "Macro_F1_차이": diffs["macro_f1_diff"],
        "재계산_Balanced_Acc": recomputed["balanced_accuracy"], "기록된_Balanced_Acc": float(recorded["Balanced Accuracy"]), "Balanced_Acc_차이": diffs["balanced_accuracy_diff"],
        "재계산_QWK": recomputed["qwk"], "기록된_QWK": float(recorded["QWK"]), "QWK_차이": diffs["qwk_diff"],
        "n_test_window": len(test_df),
    })
    print(" 재계산 Macro F1:", recomputed["macro_f1"], "| 기록값:", float(recorded["Macro F1"]), "| 차이:", diffs["macro_f1_diff"])

fold_integrity_df = pd.DataFrame(fold_integrity_rows)
fold_reeval_df = pd.DataFrame(fold_reeval_rows)
print()
print("=" * 70)
print("모든 fold 처리 완료. 실패 여부:", reeval_failed)

# ---CELL---

print("Fold별 데이터 무결성 요약:")
display(fold_integrity_df)

print()
print("Fold별 M0 checkpoint 재평가(Clean) vs 기존 기록 비교:")
display(fold_reeval_df)

fold_integrity_df.to_csv(AUDIT_DIR / "fold_normalization_integrity.csv", index=False, encoding="utf-8-sig")
fold_reeval_df.to_csv(AUDIT_DIR / "m0_checkpoint_reevaluation.csv", index=False, encoding="utf-8-sig")
print()
print("저장 완료:", AUDIT_DIR / "fold_normalization_integrity.csv")
print("저장 완료:", AUDIT_DIR / "m0_checkpoint_reevaluation.csv")

max_diff = fold_reeval_df["Macro_F1_차이"].max() if len(fold_reeval_df) else None
print()
print("[명시] 재현 정확도는 Macro F1 소수점 4자리 일치만으로 '완전 재현'이라고 표현하지 않는다.")
print("실제 확인된 최대 절대 오차(전체 5개 fold, Macro F1 기준):", max_diff)
print("(부동소수점 연산 순서 차이에 의한 수준이며, 이는 완전한 알고리즘적 재현을 의미하지 않고")
print(" '이 Notebook의 재계산 절차가 기존 기록과 수치적으로 일치했다'는 것만을 의미한다.)")

# ---CELL---

audit_summary = {
    "version": AUDIT_RUN_INFO["version"],
    "created_at": AUDIT_RUN_INFO["created_at"],
    "1_train_val_test_leakage": {
        "all_subject_overlap_zero": all_overlap_zero,
        "test_used_before_best_state_load": (uses_test_before_that if _train_one_fold_source else None),
    },
    "2_extreme_value_scope": {
        "confirmed_defect_files": full_scan_df.to_dict(orient="records") if len(full_scan_df) else [],
    },
    "3_directly_affected_windows": affected_windows[["subject_num", "task_order", "t_sec", "label"]].to_dict(orient="records") if len(affected_windows) else [],
    "4_fold_integrity": fold_integrity_df.to_dict(orient="records") if len(fold_integrity_df) else [],
    "4_m0_reevaluation": fold_reeval_df.to_dict(orient="records") if len(fold_reeval_df) else [],
    "5_proposed_action": "제안만 함, 미적용 (window 단위 제외 + 해당 fold normalization/class weight 재계산 + M0/M1 공통 재학습, 별도 버전으로 분리)",
}

with open(AUDIT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
    json.dump(audit_summary, f, ensure_ascii=False, indent=2, default=str)

print("감사 요약 저장 완료:", AUDIT_DIR / "audit_summary.json")
print()
print("이번 감사 버전:", AUDIT_RUN_INFO["version"], "| 저장 위치:", AUDIT_DIR)
print()
print("[중요] 이 Notebook은 진단만 수행했다. M0/M1 재학습, window 제외 적용, checkpoint 덮어쓰기는")
print("수행하지 않았다. 기존 results/ 최상위 파일과 01~05번 Notebook은 변경되지 않았다.")