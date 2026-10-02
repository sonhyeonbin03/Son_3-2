# 04b_m0_baseline_data_integrity_v2.ipynb 생성 스크립트.
# Notebook을 수정하려면 이 스크립트를 고치고 새 파일명으로 재생성하는 것을 원칙으로 한다.
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "04b_m0_baseline_data_integrity_v2.ipynb"
cells = []


def md(s):
    cells.append(new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(new_code_cell(s.strip("\n")))


# ----------------------------------------------------------------------------------------------
md(r'''
# 04b. 정정 M0 Baseline (데이터 결함 정정판, EMG + IMU, fixed late fusion)

`05a_data_integrity_audit.ipynb`가 확인한 Subject 3 EMG 원본의 비정상 극단값(약 1e34)으로 인해,
기존 `04_m0_baseline.ipynb`의 M0 결과는 **데이터 결함이 포함된 과거 결과**가 되었다. 이 Notebook은
승인된 범위 안에서만 M0를 정정해 다시 학습한다.

**정정 범위 (승인된 것만)**
- 결함 window **2개**를 정확한 ID로 제외한다: `S03|task2_45i|t010`(EMG 원본 극단값, 05a 감사), `S27|task1_35i|t060`(IMU Sternum acc 원본 극단값 2 sample, 이번 세션 진단). 다른 window, subject, trial은 제외하지 않는다.
- 최종 manifest는 1,307개(Low 231 / Moderate 367 / High 709)다. 중간 정정본(1,308개)과 그 검증 결과는 `results/data_integrity_v2/manifest/`, `verification/`에 이력으로 보존하고, 최종본은 `manifest_final_1307/`, `verification_final_1307/`, `m0_final_1307/`에 따로 저장한다.
- 각 fold의 normalization 통계와 class weight를 **정정 manifest의 실제 학습용 train**만으로 다시 계산한다.
- normalization 통계는 float64로 누산한다. 통계·전처리·정규화 결과의 finite 여부를 검사한다.
- loss·출력·파라미터의 비정상 수치는 기록만 하지 않고 **명시적으로 실패 처리**한다(fold를 건너뛰거나 정상 완료로 집계하지 않는다).
- fold별 seed = 42 + fold_0based, 각 fold 시작 시 seed 재설정 후 모델·optimizer를 새로 생성한다.

**유지하는 것**: M0 구조(파라미터 18,467개), 입력 채널·window 길이, 전처리 순서와 filter(bandpass 20–270 Hz, 4차, filtfilt),
optimizer/lr/batch size/loss/class weight 산식/AMP/max_epochs/patience, validation Macro F1 기반 best checkpoint 선택.

**하지 않는 것**: |z-score| 기준 추가 제외, clipping, `nan_to_num`, M1/SQI/gate, 추가 튜닝, 원본 데이터 및 기존 결과 수정.

Test는 학습·early stopping·checkpoint 선택에 사용하지 않는다. validation으로 고른 best checkpoint를 복원한 뒤 fold별 Test를 1회 평가한다.
''')

md(r'''
## 정정 기록 (Test 사용 문자열 검사, 기존 결과의 성격)

- `05a` 감사 결과의 `test_used_before_best_state_load = true`는 **문자열 검사 오탐**이었다. 05a는 `train_one_fold` 소스에서
  `model.load_state_dict(best_state)` **앞에** 문자열 `test_loader`가 나오는지만 검사했다. 실제로는 `test_loader`가 앞쪽에서 **생성**(DataLoader 구성)만 되고,
  test를 **순회(추론)** 하는 코드는 `load_state_dict(best_state)` 뒤에만 있다. epoch 루프의 early stopping과 best checkpoint 선택은 validation Macro F1만 사용했다.
  (코드 검토 결과이며, 기존 감사 파일은 덮어쓰지 않았다.)
- 기존 M0(Macro F1 평균 0.4049)는 Subject 3 결함 데이터가 포함된 과거 결과다. fold 2(1-based)는 train normalization std가 inf가 되어 EMG 2채널이 0으로 정규화되었다.
  `05a`가 저장한 fold별 normalization 검사 결과는 **결함 포함 데이터** 기준이므로 이 Notebook의 검증 결과로 재사용하지 않고, 정정 manifest로 5개 fold를 새로 계산한다.
- **두 번째 제외 window (`S27|task1_35i|t060`)와 정정 이력**: 원본 `Subject 27/IMU data/Sternum/acc_sternum.csv`의 idx 5090–5091(trial 상대시각 50.90–50.91 s, 100 Hz) 두 sample에서
  세 축이 143,956.5/12,700.1/-9,416.2, -143,925.7/-12,876.4/9,444.1 m/s²(부호 반대, 벡터 크기 약 144,800 m/s²)다. 같은 파일의 나머지 값은 약 7/-1/6.5 m/s² 규모이고 인접 sample 차이 최대는 1.04 m/s²,
  같은 시각의 다른 IMU·EMG 채널은 정상 범위다. 원본 텍스트와 float64 파싱값이 같고 파일 전체에 파싱 오류·NaN이 없어 열 선택·단위·파싱 문제는 배제된다. 이 sample을 포함하는 window는 이 하나뿐이다.
  결함 window를 포함하면 fold 1(1-based)의 Sternum acc std가 [220.9, 19.6, 14.5]로, 제외 진단값 [0.63, 0.60, 0.97]의 350/33/15배가 된다.
  장비 full scale(±160 m/s²)은 원문을 확인하지 못해 확정 근거로 쓰지 않는다. **결함의 근본 원인은 확정하지 못했다.**
  이 결함은 첫 M0 학습과 Test 결과를 본 **이후**에 발견되었고, 데이터 정정은 그 이후에 이루어졌다는 이력을 유지한다(정정 기준은 원본값의 물리적 타당성이며 Test 성능이 아니다).
  극단값 검사를 통과했다는 사실이 모든 신호의 정상 품질을 보증하지는 않는다. 검사는 극단 크기만 본다(작은 스파이크 등은 검사하지 않았다).
- 기존 M0와 달라진 재현성 관리: 기존에는 seed 42를 14.8절에서 한 번만 설정했다. 이 Notebook은 fold마다 `42 + fold_0based`로 다시 설정한다. 향후 정정 M1에도 같은 규칙을 적용한다.
  따라서 정정 전후 결과 차이에는 데이터 정정뿐 아니라 seed 관리 방식·float64 통계 누산 차이가 섞여 있으며, 이 차이를 modality dropout이나 모델 개선 효과로 해석하지 않는다.
''')

# ----------------------------------------------------------------------------------------------
md("## 0. 환경 준비")

code(r'''
import sys
import re
import gc
import json
import time
import random
import platform
import warnings
import traceback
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
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 실행 중 발생하는 모든 warning을 화면에 그대로 보여주면서 목록에도 기록한다(요약 셀과 run_warnings.txt에 사용).
RUN_WARNINGS = []
_orig_showwarning = warnings.showwarning
def _record_warning(message, category, filename, lineno, file=None, line=None):
    RUN_WARNINGS.append(category.__name__ + ": " + str(message) + " (" + Path(filename).name + ":" + str(lineno) + ")")
    _orig_showwarning(message, category, filename, lineno, file, line)
warnings.showwarning = _record_warning
warnings.simplefilter("always")

print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__,
      "| sklearn", sklearn.__version__, "| matplotlib", matplotlib.__version__, "| torch", torch.__version__)
''')

code(r'''
PROJECT_ROOT = Path("D:/홍성우/설계/3-2설계")
DATASET_ROOT = PROJECT_ROOT / "WSD4FEDSRM"
EMG_IMU_PPG_ROOT = DATASET_ROOT / "EMG, IMU, and PPG data"
OLD_RESULTS_DIR = PROJECT_ROOT / "results"                                   # 기존 M0 결과(읽기 전용, 덮어쓰지 않는다)
AUDIT_V1_DIR = OLD_RESULTS_DIR / "data_integrity_audit" / "v1"                # 05a 감사 결과(읽기 전용)
V2_DIR = OLD_RESULTS_DIR / "data_integrity_v2"                                # 정정 결과 루트
# 중간 정정본(1,308개: S03 window만 제외)의 manifest/검증 결과: 이력으로 보존하며 읽기 전용(비교용)으로만 쓴다.
INTERMEDIATE_MANIFEST_DIR = V2_DIR / "manifest"
INTERMEDIATE_VERIF_DIR = V2_DIR / "verification"
# 최종본(1,307개: S03 + S27 window 제외)은 아래 별도 폴더에 저장한다(중간본 캐시·통계를 재사용하지 않는다).
MANIFEST_DIR = V2_DIR / "manifest_final_1307"
VERIF_DIR = V2_DIR / "verification_final_1307"
M0_DIR = V2_DIR / "m0_final_1307"                                             # 정정 M0 학습 결과 저장 위치

# ---- 실행 플래그 ------------------------------------------------------------------------------
# True이면 아래 검증(manifest/split/normalization/파라미터/GPU smoke)이 모두 통과한 경우에만 정정 M0 5-fold 전체 학습을 수행한다.
# 이미 results/data_integrity_v2/m0_final_1307/ 에 완료된 결과가 있으면 재학습하지 않고 저장된 결과로 요약만 출력한다.
# 미완료(중간 실패) 결과가 있으면 덮어쓰지 않고 중단한다.
RUN_FULL_M0_V2_TRAINING = True
# ---------------------------------------------------------------------------------------------

EMG_RATE_HZ = 1000
IMU_RATE_HZ = 100
TASK_TO_EXERCISE_FOLDER = {
    "task1_35i": "30-40_ internal rotation",
    "task2_45i": "40-50_ internal rotation",
    "task3_55i": "50-60_ internal rotation",
    "task4_35e": "30-40_ external rotation",
    "task5_45e": "40-50_ external rotation",
    "task6_55e": "50-60_ external rotation",
}
CLASS_ORDER = ["Low", "Moderate", "High"]
LABEL_TO_IDX = {"Low": 0, "Moderate": 1, "High": 2}
NUM_CLASSES = 3

# 04_m0_baseline.ipynb 1절에서 선택·확정된 값을 그대로 고정한다(재선택하지 않는다).
FINAL_BANDPASS = (20.0, 270.0)
BANDPASS_ORDER = 4

N_FOLDS = 5
FOLD_SEED = 42
VAL_SEED = 123
VAL_FRACTION = 0.2

# 승인된 제외 window 2개. 이 2개 외에는 어떤 window도 제외하지 않는다.
APPROVED_EXCLUSIONS = [
    {"subject_num": 3, "task_order": "task2_45i", "t_sec": 10, "source": "05a 감사(EMG 원본 극단값)"},
    {"subject_num": 27, "task_order": "task1_35i", "t_sec": 60, "source": "IMU 진단(Sternum acc 원본 극단값 2 sample, Work 승인)"},
]
INTERMEDIATE_EXCLUSION = APPROVED_EXCLUSIONS[0]      # 중간 정정본(1,308개)에서 제외한 window
FINAL_ONLY_EXCLUSION = APPROVED_EXCLUSIONS[1]        # 최종본에서 추가로 제외한 window

EXPECTED = {
    "n_windows_before": 1309, "n_windows_intermediate": 1308, "n_windows_after": 1307,
    "class_counts_after": {"Low": 231, "Moderate": 367, "High": 709},
    # (train, validation, test) window 수, fold_0based 순서
    "fold_window_counts_after": [(848, 210, 249), (821, 225, 261), (834, 194, 279), (842, 185, 280), (835, 234, 238)],
    "n_subjects": 34, "n_params": 18467, "emg_shape": (6, 10000), "imu_shape": (54, 1000),
}
# 극단적으로 큰 raw 값을 조용히 통과시키지 않기 위한 느슨한 경보용 상한(값을 바꾸거나 제외하지 않고 실패만 시킨다).
# 이 검사를 통과했다는 것이 신호 품질이 정상이라는 보증은 아니다(S27 IMU 결함은 이 상한 아래였다). 그래서 최종 manifest는 window별
# raw 최대값(window_raw_range)과 정규화 후 최대 |값|(normalized_max_abs_*)을 함께 저장해 사람이 확인할 수 있게 한다.
RAW_ABS_SANITY_BOUND = 1e6

TRAIN_CONFIG = {
    "seed_base": FOLD_SEED,                 # fold별 seed = seed_base + fold_0based
    "batch_size": 32,
    "learning_rate": 1e-3,
    "optimizer": "Adam",
    "weight_decay": 1e-4,
    "max_epochs": 30,
    "early_stopping_patience": 5,
    "use_class_weight": True,
    "use_amp": True,                        # 04의 GPU smoke test에서 확정된 값. 이 Notebook의 smoke test가 다시 안정성을 확인한다.
    "num_workers": 0,
    "pin_memory": True,
    "max_consecutive_skipped_steps": 10,    # GradScaler의 정상적인 overflow step skip과 지속적 수치 오류를 구분하는 기준
    "max_epoch_skipped_fraction": 0.5,
}

ARTIFACT_LOG = []

def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def _nl(s):
    return s.replace("\r\n", "\n")

def write_once_text(path, text, encoding="utf-8"):
    # 없으면 생성, 있으면 내용이 완전히 같을 때만 재사용, 다르면 덮어쓰지 않고 오류를 낸다.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _nl(text)
    if path.exists():
        old = _nl(path.read_text(encoding="utf-8-sig"))
        if old == text:
            ARTIFACT_LOG.append((str(path), "기존 파일과 동일 - 재사용"))
            return "identical"
        raise FileExistsError("기존 파일과 내용이 다르다. 조용히 덮어쓰지 않는다: " + str(path))
    path.write_text(text, encoding=encoding)
    ARTIFACT_LOG.append((str(path), "새로 생성"))
    return "created"

def write_once_csv(df, path):
    return write_once_text(path, df.to_csv(index=False), encoding="utf-8-sig")

def write_once_json(obj, path):
    return write_once_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=str))

print("정정 결과 루트:", V2_DIR, "| exists:", V2_DIR.exists())
print("정정 M0 결과 폴더:", M0_DIR, "| exists:", M0_DIR.exists())
print("RUN_FULL_M0_V2_TRAINING =", RUN_FULL_M0_V2_TRAINING)
print("[주의] 원본 WSD4FEDSRM 폴더와 기존 results/ 최상위 파일은 이 Notebook에서 읽기만 한다.")
''')

code(r'''
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")
print("torch.cuda.is_available():", CUDA_AVAILABLE, "| torch.version.cuda:", torch.version.cuda)
if CUDA_AVAILABLE:
    print("GPU:", torch.cuda.get_device_name(0), "| total memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2))
else:
    print("[중요] CUDA를 사용할 수 없다. CPU로 자동 전환해 학습하지 않는다(GPU smoke test와 본 학습은 실패 처리된다).")
TRAIN_CONFIG["pin_memory"] = bool(CUDA_AVAILABLE)

ENV_INFO = {
    "python": sys.version.split()[0], "platform": platform.platform(),
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
    "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": CUDA_AVAILABLE,
    "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None,
}
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 1. 정정 Window Manifest

기존 `04_m0_baseline.ipynb` 2절과 동일한 방식(RPE 이벤트 → 파일 길이 확인)으로 window를 전수 재구성한다.
재구성한 1,309개가 기존 M0 OOF 예측(`results/oof_predictions.csv`)의 window 집합과 정확히 같은지 확인한 뒤,
`05a`가 확인한 window와 IMU 진단으로 확인된 window, 승인된 2개만 정확한 ID로 제외한다.
''')

code(r'''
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

def get_subject_trial_dir(subject_num, task_order):
    folder_name = TASK_TO_EXERCISE_FOLDER.get(task_order)
    if folder_name is None:
        return None
    sub_dir = EMG_IMU_PPG_ROOT / folder_name / ("Subject " + str(int(subject_num)))
    return sub_dir if sub_dir.exists() else None

def extract_subject_num(label):
    m = re.match("^subject_([0-9]+)$", str(label).strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None

def build_trial_file_index(trial_dir):
    emg_dir = trial_dir / "EMG data"
    imu_dir = trial_dir / "IMU data"
    emg_rows = {}
    for f in (sorted(emg_dir.glob("*.csv")) if emg_dir.exists() else []):
        emg_rows[f.name] = count_data_rows(f)
    imu_rows = {}
    if imu_dir.exists():
        for pos_dir in sorted(p for p in imu_dir.iterdir() if p.is_dir()):
            for f in sorted(pos_dir.glob("*.csv")):
                imu_rows[pos_dir.name + "/" + f.name] = count_data_rows(f)
    return emg_rows, imu_rows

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
    return None  # 운영 정의 범위(6-20) 밖의 값은 라벨을 부여하지 않는다

def make_window_id(subject_num, task_order, t_sec):
    return "S" + str(int(subject_num)).zfill(2) + "|" + str(task_order) + "|t" + str(int(t_sec)).zfill(3)

rpe_raw_df = read_csv_safe(DATASET_ROOT / "Borg data" / "borg_data.csv")
rpe_df = rpe_raw_df.copy()
rpe_df["subject"] = rpe_df["subject"].ffill()
rpe_df["subject_num"] = rpe_df["subject"].apply(extract_subject_num)
rpe_df = rpe_df.sort_values(["subject_num", "task_order"], kind="stable").reset_index(drop=True)
ALL_SUBJECTS = sorted(int(s) for s in rpe_df["subject_num"].dropna().unique().tolist())
print("전체 subject 수:", len(ALL_SUBJECTS))
assert len(ALL_SUBJECTS) == EXPECTED["n_subjects"], "subject 수가 예상과 다르다"

sec_cols = [c for c in rpe_df.columns if re.match("^[0-9]+_sec", c.strip())]
sec_cols_sorted = sorted(sec_cols, key=lambda c: int(re.match("^([0-9]+)_sec", c.strip()).group(1)))
sec_values_sorted = [int(re.match("^([0-9]+)_sec", c.strip()).group(1)) for c in sec_cols_sorted]
HAS_BEFORE_TASK = "before_task" in rpe_df.columns

event_rows = []
for _, row in rpe_df.iterrows():
    subject_num = row["subject_num"]
    task_order = row["task_order"]
    if pd.isna(subject_num) or pd.isna(task_order):
        continue
    if HAS_BEFORE_TASK and pd.notna(row["before_task"]):
        event_rows.append({"subject_num": int(subject_num), "task_order": task_order, "t_sec": 0, "rpe_value": row["before_task"]})
    for sec, col in zip(sec_values_sorted, sec_cols_sorted):
        if pd.notna(row[col]):
            event_rows.append({"subject_num": int(subject_num), "task_order": task_order, "t_sec": sec, "rpe_value": row[col]})
rpe_events_df = pd.DataFrame(event_rows).sort_values(["subject_num", "task_order", "t_sec"], kind="stable").reset_index(drop=True)
print("전체 RPE 기록(이벤트) 수:", len(rpe_events_df))
''')

code(r'''
window_rows = []
trial_cache = {}
for _, ev in rpe_events_df.iterrows():
    subject_num = int(ev["subject_num"])
    task_order = ev["task_order"]
    t_sec = ev["t_sec"]
    rec = {"subject_num": subject_num, "task_order": task_order, "t_sec": t_sec, "rpe_value": ev["rpe_value"], "status": None, "reason": ""}
    if t_sec < 10:
        rec["status"] = "제외"; rec["reason"] = "RPE 시점이 10초 미만"
        window_rows.append(rec); continue
    trial_dir = get_subject_trial_dir(subject_num, task_order)
    if trial_dir is None:
        rec["status"] = "제외"; rec["reason"] = "subject/task/file 연결 실패"
        window_rows.append(rec); continue
    key = str(trial_dir)
    if key not in trial_cache:
        trial_cache[key] = build_trial_file_index(trial_dir)
    emg_rows, imu_rows = trial_cache[key]
    if not emg_rows or not imu_rows:
        rec["status"] = "제외"; rec["reason"] = "subject/task/file 연결 실패"
        window_rows.append(rec); continue
    emg_end = round(t_sec * EMG_RATE_HZ)
    imu_end = round(t_sec * IMU_RATE_HZ)
    short_emg = [n for n, r in emg_rows.items() if r is None or r < emg_end]
    short_imu = [n for n, r in imu_rows.items() if r is None or r < imu_end]
    if short_emg or short_imu:
        rec["status"] = "제외"; rec["reason"] = "파일 길이 부족"
        window_rows.append(rec); continue
    rec["status"] = "OK"
    rec["trial_dir"] = trial_dir
    rec["emg_start"] = round((t_sec - 10) * EMG_RATE_HZ); rec["emg_end"] = emg_end
    rec["imu_start"] = round((t_sec - 10) * IMU_RATE_HZ); rec["imu_end"] = imu_end
    window_rows.append(rec)

window_audit_df = pd.DataFrame(window_rows)
print("status 분포:")
print(window_audit_df["status"].value_counts())

ok_windows_full_df = window_audit_df[window_audit_df["status"] == "OK"].copy().reset_index(drop=True)
ok_windows_full_df["label"] = ok_windows_full_df["rpe_value"].apply(label_from_rpe)
for _col in ["subject_num", "emg_start", "emg_end", "imu_start", "imu_end", "t_sec"]:
    ok_windows_full_df[_col] = ok_windows_full_df[_col].astype(int)
ok_windows_full_df["window_id"] = [make_window_id(s, k, t) for s, k, t in zip(ok_windows_full_df["subject_num"], ok_windows_full_df["task_order"], ok_windows_full_df["t_sec"])]

print("정정 전 정상 10초 window 수:", len(ok_windows_full_df), "| 라벨 미부여:", int(ok_windows_full_df["label"].isna().sum()))
print("정정 전 클래스 분포:", ok_windows_full_df["label"].value_counts().to_dict())
assert len(ok_windows_full_df) == EXPECTED["n_windows_before"], "정정 전 window 수가 1,309개가 아니다"
assert ok_windows_full_df["window_id"].is_unique
''')

code(r'''
# (1) 재구성한 정정 전 manifest가 기존 M0 OOF 예측의 window 집합과 같은지 확인한다.
old_oof_df = read_csv_safe(OLD_RESULTS_DIR / "oof_predictions.csv")
old_ids = set(zip(old_oof_df["subject"].astype(int), old_oof_df["task"], old_oof_df["t_sec"].astype(int)))
full_ids = set(zip(ok_windows_full_df["subject_num"], ok_windows_full_df["task_order"], ok_windows_full_df["t_sec"]))
print("기존 M0 OOF window 수:", len(old_oof_df), "| 재구성 manifest window 수:", len(full_ids))
if old_ids != full_ids:
    raise RuntimeError("재구성한 manifest가 기존 OOF window 집합과 다르다. only_old=" + str(sorted(old_ids - full_ids)[:5]) + " only_new=" + str(sorted(full_ids - old_ids)[:5]))
print("재구성 manifest == 기존 OOF window 집합: True")

# (2) 05a 감사가 확인한 결함 window가 승인된 첫 번째 window와 정확히 같은지 확인한다.
audit_affected_df = read_csv_safe(AUDIT_V1_DIR / "directly_affected_windows.csv")
audit_ids = set(zip(audit_affected_df["subject_num"].astype(int), audit_affected_df["task_order"], audit_affected_df["t_sec"].astype(int)))
def _eid(e):
    return (e["subject_num"], e["task_order"], e["t_sec"])
approved_ids = {_eid(e) for e in APPROVED_EXCLUSIONS}
print("05a 감사의 직접 영향 window:", sorted(audit_ids))
if audit_ids != {_eid(INTERMEDIATE_EXCLUSION)} or len(audit_affected_df) != 1:
    raise RuntimeError("05a 감사 결과가 승인된 첫 번째 제외 window와 다르다: " + str(sorted(audit_ids)))

# 두 번째 window의 원본 근거를 해당 원본 구간에서 직접 다시 확인한다(작은 파일 1개 읽기, 전체 스캔 아님).
S27_FILE = EMG_IMU_PPG_ROOT / "30-40_ internal rotation" / "Subject 27" / "IMU data" / "Sternum" / "acc_sternum.csv"
s27_df = read_csv_safe(S27_FILE)
s27_a = s27_df.to_numpy(dtype=np.float64)
s27_bad_idx = np.where((np.abs(s27_a) > 1e3).any(axis=1))[0].tolist()
print("S27 Sternum acc: |x|>1e3인 sample index:", s27_bad_idx, "| 열:", list(s27_df.columns))
if s27_bad_idx != [5090, 5091]:
    raise RuntimeError("S27 Sternum acc의 이상 sample이 진단 결과(idx 5090, 5091)와 다르다: " + str(s27_bad_idx))
S27_EVIDENCE_VALUES = {"idx5090": s27_a[5090].tolist(), "idx5091": s27_a[5091].tolist(),
                       "neighbor_max_abs_excluding_defect": float(np.abs(np.delete(s27_a, s27_bad_idx, axis=0)).max()), "n_rows": int(len(s27_a))}
print("  idx5090:", S27_EVIDENCE_VALUES["idx5090"], "| idx5091:", S27_EVIDENCE_VALUES["idx5091"], "| 결함 2 sample 제외 파일 최대|x|:", S27_EVIDENCE_VALUES["neighbor_max_abs_excluding_defect"])
containing = ok_windows_full_df[(ok_windows_full_df["subject_num"] == 27) & (ok_windows_full_df["task_order"] == "task1_35i")
                                & (ok_windows_full_df["imu_start"] <= 5091) & (ok_windows_full_df["imu_end"] > 5090)]
print("  idx 5090-5091을 포함하는 window:", containing["window_id"].tolist())
if containing["window_id"].tolist() != ["S27|task1_35i|t060"]:
    raise RuntimeError("결함 sample을 포함하는 window가 S27|task1_35i|t060 하나가 아니다: " + str(containing["window_id"].tolist()))

# (3) 정확한 ID 2개만 제외한다.
exclude_mask = pd.Series(False, index=ok_windows_full_df.index)
for e in APPROVED_EXCLUSIONS:
    m = ((ok_windows_full_df["subject_num"] == e["subject_num"]) & (ok_windows_full_df["task_order"] == e["task_order"]) & (ok_windows_full_df["t_sec"] == e["t_sec"]))
    if int(m.sum()) != 1:
        raise RuntimeError("제외 대상이 정확히 1개가 아니다: " + str(e) + " -> " + str(int(m.sum())))
    exclude_mask = exclude_mask | m
if int(exclude_mask.sum()) != len(APPROVED_EXCLUSIONS):
    raise RuntimeError("제외 대상 수가 승인된 수와 다르다: " + str(int(exclude_mask.sum())))
excluded_rows_df = ok_windows_full_df[exclude_mask].copy()
ok_windows_df = ok_windows_full_df[~exclude_mask].reset_index(drop=True)

after_ids = set(zip(ok_windows_df["subject_num"], ok_windows_df["task_order"], ok_windows_df["t_sec"]))
set_diff = full_ids - after_ids
print("최종 window 수:", len(ok_windows_df), "| 차집합(정정 전-최종):", sorted(set_diff))
if set_diff != approved_ids or len(after_ids) != len(ok_windows_df):
    raise RuntimeError("정확한 window ID 차집합이 승인된 2개와 다르다: " + str(sorted(set_diff)))
if len(ok_windows_df) != EXPECTED["n_windows_after"]:
    raise RuntimeError("최종 window 수가 예상(1,307)과 다르다: " + str(len(ok_windows_df)))

class_counts_after = ok_windows_df["label"].value_counts().to_dict()
print("최종 클래스 분포:", {k: class_counts_after.get(k) for k in CLASS_ORDER})
if {k: int(class_counts_after.get(k, 0)) for k in CLASS_ORDER} != EXPECTED["class_counts_after"]:
    raise RuntimeError("최종 클래스 분포가 예상과 다르다. 숫자를 맞추지 않고 원인을 확인해야 한다: " + str(class_counts_after))
print("제외된 window:", excluded_rows_df["window_id"].tolist(), "| label:", excluded_rows_df["label"].tolist(), "| RPE:", excluded_rows_df["rpe_value"].tolist())

# 중간 정정본(1,308개) manifest 이력과의 관계 확인: 최종본 = 중간본 - S27 window, 중간본 = 정정 전 - S03 window
inter_manifest = read_csv_safe(INTERMEDIATE_MANIFEST_DIR / "window_manifest_corrected_1308.csv")
inter_wids = set(inter_manifest["window_id"])
final_wids = set(ok_windows_df["window_id"])
INTERMEDIATE_RELATION_OK = (
    len(inter_wids) == EXPECTED["n_windows_intermediate"]
    and inter_wids == set(ok_windows_full_df["window_id"]) - {make_window_id(3, "task2_45i", 10)}
    and final_wids == inter_wids - {make_window_id(27, "task1_35i", 60)}
)
print("중간 1,308 manifest 이력과의 관계(최종 = 중간 - S27 t060) 확인:", INTERMEDIATE_RELATION_OK)
if not INTERMEDIATE_RELATION_OK:
    raise RuntimeError("최종 manifest와 중간 1,308 manifest의 관계가 예상과 다르다")

# (4) manifest 저장(덮어쓰지 않음). trial_dir은 데이터셋 루트 기준 상대 경로로 저장한다.
manifest_cols = ["window_id", "subject_num", "task_order", "t_sec", "rpe_value", "label", "emg_start", "emg_end", "imu_start", "imu_end"]
def _manifest_frame(df):
    out = df[manifest_cols].copy()
    out["trial_dir"] = [str(Path(p).relative_to(DATASET_ROOT)) for p in df["trial_dir"]]
    return out
write_once_csv(_manifest_frame(ok_windows_df), MANIFEST_DIR / "window_manifest_final_1307.csv")
write_once_csv(_manifest_frame(ok_windows_full_df), MANIFEST_DIR / "window_manifest_before_1309.csv")
_reasons = {
    "S03|task2_45i|t010": ("05a 감사: EMG anterior_deltoid/infraspinatus 원본에 |x| 약 1e34 규모의 비정상 극단값(창 [0,10000) 내)",
                            "results/data_integrity_audit/v1/directly_affected_windows.csv, raw_emg_extreme_value_full_scan.csv"),
    "S27|task1_35i|t060": ("IMU Sternum acc(acc_sternum.csv) idx 5090-5091(trial 상대시각 50.90-50.91 s, 100 Hz) 두 sample의 세 축 값이 1e4~1e5 m/s² 규모(부호 반대, 벡터 크기 약 1.4e5 m/s²). "
                            "같은 파일의 나머지 값은 정상 m/s² 규모이고 같은 시각 다른 IMU/EMG 채널은 정상. 원본 텍스트와 float64 파싱값 동일. 이 sample을 포함하는 window는 이 하나뿐. "
                            "포함 시 fold1(1-based) Sternum acc std가 [220.9,19.6,14.5] vs 제외 진단 [0.63,0.60,0.97]. 장비 full scale은 원문 미확인이라 근거로 쓰지 않음. 근본 원인 미확정.",
                            "results/data_integrity_v2/verification/logs/imu_defect_s27_detail_output.txt, imu_raw_scan.py"),
}
excluded_df = pd.DataFrame([{
    "window_id": r["window_id"], "subject_num": int(r["subject_num"]), "task_order": r["task_order"], "t_sec": int(r["t_sec"]),
    "label": r["label"], "rpe_value": r["rpe_value"], "reason": _reasons[r["window_id"]][0], "evidence": _reasons[r["window_id"]][1],
    "approval": "Work 승인(결함 window 제외; 이 2개만)",
    "note": "첫 M0 학습과 Test 결과를 확인한 이후의 데이터 정정(정정 기준은 원본값의 타당성이며 Test 성능이 아님)",
} for _, r in excluded_rows_df.iterrows()])
write_once_csv(excluded_df, MANIFEST_DIR / "excluded_windows_final.csv")
write_once_json({"file": str(S27_FILE.relative_to(DATASET_ROOT)), "columns": list(s27_df.columns), "unit": "m/s^2 (description.txt)", "sampling_rate_hz": 100, **S27_EVIDENCE_VALUES, "defect_sample_indices": s27_bad_idx}, MANIFEST_DIR / "s27_imu_defect_evidence.json")
class_dist_df = pd.DataFrame([
    {"manifest": "before(1309)", **{c: int((ok_windows_full_df["label"] == c).sum()) for c in CLASS_ORDER}, "total": len(ok_windows_full_df)},
    {"manifest": "intermediate(1308)", **{c: int((inter_manifest["label"] == c).sum()) for c in CLASS_ORDER}, "total": len(inter_manifest)},
    {"manifest": "final(1307)", **{c: int((ok_windows_df["label"] == c).sum()) for c in CLASS_ORDER}, "total": len(ok_windows_df)},
])
write_once_csv(class_dist_df, MANIFEST_DIR / "class_distribution_final.csv")
display(class_dist_df)
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 2. 기존 Subject Split 유지 확인

`04_m0_baseline.ipynb` 3절과 동일한 결정론적 코드(seed=42, validation seed=123+fold)로 subject 배정을 재현한다.
새 splitter를 도입하지 않으며, 재현한 배정이 기존 결과와 일치하는지 다음 두 가지 기존 기록으로 확인한다.
- 기존 `results/oof_predictions.csv`의 fold별 test subject 집합
- 기존 `results/fold_metrics.csv`의 fold별 train/validation/test window 수(정정 전 1,309개 manifest 기준)
''')

code(r'''
rng = np.random.default_rng(FOLD_SEED)
shuffled_subjects = np.array(ALL_SUBJECTS)
rng.shuffle(shuffled_subjects)
fold_test_subjects = [sorted(chunk.tolist()) for chunk in np.array_split(shuffled_subjects, N_FOLDS)]

folds = []
for i, test_subs in enumerate(fold_test_subjects):
    test_set = set(test_subs)
    train_pool = sorted(set(ALL_SUBJECTS) - test_set)
    val_rng = np.random.default_rng(VAL_SEED + i)
    train_pool_arr = np.array(train_pool)
    val_rng.shuffle(train_pool_arr)
    n_val = max(1, int(round(len(train_pool_arr) * VAL_FRACTION)))
    val_subs = sorted(train_pool_arr[:n_val].tolist())
    train_subs = sorted(train_pool_arr[n_val:].tolist())
    folds.append({"fold": i, "train_subjects": train_subs, "val_subjects": val_subs, "test_subjects": sorted(test_set)})

def window_counts(df, fold):
    return (int(df["subject_num"].isin(fold["train_subjects"]).sum()), int(df["subject_num"].isin(fold["val_subjects"]).sum()), int(df["subject_num"].isin(fold["test_subjects"]).sum()))

old_fm_df = read_csv_safe(OLD_RESULTS_DIR / "fold_metrics.csv")
split_rows = []
for f in folds:
    k = f["fold"]
    tr, va, te = set(f["train_subjects"]), set(f["val_subjects"]), set(f["test_subjects"])
    old_test_subjects = sorted(old_oof_df.loc[old_oof_df["fold"] == k, "subject"].astype(int).unique().tolist())
    old_counts = (int(old_fm_df.loc[old_fm_df["Fold"] == k, "Train Windows"].iloc[0]), int(old_fm_df.loc[old_fm_df["Fold"] == k, "Validation Windows"].iloc[0]), int(old_fm_df.loc[old_fm_df["Fold"] == k, "Test Windows"].iloc[0]))
    before_counts = window_counts(ok_windows_full_df, f)
    after_counts = window_counts(ok_windows_df, f)
    split_rows.append({
        "fold_0based": k, "fold_1based": k + 1,
        "n_train_subj": len(tr), "n_val_subj": len(va), "n_test_subj": len(te),
        "train_val_overlap": len(tr & va), "train_test_overlap": len(tr & te), "val_test_overlap": len(va & te),
        "union_subjects": len(tr | va | te),
        "test_subjects_match_old_oof": old_test_subjects == f["test_subjects"],
        "window_counts_match_old_fold_metrics(1309)": before_counts == old_counts,
        "old_train_val_test_windows": str(old_counts), "corrected_train_val_test_windows": str(after_counts),
        "subject3_role": "TRAIN" if 3 in tr else ("VAL" if 3 in va else "TEST"),
        "subject27_role": "TRAIN" if 27 in tr else ("VAL" if 27 in va else "TEST"),
        "final_train_val_test_windows": str(after_counts), "final_window_sum": int(sum(after_counts)),
        "final_counts_match_expected": after_counts == EXPECTED["fold_window_counts_after"][k],
    })
split_check_df = pd.DataFrame(split_rows)
display(split_check_df)

SPLIT_CHECKS = {
    "subject_overlap_zero": bool((split_check_df[["train_val_overlap", "train_test_overlap", "val_test_overlap"]] == 0).all().all()),
    "union_is_all_34": bool((split_check_df["union_subjects"] == len(ALL_SUBJECTS)).all()),
    "test_subjects_match_old_oof": bool(split_check_df["test_subjects_match_old_oof"].all()),
    "window_counts_match_old_fold_metrics": bool(split_check_df["window_counts_match_old_fold_metrics(1309)"].all()),
    "each_subject_in_exactly_one_test_fold": len([s for f in folds for s in f["test_subjects"]]) == len(set(s for f in folds for s in f["test_subjects"])) == len(ALL_SUBJECTS),
    "final_window_counts_match_expected": bool(split_check_df["final_counts_match_expected"].all()),
    "final_fold_sums_are_1307": bool((split_check_df["final_window_sum"] == EXPECTED["n_windows_after"]).all()),
    "each_final_window_in_exactly_one_test_fold": (
        sorted(w for f in folds for w in ok_windows_df.loc[ok_windows_df["subject_num"].isin(f["test_subjects"]), "window_id"])
        == sorted(ok_windows_df["window_id"])),
}
print(SPLIT_CHECKS)
if not all(SPLIT_CHECKS.values()):
    raise RuntimeError("기존 subject split 유지 확인 실패: " + str(SPLIT_CHECKS))

# train/validation/test subject 목록을 명시적으로 저장한다(이번 최종본부터). 이 목록은 기존 결정론적 코드로 재구성한 것이며,
# 과거 train/validation 목록이 저장돼 있지 않아 그 목록과 직접 대조한 것이 아니다(test subject와 fold별 window 수만 기존 기록과 대조했다).
write_once_json({"fold_seed": FOLD_SEED, "val_seed_base": VAL_SEED, "val_fraction": VAL_FRACTION,
                 "note": "기존 결정론적 코드로 재구성한 subject 배정. test subject는 기존 OOF와 대조, train/val 목록은 기존 저장물이 없어 직접 대조하지 않음(window 수만 대조).",
                 "folds": folds}, VERIF_DIR / "fold_subject_assignment_final.json")
write_once_csv(pd.DataFrame([{"fold_0based": f["fold"], "fold_1based": f["fold"] + 1, "train_subjects": " ".join(map(str, f["train_subjects"])),
                              "val_subjects": " ".join(map(str, f["val_subjects"])), "test_subjects": " ".join(map(str, f["test_subjects"]))} for f in folds]),
               VERIF_DIR / "fold_subjects_explicit.csv")
write_once_csv(split_check_df, VERIF_DIR / "split_verification_final.csv")
window_counts_table = split_check_df[["fold_1based", "old_train_val_test_windows", "final_train_val_test_windows", "subject3_role", "subject27_role"]]
display(window_counts_table)
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 3. Window 로딩 / 전처리 / Normalization / 모델 정의

전처리 순서는 04와 같다: **10,000-sample window를 먼저 자른 뒤** EMG에만 DC 제거 + bandpass(20–270 Hz, 4차 Butterworth, filtfilt)를 적용한다.
IMU는 항등 함수다. 모델 입력 dtype은 float32를 유지하고, normalization 통계만 float64로 누산한다.
''')

code(r'''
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

_BP_B, _BP_A = butter(BANDPASS_ORDER, [FINAL_BANDPASS[0] / (EMG_RATE_HZ / 2.0), FINAL_BANDPASS[1] / (EMG_RATE_HZ / 2.0)], btype="band")

def preprocess_emg(raw_emg):
    out = np.empty_like(raw_emg, dtype=np.float32)
    for i in range(raw_emg.shape[0]):
        dc_removed = raw_emg[i] - np.mean(raw_emg[i])
        out[i] = filtfilt(_BP_B, _BP_A, dc_removed).astype(np.float32)
    return out

def preprocess_imu(raw_imu):
    return raw_imu.astype(np.float32)

class NumericalError(RuntimeError):
    pass

def assert_finite(arr, what):
    if not bool(np.isfinite(arr).all()):
        raise NumericalError("non-finite 값 발견: " + what)

def compute_normalization_stats(emg_list, imu_list):
    # 입력: 전처리까지 끝난 train window 리스트(각 (C, T), float32). 출력: float64 mean/std.
    # float64 두 단계(mean -> 편차 제곱합) 누산, population std(ddof=0, 기존 np.std와 동일). 비정상 값은 숨기지 않고 실패 처리한다.
    def _one(lst, name):
        n_ch = lst[0].shape[0]
        total = 0
        s = np.zeros(n_ch, dtype=np.float64)
        with np.errstate(over="raise", invalid="raise"):
            for a in lst:
                s += a.astype(np.float64).sum(axis=1)
                total += a.shape[1]
            mean = s / total
            ss = np.zeros(n_ch, dtype=np.float64)
            for a in lst:
                d = a.astype(np.float64) - mean[:, None]
                ss += (d * d).sum(axis=1)
            std = np.sqrt(ss / total)
        assert_finite(mean, name + " mean")
        assert_finite(std, name + " std")
        if bool((std < 1e-8).any()):
            raise NumericalError(name + " std가 1e-8 미만인 채널이 있다(기존 코드는 이를 1.0으로 조용히 대체했다). 원인 확인이 필요하다: " + str(std.tolist()))
        return mean, std, total
    emg_mean, emg_std, emg_n = _one(emg_list, "EMG")
    imu_mean, imu_std, imu_n = _one(imu_list, "IMU")
    return {"emg_mean": emg_mean, "emg_std": emg_std, "imu_mean": imu_mean, "imu_std": imu_std, "n_windows": len(emg_list), "emg_n_samples_per_channel": emg_n, "imu_n_samples_per_channel": imu_n}

def apply_normalization(arr, mean, std):
    with np.errstate(over="raise", invalid="raise"):
        out = ((arr.astype(np.float64) - mean[:, None]) / std[:, None]).astype(np.float32)
    return out

def stats_to_jsonable(stats, emg_names, imu_names):
    return {
        "emg_channels": emg_names, "imu_channels": imu_names,
        "emg_mean": stats["emg_mean"].tolist(), "emg_std": stats["emg_std"].tolist(),
        "imu_mean": stats["imu_mean"].tolist(), "imu_std": stats["imu_std"].tolist(),
        "n_windows": stats["n_windows"], "dtype_accumulation": "float64", "std_definition": "population(ddof=0)",
    }

def compute_class_weights(labels_series):
    counts = labels_series.value_counts()
    total = int(counts.sum())
    weights = {}
    for cls in CLASS_ORDER:
        c = int(counts.get(cls, 0))
        weights[cls] = (total / (NUM_CLASSES * c)) if c > 0 else 0.0
    return weights

def compute_metrics(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }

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
        return self.proj(self.net(x).squeeze(-1))

class M0Baseline(nn.Module):
    # 고정 late fusion: EMG encoder + IMU encoder -> concat -> classifier (04와 동일 구조)
    def __init__(self, emg_channels, imu_channels, emg_embed=32, imu_embed=32, num_classes=3):
        super().__init__()
        self.emg_encoder = Conv1DEncoder(emg_channels, emg_embed)
        self.imu_encoder = Conv1DEncoder(imu_channels, imu_embed)
        self.classifier = nn.Sequential(nn.Linear(emg_embed + imu_embed, 32), nn.ReLU(), nn.Linear(32, num_classes))
    def forward(self, emg, imu):
        e = self.emg_encoder(emg); i = self.imu_encoder(imu)
        fused = torch.cat([e, i], dim=1)
        return self.classifier(fused), e, i, fused

def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def new_model():
    return M0Baseline(emg_channels=EXPECTED["emg_shape"][0], imu_channels=EXPECTED["imu_shape"][0], num_classes=NUM_CLASSES)

_probe_model = new_model()
TOTAL_PARAMS = sum(p.numel() for p in _probe_model.parameters())
print("모델 전체 parameter 수:", TOTAL_PARAMS, "| 기대값:", EXPECTED["n_params"])
del _probe_model
''')

code(r'''
# 최종 정정 manifest 1,307개 window를 한 번만 로딩·전처리해 메모리에 보관한다(fold마다 다시 읽지 않는다. 전처리 결과는 04와 동일한 함수).
LOAD_START = time.perf_counter()
WIN_EMG, WIN_IMU, WIN_Y = [], [], []
raw_range_rows = []
EMG_CHANNEL_NAMES, IMU_CHANNEL_NAMES = None, None
for pos, (_, r) in enumerate(ok_windows_df.iterrows()):
    rec = r.to_dict()
    emg_raw, emg_names = load_window_emg(rec)
    imu_raw, imu_names = load_window_imu(rec)
    if EMG_CHANNEL_NAMES is None:
        EMG_CHANNEL_NAMES, IMU_CHANNEL_NAMES = emg_names, imu_names
    if emg_names != EMG_CHANNEL_NAMES or imu_names != IMU_CHANNEL_NAMES:
        raise RuntimeError("채널 순서가 window마다 다르다: " + rec["window_id"])
    if emg_raw.shape != EXPECTED["emg_shape"] or imu_raw.shape != EXPECTED["imu_shape"]:
        raise RuntimeError("window shape가 예상과 다르다: " + rec["window_id"] + " " + str(emg_raw.shape) + " " + str(imu_raw.shape))
    assert_finite(emg_raw, rec["window_id"] + " raw EMG")
    assert_finite(imu_raw, rec["window_id"] + " raw IMU")
    emg_max = float(np.abs(emg_raw).max()); imu_max = float(np.abs(imu_raw).max())
    if emg_max > RAW_ABS_SANITY_BOUND or imu_max > RAW_ABS_SANITY_BOUND:
        raise NumericalError("raw 값이 경보 상한(" + str(RAW_ABS_SANITY_BOUND) + ")을 넘었다: " + rec["window_id"] + " emg_max=" + str(emg_max) + " imu_max=" + str(imu_max))
    emg_p = preprocess_emg(emg_raw); imu_p = preprocess_imu(imu_raw)
    assert_finite(emg_p, rec["window_id"] + " preprocessed EMG")
    assert_finite(imu_p, rec["window_id"] + " preprocessed IMU")
    WIN_EMG.append(emg_p); WIN_IMU.append(imu_p); WIN_Y.append(LABEL_TO_IDX[rec["label"]])
    raw_range_rows.append({"window_id": rec["window_id"], "raw_emg_max_abs": emg_max, "raw_imu_max_abs": imu_max})
WIN_Y = np.array(WIN_Y, dtype=np.int64)
LOAD_SECONDS = time.perf_counter() - LOAD_START
raw_range_df = pd.DataFrame(raw_range_rows)
print("로딩·전처리 완료:", len(WIN_EMG), "windows |", round(LOAD_SECONDS, 1), "초")
print("raw EMG 최대 |값| (전체 manifest):", raw_range_df["raw_emg_max_abs"].max(), "| raw IMU 최대 |값|:", raw_range_df["raw_imu_max_abs"].max())
print("EMG 채널 순서:", EMG_CHANNEL_NAMES)
print("IMU 채널 수:", len(IMU_CHANNEL_NAMES))
write_once_csv(raw_range_df, VERIF_DIR / "window_raw_range_final_1307.csv")
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 4. 정정 데이터 검증 (5개 fold normalization / 파라미터 / GPU smoke)

- 정정 manifest로 5개 fold의 normalization 통계와 class weight를 **새로 계산**한다(`05a` v1의 결함 포함 결과는 재사용하지 않는다).
- 통계·전처리·정규화 결과의 finite 여부를 검사한다. 이상이 있으면 예외로 중단한다.
- 한 배치 GPU forward/backward smoke test(fp32와 AMP)를 수행한다. smoke test에서 만든 모델·optimizer·scaler는 함수 안에서만 쓰고 폐기한다.
''')

code(r'''
def fold_indices(fold):
    subj = ok_windows_df["subject_num"].to_numpy()
    return (np.where(np.isin(subj, fold["train_subjects"]))[0], np.where(np.isin(subj, fold["val_subjects"]))[0], np.where(np.isin(subj, fold["test_subjects"]))[0])

def build_fold_normalized(fold):
    # fold의 train window로만 통계를 계산하고 train/val/test 모두에 그 통계를 적용한다.
    tr_idx, va_idx, te_idx = fold_indices(fold)
    stats = compute_normalization_stats([WIN_EMG[i] for i in tr_idx], [WIN_IMU[i] for i in tr_idx])
    def _norm(idx):
        e = [apply_normalization(WIN_EMG[i], stats["emg_mean"], stats["emg_std"]) for i in idx]
        m = [apply_normalization(WIN_IMU[i], stats["imu_mean"], stats["imu_std"]) for i in idx]
        for a in e: assert_finite(a, "normalized EMG")
        for a in m: assert_finite(a, "normalized IMU")
        return e, m
    tr_e, tr_m = _norm(tr_idx); va_e, va_m = _norm(va_idx); te_e, te_m = _norm(te_idx)
    return stats, (tr_idx, va_idx, te_idx), (tr_e, tr_m), (va_e, va_m), (te_e, te_m)

VERIF_RESULTS = {}
norm_rows, class_weight_rows = [], []
for f in folds:
    k = f["fold"]
    stats, (tr_idx, va_idx, te_idx), (tr_e, tr_m), (va_e, va_m), (te_e, te_m) = build_fold_normalized(f)
    train_labels = ok_windows_df.iloc[tr_idx]["label"]
    cw = compute_class_weights(train_labels)
    # train-only 확인: 통계에 사용된 window 수 == train window 수, 이 통계가 사용한 subject에 val/test가 없다.
    used_subjects = set(ok_windows_df.iloc[tr_idx]["subject_num"].tolist())
    train_only = (stats["n_windows"] == len(tr_idx)) and used_subjects == set(f["train_subjects"]) and not (used_subjects & (set(f["val_subjects"]) | set(f["test_subjects"])))
    def _mx(lst): return float(max(np.abs(a).max() for a in lst))
    norm_rows.append({
        "fold_0based": k, "fold_1based": k + 1, "subject3_role": "TRAIN" if 3 in f["train_subjects"] else ("VAL" if 3 in f["val_subjects"] else "TEST"),
        "n_train_window": len(tr_idx), "stats_from_train_only": bool(train_only),
        "EMG_mean_all_finite": bool(np.isfinite(stats["emg_mean"]).all()), "EMG_std_all_finite": bool(np.isfinite(stats["emg_std"]).all()),
        "IMU_mean_all_finite": bool(np.isfinite(stats["imu_mean"]).all()), "IMU_std_all_finite": bool(np.isfinite(stats["imu_std"]).all()),
        "EMG_std_min": float(stats["emg_std"].min()), "EMG_std_max": float(stats["emg_std"].max()),
        "IMU_std_min": float(stats["imu_std"].min()), "IMU_std_max": float(stats["imu_std"].max()),
        "normalized_all_finite(train/val/test)": True,  # build_fold_normalized 안의 assert_finite를 통과해야 여기까지 도달한다
        "normalized_max_abs_train": max(_mx(tr_e), _mx(tr_m)), "normalized_max_abs_val": max(_mx(va_e), _mx(va_m)), "normalized_max_abs_test": max(_mx(te_e), _mx(te_m)),
    })
    class_weight_rows.append({"fold_0based": k, "n_train": len(tr_idx), **{"count_" + c: int((train_labels == c).sum()) for c in CLASS_ORDER}, **{"weight_" + c: cw[c] for c in CLASS_ORDER}})
    write_once_json(stats_to_jsonable(stats, EMG_CHANNEL_NAMES, IMU_CHANNEL_NAMES), VERIF_DIR / ("normalization_stats_fold" + str(k) + ".json"))
    del tr_e, tr_m, va_e, va_m, te_e, te_m
    gc.collect()

norm_df = pd.DataFrame(norm_rows)
class_weight_df = pd.DataFrame(class_weight_rows)
display(norm_df.drop(columns=["normalized_all_finite(train/val/test)"]))
display(class_weight_df)
write_once_csv(norm_df, VERIF_DIR / "fold_normalization_integrity_final_1307.csv")
write_once_csv(class_weight_df, VERIF_DIR / "fold_class_weights_final_1307.csv")

# 중간 정정본(1,308개) 결과와 비교: 최종본에서 train 데이터가 달라진 fold는 fold 1(1-based; fold_0based=0, S27이 train)뿐이어야 한다.
inter_cw = read_csv_safe(INTERMEDIATE_VERIF_DIR / "fold_class_weights_corrected.csv")
cmp_rows = []
for f in folds:
    k = f["fold"]
    old_s = load_json(INTERMEDIATE_VERIF_DIR / ("normalization_stats_fold" + str(k) + ".json"))
    new_s = load_json(VERIF_DIR / ("normalization_stats_fold" + str(k) + ".json"))
    same_stats = all(old_s[key] == new_s[key] for key in ["emg_mean", "emg_std", "imu_mean", "imu_std"]) and old_s["n_windows"] == new_s["n_windows"]
    old_w = inter_cw[inter_cw["fold_0based"] == k].iloc[0]
    same_cw = all(abs(float(old_w["weight_" + c]) - float(class_weight_df.loc[k, "weight_" + c])) < 1e-15 for c in CLASS_ORDER)
    cmp_rows.append({"fold_0based": k, "fold_1based": k + 1, "train_n_intermediate": old_s["n_windows"], "train_n_final": new_s["n_windows"],
                     "stats_identical_to_intermediate": bool(same_stats), "class_weights_identical_to_intermediate": bool(same_cw), "expected_to_change": (k == 0)})
cmp_df = pd.DataFrame(cmp_rows)
display(cmp_df)
write_once_csv(cmp_df, VERIF_DIR / "final_vs_intermediate_1308_comparison.csv")
s0 = load_json(VERIF_DIR / "normalization_stats_fold0.json")
_ix = [s0["imu_channels"].index("Sternum/" + c) for c in ["acc_x(m/s^2)", "acc_y(m/s^2)", "acc_z(m/s^2)"]]
print("fold_0based=0 최종 Sternum acc std:", [round(s0["imu_std"][i], 4) for i in _ix], "(중간본: [220.93, 19.64, 14.51])")
VERIF_RESULTS["only_fold1_train_changed_vs_intermediate"] = bool(
    all((not r["stats_identical_to_intermediate"]) if r["expected_to_change"] else r["stats_identical_to_intermediate"] for r in cmp_rows)
    and all(r["class_weights_identical_to_intermediate"] or r["expected_to_change"] for r in cmp_rows))

VERIF_RESULTS["normalization_all_folds_finite"] = bool(norm_df[["EMG_mean_all_finite", "EMG_std_all_finite", "IMU_mean_all_finite", "IMU_std_all_finite"]].all().all())
VERIF_RESULTS["stats_train_only_all_folds"] = bool(norm_df["stats_from_train_only"].all())
print("5개 fold 정정 normalization 통계 finite:", VERIF_RESULTS["normalization_all_folds_finite"], "| train-only:", VERIF_RESULTS["stats_train_only_all_folds"])
''')

code(r'''
def gpu_one_batch_smoke(fold, n_steps=3):
    # 모든 객체(모델/optimizer/scaler/텐서)를 이 함수 안에서 만들고 폐기한다. 본 학습으로 이어지는 객체·난수 상태는 없다(본 학습은 fold마다 seed를 재설정한다).
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA를 사용할 수 없다.")
    stats, (tr_idx, _, _), (tr_e, tr_m), _, _ = build_fold_normalized(fold)
    xb_emg = torch.from_numpy(np.stack(tr_e[:TRAIN_CONFIG["batch_size"]])).to(DEVICE)
    xb_imu = torch.from_numpy(np.stack(tr_m[:TRAIN_CONFIG["batch_size"]])).to(DEVICE)
    yb = torch.from_numpy(WIN_Y[tr_idx[:TRAIN_CONFIG["batch_size"]]]).to(DEVICE)
    cw = compute_class_weights(ok_windows_df.iloc[tr_idx]["label"])
    weight_tensor = torch.tensor([cw[c] for c in CLASS_ORDER], dtype=torch.float32).to(DEVICE)
    out = {"batch_emg_shape": list(xb_emg.shape), "batch_imu_shape": list(xb_imu.shape)}
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for mode in ["fp32", "amp"]:
        amp = (mode == "amp")
        set_all_seeds(12345)
        model = new_model().to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=TRAIN_CONFIG["learning_rate"], weight_decay=TRAIN_CONFIG["weight_decay"])
        crit = nn.CrossEntropyLoss(weight=weight_tensor)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        steps = []
        model.train()
        for s in range(n_steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits, _, _, _ = model(xb_emg, xb_imu)
                loss = crit(logits, yb)
            loss_finite = bool(torch.isfinite(loss).item()); logits_finite = bool(torch.isfinite(logits).all().item())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grads_finite = all(bool(torch.isfinite(p.grad).all().item()) for p in model.parameters() if p.grad is not None)
            scale_before = scaler.get_scale() if amp else None
            scaler.step(opt); scaler.update()
            skipped = bool(amp and scaler.get_scale() < scale_before)
            steps.append({"loss": float(loss.item()), "loss_finite": loss_finite, "logits_finite": logits_finite, "grads_finite": grads_finite, "skipped": skipped})
        torch.cuda.synchronize()
        params_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
        ok = (all(x["loss_finite"] and x["logits_finite"] for x in steps) and params_finite
              and all((x["grads_finite"] and not x["skipped"]) or x["skipped"] for x in steps) and any(not x["skipped"] for x in steps))
        out[mode] = {"steps": steps, "params_finite": params_finite, "passed": bool(ok), "model_on_cuda": next(model.parameters()).is_cuda}
        del model, opt, crit, scaler, logits, loss
    out["peak_memory_mb"] = float(torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2)
    out["passed"] = bool(out["fp32"]["passed"] and out["amp"]["passed"])
    del xb_emg, xb_imu, yb, weight_tensor, tr_e, tr_m
    gc.collect(); torch.cuda.empty_cache()
    return out

VERIF_RESULTS["param_count"] = TOTAL_PARAMS
VERIF_RESULTS["param_count_ok"] = (TOTAL_PARAMS == EXPECTED["n_params"])
set_all_seeds(42); _m1 = new_model(); set_all_seeds(42); _m2 = new_model()
VERIF_RESULTS["seed_reset_reproduces_init"] = all(torch.equal(a, b) for a, b in zip(_m1.state_dict().values(), _m2.state_dict().values()))
del _m1, _m2

if CUDA_AVAILABLE:
    smoke = gpu_one_batch_smoke(folds[0])
    VERIF_RESULTS["gpu_smoke"] = smoke
    VERIF_RESULTS["gpu_smoke_passed"] = smoke["passed"]
    print("GPU smoke (fold 0 train 첫 배치, batch_size=" + str(TRAIN_CONFIG["batch_size"]) + "): 통과 =", smoke["passed"], "| peak GPU memory MB:", round(smoke["peak_memory_mb"], 2))
    for mode in ["fp32", "amp"]:
        print(" ", mode, "| model on cuda:", smoke[mode]["model_on_cuda"], "| params finite:", smoke[mode]["params_finite"], "| steps:", [(round(x["loss"], 4), "skip" if x["skipped"] else "ok") for x in smoke[mode]["steps"]])
else:
    VERIF_RESULTS["gpu_smoke_passed"] = False
    print("CUDA를 사용할 수 없어 GPU smoke test를 수행하지 못했다.")

VERIFICATION_CHECKS = {
    "manifest_1307": len(ok_windows_df) == EXPECTED["n_windows_after"],
    "class_distribution_231_367_709": {k: int(class_counts_after.get(k, 0)) for k in CLASS_ORDER} == EXPECTED["class_counts_after"],
    "only_approved_2_windows_excluded": set_diff == approved_ids,
    "split_subject_overlap_zero": SPLIT_CHECKS["subject_overlap_zero"],
    "split_matches_old_assignment": SPLIT_CHECKS["test_subjects_match_old_oof"] and SPLIT_CHECKS["window_counts_match_old_fold_metrics"],
    "normalization_5folds_finite": VERIF_RESULTS["normalization_all_folds_finite"],
    "only_fold1_train_changed_vs_intermediate": VERIF_RESULTS["only_fold1_train_changed_vs_intermediate"],
    "final_fold_window_counts_expected": SPLIT_CHECKS["final_window_counts_match_expected"] and SPLIT_CHECKS["final_fold_sums_are_1307"] and SPLIT_CHECKS["each_final_window_in_exactly_one_test_fold"],
    "intermediate_manifest_relation": INTERMEDIATE_RELATION_OK,
    "stats_train_only": VERIF_RESULTS["stats_train_only_all_folds"],
    "param_count_18467": VERIF_RESULTS["param_count_ok"],
    "seed_reset_reproduces_init": VERIF_RESULTS["seed_reset_reproduces_init"],
    "gpu_smoke_passed": VERIF_RESULTS["gpu_smoke_passed"],
}
VERIFICATION_PASSED = all(VERIFICATION_CHECKS.values())
print()
print("=== 정정 M0 사전 검증 ===")
for k, v in VERIFICATION_CHECKS.items():
    print(" -", k, ":", v)
print("전체 통과 여부(VERIFICATION_PASSED):", VERIFICATION_PASSED)

# 실행마다 값이 달라질 수 있는 항목(GPU 메모리 등)이 있으므로 시각이 붙은 새 파일로 저장한다(기존 파일을 덮어쓰지 않는다).
_verif_path = VERIF_DIR / ("verification_run_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
VERIF_DIR.mkdir(parents=True, exist_ok=True)
with open(_verif_path, "x", encoding="utf-8") as _fj:
    json.dump({"checks": VERIFICATION_CHECKS, "details": VERIF_RESULTS, "env": ENV_INFO, "warnings": RUN_WARNINGS, "artifact_log": ARTIFACT_LOG}, _fj, ensure_ascii=False, indent=2, default=str)
print("검증 결과 저장:", _verif_path)
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 5. 정정 M0 학습 함수

- fold별 seed = 42 + fold_0based. 각 fold 시작 시 seed를 다시 설정하고, 모델·optimizer·GradScaler·DataLoader를 새로 만든다.
- 학습 loss(forward)·logits·validation loss·파라미터가 non-finite이면 `NumericalError`로 즉시 중단하고 fold 폴더에 `FAILED.json`을 남긴다.
- AMP GradScaler가 inf gradient를 감지해 step을 건너뛰는 것은 정상 동작으로 보고 횟수만 기록한다.
  단, 연속 10 step 이상 또는 한 epoch의 50% 초과가 건너뛰어지면 지속적인 수치 오류로 보고 실패 처리한다.
- best checkpoint는 validation Macro F1으로만 선택한다. Test는 복원된 best checkpoint로 fold당 1회만 평가한다.
''')

code(r'''
def _params_finite(model):
    return all(bool(torch.isfinite(p).all().item()) for p in model.parameters())

def run_eval(model, loader, criterion, ctx, want_probs=False):
    model.eval()
    losses, preds, true, probs = [], [], [], []
    with torch.no_grad():
        for xb_emg, xb_imu, yb in loader:
            xb_emg = xb_emg.to(DEVICE, non_blocking=True); xb_imu = xb_imu.to(DEVICE, non_blocking=True); yb = yb.to(DEVICE, non_blocking=True)
            logits, _, _, _ = model(xb_emg, xb_imu)
            if not bool(torch.isfinite(logits).all().item()):
                raise NumericalError(ctx + ": non-finite logits")
            loss = criterion(logits, yb)
            if not bool(torch.isfinite(loss).item()):
                raise NumericalError(ctx + ": non-finite loss")
            losses.append(float(loss.item()))
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist()); true.extend(yb.cpu().tolist())
            if want_probs:
                probs.extend(torch.softmax(logits, dim=1).cpu().tolist())
    return losses, preds, true, probs

def to_tensor_dataset(emg_list, imu_list, y):
    emg_t = torch.from_numpy(np.stack(emg_list, axis=0)); imu_t = torch.from_numpy(np.stack(imu_list, axis=0))
    if emg_t.dtype != torch.float32 or imu_t.dtype != torch.float32:
        raise RuntimeError("모델 입력 dtype이 float32가 아니다")
    return TensorDataset(emg_t, imu_t, torch.tensor(y, dtype=torch.long))

def train_one_fold_v2(fold, config):
    k = fold["fold"]
    seed = config["seed_base"] + k
    fold_start = time.perf_counter()
    set_all_seeds(seed)                                    # fold마다 seed 재설정
    stats, (tr_idx, va_idx, te_idx), (tr_e, tr_m), (va_e, va_m), (te_e, te_m) = build_fold_normalized(fold)
    train_df = ok_windows_df.iloc[tr_idx].reset_index(drop=True)
    val_df = ok_windows_df.iloc[va_idx].reset_index(drop=True)
    test_df = ok_windows_df.iloc[te_idx].reset_index(drop=True)
    class_weights = compute_class_weights(train_df["label"])   # train-only
    weight_tensor = torch.tensor([class_weights[c] for c in CLASS_ORDER], dtype=torch.float32).to(DEVICE)

    train_ds = to_tensor_dataset(tr_e, tr_m, WIN_Y[tr_idx]); val_ds = to_tensor_dataset(va_e, va_m, WIN_Y[va_idx]); test_ds = to_tensor_dataset(te_e, te_m, WIN_Y[te_idx])
    del tr_e, tr_m, va_e, va_m, te_e, te_m
    gen = torch.Generator(); gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, generator=gen, num_workers=config["num_workers"], pin_memory=config["pin_memory"])
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], pin_memory=config["pin_memory"])
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], pin_memory=config["pin_memory"])

    model = new_model().to(DEVICE)                          # 모델·optimizer·scaler를 fold마다 새로 생성
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=weight_tensor if config["use_class_weight"] else None)
    use_amp = bool(config["use_amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    load_end = time.perf_counter()

    best_val_f1, best_epoch, best_state, epochs_without_improve = -1.0, -1, None, 0
    history, total_skipped = [], 0
    for epoch in range(config["max_epochs"]):
        ctx = "fold" + str(k) + " epoch" + str(epoch + 1)
        model.train()
        train_losses, skipped_epoch, consec = [], 0, 0
        for b, (xb_emg, xb_imu, yb) in enumerate(train_loader):
            xb_emg = xb_emg.to(DEVICE, non_blocking=True); xb_imu = xb_imu.to(DEVICE, non_blocking=True); yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, _, _, _ = model(xb_emg, xb_imu)
                loss = criterion(logits, yb)
            if not bool(torch.isfinite(loss).item()):        # forward loss 자체의 비정상은 GradScaler가 처리하는 gradient overflow와 다르다
                raise NumericalError(ctx + " batch" + str(b) + ": non-finite training loss")
            scale_before = scaler.get_scale() if use_amp else None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skipped = bool(use_amp and scaler.get_scale() < scale_before)   # inf gradient -> step skip + scale 감소(정상 동작)
            if skipped:
                skipped_epoch += 1; consec += 1
                if consec >= config["max_consecutive_skipped_steps"]:
                    raise NumericalError(ctx + ": GradScaler step skip이 연속 " + str(consec) + "회 발생했다(지속적인 수치 오류)")
            else:
                consec = 0
            train_losses.append(float(loss.item()))
        n_batches = len(train_loader)
        if n_batches > 0 and skipped_epoch / n_batches > config["max_epoch_skipped_fraction"]:
            raise NumericalError(ctx + ": step skip 비율이 " + str(round(skipped_epoch / n_batches, 3)) + "로 과도하다")
        total_skipped += skipped_epoch
        if not _params_finite(model):
            raise NumericalError(ctx + ": non-finite model parameter")

        val_losses, val_preds, val_true, _ = run_eval(model, val_loader, criterion, ctx + " validation")
        val_macro_f1 = float(f1_score(val_true, val_preds, average="macro", zero_division=0)) if val_true else 0.0
        history.append({"fold_0based": k, "epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_loss": float(np.mean(val_losses)),
                        "val_macro_f1": val_macro_f1, "skipped_steps": skipped_epoch, "n_train_batches": n_batches})
        if val_macro_f1 > best_val_f1:
            best_val_f1, best_epoch = val_macro_f1, epoch + 1
            best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
        if epochs_without_improve >= config["early_stopping_patience"]:
            break
    train_end = time.perf_counter()

    if best_state is None or not all(bool(torch.isfinite(v).all().item()) for v in best_state.values() if v.dtype.is_floating_point):
        raise NumericalError("fold" + str(k) + ": best checkpoint가 없거나 non-finite 값을 포함한다")
    # validation으로 선택한 best checkpoint를 복원한 뒤 Test를 1회 평가한다(Test는 학습·early stopping·checkpoint 선택에 사용되지 않았다).
    model.load_state_dict(best_state)
    _, test_preds, test_true, test_probs = run_eval(model, test_loader, criterion, "fold" + str(k) + " test", want_probs=True)
    end = time.perf_counter()

    tm = compute_metrics(np.array(test_true), np.array(test_preds))
    tm["accuracy"] = float((np.array(test_true) == np.array(test_preds)).mean())
    prec, rec, f1c, support = precision_recall_fscore_support(test_true, test_preds, labels=[0, 1, 2], zero_division=0)
    tm["per_class"] = {CLASS_ORDER[i]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1c[i]), "support": int(support[i])} for i in range(3)}
    tm["confusion_matrix"] = confusion_matrix(test_true, test_preds, labels=[0, 1, 2]).tolist()
    oof_rows = []
    for i, (_, r) in enumerate(test_df.iterrows()):
        oof_rows.append({"window_id": r["window_id"], "fold_0based": k, "subject": int(r["subject_num"]), "task": r["task_order"], "t_sec": int(r["t_sec"]), "RPE": r["rpe_value"],
                         "true_class": CLASS_ORDER[test_true[i]], "predicted_class": CLASS_ORDER[test_preds[i]],
                         "probability_Low": test_probs[i][0], "probability_Moderate": test_probs[i][1], "probability_High": test_probs[i][2]})
    window_id_rows = ([{"window_id": w, "split": "train"} for w in train_df["window_id"]] + [{"window_id": w, "split": "val"} for w in val_df["window_id"]] + [{"window_id": w, "split": "test"} for w in test_df["window_id"]])
    result = {
        "fold": k, "seed": seed, "best_epoch": best_epoch, "epochs_run": len(history), "best_val_macro_f1": best_val_f1,
        "train_windows": len(train_df), "val_windows": len(val_df), "test_windows": len(test_df),
        "test_metrics": tm, "history": history, "oof_rows": oof_rows, "window_id_rows": window_id_rows,
        "class_weights": class_weights, "stats": stats, "model_state": best_state, "skipped_steps_total": total_skipped,
        "timing": {"fold": k, "setup_seconds": load_end - fold_start, "train_seconds": train_end - load_end, "eval_seconds": end - train_end, "total_seconds": end - fold_start},
    }
    del model, optimizer, scaler, criterion, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
    gc.collect(); torch.cuda.empty_cache()
    return result

def save_fold_artifacts(fold_dir, r):
    k = r["fold"]
    pd.DataFrame(r["history"]).to_csv(fold_dir / "history.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(r["window_id_rows"]).to_csv(fold_dir / "window_ids.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(r["oof_rows"]).to_csv(fold_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    with open(fold_dir / "normalization_stats.json", "x", encoding="utf-8") as fj:
        json.dump(stats_to_jsonable(r["stats"], EMG_CHANNEL_NAMES, IMU_CHANNEL_NAMES), fj, ensure_ascii=False, indent=2)
    with open(fold_dir / "class_weights.json", "x", encoding="utf-8") as fj:
        json.dump(r["class_weights"], fj, ensure_ascii=False, indent=2)
    ckpt_path = fold_dir / ("m0v2_fold" + str(k) + "_best.pt")
    if ckpt_path.exists():
        raise FileExistsError(str(ckpt_path))
    torch.save({"model_state_dict": r["model_state"], "fold": k, "seed": r["seed"], "best_epoch": r["best_epoch"], "validation_macro_f1": r["best_val_macro_f1"],
                "config": TRAIN_CONFIG, "normalization_stats": stats_to_jsonable(r["stats"], EMG_CHANNEL_NAMES, IMU_CHANNEL_NAMES), "class_weights": r["class_weights"]}, ckpt_path)
    with open(fold_dir / "fold_result.json", "x", encoding="utf-8") as fj:
        json.dump({"fold_0based": k, "seed": r["seed"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "best_val_macro_f1": r["best_val_macro_f1"],
                   "train_windows": r["train_windows"], "val_windows": r["val_windows"], "test_windows": r["test_windows"],
                   "test_metrics": r["test_metrics"], "skipped_steps_total": r["skipped_steps_total"], "timing": r["timing"]}, fj, ensure_ascii=False, indent=2)
    with open(fold_dir / "FOLD_COMPLETED.json", "x", encoding="utf-8") as fj:
        json.dump({"fold_0based": k, "completed_at": datetime.now().isoformat()}, fj)

print("학습 함수 정의 완료. 아직 학습을 시작하지 않았다.")
''')

md(r'''
## 6. 정정 M0 5-Fold 전체 학습 실행

`RUN_FULL_M0_V2_TRAINING`이 True이고 4절 사전 검증이 모두 통과한 경우에만 학습한다. 결과 폴더(`results/data_integrity_v2/m0_final_1307/`)의 상태에 따라:
- **없음** → 새로 만들어 5-fold 학습
- **완료(`COMPLETED.json` 있음)** → 재학습하지 않고 7절 요약으로 진행
- **미완료** → 어떤 파일도 덮어쓰지 않고 중단(사용자가 폴더를 직접 옮기거나 이름을 바꾼 뒤 다시 실행)

Fold 하나라도 실패하면 예외로 중단하며, 해당 fold 폴더에 `FAILED.json`을 남기고 실패한 fold를 정상 완료로 집계하지 않는다.
''')

code(r'''
def m0_dir_state():
    if not M0_DIR.exists():
        return "absent"
    if (M0_DIR / "COMPLETED.json").exists():
        return "completed"
    return "incomplete"

def run_full_m0_v2():
    M0_DIR.mkdir(parents=True, exist_ok=False)
    with open(M0_DIR / "config.json", "x", encoding="utf-8") as fj:
        json.dump({"train_config": TRAIN_CONFIG, "fold_seeds": {str(f["fold"]): TRAIN_CONFIG["seed_base"] + f["fold"] for f in folds},
                   "seed_rule": "fold seed = 42 + fold_0based; 각 fold 시작 시 seed 재설정, 모델/optimizer/scaler/DataLoader 신규 생성 (기존 M0와 달라진 재현성 관리; 정정 M1에도 동일 적용)",
                   "bandpass": FINAL_BANDPASS, "bandpass_order": BANDPASS_ORDER, "normalization": "train-only, float64 누산, population std",
                   "manifest": "results/data_integrity_v2/manifest_final_1307/window_manifest_final_1307.csv", "excluded_windows": APPROVED_EXCLUSIONS,
                   "n_params": TOTAL_PARAMS, "class_order": CLASS_ORDER}, fj, ensure_ascii=False, indent=2, default=str)
    with open(M0_DIR / "environment.json", "x", encoding="utf-8") as fj:
        json.dump(ENV_INFO, fj, ensure_ascii=False, indent=2)
    results, total_start = [], time.perf_counter()
    for f in folds:
        k = f["fold"]
        fold_dir = M0_DIR / ("fold" + str(k))
        fold_dir.mkdir(exist_ok=False)
        print("=== Fold", k, "(1-based", k + 1, ") 학습 시작 | seed", TRAIN_CONFIG["seed_base"] + k, "===")
        try:
            r = train_one_fold_v2(f, TRAIN_CONFIG)
            save_fold_artifacts(fold_dir, r)
        except Exception as e:
            with open(fold_dir / "FAILED.json", "w", encoding="utf-8") as fj:
                json.dump({"fold_0based": k, "error_type": type(e).__name__, "error": str(e), "traceback": traceback.format_exc(), "failed_at": datetime.now().isoformat()}, fj, ensure_ascii=False, indent=2)
            print("[실패] fold", k, ":", type(e).__name__, str(e))
            print("실패한 fold를 건너뛰지 않고 여기서 중단한다. 원인:", fold_dir / "FAILED.json")
            raise
        results.append(r)
        print(" best_epoch:", r["best_epoch"], "| epochs_run:", r["epochs_run"], "| best_val_macro_f1:", round(r["best_val_macro_f1"], 4),
              "| test_macro_f1:", round(r["test_metrics"]["macro_f1"], 4), "| skipped_steps:", r["skipped_steps_total"], "| 소요:", round(r["timing"]["total_seconds"], 1), "초")
    total_seconds = time.perf_counter() - total_start

    if len(results) != len(folds):
        raise RuntimeError("완료된 fold 수가 5가 아니다")
    fold_rows = [{"fold_0based": r["fold"], "fold_1based": r["fold"] + 1, "seed": r["seed"], "train_windows": r["train_windows"], "val_windows": r["val_windows"], "test_windows": r["test_windows"],
                  "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "best_val_macro_f1": r["best_val_macro_f1"],
                  "macro_f1": r["test_metrics"]["macro_f1"], "balanced_accuracy": r["test_metrics"]["balanced_accuracy"], "qwk": r["test_metrics"]["qwk"], "accuracy": r["test_metrics"]["accuracy"],
                  "skipped_steps_total": r["skipped_steps_total"], "setup_seconds": r["timing"]["setup_seconds"], "train_seconds": r["timing"]["train_seconds"], "eval_seconds": r["timing"]["eval_seconds"], "total_seconds": r["timing"]["total_seconds"]} for r in results]
    pd.DataFrame(fold_rows).to_csv(M0_DIR / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([row for r in results for row in r["oof_rows"]]).to_csv(M0_DIR / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([row for r in results for row in r["history"]]).to_csv(M0_DIR / "training_history.csv", index=False, encoding="utf-8-sig")
    (M0_DIR / "run_warnings.txt").write_text("\n".join(RUN_WARNINGS) if RUN_WARNINGS else "(경고 없음)", encoding="utf-8")
    with open(M0_DIR / "COMPLETED.json", "x", encoding="utf-8") as fj:
        json.dump({"completed_at": datetime.now().isoformat(), "n_folds": len(results), "training_wall_seconds": total_seconds, "data_load_seconds": LOAD_SECONDS}, fj, indent=2)
    return results, total_seconds

M0_RUN_STATE = m0_dir_state()
print("정정 M0 결과 폴더 상태:", M0_RUN_STATE, "|", M0_DIR)
M0_TRAINED_IN_THIS_RUN = False
if not RUN_FULL_M0_V2_TRAINING:
    print("RUN_FULL_M0_V2_TRAINING = False 이므로 학습하지 않는다.")
elif not VERIFICATION_PASSED:
    raise RuntimeError("4절 사전 검증이 통과하지 못해 학습을 시작하지 않는다: " + str({k: v for k, v in VERIFICATION_CHECKS.items() if not v}))
elif M0_RUN_STATE == "completed":
    print("이미 완료된 정정 M0 결과가 있다. 재학습하지 않고 저장된 결과로 요약한다.")
elif M0_RUN_STATE == "incomplete":
    raise RuntimeError("미완료 상태의 결과 폴더가 있다. 덮어쓰지 않는다. 내용을 확인(FAILED.json 등)한 뒤 폴더를 직접 옮기거나 이름을 바꾸고 다시 실행하라: " + str(M0_DIR))
else:
    _results, _total = run_full_m0_v2()
    M0_TRAINED_IN_THIS_RUN = True
    print()
    print("정정 M0 5-fold 학습 완료. 총 학습 소요:", round(_total / 60, 2), "분")
''')

# ----------------------------------------------------------------------------------------------
md("## 7. 학습 결과 요약 (저장된 파일에서 읽는다)")

code(r'''
print("=" * 78)
print("[WORK 전달용] 정정 M0 5-Fold 최종 요약")
print("=" * 78)
if not (M0_DIR / "COMPLETED.json").exists():
    print("정정 M0 학습 결과가 없다(학습 미실행 또는 미완료). 성능 수치를 만들지 않는다.")
    print("results/data_integrity_v2/m0_final_1307 상태:", m0_dir_state(), "| RUN_FULL_M0_V2_TRAINING =", RUN_FULL_M0_V2_TRAINING)
    SUMMARY_AVAILABLE = False
else:
    SUMMARY_AVAILABLE = True
    completed = load_json(M0_DIR / "COMPLETED.json")
    fm = pd.read_csv(M0_DIR / "fold_metrics.csv", encoding="utf-8-sig")
    oof = pd.read_csv(M0_DIR / "oof_predictions.csv", encoding="utf-8-sig")
    hist = pd.read_csv(M0_DIR / "training_history.csv", encoding="utf-8-sig")
    print("실행 방식:", "이번 실행에서 학습" if M0_TRAINED_IN_THIS_RUN else "기존 완료 결과 재사용(재학습 안 함)", "| 완료 시각:", completed["completed_at"])
    print("데이터: 최종 정정 manifest", len(ok_windows_df), "windows (제외", len(excluded_rows_df), "개:", excluded_rows_df["window_id"].tolist(), ") | 클래스", {c: int(class_counts_after.get(c, 0)) for c in CLASS_ORDER})
    print("구성: EMG(6ch x 10000) + IMU(54ch x 1000), 파라미터", TOTAL_PARAMS, "| AMP:", TRAIN_CONFIG["use_amp"], "| GPU:", ENV_INFO["gpu"])
    print()
    print("[1] fold별 window 수 / epoch / 성능 (Test는 best validation checkpoint로 fold당 1회 평가)")
    show = fm[["fold_0based", "fold_1based", "seed", "train_windows", "val_windows", "test_windows", "best_epoch", "epochs_run", "best_val_macro_f1", "macro_f1", "balanced_accuracy", "qwk", "skipped_steps_total"]].copy()
    display(show.round(4))
    print()
    print("[2] 5-fold 평균 ± 표준편차 (fold별 지표 5개 값에 대한 표준편차)")
    for col, name in [("macro_f1", "Macro F1"), ("balanced_accuracy", "Balanced Accuracy"), ("qwk", "QWK")]:
        v = fm[col].to_numpy()
        print(" ", name.ljust(18), "mean =", round(float(v.mean()), 4), "| std(ddof=1, 표본표준편차, 주 표기) =", round(float(v.std(ddof=1)), 4), "| std(ddof=0, 모표준편차) =", round(float(v.std(ddof=0)), 4))
    print("  (표준편차는 fold 간 변동이며, window 수가 다른 fold를 동일 가중으로 평균했다.)")
    print()
    y_true = oof["true_class"].map(LABEL_TO_IDX).to_numpy(); y_pred = oof["predicted_class"].map(LABEL_TO_IDX).to_numpy()
    pooled = compute_metrics(y_true, y_pred)
    print("[3] pooled OOF 지표 (전체 OOF 예측을 합쳐 한 번에 계산; fold 평균과 별개의 값)")
    print("  Macro F1 =", round(pooled["macro_f1"], 4), "| Balanced Accuracy =", round(pooled["balanced_accuracy"], 4), "| QWK =", round(pooled["qwk"], 4), "| Accuracy =", round(float((y_true == y_pred).mean()), 4))
    print()
    prec, rec, f1c, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    print("[4] 클래스별 성능 (OOF 기준)")
    per_class_df = pd.DataFrame({"class": CLASS_ORDER, "precision": prec, "recall": rec, "f1": f1c, "support": support})
    display(per_class_df.round(4))
    cm_oof = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    print("[5] OOF confusion matrix (행=True, 열=Predicted; Low, Moderate, High)")
    display(pd.DataFrame(cm_oof, index=["True " + c for c in CLASS_ORDER], columns=["Pred " + c for c in CLASS_ORDER]))
    print()
    manifest_ids = set(ok_windows_df["window_id"]); oof_ids = list(oof["window_id"])
    dup = len(oof_ids) - len(set(oof_ids)); missing = sorted(manifest_ids - set(oof_ids)); extra = sorted(set(oof_ids) - manifest_ids)
    excluded_present = any(w in set(oof_ids) for w in excluded_rows_df["window_id"])
    print("[6] OOF 검사: 개수 =", len(oof), "(기대 " + str(EXPECTED["n_windows_after"]) + ") | window ID 중복 =", dup, "| 누락 =", len(missing), "| manifest에 없는 ID =", len(extra), "| 제외 window 포함 여부 =", excluded_present)
    oof_ok = (len(oof) == EXPECTED["n_windows_after"]) and dup == 0 and not missing and not extra and not excluded_present
    print("    OOF 검사 통과:", oof_ok)
    print()
    print("[7] 학습 시간: 5-fold 학습 wall time =", round(completed["training_wall_seconds"] / 60, 2), "분 (fold별 합계", round(float(fm["total_seconds"].sum()) / 60, 2), "분) | 데이터 로딩·전처리(1회) =", round(completed["data_load_seconds"] / 60, 2), "분")
    print("    fold별 실제 학습 epoch:", fm["epochs_run"].tolist(), "| best epoch:", fm["best_epoch"].tolist())
    print()
    warn_text = (M0_DIR / "run_warnings.txt").read_text(encoding="utf-8") if (M0_DIR / "run_warnings.txt").exists() else "(파일 없음)"
    failed = sorted(str(p) for p in M0_DIR.glob("fold*/FAILED.json"))
    print("[8] 수치 오류/경고: FAILED fold 파일 =", failed if failed else "없음", "| GradScaler step skip 합계(fold별) =", fm["skipped_steps_total"].tolist())
    print("    학습 중 warning 기록:", warn_text[:1500])
    print()
    print("[9] 저장 경로")
    print("    결과 폴더:", M0_DIR)
    print("    fold 지표/OOF/history:", "fold_metrics.csv, oof_predictions.csv, training_history.csv")
    print("    fold별 checkpoint:", str(M0_DIR / "fold{k}" / "m0v2_fold{k}_best.pt"), "(k = 0..4)")
    print("    fold별 normalization 통계·class weight·window ID:", "fold{k}/normalization_stats.json, class_weights.json, window_ids.csv")
    print("    정정 manifest:", MANIFEST_DIR / "window_manifest_final_1307.csv", "| 사전 검증:", VERIF_DIR)
    print()
    old_fm2 = pd.read_csv(OLD_RESULTS_DIR / "fold_metrics.csv", encoding="utf-8-sig")
    print("[10] 참고(과거 결과): 기존 M0 5-fold 평균 Macro F1 =", round(float(old_fm2["Macro F1"].mean()), 4), "- Subject 3 결함 데이터가 포함된 과거 결과다.")
    print("     정정 전후 차이는 데이터 정정뿐 아니라 seed 관리(fold별 42+fold)·float64 통계 누산 변경이 함께 반영된 것이며,")
    print("     modality dropout이나 모델 개선 효과로 해석하지 않는다. 기존 M0 파일은 수정되지 않았다.")
    print()
    all_ok = oof_ok and len(fm) == N_FOLDS and not failed
    print("최종 판정(5개 fold 완료 + OOF 검사 통과 + 실패 fold 없음):", all_ok)
''')

code(r'''
if SUMMARY_AVAILABLE:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    im = axes[0].imshow(cm_oof, cmap="Blues")
    axes[0].set_xticks(range(3)); axes[0].set_yticks(range(3)); axes[0].set_xticklabels(CLASS_ORDER); axes[0].set_yticklabels(CLASS_ORDER)
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True"); axes[0].set_title("Corrected M0 OOF Confusion Matrix")
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(cm_oof[i, j]), ha="center", va="center")
    for k in sorted(hist["fold_0based"].unique()):
        h = hist[hist["fold_0based"] == k]
        axes[1].plot(h["epoch"], h["train_loss"], "--", alpha=0.7, label="fold " + str(k) + " train")
        axes[1].plot(h["epoch"], h["val_loss"], "-", alpha=0.9, label="fold " + str(k) + " val")
        axes[2].plot(h["epoch"], h["val_macro_f1"], label="fold " + str(k))
    axes[1].set_title("Train / Validation Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=6, ncol=2)
    axes[2].set_title("Validation Macro F1"); axes[2].set_xlabel("Epoch"); axes[2].legend(fontsize=7)
    fig.tight_layout()
    _png = M0_DIR / "oof_confusion_and_curves.png"
    if not _png.exists():
        fig.savefig(_png, dpi=150, bbox_inches="tight"); print("그림 저장:", _png)
    else:
        print("그림 파일이 이미 있어 덮어쓰지 않았다:", _png)
    plt.show()
else:
    print("요약할 결과가 없어 그림을 생략한다.")
''')

md(r'''
## 정정 M0 진행 상태

- **준비 완료 / 학습 완료를 구분한다.** 이 Notebook이 정상적으로 끝까지 실행되고 7절의 `최종 판정`이 True일 때만 "정정 M0 학습 완료"로 본다.
- M1 학습, SQI, Masked Softmax Gate, 추가 튜닝은 이번 범위에 포함되지 않는다. 정정 M1은 이 Notebook과 같은 manifest·split·seed 규칙·검증 절차를 사용해 별도로 진행한다.
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:   # 기존 파일이 있으면 덮어쓰지 않고 실패한다
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
