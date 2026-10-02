# 05b_ppg_end_alignment_audit.ipynb 생성 스크립트 (기존 파일이 있으면 덮어쓰지 않고 실패한다)
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else "05b_ppg_end_alignment_audit.ipynb"
cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# 05b. PPG 종료 시점 기반 근사 정렬 가능성 추가 감사

**목적**: 데이터셋 원문이 말하는 "모든 기록을 수동으로 함께 종료한 뒤 사후 정렬"이라는 설명을 근거로, **배포된 CSV에서 종료 시점 기반 근사 정렬이 가능한지**만 확인한다.
기존 감사의 `CONDITIONAL GO`를 GO로 바꾸지 않는다. 이 Notebook은 정렬을 **검증**하지 않으며, 종료 시점 일치를 **가정**했을 때 대응 PPG 구간을 계산할 수 있는지만 본다.

**하지 않는 것**: EMG/IMU와 PPG 파형의 cross-correlation으로 offset을 찾는 것, RPE label이나 모델 성능으로 정렬을 고르는 것, padding·강제 길이 맞춤·보간, 새로 발견된 결함 window의 임의 제외, 학습.
원본 데이터와 기존 결과(M0, manifest, checkpoint, 감사 결과)는 읽기만 하고 수정하지 않는다. 결과는 `results/ppg_alignment_followup/`에만 저장하며, 기존 파일과 내용이 다르면 덮어쓰지 않고 중단한다.

**A / B / C 구분** (이 Notebook 전체에서 사용)
- **A**: 문서·메타데이터·파일에서 직접 확인된 사실
- **B**: "모든 기록이 같은 순간에 종료되었다"를 가정해야 가능한 처리
- **C**: 현재 자료로 확인할 수 없는 사항
''')

code(r'''
import re, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("D:/홍성우/설계/3-2설계")
DATASET_ROOT = PROJECT_ROOT / "WSD4FEDSRM"
ROOT = DATASET_ROOT / "EMG, IMU, and PPG data"
OUT_DIR = PROJECT_ROOT / "results" / "ppg_alignment_followup"
MANIFEST_PATH = PROJECT_ROOT / "results" / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"

FS = {"EMG": 1000, "IMU": 100, "PPG": 200}   # description.txt의 문서 기준 sampling rate(파일 안에 timestamp가 없어 독립 검증 불가)
TASK_TO_FOLDER = {
    "task1_35i": "30-40_ internal rotation", "task2_45i": "40-50_ internal rotation", "task3_55i": "50-60_ internal rotation",
    "task4_35e": "30-40_ external rotation", "task5_45e": "40-50_ external rotation", "task6_55e": "50-60_ external rotation",
}
SHIFTS_SEC = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]   # 민감도 분석 '후보'일 뿐 실제 오차 범위로 확정한 값이 아니다

LOG = []
def _nl(s): return s.replace("\r\n", "\n")
def write_once_text(path, text, encoding="utf-8"):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); text = _nl(text)
    if path.exists():
        if _nl(path.read_text(encoding="utf-8-sig")) == text:
            LOG.append((path.name, "동일 - 재사용")); return "identical"
        raise FileExistsError("기존 파일과 내용이 다르다. 덮어쓰지 않는다: " + str(path))
    path.write_text(text, encoding=encoding); LOG.append((path.name, "새로 생성")); return "created"
def write_once_csv(df, path): return write_once_text(path, df.to_csv(index=False), encoding="utf-8-sig")
def write_once_json(obj, path): return write_once_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=str))

def count_rows(path):
    # 헤더를 뺀 데이터 행 수(마지막 줄에 개행이 없어도 센다)
    with open(path, "rb") as f:
        data = f.read()
    n = data.count(b"\n")
    if data and not data.endswith(b"\n"):
        n += 1
    return n - 1

print("출력 폴더:", OUT_DIR, "| manifest:", MANIFEST_PATH.exists())
''')

md(r'''
## 1. 문서·원문 근거 (A: 확인된 사실, C: 확인되지 않은 사항)

로컬 문서(`WSD4FEDSRM/README.txt`, `description.txt`)와 Scientific Data 원문(https://www.nature.com/articles/s41597-024-03254-8)을 확인한 결과를 기록한다.
- 로컬 문서: PPG 센서(Biosignals Plux, 200 Hz)와 EMG(BTS FREEEMG 300, 1000 Hz), IMU(Xsens MTw Awinda, 100 Hz)의 sampling rate, `borg_data.csv`의 `10_sec ... 250_sec`, `end_of_trial`, `length_of_trial_(sec)` 정의만 있다. **동기화·사후 정렬·자르기/패딩/리샘플링에 대한 설명은 로컬 문서에 없다.**
- 원문: Nature 페이지는 인증 리다이렉트로 직접 열리지 않아 같은 논문의 PMC 공개본(PMC11055894)을 조회했다. 아래 인용은 조회 도구(요약 모델)를 거친 것이며 **원문 PDF와 글자 단위로 대조하지 않았다**.
''')

code(r'''
DOC_EVIDENCE_MD = """# 문서·원문 근거 정리 (PPG 종료 시점 기반 정렬 추가 감사)

## 로컬 문서 (WSD4FEDSRM/README.txt, description.txt) — 직접 확인
- EMG: BTS FREEEMG 300, 1000 Hz / IMU: Xsens MTw Awinda, 100 Hz / PPG: Biosignals Plux finger clip, 200 Hz (description.txt 66-73행).
- borg_data.csv: `10_sec`...`250_sec`은 "exercise 시작 후 N초 시점의 난이도", `end_of_trial`은 RPE 20 도달, `length_of_trial_(sec)`은 각 exercise의 지속 시간 (description.txt 103-124행).
- PPG data: `ppg.csv`, 단위 V (description.txt 261-262행). EMG/IMU/PPG 파일 안에 timestamp 열은 없다(01_data_audit.ipynb에서 확인).
- 동기화, 사후 정렬, 시작/끝 자르기, padding, resampling에 관한 서술은 로컬 문서에 **없다**.

## 원문 (PMC 공개본 PMC11055894, WebFetch 요약 모델 경유 — 원문과 글자 단위 대조 안 함)
- "PPG signals were not hardware or firmware synchronized with the data provided by EMG and IMU sensors. The alignment was accomplished by manually halting all data recordings in unison and, subsequently, synchronizing them retroactively."
- "Yet, this assumption is constrained by the absence of a hardware or firmware-based approach."
- "EMG and IMU raw data were synchronized by a trigger box and then saved into .cvs and .emt file formats, respectively."
- "We supply the raw data in .csv files and have not used any ad-hoc code to process them."
- "Participants continued to perform the task until they reached the exhausting level (20) on the Borg RPE Scale." / "The Borg RPE scale was used at 10-second intervals during the shoulder IR and ER exercises."
- 조회한 텍스트에서 **찾지 못한 항목**: 사후 정렬의 구체적 방법(어떤 기준으로, 어떤 도구로, 시작/끝을 얼마나 잘랐는지), padding/resampling 여부, 배포 CSV가 정렬 전/후 자료인지에 대한 명시적 서술, 파일의 마지막 sample이 공통 종료 시점을 뜻하는지.
- 사용자가 전달한 요약(사후 정렬, 수동 동시 종료, 한계 존재)과 위 인용은 방향이 같다. 다만 위 인용은 조회 도구를 거친 것이므로 논문 원문 PDF로 최종 확인이 필요하다.
"""
write_once_text(OUT_DIR / "doc_evidence.md", DOC_EVIDENCE_MD)
print(DOC_EVIDENCE_MD[:600], "...")
''')

md(r'''
## 2. trial별 길이·시간축 표 (파일 기반, A)

34 subject x 6 task = 204 trial에 대해 EMG 6채널, IMU 18개 파일, PPG 1개의 데이터 행 수와 문서 기준 sampling rate로 환산한 duration, 그리고 `borg_data.csv`의 마지막 실제 RPE 시점·`length_of_trial_(sec)`를 모은다.
기준 duration은 알려진 짧은 파일 하나에 좌우되지 않도록 채널/파일 **중앙값**을 쓰고, 채널/파일 간 불일치는 별도 열(`*_min`, `*_max`)로 남긴다. duration은 행 수 / 문서 기준 rate이며 timestamp로 검증한 값이 아니다(C).
''')

code(r'''
def extract_subject_num(label):
    m = re.match("^subject_([0-9]+)$", str(label).strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None

borg = pd.read_csv(DATASET_ROOT / "Borg data" / "borg_data.csv", encoding="utf-8-sig")
borg.columns = [c.strip() for c in borg.columns]
borg["subject"] = borg["subject"].ffill()
borg["subject_num"] = borg["subject"].apply(extract_subject_num)
time_cols = [c for c in borg.columns if re.match("^[0-9]+_sec$", c)]
time_vals = {c: int(c.split("_")[0]) for c in time_cols}
print("Borg 행:", len(borg), "| subject 수:", borg["subject_num"].nunique(), "| task 수:", borg["task_order"].nunique())

rows = []
t0 = time.perf_counter()
for _, r in borg.iterrows():
    s, task = int(r["subject_num"]), r["task_order"]
    td = ROOT / TASK_TO_FOLDER[task] / ("Subject " + str(s))
    rec = {"subject": s, "task": task, "trial_dir": str(td.relative_to(DATASET_ROOT)), "trial_dir_exists": td.exists()}
    rec_times = [time_vals[c] for c in time_cols if pd.notna(r[c])]
    rec.update({"n_rpe_10s_records": len(rec_times), "last_rpe_t_sec": max(rec_times) if rec_times else None,
                "end_of_trial_rpe": r["end_of_trial"], "length_of_trial_sec": r["length_of_trial_(sec)"]})
    if td.exists():
        emg = [count_rows(f) for f in sorted((td / "EMG data").glob("*.csv"))]
        imu = [count_rows(f) for f in sorted((td / "IMU data").rglob("*.csv"))]
        ppgf = sorted((td / "PPG data").glob("*.csv"))
        ppg = count_rows(ppgf[0]) if ppgf else None
        rec.update({"n_emg_files": len(emg), "n_imu_files": len(imu), "n_ppg_files": len(ppgf),
                    "emg_rows_min": min(emg), "emg_rows_max": max(emg), "emg_rows_median": float(np.median(emg)),
                    "imu_rows_min": min(imu), "imu_rows_max": max(imu), "imu_rows_median": float(np.median(imu)), "ppg_rows": ppg})
        rec["emg_dur_sec"] = rec["emg_rows_median"] / FS["EMG"]
        rec["imu_dur_sec"] = rec["imu_rows_median"] / FS["IMU"]
        rec["ppg_dur_sec"] = (ppg / FS["PPG"]) if ppg is not None else None
    rows.append(rec)
trial_df = pd.DataFrame(rows)
print("행 수 계산 소요:", round(time.perf_counter() - t0, 1), "초 | trial 수:", len(trial_df))
print("trial_dir 존재:", int(trial_df["trial_dir_exists"].sum()), "/", len(trial_df), "| PPG 파일 1개인 trial:", int((trial_df["n_ppg_files"] == 1).sum()), "| EMG 6개:", int((trial_df["n_emg_files"] == 6).sum()), "| IMU 18개:", int((trial_df["n_imu_files"] == 18).sum()))

# 파생 열: 모달리티 간 duration 차이(초), RPE 시간축과의 관계
trial_df["emg_minus_imu_sec"] = trial_df["emg_dur_sec"] - trial_df["imu_dur_sec"]
trial_df["ppg_minus_emg_sec"] = trial_df["ppg_dur_sec"] - trial_df["emg_dur_sec"]   # 음수: PPG가 EMG보다 짧다
trial_df["emg_minus_length_of_trial_sec"] = trial_df["emg_dur_sec"] - trial_df["length_of_trial_sec"]
trial_df["ppg_minus_length_of_trial_sec"] = trial_df["ppg_dur_sec"] - trial_df["length_of_trial_sec"]
trial_df["emg_channel_rows_spread"] = trial_df["emg_rows_max"] - trial_df["emg_rows_min"]
trial_df["imu_file_rows_spread"] = trial_df["imu_rows_max"] - trial_df["imu_rows_min"]
trial_df["length_ge_last_rpe"] = trial_df["length_of_trial_sec"] >= trial_df["last_rpe_t_sec"]
write_once_csv(trial_df, OUT_DIR / "trial_length_table.csv")
display(trial_df[["emg_minus_imu_sec", "ppg_minus_emg_sec", "emg_minus_length_of_trial_sec", "ppg_minus_length_of_trial_sec"]].describe().round(3))
''')

code(r'''
def q(s):
    s = s.dropna()
    return {"n": int(len(s)), "min": float(s.min()), "p05": float(s.quantile(0.05)), "median": float(s.median()), "p95": float(s.quantile(0.95)), "max": float(s.max())}

summary_lengths = {
    "n_trials": int(len(trial_df)),
    "emg_channel_rows_all_equal_trials": int((trial_df["emg_channel_rows_spread"] == 0).sum()),
    "imu_file_rows_all_equal_trials": int((trial_df["imu_file_rows_spread"] == 0).sum()),
    "emg_minus_imu_sec": q(trial_df["emg_minus_imu_sec"]),
    "ppg_minus_emg_sec": q(trial_df["ppg_minus_emg_sec"]),
    "emg_minus_length_of_trial_sec": q(trial_df["emg_minus_length_of_trial_sec"]),
    "ppg_minus_length_of_trial_sec": q(trial_df["ppg_minus_length_of_trial_sec"]),
    "trials_length_of_trial_ge_last_rpe": int(trial_df["length_ge_last_rpe"].sum()),
    "trials_ppg_shorter_than_emg": int((trial_df["ppg_minus_emg_sec"] < 0).sum()),
    "trials_ppg_longer_than_emg": int((trial_df["ppg_minus_emg_sec"] > 0).sum()),
    "trials_abs_ppg_minus_emg_le_0p5s": int((trial_df["ppg_minus_emg_sec"].abs() <= 0.5).sum()),
    "trials_abs_ppg_minus_emg_le_1s": int((trial_df["ppg_minus_emg_sec"].abs() <= 1.0).sum()),
    "trials_abs_ppg_minus_emg_le_2s": int((trial_df["ppg_minus_emg_sec"].abs() <= 2.0).sum()),
    "trials_abs_ppg_minus_emg_gt_5s": int((trial_df["ppg_minus_emg_sec"].abs() > 5.0).sum()),
}
for k, v in summary_lengths.items():
    print(k, ":", v)

# 채널/파일 간 행 수가 다른 trial (알려진 파일 손상 포함) — 자동 제외하지 않고 목록만 남긴다.
irregular = trial_df[(trial_df["emg_channel_rows_spread"] != 0) | (trial_df["imu_file_rows_spread"] != 0)][
    ["subject", "task", "emg_rows_min", "emg_rows_max", "imu_rows_min", "imu_rows_max", "ppg_rows", "emg_dur_sec", "imu_dur_sec", "ppg_dur_sec"]]
print()
print("모달리티 내부 행 수가 서로 다른 trial:", len(irregular))
display(irregular)
write_once_csv(irregular, OUT_DIR / "within_modality_row_count_irregular_trials.csv")
''')

md(r'''
## 3. 대표 사례 선택과 파일 앞뒤 확인 (A)

사례는 **길이 통계의 규칙**으로만 고른다(파형·모델 성능·label을 보지 않는다):
1. `ppg_dur - emg_dur`이 가장 큰 3개, 가장 작은(가장 음수인) 3개, 0에 가장 가까운 3개
2. seed 42로 무작위 추출한 3개
3. 이미 알려진 결함이 시간축에 영향을 주는지 보기 위한 고정 사례: S03 40-50 internal(EMG 결함), S03 30-40 internal(IMU Shoulder 짧음), S27 30-40 internal(IMU Sternum acc 결함)

각 사례에서 EMG 6채널·IMU 18개 파일·PPG의 **앞/뒤 상수 구간 길이, NaN, 0 개수**를 읽기 전용으로 센다. 상수 구간이 길다는 것은 padding 또는 기록 정지의 **의심 흔적**일 뿐 원인을 확정하지 않는다.
PPG는 204개 trial 전체에 대해서도 앞/뒤 상수 구간을 센다(파일이 작다).
''')

code(r'''
def edge_stats(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    ch = np.flatnonzero(np.diff(x) != 0)
    lead = int(ch[0] + 1) if len(ch) else n
    trail = int(n - ch[-1] - 1) if len(ch) else n
    runs = np.diff(np.concatenate([[-1], ch, [n - 1]]))
    return {"n": n, "nan": int(np.isnan(x).sum()), "n_zero": int((x == 0).sum()), "lead_const_run": lead, "trail_const_run": trail,
            "longest_const_run": int(runs.max()) if len(runs) else n, "first": float(x[0]), "last": float(x[-1])}

def load_first_col(path):
    return pd.read_csv(path, encoding="utf-8-sig").iloc[:, 0].to_numpy(dtype=np.float64)

# PPG 전체 204 trial
ppg_edge_rows = []
for _, r in trial_df.iterrows():
    if not r["trial_dir_exists"] or r["ppg_rows"] is None or pd.isna(r["ppg_rows"]):
        continue
    f = sorted((DATASET_ROOT / r["trial_dir"] / "PPG data").glob("*.csv"))[0]
    e = edge_stats(load_first_col(f))
    ppg_edge_rows.append({"subject": r["subject"], "task": r["task"], **e})
ppg_edge_df = pd.DataFrame(ppg_edge_rows)
write_once_csv(ppg_edge_df, OUT_DIR / "ppg_edge_runs_all_trials.csv")
print("PPG 앞/뒤 상수 구간(샘플 수, 200 Hz) 분포 - 204 trial 전체")
display(ppg_edge_df[["lead_const_run", "trail_const_run", "longest_const_run", "nan", "n_zero"]].describe().round(2))

# 사례 선택 (길이 통계 규칙 + 고정 결함 사례)
d = trial_df.dropna(subset=["ppg_minus_emg_sec"]).copy()
sel = {}
for _, r in d.sort_values("ppg_minus_emg_sec", ascending=False).head(3).iterrows(): sel[(r["subject"], r["task"])] = "PPG가 EMG보다 가장 긺"
for _, r in d.sort_values("ppg_minus_emg_sec", ascending=True).head(3).iterrows(): sel[(r["subject"], r["task"])] = "PPG가 EMG보다 가장 짧음"
for _, r in d.assign(a=d["ppg_minus_emg_sec"].abs()).sort_values("a").head(3).iterrows(): sel[(r["subject"], r["task"])] = "PPG-EMG 차이가 0에 가장 가까움"
rng = np.random.default_rng(42)
for i in rng.choice(len(d), size=3, replace=False):
    r = d.iloc[int(i)]; sel.setdefault((r["subject"], r["task"]), "seed 42 무작위")
for s_, t_, why in [(3, "task2_45i", "고정: S03 EMG 결함 trial"), (3, "task1_35i", "고정: S03 IMU Shoulder 짧은 파일 trial"), (27, "task1_35i", "고정: S27 IMU Sternum acc 결함 trial")]:
    sel.setdefault((s_, t_), why)

case_rows = []
for (s_, t_), why in sel.items():
    r = trial_df[(trial_df["subject"] == s_) & (trial_df["task"] == t_)].iloc[0]
    td = DATASET_ROOT / r["trial_dir"]
    base = {"subject": s_, "task": t_, "selection_reason": why}
    for f in sorted((td / "EMG data").glob("*.csv")):
        case_rows.append({**base, "modality": "EMG", "file": f.stem, "fs": FS["EMG"], **edge_stats(load_first_col(f))})
    for f in sorted((td / "IMU data").rglob("*.csv")):
        df_ = pd.read_csv(f, encoding="utf-8-sig")
        for c in df_.columns:
            case_rows.append({**base, "modality": "IMU", "file": f.parent.name + "/" + c, "fs": FS["IMU"], **edge_stats(df_[c].to_numpy(dtype=np.float64))})
    for f in sorted((td / "PPG data").glob("*.csv")):
        case_rows.append({**base, "modality": "PPG", "file": f.stem, "fs": FS["PPG"], **edge_stats(load_first_col(f))})
case_df = pd.DataFrame(case_rows)
case_df["lead_const_sec"] = case_df["lead_const_run"] / case_df["fs"]
case_df["trail_const_sec"] = case_df["trail_const_run"] / case_df["fs"]
write_once_csv(case_df, OUT_DIR / "selected_cases_edge_check.csv")
print("선택된 사례 수:", len(sel))
display(pd.DataFrame([{"subject": k[0], "task": k[1], "selection_reason": v} for k, v in sel.items()]))
agg = case_df.groupby(["modality"]).agg(files=("file", "count"), lead_max_s=("lead_const_sec", "max"), trail_max_s=("trail_const_sec", "max"), nan=("nan", "sum")).round(3)
display(agg)
''')

code(r'''
# 3b. EMG/IMU 앞뒤 상수 구간 전수(204 trial): 파일 끝이 실제 신호의 끝인지, 상수/0 padding 흔적이 있는지 본다(읽기 전용, 제외·수정 없음).
edge_rows = []
t0 = time.perf_counter()
for _, r in trial_df.iterrows():
    td = DATASET_ROOT / r["trial_dir"]
    for f in sorted((td / "EMG data").glob("*.csv")):
        e = edge_stats(load_first_col(f))
        edge_rows.append({"subject": r["subject"], "task": r["task"], "modality": "EMG", "file": f.stem, "fs": FS["EMG"], **e})
    for f in sorted((td / "IMU data").rglob("*.csv")):
        df_ = pd.read_csv(f, encoding="utf-8-sig")
        for c in df_.columns:
            e = edge_stats(df_[c].to_numpy(dtype=np.float64))
            edge_rows.append({"subject": r["subject"], "task": r["task"], "modality": "IMU", "file": f.parent.name + "/" + c, "fs": FS["IMU"], **e})
edge_all = pd.DataFrame(edge_rows)
edge_all["lead_const_sec"] = edge_all["lead_const_run"] / edge_all["fs"]
edge_all["trail_const_sec"] = edge_all["trail_const_run"] / edge_all["fs"]
print("전수 확인 소요:", round(time.perf_counter() - t0, 1), "초 | 파일-열 수:", len(edge_all))
write_once_csv(edge_all[["subject", "task", "modality", "file", "n", "lead_const_run", "trail_const_run", "lead_const_sec", "trail_const_sec", "longest_const_run", "nan", "n_zero", "first", "last"]],
               OUT_DIR / "edge_runs_emg_imu_all_trials.csv")
for mod in ["EMG", "IMU"]:
    e = edge_all[edge_all["modality"] == mod]
    print(mod, "| 파일-열:", len(e), "| 앞 상수구간 최대(s):", round(e["lead_const_sec"].max(), 3), "| 뒤 상수구간 최대(s):", round(e["trail_const_sec"].max(), 3),
          "| 뒤 상수구간이 1초 이상인 파일-열(표시용 구분, 판정 기준 아님):", int((e["trail_const_sec"] >= 1).sum()), "| 앞 1초 이상:", int((e["lead_const_sec"] >= 1).sum()))
print("뒤 상수구간이 가장 긴 파일-열 상위 8:")
display(edge_all.sort_values("trail_const_sec", ascending=False).head(8)[["subject", "task", "modality", "file", "n", "trail_const_run", "trail_const_sec", "last"]])
print("앞 상수구간이 가장 긴 파일-열 상위 5:")
display(edge_all.sort_values("lead_const_sec", ascending=False).head(5)[["subject", "task", "modality", "file", "n", "lead_const_run", "lead_const_sec", "first"]])

# 뒤 상수구간(1초 이상)과 겹치는 manifest window (정보 제공용; 제외하지 않는다)
_man = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
tails = edge_all[(edge_all["trail_const_sec"] >= 1) & (edge_all["modality"] == "EMG")]
ov_rows = []
for _, tr in tails.iterrows():
    w = _man[(_man["subject_num"] == tr["subject"]) & (_man["task_order"] == tr["task"])]
    tail_start = tr["n"] - tr["trail_const_run"]
    for _, wr in w.iterrows():
        ov = max(0, wr["emg_end"] - max(wr["emg_start"], tail_start))
        if ov > 0:
            ov_rows.append({"window_id": wr["window_id"], "file": tr["file"], "overlap_sec": ov / FS["EMG"], "trail_const_run_sec": tr["trail_const_sec"], "tail_value": tr["last"]})
ov_df = pd.DataFrame(ov_rows)
write_once_csv(ov_df, OUT_DIR / "manifest_windows_overlapping_emg_tail_constant_run.csv")
print("EMG 뒤 상수구간(>=1s)과 겹치는 manifest window:", len(ov_df))
display(ov_df)
''')

md(r'''
## 4. RPE 시간축과 센서 시간축의 관계 (A와 C의 구분)

- **A**: `length_of_trial_(sec)`(exhaustion까지의 지속 시간)과 마지막 실제 RPE 시점, EMG/IMU/PPG의 문서 rate 기준 duration의 차이 분포는 2절 표에 있다.
- **C**: RPE 시간 0(운동 시작)이 EMG/IMU/PPG 파일의 첫 sample과 같은 순간인지, 각 파일이 시작 후 얼마나 지나서 기록이 시작됐는지는 파일에 timestamp가 없어 확인할 수 없다.
  현재 EMG/IMU window는 "파일 첫 sample = RPE 시간 0"이라는 (지금까지 그대로 써 온) 가정 위에 서 있다. 이 가정은 EMG duration과 `length_of_trial`의 차이 분포로 **간접적으로만** 점검할 수 있다.
''')

code(r'''
x = trial_df["emg_minus_length_of_trial_sec"]
print("EMG duration - length_of_trial(초) 분포:", q(x))
print("  |차이| <= 1초 인 trial:", int((x.abs() <= 1).sum()), "/", int(x.notna().sum()), "| 차이가 5초 초과:", int((x.abs() > 5).sum()))
y = trial_df["ppg_minus_length_of_trial_sec"]
print("PPG duration - length_of_trial(초) 분포:", q(y))
print("  |차이| <= 1초 인 trial:", int((y.abs() <= 1).sum()), "/", int(y.notna().sum()), "| 차이가 5초 초과:", int((y.abs() > 5).sum()))
print("length_of_trial >= 마지막 실제 RPE 시점인 trial:", int(trial_df["length_ge_last_rpe"].sum()), "/", len(trial_df))
print("(해석 주의) 위 분포는 '파일 길이가 RPE 시간축의 길이와 얼마나 비슷한가'만 보여 준다. 시작 시점의 정렬을 증명하지 않는다.")
''')

md(r'''
## 5. 종료 시점 일치를 가정한 대응 PPG 구간 계산 (B)

**가정 (B)**: 모든 기록이 같은 순간에 끝났다(수동 동시 종료). 그리고 EMG/IMU는 현재와 같이 파일 첫 sample이 RPE 시간 0이다.
- 기준 종료 시각 `D` = 해당 trial의 EMG 채널 duration 중앙값(초). EMG/IMU는 trigger box로 동기화되었다는 원문 서술이 있으나, 두 duration이 다른 trial이 있어(2절) 기준 선택에 따른 차이를 `D_imu` 기준으로도 계산해 비교한다.
- PPG는 종료 시각이 같다고 보므로 PPG 파일의 **마지막 sample = 시각 D**. EMG 시간축의 시각 τ초는 PPG index `N_ppg - (D - τ) * 200`에 대응한다.
- window `[t-10, t)`의 PPG 구간: `start = round((t-10 - o + s) * 200)`, `end = round((t - o + s) * 200)`, 여기서 `o = D - D_ppg`(PPG가 EMG보다 짧으면 o>0, PPG가 시작 후 늦게 기록되기 시작했다는 뜻), `s`는 민감도 이동(초).
  구간이 `[0, N_ppg]` 안에 들어갈 때만 "대응 구간 존재"로 센다. **밖이면 그 window는 PPG 모달리티에서 제외 대상이며 padding·늘리기·보간으로 채우지 않는다.**
- 이 계산은 **파일 길이(메타데이터)** 만 이용하며 RPE label·신호 내용·모델 성능을 쓰지 않는다. window `[t-10, t)`의 입력은 시각 t 이전 PPG 샘플뿐이고, 파일 끝의 미래 신호값은 입력에 쓰지 않는다. 다만 `D`(파일 전체 길이)를 알아야 offset을 계산하므로 오프라인 재생 분석에서만 성립하며 실시간 추론에는 적용할 수 없다.
- 배포 CSV에 사후 정렬이 이미 반영되었는지 확인되지 않았으므로(C), 이 계산은 "PPG 파일 끝 = 공통 종료"라는 하나의 가정만 사용하고 추가 보정을 덧붙이지 않는다. (이미 앞쪽이 잘렸다면 시작 대응이 달라질 수 있다.)
- 비교용으로 **시작 정렬 가정**(PPG 첫 sample = RPE 시간 0)의 구간 존재 수도 함께 센다. 이것은 문서가 지지하는 가정이 아니라 대조용이다.
''')

code(r'''
manifest = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
print("manifest windows:", len(manifest))
keyed = manifest.merge(trial_df[["subject", "task", "emg_dur_sec", "imu_dur_sec", "ppg_rows", "ppg_dur_sec", "length_of_trial_sec"]],
                       left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
assert len(keyed) == len(manifest) and keyed["ppg_rows"].notna().all(), "PPG 행 수가 없는 window가 있다"
keyed["ppg_rows"] = keyed["ppg_rows"].astype(int)

def map_windows(df, ref_col, shifts):
    # 종료 정렬 가정(B): PPG 마지막 sample = 기준 종료 시각. 구간이 파일 안에 있는지만 판정한다(padding/보간 없음).
    D = df[ref_col].to_numpy(); N = df["ppg_rows"].to_numpy(); t = df["t_sec"].to_numpy()
    o = D - N / FS["PPG"]
    out = {}
    for s in shifts:
        a = np.round((t - 10 - o + s) * FS["PPG"]).astype(np.int64)
        b = np.round((t - o + s) * FS["PPG"]).astype(np.int64)
        out[s] = (a, b, (a >= 0) & (b <= N))
    return o, out

o_emg, m_emg = map_windows(keyed, "emg_dur_sec", SHIFTS_SEC)
o_imu, m_imu = map_windows(keyed, "imu_dur_sec", SHIFTS_SEC)
keyed["o_sec_end_aligned_emg_ref"] = o_emg

# 시작 정렬(대조용): PPG index = (RPE 시각 - 10 + s) * 200
def start_aligned(df, shifts):
    N = df["ppg_rows"].to_numpy(); t = df["t_sec"].to_numpy(); out = {}
    for s in shifts:
        a = np.round((t - 10 + s) * FS["PPG"]).astype(np.int64); b = np.round((t + s) * FS["PPG"]).astype(np.int64)
        out[s] = (a, b, (a >= 0) & (b <= N))
    return out
m_start = start_aligned(keyed, SHIFTS_SEC)

rows = []
for s in SHIFTS_SEC:
    rows.append({"shift_sec": s, "end_aligned_emg_ref": int(m_emg[s][2].sum()), "end_aligned_imu_ref": int(m_imu[s][2].sum()), "start_aligned_contrast": int(m_start[s][2].sum())})
count_df = pd.DataFrame(rows)
display(count_df)

common_end_emg = np.logical_and.reduce([m_emg[s][2] for s in SHIFTS_SEC])
common_end_imu = np.logical_and.reduce([m_imu[s][2] for s in SHIFTS_SEC])
common_start = np.logical_and.reduce([m_start[s][2] for s in SHIFTS_SEC])
common_both_refs = common_end_emg & common_end_imu
print("전체 manifest window:", len(keyed))
print("종료 정렬 가정(EMG 기준) s=0 에서 대응 구간이 존재하는 window:", int(m_emg[0.0][2].sum()))
print("종료 정렬 가정(IMU 기준) s=0 에서 대응 구간이 존재하는 window:", int(m_imu[0.0][2].sum()))
print("모든 이동량(", SHIFTS_SEC, ")에서 동시에 구간이 존재하는 공통 window (EMG 기준):", int(common_end_emg.sum()), "| (IMU 기준):", int(common_end_imu.sum()), "| 두 기준 모두:", int(common_both_refs.sum()))
print("시작 정렬 대조 가정에서 모든 이동량 공통 window:", int(common_start.sum()))
print("[표현] 위 수는 '가정 아래 구간 확보 가능'이며 '정렬 검증 완료'가 아니다.")

keyed["ppg_span_exists_shift0_end_emg"] = m_emg[0.0][2]
keyed["ppg_span_exists_all_shifts_end_emg"] = common_end_emg
keyed["ppg_span_exists_all_shifts_end_both_refs"] = common_both_refs
keyed["ppg_start_idx_end_emg_shift0"] = m_emg[0.0][0]
keyed["ppg_end_idx_end_emg_shift0"] = m_emg[0.0][1]
map_cols = ["window_id", "subject_num", "task_order", "t_sec", "label", "emg_dur_sec", "imu_dur_sec", "ppg_rows", "ppg_dur_sec", "o_sec_end_aligned_emg_ref",
            "ppg_start_idx_end_emg_shift0", "ppg_end_idx_end_emg_shift0", "ppg_span_exists_shift0_end_emg", "ppg_span_exists_all_shifts_end_emg", "ppg_span_exists_all_shifts_end_both_refs"]
write_once_csv(keyed[map_cols], OUT_DIR / "window_ppg_mapping_end_aligned_assumption.csv")
write_once_csv(count_df, OUT_DIR / "window_counts_by_shift.csv")
''')

code(r'''
# 어떤 window가 빠지는가: 사후에 성능을 보고 고른 것이 아니라 파일 길이(o)와 t만으로 결정된다. 분포만 확인한다.
lost = keyed[~keyed["ppg_span_exists_all_shifts_end_emg"]]
print("공통 window에서 빠지는 window:", len(lost), "| trial 수:", lost[["subject_num", "task_order"]].drop_duplicates().shape[0])
print("빠지는 window의 label 분포:", lost["label"].value_counts().to_dict(), "| 전체 label 분포:", keyed["label"].value_counts().to_dict())
print("빠지는 window의 t_sec 분포:", lost["t_sec"].describe().round(1).to_dict())
o_tr = trial_df.assign(o=trial_df["emg_dur_sec"] - trial_df["ppg_dur_sec"])["o"]
print("trial별 o = D_emg - D_ppg (초, 양수=PPG가 짧음) 분포:", q(o_tr))
print("  |o| <= 0.5:", int((o_tr.abs() <= 0.5).sum()), "| <= 1:", int((o_tr.abs() <= 1).sum()), "| <= 2:", int((o_tr.abs() <= 2).sum()), "| > 5:", int((o_tr.abs() > 5).sum()), "/", int(o_tr.notna().sum()))
# subject 27, subject 3 등 알려진 결함 trial의 시간축 영향 확인
for s_, t_ in [(3, "task2_45i"), (3, "task1_35i"), (27, "task1_35i")]:
    r = trial_df[(trial_df["subject"] == s_) & (trial_df["task"] == t_)].iloc[0]
    print("known-defect trial", (s_, t_), "| EMG dur", round(r["emg_dur_sec"], 2), "IMU dur(median)", round(r["imu_dur_sec"], 2), "IMU min-file dur", round(r["imu_rows_min"] / FS["IMU"], 2), "PPG dur", round(r["ppg_dur_sec"], 2), "length_of_trial", r["length_of_trial_sec"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(o_tr.dropna(), bins=40); ax[0].set_title("D_emg - D_ppg per trial (s)"); ax[0].set_xlabel("seconds (positive: PPG shorter)")
ax[1].plot(count_df["shift_sec"], count_df["end_aligned_emg_ref"], "o-", label="end-aligned (EMG ref)"); ax[1].plot(count_df["shift_sec"], count_df["start_aligned_contrast"], "s--", label="start-aligned (contrast)")
ax[1].set_title("windows with a PPG span vs. shift"); ax[1].set_xlabel("shift (s)"); ax[1].legend(fontsize=8)
fig.tight_layout()
_png = OUT_DIR / "ppg_alignment_followup_overview.png"
if not _png.exists():
    fig.savefig(_png, dpi=140, bbox_inches="tight"); print("그림 저장:", _png)
plt.show()

summary = {
    **{"lengths": summary_lengths},
    "manifest_windows": int(len(keyed)),
    "shift_candidates_sec": SHIFTS_SEC,
    "counts_by_shift": count_df.to_dict(orient="records"),
    "windows_with_span_shift0_end_aligned_emg_ref": int(m_emg[0.0][2].sum()),
    "windows_with_span_all_shifts_end_aligned_emg_ref": int(common_end_emg.sum()),
    "windows_with_span_all_shifts_end_aligned_imu_ref": int(common_end_imu.sum()),
    "windows_with_span_all_shifts_both_refs": int(common_both_refs.sum()),
    "windows_with_span_all_shifts_start_aligned_contrast": int(common_start.sum()),
    "note": "가정(B) 아래 구간 확보 가능한 window 수이며 정렬 검증 완료를 뜻하지 않는다. 문서 근거는 doc_evidence.md 참조.",
}
write_once_json(summary, OUT_DIR / "summary.json")
print()
print("저장 기록:", LOG)
''')

code(r'''
# 5b. 이동량 후보 집합별 '공통 평가 window' 크기와 클래스 분포 (서로 다른 window 집합을 비교하는 문제를 피하기 위한 설계 정보).
# 어떤 집합을 쓸지는 Test 성능이 아니라 이 표(구간 존재 여부와 클래스 분포)로만 정한다.
cand_sets = {
    "S0: {0}": [0.0],
    "S1: {-0.5,0,+0.5}": [-0.5, 0.0, 0.5],
    "S2: {-1,-0.5,0,+0.5,+1}": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "S3: {-2..+2 전체 7개}": SHIFTS_SEC,
    "S4: {0,+0.5,+1,+2} (비음수 이동만)": [0.0, 0.5, 1.0, 2.0],
}
set_rows = []
for name, sh in cand_sets.items():
    ok = np.logical_and.reduce([m_emg[s][2] for s in sh])
    sub = keyed[ok]
    set_rows.append({"shift_set": name, "n_windows": int(ok.sum()), "Low": int((sub["label"] == "Low").sum()), "Moderate": int((sub["label"] == "Moderate").sum()),
                     "High": int((sub["label"] == "High").sum()), "n_trials": int(sub[["subject_num", "task_order"]].drop_duplicates().shape[0]),
                     "n_subjects": int(sub["subject_num"].nunique())})
set_df = pd.DataFrame(set_rows)
display(set_df)
write_once_csv(set_df, OUT_DIR / "common_window_sets_by_shift_set.csv")
print("전체 manifest 클래스 분포:", keyed["label"].value_counts().to_dict())
# 음수 이동(PPG를 더 이른 시각으로 옮김)은 t=10 window의 시작이 파일 시작(시각 0)보다 앞서므로 구간이 없다 -> 음수 이동을 포함하면 t=10 window(주로 Low)가 통째로 빠진다.
_t10 = keyed[keyed["t_sec"] == 10]
print("t=10 window 수:", len(_t10), "| label 분포:", _t10["label"].value_counts().to_dict())
''')

md(r'''
## 6. 판단과 다음 실험 제안 (실행 결과를 본 뒤 Work가 결정)

이 Notebook은 어떤 offset도 "정답"으로 선택하지 않는다. 결과 해석과 제안은 `results/ppg_alignment_followup/README_followup.md`와 인수인계 문서에 정리한다.
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbformat.validate(nb)
with open(OUT, "x", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("생성:", OUT, "| cells:", len(cells))
