# 인수인계 문서: M1 / Data Integrity Audit

작성 시각: 2026-09-30 12:29 (KST, 이 세션 기준)
작성자: Claude Code (이전 세션)
목적: 컨텍스트 한도로 인한 세션 전환. 다음 세션이 정확히 이어갈 수 있도록 현재 상태를 기록한다.

이 문서는 기존 이력을 덮어쓰지 않는다. 이 문서가 처음 생성되는 시점이므로 별도 보존할
이전 버전은 없다. 향후 갱신 시에는 이 섹션 아래에 "## 갱신 이력"을 추가하고 이전 내용을
유지한 채 덧붙인다.

---

## 1. 지금 실행 중인 작업 상태

### 상태: **완료 (COMPLETED)** — 이 문서 작성 직후 완료 확인됨

**갱신 (2026-09-30 12:30, 같은 세션 내 후속 확인)**: 아래는 문서를 처음 작성할 때
(12:29, 프로세스가 아직 실행 중이던 시점)의 기록이다. 문서를 저장한 직후 백그라운드
프로세스가 정상 종료(exit code 0)되었다는 알림을 받았고, 실제로 다음을 확인했다.

- `results/data_integrity_audit/v1/`에 예상된 6개 파일이 모두 존재함(12:20~12:30 사이 생성):
  `run_info.json`, `raw_emg_extreme_value_full_scan.csv`, `directly_affected_windows.csv`,
  `fold_normalization_integrity.csv`, `m0_checkpoint_reevaluation.csv`, `audit_summary.json`.
- `fold_normalization_integrity.csv`, `m0_checkpoint_reevaluation.csv` 모두 **6줄**
  (헤더 1 + fold 5개) — 5개 fold 전부 정상 처리됨을 확인.
- 로그 파일(`run5a_output.txt`) 마지막 줄에서 "이 Notebook은 진단만 수행했다. M0/M1 재학습,
  window 제외 적용, checkpoint 덮어쓰기는 수행하지 않았다. 기존 results/ 최상위 파일과
  01~05번 Notebook은 변경되지 않았다"는 self-check 출력까지 확인됨.

아래(원래 12:29 시점 기록)는 **참고용으로 그대로 보존**한다. "완료 여부를 확인하는 방법"
절차 자체는 다음 세션에서 유사한 상황이 재발할 경우에도 여전히 유효하다.

---

#### (원본 기록, 12:29 시점 — 프로세스가 아직 실행 중이라고 판단했던 근거)

이 세션이 종료되면 아래 task ID로는 새 세션에서 진행 상황을 조회할 수 없다(세션 전용).
따라서 OS 프로세스 확인과 파일 기반 확인 방법을 함께 남긴다.

- **실행 명령(원본)**:
  ```
  MPLBACKEND=Agg PYTHONPATH="<세션 임시 pylibs 경로>" PYTHONIOENCODING=utf-8 \
    "C:\Users\KonYang\miniconda3\python.exe" \
    "C:/Users/KonYang/AppData/Local/Temp/claude/D---------3-2--/0da28290-da44-42c3-b9a4-e69f060295e5/scratchpad/nb5a_extracted.py"
  ```
  - 이 스크립트는 `05a_data_integrity_audit.ipynb`의 코드 셀을 그대로 이어붙여 추출한 것이다
    (Jupyter에서 셀을 순서대로 실행한 것과 동일한 코드).
  - **재현용 스냅샷을 프로젝트 안에 복사해 두었다**(세션 임시 폴더가 사라져도 재현 가능):
    `D:\홍성우\설계\3-2설계\results\data_integrity_audit\scripts\nb5a_extracted_snapshot.py`
- **작업 디렉터리**: `D:\홍성우\설계\3-2설계` (cwd로 지정하고 실행)
- **이 세션에서의 background task ID**: `bf4ohtvbo` (새 세션에서 조회 불가능할 수 있음, 참고용으로만 기록)
- **확인된 OS PID**: `20004` (python.exe, `C:\Users\KonYang\miniconda3\python.exe`로 실행됨)
  - 새 세션에서 다음으로 생존 여부를 확인한다(PowerShell):
    ```
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
      Where-Object { $_.CommandLine -like "*nb5a_extracted*" } |
      Select-Object ProcessId, CommandLine, CreationDate
    ```
  - 이 세션에서 마지막으로 확인한 시점(2026-09-30 12:29:13 KST)까지는 PID 20004가 살아있었고
    메모리 사용량이 계속 증가하는 중이었다(정지/행 상태가 아니라 실제로 진행 중이라는 근거).
- **stdout/stderr 로그 파일**(세션 임시 경로, 새 세션에서 접근 불가능할 수 있음):
  `C:\Users\KonYang\AppData\Local\Temp\claude\D---------3-2--\0da28290-da44-42c3-b9a4-e69f060295e5\scratchpad\run5a_output.txt`
  - 이 세션에서 마지막 확인 시점까지 이 파일은 **0바이트**였다. Python이 파일로 리다이렉트될 때
    표준출력을 블록 버퍼링하기 때문에, 프로세스가 끝나기 전까지 내용이 보이지 않는 것이
  정상이다(이전 유사 실행들에서도 동일하게 관찰됨). 0바이트라는 사실만으로 진행이 없다고
    판단하지 않는다.
  - **이 로그 파일은 세션 임시 폴더에 있으므로 새 세션에서 접근하지 못할 수 있다.** 접근
    가능한 영구 로그가 별도로 없다는 한계를 명시한다.

### 지금까지 확인된 실제 진행 단계 (파일 생성 시각 기준, 가장 신뢰도 높은 근거)

`results/data_integrity_audit/v1/` 폴더에 아래 3개 파일이 **2026-09-30 12:20**에 생성되어
있음을 실제로 확인했다(Section 2, 3 완료를 의미):

| 파일 | 상태 | 내용 요약 |
|---|---|---|
| `run_info.json` | 존재함 (12:20) | `{"created_at": "2026-09-30T12:20:32", "version": "v1"}` |
| `raw_emg_extreme_value_full_scan.csv` | 존재함 (12:20) | 1,309개 window가 참조하는 전체 trial x 6채널 EMG 전수 스캔 결과. **정확히 2건**만 발견됨(아래 4절 참고) |
| `directly_affected_windows.csv` | 존재함 (12:20) | 직접 영향받는 window **정확히 1개**(Subject 3, task2_45i, t=10s) |

아직 생성되지 않은 파일(= 아직 도달하지 못한 단계, **완료로 간주하지 않음**):

- `fold_normalization_integrity.csv` (Section 4, fold별 loop 완료 시 생성)
- `m0_checkpoint_reevaluation.csv` (Section 4, fold별 loop 완료 시 생성)
- `audit_summary.json` (Notebook 마지막 셀 완료 시 생성 — **이 파일이 생겨야 전체 실행이 끝난 것이다**)

즉, 이 세션 종료 시점 기준으로 **Section 1~3은 파일 근거로 완료가 확인되고, Section 4(fold별
5회 반복 재로딩 + checkpoint 재평가)는 진행 중이며 몇 번째 fold까지 끝났는지는 확인하지
못했다.** fold 1개당 학습 데이터 재로딩에 약 85~95초가 걸린다는 것을 이전 실행들에서
확인했으므로(아래 5절 환경 정보 참고), 5개 fold 전체에는 최소 7~8분 이상이 걸릴 것으로
추정되지만 이는 추정이며 확정이 아니다.

### 새 세션에서 완료 여부를 확인하는 방법 (우선순위 순)

1. **가장 확실한 방법**: `results/data_integrity_audit/v1/audit_summary.json` 파일이
   존재하는지 확인한다. 존재하면 Notebook의 마지막 셀까지 실행이 끝난 것이다. **단, 파일이
   존재한다는 이유만으로 오류 없이 끝났다고 판단하지 말고, 그 안의 `4_fold_integrity`와
   `4_m0_reevaluation` 리스트에 5개 fold가 모두 들어 있는지, `fold_normalization_integrity.csv`
   / `m0_checkpoint_reevaluation.csv`의 행 수가 5인지 반드시 열어서 확인한다.**
2. `results/data_integrity_audit/v1/` 폴더에 파일이 3개인지(진행 중/중단) 6개인지(완료
   가능성)를 `ls`로 확인한다.
3. PowerShell로 PID 20004(또는 `nb5a_extracted`가 커맨드라인에 포함된 python.exe 프로세스)가
   아직 살아있는지 확인한다. 살아있지 않은데 `audit_summary.json`도 없다면, **중간에 오류로
   중단되었거나 세션 종료 시 함께 종료되었을 가능성**이 있다 — 이 경우 어느 fold까지
   처리됐는지는 `fold_normalization_integrity.csv`/`m0_checkpoint_reevaluation.csv`의 존재
   여부와 행 수로만 판단한다(둘 다 fold 루프 안에서 각 fold 처리 후 갱신되는 것이 아니라
   **루프 전체가 끝난 뒤 한 번에** 저장되므로, 둘 중 하나라도 있으면 루프 전체가 정상
   종료된 것이고, 없으면 루프 도중 중단된 것으로 판단한다).
4. 재실행이 필요하다면 중복 실행을 피하기 위해 먼저 3번을 확인한 뒤, 필요한 경우에만
   `results/data_integrity_audit/scripts/nb5a_extracted_snapshot.py`를 다시 실행한다(base
   miniconda 환경에 이미 torch/scipy/scikit-learn이 설치되어 있으므로 PYTHONPATH override
   없이 `C:\Users\KonYang\miniconda3\python.exe` 로 바로 실행 가능함을 이 세션에서 확인했다).
   재실행 시 `AUDIT_DIR`는 자동으로 `v2`로 생성되므로 `v1`의 부분 결과는 덮어써지지 않는다.

**절대 하지 말 것**: 새 세션에서 컨텍스트 전환을 이유로 이 프로세스를 강제 종료하거나,
확인 없이 동일한 감사를 중복 실행하지 않는다.

---

## 2. 프로젝트 운영 원칙

- **Work**는 설계·실험 판단과 Claude Code에게 전달할 명령문 작성을 담당한다.
- **Claude Code**는 코드 작성·수정을 담당한다.
- 사용자는 **Jupyter Notebook**을 주 작업환경으로 사용한다(Visual Studio/VS Code 아님).
- 원본 `WSD4FEDSRM` 데이터는 **절대 수정하지 않는다**.
- 새 세션은 **`D:\홍성우\설계\3-2설계\CLAUDE.md`를 먼저 읽는다**.
- 현재 주 분석은 **EMG + IMU**다.
- **PPG**는 sample-level synchronization 근거 부족(CONDITIONAL GO)으로 주 분석에서 제외한다.
- 실제로 기록된 RPE 직전 10초 window `[t-10, t)`를 사용하며, 라벨은 Low(6–10) / Moderate(11–14)
  / High(15–20)이다. 보간된 RPE는 사용하지 않는다.
- **Test 성능을 보고 전처리·제외 기준·하이퍼파라미터를 튜닝하지 않는다.**

---

## 3. 기존 M0 / M1 상태

### M0 (`04_m0_baseline.ipynb`)

- window 1,309개(subject-disjoint 5-fold, 34명)
- 모델 파라미터 18,467개
- 기존 5-fold 평균 Macro F1 **0.4049**(사용자가 확정 baseline으로 지정)
- `results/` 최상위의 기존 결과와 checkpoint(`m0_fold0_best.pt` ~ `m0_fold4_best.pt`,
  `fold_metrics.csv`, `oof_predictions.csv`, `training_history.csv`, `config.json`)는
  **보존한다. 삭제하거나 정정 결과로 덮어쓰지 않는다.**
- **현재 이 결과의 유효성을 데이터 결함 관점에서 감사 중이다** (4절 참고). 감사는 이 결과를
  변경하지 않으며, 별도 산출물로만 기록한다.

### M1 (`05_m1_modality_dropout.ipynb`)

- 구현 완료. 정규화 후 sample(window)별로 EMG 또는 IMU 입력 전체를 0으로 대체하는 방식.
- 확률: EMG 제거 0.15 / IMU 제거 0.15 / Clean 0.70. 동시 제거는 발생하지 않도록 구현되어
  있고, 2,000개 sample 기준 시뮬레이션으로 0건 확인됨(이 세션에서 실행 확인).
- M0와 동일한 encoder/classifier 구조, 동일 `results/config.json` 기반 학습 설정(seed, batch
  size, lr, optimizer, epochs, early stopping, AMP 등)을 그대로 재사용하도록 구현되어 있다.
- GPU smoke test **통과**(RTX 5060, CUDA 12.8, AMP 안정 확인, 이 세션에서 실행 확인).
- **전체 5-fold 학습은 아직 실행하지 않았다.**
- `RUN_FULL_M1_TRAINING_AND_COMPARISON = False` 로 유지되어 있음을 이 세션 종료 직전에
  파일에서 직접 재확인했다(셀 42).

---

## 4. 확인된 데이터 결함과 증거

아래는 **실제 실행으로 확인한 사실**과 **아직 추정인 내용**을 분리해서 기록한다. 감사가
아직 완료되지 않았으므로(1절), 이 표는 최종 결론이 아니라 **현재까지 확인된 중간 결과**다.

### 확인된 사실 (직접 실행 결과로 확인됨)

| 항목 | 확인된 내용 | 근거 |
|---|---|---|
| 결함 위치 | Subject 3 / task2_45i(40-50% internal rotation) / anterior_deltoid, infraspinatus 채널 | `WSD4FEDSRM\EMG, IMU, and PPG data\40-50_ internal rotation\Subject 3\EMG data\anterior_deltoid.csv`, `infraspinatus.csv` 직접 열람 |
| 극단값 규모 | anterior_deltoid 최대 절댓값 **3.92e+34**, infraspinatus 최대 절댓값 **7.97e+33** (mV 단위로는 물리적으로 불가능) | `results/data_integrity_audit/v1/raw_emg_extreme_value_full_scan.csv` (이 세션에서 실제 생성됨) |
| 결함 sample 범위 | anterior_deltoid: 0-based sample index 약 39~339(300개), infraspinatus: 약 0~238(238개, trial 시작부터) | 원본 csv 직접 조회(raw text와 float64 파싱 값이 동일함을 확인, 파싱 오류 아님) |
| 데이터셋 전체 스캔 결과 | 1,309개 window가 참조하는 **전체** trial x 6 EMG 채널을 float64로 전수 스캔한 결과, 결함이 있는 (trial, channel) 조합은 **위 2건이 유일**함 | `raw_emg_extreme_value_full_scan.csv` (전체 스캔, 특정 fold/subject만 본 것이 아님) |
| 직접 영향받는 window | **정확히 1개**: Subject 3, task2_45i, t=10s, label=Low, EMG sample [0:10000) | `results/data_integrity_audit/v1/directly_affected_windows.csv` (이 세션에서 실제 생성됨) |
| 전처리 순서(cut vs filter) | `04_m0_baseline.ipynb`의 `load_split()` 실제 코드를 직접 읽어 확인: `load_window_emg()`로 **먼저 10,000-sample window를 슬라이싱**한 뒤, 그 결과에만 `preprocess_emg()`(bandpass filtfilt)를 적용한다 → **"자른 후 필터링"** 순서 | `04_m0_baseline.ipynb` 저장된 셀 소스 직접 인용(재구현이 아님) |
| float32 overflow 재현 | 위 규모의 값을 포함한 float32 배열의 표준편차를 계산하면 실제로 `RuntimeWarning: overflow encountered in square`가 발생하고 결과가 `inf`가 됨을 최소 예제로 재현함 | 이 세션에서 직접 실행 확인 |
| **Fold 2 (1-based)**: Subject 3가 TRAIN | fold_1based=2(코드 fold_0based=1)의 train subject에 Subject 3 포함. 이 fold의 train 데이터로 정규화 통계를 재계산하면 anterior_deltoid, infraspinatus의 std가 **실제로 `inf`**가 되고, 이로 인해 **이 fold의 모든 window(결함이 없는 정상 window 포함)에서 이 두 채널이 정확히 0으로 정규화됨**을 직접 확인함(정상 window인 Subject 1 예시로도 재현) | 이 세션에서 직접 실행 확인(`debug_fold1_stats.py`, 결과는 대화 로그에 있으며 파일로는 미저장 — 필요 시 재실행 가능) |
| **Folds 1, 3, 4 (1-based)**: Subject 3가 VAL | 해당 fold들의 `training_history.csv`에서 val_loss가 **1e30~1e31 규모로 폭증**함을 확인(반면 val_macro_f1은 0.23~0.52 범위로 상대적으로 정상적인 값을 유지) | `results/training_history.csv`(기존 파일) 직접 조회 |
| **Fold 5 (1-based)**: Subject 3가 TEST | 이 fold의 `training_history.csv`는 정상 범위(val_loss 1.14~1.98)이나, `fold_metrics.csv`상 5개 fold 중 **가장 낮은 Macro F1(0.3378)과 QWK(0.0944)**를 보임. 이것이 결함 때문이라고 **단정하지 않는다** — 정황상 일치하지만, 이 fold의 test window가 약 239개이므로 window 1개만으로 이 정도 하락을 완전히 설명하기엔 부족할 수 있고, 2절의 milder outlier들(|z-score|>20)이 함께 기여했을 가능성도 배제되지 않는다 | `results/training_history.csv`, `results/fold_metrics.csv`(기존 파일) 직접 조회 |
| M0 checkpoint 재현성 (5개 fold 전부, 공식 확인 완료) | `05a_data_integrity_audit.ipynb`의 정식 실행으로 **5개 fold 전부**에서 저장된 checkpoint를 불러와 정규화 통계를 재계산하고 Clean 조건으로 재평가했다. 5개 fold 모두 Macro F1/Balanced Accuracy/QWK 차이가 **0 또는 부동소수점 오차 수준(~5.55e-17)**으로 기존 `fold_metrics.csv` 기록과 일치함(예: fold_0based=0 Macro F1 0.4331915488457545 vs 기록 0.4331915488457545, 차이 0.0) | **`results/data_integrity_audit/v1/m0_checkpoint_reevaluation.csv`** (6줄=헤더+fold 5개, 이 세션에서 공식 생성 및 직접 확인함) |
| fold별 normalization finite 여부 (5개 fold 전부, 공식 확인 완료) | fold_0based=1(1-based fold 2, Subject 3=TRAIN)만 `EMG_std_모두_finite=False`, `non_finite_채널=['anterior_deltoid', 'infraspinatus']`. 나머지 4개 fold는 모두 finite. 5개 fold 전부 정규화된 test 데이터에 NaN/Inf 없음, checkpoint 파라미터 전부 finite | **`results/data_integrity_audit/v1/fold_normalization_integrity.csv`** (6줄, 이 세션에서 공식 생성 및 직접 확인함) |

### 아직 추정이거나 확정하지 않은 내용

- 결함의 **근본 원인**(증폭기 포화, ADC 오류, 파일 내보내기 손상 등)은 확정할 수 없다.
  값의 패턴(부호가 번갈아 나타나는 큰 진폭 후 정확히 0.0이 반복되는 구간)이 하드웨어/수집
  단계 결함과 정황상 일치할 뿐이다.
- Fold 5(1-based)의 낮은 Test 성능이 이 결함 **때문이라고 단정하지 않는다**(위 표 참고).
- `|z-score| > 20` 기준으로 더 넓게 진단했을 때 나오는 약 200개의 milder outlier window들에
  대해서는 B유형(저품질 실제 신호)인지 C유형(정상 고진폭 생리 신호)인지 **개별적으로
  확증하지 않았다**. 이번 감사에서 |z-score|>20만으로 제외하거나 정상으로 판정하지 않는다는
  원칙을 지켰다.
- gradient overflow 여부는 기존 `training_history.csv`에 gradient가 저장되어 있지 않으므로
  **기존 기록만으로 확인 불가**.

---

## 5. 파일 및 실행 환경

### 존재를 직접 확인한 파일 (이 세션에서 `ls`/`Read`로 확인, 추정 아님)

| 경로 | 상태 | 비고 |
|---|---|---|
| `D:\홍성우\설계\3-2설계\CLAUDE.md` | 존재 (8,776 bytes, 2026-09-30 00:38 수정) | |
| `D:\홍성우\설계\3-2설계\01_data_audit.ipynb` | 존재 (73,640 bytes) | |
| `D:\홍성우\설계\3-2설계\02_split_window_audit.ipynb` | 존재 (32,960 bytes) | |
| `D:\홍성우\설계\3-2설계\03_preprocessing_audit.ipynb` | 존재 (50,099 bytes) | |
| `D:\홍성우\설계\3-2설계\04_m0_baseline.ipynb` | 존재 (411,882 bytes) | M0 정의/학습 코드 원본, train_one_fold 함수 포함 |
| `D:\홍성우\설계\3-2설계\05_m1_modality_dropout.ipynb` | 존재 (81,193 bytes, 미실행 상태 확인) | `RUN_FULL_M1_TRAINING_AND_COMPARISON=False` 확인됨 |
| `D:\홍성우\설계\3-2설계\05a_data_integrity_audit.ipynb` | 존재 (64,472 bytes, 미실행 상태 확인) | 이번 감사 Notebook 본체, 40개 셀 |
| `D:\홍성우\설계\3-2설계\results\config.json` | 존재 | M0 학습 설정 원본 |
| `D:\홍성우\설계\3-2설계\results\fold_metrics.csv` | 존재 | M0 fold별 Macro F1/Balanced Acc/QWK |
| `D:\홍성우\설계\3-2설계\results\oof_predictions.csv` | 존재 | M0 OOF 예측 |
| `D:\홍성우\설계\3-2설계\results\training_history.csv` | 존재 | M0 epoch별 train/val loss, val macro F1 |
| `D:\홍성우\설계\3-2설계\results\m0_fold0_best.pt` ~ `m0_fold4_best.pt` | 5개 모두 존재 | M0 fold별 best checkpoint |
| `D:\홍성우\설계\3-2설계\results\oof_confusion_matrix.png` | 존재 | |
| `D:\홍성우\설계\3-2설계\results\data_integrity_audit\v1\` | 존재, **6개 산출물 전부 완료 확인** | `run_info.json`, `raw_emg_extreme_value_full_scan.csv`, `directly_affected_windows.csv`, `fold_normalization_integrity.csv`, `m0_checkpoint_reevaluation.csv`, `audit_summary.json` 6개 모두 존재(1절 갱신 내용 참고) |
| `D:\홍성우\설계\3-2설계\results\data_integrity_audit\scripts\` | 존재(이 세션에서 새로 생성) | 아래 참고 |
| `D:\홍성우\설계\3-2설계\HANDOFF_M1_DATA_INTEGRITY_AUDIT.md` | 이 문서(신규 생성) | |

### 이번에 프로젝트 안으로 복사해 보존한 보조 스크립트

세션 임시 폴더에만 있던 재현용 스크립트를 `results/data_integrity_audit/scripts/`로
복사했다(원본은 세션 종료 시 사라질 수 있는 임시 경로였음):

- `gen_notebook5a.js` — `05a_data_integrity_audit.ipynb`를 생성한 Node.js 생성 스크립트
  (Notebook의 코드 원본. Notebook을 수정하려면 이 스크립트를 고치고 `node gen_notebook5a.js`로
  재생성하는 것이 원칙이다)
- `nb5a_extracted_snapshot.py` — `05a` Notebook의 코드 셀만 이어붙인 실행용 스크립트(현재
  백그라운드에서 실행 중인 것과 동일한 내용의 스냅샷)
- `audit_all_folds.py` — 5개 fold 전체의 normalization finite 여부 + M0 checkpoint 재평가를
  검증한 임시 스크립트(이 세션에서 4절의 "fold 1~4 재현성" 확인에 사용)
- `debug_fold1_stats.py` — fold 1(1-based fold 2)의 std=inf 채널 zeroing 현상을 재현한 스크립트
- `debug_input_stats.py`, `debug_val_loss.py` — 초기 이상치 발견 단계에서 사용한 진단 스크립트

### 실행 환경

- **실제 사용 Python**: `C:\Users\KonYang\miniconda3\python.exe` (버전은 아래 참고)
- **Jupyter kernel과의 관계**: 사용자의 실제 Jupyter 서버/kernel 프로세스(`-m notebook`,
  `-m ipykernel_launcher`)도 **동일한** `C:\Users\KonYang\miniconda3\python.exe`를 사용한다
  (이 세션에서 `Get-CimInstance Win32_Process`로 확인). 즉 base miniconda 환경 = 사용자의
  실제 Jupyter 실행 환경이다.
- **이 세션의 검증 방식**: 이 세션은 대부분의 검증을 `PYTHONPATH`로 별도의 임시 폴더
  (`.../scratchpad/pylibs`)를 가리키게 하여 **격리된 패키지 세트로** 실행했다(base
  환경을 건드리지 않기 위함). 이 임시 폴더는 세션 종료 시 함께 사라질 수 있다.
- **중요 확인 사항**: 이 세션 마지막에 **PYTHONPATH override 없이** base miniconda 환경을
  직접 확인한 결과, **base 환경에 이미 다음이 설치되어 있음을 확인했다**:
  - `torch 2.11.0+cu128`, `torch.cuda.is_available() == True`
  - `scipy 1.18.1`
  - `scikit-learn 1.9.1`
  즉 사용자가 M0를 직접 학습할 때 사용한 환경이 바로 이 base 환경으로 보이며, 이 세션이
  별도로 설치한 임시 pylibs와 **버전이 동일**하다(torch 2.11.0+cu128로 일치 확인). 따라서
  새 세션에서는 `PYTHONPATH` override 없이 base 환경의 `python.exe`로 바로
  `nb5a_extracted_snapshot.py`나 `05a_data_integrity_audit.ipynb`를 실행할 수 있을 것으로
  판단된다(다만 pandas/numpy/matplotlib 버전까지 전부 대조 확인하지는 않았다 — 확인 필요
  시 새 세션에서 `python -c "import pandas, numpy, matplotlib; print(...)"`로 직접 조회할 것).
- **GPU**: NVIDIA GeForce RTX 5060, VRAM 약 7.96GB, driver 591.55, CUDA 13.1(드라이버 기준)
  / CUDA 12.8(torch 빌드 기준). `nvidia-smi`로 이 세션에서 직접 확인함.
- **기존 M0 실행 환경 대비 변경 사항**: 이 세션은 base 환경에 **아무 것도 설치/제거하지
  않았다**(모든 pip install은 `--target <임시폴더>`로 격리되었다). 즉 base 환경은 M0를
  학습했을 때와 동일한 상태로 보존되어 있을 가능성이 높으나, **이 세션이 그것을 사전에
  스냅샷 떠두지는 않았으므로 100% 동일하다고 단정할 근거는 없다**(확인 불가능한 부분으로
  명시함).
- 환경을 추가로 변경하거나 패키지를 재설치하지 않을 것을 다음 세션에도 권장한다(이미
  base 환경에 필요한 패키지가 있는 것으로 확인되었으므로 재설치가 필요하지 않을 가능성이
  높다).

---

## 6. 다음 세션의 첫 작업 순서와 금지 사항

### 첫 작업 순서

1. `D:\홍성우\설계\3-2설계\CLAUDE.md`와 이 인수인계 문서를 읽는다.
2. 위 1절의 "새 세션에서 완료 여부를 확인하는 방법"에 따라 감사 프로세스 상태를 확인한다.
3. **완료로 확인되면**(`audit_summary.json` 존재 + 5개 fold 데이터 모두 확인): 오류 유무,
   실행된 Notebook 출력, `results/data_integrity_audit/v1/`의 모든 산출물을 검토한다.
4. **미완료로 확인되면**: 중복 실행하지 않는다. 현재 진행 상태(몇 개 파일이 존재하는지)를
   파악하고, 필요 시에만(예: 프로세스가 죽어 있고 audit_summary.json도 없는 경우) `v2`로
   재실행한다.
5. **실패가 확인되면**: 실패 지점(어느 셀/어느 fold에서 예외가 발생했는지)과 원인을 로그
   또는 재실행으로 확인하고, 필요한 부분만 수정한다(전체를 임의로 다시 설계하지 않는다).
6. 사용자(Work)에게 전달할 감사 요약을 작성한다(아래 항목 포함).

### Work 전달용 요약에 포함할 항목

1. train/validation/test 분리와 누수 여부
2. 결함 파일·sample·window의 정확한 범위
3. fold별 normalization 및 학습·평가에 미친 영향(0-based/1-based 함께 표기)
4. NaN/Inf/overflow 발생 여부
5. M0 checkpoint 재현 결과
6. 아직 확인되지 않은 사항(4절의 "아직 추정" 목록 인용)
7. 데이터 처리 규칙 제안(적용 여부와 무관하게 제안 내용만)
8. M0 재학습 필요 여부와 그 근거

### 금지 사항 (다음 세션에서도 동일하게 적용)

- M0/M1 전체 학습을 새로 시작하지 않는다.
- `RUN_FULL_M1_TRAINING_AND_COMPARISON`을 `True`로 바꾸지 않는다.
- 원본 WSD4FEDSRM 데이터를 수정하지 않는다.
- 기존 `results/` 최상위 결과(M0)를 덮어쓰지 않는다.
- 결함이 의심되는 window를 임의로 제외하지 않는다(제안만 하고 적용하지 않는다).
- clipping, `nan_to_num`, 임의 보간 등으로 문제를 숨기지 않는다.
- Test 성능이 좋아지는 방향으로 threshold나 전처리를 탐색하지 않는다.
- 이 문서나 로그에 없는 검사를 "통과했다"고 주장하지 않는다. 실행 여부가 불확실하면
  불확실하다고 명시한다.

---

## 갱신 이력

### 2026-09-30 (정정 M0 학습 준비 요청 세션) — 상태: **준비 미완료 (학습 시작 안 함)**

**준비 완료와 학습 완료를 구분한다. 현재 둘 다 아니다.**

파일 시스템으로 직접 확인한 사실:
- `04b_m0_baseline_data_integrity_v2.ipynb`는 **프로젝트 루트에 존재하지 않는다.**
  루트의 Notebook은 01, 02, 03, 04, 05, 05a 뿐이다.
- 정정 manifest(1,308개, Low 231 / Moderate 367 / High 710), 정정 M0의 파라미터 수 검증,
  정정 Notebook의 GPU smoke test를 기록한 파일은 `results/`에 **없다.**
  이 항목들은 이전에 완료되었다는 근거를 찾지 못했으므로 "완료"로 간주하지 않는다.
- `results/`에서 12:00 이후 생성된 것은 `data_integrity_audit/v1/`과 `scripts/`뿐이다.
  정정 M0 결과(checkpoint, fold_metrics 등)는 없으며 기존 M0 파일은 수정되지 않았다.
- `RUN_FULL_M1_TRAINING_AND_COMPARISON = False` 유지. `05a`/`05`는 출력·실행 카운트 0.

`test_used_before_best_state_load = true`의 의미 (04_m0_baseline.ipynb `train_one_fold` 코드 직접 확인):
- 05a 감사는 `train_one_fold` 소스에서 `model.load_state_dict(best_state)` **이전에**
  문자열 `test_loader`가 나오는지만 검사한다. 이 검사는 단순 문자열 일치이며 true는
  "언급이 있다"는 뜻이다.
- 실제로는 `test_loader`가 **생성**(DataLoader 구성, 3691행)만 best_state 복원 이전에
  이루어지고, test를 **순회(추론)**하는 코드는 `load_state_dict(best_state)` 이후에만 있다.
  epoch 루프 안에서 test 지표는 계산되지 않고, best checkpoint 선택 기준은 validation
  Macro F1뿐이다. 따라서 기존 코드에서 test가 checkpoint 선택·early stopping에 쓰인
  증거는 없다. 이 결론은 코드 읽기에 근거하며 별도 실행으로 재검증한 것은 아니다.
- 기존 코드의 남은 문제(정정 Notebook에서 고쳐야 할 것): (a) test 데이터를 train 통계로
  정규화하는 것 자체는 정상이나 test도 학습 전에 함께 로딩됨, (b) `nan_found`는 기록만 하고
  **예외를 발생시키지 않으므로** NaN/Inf가 있어도 학습이 계속됨(정정 M0 요구사항인
  "명시적 실패 처리"에 미달), (c) fold별 seed 재설정은 14.8절에서 1회만 수행되어
  fold마다 다시 설정하지 않음.
- 이번 세션에서 셸(PowerShell/Bash) 실행이 auto-mode 분류기 오류로 반복 차단되어
  Notebook 생성 후 검증(manifest 개수, 파라미터 수, smoke test)을 수행할 수 없었다.

다음 세션 작업 순서:
1. 04b Notebook을 04에서 파생해 새 파일로 생성한다(04 원본 수정 금지). 정정 manifest는
   05a `directly_affected_windows.csv`의 window 1개(Subject 3, task2_45i, t=10s)만 제외.
2. manifest 총 1,308개와 클래스 분포 Low 231 / Moderate 367 / High 710를 **실제 계산으로
   확인**한다(이 수치는 사용자 지시문에 있으나 파일 근거로 아직 재현하지 못했다).
3. 출력 경로는 `results/m0_data_integrity_v2/`(새 폴더, 존재 시 학습 중단)를 사용한다.
4. 위 (b), (c) 수정, fold별 모델·optimizer 신규 생성, 학습 후 요약 셀 추가.
5. 검증(finite, 파라미터 18,467개, GPU smoke)을 실행한 뒤에만 실행 플래그를 True로 설정한다.
   실제 전체 학습은 사용자가 Jupyter에서 실행한다.

### 2026-09-30 (04b 생성·검증 세션) — 상태: **04b 생성 및 사전 검증 완료, 학습 플래그 False 유지 (2번째 결함 window 결정 대기)**

준비 완료와 학습 완료는 다른 상태다. **학습은 시작하지 않았고 결과 폴더 `results/data_integrity_v2/m0/`는 존재하지 않는다.**

**생성물**
- `04b_m0_baseline_data_integrity_v2.ipynb` (26셀, 생성 스크립트 `results/data_integrity_v2/scripts/gen_notebook04b.py`)
- `results/data_integrity_v2/manifest/` (정정 manifest 1,308, 정정 전 1,309, excluded_windows, class_distribution)
- `results/data_integrity_v2/verification/` (fold별 정정 normalization 통계 5개, class weight, split 검증, 검증 실행 JSON, `logs/`)
- `results/data_integrity_v2/correction_record.md` (`test_used_before_best_state_load` 오탐 정정 + 기존 M0와 달라진 관리 사항)

**실제 실행으로 확인된 사전 검증 (학습 플래그 끈 상태로 셀을 실행, exit 0)**
- manifest 1,308 / Low 231, Moderate 367, High 710 / 기존 대비 차집합 = `S03|task2_45i|t010` 1개. 재구성한 정정 전 manifest는 기존 M0 OOF의 window 집합과 동일.
- split: subject overlap 0, 34명 포함, fold별 test subject가 기존 OOF와 동일, 정정 전 manifest 기준 fold별 train/val/test window 수가 기존 `fold_metrics.csv`와 동일. 정정 후 변화는 fold1 val -1, fold2 train -1, fold3 val -1, fold4 val -1, fold5 test -1 (나머지 동일). train/val subject 목록은 기존 결과에 저장돼 있지 않아 동일 결정론적 코드로 재현했고, 6개 window 수(15개 값) 일치로 간접 확인함.
- 5개 fold 정정 normalization 통계 finite = True, train-only = True, 정규화 입력 finite = True, 파라미터 18,467, seed 재설정 시 초기 가중치 동일, GPU 1배치 smoke(fp32/AMP 각 3 step) 통과(peak 91 MB).

**새로 발견된 문제 (사전 검증 항목은 통과했으나 학습 전 결정 필요)**
- `S27|task1_35i|t060` (High, RPE 16)의 원본 IMU `Sternum/acc_sternum.csv`에 index 5090–5091 두 sample이 acc_x 143,956.5 / acc_y 12,876.4 / acc_z 9,444.1 m/s² (다른 값의 중앙값은 각각 약 7.2 / 1.1 / 6.5). IMU 18,360개 파일-컬럼 전수 스캔에서 |x|>1e3인 곳은 이 3개 컬럼뿐이다(`verification/logs/`). 이 값은 05a의 EMG 결함(1e34)과 다른 규모지만 물리적으로 타당하지 않은 값으로 보인다(원인은 확정하지 못함).
- 영향: fold0(0-based)는 S27이 train이라 Sternum acc std가 220.9 / 19.6 / 14.5로 부풀려짐(다른 fold는 약 0.5~0.9). fold 1·3·4는 S27이 val, fold 2는 test라 정규화 후 최대 |값|이 약 2.5e5~2.9e5. 이 값은 검증 셀의 `normalized_max_abs_*`로 확인됨(finite 검사는 통과하지만 크기 이상은 잡지 못함).
- 승인된 제외는 window 1개뿐이므로 이 window를 임의로 제외·clipping·보간하지 않았고, 사용자 결정을 기다린다.
- 사전 검증의 raw 경보 상한(1e6)은 이 값을 잡지 못했다. 상한 값을 정하는 것은 별도 결정 사항이다.

**플래그 상태**: `RUN_FULL_M0_V2_TRAINING = False` (04b와 생성 스크립트 모두). M1 전체 학습 플래그(`05`)는 False 유지. 기존 04/05/원본 데이터/기존 결과/기존 checkpoint 미수정.

**다음 작업**: 사용자 결정 후 (A) `S27|task1_35i|t060` 추가 제외(manifest 1,307, High 709로 변경, EXPECTED 값·정정 기록 갱신, 검증 재실행 후 플래그 True), 또는 (B) 그대로 학습. 실제 전체 학습은 사용자가 Jupyter에서 실행.

### 2026-09-30 (S27 IMU 결함 후보 상세 근거) — 상태: 변경 없음 (manifest·플래그·결과 미변경, 학습 없음)

상세 출력: `results/data_integrity_v2/verification/logs/imu_defect_s27_detail_output.txt` (스크립트 `imu_defect_s27_detail.py`), 전수 스캔 스크립트 `imu_raw_scan.py`.

정정: 직전 보고에서 fold 번호 기준이 섞여 있었다. **Subject 27의 역할은 1-based 기준 fold1=TRAIN, fold2=VAL, fold3=TEST, fold4=VAL, fold5=VAL** (0-based 0=TRAIN,1=VAL,2=TEST,3=VAL,4=VAL). 위 절의 "fold0/1·3·4/2"는 0-based 표기다.

확인된 사실
- 파일: `WSD4FEDSRM\EMG, IMU, and PPG data\30-40_ internal rotation\Subject 27\IMU data\Sternum\acc_sternum.csv` (Xsens MTw Awinda, 100 Hz, 단위 m/s², 열 acc_x/y/z, 13,518행=135.18 s).
- 원본 텍스트: idx 5090(파일 5092번째 줄) `143956.535688,12700.122053,-9416.227178`, idx 5091 `-143925.65711,-12876.376407,9444.146727`. float64 파싱값과 동일, 파일 전체에 파싱 불가·필드 수 이상 줄 0, NaN 0.
- 이상 sample은 idx 5090–5091 두 개뿐(세 축 동시), trial 상대시각 50.90–50.91 s. 두 sample은 부호가 반대이고 크기가 거의 같다. 벡터 크기 약 144,822 m/s² (약 14,768 g).
- 전후 정상값: 직전 50 sample acc_x 6.998~7.543, acc_y -1.238~-0.804, acc_z 6.355~6.692. 결함 제외 파일 전체 |Δ|(인접 sample 차) 최대는 1.04/0.74/0.51 m/s².
- 같은 시각 다른 센서(Forearm/Hand/Pelvis/Shoulder/Upper arm의 acc·gyr·mag, Sternum의 gyr·mag, EMG 6채널)는 정상 범위. 이상은 Sternum acc 3열에만 있다.
- 다른 6,117개 acc 열의 열별 최대 |값|: 중앙값 6.45, 99.9% 32.4, 최대 66.95 m/s².
- 영향 window: manifest 1,309개 중 idx 5090–5091을 포함하는 window는 `S27|task1_35i|t060` 하나뿐(IMU [5000,6000)). 다른 S27/task1_35i window 12개는 겹치지 않는다.
- fold0(0-based) train의 Sternum acc 통계: 결함 window 포함 std [220.93, 19.64, 14.51] (mean [8.4217, -0.2072, 4.8445]), 제외 진단값 std [0.630, 0.595, 0.975] (mean [8.4230, -0.2061, 4.8426]). 포함/제외 비율 350×/33×/15×. 포함 통계 재계산값은 저장된 `normalization_stats_fold0.json`과 일치. S27이 train이 아닌 다른 4개 fold의 std는 0.50~0.90.
- 05a의 "결함 2건"은 EMG 파일 두 개(Subject 3 anterior_deltoid, infraspinatus)만 뜻한다. 05a의 전수 스캔은 EMG 6채널만, 기준은 |x|>1e10이었다. IMU는 05a에서 검사하지 않았고, 이번 결함은 EMG 전용 검사·1e10 기준 밖이라 드러나지 않았다.

미확인
- 원인(센서 글리치, 전송/기록 오류 등)은 확정하지 못했다.
- Xsens MTw 가속도계 full scale ±160 m/s²는 웹 검색 결과 요약(Xsens 문서)이며 PDF 원문을 열어 확인하지는 않았다. 데이터셋 문서에는 센서 측정 범위가 없다.
- IMU 전수 진단 범위: 18,360개 파일-컬럼의 최대 |값| 스캔(>1e3)과 1,308 window의 raw 최대값·z 진단은 수행했다. 이는 극단 크기 검사이며, 크기가 작은 스파이크나 EMG의 1e3~1e10 구간은 별도로 검사하지 않았다.

### 2026-09-30 (최종 1,307 manifest 반영) — 상태: **준비 완료 / 전체 학습은 아직 실행되지 않음**

**준비 완료와 학습 완료는 다르다.** `results/data_integrity_v2/m0_final_1307/`는 아직 존재하지 않는다(학습 결과 없음). 학습은 사용자가 Jupyter에서 실행한다.

결정: Work가 `S27|task1_35i|t060`의 추가 제외를 승인했다. 원본 1,309개에서 `S03|task2_45i|t010`, `S27|task1_35i|t060` 두 window만 제외한다(clipping·보간 없음).

**최종 결과 (실제 실행으로 확인)**
- 최종 manifest 1,307개: Low 231 / Moderate 367 / High 709. 정정 전 1,309 대비 차집합 = 승인된 2개(정확한 window ID로 확인). 중간본(1,308)과의 관계(최종 = 중간 - S27 t060)도 확인.
- fold별 train / val / test: 1) 848/210/249, 2) 821/225/261, 3) 834/194/279, 4) 842/185/280, 5) 835/234/238. 각 fold 합계 1,307, subject overlap 0, 34명 포함, 각 window가 정확히 한 fold의 Test에 속함. 기존(1,309 기준) 대비 변화는 예상과 정확히 일치.
- subject 배정: 기존 결정론적 코드로 재구성. test subject는 기존 OOF와 일치, fold별 window 수는 정정 전 기준으로 기존 `fold_metrics.csv`와 일치. train/val subject 목록은 과거에 저장된 것이 없어 직접 대조하지 않았다. 이번부터 목록을 명시 저장(`verification_final_1307/fold_subject_assignment_final.json`, `fold_subjects_explicit.csv`).
- 5개 fold 정정 normalization 통계(float64) finite, 정규화된 train/val/test 입력 finite, train-only 확인. 중간본과 비교: 통계·class weight가 달라진 fold는 fold 1뿐(train 849→848)이고 fold 2–5는 정확히 동일. fold 1의 Sternum acc std는 [220.93, 19.64, 14.51] → [0.630, 0.595, 0.975].
- 파라미터 18,467, seed 재설정 시 초기 가중치 동일, GPU smoke(fp32/AMP 각 3 step) 통과(Notebook의 사전 검증 게이트에 포함되어 검증 실행 때 함께 수행됨, 코드 변경 없음). 검증 실행 2회 모두 exit 0, 경고 없음(2차 실행은 `json.load(open())` ResourceWarning 제거 후 재확인).
- 남은 관찰: 정규화 후 최대 |값|은 train 최대 127.0, val 최대 110.0, test 최대 117.0 수준(EMG의 milder outlier로 05a에서 이미 언급된 유형). 원본값 근거가 없어 제외·clipping하지 않았다. 극단값 검사 통과는 모든 신호의 품질 정상을 보증하지 않는다.

**산출물 위치**: `results/data_integrity_v2/manifest_final_1307/`(manifest, excluded_windows_final, s27 증거 JSON, class_distribution_final), `verification_final_1307/`(통계·class weight·split 검증·중간본 비교·로그), `correction_record.md`(4절 추가), 중간본 이력은 `manifest/`, `verification/`, `archive/`(중간 Notebook·생성 스크립트).

**플래그**: `RUN_FULL_M0_V2_TRAINING = True` (04b Notebook과 생성 스크립트 동기화). `05`의 `RUN_FULL_M1_TRAINING_AND_COMPARISON = False` 유지. 기존 04/05/원본 데이터/기존 결과·checkpoint 미수정.

**Jupyter 실행**: `D:\홍성우\설계\3-2설계\04b_m0_baseline_data_integrity_v2.ipynb` → Restart Kernel → Run All. 결과는 `results/data_integrity_v2/m0_final_1307/`에 저장(폴더가 이미 있으면 덮어쓰지 않고 완료 결과는 재사용, 미완료는 중단). 마지막 요약 셀 제목: `[WORK 전달용] 정정 M0 5-Fold 최종 요약` (기대 OOF 1,307).

**다음 작업**: 학습 완료 후 요약 셀 출력으로 이 문서의 상태를 "학습 완료"로 갱신. 정정 M1은 같은 manifest·split·seed 규칙(42+fold_0based)으로 별도 진행.

### 2026-09-30 (정정 M0 학습 완료 확인) — 상태: **정정 M0 5-fold 학습 완료 (사용자가 Jupyter에서 실행)**

위의 "준비 완료 / 학습 미실행" 절(16:10경)은 과거 상태다. 실제 파일로 확인한 현재 상태:
- `results/data_integrity_v2/m0_final_1307/`에 `COMPLETED.json`(completed_at 2026-09-30T16:39:01.111487, n_folds 5), fold0~4 폴더(각 `FOLD_COMPLETED.json`, checkpoint `m0v2_fold{k}_best.pt` 등), `fold_metrics.csv`, `oof_predictions.csv`(1,307행, window_id 중복 0), `training_history.csv`, `run_warnings.txt`(경고 없음), `FAILED.json` 없음.
- fold별 Macro F1 [0.4076, 0.5354, 0.3648, 0.4622, 0.4058], 평균 0.4352, 표본표준편차(ddof=1) 0.0658 (ddof=0은 0.0589). OOF에서 fold별 Macro F1을 다시 계산한 값이 `fold_metrics.csv`와 일치.
- 기존 M0(0.4049)는 결함 포함 과거 결과이며, 정정 전후 차이를 modality dropout·모델 개선 효과로 해석하지 않는다. 기존 M0 파일·checkpoint는 수정하지 않았다.

학습 기록 검증(`verification_final_1307/logs/post_run_checks/`, 재학습·감사 없이 저장된 기록과 코드만 확인)
- 시간: `training_wall_seconds` 14.448 s = 0.2408분(초→분 변환 정확). 범위는 fold 루프 전체(fold별 setup+학습+검증+Test 평가+checkpoint/파일 저장)이며 데이터 로딩·전처리 138.83 s(2.31분, 1회)는 제외. fold별 total 합 13.667 s + fold 사이 저장 등 0.781 s = 14.448 s.
- 반복: 코드에 batch 제한·debug break 없음(`break`는 early stopping 1곳). `history.n_train_batches` = ceil(train/32)와 fold별 일치(27,26,27,27,27). backward/`scaler.step`/`update`는 train batch 루프 안. 실제 순회한 batch 수를 세는 카운터는 기록하지 않았으므로, 전체 순회는 코드 구조·batch 수·소요 시간 규모(epoch당 0.16 s ≈ 27 step × 4.5 ms(별도 측정) + 검증)의 정황으로 뒷받침되며 직접 계수 기록은 없다.
- epoch: fold별 history 행 수 [9,11,21,12,9] = fold_result.json epochs_run, best_epoch [4,6,16,7,4]는 history의 첫 val Macro F1 최대와 일치, 모든 fold에서 best_epoch+5 = epochs_run(patience 5의 early stopping, max_epochs 30에 도달한 fold 없음).
- AMP skip: 코드는 `GradScaler.get_scale()`이 step 전보다 줄었는지로 판정. GradScaler는 inf/NaN gradient일 때만 optimizer.step을 건너뛰며 scale을 감소시킴을 별도 실험(가짜 inf gradient 주입)으로 확인: scale 65536→32768, 파라미터 변경 없음. 기록된 skip [0,0,1,0,1]은 fold 3의 epoch 5, fold 5의 epoch 7에서 각 1회이며 history 합과 fold_result.json이 일치. 원인이 된 배치는 기록하지 않았다.
- 결론: 시간 오류 없음, 결과 파일 정정 없음. 한계: 실제 순회 batch 수 직접 기록 없음, skip 원인 배치 미기록.

### 2026-09-30 (PPG 종료 시점 기반 정렬 추가 감사) — 상태: **감사 완료 / 정렬 검증은 미완료 / gate pilot·M1 학습 미시작**

기존 `CONDITIONAL GO`는 GO로 바꾸지 않았다. 산출물은 `results/ppg_alignment_followup/`(README_followup.md, doc_evidence.md, 표·CSV·로그·그림), 재실행용 Notebook `05b_ppg_end_alignment_audit.ipynb`(생성 스크립트 `results/ppg_alignment_followup/scripts/gen_notebook05b.py`; Jupyter에서는 아직 실행하지 않았고 셀 코드를 스크립트로 이어 붙여 실행함). 원본·M0·manifest·checkpoint·기존 감사 결과 미수정.

확인된 사실(A)
- 원문(PMC11055894, 조회 도구 요약 경유, PDF 미대조): PPG는 하드웨어·펌웨어 동기화되지 않았고 모든 기록을 함께 수동 종료한 뒤 사후 정렬(한계 있음). EMG/IMU는 trigger box 동기화. "raw data를 .csv로 제공, ad-hoc 코드로 처리하지 않았다". Nature 페이지는 인증 리다이렉트로 직접 열지 못했다. 로컬 문서에는 동기화·정렬·자르기·padding·resampling 서술이 없다. 정렬의 구체적 방법, 자르기/패딩/리샘플링 여부, 배포 CSV가 정렬 전/후인지는 확인하지 못했다.
- 204 trial 모두 EMG duration과 PPG duration이 0.01 s 이내로 일치(198개는 PPG 행 수 x 5 = EMG 행 수 정확 일치, 6개는 2행 차이), IMU도 0.01 s 이내. 배포 CSV는 이미 길이가 맞춰진 상태로 보이나 방식은 알 수 없다(C).
- PPG 앞/뒤 상수 구간 최대 2 sample, NaN/0 없음. EMG 뒤 상수 구간 1초 이상은 S03 task2 2개 파일뿐(9.995 s, 4.340 s), 겹치는 manifest window 0개. IMU에는 없음. 새 결함으로 제외하지 않음.
- EMG duration - length_of_trial: 중앙값 +1.02 s, 5~95% -0.73~+2.98 s, 5 s 초과 3개(S01 task4 +5.75, S21 task3 -5.71, S27 task3 -41.09). RPE 시각 0과 센서 파일 첫 sample의 관계는 확인 불가(C).
- 종료 정렬은 이 자료에서 사실상 "PPG index = 시각 x 200"과 같은 계산이다(|o| <= 0.01 s). 가정 아래 구간이 존재하는 window: s=0 1,304 / {-0.5..+0.5} 1,104 / {-2..+2} 1,099(Low 99, Moderate 299, High 701) / 비음수 이동 {0,+0.5,+1,+2} 1,299(Low 229). 음수 이동은 t=10 window 203개(Low 132)를 통째로 제거한다. "구간 확보 가능"이며 "정렬 검증 완료"가 아니다.

다음 작업(Work 결정 대기): 3모달 pilot(종료 시점 기반 근사 정렬 + 시간 이동 민감도)의 사전 등록 사항 확정 — 공통 평가 window 집합(대칭 1,099 vs 비음수 1,299), 동일 fold·seed 비교, Test 성능 기반 offset 선택 금지, 기준선도 같은 window 집합에서 재평가. 그 전에 연구자 확인 질문(README_followup.md)에 대한 답이 있으면 근거가 강화된다(메시지는 보내지 않았다).

### 2026-09-30 (3모달 가중치 관찰 pilot 준비) — 상태: **준비 완료 / pilot은 아직 실행되지 않음**

**정정 M0는 확정 상태로 그대로 보존**: `results/data_integrity_v2/m0_final_1307/`(1,307 window, Macro F1 평균 0.4352, ddof=1 표준편차 0.0658, 사용자가 Jupyter에서 실행·완료). 이번 작업은 이 폴더와 04b, manifest, checkpoint를 수정하지 않았다(fingerprint 불변 확인).

**이번 실험의 성격 (공식 M1~M3와 구분)**: 종료 시점 일치를 가정한 3모달(EMG·IMU·PPG) 가중치 **관찰용 pilot**이다. PPG 정렬 검증 완료가 아니며 공식 M3 결과가 아니다. 정정 M0(0.4352)와 융합 구조·입력·학습 집합이 달라 직접 비교해 gate 또는 PPG 효과를 주장하지 않는다.
- 정렬 가정: 종료 시점 일치 + EMG/IMU 파일 첫 sample = RPE 시간 0 + PPG 문서 기준 200 Hz(실측 clock 정확도 미검증). `o = D_emg - D_ppg`(모든 trial |o| <= 0.01 s), `start = round((t-10-o+s)*200)`, 양의 s = PPG를 늦은 쪽으로 이동(RPE 시점 이후 PPG 포함 가능). 시간 이동 결과는 오프라인 사후 민감도 분석이며 "미래 정보 없음"·"실시간 현재 피로 추정 검증"이 아니다. ±2초는 실제 오차 범위를 보증하지 않는다.
- 범위: Fold 1(0-based 0)만, train/validation만(Test 미로딩·미계산), 기존 subject 배정 유지, U3(균등)/G3(학습 gate, T=1, q=1, gate head 0 초기화), Clean 학습만(modality dropout·consistency·entropy 규제 없음 — 이전 pilot 제안에서 변경).

**생성물**: `06_trimodal_gate_observation_pilot.ipynb`(생성 스크립트 `results/trimodal_gate_observation_pilot/scripts/gen_notebook06.py`), 결과 위치 `results/trimodal_gate_observation_pilot/v1/`(`verification/` 있음, `run/`은 pilot 실행 시 생성).

**실제 검증 결과 (학습 플래그 끈 채 셀 실행, 28개 검사 전부 통과, 3회 실행 exit 0)**
- 이동량 7개가 05b 감사와 동일. 기본 집합 1,304개(Low 229/Moderate 366/High 709), 민감도 공통 1,099개(99/299/701)가 감사 CSV와 window 단위로 일치.
- fold0 train ∩ 기본 = 845 (Low 147/Mod 242/High 456; PPG 구간이 없는 S05·S14·S15 t=10 window 3개 제외), validation ∩ 기본 = 210 (49/52/109), validation ∩ 민감도 = 181 (Low 25 / Moderate 47 / High 109 — Low가 적어 지표 해석 제한). validation subject [3,10,19,29,31].
- train-only 통계·class weight(Low 1.916/Mod 1.164/High 0.618) 저장, finite, 정규화 입력 최대 |값| train 127, val 44. PPG 전처리: window 평균 제거 + Butterworth 4차 bandpass 0.5–8 Hz, zero-phase, window 안에서만(문헌 기반 초기값, 1차 원문 미확인, Test 성능 미사용). 처리 전후 예시 그림 `verification/ppg_preprocessing_examples_train.png`.
- 파라미터: U3 22,339 / G3 22,438(gate heads 99). encoder EMG 5,456 / IMU 10,832 / PPG 4,896, classifier 1,155.
- U3/G3 공통 초기값 동일, 가중치 합 1·결손 가중치 0·전체 결손 시 NaN 없이 보류, GPU 한 배치 forward/backward 통과, gate gradient 전달(norm 0.016), 보호 대상 입력 28개 파일 불변.
- duration 차이가 표시되는 trial 9개(PPG 행 수 차이 6, |EMG-length_of_trial|>5 s 3) — 표시만 하며 offset으로 단정하거나 제외하지 않는다.

**플래그**: `RUN_TRIMODAL_PILOT_TRAINING = True`(Notebook·생성 스크립트 동기화), `05`의 M1 플래그 False 유지. Claude는 pilot 학습을 실행하지 않았다. 사용자가 Jupyter에서 Restart Kernel → Run All. 마지막 셀 제목: `[WORK 전달용] 3모달 가중치 관찰 및 시간 이동 민감도 요약`.

**pilot 실행 후 할 일**: 요약 셀 출력으로 이 절의 상태를 "pilot 실행 완료"로 갱신. 공식 M1~M3, SQI, q≠1, 추가 fold는 별도 작업.

### 2026-09-30 (3모달 pilot 완료 확인 + gate 의존도 추론 분석 준비) — 상태: **pilot 완료(사용자 실행) / 의존도 분석은 준비 완료, 아직 실행되지 않음**

- 3모달 pilot(`06`) 완료를 파일로 확인: `results/trimodal_gate_observation_pilot/v1/run/COMPLETED.json`(2026-09-30T22:23:36), U3/G3 best checkpoint, `val_outputs_s0_*.csv`, 민감도 CSV, 그림 6개. 이 pilot은 종료 시점 일치를 가정한 관찰용이며 PPG 정렬 검증 완료·공식 M1~M3 결과가 아니다. 정정 M0(`m0_final_1307`, Macro F1 평균 0.4352)는 그대로 보존.
- 새 Notebook: `07_trimodal_gate_dependency_analysis.ipynb`(생성 스크립트 `results/trimodal_gate_observation_pilot/scripts/gen_notebook07.py`). 추론 전용: 새 학습·튜닝·SQI·Test 없음, normalization 통계 재fit 없음(저장된 JSON 사용), PPG s=0 고정, 기존 validation 기본 집합 210개.
- 조건: U3/G3 각각 Clean, EMG/IMU/PPG Missing(정규화 후 입력 0 + availability 0, 남은 가중치 재정규화) + G3_uniform_override(같은 G3, 추론 시 alpha만 [1/3,1/3,1/3]; U3와 다른 별도 학습 모델이라 gate 효과를 분리한 정식 비교가 아님). 결손은 학습 분포 밖 입력이며 센서 제거와 가중치 재정규화를 함께 수행하므로 독립적 기여도·절대적 필요성으로 해석하지 않는다. 단일 fold validation 탐색, 통계적 유의성 주장 없음, alpha x embedding norm은 진단값.
- 검증(짧은 동작 확인): 출력을 임시 폴더로 돌려 Notebook 전체(검증→분석→저장→그림→요약)가 끝까지 실행됨을 확인했다. 결과 폴더 `results/trimodal_gate_observation_pilot/v1/dependency_analysis/`는 **아직 생성되지 않았다**(사용자 실행 시 생성). Clean 재현: U3/G3 모두 window ID 일치, 예측 불일치 0/210, 확률 최대 차이 9.3e-05 / 4.9e-05(허용치 1e-4). embedding·gate 재사용 경로와 실제 모델 경로(입력 0 + availability)가 같음, 결손 가중치 0·가용 합 1, U3 균등/G3 softmax 재정규화, override 함수 검증, checkpoint sha256·모델 파라미터 불변 확인. 검증 실행 중 한 번 "보호 대상 산출물 불변" 검사가 False로 나온 적이 있었으나(원인 미확인, 재현되지 않음; 06 Notebook 수정시각은 22:27로 변하지 않았음) 변경 파일을 표시하도록 보완했고 재실행에서는 통과했다.
- 플래그: `RUN_DEPENDENCY_ANALYSIS = True`(Notebook·생성 스크립트 동기화; 검증 통과 시에만 저장, 완료 결과가 있으면 재계산하지 않음, 미완료 폴더는 덮어쓰지 않고 중단). M0/M1 학습 플래그와 무관하며 05의 M1 플래그는 False 유지.
- Jupyter 실행 순서: `07_trimodal_gate_dependency_analysis.ipynb` 열기 → Restart Kernel → Run All(약 1~2분, 재학습 없음). 마지막 셀 `[WORK 전달용] 3모달 가중치와 센서 제거 영향 분석`.
- 실행 후 할 일: 요약 셀 출력으로 이 절을 "의존도 분석 실행 완료"로 갱신. 분석 결과 해석은 Work 몫이며 이 문서는 결과를 결론으로 기록하지 않는다.

### 2026-09-30 (07 완료 확인 + 잡음 반응 분석 08 준비) — 상태: **07 실행 완료(사용자) / 08은 준비 완료, 아직 실행되지 않음**

- 07 완료를 파일로 확인: `results/trimodal_gate_observation_pilot/v1/dependency_analysis/COMPLETED.json`(2026-09-30T23:04:11), Clean 재현(U3/G3 예측 불일치 0/210, 확률 최대 차이 9.3e-05 / 4.9e-05), 경고 없음. 07 결과의 해석은 이 문서에 결론으로 기록하지 않는다(Work 몫). 정정 M0, 06 pilot, 07 결과는 수정하지 않았다.
- 새 Notebook: `08_trimodal_gate_noise_response.ipynb`(생성 스크립트 `results/trimodal_gate_observation_pilot/scripts/gen_notebook08.py`), 결과 위치 `results/trimodal_gate_observation_pilot/v1/noise_response/`(**아직 생성되지 않음**, 사용자 실행 시 생성). 추론 전용: 재학습·튜닝·SQI·Test·통계 재fit·clipping·모델 교체 없음. 이 결과를 보기 전에 SQI나 학습 규제를 추가하지 않는다.
- 실험 정의: "정규화 입력 공간에서의 통제된 Gaussian 잡음 스트레스 관찰"이며 실제 센서 고장 재현이나 공통 필터 전 손상 bank 실험이 아니다. 고정: Fold 0(0-based) validation 기본 집합 210개, 저장된 U3/G3 best checkpoint(eval), 저장된 전처리·통계, PPG s=0(종료 시점 일치 가정, 검증 아님). 한 번에 EMG/IMU/PPG 중 하나에만 잡음 추가, sigma 0.25/0.5/1.0(정규화 입력 단위, 물리적으로 검증된 단계 아님, 같은 sigma가 모달리티 간 같은 손상 정도가 아님), seed 101/102/103. 잡음은 SHA-256(window ID|모달리티|seed)으로 만든 seed의 표준정규 배열에 sigma를 곱한 것이며 U3/G3/G3_uniform_override가 동일한 손상 입력을 받는다. availability [1,1,1], q=1, T=1. 신호 RMS/잡음 RMS는 진단용으로만 기록하고 조건을 바꾸지 않는다. 가중치 감소·유지·증가 비율(유지 허용치 |Δalpha| <= 1e-3, 사전 고정)을 모두 보고하며 "감소할수록 좋다"고 판단하지 않는다. seed는 독립 표본이 아니며 평균과 범위만 제시(유의성 검정 없음).
- 짧은 확인(출력을 임시 폴더로 돌려 Notebook 전체 실행): Clean 재현(07·기존 pilot 대조) 통과, sigma=0 입력·출력이 Clean과 정확히 일치, 목표 모달리티만 변경, 같은 seed 재현·다른 seed/window/모달리티는 다른 잡음, sigma를 바꿔도 같은 잡음 배열에 곱해짐(RMS ≈ sigma), 세 모델이 동일한 손상 입력 수신, alpha 합 1·보류 없음, 수치 오류 0/81 조건, checkpoint sha256·모델 파라미터·기존 산출물 불변. 교차 프로세스 재현: 서로 다른 두 프로세스에서 잡음 canary(첫 window, EMG, seed 101의 첫 3개 값 0.08391387, -0.23198521, 1.42667508)가 일치. 참고: NumPy Generator 난수 스트림은 NumPy 버전이 바뀌면 달라질 수 있어 canary 검사가 실행마다 이를 확인한다. 임시 폴더의 확인 결과는 프로젝트에 저장하지 않았고 해석하지 않았다.
- 플래그: `RUN_NOISE_RESPONSE = True`(Notebook·생성 스크립트 동기화; 검증 통과 시에만 저장, 완료 결과가 있으면 재계산하지 않음, 미완료 폴더는 덮어쓰지 않고 중단). 05의 M1 플래그 False 유지. 검증 로그: `v1/verification/logs/noise_notebook_check*.log`.
- Jupyter 실행 순서: `08_trimodal_gate_noise_response.ipynb` 열기 → Restart Kernel → Run All(재학습 없음, 수십 초~수 분). 마지막 셀 `[WORK 전달용] 3모달 gate의 잡음 반응 분석`.
- 실행 후 할 일: 요약 출력으로 이 절을 "잡음 반응 분석 실행 완료"로 갱신.

### 2026-10-01 (08 완료 확인 + PPG 품질 항 결합 pilot 09 준비) — 상태: **08 실행 완료(사용자) / 09는 준비 완료, 아직 실행되지 않음**

- 08 완료를 파일로 확인: `results/trimodal_gate_observation_pilot/v1/noise_response/COMPLETED.json`(2026-09-30T23:32:16), 경고 없음. 08 결과 해석(G3의 PPG 가중치가 PPG 잡음 증가에 따라 증가하고 성능이 낮아짐 — Work가 확인한 내용)은 이 문서에서 일반적 결론으로 쓰지 않는다. 정정 M0, 06/07/08 결과는 수정하지 않았다.
- 새 Notebook: `09_ppg_quality_gate_pilot.ipynb`(생성 스크립트 `results/trimodal_gate_observation_pilot/scripts/gen_notebook09.py`), 결과 위치 `results/trimodal_gate_observation_pilot/v1/ppg_quality_gate_pilot/`(**아직 생성되지 않음**, 사용자 실행 시 생성).
- 성격과 이력: 고정 G3에 **학습 후** PPG 대역 밖 에너지 품질 대리 점수 `q_PPG_band`를 추가하는 추론 진단이며 정식 M3(품질 항 포함 학습)가 아니다. **08의 validation 결과를 본 뒤 제안된 후속 탐색**이며 설계 값(대역 0.5~8 Hz, Welch 설정, 95백분위, q 최소값 0.001, 공식)은 탐색용 선택이다. 결과를 보고 조정하지 않는다. EMG/IMU q=1, temperature=1, beta=1. 재학습·Test·SQI 일반화 주장 없음.
- 품질 점수: 모델이 받는 전처리·정규화 후 PPG(잡음 조건은 잡음이 더해진 입력) 1채널만 입력으로 받는 함수. 평균 제거 복사본, Welch(fs 200, Hann, nperseg 512, noverlap 256, detrend 없음, density, mean), DC 제외 전체 power 중 0.5~8 Hz 밖 비율 r, `r_ref` = 기존 pilot train 845개 r의 95백분위(numpy 선형 보간), `q = clip((1-r)/(1-r_ref), 0.001, 1)`, 총 power <= 1e-12는 `zero_power` 상태로 q=0.001, r_ref 계산 불가/분모 <= 1e-3이면 중단. gate: `z_PPG = g_PPG + log(q_PPG_band)`, q=1이면 기존 G3.
- 조건: Clean + 08의 잡음 조건 27개(EMG/IMU/PPG 대상 x sigma 0.25/0.5/1.0 x seed 101/102/103), 동일 입력에서 G3(q=1) vs G3+q. U3/G3_uniform_override는 08 저장 결과를 참고로만 병기. Clean에서 q<1 비율은 subject·RPE 클래스별로 표시하며 "추가 손상 없는 입력에서 감점된 비율"이지 정상 신호 오검출률이 아니다(train은 r_ref를 95백분위로 정했으므로 구성상 약 5%가 감점).
- 짧은 확인(출력을 임시 폴더로 돌려 Notebook 전체 실행, 17개 검사 통과, 임시 결과는 저장·해석하지 않음): train-only r_ref = 0.06381(train r: min 0.00026 / 중앙값 0.00770 / max 0.18350, 총 power 최소 0.0875, zero_power 0개), train q 범위 0.872~1; q 범위 [0.001,1]·finite; q=1일 때 기존 pilot Clean 결과와 08의 27개 잡음 조건 결과를 재현(예측 불일치 0, 확률·alpha 최대 차이 3e-08); 고정 embedding/logit에서 q_PPG를 낮추면 PPG alpha가 증가하지 않음(공식 구현 확인이며 품질 평가 능력의 증거가 아님); 같은 입력이면 같은 q, EMG/IMU에만 잡음을 넣은 조건의 q는 Clean과 동일; 품질 함수 시그니처는 신호 하나만 받음; 0/상수 신호는 zero_power, 합성 신호 r(1.2 Hz 0.0001 / 40 Hz 1.0000); 잡음 canary가 08과 일치; checkpoint·모델·기존 산출물 불변. 참고: `TINY_POWER=1e-12`는 절대 수치 보호값이며 정규화 입력 척도(O(1))에서만 의미가 있다.
- 플래그: `RUN_PPG_QUALITY_PILOT = True`(Notebook·생성 스크립트 동기화; 검증 통과 시에만 저장, 완료 결과가 있으면 재계산하지 않음, 미완료 폴더는 덮어쓰지 않고 중단). 05의 M1 플래그 False 유지. 검증 로그: `v1/verification/logs/ppg_quality_notebook_check_scratch_output.log`.
- Jupyter 실행 순서: `09_ppg_quality_gate_pilot.ipynb` 열기 → Restart Kernel → Run All(재학습 없음, 수십 초~수 분). 마지막 셀 `[WORK 전달용] PPG 품질 항 결합 Pilot 요약`.
- 한계: 대역 밖 에너지에 반응하도록 설계된 대리 점수이며 대역 안 잡음·실제 센서 고장·실제 PPG 품질 전반으로 일반화하지 않는다(08은 필터 후 Gaussian 잡음). PPG 근사 정렬과 단일 fold validation의 한계 유지.

### 2026-10-01 (09 완료 확인 + 필터 전 PPG 잡음 비교 10 준비) — 상태: **09 실행 완료(사용자) / 10은 준비 완료, 아직 실행되지 않음**

- 09 완료를 파일로 확인: `results/trimodal_gate_observation_pilot/v1/ppg_quality_gate_pilot/COMPLETED.json`(2026-10-01T16:51:45), 저장된 `r_ref` = 0.06380706276669765. 09 결과의 해석(PPG 품질 항의 효과가 제한적이었다는 Work의 판단)은 이 문서에서 일반적 결론으로 쓰지 않는다. 정정 M0, 06~09 결과는 수정하지 않았다.
- 새 Notebook: `10_ppg_noise_before_filter_pilot.ipynb`(생성 스크립트 `results/trimodal_gate_observation_pilot/scripts/gen_notebook10.py`), 결과 위치 `results/trimodal_gate_observation_pilot/v1/ppg_noise_before_filter/`(**아직 생성되지 않음**, 사용자 실행 시 생성). 추론 전용: 재학습·SQI 공식 변경·beta 튜닝·필터 변경·Test·추가 센서 SQI·통계 재fit 없음.
- 목적/성격: 09의 효과가 필터 후(정규화 후) 대역 밖 잡음에 한정되는지 보기 위해 잡음 적용 위치를 공통 전처리 앞(원본 PPG 단위)으로 옮긴 비교. **합성 Gaussian 잡음 하나의 유형에 대한 탐색**이며 실제 움직임 잡음·센서 고장 재현이 아니고 대역 안 손상은 평가하지 않는다. 개선되지 않아도 그대로 보고한다.
- 흐름: 원본 PPG 10초 window 복사본 + `noise_raw` → 기존 평균 제거 → 기존 Butterworth 4차 bandpass 0.5~8 Hz(filtfilt) → 저장된 train-only normalization → 고정 G3(q=1) / 같은 G3 + `q_PPG_band`(저장된 정밀 r_ref, T=1, beta=1, EMG/IMU q=1). 정규화 식 `x_norm = (x_filtered − mu_train)/scale_train`, 저장된 mu_train = 5.2323e-05 V, scale_train = 0.0808724 V(원본 PPG 단위, population std). `noise_raw = sigma × scale_train × epsilon`(epsilon은 08과 같은 window별 표준정규 배열), seed 101/102/103, sigma 0.25/0.5/1.0. 전처리(평균 제거·filtfilt·정규화)가 선형(아핀)임을 코드로 확인해 최종 잡음 성분이 `sigma × bandpass(epsilon)`이 된다(scale 상쇄). **sigma는 원본 잡음 크기를 normalization scale에 연결한 설계값이며 필터 후 잔존 잡음 표준편차가 sigma와 같다는 뜻이 아니다.** 08/09(필터 후) 결과는 저장값을 재사용해 옆에 표시하되 적용 위치가 달라 최종 손상 크기·주파수 분포가 다르므로 성능 차이를 품질 항 효과의 차이로 단정하지 않는다. 진단용으로만 주입 원본 잡음 RMS, 최종 입력의 (손상 − Clean) RMS, r, q, PPG gate logit·alpha·embedding norm을 기록(q 함수는 손상된 최종 입력 신호 하나만 받음).
- 짧은 확인(출력을 임시 폴더로 돌려 Notebook 전체 실행, 24개 검사 통과, 임시 결과는 저장·해석하지 않음): sigma=0이 기존 Clean 입력을 비트 단위로 재현하고 예측·alpha·q가 기존 pilot/09 저장값과 일치; 저장된 scale_train이 train 845개 필터 후 window의 std와 일치(통계 재fit 없음); 정규화 식이 아핀임; 선형성 확인(sigma 0.5 기준 최대 오차 1.1e-05); sigma 스케일 선형성은 최대 오차 6.0e-05(주입 잡음 RMS의 0.016%)로 허용치(잡음 RMS 0.1% + float32 16 ulp) 이내; 주입 원본 잡음 RMS = sigma × scale_train × rms(epsilon); 같은 seed 재현; 동일 손상 입력을 두 변형에 제공; EMG/IMU embedding이 Clean과 동일(PPG만 변경); q 함수 시그니처는 신호 하나; r_ref 저장값 = train 재계산값(차이 0); q 범위·finite; 원본 PPG CSV·checkpoint·기존 산출물 불변; 잡음 canary 일치. 참고: 처음 확인에서 sigma 선형성 허용치(절댓값 2e-5)가 기존 ba형 8차 협대역 필터의 수치 반올림 오차(약 6e-5)보다 엄격해 한 항목이 실패했고, 허용치를 필터 수치 오차 기준으로 다시 정의했다(결과 값이나 설계는 바꾸지 않음). 로그: `v1/verification/logs/ppg_noise_before_filter_check*.log`.
- 플래그: `RUN_PPG_NOISE_BEFORE_FILTER = True`(Notebook·생성 스크립트 동기화; 검증 통과 시에만 저장, 완료 결과가 있으면 재계산하지 않음, 미완료 폴더는 덮어쓰지 않고 중단). 05의 M1 플래그 False 유지.
- Jupyter 실행 순서: `10_ppg_noise_before_filter_pilot.ipynb` 열기 → Restart Kernel → Run All(재학습 없음, 수십 초~수 분). 마지막 셀 `[WORK 전달용] 필터 전 PPG 잡음과 품질 항 효과`.
- 한계: 합성 Gaussian 잡음 한 유형, 대역 안 손상 미평가, q 항은 학습 후 진단(정식 M3 아님), 단일 fold validation, seed는 독립 표본이 아님(유의성 검정 없음), PPG 종료 시점 일치 가정의 오프라인 분석.

### 2026-10-01 (새 세션 전환) — 우선순위 변경과 새 인수인계 문서 연결

- 새 문서: **`HANDOFF_FIRST_DEMO_APP.md`** (프로젝트 루트). 새 Claude Code 세션은 CLAUDE.md → 이 새 문서 → 이 문서의 06~10 절 순으로 읽는다.
- **우선순위 변경**: 최우선 작업이 "로컬 Streamlit 1차 시연 앱 구현"으로 바뀌었다. 10번 Notebook의 사용자 전체 분석은 앱 구현의 선행 조건이 아니며(`ppg_noise_before_filter/` 결과 폴더는 아직 없음) Claude가 대신 실행하지 않는다. 앱은 아직 착수하지 않았다(`app/`, `app_runs/` 없음).
- 현재 상태 요약: 정정 M0(1,307개, 5-fold, 기준선 확정), 06·07·08·09 완료 기록 확인, 10은 Notebook 생성·검증 완료·전체 분석 미실행. Jupyter 서버(PID 17652)와 ipykernel 4개가 실행 중이며 종료하지 않았다. CLAUDE.md의 프로젝트 규칙은 변경하지 않았다.
