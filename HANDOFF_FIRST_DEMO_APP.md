# 인수인계 문서: 1차 시연 앱 (Streamlit) 구현 준비

작성 시점: 2026-10-01 (새 Claude Code 세션으로 전환하기 위한 문서)
작성 방식: 아래 상태·경로는 이 문서 작성 시 실제 파일과 프로세스를 확인한 것이다. 확인하지 못한 것은 "미확인"으로 적었다.
이 문서 작성 중에는 새 구현·분석·패키지 설치·환경 변경을 하지 않았다.

**우선순위 변경**: 지금부터 최우선 작업은 **로컬 Streamlit 1차 시연 앱 구현**이다. 10번 Notebook의 전체 분석은 앱 구현의 선행 조건이 아니며 Claude가 대신 실행하지 않는다.
프로젝트 규칙은 `D:\홍성우\설계\3-2설계\CLAUDE.md`가 그대로 우선한다(이 문서는 규칙을 덮어쓰지 않는다). 이전 이력 전체는 `HANDOFF_M1_DATA_INTEGRITY_AUDIT.md`에 있다.

---

## 1. 새 세션에서 먼저 읽을 파일 (순서)

1. `D:\홍성우\설계\3-2설계\CLAUDE.md` (프로젝트 고정 규칙)
2. 이 문서 `HANDOFF_FIRST_DEMO_APP.md`
3. `HANDOFF_M1_DATA_INTEGRITY_AUDIT.md` (끝부분의 06~10 절만 우선: 정렬 가정, 검증 결과, 한계)
4. 추론 코드의 원본: `results/trimodal_gate_observation_pilot/scripts/gen_notebook09.py` (모델 정의·품질 함수·잡음 생성·fusion 함수가 가장 완전하다), 보조로 `gen_notebook06.py`(데이터 로딩·전처리·정규화), `gen_notebook07.py`(결손 개입), `gen_notebook08.py`(잡음)
5. `results/ppg_alignment_followup/README_followup.md` (PPG 정렬 가정의 근거와 한계)

---

## 2. 현재 상태 (실제 파일로 확인)

| 항목 | 상태 | 확인 근거 |
|---|---|---|
| 정정 M0 | **완료**. 최종 manifest 1,307개(Low 231 / Moderate 367 / High 709), 5-fold 완료, Macro F1 평균 0.4352(ddof=1 표준편차 0.0658), 기준선 확정 | `results/data_integrity_v2/m0_final_1307/COMPLETED.json` (2026-09-30T16:39:01) |
| 06 3모달 gate pilot | **완료**(사용자 실행) | `results/trimodal_gate_observation_pilot/v1/run/COMPLETED.json` (2026-09-30T22:23:36) |
| 07 센서 제거 영향 분석 | **완료** | `.../v1/dependency_analysis/COMPLETED.json` (2026-09-30T23:04:11) |
| 08 필터 후 Gaussian 잡음 분석 | **완료** | `.../v1/noise_response/COMPLETED.json` (2026-09-30T23:32:16) |
| 09 PPG 품질 항 추가 분석 | **완료** | `.../v1/ppg_quality_gate_pilot/COMPLETED.json` (2026-10-01T16:51:45) |
| 10 필터 전 PPG 잡음 비교 | **Notebook 생성·검증 완료, 사용자 전체 분석 미실행**(결과 폴더 `.../v1/ppg_noise_before_filter/` 없음) | `10_ppg_noise_before_filter_pilot.ipynb`(수정시각 2026-10-01 17:05, 실행 플래그 `RUN_PPG_NOISE_BEFORE_FILTER = True`), `COMPLETED.json` 없음 |
| 시연 앱 | **아직 착수하지 않음**. `app/`, `app_runs/` 폴더 없음 | `ls`로 확인 |

사용자가 알려 준 상태와 파일 상태 사이에서 **다른 점은 발견되지 않았다.**

### 실행 중인 프로세스 (임의 종료하지 않는다)
- Jupyter Notebook 서버: PID 17652(`python -m notebook`, 포트 8888 LISTEN, 2026-09-29 23:42 시작).
- ipykernel 4개: PID 17720(2026-09-29 23:42), 8004(2026-09-30 23:03), 8472(2026-09-30 23:31), 22336(2026-10-01 16:51). 시작 시각이 07/08/09 실행 시점과 가까워 사용자가 연 Notebook 커널로 보이나 **어느 Notebook의 커널인지, 현재 셀이 실행 중인지는 미확인**이다. 커널·서버는 사용자의 Jupyter 작업이므로 종료하지 않는다.
- Streamlit/앱 프로세스는 없다. 별도 장시간 작업의 로그나 진행 상태는 없다(06~09 실행은 모두 완료 기록이 있음).

---

## 3. 최우선 다음 작업: 로컬 Streamlit 1차 시연 앱

### 3.1 목표
저장 데이터 기반 **연구 시연** 앱(실시간 측정 아님). 기능 A: 선택한 실제 window의 신호·품질·센서 가용 여부·융합 가중치·실제 RPE 표시. 기능 B: 사용자가 센서별 잡음·결손 조건을 설정하고 같은 조건을 validation 210개 전체에 적용해 강건성 평가.
새 모델 학습, Test 사용, SQI 공식 변경, 원본 수정은 하지 않는다. 현재 모델은 Clean 학습 모델이므로 결손·잡음 대응이 학습으로 보장된 것처럼 표현하지 않는다.

### 3.2 구조
- `app/first_demo.py`(Streamlit 진입점)와 부작용 없는 추론 모듈(예: `app/inference.py`)로 분리한다. Notebook 전체 실행이나 학습 호출로 구현하지 않는다. 기존 `app/` 구조는 없다.
- 데이터 로딩·모델 로딩은 한 번만 하도록 Streamlit 캐시를 쓰고, UI 설정이 모델·원본·캐시를 in-place로 바꾸지 않도록 복사본으로 다룬다. 평가 결과는 `app_runs/<run_id>/`에만 저장하고 기존 연구 결과는 덮어쓰지 않는다.
- 상단 문구: "EMG · PPG · IMU 신호와 융합 가중치 / 저장 데이터 기반 연구 시연 · PPG 근사 정렬". 두 영역(탭): **A. 개별 window 시연**, **B. validation 강건성 평가**.

### 3.3 데이터와 모델 (고정)
- 데이터: 기존 Fold 1(0-based 0) **validation 기본 집합 210개만**(window ID 목록 `verification/window_ids_val_base.csv`). Test 미사용. Subject → Trial → RPE 기록 시점은 실제 manifest 기반으로 선택한다. 예시로 거론된 "S07 / Trial 03 / 04:20 / RPE 13"을 고정값으로 넣지 않는다(이 예시가 validation 집합에 있는지 확인하지 않았다). UI의 "Trial"을 manifest의 `task_order`(task1_35i ~ task6_55e)와 어떻게 대응시킬지는 새 세션에서 확정해야 하는 **미확인 사항**이다.
- PPG: s=0, 종료 시점 일치 가정(`o = D_emg - D_ppg`, `start = round((t-10-o)*200)`) 그대로. 추가 offset 탐색·정렬 변경 금지. 정렬이 검증되지 않았음을 화면에 표시한다.
- 모델: **G3(q=1)**(기존 학습 gate)와 **같은 G3 + 기존 q_PPG_band**. 기본 선택은 PPG 품질 반영 gate. 기존 checkpoint, normalization 통계, `r_ref`, 품질 공식, temperature=1, beta=1 사용, eval 모드, 재학습 금지.

### 3.4 개별 window 화면 순서
Subject / Trial / RPE 시점 선택 → 센서 상태 설정 → EMG Signal → PPG Signal → IMU Signal → Signal Quality → Availability → Fusion Weight → Actual RPE. 메인 개별 시연에서는 모델 예측 클래스를 강조하지 않는다. 실제 RPE는 manifest의 원본 기록값(`rpe_value`)이며 보간하거나 예측값으로 대체하지 않는다.

### 3.5 센서별 상태 (EMG / PPG / IMU 각각)
- **정상**.
- **잡음**: Gaussian sigma 0~1.0(기본 0.5), 정규화 입력 단위이며 물리적 고장 강도가 아님을 표시; seed 기본 101; 08/09의 재현 가능한 규칙(`SHA-256("window_id|모달리티|seed")` → numpy `default_rng` → `standard_normal`, **전처리·정규화 후** 입력에 `sigma × epsilon`을 더함, 정상 입력을 대체하지 않음); availability는 1.
- **결손**: 해당 모달리티 정규화 입력을 0으로 만들고 availability=0, softmax 전 마스킹으로 해당 alpha는 정확히 0, 나머지에서 재정규화, 품질은 N/A, 잡음 설정 비활성화. encoder bias로 생기는 embedding이 융합에 참여하지 않도록 마스크를 적용한다(기존 `fuse(avail=...)`가 이 규칙을 구현).
- **모두 결손**: softmax·classifier를 수행하지 않고 예측·가중치 N/A, "모든 센서 입력 없음 — 판단 보류" 표시(기존 `fuse`는 alpha 0, logits 0, abstain 표시로 NaN 없이 보류). 센서는 있으나 품질이 낮을 때의 보류 기준은 **구현하지 않는다**(없는 기준을 만들거나 안전성을 주장하지 않는다).
- 여러 센서에 동시에 잡음·결손 적용 가능(탐색용 조건으로 표시). "Clean으로 초기화" 버튼은 세 센서를 정상으로 되돌린다.
- 프리셋: 모두 정상 / PPG 잡음 0.5 / PPG 잡음 1.0 / EMG 결손 / PPG 결손 / IMU 결손 / 모두 결손. 프리셋은 실제 상태 설정으로 연결되며 전체 평가를 자동 실행하지 않는다. 가짜 출력값 금지.

### 3.6 그래프와 숫자
- 실제 모델 입력인 **전처리·정규화 신호**를 표시. 잡음 상태에서는 Clean과 손상 파형을 겹쳐 비교. 결손 상태에서는 0 파형을 신호처럼 그리지 말고 "결손"으로 명시.
- EMG: 6개 근육 중 표시 채널 선택. IMU: 위치와 acc/gyr/mag 축 선택. 채널 선택은 표시만 바꾸고 모델 입력은 바꾸지 않는다. x축은 RPE 직전 10초(PPG는 가정한 시간축 표시).
- **Signal Quality**: PPG는 실제 `q_PPG_band`와 막대(일반적 품질·정확도 확률이 아닌 대역 기반 대리 점수임을 표시); EMG/IMU는 **"미산출"**(채워진 숫자 막대 없음, 계산상 q=1을 품질 100점으로 표시하지 않음); 결손 센서는 N/A. q=1 모드에서는 산출된 PPG 품질이 융합에 반영되지 않음을 구분해 표시.
- **Availability**: 신호 품질과 별개인 입력 존재 여부. PPG ✓를 정확한 시간 동기화의 증거로 표현하지 않는다.
- **Fusion Weight**: 현재 window·조건에서 실제 계산한 alpha(백분율·막대). 평균 가중치나 예시 숫자를 넣지 않는다. EMG/PPG/IMU 이름과 **모델 내부 순서(EMG, IMU, PPG)** 를 명시적으로 매핑하고, 가능하면 같은 window·같은 모델의 Clean 가중치를 옆에 표시. 설명: "내부 융합 비중이며 의학적 중요도나 성능 기여율이 아닙니다."

### 3.7 validation 강건성 평가 (영역 B)
- 별도 버튼 "현재 조건으로 validation 210개 평가". 슬라이더 변경마다 자동 평가하지 않으며, 버튼을 누른 시점의 설정을 고정해 평가한다. 이후 UI가 바뀌면 "이전 설정의 결과"/"갱신 필요"로 표시.
- 같은 상태 설정을 210개에 적용. 잡음은 **window별** `window_id|모달리티|seed`로 생성(현재 선택 window의 잡음 배열을 전체에 재사용 금지). 두 모델 변형은 정확히 같은 손상 입력을 사용하고 각 변형을 자신의 Clean 결과와 비교.
- 표: 모델 변형·평가 설정, window 수·subject 수, Clean Macro F1, 조건 Macro F1, 감소폭 = Clean F1 − 조건 F1, 유지율 = 조건 F1 / Clean F1 × 100(Clean F1 = 0이면 N/A), Balanced Accuracy, QWK, Clean 대비 예측 변경 수·비율. 음수 감소폭·100% 초과 유지율을 자르지 않고, 유지율만으로 강건성을 판단하지 않으며 절대 성능을 함께 표시. 추가: 클래스별 성능, confusion matrix, 평균 융합 가중치, 결과 출력 비율(coverage). 모두 결손이면 coverage=0, 분류 지표 N/A(임의 예측으로 지표 계산 금지).
- 단일 fold validation 탐색이며 최종 Test 성능, 통계적 유의성, 실제 센서 고장 강건성으로 표현하지 않는다. 사용자가 조절한 조건의 결과는 탐색 이력으로 남기고 유리한 조건을 공식 설정으로 자동 채택하지 않는다.

### 3.8 저장 (`app_runs/<run_id>/`)
사용 모델·checkpoint hash, 데이터 집합 및 window ID, 모달리티별 상태, sigma·seed·잡음 적용 위치, 품질 항 적용 여부와 설정, 예측·가중치·지표, 실행 시각.

### 3.9 구현 후 필요한 검증 (실제 앱 실행으로 확인한 것과 코드 수준 확인을 구분해 보고)
실제 RPE·window ID 일치 / EMG·PPG·IMU 이름 매핑 / Clean과 06~09 저장 결과 일치 / 기존 seed·sigma 조건에서 잡음 입력·결과 일치 / q=1 단일 센서 결손이 07 결과와 일치 / 결손 alpha=0, 가용 alpha 합=1 / 하나만 가용이면 해당 alpha=1 / 모두 결손이면 NaN 없이 보류 / 상태 변경 후 Clean으로 초기화하면 결과 복원 / 평가 버튼이 210개 동일 ID 사용 / 모델·원본·기존 결과 불변.
검증 기준값(oracle)은 저장 결과에서 읽어 쓴다: 06 `run/val_outputs_s0_G3.csv`·`U3.csv`, 07 `dependency_analysis/window_level_G3.csv`·`metrics_overall.csv`(예: q=1 G3 EMG Missing Macro F1 0.4508, IMU Missing 0.3973, PPG Missing 0.5149), 08 `noise_response/window_level_long.csv`, 09 `ppg_quality_gate_pilot/window_level_long.csv`.

---

## 4. 반드시 유지할 원칙
- 원본 WSD4FEDSRM, 기존 checkpoint·결과 보존. Test 미사용, 기존 Fold 1 validation 210개만.
- PPG 종료 시점 일치 가정과 정렬 불확실성 표시. 실시간 측정이 아닌 저장 데이터 연구 시연. 현재 모델은 Clean 학습 모델.
- 가중치는 내부 융합 비중이며 인과적·의학적 중요도가 아니다. 임의 시연 숫자 금지.
- 모델·SQI·필터 튜닝 금지. 10번 전체 분석을 대신 실행하지 않는다. 패키지 무단 재설치·환경 변경 금지. 실행 중인 프로세스 임의 종료 금지.
- 앱 실행은 **PowerShell** 안내이며 VS Code 사용을 요구하지 않는다(사용자의 주 환경은 Jupyter).

---

## 5. 재개에 필요한 실제 경로·환경

### Notebook (프로젝트 루트 `D:\홍성우\설계\3-2설계\`)
`06_trimodal_gate_observation_pilot.ipynb`, `07_trimodal_gate_dependency_analysis.ipynb`, `08_trimodal_gate_noise_response.ipynb`, `09_ppg_quality_gate_pilot.ipynb`, `10_ppg_noise_before_filter_pilot.ipynb`. 생성 스크립트: `results/trimodal_gate_observation_pilot/scripts/gen_notebook06.py ~ gen_notebook10.py`.

### 추론에 필요한 모델 정의와 함수 (노트북 코드는 생성 스크립트와 동일)
`gen_notebook09.py`: `Conv1DEncoder`, `TriModalNet`(`embed`, `fuse(H, g, avail, q)`; `fusion="gate"`가 G3), `load_model`, `ppg_band_out_ratio`, `q_from_r`, `quality_batch`, `noise_seed64`, `make_noise`, `corrupt`, `g3_embed`, `g3_fuse`, `overall_metrics`, `transitions`.
`gen_notebook06.py`: `load_window_emg`, `load_window_imu`, `preprocess_emg`, `preprocess_imu`, `preprocess_ppg`, `compute_stats`/`apply_norm`, PPG window 계산(`ppg_raw_window`).
채널 순서: 모델 내부 `[EMG, IMU, PPG]`. EMG 채널(정렬된 파일명): anterior_deltoid, infraspinatus, latissimus_dorsi, pectoralis_major, posterior_deltoid, upper_trapezius. IMU 54채널은 위치(알파벳순) × (acc, gyr, mag) × (x, y, z). 모델 입력 shape: EMG (6, 10000), IMU (54, 1000), PPG (1, 2000).

### checkpoint (읽기 전용)
- `results/trimodal_gate_observation_pilot/v1/run/G3_best.pt` sha256 `a9a18be731cd981086191a779912eae55808113a3c29e3f671c04054fbaae67b` (best_epoch 10, 파라미터 22,438)
- `results/trimodal_gate_observation_pilot/v1/run/U3_best.pt` sha256 `b3c1fff7b611029fb3357695bcc764b40436714e37973b00252c3b9608380427` (best_epoch 6, 22,339)
- (앱의 모델은 G3만 필요. U3는 비교용 저장 결과만 있음.)

### normalization 통계와 품질 기준값
- 통계: `results/trimodal_gate_observation_pilot/v1/verification/normalization_stats_and_class_weights_fold0.json`(EMG/IMU/PPG, train-only, 재fit 금지). PPG mu_train = 5.232284815287546e-05 V, scale_train = 0.08087239292619684 V.
- 품질: `results/trimodal_gate_observation_pilot/v1/ppg_quality_gate_pilot/design_config.json`: `r_ref = 0.06380706276669765`(train 845개 r의 95백분위), `q = clip((1-r)/(1-r_ref), 0.001, 1)`, 0.5~8 Hz 밖 power 비율 r, Welch(fs 200, Hann, nperseg 512, noverlap 256, detrend 없음, density, mean, one-sided, DC 제외), zero_power(총 power <= 1e-12)이면 q=0.001, gate `z_PPG = g_PPG + log(q_PPG_band)`, temperature 1, beta 1.

### validation manifest와 RPE 연결 자료
- manifest: `results/data_integrity_v2/manifest_final_1307/window_manifest_final_1307.csv`(window_id, subject_num, task_order, t_sec, rpe_value, label, emg/imu 구간, trial_dir). window_id 형식 `S03|task2_45i|t010`.
- validation 목록: `results/trimodal_gate_observation_pilot/v1/verification/window_ids_val_base.csv`(210개, subject 3·10·19·29·31; Low 49 / Moderate 52 / High 109), train 845개 `window_ids_train_base.csv`.
- PPG 구간 계산: `results/ppg_alignment_followup/trial_length_table.csv`(trial별 EMG/PPG 길이), 규칙은 `verification/set_definitions.json`. subject 배정: `results/data_integrity_v2/verification_final_1307/fold_subject_assignment_final.json`.
- 원본 데이터 루트: `D:\홍성우\설계\3-2설계\WSD4FEDSRM\EMG, IMU, and PPG data\...`(읽기 전용).

### 06~09 완료 결과 폴더 (모두 `results/trimodal_gate_observation_pilot/v1/` 아래)
`run/`(06), `dependency_analysis/`(07), `noise_response/`(08), `ppg_quality_gate_pilot/`(09), `verification/`(검증·집합 정의·통계·로그).

### Python 실행 파일과 환경 (이 세션에서 확인)
- 실행 파일: `C:\Users\KonYang\miniconda3\python.exe` (Python 3.14.7, Jupyter 서버도 같은 환경).
- 설치 확인: streamlit 1.64.0, plotly 7.1.0, altair 6.3.0, matplotlib 3.11.2, pandas 2.3.3, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, torch 2.11.0+cu128(CUDA 사용 가능, RTX 5060), Pillow 12.3.0. **필수 앱 의존성은 모두 설치되어 있다**(패키지 설치 불필요).
- 미설치: playwright, selenium(브라우저 자동 캡처 도구 없음). Chrome/Edge 경로는 `where`로 확인되지 않음(미확인). 실제 렌더링 캡처가 가능한지는 새 세션에서 확인해야 한다.
- 앱 실행 안내(앱이 만들어진 뒤 PowerShell, 아직 존재하지 않는 파일이므로 **미검증**): `cd "D:\홍성우\설계\3-2설계"` 후 `& "C:\Users\KonYang\miniconda3\python.exe" -m streamlit run app\first_demo.py`
- 기존 `app/` 폴더: 없음. `app_runs/`: 없음.

---

## 6. 알려진 한계 (앱 화면·보고에 반영)
EMG/IMU 품질(SQI) 미산출, PPG 근사 정렬(종료 시점 일치 가정, 검증 안 됨), Clean으로만 학습한 모델(결손·잡음은 학습 분포 밖 입력), 단일 fold(5 subjects) validation 탐색, q_PPG_band는 0.5~8 Hz 밖 에너지에 반응하는 탐색용 대리 점수(정식 M3 아님, 08/09는 필터 후 Gaussian 잡음 조건이며 실제 센서 고장·대역 안 손상으로 일반화하지 않음).

## 7. 새 세션 시작 절차
1. 위 "먼저 읽을 파일"을 읽고, 작업 전에 `git`이 아닌 파일 상태(`ls`, `app/` 유무)와 실행 중 프로세스를 다시 확인한다(Jupyter 커널은 종료하지 않는다).
2. `app/inference.py`(순수 추론 모듈) → `app/first_demo.py` 순으로 구현하고, 3.9의 검증을 실제 코드/앱 실행으로 수행한다(Streamlit 앱 실행 확인과 코드 수준 확인을 구분).
3. 완료 보고: 앱·모듈 경로, 구현된 화면·잡음·결손·평가 기능, 검증 결과, PowerShell 실행 명령, 가능하면 렌더링 캡처, 남은 제한. 그리고 `HANDOFF_M1_DATA_INTEGRITY_AUDIT.md`에 "1차 최종본: 신호·품질·가중치 시연 + 잡음/결손 강건성 평가 앱"으로 기록한다.

---

## 8. 진행 상태 갱신 (2026-10-01, 구현 세션) — 1차 최종본: 신호·품질·가중치 시연 + 잡음/결손 강건성 평가 앱

- 구현 완료: `app/first_demo.py`, `app/inference.py`, `app/verify_inference.py`, `app/README.md`. 10번 Notebook은 실행하지 않았다. 학습·Test·튜닝 없음, 패키지 설치 없음.
- 결정: Trial = manifest `task_order` + 운동명(trial 폴더명 기준 부하 %·내/외회전), 실제 수행 순서라고 표기하지 않음. 기본 선택은 정렬된 window ID 첫 항목 `S03|task1_35i|t010`. "S07/Trial 03/04:20" 예시는 사용하지 않음. 추론은 CPU.
- 검증(`python app\verify_inference.py`, 67/67 통과, 기록 `app_runs/_verification/verify_inference_*.json`): Clean이 06·07·09 저장 결과와 일치(최대 확률 차 2e-7), q=1 단일 센서 결손 Macro F1이 07과 일치(EMG 0.4508 / IMU 0.3973 / PPG 0.5149), 08/09 잡음 27조건의 예측·alpha·q 일치, 결손 alpha=0·가용 합 1·하나만 가용 시 1, 전체 결손 NaN 없이 보류(coverage 0, 지표 N/A), Clean 복원, 단일 window 경로=배치 경로, 원본 텐서·checkpoint·기존 결과 불변.
- UI 확인: Streamlit AppTest(코드 수준 UI 실행)로 기본 화면·프리셋·평가 버튼·설정 변경 경고·전체 결손·초기화 예외 없음 확인. 실제 서버 기동(포트 8511, health ok)도 확인. **실제 브라우저 조작과 렌더링 화면은 확인하지 못했다**(Edge 헤드리스 캡처는 빈 화면/로딩 상태만 나와 폐기).
