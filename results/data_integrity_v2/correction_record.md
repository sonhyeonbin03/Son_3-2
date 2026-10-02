# 정정 기록 (data_integrity_v2)

작성: 2026-09-30, 정정 M0 Notebook(`04b_m0_baseline_data_integrity_v2.ipynb`) 준비 세션.
이 파일은 기존 감사 결과(`results/data_integrity_audit/v1/`)와 기존 M0 결과(`results/` 최상위)를 수정하지 않고,
그에 대한 정정 사항만 별도로 기록한다.

## 1. `test_used_before_best_state_load = true`는 문자열 검사 오탐이었다

- 출처: `results/data_integrity_audit/v1/audit_summary.json` (`1_train_val_test_leakage.test_used_before_best_state_load`).
- 05a는 `04_m0_baseline.ipynb`의 `train_one_fold` 소스에서 `model.load_state_dict(best_state)` **앞쪽**에
  문자열 `test_loader`가 있는지를 검사했다. 앞쪽에는 `test_loader = DataLoader(test_ds, ...)`(생성)이 있어 true가 되었다.
- 코드 검토 결과: test를 **순회(추론)** 하는 `for xb_emg, xb_imu, yb in test_loader`는 `model.load_state_dict(best_state)` **뒤**에만 있다.
  epoch 루프의 best checkpoint 선택과 early stopping은 validation Macro F1만 사용한다.
  따라서 기존 코드에서 Test가 checkpoint 선택·early stopping에 사용된 증거는 없다. (코드 읽기 근거이며 별도 실행으로 재현한 것은 아니다.)
- 기존 `audit_summary.json`은 수정하지 않았다. 이 파일이 해당 항목의 정정 기록이다.
- 정정 Notebook에서는 Test 로더를 best checkpoint 복원 이후에 처음 순회하도록 유지하고, 검증 절차는 다음과 같다:
  best 선택은 `val_macro_f1`만 사용, Test 평가는 fold당 1회.

## 2. 기존 normalization 감사 결과의 성격

`results/data_integrity_audit/v1/fold_normalization_integrity.csv` 등은 **결함 window가 포함된 데이터** 기준의 결과다.
정정 데이터의 검증 결과로 재사용하지 않는다. 정정 manifest(1,308개)로 5개 fold 통계를 새로 계산해
`results/data_integrity_v2/verification/`에 저장한다.

## 3. 기존 M0와 달라진 관리 사항 (정정 전후 비교 시 주의)

| 항목 | 기존 M0 (`04_m0_baseline.ipynb`) | 정정 M0 (`04b`) |
|---|---|---|
| 데이터 | 1,309 window(결함 window 포함) | 1,308 window (Subject 3 / task2_45i / t=10s 1개 제외) |
| seed | 14.8절에서 seed 42를 한 번만 설정 | fold별 `42 + fold_0based`, 각 fold 시작 시 재설정, 모델·optimizer·scaler·DataLoader 신규 생성 (정정 M1에도 동일 적용) |
| normalization 통계 | float32 스택에 `np.mean/np.std` | float64 누산, population std(ddof=0), train-only |
| std < 1e-8 처리 | 조용히 1.0으로 대체 | 대체하지 않고 실패 처리 |
| NaN/Inf | `nan_found`에 기록만 함 | 데이터·통계·정규화 결과·loss·logits·파라미터가 non-finite이면 예외로 중단 |
| 로딩 | fold마다 train/val/test를 디스크에서 다시 읽음 | manifest 1,308개를 한 번만 읽어 재사용(전처리 함수는 동일) |
| 결과 저장 | `results/` 최상위(덮어쓰기 가능 구조) | `results/data_integrity_v2/m0/` (기존 폴더가 있으면 덮어쓰지 않고 중단) |

따라서 정정 전후 성능 차이에는 데이터 정정과 위 관리 사항 변경이 함께 섞여 있다.
이 차이를 modality dropout이나 모델 개선 효과로 해석하지 않는다.

## 4. 최종 정정: 두 번째 제외 window `S27|task1_35i|t060` (2026-09-30, Work 승인)

**정정 이력**: 첫 M0 학습과 Test 결과를 확인한 뒤 데이터 결함(Subject 3 EMG)이 발견되었고, 정정 M0 준비 중 사전 검증에서 두 번째 결함 후보가 발견되었다.
정정 기준은 원본값의 물리적 타당성이며 Test 성능이 아니다. 중간 정정본(1,308개: S03 window만 제외)의 manifest와 검증 결과는 `manifest/`, `verification/`에 이력으로 보존한다.
최종본(1,307개)은 `manifest_final_1307/`, `verification_final_1307/`, `m0_final_1307/`에 별도로 저장한다. 중간본의 학습은 실행된 적이 없다.

**근거 (원본 확인 결과)**
- 파일: `WSD4FEDSRM/EMG, IMU, and PPG data/30-40_ internal rotation/Subject 27/IMU data/Sternum/acc_sternum.csv` (Xsens MTw Awinda, 100 Hz, 열 acc_x/y/z, 단위 m/s² — `description.txt`).
- idx 5090 / 5091 (trial 상대시각 50.90 / 50.91 s)의 원본 텍스트: `143956.535688,12700.122053,-9416.227178` / `-143925.65711,-12876.376407,9444.146727`. float64 파싱값과 동일, 파일 전체에 파싱 불가·필드 수 이상 줄 0, NaN 0.
- 두 sample은 부호가 반대이고 크기가 거의 같다(벡터 크기 약 1.448e5 m/s²). 같은 파일의 나머지 값은 약 7 / -1 / 6.5 m/s² 규모이며 인접 sample 차이 최대는 1.04 m/s²다.
- 같은 시각의 다른 IMU 채널(Forearm/Hand/Pelvis/Shoulder/Upper arm의 acc·gyr·mag, Sternum의 gyr·mag)과 EMG 6채널은 정상 범위다.
- 이 sample을 포함하는 window는 `S27|task1_35i|t060`(IMU [5000,6000)) 하나뿐이다.
- 영향: 이 window를 포함하면 fold 1(1-based, S27이 train)의 Sternum acc std가 [220.93, 19.64, 14.51]이고, 제외한 진단값은 [0.630, 0.595, 0.975]다(각 350/33/15배). 다른 fold(S27이 train에 없음)의 std는 0.50~0.90이다.
- 이 z-score·normalization 차이만으로 결함을 확정한 것이 아니라, 위 원본 구간 근거로 판단했다.

**확정하지 않은 것**
- 결함의 근본 원인(센서 글리치, 기록·전송 오류 등)은 확정하지 못했다.
- 장비(Xsens MTw) 가속도계 full scale ±160 m/s²는 웹 검색 요약으로만 확인했고 원문을 열어 확인하지 못했다. 제외의 확정 근거로 쓰지 않는다.
- 극단값 검사를 통과했다는 것이 모든 신호의 정상 품질을 보증하지 않는다. IMU 전수 검사는 극단 크기(>1e3)만 보았고, 작은 스파이크나 EMG의 1e3~1e10 구간은 검사하지 않았다.
- 05a의 전수 스캔은 EMG 6채널만 대상(>1e10)이었고 IMU에는 적용되지 않았다.

**최종 데이터**: 정정 전 1,309개에서 위 2개만 제외 → 1,307개 (Low 231 / Moderate 367 / High 709). clipping·보간은 하지 않았다.

(3절 표의 "1,308개"와 `results/data_integrity_v2/m0/`는 중간본 기준 표기이며, 최종본은 1,307개와 `results/data_integrity_v2/m0_final_1307/`다.)
