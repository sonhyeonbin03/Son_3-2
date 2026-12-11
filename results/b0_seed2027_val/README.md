# 고정 B0 (seed 2027) val 결과 원본

학습 실행 `b0_20261117T095155Z_d87d216b`(학습 코드 1.2.0)가 남긴 파일을 수정 없이 옮겼습니다. 이 실행의 manifest에 기록된 소스 해시와 저장소의 `train_b0.py`·`vt_review/*.py`가 일치합니다.

| 파일 | 내용 |
|---|---|
| `validation_predictions_seed2027.csv` | val 공식 495건의 점수·판정·입력 가용성·게이트 가중치 (492건 점수, ECG 부재 3건 보류) |
| `validation_report_seed2027.json` | 같은 실행이 기록한 val 지표·임계값 선택 근거 |
| `history_seed2027.csv` | epoch별 train loss, val loss·AUPRC·AUROC (best epoch 18) |

다시 계산: `python demo/verify_val_metrics.py` → 임계값 0.6511과 AP·AUROC·F1·혼동행렬이 기록값과 일치하는지 확인합니다.

Test 예측·파형은 포함하지 않습니다. val로 best epoch(18)·seed(2027, val AUPRC 최대)·임계값(val F1 최대)을 모두 고른 뒤의 val 지표이므로 낙관적인 값입니다.
