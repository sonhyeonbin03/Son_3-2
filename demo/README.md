# 1분 재현 데모

클론한 저장소만으로 앱 1.3.0의 고정 B0 계산을 다시 실행합니다.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python demo/run_demo.py          # 표 출력 + 재현 검사 (실패 시 종료 코드 1)
python demo/run_demo.py --json   # 기계 판독용
```

## 무엇을 계산하나

앱의 `vt_review` 모듈을 그대로 불러 같은 경로를 실행합니다.

1. `model_binding.json`과 가중치 SHA256·전처리 해시·임계값, 가중치 내부 버전·구조를 대조 (다르면 실행 거부). 전체 앱이 추가로 하는 실행 폴더 manifest·VTaC 전체 목록 검사는 샘플 1건이라 하지 않습니다.
2. VTaC WFDB에서 경보 기준 −10~0초(250 Hz × 2,500샘플) ECG II·ECG V·PPG 읽기
3. 대역 통과 필터(ECG 0.5–40 Hz, PPG 0.5–8 Hz) → 정규화: ECG는 train에서 구해 가중치에 고정한 평균·표준편차, PPG는 이 경보 10초 안의 중앙값·MAD
4. `ReviewFusionCNN` 점수와 게이트 가중치, 고정 임계값 0.6511로 판정
5. ECG를 하나 이상 포함하는 모든 입력 조합의 점수 (앱의 입력 조합 표)
6. 1초 창·0.5초 간격 시간 구간 영향 상위 3개 (앱의 시간 구간 영향)

## 재현 기준

| 항목 | 기대값 | 출처 |
|---|---|---|
| 전체 입력 점수 | 0.8887340426445007 | 학습 실행 `b0_20261117T095155Z_d87d216b`의 `validation_predictions_seed2027.csv` |
| 게이트 가중치 II/V/PLETH | 0.5400 / 0.2390 / 0.2210 | 같은 파일 |
| ECG II 제외 점수 | 0.580937922000885 | 앱 1.3.0 브라우저 검증 내보내기(2026-11-23, 로컬 `export_0060de_0560.json`의 excluded=["II"] 행). README·발표의 0.5809는 4자리 표시 |

모든 항목에 같은 **절대오차 1e-5**만 적용합니다 (상대오차 없음). numpy·scipy·torch 버전이 달라도(예: torch 2.15) 같은 값이 나오는 것을 확인했습니다.

## 포함 파일

| 파일 | 크기 | SHA256 |
|---|---|---|
| `model/b0_seed2027_best.pt` | 40,942 B | `8c02f2f2948a8494f3419d6a7ca5ee830aa5c3c5095d1e41215d627c9f96e6d3` |
| `model/preprocessing.json` | 941 B | `0e599aa6d0419cfc6a30fc29ddd4cbf2beabd0b184bda06f71c3692ee9f8fb81` (참고용 사본, 가중치 안에도 같은 설정 포함) |
| `vtac_sample/annotated_waveforms/0060de/0060de_0560.dat` | 900,000 B | `4912bcb0…a2737b49` (VTaC 1.1 `SHA256SUMS.txt`와 일치) |
| `vtac_sample/annotated_waveforms/0060de/0060de_0560.hea` | 375 B | `fcabca67…6bf6354a2` (같음) |
| `vtac_sample/event_labels.csv`, `benchmark_data_split.csv` | — | 공식 메타데이터에서 이 경보 한 줄만 발췌 |

## 범위와 한계

- **사례 1건의 동작 재현**입니다. 보고한 성능(AUROC·F1 등)의 재현이 아니며, 성능 재현에는 VTaC 1.1 전체가 필요합니다.
- 검증(val) 경보만 포함합니다. **Test 파형·예측은 포함하지 않습니다.** 코드도 split이 `test`이면 읽기를 거부합니다.
- 점수는 보정되지 않은 연구용 출력이며 진단이 아닙니다.

## 출처와 라이선스

- `run_demo.py` 코드는 [MIT](../LICENSE-CODE)입니다. 아래 가중치·파형은 MIT 대상이 아닙니다.

- 파형: Lehman, E. et al. *VTaC: A Benchmark Dataset of Ventricular Tachycardia Alarms from ICU Monitors* (version 1.1). PhysioNet. https://doi.org/10.13026/jg2e-tf67 — [CC BY-SA 4.0](https://physionet.org/content/vtac/view-license/1.1/). 파일은 수정 없이 재배포하며, 메타데이터 CSV는 한 줄만 발췌했습니다.
- 가중치: 위 데이터의 train 분할로 학습한 파생물이므로 같은 **CC BY-SA 4.0** 조건으로 배포합니다.
- PhysioNet 표준 인용: Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215–e220.
