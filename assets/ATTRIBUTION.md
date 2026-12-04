# 그림·화면 출처와 표시 조건

## 데이터

- VTaC: Ventricular Tachycardia Alarm Database, 버전 1.1 — https://physionet.org/content/vtac/1.1/
- DOI: https://doi.org/10.13026/jg2e-tf67
- 라이선스: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) — https://physionet.org/content/vtac/view-license/1.1/

## screenshots/

VTaC 1.1의 공개 파형을 로컬 ReviewDesk 1.3.0에서 표시한 화면입니다. 앱 UI와 시각화는 프로젝트에서 제작했습니다. 세 장 모두 검증(val) 경보 `0060de_0560`이며, 표시된 점수는 한 사례의 모델 반응이고 성능 지표가 아닙니다. 원 데이터의 재사용·가공 조건은 위 라이선스를 따릅니다.

| 파일 | 선택 입력 조합 | 내용 |
|---|---|---|
| ui-time-influence.png | V+PPG (ECG II 제외) | 시간 구간별 점수 영향 |
| ui-input-combinations.png | II+V | 입력 조합 8개 비교 |
| ui-replay.png | II+V | 기록 재생, 정지 전체 보기 상태 |
| waveform-replay-0060de_0560.gif | — | 같은 val 경보의 모델 입력 구간(경보 기준 −10~0초) ECG II·ECG V·PPG를 표시용 대역통과 필터(ECG 0.5–40 Hz, PPG 0.5–8 Hz)만 적용해 그린 애니메이션. 앱 화면 녹화나 모델 출력이 아님 |

## diagrams/

프로젝트 발표 판넬용으로 제작한 그림입니다.

| 파일 | 내용 |
|---|---|
| system-architecture.png | 시스템 아키텍처 |
| preprocessing-flow.png | 전처리 흐름 |
| model-architecture.png | ReviewFusionCNN B0 구조 |
| training-curve-seed2027.png | seed 2027 학습 기록 (train 손실, val 손실·AUROC·AP) |
| input-exclusion-example.png | val 경보 0060de_0560의 전체 입력과 ECG II 제외 조건 점수 비교 (한 사례의 입력 민감도) |

## banner.svg

프로젝트에서 제작한 장식용 배너입니다. 그려진 심전도 모양은 실제 데이터가 아닌 도식입니다.

데이터 라이선스는 이 그림과 데이터 유래 화면에 적용되는 조건이며, 저장소의 코드 전체 라이선스를 정한 것은 아닙니다.
