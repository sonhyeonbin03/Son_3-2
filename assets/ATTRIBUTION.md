# 그림·화면 출처와 표시 조건

## 데이터

- VTaC: Ventricular Tachycardia Alarm Database, 버전 1.1 — https://physionet.org/content/vtac/1.1/
- DOI: https://doi.org/10.13026/jg2e-tf67
- 라이선스: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) — https://physionet.org/content/vtac/view-license/1.1/

## screenshots/

PNG 3장은 VTaC 1.1의 공개 파형을 로컬 ReviewDesk 1.3.0에서 표시한 **앱 화면**입니다. GIF는 두 종류입니다. `app-demo-0060de_0560.gif`는 **실제 앱 화면 캡처를 편집한 시연본**(연속 녹화 아님)이고, `waveform-replay-0060de_0560.gif`는 앱 녹화가 아닌 **파형 애니메이션**입니다. 앱 UI와 시각화는 프로젝트에서 제작했습니다. PNG 세 장 모두 검증(val) 경보 `0060de_0560`이며, 표시된 점수는 한 사례의 모델 반응이고 성능 지표가 아닙니다. 원 데이터의 재사용·가공 조건은 위 라이선스를 따릅니다.

| 파일 | 선택 입력 조합 | 내용 |
|---|---|---|
| ui-time-influence.png | V+PPG (ECG II 제외) | 시간 구간별 점수 영향 |
| ui-input-combinations.png | II+V | 입력 조합 8개 비교 |
| ui-replay.png | II+V | 기록 재생, 정지 전체 보기 상태 |
| app-demo-0060de_0560.gif | 전체 입력(II+V+PPG), 기존 조합 표 | 실제 앱 1.3.0 화면 캡처 13장을 편집한 15초 시연(1184×834). 전체 입력 점수 0.8887 → 기존 입력 조합 표(ECG II 제외 0.5809) → 경보 전 −10~0초 구간 탐색. **연속 화면 녹화가 아님**. 위아래 설명 띠는 편집 때 추가했고 화면 본문은 잘라내기·GIF 색상 변환 외 수정 없음. 탐색 중에도 AI 결과는 전체 10초 고정 분석. 새 추론·Test 데이터 없음, 앱 DB 변경 없음. 제작 조건은 같은 이름의 `.manifest.json` |
| waveform-replay-0060de_0560.gif | — | 같은 val 경보의 모델 입력 구간(경보 기준 −10~0초) ECG II·ECG V·PPG를 표시용 대역통과 필터(ECG 0.5–40 Hz, PPG 0.5–8 Hz)만 적용해 그린 애니메이션. 앱 화면 녹화나 모델 출력이 아님 |

## diagrams/

프로젝트 발표 판넬용으로 제작한 그림입니다.

| 파일 | 내용 |
|---|---|
| system-architecture.png | 시스템 아키텍처 |
| preprocessing-flow.png | 전처리 흐름 |
| model-architecture.png | ReviewFusionCNN B0 구조 |
| training-curve-seed2027.png | seed 2027 학습 기록 (train 손실, val 손실·AUROC·AP) |
| how-it-works.png | README용 개념 그림. ②는 val 경보 0060de_0560 파형, ③은 같은 경보의 실제 점수(0.8887, 0.5809), ④는 기록 형식 예시 |
| alarm-examples.png | val 경보 0060de_0560(공식 TRUE), 0060de_1731(공식 FALSE), 02a903_0010(공식 FALSE, V·PPG 사용 불가)의 원본 파형. 표시용 필터만 적용, 모델 출력 아님. 그림 속 설명은 관찰이며 라벨 원인 판정이 아님 |
| occlusion-concept.png | 시간 구간 영향 계산 원리 개념 그림 (val 0060de_0560 ECG II 표시 파형, 채널 중앙값 대체 예시). 실제 앱은 정규화·clip을 거친 모델 입력에서 대체함 |
| data-split.png | VTaC 1.1 공식 라벨·분할 파일의 집합별 경보 수 |
| test-summary.png | 2026-11-24 고정 B0 Test의 이미 공개한 요약 수치(docs/06)를 그림으로 옮김. 새 계산 없음 |
| input-exclusion-example.png | val 경보 0060de_0560의 전체 입력과 ECG II 제외 조건 점수 비교 (한 사례의 입력 민감도) |

## social-preview.png

저장소 공유 미리보기 이미지(1280×640). 파형은 val 경보 0060de_0560 원본에 표시용 필터만 적용한 것입니다.

## banner.svg

프로젝트에서 제작한 장식용 배너입니다. 그려진 심전도 모양은 실제 데이터가 아닌 도식입니다.

데이터 라이선스는 이 그림과 데이터 유래 화면에 적용되는 조건이며, 저장소의 코드 전체 라이선스를 정한 것은 아닙니다.
