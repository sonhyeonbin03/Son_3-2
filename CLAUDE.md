# 프로젝트 CLAUDE.md

이 문서는 이 프로젝트(`D:\홍성우\설계\3-2설계`)에서 Claude Code가 항상 참고해야 하는
고정 작업 기준 문서다. 아래 내용은 이 프로젝트 범위 내에서 다른 일반 지침보다 우선한다.

---

## 1. 프로젝트 기본 정보

- **프로젝트명**: EMG·PPG·IMU 신호 품질 저하와 센서 결손에 강건한 현재 운동 피로 상태 추정
- **연구 형태**: 공개 데이터셋 기반 생체신호 처리 및 인공지능 소프트웨어 설계
- **데이터셋**: WSD4FEDSRM
- **데이터 경로**: `D:\홍성우\설계\3-2설계\WSD4FEDSRM`
- **원본 데이터는 절대 수정하지 않는다.**

---

## 2. 개발 방식

- 메인 개발 환경은 **Jupyter Notebook**이다.
- Visual Studio, VS Code는 메인 개발 환경으로 사용하지 않는다.
- Claude Code는 필요할 때 `.ipynb` 파일을 직접 생성/수정하고, 사용자는 Jupyter에서 셀을
  실행하며 결과를 확인한다.
- 코드는 단계별로 셀을 분리하고, 각 단계 앞에 Markdown 설명 셀을 넣는다.

---

## 3. 이번 학기 고정 범위

### 포함 (수행함)

- WSD4FEDSRM 저장 데이터 사용
- sEMG, PPG, IMU 사용
- 현재 RPE 기반 피로 상태 추정
- 신호 손상 및 센서 결손 대응
- Signal Quality Assessment (SQA)
- Signal Quality Index (SQI)
- Masked Softmax Gate
- 강건성 평가
- 판단 보류(abstention)
- 센서 구성 Pareto 분석
- 저장 데이터 재생 대시보드

### 제외 (수행하지 않음)

- 새로운 센서 제작
- 회로, PCB, 케이스 제작
- 실시간 BLE
- 모바일 실시간 추론
- 신규 피험자 모집
- 미래 피로 예측
- 의료 진단 또는 의료기기 성능 주장

---

## 4. 데이터 및 라벨

WSD4FEDSRM은 건강한 성인 34명의 데이터를 포함한다.

| 모달리티 | 위치 | 논문 기준 샘플링 레이트 |
|---|---|---|
| sEMG | 6개 근육 채널 | 1000 Hz |
| PPG | 비우세손 검지, 단일 채널 | 200 Hz |
| IMU | 우세손, 전완, 상완, 어깨, 흉골, 골반 등 여러 위치 | 100 Hz |
| RPE | 운동 중 10초 간격 기록 | — |

- **주 입력**: 실제로 기록된 RPE 시점 직전 10초 신호
- 보간된 RPE 곡선은 주 실험 라벨로 사용하지 않는다.

### 분류 라벨 (연구 내 운영 정의)

- **Low**: RPE 6–10
- **Moderate**: RPE 11–14
- **High**: RPE 15–20

### 보조 과제

- 현재 Borg RPE 6–20 회귀

---

## 5. PPG 정렬 주의사항

- sEMG와 IMU는 기록 중 동기화되어 있지만, **PPG는 동일한 하드웨어 트리거로 완전히
  동기화되지 않았다.**
- 따라서 PPG를 EMG·IMU와 샘플 단위로 임의 정렬하지 않는다.

프로젝트 초기 데이터 감사 단계에서 다음을 확인한다.

1. PPG 파일 시작 시점
2. timestamp
3. sample count
4. duration
5. trial 연결 정보
6. 공통 이벤트
7. 가능한 정렬 근거

정렬 근거가 충분하지 않으면:
- PPG를 억지로 포함하지 않는다.
- EMG+IMU를 주 분석으로 유지한다.
- PPG는 보조 분석으로 분리한다.

---

## 6. 핵심 시스템 흐름

```
저장 신호와 RPE
  → 피험자 분할
  → RPE 직전 10초 윈도
  → PPG 정렬 감사
  → 합성 손상 생성
  → 공통 필터링 및 정규화
  → 결손 mask와 SQI 계산
  → EMG/PPG/IMU 개별 Encoder
  → Masked Softmax Gate
  → 현재 피로 Low/Moderate/High 분류
  → 현재 RPE 회귀
  → 필요 시 판단 보류
  → 강건성 및 센서 구성 분석
```

---

## 7. Masked Softmax Gate

각 모달리티 `m`에 대해:

- `h_m`: encoder가 추출한 특징 벡터
- `g_m`: 학습된 gate logit
- `q_m`: SQI (0~1)
- `a_m`: availability mask

**계산식**:

```
z_m = g_m / temperature + beta * log(max(q_m, epsilon))
```

결손 모달리티는:

```
a_m == 0  ->  z_m = -infinity
```

이후:

```
alpha = softmax(z)
fused = sum(alpha_m * h_m)
```

최종적으로 EMG, PPG, IMU의 융합 가중치 `alpha`를 확인할 수 있도록 구현한다.

예:
- EMG: 0.48
- PPG: 0.08
- IMU: 0.44

> **주의**: 이 값은 모델 내부의 융합 가중치이지, 센서의 의학적 중요도나 인과적
> 중요도가 아니다.

모든 모달리티가 결손되거나 최소 품질 기준 이하인 경우, 억지로 softmax를 계산하지
않고 **판단을 보류**한다.

---

## 8. 비교 모델

### 필수 비교

- **M0**: 공통 필터링 + 고정 late fusion
- **M1**: M0 + modality dropout
- **M2**: M1 + availability mask + 가용 모달리티 균등 재정규화
- **M3**: M2 + 규칙 기반 SQI + masked softmax gate (핵심 제안 모델)

### 제거 실험 (Ablation)

- **M3-q1**: M3에서 q=1로 고정하여 학습 gate 효과와 SQI 효과를 분리
- **M3-C**: M3 + clean-corrupted consistency loss

### 선택 실험

- **M4**: 오토인코더 기반 SQI + M3와 동일한 gate
- quality ranking loss

M0~M3는 필수이며, M4는 일정과 데이터 품질이 허용될 때만 수행한다.

---

## 9. 데이터 누수 방지

- 반드시 **피험자를 먼저 나눈 뒤 윈도를 생성**한다.
- 외부 평가는 **subject-disjoint 5-fold cross validation**을 사용한다.
- 각 fold의 train 내부에서도 피험자 단위 validation을 둔다.

다음 정보는 **train에서만 추정**한다.

- normalization 통계
- SQI 범위 및 파라미터
- class weight
- 손상 파라미터

test 데이터를 이용해 threshold, SQI, filter 또는 하이퍼파라미터를 맞추지 않는다.

---

## 10. 현재 단계

**현재 프로젝트 구현은 시작 단계다. 첫 번째 작업은 Data Audit이다.**

### 아직 수행하지 않는 작업

- filtering
- normalization
- 10초 window 생성
- Low/Moderate/High 변환
- 합성 손상 생성
- SQI 구현
- Masked Softmax Gate 구현
- 모델 학습

### 먼저 실제 데이터셋을 확인한다 (확인 대상)

1. 실제 파일 및 폴더 구조
2. 실제 subject 수
3. subject/trial 구조
4. EMG 파일 구조
5. PPG 파일 구조
6. IMU 파일 구조
7. RPE 저장 방식
8. 실제 sampling rate를 확인할 수 있는 근거
9. timestamp/sample index
10. EMG-IMU 시간 연결
11. PPG 정렬 가능성

### 첫 Notebook

- `01_data_audit.ipynb`

**데이터 감사가 끝나기 전까지 다음 단계로 넘어가지 않는다.**

---

## 11. Claude 작업 규칙

1. 데이터 구조나 컬럼을 추측하지 않는다.
2. 실제 파일을 먼저 확인하고 코드를 작성한다.
3. 원본 WSD4FEDSRM 데이터는 수정하지 않는다.
4. Jupyter Notebook 중심으로 작업한다.
5. 각 주요 단계는 독립 실행 가능한 셀로 나눈다.
6. 주요 변수의 의미와 shape를 설명한다.
7. 출력은 너무 길지 않게 요약한다.
8. 오류를 숨기거나 임의로 우회하지 않는다.
9. 데이터 누수 가능성이 있으면 구현보다 먼저 경고한다.
10. 성능 수치나 데이터 구조를 임의로 만들지 않는다.
11. PPG 정렬이 불확실하면 강제로 정렬하지 않는다.
12. SQI는 정확도 확률이나 임상 신뢰도라고 표현하지 않는다.
13. 합성 손상은 실제 센서 고장 데이터라고 표현하지 않는다.
14. 사용자가 명시하지 않은 범위 확장을 임의로 하지 않는다.

---

## 12. 확정된 데이터 감사 결과 (구현 결정 사항)

01_data_audit.ipynb와 02_split_window_audit.ipynb에서 실제 데이터로 확인되어 확정된 사실이다.
이후 모든 Notebook은 아래 사항을 다시 검증하지 않고 전제로 사용한다.

- 실제 subject 수: 34명
- subject 단위 5-fold 분할 정상 생성, train/test subject overlap 0 (subject-disjoint 확인됨)
- 전체 RPE 기록 1,515건 (before_task의 t=0 포함)
  - RPE 시점이 10초 미만(before_task, t=0)인 204건은 정상적으로 window 생성 대상에서 제외
  - 정상 10초 window 생성 가능 1,309건
  - 파일 길이 부족으로 제외된 window 2건 (임의 padding하지 않고 경로와 사유를 기록)
- window 규칙: RPE 기록 시점 t에 대해 입력 구간은 [t-10, t)
- EMG 정상 window = 채널별 10,000 samples (1000 Hz 기준, sample_index = round(elapsed_sec * 1000))
- IMU 정상 window = 위치별 1,000 samples (100 Hz 기준, sample_index = round(elapsed_sec * 100))
- 발견된 이상 구조: Subject 3 / 30-40_ internal rotation trial의 IMU Shoulder 위치 파일(acc/gyr/mag)이
  같은 trial의 다른 IMU 위치보다 약 11초(약 1,105 sample) 짧음 → 해당 시점의 window는 padding하지 않고 제외
- PPG는 CONDITIONAL GO: subject/trial 수준 연결은 가능하나 sample-level synchronization 근거가 없어,
  현재 주 분석의 sample 단위 window 생성에서는 제외한다 (보조 분석으로만 분리 유지)
