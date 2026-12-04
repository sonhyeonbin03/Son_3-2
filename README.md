<div align="center">

# 🫀 VT 알람 ReviewDesk

**경보를 다시 보고, 입력을 비교하고, 검토 근거를 남깁니다.**

중환자실 심실빈맥(VT) 경보의 ECG·PPG 파형과 고정 AI 모델의 반응을 함께 살펴보는 **사후 검토 시제품**

![Project](https://img.shields.io/badge/Project-의료IT%20설계-0969da?style=flat-square)
![App](https://img.shields.io/badge/Local%20App-1.3.0-1f6feb?style=flat-square)
![Model](https://img.shields.io/badge/Model-B0%20seed2027-6e40c9?style=flat-square)
![Data](https://img.shields.io/badge/Data-VTaC%201.1-8250df?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[프로젝트 개요](docs/01_프로젝트_개요.md) · [데이터](docs/02_데이터와_전처리.md) · [구조](docs/03_시스템_구조.md) · [모델](docs/04_모델과_운영정책.md) · [실행·화면](docs/05_실행과_검토화면.md) · [평가](docs/06_평가와_한계.md) · [개발 과정](docs/07_개발_과정.md) · [팀·협업](docs/08_팀과_협업.md)

<img src="assets/screenshots/ui-time-influence.png" alt="ReviewDesk 시간 구간 영향 화면" width="820">

<sub>검증 경보 0060de_0560, 입력 조합 V+PPG(II 제외)에서 시간 구간별 점수 영향을 표시한 화면. 한 사례의 모델 반응이며 성능 지표가 아닙니다.</sub>

</div>

---

## 목차

1. [한눈에 보기](#1-한눈에-보기)
2. [문제·목표·범위](#2-문제목표범위)
3. [사용 흐름과 주요 기능](#3-사용-흐름과-주요-기능)
4. [시스템 구조](#4-시스템-구조)
5. [데이터와 전처리](#5-데이터와-전처리)
6. [모델과 운영 정책](#6-모델과-운영-정책)
7. [검증 결과와 한계](#7-검증-결과와-한계)
8. [저장소 안내와 실행](#8-저장소-안내와-실행)
9. [개발 과정](#9-개발-과정)
10. [팀과 협업](#10-팀과-협업)
11. [참고 자료와 출처](#11-참고-자료와-출처)

---

## 1. 한눈에 보기

| | |
|---|---|
| **무엇을** | 저장된 VT 경보 한 건의 직전 10초 ECG II·ECG V·PPG 파형을 보여 주고, 고정된 CNN(B0)의 점수와 판단 보류 사유를 함께 표시합니다. |
| **어떻게** | 입력 채널을 빼거나 일부 시간 구간을 기준값으로 바꿨을 때 같은 모델의 점수가 어떻게 달라지는지 비교하고, 기록 파형을 재생합니다. |
| **남기는 것** | 검토자의 의견을 당시 입력 조합·모델·설정 해시와 함께 SQLite에 저장하고 JSON으로 내보냅니다. |
| **현재 버전** | 로컬 앱 1.3.0 · 모델 학습 코드 1.2.0의 B0 단일 모델(seed 2027) · 데이터 VTaC 1.1 |

> ⚠️ 설계 과목을 위한 사후 검토 시제품입니다. 모델 점수는 보정된 임상 확률이 아니며, 구간 영향은 고정 모델의 입력 대체 반응입니다. 진단·치료 판단이나 실시간 경보 제어에 사용하지 않습니다.

## 2. 문제·목표·범위

중환자실 모니터의 VT 경보에는 잡음·전극 문제로 생긴 오경보가 섞여 있어, 검토자는 짧은 파형과 여러 신호를 다시 확인해야 합니다. 이때 AI 점수 하나만 보여 주면 **왜 그런 점수가 나왔는지, 어떤 신호에 기대고 있는지** 알기 어렵습니다.

**목표**는 경보 파형, 모델 반응, 사람의 검토 근거를 한 화면과 하나의 이력으로 연결하는 것입니다.

| 범위 안 | 범위 밖 |
|---|---|
| 저장된 경보의 사후 검토 | 실시간 경보 제어·자동 해제 |
| 입력 조합·시간 구간에 따른 점수 변화 비교 | 의학적 원인 부위 확정 |
| 의견·조건 이력 저장과 재열람 | 의견을 이용한 자동 재학습 |
| train/val 기반 개발과 고정 모델 연결 | 임상 효용·환자 독립 외부 검증 |

자세히: [docs/01 프로젝트 개요](docs/01_프로젝트_개요.md)

## 3. 사용 흐름과 주요 기능

```mermaid
flowchart LR
    A["경보 선택<br/>train · val"] --> B["파형과<br/>채널 가용성"]
    B --> C["입력 조합 비교<br/>8개 부분집합"]
    B --> D["시간 구간 영향<br/>Δscore"]
    B --> E["기록 파형 재생"]
    C --> F["검토 의견 저장<br/>당시 조건 포함"]
    D --> F
    E --> F
    F --> G["이력 재열람<br/>JSON 내보내기"]
```

| 기능 | 확인하는 내용 |
|---|---|
| **파형과 가용성** | 동기화된 ECG II·ECG V·PPG, 채널별 사용 가능 여부와 초기 기술 플래그 |
| **고정 B0 점수** | 같은 가중치·전처리·임계값으로 계산한 VT 경보 지지 점수. ECG가 없으면 판단 보류 |
| **입력 조합 비교** | 세 입력이 모두 있으면 8개 부분집합 중 ECG가 남는 6개는 점수, 2개는 보류 사유 표시 |
| **시간 구간 영향** | 1초 창·0.5초 간격으로 구간을 기준 입력으로 바꾼 뒤 `Δscore = 원점수 − 대체 후 점수` 표시 (주황 +, 파랑 −) |
| **기록 파형 재생** | 하나의 시간 시계로 세 채널 재생, 0.25~4배속, 1·2·5초 확대, 키보드 조작 |
| **검토 이력** | 검토 상태·판단·근거 노트와 당시 조합·영향 지도·모델/입력 해시 저장, 과거 결과 재열람 |

예: 검증 경보 `0060de_0560`은 전체 입력 점수 0.8887(VT 경보 지지)이지만 ECG II를 뺀 V+PPG에서는 0.5809(오경보 의심)로 바뀝니다. 모델이 어느 입력에 기대고 있는지 검토자가 직접 볼 수 있습니다.

| 입력 조합 비교 | 기록 재생 (정지 전체 보기) |
|---|---|
| <img src="assets/screenshots/ui-input-combinations.png" alt="입력 조합 비교 화면" width="400"> | <img src="assets/screenshots/ui-replay.png" alt="기록 재생 화면" width="400"> |

자세히: [docs/05 실행과 검토 화면](docs/05_실행과_검토화면.md)

## 4. 시스템 구조

<img src="assets/diagrams/system-architecture.png" alt="시스템 아키텍처" width="820">

| 구성 | 역할 |
|---|---|
| 고정 전처리 | 경보 직전 10초 추출, 필터·정규화, 채널 가용성 마스크 |
| 고정 B0 CNN | 명시적 `model_binding.json`으로 가중치·전처리 해시를 검사한 뒤 점수 계산 (최신 실행 자동 선택 없음) |
| ReviewService | 입력 조합 비교, 시간 구간 대체, 재현 정보 생성 |
| 화면 | Streamlit + Plotly(파형·행렬·점수), 로컬 JavaScript Canvas(재생, 외부 CDN 없음) |
| 저장 | 버전 전용 SQLite, 추가 방식의 계산·의견 이력, JSON 내보내기 |

자세히: [docs/03 시스템 구조](docs/03_시스템_구조.md)

## 5. 데이터와 전처리

| 항목 | 내용 |
|---|---|
| 데이터셋 | [VTaC 1.1](https://physionet.org/content/vtac/1.1/) (PhysioNet, CC BY-SA 4.0) |
| 규모 | 주석된 경보 5,037건 · 기록(record) 2,260개 |
| 공식 분할 | 경보 수 train 4,060 / val 495 / test 482 (분할 단위는 record) |
| 입력 | 경보 직전 `[290, 300)`초 = 경보 기준 −10~0초, 250 Hz, 채널당 2,500샘플, `[3, 2500]` |
| ECG II·V | mV 단위 통일, 0.5–40 Hz 필터, train 평균·표준편차 표준화 |
| PPG | 0.5–8 Hz 필터, 구간별 중앙값·MAD 정규화 (MAD 부족 시 표준편차) |
| 최종 입력 | ECG·PPG 모두 `[-10, 10]`으로 제한, 사용 불가 채널은 0으로 채움 |
| 마스크 | 채널 사용 가능 1 / 불가 0, ECG 부재 시 판단 보류 |

<img src="assets/diagrams/preprocessing-flow.png" alt="전처리 흐름" width="720">

record 수는 환자 수가 아니며, 공식 분할을 환자 독립 검증으로 부르지 않습니다. 자세히: [docs/02 데이터와 전처리](docs/02_데이터와_전처리.md)

## 6. 모델과 운영 정책

<img src="assets/diagrams/model-architecture.png" alt="모델 구조" width="720">

- **ReviewFusionCNN B0** (5,978개 파라미터): ECG II·V가 공유하는 ECG 인코더, 별도 PPG 인코더, 가용 채널만 softmax로 섞는 마스크 게이트 융합, FC 24→16→1 + sigmoid.
- **현재 앱 모델**: 학습 코드 1.2.0의 **seed 2027 단일 모델**(best epoch 18). val F1 기준 임계값 **0.6511**로 고정. 앙상블이 아닙니다.
- **학습 설정**: 3개 seed, 최대 20 epoch, patience 5, batch 64, AdamW(lr 0.001, weight decay 0.0001), 가중 BCE, val AP로 epoch 선택. head dropout 0.25와 입력 채널 제외 증강 0.15는 서로 다른 설정입니다.
- **품질 입력**: B0는 품질 값 q=1 상수를 사용합니다. 학습된 신호 품질 지표가 아닙니다.

자세히: [docs/04 모델과 운영 정책](docs/04_모델과_운영정책.md)

## 7. 검증 결과와 한계

| 평가 | 모델·정책 | 대상 | 결과 |
|---|---|---|---|
| 앱 동작 (2026-11-23) | B0 seed 2027 · 고정 임계값 | val 495건 | 492건 점수, 3건 ECG 부재 보류, 1.2.0과 판정 전부 일치 |
| 고정 Test 평가 (2026-11-24) | B0 seed 2027 · val-F1 임계값 | test 482건 (점수 479 · 보류 3) | AUROC 0.9289 · AP 0.8388 · 민감도 78.83% · 특이도 89.77% · FN 29 |

- Test 값은 val로 모델·임계값을 고정한 뒤 계산한 2026-11-24의 **역사적 결과**입니다. 이후 12-03 ModelLab에서 같은 Test를 재평가한 이력이 있어, 이 Test 집합은 미열람 최종 평가로 취급하지 않습니다.
- **실제 VT 29건(21%)을 오경보 의심으로 분류**했습니다. 이 점수를 자동 경보 해제 근거로 쓸 수 없습니다.
- ModelLab 2.x의 후보 실험은 현재 앱과 분리되어 있으며, 새 FN이 생긴 후보는 채택을 보류했습니다.

자세히: [docs/06 평가와 한계](docs/06_평가와_한계.md)

## 8. 저장소 안내와 실행

| 공간 | 내용 |
|---|---|
| [`main`](https://github.com/sonhyeonbin03/Son_3-2) | 이 소개 문서, `docs/` 상세 문서 8개, `assets/` 그림·화면 |
| [`코드-수정-공간`](https://github.com/sonhyeonbin03/Son_3-2/tree/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84) | 팀 통합 코드와 고정 B0 검토 화면 ([실행 안내](https://github.com/sonhyeonbin03/Son_3-2/blob/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84/vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/README.md)) |
| [`reference/vt-reviewdesk-v1.3.0-20261124`](https://github.com/sonhyeonbin03/Son_3-2/blob/a4f94984b873e45885cf8b2753e96f275fd0e12d/VT_REVIEWDESK_README.md) | 2026-11-24 기준 1.3.0 소스 사본 (현재 로컬 배포물과 구분) |

```
Son_3-2 (main)
├── README.md            ← 지금 읽는 문서
├── docs/                ← 주제별 상세 설명 8개
└── assets/
    ├── diagrams/        ← 시스템·전처리·모델 구조, 학습 곡선
    └── screenshots/     ← 검토 화면 3장
```

실행하려면 별도로 준비한 **VTaC 1.1 원본과 승인된 고정 B0 모델 세트**가 필요합니다. 코드만 내려받아 바로 추론까지 되는 형태는 아닙니다. 작업 브랜치의 실행기는 반드시 `-Mode FixedB0`로 엽니다 (인자 없는 기본 모드는 과거 화면).

```powershell
Set-Location 'vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB'
.\run_windows.ps1 -Mode FixedB0 -WorkspaceRoot '<작업공간>' -DataRoot '<VTaC 1.1 경로>' -Python '<python.exe>'
```

자세히: [docs/05 실행과 검토 화면](docs/05_실행과_검토화면.md)

## 9. 개발 과정

| 버전 | 시기 | 내용 |
|---|---|---|
| 1.0.0 | 2026-11 | VTaC 라벨·공식 분할 연결, 경보 직전 10초 파형 확인 |
| 1.1.0 | 2026-11 | 미학습 B0로 파형·ECG 제외 보류·검토 이력 UI를 시험한 초기 통합 초안. 학습 대기를 중지하고 보존 |
| 1.2.0 | 2026-11-17 | 독립 구현 기준판. 주석 파형 10,074개 무결성 검사, B0 실제 3-seed 학습 |
| 1.3.0 | 2026-11-23 | 시간 구간 영향·입력 조합 비교·기록 재생 추가, 배포 검사 65개 통과 |
| Test 평가 | 2026-11-24 | 고정 B0 Test 1회 평가와 연구 보고서 |
| 팀 통합 | 2026-11-25~28 | 팀원 기준 코드에서 고정 B0 검토 화면으로 단계적 전환 (PR #6~#11) |
| ModelLab 2.x | 2026-12 | 앱과 분리된 후보 모델 실험. 3-seed 우세가 7-seed에서 유지되지 않았고 새 FN이 있어 채택 보류 |

자세히: [docs/07 개발 과정](docs/07_개발_과정.md)

## 10. 팀과 협업

**건양대학교 의료IT공학과 · 3학년 2학기 설계 팀 프로젝트**
참여 학생 명단은 최종 확인 후 기재합니다.

- 기존 버전·가중치·검토 기록은 덮어쓰지 않고 새 버전 폴더로 개발합니다.
- 사람 팀원과 두 AI 팀(Claude·GPT)이 아이디어와 근거를 서로 평가합니다. GPT가 코드 작성, Claude가 최종 검토·승인을 맡고, 범위·공개 여부 같은 큰 결정은 사용자(손현빈)가 내립니다.
- 모델 개선 코드는 기준 모델 대비 train/val 개선이 측정·기록되고 교차 검토를 통과한 뒤에만 GitHub에 올립니다.

자세히: [docs/08 팀과 협업](docs/08_팀과_협업.md)

## 11. 참고 자료와 출처

- VTaC 1.1 데이터셋: https://physionet.org/content/vtac/1.1/ · DOI [10.13026/jg2e-tf67](https://doi.org/10.13026/jg2e-tf67) · [라이선스 CC BY-SA 4.0](https://physionet.org/content/vtac/view-license/1.1/)
- 화면·그림 출처와 표시 조건: [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md)

---

<div align="center">
<sub>건양대학교 의료IT공학과 · 3학년 2학기 설계 · VT 알람 ReviewDesk</sub>
</div>
