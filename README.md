<div align="center">

<img src="assets/banner.svg" alt="VT Alarm ReviewDesk" width="100%">

# 🫀 VT 알람 ReviewDesk

**경보를 다시 보고, 입력을 비교하고, 검토 근거를 남깁니다.**

중환자실 심실빈맥(VT) 경보의 ECG·PPG 파형과 고정 AI 모델의 반응을 함께 살펴보는 **사후 검토 시제품**

*A post-hoc review prototype that links ICU VT-alarm waveforms (ECG·PPG), a fixed CNN's input-dependent responses, and the reviewer's reasoning in one reproducible record.* → [English summary](README.en.md)

![Project](https://img.shields.io/badge/Project-의료IT%20설계-0969da?style=flat-square)
![App](https://img.shields.io/badge/Local%20App-1.3.0-1f6feb?style=flat-square)
![Model](https://img.shields.io/badge/Model-B0%20seed2027-6e40c9?style=flat-square)
![Data](https://img.shields.io/badge/Data-VTaC%201.1-8250df?style=flat-square)

![Integrity](https://img.shields.io/badge/파형%20무결성-10%2C074%20파일%20SHA256-2ea043?style=flat-square)
[![CI](https://github.com/sonhyeonbin03/Son_3-2/actions/workflows/ci.yml/badge.svg)](https://github.com/sonhyeonbin03/Son_3-2/actions/workflows/ci.yml)
![Repro](https://img.shields.io/badge/클론%20후%20재현-val%200.8887-2ea043?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11–3.13-3776ab?style=flat-square)
![License](https://img.shields.io/badge/코드-MIT-blue?style=flat-square)
![License](https://img.shields.io/badge/문서·그림·가중치-CC%20BY--SA%204.0-lightgrey?style=flat-square)

[**왜 필요한가**](#1-왜-필요한가) · [**무엇이 다른가**](#2-무엇이-다른가) · [**기능**](#3-주요-기능) · [**결과**](#7-결과) · [**검증**](#8-검증과-재현성) · [**개발 이야기**](#9-개발-이야기) · [**팀**](#10-팀과-협업) · [**FAQ**](#11-faq와-용어)

<img src="assets/screenshots/waveform-replay-0060de_0560.gif" alt="경보 직전 10초 ECG II·ECG V·PPG 파형 애니메이션" width="800">

<sub>검증(val) 경보 <code>0060de_0560</code>의 모델 입력 구간(경보 기준 −10~0초). VTaC 1.1 원본에 표시용 대역통과 필터만 적용해 그린 애니메이션이며, 앱 화면 녹화나 모델 출력이 아닙니다. −6~−4초 부근에 넓은 QRS 연속 박동이 보입니다.</sub>

</div>

---

## ⚡ 1분 재현: 클론만으로 실제 모델 점수 확인

원자료 전체나 별도 파일 없이, 이 저장소에 포함된 **고정 B0 가중치(seed 2027)** 와 **검증(val) 경보 `0060de_0560` 원본 1건**으로 앱 1.3.0과 같은 계산 경로를 다시 실행합니다.

Python **3.11–3.13**에서 확인했습니다 (CI: Ubuntu 3.11·3.12·3.13, Windows 3.12).

```bash
git clone https://github.com/sonhyeonbin03/Son_3-2.git
cd Son_3-2
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python demo/run_demo.py      # 약 5초, 아래 표 출력 + 재현 검사
python demo/verify_val_metrics.py  # val 예측 495행으로 임계값 0.6511·AP·AUROC 재계산
streamlit run demo/app_demo.py  # 검토 화면 데모 (브라우저에서 입력을 빼 보며 점수 변화 확인)
python -m pytest tests       # 자동 검사 41개
```

```text
전체 입력 점수: 0.8887 → VT 경보 지지
입력 조합                점수     판정
  II+V+PLETH           0.8887  VT 경보 지지
  V+PLETH              0.5809  오경보 의심      ← ECG II를 빼면 임계값 0.6511 아래로
  ...
재현 검사: 통과 (학습·앱 검증 기록값과 절대오차 1e-5 이내)
```

- **무엇을 확인하나**: 가중치 SHA256·전처리 해시가 [`model_binding.json`](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/config/model_binding.json)과 일치해야 실행되고, 점수·게이트 가중치(2026-11-17 학습 실행의 val 기록)와 ECG II 제외 점수(2026-11-23 앱 검증 기록)가 절대오차 1e-5 안에서 같아야 통과합니다.
- **자동 실행**: [GitHub Actions](https://github.com/sonhyeonbin03/Son_3-2/actions/workflows/ci.yml)가 커밋마다 Ubuntu·Windows에서 pytest와 이 데모를 실행합니다.
- **화면 데모**: 같은 계산 코어로 만든 간소화 화면입니다. 왼쪽에서 입력을 빼면 점수·판정이 바뀌고, 오른쪽 파형 위에 시간 구간 영향이 칠해집니다. 경보 목록·검토 기록 저장이 있는 전체 앱은 VTaC 원본이 필요합니다.

<img src="assets/screenshots/demo-app-0060de_0560.png" alt="클론 데모 화면: 전체 입력 점수 0.8887, 입력 조합 표, ECG II·ECG V·PPG 파형 위 시간 구간 영향" width="100%">

- **임계값·지표 근거**: [`results/b0_seed2027_val/`](results/b0_seed2027_val/)의 val 예측 495행과 학습 코드의 임계값 함수로 **임계값 0.6511, val AP 0.8742, AUROC 0.9501, 혼동행렬 118/22/28/324**를 다시 계산해 기록값과 대조합니다.
- **학습 코드**: 이 가중치를 만든 학습 코드 1.2.0도 들어 있습니다 ([`train_b0.py`](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/train_b0.py), [`vt_review/training.py`](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/vt_review/training.py)). 전체 학습은 VTaC 원본이 필요하고, 학습 루프·임계값 규칙은 합성 데이터로 CI에서 검사합니다.
- **범위**: 사례 1건의 동작 재현이며 성능 재현이 아닙니다. Test 파형은 포함하지 않습니다. 자세히: [demo/README.md](demo/README.md)

## 0. 30초 요약

<img src="assets/diagrams/how-it-works.png" alt="ReviewDesk 한눈에 보기: 경보 → 10초 세 신호 → 입력을 바꿔 점수 비교 → 판단과 근거 저장" width="100%">

<table>
<tr>
<td width="33%" valign="top">

### 🔍 무엇을
저장된 VT 경보 한 건의 **경보 직전 10초 ECG II·ECG V·PPG**를 보여 주고, 고정 CNN(B0)의 점수와 판단 보류 사유를 함께 표시합니다.

</td>
<td width="33%" valign="top">

### ⚙️ 어떻게
입력 채널을 빼거나(8개 조합) **시간 구간을 기준값으로 바꿨을 때** 같은 모델의 점수가 어떻게 달라지는지 비교하고, 기록 파형을 재생합니다.

</td>
<td width="33%" valign="top">

### 🗂️ 남기는 것
검토자의 판단·근거를 **당시 입력 조합·모델·설정 해시**와 함께 SQLite에 저장하고 JSON으로 내보냅니다. 나중에 같은 조건으로 다시 엽니다.

</td>
</tr>
</table>

| | |
|---|---|
| **현재 버전** | 로컬 앱 1.3.0 · 모델 학습 코드 1.2.0의 B0 단일 모델(seed 2027) · 데이터 VTaC 1.1 |
| **소속** | 건양대학교 의료IT공학과 · 3학년 2학기 설계 팀 프로젝트 (손현빈 · 홍성우 · 조민수) |
| **핵심 수치** | 주석 경보 5,037건 · 모델 5,978 파라미터 · 2026-11-24 고정 B0 Test 주 결과 AUROC 0.9289 / 민감도 78.83% ([조건](#7-결과)) |

> 📖 **처음 읽는다면** [1장 왜 필요한가](#1-왜-필요한가) → [3장 주요 기능](#3-주요-기능) → [7장 결과](#7-결과) → [11장 FAQ](#11-faq와-용어) 순서로 보면 5분 안에 전체 흐름을 잡을 수 있어요.

> [!WARNING]
> 설계 과목을 위한 **사후 검토 시제품**입니다. 모델 점수는 보정된 임상 확률이 아니며, 구간 영향은 고정 모델의 입력 대체 반응입니다. 2026-11-24 고정 B0 Test 주 결과에서 **실제 VT 137건 중 29건을 오경보 의심으로 분류**했습니다. 진단·치료 판단이나 실시간 경보 제어, 자동 경보 해제에 사용하지 않습니다.

---

## 목차

0. [30초 요약](#0-30초-요약)
1. [왜 필요한가](#1-왜-필요한가)
2. [무엇이 다른가](#2-무엇이-다른가)
3. [주요 기능](#3-주요-기능)
4. [시스템 구조](#4-시스템-구조)
5. [데이터와 전처리](#5-데이터와-전처리)
6. [모델과 운영 정책](#6-모델과-운영-정책)
7. [결과](#7-결과)
8. [검증과 재현성](#8-검증과-재현성)
9. [개발 이야기](#9-개발-이야기)
10. [팀과 협업](#10-팀과-협업)
11. [FAQ와 용어](#11-faq와-용어)
12. [저장소 안내와 실행](#12-저장소-안내와-실행)
13. [인용·라이선스·출처](#13-인용라이선스출처)

---

## 1. 왜 필요한가

### 경보가 너무 많고, 대부분은 거짓이다

<div align="center">

<h1>88.8%</h1>

<sub>UCSF 5개 ICU에서 주석한 부정맥 경보 12,671건 중 거짓 경보의 비율 (Drew et al., 2014)</sub>

</div>

| 근거 | 내용 |
|---|---|
| UCSF 5개 ICU 관찰 연구 ([Drew et al., 2014](https://doi.org/10.1371/journal.pone.0110274)) | 성인 461명, 31일 동안 생체 모니터 경보 **2,558,760건**. 주석한 부정맥 경보 12,671건 중 **88.8%가 거짓 경보** |
| PhysioNet/CinC Challenge 2015 ([Clifford et al., 2015](https://physionet.org/content/challenge-2015/1.0.0/)) | 국제 공개 챌린지 주제가 "ICU 거짓 부정맥 경보 줄이기". VT를 포함한 5종 부정맥 경보를 대상으로 함 |
| VTaC 데이터셋 ([Lehman et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7a53bf4e02022aad32a4019d41b3b476-Abstract.html)) | 침상 모니터가 울린 VT 경보 5,000건 이상을 전문가가 참/거짓으로 판독해 공개한 벤치마크 |

거짓 경보가 반복되면 의료진의 **경보 피로(alarm fatigue)** 로 이어지고, 진짜 경보에 대한 반응이 늦어질 수 있습니다.

### 진짜 경보와 거짓 경보, 파형으로 보기

<img src="assets/diagrams/alarm-examples.png" alt="공식 TRUE 경보, 공식 FALSE 경보, 공식 FALSE이면서 V·PPG 사용 불가인 경보의 10초 파형 비교" width="100%">

TRUE·FALSE는 VTaC 전문가 판독의 공식 라벨이고, 아래 설명은 표시용 필터를 거친 파형에서 **눈으로 관찰한 모습**입니다. 라벨의 원인을 확정하는 판독이 아닙니다.

- ① 공식 TRUE: ECG 두 유도에서 넓은 QRS가 연속되고, 그 뒤 PPG 파형의 진폭이 작아지는 모습이 보입니다.
- ② 공식 FALSE: ECG가 크게 흔들리는 구간이 있지만 PPG 파형은 규칙적으로 이어집니다. 잡음이 원인일 수 있지만 확정한 것은 아닙니다.
- ③ 공식 FALSE: ECG V와 PPG를 쓸 수 없는 경보입니다. 앱은 이런 채널을 가용성 마스크로 구분합니다.

규칙적인 PPG가 VT를 배제한다는 일반 규칙은 아닙니다. 다만 한 신호만 보면 놓치는 정보가 있어서, **여러 신호를 함께, 그리고 신호가 빠졌을 때의 변화를** 볼 수 있게 만들었습니다.

### AI 점수 하나로는 부족하다

경보를 다시 검토할 때 AI가 "0.89"라는 점수만 보여 주면 검토자는 이런 질문에 답할 수 없습니다.

- 이 점수는 **어느 신호**(ECG II, ECG V, PPG)에 기대고 있는가?
- 신호 **일부 구간**에 잡음이 있으면 점수가 얼마나 흔들리는가?
- 나는 **무엇을 근거로** 판단했고, 그때 모델과 입력은 어떤 상태였는가?

<details>
<summary><b>💡 VT·ECG·PPG가 처음이라면 (펼치기)</b></summary>

| 용어 | 쉬운 설명 |
|---|---|
| **VT (심실빈맥)** | 심장 아래쪽(심실)이 비정상적으로 빠르게 뛰는 위험한 부정맥. ECG에서 넓고 빠른 QRS 파형이 연속으로 나타남 |
| **ECG II, ECG V** | 심장의 전기 활동을 서로 다른 방향에서 본 두 유도(lead) |
| **PPG** | 손끝 등에서 빛으로 잰 말초 맥파. 실제로 피가 뿜어져 나가는지 간접적으로 보여 줌 |
| **거짓 경보** | 실제 VT가 아닌데 발생한 VT 경보. 전극 문제나 움직임 잡음이 흔한 예 |

ECG가 VT처럼 보여도 PPG 맥파가 규칙적으로 유지되면 잡음일 가능성을 의심해 볼 수 있습니다. 그래서 **여러 신호를 함께 보는 것**이 검토에 중요합니다.

</details>

**목표:** 경보 파형 · 모델 반응 · 사람의 검토 근거를 **한 화면과 하나의 이력**으로 연결합니다.

자세히: [docs/01 프로젝트 개요](docs/01_프로젝트_개요.md)

---

## 2. 무엇이 다른가

경보 파형 조회, 다중 신호 분석, 검토 기록은 **이미 상용 제품과 연구 도구에 있습니다.** 그래서 우리는 그 기능 자체를 새롭다고 주장하지 않습니다.

| 대상 | 중심 기능 | 우리 프로젝트의 초점 |
|---|---|---|
| **PhysioTag** (가장 가까운 공개 도구) | VT 경보 직전 10초 다중 파형을 보고 참·거짓·불확실을 협업 주석 | 같은 흐름 위에 **고정 CNN의 입력 제외 전후 반응**과 재실행 조건을 연결 |
| **VTaC 원 논문 공식 코드** | 데이터·여러 학습 방법의 실험 코드 | 실험 산출물을 **실제 경보 검토·이력 흐름**에 연결 |
| 상용 중앙감시 (Philips PIC iX, GE Carescape, Mindray BeneVision, MEDIANA, Bionet) | 실시간 감시, 경보 파형 저장·출력, 다중 파라미터 경보 알고리즘 | 실시간 감시가 아니라 **공개 데이터의 재현 가능한 사후 검토 연구 도구** |

**우리가 잇는 흐름**

```mermaid
flowchart LR
    A["원본 입력<br/>3채널 10초"] --> B["기술적 상태<br/>결손·평탄·가용성"]
    B --> C["고정 모델 점수<br/>B0 · 해시 고정"]
    C --> D["입력 제외·구간 대체<br/>시 점수 변화"]
    D --> E["검토자 의견<br/>판단·근거"]
    E --> F["당시 조건 재열람<br/>JSON 내보내기"]
```

> 이 결합의 사용성·연구 효용은 아직 사람 대상 평가로 입증하지 않았습니다. "세계 최초", "기존 제품보다 정확" 같은 표현을 쓰지 않습니다.

자세히: [docs/10 선행 연구와 차별성](docs/10_선행연구와_차별성.md)

---

## 3. 주요 기능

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

### 실제 앱 화면으로 보기

<img src="assets/screenshots/app-demo-0060de_0560.gif" alt="ReviewDesk 1.3.0 실제 화면 캡처를 편집한 시연 GIF: 전체 입력 점수 0.8887, 입력 조합 표에서 ECG II 제외 0.5809, 사전 기록 구간 -10초에서 0초까지 탐색" width="820">

<sub>**실제 앱 1.3.0 화면 캡처를 이어 붙인 시연 편집본이며, 연속 화면 녹화가 아닙니다.** 검증(val) 경보 `0060de_0560` 한 건만 보여 줍니다. 순서는 ① 전체 입력 점수 0.8887(VT 경보 지지) → ② 이미 계산된 입력 조합 표(ECG II 제외 0.5809, 오경보 의심) → ③ 경보 전 −10초~0초 구간을 1초씩 탐색한 캡처입니다. 커서를 옮겨도 AI 결과는 전체 10초에 대한 고정 분석이며, 재생 속도·반응 시간이나 임상 효과를 보여 주는 자료가 아닙니다. 위아래 띠의 설명 글은 편집 때 덧붙였습니다. 제작 조건: [assets/screenshots/app-demo-0060de_0560.manifest.json](assets/screenshots/app-demo-0060de_0560.manifest.json)</sub>

### ① 시간 구간 영향

<img src="assets/diagrams/occlusion-concept.png" alt="시간 구간 영향 계산 원리: 1초 구간을 기준값으로 바꿔 점수 차이를 구함" width="820">

<sub>개념 그림입니다. 이해를 돕기 위해 표시용 파형에 그렸고, 실제 앱은 정규화·clip을 거친 모델 입력에서 구간을 바꿉니다.</sub>

<img src="assets/screenshots/ui-time-influence.png" alt="ReviewDesk 시간 구간 영향 화면" width="820">

<sub>검증 경보 0060de_0560, 입력 조합 V+PPG(II 제외). 주황은 원래 구간이 VT 점수를 높이는 방향, 파랑은 낮추는 방향입니다. 한 사례의 모델 반응이며 의학적 원인 부위가 아닙니다.</sub>

### ② 입력 조합 비교 — "모델이 어느 신호에 기대고 있나?"

<img src="assets/diagrams/input-exclusion-example.png" alt="입력 제외에 따른 모델 결과 변화" width="720">

같은 경보에서 전체 입력 점수는 **0.8887 (VT 경보 지지)** 이지만, ECG II를 빼면 **0.5809 (오경보 의심)** 으로 임계값(0.6511)을 넘나듭니다. 검토자는 이 판단이 ECG II에 크게 기대고 있다는 것을 직접 볼 수 있습니다.

| 입력 조합 비교 (8개 조합 전체) | 기록 재생 (정지 전체 보기) |
|---|---|
| <img src="assets/screenshots/ui-input-combinations.png" alt="입력 조합 비교 화면" width="400"> | <img src="assets/screenshots/ui-replay.png" alt="기록 재생 화면" width="400"> |

<details>
<summary><b>⌨️ 기록 재생 조작법 (펼치기)</b></summary>

| 조작 | 동작 |
|---|---|
| Space | 재생 / 일시정지 |
| ← → | 시간 이동 |
| Shift + ← → | 큰 폭 이동 |
| Home / End | 처음 / 끝 |
| 배속 | 0.25 · 0.5 · 1 · 2 · 4배 |
| 확대 | 1 · 2 · 5초 창 |

오른쪽 AI 결과는 전체 10초의 고정 분석이며, 커서 시점의 실시간 판단이 아닙니다. 양방향 필터를 쓰기 때문에 재생은 "사전 분석한 기록의 재생"입니다.

</details>

자세히: [docs/05 실행과 검토 화면](docs/05_실행과_검토화면.md)

---

## 4. 시스템 구조

<img src="assets/diagrams/system-architecture.png" alt="시스템 아키텍처" width="820">

| 구성 | 기술 | 역할 |
|---|---|---|
| 데이터 읽기 | Python · WFDB | VTaC 1.1 원본·공식 라벨·분할 연결 |
| 고정 전처리 | NumPy · SciPy | 경보 직전 10초 추출, 필터·정규화, 채널 가용성 마스크 |
| 고정 B0 CNN | PyTorch | 명시적 `model_binding.json`으로 가중치·전처리 해시를 검사한 뒤 점수 계산 (최신 실행 자동 선택 없음) |
| ReviewService | Python | 입력 조합 비교, 시간 구간 대체, 재현 정보 생성 |
| 화면 | Streamlit · Plotly · JavaScript Canvas | 파형·행렬·점수, 로컬 재생(외부 CDN 없음) |
| 저장 | SQLite · JSON | 버전 전용 DB, 추가 방식의 계산·의견 이력, JSON 내보내기 |

자세히: [docs/03 시스템 구조](docs/03_시스템_구조.md)

---

## 5. 데이터와 전처리

| 항목 | 내용 |
|---|---|
| 데이터셋 | [VTaC 1.1](https://physionet.org/content/vtac/1.1/) (PhysioNet, CC BY-SA 4.0) |
| 규모 | 주석된 경보 5,037건 · 기록(record) 2,260개 · 주석 파형 파일 10,074개 |
| 공식 분할 | 경보 수 train 4,060 / val 495 / test 482 (분할 단위는 record, 분할 간 record 중복 0) |
| 입력 | 경보 직전 `[290, 300)`초 = 경보 기준 −10~0초, 250 Hz, 채널당 2,500샘플, `[3, 2500]` |
| ECG II·V | mV 단위 통일, 0.5–40 Hz 필터, train 평균·표준편차 표준화 |
| PPG | 0.5–8 Hz 필터, 구간별 중앙값·MAD 정규화 (MAD 부족 시 표준편차) |
| 최종 입력 | ECG·PPG 모두 `[-10, 10]`으로 제한, 사용 불가 채널은 0으로 채움 |
| 마스크 | 채널 사용 가능 1 / 불가 0, ECG 부재 시 판단 보류 |

<img src="assets/diagrams/data-split.png" alt="train·val·test 집합별 실제 VT와 거짓 경보 비율" width="720">

<img src="assets/diagrams/preprocessing-flow.png" alt="전처리 흐름" width="720">

record 수는 환자 수가 아니며, 공식 분할을 환자 독립 검증으로 부르지 않습니다. 자세히: [docs/02 데이터와 전처리](docs/02_데이터와_전처리.md)

---

## 6. 모델과 운영 정책

<img src="assets/diagrams/model-architecture.png" alt="모델 구조" width="720">

- **ReviewFusionCNN B0** (5,978개 파라미터): ECG II·V가 공유하는 ECG 인코더, 별도 PPG 인코더, 가용 채널만 softmax로 섞는 마스크 게이트 융합, FC 24→16→1 + sigmoid.
- **현재 앱 모델**: 학습 코드 1.2.0의 **seed 2027 단일 모델**(best epoch 18). val F1 기준 임계값 **0.6511**로 고정. 앙상블이 아닙니다.
- **학습 설정**: 3개 seed, 최대 20 epoch, patience 5, batch 64, AdamW(lr 0.001, weight decay 0.0001), 가중 BCE, val AP로 epoch 선택. head dropout 0.25와 입력 채널 제외 증강 0.15는 서로 다른 설정입니다.
- **품질 입력**: B0는 품질 값 q=1 상수를 사용합니다. 학습된 신호 품질 지표가 아닙니다.

<img src="assets/diagrams/training-curve-seed2027.png" alt="seed 2027 학습 곡선" width="720">

<sub>seed 2027 학습 기록: train 손실, val 손실·AUROC·AP. val AP가 가장 높은 epoch 18을 저장했습니다.</sub>

<details>
<summary><b>📇 모델 카드 요약 (펼치기)</b></summary>

| 항목 | 내용 |
|---|---|
| 용도 | 공개 VTaC 경보의 **사후 검토 연구·교육** |
| 용도 밖 | 실시간 경보 제어, 자동 경보 해제, 진단·치료 결정, 다른 병원·장비 데이터에 그대로 적용 |
| 학습 데이터 | VTaC 1.1 train (ECG 조건을 충족한 4,010건) |
| 선택 기준 | val AP (epoch·seed), val F1 (임계값) |
| 평가 | 2026-11-24 고정 B0 평가 배치의 주 모델 결과 (아래 결과) |
| 알려진 한계 | 실제 VT 29건을 오경보 의심으로 분류, 품질 인식 미학습(q=1), 환자 독립·외부 검증 없음 |
| 윤리·주의 | 점수는 보정된 확률이 아님. 공식 라벨·AI 결과·사람 의견을 서로 덮어쓰지 않고 분리 저장 |

전체: [docs/09 모델 카드](docs/09_모델카드.md)

</details>

자세히: [docs/04 모델과 운영 정책](docs/04_모델과_운영정책.md)

---

## 7. 결과

### 2026-11-24 고정 B0 평가 배치의 주 모델 결과

val로 고른 seed 2027 · epoch 18 · 임계값 0.6511을 고정한 뒤 평가한 결과입니다. 이 결과를 보고 seed나 임계값을 바꾸지 않았습니다.

<img src="assets/diagrams/test-summary.png" alt="고정 B0 Test 지표 막대그래프와 공식 라벨 대 모델 판정 표" width="100%">

<details>
<summary><b>표로 보기</b></summary>

<div align="center">

| AUROC | AP | 민감도 | 특이도 | 정밀도 | F1 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.9289** | **0.8388** | **78.83%** | **89.77%** | **75.52%** | **0.7714** |

</div>

| 공식 라벨 ＼ 모델 판정 | VT 경보 지지 | 오경보 의심 | 판단 보류 |
|---|---:|---:|---:|
| **실제 VT** (137) | ✅ 108 | ⚠️ **29** | 0 |
| **거짓 경보** (345) | 35 | ✅ 307 | 3 |

</details>

- 공식 Test 482건 중 479건에 점수를 냈고, ECG가 없는 3건은 판단을 보류했습니다(모두 실제 거짓 경보). 이진 지표는 점수가 나온 479건 기준입니다.
- **실제 VT 29건(약 21%)을 오경보 의심으로 분류**했습니다. 이 점수를 자동 경보 해제 근거로 쓸 수 없습니다.
- 이 값은 2026-11-24의 **역사적 결과**입니다. 이후 12-03 ModelLab에서 같은 Test를 재평가한 이력이 있어, 이 Test 집합은 미열람 최종 평가로 취급하지 않습니다.

<!-- Test ROC/PR 곡선과 판정 분포 그림 자리.
     D-003에 따라 사용자 명시 승인 후에만 추가합니다. 새 Test 계산이나 그림 생성은 하지 않습니다. -->

### 앱 동작 검증 (val)

| 항목 | 결과 |
|---|---|
| val 공식 495건 | 492건 점수, 3건 ECG 부재 보류 |
| 1.2.0과 비교 | 판정 **전부 일치** |
| 회귀 검사 | 저장 보호 12 · UI 10 · 선택 이벤트 5, 총 27개 통과 (로컬 기록) |
| 배포 검사 | ZIP 독립 검사 65개 통과 (2026-11-24, 로컬 기록) |
| **저장소 자동 검사** | **pytest 41개, 커밋마다 CI(Ubuntu·Windows, Python 3.11–3.13)** — 위 세 줄은 VTaC 전체가 필요한 로컬 검사라 저장소에서 다시 돌릴 수 없고, 저장소에서 확인 가능한 것은 이 줄입니다 |

### 후보 모델 실험 (ModelLab 2.x, 2026-12)

현재 앱과 분리된 공간에서 train/val만으로 후보 설정을 비교했습니다. 3-seed에서 보인 우세가 7개 seed 확률 평균 앙상블에서는 유지되지 않았고(val AP E1 0.91396, E3 0.91274), 기존 B0가 맞힌 실제 VT를 새로 놓치는 사례가 있어 **자동 채택을 보류**했습니다. 미리 정한 규칙은 "새 FN이 하나라도 생기면 자동 채택을 보류하고, 사례 목록을 두 팀이 검토한 뒤 사용자에게 올린다"입니다. 현재 앱의 고정 B0는 유지합니다.

자세히: [docs/06 평가와 한계](docs/06_평가와_한계.md)

---

## 8. 검증과 재현성

"동작한다"고 말하기 전에 무엇을 확인했는지 기록합니다.

| 검증 | 시기 | 내용 | 결과 | 뜻하지 않는 것 |
|---|---|---|---|---|
| 원본 무결성 | 11-17 | 주석 파형 `.hea`·`.dat` 10,074개 SHA256, 경보 5,037개 구조 | 전량 일치 | 오늘 다시 전량 검사했다는 뜻은 아님 |
| 분할 누수 | 11-17 | 공식 train/val/test 사이 record 중복 | 0건 | 환자 독립 분할 |
| 모델 고정 | 11-17~ | 가중치 SHA256 `8c02f2f2…f96e6d3`, 전처리 해시 `fc91aa3e…da40b6a` | 불일치 시 실행 거부 | 모델 성능 |
| 앱 회귀 | 11-20~23 | 1.3.0 vs 1.2.0, val 495건 판정 | 전부 일치 | 정답률 100% (버전 간 동작 비교일 뿐) |
| UI·저장 | 11-20~23 | 저장 보호·UI·선택 이벤트 자동 검사 | 27개 통과 | 사용성 평가 |
| 배포 | 11-23 ZIP 생성, 11-24 검사 | 배포 ZIP 독립 실물 검사 | 65개 통과 | 임상 유효성 |
| 브라우저 | 11-20~23 | 데스크톱·모바일에서 조합 선택, 조건 복원, 재생 조작 | 확인 | 사람 대상 사용성 평가 (미실시) |

**재현을 위한 설계**

- 계산 기록마다 선택 조합, 전 조합 결과, 영향 지도, 가림 설정, 모델·전처리·원본 파일·입력 배열 해시, 화면 코드 해시를 함께 저장합니다.
- 최신 학습 결과를 자동으로 고르지 않고, `model_binding.json`에 적힌 모델만 엽니다.
- 기존 버전·가중치·검토 DB·보고서는 덮어쓰지 않고 새 버전 폴더로 이어 갑니다.
- Test는 학습·선택에 쓰지 않으며, Test 예측·파형 열람과 새 계산은 사용자 승인이 필요합니다.

---

## 9. 개발 이야기

### 타임라인

```mermaid
timeline
    title 11월 상반기 · 기반 만들기
    1.2.0 이전 : 1.0.0 라벨·분할 연결 : 1.1.0 초기 초안
    11-17 : 1.2.0 독립 구현 : 파형 무결성 검사 : B0 3-seed 학습
    11-18~19 : 피드백 4건 평가
```

```mermaid
timeline
    title 11월 하반기~12월 · 기능 확장과 검증
    11-23 : 1.3.0 구현 승인 : 배포 ZIP 생성
    11-24 : 독립 ZIP 검사 65개 : 고정 B0 Test 평가 : 세 연구 비교
    11-25~28 : 팀 코드 통합 PR #6~#11
    12월 : ModelLab 2.x : 자동 채택 보류 : 발표 판넬
```

### 피드백 4건이 기능이 되기까지

1.2.0 시연 뒤 받은 피드백을 그대로 만들지 않고, 각각의 **가치와 오해 위험**을 먼저 평가했습니다.

| 피드백 | 평가에서 짚은 위험 | 결과 |
|---|---|---|
| ① 시간 구간별 영향 시각화 | 색을 의학적 원인 부위로 오해할 수 있음 | 고정 모델의 **구간 대체 실험**(Δscore)으로 구현하고, "원인 부위가 아님"을 화면에 명시 |
| ② 모든 유효 신호 조합 비교 | 같은 모델의 6개 결과를 독립 투표·신뢰도로 오해할 수 있음 | 포함 행렬 + 점수 막대 + 임계값 선으로 **입력 민감도**로만 표시 |
| ③ 사전 기록을 모니터처럼 재생 | 재생 화면을 실시간 판단으로 오해할 수 있음 | 하나의 시간 시계로 세 채널 재생, AI 결과는 **전체 10초 분석**임을 분리 표시 |
| ④ 의료진 의견을 학습에 연결 | 의견 수가 늘면 성능이 자동으로 좋아진다는 착각, 분할 누수 | 1.3.0 범위에서 제외. **저장·라벨 확정·학습·모델 선택을 분리**한다는 설계 원칙만 정하고 후속 과제로 남김 |

자세히: [docs/11 피드백과 반영](docs/11_피드백과_반영.md) · [docs/07 개발 과정](docs/07_개발_과정.md)

<details>
<summary><b>📦 버전별 상세 (펼치기)</b></summary>

| 버전 | 시기 | 내용 |
|---|---|---|
| 1.0.0 | 2026-11 | VTaC 라벨·공식 분할 연결, 경보 직전 10초 파형 확인 |
| 1.1.0 | 2026-11 | 미학습 B0로 파형·ECG 제외 보류·검토 이력 UI를 시험한 초기 통합 초안. 학습 대기를 중지하고 보존 |
| 1.2.0 | 2026-11-17 | 독립 구현 기준판. 주석 파형 10,074개 무결성 검사, B0 실제 3-seed 학습 |
| 1.3.0 | 2026-11-23 | 시간 구간 영향·입력 조합 비교·기록 재생 추가, 구현 승인·배포 ZIP 생성 (독립 ZIP 검사 65개는 11-24 완료) |
| Test 평가 | 2026-11-24 | 고정 B0 평가 배치(주 모델 결과)와 연구 보고서 |
| 팀 통합 | 2026-11-25~28 | 팀원 기준 코드에서 고정 B0 검토 화면으로 단계적 전환 (PR #6~#11) |
| ModelLab 2.x | 2026-12 | 앱과 분리된 후보 모델 실험. 3-seed 우세가 7개 seed 확률 평균 앙상블에서 유지되지 않았고 새 FN이 있어 자동 채택 보류 |

전체 변경 기록: [CHANGELOG.md](CHANGELOG.md)

</details>

---

## 10. 팀과 협업

**건양대학교 의료IT공학과 · 3학년 2학기 설계 팀 프로젝트**

<table>
<tr>
<td align="center" width="33%"><a href="https://github.com/sonhyeonbin03"><img src="https://github.com/sonhyeonbin03.png?size=120" width="96" alt="손현빈"/><br/><b>손현빈</b></a><br/><sub>@sonhyeonbin03</sub></td>
<td align="center" width="33%"><a href="https://github.com/ghdtjddn0304-sketch"><img src="https://github.com/ghdtjddn0304-sketch.png?size=120" width="96" alt="홍성우"/><br/><b>홍성우</b></a><br/><sub>@ghdtjddn0304-sketch</sub></td>
<td align="center" width="33%"><a href="https://github.com/minsiiiu"><img src="https://github.com/minsiiiu.png?size=120" width="96" alt="조민수"/><br/><b>조민수</b></a><br/><sub>@minsiiiu</sub></td>
</tr>
<tr>
<td valign="top"><b>코드 통합</b>: 메타데이터, 고정 B0 연결, 최종 통합 (<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/9">#9</a>, <a href="https://github.com/sonhyeonbin03/Son_3-2/pull/11">#11</a>)<br/><b>연구</b>: 작은 B0 모델의 입력 조합·시간 반응을 검토 화면과 이력으로 연결</td>
<td valign="top"><b>코드 통합</b>: 기존 화면과 새 화면의 실행 경로 분리 (<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/8">#8</a>, <a href="https://github.com/sonhyeonbin03/Son_3-2/pull/10">#10</a>)<br/><b>연구</b>: 같은 조건에서 품질 입력(q)만 달리한 B0/B1 통제 실험, 같은 coverage에서 보류 정책의 추가 가치 검증</td>
<td valign="top"><b>코드 통합</b>: 팀 기준 연구 코드 제공(<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/6">#6</a>의 출발점), 검토 DB 오류 경계·보호 (<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/7">#7</a>)<br/><b>연구</b>: Train 내부 보정 집합으로 정한 정책에서, 채널 제거·경계 근접도로 기존 FN을 추가 검토 후보로 표시하고 검토 부담을 보고</td>
</tr>
<tr>
<td valign="top"><b>담당 산출물</b>: 요구사항 분석서 · 상세 설계서 · 통합시험 결과서 · 개발 완료 보고서 · 주제 제안서 · 로고 선정서<br/><b>공개판</b>: README·docs·데모·CI·학습 코드 (<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/16">#16</a>~<a href="https://github.com/sonhyeonbin03/Son_3-2/pull/20">#20</a>)</td>
<td valign="top"><b>담당 산출물</b>: 개발 계획서 · 요구사항 심사서 · 기본 설계서 · 형상관리 계획서 · 소스코드 문서 관리서 · 회의록 7건</td>
<td valign="top"><b>담당 산출물</b>: 위험관리 계획서 · 품질관리 계획서 · 단위시험 계획서 · 단위시험 결과서 · 통합시험 계획서</td>
</tr>
</table>

**main에 남은 코드 커밋** (병합 이력 그대로 보존, [기여자 그래프](https://github.com/sonhyeonbin03/Son_3-2/graphs/contributors)):

| 팀원 | 대표 커밋 | 내용 |
|---|---|---|
| 손현빈 | [`f06f9d6`](https://github.com/sonhyeonbin03/Son_3-2/commit/f06f9d6) · [`90452f8`](https://github.com/sonhyeonbin03/Son_3-2/commit/90452f8) · [`042a63f`](https://github.com/sonhyeonbin03/Son_3-2/commit/042a63f) | 개발 검토 화면을 고정 B0에 연결, train/val 메타데이터 입력, 팀 B0 검토 흐름 완성 |
| 홍성우 | [`49589ab`](https://github.com/sonhyeonbin03/Son_3-2/commit/49589ab) · [`df2192e`](https://github.com/sonhyeonbin03/Son_3-2/commit/df2192e) | ReviewDesk 진입점 도입, 기존·고정 B0 실행기 경로 분리 |
| 조민수 | [`c9da910`](https://github.com/sonhyeonbin03/Son_3-2/commit/c9da910) · [`b1acecd`](https://github.com/sonhyeonbin03/Son_3-2/commit/b1acecd) · [`0c21837`](https://github.com/sonhyeonbin03/Son_3-2/commit/0c21837) · [`0aa6eee`](https://github.com/sonhyeonbin03/Son_3-2/commit/0aa6eee) · [`13177b2`](https://github.com/sonhyeonbin03/Son_3-2/commit/13177b2) | 검토 DB 소유권·입력 보호, 판단 선택 필수화, 기록 범위 고정, SQLite 사이드카 거부 |

이 커밋들이 만든 동작(예: 판단 없이 '검토 완료' 저장 거부, DB 경로 보호)은 [`tests/`](tests/test_fixed_b0.py)에서 자동 검사합니다.

같은 VTaC 데이터를 쓰지만 세 사람은 **서로 다른 연구 질문**을 다뤘고, 2026-11-24에 세 연구를 비교 분석했습니다. 서로 다른 모델·평가 단위라 하나의 순위로 줄 세우지 않습니다.

**설계 산출물**: 소프트웨어 설계 과목 산출물 14종(개발 계획서 · 요구사항 분석·심사서 · 위험·품질·형상관리 계획서 · 기본·상세 설계서 · 소스코드 문서 관리서 · 단위·통합 시험 계획·결과서 · 개발 완료 보고서)과 주제 제안서·로고 선정서를 [`산출물/`](산출물/README.md) 폴더에 단계별로 올렸습니다(한글 HWPX, 문서별 담당은 위 표). 회의록 7건(2026.09.08~12.08)은 [`산출물/08_회의록`](산출물/08_회의록/README.md)에 있습니다.

**커밋 작성자에 대하여**: 기여자 목록의 `claude` 계정 커밋은 손현빈의 요청으로 AI 도구(Claude)가 작성한 문서·CI·데모 정리 작업이며, 범위와 병합 결정은 사용자가 했습니다. 팀원의 코드 기여는 위 커밋 표, 문서 기여는 담당 산출물로 확인할 수 있습니다.

### 사람 3명 + AI 2팀이 일하는 방식

```mermaid
flowchart LR
    U["사용자·팀원<br/>범위·공개 여부 결정"] --> G["GPT 팀<br/>코드 작성·실험 실행"]
    U --> C["Claude 팀<br/>최종 검토·승인·확장 설계"]
    G -- "인수인계 문서" --> C
    C -- "검토 의견·승인" --> G
    C --> R["결정 기록<br/>작업 보드"]
    G --> R
```

- 핵심 과제는 두 AI 팀이 **각자 첫 안을 먼저 쓰고**, 서로의 안을 수용·부분 수용·반론으로 평가해 합칩니다.
- 범위·운영 정책·공개 여부 같은 큰 결정은 사용자(손현빈)가 내리고 **결정 기록**으로 남깁니다.
- 모델 개선 코드는 기준 모델 대비 train/val 개선이 측정·기록되고 교차 검토를 통과한 뒤에만 GitHub에 올립니다.
- 기존 버전·가중치·검토 기록은 덮어쓰지 않고 새 버전 폴더로 개발합니다.

자세히: [docs/08 팀과 협업](docs/08_팀과_협업.md)

---

## 11. FAQ와 용어

<details>
<summary><b>Q. 이 도구가 거짓 경보를 자동으로 꺼 주나요?</b></summary>

아니요. 사후 검토 도구입니다. 고정 Test에서 실제 VT 29건을 오경보 의심으로 분류했기 때문에 자동 해제에 쓰면 위험합니다.

</details>

<details>
<summary><b>Q. 점수 0.89는 "VT일 확률 89%"인가요?</b></summary>

아니요. 보정(calibration)하지 않은 모델 출력입니다. 점수가 고정 임계값(0.6511094570159912, 표시는 0.6511) **이상**이면 "VT 경보 지지", 작으면 "오경보 의심"으로 표시할 뿐입니다.

</details>

<details>
<summary><b>Q. 시간 영향 지도의 주황 구간이 VT가 시작된 곳인가요?</b></summary>

아니요. 그 구간을 기준값으로 바꿨을 때 **이 모델의 점수가 얼마나 변했는지**입니다. 의학적 원인 부위나 인과 기여도가 아니며, 창 크기·기준 입력 설정에 따라 달라질 수 있습니다.

</details>

<details>
<summary><b>Q. 조합 6개가 모두 "VT 경보 지지"면 더 믿을 만한가요?</b></summary>

아니요. 같은 모델에 입력만 바꾼 결과라 독립된 6개의 투표가 아닙니다. 모두 같아도 모두 틀릴 수 있습니다.

</details>

<details>
<summary><b>Q. 왜 Test 결과를 보고 모델을 고치지 않았나요?</b></summary>

Test를 보고 고치면 성능이 부풀려집니다. 현재 앱의 seed·epoch·임계값은 val에서 고정했습니다. 2026-11-24 고정 B0 평가 결과를 역사적 주 결과로 보고하며, 이후 같은 Test를 재평가한 이력이 있습니다. 따라서 이 집합을 미열람 최종 평가로 부르거나 후속 후보·임계값 선택에 사용하지 않습니다.

</details>

<details>
<summary><b>Q. 코드만 받으면 바로 실행되나요?</b></summary>

**모델 계산은 바로 재현됩니다.** 고정 B0 가중치와 val 경보 1건이 저장소에 있어 `python demo/run_demo.py`로 점수·입력 제외 비교·시간 구간 영향을 다시 계산합니다([1분 재현](#-1분-재현-클론만으로-실제-모델-점수-확인)). 검토 화면 전체(train·val 경보 목록 4,555건)를 쓰려면 VTaC 1.1 원본을 PhysioNet에서 받아야 합니다. [12장](#12-저장소-안내와-실행)을 보세요.

</details>

| 용어 | 뜻 |
|---|---|
| AUROC | 임계값을 바꿔 가며 참·거짓을 얼마나 잘 나누는지 (1에 가까울수록 좋음) |
| AP | 재현율이 증가할 때의 정밀도를 가중 평균한 순위 지표(평균 정밀도). 양성 비율의 영향을 받으며 사다리꼴 방식 PR-AUC와 계산이 다름 |
| 민감도 | 실제 VT 중 VT로 맞힌 비율. 놓친 VT(FN)가 많으면 낮아짐 |
| 특이도 | 실제 거짓 경보 중 거짓으로 맞힌 비율 |
| FN | 실제 VT를 오경보 의심으로 분류한 경우 (가장 위험한 오류) |
| 판단 보류 | ECG가 없어 점수를 내지 않은 경우. 정확도 계산에서 조용히 빼지 않고 따로 보고 |
| Δscore | 원점수 − 구간 대체 후 점수 |

전체: [docs/12 FAQ와 용어집](docs/12_FAQ와_용어집.md)

---

## 12. 저장소 안내와 실행

| 공간 | 내용 |
|---|---|
| [`main`](https://github.com/sonhyeonbin03/Son_3-2) | 소개 문서·`docs/`·`assets/` + **앱 1.3.0 코드(`vt-migration/`)**, 재현 데모(`demo/`), 자동 검사(`tests/`, CI) |
| [`코드-수정-공간`](https://github.com/sonhyeonbin03/Son_3-2/tree/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84) | 팀 통합 코드 작업 공간 (**2026-12-11 main에 커밋 이력째 병합**, [실행 안내](https://github.com/sonhyeonbin03/Son_3-2/blob/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84/vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/README.md)) |
| [`reference/vt-reviewdesk-v1.3.0-20261124`](https://github.com/sonhyeonbin03/Son_3-2/blob/a4f94984b873e45885cf8b2753e96f275fd0e12d/VT_REVIEWDESK_README.md) | 2026-11-24 기준 1.3.0 소스 사본 (현재 로컬 배포물과 구분) |

```
Son_3-2 (main)
├── README.md            ← 지금 읽는 문서 (English: README.en.md)
├── CHANGELOG.md         ← 버전별 변경 기록
├── CITATION.cff         ← 인용 정보 ("Cite this repository")
├── CONTRIBUTING.md      ← 기여·문서 수정 규칙
├── LICENSE              ← 문서·그림·가중치·샘플 CC BY-SA 4.0
├── LICENSE-CODE         ← 소스 코드 MIT
├── requirements.txt     ← 데모·검사용 고정 버전
├── demo/                ← 1분 재현: 고정 B0 가중치 + val 경보 1건 + run_demo.py · app_demo.py(화면) · verify_val_metrics.py
├── results/b0_seed2027_val/ ← 학습 실행의 val 예측 495행·지표·학습 곡선 원본
├── tests/               ← pytest 41개 (재현·계약·모델·전처리·설명·검토 기록·학습 루프·화면·val 근거)
├── vt-migration/jo-baseline/01_CORE/
│   ├── 01_AUDIT ~ 07_FINAL_TEST/   ← 팀 기준 연구 코드 (감사·전처리·B0/B1/B2·최종 평가)
│   └── 08_REVIEW_WEB/fixed_b0_review/
│       ├── train_b0.py  ← 학습 진입점 (코드 1.2.0, VTaC 원본 필요)
│       ├── vt_review/   ← 모델(ReviewFusionCNN)·전처리·학습(training.py)·입력 제외·시간 구간 영향
│       ├── app/         ← Streamlit 화면·검토 기록(SQLite)·저장 보호
│       └── config/model_binding.json  ← 가중치·전처리 해시 고정
├── docs/                ← 주제별 상세 설명 12개
├── 산출물/              ← 최종 산출 문서 16종(HWPX): 제안·계획·분석·설계·구현·시험·완료 + 회의록 7건
├── assets/
│   ├── banner.svg
│   ├── diagrams/        ← 시스템·전처리·모델 구조, 학습 곡선, 입력 제외 사례
│   └── screenshots/     ← 검토 화면 3장, 파형 애니메이션
└── .github/             ← CI(workflows/ci.yml)·이슈·PR 템플릿
```

**실행 방법은 두 단계입니다.**

| | 필요한 것 | 확인되는 것 |
|---|---|---|
| ① 1분 재현 (클론만) | 이 저장소 + `requirements.txt` | 고정 B0 점수·입력 조합·시간 구간 영향, 화면 데모, val 임계값·지표 재계산, 해시 계약, 41개 자동 검사 |
| ② 검토 화면 전체 | + [VTaC 1.1](https://physionet.org/content/vtac/1.1/) 원본(PhysioNet), 가중치 실행 폴더(manifest 포함) | 경보 목록·재생·검토 기록 저장을 포함한 Streamlit 앱 1.3.0 |

②의 실행기는 반드시 `-Mode FixedB0`로 엽니다 (인자 없는 기본 모드는 과거 화면).

```powershell
Set-Location 'vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB'
.\run_windows.ps1 -Mode FixedB0 -WorkspaceRoot '<작업공간>' -DataRoot '<VTaC 1.1 경로>' -Python '<python.exe>'
```

<details>
<summary><b>📚 문서 지도 (펼치기)</b></summary>

| 문서 | 내용 |
|---|---|
| [01 프로젝트 개요](docs/01_프로젝트_개요.md) | 배경, 목표, 사용 흐름, 범위 |
| [02 데이터와 전처리](docs/02_데이터와_전처리.md) | VTaC 1.1, 분할, 필터·정규화 |
| [03 시스템 구조](docs/03_시스템_구조.md) | 구성 요소, 고정 모델 연결, 재현성 |
| [04 모델과 운영 정책](docs/04_모델과_운영정책.md) | B0 구조, 학습 설정, 임계값 |
| [05 실행과 검토 화면](docs/05_실행과_검토화면.md) | 실행 준비, 화면별 설명 |
| [06 평가와 한계](docs/06_평가와_한계.md) | val 동작 검증, Test 평가, ModelLab |
| [07 개발 과정](docs/07_개발_과정.md) | 버전 타임라인, 팀 코드 통합 PR |
| [08 팀과 협업](docs/08_팀과_협업.md) | 사람·AI 협업, 업로드 기준 |
| [09 모델 카드](docs/09_모델카드.md) | 용도·용도 밖·지표·한계·윤리 |
| [10 선행 연구와 차별성](docs/10_선행연구와_차별성.md) | 경보 피로 근거, 비교 대상, 기여 문장 |
| [11 피드백과 반영](docs/11_피드백과_반영.md) | 피드백 4건의 평가와 구현 |
| [12 FAQ와 용어집](docs/12_FAQ와_용어집.md) | 자주 묻는 질문, 지표 설명 |

</details>

---

## 13. 인용·라이선스·출처

이 저장소를 인용할 때는 GitHub 오른쪽의 **"Cite this repository"** 를 사용하거나 [CITATION.cff](CITATION.cff)를 참고하세요. 데이터를 사용했다면 VTaC 원 논문도 함께 인용해 주세요.

```bibtex
@inproceedings{lehman2023vtac,
  title     = {VTaC: A Benchmark Dataset of Ventricular Tachycardia Alarms from ICU Monitors},
  author    = {Lehman, Li-wei and Moody, Benjamin and Deep, Harsh and Wu, Feng and Saeed, Hasan and McCullum, Lucas and Perry, Diane and Struja, Tristan and Li, Qiao and Clifford, Gari and Mark, Roger},
  booktitle = {Advances in Neural Information Processing Systems 36 (Datasets and Benchmarks Track)},
  year      = {2023}
}
```

- **데이터**: VTaC 1.1 — https://physionet.org/content/vtac/1.1/ · DOI [10.13026/jg2e-tf67](https://doi.org/10.13026/jg2e-tf67) · [CC BY-SA 4.0](https://physionet.org/content/vtac/view-license/1.1/)
- **라이선스** (대상별로 다릅니다)

  | 대상 | 라이선스 |
  |---|---|
  | 소스 코드 (`vt-migration/`, `demo/run_demo.py`, `tests/`, `.github/` 등) | [MIT](LICENSE-CODE) |
  | 문서·그림 (`README*`, `docs/`, `assets/` 등) | [CC BY-SA 4.0](LICENSE) |
  | 가중치·val 샘플 (`demo/model/`, `demo/vtac_sample/`) | CC BY-SA 4.0 (VTaC 1.1 파생물, [출처](demo/README.md#출처와-라이선스)) |
- **그림·화면 출처와 표시 조건**: [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md)
- **배경 근거**: Drew BJ et al., *PLoS One* 2014;9(10):e110274 · Clifford GD et al., PhysioNet/CinC Challenge 2015

---

<div align="center">
<sub>건양대학교 의료IT공학과 · 3학년 2학기 설계 · VT 알람 ReviewDesk</sub><br/>
<sub>질문이나 오류 제보는 <a href="https://github.com/sonhyeonbin03/Son_3-2/issues">Issues</a>로 남겨 주세요.</sub>
</div>
