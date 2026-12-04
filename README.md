<div align="center">

# 🫀 VT 알람 ReviewDesk

**경보를 다시 보고, 입력을 비교하고, 검토 근거를 남깁니다.**

심실빈맥(VT) 경보의 ECG·PPG와 고정 AI 모델의 반응을 함께 살펴보는 사후 검토 시제품

![Project](https://img.shields.io/badge/Project-의료IT%20설계-0969da?style=flat-square)
![App](https://img.shields.io/badge/Local%20App-1.3.0-1f6feb?style=flat-square)
![Data](https://img.shields.io/badge/Data-VTaC%201.1-8250df?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[통합 검토 화면 안내](https://github.com/sonhyeonbin03/Son_3-2/blob/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84/vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/README.md) · [1.3.0 소스 준비 안내](https://github.com/sonhyeonbin03/Son_3-2/blob/a4f94984b873e45885cf8b2753e96f275fd0e12d/VT_REVIEWDESK_README.md) · [팀 작업 공간](https://github.com/sonhyeonbin03/Son_3-2/tree/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84)

</div>

## 📌 무엇을 검토하나요?

생체신호에 잡음이나 채널 결손이 섞이면, 모델 점수만으로는 경보를 검토하기 어렵습니다. ReviewDesk는 저장된 경보 직전 **10초의 ECG II·ECG V·PLETH(PPG)**를 보여 주고, 입력을 제외하거나 일부 시간 구간을 대체했을 때 같은 모델의 점수가 어떻게 달라지는지 비교합니다. 검토자는 당시 조건과 의견을 이력으로 남길 수 있습니다.

> ⚠️ 설계 과목을 위한 사후 검토 시제품입니다. 모델 점수는 보정된 임상 확률이 아니며, 구간 영향은 고정 모델의 입력 대체 반응입니다. 진단·치료 또는 실시간 경보 제어에 사용하지 않습니다.

## ✨ 한 경보에서 할 수 있는 일

| 기능 | 확인하는 내용 |
|---|---|
| **파형과 가용성 확인** | 동기화된 ECG·PPG, 기술적 품질 상태, 사용할 수 있는 채널 |
| **고정 B0 점수 확인** | 같은 가중치·전처리·기준으로 계산한 VT 경보 지지 점수와 판단 보류 사유 |
| **입력 조합 비교** | 가용 채널의 부분집합별 점수 변화. ECG가 남지 않으면 판단 보류 |
| **시간 구간 영향 비교** | 일부 구간을 기준 입력으로 바꿨을 때의 점수 변화와 설정 |
| **기록 파형 재생** | 저장된 10초 파형을 동기화해 재생·탐색. 모델 결과는 전체 구간 분석으로 유지 |
| **검토 이력 보존** | 의견과 당시 입력·모델·설명 조건 연결, 과거 결과 재열람, JSON 내보내기 |

사람의 의견은 공식 라벨·모델 결과와 구분해 저장하며, 현재 앱은 의견을 자동으로 재학습에 반영하지 않습니다.

## 🗺️ 구성

```mermaid
flowchart TB
    A["저장된 ECG·PPG 경보"] --> B["10초 전처리·채널 가용성"]
    B --> C["고정 B0 점수"]
    B --> D["ReviewDesk 화면"]
    C --> D
    D --> E["입력 조합·시간 구간 비교"]
    D --> F["기록 파형 재생"]
    D --> G["검토 의견·조건 저장"]
    G --> H["SQLite 이력·JSON"]
```

`Python` · `PyTorch` · `NumPy` · `SciPy` · `scikit-learn` · `wfdb` · `Streamlit` · `Plotly` · `JavaScript/Canvas` · `SQLite`

## 📂 코드와 실행 안내

기본 브랜치 `main`은 프로젝트 소개입니다. 실행 코드는 아래 공간에서 확인할 수 있습니다.

| 공간 | 용도 |
|---|---|
| [코드-수정-공간](https://github.com/sonhyeonbin03/Son_3-2/tree/%EC%BD%94%EB%93%9C-%EC%88%98%EC%A0%95-%EA%B3%B5%EA%B0%84) | 팀 통합 코드와 검토 화면. 실행은 안내문의 **FixedB0 모드** 사용 |
| [1.3.0 기준 소스 사본](https://github.com/sonhyeonbin03/Son_3-2/blob/a4f94984b873e45885cf8b2753e96f275fd0e12d/VT_REVIEWDESK_README.md) | 2026-11-24 기준 공개 소스·준비 절차. 현재 로컬 배포물과 구분 |
| [병합된 변경 이력](https://github.com/sonhyeonbin03/Son_3-2/pulls?q=is%3Apr+is%3Amerged) | 팀원별 단계적 코드 전환과 검토 기록 |

실행에는 별도로 준비한 **VTaC 1.1 원본과 승인된 고정 B0 모델 세트**가 필요합니다. 이 저장소의 소스만 내려받으면 실제 추론까지 바로 실행되는 형태는 아닙니다. 로컬 앱 1.3.0은 모델 훈련 코드 1.2.0의 고정 B0를 사용합니다.

## 🧪 데이터와 현재 상태

- 입력: 250Hz, 경보 직전 `[290,300)`초, 채널당 2,500샘플.
- 공식 record 기준 분할을 유지하며 개발·후보 선택은 train/val에서 진행합니다.
- Test 예측·파형 열람 및 새 계산은 별도 승인 범위입니다.
- 로컬 앱 1.3.0의 조합 비교·구간 영향·기록 재생은 구현·검증 기록이 있습니다. GitHub 기준 사본의 새 PC 실행과 같은 의미는 아닙니다.
- 후보 모델 개선과 앱 연결은 후속 검토 대상입니다. 새 실험이 끝났다는 이유로 현재 앱의 모델을 바꾸지 않습니다.

## 🤝 함께 개발하는 방식

기존 버전과 검토 이력을 보존하고, 사람 팀원과 Claude·GPT가 아이디어·근거·대안을 서로 평가합니다. 모델 개선 코드의 업로드는 기준 모델 대비 train/val 개선 측정과 기록, Claude 최종 교차 검토를 통과한 뒤 진행합니다.

---

건양대학교 의료IT공학과 · 3학년 2학기 설계 팀 프로젝트
