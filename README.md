<div align="center">

# 🫀 VT 알람 ReviewDesk

**ICU 심실빈맥(VT) 경보를 AI와 함께 다시 보는 검토 보조 도구**

3학년 2학기 설계 팀 프로젝트

![status](https://img.shields.io/badge/status-개발%20중-orange)
![app](https://img.shields.io/badge/app-v1.3.0-blue)
![python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![dataset](https://img.shields.io/badge/dataset-VTaC%201.1-6f42c1)

</div>

---

## 📌 어떤 프로젝트인가요?

중환자실 모니터는 심실빈맥(VT) 경보를 자주 울리지만, 그중 상당수는 잡음이나 전극 문제로 생긴 **오경보**입니다.
VT 알람 ReviewDesk는 경보 직전 10초의 생체신호(ECG II·V, PLETH)를 CNN 모델로 분석하고,
검토자가 **왜 그런 점수가 나왔는지 확인하고 의견을 남길 수 있는** 화면을 제공합니다.

> ⚠️ 연구·교육용 프로젝트입니다. 모델 점수는 보정된 임상 확률이 아니며, 진단이나 경보 제어에 쓰지 않습니다.

## ✨ 주요 기능

| 기능 | 설명 |
|---|---|
| 🎯 경보 점수 | 고정된 B0 CNN 모델이 경보 10초 구간의 실제 VT 가능성 점수를 계산 |
| 🧩 시간 구간별 영향 | 구간을 바꿔 넣었을 때 점수가 얼마나 변하는지 색으로 표시 |
| 🔀 입력 조합 비교 | ECG II · V · PLETH 중 쓸 수 있는 채널 조합별 점수를 한눈에 비교 |
| ▶️ 기록 파형 재생 | 경보 당시 파형을 시간 흐름대로 다시 재생 |
| 📝 검토 의견 기록 | 검토자 의견·출처·당시 조건을 저장하고 JSON으로 내보내기 |

## 🗺️ 동작 흐름

```mermaid
flowchart LR
    A[VTaC 경보 기록<br/>ECG II · V · PLETH] --> B[전처리<br/>10초 · 250Hz]
    B --> C[B0 CNN<br/>점수 계산]
    C --> D[ReviewDesk 화면<br/>구간 영향 · 조합 비교 · 재생]
    D --> E[검토 의견<br/>SQLite 기록]
```

## 🧪 데이터

- **VTaC 1.1** (PhysioNet) – ICU VT 경보 기록과 실제/오경보 라벨
- 공식 train / val / test 분할을 그대로 사용합니다. 개발과 모델 선택은 train·val에서만 진행합니다.
- 원본 파형·학습 가중치·검토 DB는 용량과 라이선스 문제로 저장소에 올리지 않습니다.

## 📂 브랜치 안내

| 브랜치 | 내용 |
|---|---|
| `main` | 저장소 소개 |
| `코드-수정-공간` | 팀 통합 작업 공간 (VT 연구 코드, 산출물 양식) |
| `migration/*` | 팀원별 기준 코드에서 ReviewDesk로 옮겨 온 단계별 기록 |
| `reference/*` | 기준 버전 보관용 |

## 🛠️ 기술 스택

`Python 3.13` · `PyTorch` · `NumPy` · `SciPy` · `scikit-learn` · `wfdb` · `Streamlit` · `Plotly` · `SQLite`

## 🤝 개발 방식

- 개인 로컬 작업 공간에서 버전 폴더 단위로 개발하고, 기존 버전·가중치·검토 기록은 덮어쓰지 않습니다.
- 사람 팀원과 두 AI 팀(Claude · GPT)이 함께 아이디어를 내고 서로의 결과를 검토합니다.
- 코드는 **성능 개선이 확인되고 양쪽 검토를 통과했을 때만** GitHub에 올립니다.

## 📅 진행 상황

- [x] VTaC 데이터 점검과 전처리
- [x] B0 CNN 학습과 고정
- [x] ReviewDesk 1.3.0 (구간 영향 · 조합 비교 · 재생)
- [x] 모델 분석 실험 (Model Lab 2.0)
- [ ] 후보 모델 개선과 앱 연결 검토
- [ ] 최종 발표·보고서

---

<div align="center">

Made by **손현빈** with the 3-2 설계 team

</div>
