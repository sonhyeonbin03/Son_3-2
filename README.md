# Son_3-2
3학년 2학기 설계

## EMG·PPG·IMU 피로 상태 추정 프로젝트
공개 데이터셋 WSD4FEDSRM 저장 데이터 기반의 연구용 프로젝트다. EMG·PPG·IMU 융합 가중치 관찰, Gaussian 잡음·센서 결손 반응 분석, 저장 데이터 재생 Streamlit 시연 앱을 포함한다.
실시간 측정·의료 진단·의료기기 성능 주장이 아니다.

## 구성
- `01`~`10_*.ipynb`: 작업 순서대로의 Jupyter Notebook(주 개발 환경). 데이터 감사 → 분할/window → M0 기준선 → 3모달 gate 관찰(06) → 센서 제거(07) → 잡음(08) → PPG 품질 항(09) → 필터 전 PPG 잡음(10).
- `app/`: Streamlit 1차 시연 앱(`first_demo.py`), 추론 모듈(`inference.py`), 검증 스크립트(`verify_inference.py`), `README.md`.
- `results/**/scripts/gen_notebook*.py`: Notebook 재생성용 스크립트(실험 산출물 CSV/JSON/로그는 포함하지 않음).
- `CLAUDE.md`, `HANDOFF_*.md`: 프로젝트 작업 지침과 인수인계 기록.

## 저장소에 포함되지 않는 것 (별도 준비 필요)
- 원본 데이터 `WSD4FEDSRM/`(공개 데이터셋을 직접 받아 프로젝트 루트에 배치)
- 학습된 checkpoint(`results/trimodal_gate_observation_pilot/v1/run/G3_best.pt` 등)와 실험 결과 `results/`, 앱 실행 결과 `app_runs/`

앱과 Notebook은 위 파일이 있어야 실행된다. 경로는 코드에 `D:/홍성우/설계/3-2설계`로 고정된 Notebook이 있으므로(`app/`은 파일 위치 기준 상대 경로) 다른 위치에서 쓰려면 Notebook 상단의 `PROJECT_ROOT`를 수정해야 한다.

## Streamlit 앱 실행
```powershell
cd <프로젝트 루트>
python -m streamlit run app\first_demo.py
```
데이터, normalization 통계, G3 checkpoint, 06~09 결과 파일이 필요하다. 자세한 내용은 `app/README.md`.

## 의존성
`requirements.txt`는 개발 환경에서 설치 확인된 버전이다. 새 환경에서의 설치·실행은 검증하지 않았다.

## 한계
- PPG는 EMG/IMU와 하드웨어 동기화되지 않았다. 종료 시점 일치를 가정한 **근사 정렬**이며 검증되지 않았다.
- 단일 fold(5 subjects) validation pilot이며 공식 Test 결과·통계적 유의성이 없다.
- 모델은 Clean 학습이다. 잡음·결손은 합성 조건이며 실제 센서 고장이 아니다.
- 융합 가중치는 모델 내부 비중이며 의학적·인과적 중요도나 성능 기여율이 아니다. q_PPG_band는 정확도 확률이 아닌 대역 기반 대리 점수다.
