# 1차 시연 앱 (Streamlit) — 저장 데이터 기반 연구 시연

EMG · PPG · IMU 신호, 품질, 가용성, 융합 가중치, 실제 RPE 표시 + validation 210개 강건성 평가.
실시간 측정·의료 진단이 아니다. PPG는 종료 시점 일치를 가정한 근사 정렬(검증 안 됨). 모델은 Clean 학습 G3(재학습·튜닝 없음).

## 실행 (PowerShell)
```powershell
cd "D:\홍성우\설계\3-2설계"
& "C:\Users\KonYang\miniconda3\python.exe" -m streamlit run app\first_demo.py
```
브라우저: http://localhost:8501 (포트가 사용 중이면 `--server.port 8511` 등 빈 포트 지정). 종료: 실행한 PowerShell에서 Ctrl+C.

## 구성
- `first_demo.py` UI / `inference.py` 추론(import 부작용 없음) / `verify_inference.py` 검증(67항목, 저장된 06~09 결과와 대조)
- 결과: `app_runs/<run_id>/`(config, window_level, metrics). 기존 결과는 덮어쓰지 않는다. `app_runs/_verification/`은 검증 기록.

## 해석 주의
- Trial = manifest의 `task_order` 식별자(실제 수행 순서 아님). 선택지는 Fold 1 validation 210개뿐.
- EMG/IMU 품질은 미산출. q_PPG_band는 대역 기반 대리 점수(정확도 확률 아님). q=1 모델은 품질을 융합에 반영하지 않는다.
- 가중치는 내부 융합 비중이며 인과적·의학적 중요도가 아니다. 평가 결과는 validation 탐색이며 공식 Test가 아니다.
- 잡음은 필터·정규화 후 입력 Gaussian(08/09와 동일, 10번의 필터 전 방식과 다름). 합성 조건이며 실제 센서 고장이 아니다.
