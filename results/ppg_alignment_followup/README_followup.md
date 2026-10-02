# PPG 종료 시점 기반 근사 정렬 추가 감사 — 판단 요약

재실행: `05b_ppg_end_alignment_audit.ipynb` (Jupyter에서 Restart Kernel → Run All, 읽기 전용, 이 폴더에만 저장, 기존 파일과 다르면 중단).
이 감사는 **정렬을 검증하지 않는다.** 기존 `CONDITIONAL GO`는 GO로 바꾸지 않았다.

## A. 문서·파일로 확인된 사실
- 로컬 문서(README.txt, description.txt)에는 동기화·사후 정렬·자르기·padding·resampling 서술이 없다. sampling rate(EMG 1000 / IMU 100 / PPG 200 Hz)와 `borg_data.csv` 정의(`length_of_trial_(sec)` 등)만 있다.
- 원문(PMC 공개본, 조회 도구 요약 경유·원문 PDF와 미대조): PPG는 EMG/IMU와 하드웨어·펌웨어 동기화되지 않았고 "manually halting all data recordings in unison"한 뒤 "synchronizing them retroactively"했으며 이 가정은 하드웨어 방식 부재로 한계가 있다. EMG와 IMU는 trigger box로 동기화. "We supply the raw data in .csv files and have not used any ad-hoc code to process them." 자세한 내용은 `doc_evidence.md`.
- 조회한 텍스트에서 찾지 못한 것: 사후 정렬의 구체적 방법, 시작/끝을 얼마나 잘랐는지, padding/resampling 여부, 배포 CSV가 정렬 전/후인지의 명시, 파일 마지막 sample이 공통 종료를 뜻하는지.
- 파일(204 trial, `trial_length_table.csv`): 모든 trial에서 EMG 6채널 행 수가 같고, EMG duration과 PPG duration(문서 rate 기준)이 **0.01 s 이내로 일치**한다(198개 trial은 PPG 행 수 x 5 = EMG 행 수로 정확히 일치, 나머지 6개는 PPG가 2행 차이). IMU도 EMG와 0.01 s 이내. trial 길이는 19.86~251.93 s로 다양하다.
- PPG 파일 앞/뒤 상수 구간은 최대 2 sample, 가장 긴 상수 구간 6 sample, NaN/0 없음(204 trial 전체): 상수·0 padding 흔적 없음.
- EMG/IMU 앞뒤 상수 구간 전수(1,224 EMG 파일, 11,016 IMU 열): 뒤 상수 구간이 1초 이상인 것은 EMG 2개뿐이며 모두 **Subject 3 / task2_45i**(이미 알려진 결함 trial): anterior_deltoid 9.995 s, infraspinatus 4.340 s가 0.0으로 끝난다. 이 구간과 겹치는 manifest window는 0개. Subject 3의 다른 trial에서도 0.09~0.6 s의 0 종료 구간이 있다(관찰만, 제외하지 않음).
- RPE 시간축과 센서 길이: `length_of_trial >= 마지막 실제 RPE 시점` 204/204. 그러나 EMG duration - `length_of_trial`은 중앙값 +1.02 s, 5~95% 구간 -0.73 ~ +2.98 s, |차이| 1초 이하는 91/204이며, 5초 넘게 다른 trial이 3개(S01 task4 +5.75 s, S21 task3 -5.71 s, S27 task3 -41.09 s). 이 차이는 시작 정렬의 오차를 뜻하는 것이 아니라 "RPE 시간축과 센서 파일 길이의 관계가 trial마다 몇 초씩 다르다"는 관찰이다.
- 알려진 파일 손상의 시간축 영향: S03 task2(EMG 결함), S27 task1(IMU 결함)은 EMG/IMU/PPG 행 수가 서로 일치해 시간축(길이)에는 영향이 없다. S03 task1은 IMU Shoulder 파일이 약 11 s 짧지만(169.94 s vs 180.99 s) 중앙값 기준 duration에는 영향이 없도록 기준을 정했다.

## B. "모든 기록이 같은 순간에 종료되었다"를 가정해야 하는 처리
- 위 A의 "PPG 행 수 = EMG 행 수 / 5 (정확)"는 배포 CSV가 이미 **길이가 맞춰진 상태**임을 강하게 시사한다(독립 장치가 수동 종료된 기록이 204 trial에서 모두 5:1 행 수를 만들 이유가 없다). 어떤 방식(앞/뒤 자르기, 리샘플링, padding)으로 맞췄는지는 알 수 없다(C).
- 그래서 종료 정렬(PPG 마지막 sample = 공통 종료)과 시작 정렬(PPG 첫 sample = RPE 시각 0)은 이 자료에서 **거의 같은 계산**이 된다(offset o = D_emg - D_ppg 가 모든 trial에서 |o| <= 0.01 s). 종료 시점 가정이 정보를 더 주는 것이 아니라, "이미 길이가 같으니 PPG index = 시각 x 200"이라는 가정과 동일하다.
- 대응 계산: window `[t-10, t)`의 PPG index `start = round((t-10-o+s)*200)`, `end = round((t-o+s)*200)`, `o = D_emg - D_ppg`, `s`는 민감도 이동(초). 구간이 `[0, N_ppg]` 밖이면 그 window는 PPG 모달리티 없음으로 두며 padding·보간·늘리기로 채우지 않는다. 배포 파일에 이미 적용됐을 수 있는 정렬을 중복 보정하지 않기 위해 o는 파일 길이 차이(<= 0.01 s)만 반영하고 다른 보정은 넣지 않았다. 미래 정보는 쓰지 않는다(입력은 시각 t 이전 PPG 샘플뿐). offset 계산에 파일 전체 길이를 쓰므로 오프라인 재생 분석에서만 성립한다.

## C. 현재 자료로 확인할 수 없는 것
- 배포 CSV의 정렬 방식(자르기/패딩/리샘플링)과 PPG의 실제 시간 오차. 파일 안에 timestamp가 없고, 파형 cross-correlation으로 offset을 만드는 것은 하지 않았다.
- PPG의 실제 sampling rate가 문서의 200 Hz인지(리샘플링되었다면 유효 rate가 다를 수 있다).
- RPE 시각 0이 EMG/IMU/PPG 파일 첫 sample과 같은 순간인지(EMG duration - length_of_trial 분포가 몇 초 폭으로 퍼져 있어 몇 초 단위의 불확실성이 있을 수 있다는 정황만 있다).

## 가정 아래 구간 확보 가능한 window 수 (1,307 manifest, "정렬 검증 완료"가 아님)
| 이동량 집합 | 공통 window | Low | Moderate | High |
|---|---|---|---|---|
| s=0만 | 1,304 | 229 | 366 | 709 |
| {-0.5, 0, +0.5} | 1,104 | 99 | 299 | 706 |
| {-1 ... +1} 5개 | 1,103 | 99 | 299 | 705 |
| {-2 ... +2} 7개 | 1,099 | 99 | 299 | 701 |
| {0, +0.5, +1, +2} (비음수 이동만) | 1,299 | 229 | 366 | 704 |

- s=0에서 1,304개인 것은 PPG가 EMG보다 2행 짧은 3개 trial의 t=10 window가 시작 index -2가 되기 때문이다(10 ms 차이 아티팩트).
- 음수 이동을 포함하면 **t=10 window 203개가 통째로 빠지고**(Low 132, Moderate 68, High 3) 그 결과 Low가 231에서 99로 줄어든다(43%만 남음). t=10 window는 파일 시작(시각 0)보다 앞선 PPG가 필요하기 때문이다.

## 다음 실험 제안 (실행하지 않음; Work 결정 필요)
"종료 시점 기반 근사 정렬 + 시간 이동 민감도 분석" 3모달 pilot.
- 위에서 보였듯 이 자료의 종료 정렬은 사실상 "PPG index = 시각 x 200"이므로, 이동 s는 **정렬 오차 가능성에 대한 민감도 축**으로만 쓰고 "정답 offset"을 찾지 않는다. +-0.5/+-1/+-2 s는 후보일 뿐이며 실제 오차 범위로 확정한 값이 아니다.
- 모든 이동량에서 **같은 window 집합**을 평가한다. 집합은 위 표의 구간 존재 여부와 클래스 분포만으로 미리 정한다(Test 성능으로 고르지 않는다). 후보: (a) 대칭 +-2 s 전체 집합 1,099개(Low 99로 감소), (b) 비음수 이동 집합 1,299개(Low 229 유지, 단 PPG가 EMG보다 이른 방향의 오차는 보지 못함). 두 집합을 모두 보고 하나를 사전 등록하는 것을 권장.
- 이동량별 성능 비교는 **동일 fold·동일 seed·동일 window 집합**에서만 하고, Test 성능이 가장 좋은 offset을 선택하는 방식은 금지한다. 기준선(EMG+IMU, 정정 M0/M1)도 같은 공통 window 집합에서 다시 평가해 비교한다.
- 가중치 해석: 융합 가중치는 모델 내부 값이며 센서의 의학적·인과적 중요도가 아니다.

## 연구자에게 확인할 질문 (실제로 보내지 않음)
1. 배포된 `ppg.csv`는 사후 정렬 전 자료인가, 후 자료인가? 정렬 시 시작/끝을 얼마나 잘랐고, padding이나 resampling을 했는가?
2. 모든 trial의 EMG/IMU/PPG 행 수가 5:1(PPG 200 Hz : EMG 1000 Hz)로 정확히 맞는 것은 정렬 과정의 결과인가?
3. 파일의 마지막 sample은 공통 종료 시점인가? `length_of_trial_(sec)`과 파일 길이가 trial마다 다른 이유는 무엇인가(예: S27 task3 -41 s)?
4. RPE 시각 0(운동 시작)은 EMG/IMU/PPG 첫 sample과 같은 순간인가?
5. 사후 정렬의 예상 오차 범위가 있는가?

## 정렬 없이 가능한 대안
- trial 단위 분석: PPG를 window 단위가 아니라 trial 전체의 요약(예: 평균 심박 관련 지표)으로 쓰고 RPE 추세와의 관계를 본다(시간 정렬 불필요, 다만 trial 내 피로 진행을 보는 목적과는 거리가 있음).
- SQI 관찰: PPG SQI만 별도로 계산해 trial 구간별 분포를 관찰한다(융합 가중치 없이). 정렬이 필요한 융합은 하지 않는다.
