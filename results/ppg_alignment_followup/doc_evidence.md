# 문서·원문 근거 정리 (PPG 종료 시점 기반 정렬 추가 감사)

## 로컬 문서 (WSD4FEDSRM/README.txt, description.txt) — 직접 확인
- EMG: BTS FREEEMG 300, 1000 Hz / IMU: Xsens MTw Awinda, 100 Hz / PPG: Biosignals Plux finger clip, 200 Hz (description.txt 66-73행).
- borg_data.csv: `10_sec`...`250_sec`은 "exercise 시작 후 N초 시점의 난이도", `end_of_trial`은 RPE 20 도달, `length_of_trial_(sec)`은 각 exercise의 지속 시간 (description.txt 103-124행).
- PPG data: `ppg.csv`, 단위 V (description.txt 261-262행). EMG/IMU/PPG 파일 안에 timestamp 열은 없다(01_data_audit.ipynb에서 확인).
- 동기화, 사후 정렬, 시작/끝 자르기, padding, resampling에 관한 서술은 로컬 문서에 **없다**.

## 원문 (PMC 공개본 PMC11055894, WebFetch 요약 모델 경유 — 원문과 글자 단위 대조 안 함)
- "PPG signals were not hardware or firmware synchronized with the data provided by EMG and IMU sensors. The alignment was accomplished by manually halting all data recordings in unison and, subsequently, synchronizing them retroactively."
- "Yet, this assumption is constrained by the absence of a hardware or firmware-based approach."
- "EMG and IMU raw data were synchronized by a trigger box and then saved into .cvs and .emt file formats, respectively."
- "We supply the raw data in .csv files and have not used any ad-hoc code to process them."
- "Participants continued to perform the task until they reached the exhausting level (20) on the Borg RPE Scale." / "The Borg RPE scale was used at 10-second intervals during the shoulder IR and ER exercises."
- 조회한 텍스트에서 **찾지 못한 항목**: 사후 정렬의 구체적 방법(어떤 기준으로, 어떤 도구로, 시작/끝을 얼마나 잘랐는지), padding/resampling 여부, 배포 CSV가 정렬 전/후 자료인지에 대한 명시적 서술, 파일의 마지막 sample이 공통 종료 시점을 뜻하는지.
- 사용자가 전달한 요약(사후 정렬, 수동 동시 종료, 한계 존재)과 위 인용은 방향이 같다. 다만 위 인용은 조회 도구를 거친 것이므로 논문 원문 PDF로 최종 확인이 필요하다.
