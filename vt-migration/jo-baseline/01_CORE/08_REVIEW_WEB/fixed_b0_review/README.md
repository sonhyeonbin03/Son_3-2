# 고정 B0 개발 검토 화면

상위 `run_windows.ps1`의 `FixedB0` 모드 또는 이 폴더의 실행 스크립트에서 개발 검토 화면을 연다. 기존 동결 Test/B1 화면은 상위 스크립트의 기본 모드에서 계속 사용한다.

```powershell
.\run_windows.ps1 -WorkspaceRoot 'C:\path\to\VT-workspace' -DataRoot 'D:\VTaC\1.1' -Python 'C:\path\to\python.exe'
```

- `WorkspaceRoot`는 `config/model_binding.json`의 고정 실행 경로가 들어 있는 프로젝트 루트다. 기존 실행의 매니페스트, 전처리 기록과 가중치를 읽는다.
- `DataRoot`에는 공식 `event_labels.csv`, `benchmark_data_split.csv`, 해당 train/val 파형이 필요하다.
- 고정 B0는 별도 포트 8502에서 로컬 주소로 기본 실행된다. `-Port`로 포트를 지정할 수 있다.

경보에서 **고정 B0로 분석**을 선택하면 가용 채널 조합과 점수 변화를 비교할 수 있다. 시간 영향 계산은 선택 조합의 구간별 입력 대체로 모델 점수 변화를 표시한다. 재생 탭은 동일 기록의 채널을 한 커서로 동기화한다. 모델 결과는 전체 10초 구간을 대상으로 한다.

분석 조건, 점수, 설명, 모델·입력 지문은 `outputs/fixed_b0_journal/review_desk.sqlite3`의 전용 계산 스냅샷에 남는다. 검토 의견은 해당 계산과 `record + event`를 연결하며, 이력 탭에서 당시 조건과 의견을 다시 열 수 있다. 기존 Test/B1 DB와 개인 연구 앱 DB는 별도 경로에 유지한다.

체크포인트, 전처리, 임계값과 고정 코어의 해시는 승인된 기존 모델 계약을 따른다. 모델 가중치와 공식 데이터는 기존 작업공간에서 사용한다. Git 속성은 Windows 환경에서 고정 코어 원본 바이트를 유지한다.

[공유 Drive의 VT Review Desk 1.3.0](https://drive.google.com/drive/folders/1AjxfBTLqPiSfkoD2tDX79VKJeSZ8hxyW) · [입력과 고정 B0 연결 PR #9](https://github.com/sonhyeonbin03/Son_3-2/pull/9)
