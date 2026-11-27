# 고정 B0 개발 검토 화면

기존 동결 Test/B1 화면과 별도로, 팀원 2의 train/val 경보 목록을 고정 B0 검토로 연결하는 실행 경로다. PR #8의 화면은 기존 실행 스크립트를 사용한다.

## 실행

이미 준비된 VT Review Desk Python 환경을 사용한다. 실행 폴더에서 아래 인자에 실제 프로젝트·데이터·Python 경로를 지정한다.

```powershell
.\run_windows.ps1 -WorkspaceRoot 'C:\path\to\VT-workspace' -DataRoot 'D:\VTaC\1.1' -Python 'C:\path\to\python.exe'
```

- `WorkspaceRoot`는 `config/model_binding.json`의 `model_run_dir`를 포함하는 기존 프로젝트 루트다. 이 경로 아래에 고정 실행의 `manifest.json`, `preprocessing.json`, 선택 가중치가 있어야 한다.
- `DataRoot`에는 공식 `event_labels.csv`, `benchmark_data_split.csv` 및 사용할 파형이 필요하다.
- 기본 주소는 `http://127.0.0.1:8502`다. 화면에서 train 또는 val의 경보를 선택하고 **고정 B0로 분석**을 눌러 점수, 임계값, 파형을 확인한다.

목록은 `vtac_review.development_catalog`가 반환한 식별자와 분할만 사용한다. 분석 경로는 앱 1.3.0의 검증 절차로 기존 훈련 코드 1.2.0의 명시적 B0 실행을 연결한다. 체크포인트, 전처리, 임계값, 메타데이터 및 고정 코어 소스 해시가 맞아야 분석이 가능하다. 선택한 파형의 실패나 ECG 결손은 판단 보류에 표시된다.

고정 코어와 연결 설정은 파일 바이트를 그대로 보존해야 한다. 이 디렉터리의 `.gitattributes`는 Windows에서도 Git이 해당 파일의 줄바꿈을 변환하지 않도록 한다.

분석 근거에는 선택한 경보와 분할, 고정 실행 ID, 연결 설정·체크포인트·전처리 지문, 임계값과 확인 가능한 입력 지문이 표시된다. 검토 DB·계산 스냅샷은 팀원 3의 저장 계약과 함께 후속 통합한다.

## 근거

- [팀원 1 진입점 전환 PR #8](https://github.com/sonhyeonbin03/Son_3-2/pull/8)
- [팀원 2 입력 경계 PR #9](https://github.com/sonhyeonbin03/Son_3-2/pull/9)
- [공유 Drive의 VT Review Desk 1.3.0](https://drive.google.com/drive/folders/1AjxfBTLqPiSfkoD2tDX79VKJeSZ8hxyW)
