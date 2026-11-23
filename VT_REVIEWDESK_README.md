# VT ReviewDesk source snapshots

이 폴더들은 팀원의 `vt_alarm_review`와 별도로 개발한 개인 구현의 소스 사본이다. 기존 팀원 코드를 덮어쓰거나 같은 모델로 취급하지 않는다.

| 경로 | 상태와 기능 |
|---|---|
| `코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0` | 기존 B0 기준 소스. 파형·입력 제외 재계산·검토 의견/이력 저장 |
| `코드/VT_ReviewDesk/v1.3.0` | 개발 소스. 고정 B0 연결, 전체 입력 조합 비교, 시간 구간 가림 영향 추정, 사전 기록 재생 |

1.3.0은 최종 승인 배포본이 아닌 검토용 개발 소스 스냅샷이다. UI 버전은 1.3.0, 읽는 모델의 훈련 코드 계약은 1.2.0이다. 모델 재학습·성능 개선·의료진 피드백 학습·임상 승인을 완료했다는 의미가 아니다. 기록 재생은 전체 10초를 분석한 사전 기록이며 온라인 추론이 아니다.

## 다른 PC에서 준비

Python 3.13 환경을 준비하고 아래 작업은 저장소 루트의 PowerShell에서 시작한다. 기존 환경을 사용하는 경우 먼저 의존 버전을 확인한다. 소스의 `requirements.txt`는 원래 확인한 환경의 고정 버전 목록이며 다른 PC에서 설치까지 검증한 기록은 아니다.

```powershell
python -m pip install -r '코드/VT_ReviewDesk/v1.3.0/requirements.txt'
```

파형·라벨·공식 분할은 PhysioNet VTaC 1.1 원본을 별도로 준비한다. 기본 위치는 저장소 루트의 `데이터셋/VTaC/1.1`이다. `event_labels.csv`, `benchmark_data_split.csv`, `annotated_waveforms` 구조를 유지한다. 다른 위치를 쓰려면 `VTAC_DATA_ROOT`에 실제 데이터 폴더를 지정한다. 공식 record 분할과 경보 전 [290,300)초·250Hz·3슬롯 계약을 유지하며 UI/검사는 train·val만 사용한다. test를 새 모델·설명 설정 선택에 사용하지 않는다.

저장소의 `공통환경/shared_python.json`은 내용이 `{}`인 초기 표식이다. 실행 및 검사 전에 저장소 루트에서 다음 명령으로 현재 PC의 Python 경로를 등록한다. 저장 보호 기능에 필요한 설정이며, 생성된 개인 경로는 커밋하지 않는다. 이 소스 사본에는 PC 전용 `.cmd`/`.ps1` 실행기를 넣지 않았으므로 아래 `python` 명령으로 실행한다.

```powershell
python -c "import json,sys; from pathlib import Path; Path('공통환경/shared_python.json').write_text(json.dumps({'python':sys.executable},ensure_ascii=False),encoding='utf-8')"
```

모델 가중치·실행 결과·검토 DB는 이 업로드에 포함하지 않았다. 기존에 승인된 B0 실행 폴더 `b0_20261117T095155Z_d87d216b` 전체를 별도로 전달받아 다음 위치에 둔다.

`코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0/outputs/b0_20261117T095155Z_d87d216b`

여기에는 원래 `manifest.json`, `preprocessing.json`, 선택 checkpoint `b0_seed2027_best.pt`와 원래 실행 부속 파일을 그대로 유지한다. checkpoint SHA256은 `8c02f2f2948a8494f3419d6a7ca5ee830aa5c3c5095d1e41215d627c9f96e6d3`이다. 임의 새 가중치나 팀원의 B1 checkpoint를 대신 넣지 않는다. `config/model_binding.json`이 checkpoint·manifest·전처리·코어 소스·메타데이터 해시와 고정 임계값을 검사한다. 다른 저장 위치가 필요하면 같은 작업공간 내부에 두고 별도 binding 사본의 `model_run_dir`만 바꾸며 원래 해시·모델 계약을 유지한다. `VT_DESK_BINDING_PATH`로 그 사본을 지정할 수 있다. 해시가 맞지 않으면 검사를 우회하지 않는다.

## 1.3 실행

```powershell
Set-Location '코드/VT_ReviewDesk/v1.3.0'
python -X utf8 -m streamlit run app/streamlit_app.py
```

검토 DB와 계산 기록은 이 버전의 `outputs`에 새로 생성된다. 검사용 별도 저장 폴더는 `VT_DESK_OUTPUT_DIR`로 지정한다. 기존 개인 검토 DB를 저장소에 넣지 않는다.

## 소스 회귀 검사

같은 1.3 폴더에서 실행한다. pytest는 검사 도구로 별도 필요하며 Node는 재생 시계 검사에 필요하다.

```powershell
python -m pip install pytest
python -B -X utf8 -m pytest tests/test_backend.py tests/test_review_extensions.py app/tests/test_review_desk.py app/tests/test_storage_guard.py tools/tests/test_package_release.py -q -p no:cacheprovider
node --test app/tests/test_replay.mjs
```

외부 데이터와 승인된 모델 세트가 준비된 경우에만 실제 train/val 연결 검사를 실행한다.

```powershell
python -B -X utf8 -m vt_review.verify_extensions --validation-all
python -B -X utf8 app/tests/verify_local.py
```

이 명령을 적었다는 사실이 이 저장소 사본의 새 PC 실행·전체 검사 완료를 뜻하지 않는다. 가중치가 없는 소스만의 checkout은 실제 모델 추론을 실행할 수 없다. 입력 조합·시간 영향은 같은 고정 모델의 반응 비교이며 독립 투표나 의학적 원인 표시가 아니다. 공식 라벨·모델 결과·사람 의견을 구분한다.
