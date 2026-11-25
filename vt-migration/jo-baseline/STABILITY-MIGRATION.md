# 팀원 3 첫 전환 단위: 검토 기록 저장 경계

## 소스 대조

- 초기 코드: PR #6 병합 커밋 `a40835c9dde2e72880114de926df55d83dbf39c8`.
- 초기 `vtac_review/storage.py`는 지정 경로를 바로 열고 WAL과 테이블을 생성한다. 입력 ID는 `len()`으로 검사하며 `reviews`의 기본키는 event 하나다.
- 목표 참조 커밋: `a4f94984b873e45885cf8b2753e96f275fd0e12d`, `코드/VT_ReviewDesk/v1.3.0/app/storage_guard.py`와 `app/journal.py`.
- 목표는 기존 DB의 형식·소유 정보를 쓰기 전에 확인하고, 저장 실패를 설명 가능한 예외로 전달한다. 검토 기록은 record/event와 계산 스냅샷에 연결한다.
- 지정 Drive 목표 폴더: https://drive.google.com/drive/folders/1AjxfBTLqPiSfkoD2tDX79VKJeSZ8hxyW
- 목표 guard: https://drive.google.com/file/d/1Q14iCaKwTYrDYZL6KixEtBsHEY6MEtu2/view
- 목표 journal: https://drive.google.com/file/d/1kr6tKfZli1rmHoXfHnC_RGLT4ObpVtCA/view
- Drive의 폴더·파일 메타데이터는 조회했다. 커넥터의 Python 파일 본문 응답이 비어 있어 본문 비교는 위 GitHub 목표 참조 커밋으로 수행했다. 이름·바이트 크기는 일치하지만 이번 작업에서 Drive 원본과 GitHub 파일의 체크섬을 재대조하지 않았다.

## 이번 변경

- DB 경로·원본 data 폴더를 먼저 확인한다. 기존 DB는 읽기 전용 URI로 열어 기존 테이블·열·기본키·소유 정보를 확인한 뒤에만 쓰기 연결을 연다.
- 다른 DB, 빈 기존 파일, 다른 버전의 검토 DB 및 WAL/SHM이 남은 기존 파일은 설명 가능한 오류로 거절한다. 경로 URI는 pathlib로 인코딩한다.
- 기존 형식의 검토 DB는 정확한 테이블·열·기본키 구성이 맞을 때 소유 메타데이터를 추가한다. 기존 검토 행은 바꾸지 않는다.
- 누락된 이벤트/기록 ID와 잘못된 메모 형식을 검증한다. 선택 입력인 메모의 None은 빈 문자열로 처리한다.
- 저장 트랜잭션은 기존 ID의 기록 소속을 검사하기 전에 BEGIN IMMEDIATE를 사용한다. 같은 event가 다른 record로 들어오면 기존 검토를 덮어쓰지 않는다.
- SQLite·파일 시스템 오류를 ReviewStorageError(ValueError)로 전달한다. 기존 앱의 예외 표시 경로와 공개 Repository 메서드·반환 형식은 유지한다.

## 남은 차이와 한계

- 목표 Journal의 calculations/notes 스키마, 계산 스냅샷 연결, 복합 record/event 키로의 전체 이전은 이번 단위에 포함하지 않는다. 다른 record가 같은 event를 쓰면 아직 별도 저장할 수 없으며 명시적으로 거절한다.
- 공유 Python·커널과 버전별 outputs 제한은 목표 작업공간 구조와 연결하는 후속 작업이다. 현재는 초기 앱의 data와 VTAC_DATA_ROOT 경로를 보호한다.
- 메타데이터 없는 기존 DB는 스키마가 같다는 근거로만 채택한다. 기존 DB가 이동했거나 코드 루트가 달라지면 새 소유 정보와 충돌할 수 있으며 자동 변환하지 않는다.
- DB 사전 확인과 실제 쓰기 연결 사이는 원자적 파일 잠금이 아니다. 운영 중인 다른 프로세스나 외부 파일 교체에 대한 전체 동시 쓰기 보장은 이번 변경에서 검증하지 않았다.
- 초기 앱은 공식 결과 파일을 먼저 요구한다. 이 파일들이 없을 때 전체 UI를 실행할 수 있다는 주장은 하지 않는다.

## 검증 상태

테스트·CI 실행·실제 B0 추론: **미실행 · 이번 범위에서 제외**.
Python 구문 검사와 앱 실행도 수행하지 않았다. 위 동작은 소스에서 확인한 변경 의도이며 실행 검증 결과가 아니다.
이 변경은 조민수 계정의 AI가 작성했다. 실제 사람의 승인·병합은 별도로 확인한다.
