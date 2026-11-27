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

## 후속 단위 · 2026-11-25 · 판단 없는 완료 저장 거절

- 수정 기준 Head: `c9da9103f7886ef3af1313d3437b53f2f9fc7c09`. 기존 PR #7을 재사용한다.
- 초기 `storage.py` @ `a40835c9dde2e72880114de926df55d83dbf39c8`와 현재 저장 코드는 허용 목록만 확인하므로 `검토 완료 + 판정 보류` 조합도 저장한다. 현재 `app.py`에서 새 검토 의견의 기본값은 `판정 보류`다.
- 목표 `app/journal.py::Journal.add_note` @ `a4f94984b873e45885cf8b2753e96f275fd0e12d`는 완료 상태와 `ASSESSMENTS[0]` 조합을 트랜잭션 전에 거절한다. `app/settings.py`의 첫 값은 `아직 선택하지 않음`이다.
- 이 규칙을 초기 API의 기본값 `판정 보류`에 대응시켜 `ReviewRepository.save`에 적용한다. 판단하기 어려운 검토는 기존의 명시적 의견 `확인 불가`로 완료할 수 있다. `미검토/검토 중 + 판정 보류`는 유지한다.
- 거절은 DB 연결과 INSERT 전에 발생하므로 이 요청으로 현재 검토 행·이력을 추가하거나 수정하지 않는다. 기존 행을 소급 수정하지 않으며 UI·공개 API·DB 스키마를 바꾸지 않는다.
- Drive 원시 파일 응답의 base64 본문을 확보하여 GitHub 고정 참조의 base64 본문(전송 공백 제거)과 완전히 일치함을 확인했다. 이는 파일 바이트 대조이며 앱·테스트·검사 스크립트 실행이 아니다. 앞 절의 본문 조회 불가는 첫 단위 당시의 한계이며 이번 단위에서 아래 3개 파일은 해소했다.
  - `app/journal.py`: 5262 bytes, Git blob `9f35873af27dc8540ea4448f26ed8859760c614f`, https://drive.google.com/file/d/1kr6tKfZli1rmHoXfHnC_RGLT4ObpVtCA/view
  - `app/settings.py`: 3367 bytes, Git blob `aa612bcd8b172615124ca7efc07594e908c34fae`, https://drive.google.com/file/d/1yRVaDYKuGbaGIcyLZXMYImowrzq_LroI/view
  - `app/storage_guard.py`: 4949 bytes, Git blob `46fda6e85dcbcc8a98659bb14843c608adaaa983`, https://drive.google.com/file/d/1Q14iCaKwTYrDYZL6KixEtBsHEY6MEtu2/view
- 전체 목표 ZIP 해시·모든 파일의 일치를 주장하지 않는다. calculations/notes와 계산 스냅샷 연결은 여전히 미완료다. 기존 데이터의 기본 의견과 명시적 보류 의도를 자동 구별할 수 없으므로 소급 변환하지 않는다.
- AI 작성: `storage.py`의 완료 조건 검사와 이 문서의 후속 절. 테스트·CI 실행·실제 B0 추론: **미실행 · 이번 범위에서 제외**. 구문 검사·앱·스크립트도 실행하지 않았다.

## 후속 단위 · 2026-11-26 · 현재 기록에 속한 검토만 조회

- 수정 기준 Head: `b1acecd13407ae01906306f20ac7d3ce90c0e702`. PR #7과 피드백을 먼저 읽었다. 이번 조회 시 PR #7은 열린 Draft이며 등록된 댓글·리뷰는 없었다.
- 기존 저장은 같은 event를 다른 record로 덮어쓰지 못하게 하지만, `get(event)`와 `history(event)` 및 화면의 호출은 record를 확인하지 않았다. 같은 event가 다른 record에서 선택되면 기존 소유자의 메모와 이력이 화면에 보일 수 있었다.
- `ReviewRepository.get(event, record=None)`와 `history(event, record=None)`에 선택적 record 인자를 추가했다. record를 전달하면 현재 reviews 행의 record가 일치할 때만 결과를 반환한다. 불일치 시 현재 검토는 None, 이력은 빈 목록이다. 인자를 생략한 기존 호출의 event-only 동작과 반환 필드는 유지한다.
- 저장 후 반환도 `get(event, record)`를 사용한다. 화면의 `feedback_panel`은 현재 row의 record를 get/save/history에 일관되게 전달하며, Streamlit form 키도 (record,event) 쌍으로 구분한다. 다른 record의 입력 상태가 같은 form 키를 공유하지 않게 한다.
- 목표 `app/journal.py::notes_for(record,event)` 및 `calculations_for(record,event)`의 record/event 조회 경계를 초기 feedback API에 부분 적용했다. 목표의 calculations/notes 스키마 전체를 옮긴 것은 아니다.
- 목표 출처는 기존 고정 커밋 `a4f94984b873e45885cf8b2753e96f275fd0e12d`이다. 지정 Drive 원시 파일과 GitHub 고정 참조의 base64 본문을 전송 공백 제거 후 다시 비교했고, journal.py(`9f35873af27dc8540ea4448f26ed8859760c614f`)와 storage_guard.py(`46fda6e85dcbcc8a98659bb14843c608adaaa983`)가 각각 일치했다. 초기 PR #6의 실제 병합 SHA도 재확인했다.
- 성우 PR #8의 Head `49589ab8d72cbc86f7bfdd7d407ffe66b93f36ed`는 app/streamlit_app.py와 run_windows.ps1만 바꾼다. 이번 단위의 app.py·storage.py·이 문서와 직접 겹치지 않는다. 다른 브랜치 변경을 가져오거나 병합하지 않았다.
- 현빈이 개인 폴더에 작성한 작업보고서를 읽었으며 공유 Drive에는 쓰지 않았다. 조회 시점의 team-2-logic과 기준 브랜치는 초기 SHA `a40835c9dde2e72880114de926df55d83dbf39c8`와 같았다. 이 사실만으로 다른 계정의 수동 실행 성공·실패를 판정하지 않는다.
- 한계: review_history에는 record 열이 없어 현재 reviews 소유자와 JOIN한다. 기존 데이터가 과거에 다른 record로 재할당된 적이 있다면 개별 이력의 원래 소속을 복원·검증할 수 없다. event-only 외부 호출은 호환성을 위해 유지한다. 복합 기본키, 과거 데이터 변환, 계산 스냅샷 및 B0 연결은 여전히 후속 작업이다.
- AI 작성 범위: storage.py의 record 선택 조회와 저장 반환, app.py의 feedback_panel 호출·form 키, 이 문서의 후속 절. 테스트·CI 실행·실제 B0 추론: **미실행 · 이번 범위에서 제외**. 앱·검사 코드·구문 검사·모델·스크립트를 실행하지 않았다. 소스 대조 및 원격 반영 확인만 수행하며 동작 검증 통과를 주장하지 않는다.


## 후속 단위 · 2026-11-26 · 저장 반환의 트랜잭션 경계

- 수정 부모 Head: `0c2183773b4a77bb9721f9442e3444f1f34dbd3d`. 기존 PR #7은 열린 Draft이며 실제 등록 피드백은 없다.
- 이전 save는 reviews와 review_history를 커밋한 뒤 별도 연결의 get(event,record)를 호출한다. 후속 조회 연결·잠금 오류가 나면 DB에는 저장됐어도 호출자는 실패를 받거나, 다른 작성자의 후속 수정 값을 반환받을 수 있다.
- 이제 동일 트랜잭션에서 자신의 reviews 행을 dict로 읽고, _db의 commit 성공 후 그 스냅샷을 반환한다. 행 조회·commit 실패는 기존 rollback/ReviewStorageError 경로를 따른다. 공개 인자·반환 필드·DB 스키마와 저장 소유 조건은 그대로다. 호출 이후 다른 작성자가 변경하는 것 자체를 막지는 않는다.
- 초기 storage.py @ `a40835c9dde2e72880114de926df55d83dbf39c8` 역시 커밋 후 get를 호출한다. 고정 목표 journal.py @ `a4f94984b873e45885cf8b2753e96f275fd0e12d`의 add_note는 트랜잭션 완료 후 identity를 반환하며 저장 후 재조회에 의존하지 않는다. 초기 dict 반환 계약을 유지하면서 그 예외 경계를 적용했다. 목표와 동일 구현이라는 주장은 아니다.
- 지정 Drive journal.py(5262 bytes, blob `9f35873af27dc8540ea4448f26ed8859760c614f`)와 GitHub 고정 참조의 원시 base64를 전송 공백 제외 후 이번 실행에서 다시 대조하여 일치를 확인했다. 전체 ZIP 일치는 미확인이다.
- AI 작성 범위: storage.py save의 반환 조회 위치와 이 절. 테스트·CI 실행·앱·스크립트·검사 코드·실제 B0 추론·재학습: **미실행 · 이번 범위에서 제외**. 소스 검토만 수행했고 실행으로 안정성을 검증하지 않았다.
- 남은 calculations/notes 전체 이전, 과거 이력의 record 부재, 외부 파일 교체 경합과 B0 연결 한계는 유지한다. 보고서 v1.0.1로 이전 수동 재개의 미기록 차이를 먼저 복구했다.


## 후속 단위 · 2026-11-27 · DB 본체 누락·복구 보조 파일 사전 거절

- 부모 전체 Head: `0aa6eeedc22d25b48c3a7177769925944ea5c2cb`. PR #7은 열린 Draft, 댓글·리뷰 조회는 빈 목록이었다. 이전 보고서 v1.0.2를 실제 개인 Drive에서 읽고 해당 커밋이 이미 기록됐음을 확인했다.
- 이전 checked_review_path는 DB 본체가 없으면 WAL/SHM 검사 전에 반환하고 rollback journal은 확인하지 않는다. 따라서 남은 보조 파일을 검토하지 않은 채 새 DB 생성 또는 쓰기 연결 경로로 진행할 수 있었다.
- 변경 후에는 본체 존재 검사보다 먼저 `-wal`, `-shm`, `-journal`의 존재 또는 심볼릭 링크를 확인하고 ReviewStorageError로 거절한다. 보조 파일이 없을 때만 본체 누락을 새 DB 후보로 허용한다. 보조 파일 삭제·복구·DB 변환은 하지 않으며 스키마·공개 저장 API·기존 행도 바꾸지 않는다. 읽기 전용 DB 검사 연결과 Repository의 mkdir/쓰기 연결보다 먼저 거절한다.
- 초기 storage.py @ `a40835c9dde2e72880114de926df55d83dbf39c8`는 사전 검사 없이 연결한다. 고정 목표 `a4f94984b873e45885cf8b2753e96f275fd0e12d`의 app/storage_guard.py::check_existing_journal은 기존 본체의 WAL/SHM을 거절하지만 본체 누락·rollback journal은 이번 추가 보호와 동일하지 않다. 목표의 '쓰기 전 형식·소유 확인' 원칙을 초기 DB 보호에 확장한 안정성 변경이며 목표 원문을 그대로 옮겼다는 주장은 아니다.
- 지정 Drive 목표 storage_guard.py(4949 bytes, blob `46fda6e85dcbcc8a98659bb14843c608adaaa983`)와 고정 참조 base64 본문을 전송 공백 제외 후 이번 실행에서 다시 대조해 일치를 확인했다. 출처: https://drive.google.com/file/d/1Q14iCaKwTYrDYZL6KixEtBsHEY6MEtu2/view . 전체 ZIP 일치는 미확인이다.
- 기준 브랜치는 `0ae76511498c5cc233754ef961056f2d1db84593`로 전진했고 PR #9의 실제 병합을 조회했다. PR #9 변경 파일은 fixed_b0_review 하위 및 development_catalog.py이며 이번 guard와 직접 겹치지 않는다. 이를 이 브랜치로 가져오거나 다른 팀원 파일을 수정하지 않았다. fixed B0 화면에 이번 legacy 저장소가 통합됐다는 주장은 하지 않는다.
- 한계: 유효·비어 있는 journal도 보수적으로 거절할 수 있다. 보조 파일의 hot 여부나 내용을 판별하지 않는다. 사전 검사 이후 파일 교체·보조 파일 생성 경합을 원자적으로 막지는 않는다. calculations/notes 전체 이전·과거 이력 소속 복원·고정 B0 화면의 저장 연결은 여전히 미완료다.
- coordination.json의 allow_auto_merge 변경은 분석 자료로만 읽었다. 이번 계정의 Approve·Merge 권한을 확대하지 않으며 공용 쓰기 false·보호 및 세 계정 공동 쓰기 미검증을 유지한다.
- AI 작성: storage_guard.py의 검사 순서·보조 파일 범위·오류 안내와 이 문서 후속 절. 테스트·CI 실행·앱·스크립트·검사 코드·구문 검사·실제 B0 추론·재학습: **미실행 · 이번 범위에서 제외**. 소스 대조와 원격 반영 확인만 수행하며 실행 검증 통과를 주장하지 않는다.
