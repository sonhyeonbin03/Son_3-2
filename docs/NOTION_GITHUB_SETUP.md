# Notion ↔ GitHub 팀 프로젝트 연동

학업 홈의 PDF·반복 수업 자동화도 사용하려면 [학업 자동화 안내](ACADEMIC_SETUP.md)를 함께 적용하세요. 학업 공간에는 콘텐츠 삽입 권한과 별도의 접근 허용이 추가로 필요합니다.

## 현재 연결 대상

- 저장소: `sonhyeonbin03/Son_3-2`, 기준 브랜치: `main`
- [Notion 팀 작업](https://app.notion.com/p/1a5406449c9940d8ad2d87d135ebe8d1)
- 데이터 소스 ID: `1b83989e-b89a-440e-8b54-62f475324da5`
- 설정 파일: `.github/notion-sync.json`

## 구현된 동작

| 시작점 | 반영 내용 |
|---|---|
| 업무의 `GitHub 연동` 체크 | `tasks/TASK-<업무 전체 ID>/TASK.md` 생성 |
| 제목·담당자·마감일·상태·우선순위 변경 | 같은 폴더의 TASK.md 갱신 |
| main의 업무 폴더에 파일 추가·변경 | Notion에 파일 링크·커밋·반영 시각 기록, 제출 상태 `검토 중` |
| 검토 완료/업무 완료 후 새 파일 변경 | `GitHub 제출 상태`를 `재검토 필요`로 표시 |
| 결과물 삭제 | 현재 파일 목록 갱신, 마지막 파일 삭제 시 `재검토 필요` |
| 체크 해제 | 이후 동기화 중지. 기존 폴더와 링크는 보존 |

이번 버전은 **파일 원본을 GitHub에 두고 Notion에 링크와 파일 목록을 반영**합니다.
파일 본문을 Notion 본문으로 복제하거나 PDF·이미지를 재업로드하지 않습니다.
임의 파일을 실행하거나 AI로 자동 해석하지 않습니다.
GitHub Issue 생성/담당자 자동 지정은 포함하지 않습니다. 업무 담당자는 Notion과 TASK.md에서 확인합니다.
원래 `Status` 속성은 자동 변경하지 않습니다. 파일 업로드와 업무 완료를 분리했습니다.

## 최초 설정: Notion 비밀키 한 번 등록

ChatGPT에 연결한 Notion 권한은 GitHub Actions에 자동 전달되지 않습니다.
GitHub에서 실행되는 프로그램에는 별도의 Notion 연결용 비밀키가 필요합니다.
비밀키를 채팅, 저장소 파일, Notion 본문에 붙여넣지 마세요.

1. [Notion 연결 관리](https://www.notion.so/profile/integrations)에서 이 워크스페이스용 내부 연결을 만듭니다. 이름 예: `Son_3-2 Sync`.
2. 콘텐츠 **읽기와 업데이트** 권한을 허용합니다. 새 페이지 생성은 필요하지 않습니다. 담당자 이름을 읽을 수 있는 사용자 정보 권한도 허용합니다(이메일 접근은 불필요).
3. `팀 작업` 데이터베이스의 연결 메뉴에서 이 연결에 접근 권한을 부여합니다. 연결 설정의 콘텐츠 접근 메뉴를 사용할 수도 있습니다.
4. 연결의 API 비밀키를 복사합니다.
5. [GitHub Actions 비밀키 설정](https://github.com/sonhyeonbin03/Son_3-2/settings/secrets/actions)에 들어갑니다.
6. `New repository secret`을 선택하고 Name에 **`NOTION_TOKEN`**, Secret에 비밀키를 넣고 저장합니다.
7. [Notion task sync 실행 화면](https://github.com/sonhyeonbin03/Son_3-2/actions/workflows/notion-sync.yml)에서 `Run workflow` → `main`으로 한 번 실행합니다.

GitHub 토큰은 Actions의 기본 `GITHUB_TOKEN`을 사용하므로 별도 GitHub 비밀키가 필요하지 않습니다.
워크플로는 `contents: write`를 요청합니다. 조직 정책이 쓰기를 제한하거나 main이 보호되면 실행이 실패할 수 있습니다.
GitHub Actions가 비활성화되어 있다면 저장소 Actions 화면에서 활성화해야 합니다.

## 팀장이 사용하는 순서

1. Notion 업무를 만들고 제목·담당자·기한·본문의 완료 조건을 작성합니다.
2. `GitHub 연동`을 체크합니다. 담당자·기한을 아직 정하지 않아도 폴더는 만들어지며 `미정`으로 표시됩니다.
3. 약 10분 주기의 다음 실행 후 `GitHub 폴더`를 확인합니다. 수동 실행도 가능합니다.
4. 팀원이 해당 폴더에 파일을 올리고 main에 반영합니다.
5. `GitHub 파일`에서 결과물을 검토하고 `GitHub 제출 상태`를 `검토 완료`로 바꿉니다.
6. 과제 완료 조건까지 충족했다면 기존 `Status`를 사람이 `완료`로 바꿉니다.

## 팀원이 파일을 올리는 방법

- 웹: 업무의 `GitHub 폴더` → `Add file` → `Upload files` → 커밋합니다.
- Git: 저장소를 pull한 뒤 해당 폴더 안에서 작업하고 commit/push합니다.
- 다른 브랜치를 이용하면 main으로 병합한 뒤 동기화됩니다.
- `TASK.md`는 자동 관리 파일입니다. 결과물은 별도 파일로 저장하세요.
- 팀원은 이 비공개 GitHub 저장소의 접근 권한과 Notion 팀 작업 접근 권한을 각각 받아야 합니다. 한쪽 공유가 다른 쪽 권한을 부여하지 않습니다.

## 주기·비용·보존

- GitHub → Notion: main에 관련 변경이 push되면 실행됩니다. Actions 대기열에 따라 지연될 수 있습니다.
- Notion → GitHub: 매시 7·17·27·37·47·57분(UTC 기준, 간격 10분)에 확인합니다. 정시 보장이나 즉시 동기화는 아닙니다.
- 별도 상시 서버는 필요하지 않지만 비공개 저장소 Actions 실행량에 포함됩니다. 사용량·요금은 계정의 Actions 설정에서 확인하세요.
- 폴더 생성용 봇 커밋이 다시 동기화를 반복하지 않도록 설계했습니다.
- 파일 링크는 확인 당시 커밋을 가리킵니다. 폴더 링크는 최신 main을 가리킵니다.
- 파일이 20개를 넘으면 앞 20개와 전체 폴더 링크를 표시합니다.
- 업무 삭제·보관·체크 해제는 기존 GitHub 폴더를 삭제하지 않습니다.
- 비밀키 오류나 동시 push 실패는 Actions에 표시됩니다. 자동 재실행 또는 수동 실행 시 최신 상태로 다시 처리합니다.

## 실행 확인과 문제 해결

| 증상 | 확인할 것 |
|---|---|
| NOTION_TOKEN 없음 | repository secret 이름과 값 등록 여부 |
| Notion HTTP 401 | 비밀키 유효 여부 |
| Notion HTTP 403/404 | 같은 워크스페이스인지, 팀 작업에 연결 접근을 허용했는지 |
| 속성 이름/유형 오류 | Notion 연동용 속성의 이름이나 유형 변경 여부 |
| 폴더 미생성 | 체크 여부, 실행 화면의 오류, main 브랜치 확인 |
| 파일 미반영 | 업무 폴더 내부인지, main에 반영됐는지 확인 |
| git push 실패 | Actions 쓰기 권한·브랜치 보호·동시 변경 확인 |

실행 결과의 Summary에서 처리 업무·안내 파일 변경·Notion 갱신 수를 확인할 수 있습니다.
비밀키를 등록하지 않았다면 테스트만 실행하고 실제 동기화는 건너뜁니다. 이때 실행이 초록색이어도 연동 성공을 뜻하지 않으며, Summary에 설정 대기가 표시됩니다.
로컬 검증은 `python -m unittest discover -s tests -v`로 실행합니다. 실제 비밀키나 외부 서비스가 필요하지 않습니다.

## 확장할 수 있는 기능

GitHub Issue/PR 연결, 팀원 계정 매핑, 선택한 Markdown 본문 반영, 웹훅 기반 빠른 동기화는 이후 범위로 남겨두었습니다.

## 공식 문서

- [Notion API 인증](https://developers.notion.com/reference/intro)
- [Notion 데이터 소스 조회](https://developers.notion.com/reference/query-a-data-source)
- [Notion 페이지 업데이트](https://developers.notion.com/reference/patch-page)
- [GitHub Actions 실행 조건](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)

