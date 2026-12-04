# VT 알람 ReviewDesk · 팀 작업 공간

팀 통합 코드와 검토 이력을 관리하는 `코드-수정-공간` 브랜치입니다.

[프로젝트 소개](https://github.com/sonhyeonbin03/Son_3-2) · [고정 B0 화면 안내](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/README.md) · [코드 전환 이력](https://github.com/sonhyeonbin03/Son_3-2/pulls?q=is%3Apr+is%3Amerged)

## 어디서 시작하나요?

| 경로 | 내용 |
|---|---|
| [fixed_b0_review/](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/) | train/val을 사용하는 고정 B0 검토 화면과 실행 안내 |
| [08_REVIEW_WEB/](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/) | 웹 진입점과 모드 선택 실행기 |
| [jo-baseline/](vt-migration/jo-baseline/) | 팀 통합 기준 코드와 단계별 전환 결과 |
| [STABILITY-MIGRATION.md](vt-migration/jo-baseline/STABILITY-MIGRATION.md) | 통합·보존 경계 기록 |

## 개발 검토 화면 실행

먼저 승인된 B0 모델 세트와 공식 train/val 데이터를 준비하고 [상세 안내](vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/README.md)의 경로 조건을 확인합니다. 아래 경로는 본인 PC의 실제 위치로 바꿉니다.

```powershell
Set-Location 'vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB'
.\run_windows.ps1 -Mode FixedB0 -WorkspaceRoot 'C:\VT-workspace' -DataRoot 'D:\VTaC\1.1' -Python 'C:\Python\python.exe'
```

개발 검토에는 **`-Mode FixedB0`를 명시**합니다. 상위 실행기의 인자 없는 기본 모드는 과거 동결 Test/B1 화면이며, 현재 개발 검토의 시작점으로 사용하지 않습니다. 위 명령을 실제 PC에서 새로 실행해 검증했다는 의미는 아닙니다.

## 작업 기준

- 공식 train/val과 고정 B0 계약을 유지합니다. Test 예측·파형 열람 및 새 계산은 별도 승인 범위입니다.
- 검토 의견은 공식 라벨·모델 결과와 구분하고, 원본·가중치·DB는 보존합니다.
- 모델 개선 코드는 로컬 비교 측정·개발 기록·Claude 최종 검토를 통과한 뒤 업로드합니다.
- GitHub의 팀 통합본, 기준 소스 사본, 현재 로컬 앱은 각각의 버전·검증 범위로 확인합니다.

과거 산출물 양식의 파일명은 보존되어 있습니다. 현재 프로젝트의 명칭과 범위는 프로젝트 소개와 위 검토 화면 안내를 기준으로 합니다.
