#!/usr/bin/env python3
"""Opt-in Notion task folders and GitHub file links; Python standard library only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import UUID


REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- notion-task-sync:managed:v1 -->"
PROPERTIES = {
    "Name": "title", "Assignee": "people", "Due Date": "date",
    "Status": "select", "Priority": "select", "GitHub 연동": "checkbox",
    "GitHub 폴더": "url", "GitHub 최근 커밋": "url", "GitHub 파일": "rich_text",
    "GitHub 반영 시각": "date", "GitHub 동기화": "rich_text",
    "GitHub 제출 상태": "select",
}


class SyncError(Exception):
    """An actionable error safe to print without credentials or response bodies."""


class Notion:
    def __init__(self, token: str):
        self.token = token

    def request(self, method: str, path: str, body=None):
        # Only fixed API-relative paths are accepted; no token-bearing arbitrary URLs.
        if not path.startswith("/") or path.startswith("//"):
            raise SyncError("Invalid Notion API path")
        headers = {"Authorization": f"Bearer {self.token}",
                   "Notion-Version": "2025-09-03", "Content-Type": "application/json"}
        payload = json.dumps(body).encode() if body is not None else None
        for attempt in range(5):
            try:
                with urlopen(Request("https://api.notion.com/v1" + path,
                                     data=payload, headers=headers, method=method),
                             timeout=30) as response:
                    result = json.load(response)
                time.sleep(0.35)  # Respect Notion's average request rate.
                return result
            except HTTPError as exc:
                if (exc.code == 429 or exc.code >= 500) and attempt < 4:
                    try:
                        delay = float(exc.headers.get("Retry-After", 2 ** attempt))
                    except (ValueError, TypeError):
                        delay = 2 ** attempt
                    time.sleep(min(max(delay, 1), 30))
                    continue
                raise SyncError(f"Notion HTTP {exc.code}: 연결 권한·토큰·속성을 확인하세요.") from None
            except (URLError, TimeoutError):
                if attempt == 4:
                    raise SyncError("Notion 연결 시간 초과. 다음 실행에서 재시도하세요.") from None
                time.sleep(2 ** attempt)
        raise SyncError("Notion request failed")

    def schema(self, source: str):
        return self.request("GET", f"/data_sources/{source}")

    def tasks(self, source: str):
        cursor = None
        while True:
            body = {"page_size": 100,
                    "filter": {"property": "GitHub 연동", "checkbox": {"equals": True}}}
            if cursor:
                body["start_cursor"] = cursor
            page = self.request("POST", f"/data_sources/{source}/query", body)
            yield from page["results"]
            if not page.get("has_more"):
                return
            cursor = page.get("next_cursor")
            if not cursor:
                raise SyncError("Notion pagination cursor missing")

    def page(self, task_id: str):
        return self.request("GET", f"/pages/{task_id}")

    def update(self, task_id: str, properties: dict):
        return self.request("PATCH", f"/pages/{task_id}", {"properties": properties})


def git(*args: str, root: Path = REPO_ROOT) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True)
    if result.returncode:
        # Avoid printing a remote URL or a credential-bearing git error.
        raise SyncError(f"git {args[0]} 실패. 저장소 권한 또는 동시 변경을 확인하세요.")
    return result.stdout.decode("utf-8")


def rich_text(text: str, url: str | None = None) -> list:
    chunks = []
    for start in range(0, len(text), 1900):
        item = {"type": "text", "text": {"content": text[start:start + 1900]}}
        if url:
            item["text"]["link"] = {"url": url}
        chunks.append(item)
    return chunks


def plain(items: list) -> str:
    return "".join(item.get("plain_text", item.get("text", {}).get("content", ""))
                   for item in items)


def prop(page: dict, name: str, kind: str):
    return page.get("properties", {}).get(name, {}).get(kind)


def task_folder(task_id: str) -> str:
    # Full UUID keeps folder identity stable across titles, owners and due dates.
    return f"tasks/TASK-{UUID(task_id).hex}"


def cell(value: str) -> str:
    return re.sub(r"[\r\n]+", " ", str(value)).replace("|", "\\|")


def brief(page: dict) -> str:
    owners = ", ".join(p.get("name") or p["id"] for p in
                       (prop(page, "Assignee", "people") or [])) or "미정"
    date = prop(page, "Due Date", "date") or {}
    due = date.get("start", "미정")
    if date.get("end"):
        due += " ~ " + date["end"]
    title = cell(plain(prop(page, "Name", "title") or []) or "제목 없음")
    status = (prop(page, "Status", "select") or {}).get("name", "미정")
    priority = (prop(page, "Priority", "select") or {}).get("name", "미정")
    # Canonical URL derives from the verified page ID rather than user-controlled text.
    url = "https://www.notion.so/" + UUID(page["id"]).hex
    return (f"{MARKER}\n# {title}\n\n"
            f"[Notion 업무 원문]({url})\n\n"
            "| 항목 | 내용 |\n|---|---|\n"
            f"| 담당자 | {cell(owners)} |\n| 일정 | {cell(due)} |\n"
            f"| 진행 상태 | {cell(status)} |\n| 우선순위 | {cell(priority)} |\n\n"
            "업무 목적·요구사항·완료 조건은 위 Notion 업무 원문에 작성하세요.\n"
            "결과물은 이 폴더에 추가하고 main 브랜치에 반영하세요.\n"
            "이 TASK.md는 자동 갱신됩니다. 팀원의 문서는 README.md 등 별도 파일에 작성하세요.\n"
            "파일이 반영되면 GitHub 제출 상태가 검토 중으로 표시되며, 업무 완료는 사람이 판단합니다.\n")


def write_brief(page: dict, root: Path = REPO_ROOT) -> str | None:
    relative = task_folder(page["id"]) + "/TASK.md"
    path = root / relative
    # Refuse symlink traversal, including any existing ancestor directory.
    for candidate in [path, *path.parents]:
        if candidate == root.parent:
            break
        if candidate.is_symlink():
            raise SyncError("업무 폴더의 심볼릭 링크 때문에 자동 쓰기를 중단했습니다.")
    text = brief(page)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if not old.startswith(MARKER + "\n"):
            raise SyncError("기존 TASK.md가 자동 관리 파일이 아니므로 덮어쓰지 않았습니다.")
        if old == text:
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return relative


def files_in_task(folder: str, root: Path = REPO_ROOT) -> list[str]:
    output = git("ls-tree", "-rz", "--name-only", "HEAD", "--", folder + "/", root=root)
    return sorted(p for p in output.split("\0") if p and p != folder + "/TASK.md")


def latest_upload(folder: str, root: Path = REPO_ROOT) -> str | None:
    # TASK.md-only bot commits must never be mistaken for a team submission.
    return git("log", "-1", "--format=%H", "--", folder + "/",
               ":(exclude)" + folder + "/TASK.md", root=root).strip() or None


def canonical_rich(items: list) -> list:
    return [(i.get("text", {}).get("content", i.get("plain_text", "")),
             (i.get("text", {}).get("link") or {}).get("url")) for i in items]


def make_patch(page: dict, repo: str, branch: str, files: list[str], sha: str | None) -> dict:
    folder = task_folder(page["id"])
    base = f"https://github.com/{repo}"
    folder_url = f"{base}/tree/{quote(branch, safe='')}/{folder}"
    commit_url = f"{base}/commit/{sha}" if sha else None
    file_text = []
    for path in files[:20]:
        # Fixed commit link is an audit trail, folder link always opens the latest state.
        url = f"{base}/blob/{sha}/{quote(path, safe='/')}"
        file_text.extend(rich_text(path[len(folder) + 1:] + "\n", url))
    if len(files) > 20:
        file_text.extend(rich_text(f"외 {len(files) - 20}개: 폴더에서 확인", folder_url))
    if not files:
        file_text = rich_text("결과물 없음 · TASK.md는 자동 안내 파일입니다.")

    old_commit = prop(page, "GitHub 최근 커밋", "url")
    submission = (prop(page, "GitHub 제출 상태", "select") or {}).get("name")
    work_status = (prop(page, "Status", "select") or {}).get("name")
    new_upload = bool(sha and commit_url != old_commit)
    if new_upload:
        submission = ("재검토 필요" if work_status == "완료" or submission == "검토 완료"
                      else "검토 중") if files else "재검토 필요"
    elif not submission:
        submission = "미제출"
    message = (f"파일 {len(files)}개 연결" if files else "폴더 준비 · 결과물 없음")
    expected = {"GitHub 폴더": {"url": folder_url},
                "GitHub 최근 커밋": {"url": commit_url},
                "GitHub 파일": {"rich_text": file_text},
                "GitHub 동기화": {"rich_text": rich_text(message)},
                "GitHub 제출 상태": {"select": {"name": submission}}}
    patch = {}
    for name, value in expected.items():
        kind, wanted = next(iter(value.items()))
        current = prop(page, name, kind)
        if kind == "rich_text":
            changed = canonical_rich(current or []) != canonical_rich(wanted)
        elif kind == "select":
            changed = (current or {}).get("name") != wanted["name"]
        else:
            changed = current != wanted
        if changed:
            patch[name] = value
    if patch:
        patch["GitHub 반영 시각"] = {"date": {"start": datetime.now(timezone.utc).isoformat()}}
    return patch


def validate_schema(schema: dict):
    properties = schema.get("properties", {})
    wrong = [name for name, kind in PROPERTIES.items()
             if properties.get(name, {}).get("type") != kind]
    if wrong:
        raise SyncError("Notion 속성 이름/유형 확인 필요: " + ", ".join(wrong))
    options = {i["name"] for i in properties["GitHub 제출 상태"]["select"]["options"]}
    if not {"미제출", "검토 중", "재검토 필요", "검토 완료"}.issubset(options):
        raise SyncError("GitHub 제출 상태 옵션이 변경되었습니다.")


def active(page: dict, source: str) -> bool:
    return (not page.get("archived") and not page.get("in_trash")
            and page.get("parent", {}).get("data_source_id") == source
            and prop(page, "GitHub 연동", "checkbox") is True)


def run(notion: Notion, repo: str, source: str, branch: str, root: Path = REPO_ROOT):
    validate_schema(notion.schema(source))
    # Never stage unrelated files from a developer's working tree.
    if git("status", "--porcelain", root=root).strip():
        raise SyncError("깨끗한 git 작업 폴더에서 실행하세요.")
    tasks = [p for p in notion.tasks(source) if active(p, source)]
    changed = []
    for page in tasks:
        path = write_brief(page, root)
        if path:
            changed.append(path)
    if changed:
        git("add", "--", *changed, root=root)
        git("-c", "user.name=github-actions[bot]", "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-m", "chore: sync Notion task briefs [skip ci]", root=root)
        # Fast-forward only. A concurrent push fails safely; the next run retries.
        git("push", "origin", f"HEAD:refs/heads/{branch}", root=root)
    updated = 0
    failures = []
    for page in tasks:
        try:
            current = notion.page(page["id"])
            if not active(current, source):
                continue  # User disabled/moved/archived a task while this run was active.
            folder = task_folder(current["id"])
            files = files_in_task(folder, root)
            sha = latest_upload(folder, root)
            patch = make_patch(current, repo, branch, files, sha)
            if patch:
                notion.update(current["id"], patch)
                verified = notion.page(current["id"])
                for name, wanted in patch.items():
                    if name == "GitHub 반영 시각":
                        continue
                    kind, value = next(iter(wanted.items()))
                    actual = prop(verified, name, kind)
                    if kind == "rich_text":
                        matches = canonical_rich(actual or []) == canonical_rich(value)
                    elif kind == "select":
                        matches = (actual or {}).get("name") == value["name"]
                    else:
                        matches = actual == value
                    if not matches:
                        raise SyncError("Notion 저장 후 검증 불일치. 동시 편집 여부를 확인하세요.")
                updated += 1
        except SyncError as exc:
            failures.append(str(exc))
    summary = f"연동 업무 {len(tasks)}개 · 안내 파일 변경 {len(changed)}개 · Notion 갱신 {updated}개"
    print(summary)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as out:
            out.write("## Notion ↔ GitHub\n\n" + summary + "\n")
    if failures:
        raise SyncError(f"{len(failures)}개 업무 갱신 실패: " + failures[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / ".github/notion-sync.json"))
    args = parser.parse_args()
    token = os.environ.get("NOTION_TOKEN", "").strip()
    if not token:
        raise SyncError("NOTION_TOKEN이 없습니다. docs/NOTION_GITHUB_SETUP.md를 따라 설정하세요.")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    repo = config["repository"]
    source = str(UUID(config["data_source_id"]))
    branch = config["branch"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise SyncError("Invalid repository")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", branch) or branch.startswith("-"):
        raise SyncError("Invalid branch")
    if os.environ.get("GITHUB_REPOSITORY", repo) != repo:
        raise SyncError("설정된 저장소와 실행 저장소가 다릅니다.")
    run(Notion(token), repo, source, branch)


if __name__ == "__main__":
    try:
        main()
    except (SyncError, ValueError, KeyError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        sys.exit(1)
