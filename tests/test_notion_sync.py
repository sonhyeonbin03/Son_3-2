"""Behavior tests use temporary real Git repositories and an in-memory Notion API."""
import copy
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "notion_sync", Path(__file__).resolve().parents[1] / "scripts/notion_sync.py")
sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync)
SOURCE = "1b83989e-b89a-440e-8b54-62f475324da5"
TASK_ID = "11111111-2222-3333-4444-555555555555"
REPO = "sonhyeonbin03/Son_3-2"


def task():
    return {"id": TASK_ID, "parent": {"data_source_id": SOURCE},
            "properties": {
                "Name": {"title": sync.rich_text("ECG 전처리")},
                "Assignee": {"people": [{"id": "u1", "name": "테스트 담당자"}]},
                "Due Date": {"date": {"start": "2026-11-10"}},
                "Status": {"select": {"name": "진행 예정"}},
                "GitHub 연동": {"checkbox": True}}}


def schema():
    result = {"properties": {k: {"type": v} for k, v in sync.PROPERTIES.items()}}
    result["properties"]["GitHub 제출 상태"]["select"] = {
        "options": [{"name": n} for n in ["미제출", "검토 중", "재검토 필요", "검토 완료"]]}
    return result


class FakeNotion:
    def __init__(self, page=None):
        self.value = page or task()
        self.writes = []

    def schema(self, _):
        return schema()

    def tasks(self, _):
        return [copy.deepcopy(self.value)]

    def page(self, _):
        return copy.deepcopy(self.value)

    def update(self, _, properties):
        self.writes.append(copy.deepcopy(properties))
        self.value["properties"].update(properties)
        return copy.deepcopy(self.value)


class GitIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "work"
        self.remote = Path(self.tmp.name) / "remote.git"
        subprocess.run(["git", "init", "--bare", str(self.remote)],
                       check=True, capture_output=True)
        self.root.mkdir()
        self.g("init", "-b", "main")
        self.g("config", "user.name", "Tester")
        self.g("config", "user.email", "test@example.invalid")
        self.g("remote", "add", "origin", str(self.remote))
        (self.root / "README.md").write_text("Original project\n")
        self.commit("initial")
        self.g("push", "-u", "origin", "main")
        self.notion = FakeNotion()

    def g(self, *args):
        return sync.git(*args, root=self.root)

    def commit(self, message):
        self.g("add", ".")
        self.g("commit", "-m", message)

    def run_sync(self):
        with patch("sys.stdout", new=io.StringIO()):
            sync.run(self.notion, REPO, SOURCE, "main", self.root)

    def upload(self, name="result.csv"):
        folder = self.root / sync.task_folder(TASK_ID)
        (folder / name).write_text("sample,value\n1,3\n")
        self.commit("team upload")
        self.g("push", "origin", "main")

    def test_create_and_repeat_without_duplicate_commits_or_writes(self):
        self.run_sync()
        head = self.g("rev-parse", "HEAD")
        self.assertTrue((self.root / sync.task_folder(TASK_ID) / "TASK.md").exists())
        self.assertEqual(self.g("show", "HEAD:README.md"), "Original project\n")
        self.assertEqual(sync.prop(self.notion.value, "GitHub 제출 상태", "select")["name"], "미제출")
        self.assertIsNone(sync.latest_upload(sync.task_folder(TASK_ID), self.root))
        self.run_sync()
        self.assertEqual(head, self.g("rev-parse", "HEAD"))
        self.assertEqual(len(self.notion.writes), 1)

    def test_upload_links_and_metadata_changes_preserve_review(self):
        self.run_sync()
        self.upload("한글 결과 #1.csv")
        self.run_sync()
        props = self.notion.value["properties"]
        self.assertEqual(props["GitHub 제출 상태"]["select"]["name"], "검토 중")
        self.assertEqual(props["Status"]["select"]["name"], "진행 예정")
        url = props["GitHub 파일"]["rich_text"][0]["text"]["link"]["url"]
        self.assertIn("%23", url)
        original_commit = props["GitHub 최근 커밋"]["url"]
        props["GitHub 제출 상태"] = {"select": {"name": "검토 완료"}}
        props["Due Date"] = {"date": {"start": "2026-11-12"}}
        props["Name"] = {"title": sync.rich_text("바뀐 업무명")}
        self.run_sync()
        self.assertEqual(props["GitHub 최근 커밋"]["url"], original_commit)
        self.assertEqual(props["GitHub 제출 상태"]["select"]["name"], "검토 완료")
        self.assertEqual(len(list((self.root / "tasks").iterdir())), 1)

    def test_new_upload_after_approval_requests_review(self):
        self.run_sync()
        self.upload()
        self.run_sync()
        props = self.notion.value["properties"]
        props["GitHub 제출 상태"] = {"select": {"name": "검토 완료"}}
        props["Status"] = {"select": {"name": "완료"}}
        self.upload("second.txt")
        self.run_sync()
        self.assertEqual(props["GitHub 제출 상태"]["select"]["name"], "재검토 필요")
        self.assertEqual(props["Status"]["select"]["name"], "완료")

    def test_deleted_last_file_is_visible_and_not_called_complete(self):
        self.run_sync()
        self.upload()
        self.run_sync()
        self.g("rm", sync.task_folder(TASK_ID) + "/result.csv")
        self.g("commit", "-m", "remove result")
        self.g("push", "origin", "main")
        self.run_sync()
        props = self.notion.value["properties"]
        self.assertEqual(props["GitHub 제출 상태"]["select"]["name"], "재검토 필요")
        self.assertIn("결과물 없음", sync.plain(props["GitHub 파일"]["rich_text"]))

    def test_unchecked_task_creates_nothing(self):
        self.notion.value["properties"]["GitHub 연동"] = {"checkbox": False}
        self.run_sync()
        self.assertFalse((self.root / "tasks").exists())
        self.assertFalse(self.notion.writes)

    def test_dirty_checkout_and_unmanaged_brief_are_preserved(self):
        (self.root / "other.txt").write_text("do not stage")
        with self.assertRaises(sync.SyncError):
            self.run_sync()
        (self.root / "other.txt").unlink()
        folder = self.root / sync.task_folder(TASK_ID)
        folder.mkdir(parents=True)
        (folder / "TASK.md").write_text("Team document")
        self.commit("existing team file")
        with self.assertRaises(sync.SyncError):
            self.run_sync()
        self.assertEqual((folder / "TASK.md").read_text(), "Team document")

    def test_symlink_traversal_is_rejected(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (self.root / "tasks").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(sync.SyncError):
            sync.write_brief(task(), self.root)
        self.assertEqual(list(outside.iterdir()), [])

    def test_concurrent_remote_commit_never_force_pushes_or_updates_notion(self):
        other = Path(self.tmp.name) / "other"
        subprocess.run(["git", "clone", "-b", "main", str(self.remote), str(other)],
                       check=True, capture_output=True)
        sync.git("config", "user.name", "Other", root=other)
        sync.git("config", "user.email", "other@example.invalid", root=other)
        (other / "new.txt").write_text("concurrent")
        sync.git("add", ".", root=other)
        sync.git("commit", "-m", "concurrent", root=other)
        sync.git("push", "origin", "main", root=other)
        with self.assertRaises(sync.SyncError):
            self.run_sync()
        self.assertEqual(self.notion.writes, [])


class APITests(unittest.TestCase):
    def test_query_follows_pagination_and_checkbox_filter(self):
        api = sync.Notion("not-a-real-token")
        pages = [{"results": [task()], "has_more": True, "next_cursor": "cursor2"},
                 {"results": [task()], "has_more": False}]
        with patch.object(api, "request", side_effect=pages) as request:
            self.assertEqual(len(list(api.tasks(SOURCE))), 2)
            self.assertEqual(request.call_args.args[2]["start_cursor"], "cursor2")
            self.assertTrue(request.call_args.args[2]["filter"]["checkbox"]["equals"])

    def test_schema_drift_fails_before_any_write(self):
        changed = schema()
        changed["properties"]["GitHub 연동"]["type"] = "rich_text"
        with self.assertRaises(sync.SyncError):
            sync.validate_schema(changed)

    def test_disabled_or_moved_page_is_not_active(self):
        page = task()
        page["parent"]["data_source_id"] = "elsewhere"
        self.assertFalse(sync.active(page, SOURCE))
        page = task()
        page["in_trash"] = True
        self.assertFalse(sync.active(page, SOURCE))

    def test_missing_secret_reports_setup_without_network(self):
        with patch.dict("os.environ", {"NOTION_TOKEN": ""}), patch("sys.argv", ["sync"]):
            with self.assertRaisesRegex(sync.SyncError, "NOTION_TOKEN"):
                sync.main()


if __name__ == "__main__":
    unittest.main()
