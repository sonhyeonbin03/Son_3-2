"""Preservation regressions: denied targets never create folders or modify foreign DBs."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app import settings, storage_guard
from app.journal import Journal, JournalError


@pytest.mark.parametrize("relative", [
    "코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0/outputs/ui_old",
    "코드/VT_ReviewDesk/v1.4.0/outputs/ui_other",
    "데이터셋/VTaC/1.1/new_review",
    "공통환경/new_review",
    "배포/new_review",
])
def test_project_foreign_folders_rejected_before_mkdir(relative):
    workspace = storage_guard.workspace_root()
    configured = settings.Settings(ROOT, workspace/"데이터셋"/"VTaC"/"1.1", state_override=workspace/relative)
    with patch.object(Path, "mkdir", side_effect=AssertionError("must reject before directory write")):
        with pytest.raises(storage_guard.StorageProtectionError):
            settings.review_directory(configured)


def test_resolved_parent_traversal_cannot_escape_release_outputs():
    target = ROOT/"outputs"/".."/".."/"v1.2.0"/"outputs"/"ui_old"
    with patch.object(Path, "mkdir", side_effect=AssertionError("must reject before directory write")):
        with pytest.raises(storage_guard.StorageProtectionError):
            settings.review_directory(settings.Settings(ROOT, ROOT/"source", state_override=target))


def test_direct_journal_cannot_open_original_release():
    target = storage_guard.workspace_root()/"코드"/"00_팀통합본"/"VT_경보검토보조"/"v1"/"1.2"/"1.2.0"/"outputs"/"ui_protected"/"review_desk.sqlite3"
    with patch.object(Path, "mkdir", side_effect=AssertionError("must reject before directory write")), patch.object(sqlite3, "connect", side_effect=AssertionError("must reject before DB connection")):
        with pytest.raises(JournalError):
            Journal(target)


def test_existing_external_old_db_is_inspected_without_modification(tmp_path):
    path = tmp_path/"review_desk.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE calculations(context_json TEXT)")
        db.execute("CREATE TABLE notes(note TEXT)")
        db.execute("INSERT INTO calculations VALUES(?)", (json.dumps({"app_version":"1.2.0"}),))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    listing = sorted(p.name for p in tmp_path.iterdir())
    with patch.object(Path, "mkdir", side_effect=AssertionError("must reject before directory write")):
        with pytest.raises(storage_guard.StorageProtectionError):
            settings.review_directory(settings.Settings(ROOT, tmp_path/"source", state_override=tmp_path))
    with pytest.raises(JournalError):
        Journal(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == listing


def test_unknown_existing_external_db_is_not_claimed(tmp_path):
    path = tmp_path/"review_desk.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE unrelated(value TEXT)")
    before = path.read_bytes()
    with pytest.raises(JournalError):
        Journal(path)
    assert path.read_bytes() == before


def test_new_external_temp_journal_has_versioned_ownership(tmp_path):
    target = tmp_path/"new_store"
    result = settings.review_directory(settings.Settings(ROOT, tmp_path/"source", state_override=target))
    journal = Journal(result/"review_desk.sqlite3")
    context = {"app_version":"1.3.0", "event":{"record":"r","event":"e"}}
    journal.remember(context,"signature")
    assert len(Journal(journal.path).calculations_for("r","e")) == 1
    with sqlite3.connect(journal.path) as db:
        metadata = dict(db.execute("SELECT key,value FROM journal_metadata"))
    assert metadata == storage_guard.owner_metadata()


def test_legacy_v130_context_is_preserved_when_metadata_is_added(tmp_path):
    path = tmp_path/"review_desk.sqlite3"
    context = {"app_version":"1.3.0", "event":{"record":"r","event":"e"}, "comparison":{"score":None}}
    payload = json.dumps(context)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE calculations(calculation_id TEXT PRIMARY KEY,record_id TEXT,event_id TEXT,created_utc TEXT,signature TEXT,context_json TEXT)")
        db.execute("CREATE TABLE notes(revision_id TEXT PRIMARY KEY,record_id TEXT,event_id TEXT,created_utc TEXT,status TEXT,assessment TEXT,note TEXT,calculation_id TEXT)")
        db.execute("INSERT INTO calculations VALUES('old','r','e','then','signature',?)",(payload,))
    journal = Journal(path)
    assert journal.calculations_for("r","e")[0]["context_json"] == payload
    assert journal.notes_for("r","e") == []


def test_data_root_outside_project_is_protected(tmp_path):
    source = tmp_path/"external_source"
    target = source/"review_store"
    with patch.object(Path, "mkdir", side_effect=AssertionError("must reject before directory write")):
        with pytest.raises(storage_guard.StorageProtectionError):
            settings.review_directory(settings.Settings(ROOT, source, state_override=target))
