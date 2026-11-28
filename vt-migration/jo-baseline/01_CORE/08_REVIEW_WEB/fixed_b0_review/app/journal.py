"""Immutable calculation snapshots and human-note revisions in a local SQLite journal."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from app.controller import serializable
from app.settings import ASSESSMENTS, STATUSES
from app.storage_guard import checked_folder, check_existing_journal, owner_metadata, StorageProtectionError


class JournalError(Exception):
    pass


class Journal:
    def __init__(self, path):
        source = Path(path)
        try:
            self.path = checked_folder(source.parent) / source.name
            check_existing_journal(self.path)
        except StorageProtectionError as exc:
            raise JournalError(str(exc)) from exc
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS calculations(
                calculation_id TEXT PRIMARY KEY, record_id TEXT NOT NULL, event_id TEXT NOT NULL,
                created_utc TEXT NOT NULL, signature TEXT NOT NULL, context_json TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS calculations_event ON calculations(record_id,event_id,created_utc);
            CREATE TABLE IF NOT EXISTS notes(
                revision_id TEXT PRIMARY KEY, record_id TEXT NOT NULL, event_id TEXT NOT NULL,
                created_utc TEXT NOT NULL, status TEXT NOT NULL, assessment TEXT,
                note TEXT NOT NULL, calculation_id TEXT NOT NULL REFERENCES calculations(calculation_id));
            CREATE INDEX IF NOT EXISTS notes_event ON notes(record_id,event_id,created_utc);
            CREATE TABLE IF NOT EXISTS journal_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            """)
            db.executemany("INSERT OR IGNORE INTO journal_metadata(key,value) VALUES(?,?)", owner_metadata().items())

    @contextmanager
    def transaction(self):
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db
            db.commit()
        except (sqlite3.Error, OSError, ValueError) as exc:
            if db is not None:
                db.rollback()
            raise JournalError(f"검토 기록을 처리하지 못했습니다: {exc}") from exc
        finally:
            if db is not None:
                db.close()

    def remember(self, context, signature):
        identity = uuid4().hex
        event = context["event"]
        payload = json.dumps(serializable(context), ensure_ascii=False, allow_nan=False)
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT calculation_id FROM calculations WHERE record_id=? AND event_id=? AND signature=?",
                (event["record"], event["event"], signature),
            ).fetchone()
            if previous is not None:
                return previous["calculation_id"]
            db.execute("INSERT INTO calculations VALUES(?,?,?,?,?,?)", (identity, event["record"], event["event"],
                       datetime.now(timezone.utc).isoformat(timespec="microseconds"), signature, payload))
        return identity

    def add_note(self, record, event, status, assessment, note, calculation_id):
        if status not in STATUSES or assessment not in ASSESSMENTS:
            raise JournalError("검토 상태와 검토자 판단을 다시 선택해 주세요.")
        if status == "검토 완료" and assessment == ASSESSMENTS[0]:
            raise JournalError("검토 완료로 저장하려면 검토자 판단을 선택해 주세요.")
        identity = uuid4().hex
        with self.transaction() as db:
            row = db.execute("SELECT record_id,event_id FROM calculations WHERE calculation_id=?", (calculation_id,)).fetchone()
            if row is None or (row["record_id"], row["event_id"]) != (record, event):
                raise JournalError("현재 경보의 분석 조건을 먼저 저장해야 합니다.")
            db.execute("INSERT INTO notes VALUES(?,?,?,?,?,?,?,?)", (identity, record, event,
                       datetime.now(timezone.utc).isoformat(timespec="microseconds"), status,
                       None if assessment == ASSESSMENTS[0] else assessment, str(note), calculation_id))
        return identity

    def notes_for(self, record, event):
        with self.transaction() as db:
            rows = db.execute("SELECT n.*,c.context_json FROM notes n JOIN calculations c USING(calculation_id) WHERE n.record_id=? AND n.event_id=? ORDER BY n.created_utc DESC,n.revision_id DESC", (record, event)).fetchall()
        return [dict(row) for row in rows]

    def calculations_for(self, record, event):
        with self.transaction() as db:
            rows = db.execute("SELECT * FROM calculations WHERE record_id=? AND event_id=? ORDER BY created_utc DESC,calculation_id DESC", (record, event)).fetchall()
        return [dict(row) for row in rows]

    def status_index(self):
        with self.transaction() as db:
            rows = db.execute("SELECT record_id,event_id,status FROM notes ORDER BY created_utc,revision_id").fetchall()
        return {(row["record_id"], row["event_id"]): row["status"] for row in rows}

    def export(self, record, event):
        return json.dumps({"record": record, "event": event, "notes": self.notes_for(record, event),
                           "calculations": self.calculations_for(record, event)}, ensure_ascii=False, indent=2)
