"""Separate human feedback database. Frozen model and official evaluation are never mutated."""
from __future__ import annotations
import csv
import io
import sqlite3
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path

STATUSES=('미검토','검토 중','검토 완료')
ASSESSMENTS=('판정 보류','VT 의심','비VT 의심','확인 불가')
CONFIDENCES=('선택 안 함','낮음','보통','높음')


def utcnow():return datetime.now(timezone.utc).isoformat()

class ReviewRepository:
    def __init__(self,path:Path):
        self.path=Path(path).expanduser()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('''CREATE TABLE IF NOT EXISTS reviews(
              event TEXT PRIMARY KEY, record TEXT NOT NULL, status TEXT NOT NULL,
              assessment TEXT NOT NULL, confidence TEXT NOT NULL, note TEXT NOT NULL,
              retrain_candidate INTEGER NOT NULL DEFAULT 0,
              created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS review_history(
              id INTEGER PRIMARY KEY AUTOINCREMENT, event TEXT NOT NULL, changed_utc TEXT NOT NULL,
              status TEXT NOT NULL, assessment TEXT NOT NULL, confidence TEXT NOT NULL,
              note TEXT NOT NULL, retrain_candidate INTEGER NOT NULL DEFAULT 0)''')

    @contextmanager
    def _db(self):
        conn=sqlite3.connect(self.path,timeout=10)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def save(self,event:str,record:str,status:str,assessment:str,confidence:str,note:str,retrain_candidate:bool=False)->dict:
        if status not in STATUSES:raise ValueError('검토 상태 오류')
        if assessment not in ASSESSMENTS:raise ValueError('검토 의견 오류')
        if confidence not in CONFIDENCES:raise ValueError('확신도 오류')
        if len(note)>3000:raise ValueError('메모는 3000자 이하여야 합니다')
        if len(event)>60 or not event or len(record)>60 or not record:raise ValueError('이벤트 ID 오류')
        now=utcnow()
        with self._db() as db:
            prev=db.execute('SELECT created_utc FROM reviews WHERE event=?',(event,)).fetchone()
            created=prev[0] if prev else now
            db.execute('''INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(event) DO UPDATE SET record=excluded.record,status=excluded.status,
                        assessment=excluded.assessment,confidence=excluded.confidence,note=excluded.note,
                        retrain_candidate=excluded.retrain_candidate,updated_utc=excluded.updated_utc''',
                       (event,record,status,assessment,confidence,note,int(retrain_candidate),created,now))
            db.execute('''INSERT INTO review_history(event,changed_utc,status,assessment,confidence,note,retrain_candidate)
                        VALUES(?,?,?,?,?,?,?)''',(event,now,status,assessment,confidence,note,int(retrain_candidate)))
        return self.get(event)

    def get(self,event:str):
        with self._db() as db:
            db.row_factory=sqlite3.Row
            row=db.execute('SELECT * FROM reviews WHERE event=?',(event,)).fetchone()
            return dict(row) if row else None

    def all_reviews(self):
        with self._db() as db:
            db.row_factory=sqlite3.Row
            rows=db.execute('SELECT * FROM reviews ORDER BY updated_utc DESC').fetchall()
            return [dict(r) for r in rows]

    def history(self,event:str):
        with self._db() as db:
            db.row_factory=sqlite3.Row
            rows=db.execute('SELECT * FROM review_history WHERE event=? ORDER BY id DESC',(event,)).fetchall()
            return [dict(r) for r in rows]

    def export_csv(self,only_candidates:bool=False)->bytes:
        rows=self.all_reviews()
        if only_candidates:rows=[r for r in rows if r['retrain_candidate']]
        fields=['event','record','status','assessment','confidence','note','retrain_candidate','created_utc','updated_utc']
        text=io.StringIO();writer=csv.DictWriter(text,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        return ('\ufeff'+text.getvalue()).encode('utf-8')
