"""검토 기록 / 분석 이력 저장소 (표준 sqlite3). DB 경로는 인자로 받아 테스트에서 임시 파일을 쓸 수 있다."""
import json, sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from app.config import app_config as C
from app.storage import schema


class StorageError(Exception): pass


def _now(): return datetime.now().astimezone().isoformat(timespec="seconds")


class ReviewRepository:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path or C.REVIEW_DB); self._init()

    @contextmanager
    def _conn(self):
        try:
            con = sqlite3.connect(str(self.db_path), timeout=10); con.row_factory = sqlite3.Row
        except (sqlite3.Error, ValueError, OSError) as e: raise StorageError(f"DB 열기 실패: {e}")
        try:
            yield con; con.commit()
        except sqlite3.Error as e:
            con.rollback(); raise StorageError(f"DB 오류: {e}")
        finally: con.close()

    def _init(self):
        try: self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as e: raise StorageError(f"DB 폴더 생성 실패: {e}")
        with self._conn() as con:
            con.execute(schema.REVIEWS_SQL); con.execute(schema.HISTORY_SQL)
            for s in schema.INDEX_SQL: con.execute(s)

    # ---- reviews ----
    def get_review(self, event_id):
        with self._conn() as con: r = con.execute("SELECT * FROM reviews WHERE event_id=?", (event_id,)).fetchone()
        return dict(r) if r else None

    def save_review(self, event_id, record_id, review_status, reviewer_assessment, review_note, analysis=None, model=None):
        """event당 1건 upsert. 기존이 있으면 updated_at만 갱신하고 created_at은 유지한다."""
        if review_status not in C.REVIEW_STATUSES: raise StorageError(f"허용되지 않은 검토 상태: {review_status}")
        if reviewer_assessment in (None, "", C.ASSESSMENTS[0]): reviewer_assessment = None
        elif reviewer_assessment not in C.ASSESSMENTS: raise StorageError(f"허용되지 않은 reviewer assessment: {reviewer_assessment}")
        ctx = dict(model_name=C.MODEL_NAME, model_seed=C.MODEL_SEED, checkpoint_hash=None, threshold=None, input_availability=None, quality_values=None, base_score=None, base_state=None)
        if model is not None: ctx.update(checkpoint_hash=model.get("checkpoint_hash"), threshold=model.get("threshold"), model_seed=model.get("seed", C.MODEL_SEED))
        if analysis is not None: ctx.update(input_availability=json.dumps([int(x) for x in analysis["a"]]), quality_values=json.dumps([round(float(x), 6) for x in analysis["q"]]), base_score=float(analysis["base_score"]), base_state=analysis["base_state"])
        now = _now(); old = self.get_review(event_id)
        with self._conn() as con:
            if old:
                con.execute("UPDATE reviews SET review_status=?, reviewer_assessment=?, review_note=?, updated_at=?, model_name=?, model_seed=?, checkpoint_hash=?, threshold=?, input_availability=?, quality_values=?, base_score=?, base_state=?, review_app_version=? WHERE event_id=?",
                            (review_status, reviewer_assessment, review_note, now, ctx["model_name"], ctx["model_seed"], ctx["checkpoint_hash"], ctx["threshold"], ctx["input_availability"], ctx["quality_values"], ctx["base_score"], ctx["base_state"], C.APP_VERSION, event_id))
            else:
                con.execute("INSERT INTO reviews (record_id,event_id,review_status,reviewer_assessment,review_note,created_at,updated_at,model_name,model_seed,checkpoint_hash,threshold,input_availability,quality_values,base_score,base_state,review_app_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (record_id, event_id, review_status, reviewer_assessment, review_note, now, now, ctx["model_name"], ctx["model_seed"], ctx["checkpoint_hash"], ctx["threshold"], ctx["input_availability"], ctx["quality_values"], ctx["base_score"], ctx["base_state"], C.APP_VERSION))
        return self.get_review(event_id)

    def review_status_map(self):
        with self._conn() as con: rows = con.execute("SELECT event_id, review_status FROM reviews").fetchall()
        return {r["event_id"]: r["review_status"] for r in rows}

    # ---- analysis history ----
    def add_analysis(self, event_id, record_id, analysis, model):
        ex = [dict(condition=r["condition"], mask=r["mask"], score=r["score"], state=r["state"], delta=r["delta"], state_changed=r["state_changed"]) for r in analysis["reanalysis"]["rows"]]
        with self._conn() as con:
            con.execute("INSERT INTO analysis_history (event_id,record_id,analyzed_at,model_name,model_seed,checkpoint_hash,threshold,base_score,base_state,input_availability,quality_values,gate_weights,exclusion_results,review_app_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (event_id, record_id, _now(), C.MODEL_NAME, model.get("seed"), model.get("checkpoint_hash"), model.get("threshold"), float(analysis["base_score"]), analysis["base_state"],
                         json.dumps([int(x) for x in analysis["a"]]), json.dumps([round(float(x), 6) for x in analysis["q"]]), json.dumps([round(float(x), 6) for x in analysis["gate_weights"]]), json.dumps(ex, ensure_ascii=False), C.APP_VERSION))

    def analyzed_events(self):
        with self._conn() as con: rows = con.execute("SELECT DISTINCT event_id FROM analysis_history").fetchall()
        return {r["event_id"] for r in rows}

    def history(self, event_id):
        with self._conn() as con: rows = con.execute("SELECT * FROM analysis_history WHERE event_id=? ORDER BY id DESC", (event_id,)).fetchall()
        return [dict(r) for r in rows]
