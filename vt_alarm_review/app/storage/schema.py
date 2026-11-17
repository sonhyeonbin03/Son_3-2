"""검토 기록 SQLite 스키마. 공식 dataset label은 이 DB에 저장하지 않는다(reviewer_assessment는 검토자 의견이며 label이 아님)."""

REVIEWS_SQL = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    review_status TEXT NOT NULL,
    reviewer_assessment TEXT,
    review_note TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    model_name TEXT, model_seed INTEGER, checkpoint_hash TEXT, threshold REAL,
    input_availability TEXT, quality_values TEXT, base_score REAL, base_state TEXT,
    review_app_version TEXT
)"""

HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS analysis_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL, record_id TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    model_name TEXT, model_seed INTEGER, checkpoint_hash TEXT, threshold REAL,
    base_score REAL, base_state TEXT,
    input_availability TEXT, quality_values TEXT, gate_weights TEXT, exclusion_results TEXT,
    review_app_version TEXT
)"""

INDEX_SQL = ["CREATE INDEX IF NOT EXISTS idx_history_event ON analysis_history(event_id)"]
