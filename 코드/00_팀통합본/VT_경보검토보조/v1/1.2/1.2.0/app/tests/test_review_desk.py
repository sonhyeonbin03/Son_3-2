"""Independent desk interaction and immutable-journal regression checks."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import controller, settings
from app.journal import Journal, JournalError


class TestDataClient:
    """Explicit synthetic test fixture; never used by the running application."""
    model_info = {"status": "not_trained", "variant": "B0", "checkpoint_hash": None, "quality_mode": "constant_control", "test_locked": True}
    ready = True

    def catalog(self):
        return pd.DataFrame([{"record": "val_record", "event": "val_event", "split": "val", "target": 1},
                             {"record": "train_record", "event": "train_event", "split": "train", "target": 0},
                             {"record": "test_record", "event": "locked_test_event", "split": "test", "target": 1}])

    def analyze_event(self, record, event, excluded=None):
        if not self.ready:
            raise FileNotFoundError("synthetic fixture waveform pending")
        excluded = list(excluded or [])
        raw = np.tile(np.sin(np.arange(2500)/35), (3, 1))
        mask = np.array([name not in excluded for name in settings.CHANNELS])
        return {"record": record, "event": event, "split": "val", "raw": raw, "pre": raw,
                "mask": mask, "original_mask": np.ones(3, bool), "excluded": excluded,
                "fs": 250, "units": ["mV", "mV", "au"], "preprocessing_fitted": False,
                "score": None, "state": "defer", "gate_weights": None,
                "input_sha256": "a" * 64,
                "source_hashes": {"annotated_waveforms/val_record/val_event.hea": "b" * 64,
                                  "annotated_waveforms/val_record/val_event.dat": "c" * 64},
                "technical_flags": [{"channel": name, "flags": [], "availability": 1} for name in settings.CHANNELS],
                "reasons": ["가중치가 아직 준비되지 않았습니다."] + ([] if mask[:2].any() else ["사용 가능한 ECG 입력이 없습니다."])}


def element(at, name, label):
    return next(item for item in getattr(at, name) if item.label == label)


@pytest.fixture
def desk(monkeypatch, tmp_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_resource.clear()
    st.cache_data.clear()
    client = TestDataClient()
    configured = settings.Settings(ROOT, tmp_path / "source", state_override=tmp_path / "journal")
    monkeypatch.setattr(settings, "get_settings", lambda: configured)
    monkeypatch.setattr(controller, "open_client", lambda _: client)
    app = AppTest.from_file(ROOT / "app" / "streamlit_app.py", default_timeout=45).run()
    yield app, configured, client
    st.cache_resource.clear()
    st.cache_data.clear()


def test_desk_has_no_sidebar_and_defers_all_ecg_exclusion(desk):
    app, configured, client = desk
    assert not app.exception
    assert len(app.sidebar) == 0
    assert len(app.get("plotly_chart")) == 1
    assert [item.label for item in app.tabs] == ["검토 화면", "저장 이력", "분석 조건"]
    assert "locked_test_event" not in str(element(app, "selectbox", "경보 선택").options)
    assert not element(app, "checkbox", "공식 라벨 표시 (개발용)").value
    element(app, "checkbox", "ECG II 제외").check()
    element(app, "checkbox", "ECG V 제외").check().run()
    assert not app.exception
    assert any("사용 가능한 ECG" in str(item.value) for item in app.caption)
    journal = Journal(configured.state_override / "review_desk.sqlite3")
    context = json.loads(journal.calculations_for("val_record", "val_event")[0]["context_json"])
    assert context["comparison"]["excluded"] == ["II", "V"]
    assert context["comparison"]["score"] is None
    assert context["base"]["source_hashes"] == client.analyze_event("val_record", "val_event")["source_hashes"]


def test_notes_append_and_reopen_conditions(desk):
    app, configured, client = desk
    element(app, "checkbox", "PPG 제외").check().run()
    element(app, "selectbox", "검토 상태").set_value("검토 완료")
    element(app, "selectbox", "검토자 판단").set_value("판단하기 어려움")
    element(app, "text_area", "근거 노트").set_value("first synthetic review")
    element(app, "button", "의견 저장").click().run()
    assert not app.exception
    assert len(app.success) == 1
    element(app, "text_area", "근거 노트").set_value("revised synthetic review")
    element(app, "button", "의견 저장").click().run()
    reopened = Journal(configured.state_override / "review_desk.sqlite3")
    revisions = reopened.notes_for("val_record", "val_event")
    assert len(revisions) == 2
    assert [row["note"] for row in revisions] == ["revised synthetic review", "first synthetic review"]
    payload = json.loads(reopened.export("val_record", "val_event"))
    context = json.loads(payload["notes"][0]["context_json"])
    assert context["comparison"]["excluded"] == ["PLETH"]
    assert context["base"]["input_sha256"] == "a"*64
    assert "target" not in context["event"]
    element(app, "checkbox", "PPG 제외").uncheck().run()
    element(app, "button", "저장 조건으로 현재 모델에서 비교").click().run()
    assert element(app, "checkbox", "PPG 제외").value
    element(app, "text_input", "기록·경보 찾기").set_value("locked_test_event").run()
    assert not app.exception
    assert any("일치하는 경보가 없습니다" in item.value for item in app.info)


def test_refresh_clears_failed_calculation(desk):
    app, configured, client = desk
    client.ready = False
    element(app, "button", "자료 새로고침").click().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 0
    client.ready = True
    element(app, "button", "자료 새로고침").click().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1


def test_journal_keeps_foreign_event_notes_separate(tmp_path):
    store = Journal(tmp_path / "journal.sqlite3")
    context = {"event": {"record": "r", "event": "e"}, "comparison": {"excluded": ["V"], "score": None},
               "base": {"source_hashes": {"e.hea": "a"*64, "e.dat": "b"*64}, "input_sha256": "c"*64},
               "implementation_source_hashes": {"runtime.py": "d"*64}, "model": {"checkpoint_hash": "e"*64}}
    identity = store.remember(context, "signature")
    with pytest.raises(JournalError):
        store.add_note("another_record", "e", "검토 중", "판단하기 어려움", "bad event", identity)
    with pytest.raises(JournalError):
        store.add_note("r", "e", "검토 완료", "아직 선택하지 않음", "missing judgment", identity)
    store.add_note("r", "e", "검토 중", "판단하기 어려움", "one", identity)
    store.add_note("r", "e", "검토 완료", "판단하기 어려움", "two", identity)
    reopened = Journal(tmp_path / "journal.sqlite3")
    assert len(reopened.notes_for("r", "e")) == 2
    assert json.loads(reopened.notes_for("r", "e")[0]["context_json"]) == context
