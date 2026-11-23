"""Exercise the independent desk against real development data and a temporary journal."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from uuid import uuid4

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import streamlit as st
from streamlit.testing.v1 import AppTest
from app import settings, controller
from app.journal import Journal


def find_widget(app, group, label):
    return next(widget for widget in getattr(app, group) if widget.label == label)


def verify():
    original = settings.get_settings()
    client = controller.open_client(original)
    metadata = client.catalog()
    eligible = []
    for row in metadata[metadata.split == "val"].itertuples():
        folder = original.data_root / "annotated_waveforms" / str(row.record)
        if all((folder / f"{row.event}.{extension}").is_file() for extension in ("hea", "dat")):
            eligible.append((str(row.record), str(row.event)))
    if not eligible:
        raise RuntimeError("실제 검증 경보의 헤더·파형 파일이 아직 준비되지 않았습니다.")
    record, event = sorted(eligible)[0]
    measured = client.analyze_event(record, event)
    if measured.get("load_error"):
        raise RuntimeError(measured["load_error"])
    assert measured["raw"].shape == (3, 2500)
    report = {"app_version": settings.VERSION, "code_version": settings.VERSION, "source": "actual_local_VTaC_1.1", "record": record, "event": event,
              "development_rows": len(metadata), "validation_files_present": len(eligible), "test_waveforms_read": 0,
              "model_info": controller.serializable(client.model_info)}
    with tempfile.TemporaryDirectory(prefix="independent_review_desk_") as directory:
        configured = settings.Settings(original.code_root, original.data_root, original.model_run, Path(directory))
        with patch.object(settings, "get_settings", lambda: configured):
            st.cache_data.clear()
            st.cache_resource.clear()
            app = AppTest.from_file(CODE / "app" / "streamlit_app.py", default_timeout=100).run()
            find_widget(app, "text_input", "기록·경보 찾기").set_value(event).run()
            assert not app.exception, [item.value for item in app.exception]
            assert not app.error, [item.value for item in app.error]
            assert len(app.sidebar) == 0
            assert len(app.get("plotly_chart")) == 1
            assert len(app.tabs) == 3
            report["independent_layout_rendered"] = True
            excluded = []
            for index, name in enumerate(settings.CHANNELS[:2]):
                if measured["original_mask"][index]:
                    find_widget(app, "checkbox", settings.CHANNEL_LABELS[index] + " 제외").check()
                    excluded.append(name)
            app.run()
            assert not app.exception
            assert any("사용 가능한 ECG" in str(item.value) for item in app.caption)
            find_widget(app, "selectbox", "검토 상태").set_value("검토 중")
            find_widget(app, "selectbox", "검토자 판단").set_value("판단하기 어려움")
            find_widget(app, "text_area", "근거 노트").set_value("자동 검증용 임시 의견입니다. 실제 검토 기록에 남기지 않습니다.")
            find_widget(app, "button", "의견 저장").click().run()
            assert not app.exception
            assert len(app.success) == 1
            journal = Journal(Path(directory) / "review_desk.sqlite3")
            notes = journal.notes_for(record, event)
            assert len(notes) == 1
            context = json.loads(notes[0]["context_json"])
            assert context["comparison"]["state"] == "defer"
            assert context["comparison"]["score"] is None
            assert context["comparison"]["excluded"] == excluded
            assert context["base"]["source_hashes"] == measured["source_hashes"]
            assert context["base"]["input_sha256"] == measured["input_sha256"]
            assert context["implementation_source_hashes"]
            assert context["input_contract"]["test_locked"] is True
            exported = json.loads(journal.export(record, event))
            assert exported["notes"][0]["calculation_id"] == notes[0]["calculation_id"]
            report.update(complete_ecg_exclusion_deferred=True, temporary_note_reopened=True,
                          waveform_source_hashes=context["base"]["source_hashes"], input_sha256=context["base"]["input_sha256"],
                          implementation_hash_count=len(context["implementation_source_hashes"]), status="passed", exceptions=[])
            st.cache_resource.clear()
            st.cache_data.clear()
    identifier = "ui_desk_verify_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = CODE / "outputs" / identifier
    output.mkdir(parents=True)
    path = output / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    print(str(path))


if __name__ == "__main__":
    verify()
