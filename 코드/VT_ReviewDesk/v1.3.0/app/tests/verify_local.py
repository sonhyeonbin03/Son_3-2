"""Real bound B0 UI verification, temporary journal, no test-data access or retraining."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import streamlit as st
from streamlit.testing.v1 import AppTest
from app import settings,controller
from app.journal import Journal


def widget(app,kind,label):
    return next(item for item in getattr(app,kind) if item.label==label)


def verify():
    original=settings.get_settings()
    client=controller.open_client(original)
    catalog=client.catalog()
    selected=None
    for row in catalog[catalog.split=="val"].sort_values(["record","event"]).head(50).itertuples():
        measured=client.analyze_event(str(row.record),str(row.event))
        if measured.get("score") is not None and all(measured["original_mask"]):
            selected=(str(row.record),str(row.event),measured)
            break
    if selected is None:raise RuntimeError("검증용 가용 3채널 경보와 고정 학습 모델을 확인하지 못했습니다.")
    record,event,measured=selected
    expected_bundle=client.compare_combinations(record,event)
    assert len(expected_bundle["rows"])==8
    report={"app_version":settings.VERSION,"code_version":settings.VERSION,"model_training_code_version":"1.2.0",
            "source":"actual_local_VTaC_1.1","record":record,"event":event,"test_waveforms_read":0,
            "model_info":controller.serializable(client.model_info),"development_rows":len(catalog)}
    with tempfile.TemporaryDirectory(prefix="vt13_ui_verify_") as temporary:
        configured=settings.Settings(original.code_root,original.data_root,original.binding_path,Path(temporary))
        with patch.object(settings,"get_settings",lambda:configured):
            st.cache_data.clear();st.cache_resource.clear()
            app=AppTest.from_file(ROOT/"app"/"streamlit_app.py",default_timeout=150).run()
            widget(app,"text_input","기록·경보 찾기").set_value(event).run()
            assert not app.exception,[item.value for item in app.exception]
            assert not app.error,[item.value for item in app.error]
            assert len(app.sidebar)==0 and len(app.tabs)==5
            journal=Journal(Path(temporary)/"review_desk.sqlite3")
            context=json.loads(journal.calculations_for(record,event)[0]["context_json"])
            assert len(context["combinations"]["rows"])==8
            assert context["model"]["checkpoint_hash"]==client.model_info["checkpoint_hash"]
            assert abs(context["base"]["score"]-measured["score"])<1e-6
            widget(app,"selectbox","비교할 입력 조합").set_value("110").run()
            widget(app,"button","모델 점수 영향 계산").click().run(timeout=150)
            assert not app.exception,[item.value for item in app.exception]
            context=json.loads(journal.calculations_for(record,event)[0]["context_json"])
            assert context["selected_combination"]=="110"
            assert context["explanation"]["status"]=="complete",context["explanation"].get("reasons")
            assert context["explanation"]["channel_maps"][2]["values"] is None
            assert context["comparison"]["excluded"]==["PLETH"]
            assert context["base"]["source_hashes"]==measured["source_hashes"]
            assert context["base"]["input_sha256"]==measured["input_sha256"]
            assert any(key.endswith("replay.js") for key in context["implementation_source_hashes"])
            before=len(journal.calculations_for(record,event))
            app.run()
            assert len(journal.calculations_for(record,event))==before
            widget(app,"selectbox","검토 상태").set_value("검토 중")
            widget(app,"selectbox","검토자 판단").set_value("판단하기 어려움")
            widget(app,"text_area","근거 노트").set_value("실제 입력을 사용하는 임시 UI 동작 검증입니다. 사용자 의견 DB에 저장하지 않습니다.")
            widget(app,"button","의견 저장").click().run()
            assert not app.exception,[item.value for item in app.exception]
            notes=Journal(Path(temporary)/"review_desk.sqlite3").notes_for(record,event)
            assert len(notes)==1
            frozen=json.loads(notes[0]["context_json"])
            assert frozen["explanation"]["cache_key"]==context["explanation"]["cache_key"]
            explanation_count=len(frozen["explanation"]["intervals"])
            widget(app,"selectbox","비교할 입력 조합").set_value("001").run()
            assert not app.exception
            deferred=json.loads(journal.calculations_for(record,event)[0]["context_json"])
            assert deferred["comparison"]["state"]=="defer" and deferred["comparison"]["score"] is None
            assert deferred["explanation"]["status"]=="unavailable"
            assert widget(app,"button","모델 점수 영향 계산").disabled
            report.update(status="passed",exceptions=[],combination_rows=8,selected_mask_explanation="110",
                          real_occlusion_intervals=explanation_count,ecg_free_mask_deferred=True,
                          immutable_note_reopened=True,stable_plain_rerender=True,
                          waveform_source_hashes=measured["source_hashes"],input_sha256=measured["input_sha256"],
                          explanation_cache_key=context["explanation"]["cache_key"],
                          browser_replay_execution="requires_separate_browser_QA; AppTest_does_not_execute_JS")
            st.cache_resource.clear();st.cache_data.clear()
    name="ui_v130_verification_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8]
    folder=ROOT/"outputs"/name;folder.mkdir(parents=True)
    path=folder/"report.json";path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False));print(path)


if __name__=="__main__":verify()
