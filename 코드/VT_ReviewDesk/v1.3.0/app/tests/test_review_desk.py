"""Synthetic interaction fixtures; production values always come from ReviewService."""
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from app import controller, settings, views, condition_selection
from app.journal import Journal, JournalError


class FixtureClient:
    def __init__(self):
        self.original = np.ones(3,bool)
        self.ready = True
        self.trained = True
        self.explanation_calls = []

    @property
    def model_info(self):
        return {"status":"trained" if self.trained else "not_trained","training_code_version":"1.2.0",
                "app_version":"1.3.0","checkpoint_hash":"f"*64,"quality_mode":"constant_control","test_locked":True}

    def catalog(self):
        return pd.DataFrame([dict(record="r_val",event="e_val",split="val",target=1),
                             dict(record="r_train",event="e_train",split="train",target=0),
                             dict(record="r_test",event="locked_event",split="test",target=1)])

    def load_event(self,record,event):
        if not self.ready:raise FileNotFoundError("fixture source pending")
        signal = np.tile(np.sin(np.arange(2500)/30),(3,1))
        return dict(record=record,event=event,split="val",raw=signal,pre=signal.copy(),fs=250,
                    mask=self.original.copy(),original_mask=self.original.copy(),units=["mV","mV","au"],
                    preprocessing_fitted=True,input_sha256="a"*64,
                    source_hashes={"annotated_waveforms/r_val/e_val.hea":"b"*64,"annotated_waveforms/r_val/e_val.dat":"c"*64},
                    technical_flags=[dict(channel=name,flags=[],availability=int(self.original[i])) for i,name in enumerate(settings.CHANNELS)])

    def analyze_event(self,record,event,excluded=None):
        excluded = list(excluded or [])
        try:out = self.load_event(record,event)
        except FileNotFoundError:
            return dict(record=record,event=event,split="val",raw=None,pre=None,mask=[False]*3,original_mask=[False]*3,
                        excluded=excluded,state="defer",score=None,threshold=.6,gate_weights=None,technical_flags=[],reasons=["원본 파일 준비 중"])
        mask = out["mask"].copy()
        for name in excluded:mask[settings.CHANNELS.index(name)] = False
        score = float(.75-.18*(not mask[0])-.12*(not mask[1])+.08*(not mask[2])) if mask[:2].any() and self.trained else None
        state = "defer" if score is None else "alarm_support" if score>=.6 else "suspected_false_alarm"
        return dict(out,mask=mask,excluded=excluded,score=score,state=state,threshold=.6,checkpoint_hash="f"*64,
                    model_status=self.model_info["status"],gate_weights=(mask/mask.sum()).tolist() if score is not None else None,
                    reasons=[] if score is not None else ["사용 가능한 ECG 또는 가중치가 없습니다."])

    def compare_combinations(self,record,event):
        base = self.analyze_event(record,event)
        original = np.asarray(base["original_mask"],bool)
        masks = sorted(product(*[(0,1) if active else (0,) for active in original]),key=lambda row:(-sum(row),tuple(-v for v in row)))
        rows = []
        for mask in masks:
            excluded = [name for i,name in enumerate(settings.CHANNELS) if original[i] and not mask[i]]
            result = self.analyze_event(record,event,excluded)
            result = {key:controller.serializable(value) for key,value in result.items() if key not in {"raw","pre"}}
            key = "".join(map(str,mask))
            result.update(key=key,is_base=not excluded,condition_key="fixture_"+key,
                          delta_score=result["score"]-base["score"] if result["score"] is not None and base["score"] is not None else None)
            rows.append(result)
        return {"status":"complete","base":{key:controller.serializable(value) for key,value in base.items() if key not in {"raw","pre"}},"rows":rows,"provenance":{"checkpoint_hash":"f"*64},"elapsed_seconds":.01}

    def explain_event(self,record,event,excluded=None,config=None):
        self.explanation_calls.append((record,event,list(excluded or []),dict(config)))
        result = self.analyze_event(record,event,excluded)
        intervals,maps = [],[]
        for index,name in enumerate(settings.CHANNELS):
            delta = .01*(index+1)
            if result["mask"][index]:
                intervals.append(dict(channel_index=index,channel=name,start_sample=0,end_sample=250,
                                      start_seconds=-10,end_seconds=-9,delta_score=delta,delta_logit=delta*2))
            maps.append(dict(channel_index=index,channel=name,status="available" if result["mask"][index] else "excluded",
                             values=[delta]*2500 if result["mask"][index] else None))
        return dict(status="complete",base_score=result["score"],config=config,intervals=intervals,channel_maps=maps,
                    provenance={"checkpoint_hash":"f"*64,"effective_mask":controller.serializable(result["mask"])},
                    cached=False,elapsed_seconds=.02,cache_key="fixture_explanation",calculated_utc="fixture_time")


def widget(app,kind,label):
    return next(item for item in getattr(app,kind) if item.label==label)


@pytest.fixture
def desk(monkeypatch,tmp_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_resource.clear();st.cache_data.clear()
    client = FixtureClient()
    configured = settings.Settings(ROOT,tmp_path/"source",state_override=tmp_path/"journal")
    monkeypatch.setattr(settings,"get_settings",lambda:configured)
    monkeypatch.setattr(controller,"open_client",lambda _:client)
    app = AppTest.from_file(ROOT/"app"/"streamlit_app.py",default_timeout=60).run()
    yield app,configured,client
    st.cache_resource.clear();st.cache_data.clear()


def latest_context(configured):
    journal = Journal(configured.state_override/"review_desk.sqlite3")
    return json.loads(journal.calculations_for("r_val","e_val")[0]["context_json"])


def test_all_subsets_selection_and_ecg_free_deferral(desk):
    app,configured,client = desk
    assert not app.exception
    assert len(app.sidebar)==0
    assert len(app.tabs)==5
    assert len(latest_context(configured)["combinations"]["rows"])==8
    assert not widget(app,"checkbox","공식 라벨 표시 (개발용)").value
    widget(app,"selectbox","비교할 입력 조합").set_value("001").run()
    assert not app.exception
    context = latest_context(configured)
    assert context["selected_combination"]=="001"
    assert context["comparison"]["score"] is None
    assert context["explanation"]["status"]=="unavailable"
    assert widget(app,"button","모델 점수 영향 계산").disabled
    widget(app,"text_input","기록·경보 찾기").set_value("locked_event").run()
    assert not app.exception
    assert any("일치하는 경보가 없습니다" in item.value for item in app.info)


def test_explanation_is_bound_to_selected_mask_and_config(desk):
    app,configured,client = desk
    widget(app,"selectbox","비교할 입력 조합").set_value("110").run()
    widget(app,"button","모델 점수 영향 계산").click().run()
    assert not app.exception
    assert client.explanation_calls[-1][2]==["PLETH"]
    context = latest_context(configured)
    assert context["explanation"]["status"]=="complete"
    assert context["explanation"]["channel_maps"][2]["values"] is None
    assert context["comparison"]["mask"]==[True,True,False]
    widget(app,"selectbox","비교할 입력 조합").set_value("101").run()
    assert latest_context(configured)["explanation"]["status"]=="not_requested"
    assert len(client.explanation_calls)==1
    widget(app,"selectbox","가림 기준 입력").set_value("linear").run()
    assert latest_context(configured)["explanation"]["config"]["baseline"]=="linear"
    assert len(client.explanation_calls)==1


def test_note_revisions_keep_maps_and_restore_conditions(desk):
    app,configured,client = desk
    widget(app,"selectbox","비교할 입력 조합").set_value("110").run()
    widget(app,"button","모델 점수 영향 계산").click().run()
    widget(app,"selectbox","검토 상태").set_value("검토 완료")
    widget(app,"selectbox","검토자 판단").set_value("판단하기 어려움")
    widget(app,"text_area","근거 노트").set_value("first synthetic note")
    widget(app,"button","의견 저장").click().run()
    assert not app.exception
    widget(app,"text_area","근거 노트").set_value("revised synthetic note")
    widget(app,"button","의견 저장").click().run()
    journal = Journal(configured.state_override/"review_desk.sqlite3")
    notes = journal.notes_for("r_val","e_val")
    assert [item["note"] for item in notes]==["revised synthetic note","first synthetic note"]
    saved = json.loads(notes[0]["context_json"])
    assert saved["selected_combination"]=="110"
    assert saved["explanation"]["status"]=="complete"
    assert saved["base"]["source_hashes"]
    assert saved["model_training_code_version"]=="1.2.0"
    assert saved["app_version"]=="1.3.0"
    assert any(key.endswith("clock.mjs") for key in saved["implementation_source_hashes"])
    widget(app,"selectbox","비교할 입력 조합").set_value("010").run()
    widget(app,"button","저장 조건으로 현재 모델에서 비교").click().run()
    assert widget(app,"selectbox","비교할 입력 조합").value=="110"
    assert len(client.explanation_calls)==1
    assert json.loads(journal.export("r_val","e_val"))["notes"]


def test_unavailable_inputs_are_never_reintroduced(desk):
    app,configured,client = desk
    client.original = np.array([True,False,True])
    widget(app,"button","자료 새로고침").click().run()
    assert not app.exception
    context = latest_context(configured)
    assert len(context["combinations"]["rows"])==4
    assert all(not row["mask"][1] for row in context["combinations"]["rows"])
    client.ready = False
    widget(app,"button","자료 새로고침").click().run()
    assert not app.exception
    assert any("재생할 원본 기록이 없어" in item.value for item in app.info)
    client.ready = True
    widget(app,"button","자료 새로고침").click().run()
    assert not app.exception
    assert latest_context(configured)["base"]["input_sha256"]=="a"*64


def test_snapshot_signature_ignores_timing_and_cache_state():
    left={"comparison":{"mask":[1,0,1]},"explanation":{"cache_key":"same","elapsed_seconds":1,"cached":False,"calculated_utc":"first"}}
    right={"comparison":{"mask":[1,0,1]},"explanation":{"cache_key":"same","elapsed_seconds":9,"cached":True,"calculated_utc":"later"}}
    assert controller.context_signature(left)==controller.context_signature(right)
    right["comparison"]["mask"]=[1,1,0]
    assert controller.context_signature(left)!=controller.context_signature(right)


def test_no_duplicate_calculation_on_plain_rerender(desk):
    app,configured,client = desk
    journal=Journal(configured.state_override/"review_desk.sqlite3")
    count=len(journal.calculations_for("r_val","e_val"))
    for _ in range(2):app.run()
    assert len(journal.calculations_for("r_val","e_val"))==count
    assert len(journal.notes_for("r_val","e_val"))==0
    assert client.explanation_calls==[]


def test_grid_default_and_current_marker_follow_dropdown_changes(desk):
    app,configured,client=desk
    previous_id=None
    for key in ("011","110","000"):
        widget(app,"selectbox","비교할 입력 조합").set_value(key).run()
        assert not app.exception
        grid=next(item for item in app.dataframe if "현재 조합" in item.value.columns)
        active=list(grid.value.index[grid.value["현재 조합"]=="현재"])
        assert len(active)==1
        assert json.loads(grid.proto.selection_default)["selection"]["rows"]==active
        assert grid.value.iloc[active[0]]["조합"]==controller.combination_label(next(row for row in latest_context(configured)["combinations"]["rows"] if row["key"]==key))
        assert grid.proto.id!=previous_id
        assert grid.proto.placeholder=="—"
        assert latest_context(configured)["selected_combination"]==key
        previous_id=grid.proto.id


def test_delayed_old_grid_event_cannot_revert_rendered_dropdown(desk):
    app,configured,client=desk
    keys=[row["key"] for row in latest_context(configured)["combinations"]["rows"]]
    context="r_val_e_val"
    first=app.session_state[condition_selection.slot(context)].copy()
    widget(app,"selectbox","비교할 입력 조합").set_value("011").run()
    widget(app,"selectbox","비교할 입력 조합").set_value("110").run()
    journal=Journal(configured.state_override/"review_desk.sqlite3")
    count=len(journal.calculations_for("r_val","e_val"))
    app.session_state["late_old_grid"]={"selection":{"rows":[keys.index("011")]}}
    assert not condition_selection.grid_changed(app.session_state,"late_old_grid",context,keys,first["revision"],"111")
    assert not condition_selection.grid_changed(app.session_state,"late_old_grid",context,keys,first["revision"]+1,"011")
    app.session_state["late_default_dropdown"]="111"
    assert not condition_selection.dropdown_changed(app.session_state,"late_default_dropdown",context,keys,first["revision"],"111")
    for _ in range(2):
        app.run()
        assert not app.exception
        assert widget(app,"selectbox","비교할 입력 조합").value=="110"
        assert latest_context(configured)["selected_combination"]=="110"
    assert len(journal.calculations_for("r_val","e_val"))==count


def test_signed_wave_overlay_excludes_unused_channel():
    client=FixtureClient()
    result=client.analyze_event("r_val","e_val",["PLETH"])
    explanation=client.explain_event("r_val","e_val",["PLETH"],{"baseline":"zero","window_seconds":1,"stride_seconds":.5,"target":"score"})
    figure=views.traces(result,False,explanation,.1)
    maps=[trace for trace in figure.data if trace.type=="heatmap"]
    assert len(maps)==2
    assert all(trace.zmin==-.1 and trace.zmax==.1 for trace in maps)
    assert any("미사용" in annotation.text or "제외" in annotation.text for annotation in figure.layout.annotations)
    assert sum(shape.type=="line" for shape in figure.layout.shapes)==3
    assert tuple(figure.layout.xaxis3.range)==(-10,0)
    assert figure.layout.xaxis3.ticktext[-1]=="0"
    boundary=next(annotation for annotation in figure.layout.annotations if annotation.text=="0초 경보 경계")
    assert boundary.x==0 and boundary.xanchor=="right" and boundary.xref=="x3"


def test_journal_rejects_cross_event_and_incomplete_assessment(tmp_path):
    journal=Journal(tmp_path/"journal.sqlite3")
    context={"event":{"record":"r","event":"e"},"explanation":{"status":"unavailable"}}
    identity=journal.remember(context,"signature")
    with pytest.raises(JournalError):journal.add_note("other","e","검토 중","판단하기 어려움","bad",identity)
    with pytest.raises(JournalError):journal.add_note("r","e","검토 완료","아직 선택하지 않음","bad",identity)
    journal.add_note("r","e","검토 중","판단하기 어려움","one",identity)
    assert json.loads(Journal(tmp_path/"journal.sqlite3").notes_for("r","e")[0]["context_json"])==context
