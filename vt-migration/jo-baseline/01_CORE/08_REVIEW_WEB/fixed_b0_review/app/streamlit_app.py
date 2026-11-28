"""VT Review Desk 1.3: one selected condition for comparison, explanation and notes."""
import json
from functools import partial
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from app import controller as control, views, replay, condition_selection
from app.journal import Journal, JournalError
from app.settings import (Settings, VERSION, MODEL_TRAINING_VERSION, CHANNELS, CHANNEL_LABELS,
                          STATUSES, ASSESSMENTS, get_settings, review_directory)
from vtac_review.development_catalog import load_development_catalog

st.set_page_config(page_title="VT Review Desk 1.3", page_icon="▤", layout="wide", initial_sidebar_state="collapsed")
st.markdown(views.CSS, unsafe_allow_html=True)


@st.cache_resource(max_entries=2)
def connected_client(code_root, data_root, workspace_root, generation):
    return control.open_client(Settings(Path(code_root), Path(data_root), Path(workspace_root)))


@st.cache_resource
def connected_journal(path):
    return Journal(path)


@st.cache_data(max_entries=48, show_spinner=False)
def calculation(record, event, exclusions, identity, stamp, generation, _client):
    return control.analyze(_client, record, event, exclusions)


@st.cache_data(max_entries=24, show_spinner=False)
def combinations(record, event, identity, stamp, generation, _client):
    return _client.compare_combinations(record, event)


@st.cache_data(max_entries=24, show_spinner=False)
def explanation_calculation(record, event, exclusions, config, identity, stamp, generation, _client):
    return _client.explain_event(record, event, excluded=list(exclusions), config=config)


def select_grid_row(grid_key, context, keys, revision, rendered_value):
    condition_selection.grid_changed(st.session_state,grid_key,context,keys,revision,rendered_value)


def select_dropdown(widget_key, context, keys, revision, rendered_value):
    condition_selection.dropdown_changed(st.session_state,widget_key,context,keys,revision,rendered_value)


st.markdown("<div class='desk-mast'><strong>VT Review Desk</strong><span>같은 모델의 입력 조합과 모델 점수 영향 추정을 함께 검토합니다.</span></div>", unsafe_allow_html=True)
settings = get_settings()
top = st.container(key="desk_topline").columns([5, 2, 1.3])
top[0].caption(f"화면 {VERSION}　 /　 모델 훈련 코드 {MODEL_TRAINING_VERSION}　 /　 시험 데이터 잠금")
if top[2].button("자료 새로고침", width="stretch"):
    st.session_state["desk_generation"] = st.session_state.get("desk_generation", 0) + 1
    calculation.clear()
    combinations.clear()
    explanation_calculation.clear()
generation = st.session_state.get("desk_generation", 0)
try:
    entries, metadata_summary = load_development_catalog(settings.data_root)
    catalog = pd.DataFrame.from_records(entries, columns=("record", "event", "split"))
    journal = connected_journal(str(review_directory(settings) / "review_desk.sqlite3"))
    status_index = journal.status_index()
except Exception as exc:
    st.error(f"검토 작업공간을 열지 못했습니다: {type(exc).__name__}: {exc}")
    st.info("공식 데이터 경로와 전용 검토 저장 위치를 확인해 주세요.")
    st.stop()

selection = st.container(key="desk_selection").columns([1.1, 1.6, 2.3, 1.5])
split = selection[0].selectbox("경보 집합", ["검증 경보", "학습 경보"])
search = selection[1].text_input("기록·경보 찾기", placeholder="ID 일부로 검색")
status = selection[3].selectbox("검토 상태로 찾기", ["전체"] + list(STATUSES))
rows = catalog[catalog.split.isin(["val", "validation"] if split == "검증 경보" else ["train"])].copy()
if search.strip():
    rows = rows[rows.event.astype(str).str.contains(search.strip(), case=False, regex=False) | rows.record.astype(str).str.contains(search.strip(), case=False, regex=False)]
rows["review_status"] = [status_index.get((str(row.record), str(row.event)), "미검토") for row in rows.itertuples()]
if status != "전체":
    rows = rows[rows.review_status == status]
rows = rows.sort_values(["record", "event"]).reset_index(drop=True)
if rows.empty:
    selection[2].selectbox("경보 선택", ["검색 결과 없음"], disabled=True)
    st.info("일치하는 경보가 없습니다. 검색어 또는 검토 상태를 바꿔 주세요.")
    st.stop()
options = [(str(row.record), str(row.event)) for row in rows.itertuples()]
record, event = selection[2].selectbox("경보 선택", options, format_func=lambda pair: f"{pair[0]} / {pair[1]}")
completed = int((rows.review_status == "검토 완료").sum())
st.caption(f"기록 {record}　 /　 경보 {event}　 /　 현재 목록 {len(rows):,}건 중 검토 완료 {completed:,}건")

review_key = (record, event, generation)
if st.button("고정 B0로 분석", type="primary"):
    st.session_state["desk_active_event"] = review_key
if st.session_state.get("desk_active_event") != review_key:
    st.info("경보를 선택하고 분석 버튼을 누르면 입력 조합·시간 영향·재생·저장 기록을 열 수 있습니다.")
    st.stop()
try:
    client = connected_client(str(settings.code_root), str(settings.data_root), str(settings.workspace_root), generation)
    manifest_hashes = client.binding.manifest["dataset_summary"]["metadata"]["metadata_sha256"]
    if any(manifest_hashes.get(name) != digest for name, digest in metadata_summary["metadata_sha256"].items()):
        raise ValueError("검토 목록의 메타데이터가 고정 실행 기록과 다릅니다.")
    model = control.serializable(client.model_info)
except Exception as exc:
    st.error(f"고정 B0를 연결하지 못했습니다: {type(exc).__name__}: {exc}")
    st.info("고정 모델 연결 기록과 작업공간 경로를 확인해 주세요.")
    st.stop()
top[1].caption("지정한 고정 B0 연결됨" if model.get("status") == "trained" else "분석 가중치 사용 불가")
identity = control.digest(model)
stamp = control.input_stamp(settings, record, event)
base = calculation(record, event, (), identity, stamp, generation, client)
base.setdefault("record", record)
base.setdefault("event", event)
try:
    bundle = combinations(record, event, identity, stamp, generation, client)
    combination_rows = bundle["rows"]
    if not combination_rows:
        raise ValueError("조합 결과가 없습니다.")
except Exception as exc:
    st.error(f"입력 조합을 계산하지 못했습니다: {type(exc).__name__}: {exc}")
    st.stop()
original_mask = np.asarray(base.get("original_mask", base.get("mask", [False]*3)), dtype=bool)
row_lookup = {item["key"]: item for item in combination_rows}
base_key = next((item["key"] for item in combination_rows if item.get("is_base")), combination_rows[0]["key"])
selection_context = f"{record}_{event}"
row_keys = list(row_lookup)
selection_state = condition_selection.ensure(st.session_state,selection_context,row_keys,base_key)
baseline_key, window_key, stride_key = (f"desk_{name}_{record}_{event}" for name in ("baseline", "window", "stride"))
pending = st.session_state.pop("desk_restore", None)
if pending and pending["record"] == record and pending["event"] == event:
    candidate = pending.get("selected_key")
    if candidate in row_lookup:
        condition_selection.choose(st.session_state,selection_context,row_keys,candidate,force_revision=True)
        selection_state = condition_selection.ensure(st.session_state,selection_context,row_keys,base_key)
    old_config = pending.get("config", {})
    for key, field, valid in ((baseline_key,"baseline",["zero","channel_median","linear"]),
                              (window_key,"window_seconds",[0.5,1.0,2.0]), (stride_key,"stride_seconds",[0.2,0.5,1.0])):
        if old_config.get(field) in valid:
            st.session_state[key] = old_config[field]
selected_key = selection_state["value"]
selection_revision = selection_state["revision"]
layout_identity = control.digest(row_keys)[:8]
combo_widget_key = f"desk_combo_{record}_{event}_{selection_revision}_{layout_identity}"
combo_header = st.container(key="desk_combination_selection").columns([2, 3])
combo_header[0].selectbox("비교할 입력 조합", row_keys,index=row_keys.index(selected_key),
                         format_func=lambda key: control.combination_label(row_lookup[key]) + (" / 전체 가용 입력" if row_lookup[key].get("is_base") else ""),
                         key=combo_widget_key,on_change=partial(select_dropdown,combo_widget_key,selection_context,row_keys,selection_revision,selected_key))
selected_row = row_lookup[selected_key]
excluded = list(selected_row.get("excluded", []))
comparison = calculation(record, event, tuple(excluded), identity, stamp, generation, client) if excluded else base
combo_header[1].caption("이 조합의 파형 상태·영향 추정·저장 조건이 함께 선택됩니다. 기록·전처리 기준 사용 불가 입력은 추가하지 않습니다.")

review_tab, combo_tab, replay_tab, history_tab, conditions_tab = st.tabs(["파형과 영향", "입력 조합", "기록 재생", "저장 이력", "분석 조건"])
with review_tab:
    waveform_column, decision_column = st.container(key="desk_workbench").columns([3.2, 1.25], gap="large")
    with decision_column.container(key="desk_comparison"):
        st.markdown("### 전체 10초 고정 분석")
        views.outcome(st, base, "전체 가용 입력")
        if selected_key != base_key:
            views.outcome(st, comparison, "선택한 입력 조합")
            if base.get("score") is not None and comparison.get("score") is not None:
                st.caption(f"전체 입력 대비 점수 변화 {comparison['score']-base['score']:+.4f}")
        for reason in comparison.get("reasons", []) if comparison.get("state") == "defer" else []:
            st.caption(str(reason))
        st.caption("점수는 보정된 임상 확률이 아닙니다. 오경보 의심은 환자가 정상이라는 뜻이 아닙니다.")
        st.markdown("#### 모델 점수 영향 추정")
        with st.expander("가림 설정", expanded=False):
            baseline = st.selectbox("가림 기준 입력", ["zero","channel_median","linear"], key=baseline_key,
                                    format_func=lambda value:{"zero":"모델 입력의 0", "channel_median":"채널 중앙값", "linear":"창 양끝 선형 연결"}[value])
            window = st.selectbox("가림 창 (초)", [0.5,1.0,2.0], index=1, key=window_key)
            stride_options = [value for value in (0.2, 0.5, 1.0) if value <= window]
            if st.session_state.get(stride_key) not in stride_options:
                st.session_state[stride_key] = 0.5
            stride = st.selectbox("창 간격 (초)", stride_options, index=None, key=stride_key)
            color_limit = st.selectbox("공통 색 척도 |Δscore|", [0.05,0.1,0.25,1.0], index=1)
        config = {"baseline": baseline, "window_seconds": window, "stride_seconds": stride, "target":"score"}
        explanation_key = control.digest({"record":record,"event":event,"condition":selected_row.get("condition_key",selected_key),
                                          "input":base.get("input_sha256"),"model":identity,"config":config})
        saved_explanations = st.session_state.setdefault("desk_explanations", {})
        if st.button("모델 점수 영향 계산", disabled=comparison.get("state") == "defer", type="primary", width="stretch"):
            try:
                with st.spinner("선택 조합의 고정 입력을 구간별로 대체해 계산하는 중…"):
                    saved_explanations[explanation_key] = explanation_calculation(record,event,tuple(excluded),config,identity,stamp,generation,client)
            except Exception as exc:
                saved_explanations[explanation_key] = {"status":"failed","reasons":[f"영향 추정 계산 실패: {type(exc).__name__}: {exc}"],"config":config}
        explanation = saved_explanations.get(explanation_key)
        if comparison.get("state") == "defer":
            explanation = {"status":"unavailable","reasons":comparison.get("reasons",[]),"config":config}
        elif explanation is None:
            st.caption("이 조합·설정의 영향 추정은 아직 실행하지 않았습니다.")
        if explanation and explanation.get("status") != "complete":
            reasons = explanation.get("reasons",[explanation.get("reason","현재 조건에서 설명 지도를 제공하지 못했습니다.")])
            for reason in reasons:
                st.caption(str(reason))
        elif explanation:
            st.caption("선택 조합·고정 가중치에서 실제 점수 변화로 계산했습니다.")
    with waveform_column.container(key="desk_waveform"):
        views.availability_strip(st, original_mask, excluded, CHANNELS)
        chart_header = st.columns([3,2])
        chart_header[0].markdown("### 경보 직전 파형")
        transformed_name = "모델 입력" if base.get("preprocessing_fitted") else "전처리 미리보기"
        transformed = chart_header[1].segmented_control("파형 표시", ["원본",transformed_name], default="원본",label_visibility="collapsed")
        if base.get("raw") is not None:
            st.plotly_chart(views.traces(comparison,transformed==transformed_name,explanation,color_limit),width="stretch",config={"displaylogo":False})
        else:
            st.warning("이 경보의 원본 파형을 열지 못했습니다.")
        if transformed == "전처리 미리보기":
            st.caption("학습 통계가 확정되지 않은 미리보기이며 최종 모델 입력과 다를 수 있습니다.")
        st.caption("0초 선은 경보 경계이며 실제 VT 시작점을 뜻하지 않습니다. 회색 신호는 이 조합에서 미사용입니다.")
        if explanation and explanation.get("status") == "complete":
            st.markdown("<div class='desk-influence-legend'><span class='positive'>주황 + : 원 구역이 VT 점수를 높이는 방향</span><span class='negative'>파랑 − : 원 구역이 VT 점수를 낮추는 방향</span></div>",unsafe_allow_html=True)
            st.caption(f"공통 척도 Δscore ±{color_limit:g}. 초과값은 최대 색 강도로 표시합니다. 음영은 겹친 창의 평균이며 아래 작은 점을 가리키면 실제 창별 변화가 표시됩니다.")
            deltas = [abs(float(item["delta_score"])) for item in explanation.get("intervals",[])]
            if not deltas or max(deltas)<=1e-8:
                st.info("이 설정에서 구분되는 영향 구역이 없습니다.")
            st.caption("단일 가림 설정의 모델 반응 추정입니다. 안정성이나 의학적 이상 부위가 입증된 설명이 아니며 구역들을 합해 100% 기여율로 해석하지 않습니다.")
        with st.expander("가용성 근거와 초기 기술 플래그"):
            st.dataframe(views.flag_table(base),hide_index=True,width="stretch")
            st.caption("가용성과 평탄 구간·반복 극값 등의 초기 기술 플래그는 VT 여부나 검증된 임상 품질 판정이 아닙니다.")

    display_explanation = dict(explanation,display={"color_target":"delta_score","symmetric_limit":color_limit}) if explanation else {"status":"not_requested","config":config}
    snapshot = control.capture(settings,base,comparison,model,bundle,display_explanation,selected_key)
    signature = control.context_signature(snapshot)
    remembered = st.session_state.setdefault("desk_calculations",{})
    if signature not in remembered:
        try:
            remembered[signature] = journal.remember(snapshot,signature)
        except JournalError as exc:
            st.warning(str(exc))
    history = journal.notes_for(record,event)
    latest = history[0] if history else None
    st.markdown("### 검토 근거 남기기")
    with st.form(f"desk_note_{record}_{event}"):
        fields = st.container(key="desk_note_fields").columns([1,1.4,3])
        review_status = fields[0].selectbox("검토 상태",STATUSES,index=STATUSES.index(latest["status"]) if latest else 0,key=f"desk_status_{record}_{event}")
        old_assessment = latest["assessment"] if latest and latest["assessment"] else ASSESSMENTS[0]
        assessment = fields[1].selectbox("검토자 판단",ASSESSMENTS,index=ASSESSMENTS.index(old_assessment),key=f"desk_assessment_{record}_{event}")
        note = fields[2].text_area("근거 노트",value=latest["note"] if latest else "",height=90,key=f"desk_note_text_{record}_{event}")
        actions = st.container(key="desk_note_actions").columns([1,4])
        actions[1].caption("사람의 의견은 공식 라벨과 별도로 보존합니다. 이 화면에서 의견을 학습에 반영하지 않습니다.")
        if actions[0].form_submit_button("의견 저장",type="primary",width="stretch"):
            try:
                journal.add_note(record,event,review_status,assessment,note,remembered.get(signature))
                st.success("선택 조합과 영향 추정 조건을 포함해 새 검토 이력을 저장했습니다.")
            except JournalError as exc:
                st.error(str(exc))

with combo_tab:
    st.markdown("### 같은 모델의 입력 조합 비교")
    st.caption("● 포함 / — 이 조합에서 제외 / × 기록·전처리 기준 사용 불가. 모든 행은 가용 입력의 부분집합입니다.")
    st.plotly_chart(views.combination_figure(bundle,selected_key),width="stretch",config={"displaylogo":False})
    grid_key = f"desk_combo_grid_{record}_{event}_{selection_revision}_{selected_key}_{layout_identity}"
    st.dataframe(control.table_rows(bundle,selected_key),hide_index=True,width="stretch",height=min(420,45*len(combination_rows)+42),
                 key=grid_key,on_select=partial(select_grid_row,grid_key,selection_context,row_keys,selection_revision,selected_key),selection_mode="single-row",
                 selection_default={"selection":{"rows":[row_keys.index(selected_key)]}},placeholder="—")
    st.caption("현재 조합 열과 선택된 행은 실제 분석 조건을 표시합니다. 행을 선택하면 상단 조합 선택과 파형·영향 추정·저장 조건이 함께 바뀝니다. 키보드로는 상단 조합 선택을 사용할 수 있습니다.")
    if comparison.get("state") == "defer":
        st.info("선택 조합은 판단 보류입니다. ECG가 없는 조합이나 실패 조건에 임의 점수를 부여하지 않습니다.")
    st.caption("고정 임계값은 전체 입력에 대해 val에서 선택한 값입니다. 제외 조합마다 최적으로 검증된 기준이 아니며 여러 조합의 결과를 독립 투표나 신뢰도로 해석하지 않습니다.")

with replay_tab:
    st.caption("선택한 입력 조합의 사전 기록 재생입니다. 아래 커서는 기록 시간만 가리키며 분석 결과는 전체 10초 입력에 대해 고정되어 있습니다.")
    replay.render(comparison)
    with st.expander("전체 10초 고정 AI 결과"):
        views.outcome(st,comparison,"전체 10초 입력의 고정 결과 / 재생 커서와 별개")

with history_tab:
    st.markdown("### 저장 당시의 조건과 검토")
    saved_notes = journal.notes_for(record,event)
    calculations = journal.calculations_for(record,event)
    if saved_notes:
        selected_revision = st.selectbox("검토 수정 이력",range(len(saved_notes)),format_func=lambda i:saved_notes[i]["created_utc"]+" / "+saved_notes[i]["status"])
        saved_note = saved_notes[selected_revision]
        st.write(saved_note["assessment"] or "검토자 판단 미선택")
        st.write(saved_note["note"] or "작성한 노트가 없습니다.")
        old = json.loads(saved_note["context_json"])
    elif calculations:
        st.info("저장한 의견은 아직 없습니다. 분석 조건은 아래에서 확인할 수 있습니다.")
        selected_calculation = st.selectbox("분석 이력",range(len(calculations)),format_func=lambda i:calculations[i]["created_utc"])
        old = json.loads(calculations[selected_calculation]["context_json"])
    else:
        old = None
    if old:
        st.caption("아래 내용은 저장 당시 결과입니다. 현재 모델로 재계산한 값과 구분해 표시합니다.")
        old_columns = st.container(key="desk_history_panels").columns([1.3,1.3,2])
        with old_columns[0]:views.outcome(st,old["base"],"저장 당시 전체 입력")
        with old_columns[1]:views.outcome(st,old["comparison"],"저장 당시 선택 조합")
        with old_columns[2]:
            st.write("저장 조합: "+str(old.get("selected_combination", "기존 기록")))
            if old.get("model",{}).get("checkpoint_hash")!=model.get("checkpoint_hash"):
                st.warning("저장 당시와 현재 모델이 다릅니다. 조건 불러오기는 현재 모델에서 별도로 계산합니다.")
            if st.button("저장 조건으로 현재 모델에서 비교"):
                st.session_state["desk_restore"]={"record":record,"event":event,"selected_key":old.get("selected_combination"),"config":old.get("explanation",{}).get("config",{})}
                st.rerun()
        if old.get("combinations"):
            st.plotly_chart(views.combination_figure(old["combinations"],old.get("selected_combination")),width="stretch",key="stored_combination_chart")
        old_explanation = old.get("explanation") or {}
        if old_explanation.get("status")=="complete":
            try:
                historical_wave = client.load_event(record,event)
                if historical_wave.get("input_sha256")!=old["base"].get("input_sha256") or historical_wave.get("source_hashes")!=old["base"].get("source_hashes"):
                    st.warning("현재 파형 출처가 저장 당시 해시와 달라 과거 영향 지도를 현재 파형에 겹치지 않습니다.")
                else:
                    historical_wave.update(old["comparison"])
                    historical_limit = old_explanation.get("display",{}).get("symmetric_limit",.1)
                    st.plotly_chart(views.traces(historical_wave,False,old_explanation,historical_limit),width="stretch",key="stored_explanation_chart")
                    st.caption("저장한 영향 지도와 당시 조합을 재열람했습니다. 새로운 설명 추론을 호출하지 않았습니다.")
            except Exception as exc:
                st.warning(f"과거 설명의 원본 파형을 열지 못했습니다: {exc}")
        with st.expander("저장한 전체 조건·지도·출처 해시"):st.json(old)
    st.download_button("이 경보의 기록 내보내기",journal.export(record,event),file_name=f"vt_desk_{record}_{event}.json",mime="application/json")

with conditions_tab:
    st.markdown("### 고정 모델과 재현 조건")
    st.write(f"화면 기능 버전은 {VERSION}, 모델 훈련 코드 계약은 {MODEL_TRAINING_VERSION}입니다. 기존 가중치·전처리·임계값을 읽기 전용으로 사용합니다.")
    st.write("B0 품질 입력의 상수 1은 품질이 좋다는 판정이 아닙니다. 입력 조합은 같은 가중치의 재계산이며 조합별 재학습이 아닙니다.")
    if comparison.get("gate_weights") is not None:
        st.dataframe(pd.DataFrame({"채널":CHANNEL_LABELS,"모델 내부 융합 비중":comparison["gate_weights"]}),hide_index=True,width="stretch")
        st.caption("융합 비중은 시간 영향 지도나 인과 기여도, 임상적 중요도가 아닙니다.")
    st.json(model,expanded=False)
    st.caption(f"이 버전 전용 검토 저장소: {journal.path}")
    with st.expander("현재 원본·비교·설명 전체 재현 정보"):st.json(snapshot)

st.caption("저장된 경보의 사후 검토를 위한 연구용 시제품입니다. 진단·치료 판단과 실시간 경보 제어에 사용하지 않습니다.")
