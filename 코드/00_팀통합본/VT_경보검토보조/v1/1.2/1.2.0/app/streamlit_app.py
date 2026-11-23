"""Independent VT Review Desk: selection, synchronized traces, comparison and evidence."""
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from app import controller as control
from app.journal import Journal, JournalError
from app.settings import (Settings, VERSION, CHANNELS, CHANNEL_LABELS, STATUSES, ASSESSMENTS, STATES,
                          get_settings, review_directory)
from app import views

st.set_page_config(page_title="VT Review Desk", page_icon="▤", layout="wide", initial_sidebar_state="collapsed")
st.markdown(views.CSS, unsafe_allow_html=True)


@st.cache_resource(max_entries=2)
def connected_client(code_root, data_root, model_run, generation):
    return control.open_client(Settings(Path(code_root), Path(data_root), model_run))


@st.cache_resource
def connected_journal(path):
    return Journal(path)


@st.cache_data(max_entries=64, show_spinner=False)
def calculation(record, event, exclusions, identity, stamp, generation, _client):
    return control.analyze(_client, record, event, exclusions)


st.markdown("<div class='desk-mast'><strong>VT Review Desk</strong><span>저장된 경보의 신호와 검토 근거를 연결하는 작업대</span></div>", unsafe_allow_html=True)
settings = get_settings()
top = st.container(key="desk_topline").columns([5, 2, 1.3])
top[0].caption("VTaC 1.1　 /　 경보 전 10초　 /　 시험 데이터 잠금")
if top[2].button("자료 새로고침", width="stretch"):
    st.session_state["desk_generation"] = st.session_state.get("desk_generation", 0) + 1
    calculation.clear()
generation = st.session_state.get("desk_generation", 0)
try:
    client = connected_client(str(settings.code_root), str(settings.data_root), settings.model_run, generation)
    model = control.serializable(client.model_info)
    catalog = client.catalog().copy()
    catalog = catalog[catalog.split.isin(["train", "val", "validation"])].copy()
    journal = connected_journal(str(review_directory(settings) / "review_desk.sqlite3"))
    status_index = journal.status_index()
except Exception as exc:
    st.error(f"검토 작업공간을 열지 못했습니다: {type(exc).__name__}: {exc}")
    st.info("공통 데이터의 공식 메타데이터가 준비되었는지 확인한 뒤 자료를 새로고침해 주세요.")
    st.stop()
top[1].caption("고정 B0 연결됨" if model.get("status") == "trained" else "B0 분석 준비 전 · 원본 열람 가능")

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
record, event = selection[2].selectbox("경보 선택", options, format_func=lambda pair: pair[1])
completed = int((rows.review_status == "검토 완료").sum())
st.caption(f"기록 {record}　 /　 경보 {event}　 /　 현재 목록 {len(rows):,}건 중 검토 완료 {completed:,}건")
model_identity = control.digest(model)
stamp = control.input_stamp(settings, record, event)
base = calculation(record, event, (), model_identity, stamp, generation, client)
base.setdefault("record", record)
base.setdefault("event", event)
original_mask = np.asarray(base.get("original_mask", base.get("mask", [False]*3)), dtype=bool)

pending = st.session_state.pop("desk_restore", None)
if pending and pending["record"] == record and pending["event"] == event:
    for name in CHANNELS:
        st.session_state[f"desk_exclude_{record}_{event}_{name}"] = name in pending["excluded"]

review_tab, history_tab, conditions_tab = st.tabs(["검토 화면", "저장 이력", "분석 조건"])
with review_tab:
    waveform_column, decision_column = st.container(key="desk_workbench").columns([3.2, 1.25], gap="large")
    with decision_column.container(key="desk_comparison"):
        st.markdown("### 입력 제외 실험")
        st.caption("같은 가중치를 유지하고 선택한 입력만 제외합니다.")
        excluded = []
        for index, name in enumerate(CHANNELS):
            active = st.checkbox(CHANNEL_LABELS[index] + " 제외", key=f"desk_exclude_{record}_{event}_{name}", disabled=not original_mask[index])
            if active and original_mask[index]:
                excluded.append(name)
        comparison = calculation(record, event, tuple(excluded), model_identity, stamp, generation, client) if excluded else base
        views.outcome(st, base, "전체 가용 입력")
        if excluded:
            views.outcome(st, comparison, "선택 입력 제외 후")
            if base.get("score") is not None and comparison.get("score") is not None:
                st.caption(f"모델 점수 변화 {comparison['score'] - base['score']:+.4f}")
        else:
            st.caption("입력을 제외하면 비교 결과가 이곳에 표시됩니다.")
        if comparison.get("state") == "defer":
            for reason in comparison.get("reasons", []):
                st.caption(str(reason))
        st.caption("모델 점수는 보정된 임상 확률이 아닙니다. 오경보 의심은 환자가 정상이라는 뜻이 아닙니다.")
    with waveform_column.container(key="desk_waveform"):
        views.availability_strip(st, original_mask, excluded, CHANNELS)
        chart_header = st.columns([3, 2])
        chart_header[0].markdown("### 경보 직전 파형")
        transformed_name = "모델 입력" if base.get("preprocessing_fitted") else "전처리 미리보기"
        transformed = chart_header[1].segmented_control("파형 표시", ["원본", transformed_name], default="원본", label_visibility="collapsed")
        if base.get("raw") is not None:
            st.plotly_chart(views.traces(base, transformed == transformed_name), width="stretch", config={"displaylogo": False})
        else:
            st.warning("이 경보의 파형을 열 수 없습니다. 자료 준비 후 다시 열어 주세요.")
        if transformed == "전처리 미리보기":
            st.caption("학습 통계가 확정되지 않은 미리보기입니다. 최종 모델 입력과 다를 수 있습니다.")
        if excluded:
            st.caption("파형은 원래 기록을 유지하며, 선택한 입력은 오른쪽 비교 계산에서만 제외합니다.")
        with st.expander("가용성 근거와 초기 기술 플래그"):
            table = views.flag_table(base)
            if table.empty:
                st.write("현재 경보의 기술 플래그가 없습니다.")
            else:
                st.dataframe(table, hide_index=True, width="stretch")
            st.caption("평탄 구간과 반복 극값 등은 초기 기술 플래그이며 임상적으로 검증된 신호 품질이나 VT 여부를 뜻하지 않습니다.")

    snapshot = control.capture(settings, base, comparison, model)
    signature = control.digest(snapshot)
    remembered = st.session_state.setdefault("desk_calculations", {})
    if signature not in remembered:
        try:
            remembered[signature] = journal.remember(snapshot, signature)
        except JournalError as exc:
            st.warning(str(exc))
    history = journal.notes_for(record, event)
    latest = history[0] if history else None
    st.markdown("### 검토 근거 남기기")
    with st.form(f"desk_note_{record}_{event}"):
        fields = st.container(key="desk_note_fields").columns([1, 1.4, 3])
        review_status = fields[0].selectbox("검토 상태", STATUSES, index=STATUSES.index(latest["status"]) if latest else 0, key=f"desk_status_{record}_{event}")
        assessment_value = latest["assessment"] if latest and latest["assessment"] else ASSESSMENTS[0]
        assessment = fields[1].selectbox("검토자 판단", ASSESSMENTS, index=ASSESSMENTS.index(assessment_value), key=f"desk_assessment_{record}_{event}")
        note = fields[2].text_area("근거 노트", value=latest["note"] if latest else "", height=90, placeholder="관찰한 파형과 판단 근거", key=f"desk_note_text_{record}_{event}")
        save_area = st.container(key="desk_note_actions").columns([1, 4])
        save_area[1].caption("공식 라벨·AI 결과·사람의 의견을 별도로 보존합니다. 저장 시 이전 수정 이력도 유지됩니다.")
        if save_area[0].form_submit_button("의견 저장", type="primary", width="stretch"):
            try:
                journal.add_note(record, event, review_status, assessment, note, remembered.get(signature))
                st.success("현재 분석 조건과 함께 새 검토 이력을 저장했습니다.")
            except JournalError as exc:
                st.error(str(exc))

with history_tab:
    saved_notes = journal.notes_for(record, event)
    saved_calculations = journal.calculations_for(record, event)
    st.markdown("### 저장 당시의 검토")
    if saved_notes:
        pick = st.selectbox("검토 수정 이력", range(len(saved_notes)), format_func=lambda i: saved_notes[i]["created_utc"] + " / " + saved_notes[i]["status"])
        note_record = saved_notes[pick]
        st.write(f"**{note_record['assessment'] or '검토자 판단 미선택'}**")
        st.write(note_record["note"] or "작성한 노트가 없습니다.")
        old = json.loads(note_record["context_json"])
    elif saved_calculations:
        st.info("아직 저장한 의견이 없습니다. 분석 조건은 아래에서 확인할 수 있습니다.")
        pick = st.selectbox("분석 이력", range(len(saved_calculations)), format_func=lambda i: saved_calculations[i]["created_utc"])
        old = json.loads(saved_calculations[pick]["context_json"])
    else:
        old = None
        st.info("아직 저장한 기록이 없습니다.")
    if old:
        st.caption("아래는 저장 당시 결과입니다. 현재 모델의 결과와 구분해 표시합니다.")
        history_columns = st.container(key="desk_history_panels").columns([1.3, 1.3, 2])
        with history_columns[0]:
            views.outcome(st, old["base"], "저장 당시 전체 입력")
        with history_columns[1]:
            views.outcome(st, old["comparison"], "저장 당시 비교 입력")
        with history_columns[2]:
            st.write("제외 입력: " + (", ".join(old["comparison"].get("excluded", [])) or "없음"))
            if old.get("model", {}).get("checkpoint_hash") != model.get("checkpoint_hash"):
                st.warning("저장 당시 모델과 현재 모델이 다릅니다. 조건을 불러와도 현재 모델에서 별도로 계산합니다.")
            if st.button("저장 조건으로 현재 모델에서 비교"):
                st.session_state["desk_restore"] = dict(record=record, event=event, excluded=old["comparison"].get("excluded", []))
                st.rerun()
        with st.expander("저장된 전체 조건과 해시"):
            st.json(old)
    st.download_button("이 경보의 기록 내보내기", journal.export(record, event), file_name=f"vt_desk_{record}_{event}.json", mime="application/json")

with conditions_tab:
    st.markdown("### 이번 분석의 조건")
    st.write("B0 CNN의 품질 입력은 상수 1입니다. 이는 품질이 좋다는 판정이 아닌 품질을 반영하지 않는 대조 조건입니다.")
    st.write("입력 제외 실험은 동일 모델에서 입력 마스크만 바꾸는 재계산입니다. 센서 조합별 재학습이나 검증된 B2 보류 정책이 아닙니다.")
    if comparison.get("gate_weights") is not None:
        st.dataframe(pd.DataFrame({"채널": CHANNEL_LABELS, "모델 내부 융합 비중": comparison["gate_weights"]}), hide_index=True, width="stretch")
        st.caption("융합 비중은 인과 기여도나 임상적 중요도를 뜻하지 않습니다.")
    st.json(model, expanded=False)
    if st.checkbox("공식 라벨 표시 (개발용)", value=False):
        metadata = rows[(rows.record.astype(str) == record) & (rows.event.astype(str) == event)].iloc[0]
        st.info(f"공식 데이터 라벨: {metadata.get('target', metadata.get('decision', '제공 안 됨'))} / 검토자의 의견과 별도입니다.")
    st.caption(f"화면 버전 {VERSION}　 /　 검토 저장소 {journal.path}")
    with st.expander("현재 원본·비교 입력의 재현 정보"):
        st.json(snapshot)

st.caption("저장된 경보를 사후 검토하는 연구용 시제품입니다. 진단·치료 판단이나 실시간 경보 제어에 사용하지 않습니다.")
