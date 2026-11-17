"""사이드바 경보 선택. 기본: 시연 모드 / 검색 / 검토 상태 / 목록. 분할·장치·공식 label 등은 '개발자 설정'에 둔다."""
from app.config import app_config as C


def build_list(meta, status_map, analyzed, demo_df=None, truth=None):
    df = meta[["event", "record", "split", "analyzable"]].copy()
    df["review_status"] = df.event.map(status_map).fillna(C.REVIEW_STATUSES[0]); df["analyzed"] = df.event.isin(analyzed); df["reviewed"] = df.review_status == C.REVIEW_STATUSES[2]
    if demo_df is not None: df = df.merge(demo_df[["event", "demo_type"]], on="event", how="inner")
    if truth is not None: df["dataset_label"] = df.event.map(truth)
    return df


def _display(df, demo, show_gt):
    out = df[["event", "record", "review_status"]].rename(columns={"event": "경보 ID", "record": "기록 ID", "review_status": "검토 상태"})
    if show_gt and demo and "demo_type" in df: out.insert(2, "시연 유형 (개발용)", df.demo_type.map(C.DEMO_KO).values)
    if show_gt and "dataset_label" in df: out["공식 label (개발용)"] = df.dataset_label.values
    return out


def render_alarm_list(st, meta, repo, demo_df, truth_loader, device_text=""):
    st.sidebar.markdown("### 경보 선택")
    demo = st.sidebar.checkbox("시연 모드", value=C.DEMO_MODE, help="기능을 쉽게 보여 주기 위한 대표 경보만 표시합니다. 정답을 알려 주는 목록이 아닙니다.")
    q = st.sidebar.text_input("경보 검색", value="", placeholder="경보 ID 또는 기록 ID 입력", help="경보 ID를 정확히 입력하면 바로 열립니다.")
    status = st.sidebar.multiselect("검토 상태", C.REVIEW_STATUSES, default=[], placeholder="전체")
    with st.sidebar.expander("개발자 설정"):
        split = st.multiselect("데이터 분할", ["train", "validation", "test"], default=[], placeholder="전체")
        show_gt = st.checkbox("공식 label 표시 (개발·평가용)", value=C.SHOW_GROUND_TRUTH, key="show_gt", help="검토할 때는 꺼 두세요. 검토 판단에 사용하면 안 됩니다.")
        if device_text: st.caption(device_text)
    try: status_map, analyzed = repo.review_status_map(), repo.analyzed_events()
    except Exception as e: st.sidebar.error(f"검토 기록을 불러오지 못했습니다: {e}"); status_map, analyzed = {}, set()
    df = build_list(meta, status_map, analyzed, demo_df if (demo and demo_df is not None) else None, truth_loader() if show_gt else None)
    if q.strip(): df = df[df.event.str.contains(q.strip(), case=False, regex=False) | df.record.str.contains(q.strip(), case=False, regex=False)]
    if split: df = df[df.split.isin(split)]
    if status: df = df[df.review_status.isin(status)]
    df = df.reset_index(drop=True); st.sidebar.markdown(f"**경보 목록** ({len(df):,}건" + (", 시연 모드" if demo else "") + ")")
    shown = df.head(500)
    sel = st.sidebar.dataframe(_display(shown, demo, show_gt), hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row", key="alarm_table")
    st.sidebar.caption("목록에서 한 줄을 클릭하면 경보가 열립니다." + (" 상위 500건만 표시됩니다. 검색으로 좁혀 주세요." if len(df) > 500 else ""))
    chosen = None
    if q.strip() and (meta.event == q.strip()).any(): chosen = q.strip()
    rows = sel.selection.rows if sel is not None else []
    if rows: chosen = shown.iloc[rows[0]].event
    return chosen, q.strip(), show_gt
