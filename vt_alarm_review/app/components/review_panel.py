"""검토 의견 입력/저장. 검토자 판단은 공식 dataset label이 아닌 사용자 의견이며 별도 필드로만 저장한다."""
from app.config import app_config as C
from app.storage.review_repository import StorageError


def render_review(st, an, repo, model_info):
    ev = an["event"]
    try: existing = repo.get_review(ev)
    except StorageError as e: st.error(f"검토 기록을 불러오지 못했습니다: {e}"); return
    st.markdown("#### 검토 의견", help="검토자 판단은 공식 정답 label과 별도로 저장되는 사용자 의견입니다.")
    st.caption("파형과 AI 분석 결과를 확인한 뒤 검토자의 판단과 의견을 기록합니다.")
    if existing: st.caption(f"이전에 저장한 검토 기록이 있습니다. (처음 저장 {existing['created_at'][:16].replace('T', ' ')} · 마지막 수정 {existing['updated_at'][:16].replace('T', ' ')})")
    c1, c2 = st.columns(2)
    status = c1.selectbox("검토 상태", C.REVIEW_STATUSES, index=C.REVIEW_STATUSES.index(existing["review_status"]) if existing else 0, key=f"rv_status_{ev}")
    cur = existing["reviewer_assessment"] if existing and existing["reviewer_assessment"] else C.ASSESSMENTS[0]
    assess = c2.selectbox("검토자 판단", C.ASSESSMENTS, index=C.ASSESSMENTS.index(cur), key=f"rv_assess_{ev}", format_func=lambda x: C.ASSESSMENT_KO.get(x, x))
    note = st.text_area("의견", value=(existing["review_note"] or "") if existing else "", height=110, key=f"rv_note_{ev}", placeholder="검토 내용을 자유롭게 적어 주세요.")
    if st.button("검토 내용 저장", type="primary", key=f"rv_save_{ev}"):
        try: repo.save_review(ev, an["record"], status, assess, note, analysis=an if an.get("ok") else None, model=model_info); st.success("검토 내용이 저장되었습니다.")
        except StorageError as e: st.error(f"저장하지 못했습니다: {e}")
    with st.expander("이전 분석 기록 보기"):
        try: h = repo.history(ev)
        except StorageError as e: st.error(str(e)); return
        if not h: st.write("이전 분석 기록이 없습니다.")
        else: st.dataframe([{"분석 시각": r["analyzed_at"][:16].replace("T", " "), "분석 결과": C.STATE_KO.get(r["base_state"], r["base_state"]), "모델 점수": round(r["base_score"], 3)} for r in h], hide_index=True, width="stretch")
