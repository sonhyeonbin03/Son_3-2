"""입력 제외 비교: 같은 모델·같은 신호에서 일부 입력을 뺀 뒤 다시 분석한 결과 (참고 정보이며 자동 보류 아님)."""
import pandas as pd
from app.config import app_config as C


def cond_ko(name): return "전체 신호 사용" if name == "All inputs" else name.replace(" excluded", " 제외")


def flipped_rows(rows):
    """기준 결과와 상태가 달라진 조건 (표시용 계산. 재분석 결과 자체는 바꾸지 않는다)."""
    base = rows[0]; return [r for r in rows if not r["is_base"] and r["state"] != base["state"]]


def top_score_change(rows):
    """판단이 유지된 조건 중 점수 변화가 가장 큰 조건 (없으면 None)."""
    base = rows[0]; kept = [r for r in rows if not r["is_base"] and r["state"] == base["state"]]
    return max(kept, key=lambda r: abs(r["delta"])) if kept else None


def render_input_exclusion(st, an):
    re = an["reanalysis"]; rows = re["rows"]
    st.markdown("#### 입력 제외 비교")
    st.write("ECG 또는 PPG 일부를 제외한 뒤 같은 AI가 다시 분석한 결과입니다. 어떤 입력 신호가 빠졌을 때 AI 판단이 유지되는지 또는 바뀌는지 확인할 수 있습니다.")
    if re["n_conditions"] == 0: st.info("이 경보는 사용할 수 있는 ECG가 한 채널뿐이라 비교할 조합이 없습니다."); return
    base = rows[0]; flips = flipped_rows(rows)
    if flips:
        lines = "".join(f"<div>· <b>{cond_ko(r['condition'])}</b>: {C.STATE_KO[base['state']]} → <b>{C.STATE_KO[r['state']]}</b></div>" for r in flips)
        head = (f"{cond_ko(flips[0]['condition'])} 시 결과가 변경됩니다." if len(flips) == 1 else f"{len(flips)}개의 입력 조건에서 AI 판단이 변경되었습니다.")
        st.markdown(f"<div style='border:2px solid #b45309;border-radius:10px;padding:12px 16px;background:#fffbeb'><div style='font-size:13px;color:#92400e'>판단 변화 확인</div>"
                    f"<div style='font-size:18px;font-weight:700;color:#78350f;margin:2px 0 6px 0'>{head}</div>{lines}</div>", unsafe_allow_html=True)
        st.warning("입력 신호에 따라 AI 판단이 달라집니다.\n\n파형을 함께 확인해 주세요.")
    else:
        st.markdown("<div style='border:1px solid #0f766e;border-radius:10px;padding:12px 16px;background:#f0fdfa'><div style='font-size:13px;color:#475569'>판단 유지</div>"
                    "<div style='font-size:17px;font-weight:600;color:#0f3d3e'>일부 입력 신호를 제외해도 AI의 최종 판단은 유지되었습니다.</div></div>", unsafe_allow_html=True)
    df = pd.DataFrame([{"조건": cond_ko(r["condition"]), "분석 결과": C.STATE_KO[r["state"]], "모델 점수": f"{r['score']:.2f}", "변화": ("기준" if r["is_base"] else f"{r['delta']:+.2f}")} for r in rows])
    st.dataframe(df, hide_index=True, width="stretch")
    b = top_score_change(rows)
    if b:
        st.markdown(f"<div style='border:1px solid #cbd5e1;border-radius:10px;padding:10px 16px;background:#f8fafc'><div style='font-size:13px;color:#475569'>점수가 가장 많이 변한 조건" + (" (판단이 유지된 조건 중)" if flips else "") + "</div>"
                    f"<div style='font-size:18px;font-weight:600;color:#0f3d3e'>{cond_ko(b['condition'])}</div>"
                    f"<div style='margin-top:4px'>모델 점수 &nbsp;<b>{base['score']:.2f} → {b['score']:.2f}</b></div></div>", unsafe_allow_html=True)
        st.caption("이 값은 해당 신호의 임상적 중요도를 의미하지 않습니다.")
