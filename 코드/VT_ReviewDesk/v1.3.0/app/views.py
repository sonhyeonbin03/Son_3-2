"""The independently designed review desk's trace and result presentations."""
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from app.settings import CHANNEL_LABELS, STATES

TRACE_COLORS = ("#087E8B", "#6262B8", "#B57B17")


def traces(result, transformed=False, explanation=None, magnitude_limit=0.1):
    signal = result.get("pre" if transformed else "raw")
    availability = np.asarray(result.get("original_mask", result.get("mask", [False]*3)), dtype=bool)
    selected = np.asarray(result.get("mask", availability), dtype=bool)
    units = result.get("units", ["", "", ""])
    fitted = result.get("preprocessing_fitted", False)
    labels = []
    for index, name in enumerate(CHANNEL_LABELS):
        unit = ("모델 입력" if fitted else "전처리 미리보기") if transformed else str(units[index])
        labels.append(f"{name}  {unit}" + (" / 비교에서 제외" if not selected[index] else "") if availability[index] else f"{name}  기록·전처리 기준 사용 불가")
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.10, subplot_titles=labels)
    for index in range(3):
        if signal is not None and availability[index] and signal[index] is not None:
            y = np.asarray(signal[index], dtype=float)
            x = np.arange(len(y)) / float(result.get("fs", 250)) - 10
            mapped = None
            if explanation and explanation.get("status") == "complete" and selected[index]:
                channel_maps = explanation.get("channel_maps", [])
                candidate = next((item for item in channel_maps if item.get("channel_index") == index), None)
                if candidate and candidate.get("values") is not None:
                    mapped = np.asarray(candidate["values"], float)
            if mapped is not None and len(mapped) == len(y):
                finite = y[np.isfinite(y)]
                low, high = (float(finite.min()), float(finite.max())) if len(finite) else (-1, 1)
                margin = max((high-low)*0.12, 0.01)
                figure.add_trace(go.Heatmap(x=x, y=[low-margin, high+margin], z=np.stack([mapped, mapped]),
                                  zmin=-magnitude_limit, zmax=magnitude_limit, colorscale=INFLUENCE_COLORS,
                                  showscale=False, hoverinfo="skip", name="겹친 가림창의 평균 영향 추정"), row=index+1, col=1)
                intervals = [item for item in explanation.get("intervals", []) if item.get("channel_index") == index]
                if intervals:
                    figure.add_trace(go.Scatter(x=[(item["start_seconds"]+item["end_seconds"])/2 for item in intervals],
                                      y=[low-margin*0.6]*len(intervals), mode="markers", name="실제 가림창",
                                      marker=dict(size=7, color=[item["delta_score"] for item in intervals],
                                                  cmin=-magnitude_limit, cmax=magnitude_limit, colorscale=INFLUENCE_COLORS,
                                                  line=dict(width=0.5, color="#7A8899")),
                                      customdata=[[item["start_seconds"],item["end_seconds"],item["delta_score"]] for item in intervals],
                                      hovertemplate=CHANNEL_LABELS[index]+" 실제 가림창<br>[%{customdata[0]:.2f}, %{customdata[1]:.2f})초<br>Δscore %{customdata[2]:+.5f}<extra></extra>"), row=index+1,col=1)
            figure.add_trace(go.Scattergl(x=x, y=y, mode="lines", name=CHANNEL_LABELS[index],
                              line=dict(color=TRACE_COLORS[index] if selected[index] else "#8C99A8", width=1.15),
                              opacity=1 if selected[index] else 0.4, connectgaps=False,
                              customdata=mapped if mapped is not None else np.full(len(y),np.nan),
                              hovertemplate=CHANNEL_LABELS[index]+"<br>경보 상대 %{x:.3f}초<br>값 %{y:.4g} "+(str(units[index]) if not transformed else "정규화값")+
                              ("<br>겹친 창 평균 Δscore %{customdata:+.5f}" if mapped is not None else "")+"<extra></extra>"), row=index+1, col=1)
        else:
            suffix = "" if index == 0 else str(index+1)
            figure.add_annotation(x=0.5, y=0.5, xref=f"x{suffix} domain", yref=f"y{suffix} domain",
                                  text="기록된 유효 입력이 없습니다", showarrow=False, font=dict(color="#788AA0", size=12))
        figure.add_vline(x=0, line_dash="dot", line_width=1, line_color="#8F9DB0", row=index+1, col=1)
        figure.update_yaxes(gridcolor="#E9EEF5", zeroline=False, nticks=4, row=index+1, col=1)
    figure.update_xaxes(range=[-10, 0], tickvals=[-10, -8, -6, -4, -2, 0],
                         ticktext=["−10", "−8", "−6", "−4", "−2", "0"], gridcolor="#E1E8F1", zeroline=False)
    figure.update_xaxes(title_text="경보 발생 전 시간 (초)", row=3, col=1)
    figure.add_annotation(x=0,y=1,xref="x3",yref="y3 domain",text="0초 경보 경계",showarrow=False,
                          xanchor="right",yanchor="top",font=dict(size=10,color="#52667E"),
                          bgcolor="rgba(255,255,255,.88)",borderpad=2)
    figure.update_layout(height=415, margin=dict(l=38, r=24, t=26, b=35), showlegend=False,
                          paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", hovermode="closest",
                          font=dict(family="Malgun Gothic, Segoe UI, sans-serif", size=11, color="#152B45"))
    for annotation in figure.layout.annotations:
        if annotation.xref == "paper":
            annotation.update(x=0, xanchor="left", font=dict(size=11, color="#52667E"))
    return figure


INFLUENCE_COLORS = [[0, "rgba(48,99,201,0.72)"], [0.5, "rgba(255,255,255,0)"], [1, "rgba(225,132,34,0.72)"]]


def combination_figure(bundle, selected_key):
    rows = bundle.get("rows", [])
    labels = ["+".join(name for name, flag in zip(("II", "V", "PPG"), row["mask"]) if flag) or "입력 없음" for row in rows]
    inclusion = [[1 if row["mask"][i] else (0 if row["original_mask"][i] else -1) for i in range(3)] for row in rows]
    text = [["●" if value == 1 else ("—" if value == 0 else "×") for value in line] for line in inclusion]
    figure = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.31,0.69], horizontal_spacing=0.04)
    figure.add_trace(go.Heatmap(x=["ECG II","ECG V","PPG"],y=labels,z=inclusion,zmin=-1,zmax=1,
                      colorscale=[[0,"#D9E0E8"],[.49,"#F3F6FA"],[.51,"#F3F6FA"],[1,"#526BDD"]],
                      text=text,texttemplate="%{text}",showscale=False,
                      hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"),row=1,col=1)
    base_state = bundle.get("base",{}).get("state")
    colors = ["#152B45" if row.get("is_base") else ("#B57B17" if row.get("state")!=base_state and row.get("state")!="defer" else "#6279D8") for row in rows]
    bar_text = [(f"{row['score']:.3f} / {STATES.get(row['state'], '판단 보류')}"+
                (f" / {row['delta_score']:+.3f}" if row.get("delta_score") is not None and not row.get("is_base") else "")) if row.get("score") is not None else "판단 보류" for row in rows]
    figure.add_trace(go.Bar(x=[row.get("score") for row in rows],y=labels,orientation="h",marker_color=colors,
                            text=bar_text,textposition="auto",customdata=[row.get("delta_score") for row in rows],
                            hovertemplate="%{y}<br>모델 점수 %{x:.5f}<br>전체 대비 %{customdata:+.5f}<extra></extra>"),row=1,col=2)
    threshold = next((row.get("threshold") for row in rows if row.get("threshold") is not None),None)
    if threshold is not None:
        figure.add_vline(x=threshold,line_dash="dot",line_color="#304158",annotation_text=f"고정 기준 {threshold:.3f}",row=1,col=2)
    for index,row in enumerate(rows):
        if row.get("score") is None:
            figure.add_annotation(x=.05,y=labels[index],xref="x2",yref="y2",text="판단 보류",showarrow=False,font=dict(color="#718198"))
        if row["key"] == selected_key:
            figure.add_hrect(y0=index-.45,y1=index+.45,fillcolor="rgba(59,91,219,.08)",line_width=1,line_color="#3B5BDB",row=1,col=2)
    figure.update_yaxes(autorange="reversed",categoryorder="array",categoryarray=labels,tickfont=dict(size=11))
    figure.update_xaxes(side="top",row=1,col=1)
    figure.update_xaxes(range=[0,1],title_text="모델 점수 (보정된 임상 확률 아님)",row=1,col=2)
    figure.update_layout(height=max(265,44*len(rows)+70),showlegend=False,bargap=.32,
                         margin=dict(l=5,r=10,t=30,b=25),paper_bgcolor="#FFFFFF",plot_bgcolor="#FFFFFF",
                         font=dict(family="Malgun Gothic, Segoe UI, sans-serif",color="#152B45",size=11))
    return figure


def score_string(value):
    return "제공 안 됨" if value is None or not np.isfinite(value) else f"{float(value):.4f}"


def outcome(st, result, heading):
    state = result.get("state", "defer")
    tone = "hold" if state == "defer" else "ready"
    st.markdown(f"<div class='desk-outcome {tone}'><div class='desk-outcome-heading'>{html.escape(heading)}</div>"
                f"<div class='desk-outcome-state'>{STATES.get(state, '판단 보류')}</div>"
                f"<div class='desk-score'>모델 점수　{score_string(result.get('score'))}</div></div>", unsafe_allow_html=True)


def availability_strip(st, original_mask, excluded, channels):
    columns = st.columns(3)
    for index, (column, label) in enumerate(zip(columns, CHANNEL_LABELS)):
        text = "사용 가능" if original_mask[index] else "사용 불가"
        if original_mask[index] and channels[index] in excluded:
            text = "비교에서 제외"
        column.markdown(f"<div class='desk-channel' style='border-top-color:{TRACE_COLORS[index]}'>"
                        f"<b>{label}</b><span>{text}</span></div>", unsafe_allow_html=True)


def flag_table(result):
    flags = result.get("technical_flags", [])
    rows = []
    for item in flags:
        rows.append({"채널": item.get("channel"), "초기 기술 플래그": ", ".join(item.get("flags", [])) or "감지된 항목 없음",
                     "비유한 샘플 비율": item.get("non_finite_ratio"), "최장 동일값 구간 (초)": item.get("longest_constant_seconds"),
                     "반복 극값 비율": item.get("repeated_extrema_ratio"), "원본 단위": item.get("source_unit")})
    return pd.DataFrame(rows)


CSS = """
<style>
[data-testid="stAppViewContainer"]{background:#F3F6FA}
.block-container{max-width:1510px;padding:4.2rem 2rem 2rem}
html,body,[data-testid="stApp"]{font-family:'Malgun Gothic','Segoe UI Variable','Segoe UI',sans-serif;color:#152B45}
h1,h2,h3{color:#152B45;letter-spacing:-.035em}h3{font-size:1.1rem!important}
[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:#FFFFFF}
[data-testid="stTabs"] [role="tablist"]{gap:1.5rem;border-bottom:1px solid #D7E0EB}
[data-testid="stTabs"] [aria-selected="true"]{color:#304EC0;font-weight:700}
[data-testid="stForm"]{background:#FFFFFF;border:1px solid #D7E0EB;border-radius:12px}
.desk-mast{display:flex;align-items:baseline;gap:1rem;padding:0 0 .7rem;border-bottom:2px solid #152B45;margin-bottom:.8rem}
.desk-mast strong{font-size:1.55rem;letter-spacing:-.05em}.desk-mast span{font-size:.85rem;color:#60748C}
.desk-channel{padding:.5rem .7rem;border-top:3px solid;background:#FFFFFF;border-radius:4px}
.desk-channel b{font-size:.86rem}.desk-channel span{display:block;color:#60748C;font-size:.78rem;margin-top:.1rem}
.desk-outcome{border-radius:9px;padding:.75rem .9rem;margin:.3rem 0 .5rem;border:1px solid #D7E0EB;background:#FFFFFF}
.desk-outcome.ready{border-left:4px solid #3B5BDB}.desk-outcome.hold{border-left:4px solid #B57B17;background:#FFFCF5}
.desk-outcome-heading{font-size:.77rem;color:#60748C}.desk-outcome-state{font-size:1.22rem;font-weight:700;margin:.1rem 0 .2rem}
.desk-score{font-size:.84rem;color:#52667E}
.desk-influence-legend{display:flex;flex-wrap:wrap;gap:.4rem 1rem;font-size:.78rem}.desk-influence-legend .positive{color:#98580F}.desk-influence-legend .negative{color:#2C5CAD}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #7595FF!important;outline-offset:2px}
@media(max-width:900px){
 .block-container{padding:4.2rem 1rem 2rem}
 .desk-mast{display:block}.desk-mast span{display:block;margin-top:.3rem}
 .st-key-desk_topline [data-testid="stHorizontalBlock"],
 .st-key-desk_selection [data-testid="stHorizontalBlock"],
 .st-key-desk_note_fields [data-testid="stHorizontalBlock"],
 .st-key-desk_note_actions [data-testid="stHorizontalBlock"],
 .st-key-desk_history_panels [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:.65rem 1rem!important}
 .st-key-desk_selection [data-testid="stHorizontalBlock"]>[data-testid="stColumn"],
 .st-key-desk_note_fields [data-testid="stHorizontalBlock"]>[data-testid="stColumn"],
 .st-key-desk_history_panels [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 calc(50% - .5rem)!important;width:calc(50% - .5rem)!important;min-width:0!important}
 .st-key-desk_topline [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child,
 .st-key-desk_note_fields [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3),
 .st-key-desk_history_panels [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){flex:0 0 100%!important;width:100%!important;min-width:0!important}
 .st-key-desk_topline [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:not(:first-child){flex:1 1 calc(50% - .5rem)!important;min-width:0!important}
 .st-key-desk_note_actions [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important;min-width:0!important}
 .st-key-desk_workbench [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] .st-key-desk_waveform){flex-direction:column!important;align-items:stretch!important;gap:1.2rem!important}
 .st-key-desk_workbench [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] .st-key-desk_waveform)>[data-testid="stColumn"]{flex:0 0 100%!important;width:100%!important;min-width:100%!important}
}
@media(max-width:520px){
 .st-key-desk_selection [data-testid="stHorizontalBlock"]>[data-testid="stColumn"],
 .st-key-desk_note_fields [data-testid="stHorizontalBlock"]>[data-testid="stColumn"],
 .st-key-desk_history_panels [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:0 0 100%!important;width:100%!important}
 .desk-mast strong{font-size:1.4rem}
}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""
