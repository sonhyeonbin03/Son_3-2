"""시연용 대표 event 목록 생성 (한 번 실행). 선택 기준은 availability·q·입력 제외 민감도 등 모델/신호 정보뿐이며 공식 label은 사용하지 않는다.
seed 2027의 기존 Validation(B2 분석) / Test(최종 평가) 재분석 CSV에서 추출한다. 새 모델 튜닝에 쓰지 않는다.
실행: python -I -m app.services.build_demo_list  (vt_alarm_review에서)"""
import pandas as pd
from app.config import app_config as C

TYPES = {"A": "모든 신호 정상 · 결과 안정", "B": "PPG 신호 없음", "C": "ECG 한 채널 없음", "D": "신호 상태 낮음", "E": "입력 제외 시 점수 변화 큼", "F": "입력 제외 시 분석 결과 바뀜"}


def build(per_split=2):
    v = pd.read_csv(C.PROJ / "results" / "b2_reanalysis" / "b2_event_stability.csv").assign(split="validation")
    t = pd.read_csv(C.PROJ / "results" / "final_test" / "final_b2_test_reanalysis.csv").assign(split="test")
    d = pd.concat([v, t], ignore_index=True); d = d[d.seed == C.MODEL_SEED].drop(columns=["label"]).copy(); d["orig_availability"] = d.orig_availability.astype(str).str.zfill(3)
    chosen, rows = set(), []
    rules = {"A": (d[(d.orig_availability == "111") & ~d.any_state_flip & (d.max_abs_delta < 0.10) & (d.margin > 0.25) & (d.q_min > 0.9)], "max_abs_delta", True),
             "B": (d[d.orig_availability == "110"], "event", True), "C": (d[d.orig_availability.isin(["101", "011"])], "event", True),
             "D": (d[(d.q_min < 0.6) & (d.n_exclusion_conditions > 0)], "q_min", True), "E": (d[d.n_exclusion_conditions > 0], "max_abs_delta", False),
             "F": (d[(d.orig_availability == "111") & d.any_state_flip], "max_abs_delta", True)}
    for tp in "ABCDEF":
        pool, col, asc = rules[tp]
        for sp in ("validation", "test"):
            g = pool[(pool.split == sp) & ~pool.event.isin(chosen)].sort_values([col, "event"], ascending=[asc, True]).head(per_split)
            for r in g.itertuples(): chosen.add(r.event); rows.append(dict(event=r.event, record=r.record, split=sp, demo_type=tp, demo_desc=TYPES[tp]))
    out = pd.DataFrame(rows); C.REVIEW_DIR.mkdir(parents=True, exist_ok=True); out.to_csv(C.DEMO_CSV, index=False); return out


if __name__ == "__main__":
    o = build(); print(o.groupby("demo_type").size().to_dict(), "->", C.DEMO_CSV)
