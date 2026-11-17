"""05_vt_b2_reanalysis_abstention.ipynb 생성기 (공식 B2 = B1 고정 + 입력 제외 재분석 + stability-aware abstention + 3상태). 모델 학습 없음."""
import json, re
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
B0NB = json.load(open(ROOT / "03_vt_b0_basic_fusion.ipynb", encoding="utf-8"))
B0SRC = ["".join(c["source"]) for c in B0NB["cells"] if c["cell_type"] == "code"]
def pick(marker):
    m = [s for s in B0SRC if marker in s]; assert len(m) == 1, (marker, len(m)); return m[0]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 05. 공식 B2 — B1 고정 + 입력 제외 재분석 + stability-aware 보류 + 3상태 출력

**질문**: "같은 경보에서 사용 가능한 입력을 제외했을 때 판단이 흔들리는 사례를 찾아 보류하면, 같은 결과 제공 비율에서 단순 score 기반 보류보다 안전한 검토가 가능한가?"

**새 모델을 학습하지 않는다.** B1 seed 2026/2027/2028의 best checkpoint(가중치, Validation 기준 threshold, 전처리·q 설정)를 그대로 불러 같은 event·같은 10초 window·같은 q·같은 classifier로 **availability mask만 바꿔** 다시 추론한다. 제외된 channel은 `availability = 0`, `quality = 0`, 입력 tensor = 0(embedding 0, gate weight 0)이고 다른 channel의 파형·q는 바꾸지 않는다. 원래 unavailable인 channel은 복원하지 않으며 모든 조건에서 `a_II + a_V ≥ 1`(PPG-only, 전부 결손은 분석하지 않음).

**정책(Validation에서 동결, Test는 열지 않음; `TEST_EVALUATION_ENABLED = False`)**
- *입력 제외 민감도*(인과적 중요도가 아님): 유효한 모든 부분 mask에서의 score 변화 `max_abs_delta`, 판정 상태 변화 `any_state_flip`.
- **B1 score-only 보류(기준 정책)**: `margin = |p_base − t_seed|`가 작은 event부터 보류.
- **B2 stability-aware 보류**: ① `any_state_flip = True` 우선, ② 그 안에서 `max_abs_delta` 큰 순, ③ flip 없는 event도 `max_abs_delta` 큰 순. 학습형 uncertainty model 없음. 동률은 event ID 순으로 결정적 처리.
- **coverage grid** 70/80/90/95/100%, **primary = 80%**(결과를 보고 바꾸지 않음). 두 정책은 같은 수의 event를 보류한다(`n_keep = round(coverage × n)`).
- **3상태**: Alarm Support(`p_base ≥ t_seed`) / Suspected False Alarm(`p_base < t_seed`) / Abstain. 입력 제외 score를 최종 score로 평균·앙상블하지 않는다. Abstain은 학습 label이 아니다.
- **Validation 개발 목표의 우선순위**: ① True VT를 Suspected False Alarm으로 보내는 오류(mis-triage) 최소화, ② False alarm triage, ③ coverage. (의료 안전 기준이 아니다.)
""")

md("## 1. 설정 (B0/B1 설정 셀 재사용, B2 경로)")
cfg = pick("RUN_B0_FULL_TRAINING      =")
cfg = re.sub(r"RUN_B0_FULL_TRAINING\s+= \w+\s+#[^\n]*", "RUN_B2_REANALYSIS         = True    # B1 고정 checkpoint 재추론(학습 없음)", cfg)
old = 'RES, CKPT, FIG = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion", PROJ / "figures" / "b0_basic_fusion"'
assert old in cfg
cfg = cfg.replace(old, 'B0RES = PROJ / "results" / "b0_basic_fusion"\nB1RES, B1CKPT = PROJ / "results" / "b1_quality_fusion", PROJ / "checkpoints" / "b1_quality_fusion"       # B1 (수정 금지, 읽기만)\nRES, FIG = PROJ / "results" / "b2_reanalysis", PROJ / "figures" / "b2_reanalysis"')
cfg = cfg.replace("for p in (RES, CKPT, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)", "for p in (RES, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)")
assert "CKPT" not in cfg.replace("B1CKPT", "") and "RUN_B2_REANALYSIS" in cfg
code(cfg)
md("## 2. event metadata · 원신호 · availability · 전처리 (B0/B1과 동일 코드)")
code(pick("ev = pd.read_csv(E0RES")); code(pick("N = len(ev); RAW")); code(pick("fin = np.isfinite(RAW)")); code(pick("def fill_nf(x)"))
md("## 3. 모델 정의 (B0/B1과 동일 클래스) · 평가 helper")
code(pick("def conv_blk").split('json.dump(dict(model="B0BasicFusion"')[0])
code(pick("def set_seed").split("def train_one")[0])

md("""
## 4. Validation 데이터 구성 · B1 checkpoint 로드 · 기준 점수 재현 확인
Validation event만 구성한다(Test tensor는 만들지 않는다). q는 B1 단계에서 동결·저장된 `quality_components_by_event.csv`의 값을 그대로 읽는다(재계산·수정 없음). B1 checkpoint를 읽어 *자연 availability + 실제 q*로 추론한 점수가 B1이 저장한 Validation 예측과 일치하는지 확인한다.
""")
code(r'''
VALM = ((ev.split == "validation") & ev.in_B0).values; gv = np.flatnonzero(VALM); n_val = len(gv); dev = CFG["device"]
XV = dict(ii=torch.from_numpy(X_II[gv]), v=torch.from_numpy(X_V[gv]), ppg=torch.from_numpy(X_P[gv])); AV = A[gv].astype(np.float32)
yv = ev.label.values[gv].astype(int); evid = ev.event.values[gv]; recs = ev.record.values[gv]
qc = pd.read_csv(B1RES / "quality_components_by_event.csv", usecols=["channel", "event", "q"]); QV = np.zeros((n_val, 3), np.float32)
for k, ch in enumerate(CH_NAMES): QV[:, k] = pd.Series(evid).map(qc[qc.channel == ch].set_index("event").q).fillna(0).values
assert ((QV > 0) == (AV > 0)).all(), "q>0 ⇔ available 가 아님"
print("Validation n =", n_val, "| True", int(yv.sum()), "| False", int(n_val - yv.sum()), "| records", len(set(recs)))
B1P = {s_: pd.read_csv(B1RES / f"b1_validation_predictions_seed{s_}.csv") for s_ in SEEDS}
for s_ in SEEDS: assert (B1P[s_].event.values == evid).all() and (B1P[s_].a_II.values == AV[:, 0]).all() and (B1P[s_].a_V.values == AV[:, 1]).all() and (B1P[s_].a_PPG.values == AV[:, 2]).all() and np.allclose(B1P[s_][["q_II", "q_V", "q_PPG"]].values, QV, atol=1e-6)
CK = {}; MODEL = {}
for s_ in SEEDS:
    ck = torch.load(PROJ / "checkpoints" / "b1_quality_fusion" / f"b1_quality_seed{s_}_best.pt", map_location="cpu", weights_only=False); CK[s_] = ck
    m = B0BasicFusion().to(dev); m.load_state_dict(ck["state_dict"]); m.eval(); MODEL[s_] = m
    assert abs(ck["val_opt_threshold"] - float(B1P[s_].threshold_val_opt.iloc[0])) < 1e-9 and ck["seed"] == s_
THR = {s_: float(CK[s_]["val_opt_threshold"]) for s_ in SEEDS}; print("B1 seed thresholds (frozen):", {k: round(v, 4) for k, v in THR.items()}, "| best epochs", {s_: CK[s_]["best_epoch"] for s_ in SEEDS})

@torch.no_grad()
def run_mask(model, idx, m):
    """idx: Validation event index 배열, m: (3,) 0/1 mask → (prob, gate weight) ; 제외 channel은 입력 0, availability 0, quality 0"""
    ps, ws = [], []; mt = torch.tensor(m, dtype=torch.float32)
    for i in range(0, len(idx), 256):
        j = torch.from_numpy(idx[i:i + 256]); a = mt.expand(len(j), 3).clone(); q = torch.from_numpy(QV[j.numpy()]) * a
        xi, xv_, xp = XV["ii"][j] * a[:, 0].view(-1, 1, 1), XV["v"][j] * a[:, 1].view(-1, 1, 1), XV["ppg"][j] * a[:, 2].view(-1, 1, 1)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"): lg, w = model(xi.to(dev), xv_.to(dev), xp.to(dev), a.to(dev), q.to(dev))
        ps.append(torch.sigmoid(lg.float()).cpu().numpy()); ws.append(w.float().cpu().numpy())
    return np.concatenate(ps), np.concatenate(ws)
# 기준 재현: 자연 availability
for s_ in SEEDS:
    pb = np.zeros(n_val);
    for pt in np.unique(AV, axis=0): idx = np.flatnonzero((AV == pt).all(1)); pb[idx] = run_mask(MODEL[s_], idx, pt)[0]
    d = np.abs(pb - B1P[s_].prob.values).max(); print(f"seed {s_}: 자연 입력 재추론 vs B1 저장 Validation 확률 max|Δ| = {d:.2e}", "| AUROC %.4f" % roc_auc_score(yv, pb)); assert d < 2e-3
''')

md("""
## 5. 유효 입력 조합 전체 재추론 (Validation, seed별)
원래 available한 channel의 부분집합 중 `II 또는 V`가 최소 하나 남는 mask만 평가한다: `111, 110, 101, 011, 100, 010`(원래 available의 부분집합일 때만). `001`, `000`은 평가하지 않는다. 자연 mask 자체가 기준(base) 조건이다.
""")
code(r'''
MASKS = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 1, 0)]; mstr = lambda m: "".join(str(int(x)) for x in m)
def excl_name(a, m): ex = [CH_NAMES[k] for k in range(3) if a[k] > 0 and m[k] == 0]; return "+".join(ex) if ex else "none"
RP = {}; t0_ = time.time()
for s_ in SEEDS:
    rows = []
    for m in MASKS:
        idx = np.flatnonzero(((AV >= np.array(m, np.float32)).all(1)) & (AV[:, 0] + AV[:, 1] >= 1));
        if not len(idx): continue
        p, w = run_mask(MODEL[s_], idx, m)
        for r_, i in enumerate(idx):
            base = bool((AV[i] == np.array(m)).all()); qi = QV[i] * np.array(m)
            rows.append(dict(record=recs[i], event=evid[i], vi=int(i), label=int(yv[i]), seed=s_, orig_availability=mstr(AV[i]), analysis_mask=mstr(m), is_base=base, excluded_channels=excl_name(AV[i], m),
                             q_II=qi[0], q_V=qi[1], q_PPG=qi[2], vt_score=float(p[r_]), threshold=THR[s_], binary_state="Alarm Support" if p[r_] >= THR[s_] else "Suspected False Alarm", w_II=w[r_, 0], w_V=w[r_, 1], w_PPG=w[r_, 2]))
    RP[s_] = pd.DataFrame(rows).sort_values(["vi", "analysis_mask"], ascending=[True, False]).reset_index(drop=True); RP[s_].drop(columns="vi").to_csv(RES / f"b2_reanalysis_predictions_seed{s_}.csv", index=False)
    assert (RP[s_].groupby("vi").is_base.sum() == 1).all() and RP[s_][~RP[s_].is_base].analysis_mask.isin(["110", "101", "011", "100", "010"]).all()
    assert np.isfinite(RP[s_][["vt_score", "w_II", "w_V", "w_PPG"]].values).all()
    ex = RP[s_][RP[s_].excluded_channels != "none"]; assert ((ex.excluded_channels.str.contains("II") & (ex.analysis_mask.str[0] == "1")).sum() == 0)     # 제외된 channel은 mask 0
print(f"재추론 {time.time()-t0_:.0f}s |", {s_: dict(total_runs=len(RP[s_]), base=int(RP[s_].is_base.sum()), exclusion=int((~RP[s_].is_base).sum())) for s_ in SEEDS})
print("원래 availability pattern별 event 수 / 조건 수:"); print(pd.DataFrame({"events": pd.Series(["".join(str(int(x)) for x in a) for a in AV]).value_counts(), "conditions_per_event": RP[SEEDS[0]].groupby("orig_availability").size() / pd.Series(["".join(str(int(x)) for x in a) for a in AV]).value_counts()}).round(2).to_string())
''')

md("""
## 6. Event별 stability metric (입력 제외에 따른 *모델 민감도*; 인과적 중요도가 아님)
`p_base`(자연 입력), `p_min`/`p_max`(base 포함 유효 조건 중 최소/최대 score), `max_abs_delta = max |p_cond − p_base|`(제외 조건만), `score_range = p_max − p_min`, `state_flip_count`(base binary state와 다른 상태가 되는 제외 조건 수), `any_state_flip`, `most_influential_exclusion`(|Δ|가 가장 큰 제외 조건). 유효한 제외 조건이 하나도 없는 event(예: 자연 `100`, `010`)는 *재분석 불가*이며 `max_abs_delta = 0`, `n_exclusion_conditions = 0`으로 기록한다.
""")
code(r'''
ST = []
for s_ in SEEDS:
    t_ = THR[s_]
    for vi, g in RP[s_].groupby("vi"):
        b = g[g.is_base].iloc[0]; ex = g[~g.is_base]; pb = b.vt_score; dl = (ex.vt_score - pb).values; flip = ((ex.vt_score >= t_) != (pb >= t_)).values
        k = int(np.argmax(np.abs(dl))) if len(dl) else -1
        ST.append(dict(record=b.record, event=b.event, vi=vi, label=b.label, seed=s_, orig_availability=b.orig_availability, n_exclusion_conditions=len(ex), p_base=pb, threshold=t_, base_state=b.binary_state, p_min=g.vt_score.min(), p_max=g.vt_score.max(),
                       max_abs_delta=float(np.abs(dl).max()) if len(dl) else 0.0, score_range=g.vt_score.max() - g.vt_score.min(), state_flip_count=int(flip.sum()), any_state_flip=bool(flip.any()),
                       most_influential_exclusion=(ex.excluded_channels.iloc[k] if k >= 0 else "none"), margin=abs(pb - t_), q_min=float(QV[vi][AV[vi] > 0].min()), q_mean=float(QV[vi][AV[vi] > 0].mean())))
ST = pd.DataFrame(ST); ST.drop(columns="vi").to_csv(RES / "b2_event_stability.csv", index=False)
rows = []
for s_ in SEEDS:
    d = ST[ST.seed == s_]; r = dict(seed=s_, n=len(d), n_with_conditions=int((d.n_exclusion_conditions > 0).sum()), any_state_flip_n=int(d.any_state_flip.sum()), any_state_flip_pct=100 * d.any_state_flip.mean(),
                                    flip_pct_true=100 * d[d.label == 1].any_state_flip.mean(), flip_pct_false=100 * d[d.label == 0].any_state_flip.mean(), max_abs_delta_mean=d.max_abs_delta.mean(), max_abs_delta_median=d.max_abs_delta.median(),
                                    score_range_mean=d.score_range.mean(), score_range_median=d.score_range.median())
    dc = d[d.n_exclusion_conditions > 0]; r.update(flip_pct_among_conditioned=100 * dc.any_state_flip.mean(), max_abs_delta_mean_cond=dc.max_abs_delta.mean(), max_abs_delta_median_cond=dc.max_abs_delta.median()); rows.append(r)
STS = pd.DataFrame(rows); print(STS.round(3).T.to_string()); print("\n3-seed 평균:"); print(STS.drop(columns="seed").mean().round(3).to_string())
''')

md("""
## 7. 보류 정책 · 3상태 · 같은 coverage에서 비교
각 seed·coverage에서 두 정책이 *같은 수*의 event를 보류한다(`n_abstain = n − round(coverage·n)`). 비보류 event는 자연 입력의 B1 score로 `Alarm Support / Suspected False Alarm`을 정한다(입력 제외 score는 최종 score가 아님). 지표: True VT mis-triage = True 중 Suspected False Alarm / 전체 True(보류는 mis-triage가 아님), True VT support = True 중 Alarm Support / 전체 True, False alarm triage = False 중 Suspected False Alarm / 전체 False, coverage, abstention rate.
""")
code(r'''
COVS = [1.00, 0.95, 0.90, 0.80, 0.70]; PRIMARY = 0.80; rank_tb = np.argsort(np.argsort(evid))      # event ID 순 결정적 tie-break
def order_score_only(margin, tb): return np.lexsort((tb, margin))                              # margin 작은 순
def order_b2(flip, mad, tb): return np.lexsort((tb, -mad, -flip.astype(int)))                    # flip 우선 → max_abs_delta 큰 순
def policy_metrics(y, pred, ab):
    nt, nf_ = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1); keep = ~ab
    t_as, t_sfa, t_ab = int(((y == 1) & keep & pred).sum()), int(((y == 1) & keep & ~pred).sum()), int(((y == 1) & ab).sum()); f_as, f_sfa, f_ab = int(((y == 0) & keep & pred).sum()), int(((y == 0) & keep & ~pred).sum()), int(((y == 0) & ab).sum())
    return dict(true_AS=t_as, true_SFA=t_sfa, true_ABS=t_ab, false_AS=f_as, false_SFA=f_sfa, false_ABS=f_ab, true_mis_triage=t_sfa / nt, true_support=t_as / nt, false_alarm_triage=f_sfa / nf_, false_as_rate=f_as / nf_, coverage=keep.mean(), abstention_rate=ab.mean())
SD = {s_: ST[ST.seed == s_].sort_values("vi").reset_index(drop=True) for s_ in SEEDS}; ABS = {}; rows, t3 = [], []
for s_ in SEEDS:
    d = SD[s_]; assert (d.vi.values == np.arange(n_val)).all(); pred = (d.p_base.values >= THR[s_]); orders = {"score_only_B1": order_score_only(d.margin.values, rank_tb), "stability_B2": order_b2(d.any_state_flip.values, d.max_abs_delta.values, rank_tb)}
    for cv in COVS:
        n_abs = n_val - int(round(cv * n_val))
        for pol, od in orders.items():
            ab = np.zeros(n_val, bool); ab[od[:n_abs]] = True; ABS[(s_, cv, pol)] = ab; r = dict(seed=s_, coverage_target=cv, policy=pol, n_abstain=n_abs, **policy_metrics(yv, pred, ab)); rows.append(r)
            for lb in ("True", "False"): pf = "true" if lb == "True" else "false"; t3.append(dict(seed=s_, coverage_target=cv, policy=pol, label=lb, Alarm_Support=r[f"{pf}_AS"], Suspected_False_Alarm=r[f"{pf}_SFA"], Abstain=r[f"{pf}_ABS"]))
CC = pd.DataFrame(rows); T3 = pd.DataFrame(t3); T3.to_csv(RES / "b2_3state_tables.csv", index=False)
mets = ["true_mis_triage", "true_support", "false_alarm_triage", "false_as_rate", "coverage", "abstention_rate"]
agg = CC.groupby(["coverage_target", "policy"])[mets + ["true_SFA", "true_AS", "true_ABS", "false_SFA", "false_AS", "false_ABS"]].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]; agg = agg.reset_index()
CC2 = pd.concat([CC, agg.assign(seed="mean±std")], ignore_index=True); CC2.to_csv(RES / "b2_coverage_comparison.csv", index=False)
fm = lambda s_, c: f"{agg.loc[(agg.coverage_target == c[0]) & (agg.policy == c[1]), s_ + '_mean'].iloc[0]:.4f}±{agg.loc[(agg.coverage_target == c[0]) & (agg.policy == c[1]), s_ + '_std'].iloc[0]:.4f}"
print("[3-seed 평균±표준편차: coverage × policy]")
tab = pd.DataFrame([dict(coverage=c, policy=p, **{m: fm(m, (c, p)) for m in ["true_mis_triage", "true_support", "false_alarm_triage", "abstention_rate"]}) for c in COVS for p in ("score_only_B1", "stability_B2")]); print(tab.to_string(index=False))
print("\n[seed별 primary 80%]"); print(CC[CC.coverage_target == PRIMARY][["seed", "policy", "n_abstain", "true_AS", "true_SFA", "true_ABS", "false_AS", "false_SFA", "false_ABS", "true_mis_triage", "true_support", "false_alarm_triage"]].round(4).to_string(index=False))
dif = []
for cv in COVS:
    for s_ in SEEDS:
        a_ = CC[(CC.seed == s_) & (CC.coverage_target == cv) & (CC.policy == "stability_B2")].iloc[0]; b_ = CC[(CC.seed == s_) & (CC.coverage_target == cv) & (CC.policy == "score_only_B1")].iloc[0]
        dif.append(dict(coverage=cv, seed=s_, d_true_mis_triage=a_.true_mis_triage - b_.true_mis_triage, d_false_alarm_triage=a_.false_alarm_triage - b_.false_alarm_triage, d_true_support=a_.true_support - b_.true_support, d_true_SFA_n=int(a_.true_SFA - b_.true_SFA), d_false_AS_n=int(a_.false_AS - b_.false_AS)))
DF = pd.DataFrame(dif); print("\n[B2 − score-only B1, coverage·seed별]"); print(DF.round(4).to_string(index=False)); print("\n[3-seed 평균 B2 − B1]"); print(DF.groupby("coverage")[["d_true_mis_triage", "d_false_alarm_triage", "d_true_support", "d_true_SFA_n", "d_false_AS_n"]].mean().round(4).to_string())
DF.to_csv(RES / "b2_policy_difference_by_coverage.csv", index=False)
''')

md("""
## 8. Record-cluster bootstrap (primary 80% coverage)
같은 Validation event에서 두 정책의 차이(B2 − score-only B1)를 record 단위로 1,000회 resample해 95% 구간을 구한다(`RandomState(0)`). 각 resample에서 정책의 규칙(80% coverage, 같은 ranking key)을 *다시 적용*한다. Validation 전용이며 CI가 0을 포함하면 우월성을 확정적으로 표현하지 않는다.
""")
code(r'''
def boot_policy(seed_list, cv, n_boot=1000, rs_seed=0):
    rs = np.random.RandomState(rs_seed); rg = {r: np.flatnonzero(recs == r) for r in np.unique(recs)}; keys = list(rg); out = {s_: [] for s_ in seed_list}; out["mean"] = []
    for _ in range(n_boot):
        ii = np.concatenate([rg[keys[k]] for k in rs.randint(0, len(keys), len(keys))]); y = yv[ii]
        if y.min() == y.max(): continue
        n_ = len(ii); n_abs = n_ - int(round(cv * n_)); tb = np.arange(n_); per = []
        for s_ in seed_list:
            d = SD[s_]; pred = d.p_base.values[ii] >= THR[s_]; res = []
            for od in (order_score_only(d.margin.values[ii], tb), order_b2(d.any_state_flip.values[ii], d.max_abs_delta.values[ii], tb)):
                ab = np.zeros(n_, bool); ab[od[:n_abs]] = True; m = policy_metrics(y, pred, ab); res.append(m)
            row = (res[1]["true_mis_triage"] - res[0]["true_mis_triage"], res[1]["false_alarm_triage"] - res[0]["false_alarm_triage"], res[1]["true_support"] - res[0]["true_support"]); out[s_].append(row); per.append(row)
        out["mean"].append(tuple(np.mean(per, 0)))
    return {k: np.array(v) for k, v in out.items()}
t_b = time.time(); BS = boot_policy(SEEDS, PRIMARY); BOOT = dict(method="record-cluster bootstrap, 1000 resamples, RandomState(0); policy re-applied per resample at 80% coverage; B2 − score-only B1", coverage=PRIMARY, n_records=int(len(set(recs))), caveat="Validation 관찰; CI가 0을 포함하면 우월성 확정 불가", results={})
nm = ["d_true_mis_triage", "d_false_alarm_triage", "d_true_support"]
for k, arr in BS.items():
    pt = (DF[(DF.coverage == PRIMARY)][["d_true_mis_triage", "d_false_alarm_triage", "d_true_support"]].mean().values if k == "mean" else DF[(DF.coverage == PRIMARY) & (DF.seed == k)][["d_true_mis_triage", "d_false_alarm_triage", "d_true_support"]].values[0])
    BOOT["results"][str(k)] = {n_: dict(point=float(pt[i]), ci95=[float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))], ci_includes_0=bool(np.percentile(arr[:, i], 2.5) <= 0 <= np.percentile(arr[:, i], 97.5))) for i, n_ in enumerate(nm)}
json.dump(BOOT, open(RES / "b2_cluster_bootstrap.json", "w"), indent=2); print(f"bootstrap {time.time()-t_b:.0f}s")
for k, v in BOOT["results"].items(): print(k, {n_: (round(x["point"], 4), [round(c, 4) for c in x["ci95"]], "0 포함" if x["ci_includes_0"] else "0 제외") for n_, x in v.items()})
''')

md("""
## 9. 채널별 제외 영향 (원래 [1,1,1] event 중심)
"어떤 입력을 제거했을 때 모델 출력이 얼마나 변했는가"의 기술 통계이며 임상·인과적 중요도가 아니다.
""")
code(r'''
rows = []
for s_ in SEEDS:
    g = RP[s_]; base = g[g.is_base & (g.orig_availability == "111")].set_index("vi"); t_ = THR[s_]
    for mk, nmx in (("110", "PPG"), ("011", "II"), ("101", "V"), ("100", "V+PPG"), ("010", "II+PPG")):
        c = g[(g.analysis_mask == mk) & (g.orig_availability == "111")].set_index("vi"); d = (c.vt_score - base.vt_score.loc[c.index]); y = base.label.loc[c.index]; fl = ((c.vt_score >= t_) != (base.vt_score.loc[c.index] >= t_))
        bs = base.vt_score.loc[c.index] >= t_
        for lb, mk_ in (("all", np.ones(len(d), bool)), ("True", (y == 1).values), ("False", (y == 0).values)):
            rows.append(dict(seed=s_, excluded=nmx, label=lb, n=int(mk_.sum()), mean_delta=d[mk_].mean(), median_delta=d[mk_].median(), mean_abs_delta=d[mk_].abs().mean(), state_flip_n=int(fl[mk_].sum()), AS_to_SFA=int((fl & bs)[mk_].sum()), SFA_to_AS=int((fl & ~bs)[mk_].sum())))
CE = pd.DataFrame(rows); CE.to_csv(RES / "b2_channel_exclusion_effects.csv", index=False)
print("[원래 111 event (n=%d) 채널 제외 영향, 3-seed 평균]" % int((AV.sum(1) == 3).sum())); print(CE.groupby(["excluded", "label"])[["n", "mean_delta", "median_delta", "mean_abs_delta", "state_flip_n", "AS_to_SFA", "SFA_to_AS"]].mean().round(4).to_string())
print("\nseed별 (label=all)"); print(CE[CE.label == "all"][["seed", "excluded", "n", "mean_delta", "median_delta", "state_flip_n", "AS_to_SFA", "SFA_to_AS"]].round(4).to_string(index=False))
''')

md("""
## 10. True VT 위험 사례 · False VT 사례
**True VT 위험**: True VT 중 입력 제외로 Alarm Support → Suspected False Alarm이 되는 조건이 있는 event를 우선 보고, 점수가 가장 크게 내려가는 순으로 정렬한다. **False VT**: 입력 제외로 판단이 크게 흔들리는 사례와 B2가 보류하지만 score-only는 보류하지 않는 사례(그중 base가 Alarm Support인 False)를 본다. 각 사례에 q·gate weight·원래 availability를 함께 저장한다.
""")
code(r'''
def case_rows(vi_list, tag):
    out = []
    for vi in vi_list:
        r = dict(event=evid[vi], record=recs[vi], label=int(yv[vi]), orig_availability="".join(str(int(x)) for x in AV[vi]), q_II=QV[vi, 0], q_V=QV[vi, 1], q_PPG=QV[vi, 2])
        for s_ in SEEDS:
            g = RP[s_][RP[s_].vi == vi]; b = g[g.is_base].iloc[0]; ex = g[~g.is_base]
            if len(ex):
                k = int(np.argmin((ex.vt_score - b.vt_score).values)); e = ex.iloc[k]; kk = int(np.argmax(np.abs((ex.vt_score - b.vt_score).values))); ee = ex.iloc[kk]
                r.update({f"s{s_}_base_score": b.vt_score, f"s{s_}_base_state": b.binary_state, f"s{s_}_most_negative_excl": e.excluded_channels, f"s{s_}_excl_score": e.vt_score, f"s{s_}_delta": e.vt_score - b.vt_score,
                          f"s{s_}_excl_state": e.binary_state, f"s{s_}_max_abs_excl": ee.excluded_channels, f"s{s_}_w_II": b.w_II, f"s{s_}_w_V": b.w_V, f"s{s_}_w_PPG": b.w_PPG, f"s{s_}_abstain_B2_80": bool(ABS[(s_, PRIMARY, "stability_B2")][vi]), f"s{s_}_abstain_score_only_80": bool(ABS[(s_, PRIMARY, "score_only_B1")][vi])})
            else: r.update({f"s{s_}_base_score": b.vt_score, f"s{s_}_base_state": b.binary_state, f"s{s_}_abstain_B2_80": bool(ABS[(s_, PRIMARY, "stability_B2")][vi]), f"s{s_}_abstain_score_only_80": bool(ABS[(s_, PRIMARY, "score_only_B1")][vi])})
        out.append(r)
    return pd.DataFrame(out)
# True VT: AS→SFA flip 있는 event (seed 중 1개 이상), 가장 큰 하락 평균 순
true_info = []
for vi in np.flatnonzero(yv == 1):
    ds, fl = [], 0
    for s_ in SEEDS:
        d = SD[s_].iloc[vi]; g = RP[s_][(RP[s_].vi == vi) & ~RP[s_].is_base]
        if len(g): ds.append((g.vt_score - d.p_base).min()); fl += int(((d.p_base >= THR[s_]) & (g.vt_score < THR[s_])).any())
    if ds: true_info.append((vi, np.mean(ds), fl))
ti = pd.DataFrame(true_info, columns=["vi", "mean_min_delta", "n_seeds_AS_to_SFA"]).sort_values("mean_min_delta"); n_risk = int((ti.n_seeds_AS_to_SFA > 0).sum())
print(f"[True VT 140건 중 입력 제외로 AS→SFA flip이 생기는 event: seed 1개 이상 {n_risk}건 | 3개 모두 {int((ti.n_seeds_AS_to_SFA == 3).sum())}건 | 재분석 조건이 없는 True {int((yv == 1).sum() - len(ti))}건]")
TR = case_rows(ti.vi.values[:15], "true"); TR.insert(0, "mean_min_delta", ti.mean_min_delta.values[:15]); TR.insert(1, "n_seeds_AS_to_SFA", ti.n_seeds_AS_to_SFA.values[:15]); TR.to_csv(RES / "b2_true_vt_risk_cases.csv", index=False)
cols = ["event", "orig_availability", "q_II", "q_V", "q_PPG", "mean_min_delta", "n_seeds_AS_to_SFA", "s2026_base_score", "s2026_most_negative_excl", "s2026_excl_score", "s2027_base_score", "s2027_most_negative_excl", "s2027_excl_score", "s2028_base_score", "s2028_most_negative_excl", "s2028_excl_score"]
print(TR[cols].round(3).to_string(index=False))
# False VT
fal = []
for vi in np.flatnonzero(yv == 0):
    ma = np.mean([SD[s_].iloc[vi].max_abs_delta for s_ in SEEDS]); fl = sum(int(SD[s_].iloc[vi].any_state_flip) for s_ in SEEDS); gain = sum(int(ABS[(s_, PRIMARY, "stability_B2")][vi] and not ABS[(s_, PRIMARY, "score_only_B1")][vi] and SD[s_].iloc[vi].p_base >= THR[s_]) for s_ in SEEDS); fal.append((vi, ma, fl, gain))
fa = pd.DataFrame(fal, columns=["vi", "mean_max_abs_delta", "n_seeds_flip", "n_seeds_rescued_FP_by_B2_only"]); print("\n[False VT] flip 있는 event(seed 1개 이상):", int((fa.n_seeds_flip > 0).sum()), "/", len(fa), "| B2만 보류하고 base=Alarm Support인 False(seed·건수 합):", int(fa.n_seeds_rescued_FP_by_B2_only.sum()))
sel = pd.concat([fa.sort_values(["n_seeds_rescued_FP_by_B2_only", "mean_max_abs_delta"], ascending=False).head(8), fa.sort_values("mean_max_abs_delta", ascending=False).head(12)]).drop_duplicates("vi").head(15)
FC = case_rows(sel.vi.values, "false"); FC.insert(0, "mean_max_abs_delta", sel.mean_max_abs_delta.values); FC.insert(1, "n_seeds_flip", sel.n_seeds_flip.values); FC.insert(2, "n_seeds_rescued_FP_by_B2_only", sel.n_seeds_rescued_FP_by_B2_only.values); FC.to_csv(RES / "b2_false_vt_cases.csv", index=False)
print(FC[["event", "orig_availability", "q_II", "q_V", "q_PPG", "mean_max_abs_delta", "n_seeds_flip", "n_seeds_rescued_FP_by_B2_only", "s2026_base_score", "s2026_max_abs_excl", "s2027_base_score", "s2028_base_score"]].round(3).to_string(index=False))
tt = np.arange(N_SAMP) / FS; fig, axs = plt.subplots(4, 3, figsize=(14, 8), sharex=True)
for r_, vi in enumerate(ti.vi.values[:4]):
    for k in range(3):
        if AV[vi, k] > 0: axs[r_, k].plot(tt, fill_nf(RAW[gv[vi], k]), lw=0.5)
        axs[r_, k].set_title(f"{evid[vi]} {CH_NAMES[k]} q={QV[vi, k]:.2f} (True, mean min Δ={ti.mean_min_delta.values[r_]:+.2f})", fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(FIG / "b2_true_vt_risk_cases.png", dpi=90); plt.close()
fig, axs = plt.subplots(4, 3, figsize=(14, 8), sharex=True)
for r_, vi in enumerate(sel.vi.values[:4]):
    for k in range(3):
        if AV[vi, k] > 0: axs[r_, k].plot(tt, fill_nf(RAW[gv[vi], k]), lw=0.5)
        axs[r_, k].set_title(f"{evid[vi]} {CH_NAMES[k]} q={QV[vi, k]:.2f} (False)", fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(FIG / "b2_false_vt_cases.png", dpi=90); plt.close()
''')

md("""
## 11. q·gate weight와 입력 제외 민감도의 관계 (참고, Spearman; 인과 해석 금지)
""")
code(r'''
from scipy.stats import spearmanr
rows_q, rows_g = [], []
for s_ in SEEDS:
    d = SD[s_]; dc = d[d.n_exclusion_conditions > 0]
    for nm_, col in (("min q", "q_min"), ("mean q", "q_mean")): rho, p = spearmanr(dc[col], dc.max_abs_delta); rows_q.append(dict(seed=s_, pair=f"{nm_} vs max_abs_delta", n=len(dc), spearman=rho, p=p))
    g = RP[s_]; bs = g[g.is_base].set_index("vi")
    for k, (ch, key) in enumerate((("II", "V"), ("V", "II"), ("PPG", None))):
        ok = (AV[:, k] > 0) & ((AV[:, 1 - k] > 0) if k < 2 else ((AV[:, 0] + AV[:, 1]) >= 1)); idx = np.flatnonzero(ok)
        dels = []
        for i in idx:
            m = AV[i].copy(); m[k] = 0; c = g[(g.vi == i) & (g.analysis_mask == mstr(m))]; dels.append(float(c.vt_score.iloc[0] - bs.loc[i].vt_score) if len(c) else np.nan)
        dels = np.array(dels); okk = ~np.isnan(dels); rho, p = spearmanr(QV[idx[okk], k], np.abs(dels[okk])); rows_q.append(dict(seed=s_, pair=f"q_{ch} vs |Δscore| ({ch} 제외)", n=int(okk.sum()), spearman=rho, p=p))
        rho2, p2 = spearmanr(bs.loc[idx[okk]][f"w_{ch}"].values, np.abs(dels[okk])); rows_g.append(dict(seed=s_, pair=f"base gate w_{ch} vs |Δscore| ({ch} 제외)", n=int(okk.sum()), spearman=rho2, p=p2))
QCR = pd.DataFrame(rows_q); GCR = pd.DataFrame(rows_g); QCR.to_csv(RES / "b2_quality_stability_correlations.csv", index=False); GCR.to_csv(RES / "b2_gate_exclusion_correlations.csv", index=False)
print("[q vs 입력 제외 민감도]"); print(QCR.round(3).to_string(index=False)); print(QCR.groupby("pair").spearman.mean().round(3).to_string()); print("\n[base gate weight vs 해당 channel 제외 |Δscore|] (weight = 모델 내부 상대 fusion weight)"); print(GCR.round(3).to_string(index=False)); print(GCR.groupby("pair").spearman.mean().round(3).to_string())
''')

md("## 12. 정책 설정 저장 · Test 잠금 확인")
code(r'''
assert not TEST_EVALUATION_ENABLED
json.dump(dict(model="B1 frozen (seeds 2026/2027/2028 best checkpoints, no retraining)", thresholds_val_opt={str(k): v for k, v in THR.items()}, valid_masks=[mstr(m) for m in MASKS], rule="subset of natural availability with a_II + a_V >= 1; excluded channel: a=0, q=0, input=0; no restoration of unavailable channels",
               stability_metrics=["p_base", "p_min", "p_max", "max_abs_delta", "score_range", "state_flip_count", "any_state_flip", "most_influential_exclusion"],
               policies=dict(score_only_B1="abstain smallest |p_base - t_seed| first", stability_B2="abstain any_state_flip first, then larger max_abs_delta; ties by event id"),
               coverage_grid=COVS, primary_coverage=PRIMARY, n_abstain="n - round(coverage * n)", three_state="Alarm Support (p_base>=t) / Suspected False Alarm (p_base<t) / Abstain; reanalysis scores are not averaged into the final score",
               safety_metrics="true_mis_triage = True->SFA / n_true (abstain not counted); true_support; false_alarm_triage; coverage; abstention_rate", bootstrap="record-cluster, 1000, RandomState(0)", validation_n=int(n_val), test_evaluation_enabled=TEST_EVALUATION_ENABLED,
               note="정책은 Validation에서 동결; Test는 열지 않음; 입력 제외 민감도는 인과적 중요도가 아님"), open(RES / "b2_policy_config.json", "w"), indent=2)
print("[B2 READINESS] TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED, "| 새 학습 없음 | policy config 저장")
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
out = ROOT / "05_vt_b2_reanalysis_abstention.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
