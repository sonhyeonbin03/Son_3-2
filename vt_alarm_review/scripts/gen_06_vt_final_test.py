"""06_vt_final_test.ipynb 생성기: 공식 B0/B1/B2 최종 Test 평가 (1회). 환경변수로 평가 split/출력 위치를 바꿔 Validation dry-run 후 Test를 한 번 실행한다."""
import json, re, os
import nbformat as nbf
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계\vt_alarm_review")
def load_src(name): return ["".join(c["source"]) for c in json.load(open(ROOT / name, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
B0SRC, B2SRC = load_src("03_vt_b0_basic_fusion.ipynb"), load_src("05_vt_b2_reanalysis_abstention.ipynb")
def pick(src, marker):
    m = [s for s in src if marker in s]; assert len(m) == 1, (marker, len(m)); return m[0]
OUT_NB = Path(os.environ.get("VT_FT_NB", ROOT / "06_vt_final_test.ipynb"))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
RENAME = {"b2_reanalysis_predictions_seed": "final_b2_test_predictions_seed", "b2_event_stability.csv": "final_b2_test_reanalysis.csv", "b2_coverage_comparison.csv": "final_b2_test_coverage_comparison.csv",
          "b2_3state_tables.csv": "final_b2_test_3state_tables.csv", "b2_cluster_bootstrap.json": "final_b2_test_bootstrap.json", "b2_channel_exclusion_effects.csv": "final_channel_exclusion_effects_test.csv",
          "b2_policy_difference_by_coverage.csv": "final_b2_test_policy_difference.csv"}
def b2cell(marker):
    s = pick(B2SRC, marker)
    for a, b in RENAME.items(): s = s.replace(a, b)
    return s

md("""
# 06. 공식 B0 / B1 / B2 최종 Test 평가 (1회)

동결된 모델·정책을 **재학습·재선택·재튜닝 없이** Test에 한 번 적용한다. E0는 과거에 이미 평가되어 기존 저장 결과를 읽어 참고로만 싣는다(E0는 440-event II+V common subset이므로 B0/B1/B2와 raw metric을 직접 비교해 "성능 향상"이라고 표현하지 않는다).

- **B0**: 3 seed best checkpoint + 각 seed의 Validation F1 최대 threshold(checkpoint에 저장). **B1**: 동일, q = 동결된 규칙 기반 q. **B2**: B1 고정, 입력 제외 재분석(`a_II + a_V ≥ 1`인 모든 valid subset), score-only vs stability-aware 보류, coverage 100/95/90/80/70%, primary 80%, 3상태.
- 금지: architecture·전처리·q·dropout·checkpoint·threshold·B2 policy·coverage 변경, 결과를 보고 Validation으로 돌아가 튜닝. Test 결과가 기대와 달라도 수정하지 않는다. 새 calibration 없음.
- 이 Notebook은 `VT_FT_SPLIT=validation`으로 먼저 코드 경로를 Validation에서 검증(저장 결과와 일치 확인)한 뒤 `test`로 한 번 실행한다. `final_test_evaluation_record.json`이 있으면 Test 재실행을 거부한다.
""")

md("## 1. 설정")
cfg = pick(B0SRC, "RUN_B0_FULL_TRAINING      =")
cfg = re.sub(r"RUN_B0_FULL_TRAINING\s+= \w+\s+#[^\n]*", 'EVAL_SPLIT = os.environ.get("VT_FT_SPLIT", "test"); assert EVAL_SPLIT in ("test", "validation")', cfg)
cfg = re.sub(r"TEST_EVALUATION_ENABLED\s+= False[^\n]*", 'TEST_EVALUATION_ENABLED = (EVAL_SPLIT == "test")   # 공식 B0/B1/B2 Test 최초 평가 (이 Notebook 한정)', cfg)
cfg = cfg.replace("import json, time, math, warnings", "import json, time, math, warnings, os, hashlib, datetime")
old = 'RES, CKPT, FIG = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion", PROJ / "figures" / "b0_basic_fusion"'
assert old in cfg
cfg = cfg.replace(old, 'E0TEST = PROJ / "results" / "b0_ecg"; B0RES, B0CKPT = PROJ / "results" / "b0_basic_fusion", PROJ / "checkpoints" / "b0_basic_fusion"\nB1RES, B1CKPT = PROJ / "results" / "b1_quality_fusion", PROJ / "checkpoints" / "b1_quality_fusion"; B2RES = PROJ / "results" / "b2_reanalysis"\n'
                  'RES = Path(os.environ.get("VT_FT_OUT", PROJ / "results" / "final_test")); FIG = Path(os.environ.get("VT_FT_FIG", PROJ / "figures" / "final_test"))')
cfg = cfg.replace("for p in (RES, CKPT, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)", "for p in (RES, FIG, CACHE): p.mkdir(parents=True, exist_ok=True)")
assert "CKPT" not in cfg.replace("B0CKPT", "").replace("B1CKPT", "")
cfg += r'''
REC_PATH = RES / "final_test_evaluation_record.json"
if EVAL_SPLIT == "test": assert not REC_PATH.exists(), "공식 Test는 이미 평가됨 — 재실행하지 않는다"
print("EVAL_SPLIT:", EVAL_SPLIT, "| TEST_EVALUATION_ENABLED:", TEST_EVALUATION_ENABLED, "| 출력:", RES)
'''
code(cfg)
md("## 2. event metadata · 원신호 · availability · 전처리 (B0/B1/B2와 동일 코드)")
code(pick(B0SRC, "ev = pd.read_csv(E0RES")); code(pick(B0SRC, "N = len(ev); RAW")); code(pick(B0SRC, "fin = np.isfinite(RAW)")); code(pick(B0SRC, "def fill_nf(x)"))
md("## 3. 모델 정의 · helper (동일 클래스)")
code(pick(B0SRC, "def conv_blk").split('json.dump(dict(model="B0BasicFusion"')[0]); code(pick(B0SRC, "def set_seed").split("def train_one")[0])

md("""
## 4. 평가 데이터 구성 · checkpoint 로드 (고정 threshold)
평가 split의 event(`a_II + a_V ≥ 1`)를 같은 순서로 B0/B1/B2에 공통 사용한다. q는 B1 단계에서 동결·저장된 `quality_components_by_event.csv`에서 읽는다. checkpoint의 `val_opt_threshold`를 그대로 쓰며 Test에서 다시 계산하지 않는다.
""")
code(r'''
VALM = ((ev.split == EVAL_SPLIT) & ev.in_B0).values; gv = np.flatnonzero(VALM); n_val = len(gv); dev = CFG["device"]
XV = dict(ii=torch.from_numpy(X_II[gv]), v=torch.from_numpy(X_V[gv]), ppg=torch.from_numpy(X_P[gv])); AV = A[gv].astype(np.float32)
yv = ev.label.values[gv].astype(int); evid = ev.event.values[gv]; recs = ev.record.values[gv]; unit = ev.ppg_unit.values[gv]
qc = pd.read_csv(B1RES / "quality_components_by_event.csv", usecols=["channel", "event", "q"])
def q_for(events): return np.stack([pd.Series(events).map(qc[qc.channel == ch].set_index("event").q).fillna(0).values for ch in CH_NAMES], 1).astype(np.float32)
QV = q_for(evid); assert ((QV > 0) == (AV > 0)).all() and ((AV[:, 0] + AV[:, 1]) >= 1).all()
EXPECT = dict(test=(479, 137, 342), validation=(492, 140, 352)); assert (n_val, int(yv.sum()), int(n_val - yv.sum())) == EXPECT[EVAL_SPLIT], (n_val, int(yv.sum()))
EVHASH = hashlib.sha256("\n".join(evid).encode()).hexdigest(); print(f"{EVAL_SPLIT}: n={n_val} True={int(yv.sum())} False={int(n_val-yv.sum())} records={len(set(recs))} | event ID hash {EVHASH[:16]}")
def load_models(kind):
    M_, CK_ = {}, {}
    for s_ in SEEDS:
        ck = torch.load((B0CKPT / f"b0_basic_seed{s_}_best.pt") if kind == "B0" else (B1CKPT / f"b1_quality_seed{s_}_best.pt"), map_location="cpu", weights_only=False); assert ck["seed"] == s_
        m = B0BasicFusion().to(dev); m.load_state_dict(ck["state_dict"]); m.eval(); M_[s_], CK_[s_] = m, ck
    return M_, CK_
MODEL0, CK0 = load_models("B0"); MODEL, CK1 = load_models("B1")
THR0 = {s_: float(CK0[s_]["val_opt_threshold"]) for s_ in SEEDS}; THR = {s_: float(CK1[s_]["val_opt_threshold"]) for s_ in SEEDS}
print("B0 thresholds (고정):", {k: round(v, 4) for k, v in THR0.items()}); print("B1 thresholds (고정):", {k: round(v, 4) for k, v in THR.items()})
assert all(abs(THR0[s_] - json.load(open(B0RES / f"b0_basic_seed{s_}_val_report.json"))["at_val_opt"]["thr"]) < 1e-9 and abs(THR[s_] - json.load(open(B1RES / f"b1_seed{s_}_val_report.json"))["at_val_opt"]["thr"]) < 1e-9 for s_ in SEEDS)

@torch.no_grad()
def run_mask(model, idx, m, q_actual=True):
    ps, ws = [], []; mt = torch.tensor(m, dtype=torch.float32)
    for i in range(0, len(idx), 256):
        j = torch.from_numpy(idx[i:i + 256]); a = mt.expand(len(j), 3).clone(); q = (torch.from_numpy(QV[j.numpy()]) if q_actual else torch.ones(len(j), 3)) * a
        xi, xv_, xp = XV["ii"][j] * a[:, 0].view(-1, 1, 1), XV["v"][j] * a[:, 1].view(-1, 1, 1), XV["ppg"][j] * a[:, 2].view(-1, 1, 1)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=CFG["amp"] and dev == "cuda"): lg, w = model(xi.to(dev), xv_.to(dev), xp.to(dev), a.to(dev), q.to(dev))
        ps.append(torch.sigmoid(lg.float()).cpu().numpy()); ws.append(w.float().cpu().numpy())
    return np.concatenate(ps), np.concatenate(ws)
def base_predict(model, q_actual):
    pb, wb = np.zeros(n_val), np.zeros((n_val, 3))
    for pt in np.unique(AV, axis=0): idx = np.flatnonzero((AV == pt).all(1)); pb[idx], wb[idx] = run_mask(model, idx, pt, q_actual)
    assert np.isfinite(pb).all() and np.isfinite(wb).all(); return pb, wb
P0, W0, P1, W1 = {}, {}, {}, {}
for s_ in SEEDS: P0[s_], W0[s_] = base_predict(MODEL0[s_], False); P1[s_], W1[s_] = base_predict(MODEL[s_], True)
print("자연 입력 base 예측 완료 (B0 q=1, B1 실제 q)")
''')

md("""
## 5. B0 / B1 평가 (고정 threshold; threshold 0.5는 참고)
""")
code(r'''
def full_metrics(y, p, thr):
    pred = p >= thr; tp, fn, fp, tn = int(((y == 1) & pred).sum()), int(((y == 1) & ~pred).sum()), int(((y == 0) & pred).sum()), int(((y == 0) & ~pred).sum())
    sens, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return dict(thr=float(thr), sensitivity=sens, specificity=spec, precision=prec, f1=2 * prec * sens / max(prec + sens, 1e-12), accuracy=(tp + tn) / len(y), tp=tp, fn=fn, fp=fp, tn=tn)
def eval_table(P, T, name):
    rows = []
    for s_ in SEEDS:
        for tag, t in (("val_derived", T[s_]), ("0.5", 0.5)): rows.append(dict(model=name, seed=s_, threshold_type=tag, auroc=roc_auc_score(yv, P[s_]), auprc=average_precision_score(yv, P[s_]), **full_metrics(yv, P[s_], t)))
    df = pd.DataFrame(rows); out = [df]
    for tag in ("val_derived", "0.5"):
        d = df[df.threshold_type == tag]; mr = {c: d[c].mean() for c in ["auroc", "auprc", "thr", "sensitivity", "specificity", "precision", "f1", "accuracy"]}; sr = {c: d[c].std(ddof=1) for c in mr}
        out.append(pd.DataFrame([dict(model=name, seed="mean", threshold_type=tag, **mr), dict(model=name, seed="std", threshold_type=tag, **sr)]))
    return pd.concat(out, ignore_index=True)
T0, T1 = eval_table(P0, THR0, "B0"), eval_table(P1, THR, "B1"); T0.to_csv(RES / "final_b0_test_metrics_by_seed.csv", index=False); T1.to_csv(RES / "final_b1_test_metrics_by_seed.csv", index=False)
cols = ["seed", "auroc", "auprc", "thr", "sensitivity", "specificity", "precision", "f1", "accuracy", "tp", "fn", "fp", "tn"]
for nm, T in (("B0", T0), ("B1", T1)):
    print(f"\n=== {nm} {EVAL_SPLIT} @ Validation-derived threshold [주 결과] ==="); print(T[T.threshold_type == "val_derived"][cols].round(4).to_string(index=False))
    print(f"--- {nm} @ 0.5 [참고] ---"); print(T[(T.threshold_type == "0.5") & T.seed.isin(SEEDS)][["seed", "sensitivity", "specificity", "f1", "tp", "fn", "fp", "tn"]].round(4).to_string(index=False))
if EVAL_SPLIT == "validation":                       # 코드 경로 검증: 저장된 Validation 결과와 일치해야 한다
    for nm, T, f in (("B0", T0, B0RES / "b0_validation_metrics_by_seed.csv"), ("B1", T1, B1RES / "b1_validation_metrics_by_seed.csv")):
        ref = pd.read_csv(f); ref = ref[ref.threshold_type == "val_opt"].set_index("seed"); mine = T[(T.threshold_type == "val_derived") & T.seed.isin(SEEDS)].set_index("seed"); mine.index = mine.index.astype(int)
        d = max((mine.auroc - ref.auroc).abs().max(), (mine.auprc - ref.auprc).abs().max()); print(f"[검증] {nm} Validation 재현 max|ΔAUROC/AUPRC| = {d:.2e}"); assert d < 1e-3
''')

md("""
## 6. B0 vs B1 짝 비교 (같은 event·같은 seed, record-cluster bootstrap 1,000회, RandomState(0))
""")
code(r'''
def boot_pair(P1_, P0_, n_boot=1000, rs_seed=0):
    rs = np.random.RandomState(rs_seed); rg = {r: np.flatnonzero(recs == r) for r in np.unique(recs)}; keys = list(rg); res = {s_: [] for s_ in SEEDS}; res["mean"] = []
    for _ in range(n_boot):
        ii = np.concatenate([rg[keys[k]] for k in rs.randint(0, len(keys), len(keys))]); y = yv[ii]
        if y.min() == y.max(): continue
        row = {s_: (roc_auc_score(y, P1_[s_][ii]) - roc_auc_score(y, P0_[s_][ii]), average_precision_score(y, P1_[s_][ii]) - average_precision_score(y, P0_[s_][ii])) for s_ in SEEDS}
        for s_ in SEEDS: res[s_].append(row[s_])
        res["mean"].append(tuple(np.mean([row[s_] for s_ in SEEDS], 0)))
    return {k: np.array(v) for k, v in res.items()}
rows = []
for s_ in SEEDS:
    a0, a1 = full_metrics(yv, P0[s_], THR0[s_]), full_metrics(yv, P1[s_], THR[s_]); b0_, b1_ = full_metrics(yv, P0[s_], 0.5), full_metrics(yv, P1[s_], 0.5)
    rows.append(dict(seed=s_, b0_auroc=roc_auc_score(yv, P0[s_]), b1_auroc=roc_auc_score(yv, P1[s_]), b0_auprc=average_precision_score(yv, P0[s_]), b1_auprc=average_precision_score(yv, P1[s_]), b0_f1=a0["f1"], b1_f1=a1["f1"], b0_f1_0p5=b0_["f1"], b1_f1_0p5=b1_["f1"],
                     b0_sens=a0["sensitivity"], b1_sens=a1["sensitivity"], b0_spec=a0["specificity"], b1_spec=a1["specificity"]))
CMP = pd.DataFrame(rows)
for m in ("auroc", "auprc", "f1", "f1_0p5", "sens", "spec"): CMP[f"d_{m}"] = CMP[f"b1_{m}"] - CMP[f"b0_{m}"]
CMP = pd.concat([CMP, pd.DataFrame([dict(CMP.drop(columns="seed").mean(), seed="mean")])], ignore_index=True); CMP.to_csv(RES / "final_b0_vs_b1_test_comparison.csv", index=False); print("[B1 − B0, 같은 event·같은 seed]"); print(CMP.round(4).to_string(index=False))
BT = boot_pair(P1, P0); BJ = dict(split=EVAL_SPLIT, method="record-cluster bootstrap 1000, RandomState(0), same events/seeds", n_records=int(len(set(recs))), results={})
for k, arr in BT.items():
    pt = CMP[CMP.seed == (k if k == "mean" else k)][["d_auroc", "d_auprc"]].values[0]
    BJ["results"][str(k)] = {n_: dict(point=float(pt[i]), ci95=[float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))], ci_includes_0=bool(np.percentile(arr[:, i], 2.5) <= 0 <= np.percentile(arr[:, i], 97.5))) for i, n_ in enumerate(("d_auroc", "d_auprc"))}
json.dump(BJ, open(RES / "final_b0_vs_b1_bootstrap.json", "w"), indent=2)
for k, v in BJ["results"].items(): print(k, {n_: (round(x["point"], 4), [round(c, 4) for c in x["ci95"]], "0 포함" if x["ci_includes_0"] else "0 제외") for n_, x in v.items()})
vp = pd.read_csv(B1RES / "b0_vs_b1_paired_comparison.csv").iloc[-1]; print("\n[참고: Validation B1−B0 평균] ΔAUROC %.4f ΔAUPRC %.4f ΔF1(val-opt) %.4f" % (vp.d_auroc, vp.d_auprc, vp.d_f1_valopt))
''')

md("""
## 7. q 수준별 · PPG 단위별 (Validation에서 정의한 Train 분위수 구간을 그대로 적용)
구간 경계는 Train event 수준 q 분포(p10, p50)이며 평가 split에서 새로 만들지 않는다(Validation 때의 값과 일치함을 확인).
""")
code(r'''
gt = np.flatnonzero((ev.split == "train").values & ev.in_B0.values); AT = A[gt].astype(np.float32); QT = q_for(ev.event.values[gt]); tq_mean = QT.sum(1) / AT.sum(1); tq_min = np.where(AT > 0, QT, 9).min(1)
CUTS = {"q_mean(available 평균)": tuple(np.quantile(tq_mean, [0.10, 0.50])), "q_min(available 최소)": tuple(np.quantile(tq_min, [0.10, 0.50]))}
assert np.allclose(CUTS["q_mean(available 평균)"], (0.8346, 0.9654), atol=1e-4) and np.allclose(CUTS["q_min(available 최소)"], (0.6015, 0.9217), atol=1e-4), CUTS
print("Train 고정 경계:", {k: tuple(round(x, 4) for x in v) for k, v in CUTS.items()})
def cmp_rows(mask, base):
    out = []
    for s_ in SEEDS:
        y = yv[mask]; p0, p1 = P0[s_][mask], P1[s_][mask]; r = dict(base, seed=s_, n=int(mask.sum()), n_true=int(y.sum()), n_false=int(len(y) - y.sum()))
        if y.sum() >= 10 and len(y) - y.sum() >= 10: r.update(b0_auroc=roc_auc_score(y, p0), b1_auroc=roc_auc_score(y, p1), b0_auprc=average_precision_score(y, p0), b1_auprc=average_precision_score(y, p1)); r["d_auroc"], r["d_auprc"] = r["b1_auroc"] - r["b0_auroc"], r["b1_auprc"] - r["b0_auprc"]
        for tag, p, t in (("b0", p0, THR0[s_]), ("b1", p1, THR[s_])):
            pr = p >= t; r.update({f"{tag}_tp": int((pr & (y == 1)).sum()), f"{tag}_fn": int((~pr & (y == 1)).sum()), f"{tag}_fp": int((pr & (y == 0)).sum()), f"{tag}_tn": int((~pr & (y == 0)).sum())})
        out.append(r)
    return out
def add_mean(df, keys): num = df.drop(columns=["seed"]).groupby(keys, sort=False).mean(numeric_only=True).reset_index(); num["seed"] = "mean"; return pd.concat([df, num], ignore_index=True)
vq = {"q_mean(available 평균)": QV.sum(1) / AV.sum(1), "q_min(available 최소)": np.where(AV > 0, QV, 9).min(1)}; qrows = []
for nm, v in vq.items():
    c10, c50 = CUTS[nm]; grp = np.where(v < c10, "low", np.where(v < c50, "mid", "high"))
    for g in ("low", "mid", "high"): qrows += cmp_rows(grp == g, dict(scheme=nm, group=g, cut_p10=float(c10), cut_p50=float(c50)))
QSA = add_mean(pd.DataFrame(qrows), ["scheme", "group"]); QSA.to_csv(RES / "final_b1_quality_stratified_test.csv", index=False)
print(QSA[QSA.seed == "mean"][["scheme", "group", "n", "n_true", "n_false", "b0_auroc", "b1_auroc", "d_auroc", "b0_auprc", "b1_auprc", "d_auprc", "b0_fn", "b1_fn", "b0_fp", "b1_fp"]].round(3).to_string(index=False))
print(QSA[(QSA.seed != "mean") & (QSA.scheme.str.startswith("q_mean"))][["group", "seed", "n", "n_true", "n_false", "b0_auroc", "b1_auroc", "d_auroc", "d_auprc", "b0_fn", "b1_fn", "b0_fp", "b1_fp"]].round(3).to_string(index=False))
urows = []
for g, mk in (("NU", (AV[:, 2] == 1) & (unit == "NU")), ("mV", (AV[:, 2] == 1) & (unit == "mV")), ("PPG_unavailable", AV[:, 2] == 0)):
    qq = QV[mk, 2][AV[mk, 2] > 0]; urows += cmp_rows(mk, dict(unit=g, q_ppg_mean=float(qq.mean()) if len(qq) else np.nan, q_ppg_median=float(np.median(qq)) if len(qq) else np.nan))
UNA = add_mean(pd.DataFrame(urows), ["unit"]); UNA.to_csv(RES / "final_b1_ppg_unit_test.csv", index=False); print("\n[PPG 단위별]"); print(UNA[["unit", "seed", "n", "n_true", "n_false", "q_ppg_mean", "b0_auroc", "b1_auroc", "d_auroc", "b0_auprc", "b1_auprc", "d_auprc"]].round(3).to_string(index=False))
''')

md("## 8. B2 — 입력 제외 재분석 (Validation에서 동결한 규칙, B1 checkpoint 고정)")
code(b2cell("MASKS = [(1, 1, 1)"))
md("### 8-1. event별 stability")
code(b2cell("ST = []"))
md("### 8-2. 보류 정책 · 3상태 · coverage 비교 (primary 80%)")
code(b2cell("COVS = [1.00"))
md("### 8-3. primary 80% record-cluster bootstrap")
code(b2cell("def boot_policy"))
md("### 8-4. 채널 제외 영향 ([1,1,1] event)")
code(b2cell("CE = pd.DataFrame(rows)"))

md("## 9. Validation(동결 결과)과의 방향 비교 · 그림")
code(r'''
vdif = pd.read_csv(B2RES / "b2_policy_difference_by_coverage.csv"); vd80 = vdif[vdif.coverage == PRIMARY][["d_true_mis_triage", "d_false_alarm_triage", "d_true_support"]].mean(); td80 = DF[DF.coverage == PRIMARY][["d_true_mis_triage", "d_false_alarm_triage", "d_true_support"]].mean()
cmpd = pd.DataFrame({"frozen_validation_B2minusB1": vd80, f"now_{EVAL_SPLIT}_B2minusB1": td80}); cmpd["same_sign"] = np.sign(cmpd.iloc[:, 0]) == np.sign(cmpd.iloc[:, 1]); print("[primary 80% B2 − score-only: Validation vs", EVAL_SPLIT, "]"); print(cmpd.round(4).to_string())
vst = pd.read_csv(B2RES / "b2_event_stability.csv"); print("\n[입력 제외 진단 Validation vs", EVAL_SPLIT, "(3-seed 평균)]")
cur = ST.groupby("seed").apply(lambda d: pd.Series(dict(flip_pct=100 * d.any_state_flip.mean(), flip_pct_true=100 * d[d.label == 1].any_state_flip.mean(), flip_pct_false=100 * d[d.label == 0].any_state_flip.mean(), max_abs_delta_mean=d.max_abs_delta.mean(), max_abs_delta_median=d.max_abs_delta.median(), score_range_mean=d.score_range.mean(), score_range_median=d.score_range.median()))).mean()
old_ = vst.groupby("seed").apply(lambda d: pd.Series(dict(flip_pct=100 * d.any_state_flip.mean(), flip_pct_true=100 * d[d.label == 1].any_state_flip.mean(), flip_pct_false=100 * d[d.label == 0].any_state_flip.mean(), max_abs_delta_mean=d.max_abs_delta.mean(), max_abs_delta_median=d.max_abs_delta.median(), score_range_mean=d.score_range.mean(), score_range_median=d.score_range.median()))).mean()
print(pd.DataFrame({"frozen_validation": old_, f"now_{EVAL_SPLIT}": cur}).round(3).to_string())
vce = pd.read_csv(B2RES / "b2_channel_exclusion_effects.csv"); vce = vce[vce.label == "all"].groupby("excluded")[["mean_delta", "median_delta", "state_flip_n"]].mean(); tce = CE[CE.label == "all"].groupby("excluded")[["mean_delta", "median_delta", "state_flip_n"]].mean()
print("\n[채널 제외 영향 Validation vs", EVAL_SPLIT, "]"); print(vce.join(tce, lsuffix="_frozenval", rsuffix=f"_now").round(4).to_string())
from sklearn.metrics import roc_curve
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for nm, P_, c in (("B0", P0, "C0"), ("B1", P1, "C1")):
    for s_ in SEEDS: f_, t_, _ = roc_curve(yv, P_[s_]); axs[0].plot(f_, t_, color=c, alpha=.7, lw=1, label=nm if s_ == SEEDS[0] else None)
axs[0].plot([0, 1], [0, 1], "k:", lw=.5); axs[0].set_title(f"ROC ({EVAL_SPLIT})"); axs[0].legend(); axs[0].set_xlabel("FPR"); axs[0].set_ylabel("TPR")
for nm, P_, c in (("B0", P0, "C0"), ("B1", P1, "C1")):
    for s_ in SEEDS: pr_, rc_, _ = precision_recall_curve(yv, P_[s_]); axs[1].plot(rc_, pr_, color=c, alpha=.7, lw=1, label=nm if s_ == SEEDS[0] else None)
axs[1].set_title(f"PR ({EVAL_SPLIT})"); axs[1].legend(); axs[1].set_xlabel("recall"); axs[1].set_ylabel("precision"); plt.tight_layout(); plt.savefig(FIG / "b0_b1_test_roc.png", dpi=100); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for nm, P_, c in (("B0", P0, "C0"), ("B1", P1, "C1")):
    for s_ in SEEDS: f_, t_, _ = roc_curve(yv, P_[s_]); axs[0].plot(f_, t_, color=c, alpha=.7, lw=1)
    for s_ in SEEDS: pr_, rc_, _ = precision_recall_curve(yv, P_[s_]); axs[1].plot(rc_, pr_, color=c, alpha=.7, lw=1, label=nm if s_ == SEEDS[0] else None)
axs[0].set_title("ROC"); axs[1].set_title("PR"); axs[1].legend(); plt.tight_layout(); plt.savefig(FIG / "b0_b1_test_pr.png", dpi=100); plt.close()
fig, axs = plt.subplots(2, 3, figsize=(11, 6))
for r_, (nm, P_, T_) in enumerate((("B0", P0, THR0), ("B1", P1, THR))):
    for c_, s_ in enumerate(SEEDS):
        m = full_metrics(yv, P_[s_], T_[s_]); cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]); axs[r_, c_].imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm): axs[r_, c_].text(j, i, int(v), ha="center", va="center")
        axs[r_, c_].set_xticks([0, 1], ["pred F", "pred T"]); axs[r_, c_].set_yticks([0, 1], ["False", "True"]); axs[r_, c_].set_title(f"{nm} seed {s_} thr {T_[s_]:.3f}", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "b0_b1_test_confusion_matrices.png", dpi=100); plt.close()
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6)); pols = {"score_only_B1": "C0", "stability_B2": "C3"}
for ax, (met, ttl) in zip(axs, (("true_mis_triage", "True VT mis-triage"), ("false_alarm_triage", "False alarm triage"), ("true_support", "True VT support"))):
    for pol, c in pols.items():
        g = CC[CC.policy == pol].groupby("coverage_target")[met].agg(["mean", "std"]).sort_index(); ax.errorbar(g.index, g["mean"], yerr=g["std"], color=c, marker="o", label=pol, capsize=2)
    ax.axvline(PRIMARY, ls=":", color="gray"); ax.set_title(ttl); ax.set_xlabel("coverage"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "b2_test_coverage_curve.png", dpi=100); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); c80 = CC[CC.coverage_target == PRIMARY]
for ax, lb in zip(axs, ("true", "false")):
    for k, pol in enumerate(pols):
        d = c80[c80.policy == pol][[f"{lb}_AS", f"{lb}_SFA", f"{lb}_ABS"]].mean(); bot = 0
        for nm_, col in zip(("Alarm Support", "Suspected False Alarm", "Abstain"), ("#d62728", "#1f77b4", "#7f7f7f")): ax.bar(k, d.loc[f"{lb}_{ {'Alarm Support': 'AS', 'Suspected False Alarm': 'SFA', 'Abstain': 'ABS'}[nm_] }"], bottom=bot, color=col, label=nm_ if k == 0 else None); bot += d.loc[f"{lb}_{ {'Alarm Support': 'AS', 'Suspected False Alarm': 'SFA', 'Abstain': 'ABS'}[nm_] }"]
    ax.set_xticks(range(2), list(pols)); ax.set_title(f"{lb.capitalize()} VT, 80% coverage (3-seed mean count)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "b2_test_3state_primary80.png", dpi=100); plt.close()
fig, ax = plt.subplots(figsize=(8, 4)); ce = CE[CE.label.isin(["True", "False"])].groupby(["excluded", "label"]).mean_delta.mean().unstack(); ce.plot.bar(ax=ax); ax.set_ylabel("mean Δscore (3-seed mean)"); ax.set_title(f"channel exclusion effects ({EVAL_SPLIT}, 원래 [1,1,1])"); plt.tight_layout(); plt.savefig(FIG / "test_channel_exclusion_effects.png", dpi=100); plt.close()
''')

md("## 10. 요약 저장 · 평가 기록")
code(r'''
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
E0S = json.load(open(E0TEST / "b0_test_summary.json")) if (E0TEST / "b0_test_summary.json").exists() else None
msum = lambda T: {c: dict(mean=float(T[(T.seed == "mean") & (T.threshold_type == "val_derived")][c].iloc[0]), std=float(T[(T.seed == "std") & (T.threshold_type == "val_derived")][c].iloc[0])) for c in ["auroc", "auprc", "sensitivity", "specificity", "precision", "f1", "accuracy"]}
SUM = dict(split=EVAL_SPLIT, n=int(n_val), n_true=int(yv.sum()), n_false=int(n_val - yv.sum()), B0=msum(T0), B1=msum(T1), B1_minus_B0=CMP[CMP.seed == "mean"].iloc[0].to_dict(), bootstrap_b0_b1=BJ["results"], E0_reference_existing_test=E0S["summary_val_derived_threshold"] if E0S else None, E0_n_test=E0S["n_test"] if E0S else None,
           B2=dict(primary_coverage=PRIMARY, primary_difference_mean=td80.to_dict(), bootstrap=BOOT["results"], validation_primary_difference_mean=vd80.to_dict(), coverage_table=agg.to_dict("records")), input_exclusion=cur.to_dict(), note="E0(440-event II+V common subset)와 B0/B1/B2(missing-aware set)의 raw metric 차이는 성능 향상이 아니다")
json.dump(SUM, open(RES / "final_test_summary.json", "w"), indent=2, default=float)
if EVAL_SPLIT == "test":
    ck_files = {f"B0_seed{s_}": B0CKPT / f"b0_basic_seed{s_}_best.pt" for s_ in SEEDS} | {f"B1_seed{s_}": B1CKPT / f"b1_quality_seed{s_}_best.pt" for s_ in SEEDS}
    rec = dict(test_evaluation_executed=True, executed_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), note="공식 B0/B1/B2 Test 최초(1회) 평가. 이후 모델·q·threshold·B2 policy·coverage 변경 금지", dataset="VTaC v1.1 (official split, test)", n_test_total=int((ev.split == "test").sum()),
               n_test_included=int(n_val), test_event_ids_sha256=EVHASH, seeds=SEEDS, checkpoints={k: dict(file=str(v.relative_to(PROJ)), sha256=sha(v)) for k, v in ck_files.items()}, thresholds=dict(B0={str(k): v for k, v in THR0.items()}, B1={str(k): v for k, v in THR.items()}),
               config_hashes=dict(b0_preprocessing_config=sha(B0RES / "preprocessing_config.json"), b0_model_config=sha(B0RES / "model_config.json"), b1_quality_config=sha(B1RES / "quality_config.json"), b1_quality_train_stats=sha(B1RES / "quality_train_stats.json"), b2_policy_config=sha(B2RES / "b2_policy_config.json")),
               b2_policy=dict(coverage_grid=COVS, primary_coverage=PRIMARY, valid_masks=[mstr(m) for m in MASKS]), results_files=sorted(p.name for p in RES.iterdir()))
    json.dump(rec, open(REC_PATH, "w"), indent=2, default=str); print("Test 평가 기록 저장:", REC_PATH)
else: print("validation dry-run: 평가 기록은 저장하지 않음")
''')

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nbf.write(nb, OUT_NB); print("wrote", OUT_NB, len(cells), "cells")
