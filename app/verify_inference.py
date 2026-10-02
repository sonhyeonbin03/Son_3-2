"""앱 추론 모듈 검증 (읽기 전용 + app_runs/verification_*.json 새 파일 1개만 저장).
실행: python app\verify_inference.py   (프로젝트 루트에서)
기준값(oracle)은 06~09가 저장한 결과 CSV에서 읽는다.
"""
import json, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference as inf

TOL = 1e-4
t0 = time.perf_counter()
ctx = inf.load_context()
print("컨텍스트 로딩 %.1f초" % (time.perf_counter() - t0))
V1 = inf.PILOT_V1
CK = {}
M = inf.MODALITIES
idx_of = {m: i for i, m in enumerate(M)}
normal = {m: "normal" for m in M}
sig0 = {m: 0.0 for m in M}
IDX = lambda arr: arr  # noqa

def fp(paths):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file()}
PROTECTED = sorted(p for d in (V1 / "run", V1 / "dependency_analysis", V1 / "noise_response", V1 / "ppg_quality_gate_pilot", V1 / "verification") for p in d.rglob("*") if p.is_file()) + [inf.MANIFEST_PATH]
FP0 = fp(PROTECTED)
X_hash0 = {m: hash(ctx.X_CLEAN[m].numpy().tobytes()) for m in M}
sd0 = inf.state_hash(ctx.model)
CK["window_ids_match_saved_list_and_sorted"] = ctx.wids == sorted(pd.read_csv(V1 / "verification" / "window_ids_val_base.csv", encoding="utf-8-sig")["window_id"])

# 1. Clean 재현 (06 저장 결과, 09 Clean)
clean = inf.clean_results(ctx)
old = pd.read_csv(V1 / "run" / "val_outputs_s0_G3.csv", encoding="utf-8-sig").set_index("window_id").loc[ctx.wids]
p_old = old[["prob_Low", "prob_Moderate", "prob_High"]].to_numpy(); a_old = old[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy()
CK["clean_G3_q1_matches_06_pred"] = bool((old["pred_class"].map(inf.LABEL_TO_IDX).to_numpy() == clean["G3_q1"]["pred"]).all())
d1 = max(np.abs(p_old - clean["G3_q1"]["probs"]).max(), np.abs(a_old - clean["G3_q1"]["alpha"]).max())
CK["clean_G3_q1_matches_06_prob_alpha_tol"] = bool(d1 <= TOL); print("Clean q1 vs 06 최대 차이 %.2e" % d1)
w9 = pd.read_csv(V1 / "ppg_quality_gate_pilot" / "window_level_long.csv", encoding="utf-8-sig")
c9 = w9[w9["condition"] == "Clean"].set_index("window_id").loc[ctx.wids]
CK["clean_G3_qPPG_matches_09_pred"] = bool((c9["pred_qPPG"].map(inf.LABEL_TO_IDX).to_numpy() == clean["G3_qPPG"]["pred"]).all())
CK["clean_q_ppg_matches_09"] = bool(np.abs(c9["q_PPG_band"].to_numpy() - clean["q_ppg"]).max() <= 1e-6)
CK["clean_actual_rpe_and_label_match_manifest_and_07"] = bool(
    (pd.read_csv(V1 / "dependency_analysis" / "window_level_G3.csv", encoding="utf-8-sig").query("condition=='Clean'").set_index("window_id").loc[ctx.wids, "rpe"].to_numpy() == ctx.val_df["rpe_value"].to_numpy()).all())
m_clean = inf.metrics(ctx.Y, clean["G3_q1"]["pred"])
mo = pd.read_csv(V1 / "dependency_analysis" / "metrics_overall.csv", encoding="utf-8-sig"); mo = mo[mo.model == "G3"].set_index("condition")
CK["clean_macro_f1_matches_07"] = bool(abs(m_clean["macro_f1"] - mo.loc["Clean", "macro_f1"]) < 1e-9)
print("Clean G3 q=1 Macro F1 %.4f (07: %.4f)" % (m_clean["macro_f1"], mo.loc["Clean", "macro_f1"]))

# 2. 07 q=1 단일 센서 결손 재현 + alpha 성질
w7 = pd.read_csv(V1 / "dependency_analysis" / "window_level_G3.csv", encoding="utf-8-sig")
for m in M:
    st = dict(normal); st[m] = "missing"
    X, av = inf.build_inputs(ctx, st, sig0, 0)
    r = inf.run_variants(ctx, X, av)["G3_q1"]
    o7 = w7[w7.condition == m + "_Missing"].set_index("window_id").loc[ctx.wids]
    CK[f"{m}_missing_q1_pred_matches_07"] = bool((o7["cond_pred"].map(inf.LABEL_TO_IDX).to_numpy() == r["pred"]).all())
    a7 = o7[["cond_alpha_EMG", "cond_alpha_IMU", "cond_alpha_PPG"]].to_numpy()
    CK[f"{m}_missing_q1_alpha_matches_07"] = bool(np.abs(a7 - r["alpha"]).max() <= TOL)
    mf = inf.metrics(ctx.Y, r["pred"])["macro_f1"]
    CK[f"{m}_missing_q1_macro_f1_matches_07"] = bool(abs(mf - mo.loc[m + "_Missing", "macro_f1"]) < 1e-9)
    print("%s 결손 q=1 Macro F1 %.4f (07 %.4f)" % (m, mf, mo.loc[m + "_Missing", "macro_f1"]))
    CK[f"{m}_missing_alpha_zero_available_sum1"] = bool((r["alpha"][:, idx_of[m]] == 0).all() and np.allclose(r["alpha"].sum(1), 1.0, atol=1e-6))
    # 결손 + q 반영 변형도 alpha 성질 유지
    rq = inf.run_variants(ctx, X, av)["G3_qPPG"]
    CK[f"{m}_missing_qPPG_alpha_zero_available_sum1"] = bool((rq["alpha"][:, idx_of[m]] == 0).all() and np.allclose(rq["alpha"].sum(1), 1.0, atol=1e-6))
# 하나만 가용
for keep in M:
    st = {m: ("normal" if m == keep else "missing") for m in M}
    X, av = inf.build_inputs(ctx, st, sig0, 0)
    for v, r in ((k, inf.run_variants(ctx, X, av)[k]) for k in inf.VARIANTS):
        CK[f"only_{keep}_alpha1_{v}"] = bool(np.allclose(r["alpha"][:, idx_of[keep]], 1.0) and np.allclose(r["alpha"].sum(1), 1.0))
# 전체 결손
st = {m: "missing" for m in M}
X, av = inf.build_inputs(ctx, st, sig0, 0)
ra = inf.run_variants(ctx, X, av)
CK["all_missing_abstain_no_nan"] = all(bool(ra[v]["abstain"].all() and (ra[v]["alpha"] == 0).all() and np.isfinite(ra[v]["logits"]).all() and (ra[v]["pred"] == -1).all()) for v in inf.VARIANTS)
res_all, summ_all = inf.evaluate(ctx, st, sig0, 101, clean)
CK["all_missing_coverage0_metrics_NA"] = all(summ_all[v]["cond"]["coverage"] == 0.0 and summ_all[v]["cond"]["macro_f1"] is None and summ_all[v]["retention_pct"] is None for v in inf.VARIANTS)

# 3. 08/09 잡음 재현
n8 = pd.read_csv(V1 / "noise_response" / "window_level_long.csv", encoding="utf-8-sig"); n8 = n8[n8.model == "G3"]
canary = ",".join("%.8f" % v for v in inf.noise_one(ctx.wids[0], "EMG", 101, (6, 10000))[0, :3].tolist())
CK["noise_canary_matches_08"] = canary == "0.08391387,-0.23198521,1.42667508"
n_cond = 0
for tgt in M:
    for sig in (0.25, 0.5, 1.0):
        for seed in (101, 102, 103):
            stt = dict(normal); stt[tgt] = "noise"
            sg = dict(sig0); sg[tgt] = sig
            X, av = inf.build_inputs(ctx, stt, sg, seed)
            r = inf.run_variants(ctx, X, av)
            s8 = n8[(n8.target == tgt) & (n8.sigma == sig) & (n8.seed == seed)].set_index("window_id").loc[ctx.wids]
            s9 = w9[(w9.target == tgt) & (w9.sigma == sig) & (w9.seed == seed)].set_index("window_id").loc[ctx.wids]
            ok = bool((s8["pred"].map(inf.LABEL_TO_IDX).to_numpy() == r["G3_q1"]["pred"]).all()
                      and np.abs(s8[["alpha_EMG", "alpha_IMU", "alpha_PPG"]].to_numpy() - r["G3_q1"]["alpha"]).max() <= TOL
                      and (s9["pred_q1"].map(inf.LABEL_TO_IDX).to_numpy() == r["G3_q1"]["pred"]).all()
                      and (s9["pred_qPPG"].map(inf.LABEL_TO_IDX).to_numpy() == r["G3_qPPG"]["pred"]).all()
                      and np.abs(s9[["alpha_qPPG_EMG", "alpha_qPPG_IMU", "alpha_qPPG_PPG"]].to_numpy() - r["G3_qPPG"]["alpha"]).max() <= TOL
                      and np.abs(s9["q_PPG_band"].to_numpy() - r["q_ppg"]).max() <= 1e-5)
            CK[f"noise_{tgt}_s{sig}_seed{seed}_matches_08_09"] = ok; n_cond += 1
print("08/09 대조 조건 수:", n_cond)
# 같은 입력이 두 변형에 제공됨(단일 build_inputs → run_variants) / window별 잡음 독립
n_a = inf.noise_for(ctx, "PPG", 101)
CK["noise_differs_by_window_and_modality_and_seed"] = bool(not np.array_equal(n_a[0].numpy(), n_a[1].numpy()) and not np.array_equal(inf.noise_one(ctx.wids[0], "PPG", 101, (1, 2000)), inf.noise_one(ctx.wids[0], "PPG", 102, (1, 2000))))
CK["single_window_noise_equals_batch_noise"] = bool(np.array_equal(inf.noise_for(ctx, "PPG", 101, 7), n_a[7].numpy()))
# 단일 window 경로가 210개 경로와 같은 결과인지 (UI 개별 시연 일치)
stt = dict(normal); stt["PPG"] = "noise"; sg = dict(sig0); sg["PPG"] = 0.5
Xb, avb = inf.build_inputs(ctx, stt, sg, 101); rb = inf.run_variants(ctx, Xb, avb)
Xs, avs = inf.build_inputs(ctx, stt, sg, 101, idx=7); rs = inf.run_variants(ctx, Xs, avs)
CK["single_window_path_equals_batch_path"] = bool(np.abs(rs["G3_qPPG"]["alpha"][0] - rb["G3_qPPG"]["alpha"][7]).max() < 1e-4 and rs["G3_qPPG"]["pred"][0] == rb["G3_qPPG"]["pred"][7])

# 4. 조건 변경 후 Clean 복원, 평가 설정 고정, 불변
_ = inf.evaluate(ctx, stt, sg, 101, clean)
clean2 = inf.clean_results(ctx)
CK["clean_restored_after_conditions"] = all(np.array_equal(clean[v]["pred"], clean2[v]["pred"]) and np.array_equal(clean[v]["alpha"], clean2[v]["alpha"]) for v in inf.VARIANTS)
CK["evaluate_uses_210_same_ids"] = bool(len(ctx.wids) == 210 and ctx.wids == sorted(ctx.wids) and len(set(ctx.wids)) == 210 and len(ctx.val_df) == 210)
CK["validation_only_subjects"] = sorted(ctx.val_df["subject_num"].unique().tolist()) == [3, 10, 19, 29, 31]
CK["X_CLEAN_unchanged"] = all(hash(ctx.X_CLEAN[m].numpy().tobytes()) == X_hash0[m] for m in M)
CK["model_params_and_checkpoint_unchanged"] = bool(inf.state_hash(ctx.model) == sd0 == ctx.state_hash and inf.sha256_file(inf.CKPT_PATH) == inf.CKPT_SHA256_EXPECTED)
CK["existing_results_unchanged"] = fp(PROTECTED) == FP0

print("\n=== 검증 ===")
for k, v in CK.items():
    if not v:
        print("[FAIL]", k)
print("통과 %d / %d" % (sum(CK.values()), len(CK)))
out_dir = inf.APP_RUNS / "_verification"
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / ("verify_inference_%s.json" % datetime.now().strftime("%Y%m%d_%H%M%S"))
with open(out, "w", encoding="utf-8") as fh:
    json.dump({"checks": CK, "all_passed": all(CK.values()), "n": len(CK), "time": datetime.now().isoformat()}, fh, ensure_ascii=False, indent=1)
print("저장:", out)
sys.exit(0 if all(CK.values()) else 1)
