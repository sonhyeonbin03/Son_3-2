# gen_02_vt_ecg_baseline.py 에서 exec 되는 조각: B0 공식 Test 평가 셀 (md, code 헬퍼를 그대로 사용)
md("""
## 15. B0 공식 Test 평가 (고정 checkpoint 3 seed, 1회)
B0 구조·전처리·정규화·subset·optimizer·lr·batch·patience·max epoch·seed·checkpoint 선택 규칙·threshold 선택 규칙이 Validation 결과로 고정된 뒤의 단계이다. **재학습하지 않고** `checkpoints/b0_ecg/max60/`의 세 checkpoint를 그대로 불러와 평가한다. 각 seed에는 *해당 seed의 Validation-derived threshold*(checkpoint에 저장됨)를 적용하고, 0.5 threshold는 참고용으로 함께 계산한다. Test 결과를 보고 모델·전처리·epoch·lr·threshold·seed를 바꾸지 않는다. 신호 결함 subgroup 분석은 `event_metadata.csv`의 기존 audit 정의를 그대로 쓴다(주: audit의 결함 flag는 *모든 ECG 채널* 기준이라 B0 입력이 아닌 lead의 결함도 포함하므로, II/V만 본 같은 정의를 참고로 함께 낸다).
이미 평가했다면 `results/b0_ecg/test_evaluation_record.json`이 있어 이 셀은 재계산하지 않는다.
""")
code(r'''
import hashlib, datetime
REC_PATH = RES / "test_evaluation_record.json"
if TEST_EVALUATION_ENABLED and REC_PATH.exists():
    print("Test는 이미 평가됨 — 재계산하지 않고 저장된 기록을 보여준다:", REC_PATH); print(open(REC_PATH, encoding="utf-8").read()[:1500])
elif TEST_EVALUATION_ENABLED:
    assert (len(Xte), int(yte.sum()), int(len(yte) - yte.sum())) == (int(cov.loc["test", "b0"]), int(cov.loc["test", "b0_true"]), int(cov.loc["test", "b0_false"]))
    print("Test loader:", len(Xte), "True", int(yte.sum()), "False", int(len(yte) - yte.sum()))
    defect_cols = ["any_ecg_flat", "any_ecg_nonfinite", "any_ecg_run_ge_1s", "any_ecg_extreme", "any_ecg_near_zero"]     # 기존 audit 정의 (모든 ECG 채널)
    mt = meta.set_index("event").loc[ete]
    qiv = qs[qs.name.isin(LEADS)].groupby("event").agg(iv_flat=("flat_full", "any"), iv_nonfinite=("has_nonfinite", "any"), iv_run=("run_ge_1s", "any"),
                                                       iv_extreme=("extreme_gt5pct", "any"), iv_near0=("near_zero", "any")).reindex(ete).fillna(False).astype(bool)
    def full_metrics(y, p, thr):
        m = metrics_at(y, p, thr); tp, fn, fp, tn = m["tp"], m["fn"], m["fp"], m["tn"]
        m.update(precision=tp / max(tp + fp, 1), recall=m["sensitivity"], accuracy=(tp + tn) / len(y), fn_rate=fn / max(tp + fn, 1), n_true=int(tp + fn), n_false=int(fp + tn)); return m
    rows, preds, val_rows, sub_rows, ck_rec = [], {}, [], [], {}
    y_te = yte.numpy().astype(int)
    for s_ in SEEDS:
        ck_path = CKPT_RUN / f"b0_seed{s_}_best.pt"; ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert ck["seed"] == s_ and abs(ck["norm"]["II"]["std"] - NORM["II"]["std"]) < 1e-9 and abs(ck["norm"]["V"]["mean"] - NORM["V"]["mean"]) < 1e-9
        thr = float(ck["val_opt_threshold"]); vrep = json.load(open(RES_RUN / f"b0_seed{s_}_val_report.json")); assert abs(thr - vrep["at_val_opt"]["thr"]) < 1e-9
        model = B0CNN().to(CFG["device"]); model.load_state_dict(ck["state_dict"])
        lg = predict(model, Xte, yte, CFG["device"], CFG["amp"]); assert torch.isfinite(lg).all()
        p = torch.sigmoid(lg).numpy(); auroc, auprc = roc_auc_score(y_te, p), average_precision_score(y_te, p)
        fm = full_metrics(y_te, p, thr)
        for tag, t_ in (("val_derived", thr), ("fixed_0.5", 0.5)):
            rows.append(dict(seed=s_, threshold_type=tag, auroc=auroc, auprc=auprc, **full_metrics(y_te, p, t_)))
        val_rows.append(dict(seed=s_, val_auroc=vrep["auroc"], test_auroc=auroc, d_auroc=auroc - vrep["auroc"], val_auprc=vrep["auprc"], test_auprc=auprc, d_auprc=auprc - vrep["auprc"],
                             val_sens=vrep["at_val_opt"]["sensitivity"], test_sens=fm["sensitivity"], val_spec=vrep["at_val_opt"]["specificity"], test_spec=fm["specificity"],
                             val_f1=vrep["at_val_opt"]["f1"], test_f1=fm["f1"]))
        pr_df = pd.DataFrame(dict(event=ete, record=mt["record"].values, label=y_te, logit=lg.numpy(), prob=p, pred_val_derived=(p >= thr).astype(int), pred_0p5=(p >= 0.5).astype(int), threshold_val_derived=thr))
        for c in defect_cols: pr_df[c] = mt[c].values.astype(bool)
        pr_df["defect_any"] = pr_df[defect_cols].any(axis=1)
        pr_df = pd.concat([pr_df, qiv.reset_index(drop=True)], axis=1); pr_df["defect_iv_any"] = qiv.any(axis=1).values
        pr_df.to_csv(RES / f"b0_test_predictions_seed{s_}.csv", index=False); preds[s_] = (pr_df, thr)
        ck_rec[str(s_)] = dict(file=str(ck_path.relative_to(PROJ)), sha256=hashlib.sha256(open(ck_path, "rb").read()).hexdigest(), best_epoch=ck["best_epoch"], val_opt_threshold=thr)
    M = pd.DataFrame(rows); M.to_csv(RES / "b0_test_metrics_by_seed.csv", index=False)
    cols = ["seed", "auroc", "auprc", "thr", "sensitivity", "specificity", "precision", "f1", "accuracy", "tp", "fn", "fp", "tn"]
    for tag in ("val_derived", "fixed_0.5"):
        print(f"\n=== Test @ {tag} threshold ===" + ("  [주 결과]" if tag == "val_derived" else "  [참고]")); print(M[M.threshold_type == tag][cols].round(4).to_string(index=False))
    mv = M[M.threshold_type == "val_derived"]
    print("\n[실제 True VT 놓침 (FN), val-derived threshold]"); print(mv[["seed", "n_true", "fn", "sensitivity", "fn_rate"]].round(4).to_string(index=False))
    print("[참고, thr 0.5 FN]", M[M.threshold_type == "fixed_0.5"][["seed", "fn", "sensitivity"]].round(4).values.tolist())
    summ = {m: dict(mean=float(mv[m].mean()), std=float(mv[m].std(ddof=1))) for m in ["auroc", "auprc", "sensitivity", "specificity", "f1", "precision", "fn"]}
    print("\n[3-seed Test, val-derived threshold, mean ± std(ddof=1)]")
    for m, v in summ.items(): print(f"  {m}: {v['mean']:.4f} ± {v['std']:.4f}")
    V = pd.DataFrame(val_rows); V.to_csv(RES / "b0_validation_vs_test.csv", index=False); print("\n[Validation → Test]"); print(V.round(4).to_string(index=False))
    groups = [("clean (no audit flag, any ECG ch)", lambda d: ~d.defect_any), ("defect (any flag, any ECG ch)", lambda d: d.defect_any)] + \
             [(f"defect: {c}", (lambda c: lambda d: d[c])(c)) for c in defect_cols] + \
             [("clean (II/V only)", lambda d: ~d.defect_iv_any), ("defect (II/V only)", lambda d: d.defect_iv_any)]
    for s_, (d, thr) in preds.items():
        for gname, f_ in groups:
            g = d[f_(d)]; n_t, n_f = int(g.label.sum()), int(len(g) - g.label.sum()); row = dict(seed=s_, group=gname, n=len(g), n_true=n_t, n_false=n_f)
            if len(g):
                mm = metrics_at(g.label.values, g.prob.values, thr); row.update({k: mm[k] for k in ("tp", "fn", "fp", "tn")})
                if n_t >= 10 and n_f >= 10:           # 표본이 너무 적으면 건수·혼동행렬만 보고
                    row.update(auroc=roc_auc_score(g.label, g.prob), auprc=average_precision_score(g.label, g.prob), sensitivity=mm["sensitivity"], specificity=mm["specificity"], f1=mm["f1"])
            sub_rows.append(row)
    SG = pd.DataFrame(sub_rows); SG.to_csv(RES / "b0_test_defect_subgroup.csv", index=False); print("\n[Defect subgroup, val-derived threshold]"); print(SG.round(3).to_string(index=False))
    fig, axs = plt.subplots(2, 3, figsize=(10, 6))
    for r_, tag in enumerate(("val_derived", "fixed_0.5")):
        for c_, s_ in enumerate(SEEDS):
            m = M[(M.seed == s_) & (M.threshold_type == tag)].iloc[0]; cm = np.array([[m.tn, m.fp], [m.fn, m.tp]]); ax = axs[r_, c_]; ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm): ax.text(j, i, int(v), ha="center", va="center", color="black")
            ax.set_xticks([0, 1], ["pred False", "pred True"]); ax.set_yticks([0, 1], ["False", "True"]); ax.set_title(f"seed {s_} | {tag} (thr {m.thr:.3f})", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "b0_test_confusion_matrices.png", dpi=110); plt.show()
    json.dump(dict(summary_val_derived_threshold=summ, per_seed=mv.to_dict("records"), n_test=dict(total=len(Xte), true=int(y_te.sum()), false=int(len(y_te) - y_te.sum()))), open(RES / "b0_test_summary.json", "w"), indent=2, default=float)
    json.dump(dict(test_evaluation_executed=True, executed_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), note="Test opened once with frozen checkpoints; no retraining/retuning.",
                   checkpoints=ck_rec, thresholds={str(k): v[1] for k, v in preds.items()}, seeds=SEEDS,
                   preprocessing=dict(bandpass_hz=BANDPASS_HZ, order=BP_ORDER, clip_z=CLIP_Z, max_nonfinite_frac=MAX_NONFINITE_FRAC, nonfinite_rule="linear interpolation if <=10% else exclude", norm=NORM, norm_fit="train only"),
                   dataset=dict(test_total=int(cov.loc["test", "total"]), b0_usable=len(Xte), true=int(y_te.sum()), false=int(len(y_te) - y_te.sum()), coverage_pct=float(cov.loc["test", "coverage_%"])),
                   config={k: v for k, v in CFG.items()}), open(REC_PATH, "w"), indent=2, default=str)
    print("\nTest 평가 기록 저장:", REC_PATH)
else:
    print("TEST_EVALUATION_ENABLED = False — Test 평가 안 함")
''')
