import json, math
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
R = Path(r"D:\홍성우\설계\3-2설계\results\data_integrity_v2\m0_final_1307")
NB = Path(r"D:\홍성우\설계\3-2설계\04b_m0_baseline_data_integrity_v2.ipynb")
print("== notebook 저장 상태")
nb = json.load(open(NB, encoding="utf-8"))
codes = [c for c in nb["cells"] if c["cell_type"] == "code"]
print("outputs 있는 코드 셀:", sum(bool(c.get("outputs")) for c in codes), "/", len(codes), "| 실행 카운트:", [c.get("execution_count") for c in codes])
for i, c in enumerate(codes):
    for o in c.get("outputs", []):
        t = "".join(o.get("text", "")) if "text" in o else ""
        if "학습 완료" in t or "학습 시작" in t or "best_epoch" in t or "학습 소요" in t:
            print("--- code cell", i); print(t[:1800])

print("== 저장된 기록 대조")
fm = pd.read_csv(R / "fold_metrics.csv", encoding="utf-8-sig")
h = pd.read_csv(R / "training_history.csv", encoding="utf-8-sig")
comp = json.load(open(R / "COMPLETED.json", encoding="utf-8"))
print("COMPLETED wall s:", comp["training_wall_seconds"], "-> min:", comp["training_wall_seconds"] / 60)
print("fold별 total_seconds 합:", fm.total_seconds.sum(), "| setup 합:", fm.setup_seconds.sum(), "| train 합:", fm.train_seconds.sum(), "| eval 합:", fm.eval_seconds.sum())
print("wall - fold별 합 =", comp["training_wall_seconds"] - fm.total_seconds.sum(), "s (fold 사이 checkpoint/파일 저장 등)")
for k in range(5):
    fr = json.load(open(R / ("fold%d" % k) / "fold_result.json", encoding="utf-8"))
    hk = pd.read_csv(R / ("fold%d" % k) / "history.csv", encoding="utf-8-sig")
    hh = h[h.fold_0based == k]
    first_max = int(hk.val_macro_f1.values.argmax()) + 1   # 첫 번째 최대(엄격한 > 규칙과 동일)
    print("fold", k, "| fold_result epochs_run", fr["epochs_run"], "| history.csv rows", len(hk), "| combined rows", len(hh), "| epoch 번호 연속:", hk.epoch.tolist() == list(range(1, len(hk) + 1)),
          "| best_epoch", fr["best_epoch"], "vs history 첫 argmax", first_max, "| best+patience == epochs_run:", fr["best_epoch"] + 5 == fr["epochs_run"],
          "| skipped(json)", fr["skipped_steps_total"], "vs history", int(hk.skipped_steps.sum()), "| n_train_batches", hk.n_train_batches.unique().tolist(),
          "| ceil(train/32)", math.ceil(fr["train_windows"] / 32),
          "| 학습시간 s/epoch", round(fr["timing"]["train_seconds"] / fr["epochs_run"], 3))
    if hk.skipped_steps.sum():
        print("    skip 발생 epoch:", hk[hk.skipped_steps > 0][["epoch", "skipped_steps"]].to_dict("records"))
print("== OOF에서 fold별 Macro F1 재계산")
oof = pd.read_csv(R / "oof_predictions.csv", encoding="utf-8-sig")
m = {"Low": 0, "Moderate": 1, "High": 2}
for k in range(5):
    o = oof[oof.fold_0based == k]
    f1 = f1_score(o.true_class.map(m), o.predicted_class.map(m), average="macro")
    print("fold", k, "n", len(o), "재계산 macro F1", round(f1, 6), "| fold_metrics", round(float(fm.loc[fm.fold_0based == k, "macro_f1"].iloc[0]), 6))
print("OOF n:", len(oof), "| window_id 중복:", int(oof.window_id.duplicated().sum()))
v = fm.macro_f1.values
print("mean macro F1:", v.mean(), "| std ddof1:", v.std(ddof=1), "| ddof0:", v.std(ddof=0))
