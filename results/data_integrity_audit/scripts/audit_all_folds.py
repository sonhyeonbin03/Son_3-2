import runpy
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

NB4_PATH = r"C:/Users/KonYang/AppData/Local/Temp/claude/D---------3-2--/0da28290-da44-42c3-b9a4-e69f060295e5/scratchpad/nb4_extracted.py"
ns = runpy.run_path(NB4_PATH)

ok_windows_df = ns["ok_windows_df"]
folds = ns["folds"]
DEVICE = ns["DEVICE"]
EMG_NAMES = ["anterior_deltoid", "infraspinatus", "latissimus_dorsi", "pectoralis_major", "posterior_deltoid", "upper_trapezius"]

fold_metrics_recorded = pd.read_csv(r"D:/홍성우/설계/3-2설계/results/fold_metrics.csv")

print("=" * 80)
print("FULL 5-FOLD DATA INTEGRITY + M0 REEVALUATION AUDIT")
print("=" * 80)

for fold_info in folds:
    fold_idx = fold_info["fold"]
    print()
    print("----- FOLD", fold_idx, "(1-based Fold", fold_idx + 1, ") -----")
    subj3_role = "TEST" if 3 in fold_info["test_subjects"] else ("VAL" if 3 in fold_info["val_subjects"] else "TRAIN")
    print("Subject 3 role:", subj3_role)

    train_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["train_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)
    test_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["test_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        train_emg, train_imu, train_y = ns["load_split"](train_df)
        stats = ns["compute_normalization_stats"](train_emg, train_imu)
        overflow_warnings = [str(x.message) for x in w if "overflow" in str(x.message).lower()]
    t1 = time.perf_counter()
    print("train 로딩+통계 계산 시간:", round(t1 - t0, 1), "초 (n_train=", len(train_df), ")")
    print("overflow 경고 발생 수:", len(overflow_warnings))

    emg_mean_finite = np.isfinite(stats["emg_mean"])
    emg_std_finite = np.isfinite(stats["emg_std"])
    non_finite_channels = [EMG_NAMES[i] for i in range(6) if not (emg_mean_finite[i] and emg_std_finite[i])]
    print("EMG mean all finite:", bool(emg_mean_finite.all()), "| EMG std all finite:", bool(emg_std_finite.all()))
    if non_finite_channels:
        print("  non-finite 채널:", non_finite_channels)
    for i, name in enumerate(EMG_NAMES):
        print("   ", name, "mean=", stats["emg_mean"][i], "std=", stats["emg_std"][i])
    print("IMU mean all finite:", bool(np.isfinite(stats["imu_mean"]).all()), "| IMU std all finite:", bool(np.isfinite(stats["imu_std"]).all()))

    # test 데이터 로딩 + 정규화 + NaN/Inf 검사
    test_emg, test_imu, test_y = ns["load_split"](test_df)
    test_emg_n = [ns["apply_normalization"](x, stats["emg_mean"], stats["emg_std"]) for x in test_emg]
    test_imu_n = [ns["apply_normalization"](x, stats["imu_mean"], stats["imu_std"]) for x in test_imu]
    test_has_nan = any(bool(np.isnan(a).any()) for a in test_emg_n + test_imu_n)
    test_has_inf = any(bool(np.isinf(a).any()) for a in test_emg_n + test_imu_n)
    print("정규화된 test 데이터 NaN 존재:", test_has_nan, "| Inf 존재:", test_has_inf)

    # M0 checkpoint 재평가 (Clean)
    ckpt_path = r"D:/홍성우/설계/3-2설계/results/m0_fold" + str(fold_idx) + "_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ns["M0Baseline"](emg_channels=ns["example_emg"].shape[0], imu_channels=ns["example_imu"].shape[0], num_classes=ns["NUM_CLASSES"])
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # checkpoint 파라미터 finite 검사
    ckpt_all_finite = all(torch.isfinite(v).all().item() for v in ckpt["model_state_dict"].values() if torch.is_tensor(v) and v.is_floating_point())
    print("저장된 checkpoint 파라미터 모두 finite:", ckpt_all_finite)

    test_ds = ns["to_tensor_dataset"](test_emg_n, test_imu_n, test_y)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for xb_emg, xb_imu, yb in test_loader:
            xb_emg = xb_emg.to(DEVICE); xb_imu = xb_imu.to(DEVICE); yb = yb.to(DEVICE)
            logits, _, _, _ = model(xb_emg, xb_imu)
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            trues.extend(yb.cpu().tolist())

    recomputed_metrics = ns["compute_metrics"](np.array(trues), np.array(preds))
    recorded_row = fold_metrics_recorded[fold_metrics_recorded["Fold"] == fold_idx].iloc[0]
    print("재계산된 Macro F1:", recomputed_metrics["macro_f1"], "| 기록된 Macro F1:", recorded_row["Macro F1"], "| 일치(1e-6):", abs(recomputed_metrics["macro_f1"] - recorded_row["Macro F1"]) < 1e-6)
    print("재계산된 Balanced Acc:", recomputed_metrics["balanced_accuracy"], "| 기록됨:", recorded_row["Balanced Accuracy"])
    print("재계산된 QWK:", recomputed_metrics["qwk"], "| 기록됨:", recorded_row["QWK"])

print()
print("=" * 80)
print("AUDIT COMPLETE")
print("=" * 80)
