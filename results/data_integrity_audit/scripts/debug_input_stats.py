import runpy
import numpy as np

NB4_PATH = r"C:/Users/KonYang/AppData/Local/Temp/claude/D---------3-2--/0da28290-da44-42c3-b9a4-e69f060295e5/scratchpad/nb4_extracted.py"
ns = runpy.run_path(NB4_PATH)

fold_info = ns["folds"][0]
ok_windows_df = ns["ok_windows_df"]

train_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["train_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)
val_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["val_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)

print("loading...")
train_emg, train_imu, train_y = ns["load_split"](train_df)
val_emg, val_imu, val_y = ns["load_split"](val_df)

stats = ns["compute_normalization_stats"](train_emg, train_imu)
print("emg_std min/max:", stats["emg_std"].min(), stats["emg_std"].max())
print("imu_std min/max:", stats["imu_std"].min(), stats["imu_std"].max())

val_emg_n = [ns["apply_normalization"](x, stats["emg_mean"], stats["emg_std"]) for x in val_emg]
val_imu_n = [ns["apply_normalization"](x, stats["imu_mean"], stats["imu_std"]) for x in val_imu]

for name, arrs in [("val_emg_n", val_emg_n), ("val_imu_n", val_imu_n)]:
    maxabs_per_window = [float(np.max(np.abs(a))) for a in arrs]
    idx_sorted = np.argsort(maxabs_per_window)[::-1]
    print(name, "top 5 max-abs windows:", [(int(i), round(maxabs_per_window[i], 2)) for i in idx_sorted[:5]])

worst_emg_idx = int(np.argmax([float(np.max(np.abs(a))) for a in val_emg_n]))
worst_imu_idx = int(np.argmax([float(np.max(np.abs(a))) for a in val_imu_n]))
print()
print("worst EMG window row:", val_df.iloc[worst_emg_idx][["subject_num", "task_order", "t_sec"]].to_dict())
print("worst EMG raw min/max:", float(np.min(val_emg[worst_emg_idx])), float(np.max(val_emg[worst_emg_idx])))
print("worst IMU window row:", val_df.iloc[worst_imu_idx][["subject_num", "task_order", "t_sec"]].to_dict())
print("worst IMU raw min/max:", float(np.min(val_imu[worst_imu_idx])), float(np.max(val_imu[worst_imu_idx])))

# also check train side for comparison
train_emg_n = [ns["apply_normalization"](x, stats["emg_mean"], stats["emg_std"]) for x in train_emg]
train_imu_n = [ns["apply_normalization"](x, stats["imu_mean"], stats["imu_std"]) for x in train_imu]
print()
print("train_emg_n max abs overall:", max(float(np.max(np.abs(a))) for a in train_emg_n))
print("train_imu_n max abs overall:", max(float(np.max(np.abs(a))) for a in train_imu_n))
print("val_emg_n max abs overall:", max(float(np.max(np.abs(a))) for a in val_emg_n))
print("val_imu_n max abs overall:", max(float(np.max(np.abs(a))) for a in val_imu_n))
