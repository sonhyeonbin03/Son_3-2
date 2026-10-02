import runpy
import numpy as np

NB4_PATH = r"C:/Users/KonYang/AppData/Local/Temp/claude/D---------3-2--/0da28290-da44-42c3-b9a4-e69f060295e5/scratchpad/nb4_extracted.py"
ns = runpy.run_path(NB4_PATH)

fold1 = ns["folds"][1]
ok_windows_df = ns["ok_windows_df"]
print("fold 1 train subjects:", fold1["train_subjects"])
print("Subject 3 in train:", 3 in fold1["train_subjects"])

train_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold1["train_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)
print("loading fold 1 train (n=", len(train_df), ") ...")

# suppress overflow warnings only to observe, not hide, the result
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    train_emg, train_imu, train_y = ns["load_split"](train_df)
    stats = ns["compute_normalization_stats"](train_emg, train_imu)
    for warn in w:
        print("WARNING CAUGHT:", warn.category.__name__, str(warn.message))

emg_names = ["anterior_deltoid", "infraspinatus", "latissimus_dorsi", "pectoralis_major", "posterior_deltoid", "upper_trapezius"]
print()
print("fold 1 EMG normalization stats per channel:")
for i, name in enumerate(emg_names):
    print(" ", name, "| mean=", stats["emg_mean"][i], "| std=", stats["emg_std"][i], "| finite_mean=", np.isfinite(stats["emg_mean"][i]), "| finite_std=", np.isfinite(stats["emg_std"][i]))

# now check what apply_normalization actually produces for the corrupted window and a normal window
example_corrupt = None
for _, r in train_df.iterrows():
    if int(r["subject_num"]) == 3 and r["task_order"] == "task2_45i":
        example_corrupt = r.to_dict()
        break

if example_corrupt:
    emg_raw, _ = ns["load_window_emg"](example_corrupt)
    emg_p = ns["preprocess_emg"](emg_raw)
    emg_n = ns["apply_normalization"](emg_p, stats["emg_mean"], stats["emg_std"])
    print()
    print("corrupted window (Subject 3, task2_45i, t=" + str(example_corrupt["t_sec"]) + ") normalized EMG per channel:")
    for i, name in enumerate(emg_names):
        print(" ", name, "| normalized min/max=", float(np.min(emg_n[i])), float(np.max(emg_n[i])), "| all exactly zero:", bool(np.all(emg_n[i] == 0.0)))
else:
    print("no task2_45i window for subject 3 found in fold 1 train (may be at different t_sec)")

# also check a normal window's normalized values for the same channel to see if it's ALSO zeroed (since std=inf affects every window in this fold, not just the corrupted one)
normal_rec = train_df[train_df["subject_num"] != 3].iloc[0].to_dict()
emg_raw_n, _ = ns["load_window_emg"](normal_rec)
emg_p_n = ns["preprocess_emg"](emg_raw_n)
emg_nn = ns["apply_normalization"](emg_p_n, stats["emg_mean"], stats["emg_std"])
print()
print("NORMAL window (subject", normal_rec["subject_num"], normal_rec["task_order"], ") normalized EMG per channel:")
for i, name in enumerate(emg_names):
    print(" ", name, "| normalized min/max=", float(np.min(emg_nn[i])), float(np.max(emg_nn[i])), "| all exactly zero:", bool(np.all(emg_nn[i] == 0.0)))
