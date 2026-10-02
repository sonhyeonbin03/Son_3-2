import runpy

NB4_PATH = r"C:/Users/KonYang/AppData/Local/Temp/claude/D---------3-2--/0da28290-da44-42c3-b9a4-e69f060295e5/scratchpad/nb4_extracted.py"
ns = runpy.run_path(NB4_PATH)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

DEVICE = ns["DEVICE"]
fold_info = ns["folds"][0]
ok_windows_df = ns["ok_windows_df"]

train_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["train_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)
val_df = ok_windows_df[ok_windows_df["subject_num"].isin(fold_info["val_subjects"]) & ok_windows_df["label"].notna()].reset_index(drop=True)

print("DEBUG: loading fold 0 train/val windows...")
train_emg, train_imu, train_y = ns["load_split"](train_df)
val_emg, val_imu, val_y = ns["load_split"](val_df)

stats = ns["compute_normalization_stats"](train_emg, train_imu)
train_emg_n = [ns["apply_normalization"](x, stats["emg_mean"], stats["emg_std"]) for x in train_emg]
train_imu_n = [ns["apply_normalization"](x, stats["imu_mean"], stats["imu_std"]) for x in train_imu]
val_emg_n = [ns["apply_normalization"](x, stats["emg_mean"], stats["emg_std"]) for x in val_emg]
val_imu_n = [ns["apply_normalization"](x, stats["imu_mean"], stats["imu_std"]) for x in val_imu]

train_ds = ns["to_tensor_dataset"](train_emg_n, train_imu_n, train_y)
val_ds = ns["to_tensor_dataset"](val_emg_n, val_imu_n, val_y)

model = ns["M0Baseline"](emg_channels=ns["example_emg"].shape[0], imu_channels=ns["example_imu"].shape[0], num_classes=ns["NUM_CLASSES"]).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda", enabled=True)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

print("DEBUG: starting 6 epoch reproduction with diagnostics...")
for epoch in range(6):
    model.train()
    for xb_emg, xb_imu, yb in train_loader:
        xb_emg = xb_emg.to(DEVICE); xb_imu = xb_imu.to(DEVICE); yb = yb.to(DEVICE)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits, _, _, _ = model(xb_emg, xb_imu)
            loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    model.eval()
    val_losses = []
    max_logit_seen = 0.0
    with torch.no_grad():
        for xb_emg, xb_imu, yb in val_loader:
            xb_emg = xb_emg.to(DEVICE); xb_imu = xb_imu.to(DEVICE); yb = yb.to(DEVICE)
            logits, e_emb, i_emb, fused = model(xb_emg, xb_imu)
            loss = criterion(logits, yb)
            val_losses.append(float(loss.item()))
            max_logit_seen = max(max_logit_seen, float(logits.abs().max()))

    print("epoch", epoch + 1, "val_loss_mean=", sum(val_losses) / len(val_losses), "max_abs_logit=", max_logit_seen)
    print("  emg BN1 running_var[min,max]=", model.emg_encoder.net[1].running_var.min().item(), model.emg_encoder.net[1].running_var.max().item())
    print("  emg BN2 running_var[min,max]=", model.emg_encoder.net[4].running_var.min().item(), model.emg_encoder.net[4].running_var.max().item())
    print("  imu BN1 running_var[min,max]=", model.imu_encoder.net[1].running_var.min().item(), model.imu_encoder.net[1].running_var.max().item())
    print("  imu BN2 running_var[min,max]=", model.imu_encoder.net[4].running_var.min().item(), model.imu_encoder.net[4].running_var.max().item())
