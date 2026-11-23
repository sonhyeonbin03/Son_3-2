"""재현 가능한 3 seed B0 학습. 모델·임계값 선택에는 val만 사용한다."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import csv
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
import uuid

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .data import CHANNELS, checked_catalog, prepare_training_data, sha256_file, write_json
from .model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,
                    THRESHOLD_RULE, ReviewFusionCNN,
                    channel_dropout)

DEFAULT_TRAINING = {
    "seeds": [2026, 2027, 2028], "max_epochs": 20, "patience": 5,
    "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001,
    "base_width": 8, "embedding_dim": 24, "head_dropout": 0.25, "channel_dropout": 0.15,
    "noise_augmentation": False, "select_metric": "val_auprc",
    "threshold_rule": THRESHOLD_RULE, "device": "cpu",
    "threads": min(4, os.cpu_count() or 1), "quality_mode": "constant_control",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def dump_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics_at_threshold(y, scores, threshold):
    y = np.asarray(y).astype(bool)
    # Keep the midpoint in float64 rather than implicitly rounding a Python
    # scalar back to float32 when comparing with a float32 NumPy array.
    positive = np.asarray(scores, dtype=np.float64) >= float(threshold)
    tp, fp = int((y & positive).sum()), int((~y & positive).sum())
    fn, tn = int((y & ~positive).sum()), int((~y & ~positive).sum())
    return {"threshold": float(threshold), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def validation_metrics(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or len(np.unique(y)) != 2:
        raise ValueError("Validation requires finite scores and both classes")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Validation sigmoid scores must be in [0,1]")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    selected = int(np.argmax(f1))
    upper = float(thresholds[selected])
    lower = float(thresholds[selected - 1]) if selected else 0.0
    threshold = lower + (upper - lower) / 2.0
    if selected and not lower < threshold <= upper:
        # Adjacent float64 values may have no representable interior point.
        # Preserve the chosen partition and record the resulting zero margin.
        threshold = upper
    same_partition = np.array_equal(scores >= threshold, scores >= upper)
    if not same_partition:
        raise RuntimeError("Midpoint threshold changed the selected validation partition")
    selection = {"source_split": "val", "selected_partition_index": selected,
                 "unique_score_count": int(len(thresholds)),
                 "lower_score": float(thresholds[selected - 1]) if selected else None,
                 "domain_lower_bound": 0.0, "upper_score": upper, "midpoint": threshold,
                 "minimum_margin": float(np.min(np.abs(scores - threshold))),
                 "all_positive_partition": selected == 0,
                 "same_validation_positive_set": bool(same_partition),
                 "comparison_dtype": "float64"}
    return {"auprc": float(average_precision_score(y, scores)),
            "auroc": float(roc_auc_score(y, scores)),
            "at_val_threshold": metrics_at_threshold(y, scores, threshold),
            "at_0_5": metrics_at_threshold(y, scores, 0.5),
            "threshold_fit_split": "val", "n_scored": int(len(y)),
            "decision_rule_version": DECISION_RULE_VERSION,
            "threshold_rule": THRESHOLD_RULE, "threshold_selection": selection}


def predict(model, x, mask, batch_size):
    model.eval()
    logits, gates = [], []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            lg, weight = model(x[start:start + batch_size], mask[start:start + batch_size],
                               torch.ones_like(mask[start:start + batch_size]))
            logits.append(lg.cpu())
            gates.append(weight.cpu())
    return torch.cat(logits), torch.cat(gates)


def train_one(seed, arrays, config, preprocessing, run_dir):
    if not set(np.unique(arrays["split"])).issubset({"train", "val"}):
        raise ValueError("Test 자료는 B0 학습 함수에 전달할 수 없습니다.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    included = arrays["mask"][:, :2].sum(1) >= 1
    train_index = np.flatnonzero((arrays["split"] == "train") & included)
    val_index = np.flatnonzero((arrays["split"] == "val") & included)
    x_train = torch.from_numpy(arrays["x"][train_index].copy())
    a_train = torch.from_numpy(arrays["mask"][train_index].copy())
    y_train = torch.from_numpy(arrays["y"][train_index].copy())
    x_val = torch.from_numpy(arrays["x"][val_index].copy())
    a_val = torch.from_numpy(arrays["mask"][val_index].copy())
    y_val = torch.from_numpy(arrays["y"][val_index].copy())
    if not len(x_train) or not len(x_val) or len(torch.unique(y_train)) != 2:
        raise ValueError("학습/검증 입력 및 두 train 클래스가 필요합니다.")
    pos_weight = float((1 - y_train).sum() / y_train.sum())
    model = ReviewFusionCNN(config["base_width"], config["embedding_dim"], config["head_dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    shuffle = torch.Generator().manual_seed(seed)
    drop_generator = torch.Generator().manual_seed(seed + 1000)
    history, best, stalled = [], -1.0, 0
    checkpoint = Path(run_dir) / f"b0_seed{seed}_best.pt"
    for epoch in range(1, config["max_epochs"] + 1):
        started = time.perf_counter()
        model.train()
        total_loss, count = 0.0, 0
        drop_counts, natural_counts = torch.zeros(3), torch.zeros(3)
        order = torch.randperm(len(x_train), generator=shuffle)
        for start in range(0, len(order), config["batch_size"]):
            index = order[start:start + config["batch_size"]]
            natural = a_train[index]
            active = channel_dropout(natural, drop_generator, config["channel_dropout"])
            drop_counts += (natural - active).sum(0)
            natural_counts += natural.sum(0)
            optimizer.zero_grad(set_to_none=True)
            logit, _ = model(x_train[index], active, torch.ones_like(active))
            loss = criterion(logit, y_train[index])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("비유한 학습 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(index)
            count += len(index)
        logits, _ = predict(model, x_val, a_val, config["batch_size"])
        scores = torch.sigmoid(logits).numpy()
        report = validation_metrics(y_val.numpy(), scores)
        row = {"seed": seed, "epoch": epoch, "train_loss": total_loss / count,
               "val_loss": float(criterion(logits, y_val)), "val_auprc": report["auprc"],
               "val_auroc": report["auroc"], "seconds": time.perf_counter() - started,
               "drop_II": float(drop_counts[0] / natural_counts[0].clamp_min(1)),
               "drop_V": float(drop_counts[1] / natural_counts[1].clamp_min(1)),
               "drop_PLETH": float(drop_counts[2] / natural_counts[2].clamp_min(1))}
        history.append(row)
        dump_csv(Path(run_dir) / f"history_seed{seed}.csv", history)
        print(json.dumps(row), flush=True)
        if report["auprc"] > best:
            best, stalled = report["auprc"], 0
            payload = {"state_dict": model.state_dict(), "seed": seed, "best_epoch": epoch,
                       "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                       "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                       "model_config": model.architecture_config(),
                       "preprocessing": preprocessing, "training_config": config,
                       "threshold": report["at_val_threshold"]["threshold"],
                       "quality_mode": "constant_control", "quality_constant": 1.0,
                       "validation_report": report, "pos_weight_train_only": pos_weight,
                       "model_status": "trained", "test_locked": True}
            torch.save(payload, checkpoint)
        else:
            stalled += 1
        if stalled >= config["patience"]:
            break
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    logits, gate = predict(model, x_val, a_val, config["batch_size"])
    probs, gates = torch.sigmoid(logits).numpy(), gate.numpy()
    report = validation_metrics(y_val.numpy(), probs)
    threshold = saved["threshold"]
    by_index = {int(index): pos for pos, index in enumerate(val_index)}
    predictions = []
    matrix = {"true": {"alarm_support": 0, "suspected_false_alarm": 0, "defer": 0},
              "false": {"alarm_support": 0, "suspected_false_alarm": 0, "defer": 0}}
    for index in np.flatnonzero(arrays["split"] == "val"):
        position = by_index.get(int(index))
        score = float(probs[position]) if position is not None else None
        state = ("defer" if score is None else
                 "alarm_support" if score >= threshold else "suspected_false_alarm")
        matrix["true" if arrays["y"][index] else "false"][state] += 1
        entry = {"record": arrays["record"][index], "event": arrays["event"][index],
                 "split": "val", "official_label": int(arrays["y"][index]),
                 "score": score, "state": state, "threshold": threshold,
                 "reason": "모든 ECG 입력 부재" if position is None else "B0 연구용 점수 기준"}
        for channel, name in enumerate(CHANNELS):
            entry[f"a_{name}"] = int(arrays["mask"][index, channel])
            entry[f"w_{name}"] = float(gates[position, channel]) if position is not None else None
        predictions.append(entry)
    dump_csv(Path(run_dir) / f"validation_predictions_seed{seed}.csv", predictions)
    report.update(seed=seed, best_epoch=saved["best_epoch"], stop_epoch=epoch,
                  checkpoint=checkpoint.name, checkpoint_sha256=sha256_file(checkpoint),
                  pos_weight_train_only=pos_weight, confusion_2x3=matrix,
                  val_official_events=int((arrays["split"] == "val").sum()),
                  result_coverage=len(val_index) / int((arrays["split"] == "val").sum()),
                  deferred_no_ecg=int(((arrays["split"] == "val") & ~included).sum()),
                  test_evaluated=False, seconds=sum(row["seconds"] for row in history))
    true_count = sum(matrix["true"].values())
    false_count = sum(matrix["false"].values())
    report["true_vt_suspected_false_rate"] = matrix["true"]["suspected_false_alarm"] / max(true_count, 1)
    report["false_alarm_selection_rate"] = matrix["false"]["suspected_false_alarm"] / max(false_count, 1)
    write_json(Path(run_dir) / f"validation_report_seed{seed}.json", report)
    return report, history


def render_curves(run_dir, histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for seed, rows in histories.items():
        epochs = [row["epoch"] for row in rows]
        for axis, key in zip(axes, ("train_loss", "val_loss", "val_auprc")):
            axis.plot(epochs, [row[key] for row in rows], label=str(seed))
            axis.set_xlabel("Epoch")
            axis.set_title(key.replace("_", " "))
            axis.grid(alpha=0.2)
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    fig.savefig(Path(run_dir) / "training_curves.png", dpi=150)
    plt.close(fig)


def environment_record():
    versions = {}
    for package in ("torch", "numpy", "scipy", "scikit-learn", "wfdb", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python_executable": sys.executable, "python_version": platform.python_version(),
            "platform": platform.platform(), "packages": versions}


def source_hashes(code_root):
    files = [*sorted((code_root / "vt_review").glob("*.py")),
             code_root / "train_b0.py", code_root / "run.py"]
    return {str(path.relative_to(code_root)): sha256_file(path) for path in files if path.is_file()}


def verify_prepared_run(run_dir, code_root, data_root, manifest):
    """Cache, 원본 metadata, 설정, 전처리, 소스를 준비 시점에 함께 고정한다."""
    if manifest.get("code_version") != CODE_VERSION or manifest.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("준비 실행의 코드/모델 버전이 독립 1.2 계약과 다릅니다.")
    if manifest.get("decision_rule_version") != DECISION_RULE_VERSION or manifest.get("threshold_rule") != THRESHOLD_RULE:
        raise ValueError("준비 실행의 threshold 규칙 버전이 다릅니다. 새 실행이 필요합니다.")
    if Path(manifest["data_root"]).resolve() != Path(data_root).resolve():
        raise ValueError("준비 실행과 data_root가 다릅니다.")
    if source_hashes(code_root) != manifest["code_sha256"]:
        raise ValueError("준비 후 소스가 변경되었습니다. 새 실행에서 데이터를 준비하세요.")
    preprocessing = json.loads((run_dir / "preprocessing.json").read_text(encoding="utf-8"))
    dataset = json.loads((run_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    if preprocessing != manifest["preprocessing"]:
        raise ValueError("준비 후 preprocessing 설정이 변경되었습니다.")
    if dataset != manifest["dataset_summary"]:
        raise ValueError("준비 후 dataset_summary가 변경되었습니다.")
    _, metadata = checked_catalog(data_root)
    if metadata["metadata_sha256"] != dataset["metadata"]["metadata_sha256"]:
        raise ValueError("준비 후 공식 metadata가 변경되었습니다.")
    cache = run_dir / "trainval_inputs.npz"
    if sha256_file(cache) != dataset["cache_sha256"]:
        raise ValueError("학습 cache 해시가 준비 기록과 다릅니다.")
    return cache, preprocessing, dataset


def run_training(data_root, code_root, config=None, prepare_only=False, resume_run=None):
    code_root = Path(code_root).resolve()
    cfg = dict(DEFAULT_TRAINING, **(config or {}))
    if cfg["device"] != "cpu":
        raise ValueError("이 재현 실행은 기존 CPU 환경을 사용합니다.")
    if not cfg["seeds"] or cfg["max_epochs"] < 1 or cfg["patience"] < 1:
        raise ValueError("유효한 seeds/max_epochs/patience가 필요합니다.")
    if cfg["threshold_rule"] != THRESHOLD_RULE:
        raise ValueError("지원하지 않는 threshold 선택 규칙입니다.")
    if resume_run:
        run_dir = Path(resume_run).resolve()
        if run_dir.parent != (code_root / "outputs").resolve():
            raise ValueError("재개 경로는 이 코드 버전의 outputs 아래여야 합니다.")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] not in {"prepared", "failed"}:
            raise ValueError("prepared/failed 실행만 재개할 수 있습니다.")
        cfg = manifest["training_config"]
        cache, preprocessing, dataset = verify_prepared_run(run_dir, code_root, data_root, manifest)
    else:
        run_id = "b0_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        run_dir = code_root / "outputs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {"run_id": run_id, "status": "preparing", "started_utc": utc_now(),
                    "code_version": CODE_VERSION, "model_variant": "B0", "test_locked": True,
                    "model_name": "ReviewFusionCNN", "architecture_version": ARCHITECTURE_VERSION,
                    "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                    "data_root": str(Path(data_root).resolve()), "training_config": cfg,
                    "environment": environment_record(),
                    "code_sha256": source_hashes(code_root),
                    "architecture_note": "Independent local CNN: strided/residual depthwise-dilated encoders, GroupNorm, mean/max pooling, q=1 masked gate",
                    "implementation_origin": "independently_authored_from_project_contract; no teammate source copied"}
        write_json(run_dir / "manifest.json", manifest)
        print(f"RUN_DIR={run_dir}", flush=True)
        try:
            cache, preprocessing, dataset = prepare_training_data(data_root, run_dir)
        except Exception as exc:
            manifest.update(status="failed", error=repr(exc), failed_utc=utc_now())
            write_json(run_dir / "manifest.json", manifest)
            raise
        manifest.update(status="prepared", dataset_summary=dataset, preprocessing=preprocessing)
        write_json(run_dir / "manifest.json", manifest)
    torch.set_num_threads(int(cfg["threads"]))
    if prepare_only:
        return run_dir
    manifest["status"] = "training"
    write_json(run_dir / "manifest.json", manifest)
    try:
        with np.load(cache, allow_pickle=False) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
        if not set(np.unique(arrays["split"])).issubset({"train", "val"}):
            raise ValueError("Test 자료가 학습 cache에 있습니다.")
        reports, histories = [], {}
        for seed in cfg["seeds"]:
            report, history = train_one(int(seed), arrays, cfg, preprocessing, run_dir)
            reports.append(report)
            histories[int(seed)] = history
        selected = max(reports, key=lambda row: row["auprc"])
        aggregate = {}
        for metric in ("auprc", "auroc"):
            values = [report[metric] for report in reports]
            aggregate[metric] = {"mean": float(np.mean(values)),
                                 "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
        manifest.update(status="complete", completed_utc=utc_now(), reports=reports,
                        aggregate_validation=aggregate, selected_seed=selected["seed"],
                        selected_checkpoint=selected["checkpoint"],
                        checkpoint_sha256=selected["checkpoint_sha256"],
                        threshold=selected["at_val_threshold"]["threshold"],
                        deployment_selection="maximum validation AUPRC among specified seeds",
                        quality_mode="constant_control", test_evaluated=False)
        render_curves(run_dir, histories)
        write_json(run_dir / "manifest.json", manifest)
        print(f"COMPLETE {run_dir}", flush=True)
        return run_dir
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc), failed_utc=utc_now())
        write_json(run_dir / "manifest.json", manifest)
        raise
