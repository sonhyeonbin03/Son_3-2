"""입력 경계·공식 split 잠금·mask 격리·실제 학습 저장/로딩 검증."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vt_review.data import (DEFAULT_PREPROCESS, fit_train_norm, read_event,
                            filter_event, normalize_filtered, prepare_training_data, sha256_file)
from vt_review.metadata import DataContractError
from vt_review.model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,
                             THRESHOLD_RULE, ReviewFusionCNN,
                             channel_dropout)
from vt_review.runtime import Runtime
from vt_review.training import (DEFAULT_TRAINING, metrics_at_threshold, source_hashes,
                               train_one, validation_metrics, verify_prepared_run)


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def fake_wfdb(names, signals, units):
    header = SimpleNamespace(fs=250, sig_len=76250, sig_name=names, file_name=["event.dat"] * len(names))
    calls = []
    def rdrecord(stem, **kwargs):
        calls.append(kwargs)
        indices = kwargs["channels"]
        return SimpleNamespace(p_signal=np.asarray(signals)[indices].T,
                               units=[units[index] for index in indices])
    return SimpleNamespace(rdheader=lambda _: header, rdrecord=rdrecord), calls


def test_read_window_fixed_channels_units_and_no_postalarm(tmp_path):
    t = np.arange(2500) / 250
    waves = np.stack([1000 * np.sin(t * 8), np.cos(t * 12), np.sin(t * 5)])
    wfdb, calls = fake_wfdb(["II", "V", "PLETH"], waves, ["uV", "mV", "NU"])
    with patch.dict("sys.modules", {"wfdb": wfdb}):
        event = read_event(tmp_path, {"record": "r", "event": "e", "split": "train"})
    assert calls[0]["sampfrom"] == 72500
    assert calls[0]["sampto"] == 75000
    assert event["raw"].shape == (3, 2500)
    assert np.allclose(event["raw"][0], np.sin(t * 8))
    assert event["units"] == ["mV", "mV", "NU"]
    assert event["mask"].tolist() == [True, True, True]


def test_runtime_source_hashes_cover_actual_header_and_dat(tmp_path):
    folder = tmp_path / "annotated_waveforms/r"
    folder.mkdir(parents=True)
    header_path = folder / "e.hea"
    data_path = folder / "event.dat"
    header_path.write_bytes(b"preserved header")
    data_path.write_bytes(b"preserved waveform")
    t = np.arange(2500) / 250
    wfdb, _ = fake_wfdb(["II", "V", "PLETH"], np.stack([np.sin(t), np.cos(t), np.sin(2*t)]),
                        ["mV", "mV", "NU"])
    with patch.dict("sys.modules", {"wfdb": wfdb}):
        event = read_event(tmp_path, {"record": "r", "event": "e", "split": "val"},
                           include_source_hashes=True)
    assert event["source_hashes"] == {
        "annotated_waveforms/r/e.hea": sha256_file(header_path),
        "annotated_waveforms/r/event.dat": sha256_file(data_path)}
    assert len(event["input_sha256"]) == 64


def test_missing_ii_is_not_replaced_with_iii(tmp_path):
    t = np.arange(2500) / 250
    waves = np.stack([np.sin(t), np.cos(t), np.ones_like(t)])
    wfdb, _ = fake_wfdb(["III", "V", "PLETH"], waves, ["mV", "mV", "NU"])
    with patch.dict("sys.modules", {"wfdb": wfdb}):
        event = read_event(tmp_path, {"record": "r", "event": "e", "split": "val"})
    assert np.isnan(event["raw"][0]).all()
    assert event["mask"].tolist() == [False, True, False]
    assert event["original_units"][0] == ""
    assert event["technical_flags"][0]["source_unit"] == ""
    assert event["technical_flags"][0]["header_present"] is False


def test_native_unit_inventory_uses_header_presence_and_separate_missing_counts(tmp_path):
    t = np.arange(2500) / 250
    rows = [{"record": "r", "event": str(i), "split": "train" if i < 2 else "val", "target": i % 2} for i in range(3)]
    masks = ([1, 0, 1], [1, 1, 0], [1, 1, 1])
    events = {}
    for row, mask in zip(rows, masks):
        raw = np.stack([np.sin(12*t), np.cos(10*t), np.sin(6*t)])
        raw[~np.asarray(mask, bool)] = np.nan
        events[row["event"]] = {"raw": raw, "mask": np.asarray(mask, bool),
            "original_units": ["mV", "mV", "NU"],
            "technical_flags": [{"header_present": bool(present)} for present in mask]}
    # Even legacy placeholder units in absent slots must not enter the inventory.
    with patch("vt_review.data.checked_catalog", return_value=(rows, {})), \
         patch("vt_review.data.read_event", side_effect=lambda root, row, cfg: events[row["event"]]):
        _, _, summary = prepare_training_data(tmp_path, tmp_path)
    assert summary["source_units_trainval"] == {"II:mV": 3, "V:mV": 2, "PLETH:NU": 2}
    assert summary["missing_header_counts_trainval"] == {"II": 0, "V": 1, "PLETH": 1}
    assert summary["observed_header_counts_trainval"] == {"II": 3, "V": 2, "PLETH": 2}
    assert summary["source_unit_count_basis"] == "header_present_only"


def test_native_unit_metadata_change_keeps_numeric_features_and_norm(tmp_path):
    t = np.arange(2500) / 250
    wfdb, _ = fake_wfdb(["II", "aVR", "PLETH"], np.stack([np.sin(12*t), np.cos(10*t), np.sin(6*t)]), ["mV", "mV", "NU"])
    with patch.dict("sys.modules", {"wfdb": wfdb}):
        current = read_event(tmp_path, {"record": "r", "event": "e", "split": "train"})
    legacy_metadata = deepcopy(current)
    legacy_metadata["original_units"][1] = legacy_metadata["units"][1] = "mV"
    legacy_metadata["technical_flags"][1]["source_unit"] = "mV"
    a, mask_a, _ = filter_event(current)
    b, mask_b, _ = filter_event(legacy_metadata)
    assert np.array_equal(a, b) and np.array_equal(mask_a, mask_b)
    # Include one real V channel so both train normalization slots can be fitted.
    supplementary = a.copy()
    supplementary[1] = supplementary[0] * 2
    batches = [np.stack([a, supplementary]), np.stack([b, supplementary])]
    masks = np.stack([mask_a, [1, 1, 1]])
    norms = [fit_train_norm(x, masks, ["train", "train"]) for x in batches]
    assert norms[0] == norms[1]
    for index in range(2):
        cfg = dict(DEFAULT_PREPROCESS, ecg_norm=norms[index])
        assert np.array_equal(normalize_filtered(a, mask_a, cfg), normalize_filtered(b, mask_b, cfg))


def test_nonfinite_and_unknown_units_disable_only_channel(tmp_path):
    t = np.arange(2500) / 250
    waves = np.stack([np.sin(t), np.cos(t), np.sin(t * 2)])
    waves[0, :251] = np.nan
    wfdb, _ = fake_wfdb(["II", "V", "PLETH"], waves, ["mV", "unknown", "NU"])
    with patch.dict("sys.modules", {"wfdb": wfdb}):
        event = read_event(tmp_path, {"record": "r", "event": "e", "split": "val"})
    assert event["mask"].tolist() == [False, False, True]
    assert event["technical_flags"][1]["clinical_validation"] is False


def test_test_split_rejected_before_waveform_io(tmp_path):
    wfdb = SimpleNamespace(rdheader=lambda *_: pytest.fail("test waveform opened"))
    with patch.dict("sys.modules", {"wfdb": wfdb}), pytest.raises(DataContractError, match="Test"):
        read_event(tmp_path, {"record": "r", "event": "e", "split": "test"})


def test_serialized_config_cannot_move_window_past_alarm(tmp_path):
    cfg = deepcopy(DEFAULT_PREPROCESS)
    cfg["alarm_seconds"] = 310
    wfdb = SimpleNamespace(rdheader=lambda *_: pytest.fail("invalid window opened"))
    with patch.dict("sys.modules", {"wfdb": wfdb}), pytest.raises(DataContractError, match="고정 입력"):
        read_event(tmp_path, {"record": "r", "event": "e", "split": "val"}, cfg)


def test_train_normalization_does_not_fit_validation_or_test():
    samples = np.arange(2500, dtype=np.float32)
    signals = np.stack([np.stack([samples, samples * 2, samples]) for _ in range(3)])
    signals[1:] += 1e8
    mask = np.ones((3, 3), bool)
    norm = fit_train_norm(signals, mask, ["train", "val", "test"])
    assert norm["II"]["mean"] == pytest.approx(samples.mean())
    assert norm["II"]["fit_events"] == 1
    assert norm["II"]["fit_split"] == "train"


def test_filter_only_given_window_and_unavailable_stays_zero():
    t = np.arange(2500) / 250
    raw = np.stack([np.sin(12 * t), np.full_like(t, np.nan), np.sin(6 * t)])
    filtered, mask, statuses = filter_event({"raw": raw, "mask": np.array([1, 0, 1], bool)})
    cfg = deepcopy(DEFAULT_PREPROCESS)
    cfg["ecg_norm"] = {"II": {"mean": 0, "std": 1}, "V": {"mean": 0, "std": 1}}
    inputs = normalize_filtered(filtered, mask, cfg)
    assert inputs.shape == (3, 2500)
    assert filtered.dtype == np.float32
    assert np.isfinite(inputs).all()
    assert (inputs[1] == 0).all()
    assert statuses[2] in {"mad", "std_fallback"}


def test_mask_gate_isolation_including_empty_inputs():
    torch.manual_seed(3)
    model = ReviewFusionCNN().eval()
    mask = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
    x = torch.randn(4, 3, 2500)
    changed = torch.where(mask[:, :, None] > 0, x, torch.randn_like(x) * 100)
    with torch.inference_mode():
        logit, gate = model(x, mask)
        other, _ = model(changed, mask)
    assert torch.allclose(logit, other)
    assert torch.isfinite(logit).all() and torch.isfinite(gate).all()
    assert (gate[mask == 0] == 0).all()
    assert torch.allclose(gate.sum(1), torch.tensor([1.0, 1.0, 1.0, 0.0]))


def test_excluded_nonfinite_values_cannot_change_score():
    torch.manual_seed(4)
    model = ReviewFusionCNN().eval()
    x = torch.randn(2, 3, 2500)
    mask = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.float32)
    changed = x.clone()
    changed[~mask.bool()] = float("nan")
    quality = torch.ones_like(mask)
    quality[~mask.bool()] = float("nan")
    with torch.inference_mode():
        expected, expected_gate = model(x, mask)
        actual, actual_gate = model(changed, mask, quality)
    assert torch.allclose(expected, actual)
    assert torch.allclose(expected_gate, actual_gate)


def test_single_case_matches_batch_without_running_statistics():
    torch.manual_seed(9)
    model = ReviewFusionCNN().eval()
    assert not any(isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) for layer in model.modules())
    x = torch.randn(4, 3, 2500)
    x[1] *= 50
    mask = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=torch.float32)
    with torch.inference_mode():
        batched, weights = model(x, mask)
        cases = [model(x[i:i+1], mask[i:i+1]) for i in range(len(x))]
    assert torch.allclose(batched, torch.cat([result[0] for result in cases]), atol=1e-6, rtol=1e-5)
    assert torch.allclose(weights, torch.cat([result[1] for result in cases]), atol=1e-6, rtol=1e-5)


def test_seeded_dropout_preserves_natural_mask_and_ecg():
    natural = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0]] * 100, dtype=torch.float32)
    a = channel_dropout(natural, torch.Generator().manual_seed(7), probability=0.8)
    b = channel_dropout(natural, torch.Generator().manual_seed(7), probability=0.8)
    assert torch.equal(a, b)
    assert bool((a <= natural).all())
    assert bool((a[:, :2].sum(1) >= 1).all())


def synthetic_arrays():
    rng = np.random.default_rng(12)
    n = 20
    mask = np.ones((n, 3), np.float32)
    mask[-1, :2] = 0
    return {"x": rng.normal(size=(n, 3, 2500)).astype(np.float32), "mask": mask,
            "y": np.asarray([0, 1] * 10, np.float32),
            "split": np.asarray(["train"] * 16 + ["val"] * 4),
            "record": np.asarray([f"r{i}" for i in range(n)]),
            "event": np.asarray([f"e{i}" for i in range(n)])}


def test_training_checkpoint_predictions_and_runtime_same_model(tmp_path):
    arrays = synthetic_arrays()
    cfg = dict(DEFAULT_TRAINING, seeds=[2026], max_epochs=2, patience=2, batch_size=8)
    pre = deepcopy(DEFAULT_PREPROCESS)
    pre["ecg_norm"] = {"II": {"mean": 0.0, "std": 1.0}, "V": {"mean": 0.0, "std": 1.0}}
    report, history = train_one(2026, arrays, cfg, pre, tmp_path)
    assert len(history) == 2
    assert report["test_evaluated"] is False
    assert report["val_official_events"] == 4
    assert report["deferred_no_ecg"] == 1
    assert sum(sum(row.values()) for row in report["confusion_2x3"].values()) == 4
    manifest = {"status": "complete", "model_variant": "B0", "run_id": "synthetic_test",
                "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                "selected_checkpoint": report["checkpoint"], "checkpoint_sha256": report["checkpoint_sha256"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [{"record": "r", "event": "e", "split": "val", "target": 1},
            {"record": "test", "event": "locked", "split": "test", "target": 0}]
    with patch("vt_review.runtime.checked_catalog", return_value=(rows, {})):
        runtime = Runtime(tmp_path, run_dir=tmp_path)
    event = {"record": "r", "event": "e", "split": "val", "raw": arrays["x"][16].copy(),
             "pre": arrays["x"][16].copy(), "mask": np.ones(3, bool),
             "technical_flags": [], "channel_names": ["II", "V", "PLETH"]}
    with patch.object(runtime, "_cached_event", return_value=event):
        original = runtime.analyze_event("r", "e")
        changed = runtime.analyze_event("r", "e", excluded=["PLETH"])
        deferred = runtime.analyze_event("r", "e", excluded=["II", "V"])
    assert original["score"] is not None
    assert changed["gate_weights"][2] == 0.0
    assert original["checkpoint_hash"] == changed["checkpoint_hash"] == report["checkpoint_sha256"]
    assert deferred["score"] is None and deferred["state"] == "defer"
    assert runtime.model_info["quality_mode"] == "constant_control"
    with pytest.raises(DataContractError, match="Test"):
        runtime.analyze_event("test", "locked")
    assert runtime.catalog()["split"].tolist() == ["val"]


def test_training_refuses_test_arrays(tmp_path):
    arrays = synthetic_arrays()
    arrays["split"][-1] = "test"
    with pytest.raises(ValueError, match="Test"):
        train_one(2026, arrays, DEFAULT_TRAINING, DEFAULT_PREPROCESS, tmp_path)


def test_checkpoint_tamper_results_in_no_model(tmp_path):
    file = tmp_path / "checkpoint.pt"
    file.write_bytes(b"not a checkpoint")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "status": "complete", "model_variant": "B0", "selected_checkpoint": file.name,
        "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
        "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
        "checkpoint_sha256": "wrong"}), encoding="utf-8")
    rows = [{"record": "r", "event": "e", "split": "val", "target": 1}]
    with patch("vt_review.runtime.checked_catalog", return_value=(rows, {})):
        runtime = Runtime(tmp_path, run_dir=tmp_path)
    assert runtime.model_info["status"] == "load_failed"
    assert "SHA256" in runtime.model_info["error"]


def test_missing_explicit_model_still_allows_catalog(tmp_path):
    rows = [{"record": "r", "event": "e", "split": "val", "target": 1}]
    with patch("vt_review.runtime.checked_catalog", return_value=(rows, {})):
        runtime = Runtime(tmp_path, run_dir=tmp_path / "missing")
    assert runtime.model_info["status"] == "load_failed"
    assert runtime.catalog()["event"].tolist() == ["e"]


@pytest.mark.parametrize("tamper", ["none", "preprocessing", "dataset", "source", "metadata", "data_root"])
def test_prepared_run_refuses_changed_contract(tmp_path, tamper):
    code = tmp_path / "code"
    (code / "vt_review").mkdir(parents=True)
    source = code / "vt_review/example.py"
    source.write_text("version=1", encoding="utf-8")
    run = code / "outputs/prepared"
    run.mkdir(parents=True)
    data_root = tmp_path / "data"
    data_root.mkdir()
    cache = run / "trainval_inputs.npz"
    cache.write_bytes(b"cache immutable")
    pre = {"ecg_norm": {"II": {"mean": 0.0, "std": 1.0}}}
    metadata = {"metadata_sha256": {"event_labels.csv": "original"}}
    dataset = {"cache_sha256": sha256_file(cache), "metadata": metadata}
    manifest = {"data_root": str(data_root), "code_sha256": source_hashes(code),
                "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                "preprocessing": deepcopy(pre), "dataset_summary": deepcopy(dataset)}
    if tamper == "preprocessing":
        pre["ecg_norm"]["II"]["mean"] = 999
    elif tamper == "dataset":
        dataset["cache_sha256"] = "changed"
    elif tamper == "source":
        source.write_text("version=2", encoding="utf-8")
    elif tamper == "metadata":
        metadata = {"metadata_sha256": {"event_labels.csv": "changed"}}
    elif tamper == "data_root":
        manifest["data_root"] = str(tmp_path / "other")
    (run / "preprocessing.json").write_text(json.dumps(pre), encoding="utf-8")
    (run / "dataset_summary.json").write_text(json.dumps(dataset), encoding="utf-8")
    with patch("vt_review.training.checked_catalog", return_value=([], metadata)):
        if tamper == "none":
            actual, _, _ = verify_prepared_run(run, code, data_root, manifest)
            assert actual == cache
        else:
            with pytest.raises(ValueError, match="준비"):
                verify_prepared_run(run, code, data_root, manifest)


@pytest.mark.parametrize("wrong", ["manifest_version", "checkpoint_version", "architecture", "class"])
def test_runtime_refuses_legacy_or_mismatched_architecture(tmp_path, wrong):
    model = ReviewFusionCNN()
    saved = {"state_dict": model.state_dict(), "seed": 2026,
             "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
             "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
             "training_config": {"threshold_rule": THRESHOLD_RULE},
             "model_config": model.architecture_config(), "preprocessing": deepcopy(DEFAULT_PREPROCESS),
             "threshold": 0.5, "quality_mode": "constant_control", "test_locked": True}
    if wrong == "checkpoint_version":
        saved["code_version"] = "1.1.0"
    elif wrong == "architecture":
        saved["architecture_version"] = "legacy"
    elif wrong == "class":
        saved["model_config"]["class"] = "B0SmallFusion"
    checkpoint = tmp_path / "candidate.pt"
    torch.save(saved, checkpoint)
    manifest = {"status": "complete", "model_variant": "B0", "run_id": "wrong_model_fixture",
                "code_version": "1.1.0" if wrong == "manifest_version" else CODE_VERSION,
                "architecture_version": ARCHITECTURE_VERSION, "selected_checkpoint": checkpoint.name,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                "checkpoint_sha256": sha256_file(checkpoint)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [{"record": "r", "event": "e", "split": "val", "target": 1}]
    with patch("vt_review.runtime.checked_catalog", return_value=(rows, {})):
        runtime = Runtime(tmp_path, run_dir=tmp_path)
    assert runtime.model_info["status"] == "load_failed"
    assert runtime._model is None


@pytest.mark.parametrize("scores, labels", [
    ([0.1, 0.4, 0.4, 0.9], [0, 1, 0, 1]),
    ([0.6, 0.1], [0, 1]),
    ([0.0, 0.0], [0, 1]),
    ([0.2, 0.3, 0.7, 0.7, 0.9], [0, 0, 1, 0, 1]),
])
def test_midpoint_threshold_keeps_original_best_f1_partition(scores, labels):
    from sklearn.metrics import precision_recall_curve
    scores = np.asarray(scores, np.float32)
    labels = np.asarray(labels)
    precision, recall, points = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    old_point = float(points[int(np.argmax(f1))])
    result = validation_metrics(labels, scores)
    midpoint = result["at_val_threshold"]["threshold"]
    assert np.array_equal(scores.astype(np.float64) >= old_point, scores.astype(np.float64) >= midpoint)
    assert result["at_val_threshold"]["f1"] == metrics_at_threshold(labels, scores, old_point)["f1"]
    selection = result["threshold_selection"]
    assert selection["upper_score"] == old_point
    assert selection["same_validation_positive_set"] is True
    assert selection["minimum_margin"] >= 0
    assert result["decision_rule_version"] == DECISION_RULE_VERSION


def test_adjacent_float32_scores_compare_midpoint_in_float64():
    lower = np.float32(0.5)
    upper = np.nextafter(lower, np.float32(1.0))
    scores = np.asarray([lower, upper], np.float32)
    report = validation_metrics([0, 1], scores)
    threshold = report["at_val_threshold"]["threshold"]
    assert float(lower) < threshold < float(upper)
    assert report["at_val_threshold"]["fp"] == 0
    assert report["at_val_threshold"]["tp"] == 1
    assert report["threshold_selection"]["minimum_margin"] > 0


def test_runtime_does_not_fall_back_to_old_point_threshold_run(tmp_path):
    checkpoint = tmp_path / "old.pt"
    checkpoint.write_bytes(b"old point threshold checkpoint must not be loaded")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "status": "complete", "model_variant": "B0", "run_id": "old_point_fixture",
        "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
        "selected_checkpoint": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint),
        "threshold_rule": "val_f1_max_ties_lower_threshold"}), encoding="utf-8")
    with patch("vt_review.runtime.checked_catalog", return_value=([{"record": "r", "event": "e", "split": "val", "target": 1}], {})):
        runtime = Runtime(tmp_path, run_dir=tmp_path)
    assert runtime.model_info["status"] == "load_failed"
    assert "threshold 규칙" in runtime.model_info["error"]
