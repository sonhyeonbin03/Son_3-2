"""Read-only extensions: contract failures, exact masks and meaningful toy effects.

Toy models below test arithmetic and policy, never report clinical performance.
No optimizer, training call, official test waveform or original-file write is used.
"""
from collections import OrderedDict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vt_review.binding import (APP_VERSION, CORE_FILES, REQUIRED_FIELDS, ModelBindingError, open_bound_runtime,
                               preprocessing_hash, validate_binding)
from vt_review.data import CHANNELS, DEFAULT_PREPROCESS, sha256_file
from vt_review.extension_snapshot import snapshot_hash, tensor_hash
from vt_review.metadata import DataContractError
from vt_review.model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,
                             THRESHOLD_RULE, ReviewFusionCNN)
from vt_review.occlusion import (OcclusionConfig, interval_starts, predict_fixed,
                                replace_interval, temporal_occlusion)
from vt_review.review_service import ReviewService
from vt_review.runtime import Runtime


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


class SignedToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.tensor([1.0, -1.0, 0.3]))

    def forward(self, x, mask, quality):
        active = mask.bool()
        selected = torch.where(active[:, :, None], x, torch.zeros_like(x))
        logit = (selected.mean(-1) * self.coefficients * quality).sum(-1)
        weights = mask / mask.sum(-1, keepdim=True).clamp_min(1)
        return logit, weights


def make_service(tmp_path, natural=(1, 1, 1), model=None):
    model = model or SignedToy()
    model.eval()
    pre = np.zeros((3, 2500), dtype=np.float32)
    pre[0, :250] = 2
    pre[1, :250] = 1
    pre[2] = np.sin(np.arange(2500) / 35).astype(np.float32)
    pre[~np.asarray(natural, bool)] = 0
    event = {"record": "r", "event": "e", "split": "train", "raw": pre.copy(), "pre": pre,
             "mask": np.asarray(natural, bool), "channel_names": list(CHANNELS),
             "fs": 250, "time": np.arange(2500) / 250 + 290, "window_seconds": [290, 300],
             "technical_flags": [], "units": ["mV", "mV", "NU"], "original_units": ["mV", "mV", "NU"],
             "input_sha256": tensor_hash(pre), "source_hashes": {}, "preprocessing_fitted": True}
    runtime = Runtime.__new__(Runtime)
    runtime._lookup = {("r", "e"): {"record": "r", "event": "e", "split": "train"},
                       ("test", "locked"): {"record": "test", "event": "locked", "split": "test"}}
    runtime._rows = list(runtime._lookup.values())
    runtime._model = model
    runtime._threshold = 0.5
    runtime._model_info = {"status": "trained", "checkpoint_hash": "a" * 64,
                           "preprocessing_hash": "b" * 64}
    runtime.load_event = lambda record, event_id: deepcopy(event)
    service = ReviewService.__new__(ReviewService)
    service._runtime = runtime
    service.code_root = Path(__file__).resolve().parents[1]
    service.data_root = tmp_path
    service.binding = SimpleNamespace(configuration={"training_code_version": "1.2.0"},
                                      provenance={"checkpoint_hash": "a" * 64,
                                                  "preprocessing_hash": "b" * 64,
                                                  "app_version": APP_VERSION})
    service._explanations = OrderedDict()
    service._lock = RLock()
    return service, event


@pytest.fixture
def binding_files(tmp_path):
    code_root = Path(__file__).resolve().parents[1]
    run = tmp_path / "original_run"
    run.mkdir()
    data_root = tmp_path / "data"
    data_root.mkdir()
    for filename in ("event_labels.csv", "benchmark_data_split.csv"):
        (data_root / filename).write_text("kept official metadata", encoding="utf-8")
    (run / "model.pt").write_bytes(b"weights are not trained or deserialized in these unit tests")
    pre = deepcopy(DEFAULT_PREPROCESS)
    (run / "preprocessing.json").write_text(json.dumps(pre), encoding="utf-8")
    manifest = {"run_id": "original_run", "status": "complete", "model_variant": "B0", "test_locked": True,
                "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                "selected_checkpoint": "model.pt", "checkpoint_sha256": sha256_file(run / "model.pt"),
                "preprocessing": pre, "threshold": 0.5,
                "code_sha256": {"vt_review\\" + name: sha256_file(code_root / "vt_review" / name) for name in CORE_FILES},
                "dataset_summary": {"metadata": {"metadata_sha256": {
                    name: sha256_file(data_root / name) for name in ("event_labels.csv", "benchmark_data_split.csv")}}}}
    manifest_path = run / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = {"schema_version": 1, "app_version": APP_VERSION, "model_run_dir": "original_run", "run_id": "original_run",
              "checkpoint_name": "model.pt", "checkpoint_sha256": manifest["checkpoint_sha256"],
              "manifest_sha256": sha256_file(manifest_path), "training_code_version": CODE_VERSION,
              "architecture_version": ARCHITECTURE_VERSION, "decision_rule_version": DECISION_RULE_VERSION,
              "threshold_rule": THRESHOLD_RULE, "preprocessing_hash": preprocessing_hash(pre),
              "preprocessing_file_sha256": sha256_file(run / "preprocessing.json"), "threshold": 0.5,
              "weights_copied": False, "training_authorized_in_this_release": False}
    path = tmp_path / "binding.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return SimpleNamespace(root=tmp_path, code_root=code_root, data_root=data_root, run=run,
                           config=config, manifest=manifest, path=path)


def validate_files(files):
    return validate_binding(files.path, code_root=files.code_root, data_root=files.data_root, workspace_root=files.root)


def test_binding_explicit_run_never_selects_latest(binding_files):
    files = binding_files
    info = {"status": "trained", "checkpoint_hash": files.config["checkpoint_sha256"],
            "preprocessing_hash": files.config["preprocessing_hash"], "code_version": CODE_VERSION,
            "architecture_version": ARCHITECTURE_VERSION, "decision_rule_version": DECISION_RULE_VERSION,
            "threshold_rule": THRESHOLD_RULE, "run_id": "original_run", "threshold": 0.5}
    with patch("vt_review.runtime.latest_manifest", side_effect=AssertionError("latest fallback forbidden")), \
         patch("vt_review.runtime.Runtime", return_value=SimpleNamespace(model_info=info)) as constructor:
        _, binding = open_bound_runtime(files.path, code_root=files.code_root, data_root=files.data_root,
                                        workspace_root=files.root)
    assert constructor.call_args.kwargs["run_dir"] == files.run
    assert binding.provenance["training_code_version"] == "1.2.0"
    assert binding.provenance["app_version"] == "1.3.0"
    assert binding.provenance["weights_copied"] is False


@pytest.mark.parametrize("target", ["manifest.json", "model.pt", "preprocessing.json"])
def test_tampered_artifact_is_rejected_without_runtime_or_fallback(binding_files, target):
    files = binding_files
    with (files.run / target).open("ab") as writer:
        writer.write(b" changed")
    with patch("vt_review.runtime.Runtime") as runtime, patch("vt_review.runtime.latest_manifest") as latest:
        with pytest.raises(ModelBindingError):
            open_bound_runtime(files.path, code_root=files.code_root, data_root=files.data_root, workspace_root=files.root)
    runtime.assert_not_called()
    latest.assert_not_called()


@pytest.mark.parametrize("field,value", [("schema_version", True), ("training_code_version", "1.3.0"),
                                          ("decision_rule_version", "old-point"), ("preprocessing_hash", "0" * 64),
                                          ("model_run_dir", "../outside"), ("run_id", "different")])
def test_binding_contract_changes_fail(binding_files, field, value):
    files = binding_files
    files.config[field] = value
    files.path.write_text(json.dumps(files.config), encoding="utf-8")
    with pytest.raises(ModelBindingError):
        validate_files(files)


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_required_binding_field_is_rejected(binding_files, field):
    files = binding_files
    del files.config[field]
    files.path.write_text(json.dumps(files.config), encoding="utf-8")
    with pytest.raises(ModelBindingError, match="필수"):
        validate_files(files)


def test_official_metadata_change_and_core_hash_mismatch_fail(binding_files):
    files = binding_files
    (files.data_root / "event_labels.csv").write_bytes(b"changed label")
    with pytest.raises(ModelBindingError, match="메타데이터"):
        validate_files(files)
    (files.data_root / "event_labels.csv").write_text("kept official metadata", encoding="utf-8")
    files.manifest["code_sha256"]["vt_review\\model.py"] = "0" * 64
    (files.run / "manifest.json").write_text(json.dumps(files.manifest), encoding="utf-8")
    files.config["manifest_sha256"] = sha256_file(files.run / "manifest.json")
    files.path.write_text(json.dumps(files.config), encoding="utf-8")
    with pytest.raises(ModelBindingError, match="코어"):
        validate_files(files)


@pytest.mark.parametrize("natural", list(__import__("itertools").product((0, 1), repeat=3)))
def test_all_unique_natural_subsets_reuse_runtime_and_preserve_inputs(tmp_path, natural):
    service, source = make_service(tmp_path, natural)
    before = deepcopy(source)
    result = service.compare_combinations("r", "e")
    assert len(result["rows"]) == 2 ** sum(natural)
    assert len({row["key"] for row in result["rows"]}) == len(result["rows"])
    assert result["scorable_combinations"] == (2 ** sum(natural[:2]) - 1) * 2 ** natural[2]
    assert result["rows"][0]["is_base"]
    for row in result["rows"]:
        direct = service.analyze_event("r", "e", row["excluded"])
        assert row["score"] == direct["score"]
        assert row["state"] == direct["state"]
        assert not np.any(np.asarray(row["mask"]) & ~np.asarray(natural, bool))
        assert row["naturally_missing"] == [name for i, name in enumerate(CHANNELS) if not natural[i]]
        if not any(row["mask"][:2]):
            assert row["state"] == "defer" and row["score"] is None
    assert np.array_equal(source["raw"], before["raw"])
    assert np.array_equal(source["pre"], before["pre"])
    assert np.array_equal(source["mask"], before["mask"])
    json.dumps(result, allow_nan=False)


def test_official_test_access_is_rejected_before_event_loader(tmp_path):
    service, _ = make_service(tmp_path)
    with patch.object(service._runtime, "load_event", side_effect=AssertionError("waveform accessed")):
        for operation in (service.analyze_event, service.compare_combinations, service.explain_event):
            with pytest.raises(DataContractError, match="Test|test"):
                operation("test", "locked")


def test_occlusion_signed_effects_have_known_direction_and_exact_boundaries(tmp_path):
    service, source = make_service(tmp_path)
    state_before = deepcopy(service._runtime._model.state_dict())
    pre_before = source["pre"].copy()
    base_before = service.analyze_event("r", "e")
    result = service.explain_event("r", "e")
    assert result["status"] == "complete"
    assert result["perturbation_count"] == 3 * 19
    assert min(item["start_seconds"] for item in result["intervals"]) == -10
    assert max(item["end_seconds"] for item in result["intervals"]) == 0
    first = {item["channel"]: item for item in result["intervals"] if item["start_sample"] == 0}
    assert first["II"]["delta_score"] > 0 and first["V"]["delta_score"] < 0
    assert first["II"]["delta_logit"] > 0 and first["V"]["delta_logit"] < 0
    assert np.array_equal(source["pre"], pre_before)
    assert service.analyze_event("r", "e")["score"] == base_before["score"]
    assert service._runtime._model.training is False
    assert all(value.grad is None for value in service._runtime._model.parameters())
    assert all(torch.equal(value, service._runtime._model.state_dict()[name]) for name, value in state_before.items())
    assert all(len(item["values"]) == 2500 for item in result["channel_maps"])
    json.dumps(result, allow_nan=False)


def test_missing_excluded_and_deferred_have_no_heatmap(tmp_path):
    service, _ = make_service(tmp_path, (1, 0, 1))
    result = service.explain_event("r", "e", excluded=["PLETH"])
    assert [item["status"] for item in result["channel_maps"]] == ["available", "missing", "excluded"]
    assert result["channel_maps"][1]["values"] is None and result["channel_maps"][2]["values"] is None
    deferred = service.explain_event("r", "e", excluded=["II"])
    assert deferred["status"] == "unavailable" and deferred["intervals"] == []
    assert all(item["values"] is None for item in deferred["channel_maps"])


def test_explanation_cache_is_copied_and_key_covers_real_conditions(tmp_path):
    service, _ = make_service(tmp_path)
    first = service.explain_event("r", "e")
    cached = service.explain_event("r", "e")
    assert cached["cached"] and cached["cache_key"] == first["cache_key"]
    cached["channel_maps"][0]["values"][0] = 999
    assert service.explain_event("r", "e")["channel_maps"][0]["values"][0] != 999
    variations = [dict(baseline="linear"), dict(baseline="channel_median"), dict(target="logit"),
                  dict(window_seconds=2), dict(stride_seconds=0.2), dict(batch_size=1)]
    keys = {first["cache_key"]}
    for config in variations:
        changed = service.explain_event("r", "e", config=config)
        assert changed["status"] == "complete"
        keys.add(changed["cache_key"])
    keys.add(service.explain_event("r", "e", excluded=["V"])["cache_key"])
    assert len(keys) == len(variations) + 2
    provenance = first["provenance"]
    for key, value in [("quality_inputs", [0.9, 1, 1]), ("checkpoint_hash", "c" * 64),
                       ("input_sha256", "d" * 64), ("preprocessing_hash", "e" * 64)]:
        alternative = deepcopy(provenance)
        alternative[key] = value
        assert snapshot_hash({"provenance": alternative, "config": first["config"]}) != first["cache_key"]


def test_baselines_and_window_sensitivity_are_not_identical_by_construction(tmp_path):
    service, source = make_service(tmp_path)
    source["pre"][0] += 3
    source["input_sha256"] = tensor_hash(source["pre"])
    zero = service.explain_event("r", "e")
    median = service.explain_event("r", "e", config={"baseline": "channel_median"})
    alternate_window = service.explain_event("r", "e", config={"window_seconds": 2, "stride_seconds": 1})
    assert zero["intervals"][0]["delta_score"] != median["intervals"][0]["delta_score"]
    assert len(alternate_window["intervals"]) != len(zero["intervals"])
    assert zero["config"]["refilter_or_renormalize"] is False


def test_tiny_score_difference_that_changes_state_is_strict_failure(tmp_path):
    service, _ = make_service(tmp_path)
    base = service.analyze_event("r", "e")
    service._runtime._threshold = base["score"]
    real = temporal_occlusion
    def changed(*args, **kwargs):
        result = real(*args, **kwargs)
        result["base_score"] = float(np.nextafter(base["score"], -np.inf))
        return result
    with patch("vt_review.review_service.temporal_occlusion", side_effect=changed):
        result = service.explain_event("r", "e")
    assert result["status"] == "failed"
    assert result["intervals"] == [] and all(row["values"] is None for row in result["channel_maps"])
    assert not service._explanations


def test_source_replacement_is_explicit_failure_not_stale_acceptance(tmp_path):
    service, source = make_service(tmp_path)
    path = tmp_path / "waveform.dat"
    path.write_bytes(b"original")
    source["source_hashes"] = {"waveform.dat": sha256_file(path)}
    service.explain_event("r", "e")
    path.write_bytes(b"replacement")
    with pytest.raises(DataContractError, match="원본"):
        service.explain_event("r", "e")


def test_linear_baseline_edges_and_partial_final_window():
    signal = np.arange(4, dtype=np.float32)
    assert np.array_equal(replace_interval(signal, 1, 3, "linear"), [1, 2])
    assert np.array_equal(replace_interval(signal, 0, 2, "linear"), [2, 2])
    assert np.array_equal(replace_interval(signal, 2, 4, "linear"), [1, 1])
    assert np.array_equal(replace_interval(signal, 0, 4, "linear"), [1.5] * 4)
    config = OcclusionConfig.parse({"window_seconds": 1.2, "stride_seconds": 0.5})
    assert interval_starts(config)[-1] + config.window_samples == 2500


@pytest.mark.parametrize("config", [{"stride_seconds": 0.25}, {"window_seconds": 11}, {"stride_seconds": 2},
                                      {"window_seconds": 0}, {"batch_size": True}, {"baseline": "unknown"}])
def test_invalid_occlusion_configs_fail(config):
    with pytest.raises(ValueError):
        OcclusionConfig.parse(config)


def test_real_architecture_single_vs_batch_scores_and_states_are_compared(tmp_path):
    torch.manual_seed(2026)
    model = ReviewFusionCNN().eval()
    random = np.random.default_rng(2026)
    x = random.normal(size=(8, 3, 2500)).astype(np.float32)
    mask, quality = [1, 1, 1], [1, 1, 1]
    _, batched = predict_fixed(model, x, mask, quality)
    singles = np.asarray([predict_fixed(model, sample, mask, quality)[1][0] for sample in x])
    assert np.allclose(singles, batched, atol=1e-5, rtol=0)
    threshold = float(np.median(singles))
    assert np.array_equal(singles >= threshold, batched >= threshold)
    model.train()
    with pytest.raises(ValueError, match="eval"):
        temporal_occlusion(model, x[0], mask, quality)


def test_evidence_runner_preserves_model_and_reports_failed_cases(tmp_path):
    from vt_review.verify_extensions import collect_evidence
    service, _ = make_service(tmp_path)
    report = collect_evidence(service, [{"record": "r", "event": "e", "reason": "arithmetic_fixture"}],
                              tmp_path / "valid_evidence")
    assert report["status"] == "passed", report["failures"]
    assert report["test_waveforms_read"] == 0 and report["training_performed"] is False
    assert report["model_hash_before"] == report["model_hash_after"]
    assert (tmp_path / "valid_evidence/report.json").is_file()
    failed = collect_evidence(service, [{"record": "test", "event": "locked", "reason": "must_fail"}],
                              tmp_path / "failed_evidence")
    assert failed["status"] == "failed" and len(failed["failures"]) == 1
    assert failed["waveform_accesses"] == []


def make_validation_alignment_fixture(tmp_path):
    import pandas as pd
    rows, results = [], {}
    for index in range(495):
        event = f"e{index:03d}"
        score = None if index < 3 else 0.2 if index % 2 else 0.8
        state = "defer" if score is None else "alarm_support" if score >= 0.65 else "suspected_false_alarm"
        mask = [False, False, True] if score is None else [True, True, True]
        rows.append({"record": "r", "event": event, "score": score, "state": state,
                     **{"a_" + name: int(mask[i]) for i, name in enumerate(CHANNELS)}})
        results[event] = {"record": "r", "event": event, "split": "val", "score": score, "state": state,
                          "original_mask": mask, "input_sha256": "c" * 64, "source_hashes": {},
                          "checkpoint_hash": "a" * 64, "preprocessing_hash": "b" * 64}
    path = tmp_path / "validation_predictions_seed2027.csv"
    def save():
        with path.open("w", encoding="utf-8", newline="") as writer:
            output = csv.DictWriter(writer, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)
    save()
    catalog = pd.DataFrame([{"record": "r", "event": event, "split": "val"} for event in results])
    service = SimpleNamespace(binding=SimpleNamespace(run_dir=tmp_path),
                              model_info={"seed": 2027, "checkpoint_hash": "a" * 64, "preprocessing_hash": "b" * 64},
                              catalog=lambda split: catalog,
                              analyze_event=lambda record, event: deepcopy(results[event]))
    return service, rows, results, save


def test_full_495_validation_alignment_and_coverage(tmp_path):
    from vt_review.verify_extensions import compare_validation_all
    service, _, _, _ = make_validation_alignment_fixture(tmp_path)
    result = compare_validation_all(service, tmp_path)
    assert result["status"] == "passed" and result["compared_keys"] == 495
    assert result["runtime_scorable"] == 492 and result["runtime_deferred"] == 3
    assert result["coverage_equal"] and result["maximum_absolute_score_difference"] == 0


@pytest.mark.parametrize("mutation", ["tiny_state_flip", "duplicate_key", "nonfinite_saved_score"])
def test_full_validation_mismatches_are_not_hidden_by_tolerance(tmp_path, mutation):
    from vt_review.verify_extensions import compare_validation_all
    service, rows, results, save = make_validation_alignment_fixture(tmp_path)
    if mutation == "tiny_state_flip":
        results["e003"].update(score=0.20000005, state="alarm_support")
    elif mutation == "duplicate_key":
        rows[-1]["event"] = rows[-2]["event"]
    else:
        rows[3]["score"] = "nan"
    save()
    result = compare_validation_all(service, tmp_path)
    assert result["status"] == "failed" and result["failures"]
    if mutation == "tiny_state_flip":
        assert result["maximum_absolute_score_difference"] < 1e-5
        assert any("state differs" in failure.get("issues", "") for failure in result["failures"])


def test_nonconstant_quality_cannot_be_mislabeled_as_b0_occlusion(tmp_path):
    service, source = make_service(tmp_path)
    with pytest.raises(ValueError, match="q=1"):
        temporal_occlusion(service._runtime._model, source["pre"], [1, 1, 1], [0.5, 1, 1])
