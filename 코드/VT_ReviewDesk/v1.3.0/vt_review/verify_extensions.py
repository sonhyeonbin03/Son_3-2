"""Read-only real-data evidence runner for the bound review extensions.

Run after independent code review, e.g. ``python -m vt_review.verify_extensions``.
This creates a unique evidence folder in this application's outputs. It never
trains, selects thresholds, reads test waveforms, or writes original artifacts.
Sensitivity comparisons are diagnostics, not a clinical explanation validation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
import uuid
from unittest.mock import patch

import numpy as np
import torch

from .binding import find_workspace
from .data import CHANNELS, sha256_file
from .extension_snapshot import json_safe, snapshot_hash, tensor_hash
from .metadata import DataContractError
from .occlusion import predict_fixed, replace_interval
from .review_service import ReviewService


def _write(path, value):
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def choose_cases(service):
    catalog = service.catalog()
    train = catalog[catalog.split == "train"].iloc[0]
    selected = [{"record": str(train["record"]), "event": str(train["event"]), "reason": "first_train"}]
    predictions = service.binding.run_dir / f"validation_predictions_seed{service.model_info['seed']}.csv"
    with predictions.open(encoding="utf-8-sig", newline="") as reader:
        rows = list(csv.DictReader(reader))
    conditions = {
        "val_all_inputs": lambda mask: all(mask),
        "val_missing_ppg": lambda mask: any(mask[:2]) and not mask[2],
        "val_one_ecg": lambda mask: sum(mask[:2]) == 1,
        "val_no_ecg": lambda mask: not any(mask[:2]),
    }
    for reason, condition in conditions.items():
        for row in rows:
            mask = [int(row["a_" + name]) for name in CHANNELS]
            if condition(mask):
                selected.append({"record": row["record"], "event": row["event"], "reason": reason,
                                 "saved_score": float(row["score"]) if row["score"] else None,
                                 "saved_state": row["state"]})
                break
    # One event can satisfy two conditions; preserve the reasons, infer once.
    unique = {}
    for case in selected:
        key = (case["record"], case["event"])
        if key in unique:
            unique[key]["reason"] += ";" + case["reason"]
        else:
            unique[key] = case
    return list(unique.values()), {"path": str(predictions), "sha256": sha256_file(predictions)}


def _model_hash(model):
    return snapshot_hash({name: tensor_hash(value.detach().cpu().numpy()) for name, value in model.state_dict().items()})


def _event_hashes(result):
    return {key: tensor_hash(result[key]) for key in ("raw", "pre", "mask", "original_mask")}


def _random_joint_checks(service, base, seed=20261120):
    random = np.random.default_rng(seed)
    active = np.flatnonzero(base["mask"])
    checks = []
    for index in range(6):
        start = int(random.integers(1, 2100))
        end = start + int(random.integers(80, 401))
        channels = random.choice(active, size=min(len(active), 1 + index % 2), replace=False)
        baseline = "linear" if index % 2 else "channel_median"
        replaced = base["pre"].copy()
        for channel in channels:
            replaced[channel, start:end] = replace_interval(base["pre"][channel], start, end, baseline)
        logits, scores = predict_fixed(service._runtime._model, replaced, base["mask"], base["quality_inputs"])
        checks.append({"selection": "fixed_random_seed_not_attribution_rank", "seed": seed,
                       "channels": [CHANNELS[index] for index in channels], "start_sample": start,
                       "end_sample": end, "baseline": baseline, "replaced_score": float(scores[0]),
                       "replaced_logit": float(logits[0]), "delta_score": base["score"] - float(scores[0])})
    return checks


def compare_validation_all(service, output_dir):
    """Exact official validation-key/coverage/state alignment, not new efficacy."""
    path = service.binding.run_dir / f"validation_predictions_seed{service.model_info['seed']}.csv"
    with path.open(encoding="utf-8-sig", newline="") as reader:
        saved = list(csv.DictReader(reader))
    catalog = service.catalog("val")
    expected_keys = {(str(row["record"]), str(row["event"])) for row in catalog.to_dict("records")}
    failures, by_key = [], {}
    if len(catalog) != 495 or len(expected_keys) != 495:
        failures.append({"error": "official validation catalog must have 495 unique keys", "count": len(catalog)})
    if len(saved) != 495:
        failures.append({"error": "saved validation predictions must have 495 rows", "count": len(saved)})
    for row in saved:
        key = (row["record"], row["event"])
        if key in by_key:
            failures.append({"record": key[0], "event": key[1], "error": "duplicate saved key"})
        by_key[key] = row
    if set(by_key) != expected_keys:
        failures.append({"error": "saved and official validation keys differ",
                         "missing": sorted(expected_keys - set(by_key)), "extra": sorted(set(by_key) - expected_keys)})
    comparisons, maximum = [], 0.0
    actual_scored = actual_deferred = expected_scored = expected_deferred = 0
    for record, event in sorted(expected_keys):
        row = by_key.get((record, event))
        if row is None:
            continue
        issues = []
        result = service.analyze_event(record, event)
        saved_score = float(row["score"]) if row["score"] else None
        saved_state = row["state"]
        expected_scored += saved_score is not None
        expected_deferred += saved_state == "defer"
        actual_scored += result["score"] is not None
        actual_deferred += result["state"] == "defer"
        difference = None
        if (saved_score is None) != (result["score"] is None):
            issues.append("score availability differs")
        elif saved_score is not None:
            if not np.isfinite(saved_score) or not np.isfinite(result["score"]):
                issues.append("nonfinite score")
            else:
                difference = abs(saved_score - result["score"])
                maximum = max(maximum, difference)
                if difference > 1e-5:
                    issues.append("score difference exceeds 1e-5")
        if saved_state != result["state"]:
            issues.append("state differs (never waived by score tolerance)")
        saved_mask = [bool(int(row["a_" + name])) for name in CHANNELS]
        if not np.array_equal(saved_mask, result["original_mask"]):
            issues.append("natural input availability differs")
        if result["record"] != record or result["event"] != event or result.get("split") != "val":
            issues.append("runtime key or split differs")
        if result["checkpoint_hash"] != service.model_info["checkpoint_hash"]:
            issues.append("checkpoint differs")
        if result["preprocessing_hash"] != service.model_info["preprocessing_hash"]:
            issues.append("preprocessing differs")
        comparison = {"record": record, "event": event, "saved_score": saved_score,
                      "runtime_score": result["score"], "absolute_difference": difference,
                      "saved_state": saved_state, "runtime_state": result["state"],
                      "original_mask": "".join(str(int(value)) for value in result["original_mask"]),
                      "input_sha256": result.get("input_sha256"),
                      "source_hashes": json.dumps(result.get("source_hashes", {}), ensure_ascii=False, sort_keys=True),
                      "status": "failed" if issues else "passed", "issues": "; ".join(issues)}
        comparisons.append(comparison)
        if issues:
            failures.append(comparison)
    coverage_equal = (actual_scored, actual_deferred) == (expected_scored, expected_deferred)
    if not coverage_equal:
        failures.append({"error": "scorable/deferred counts differ"})
    fields = ("record", "event", "saved_score", "runtime_score", "absolute_difference", "saved_state",
              "runtime_state", "original_mask", "input_sha256", "source_hashes", "status", "issues")
    for filename, rows in (("validation_all_comparison.csv", comparisons),
                           ("validation_all_failed_rows.csv", [row for row in comparisons if row["status"] == "failed"])):
        with (Path(output_dir) / filename).open("w", encoding="utf-8-sig", newline="") as writer:
            csv_writer = csv.DictWriter(writer, fieldnames=fields)
            csv_writer.writeheader()
            csv_writer.writerows(rows)
    return {"status": "failed" if failures else "passed", "official_events": len(catalog),
            "saved_rows": len(saved), "compared_keys": len(comparisons),
            "runtime_scorable": actual_scored, "runtime_deferred": actual_deferred,
            "saved_scorable": expected_scored, "saved_deferred": expected_deferred,
            "coverage_equal": coverage_equal, "maximum_absolute_score_difference": maximum,
            "failures": failures, "saved_predictions_path": str(path), "saved_predictions_sha256": sha256_file(path),
            "scope": "same frozen B0 baseline alignment on 495 development-validation events; not performance improvement"}


def collect_evidence(service, cases, output_dir, *, validation_all=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    before_weights = _model_hash(service._runtime._model)
    failures, case_reports, accesses = [], [], []
    allowed = {(str(row["record"]), str(row["event"])): str(row["split"])
               for row in service.catalog().to_dict("records")}
    import wfdb
    original_read = wfdb.rdrecord

    def guarded_read(stem, *args, **kwargs):
        path = Path(stem)
        key = (path.parent.name, path.name)
        if key not in allowed or allowed[key] not in {"train", "val"}:
            raise AssertionError("train/val 외 파형 접근을 차단했습니다.")
        if kwargs.get("sampfrom") != 72500 or kwargs.get("sampto") != 75000:
            raise AssertionError("고정 10초 밖의 파형 접근을 차단했습니다.")
        accesses.append({"record": key[0], "event": key[1], "split": allowed[key],
                         "sampfrom": kwargs["sampfrom"], "sampto": kwargs["sampto"]})
        return original_read(stem, *args, **kwargs)

    started = perf_counter()
    with patch.object(wfdb, "rdrecord", side_effect=guarded_read):
        for case_index, case in enumerate(cases):
            name = f"case_{case_index:02d}_{case['record']}_{case['event']}"
            try:
                if (case["record"], case["event"]) not in allowed:
                    raise AssertionError("요청 사례는 공식 train/val 목록에 있어야 합니다.")
                base = service.analyze_event(case["record"], case["event"])
                before = _event_hashes(base)
                combinations = service.compare_combinations(case["record"], case["event"])
                _write(output_dir / (name + "_combinations.json"), combinations)
                assert combinations["base"]["score"] == base["score"]
                assert combinations["base"]["state"] == base["state"]
                original = np.asarray(base["original_mask"], bool)
                assert len(combinations["rows"]) == 2 ** int(original.sum())
                assert len({row["key"] for row in combinations["rows"]}) == len(combinations["rows"])
                for row in combinations["rows"]:
                    direct = service.analyze_event(case["record"], case["event"], row["excluded"])
                    assert row["score"] == direct["score"] and row["state"] == direct["state"]
                    assert not np.any(np.asarray(row["mask"], bool) & ~original)
                    if not any(row["mask"][:2]):
                        assert row["score"] is None and row["state"] == "defer"
                explanation = service.explain_event(case["record"], case["event"])
                _write(output_dir / (name + "_occlusion_zero.json"), explanation)
                if base["state"] == "defer":
                    assert explanation["status"] == "unavailable"
                    assert all(item["values"] is None for item in explanation["channel_maps"])
                else:
                    assert explanation["status"] == "complete", explanation.get("reasons")
                    assert explanation["base_score"] == base["score"]
                    assert explanation["baseline_state"] == base["state"]
                    # Real microbatch results must agree with single-case replacements.
                    single = service.explain_event(case["record"], case["event"], config={"batch_size": 1})
                    assert single["status"] == "complete", single.get("reasons")
                    largest_error = 0.0
                    for batched, separate in zip(explanation["intervals"], single["intervals"]):
                        error = abs(batched["replaced_score"] - separate["replaced_score"])
                        largest_error = max(largest_error, error)
                        assert error <= 1e-5
                        assert ((batched["replaced_score"] >= base["threshold"])
                                == (separate["replaced_score"] >= base["threshold"]))
                    explanation["single_batch_max_score_difference"] = largest_error
                    _write(output_dir / (name + "_occlusion_zero.json"), explanation)
                    alternatives = []
                    for config in ({"baseline": "channel_median"},
                                   {"baseline": "linear", "window_seconds": 2, "stride_seconds": 1}):
                        alternative = service.explain_event(case["record"], case["event"], config=config)
                        assert alternative["status"] == "complete", alternative.get("reasons")
                        alternatives.append(alternative)
                    _write(output_dir / (name + "_sensitivity.json"), {
                        "scope": "baseline/window sensitivity and independently selected joint regions; no causal or clinical claim",
                        "alternative_explanations": alternatives,
                        "random_joint_replacements": _random_joint_checks(service, base)})
                    active_indices = np.flatnonzero(base["mask"])
                    remove = CHANNELS[int(active_indices[-1])]
                    excluded = service.explain_event(case["record"], case["event"], excluded=[remove])
                    assert excluded["channel_maps"][CHANNELS.index(remove)]["values"] is None
                    _write(output_dir / (name + "_excluded.json"), excluded)
                after = service.analyze_event(case["record"], case["event"])
                assert before == _event_hashes(after)
                assert after["score"] == base["score"] and after["state"] == base["state"]
                if "saved_state" in case:
                    assert case["saved_state"] == base["state"]
                    if case["saved_score"] is not None:
                        assert abs(case["saved_score"] - base["score"]) <= 1e-5
                    else:
                        assert base["score"] is None
                case_reports.append({**case, "status": "passed", "score": base["score"], "state": base["state"],
                                     "source_hashes": base.get("source_hashes"), "input_sha256": base.get("input_sha256"),
                                     "original_mask": original.tolist(), "combination_count": len(combinations["rows"]),
                                     "explanation_status": explanation["status"],
                                     "explanation_elapsed_seconds": explanation["elapsed_seconds"],
                                     "single_batch_max_score_difference": explanation.get("single_batch_max_score_difference")})
            except Exception as exc:
                failure = {**case, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                case_reports.append(failure)
        validation_report = None
        if validation_all:
            try:
                validation_report = compare_validation_all(service, output_dir)
                if validation_report["status"] != "passed":
                    failures.append({"error": "full validation alignment failed", "details": validation_report["failures"]})
            except Exception as exc:
                validation_report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                failures.append(validation_report)
        try:
            service.catalog("test")
        except DataContractError:
            test_catalog_blocked = True
        else:
            test_catalog_blocked = False
            failures.append({"error": "test catalog lock failed"})
    after_weights = _model_hash(service._runtime._model)
    if before_weights != after_weights or service._runtime._model.training:
        failures.append({"error": "model weights or eval state changed"})
    report = {"schema_version": 1, "status": "passed" if not failures and cases else "failed",
              "checked_utc": datetime.now(timezone.utc).isoformat(), "model": service.model_info,
              "cases": case_reports, "failures": failures, "elapsed_seconds": perf_counter() - started,
              "validation_all": validation_report,
              "model_hash_before": before_weights, "model_hash_after": after_weights,
              "waveform_accesses": accesses, "test_waveforms_read": sum(row["split"] == "test" for row in accesses),
              "test_catalog_blocked": test_catalog_blocked, "training_performed": False,
              "scope": "implementation/provenance/numerical/sensitivity checks; no new model or clinical performance claim"}
    _write(output_dir / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--case", action="append", default=[], help="train/val record/event, repeatable")
    parser.add_argument("--validation-all", action="store_true", help="strict score/state/key/coverage alignment of all 495 validation events")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 16:
        parser.error("threads must be in 1..16")
    torch.set_num_threads(args.threads)
    code_root = Path(__file__).resolve().parents[1]
    workspace = find_workspace(code_root)
    service = ReviewService(args.data_root or workspace / "데이터셋" / "VTaC" / "1.1", code_root,
                            binding_path=args.binding, workspace_root=workspace)
    evidence_source = None
    if args.case:
        cases = []
        for item in args.case:
            parts = item.split("/")
            if len(parts) != 2 or not all(parts):
                parser.error("case must be record/event")
            cases.append({"record": parts[0], "event": parts[1], "reason": "explicit_trainval_case"})
    else:
        cases, evidence_source = choose_cases(service)
    directory = code_root / "outputs" / ("extensions_verification_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    report = collect_evidence(service, cases, directory, validation_all=args.validation_all)
    if evidence_source:
        report["representative_selection_source"] = evidence_source
        _write(directory / "report.json", report)
    print(json.dumps({"status": report["status"], "report": str(directory / "report.json"),
                      "cases": len(report["cases"]), "failures": len(report["failures"])}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
