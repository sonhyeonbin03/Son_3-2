"""학습된 1.2 B0의 val 예측과 검토 Runtime을 실제 공통 파형에서 대조한다.

시험 파형은 열지 않는다. 미학습·점수·상태·분모 불일치는 실패로 보고하며
이 도구는 가중치, 전처리, 임계값 또는 원본 데이터를 변경하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
import uuid

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np
import torch

from vt_review.data import CHANNELS, EXPECTED_SPLITS, sha256_file
from vt_review.metadata import waveform_stem
from vt_review.model import ARCHITECTURE_VERSION, CODE_VERSION
from vt_review.runtime import Runtime
from vt_review.training import source_hashes

SCORE_TOLERANCE = 1e-5
EXPECTED_VAL_EVENTS = 495


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return str(value) if isinstance(value, Path) else value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fallback=("check", "message")):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or list(fallback)
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def optional_score(value):
    if value is None or value == "":
        return None
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("Score must be finite or empty")
    return score


def choose_run(code_root, requested=None):
    outputs = (Path(code_root) / "outputs").resolve()
    if requested is not None:
        folder = Path(requested).expanduser().resolve()
        if folder.parent != outputs:
            raise ValueError("학습 실행은 이 코드 버전의 outputs 안에 있어야 합니다.")
        if not (folder / "manifest.json").is_file():
            raise ValueError("지정한 학습 실행 기록이 없습니다. 미학습 상태는 검증 통과가 아닙니다.")
        manifest = read_json(folder / "manifest.json")
    else:
        candidates = []
        for path in outputs.glob("b0_*/manifest.json"):
            try:
                value = read_json(path)
                if (value.get("status") == "complete" and value.get("model_variant") == "B0" and
                        value.get("code_version") == CODE_VERSION and
                        value.get("architecture_version") == ARCHITECTURE_VERSION):
                    candidates.append((value.get("completed_utc", ""), path.parent, value))
            except (OSError, ValueError):
                continue
        if not candidates:
            raise ValueError("완료된 독립 1.2 B0 학습 실행이 없습니다. 미학습 상태는 검증 통과가 아닙니다.")
        _, folder, manifest = max(candidates, key=lambda item: item[0])
    if (manifest.get("status") != "complete" or manifest.get("model_variant") != "B0" or
            manifest.get("code_version") != CODE_VERSION or
            manifest.get("architecture_version") != ARCHITECTURE_VERSION):
        raise ValueError("완료된 독립 1.2 B0 실행만 검증할 수 있습니다.")
    return folder, manifest


def path_identity(value):
    text = str(Path(value).resolve())
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return os.path.normcase(os.path.normpath(text))


@contextmanager
def audit_val_waveform_access(allowed_stems):
    """Public WFDB entry points accept only official val event stems in this check."""
    import wfdb
    allowed = {path_identity(value) for value in allowed_stems}
    ledger = {"rdheader_calls": 0, "rdrecord_calls": 0,
              "forbidden_waveform_attempts": [], "test_waveforms_read": 0}

    def wrap(name):
        original = getattr(wfdb, name)

        def guarded(record_name, *args, **kwargs):
            if kwargs.get("pn_dir") is not None or path_identity(record_name) not in allowed:
                ledger["forbidden_waveform_attempts"].append(str(record_name))
                raise ValueError("Val 이외의 파형 접근을 차단했습니다.")
            ledger[name + "_calls"] += 1
            return original(record_name, *args, **kwargs)
        return guarded

    with patch.object(wfdb, "rdheader", wrap("rdheader")), patch.object(wfdb, "rdrecord", wrap("rdrecord")):
        yield ledger


def compare_prediction(saved, analysis, official_target, expected_checkpoint):
    expected = optional_score(saved["score"])
    actual = optional_score(analysis.get("score"))
    both_scored = expected is not None and actual is not None
    difference = abs(expected - actual) if both_scored else None
    score_match = (expected is None and actual is None) or (both_scored and difference <= SCORE_TOLERANCE)
    expected_mask = [int(saved["a_" + channel]) for channel in CHANNELS]
    mask = np.asarray(analysis.get("mask", [0, 0, 0]), dtype=bool).astype(int).tolist()
    threshold = float(saved["threshold"])
    state_match = saved["state"] == analysis.get("state")
    if any(mask[:2]):
        decision_valid = (actual is not None and 0 <= actual <= 1 and analysis.get("state") ==
                          ("alarm_support" if actual >= threshold else "suspected_false_alarm"))
    else:
        decision_valid = actual is None and analysis.get("state") == "defer"
    hashes = analysis.get("source_hashes", {})
    provenance_ok = (bool(re.fullmatch(r"[a-f0-9]{64}", str(analysis.get("input_sha256", "")))) and
                     any(str(name).endswith(".hea") for name in hashes) and
                     any(str(name).endswith(".dat") for name in hashes) and
                     all(re.fullmatch(r"[a-f0-9]{64}", str(value)) for value in hashes.values()))
    checks = {
        "score_match": bool(score_match), "state_match": state_match,
        "mask_match": expected_mask == mask,
        "label_match": int(saved["official_label"]) == int(official_target),
        "checkpoint_match": analysis.get("checkpoint_hash") == expected_checkpoint,
        "threshold_match": analysis.get("threshold") is not None and abs(float(analysis["threshold"]) - threshold) <= 1e-12,
        "no_load_error": not analysis.get("load_error"), "provenance_valid": bool(provenance_ok),
        "decision_contract": bool(decision_valid),
        "constant_quality_control": (analysis.get("quality_mode") == "constant_control" and
                                     plain(analysis.get("quality_inputs")) == [1.0, 1.0, 1.0]),
    }
    return {
        "record": saved["record"], "event": saved["event"], "split": "val",
        "official_label": int(official_target), "saved_score": expected, "runtime_score": actual,
        "saved_state": saved["state"], "runtime_state": analysis.get("state"),
        "threshold": threshold, "absolute_score_difference": difference,
        "saved_distance_to_threshold": abs(expected - threshold) if expected is not None else None,
        "state_difference_within_score_tolerance": bool(not state_match and score_match),
        "saved_mask": json.dumps(expected_mask), "runtime_mask": json.dumps(mask),
        **checks, "passed": all(checks.values()),
        "input_sha256": analysis.get("input_sha256"),
        "source_hashes": json.dumps(hashes, ensure_ascii=False, sort_keys=True),
        "checkpoint_sha256": analysis.get("checkpoint_hash"),
        "reasons": json.dumps(plain(analysis.get("reasons", [])), ensure_ascii=False),
    }


def representative_checks(runtime, representatives, checkpoint):
    records = []
    for group, key in representatives.items():
        if key is None:
            records.append({"group": group, "available": False, "reason": "해당 가용성 패턴이 val에 없습니다."})
            continue
        record, event = key
        base = runtime.analyze_event(record, event)
        natural = np.asarray(base["original_mask"], bool).copy()
        comparisons = []
        errors = []
        for index in np.flatnonzero(natural):
            excluded = [CHANNELS[index]]
            result = runtime.analyze_event(record, event, excluded=excluded)
            expected_mask = natural.copy()
            expected_mask[index] = False
            conditions = {
                "same_checkpoint": result.get("checkpoint_hash") == checkpoint,
                "unchanged_original_mask": np.array_equal(result.get("original_mask"), natural),
                "correct_excluded_mask": np.array_equal(result.get("mask"), expected_mask),
                "same_input_hash": result.get("input_sha256") == base.get("input_sha256"),
                "same_source_hashes": result.get("source_hashes") == base.get("source_hashes"),
            }
            if expected_mask[:2].any():
                conditions["scored_with_ecg"] = result.get("score") is not None and math.isfinite(float(result["score"]))
                conditions["binary_state_with_ecg"] = result.get("state") in {"alarm_support", "suspected_false_alarm"}
                weights = np.asarray(result.get("gate_weights") or [], dtype=float)
                conditions["masked_gate"] = (weights.shape == (3,) and bool((weights[~expected_mask] == 0).all()) and
                                              abs(float(weights.sum()) - 1) <= 1e-6)
            else:
                conditions["no_ecg_deferred"] = result.get("state") == "defer" and result.get("score") is None and bool(result.get("reasons"))
            comparisons.append({"excluded": excluded, "score": result.get("score"), "state": result.get("state"),
                                "checks": conditions})
            errors.extend(name for name, passed in conditions.items() if not passed)
        no_ecg = runtime.analyze_event(record, event, excluded=list(CHANNELS[:2]))
        if not (no_ecg.get("state") == "defer" and no_ecg.get("score") is None and no_ecg.get("checkpoint_hash") == checkpoint and no_ecg.get("reasons")):
            errors.append("all_ecg_excluded_must_defer")
        replay = runtime.analyze_event(record, event)
        if (not np.array_equal(replay.get("mask"), natural) or
                not np.array_equal(base.get("mask"), natural) or
                optional_score(replay.get("score")) != optional_score(base.get("score"))):
            errors.append("original_analysis_changed_after_exclusion")
        records.append({"group": group, "available": True, "record": record, "event": event,
                        "natural_mask": natural.tolist(), "base_score": base.get("score"),
                        "checkpoint_sha256": checkpoint, "input_sha256": base.get("input_sha256"),
                        "source_hashes": base.get("source_hashes"), "single_exclusions": comparisons,
                        "all_ecg_deferred": no_ecg.get("state") == "defer" and no_ecg.get("score") is None,
                        "errors": errors, "passed": not errors})
    return records


def model_failure_cases(comparisons, limit=5):
    groups = {
        "true_vt_suspected_false": sorted((row for row in comparisons if row["official_label"] == 1 and row["runtime_state"] == "suspected_false_alarm" and row["runtime_score"] is not None),
                                          key=lambda row: row["runtime_score"]),
        "false_alarm_support": sorted((row for row in comparisons if row["official_label"] == 0 and row["runtime_state"] == "alarm_support" and row["runtime_score"] is not None),
                                       key=lambda row: row["runtime_score"], reverse=True),
        "defer": sorted((row for row in comparisons if row["runtime_state"] == "defer"),
                         key=lambda row: (row["record"], row["event"])),
    }
    return [dict(case_type=group, **row) for group, rows in groups.items() for row in rows[:limit]]


def execute(data_root, requested_run=None):
    started = time.perf_counter()
    out = CODE_ROOT / "outputs" / ("trained_verification_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "source": "actual_local_VTaC_1.1_runtime_verification",
              "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
              "expected_validation_events": EXPECTED_VAL_EVENTS, "score_tolerance": SCORE_TOLERANCE,
              "test_waveforms_read": 0, "errors": [], "output_dir": str(out),
              "note": "Validation consistency and diagnostic examples only; no test or clinical-performance claim."}
    comparisons, representative_results, ledger = [], [], {}
    try:
        run, manifest = choose_run(CODE_ROOT, requested_run)
        selected_seed = int(manifest["selected_seed"])
        report.update(training_run_id=manifest["run_id"], training_run_dir=str(run),
                      checkpoint_sha256=manifest["checkpoint_sha256"], selected_seed=selected_seed)
        if not manifest.get("test_locked") or manifest.get("test_evaluated") is not False:
            raise ValueError("학습 실행의 test 잠금 계약이 다릅니다.")
        if manifest.get("code_sha256") != source_hashes(CODE_ROOT):
            raise ValueError("학습 완료 이후 코어 소스가 변경되었습니다.")
        if manifest.get("dataset_summary", {}).get("metadata", {}).get("split_counts") != EXPECTED_SPLITS:
            raise ValueError("공식 데이터 분할에서 학습한 실행이 아닙니다.")
        torch.set_num_threads(int(manifest["training_config"]["threads"]))
        runtime = Runtime(data_root, code_root=CODE_ROOT, run_dir=run)
        info = runtime.model_info
        report["model_info"] = info
        if (info.get("status") != "trained" or info.get("checkpoint_hash") != manifest["checkpoint_sha256"] or
                info.get("architecture_version") != ARCHITECTURE_VERSION or info.get("code_version") != CODE_VERSION or
                info.get("seed") != selected_seed):
            raise ValueError("학습된 Runtime 모델/가중치/구조가 완료 기록과 다릅니다.")
        if float(info["threshold"]) != float(manifest["threshold"]):
            raise ValueError("Runtime 임계값과 완료 manifest의 임계값이 다릅니다.")
        if runtime.data_summary["metadata_sha256"] != manifest["dataset_summary"]["metadata"]["metadata_sha256"]:
            raise ValueError("현재 공식 메타데이터와 학습 당시 메타데이터가 다릅니다.")
        catalog = runtime.catalog("val").to_dict("records")
        if len(catalog) != EXPECTED_VAL_EVENTS:
            raise ValueError("전체 validation 분모가 495건이 아닙니다.")
        prediction_file = run / f"validation_predictions_seed{selected_seed}.csv"
        selected_report_file = run / f"validation_report_seed{selected_seed}.json"
        selected_report = read_json(selected_report_file)
        if selected_report["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("선택한 seed 평가 기록의 checkpoint 해시가 다릅니다.")
        if float(selected_report["at_val_threshold"]["threshold"]) != float(info["threshold"]):
            raise ValueError("선택 seed 평가 기록의 임계값이 다릅니다.")
        with prediction_file.open(encoding="utf-8-sig", newline="") as handle:
            saved_rows = list(csv.DictReader(handle))
        saved = {(row["record"], row["event"]): row for row in saved_rows}
        expected_keys = {(row["record"], row["event"]) for row in catalog}
        if len(saved_rows) != EXPECTED_VAL_EVENTS or len(saved) != len(saved_rows) or set(saved) != expected_keys:
            raise ValueError("저장된 예측의 495개 validation 키가 공식 목록과 1:1로 일치하지 않습니다.")
        if any(row["split"] != "val" for row in saved_rows):
            raise ValueError("validation 예측에 다른 분할이 포함되었습니다.")
        representatives = {"all_three_inputs": None, "ppg_missing": None, "one_ecg_available": None}
        allowed = [waveform_stem(Path(data_root), row) for row in catalog]
        with audit_val_waveform_access(allowed) as ledger:
            for number, row in enumerate(catalog, 1):
                key = row["record"], row["event"]
                analysis = runtime.analyze_event(*key)
                comparison = compare_prediction(saved[key], analysis, row["target"], manifest["checkpoint_sha256"])
                comparisons.append(comparison)
                natural = np.asarray(analysis.get("original_mask", analysis.get("mask")), bool)
                patterns = {"all_three_inputs": bool(natural.all()),
                            "ppg_missing": bool(not natural[2] and natural[:2].any()),
                            "one_ecg_available": int(natural[:2].sum()) == 1}
                for name, matches in patterns.items():
                    if matches and representatives[name] is None:
                        representatives[name] = key
                if number % 50 == 0 or number == len(catalog):
                    print(f"[{number}/{len(catalog)}] val Runtime consistency; mismatches={sum(not item['passed'] for item in comparisons)}", flush=True)
            representative_results = representative_checks(runtime, representatives, manifest["checkpoint_sha256"])
        failed = [row for row in comparisons if not row["passed"]]
        states = Counter(row["runtime_state"] for row in comparisons)
        matrix = {label: {state: 0 for state in ("alarm_support", "suspected_false_alarm", "defer")} for label in ("true", "false")}
        for row in comparisons:
            matrix["true" if row["official_label"] else "false"][row["runtime_state"]] += 1
        score_differences = [row["absolute_score_difference"] for row in comparisons if row["absolute_score_difference"] is not None]
        scorable = sum(row["runtime_score"] is not None for row in comparisons)
        report.update(validation_events=len(comparisons), scorable_events=scorable, deferred_events=states["defer"],
                      result_coverage=scorable / EXPECTED_VAL_EVENTS, comparison_mismatches=len(failed),
                      score_mismatches=sum(not row["score_match"] for row in comparisons),
                      state_mismatches=sum(not row["state_match"] for row in comparisons),
                      state_mismatches_within_score_tolerance=sum(row["state_difference_within_score_tolerance"] for row in comparisons),
                      max_absolute_score_difference=max(score_differences, default=0.0), confusion_2x3=matrix,
                      representative_checks=representative_results, waveform_access=ledger,
                      test_waveforms_read=ledger["test_waveforms_read"],
                      source_sha256={"verification_tool": sha256_file(__file__), "validation_predictions": sha256_file(prediction_file),
                                     "validation_report": sha256_file(selected_report_file), "training_manifest": sha256_file(run / "manifest.json")})
        if failed:
            report["errors"].append("저장된 validation 예측과 Runtime 재계산의 점수/상태/조건 불일치가 있습니다.")
        if (matrix != selected_report["confusion_2x3"] or scorable != selected_report["n_scored"] or
                states["defer"] != selected_report["deferred_no_ecg"] or
                abs(scorable / EXPECTED_VAL_EVENTS - float(selected_report["result_coverage"])) > 1e-12):
            report["errors"].append("Runtime의 전체 분모·결과 제공·보류 또는 2×3 표가 저장된 평가와 다릅니다.")
        if any(item.get("available") and not item.get("passed") for item in representative_results):
            report["errors"].append("동일 모델 입력 제외 또는 원래 입력 보존 검사가 실패했습니다.")
        if ledger["forbidden_waveform_attempts"]:
            report["errors"].append("Val 이외 파형 접근 시도가 차단되었습니다.")
        if sha256_file(info["checkpoint_path"]) != manifest["checkpoint_sha256"]:
            report["errors"].append("검증 도중 가중치 파일이 변경되었습니다.")
        report["status"] = "passed" if not report["errors"] else "failed"
    except Exception as exc:
        report["errors"].append(type(exc).__name__ + ": " + str(exc))
        if ledger:
            report["waveform_access"] = ledger
            report["test_waveforms_read"] = ledger["test_waveforms_read"]
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_csv(out / "validation_runtime_comparison.csv", comparisons)
    write_csv(out / "verification_failures.csv", [row for row in comparisons if not row["passed"]])
    write_csv(out / "model_failure_cases.csv", model_failure_cases(comparisons))
    write_json(out / "report.json", report)
    print("STATUS=" + report["status"], flush=True)
    print("REPORT=" + str(out / "report.json"), flush=True)
    for error in report["errors"]:
        print("ERROR=" + error, flush=True)
    return 0 if report["status"] == "passed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    return execute(args.data_root.expanduser().resolve(), args.run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
