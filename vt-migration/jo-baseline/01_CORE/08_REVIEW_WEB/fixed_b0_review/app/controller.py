"""The UI consumes a runtime contract; it never trains models or reads test waveforms."""
import hashlib
import json
from pathlib import Path
import numpy as np
from app.settings import VERSION, CHANNELS


def serializable(item):
    if isinstance(item, np.ndarray):
        return serializable(item.tolist())
    if isinstance(item, np.generic):
        return serializable(item.item())
    if isinstance(item, dict):
        return {str(key): serializable(value) for key, value in item.items()}
    if isinstance(item, (tuple, list)):
        return [serializable(value) for value in item]
    if isinstance(item, float) and not np.isfinite(item):
        return None
    if isinstance(item, Path):
        return str(item)
    return item


def digest(item):
    return hashlib.sha256(json.dumps(serializable(item), sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def context_signature(snapshot):
    ephemeral = {"cached", "elapsed_seconds", "elapsed_ms", "generated_utc", "calculated_utc", "request_utc"}
    def stable(item):
        if isinstance(item, dict):
            return {key: stable(value) for key, value in item.items() if key not in ephemeral}
        if isinstance(item, (list, tuple)):
            return [stable(value) for value in item]
        return item
    return digest(stable(snapshot))


def open_client(settings):
    from vt_review.review_service import ReviewService
    return ReviewService(settings.data_root, settings.code_root, binding_path=settings.binding_path,
                         workspace_root=settings.workspace_root)


def input_stamp(settings, record, event):
    """A newly arrived waveform invalidates a prior missing-file result."""
    stamp = []
    for extension in ("hea", "dat"):
        source = settings.data_root / "annotated_waveforms" / record / f"{event}.{extension}"
        try:
            stats = source.stat()
            stamp.append((extension, stats.st_size, stats.st_mtime_ns))
        except FileNotFoundError:
            stamp.append((extension, None, None))
    return tuple(stamp)


def analyze(client, record, event, excluded):
    try:
        outcome = client.analyze_event(record, event, excluded=list(excluded))
    except Exception as exc:
        outcome = dict(record=record, event=event, raw=None, pre=None, mask=[False]*3,
                       original_mask=[False]*3, score=None, gate_weights=None, state="defer",
                       excluded=list(excluded), reasons=[f"자료를 읽지 못했습니다: {type(exc).__name__}: {exc}"])
    return outcome


def implementation_hashes(settings):
    sources = [path for path in (settings.code_root / "app").rglob("*")
               if path.suffix in {".py", ".mjs", ".js", ".html", ".css"}]
    sources += list((settings.code_root / "vt_review").glob("*.py"))
    binding = Path(settings.binding_path) if settings.binding_path else settings.code_root / "config" / "model_binding.json"
    if binding.is_file():
        sources.append(binding)
    answer = {}
    for source in sources:
        if "tests" in source.parts:
            continue
        try:
            label = "code/" + source.relative_to(settings.code_root).as_posix()
        except ValueError:
            label = "config/model_binding.json"
        answer[label] = hashlib.sha256(source.read_bytes()).hexdigest()
    catalog_source = settings.code_root.parent / "vtac_review" / "development_catalog.py"
    answer["code/vtac_review/development_catalog.py"] = hashlib.sha256(catalog_source.read_bytes()).hexdigest()
    for filename in ("event_labels.csv", "benchmark_data_split.csv", "SHA256SUMS.txt"):
        source = settings.data_root / filename
        if source.is_file():
            answer["metadata/" + filename] = hashlib.sha256(source.read_bytes()).hexdigest()
    return answer


def capture(settings, base, comparison, model, combinations=None, explanation=None, selected_key=None):
    fields = ("state", "score", "reasons", "threshold", "mask", "original_mask", "excluded", "gate_weights",
              "model_status", "checkpoint_hash", "preprocessing_hash", "input_sha256", "source_hashes",
              "quality_mode", "quality_inputs", "technical_flags", "preprocessing_fitted", "units", "original_units")
    keep = lambda result: {key: serializable(result[key]) for key in fields if key in result}
    return {"schema_version": 2, "app_version": VERSION,
            "model_training_code_version": model.get("training_code_version", model.get("code_version")),
            "event": {"record": str(base["record"]), "event": str(base["event"]), "split": base.get("split")},
            "input_contract": {"dataset": "PhysioNet VTaC 1.1", "channel_order": list(CHANNELS), "fs": 250,
                               "window_seconds": [290, 300], "sample_bounds": [72500, 75000], "test_locked": True},
            "model": serializable(model), "base": keep(base), "comparison": keep(comparison),
            "selected_combination": selected_key,
            "combinations": serializable(combinations), "explanation": serializable(explanation),
            "replay_contract": {"source": "stored_record", "model_result_window_seconds": [290, 300],
                                "cursor_is_online_inference": False, "per_frame_python_calls": False,
                                "playback_rendering": "progressive_until_cursor; explicit_paused_full_view"},
            "implementation_source_hashes": implementation_hashes(settings)}


def combination_label(row):
    included = [label for label, active in zip(("II", "V", "PPG"), row["mask"]) if active]
    return "+".join(included) if included else "입력 없음"


def table_rows(bundle, selected_key=None):
    import pandas as pd
    base_state = bundle.get("base", {}).get("state")
    data = []
    for row in bundle.get("rows", []):
        mask, original = row["mask"], row["original_mask"]
        entry = {"현재 조합": "현재" if row["key"] == selected_key else "", "조합": combination_label(row)}
        for index, name in enumerate(("ECG II", "ECG V", "PPG")):
            entry[name] = "포함" if mask[index] else ("사용자 제외" if original[index] else "기록/전처리 사용 불가")
        entry.update({"모델 점수": row.get("score"), "전체 대비 변화": row.get("delta_score"),
                      "판단": {"alarm_support": "VT 경보 지지", "suspected_false_alarm": "오경보 의심", "defer": "판단 보류"}.get(row.get("state"), "판단 보류"),
                      "기준과 다름": bool(row.get("state") != base_state), "기준": bool(row.get("is_base"))})
        data.append(entry)
    return pd.DataFrame(data)
