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


def open_client(settings):
    from vt_review.runtime import Runtime
    return Runtime(settings.data_root, code_root=settings.code_root, run_dir=settings.model_run)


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
    sources = list((settings.code_root / "app").rglob("*.py")) + list((settings.code_root / "vt_review").glob("*.py"))
    answer = {}
    for source in sources:
        if "tests" in source.parts:
            continue
        answer["code/" + source.relative_to(settings.code_root).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    for filename in ("event_labels.csv", "benchmark_data_split.csv", "SHA256SUMS.txt"):
        source = settings.data_root / filename
        if source.is_file():
            answer["metadata/" + filename] = hashlib.sha256(source.read_bytes()).hexdigest()
    return answer


def capture(settings, base, comparison, model):
    fields = ("state", "score", "reasons", "threshold", "mask", "original_mask", "excluded", "gate_weights",
              "model_status", "checkpoint_hash", "preprocessing_hash", "input_sha256", "source_hashes",
              "quality_mode", "quality_inputs", "technical_flags", "preprocessing_fitted", "units", "original_units")
    keep = lambda result: {key: serializable(result[key]) for key in fields if key in result}
    return {"app_version": VERSION, "event": {"record": str(base["record"]), "event": str(base["event"]), "split": base.get("split")},
            "input_contract": {"dataset": "PhysioNet VTaC 1.1", "channel_order": list(CHANNELS), "fs": 250,
                               "window_seconds": [290, 300], "sample_bounds": [72500, 75000], "test_locked": True},
            "model": serializable(model), "base": keep(base), "comparison": keep(comparison),
            "implementation_source_hashes": implementation_hashes(settings)}
