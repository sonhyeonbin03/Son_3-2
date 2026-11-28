"""JSON snapshots for read-only review extensions; never a training data writer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def snapshot_hash(value):
    encoded = json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


RESULT_FIELDS = (
    "record", "event", "split", "score", "state", "reasons", "threshold",
    "mask", "original_mask", "excluded", "gate_weights", "model_status",
    "checkpoint_hash", "preprocessing_hash", "input_sha256", "source_hashes",
    "quality_mode", "quality_inputs", "technical_flags", "preprocessing_fitted",
    "units", "original_units",
)


def result_snapshot(result):
    return json_safe({key: result[key] for key in RESULT_FIELDS if key in result})
