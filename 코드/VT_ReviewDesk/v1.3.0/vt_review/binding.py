"""Explicit immutable 1.2 model reference for the separate 1.3 application.

The original Runtime and its training-version checks stay unchanged. A binding
must pass before Runtime is given an explicit run_dir; latest_manifest is never
used by this adapter. No checkpoint, manifest or original source is rewritten.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

from .data import sha256_file
from .metadata import DataContractError
from .model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,
                    THRESHOLD_RULE)

APP_VERSION = "1.3.0"
CORE_FILES = ("__init__.py", "data.py", "metadata.py", "model.py", "runtime.py", "signals.py")
REQUIRED_FIELDS = (
    "schema_version", "app_version", "model_run_dir", "run_id", "checkpoint_name",
    "checkpoint_sha256", "manifest_sha256", "training_code_version", "architecture_version",
    "decision_rule_version", "threshold_rule", "threshold", "preprocessing_hash",
    "preprocessing_file_sha256", "weights_copied", "training_authorized_in_this_release",
)


class ModelBindingError(DataContractError):
    pass


def find_workspace(code_root):
    for parent in (Path(code_root).resolve(), *Path(code_root).resolve().parents):
        if (parent / "공통환경" / "shared_python.json").is_file():
            return parent
    raise ModelBindingError("공유 환경 기록이 있는 프로젝트 폴더를 찾을 수 없습니다.")


def preprocessing_hash(config):
    # Keep exactly the hash convention in the frozen 1.2 Runtime.
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelBindingError(f"고정 모델 설정을 읽을 수 없습니다: {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelBindingError(f"JSON 객체가 필요합니다: {path.name}")
    return value


def _assert_hash(path, expected, label):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ModelBindingError(f"{label} SHA256 형식이 잘못되었습니다.")
    try:
        actual = sha256_file(path)
    except OSError as exc:
        raise ModelBindingError(f"{label} 파일을 읽을 수 없습니다: {exc}") from exc
    if actual != expected:
        raise ModelBindingError(f"{label} SHA256이 명시적 모델 설정과 다릅니다.")


@dataclass(frozen=True)
class ModelBinding:
    configuration: dict
    configuration_path: Path
    configuration_sha256: str
    run_dir: Path
    manifest: dict

    @property
    def provenance(self):
        config = self.configuration
        return {"schema_version": 1, "app_version": APP_VERSION,
                "binding_sha256": self.configuration_sha256,
                "binding_path": str(self.configuration_path), "model_run_dir": str(self.run_dir),
                "run_id": self.manifest["run_id"],
                "training_code_version": config["training_code_version"],
                "checkpoint_hash": config["checkpoint_sha256"],
                "manifest_hash": config["manifest_sha256"],
                "preprocessing_hash": config["preprocessing_hash"],
                "architecture_version": config["architecture_version"],
                "decision_rule_version": config["decision_rule_version"],
                "threshold_rule": config["threshold_rule"],
                "selection_policy": "explicit_config_no_latest_fallback",
                "weights_copied": False, "training_performed": False, "test_locked": True}


def validate_binding(binding_path, *, code_root, data_root, workspace_root=None):
    code_root, data_root = Path(code_root).resolve(), Path(data_root).resolve()
    workspace = Path(workspace_root).resolve() if workspace_root else find_workspace(code_root)
    path = Path(binding_path).resolve()
    config = _read_json(path)
    missing = [field for field in REQUIRED_FIELDS if field not in config]
    if missing:
        raise ModelBindingError("모델 연결 설정의 필수 항목이 없습니다: " + ", ".join(missing))
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ModelBindingError("지원하지 않는 모델 연결 설정 버전입니다.")
    if config["weights_copied"] is not False or config["training_authorized_in_this_release"] is not False:
        raise ModelBindingError("이 앱은 기존 가중치의 읽기 전용 참조만 허용합니다.")
    expected = {"training_code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ModelBindingError(f"고정 모델 계약 불일치: {key}")
    if config["app_version"] != APP_VERSION:
        raise ModelBindingError("앱 버전과 모델 연결 설정이 다릅니다.")
    run_name = config.get("model_run_dir")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ModelBindingError("명시적인 model_run_dir가 필요합니다.")
    run_dir = Path(run_name)
    run_dir = (run_dir if run_dir.is_absolute() else workspace / run_dir).resolve()
    if not run_dir.is_relative_to(workspace):
        raise ModelBindingError("모델 경로가 프로젝트 폴더 밖을 가리킵니다.")
    manifest_path = run_dir / "manifest.json"
    _assert_hash(manifest_path, config.get("manifest_sha256"), "모델 실행 기록")
    manifest = _read_json(manifest_path)
    if (manifest.get("status") != "complete" or manifest.get("model_variant") != "B0"
            or manifest.get("test_locked") is not True):
        raise ModelBindingError("test 잠금이 유지된 완료 B0 실행만 연결할 수 있습니다.")
    for key, value in expected.items():
        manifest_key = "code_version" if key == "training_code_version" else key
        if manifest.get(manifest_key) != value:
            raise ModelBindingError(f"모델 실행 기록의 계약 불일치: {manifest_key}")
    if config.get("run_id") != manifest.get("run_id"):
        raise ModelBindingError("명시적 run_id가 실행 기록과 다릅니다.")
    checkpoint_name = manifest.get("selected_checkpoint")
    if (not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name
            or config["checkpoint_name"] != checkpoint_name):
        raise ModelBindingError("선택 가중치 경로가 올바르지 않습니다.")
    if manifest.get("checkpoint_sha256") != config.get("checkpoint_sha256"):
        raise ModelBindingError("실행 기록과 연결 설정의 가중치 SHA256이 다릅니다.")
    _assert_hash(run_dir / checkpoint_name, config.get("checkpoint_sha256"), "가중치")
    if preprocessing_hash(manifest.get("preprocessing")) != config.get("preprocessing_hash"):
        raise ModelBindingError("전처리 설정 해시가 명시적 모델 설정과 다릅니다.")
    _assert_hash(run_dir / "preprocessing.json", config["preprocessing_file_sha256"], "전처리 기록")
    threshold = config["threshold"]
    if (type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1
            or threshold != manifest.get("threshold")):
        raise ModelBindingError("고정 임계값이 실행 기록과 다릅니다.")
    saved_sources = {name.replace("\\", "/"): digest
                     for name, digest in manifest.get("code_sha256", {}).items()}
    for name in CORE_FILES:
        _assert_hash(code_root / "vt_review" / name, saved_sources.get("vt_review/" + name),
                     "원본과 동일해야 하는 코어 " + name)
    metadata = manifest.get("dataset_summary", {}).get("metadata", {}).get("metadata_sha256", {})
    for name in ("event_labels.csv", "benchmark_data_split.csv"):
        _assert_hash(data_root / name, metadata.get(name), "공식 메타데이터 " + name)
    return ModelBinding(deepcopy(config), path, sha256_file(path), run_dir, manifest)


def open_bound_runtime(binding_path, *, code_root, data_root, workspace_root=None):
    binding = validate_binding(binding_path, code_root=code_root, data_root=data_root,
                               workspace_root=workspace_root)
    from .runtime import Runtime
    runtime = Runtime(data_root, code_root=code_root, run_dir=binding.run_dir)
    info = runtime.model_info
    expected = {"status": "trained", "checkpoint_hash": binding.configuration["checkpoint_sha256"],
                "preprocessing_hash": binding.configuration["preprocessing_hash"],
                "code_version": CODE_VERSION, "architecture_version": ARCHITECTURE_VERSION,
                "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                "run_id": binding.manifest["run_id"], "threshold": binding.configuration["threshold"]}
    for key, value in expected.items():
        if info.get(key) != value:
            raise ModelBindingError(f"고정 모델을 연결하지 못했습니다: {key}: {info.get('error', '')}")
    _assert_hash(binding.run_dir / "manifest.json", binding.configuration["manifest_sha256"], "모델 실행 기록")
    return runtime, binding
