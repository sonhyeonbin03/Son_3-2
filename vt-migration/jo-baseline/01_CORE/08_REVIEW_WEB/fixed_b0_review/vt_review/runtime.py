"""고정 B0 가중치로 경보 열람/입력 제외 비교. 학습을 호출하지 않는다."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np

from .data import (CHANNELS, DEFAULT_PREPROCESS, checked_catalog, filter_event,
                   normalize_filtered, read_event, require_development_split, sha256_file)
from .metadata import DataContractError
from .model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,
                    THRESHOLD_RULE, ReviewFusionCNN)


def latest_manifest(code_root):
    candidates = []
    for path in (Path(code_root) / "outputs").glob("*/manifest.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("status") == "complete" and value.get("model_variant") == "B0":
                candidates.append((value.get("completed_utc", ""), path, value))
        except (OSError, ValueError):
            continue
    return max(candidates, key=lambda row: row[0])[1:] if candidates else (None, None)


class Runtime:
    def __init__(self, data_root, code_root=None, run_dir=None):
        self.data_root = Path(data_root).resolve()
        self.code_root = Path(code_root or Path(__file__).resolve().parents[1]).resolve()
        self._rows, self.data_summary = checked_catalog(self.data_root)
        self._lookup = {(row["record"], row["event"]): row for row in self._rows}
        self._model = None
        self._preprocessing = deepcopy(DEFAULT_PREPROCESS)
        self._threshold = None
        self._model_info = {"status": "not_trained", "model_name": "ReviewFusionCNN",
                            "architecture_version": ARCHITECTURE_VERSION, "code_version": CODE_VERSION,
                            "decision_rule_version": DECISION_RULE_VERSION, "threshold_rule": THRESHOLD_RULE,
                            "variant": "B0", "run_id": None, "seed": None,
                            "checkpoint_hash": None, "preprocessing_hash": None,
                            "quality_mode": "constant_control", "test_locked": True}
        if run_dir is None:
            path, manifest = latest_manifest(self.code_root)
        else:
            path = Path(run_dir).resolve() / "manifest.json"
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self._model_info.update(status="load_failed", error="모델 실행 기록을 읽을 수 없습니다: " + str(exc))
                return
        if manifest is None:
            return
        try:
            if manifest.get("status") != "complete" or manifest.get("model_variant") != "B0":
                raise DataContractError("완료된 B0 실행만 사용할 수 있습니다.")
            if manifest.get("code_version") != CODE_VERSION or manifest.get("architecture_version") != ARCHITECTURE_VERSION:
                raise DataContractError("독립 1.2 코드/모델 버전과 다른 가중치는 사용할 수 없습니다.")
            if manifest.get("decision_rule_version") != DECISION_RULE_VERSION or manifest.get("threshold_rule") != THRESHOLD_RULE:
                raise DataContractError("지원하지 않는 threshold 규칙입니다. 새 midpoint 규칙으로 학습한 실행이 필요합니다.")
            checkpoint = (path.parent / manifest["selected_checkpoint"]).resolve()
            if checkpoint.parent != path.parent.resolve():
                raise DataContractError("가중치 경로가 실행 폴더 밖을 가리킵니다.")
            digest = sha256_file(checkpoint)
            if digest != manifest["checkpoint_sha256"]:
                raise DataContractError("가중치 SHA256이 완료 기록과 다릅니다.")
            import torch
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved.get("code_version") != CODE_VERSION or saved.get("architecture_version") != ARCHITECTURE_VERSION:
                raise DataContractError("가중치 내부 코드/모델 버전이 독립 1.2 계약과 다릅니다.")
            if (saved.get("decision_rule_version") != DECISION_RULE_VERSION or
                    saved.get("threshold_rule") != THRESHOLD_RULE or
                    saved.get("training_config", {}).get("threshold_rule") != THRESHOLD_RULE):
                raise DataContractError("가중치 내부 threshold 규칙이 midpoint 계약과 다릅니다.")
            if saved.get("quality_mode") != "constant_control" or not saved.get("test_locked"):
                raise DataContractError("예상 B0 품질 제어/test 잠금 계약과 다릅니다.")
            config = saved["model_config"]
            if config.get("class") != "ReviewFusionCNN" or config.get("architecture_version") != ARCHITECTURE_VERSION:
                raise DataContractError("지원하지 않는 모델 구조입니다.")
            if config.get("channels") != list(CHANNELS):
                raise DataContractError("가중치의 채널 순서가 다릅니다.")
            self._model = ReviewFusionCNN(config["base_width"], config["embedding_dim"], config["dropout"])
            if self._model.architecture_config() != config:
                raise DataContractError("모델 설정 설명이 실제 구조와 일치하지 않습니다.")
            self._model.load_state_dict(saved["state_dict"])
            self._model.eval()
            self._preprocessing = saved["preprocessing"]
            self._threshold = float(saved["threshold"])
            if not 0 <= self._threshold <= 1:
                raise DataContractError("Validation 임계값 범위 오류")
            pre_hash = hashlib.sha256(json.dumps(self._preprocessing, sort_keys=True).encode()).hexdigest()
            self._model_info.update(status="trained", run_id=manifest["run_id"], seed=saved["seed"],
                                    checkpoint_hash=digest, preprocessing_hash=pre_hash,
                                    threshold=self._threshold, checkpoint_path=str(checkpoint),
                                    code_version=CODE_VERSION,
                                    best_epoch=saved.get("best_epoch"),
                                    parameter_count=sum(p.numel() for p in self._model.parameters()),
                                    threshold_selection=deepcopy(saved.get("validation_report", {}).get("threshold_selection")),
                                    channels=list(CHANNELS), ecg_unit="mV", fs=250,
                                    sample_bounds=[72500, 75000])
        except Exception as exc:
            self._model = None
            self._model_info.update(status="load_failed", error=str(exc))

    @property
    def model_info(self):
        return deepcopy(self._model_info)

    def catalog(self, split=None):
        import pandas as pd
        if split not in {None, "train", "val"}:
            raise DataContractError("Test 잠금: train/val 경보 목록만 제공합니다.")
        rows = [dict(row) for row in self._rows
                if row["split"] in {"train", "val"} and (split is None or row["split"] == split)]
        return pd.DataFrame(rows)

    def _row(self, record, event):
        row = self._lookup.get((str(record), str(event)))
        if row is None:
            raise DataContractError("공식 메타데이터에 없는 경보입니다.")
        require_development_split(row)
        return row

    @lru_cache(maxsize=12)
    def _cached_event(self, record, event):
        row = self._row(record, event)
        result = read_event(self.data_root, row, self._preprocessing, include_source_hashes=True)
        filtered, mask, statuses = filter_event(result, self._preprocessing)
        result["mask"] = mask
        result["pre"] = normalize_filtered(filtered, mask, self._preprocessing)
        for channel, stats in enumerate(result["technical_flags"]):
            stats["availability"] = int(mask[channel])
            stats["preprocess_status"] = statuses[channel]
            if statuses[channel] == "near_flat_after_filter":
                stats["flags"].append("필터 후 PPG 변동 부족")
        result["preprocessing_fitted"] = self._preprocessing.get("ecg_norm") is not None
        result["quality_mode"] = "constant_control"
        return result

    def load_event(self, record, event):
        return deepcopy(self._cached_event(str(record), str(event)))

    def analyze_event(self, record, event, excluded=None):
        self._row(record, event)
        excluded = list(dict.fromkeys(excluded or []))
        if any(channel not in CHANNELS for channel in excluded):
            raise ValueError(f"제외 채널은 {CHANNELS} 중에서 지정해야 합니다.")
        try:
            result = self.load_event(record, event)
        except Exception as exc:
            result = {"record": str(record), "event": str(event),
                      "split": self._row(record, event)["split"],
                      "raw": np.full((3, 2500), np.nan), "pre": np.zeros((3, 2500), np.float32),
                      "mask": np.zeros(3, bool), "channel_names": list(CHANNELS),
                      "units": ["mV", "mV", ""], "technical_flags": [], "fs": 250,
                      "time": np.arange(2500) / 250 + 290, "window_seconds": [290, 300],
                      "load_error": str(exc)}
        result.update(score=None, state="defer", reasons=[], gate_weights=None,
                      checkpoint_hash=self._model_info["checkpoint_hash"],
                      model_status=self._model_info["status"], model_info=self.model_info,
                      preprocessing_hash=self._model_info["preprocessing_hash"],
                      threshold=self._threshold, excluded=excluded,
                      quality_mode="constant_control", quality_inputs=[1.0, 1.0, 1.0])
        result["original_mask"] = np.asarray(result["mask"], dtype=bool).copy()
        for name in excluded:
            result["mask"][CHANNELS.index(name)] = False
        if result.get("load_error"):
            result["reasons"].append("입력 읽기 실패: " + result["load_error"])
        if not result["mask"][:2].any():
            result["reasons"].append("사용 가능한 ECG 입력이 없습니다.")
        if self._model is None:
            result["reasons"].append("사용 가능한 학습 가중치가 없습니다.")
            if self._model_info.get("error"):
                result["reasons"].append(self._model_info["error"])
        if result["reasons"]:
            return result
        try:
            import torch
            x = torch.from_numpy(result["pre"].copy()).unsqueeze(0)
            mask = torch.from_numpy(result["mask"].astype(np.float32)).unsqueeze(0)
            with torch.inference_mode():
                logits, weights = self._model(x, mask, torch.ones_like(mask))
                score = float(torch.sigmoid(logits)[0])
                gate = weights[0].numpy()
            if not np.isfinite(score) or not np.isfinite(gate).all():
                raise ValueError("모델 결과가 유한하지 않습니다.")
            result.update(score=score, gate_weights=gate.tolist(),
                          state="alarm_support" if score >= self._threshold else "suspected_false_alarm")
            result["reasons"] = ["Validation에서 고정한 B0 임계값으로 분류했습니다.",
                                  "품질 입력은 상수 제어 조건이며 임상 판정이 아닙니다."]
            if excluded:
                result["reasons"].append("동일한 고정 가중치에서 입력만 제외한 비교입니다.")
        except Exception as exc:
            result.update(score=None, state="defer", gate_weights=None,
                          reasons=["모델 계산 실패: " + str(exc)])
        return result
