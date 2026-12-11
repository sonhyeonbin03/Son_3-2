"""Bound read-only B0 review API: natural input subsets and temporal sensitivity."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np

from .binding import APP_VERSION, ModelBindingError, open_bound_runtime
from .data import CHANNELS, sha256_file
from .extension_snapshot import json_safe, result_snapshot, snapshot_hash, tensor_hash
from .metadata import DataContractError
from .occlusion import OcclusionConfig, temporal_occlusion


class ReviewService:
    def __init__(self, data_root, code_root=None, binding_path=None, workspace_root=None):
        self.code_root = Path(code_root or Path(__file__).resolve().parents[1]).resolve()
        self.data_root = Path(data_root).resolve()
        path = Path(binding_path or self.code_root / "config" / "model_binding.json")
        self._runtime, self.binding = open_bound_runtime(path, code_root=self.code_root,
                                                       data_root=self.data_root, workspace_root=workspace_root)
        self._explanations = OrderedDict()
        self._lock = RLock()

    @property
    def model_info(self):
        return {**self._runtime.model_info, "app_version": APP_VERSION,
                "training_code_version": self.binding.configuration["training_code_version"],
                "model_binding": self.binding.provenance}

    def catalog(self, split=None):
        return self._runtime.catalog(split)

    def _assert_source_unchanged(self, result):
        for name, digest in result.get("source_hashes", {}).items():
            source = (self.data_root / name).resolve()
            if not source.is_relative_to(self.data_root) or sha256_file(source) != digest:
                raise DataContractError("원본 파일이 저장된 입력 해시와 다릅니다. 원본을 확인하고 자료를 새로고침해 주세요.")

    def load_event(self, record, event):
        result = self._runtime.load_event(record, event)
        self._assert_source_unchanged(result)
        return result

    def analyze_event(self, record, event, excluded=None):
        result = self._runtime.analyze_event(record, event, excluded=excluded)
        self._assert_source_unchanged(result)
        return result

    def _provenance(self, result):
        return json_safe({**self.binding.provenance,
                          "event": {"record": result["record"], "event": result["event"], "split": result.get("split")},
                          "input_sha256": result.get("input_sha256"), "source_hashes": result.get("source_hashes", {}),
                          "preprocessed_tensor_sha256": tensor_hash(result["pre"]),
                          "original_mask": result["original_mask"], "effective_mask": result["mask"],
                          "excluded": result.get("excluded", []), "quality_mode": "constant_control",
                          "quality_inputs": result.get("quality_inputs", [1.0, 1.0, 1.0]),
                          "input_contract": {"fs": 250, "sample_bounds": [72500, 75000],
                                             "window_seconds": [290, 300], "channel_order": list(CHANNELS)},
                          "threshold": result.get("threshold"), "test_waveforms_read": 0})

    def compare_combinations(self, record, event):
        started = perf_counter()
        base = self.analyze_event(record, event)
        original = np.asarray(base["original_mask"], dtype=bool)
        masks = [np.asarray(bits, bool) for bits in product(*[(False, True) if present else (False,) for present in original])]
        masks.sort(key=lambda mask: (-int(mask.sum()), "".join("0" if bit else "1" for bit in mask)))
        rows = []
        provenance = self._provenance(base)
        for mask in masks:
            excluded = [channel for index, channel in enumerate(CHANNELS) if original[index] and not mask[index]]
            is_base = np.array_equal(mask, original)
            # Each row uses the original Runtime's policy and single-case inference.
            result = base if is_base else self._runtime.analyze_event(record, event, excluded=excluded)
            row = result_snapshot(result)
            row.update(key="".join(str(int(bit)) for bit in mask), is_base=is_base,
                       naturally_missing=[channel for index, channel in enumerate(CHANNELS) if not original[index]],
                       delta_score=None if base["score"] is None or result["score"] is None else result["score"] - base["score"])
            row["condition_key"] = snapshot_hash({"provenance": provenance, "mask": mask,
                                                   "excluded": excluded, "method": "same_runtime_mask_subsets_v1"})
            rows.append(row)
        self._assert_source_unchanged(base)
        return json_safe({"schema_version": 1, "status": "complete", "base": result_snapshot(base),
                          "rows": rows, "provenance": provenance, "elapsed_seconds": perf_counter() - started,
                          "comparison_rule": "same_checkpoint_and_threshold; subset_of_naturally_available_inputs; runtime_single_case_policy",
                          "delta_score_definition": "combination_minus_base",
                          "scorable_combinations": sum(row["score"] is not None for row in rows),
                          "deferred_combinations": sum(row["state"] == "defer" for row in rows)})

    def explain_event(self, record, event, excluded=None, config=None):
        config = OcclusionConfig.parse(config)
        with self._lock:
            base = self.analyze_event(record, event, excluded=excluded)
            provenance = self._provenance(base)
            key = snapshot_hash({"provenance": provenance, "config": config.snapshot()})
            if key in self._explanations:
                self._explanations.move_to_end(key)
                cached = deepcopy(self._explanations[key])
                cached["cached"] = True
                return cached
            common = {"schema_version": 1, "base_score": base["score"], "base_logit": None,
                      "config": config.snapshot(), "cache_key": key, "provenance": provenance,
                      "cached": False, "calculated_utc": datetime.now(timezone.utc).isoformat(),
                      "intervals": [], "channel_maps": self._empty_maps(base), "elapsed_seconds": 0.0}
            if base["state"] == "defer" or base["score"] is None:
                return {**common, "status": "unavailable", "reasons": list(base["reasons"])}
            try:
                calculation = temporal_occlusion(self._runtime._model, base["pre"], base["mask"],
                                                  base["quality_inputs"], config)
                difference = abs(calculation["base_score"] - base["score"])
                recalculated_state = ("alarm_support" if calculation["base_score"] >= base["threshold"]
                                      else "suspected_false_alarm")
                if difference > 1e-5 or recalculated_state != base["state"]:
                    raise DataContractError(f"설명 기준 추론이 원래 결과와 다릅니다: score_difference={difference}, state={base['state']}/{recalculated_state}")
                for index, channel_map in enumerate(calculation["channel_maps"]):
                    if not base["original_mask"][index]:
                        channel_map.update(status="missing", values=None)
                    elif not base["mask"][index]:
                        channel_map.update(status="excluded", values=None)
                result = json_safe({**common, **calculation, "baseline_state": base["state"],
                                    "base_score_difference": difference})
                self._assert_source_unchanged(base)
            except Exception as exc:
                return {**common, "status": "failed", "reasons": [f"설명을 계산하지 못했습니다: {type(exc).__name__}: {exc}"]}
            self._explanations[key] = deepcopy(result)
            while len(self._explanations) > 16:
                self._explanations.popitem(last=False)
            return result

    @staticmethod
    def _empty_maps(base):
        maps = []
        for index, channel in enumerate(CHANNELS):
            status = "unavailable"
            if not base["original_mask"][index]:
                status = "missing"
            elif not base["mask"][index]:
                status = "excluded"
            maps.append({"channel_index": index, "channel": channel, "status": status, "values": None})
        return maps
