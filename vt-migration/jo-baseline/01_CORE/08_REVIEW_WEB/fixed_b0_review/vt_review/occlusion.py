"""Fixed-input temporal occlusion, without training or preprocessing refits.

Signed changes describe the response of this model to replacement inputs.
They are neither calibrated probability contributions nor clinical causes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch

from .data import CHANNELS

METHOD_VERSION = "fixed-preprocessed-occlusion-v1"
FS = 250
SAMPLES = 2500


@dataclass(frozen=True)
class OcclusionConfig:
    baseline: str = "zero"
    window_seconds: float = 1.0
    stride_seconds: float = 0.5
    target: str = "score"
    batch_size: int = 16

    @classmethod
    def parse(cls, value=None):
        if isinstance(value, cls):
            result = value
        else:
            values = dict(value or {})
            unknown = set(values) - set(cls.__dataclass_fields__)
            if unknown:
                raise ValueError("알 수 없는 설명 설정: " + ", ".join(sorted(unknown)))
            result = cls(**values)
        if result.baseline not in {"zero", "channel_median", "linear"}:
            raise ValueError("baseline은 zero/channel_median/linear 중 하나여야 합니다.")
        if result.target not in {"score", "logit"}:
            raise ValueError("target은 score 또는 logit이어야 합니다.")
        for name in ("window_seconds", "stride_seconds"):
            number = getattr(result, name)
            if (isinstance(number, bool) or not isinstance(number, (int, float))
                    or not np.isfinite(number) or number <= 0
                    or not np.isclose(number * FS, round(number * FS), rtol=0, atol=1e-8)):
                raise ValueError(f"{name}는 250Hz의 정수 샘플에 맞는 양수여야 합니다.")
        if not 0 < result.stride_samples <= result.window_samples <= SAMPLES:
            raise ValueError("0 < 간격 <= 창 길이 <= 10초 조건이 필요합니다.")
        if type(result.batch_size) is not int or not 1 <= result.batch_size <= 64:
            raise ValueError("batch_size는 1~64의 정수여야 합니다.")
        return result

    @property
    def window_samples(self):
        return int(round(self.window_seconds * FS))

    @property
    def stride_samples(self):
        return int(round(self.stride_seconds * FS))

    def snapshot(self):
        return {**asdict(self), "method": "temporal_occlusion", "method_version": METHOD_VERSION,
                "window_samples": self.window_samples, "stride_samples": self.stride_samples,
                "sample_rate": FS, "time_reference": "seconds_relative_to_alarm",
                "interval_convention": "[start_sample,end_sample)",
                "end_policy": "include_last_full_window",
                "linear_edge_policy": "nearest_outside_sample; full_channel_uses_channel_median",
                "replacement_space": "fixed_preprocessed_normalized_float32",
                "signed_change": "base_minus_replaced", "map_reduction": "overlap_mean",
                "quality_mode": "constant_control", "refilter_or_renormalize": False}


def interval_starts(config):
    starts = list(range(0, SAMPLES - config.window_samples + 1, config.stride_samples))
    final = SAMPLES - config.window_samples
    if starts[-1] != final:
        starts.append(final)
    return starts


def replace_interval(signal, start, end, baseline):
    """Return replacement values; never mutate the caller's signal."""
    if baseline == "zero":
        return np.zeros(end - start, dtype=np.float32)
    if baseline == "channel_median":
        return np.full(end - start, np.median(signal), dtype=np.float32)
    if baseline != "linear":
        raise ValueError("지원하지 않는 기준값입니다.")
    if start == 0 and end == len(signal):
        return np.full(end - start, np.median(signal), dtype=np.float32)
    if start == 0:
        return np.full(end - start, signal[end], dtype=np.float32)
    if end == len(signal):
        return np.full(end - start, signal[start - 1], dtype=np.float32)
    return np.linspace(signal[start - 1], signal[end], end - start + 2, dtype=np.float32)[1:-1]


def predict_fixed(model, waveforms, mask, quality):
    waveforms = np.asarray(waveforms, dtype=np.float32)
    if waveforms.ndim == 2:
        waveforms = waveforms[None]
    masks = np.repeat(np.asarray(mask, dtype=np.float32)[None], len(waveforms), axis=0)
    qualities = np.repeat(np.asarray(quality, dtype=np.float32)[None], len(waveforms), axis=0)
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(np.ascontiguousarray(waveforms)),
                          torch.from_numpy(masks), torch.from_numpy(qualities))
        scores = torch.sigmoid(logits)
    if logits.shape != (len(waveforms),) or not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
        raise ValueError("모델 설명 계산이 유한한 사례별 출력을 반환하지 않았습니다.")
    return logits.detach().cpu().numpy().astype(float), scores.detach().cpu().numpy().astype(float)


def temporal_occlusion(model, pre, mask, quality, config=None):
    config = OcclusionConfig.parse(config)
    if model.training:
        raise ValueError("설명은 고정된 eval 모델에서만 계산할 수 있습니다.")
    source = np.asarray(pre, dtype=np.float32)
    active = np.asarray(mask, dtype=bool)
    quality = np.asarray(quality, dtype=np.float32)
    if source.shape != (3, SAMPLES) or active.shape != (3,) or quality.shape != (3,):
        raise ValueError("설명 입력은 [3,2500], mask[3], q[3]이어야 합니다.")
    if not active[:2].any():
        raise ValueError("설명할 수 있는 ECG 입력이 없습니다.")
    if not np.isfinite(source[active]).all() or not np.isfinite(quality[active]).all():
        raise ValueError("설명 입력은 유한한 값이어야 합니다.")
    if not np.array_equal(quality, np.ones(3, dtype=np.float32)):
        raise ValueError("현재 B0 설명의 품질 입력은 q=1 상수여야 합니다.")
    started = perf_counter()
    base_logits, base_scores = predict_fixed(model, source, active, quality)
    base_logit, base_score = float(base_logits[0]), float(base_scores[0])
    specifications = [(channel, start, start + config.window_samples)
                      for channel in range(3) if active[channel]
                      for start in interval_starts(config)]
    intervals = []
    totals = np.zeros((3, SAMPLES), dtype=np.float64)
    counts = np.zeros((3, SAMPLES), dtype=np.int32)
    for offset in range(0, len(specifications), config.batch_size):
        batch_spec = specifications[offset:offset + config.batch_size]
        patches = np.repeat(source[None], len(batch_spec), axis=0)
        for sample, (channel, start, end) in enumerate(batch_spec):
            patches[sample, channel, start:end] = replace_interval(source[channel], start, end, config.baseline)
        logits, scores = predict_fixed(model, patches, active, quality)
        for (channel, start, end), logit, score in zip(batch_spec, logits, scores):
            delta_score, delta_logit = base_score - float(score), base_logit - float(logit)
            target_value = delta_score if config.target == "score" else delta_logit
            intervals.append({"channel_index": channel, "channel": CHANNELS[channel],
                              "start_sample": start, "end_sample": end,
                              "start_seconds": start / FS - 10, "end_seconds": end / FS - 10,
                              "delta_score": delta_score, "delta_logit": delta_logit,
                              "target_value": target_value, "replaced_score": float(score),
                              "replaced_logit": float(logit), "baseline": config.baseline})
            totals[channel, start:end] += target_value
            counts[channel, start:end] += 1
    maps = []
    for channel in range(3):
        values = (totals[channel] / np.maximum(counts[channel], 1)).tolist() if active[channel] else None
        maps.append({"channel_index": channel, "channel": CHANNELS[channel],
                     "status": "available" if active[channel] else "unavailable", "values": values})
    return {"schema_version": 1, "status": "complete", "base_score": base_score, "base_logit": base_logit,
            "config": config.snapshot(), "intervals": intervals, "channel_maps": maps,
            "perturbation_count": len(specifications), "elapsed_seconds": perf_counter() - started,
            "interpretation": "고정된 전처리 입력의 구간을 기준값으로 대체했을 때 전체 모델 출력이 변한 정도입니다. 임상 원인이나 가산 가능한 확률 기여도가 아닙니다.",
            "reasons": ["원본 파형·가용성·q·가중치·전처리·임계값을 변경하지 않았습니다.",
                        "GroupNorm·전체 시간 풀링·융합 게이트의 영향을 포함하는 출력 민감도입니다."]}
