"""VTaC 1.1 train/val 전용 입력. 경보 이후 샘플과 test는 읽지 않는다."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .metadata import DataContractError, load_catalog, waveform_stem
from .signals import bounds, quality_stats

CHANNELS = ("II", "V", "PLETH")
EXPECTED_SPLITS = {"train": 4060, "val": 495, "test": 482}
DEFAULT_PREPROCESS = {
    "fs": 250, "alarm_seconds": 300, "window_seconds": 10,
    "sample_bounds": [72500, 75000], "channels": list(CHANNELS),
    "ecg_unit": "mV", "ecg_band_hz": [0.5, 40.0],
    "ppg_band_hz": [0.5, 8.0], "filter_order": 4,
    "max_nonfinite_fraction": 0.10, "clip": 10.0,
    "ppg_relative_floor": 1e-4,
    "ecg_norm": None, "normalization_fit_split": "train",
    "ecg_fallback": False,
    "filtered_intermediate_dtype": "float32",
    "quality_mode": "constant_control", "quality_constant": 1.0,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def checked_catalog(root, strict=True):
    rows, summary = load_catalog(root)
    if strict and summary["split_counts"] != EXPECTED_SPLITS:
        raise DataContractError(f"VTaC 1.1 공식 경보 수와 다릅니다: {summary['split_counts']}")
    return rows, summary


def require_development_split(row):
    if row.get("split") not in {"train", "val"}:
        raise DataContractError("Test 잠금: B0 학습 및 검토 화면은 train/val 파형만 읽습니다.")


def _unit_factor(unit):
    key = str(unit).strip().lower().replace("μ", "u").replace("µ", "u")
    return {"mv": 1.0, "uv": 0.001, "v": 1000.0}.get(key)


def read_event(root, row, config=None, include_source_hashes=False):
    """논리 채널 II/V/PLETH 고정. 누락은 NaN, 가용성은 실제 window에서 판정."""
    require_development_split(row)
    import wfdb
    cfg = config or DEFAULT_PREPROCESS
    if (cfg.get("fs") != 250 or cfg.get("alarm_seconds") != 300 or
            cfg.get("window_seconds") != 10 or cfg.get("sample_bounds") != [72500, 75000] or
            list(cfg.get("channels", ())) != list(CHANNELS)):
        raise DataContractError("고정 입력 계약은 II/V/PLETH, 250 Hz, [290,300)초입니다.")
    stem = waveform_stem(root, row)
    header = wfdb.rdheader(str(stem))
    start, stop = bounds(header.fs, header.sig_len, cfg["alarm_seconds"], cfg["window_seconds"])
    names = [str(name).strip().upper() for name in header.sig_name]
    indices = [names.index(name) if name in names else None for name in CHANNELS]
    for filename in set(header.file_name):
        if (stem.parent / filename).resolve().parent != stem.parent.resolve():
            raise DataContractError("헤더 파형 경로가 해당 기록 폴더 밖을 가리킵니다.")
    present = [index for index in indices if index is not None]
    raw = np.full((3, stop - start), np.nan, dtype=np.float64)
    # A missing logical slot has no source unit; mV is only assigned after an
    # actual ECG channel is read and converted, not as placeholder provenance.
    units = ["", "", ""]
    if present:
        record = wfdb.rdrecord(str(stem), sampfrom=start, sampto=stop,
                               channels=present, physical=True, return_res=64)
        if record.p_signal.shape != (2500, len(present)):
            raise DataContractError(f"입력 모양 오류: {record.p_signal.shape}")
        for logical, source in enumerate(indices):
            if source is not None:
                column = present.index(source)
                raw[logical] = record.p_signal[:, column]
                units[logical] = str(record.units[column])
    mask = np.zeros(3, dtype=bool)
    technical = []
    original_units = units.copy()
    for logical, name in enumerate(CHANNELS):
        x = raw[logical]
        finite = np.isfinite(x)
        ratio = float(1 - finite.mean())
        stats = quality_stats(x, header.fs)
        stats.update(channel=name, source_unit=original_units[logical],
                     header_present=indices[logical] is not None)
        flags = list(stats["flags"])
        if indices[logical] is None:
            flags.append("헤더에 채널 없음")
        elif ratio > cfg["max_nonfinite_fraction"]:
            flags.append("비유한 샘플 10% 초과")
        elif not finite.any() or np.ptp(x[finite]) <= 0:
            flags.append("변동 없는 입력")
        else:
            mask[logical] = True
        if logical < 2 and indices[logical] is not None:
            factor = _unit_factor(units[logical])
            if factor is None:
                mask[logical] = False
                flags.append(f"지원하지 않는 ECG 단위: {units[logical]}")
            else:
                raw[logical] *= factor
                units[logical] = "mV"
        stats["flags"] = list(dict.fromkeys(flags))
        stats["availability"] = int(mask[logical])
        stats["clinical_validation"] = False
        technical.append(stats)
    result = {"record": row["record"], "event": row["event"], "split": row["split"],
            "raw": raw, "mask": mask, "channel_names": list(CHANNELS),
            "units": units, "original_units": original_units,
            "technical_flags": technical, "fs": 250,
            "time": np.arange(2500) / 250 + 290,
            "window_seconds": [290, 300], "sample_bounds": [start, stop],
            "input_sha256": hashlib.sha256(np.asarray(raw, dtype="<f8").tobytes()).hexdigest()}
    if include_source_hashes:
        base = Path(root).resolve()
        source_files = [stem.with_suffix(".hea"),
                        *[stem.parent / name for name in sorted(set(header.file_name))]]
        result["source_hashes"] = {
            path.resolve().relative_to(base).as_posix(): sha256_file(path)
            for path in source_files}
    return result


def fill_nonfinite(x):
    y = np.asarray(x, dtype=np.float64).copy()
    good = np.isfinite(y)
    if not good.any():
        raise DataContractError("유한 샘플 없는 채널을 보간할 수 없습니다.")
    if not good.all():
        y[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), y[good])
    return y


def filter_event(event, config=None):
    """필터는 이미 잘라낸 [290,300) 안에서만 적용한다."""
    cfg = config or DEFAULT_PREPROCESS
    filtered = np.zeros((3, 2500), dtype=np.float64)
    mask = np.asarray(event["mask"], dtype=bool).copy()
    statuses = ["unavailable"] * 3
    for channel in np.flatnonzero(mask):
        band = cfg["ecg_band_hz"] if channel < 2 else cfg["ppg_band_hz"]
        sos = butter(cfg["filter_order"], band, btype="bandpass", fs=250, output="sos")
        source = fill_nonfinite(event["raw"][channel])
        x = sosfiltfilt(sos, source)
        if channel == 2:
            x -= np.median(x)
            mad = 1.4826 * np.median(np.abs(x))
            sd = float(x.std())
            floor = max(np.ptp(source) * cfg["ppg_relative_floor"], 1e-12)
            if sd < floor:
                mask[2] = False
                statuses[2] = "near_flat_after_filter"
                continue
            scale = mad if mad >= floor else sd
            x = x / scale
            statuses[2] = "mad" if mad >= floor else "std_fallback"
        else:
            statuses[channel] = "filtered"
        if not np.isfinite(x).all():
            raise DataContractError("필터 결과에 비유한값이 있습니다.")
        filtered[channel] = x
    # 학습 cache와 단일 경보 runtime이 같은 중간 정밀도로 정규화한다.
    return filtered.astype(np.float32), mask, statuses


def fit_train_norm(filtered, masks, splits):
    """정규화 모멘트에 val/test를 포함하지 않는다."""
    split_values = np.asarray(splits)
    train = (split_values == "train") & (np.asarray(masks)[:, :2].sum(1) >= 1)
    result = {}
    for index, name in enumerate(CHANNELS[:2]):
        values = np.asarray(filtered)[train & np.asarray(masks)[:, index].astype(bool), index]
        if values.size == 0:
            raise DataContractError(f"Train에서 정규화할 {name} 채널이 없습니다.")
        std = float(values.std(dtype=np.float64))
        if std < 1e-12:
            raise DataContractError(f"Train {name} 정규화 표준편차가 0입니다.")
        result[name] = {"mean": float(values.mean(dtype=np.float64)), "std": std,
                        "fit_events": int(len(values)), "fit_split": "train"}
    return result


def normalize_filtered(filtered, mask, config):
    result = np.asarray(filtered, dtype=np.float64).copy()
    norm = config.get("ecg_norm")
    if norm is not None:
        for index, name in enumerate(CHANNELS[:2]):
            if mask[index]:
                result[index] = (result[index] - norm[name]["mean"]) / norm[name]["std"]
    result[~np.asarray(mask, dtype=bool)] = 0
    return np.clip(result, -config["clip"], config["clip"]).astype(np.float32)


def prepare_training_data(data_root, run_dir, preprocessing=None):
    rows, metadata = checked_catalog(data_root)
    development = [row for row in rows if row["split"] in {"train", "val"}]
    cfg = deepcopy(preprocessing or DEFAULT_PREPROCESS)
    filtered = np.zeros((len(development), 3, 2500), dtype=np.float32)
    masks = np.zeros((len(development), 3), dtype=bool)
    statuses, units, missing_headers = [], Counter(), Counter()
    for index, row in enumerate(development):
        event = read_event(data_root, row, cfg)
        x, mask, channel_status = filter_event(event, cfg)
        filtered[index] = x
        masks[index] = mask
        statuses.append(channel_status)
        for name, unit, technical in zip(CHANNELS, event["original_units"], event["technical_flags"]):
            if technical["header_present"]:
                units[f"{name}:{unit}"] += 1
            else:
                missing_headers[name] += 1
        if (index + 1) % 250 == 0:
            print(f"prepare {index + 1}/{len(development)} train/val", flush=True)
    splits = np.asarray([row["split"] for row in development])
    cfg["ecg_norm"] = fit_train_norm(filtered, masks, splits)
    cfg["normalization_source"] = "current_run_train_only"
    for index in range(len(development)):
        filtered[index] = normalize_filtered(filtered[index], masks[index], cfg)
    target = np.asarray([row["target"] for row in development], dtype=np.float32)
    included = masks[:, :2].sum(1) >= 1
    coverage = {}
    for split in ("train", "val"):
        select = splits == split
        coverage[split] = {"official_events": int(select.sum()),
                           "scorable_events": int((select & included).sum()),
                           "deferred_no_ecg": int((select & ~included).sum()),
                           "included_true": int(target[select & included].sum()),
                           "included_false": int((1 - target[select & included]).sum())}
    run_dir = Path(run_dir)
    cache_path = run_dir / "trainval_inputs.npz"
    np.savez(cache_path, x=filtered, mask=masks.astype(np.float32), y=target,
             record=np.asarray([row["record"] for row in development]),
             event=np.asarray([row["event"] for row in development]), split=splits)
    write_json(run_dir / "preprocessing.json", cfg)
    summary = {"metadata": metadata, "coverage": coverage, "test_locked": True,
               "test_waveforms_read": 0, "channels": list(CHANNELS),
               "source_units_trainval": dict(units),
               "source_unit_count_basis": "header_present_only",
               "missing_header_counts_trainval": {name: missing_headers[name] for name in CHANNELS},
               "observed_header_counts_trainval": {name: len(development) - missing_headers[name] for name in CHANNELS},
               "ppg_preprocess_status": dict(Counter(row[2] for row in statuses)),
               "cache_sha256": sha256_file(cache_path)}
    write_json(run_dir / "dataset_summary.json", summary)
    return cache_path, cfg, summary
