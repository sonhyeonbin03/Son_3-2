#!/usr/bin/env python3
"""VTaC v1.1 290–300s ECG II / ECG V / PLETH preprocessing pilot.

- Read ONLY annotated_waveforms, and only events in the requested CSV split.
- Use fixed channel identities. NEVER silently substitute other ECG leads.
- Save per-event compressed arrays; missing/unusable channel => zeros + mask=0.
- Normalize each available channel independently (median/MAD, fallbacks).
- v1.0.1: PPG quantized adjacent repeats no longer trigger quality review by themselves.
- v1.0.1: log sustained flatline duration and preclip loss diagnostic metrics.
- Quality proxy measurements are for engineering review, NOT clinical SQI.
- Never overwrite an earlier run; source WFDB data are read-only.
- v1.0.2: exclude events with zero usable fixed ECG leads without classifying as IO/program error.
- v1.0.2: preserve observed PPG/ECG masks on exclusion and count exclusion by label.
- No model training and no accuracy claims.

Install: python -m pip install "numpy>=1.24,<3" "wfdb>=4.1,<6"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VERSION = "1.0.2"
START_S, END_S = 290, 300
EXPECTED_FS = 250.0
CHANNEL_NAMES = ("II", "V", "PLETH")
MIN_FINITE_RATIO = 0.99
MAX_MISSING_RUN_S = 0.08
EPS = 1e-8
CLIP_Z = 8.0
# Engineering screening thresholds (NOT clinical SQI validation).
FLATLINE_REVIEW_S = 1.0
OUTLIER_REVIEW_FRACTION = 0.10
ECG_CLIP_REVIEW_FRACTION = 0.05
EVENT_PATTERN = re.compile(r"^[A-Za-z0-9]+_[A-Za-z0-9]+$")
RUN_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,90}$")


def clean_key(value: str) -> str:
    return re.sub(r"\s+", "", str(value)).upper()


def find_channels(names: list[str]) -> dict[str, int | None]:
    """Find fixed canonical channels; aVL/aVR, V1..V6 are NOT substitutes."""
    look: dict[str, list[int]] = {k: [] for k in CHANNEL_NAMES}
    for i, name in enumerate(names):
        n = clean_key(name)
        if n in look:
            look[n].append(i)
        elif n in ("PPG", "PULSEWAVE") or "PLETH" in n:
            look["PLETH"].append(i)
    # Duplicate channels are ambiguous; mark missing and report explicitly.
    return {name: (ids[0] if len(ids) == 1 else None) for name, ids in look.items()}


def longest_false_run(finite_mask: np.ndarray) -> int:
    missing = ~finite_mask
    if not np.any(missing):
        return 0
    x = np.diff(np.r_[False, missing, False].astype(np.int8))
    return int(np.max(np.flatnonzero(x == -1) - np.flatnonzero(x == 1)))


def longest_true_run(mask: np.ndarray) -> int:
    """Length of longest consecutive True segment, in elements."""
    x = np.asarray(mask, dtype=bool).reshape(-1)
    if x.size == 0 or not x.any():
        return 0
    edges = np.diff(np.r_[False, x, False].astype(np.int8))
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)))


def normalize_channel(values: np.ndarray, fs: float, *, channel: str = "II") -> tuple[np.ndarray, int, dict]:
    """Return normalized float32 samples, availability flag and diagnostic metrics.

    Only a channel's own samples are used for normalization (no dataset fit).
    No imputation for bad/absent channels; these remain zero and masked.
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    n = x.size
    meta: dict = {"samples": int(n), "finite_fraction": 0., "max_missing_run_s": 0.,
                  "std_physical": None, "p01_physical": None, "p99_physical": None,
                  "flat_diff_fraction": None, "max_flatline_run_s": None,
                  "outlier_fraction": None, "clip_fraction": None,
                  "clip_excess_mean": None, "clip_excess_rms": None,
                  "max_abs_z_before_clip": None,
                  "normalization": "none", "status": "unusable", "reason": ""}
    zeros = np.zeros(n, dtype=np.float32)
    if not n:
        meta["reason"] = "empty_samples"
        return zeros, 0, meta
    good = np.isfinite(x)
    count = int(good.sum())
    meta["finite_fraction"] = round(count / n, 6)
    meta["max_missing_run_s"] = round(longest_false_run(good) / fs, 6)
    if count < 2:
        meta["reason"] = "too_few_finite_samples"
        return zeros, 0, meta
    finite = x[good]
    std = float(np.std(finite))
    lo, hi = np.quantile(finite, (0.01, 0.99))
    meta["std_physical"] = round(std, 8)
    meta["p01_physical"] = round(float(lo), 8)
    meta["p99_physical"] = round(float(hi), 8)
    if count / n < MIN_FINITE_RATIO:
        meta["reason"] = "finite_fraction_below_99pct"
        return zeros, 0, meta
    if meta["max_missing_run_s"] > MAX_MISSING_RUN_S:
        meta["reason"] = "missing_segment_over_0.08s"
        return zeros, 0, meta
    if std <= EPS or hi - lo <= EPS:
        meta["reason"] = "almost_constant"
        return zeros, 0, meta
    if not np.all(good):
        idx = np.arange(n)
        x[~good] = np.interp(idx[~good], idx[good], x[good])
    med = float(np.median(x))
    mad_scale = 1.4826 * float(np.median(np.abs(x - med)))
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25)) / 1.349
    if mad_scale > EPS:
        scale, method = mad_scale, "median_mad"
    elif iqr > EPS:
        scale, method = iqr, "median_iqr"
    elif std > EPS:
        scale, method = std, "median_std"
    else:
        meta["reason"] = "normalization_scale_zero"
        return zeros, 0, meta
    z = (x - med) / scale
    abs_z = np.abs(z)
    clip_excess = np.maximum(abs_z - CLIP_Z, 0.)
    meta["clip_fraction"] = round(float(np.mean(abs_z > CLIP_Z)), 6)
    meta["clip_excess_mean"] = round(float(np.mean(clip_excess)), 6)
    meta["clip_excess_rms"] = round(float(np.sqrt(np.mean(clip_excess ** 2))), 6)
    meta["max_abs_z_before_clip"] = round(float(np.max(abs_z)), 6)
    zclip = np.clip(z, -CLIP_Z, CLIP_Z).astype(np.float32)
    if not np.all(np.isfinite(zclip)):
        meta["reason"] = "nonfinite_after_normalization"
        return zeros, 0, meta
    spread = float(hi - lo)
    # Old "fraction of adjacent equal samples" is strongly biased by PPG quantization.
    # Keep it for analysis only; signal-status uses *duration of a sustained flat run*.
    tol = max(1e-9, spread * 1e-7)
    close_steps = np.abs(np.diff(x)) <= tol
    meta["flat_diff_fraction"] = round(float(np.mean(close_steps)), 6)
    longest_run_samples = longest_true_run(close_steps) + 1 if np.any(close_steps) else 1
    meta["max_flatline_run_s"] = round(longest_run_samples / fs, 6)
    meta["outlier_fraction"] = round(float(np.mean(np.abs(z) > 6)), 6)
    meta["normalization"] = method
    reasons = []
    if meta["max_flatline_run_s"] >= FLATLINE_REVIEW_S:
        reasons.append("sustained_flatline")
    if meta["outlier_fraction"] > OUTLIER_REVIEW_FRACTION:
        reasons.append("normalized_outlier_fraction_high")
    if channel != "PLETH" and meta["clip_fraction"] > ECG_CLIP_REVIEW_FRACTION:
        reasons.append("ecg_clipping_fraction_high")
    meta["status"] = "review" if reasons else "available"
    meta["reason"] = ";".join(reasons) if reasons else "ok"
    # Do not reject a channel only because heuristic quality proxies look suspicious.
    return zclip, 1, meta


def preprocess_record(rec, event: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Process one already-read WFDB Record; implemented separately for testing."""
    fs = float(rec.fs)
    expected_n = int(round((END_S - START_S) * EXPECTED_FS))
    if not math.isclose(fs, EXPECTED_FS, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"unexpected_fs:{fs} expected:{EXPECTED_FS}")
    p = getattr(rec, "p_signal", None)
    if p is None or p.ndim != 2 or p.shape[0] != expected_n:
        raise ValueError(f"invalid_waveform_shape:{getattr(p,'shape',None)} expected:[{expected_n},channels]")
    names = list(rec.sig_name)
    indices = find_channels(names)
    x = np.zeros((len(CHANNEL_NAMES), expected_n), dtype=np.float32)
    masks = np.zeros((len(CHANNEL_NAMES),), dtype=np.uint8)
    details: list[dict] = []
    for i, target in enumerate(CHANNEL_NAMES):
        ids = [j for j, n in enumerate(names) if clean_key(n) == target or (target == "PLETH" and (clean_key(n) in ("PPG", "PULSEWAVE") or "PLETH" in clean_key(n)))]
        index = indices[target]
        row = {"event": event, "target_channel": target, "source_channel": "", "source_index": "",
               "units": "", "mask": 0, "status": "missing", "reason": "channel_absent"}
        if index is None:
            if len(ids) > 1:
                row.update({"status": "ambiguous", "reason": "duplicate_channel_names"})
            details.append(row)
            continue
        row["source_channel"] = names[index]
        row["source_index"] = index
        units = getattr(rec, "units", []) or []
        row["units"] = str(units[index]) if index < len(units) else ""
        arr = np.array(p[:, index], dtype=np.float64, copy=True)
        # WFDB's physical unit for ECG is normally mV. Transform uV to mV.
        if target != "PLETH" and row["units"].strip().lower() in ("uv", "µv", "μv"):
            arr *= 0.001
            row["units"] = "mV (converted from uV)"
        value, ok, stats = normalize_channel(arr, fs, channel=target)
        row.update(stats)
        row["mask"] = ok
        x[i] = value
        masks[i] = ok
        details.append(row)
    return x, masks, details


def read_events(csv_path: Path, split: str, limit: int) -> list[dict]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"record", "event", "split"}.issubset(rows[0]):
        raise ValueError("CSV requires record,event,split headers")
    selected = []
    seen = set()
    for row in rows:
        if str(row["split"]).strip().lower() != split:
            continue
        event = str(row["event"]).strip()
        record = str(row["record"]).strip()
        if not EVENT_PATTERN.fullmatch(event) or event.split("_", 1)[0] != record:
            raise ValueError(f"Unsafe/mismatched event path: {event} / {record}")
        if event in seen:
            raise ValueError(f"Duplicate event: {event}")
        seen.add(event)
        selected.append({**row, "record": record, "event": event, "split": split})
    if not selected:
        raise ValueError(f"No events in '{split}' split")
    return selected[:limit] if limit > 0 else selected


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_rows(path: Path, rows: list[dict], keys: list[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args) -> Path:
    try:
        import wfdb
    except ImportError as exc:
        raise SystemExit("wfdb missing. Install: python -m pip install wfdb numpy") from exc
    root = Path(args.root).expanduser().resolve()
    events_csv = Path(args.events).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    if not (root / "annotated_waveforms").is_dir():
        raise ValueError(f"annotated_waveforms folder not found: {root}")
    if not events_csv.is_file():
        raise ValueError(f"Events CSV not found: {events_csv}")
    if root == out_root or root in out_root.parents:
        raise ValueError("Output must be outside the original dataset folder")
    if args.split not in ("test",):
        raise ValueError("Test split is deliberately blocked in preprocessing prototype")
    rows = read_events(events_csv, args.split, args.limit)
    run_id = args.run_id or (datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    if not RUN_PATTERN.fullmatch(run_id):
        raise ValueError("run-id may include only letters, numbers, dash and underscore")
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a previous result
    events_out = out / "events"
    events_out.mkdir()
    details, summary = [], []
    for index, row in enumerate(rows, 1):
        event = row["event"]
        item = {"event": event, "record": row["record"], "split": row["split"],
                "final_decision": row.get("final_decision", row.get("decision", "")),
                "ok": False, "status": "pending", "exclusion_reason": "", "error": "",
                "ecg_ii_mask": 0, "ecg_v_mask": 0,
                "ppg_mask": 0, "usable_channels": 0, "npz": ""}
        try:
            base = root / "annotated_waveforms" / row["record"] / event
            h = wfdb.rdheader(str(base))
            fs = float(h.fs)
            start, end = int(round(START_S * fs)), int(round(END_S * fs))
            if not h.sig_len or h.sig_len < end:
                raise ValueError(f"short_record:{h.sig_len} samples")
            rec = wfdb.rdrecord(str(base), sampfrom=start, sampto=end, physical=True)
            x, mask, metrics = preprocess_record(rec, event)
            details.extend(metrics)
            # Always retain the measured masks. In v1.0.1 they were incorrectly
            # reset to all-zero in the event summary when ECG was unusable.
            item.update({"ecg_ii_mask": int(mask[0]), "ecg_v_mask": int(mask[1]),
                         "ppg_mask": int(mask[2]), "usable_channels": int(mask.sum())})
            if mask[:2].sum() == 0:
                # PPG-only events are not eligible for a fixed-ECG-based CNN.
                # Keep their provenance for selection-bias and abstention analysis.
                item["status"] = "excluded"
                item["exclusion_reason"] = "no_usable_fixed_ecg_ii_or_v"
                print(f"[{index}/{len(rows)}] EXCLUDED {event}: {item['exclusion_reason']}, mask={mask.tolist()}")
            else:
                rel = Path("events") / f"{event}.npz"
                np.savez_compressed(out / rel, x=x, mask=mask,
                                    event=np.array(event), channels=np.array(CHANNEL_NAMES),
                                    split=np.array(row["split"]))
                item.update({"ok": True, "status": "ok", "npz": rel.as_posix()})
                print(f"[{index}/{len(rows)}] OK {event}, mask={mask.tolist()}")
        except Exception as exc:
            item["status"] = "error"
            item["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{index}/{len(rows)}] ERROR {event}: {item['error']}", file=sys.stderr)
        summary.append(item)
    write_rows(out / "preprocess_event_summary.csv", summary, list(summary[0].keys()))
    detail_keys = ["event", "target_channel", "source_channel", "source_index", "units", "mask", "status", "reason",
                   "samples", "finite_fraction", "max_missing_run_s", "std_physical", "p01_physical", "p99_physical",
                   "flat_diff_fraction", "max_flatline_run_s", "outlier_fraction",
                   "clip_fraction", "clip_excess_mean", "clip_excess_rms", "max_abs_z_before_clip", "normalization"]
    write_rows(out / "preprocess_channel_metrics.csv", details, detail_keys)
    result = {"status": "executed", "run_id": run_id, "source": "VTaC 1.1 annotated_waveforms", "version": VERSION,
              "window_seconds": [START_S, END_S], "sample_rate_hz": EXPECTED_FS,
              "channels": CHANNEL_NAMES, "normalization": "independent median/MAD with fallbacks and z clip +/-8",
              "split": args.split, "events_requested": len(rows),
              "events_ok": sum(item["status"] == "ok" for item in summary),
              "events_excluded": sum(item["status"] == "excluded" for item in summary),
              "events_failed": sum(item["status"] == "error" for item in summary),
              "exclusion_by_label": {
                  label: sum(item["status"] == "excluded" and
                             str(item["final_decision"]).upper() == label for item in summary)
                  for label in ("TRUE", "FALSE")
              },
              "events_with_ppg": sum(item["ok"] and item["ppg_mask"] for item in summary),
              "events_ppg_usable_among_excluded": sum(item["status"] == "excluded" and item["ppg_mask"] for item in summary),
              "events_with_both_ecg": sum(item["ok"] and item["ecg_ii_mask"] and item["ecg_v_mask"] for item in summary),
              "quality_review_by_channel": {channel: sum(d.get("target_channel") == channel and d.get("status") == "review" for d in details)
                                            for channel in CHANNEL_NAMES},
              "diagnostic_thresholds": {"sustained_flatline_review_s": FLATLINE_REVIEW_S,
                                       "outlier_fraction_review_gt": OUTLIER_REVIEW_FRACTION,
                                       "ecg_clip_fraction_review_gt": ECG_CLIP_REVIEW_FRACTION},
              "warning": "Heuristic signal diagnostics only, not validated clinical SQI. No classifier trained."}
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    trace = {"run_id": run_id, "script_sha256": sha256(Path(__file__).resolve()), "events_csv_sha256": sha256(events_csv),
             "dataset_folder_name": root.name, "input_event_count": len(rows),
             "output_dir": str(out), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
             "numpy_version": np.__version__, "wfdb_version": getattr(wfdb, "__version__", "unknown"),
             "configuration": {"clip_z": CLIP_Z, "flatline_review_s": FLATLINE_REVIEW_S,
                               "outlier_review_fraction": OUTLIER_REVIEW_FRACTION,
                               "ecg_clip_review_fraction": ECG_CLIP_REVIEW_FRACTION}}
    (out / "run_manifest.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[OUTPUT] {out}")
    return out


def main():
    p = argparse.ArgumentParser(description="VTaC v1.1 fixed 3-channel preprocessing (no train/test mixing)")
    p.add_argument("--root", required=True, help="VTaC dataset root")
    p.add_argument("--events", required=True, help="audit CSV with record,event,split columns")
    p.add_argument("--out", required=True, help="output ROOT outside original dataset; new run folder created automatically")
    p.add_argument("--limit", type=int, default=12, help="max number of events; 0 = all selected split events")
    p.add_argument("--split", choices=["test"], default="test", help="test-only controlled release; run only after signed freeze")
    p.add_argument("--run-id", default=None, help="optional unique run ID")
    a = p.parse_args()
    if a.limit < 0:
        p.error("limit must be >= 0")
    try:
        run(a)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
