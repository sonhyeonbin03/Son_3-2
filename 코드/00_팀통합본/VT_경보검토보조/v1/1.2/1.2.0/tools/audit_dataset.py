"""Audit every VTaC header and file boundary without reading waveform samples.

The official metadata contract comes from the preserved preparation tool. Header
syntax follows https://wfdb.io/spec/header-files.html. The current VTaC download
uses uncompressed format 16; another format is reported for explicit review.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import html
import json
import math
from pathlib import Path
import re
import sys

from download_verified import VERSION, RELEASE_ROOT, checked_target, load_original


FORMAT = re.compile(r"^(?P<fmt>\d+)(?:x(?P<spf>\d+))?(?::(?P<skew>\d+))?(?:\+(?P<offset>\d+))?$")
GAIN = re.compile(r"^(?P<gain>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\([+-]?\d+\))?(?:/(?P<unit>\S+))?$")
CHANNELS = ("II", "V", "PLETH")


def inspect_header(data_root: Path, record: str, event: str, split: str) -> dict:
    directory = checked_target(data_root, f"annotated_waveforms/{record}/{event}.hea").parent
    header = directory / (event + ".hea")
    lines = [line.strip() for line in header.read_text(encoding="ascii").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines or len(lines[0].split()) < 4:
        raise ValueError("Record line is incomplete")
    record_fields = lines[0].split()
    name, nsig, fs, sig_len = record_fields[:4]
    nsig, fs, sig_len = int(nsig), float(fs.split("/")[0]), int(sig_len)
    if name != event:
        raise ValueError("Header event name differs from its metadata key")
    if fs != 250 or nsig < 1 or sig_len < 75000:
        raise ValueError(f"Input contract mismatch: fs={fs}, nsig={nsig}, sig_len={sig_len}")
    if len(lines[1:]) != nsig:
        raise ValueError("Signal line count differs from n_sig")
    signals = []
    groups = defaultdict(list)
    for line in lines[1:]:
        fields = line.split(maxsplit=8)
        if len(fields) < 9:
            raise ValueError("Signal specification is incomplete")
        filename, storage, gain = fields[:3]
        match, scaling = FORMAT.fullmatch(storage), GAIN.fullmatch(gain)
        if not match or not scaling:
            raise ValueError("Unrecognized format/gain specification")
        if filename != event + ".dat":
            raise ValueError("A signal references an unexpected data filename")
        fmt, spf = int(match["fmt"]), int(match["spf"] or 1)
        skew, offset = int(match["skew"] or 0), int(match["offset"] or 0)
        if fmt != 16 or spf != 1 or skew != 0:
            raise ValueError(f"Explicit review required for format={storage}; expected synchronized format 16")
        numeric_gain = float(scaling["gain"])
        if not math.isfinite(numeric_gain) or numeric_gain <= 0:
            raise ValueError("ADC gain is not finite and positive")
        channel, unit = fields[8], scaling["unit"] or ""
        if channel in CHANNELS and not unit:
            raise ValueError("Missing source unit for " + channel)
        signal = {"name": channel, "unit": unit, "format": fmt, "samples_per_frame": spf,
                  "skew": skew, "offset": offset}
        signals.append(signal)
        groups[filename].append(signal)
    names = [signal["name"] for signal in signals]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate channel descriptions")
    total_bytes = 0
    for filename, group in groups.items():
        offsets = {item["offset"] for item in group}
        if len(offsets) != 1:
            raise ValueError("Multiplexed signals have inconsistent byte offsets")
        required = next(iter(offsets)) + sig_len * sum(item["samples_per_frame"] for item in group) * 2
        observed = (directory / filename).stat().st_size
        if observed != required:
            raise ValueError(f"Data/header byte boundary mismatch: observed={observed}, required={required}")
        total_bytes += observed
    return {
        "record": record, "event": event, "split": split, "status": "passed", "error": "",
        "fs": fs, "sig_len": sig_len, "n_sig": nsig, "input_start_sample": 72500,
        "input_stop_sample_exclusive": 75000, "input_samples_per_channel": 2500,
        "channels": ",".join(names), "units": json.dumps({s["name"]: s["unit"] for s in signals}, sort_keys=True),
        **{name + "_available": name in names for name in CHANNELS},
        "data_bytes": total_bytes,
    }


def execute(args) -> int:
    root = Path(args.root).expanduser().resolve()
    original = load_original(root)
    data_root = root / original.DATA_REL
    run = RELEASE_ROOT / "outputs" / ("dataset_audit_" + original.stamp())
    run.mkdir(parents=True, exist_ok=False)
    result = {
        "code_version": VERSION, "dataset": "VTaC 1.1", "timestamp": datetime.now().astimezone().isoformat(),
        "data_root": str(data_root), "output_root": str(run), "status": "failed",
        "scope": "all-labeled-header-structure" if args.limit_events == 0 else "partial-header-structure",
        "event_limit": args.limit_events, "waveform_samples_read": 0, "test_waveform_samples_read": 0,
        "test_usage": "metadata/header/file-size integrity only", "errors": [],
        "header_format_reference": "https://wfdb.io/spec/header-files.html",
        "input_contract": {"fs": 250, "start_seconds": 290, "stop_seconds_exclusive": 300,
                           "samples_per_channel": 2500, "channel_order": list(CHANNELS)},
    }
    rows = []
    try:
        checksums = original.parse_checksums(data_root / "SHA256SUMS.txt")
        if original.sha(data_root / "SHA256SUMS.txt") != original.sha(original.BUNDLE / "assets" / "official_metadata" / "SHA256SUMS.txt"):
            raise ValueError("Checksum catalog differs from the pinned official version")
        for name in original.METADATA:
            if original.sha(data_root / name) != checksums[name]:
                raise ValueError("Metadata checksum mismatch: " + name)
        splits, counts = original.catalog(data_root)
        result["official_split_counts"] = counts
        records = defaultdict(set)
        for (record, _), row in splits.items():
            records[row["split"]].add(record)
        if any(records[a] & records[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("Official splits share record IDs")
        result["metadata_join_one_to_one"] = True
        result["record_disjoint"] = True
        result["record_counts_by_split"] = {name: len(value) for name, value in records.items()}
        items = sorted(splits.items())
        if args.limit_events:
            items = items[:args.limit_events]
        for number, ((record, event), split_row) in enumerate(items, 1):
            try:
                row = inspect_header(data_root, record, event, split_row["split"])
            except Exception as exc:
                error = f"{record}/{event}: {type(exc).__name__}: {exc}"
                result["errors"].append(error)
                row = {"record": record, "event": event, "split": split_row["split"], "status": "failed", "error": error}
            rows.append(row)
            if number % 500 == 0 or number == len(items):
                print(f"[{number}/{len(items)}] header/file boundary audit, errors={len(result['errors'])}", flush=True)
        passed = [row for row in rows if row["status"] == "passed"]
        units_by_channel = defaultdict(Counter)
        non_mv_ecg = 0
        for row in passed:
            units = json.loads(row["units"])
            for name in CHANNELS:
                if name in units:
                    units_by_channel[name][units[name]] += 1
            non_mv_ecg += any(name in units and units[name] != "mV" for name in ("II", "V"))
        result.update(
            selected_events=len(items), passed_events=len(passed), failed_events=len(rows) - len(passed),
            checked_data_bytes=sum(row["data_bytes"] for row in passed),
            available_channels={name: sum(row[name + "_available"] for row in passed) for name in CHANNELS},
            channel_combinations=dict(Counter(row["channels"] for row in passed)),
            signal_lengths=dict(Counter(str(row["sig_len"]) for row in passed)),
            source_units_by_channel={name: dict(counts) for name, counts in units_by_channel.items()},
            ecg_events_with_units_other_than_mV=non_mv_ecg,
            unit_handling="Source units are preserved; PLETH includes multiple unit labels. This header-only audit makes no assumption of a shared PPG physical scale.",
            no_fixed_ecg_header_count=sum(not row["II_available"] and not row["V_available"] for row in passed),
            full_header_structure_verified=not result["errors"] and args.limit_events == 0 and len(passed) == 5037,
        )
        result["status"] = "completed" if not result["errors"] else "failed"
    except Exception as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["finished_at"] = datetime.now().astimezone().isoformat()
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (run / "header_audit.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (run / "audit_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    summary = "".join("<tr><th>" + html.escape(str(key)) + "</th><td>" + html.escape(str(value)) + "</td></tr>"
                      for key, value in result.items() if key != "errors")
    errors = html.escape("\n".join(result["errors"]) or "없음")
    page = ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>VTaC 데이터 구조 검사</title>'
            '<style>body{font:16px/1.6 sans-serif;max-width:1100px;margin:40px auto;padding:20px;color:#153b43}'
            'table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd8db;padding:9px;text-align:left;overflow-wrap:anywhere}'
            'th{background:#eaf1f2}pre{white-space:pre-wrap}</style><h1>VTaC 1.1 데이터 구조 검사</h1>'
            '<p>공식 메타데이터, 분할, 헤더, 단위, 경보 전 입력 구간과 파일 크기를 검사했습니다. '
            'test를 포함해 파형 샘플은 읽지 않았습니다. SHA256 전량 검증 결과와 함께 확인하세요.</p>'
            '<table>' + summary + '</table><h2>오류</h2><pre>' + errors + '</pre></html>')
    (run / "데이터검사확인.html").write_text(page, encoding="utf-8")
    print("STATUS=" + result["status"], flush=True)
    print("REPORT=" + str(run / "데이터검사확인.html"), flush=True)
    return 0 if result["status"] == "completed" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--limit-events", type=int, default=0, help="0 audits all 5,037 headers; positive values are a partial check only")
    args = parser.parse_args()
    if args.limit_events < 0:
        parser.error("limit-events must be nonnegative")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
