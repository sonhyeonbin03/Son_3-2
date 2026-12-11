"""Read the official metadata for the development review input boundary."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import re

class DataContractError(ValueError):
    pass

def read_rows(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise DataContractError(f'{path}: 필요한 열 {required}, 실제 열 {reader.fieldnames}')
        rows = []
        for row in reader:
            if any(row.get(column) is None for column in required):
                raise DataContractError(f'{path}: {reader.line_num}행의 필수 열 값이 누락됐습니다.')
            rows.append(row)
    if not rows:
        raise DataContractError(f'{path}: 데이터 행이 없습니다.')
    return rows

def parse_label(value):
    labels = {'true': 1, 'false': 0}
    key = str(value).strip().lower()
    if key not in labels:
        raise DataContractError(f'지원하지 않는 최종 라벨: {value!r}')
    return labels[key]

def keyed(rows, source):
    result = {}
    for row in rows:
        key = (row['record'].strip(), row['event'].strip())
        if any(not re.fullmatch(r'[A-Za-z0-9_-]+', part) for part in key):
            raise DataContractError(f'{source}: 경로로 사용할 수 없는 ID {key}')
        if key in result:
            raise DataContractError(f'{source}: 중복 키 {key}')
        result[key] = row
    return result

def _load_catalog(root):
    root = Path(root)
    label_path, split_path = root/'event_labels.csv', root/'benchmark_data_split.csv'
    labels = keyed(read_rows(label_path, ['record', 'event', 'decision']), 'labels')
    splits = keyed(read_rows(split_path, ['record', 'event', 'split']), 'splits')
    if labels.keys() != splits.keys():
        raise DataContractError(f'라벨/분할 키가 다름: 라벨만 {len(labels.keys()-splits.keys())}, 분할만 {len(splits.keys()-labels.keys())}')
    record_splits, catalog = defaultdict(set), []
    for (record, event), row in sorted(splits.items()):
        split = row['split'].strip().lower()
        if split not in {'train', 'val', 'test'}:
            raise DataContractError(f'정의되지 않은 분할: {split}')
        record_splits[record].add(split)
        catalog.append({'record': record, 'event': event, 'split': split,
                        'target': parse_label(labels[(record, event)]['decision'])})
    leaks = [r for r, values in record_splits.items() if len(values)>1]
    if leaks:
        raise DataContractError(f'record가 여러 분할에 중복됨: {leaks[:5]}')
    summary = {'events': len(catalog), 'records': len(record_splits),
               'split_counts': dict(Counter(r['split'] for r in catalog)),
               'true_count': sum(r['target'] for r in catalog),
               'false_count': sum(1-r['target'] for r in catalog),
               'record_split_overlap': 0,
               'metadata_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [label_path, split_path]}}
    return catalog, summary

def load_development_catalog(root):
    """Return only train/val review entries and metadata provenance.

    Entries omit official decision labels so they can be passed to a viewer.
    Test metadata is checked for record-level split overlap.
    """
    catalog, source_summary = _load_catalog(root)
    entries = [
        {key: row[key] for key in ("record", "event", "split")}
        for row in catalog if row["split"] in {"train", "val"}
    ]
    return entries, {
        "events": len(entries),
        "split_counts": dict(Counter(row["split"] for row in entries)),
        "metadata_sha256": source_summary["metadata_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize train/val review metadata.")
    parser.add_argument("data_root", type=Path, help="Directory containing the official metadata CSVs")
    args = parser.parse_args()
    try:
        _, summary = load_development_catalog(args.data_root)
    except (DataContractError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
