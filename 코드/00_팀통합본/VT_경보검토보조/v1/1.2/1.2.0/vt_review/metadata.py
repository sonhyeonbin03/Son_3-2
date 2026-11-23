"""공식 라벨과 분할을 엄격하게 연결한다. 정답은 파형 화면에 전달하지 않는다."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, re

class DataContractError(ValueError):
    pass

def read_rows(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise DataContractError(f'{path}: 필요한 열 {required}, 실제 열 {reader.fieldnames}')
        rows = list(reader)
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

def load_catalog(root):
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

def waveform_stem(root, row):
    root = Path(root)
    options = [root/'annotated_waveforms'/row['record']/row['event'],
               root/row['record']/row['event']]
    # v1.1의 unlabeled waveforms를 실수로 분석하지 않도록 annotated 폴더를 우선한다.
    return next((p for p in options if p.with_suffix('.hea').is_file()), options[0])
