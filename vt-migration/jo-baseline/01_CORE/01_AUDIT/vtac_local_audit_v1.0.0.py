#!/usr/bin/env python3
"""VTaC 1.1 local structure audit (read-only, Python standard library).

Usage (PowerShell):
    py vtac_local_audit.py --root "D:\\datasets\\vtac-1.1"

Does NOT load .dat waveform samples or train a model. Outputs files only to --out.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
from pathlib import Path

EXPECTED = {'event_labels.csv', 'benchmark_data_split.csv', 'event_label_per_annotator.csv'}
HEADERS = ['header_path', 'header_stem', 'record_key', 'linked_events', 'sample_rate_hz', 'samples',
           'signals_declared', 'signals_parsed', 'channel_names', 'ecg_channels', 'ppg_channels',
           'abp_channels', 'source_files_missing', 'window_290_300_s_ok', 'parse_warning']


def write_csv(path, fieldnames, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def relative(path, root):
    try:
        return str(path.relative_to(root)).replace('\\', '/')
    except ValueError:
        return str(path)


def find_waveform_folder(start):
    if start.is_dir() and start.name.lower() == 'annotated_waveforms':
        return start
    direct = start / 'annotated_waveforms'
    if direct.is_dir():
        return direct
    # Avoid walking multi-GB files looking for a folder name: only directories, max 4 levels.
    queue = [(start, 0)]
    while queue:
        folder, depth = queue.pop(0)
        if depth >= 4:
            continue
        try:
            children = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: p.name)
        except (OSError, PermissionError):
            continue
        for child in children:
            if child.name.lower() == 'annotated_waveforms':
                return child
            if not child.name.lower() in {'venv', '.venv', '.git', 'node_modules', '__pycache__'}:
                queue.append((child, depth + 1))
    return None


def find_csv_file(filename, root, wav_dir):
    bases = [root, root.parent, wav_dir.parent, wav_dir.parent.parent]
    for base in bases:
        candidate = base / filename
        if candidate.is_file():
            return candidate
    # Only search two folder levels; do not scan waveform leaf folders.
    seen = set()
    for base in bases:
        if base in seen or not base.is_dir():
            continue
        seen.add(base)
        try:
            for sub in base.iterdir():
                if sub.is_dir() and sub.name != 'annotated_waveforms':
                    c = sub / filename
                    if c.is_file():
                        return c
        except OSError:
            pass
    return None


def read_dict_csv(path, needed):
    if path is None:
        return [], ['file not found']
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        absent = set(needed) - set(r.fieldnames or [])
        if absent:
            return [], ['missing columns: ' + ','.join(sorted(absent))]
        rows = list(r)
    return rows, []


def ecg_like(ch):
    c = ch.upper().replace(' ', '').replace('-', '').replace('_', '')
    if 'ECG' in c or 'LEAD' in c:
        return True
    return c in {'I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V', 'MLII', 'MCL1', 'MCL2'} or bool(re.fullmatch(r'V[1-9]', c))


def ppg_like(ch):
    c = ch.upper().replace(' ', '')
    return 'PLETH' in c or 'PPG' in c or 'PULSEWAVE' in c


def abp_like(ch):
    c = ch.upper().replace(' ', '')
    return 'ABP' in c or c.startswith('ART') or c == 'IBP'


def parse_header(path):
    errors = []
    try:
        with path.open('r', encoding='latin-1', errors='replace') as f:
            lines = [x.strip() for x in f if x.strip() and not x.lstrip().startswith('#')]
    except (OSError, UnicodeError) as exc:
        return {'fs': None, 'samples': None, 'n_sig': None, 'channels': [], 'missing': [], 'warning': str(exc)}
    if not lines:
        return {'fs': None, 'samples': None, 'n_sig': None, 'channels': [], 'missing': [], 'warning': 'empty header'}
    fields = lines[0].split()
    try:
        n_sig = int(fields[1])
        fs = float(fields[2].split('/')[0])
        samples = int(fields[3]) if len(fields) >= 4 else None
    except (IndexError, ValueError) as exc:
        return {'fs': None, 'samples': None, 'n_sig': None, 'channels': [], 'missing': [], 'warning': 'invalid first header line: ' + str(exc)}
    channels = []
    missing = set()
    if '/' in fields[0]:
        errors.append('multi-segment header; sample metadata may differ')
    for raw in lines[1:1 + n_sig]:
        parts = raw.split()
        if not parts:
            continue
        fname = parts[0]
        # WFDB signal description starts after block_size (8 fields preceding description).
        # For nonstandard/short lines, use the final token as a fallback only.
        desc = ' '.join(parts[8:]) if len(parts) >= 9 else (parts[-1] if len(parts) > 1 else '')
        desc = desc.strip()
        if not desc:
            desc = '(unnamed)'
        channels.append(desc)
        if fname not in {'~'}:
            datapath = path.parent / fname
            if not datapath.is_file():
                missing.add(fname)
    if len(channels) != n_sig:
        errors.append(f'signal line count differs: {len(channels)}/{n_sig}')
    if fs <= 0:
        errors.append('invalid sample rate')
    return {'fs': fs, 'samples': samples, 'n_sig': n_sig, 'channels': channels,
            'missing': sorted(missing), 'warning': '; '.join(errors)}


def main():
    p = argparse.ArgumentParser(description='Read-only VTaC local dataset inspection')
    p.add_argument('--root', required=True, help='Dataset root folder containing annotated_waveforms')
    p.add_argument('--out', default='vtac_audit_output', help='Report output folder, default: ./vtac_audit_output')
    args = p.parse_args()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not root.is_dir():
        print('[ERROR] Folder not found:', root, file=sys.stderr)
        sys.exit(2)
    wave = find_waveform_folder(root)
    if wave is None:
        print('[ERROR] annotated_waveforms folder not found under:', root, file=sys.stderr)
        print('Tip: give --root the parent of annotated_waveforms, or the annotated_waveforms folder itself.')
        sys.exit(2)
    if out == wave or wave in out.parents:
        print('[ERROR] Please choose an --out folder outside annotated_waveforms', file=sys.stderr)
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    print('VTaC local audit (read-only, no waveform reading)')
    print('Root:', root)
    print('Waveforms:', wave)
    print('Report folder:', out)

    files = {name: find_csv_file(name, root, wave) for name in EXPECTED}
    labels, err1 = read_dict_csv(files['event_labels.csv'], ['record', 'event', 'decision'])
    splits, err2 = read_dict_csv(files['benchmark_data_split.csv'], ['record', 'event', 'split'])
    annot, err3 = read_dict_csv(files['event_label_per_annotator.csv'], ['event', 'decision', 'is_adjudication'])
    labels_by_id, split_by_id = {}, {}
    warnings = []
    for name, err in [('event_labels.csv', err1), ('benchmark_data_split.csv', err2), ('event_label_per_annotator.csv', err3)]:
        if err:
            warnings.append(name + ': ' + '; '.join(err))
    for row in labels:
        k = (row['record'].strip(), row['event'].strip())
        if k in labels_by_id:
            warnings.append('Duplicate label key: ' + repr(k))
        labels_by_id[k] = row
    for row in splits:
        k = (row['record'].strip(), row['event'].strip())
        if k in split_by_id:
            warnings.append('Duplicate split key: ' + repr(k))
        split_by_id[k] = row
    if labels_by_id.keys() != split_by_id.keys():
        warnings.append('Label/split keys differ: labels_only={} split_only={}'.format(
            len(labels_by_id.keys() - split_by_id.keys()), len(split_by_id.keys() - labels_by_id.keys())))
    grouped = collections.defaultdict(list)
    for row in annot:
        if row['is_adjudication'].strip().lower() in {'false', '0', 'no'}:
            grouped[row['event'].strip()].append(row['decision'].strip().upper())
    disagree = {k: (len(set(v)) > 1) for k, v in grouped.items()}
    strict = {k: ('TRUE' in v and 'FALSE' in v) for k, v in grouped.items()}
    if labels_by_id:
        evset = {e for (_, e) in labels_by_id}
    else:
        evset = set()
    record_by_event = {e:r for r,e in labels_by_id}
    header_paths = []
    dat_count = other_count = 0
    dat_total_size = 0
    for basedir, folders, names in os.walk(wave):
        folders[:] = [f for f in folders if f not in {'.git', 'node_modules', '__pycache__'}]
        for name in names:
            path = Path(basedir) / name
            ext = path.suffix.lower()
            if ext == '.hea':
                header_paths.append(path)
            elif ext == '.dat':
                dat_count += 1
                try:
                    dat_total_size += path.stat().st_size
                except OSError:
                    pass
            else:
                other_count += 1
    header_paths.sort(key=lambda q: str(q))
    print(f'Files: {len(header_paths):,} .hea, {dat_count:,} .dat, {other_count:,} other')
    head_rows = []
    matched_events = set()
    matched_records = set()
    channels_counter = collections.Counter()
    fs_counter = collections.Counter()
    presence = collections.Counter()
    warn_header = 0
    record_set = set(record_by_event.values())
    for path in header_paths:
        parsed = parse_header(path)
        names = parsed['channels']
        for n in names:
            channels_counter[n] += 1
        fs = parsed['fs']
        if fs is not None:
            fs_counter[str(fs)] += 1
        n_ecg = sum(ecg_like(n) for n in names)
        n_ppg = sum(ppg_like(n) for n in names)
        n_abp = sum(abp_like(n) for n in names)
        presence['ecg_2plus'] += n_ecg >= 2
        presence['ppg'] += n_ppg >= 1
        presence['ecg_2plus_and_ppg'] += n_ecg >= 2 and n_ppg >= 1
        presence['missing_signal_file_headers'] += bool(parsed['missing'])
        duration_ok = bool(fs and parsed['samples'] is not None and parsed['samples'] >= round(fs * 300) and fs > 0)
        presence['window_290_300_s'] += duration_ok
        if parsed['warning']:
            warn_header += 1
        linked_events = []
        if path.stem in evset:
            matched_events.add(path.stem)
            matched_records.add(record_by_event[path.stem])
            linked_events = [path.stem]
            rkey = record_by_event[path.stem]
        else:
            rkey = path.stem if path.stem in record_set else path.parent.name
            if rkey in record_set:
                matched_records.add(rkey)
        head_rows.append({
            'header_path':relative(path, wave), 'header_stem':path.stem,
            'record_key':rkey, 'linked_events':';'.join(linked_events),
            'sample_rate_hz': fs, 'samples':parsed['samples'],
            'signals_declared':parsed['n_sig'], 'signals_parsed':len(names),
            'channel_names':' | '.join(names), 'ecg_channels':n_ecg,
            'ppg_channels':n_ppg, 'abp_channels':n_abp,
            'source_files_missing':';'.join(parsed['missing']),
            'window_290_300_s_ok':duration_ok, 'parse_warning': parsed['warning']})
    write_csv(out / 'vtac_headers.csv', HEADERS, head_rows)
    by_split = collections.Counter()
    by_label = collections.Counter()
    by_split_dis = collections.Counter()
    event_rows = []
    for key, row in sorted(labels_by_id.items()):
        rec, ev = key
        s = split_by_id.get(key, {}).get('split', '(missing)').strip().lower()
        d = row['decision'].strip().upper()
        disagree_val = disagree.get(ev)
        strict_val = strict.get(ev)
        by_split[s] += 1
        by_label[d] += 1
        by_split_dis[f'{s}|{bool(disagree_val)}'] += 1
        event_rows.append({'record':rec, 'event':ev, 'split':s, 'final_decision':d,
                           'initial_disagreement': disagree_val, 'strict_true_false_disagreement': strict_val,
                           'initial_decisions':' | '.join(grouped.get(ev, [])),
                           'exact_event_header_found':ev in matched_events,
                           'record_folder_or_header_found':rec in matched_records})
    write_csv(out / 'vtac_events.csv',
              ['record','event','split','final_decision','initial_disagreement',
               'strict_true_false_disagreement','initial_decisions','exact_event_header_found',
               'record_folder_or_header_found'], event_rows)
    record_splits = collections.defaultdict(set)
    for (r,e), row in split_by_id.items():
        record_splits[r].add(row['split'].strip().lower())
    cross_record = {r: sorted(s) for r,s in record_splits.items() if len(s) > 1}
    if cross_record:
        warnings.append(f'Records spanning splits: {len(cross_record)}')
    if fs_counter and any(f != '250.0' for f in fs_counter):
        warnings.append('Sample rates other than 250 Hz found: ' + repr(dict(fs_counter)))
    if labels and len(labels) != 5037:
        warnings.append(f'Final labels count differs from VTaC v1.1 expected 5,037: {len(labels)}')
    if len(header_paths) == 0:
        warnings.append('No WFDB .hea headers found; check extraction/completeness.')
    if dat_count == 0:
        warnings.append('No WFDB .dat files found; check extraction/completeness.')
    if evset and not matched_events:
        warnings.append('No event-named headers found; may be record-level files or different folder naming. Inspect sample paths.')

    # Pilot selection: training only, up to 3 different records per final label x initial disagreement.
    pilot = []
    used_records = set()
    for decision in ['TRUE','FALSE']:
        for flag in [False, True]:
            candidates = [row for row in event_rows if row['split'] == 'train' and row['final_decision'] == decision
                          and row['initial_disagreement'] is flag and row['record'] not in used_records]
            candidates.sort(key=lambda r: (not r['exact_event_header_found'], r['event']))
            count = 0
            for row in candidates:
                if row['record'] in used_records:
                    continue
                pilot.append(row)
                used_records.add(row['record'])
                count += 1
                if count >= 3:
                    break
    write_csv(out / 'vtac_pilot_12_train_events.csv',
              ['record','event','split','final_decision','initial_disagreement',
               'strict_true_false_disagreement','exact_event_header_found'],pilot)
    summary = {
        'dataset_root_name': root.name, 'waveform_folder_relative': relative(wave, root),
        'input_csv_files': {k: relative(v, root) if v else None for k,v in files.items()},
        'csv_rows':{'event_labels':len(labels),'benchmark_data_split':len(splits),'event_label_per_annotator':len(annot)},
        'labels_by_split':dict(by_split), 'labels_by_decision':dict(by_label),
        'disagreement_by_split':dict(by_split_dis),
        'initial_disagreement_in_final_events':sum(disagree.get(ev,False) for ev in evset),
        'strict_true_false_disagreement_in_final_events':sum(strict.get(ev,False) for ev in evset),
        'waveform_file_counts':{'headers':len(header_paths),'dat_files':dat_count,
                                'other_files':other_count,'dat_bytes':dat_total_size},
        'header_sample_rates':dict(fs_counter),
        'header_channel_descriptions_top30':dict(channels_counter.most_common(30)),
        'header_coverage_counts':dict(presence),
        'exact_event_header_count_matched':len(matched_events),
        'records_with_waveform_path_or_header':len(matched_records),
        'unique_records_in_final_labels':len({k[0] for k in labels_by_id}),
        'records_crossing_splits':cross_record,
        'warnings': warnings, 'header_parse_warnings_count':warn_header,
        'pilot_event_count':len(pilot),
        'some_header_paths':[row['header_path'] for row in head_rows[:8]],
        'note':'Read-only audit: no waveform numeric samples were loaded, no model trained.'}
    with (out/'vtac_audit_summary.json').open('w',encoding='utf-8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
    print('Meta rows:',len(labels),'labels,',len(splits),'splits,',len(annot),'annotator rows')
    print('Labels by split:',dict(by_split),'| by decision:',dict(by_label))
    print('Experts disagree on',summary['initial_disagreement_in_final_events'],
          'events (strict T/F:',summary['strict_true_false_disagreement_in_final_events'],')')
    print('Header sample rates:',dict(fs_counter))
    print('Headers with >=2 ECG:',presence['ecg_2plus'],'| with PPG:',presence['ppg'],
          '| both:',presence['ecg_2plus_and_ppg'])
    print('Headers whose declared length reaches 300s:',presence['window_290_300_s'])
    print('Matched event-named headers:',len(matched_events),'/',len(evset))
    print('Records spanning splits:',len(cross_record))
    if warnings:
        print('Warnings:', len(warnings))
        for w in warnings[:12]:
            print('  -',w)
    print('\nReport files:')
    for x in ['vtac_audit_summary.json','vtac_headers.csv','vtac_events.csv','vtac_pilot_12_train_events.csv']:
        print('  ',out/x)
    print('\nShare vtac_audit_summary.json and the first few rows of vtac_headers.csv to review next steps.')

if __name__=='__main__':
    main()
