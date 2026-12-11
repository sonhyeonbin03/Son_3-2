#!/usr/bin/env python3
"""VTaC 1.1: read-only, 10-second waveform pilot from local WFDB files.

Requirements: python -m pip install wfdb numpy matplotlib

Example (PowerShell):
    python vtac_waveform_pilot.py --root "C:\\path\\to\\VTaC-1.1" \
      --pilot "$env:USERPROFILE\\Downloads\\vtac_audit_output\\vtac_pilot_12_train_events.csv" \
      --out "$env:USERPROFILE\\Downloads\\vtac_waveform_pilot_output"

Reads only 290 to 300 seconds from annotated_waveforms for the events listed
in the pilot CSV. Does not train a model, modify input data or read the full
360-second recording into memory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wfdb
except ImportError as exc:
    print(f"[ERROR] Missing package: {exc}. Run:", file=sys.stderr)
    print('  python -m pip install wfdb numpy matplotlib', file=sys.stderr)
    sys.exit(2)

WINDOW_START_S = 290
WINDOW_END_S = 300
ECG_NAMES = {"I", "II", "III", "AVR", "AVL", "AVF", "V", "MLII", "MCL1", "MCL2"}


def classify(name):
    s = str(name).upper().replace(" ", "").replace("-", "")
    if s in ECG_NAMES or s.startswith("ECG") or s.startswith("LEAD") or (s.startswith("V") and s[1:].isdigit()):
        return "ECG"
    if "PLETH" in s or "PPG" in s or "PULSEWAVE" in s:
        return "PPG"
    if "ABP" in s or "IBP" in s or s.startswith("ART"):
        return "ABP"
    return "OTHER"


def str_bool(v):
    return str(v).strip().lower() in {"true", "1", "yes"}


def safe_float(x):
    try:
        x = float(x)
        return round(x, 6) if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def channel_stats(record, event):
    data = record.p_signal
    rows = []
    n = len(data)
    for idx, name in enumerate(record.sig_name):
        vals = data[:, idx].astype(float)
        good = np.isfinite(vals)
        count = int(good.sum())
        meaningful = vals[good]
        diffs = np.diff(meaningful) if len(meaningful) >= 2 else np.array([])
        rows.append({
            "event": event,
            "channel_index": idx,
            "channel_name": name,
            "kind": classify(name),
            "units": record.units[idx] if idx < len(record.units) else "",
            "samples_read": n,
            "finite_count": count,
            "nonfinite_count": n - count,
            "finite_percent": safe_float(100 * count / n) if n else None,
            "std_physical": safe_float(np.std(meaningful)) if count else None,
            "p01_physical": safe_float(np.quantile(meaningful, .01)) if count else None,
            "p99_physical": safe_float(np.quantile(meaningful, .99)) if count else None,
            "zero_diff_percent": safe_float(100 * np.mean(np.isclose(diffs, 0.0, rtol=0, atol=1e-12))) if len(diffs) else None,
        })
    return rows


def plot_selected(record, event, out_dir):
    ordered_ecgs = sorted([(i, name) for i, name in enumerate(record.sig_name) if classify(name) == 'ECG'],
                          key=lambda v: (0 if v[1].upper() == 'II' else 1 if v[1].upper() == 'V' else 2, v[0]))
    chosen = ordered_ecgs[:2]
    chosen += [(i, name) for i, name in enumerate(record.sig_name) if classify(name) == 'PPG'][:1]
    chosen += [(i, name) for i, name in enumerate(record.sig_name) if classify(name) == 'ABP'][:1]
    if not chosen:
        chosen = [(0, record.sig_name[0])]
    fig, axes = plt.subplots(len(chosen), 1, figsize=(11, 2.4 * len(chosen)), sharex=True, squeeze=False)
    times = WINDOW_START_S + np.arange(record.p_signal.shape[0]) / record.fs
    for (idx, name), ax in zip(chosen, axes[:, 0]):
        x = record.p_signal[:, idx]
        ax.plot(times, x, linewidth=.8)
        unit = record.units[idx] if idx < len(record.units) else ''
        ax.set_ylabel(f'{name}\n{unit}', fontsize=10)
        ax.grid(alpha=.20)
        ax.set_xlim(WINDOW_START_S, WINDOW_END_S)
    axes[-1, 0].set_xlabel('Time from record start (seconds)')
    fig.suptitle(f'{event} | 290-300 s | {record.fs:g} Hz', fontsize=12)
    fig.tight_layout(rect=(0,0,1,.965))
    target = out_dir / f'{event}.png'
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return str(target.name)


def csv_write(path, rows, keys):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        for row in rows:w.writerow(row)


def main():
    ap=argparse.ArgumentParser(description='VTaC local 12-event waveform pilot (read-only)')
    ap.add_argument('--root',required=True,help='Dataset root containing annotated_waveforms/')
    ap.add_argument('--pilot',required=True,help='vtac_pilot_12_train_events.csv from the audit output')
    ap.add_argument('--out',required=True,help='Output folder outside the original dataset')
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    pilot=Path(args.pilot).expanduser().resolve()
    out=Path(args.out).expanduser().resolve()
    wave=root/'annotated_waveforms'
    if not wave.is_dir():ap.error(f'annotated_waveforms not found: {wave}')
    if not pilot.is_file():ap.error(f'pilot CSV not found: {pilot}')
    if out==root or root in out.parents:ap.error('Choose --out outside the dataset root (e.g. Downloads)')
    with open(pilot,'r',encoding='utf-8-sig',newline='') as f:
        events=list(csv.DictReader(f))
    if not events:ap.error('pilot CSV contains no events')
    if len(events)>50:ap.error('pilot CSV should contain at most 50 events for this check')
    if any(x.get('split','').lower()!='train' for x in events):
        ap.error('pilot CSV must contain only train events to protect the untouched test set')
    out.mkdir(parents=True,exist_ok=True)
    pictures=out/'plots'; pictures.mkdir(exist_ok=True)
    summary=[]; details=[]
    for j,r in enumerate(events,1):
        event=str(r.get('event','')).strip()
        record_id=str(r.get('record','')).strip()
        if '/' in event or '\\' in event or '/' in record_id or '\\' in record_id or not event.startswith(record_id+'_'):
            print('[WARN] Skipping invalid event/record:',event,record_id)
            continue
        base=wave/record_id/event
        result={
            'event':event,'record':record_id,'split':r.get('split',''),
            'final_decision':r.get('final_decision',''),
            'initial_disagreement':r.get('initial_disagreement',''),
            'wfdb_read_ok':False,'error':'','fs_hz':'','samples_read':'',
            'ecg_channels':'','ppg_channels':'','abp_channels':'',
            'ecg_two_plus':'','ppg_present':'',
            'all_ecg_finite_percent_min':'','png_filename':'',
        }
        try:
            h=wfdb.rdheader(str(base))
            fs=float(h.fs)
            start=int(round(WINDOW_START_S*fs))
            end=int(round(WINDOW_END_S*fs))
            if not h.sig_len or h.sig_len<end:
                raise RuntimeError(f'header too short: {h.sig_len} samples; need {end}')
            rec=wfdb.rdrecord(str(base),sampfrom=start,sampto=end,physical=True)
            if rec.p_signal is None:
                raise RuntimeError('wfdb.p_signal is empty')
            if len(rec.p_signal)!=end-start:
                raise RuntimeError(f'unexpected samples {len(rec.p_signal)} vs expected {end-start}')
            metrics=channel_stats(rec,event)
            details.extend(metrics)
            kinds=Counter(m['kind'] for m in metrics)
            ecg=[m for m in metrics if m['kind']=='ECG']
            fin=[m['finite_percent'] for m in ecg if m['finite_percent'] is not None]
            result.update({'wfdb_read_ok':True,'fs_hz':rec.fs,'samples_read':len(rec.p_signal),
                           'ecg_channels':kinds['ECG'],'ppg_channels':kinds['PPG'],'abp_channels':kinds['ABP'],
                           'ecg_two_plus':kinds['ECG']>=2,'ppg_present':kinds['PPG']>=1,
                           'all_ecg_finite_percent_min':min(fin) if fin else None,
                           'png_filename':plot_selected(rec,event,pictures)})
            print(f'[{j:02d}/{len(events)}] OK {event} | ECG={kinds["ECG"]} PPG={kinds["PPG"]} | {len(rec.p_signal)} samples')
        except Exception as exc:
            result['error']=str(exc)
            print(f'[{j:02d}/{len(events)}] ERROR {event}: {exc}')
        summary.append(result)
    csv_write(out/'pilot_event_summary.csv',summary,list(summary[0].keys()))
    if details:csv_write(out/'pilot_channel_metrics.csv',details,list(details[0].keys()))
    report={
      'dataset':'VTaC 1.1',
      'window_s':[WINDOW_START_S,WINDOW_END_S],
      'events_requested':len(events),
      'events_processed':len(summary),
      'wfdb_read_success_count':sum(r['wfdb_read_ok'] for r in summary),
      'wfdb_read_failure_count':sum(not r['wfdb_read_ok'] for r in summary),
      'events_two_plus_ecg_and_ppg_count':sum(r['wfdb_read_ok'] and r['ecg_two_plus'] and r['ppg_present'] for r in summary),
      'ecg_ch_with_nonfinite_samples':sum(m['kind']=='ECG' and m['nonfinite_count']>0 for m in details),
      'ppg_ch_with_nonfinite_samples':sum(m['kind']=='PPG' and m['nonfinite_count']>0 for m in details),
      'plots_folder':'plots/',
      'note':'Diagnostic waveform loading only; no classifier training, no clinical inference; not a full signal quality certification.'
    }
    with open(out/'pilot_summary.json','w',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print('\n[RESULT]',json.dumps(report,ensure_ascii=False,indent=2))
    print('[OUTPUT]',out)
    if report['wfdb_read_failure_count']:
        print('[NOTE] Failures recorded in pilot_event_summary.csv; verify missing files and installed WFDB version.')

if __name__=='__main__':main()
