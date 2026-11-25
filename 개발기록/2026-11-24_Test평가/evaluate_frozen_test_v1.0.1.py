"""Explicitly authorized, separate final Test evaluation; no training or UI unlock.

This evaluator reuses frozen 1.2 preprocessing/model functions. Its separately
saved reader is a literal copy of read_event with only name and split guard
changed; original files and their development split protection stay unchanged.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import importlib.util
import inspect
import json
import shutil
import sys
import platform

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / '코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0'
RUN = CODE / 'outputs/b0_20261117T095155Z_d87d216b'
OUT = ROOT / '코드/VT_ReviewDesk/v1.3.0/outputs/final_test_20261124_v1.0.0'
DATA = ROOT / '데이터셋/VTaC/1.1'
PROTOCOL = 'protocol_v1.0.1.json'
READER = 'authorized_reader_v1.0.1.py'
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from vt_review import data
from vt_review.model import ReviewFusionCNN
from vt_review.training import predict, metrics_at_threshold


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return data.sha256_file(path)


def save(name, value):
    data.write_json(OUT / name, value)


def rows_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources():
    paths = [*sorted((CODE / 'vt_review').glob('*.py')), RUN / 'manifest.json',
             RUN / 'preprocessing.json', ROOT / '코드/VT_ReviewDesk/v1.3.0/config/model_binding.json',
             Path(__file__), OUT / READER]
    paths += sorted(RUN.glob('b0_seed*_best.pt'))
    paths += [DATA / 'event_labels.csv', DATA / 'benchmark_data_split.csv']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / PROTOCOL).exists():
        raise RuntimeError('Protocol already exists; refuse overwrite')
    # Persist the exact original reader logic as a separate, reviewable module.
    source = inspect.getsource(data.read_event)
    assert source.count('    require_development_split(row)') == 1
    source = source.replace('def read_event(', 'def read_authorized_event(', 1)
    source = source.replace('    require_development_split(row)',
                            "    if row.get('split') not in {'val', 'test'}:\n        raise DataContractError('This final evaluator permits val parity and authorized test only')", 1)
    prefix = '''# Separate final evaluation reader; original development protection is unchanged.\nfrom pathlib import Path\nimport hashlib\nimport numpy as np\nfrom vt_review.data import CHANNELS, DEFAULT_PREPROCESS, _unit_factor, sha256_file\nfrom vt_review.metadata import DataContractError, waveform_stem\nfrom vt_review.signals import bounds, quality_stats\n\n'''
    (OUT / READER).write_text(prefix + source, encoding='utf-8')
    manifest = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8'))
    catalog, metadata = data.checked_catalog(DATA)
    assert metadata['metadata_sha256'] == manifest['dataset_summary']['metadata']['metadata_sha256']
    assert len([r for r in catalog if r['split'] == 'test']) == 482
    protocol = {
        'protocol_version': '1.0.1', 'frozen_utc': now(),
        'supersedes_preflight': 'protocol.json v1.0.0; no Test waveform accessed; missing helper import fixed before evaluation',
        'authorization_date_local': '2026-11-24',
        'authorization_quote': '그럼 test 평가 진행해 그리고 보고서 뽑아',
        'purpose': 'Final held-out Test evaluation of already trained personal B0 models',
        'primary_seed': 2027, 'primary_selection_basis': 'Existing validation-selected deployed model; fixed before Test',
        'secondary_seeds': [2026, 2028], 'all_seeds': [2026, 2027, 2028],
        'aggregate_rule': 'arithmetic mean and sample standard deviation ddof=1 of three separate seeds; not ensemble',
        'training_run_id': manifest['run_id'],
        'models': [{k: report[k] for k in ['seed', 'checkpoint', 'checkpoint_sha256', 'best_epoch']}
                   | {'threshold': report['at_val_threshold']['threshold']} for report in manifest['reports']],
        'preprocessing': manifest['preprocessing'],
        'input': {'channels': ['II', 'V', 'PLETH'], 'fs': 250, 'sample_bounds': [72500, 75000]},
        'eligibility': 'At least one usable ECG after original read/filter availability rules; PPG optional',
        'failure_rule': 'Unexpected read/preprocessing/inference failures abort; no silent exclusions',
        'metrics': ['AUROC', 'Average Precision (AP)', 'sensitivity', 'specificity', 'precision', 'F1',
                    'accuracy', '2x2 confusion on eligible', '2x3 confusion on all official Test', 'coverage',
                    'true_VT_suspected_false_rate_all', 'false_alarm_selection_rate_all'],
        'comparison': 'float64 score >= original per-seed validation threshold',
        'test_inference_passes_per_seed': 1, 'batch_size': 64,
        'validation_gate': 'All 495 validation rows, state agreement 100%, maximum score difference <=1e-5; raw reader exact parity',
        'tuning_allowed': False, 'retraining_allowed': False, 'test_based_selection_allowed': False,
        'ui_test_unlock': False,
        'source_hashes_before': sources(), 'metadata': metadata,
    }
    save(PROTOCOL, protocol)
    print('PROTOCOL_FROZEN', protocol['frozen_utc'], flush=True)


def load_models(protocol):
    result = {}
    for spec in protocol['models']:
        cp = RUN / spec['checkpoint']
        assert sha(cp) == spec['checkpoint_sha256']
        saved = torch.load(cp, map_location='cpu', weights_only=True)
        assert saved['preprocessing'] == protocol['preprocessing']
        assert float(saved['threshold']) == spec['threshold']
        assert saved['quality_mode'] == 'constant_control'
        cfg = saved['model_config']
        model = ReviewFusionCNN(cfg['base_width'], cfg['embedding_dim'], cfg['dropout'])
        assert model.architecture_config() == cfg
        model.load_state_dict(saved['state_dict'])
        model.eval()
        result[spec['seed']] = (model, spec)
    return result


def score(model, x, mask):
    logits, _ = predict(model, torch.from_numpy(x.copy()), torch.from_numpy(mask.astype(np.float32)), 64)
    return torch.sigmoid(logits).numpy().astype(np.float64)


def evaluate(parity_only=False):
    if (OUT / 'test_started.json').exists():
        raise RuntimeError('Test evaluation already started; refuse another Test inference pass')
    protocol = json.loads((OUT / PROTOCOL).read_text(encoding='utf-8'))
    assert sources() == protocol['source_hashes_before']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    models = load_models(protocol)
    spec = importlib.util.spec_from_file_location('authorized_reader', OUT / READER)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    catalog, metadata = data.checked_catalog(DATA)
    cfg = protocol['preprocessing']
    val = [r for r in catalog if r['split'] == 'val']
    vx, vm = [], []
    for i, row in enumerate(val):
        event = reader.read_authorized_event(DATA, row, cfg, include_source_hashes=True)
        baseline = data.read_event(DATA, row, cfg, include_source_hashes=True)
        assert event['source_hashes'] == baseline['source_hashes']
        assert np.array_equal(event['raw'], baseline['raw'], equal_nan=True)
        assert np.array_equal(event['mask'], baseline['mask'])
        filtered, mask, _ = data.filter_event(event, cfg)
        vx.append(data.normalize_filtered(filtered, mask, cfg))
        vm.append(mask)
    vx, vm = np.asarray(vx), np.asarray(vm)
    eligible = vm[:, :2].sum(1) >= 1
    parity = []
    for seed, (model, mspec) in models.items():
        with (RUN / f'validation_predictions_seed{seed}.csv').open(encoding='utf-8-sig', newline='') as f:
            original = {(r['record'], r['event']): r for r in csv.DictReader(f)}
        scores = score(model, vx[eligible], vm[eligible])
        actual = iter(scores)
        diffs, mismatch = [], 0
        for i, row in enumerate(val):
            old = original[row['record'], row['event']]
            if eligible[i]:
                value = float(next(actual))
                diffs.append(abs(value - float(old['score'])))
                state = 'alarm_support' if value >= mspec['threshold'] else 'suspected_false_alarm'
            else:
                state = 'defer'
            mismatch += int(state != old['state'])
        item = {'seed': seed, 'official_rows': len(val), 'scorable': int(eligible.sum()),
                'raw_reader_equal': True, 'state_mismatches': mismatch, 'max_absolute_score_difference': max(diffs)}
        assert mismatch == 0 and max(diffs) <= 1e-5, item
        parity.append(item)
    save('validation_parity.json', {'completed_utc': now(), 'passed': True, 'seeds': parity, 'test_waveforms_read': 0})
    if parity_only:
        print('VALIDATION_PARITY_ONLY_PASSED', json.dumps(parity), flush=True)
        return
    save('test_started.json', {'started_utc': now(), 'protocol_sha256': sha(OUT / PROTOCOL),
                               'validation_parity_sha256': sha(OUT / 'validation_parity.json')})
    print('VAL_PARITY_PASSED; TEST_STARTED', flush=True)
    test = [r for r in catalog if r['split'] == 'test']
    tx, tm, provenance = [], [], []
    for i, row in enumerate(test):
        event = reader.read_authorized_event(DATA, row, cfg, include_source_hashes=True)
        filtered, mask, statuses = data.filter_event(event, cfg)
        x = data.normalize_filtered(filtered, mask, cfg)
        tx.append(x)
        tm.append(mask)
        provenance.append({'record': row['record'], 'event': row['event'], 'split': 'test', 'target': row['target'],
                           'sample_bounds': event['sample_bounds'], 'input_sha256': event['input_sha256'],
                           'preprocessed_sha256': hashlib.sha256(x.astype('<f4').tobytes()).hexdigest(),
                           'source_hashes': event['source_hashes'], 'mask': mask.astype(int).tolist(),
                           'preprocess_statuses': statuses, 'technical_flags': event['technical_flags']})
        if (i + 1) % 100 == 0:
            print(f'TEST_PREPARED {i+1}/{len(test)}', flush=True)
    tx, tm = np.asarray(tx), np.asarray(tm)
    included = tm[:, :2].sum(1) >= 1
    y = np.asarray([r['target'] for r in test])
    save('test_input_provenance.json', provenance)
    exclusions = [{**row, 'a_II': int(tm[i, 0]), 'a_V': int(tm[i, 1]), 'a_PLETH': int(tm[i, 2]),
                   'reason': 'No usable ECG under frozen B0 availability rules'}
                  for i, row in enumerate(test) if not included[i]]
    rows_csv('test_exclusions.csv', exclusions)
    reports, all_predictions, score_map = [], [], {}
    for seed, (model, mspec) in models.items():
        scores = score(model, tx[included], tm[included])
        assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        score_map[seed] = scores
        metric = metrics_at_threshold(y[included], scores, mspec['threshold'])
        true_all, false_all = int(y.sum()), int((1-y).sum())
        report = {'seed': seed, 'role': 'primary' if seed == 2027 else 'secondary',
                  'checkpoint_sha256': mspec['checkpoint_sha256'], 'best_epoch': mspec['best_epoch'],
                  'auroc': float(roc_auc_score(y[included], scores)),
                  'ap': float(average_precision_score(y[included], scores)), **metric,
                  'accuracy': (metric['tp'] + metric['tn']) / int(included.sum()),
                  'official_events': len(test), 'scorable_events': int(included.sum()),
                  'deferred_no_ecg': int((~included).sum()), 'coverage': float(included.mean()),
                  'included_true': int(y[included].sum()), 'included_false': int((1-y[included]).sum()),
                  'confusion_2x3': {'true': {'alarm_support': metric['tp'], 'suspected_false_alarm': metric['fn'],
                                          'defer': int(y[~included].sum())},
                                    'false': {'alarm_support': metric['fp'], 'suspected_false_alarm': metric['tn'],
                                              'defer': int((1-y[~included]).sum())}},
                  'true_vt_suspected_false_rate_all': metric['fn'] / true_all,
                  'false_alarm_selection_rate_all': metric['tn'] / false_all}
        reports.append(report)
        actual = iter(scores)
        seed_rows = []
        for i, row in enumerate(test):
            s = float(next(actual)) if included[i] else None
            state = ('alarm_support' if s >= mspec['threshold'] else 'suspected_false_alarm') if s is not None else 'defer'
            seed_rows.append({'record': row['record'], 'event': row['event'], 'split': 'test', 'official_label': row['target'],
                              'seed': seed, 'score': s, 'state': state, 'threshold': mspec['threshold'],
                              'a_II': int(tm[i, 0]), 'a_V': int(tm[i, 1]), 'a_PLETH': int(tm[i, 2]),
                              'reason': 'Frozen validation threshold' if included[i] else 'No usable ECG'})
        rows_csv(f'test_predictions_seed{seed}.csv', seed_rows)
        all_predictions.extend(seed_rows)
    rows_csv('test_metrics_by_seed.csv', reports_for_csv(reports))
    rows_csv('test_predictions_all_seeds.csv', all_predictions)
    keys = ['auroc', 'ap', 'sensitivity', 'specificity', 'precision', 'f1', 'accuracy']
    aggregate = {k: {'mean': float(np.mean([r[k] for r in reports])),
                     'std_ddof1': float(np.std([r[k] for r in reports], ddof=1))} for k in keys}
    after = sources()
    assert after == protocol['source_hashes_before']
    summary = {'status': 'completed', 'completed_utc': now(), 'primary_seed': 2027,
               'primary': next(r for r in reports if r['seed'] == 2027), 'per_seed': reports,
               'aggregate_three_seeds': aggregate, 'aggregate_is_ensemble': False,
               'protocol_file': PROTOCOL, 'protocol_sha256': sha(OUT / PROTOCOL), 'test_waveforms_read': len(test),
               'test_inference_passes_per_seed': 1, 'source_preservation_passed': True,
               'source_hashes_after': after, 'metadata': metadata,
               'runtime': {'python': sys.executable, 'python_version': platform.python_version(),
                           'torch': torch.__version__, 'numpy': np.__version__, 'threads': 4},
               'restrictions': ['No retraining', 'No threshold adjustment', 'No Test-based model selection',
                                'No UI Test unlock', 'No clinical/external validation claim']}
    save('test_summary.json', summary)
    figures(y[included], score_map, summary['primary'])
    shutil.copy2(RUN / 'training_curves.png', OUT / 'training_curves_original.png')
    save('output_hashes.json', {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'output_hashes.json'})
    print(json.dumps({'primary': summary['primary'], 'aggregate': aggregate}, ensure_ascii=False), flush=True)


def reports_for_csv(reports):
    return [{k: v for k, v in r.items() if k != 'confusion_2x3'} for r in reports]


def figures(y, score_map, primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for seed, scores in score_map.items():
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        axes[0].plot(fpr, tpr, label=f'Seed {seed} AUC {roc_auc_score(y,scores):.4f}', lw=2 if seed==2027 else 1)
        axes[1].plot(recall, precision, label=f'Seed {seed} AP {average_precision_score(y,scores):.4f}', lw=2 if seed==2027 else 1)
    axes[0].plot([0,1], [0,1], '--', color='gray')
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title='Final Test ROC')
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Final Test precision recall')
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(OUT / 'test_roc_pr.png', dpi=200); plt.close(fig)
    matrix = np.array([[primary['tn'], primary['fp']], [primary['fn'], primary['tp']]])
    fig, ax = plt.subplots(figsize=(5.4, 4.4), constrained_layout=True)
    ax.imshow(matrix, cmap='Blues')
    for (i,j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha='center', va='center', fontsize=22, color='white' if value>matrix.max()/2 else 'black')
    ax.set(xticks=[0,1], xticklabels=['Suspected false', 'Alarm support'], yticks=[0,1], yticklabels=['False VT', 'True VT'],
           xlabel='Frozen B0 prediction', ylabel='Official label', title=f'Final Test seed 2027 n={len(y)}')
    fig.savefig(OUT / 'test_confusion_primary.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    if sys.argv[1:] == ['freeze']:
        freeze()
    elif sys.argv[1:] == ['evaluate']:
        evaluate()
    elif sys.argv[1:] == ['parity']:
        evaluate(parity_only=True)
    else:
        raise SystemExit('Use freeze, then evaluate exactly once')
