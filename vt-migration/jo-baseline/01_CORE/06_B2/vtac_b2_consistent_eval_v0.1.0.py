#!/usr/bin/env python3
"""Frozen policy + EXACT Train-internal calibrated 3-seed B1-full checkpoints on dev Validation.

Does not train, select checkpoints or tune any policy parameter. Never loads Test.
Validation has been used in previous model development, so results are NOT independent.
No clinical alarm silencing is performed or justified.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VERSION = '0.1.0'
EXPECTED_B0 = '087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc'
EXPECTED_B1 = '8ea5a0ee5b3b451459ee3aefbff06338a353d13249b8d8a116f4c8a84b03bce4'
EXPECTED_B2 = '8174b2d6975fa5f75f45a15d6c9162776845d496b6ddba72f65c47205d25aab8'
EXPECTED_POLICY = 'f13201b2a8bac16e049a8ec6fc0f242ebe1d5aaca7ad780c7b1bdddcf5509de8'
EXPECTED_VAL_QUALITY = '4713676004a28030fb3e7f8a61c49e500dd343bfff9e8a15daaa1c5421922ded'
CHANNELS = ('II', 'V', 'PLETH')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_csv(path, rows, cols):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='raise')
        w.writeheader(); w.writerows(rows)


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_calibration(cal: Path, official_events: Path, b0_script: Path, b1_script: Path,
                        b2_script: Path, policy_module):
    """Validate all files that anchor the frozen policy; return (config, split, seeds, scaler)."""
    required = ['policy_config.json', 'calibration_summary.json', 'split_manifest.json',
                'train_group_split.csv', 'train_calibration_ablation_events.csv',
                'quality_scaler.json', 'fit_only_quality_scaler.json']
    for name in required:
        ensure((cal/name).is_file(), f'Calibration file missing: {name}')
    pdoc = read_json(cal/'policy_config.json')
    csum = read_json(cal/'calibration_summary.json')
    split = read_json(cal/'split_manifest.json')
    prov = pdoc.get('provenance', {})
    policy = pdoc.get('chosen_policy', {})
    ensure(pdoc.get('status') == 'TRAIN_INTERNAL_CALIBRATION_COMPLETE', 'Invalid policy status')
    ensure(pdoc.get('policy_selection_status') == 'within_predeclared_budget', 'Policy budget selection failed')
    ensure(pdoc.get('maximum_review_fraction') == 0.4, 'Unexpected review-budget setting')
    ensure(set(policy) == {'use_flip', 'delta_threshold', 'margin_threshold', 'unsupported_is_review', 'base_threshold'},
           'Policy schema mismatch')
    ensure(policy == {'use_flip':False,'delta_threshold':0.35,'margin_threshold':0.12,
                      'unsupported_is_review':True,'base_threshold':0.5}, 'Frozen policy changed')
    ensure(csum.get('selected') == policy and csum.get('policy_selection_status') == pdoc['policy_selection_status'],
           'Calibration summary and policy differ')
    ensure(csum.get('selected_calibration_metrics') == pdoc.get('calibration_metrics_optimistically_selected'),
           'Calibrated metrics differ')
    ensure(prov.get('validation_used_for_policy_selection') is False and prov.get('test_used') is False,
           'Policy provenance indicates Validation/Test selection')
    for key, path in [('official_events_sha256', official_events), ('b0_code_sha256', b0_script),
                      ('b1_code_sha256', b1_script), ('b2_code_sha256', b2_script),
                      ('split_manifest_sha256', cal/'split_manifest.json'),
                      ('calibration_ablation_sha256', cal/'train_calibration_ablation_events.csv')]:
        ensure(prov.get(key) == sha(path), f'Provenance SHA mismatch: {key}')
    ensure(prov['b0_code_sha256'] == EXPECTED_B0 and prov['b1_code_sha256'] == EXPECTED_B1
           and prov['b2_code_sha256'] == EXPECTED_B2, 'Unrecognized baseline script')
    ensure(split.get('split_assignments_sha256') == sha(cal/'train_group_split.csv'), 'Split assignment SHA mismatch')
    ensure(csum.get('split') == split, 'Split manifest contradicts calibration summary')
    ensure(split.get('n') == 4006 and split.get('n_records') == 1794, 'Unexpected Train counts')
    assert_counts = {'fit':(2606,750,1140), 'checkpoint':(600,175,277), 'calibration':(800,233,377)}
    for key, (n, t, ids) in assert_counts.items():
        s=split['stats'][key]
        ensure((s['n'],s['true'],s['records']) == (n,t,ids), f'Unexpected {key} split counts')
    ensure(sha(cal/'quality_scaler.json') == sha(cal/'fit_only_quality_scaler.json'),
           'FIT-only scaler differs from checkpoint scaler')
    scaler=read_json(cal/'quality_scaler.json')
    ensure(scaler.get('fit_split') == 'train' and 'FIT-only Train internal subset' in scaler.get('note',''),
           'Scaler is not from the FIT-only subset')
    ensure(scaler.get('channels') == list(CHANNELS) and len(scaler.get('parameters',[])) == 3,
           'Quality scaler has wrong channels')
    seeds=prov.get('seeds')
    ensure(seeds == [42,52,62], 'Unexpected seed list')
    models=prov.get('models',[])
    ensure(len(models)==3 and [m['seed'] for m in models] == seeds, 'Checkpoint provenance mismatch')
    ensure(prov.get('epochs') == 24, 'Unexpected maximum training epochs')
    ensure(csum.get('calibration_event_count') == 800, 'Unexpected calibration count')
    original_features=policy_module.flatten_ablation(read_rows(cal/'train_calibration_ablation_events.csv'),800)
    replay, all_candidates, replay_status=policy_module.choose_policy(original_features, pdoc['maximum_review_fraction'])
    ensure(len(all_candidates)==48 and replay_status==pdoc['policy_selection_status'],
           'Policy candidates changed since calibration')
    ensure(replay[0]==policy and replay[1]==pdoc['calibration_metrics_optimistically_selected'],
           'Calibration policy selection cannot be reproduced')
    return pdoc, split, seeds, scaler


def validate_split(source_train: list[dict], source_val: list[dict], split_path: Path, split:dict):
    """Check source records, groups and labels exactly; never accept duplicate or repurposed records."""
    assigns=read_rows(split_path)
    source={(r['event'],r['record'],int(r['label'])) for r in source_train}
    actual={(r['event'],r['record'],int(r['label'])) for r in assigns}
    ensure(len(assigns)==len(actual)==len(source)==4006 and actual == source,
           'Train split assignments do not match audited Train cohort')
    roles={'fit','checkpoint','calibration'}
    role_by_record={};events=defaultdict(list)
    for r in assigns:
        role=r['role'];ensure(role in roles, f'Invalid split role {role}')
        rec=r['record'];
        if rec in role_by_record:ensure(role_by_record[rec] == role, f'Group leakage record={rec}')
        role_by_record[rec]=role
        events[role].append(r)
    ensure(not (set(role_by_record) & {r['record'] for r in source_val}),
           'Train/Validation record overlap')
    for role in roles:
        stats=split['stats'][role];subset=events[role]
        ensure(len(subset)==stats['n'] and sum(int(x['label']) for x in subset)==stats['true'] and
               len({x['record'] for x in subset})==stats['records'],f'{role} stats mismatch')
    return {role:len(events[role]) for role in sorted(roles)}


def verify_checkpoint_metadata(cal:Path, model_provenance:list, seeds:list, scaler_sha:str,
                               b1, device):
    """Require EXACT SHA256 from policy provenance and matching quality scaler, not prior B1-full models."""
    import torch
    ensure(len(model_provenance)==len(seeds), 'Checkpoint count mismatch')
    records=[]
    for ref,seed in zip(model_provenance,seeds):
        f=cal/f'seed_{seed}'/'best_model.pt'
        ensure(f.is_file(), f'Missing Train-internal best_model.pt for seed {seed}: {f}')
        ensure(sha(f)==ref['checkpoint_sha256'], f'Wrong checkpoint SHA: seed {seed}')
        ck=torch.load(f,map_location=torch.device(device),weights_only=True)
        ensure(ck.get('quality_mode')=='full' and ck.get('seed')==seed and ck.get('best_epoch')==ref['best_epoch'],
               f'Wrong checkpoint model metadata: seed {seed}')
        ensure(ck.get('scaler_sha256')==scaler_sha, f'Wrong checkpoint scaler: seed {seed}')
        ensure(ck.get('model_version')=='1.0.0' and ck.get('b0_reference_sha256')==EXPECTED_B0,
               f'Wrong B1 version/reference: seed {seed}')
        ensure(tuple(ck.get('channels',()))==CHANNELS and tuple(ck.get('features',()))==tuple(b1.FEATURES),
               f'Wrong channels/features: seed {seed}')
        model=b1.build_network().to(device)
        model.load_state_dict(ck['state_dict'],strict=True)
        records.append({'seed':seed,'best_epoch':ck['best_epoch'],'checkpoint_sha256':sha(f),'scaler_sha256':ck['scaler_sha256']})
    return records


def analyze_events(events:list[dict],policy:dict, b0, policy_module):
    import numpy as np
    ensure(len(events)==490, 'Validation length must be 490')
    labels=Counter(int(r['label']) for r in events)
    ensure(labels=={0:350,1:140}, 'Unexpected Validation label counts')
    selected=[{**r,'review_candidate':int(policy_module.flagged(r,policy)),
               'action':'additional_manual_review_candidate' if policy_module.flagged(r,policy)
                        else 'no_additional_review_flag'} for r in events]
    metrics=policy_module.policy_metrics(events,policy)
    y=np.asarray([int(r['label']) for r in events])
    score=np.asarray([float(r['baseline_score']) for r in events])
    bmet=b0.metrics(y,score)
    metrics['unreviewed_predicted_negative_fn']=sum(int(r['baseline_fn']) for r in selected if not r['review_candidate'])
    ensure(metrics['fn_unreviewed']==metrics['nonreviewed_fn_count'] and
           metrics['baseline_fn']==bmet['fn'] and metrics['baseline_fp']==bmet['fp'],
           'Policy metrics contradict baseline confusion matrix')
    return selected,metrics,bmet


def run(args):
    import torch
    policy_path = Path(args.policy_script).expanduser().resolve()
    cal=Path(args.calibration_run).expanduser().resolve()
    for f in (args.b0_script,args.b1_script,args.b2_script,policy_path,args.official_events,
              args.train_run,args.val_run,cal):
        ensure(Path(f).exists(), f'Input missing: {f}')
    import importlib.util
    def module(path,name):
        spec=importlib.util.spec_from_file_location(name,str(path))
        ensure(spec is not None and spec.loader is not None, f'Failed module load: {path}')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        return mod
    ensure(sha(args.b0_script)==EXPECTED_B0 and sha(args.b1_script)==EXPECTED_B1 and
           sha(args.b2_script)==EXPECTED_B2 and sha(policy_path)==EXPECTED_POLICY,
           'Baseline/policy source code hash changed')
    b0=module(args.b0_script,'vtac_b0_consistent')
    b1=module(args.b1_script,'vtac_b1_consistent')
    b2=module(args.b2_script,'vtac_b2_consistent')
    policy_module=module(policy_path,'vtac_b2_policy_consistent')
    ensure(getattr(policy_module,'EXPECTED_B0',None)==EXPECTED_B0 and
           getattr(policy_module,'EXPECTED_B1',None)==EXPECTED_B1 and
           getattr(policy_module,'EXPECTED_B2',None)==EXPECTED_B2 and
           getattr(policy_module,'VERSION',None)=='0.1.0', 'Unrecognized policy module')
    pdoc, split, seeds, scaler = inspect_calibration(cal,args.official_events,args.b0_script,
                                                   args.b1_script,args.b2_script,policy_module)
    audit,issues,train,val=b0.audit_both(args.train_run,args.val_run,args.official_events)
    ensure(not issues, f'NPZ audit issues: {issues[:2]} (total {len(issues)})')
    ensure(len(train)==4006 and len(val)==490, 'Incorrect Train/Validation size')
    ensure(audit['train']['source_run_id']==split['source_train_id'] and
           audit['val']['source_run_id']=='run_20261117T022516Z_ebc0c005', 'Unexpected source preprocess IDs')
    ensure(sha(args.train_run/'preprocess_channel_metrics.csv')==split['source_train_quality_sha256'],
           'Train source quality CSV changed')
    validate_split(train,val,cal/'train_group_split.csv',split)
    val, val_qaudit=b1.quality_audit(args.val_run,val,'val')
    ensure(val_qaudit['quality_file_sha256']==EXPECTED_VAL_QUALITY,'Validation quality SHA changed')
    val=b1.add_scaled(val,scaler,'full')
    dev=torch.device(args.device)
    if dev.type=='cuda':ensure(torch.cuda.is_available(),'CUDA unavailable')
    checkpoint_list=verify_checkpoint_metadata(cal,pdoc['provenance']['models'],seeds,
                                               sha(cal/'quality_scaler.json'),b1,dev)
    # Existing policy function does frozen 3-seed channel ablations on supplied Validation rows.
    ablated_rows=policy_module.infer_calibration(b1,b2,val,seeds,cal,dev,args.batch_size)
    events=policy_module.flatten_ablation(ablated_rows,490)
    ensure(set(r['event'] for r in events)=={r['event'] for r in val},'Validation event mismatch')
    selected,metrics,bmet=analyze_events(events,pdoc['chosen_policy'],b0,policy_module)
    unreviewed_fn=[r for r in selected if r['label']==1 and r['baseline_fn']==1 and not r['review_candidate']]
    reviewed_fn=[r for r in selected if r['label']==1 and r['baseline_fn']==1 and r['review_candidate']]
    # Check cohort and controls BEFORE creating output directory.
    out=args.out.expanduser().resolve()
    ensure(not out.exists(),'Output folder exists; choose a new path to preserve older runs')
    out.mkdir(parents=True,exist_ok=False)
    ab_cols=['event','record','label','drop_channel','status','baseline_mean_score','ablated_mean_score',
             'abs_score_change','prediction_flip','original_mask']
    save_csv(out/'consistent_validation_ablation_events.csv',ablated_rows,ab_cols)
    save_csv(out/'consistent_validation_policy_events.csv',selected,list(selected[0]))
    save_csv(out/'consistent_validation_unreviewed_fn.csv',unreviewed_fn,list(selected[0]))
    save_csv(out/'consistent_validation_reviewed_fn.csv',reviewed_fn,list(selected[0]))
    run_info={'status':'TRAIN_INTERNAL_CHECKPOINTS_FROZEN_POLICY_APPLIED_TO_DEVELOPMENT_VALIDATION',
             'script_version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
             'validation_events':490,'validation_true':140,'validation_false':350,
             'fit_checkpoint_calibration_split_counts':{'fit':2606,'checkpoint':600,'calibration':800},
             'model':'B1-full three independently Train FIT/CHECKPOINT selected seed checkpoints',
             'seeds':seeds,'checkpoints':checkpoint_list,'quality_scaler_sha256':sha(cal/'quality_scaler.json'),
             'policy_config_sha256':sha(cal/'policy_config.json'),
             'split_manifest_sha256':sha(cal/'split_manifest.json'),
             'calibration_summary_sha256':sha(cal/'calibration_summary.json'),
             'official_events_sha256':sha(args.official_events),
             'train_run_id':audit['train']['source_run_id'],'val_run_id':audit['val']['source_run_id'],
             'validation_quality_sha256':val_qaudit['quality_file_sha256'],
             'policy_used_unchanged':pdoc['chosen_policy'],
             'selected_train_calibration_metrics_not_independent':pdoc['calibration_metrics_optimistically_selected'],
             'validation_metrics_development_only':{'baseline_classification':bmet,'policy':metrics},
             'unreviewed_false_negative_events':len(unreviewed_fn),
             'test_used':False,
             'limitations':[
               'Validation previously used in exploratory method design, so evaluation is not prospectively blinded.',
               'Scores from weighted-BCE model are not calibrated clinical probabilities.',
               'Artificial zero-mask channel ablation is not equivalent to sensor malfunction.',
               'Review flag is ADDITIONAL REVIEW ONLY; absence of flag NEVER authorizes alarm silencing.',
               'Five officially excluded Validation events remain outside these 490 evaluated events.',
               'Policy selected on the same Train POLICY-CAL cohort: calibration metrics are optimistically selected.',
             ]}
    save_json(out/'consistent_validation_summary.json',run_info)
    manifest={'script_sha256':sha(Path(__file__).resolve()),
              'source_policy_script_sha256':sha(policy_path),'source_b0_sha256':sha(args.b0_script),
              'source_b1_sha256':sha(args.b1_script),'source_b2_sha256':sha(args.b2_script),
              'policy_config_sha256':run_info['policy_config_sha256'],
              'input_split_manifest_sha256':run_info['split_manifest_sha256'],
              'output_hashes':{f.name:sha(f) for f in out.iterdir() if f.is_file()},
              'test_used':False,'status':'COMPLETED'}
    save_json(out/'consistent_validation_manifest.json',manifest)
    print('[B2 CONSISTENT EVAL] COMPLETED',out,flush=True)
    print('[B2 CONSISTENT EVAL] baseline FN=',bmet['fn'],'FP=',bmet['fp'],
          'review=',metrics['review_count'],'FN reviewed=',metrics['fn_reviewed'],
          'FN unreviewed=',metrics['fn_unreviewed'],flush=True)
    return run_info


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ['b0-script','b1-script','b2-script','policy-script','train-run','val-run',
                'official-events','calibration-run','out']:
        p.add_argument('--'+opt,required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args(argv)
    if args.batch_size<1:p.error('batch size must be positive')
    try:run(args)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError,AssertionError,IndexError) as e:
        print('[B2 CONSISTENT EVAL ERROR]',type(e).__name__,str(e),file=sys.stderr)
        sys.exit(2)

if __name__=='__main__':main()
