#!/usr/bin/env python3
"""VTaC final-Test FREEZE CANDIDATE preflight: never opens or scores Test.

It validates the exact FIT/CHECKPOINT-calibrated B1-full 3-seed model,
quality scaler, policy, source modules, Train/Validation provenance and
published two-line test-only preprocess release patch. Does NOT authorize or
execute a Test evaluation. Draft output is READY_FOR_HUMAN_FREEZE_APPROVAL.
"""
from __future__ import annotations
import argparse
import csv
import difflib
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

VERSION = "0.1.0"
EXPECTED_HASHES = {
    "preprocess_v1_0_2": "6b54213cff184eb858dfc8c05c33a5e3be60757abf72a33fbbf2f55463bc8854",
    "b0": "087fe0d0ed7b7304da49785bb754f2cac99caaf0f49abeb8d32799c26428ddfc",
    "b1": "8ea5a0ee5b3b451459ee3aefbff06338a353d13249b8d8a116f4c8a84b03bce4",
    "b2": "8174b2d6975fa5f75f45a15d6c9162776845d496b6ddba72f65c47205d25aab8",
    "policy": "f13201b2a8bac16e049a8ec6fc0f242ebe1d5aaca7ad780c7b1bdddcf5509de8",
    "consistent_eval": "feefd04c36673777dd5fb4b8c68a0c7caa5e40e4716fa6f1e7cd13657cddc98a",
    "official_events": "164e9ad007bad897efe1e69a934941285d198da4e7c7d7b0ae7254ba61a65e7f",
    "val_quality": "4713676004a28030fb3e7f8a61c49e500dd343bfff9e8a15daaa1c5421922ded",
    "train_quality": "35b8b9b4da0778b1015a227779d05197fc6533e52b67f1f6499b9303f5d0a8ff",
    "policy_config": "fab18775f67e8d07fd7c633a60932a63d923aeedceafb16ddc6631ab6f536ca6",
    "split_manifest": "4062253cb0d7bbe77996c24020e0ec9fd274b97fb1461f5c77022097515df511",
    "calibration_summary": "1a1b74a70a167d452dba17ed724aeccc019befb47f869456dc40a53e5decc403",
    "fit_quality_scaler": "a28801642ee30e985d4701ece5ab563e2df2553f66d891d6082fc3e942c4cc46",
}
CHECKPOINTS = {
    42: "3b71e42747d834989e8141d17b05a01e8f738702658156c9588a9c9958bec10c",
    52: "6eab1649467ff358b089a719f4c02813750a3e2c1e14cb495db15a5a2dc80236",
    62: "8815d21cb31ee13ba6e87d8daf3966188943290ae3c560156d8b7f3d9a9eb744",
}
FROZEN_POLICY = {"use_flip": False, "delta_threshold": 0.35,
                 "margin_threshold": 0.12, "unsupported_is_review": True,
                 "base_threshold": 0.5}
SOURCE_GUARD = 'if args.split not in ("train", "val"):'
TARGET_GUARD = 'if args.split not in ("test",):'
SOURCE_ARG = 'p.add_argument("--split", choices=["train", "val"], default="train", help="test split deliberately unavailable")'
TARGET_ARG = 'p.add_argument("--split", choices=["test"], default="test", help="test-only controlled release; run only after signed freeze")'


def sha(path: Path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def test_only_release(source: str) -> str:
    """Only two source lines may differ. Does not run the released program."""
    for old in (SOURCE_GUARD, SOURCE_ARG):
        require(source.count(old)==1, f'Expected exactly one frozen preprocessor line: {old}')
    return source.replace(SOURCE_GUARD,TARGET_GUARD).replace(SOURCE_ARG,TARGET_ARG)


def patch_text(source:str)->str:
    target=test_only_release(source)
    require(len([1 for a,b in zip(source.splitlines(),target.splitlines()) if a!=b])==2,
            'Unexpected Test release delta size')
    return ''.join(difflib.unified_diff(source.splitlines(keepends=True),
                    target.splitlines(keepends=True),
                    fromfile='vtac_preprocess_v1.0.2.py',
                    tofile='vtac_preprocess_v1.0.2_TEST_RELEASE_PATCHED.py'))


def check_sha(file:Path, expected:str, label:str, result:dict):
    require(file.is_file(), f'{label}: missing file {file}')
    digest=sha(file)
    require(digest==expected, f'{label}: SHA mismatch; expected {expected}, found {digest}')
    result[label]=digest


def load_rows(path):
    with Path(path).open('r',newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def verify_group_split(path:Path, splitdoc:dict):
    rows=load_rows(path)
    require(len(rows)==4006, 'Group split must contain 4006 eligible Train events')
    require({k for k in ('event','record','role','label')}.issubset(rows[0]),'Bad group split columns')
    group={};events=set();counts={role:{'n':0,'true':0,'records':set()} for role in ('fit','checkpoint','calibration')}
    for r in rows:
        role=r['role'];rec=r['record'];ev=r['event'];label=int(r['label'])
        require(role in counts and label in (0,1) and rec, 'Invalid split role/label/record')
        require(ev not in events and ev.startswith(rec+'_'), 'Duplicate or incompatible event')
        require(rec not in group or group[rec]==role, 'Record ID leakage across internal splits')
        group[rec]=role;events.add(ev)
        counts[role]['n']+=1;counts[role]['true']+=label;counts[role]['records'].add(rec)
    require(len(group)==1794,'Unexpected record count')
    for role,s in counts.items():
        original=splitdoc['stats'][role]
        require(s['n']==original['n'] and s['true']==original['true'] and
                len(s['records'])==original['records'],f'{role} statistics differ from frozen split')
    return {k:{'events':s['n'],'TRUE':s['true'],'record_ids':len(s['records'])} for k,s in counts.items()}


def verify_checkpoint_files(cal:Path, policy:dict):
    import torch
    summaries=[]
    models=policy['provenance']['models']
    require([m['seed'] for m in models]==[42,52,62],'Unexpected model seed list')
    for m in models:
        seed=m['seed'];ckpt=cal/f'seed_{seed}'/'best_model.pt'
        digest=sha(ckpt) if ckpt.is_file() else None
        require(digest==CHECKPOINTS[seed]==m['checkpoint_sha256'], f'seed_{seed}: checkpoint hash mismatch/missing')
        obj=torch.load(ckpt,map_location='cpu',weights_only=True)
        require(obj['seed']==seed and obj['quality_mode']=='full',f'seed_{seed}: seed/mode mismatch')
        require(obj['best_epoch']==m['best_epoch']==22, f'seed_{seed}: epoch mismatch')
        require(obj['scaler_sha256']==EXPECTED_HASHES['fit_quality_scaler'], f'seed_{seed}: scaler mismatch')
        require(obj['model_version']=='1.0.0' and obj['b0_reference_sha256']==EXPECTED_HASHES['b0'],
                f'seed_{seed}: model version mismatch')
        require(tuple(obj['channels'])==('II','V','PLETH'),f'seed_{seed}: channel mismatch')
        summaries.append({'seed':seed,'best_epoch':22,'sha256':digest})
    return summaries


def preflight(args):
    checks={}
    for key,field in [('preprocess_v1_0_2','preprocess_script'),('b0','b0_script'),
                      ('b1','b1_script'),('b2','b2_script'),('policy','policy_script'),
                      ('consistent_eval','consistent_eval_script'),('official_events','official_events')]:
        check_sha(getattr(args,field),EXPECTED_HASHES[key],key,checks)
    release_source=args.preprocess_script.read_text(encoding='utf-8')
    expected_patch=patch_text(release_source)
    require(args.release_patch.is_file() and args.release_patch.read_text(encoding='utf-8')==expected_patch,
            'Test release diff changed: two-line source patch is not identical')
    release_digest=hashlib.sha256(test_only_release(release_source).encode('utf-8')).hexdigest()
    cal=args.calibration_run
    for key,name in [('policy_config','policy_config.json'),('split_manifest','split_manifest.json'),
                     ('calibration_summary','calibration_summary.json'),('fit_quality_scaler','quality_scaler.json')]:
        check_sha(cal/name,EXPECTED_HASHES[key],key,checks)
    check_sha(cal/'fit_only_quality_scaler.json',EXPECTED_HASHES['fit_quality_scaler'],'fit_only_quality_scaler',checks)
    config=read_json(cal/'policy_config.json');split=read_json(cal/'split_manifest.json');csum=read_json(cal/'calibration_summary.json')
    require(config['chosen_policy']==FROZEN_POLICY and config['status']=='TRAIN_INTERNAL_CALIBRATION_COMPLETE',
            'Policy settings changed')
    require(config['maximum_review_fraction']==0.4 and config['policy_selection_status']=='within_predeclared_budget',
            'Wrong policy selection/budget')
    require(config['provenance']['validation_used_for_policy_selection'] is False and
            config['provenance']['test_used'] is False, 'Policy provenance indicates Test/Validation tuning')
    require(config['provenance']['split_manifest_sha256']==EXPECTED_HASHES['split_manifest'],
            'Policy provenance split mismatch')
    require(config['provenance']['official_events_sha256']==EXPECTED_HASHES['official_events'],
            'Policy official-event source mismatch')
    require(config['provenance']['epochs']==24 and config['provenance']['seeds']==[42,52,62],
            'Unrecognized model experiment')
    require(csum['selected']==FROZEN_POLICY and csum['selected_calibration_metrics']==
            config['calibration_metrics_optimistically_selected'], 'Calibration metrics or policy mismatch')
    require(split['source_train_id']=='run_20261117T015638Z_74e8607a' and
            split['n']==4006 and split['n_records']==1794, 'Train split identity mismatch')
    check_sha(cal/'train_group_split.csv',split['split_assignments_sha256'],'train_group_split',checks)
    check_sha(cal/'train_calibration_ablation_events.csv',config['provenance']['calibration_ablation_sha256'],
              'calibration_ablation',checks)
    groups=verify_group_split(cal/'train_group_split.csv',split)
    check_sha(args.train_run/'preprocess_channel_metrics.csv',EXPECTED_HASHES['train_quality'],'train_quality',checks)
    check_sha(args.val_run/'preprocess_channel_metrics.csv',EXPECTED_HASHES['val_quality'],'val_quality',checks)
    train_summary=read_json(args.train_run/'summary.json');val_summary=read_json(args.val_run/'summary.json')
    require(train_summary['run_id']==split['source_train_id'] and train_summary['split']=='train' and
            (train_summary['events_requested'],train_summary['events_ok'],train_summary['events_excluded'],train_summary['events_failed'])==(4060,4006,54,0),
            'Train cohort mismatch')
    require(val_summary['run_id']=='run_20261117T022516Z_ebc0c005' and val_summary['split']=='val' and
            (val_summary['events_requested'],val_summary['events_ok'],val_summary['events_excluded'],val_summary['events_failed'])==(495,490,5,0),
            'Validation cohort mismatch')
    for key,root in [('Train',args.train_run),('Validation',args.val_run)]:
        manifest=read_json(root/'run_manifest.json')
        require(manifest['script_sha256']==EXPECTED_HASHES['preprocess_v1_0_2'] and
                manifest['events_csv_sha256']==EXPECTED_HASHES['official_events'],
                f'{key} original preprocess version provenance mismatch')
    # Validation evidence is read-only; it is NOT a Test evaluation.
    existing=args.consistent_validation_run
    val_metrics=read_json(existing/'consistent_validation_summary.json')
    vm=read_json(existing/'consistent_validation_manifest.json')
    require(val_metrics['validation_events']==490 and val_metrics['test_used'] is False,
            'Existing Validation summary is not the frozen source')
    require(val_metrics['policy_used_unchanged']==FROZEN_POLICY and
            val_metrics['quality_scaler_sha256']==EXPECTED_HASHES['fit_quality_scaler'] and
            val_metrics['policy_config_sha256']==EXPECTED_HASHES['policy_config'],
            'Validation model/policy provenance mismatch')
    require(val_metrics['validation_metrics_development_only']['policy']['review_count']==187 and
            val_metrics['validation_metrics_development_only']['policy']['fn_unreviewed']==9,
            'Unrecognized reference Validation summary')
    require(vm['status']=='COMPLETED' and vm['test_used'] is False,
            'Validation result manifest invalid')
    for name,digest in vm['output_hashes'].items():
        check_sha(existing/name,digest,'validation:'+name,checks)
    require(val_metrics['checkpoints'] and
            {x['seed']:x['checkpoint_sha256'] for x in val_metrics['checkpoints']}==CHECKPOINTS,
            'Frozen Validation checkpoints differ')
    checkpoints=verify_checkpoint_files(cal,config)
    out=args.out.resolve();require(not out.exists(),f'Output folder already exists: {out}')
    result={'freeze_schema_version':VERSION,
      'status':'READY_FOR_HUMAN_FREEZE_APPROVAL_NOT_AUTHORIZED_FOR_TEST',
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'test_read_or_executed':False,
      'source':'B1-full FIT/CHECKPOINT 3 seed + B2 policy calibrated only on POLICY-CAL',
      'preprocess_calculations':'v1.0.2 unchanged; proposed two-line test-only split-release diff not applied',
      'source_preprocess_sha256':EXPECTED_HASHES['preprocess_v1_0_2'],
      'proposed_release_sha256':release_digest,
      'release_patch_sha256':sha(args.release_patch),
      'code_hashes':{k:checks[k] for k in ['b0','b1','b2','policy','consistent_eval']},
      'data_hashes':{'official_events':checks['official_events'],'train_quality':checks['train_quality'],
                     'val_quality':checks['val_quality']},
      'calibration_hashes':{'policy_config':checks['policy_config'],'split_manifest':checks['split_manifest'],
                            'quality_scaler':checks['fit_quality_scaler']},
      'locked_models':checkpoints,
      'policy':FROZEN_POLICY,
      'review_budget_calibration_only':0.4,
      'train_group_split':groups,
      'prior_validation_reference':{'n_eligible':490,'n_excluded':5,'FN':19,'FN_reviewed':10,
                                     'FN_unreviewed':9,'review_count':187},
      'planned_test_official_events':482,
      'planned_test_eligible':None,
      'planned_test_excluded':None,
      'release_approval':'PENDING_HUMAN_REVIEW',
      'test_execution':'DISALLOWED_UNTIL_SEPARATELY_APPROVED',
      'limitations':['Validation used repeatedly in method development, not independent',
                     'Quality score is not calibrated clinical probability',
                     'Unflagged does not mean safe to silence an alarm',
                     'Actual official Test waveform eligibility has not been measured']}
    out.mkdir(parents=True,exist_ok=False)
    (out/'freeze_candidate_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'freeze_preflight_summary.json').write_text(json.dumps({'status':result['status'],
        'checked_source_file_count':len(checks),'checked_checkpoint_count':len(checkpoints),
        'test_used':False,'freeze_candidate_manifest_sha256':sha(out/'freeze_candidate_manifest.json')},
        ensure_ascii=False,indent=2),encoding='utf-8')
    print('[TEST FREEZE PREFLIGHT] PASS; Test NOT read. PENDING HUMAN FREEZE APPROVAL')
    print('[OUTPUT]',out)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('preprocess-script','release-patch','b0-script','b1-script','b2-script',
                'policy-script','consistent-eval-script','calibration-run','consistent-validation-run',
                'official-events','train-run','val-run','out'):
        p.add_argument('--'+key,required=True,type=Path)
    args=p.parse_args(argv)
    try: preflight(args)
    except (ValueError,FileNotFoundError,KeyError,OSError,TypeError,RuntimeError,ImportError) as e:
        print('[TEST FREEZE PREFLIGHT] FAIL:',type(e).__name__,str(e),file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':sys.exit(main())
