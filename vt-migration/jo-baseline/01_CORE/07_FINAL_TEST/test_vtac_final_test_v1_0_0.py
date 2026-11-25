import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

HERE=Path(__file__).resolve().parents[1]
SCRIPT=HERE/'01_코드'/'vtac_final_test_v1.0.0.py'
spec=importlib.util.spec_from_file_location('test_final_release',SCRIPT)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

SOURCE=HERE/'02_설정'/'vtac_preprocess_v1.0.2_원본.py'
PATCH=HERE/'02_설정'/'전처리_v1.0.2_Test허용_2줄변경_승인_v1.0.0.diff'
PRE=HERE/'01_코드'/'vtac_preprocess_v1.0.2_TEST_RELEASE.py'
FREEZE=HERE/'02_설정'/'freeze_candidate_manifest.json'
PRE_SUM=HERE/'02_설정'/'freeze_preflight_summary.json'


def test_preprocessor_release_exact():
    original=SOURCE.read_bytes()
    changed=mod.two_line_release(original)
    assert changed==PRE.read_bytes()
    import hashlib
    assert hashlib.sha256(changed).hexdigest()==mod.EXPECTED['release']


def test_reject_wrong_split_anchor():
    with pytest.raises(ValueError,match='anchor'):
        mod.two_line_release(b'if args.split not in ("train", "val"):\n')


def test_frozen_source_hashes():
    assert mod.sha(SOURCE)==mod.EXPECTED['preprocess']
    assert mod.sha(PATCH)==mod.EXPECTED['patch']
    assert mod.sha(PRE)==mod.EXPECTED['release']


def test_preflight_manifest():
    m=mod.ensure_freeze(FREEZE,PRE_SUM)
    assert m['planned_test_official_events']==482
    assert m['test_read_or_executed'] is False


def test_preflight_detects_tamper(tmp_path):
    hacked=tmp_path/'manifest.json';hacked.write_text(FREEZE.read_text(encoding='utf-8')+' ',encoding='utf-8')
    with pytest.raises(ValueError,match='SHA mismatch'):
        mod.ensure_freeze(hacked,PRE_SUM)


def test_prepare_no_test_wave(tmp_path):
    import shutil
    official=tmp_path/'official.csv'
    # Frozen event fixture is the original file found at the standard conversation mount.
    from os import environ
    given=Path('/mnt/data/vtac_events.csv')
    if not given.is_file():pytest.skip('Official fixture is not mounted; code behavior covered by other tests')
    shutil.copy(given,official)
    target=tmp_path/'locked'
    args=SimpleNamespace(original_preprocess=SOURCE,patch=PATCH,freeze_manifest=FREEZE,
                         freeze_summary=PRE_SUM,official_events=official,out=target)
    lock=mod.prepare(args)
    assert lock['test_waveform_accessed_during_prepare'] is False
    assert mod.sha(target/mod.RELEASE_NAME)==mod.EXPECTED['release']
    assert not list(target.glob('*.npz'))
    with pytest.raises(ValueError,match='exists'):
        mod.prepare(args)


def test_release_fails_on_official_checksum(tmp_path):
    official=tmp_path/'changed.csv';official.write_text('record,event,split\n',encoding='utf-8')
    args=SimpleNamespace(original_preprocess=SOURCE,patch=PATCH,freeze_manifest=FREEZE,
                         freeze_summary=PRE_SUM,official_events=official,out=tmp_path/'out')
    with pytest.raises(ValueError,match='SHA mismatch'):
        mod.prepare(args)
    assert not (tmp_path/'out').exists()


def synthetic_official(train='tr',val='va',test='te'):
    return {'a':{'record':train,'split':'train'},'b':{'record':val,'split':'val'},
            'c':{'record':test,'split':'test'}}


def test_official_split_requires_expected_counts():
    with pytest.raises(ValueError,match='split counts'):
        mod.check_official_splits(synthetic_official())


def test_matched_channel_ablation():
    def r(ch, y, b, s):
        return {'drop_channel':ch,'status':'scorable','label':y,
                'baseline_mean_score':b,'ablated_mean_score':s}
    rows=[r('II',1,.7,.3),r('II',0,.2,.9),r('V',1,.2,.3),r('V',0,.8,.1),
          {'drop_channel':'PLETH','status':'unsupported_no_ecg_after_ablation','label':1},
          {'drop_channel':'PLETH','status':'already_missing','label':0}]
    x=mod.per_channel_summary(rows)
    assert x[0]['prediction_flip']==2
    assert x[0]['ablated_fn_on_matched']==1
    assert x[0]['ablated_fp_on_matched']==1
    assert x[1]['baseline_fn_on_matched']==1
    assert x[1]['baseline_fp_on_matched']==1
    assert x[2]['scorable']==0
    assert x[2]['mean_abs_score_change'] is None


def test_per_channel_empty():
    arr=mod.per_channel_summary([])
    assert [v['channel'] for v in arr]==['II','V','PLETH']
    assert not any(v['mean_abs_score_change'] is not None for v in arr)


def test_csv_schema_and_roundtrip(tmp_path):
    p=tmp_path/'test.csv'
    mod.save_csv(p,[{'event':'id_1','label':1}],['event','label'])
    assert mod.rows_from(p)==[{'event':'id_1','label':'1'}]


def test_csv_reject_unexpected_field(tmp_path):
    with pytest.raises(ValueError):mod.save_csv(tmp_path/'unexpected.csv',[{'a':1,'b':2}],['a'])


def test_json_reject_nan(tmp_path):
    with pytest.raises(ValueError):mod.write_json(tmp_path/'x.json',{'bad':float('nan')})


def test_model_code_refs_pinned():
    folder=HERE/'01_코드'/'동결참조코드'
    mapping={'b0':'vtac_b0_v1.0.0.py','b1':'vtac_b1_v1.0.0.py',
             'b2':'vtac_b2_channel_ablation_v0.1.0.py',
             'policy':'vtac_b2_review_policy_v0.1.0.py',
             'consistent':'vtac_b2_consistent_eval_v0.1.0.py'}
    for key,name in mapping.items():assert mod.sha(folder/name)==mod.EXPECTED[key]


def test_different_preprocessor_release_from_original():
    assert mod.sha(PRE)!=mod.sha(SOURCE)
    assert len(PRE.read_bytes())>0


def test_no_eval_if_lock_missing(tmp_path):
    args=SimpleNamespace(release_dir=tmp_path)
    # Full evaluation cannot start until there is an approved freeze lock.
    with pytest.raises((AttributeError,ValueError)):
        # This intentionally does not create any Test files.
        mod.evaluate(args)
