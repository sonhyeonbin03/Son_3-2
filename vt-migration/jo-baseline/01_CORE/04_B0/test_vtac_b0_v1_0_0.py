"""Synthetic-only B0 tests; do not report resulting accuracy as VTaC performance."""
import importlib.util
import json
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SRC=Path(__file__).resolve().parents[1]/'vtac_b0_v1.0.0.py'
spec=importlib.util.spec_from_file_location('vtac_b0',SRC)
b0=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b0)


def make_dataset(root, ntrain=4, nval=4, include_excluded=True):
    official=[]
    folders=[]
    for split,n in [('train',ntrain),('val',nval)]:
        folder=root/split;folder.mkdir();(folder/'events').mkdir()
        rows=[]
        for i in range(n):
            record=('t' if split=='train' else 'v') + f'{i:05d}'
            event=record+'_0001'
            label='TRUE' if i%2==0 else 'FALSE'
            mask=np.array([1,1,1],dtype=np.uint8) if i%2==0 else np.array([1,0,1],dtype=np.uint8)
            x=np.zeros((3,2500),dtype=np.float32)
            rng=np.random.default_rng(i+1+(1 if split=='val' else 0))
            for j in range(3):
                if mask[j]:x[j]=rng.normal(0,.5,2500).astype(np.float32)
            np.savez_compressed(folder/'events'/f'{event}.npz',x=x,mask=mask,
                                event=np.array(event),channels=np.array(b0.CHANNELS),split=np.array(split))
            rows.append({'event':event,'record':record,'split':split,'final_decision':label,'ok':'True',
                         'status':'ok','exclusion_reason':'','error':'','ecg_ii_mask':int(mask[0]),
                         'ecg_v_mask':int(mask[1]),'ppg_mask':int(mask[2]),'usable_channels':int(mask.sum()),
                         'npz':f'events/{event}.npz'})
            official.append({'record':record,'event':event,'split':split,'final_decision':label})
        if include_excluded:
            i=n;record=('t' if split=='train' else 'v')+f'{i:05d}';event=record+'_0001'
            rows.append({'event':event,'record':record,'split':split,'final_decision':'FALSE','ok':'False',
                         'status':'excluded','exclusion_reason':'no_usable_fixed_ecg_ii_or_v','error':'',
                         'ecg_ii_mask':0,'ecg_v_mask':0,'ppg_mask':1,'usable_channels':1,'npz':''})
            official.append({'record':record,'event':event,'split':split,'final_decision':'FALSE'})
        b0.write_csv(folder/'preprocess_event_summary.csv',rows,list(rows[0]))
        summary={'run_id':'synthetic_'+split,'version':'1.0.2','split':split,'channels':list(b0.CHANNELS),
                 'sample_rate_hz':250.0,'window_seconds':[290,300],'events_requested':len(rows),
                 'events_ok':n,'events_excluded':int(include_excluded),'events_failed':0}
        (folder/'summary.json').write_text(json.dumps(summary),encoding='utf-8')
        (folder/'run_manifest.json').write_text(json.dumps({'run_id':'synthetic_'+split,'input_event_count':len(rows)}),encoding='utf-8')
        folders.append(folder)
    b0.write_csv(root/'official.csv',official,['record','event','split','final_decision'])
    return *folders,root/'official.csv'


def test_actual_npz_structures_match_preprocessor_output():
    for event, mask in [('003c13_0115',(1,1,1)),('0372d9_0144',(1,0,1)),('01d569_0333',(1,1,0))]:
        p=Path('/mnt/data')/(event+'.npz')
        if not p.exists():pytest.skip('Historical 12 NPZ samples unavailable')
        row={'event':event,'ecg_ii_mask':mask[0],'ecg_v_mask':mask[1],'ppg_mask':mask[2]}
        assert b0.verify_npz(p,row,'train')==[]


def test_normal_synthetic_audit(tmp_path):
    train,val,official=make_dataset(tmp_path)
    stats,issues,t,v=b0.audit_both(train,val,official)
    assert stats['audit_status']=='PASS'
    assert not issues and len(t)==4 and len(v)==4
    assert stats['train']['status_counts']['excluded']==1


def test_missing_npz_fails(tmp_path):
    train,val,official=make_dataset(tmp_path)
    next((train/'events').glob('*.npz')).unlink()
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any(i['code']=='npz_missing' for i in issues)


def test_corrupt_mask_detected(tmp_path):
    train,val,official=make_dataset(tmp_path)
    f=next((train/'events').glob('*.npz'))
    with np.load(f,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    d['mask']=np.array([0,0,0],dtype=np.uint8)
    np.savez_compressed(f,**d)
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any('mask_csv_mismatch' in i['code'] for i in issues)


def test_official_label_mismatch_detected(tmp_path):
    train,val,official=make_dataset(tmp_path)
    rows=b0.read_csv(official)
    rows[0]['final_decision']='FALSE'
    b0.write_csv(official,rows,list(rows[0]))
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any(x['code']=='label_mismatch_official' for x in issues)


def test_missing_official_event_detected(tmp_path):
    train,val,official=make_dataset(tmp_path)
    rows=b0.read_csv(official)
    rows.append({'record':'t99999','event':'t99999_0001','split':'train','final_decision':'TRUE'})
    b0.write_csv(official,rows,list(rows[0]))
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any(x['code']=='official_event_missing_from_run' for x in issues)


def test_train_validation_record_leak_detected(tmp_path):
    train,val,official=make_dataset(tmp_path)
    tr=b0.read_csv(train/'preprocess_event_summary.csv')
    vl=b0.read_csv(val/'preprocess_event_summary.csv')
    vl[0]['record']=tr[0]['record']
    b0.write_csv(val/'preprocess_event_summary.csv',vl,list(vl[0]))
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any(i['code']=='official_record_or_split_mismatch' for i in issues)


def test_masked_channel_nonzero_detected(tmp_path):
    train,val,official=make_dataset(tmp_path)
    f=sorted((train/'events').glob('*.npz'))[1]  # channel V masked
    with np.load(f,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    assert d['mask'][1]==0
    d['x'][1,:]=.1
    np.savez_compressed(f,**d)
    _,issues,_,_=b0.audit_both(train,val,official)
    assert any('masked_channel_nonzero' in i['code'] for i in issues)


def test_excluded_ppg_mask_valid(tmp_path):
    train,val,official=make_dataset(tmp_path)
    stats,issues,_,_=b0.audit_both(train,val,official)
    assert stats['audit_status']=='PASS' and not issues


def test_network_forward_and_mask_ablation():
    torch=pytest.importorskip('torch')
    torch.manual_seed(1)
    model=b0.build_network().eval()
    x=torch.randn(2,3,2500)
    mask=torch.tensor([[1.,1.,1.],[1.,0.,1.]])
    with torch.no_grad():
        a=model(x,mask)
        x[1,1,:]=1000. # ignored masked channel, output should be identical
        b=model(x,mask)
    assert a.shape==(2,) and torch.isfinite(a).all()
    assert torch.allclose(a,b,atol=1e-6)


def test_metrics_known_confusion():
    m=b0.metrics(np.array([1,1,0,0]),np.array([.8,.2,.4,.9]))
    assert (m['tp'],m['tn'],m['fp'],m['fn'])==(1,1,1,1)
    assert m['sensitivity']==m['specificity']==.5


def test_synthetic_training_smoke(tmp_path):
    torch=pytest.importorskip('torch')
    torch.set_num_threads(1)
    train,val,official=make_dataset(tmp_path)
    stats,issues,t,v=b0.audit_both(train,val,official)
    assert not issues
    out=tmp_path/'model';out.mkdir()
    args=SimpleNamespace(seed=42,epochs=1,batch_size=2,lr=.001,device='cpu')
    result=b0.train_model(t,v,args,out)
    assert result['status']=='trained' and result['best_epoch']==1
    assert (out/'best_model.pt').exists()
    assert len(b0.read_csv(out/'validation_predictions.csv'))==4
