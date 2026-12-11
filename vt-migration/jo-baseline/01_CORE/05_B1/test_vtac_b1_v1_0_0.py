import importlib.util, sys, pathlib, csv, json, numpy as np, pytest
MODULE=pathlib.Path(__file__).parents[1]/'vtac_b1_v1.0.0.py'
spec=importlib.util.spec_from_file_location('b1_v100_tests',MODULE)
b1=importlib.util.module_from_spec(spec);spec.loader.exec_module(b1)

def create_case(tmp_path, corrupt=None):
    d=tmp_path/'run';d.mkdir()
    ev=[dict(event='aa_01',record='aa',split='train',status='ok',ecg_ii_mask='1',ecg_v_mask='0',ppg_mask='1'),
        dict(event='bb_02',record='bb',split='train',status='excluded',ecg_ii_mask='0',ecg_v_mask='0',ppg_mask='1')]
    q=[]
    for r in ev:
        for c,name in enumerate(b1.CHANNELS):
            mask=int(r[b1.MASK_FIELDS[c]])
            q.append(dict(event=r['event'],target_channel=name,mask=str(mask),finite_fraction='1',max_missing_run_s='0',
                          max_flatline_run_s='.12',outlier_fraction='.03',clip_fraction='.01'))
    if corrupt=='duplicate':q.append(dict(q[0]))
    if corrupt=='missing':q.pop()
    if corrupt=='mask':q[0]['mask']='0'
    if corrupt=='nan':q[0]['clip_fraction']='nan'
    b1.save_csv(d/'preprocess_event_summary.csv',ev,list(ev[0]))
    b1.save_csv(d/'preprocess_channel_metrics.csv',q,list(q[0]))
    return d,[dict(event='aa_01',record='aa',label=1,mask=(1,0,1),path=d/'events'/'aa_01.npz')]

def test_quality_audit_ok(tmp_path):
    d,rows=create_case(tmp_path);good,meta=b1.quality_audit(d,rows,'train')
    assert len(good)==1 and meta['metric_rows']==6
    assert good[0]['quality_raw'].shape==(3,5)
    assert np.all(good[0]['quality_raw'][1]==0)
    assert good[0]['quality_raw'][0,0]==1.

@pytest.mark.parametrize('cause',['duplicate','missing','mask','nan'])
def test_quality_audit_rejects(tmp_path,cause):
    d,rows=create_case(tmp_path,cause)
    with pytest.raises(ValueError):b1.quality_audit(d,rows,'train')

def test_train_only_scaler_invariance():
    train=[dict(quality_raw=np.array([[1,0,.1,.2,.3],[1,0,.1,.1,.1],[1,.1,.2,.3,.4]],dtype=np.float32),mask=(1,1,1)),
           dict(quality_raw=np.array([[1,0,.2,.4,.5],[1,0,.2,.2,.2],[1,.2,.3,.4,.5]],dtype=np.float32),mask=(1,1,1))]
    s=b1.fit_train_scaler(train)
    s2=b1.fit_train_scaler(train)
    assert s==s2 and s['fit_split']=='train'
    validation=np.ones((3,5),dtype=np.float32)*1e6
    before=json.dumps(s,sort_keys=True)
    q=b1.apply_scaler(validation,(1,0,1),s)
    assert np.all(q[1]==0) and np.all(np.isfinite(q))
    assert before==json.dumps(s,sort_keys=True)  # validation does not fit/update scaler

def test_quality_zero_ablation():
    row=dict(quality_raw=np.ones((3,5),np.float32),mask=(1,1,1))
    s=b1.fit_train_scaler([row])
    assert not np.any(b1.add_scaled([row],s,'zero')[0]['quality'])
    assert np.all(np.isfinite(b1.add_scaled([row],s,'full')[0]['quality']))

def test_network_shape_and_missing_mask():
    import torch
    torch.manual_seed(0)
    net=b1.build_network();net.eval()
    x=torch.randn((2,3,2500));mask=torch.tensor([[1,0,1],[1,1,1.]],dtype=torch.float32)
    q=torch.randn(2,3,5)
    with torch.no_grad():
        a=net(x,mask,q)
        x2=x.clone();x2[0,1,:]=20.
        q2=q.clone();q2[0,1,:]=19.
        b=net(x2,mask,q2)
    assert a.shape==(2,) and torch.allclose(a[0],b[0])
    with pytest.raises(ValueError):net(x[:,:,:200],mask,q)

def test_network_single_step():
    import torch
    net=b1.build_network();optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    x=torch.randn(3,3,2500);mask=torch.ones(3,3);q=torch.randn(3,3,5);y=torch.tensor([0.,1.,0.]);
    loss=torch.nn.BCEWithLogitsLoss()(net(x,mask,q),y);assert torch.isfinite(loss)
    loss.backward();optimizer.step()
    assert torch.isfinite(loss)

def test_b0_reference_hash_from_project_file():
    # Available only if same project reference exists; synthetic tests still portable on user PC.
    if not pathlib.Path('/mnt/data/_b0stability_tmp/01_버전별작업/4. B0 기본 CNN 개발/vtac_b0_v1.0.0.py').exists():return
    b0=b1.open_b0('/mnt/data/_b0stability_tmp/01_버전별작업/4. B0 기본 CNN 개발/vtac_b0_v1.0.0.py')
    assert b0.SHAPE==b1.SHAPE
    assert sum(p.numel() for p in b1.build_network().parameters())>sum(p.numel() for p in b0.build_network().parameters())

def test_source_consistency():
    assert b1.FEATURES==('finite_fraction','max_missing_run_s','max_flatline_run_s','outlier_fraction','clip_fraction')
    assert b1.CHANNELS==('II','V','PLETH')
    assert b1.SHAPE==(3,2500)

def test_training_smoke_synthetic(tmp_path):
    import torch
    source=pathlib.Path('/mnt/data/_b0stability_tmp/01_버전별작업/4. B0 기본 CNN 개발/vtac_b0_v1.0.0.py')
    if source.exists():b0=b1.open_b0(source)
    else:
        class Stub:
            @staticmethod
            def metrics(labels,scores):
                # Works for tiny 2-class validation where positive/negative class present.
                from sklearn.metrics import roc_auc_score,average_precision_score
                labels=np.asarray(labels,dtype=int);scores=np.asarray(scores)
                pred=scores>=.5
                tp=int(((labels==1)&pred).sum());tn=int(((labels==0)&~pred).sum())
                fp=int(((labels==0)&pred).sum());fn=int(((labels==1)&~pred).sum())
                return {'tp':tp,'tn':tn,'fp':fp,'fn':fn,'roc_auc':float(roc_auc_score(labels,scores)),
                        'average_precision':float(average_precision_score(labels,scores)),
                        'f1':0.5,'sensitivity':0.5,'specificity':0.5,'balanced_accuracy':0.5,'precision':0.5}
        b0=Stub()
    rows=[]
    for i in range(4):
        p=tmp_path/f'signal_{i}.npz'
        rng=np.random.default_rng(i)
        np.savez_compressed(p,x=rng.standard_normal((3,2500)).astype(np.float32),mask=np.ones(3,dtype=np.int8))
        rows.append({'path':p,'event':f'test{i}','record':f'r{i}','label':i%2,'mask':(1,1,1),
                     'quality':rng.uniform(-1,1,size=(3,5)).astype(np.float32)})
    out=tmp_path/'seed42';out.mkdir()
    b1.save_json(tmp_path/'quality_scaler.json',{'fit_split':'train'})
    r=b1.train_seed(b0,rows,rows,42,1,2,.001,torch.device('cpu'),out,'full',{})
    assert r['status']=='trained' and r['best_epoch']==1
    assert (out/'best_model.pt').is_file() and (out/'epoch_history.csv').is_file()
    assert len(b1.read_csv(out/'validation_predictions.csv'))==4
