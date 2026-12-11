"""Synthetic unit and mocked WFDB integration tests; not real VTaC results."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "vtac_preprocess_v1.0.2.py"
spec = importlib.util.spec_from_file_location("vtac_preprocess", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class PreprocessingTests(unittest.TestCase):
    def test_fixed_channel_selection_no_fallback(self):
        indices = mod.find_channels(["aVR", "III", "V1", "PLETH", "II"])
        self.assertEqual(indices, {"II": 4, "V": None, "PLETH": 3})

    def test_duplicate_channel_is_ambiguous(self):
        self.assertIsNone(mod.find_channels(["II", "II", "V"])["II"])

    def test_flat_signal_is_unusable(self):
        signal, mask, info = mod.normalize_channel(np.ones(2500) * 0.25, 250)
        self.assertEqual(mask, 0)
        self.assertTrue(np.all(signal == 0))
        self.assertEqual(info["reason"], "almost_constant")

    def test_small_nan_gap_interpolated(self):
        x = np.sin(np.arange(2500) * 0.013)
        x[111:116] = np.nan
        y, mask, info = mod.normalize_channel(x, 250)
        self.assertEqual(mask, 1)
        self.assertEqual(y.shape, (2500,))
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(info['finite_fraction'], round(2495/2500, 6))

    def test_large_nan_gap_masked(self):
        x = np.sin(np.arange(2500) * 0.013)
        x[250:271] = np.nan
        y, mask, info = mod.normalize_channel(x, 250)
        self.assertEqual(mask, 0)
        self.assertTrue(np.all(y == 0))
        self.assertEqual(info['reason'], "missing_segment_over_0.08s")

    def test_missing_pleth_zero_mask(self):
        n=2500
        t=np.arange(n)/250
        rec=SimpleNamespace(fs=250, sig_name=["V", "II"],units=["mV","mV"],
            p_signal=np.stack([np.cos(t * 7),np.sin(t * 6)],axis=1))
        x,mask,details=mod.preprocess_record(rec,"rec_1")
        self.assertEqual(x.shape, (3,2500))
        self.assertEqual(mask.tolist(), [1,1,0])
        self.assertTrue(np.all(x[2] == 0))
        self.assertEqual(details[2]["status"], "missing")

    def test_reject_bad_frequency(self):
        rec=SimpleNamespace(fs=500, sig_name=["II"],units=["mV"],p_signal=np.ones((2500,1)))
        with self.assertRaisesRegex(ValueError,"unexpected_fs"):
            mod.preprocess_record(rec,"rec_1")

    def test_no_test_split(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)
            csv_path=base/'events.csv'
            with csv_path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['record','event','split']);w.writeheader()
                w.writerow({'record':'001','event':'001_01','split':'test'})
            with self.assertRaisesRegex(ValueError,"No events"):
                mod.read_events(csv_path,'train',12)

    def test_mocked_wfdb_e2e_output_without_real_record(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)
            root=base/'dataset';(root/'annotated_waveforms'/'abc').mkdir(parents=True)
            listfile=base/'events.csv'
            with listfile.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['record','event','split','final_decision']);w.writeheader()
                w.writerow({'record':'abc','event':'abc_0001','split':'train','final_decision':'TRUE'})
            tarr=np.arange(2500)/250
            rec=SimpleNamespace(fs=250.0,sig_name=['II','V','PLETH'],units=['mV','mV','NU'],
                    p_signal=np.stack([np.sin(7*tarr),np.cos(6*tarr),0.5+0.25*np.sin(4*tarr)],axis=1))
            fake=ModuleType('wfdb');fake.__version__='mock'
            fake.rdheader=lambda *_: SimpleNamespace(fs=250.0,sig_len=90000)
            fake.rdrecord=lambda *_,**__: rec
            old=sys.modules.get('wfdb');sys.modules['wfdb']=fake
            try:
                args=SimpleNamespace(root=str(root),events=str(listfile),out=str(base/'output'),
                        split='train',limit=12,run_id='synthetic_test_only')
                out=mod.run(args)
                self.assertTrue((out/'run_manifest.json').exists())
                self.assertTrue((out/'summary.json').exists())
                j=json.loads((out/'summary.json').read_text())
                self.assertEqual(j['events_ok'],1)
                p=np.load(out/'events'/'abc_0001.npz',allow_pickle=False)
                self.assertEqual(p['x'].shape,(3,2500))
                self.assertEqual(p['mask'].tolist(),[1,1,1])
                with self.assertRaises(FileExistsError):mod.run(args)
            finally:
                if old is None:sys.modules.pop('wfdb',None)
                else:sys.modules['wfdb']=old

    def test_quantized_ppg_repeats_do_not_trigger_review(self):
        # Low-frequency pulse morphology with digitized repeated sample values.
        ts = np.arange(2500)/250
        pulse = np.round((0.6 + np.sin(ts*2*np.pi*1.0))*16)/16
        _, mask, d = mod.normalize_channel(pulse, 250, channel="PLETH")
        self.assertEqual(mask, 1)
        self.assertGreater(d["flat_diff_fraction"], 0.5)
        self.assertLess(d["max_flatline_run_s"], 1.0)
        self.assertEqual(d["status"], "available")

    def test_true_long_flatline_is_reviewed_not_removed(self):
        ts = np.arange(2500)/250
        wave = np.sin(ts*2*np.pi*1.3)
        wave[500:1000] = wave[499]
        _, mask, d = mod.normalize_channel(wave, 250, channel="PLETH")
        self.assertEqual(mask, 1)
        self.assertGreaterEqual(d["max_flatline_run_s"], 1.0)
        self.assertIn("sustained_flatline",d["reason"])
        self.assertEqual(d["status"],"review")

    def test_clipping_diagnostics_reflect_actual_z(self):
        ts = np.arange(2500)/250
        x = np.sin(ts*7)
        x[100:400] = 20.0
        y, mask, d = mod.normalize_channel(x,250,channel="V")
        self.assertEqual(mask,1)
        self.assertGreater(d["clip_fraction"], 0.05)
        self.assertGreater(d["clip_excess_mean"], 0)
        self.assertGreater(d["clip_excess_rms"], 0)
        self.assertGreater(d["max_abs_z_before_clip"], 8)
        self.assertLessEqual(np.max(np.abs(y)), 8.0)
        self.assertIn("ecg_clipping_fraction_high",d["reason"])

    def test_clipping_is_not_automatically_masked(self):
        x = np.sin(np.arange(2500)/250*7)
        x[100:250] = 25.0
        y, mask, d = mod.normalize_channel(x,250,channel="II")
        self.assertEqual(mask,1)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(y.shape,(2500,))

    def test_flatline_duration_measures_samples_not_differences(self):
        self.assertEqual(mod.longest_true_run(np.array([False,True,True,True,False])), 3)
        self.assertEqual(mod.longest_true_run(np.array([],dtype=bool)), 0)
        self.assertEqual(mod.longest_true_run(np.array([False,False])), 0)

    def test_backwards_compatible_npz_shapes_and_channel_names(self):
        ts=np.arange(2500)/250
        rec=SimpleNamespace(fs=250,sig_name=['II','V','PLETH'],units=['mV','mV','NU'],
            p_signal=np.stack([np.sin(ts*6),np.cos(ts*9),np.round(np.sin(ts*5)*20)/20],axis=1))
        x,mask,d=mod.preprocess_record(rec,'rec_42')
        self.assertEqual(x.shape,(3,2500))
        self.assertEqual(mask.tolist(),[1,1,1])
        self.assertTrue(all('clip_fraction' in s and 'max_flatline_run_s' in s for s in d))



    def test_ecg_flatline_ppg_valid_is_excluded_with_correct_masks(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder/'dataset'/'annotated_waveforms'/'abc').mkdir(parents=True)
            events = folder/'events.csv'
            with events.open('w', newline='', encoding='utf-8') as f:
                w=csv.DictWriter(f, fieldnames=['record','event','split','final_decision']);w.writeheader()
                w.writerow(dict(record='abc',event='abc_0001',split='train',final_decision='FALSE'))
            z = np.zeros(2500)
            p = np.sin(np.linspace(0, 20, 2500))
            rec = SimpleNamespace(fs=250.0,sig_name=['II','V','PLETH'],units=['mV','mV','NU'],
                                  p_signal=np.stack([z,z,p],axis=1))
            fake=ModuleType('wfdb');fake.__version__='mock'
            fake.rdheader=lambda *_: SimpleNamespace(fs=250.0,sig_len=90000)
            fake.rdrecord=lambda *_,**__: rec
            old=sys.modules.get('wfdb');sys.modules['wfdb']=fake
            try:
                args=SimpleNamespace(root=str(folder/'dataset'),events=str(events),out=str(folder/'output'),
                        split='train',limit=1,run_id='synthetic_exclusion')
                out=mod.run(args)
                d=json.loads((out/'summary.json').read_text())
                self.assertEqual((d['events_ok'],d['events_excluded'],d['events_failed']), (0,1,0))
                self.assertEqual(d['exclusion_by_label'], {'TRUE':0,'FALSE':1})
                self.assertEqual(d['events_ppg_usable_among_excluded'],1)
                with (out/'preprocess_event_summary.csv').open(encoding='utf-8-sig') as f:
                    r=next(csv.DictReader(f))
                self.assertEqual(r['status'],'excluded')
                self.assertEqual([r['ecg_ii_mask'],r['ecg_v_mask'],r['ppg_mask']],['0','0','1'])
                self.assertEqual(r['exclusion_reason'],'no_usable_fixed_ecg_ii_or_v')
                self.assertEqual(r['error'],'')
                self.assertEqual(r['npz'],'')
                self.assertEqual(len(list((out/'events').glob('*.npz'))),0)
            finally:
                if old is None:sys.modules.pop('wfdb',None)
                else:sys.modules['wfdb']=old

    def test_no_ecg_leads_ppg_present_is_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            (folder/'dataset'/'annotated_waveforms'/'abc').mkdir(parents=True)
            events=folder/'events.csv'
            with events.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['record','event','split','final_decision']);w.writeheader()
                w.writerow(dict(record='abc',event='abc_0002',split='train',final_decision='TRUE'))
            rec=SimpleNamespace(fs=250.0,sig_name=['V1','III','PLETH'],units=['mV','mV','NU'],
                p_signal=np.stack([np.sin(np.arange(2500)/250*5),np.cos(np.arange(2500)/250*7),np.sin(np.arange(2500)/250*9)],axis=1))
            fake=ModuleType('wfdb');fake.__version__='mock'
            fake.rdheader=lambda *_: SimpleNamespace(fs=250.0,sig_len=90000)
            fake.rdrecord=lambda *_,**__: rec
            old=sys.modules.get('wfdb');sys.modules['wfdb']=fake
            try:
                a=SimpleNamespace(root=str(folder/'dataset'),events=str(events),out=str(folder/'out'),
                        split='train',limit=1,run_id='no_ecg_case')
                out=mod.run(a)
                result=json.loads((out/'summary.json').read_text())
                self.assertEqual(result['exclusion_by_label']['TRUE'],1)
                with (out/'preprocess_event_summary.csv').open(encoding='utf-8-sig') as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(rows[0]['status'],'excluded')
                self.assertEqual([rows[0]['ecg_ii_mask'],rows[0]['ecg_v_mask'],rows[0]['ppg_mask']],['0','0','1'])
            finally:
                if old is None:sys.modules.pop('wfdb',None)
                else:sys.modules['wfdb']=old

    def test_unexpected_io_error_is_not_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            (folder/'dataset'/'annotated_waveforms'/'abc').mkdir(parents=True)
            events=folder/'events.csv'
            with events.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['record','event','split','final_decision']);w.writeheader()
                w.writerow(dict(record='abc',event='abc_0003',split='train',final_decision='TRUE'))
            fake=ModuleType('wfdb');fake.__version__='mock'
            def fail(*args,**kwargs):raise FileNotFoundError('mock simulated broken header')
            fake.rdheader=fail
            old=sys.modules.get('wfdb');sys.modules['wfdb']=fake
            try:
                a=SimpleNamespace(root=str(folder/'dataset'),events=str(events),out=str(folder/'out'),
                    split='train',limit=1,run_id='io_failure')
                out=mod.run(a)
                d=json.loads((out/'summary.json').read_text())
                self.assertEqual((d['events_ok'],d['events_excluded'],d['events_failed']),(0,0,1))
                with (out/'preprocess_event_summary.csv').open(encoding='utf-8-sig') as f:
                    r=next(csv.DictReader(f))
                self.assertEqual(r['status'],'error')
                self.assertIn('FileNotFoundError',r['error'])
            finally:
                if old is None:sys.modules.pop('wfdb',None)
                else:sys.modules['wfdb']=old

    def test_valid_event_status_and_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            (folder/'dataset'/'annotated_waveforms'/'abc').mkdir(parents=True)
            events=folder/'events.csv'
            with events.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['record','event','split','final_decision']);w.writeheader()
                w.writerow(dict(record='abc',event='abc_0004',split='train',final_decision='TRUE'))
            t=np.arange(2500)/250
            rec=SimpleNamespace(fs=250.,sig_name=['II','V','PLETH'],units=['mV','mV','NU'],
                p_signal=np.stack([np.sin(t*7),np.cos(t*6),np.sin(t*10)],axis=1))
            fake=ModuleType('wfdb');fake.__version__='mock';fake.rdheader=lambda *_:SimpleNamespace(fs=250.,sig_len=90000)
            fake.rdrecord=lambda *_,**__:rec
            old=sys.modules.get('wfdb');sys.modules['wfdb']=fake
            try:
                a=SimpleNamespace(root=str(folder/'dataset'),events=str(events),out=str(folder/'out'),
                    split='train',limit=1,run_id='valid_case')
                out=mod.run(a)
                s=json.loads((out/'summary.json').read_text())
                self.assertEqual((s['events_ok'],s['events_excluded'],s['events_failed']),(1,0,0))
                with (out/'preprocess_event_summary.csv').open(encoding='utf-8-sig') as f:
                    r=next(csv.DictReader(f))
                self.assertEqual(r['status'],'ok')
                self.assertEqual(r['ok'],'True')
                with np.load(out/'events'/'abc_0004.npz',allow_pickle=False) as data:
                    self.assertEqual(data['x'].shape,(3,2500))
                    self.assertEqual(data['mask'].tolist(),[1,1,1])
            finally:
                if old is None:sys.modules.pop('wfdb',None)
                else:sys.modules['wfdb']=old

if __name__=='__main__':unittest.main(verbosity=2)
