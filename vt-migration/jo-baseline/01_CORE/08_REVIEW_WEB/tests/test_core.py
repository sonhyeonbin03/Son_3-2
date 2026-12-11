from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vtac_review.data_store import load_test_bundle,sha256
from vtac_review.analytics import reason_tags,single_drop_table,ablation_figure,confusion_figure,available_breakdown
from vtac_review.storage import ReviewRepository
from vtac_review.waveforms import load_waveform, waveform_figure
from vtac_review.optional_model import FrozenModel,digest,EXPECTED_B1

class TestOfficialResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=load_test_bundle(ROOT/'data/frozen_test')

    def test_01_frozen_hashes(self):
        self.assertEqual(len(self.b.manifest['output_hashes']),8)
        for n,h in self.b.manifest['output_hashes'].items():
            self.assertEqual(sha256(self.b.root/n),h)

    def test_02_all_official_events_covered(self):
        self.assertEqual(len(self.b.events),482)
        self.assertEqual(len(self.b.exclusions),6)
        self.assertEqual(len(self.b.predictions),476)
        self.assertEqual(len(self.b.ablation),1428)
        self.assertEqual(self.b.events.event.nunique(),482)

    def test_03_model_and_policy_unchanged(self):
        s=self.b.summary
        self.assertEqual((s['classification']['tp'],s['classification']['tn'],s['classification']['fp'],s['classification']['fn']),(126,276,63,11))
        self.assertEqual((s['review_policy_metrics']['review_count'],s['review_policy_metrics']['fn_reviewed'],s['review_policy_metrics']['fn_unreviewed']),(209,7,4))
        self.assertEqual(s['frozen_policy'],{'use_flip':False,'delta_threshold':0.35,'margin_threshold':0.12,'unsupported_is_review':True,'base_threshold':.5})

    def test_04_readonly_tamper_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)
            for f in self.b.root.iterdir():
                (t/f.name).write_bytes(f.read_bytes())
            p=t/'test_predictions.csv';p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'변경됨'):
                load_test_bundle(t)

    def test_05_event_reason_contract(self):
        row=self.b.events[self.b.events.review_candidate==1].iloc[0].to_dict()
        self.assertTrue(reason_tags(row))
        rows=self.b.events[self.b.events.eligible==False]
        self.assertEqual(reason_tags(rows.iloc[0].to_dict()),['전처리 제외'])

    def test_06_ablation_display_measured_only(self):
        event=self.b.predictions.event.iloc[0];score=float(self.b.predictions.score_mean.iloc[0])
        df=single_drop_table(self.b.drop_rows(event),score)
        self.assertEqual(len(df),4)
        self.assertAlmostEqual(df['VT 점수'].iloc[0],score)
        self.assertEqual(len(ablation_figure(df).data),1)
        self.assertEqual(len(confusion_figure(self.b.summary).data),1)

    def test_07_availability(self):
        d=available_breakdown(self.b.events)
        self.assertEqual(int(d['경보수'].sum()),476)
        self.assertEqual(int(d['FN'].sum()),11)

    def test_08_optional_reference_provenance(self):
        self.assertEqual(digest(ROOT/'references'/'vtac_b1_v1.0.0.py'),EXPECTED_B1)

class TestWaveform(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        (self.root/'events').mkdir()
        (self.root/'run_manifest.json').write_text(json.dumps({'script_sha256':'7e956210cf31bea9b0d9abefbf6ad5352c65f97e21648e56740e80a94bc091d9'}),encoding='utf-8')
        self.event='ab1234_0123'
        np.savez_compressed(self.root/'events'/f'{self.event}.npz',x=np.zeros((3,2500),np.float32),mask=np.array([1,1,0],np.uint8),event=self.event,split='test')

    def test_09_wave_and_plot(self):
        w=load_waveform(self.root,self.event,'110')
        self.assertEqual(w.x.shape,(3,2500));self.assertEqual(len(w.t),2500)
        fig=waveform_figure(w)
        self.assertEqual(len(fig.data),2)

    def test_10_playback(self):
        w=load_waveform(self.root,self.event,'110')
        fig=waveform_figure(w,mode='playback')
        self.assertEqual(len(fig.frames),30)
        self.assertEqual(len(fig.data),2)

    def test_11_mask_mismatch(self):
        with self.assertRaisesRegex(ValueError,'마스크'):
            load_waveform(self.root,self.event,'111')

    def test_12_train_split_rejected(self):
        np.savez_compressed(self.root/'events'/f'{self.event}.npz',x=np.zeros((3,2500)),mask=np.array([1,1,0]),event=self.event,split='train')
        with self.assertRaisesRegex(ValueError,'split'):
            load_waveform(self.root,self.event,'110')

    def test_13_wrong_preprocess_hash(self):
        (self.root/'run_manifest.json').write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'동결'):
            load_waveform(self.root,self.event,'110')

class TestFeedback(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        self.repo=ReviewRepository(Path(td.name)/'feedback.db')

    def test_14_insert_update_and_history(self):
        a=self.repo.save('evt1','rec1','미검토','판정 보류','선택 안 함','',False)
        self.assertEqual(a['retrain_candidate'],0)
        b=self.repo.save('evt1','rec1','검토 완료','VT 의심','높음','파형 검토 메모',True)
        self.assertEqual(b['retrain_candidate'],1)
        self.assertEqual(a['created_utc'],b['created_utc'])
        self.assertEqual(len(self.repo.history('evt1')),2)

    def test_15_feedback_isolated_csv(self):
        self.repo.save('evt1','rec1','검토 중','판정 보류','낮음','메모',True)
        self.repo.save('evt2','rec2','검토 완료','비VT 의심','높음','상세',False)
        self.assertEqual(len(self.repo.all_reviews()),2)
        self.assertTrue(self.repo.export_csv().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(self.repo.export_csv(True).decode('utf-8-sig').count('\n'),2)

    def test_16_reject_bad_feedback(self):
        with self.assertRaises(ValueError):
            self.repo.save('x','r','고장','판정 보류','보통','')
        with self.assertRaises(ValueError):
            self.repo.save('x','r','검토 중','판정 보류','보통','X'*3001)

class TestOptionalTemporal(unittest.TestCase):
    def test_17_time_window_19_and_three_channels(self):
        dummy=FrozenModel.__new__(FrozenModel)
        def score(x,m,q,batch=32):
            return np.full(len(x),0.65)
        dummy._scores=score
        class W:pass
        w=W();w.x=np.ones((3,2500),np.float32);w.mask=np.ones(3,dtype=np.uint8)
        rows=dummy.temporal_occlusion(w,np.zeros((3,5),np.float32),.65)
        self.assertEqual(len(rows),57)
        self.assertEqual([rows[0]['t0'],rows[18]['t1']],[-10.0,0.0])
        self.assertTrue(all(v['prediction_flip'] is False for v in rows))

if __name__=='__main__':unittest.main()
