"""VT Alarm Review 앱 smoke test (표준 unittest; pytest 불필요).
실행 (vt_alarm_review에서):  python -m unittest tests.test_review_app -v
모델·결과 파일은 읽기만 하며, 저장소 테스트는 임시 DB만 사용한다 (실제 review_data/vt_review.db는 건드리지 않는다)."""
import sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from app.config import app_config as C


class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.services import vtac_loader as L, inference_service as I, analysis_service as A
        cls.L, cls.I, cls.A = L, I, A
        cls.meta = L.load_metadata(); cls.bundle = I.load_model(); cls.avail = pd.read_csv(C.EVENT_AVAIL)
        cls.saved = pd.read_csv(C.B1_SAVED_PRED).set_index("event")                    # B1 seed 2027 저장 Validation 예측
        cls.comp = pd.read_csv(C.QUALITY_COMPONENTS, usecols=["channel", "event", "q"])
        cls.stab = pd.read_csv(C.PROJ / "results" / "b2_reanalysis" / "b2_reanalysis_predictions_seed2027.csv", dtype={"analysis_mask": str, "orig_availability": str})

    def _analyze(self, ev): return self.A.analyze_event(self.L.lookup_record(self.meta, ev), self.bundle)

    def _val_event(self, pattern):
        d = self.avail[(self.avail.split == "validation") & (self.avail.in_B0) & (self.avail.a_II.astype(int).astype(str) + self.avail.a_V.astype(int).astype(str) + self.avail.a_PPG.astype(int).astype(str) == pattern)]
        return d.event.iloc[0]

    # A. import
    def test_A_import_modules(self):
        import importlib
        for m in ["app.components.alarm_list", "app.components.waveform_view", "app.components.analysis_panel", "app.components.input_exclusion_panel", "app.components.review_panel",
                  "app.services.reanalysis_service", "app.storage.review_repository"]: importlib.import_module(m)

    # B. metadata
    def test_B_metadata(self):
        self.assertEqual(len(self.meta), 5037); self.assertEqual(self.meta.split.value_counts().to_dict(), {"train": 4060, "validation": 495, "test": 482})
        self.assertNotIn("label", self.meta.columns); self.assertNotIn("decision", self.meta.columns)                  # 기본 목록에 label 없음
        self.assertEqual(int(self.meta.analyzable.sum()), 4981)
        self.assertFalse(C.SHOW_GROUND_TRUTH)

    # C. checkpoint
    def test_C_checkpoint(self):
        b = self.bundle; self.assertEqual(b.seed, 2027); self.assertAlmostEqual(b.threshold, 0.3086068332195282, places=9); self.assertEqual(b.n_params, 31778); self.assertEqual(len(b.checkpoint_hash), 64)
        self.assertIn(b.device, ("cuda", "cpu"))

    # D. 정상 event inference: B1 저장 Validation 예측과 일치
    def test_D_inference_matches_saved(self):
        for ev in self.saved.index[:4]:
            r = self._analyze(ev); self.assertTrue(r["ok"], r.get("error")); self.assertAlmostEqual(r["base_score"], self.saved.prob[ev], places=3)
            qs = self.comp[self.comp.event == ev].set_index("channel").q
            for k, ch in enumerate(C.CH_NAMES):
                if r["a"][k] > 0: self.assertAlmostEqual(float(r["q"][k]), qs[ch], places=4)
            self.assertAlmostEqual(sum(r["gate_weights"]), 1.0, places=4); self.assertEqual(r["base_state"], C.STATE_ALARM if r["base_score"] >= r["threshold"] else C.STATE_FALSE)

    # E. 입력 제외 재분석: B2 저장 결과와 일치
    def test_E_reanalysis_matches_saved(self):
        ev = self._val_event("111"); r = self._analyze(ev); rows = r["reanalysis"]["rows"]; self.assertEqual(len(rows), 6)
        ref = self.stab[self.stab.event == ev].set_index("analysis_mask")
        for x in rows: self.assertAlmostEqual(x["score"], ref.vt_score[x["mask"]], places=3, msg=x["condition"])
        self.assertNotIn("001", [x["mask"] for x in rows]); self.assertNotIn("000", [x["mask"] for x in rows]); self.assertTrue(all(int(x["mask"][0]) + int(x["mask"][1]) >= 1 for x in rows))
        self.assertTrue(all(abs(x["delta"] - (x["score"] - rows[0]["score"])) < 1e-9 for x in rows[1:]))

    # I. PPG 없는 event
    def test_I_missing_ppg(self):
        ev = self._val_event("110"); r = self._analyze(ev); self.assertTrue(r["ok"]); self.assertEqual(list(r["a"]), [1, 1, 0]); self.assertEqual(r["gate_weights"][2], 0.0)
        self.assertEqual(len(r["reanalysis"]["rows"]), 3); self.assertEqual(float(r["q"][2]), 0.0); self.assertTrue(r["reasons"][2])
        self.assertTrue(all("PPG" not in x["condition"] for x in r["reanalysis"]["rows"]))                              # 원래 없는 channel은 복원/제외 대상이 아님

    # J. ECG 한 채널
    def test_J_single_ecg(self):
        ev = self._val_event("101"); r = self._analyze(ev); self.assertTrue(r["ok"]); self.assertEqual(list(r["a"]), [1, 0, 1]); self.assertEqual(len(r["reanalysis"]["rows"]), 2)
        self.assertEqual({x["mask"] for x in r["reanalysis"]["rows"]}, {"101", "100"})
        ev = self._val_event("100"); r = self._analyze(ev); self.assertTrue(r["ok"]); self.assertEqual(r["reanalysis"]["n_conditions"], 0)                    # 제외 조건 없음

    # state flip warning 데이터: flip이 있는 event 존재 / 정의 일치
    def test_L_state_flip_flag(self):
        rows = self.stab[self.stab.is_base == False]; flipped = rows[rows.binary_state != self.stab[self.stab.is_base].set_index("event").binary_state.reindex(rows.event).values]
        self.assertGreater(flipped.event.nunique(), 10); ev = flipped.event.iloc[0]; r = self._analyze(ev)
        self.assertTrue(r["reanalysis"]["any_state_flip"]); self.assertTrue(any(x["state_changed"] for x in r["reanalysis"]["rows"]))
        from app.services.reanalysis_service import valid_exclusion_masks
        self.assertEqual(sorted(valid_exclusion_masks([1, 1, 1])), sorted([(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 1, 0)])); self.assertEqual(len(valid_exclusion_masks([1, 1, 1])), 5)
        self.assertEqual(valid_exclusion_masks([1, 0, 0]), []); self.assertEqual(sorted(valid_exclusion_masks([0, 1, 1])), [(0, 1, 0)])

    # K. 오류 처리
    def test_K_invalid_event_and_missing_files(self):
        with self.assertRaises(self.L.EventNotFound): self.L.lookup_record(self.meta, "no_such_event")
        with self.assertRaises(self.L.WaveformUnavailable): self.L.read_event_window("no_such_event", "no_such_record")
        r = self.A.analyze_event(pd.Series(dict(event="no_such_event", record="no_such_record", split="train")), self.bundle); self.assertFalse(r["ok"]); self.assertIn("분석 불가", r["error"])
        with self.assertRaises(self.I.ModelUnavailable): self.I.load_model(Path(tempfile.gettempdir()) / "missing_ckpt.pt")
        ev = self.meta[~self.meta.analyzable].event.iloc[0]; r = self._analyze(ev); self.assertFalse(r["ok"]); self.assertIn("분석 불가", r["error"])        # ECG II/V 모두 사용 불가

    # F/G/H. SQLite
    def test_FGH_sqlite_insert_read_update(self):
        from app.storage.review_repository import ReviewRepository, StorageError
        with tempfile.TemporaryDirectory() as td:
            repo = ReviewRepository(Path(td) / "t.db"); ev = self._val_event("111"); an = self._analyze(ev); mi = dict(seed=self.bundle.seed, threshold=self.bundle.threshold, checkpoint_hash=self.bundle.checkpoint_hash)
            self.assertIsNone(repo.get_review(ev))
            r1 = repo.save_review(ev, an["record"], "검토 중", "판단 어려움", "첫 메모", analysis=an, model=mi)                                             # insert
            g = repo.get_review(ev); self.assertEqual(g["review_status"], "검토 중"); self.assertEqual(g["reviewer_assessment"], "판단 어려움"); self.assertEqual(g["review_note"], "첫 메모")
            self.assertAlmostEqual(g["base_score"], an["base_score"], places=6); self.assertEqual(g["checkpoint_hash"], self.bundle.checkpoint_hash); self.assertEqual(g["review_app_version"], C.APP_VERSION)
            self.assertNotIn("dataset_label", g)                                                                                                         # 공식 label 분리
            import time; time.sleep(1.1); r2 = repo.save_review(ev, an["record"], "검토 완료", "VT 경보로 보임", "수정 메모", analysis=an, model=mi)       # update
            g2 = repo.get_review(ev); self.assertEqual(g2["review_status"], "검토 완료"); self.assertEqual(g2["created_at"], g["created_at"]); self.assertGreater(g2["updated_at"], g["updated_at"]); self.assertEqual(g2["id"], g["id"])
            self.assertEqual(repo.review_status_map()[ev], "검토 완료")
            repo.add_analysis(ev, an["record"], an, mi); self.assertIn(ev, repo.analyzed_events()); h = repo.history(ev); self.assertEqual(len(h), 1); self.assertEqual(len(__import__("json").loads(h[0]["exclusion_results"])), 6)
            with self.assertRaises(StorageError): repo.save_review(ev, an["record"], "알 수 없음", None, "")
            repo.save_review(ev, an["record"], "미검토", "선택 안 함", ""); self.assertIsNone(repo.get_review(ev)["reviewer_assessment"])
            ro = Path(td) / "no_such_dir" / "x" / "ro.db"; ReviewRepository(ro)                                                                         # 새 폴더 자동 생성
        with self.assertRaises(StorageError): ReviewRepository(Path(tempfile.gettempdir()) / "definitely" / "missing" / "\0bad.db")                 # 쓰기 실패는 StorageError

    # waveform figure / unavailable 표시
    def test_M_waveform_figure(self):
        from app.components.waveform_view import waveform_figure
        r = self._analyze(self._val_event("110")); f = waveform_figure(r, "Raw"); self.assertEqual(len(f.data), 2); self.assertTrue(any("신호 없음" in (a.text or "") for a in f.layout.annotations))
        self.assertEqual(len(waveform_figure(r, "Preprocessed").data), 2); self.assertTrue(np.isclose(f.data[0].x[0], -10.0) and f.data[0].x[-1] < 0)

    # Streamlit headless 실행 (AppTest): 한글 UI, 기술 용어 기본 화면 숨김
    def test_N_streamlit_apptest(self):
        from streamlit.testing.v1 import AppTest
        demo = pd.read_csv(C.DEMO_CSV); at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run(); self.assertEqual(len(at.exception), 0)
        at.sidebar.text_input[0].set_value(demo.event.iloc[0]).run(); self.assertEqual(len(at.exception), 0); self.assertEqual(len(at.error), 0)
        md = " ".join(m.value for m in at.markdown); self.assertIn("모델 점수:", md); self.assertTrue("VT 경보 쪽으로 판단" in md or "오경보 쪽으로 판단" in md)
        self.assertEqual(len(at.metric), 0)                                                                                                         # 숫자 지표 카드 없음
        cols = " ".join(str(d.value.columns.tolist()) for d in at.dataframe); self.assertNotIn("dataset_label", cols); self.assertNotIn("공식 label", cols)   # label 기본 숨김
        self.assertIn("조건", cols); self.assertIn("분석 결과", cols); self.assertIn("변화", cols)
        def visible(block, inexp=False):
            out = []
            for c in block.children.values():
                if getattr(c, "type", None) == "expander": continue                                                                                # 상세 정보 expander 안은 제외
                if hasattr(c, "children") and c.children: out += visible(c)
                else:
                    v = getattr(c, "value", None)
                    if isinstance(v, str): out.append(v)
                    lab = getattr(c, "label", None)
                    if isinstance(lab, str): out.append(lab)
            return out
        vis = " ".join(visible(at.main)) + " " + " ".join(visible(at.sidebar))
        for banned in ("Threshold", "Gate", "Seed", "seed", "Checkpoint", "AUROC", "AUPRC", "Sensitivity", "Specificity", "F1", "Embedding", "Availability", "q =", "Alarm Support", "Suspected", "Save Review", "Raw", "Preprocessed", "Reanalysis", "Model VT score"):
            self.assertNotIn(banned, vis, banned)
        self.assertIn("검토 내용 저장", " ".join(b.label for b in at.button)); self.assertIn("원본 신호", vis)
        at.sidebar.text_input[0].set_value("no_such_event").run(); self.assertEqual(len(at.exception), 0); self.assertTrue(any("존재하지 않는" in e.value for e in at.error))


if __name__ == "__main__": unittest.main(verbosity=2)
