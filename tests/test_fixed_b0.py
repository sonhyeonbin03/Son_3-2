"""앱 1.3.0(고정 B0 검토 화면) 코어의 자동 검사. 원자료 없이 저장소만으로 실행된다.

- 재현: 포함된 가중치 + val 경보 1건으로 학습 당시 기록 점수를 다시 얻는지
- 계약: 해시·버전·Test 잠금이 깨지면 실행을 거부하는지
- 모델: 입력 제외(마스크)가 실제로 값의 영향을 끊는지 (합성 데이터)
- 전처리·설명·검토 기록: 경계 조건과 저장 보호
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = ROOT / "vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review"
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(ROOT / "demo"))

import run_demo  # noqa: E402
from vt_review import data as vdata  # noqa: E402
from vt_review.metadata import DataContractError, load_catalog  # noqa: E402
from vt_review.model import ReviewFusionCNN, channel_dropout  # noqa: E402
from vt_review.occlusion import (OcclusionConfig, interval_starts, replace_interval,  # noqa: E402
                                 temporal_occlusion)
from vt_review.signals import bounds  # noqa: E402


@pytest.fixture(scope="module")
def demo_result():
    return run_demo.run()


@pytest.fixture(scope="module")
def random_model():
    torch.manual_seed(0)
    return ReviewFusionCNN().eval()


# ---------------------------------------------------------------- 재현

def test_demo_reproduces_recorded_validation_score(demo_result):
    assert abs(demo_result["score"] - run_demo.EXPECTED["score"]) <= run_demo.TOLERANCE
    assert run_demo.check(demo_result) == []


def test_demo_gate_weights_match_record(demo_result):
    assert np.allclose(demo_result["gate"], run_demo.EXPECTED["gate"], rtol=0, atol=run_demo.TOLERANCE)
    assert abs(sum(demo_result["gate"]) - 1) < 1e-6


def test_demo_excluding_ecg_ii_crosses_threshold(demo_result):
    without_ii = next(c for c in demo_result["combinations"] if c["excluded"] == ["II"])
    assert abs(without_ii["score"] - run_demo.EXPECTED_WITHOUT_II) <= run_demo.TOLERANCE
    assert round(without_ii["score"], 4) == 0.5809  # README 공개 표시값
    assert without_ii["score"] < demo_result["threshold"] <= demo_result["score"]


def test_demo_lists_every_combination_with_an_ecg(demo_result):
    # II·V·PLETH 가용 → ECG를 하나 이상 포함하는 조합은 7개 중 PLETH 단독을 뺀 6개
    assert len(demo_result["combinations"]) == 6
    assert all(c["inputs"] != "PLETH" for c in demo_result["combinations"])


def test_demo_sample_is_validation_and_matches_official_hashes():
    rows, _ = load_catalog(run_demo.DATA_ROOT)
    assert [(r["split"], r["event"]) for r in rows] == [("val", "0060de_0560")]
    # VTaC 1.1 SHA256SUMS.txt의 공식 해시
    folder = run_demo.DATA_ROOT / "annotated_waveforms/0060de"
    assert vdata.sha256_file(folder / "0060de_0560.dat") == "4912bcb0d11c776273e92dd43dcefb48efb751228844d784d747aa5b2a737b49"
    assert vdata.sha256_file(folder / "0060de_0560.hea") == "fcabca676a72e8d26fc492f778f5b55014c29d81c228ece345a7b0b6bf6354a2"


# ---------------------------------------------------------------- 계약

def test_checkpoint_hash_matches_binding():
    binding = json.loads(run_demo.BINDING.read_text(encoding="utf-8"))
    assert vdata.sha256_file(run_demo.CHECKPOINT) == binding["checkpoint_sha256"]
    assert binding["app_version"] == "1.3.0"


def test_tampered_checkpoint_is_rejected(tmp_path):
    copy = tmp_path / "b0.pt"
    raw = bytearray(run_demo.CHECKPOINT.read_bytes())
    raw[-1] ^= 0xFF
    copy.write_bytes(bytes(raw))
    with pytest.raises(DataContractError, match="SHA256"):
        run_demo.load_fixed_model(copy)


def test_wrong_binding_threshold_is_rejected(tmp_path):
    binding = json.loads(run_demo.BINDING.read_text(encoding="utf-8"))
    binding["threshold"] = 0.5
    path = tmp_path / "binding.json"
    path.write_text(json.dumps(binding), encoding="utf-8")
    with pytest.raises(DataContractError, match="임계값"):
        run_demo.load_fixed_model(binding_path=path)


def test_test_split_is_locked():
    with pytest.raises(DataContractError, match="Test"):
        vdata.require_development_split({"split": "test"})
    with pytest.raises(DataContractError, match="Test"):
        vdata.read_event(run_demo.DATA_ROOT, {"record": "0060de", "event": "0060de_0560", "split": "test"})


def test_window_never_reads_after_alarm():
    assert bounds(250, 90000) == (72500, 75000)
    with pytest.raises(DataContractError):
        bounds(250, 74000)
    with pytest.raises(DataContractError):
        bounds(500, 90000)


def test_catalog_rejects_record_in_two_splits(tmp_path):
    (tmp_path / "event_labels.csv").write_text("record,event,decision\nr1,r1_1,True\nr1,r1_2,False\n")
    (tmp_path / "benchmark_data_split.csv").write_text("split,record,event\ntrain,r1,r1_1\nval,r1,r1_2\n")
    with pytest.raises(DataContractError, match="중복"):
        load_catalog(tmp_path)


def test_catalog_rejects_label_split_mismatch(tmp_path):
    (tmp_path / "event_labels.csv").write_text("record,event,decision\nr1,r1_1,True\n")
    (tmp_path / "benchmark_data_split.csv").write_text("split,record,event\ntrain,r2,r2_1\n")
    with pytest.raises(DataContractError):
        load_catalog(tmp_path)


# ---------------------------------------------------------------- 모델 (합성)

def synthetic_batch(batch=4, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, 2500, generator=generator)


def test_excluded_channel_values_do_not_change_output(random_model):
    x = synthetic_batch()
    mask = torch.tensor([[1., 1., 0.]] * 4)
    noisy = x.clone()
    noisy[:, 2] = 1e3 * torch.randn(4, 2500)  # 제외한 PPG를 극단값으로 바꿔도
    with torch.inference_mode():
        a, wa = random_model(x, mask)
        b, wb = random_model(noisy, mask)
    assert torch.equal(a, b) and torch.equal(wa, wb)
    assert torch.all(wa[:, 2] == 0)


def test_gate_weights_are_a_distribution_over_available_inputs(random_model):
    x = synthetic_batch()
    mask = torch.tensor([[1., 1., 1.], [1., 0., 1.], [0., 1., 0.], [1., 0., 0.]])
    with torch.inference_mode():
        _, weights = random_model(x, mask)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.all(weights[mask == 0] == 0)


@pytest.mark.parametrize("shape,mask", [((2, 3, 1000), (2, 3)), ((2, 2, 2500), (2, 2)), ((2, 3, 2500), (2, 2))])
def test_model_rejects_wrong_shapes(random_model, shape, mask):
    with pytest.raises(ValueError):
        random_model(torch.zeros(shape), torch.ones(mask))


def test_model_rejects_non_binary_mask(random_model):
    with pytest.raises(ValueError, match="zero or one"):
        random_model(torch.zeros(1, 3, 2500), torch.tensor([[1., 0.5, 1.]]))


def test_channel_dropout_keeps_an_ecg_and_never_adds_inputs():
    generator = torch.Generator().manual_seed(3)
    natural = torch.tensor([[1., 1., 1.], [1., 0., 1.], [0., 1., 0.]] * 50)
    for _ in range(20):
        out = channel_dropout(natural, generator, probability=0.9)
        assert torch.all(out <= natural)
        assert torch.all(out[:, :2].sum(dim=1) >= 1)


def test_channel_dropout_rejects_rows_without_ecg():
    with pytest.raises(ValueError, match="ECG"):
        channel_dropout(torch.tensor([[0., 0., 1.]]), torch.Generator())


# ---------------------------------------------------------------- 전처리 (합성)

def synthetic_event(ppg=None):
    t = np.arange(2500) / 250
    raw = np.vstack([np.sin(2 * np.pi * 1.5 * t), 0.5 * np.sin(2 * np.pi * 3 * t),
                     np.sin(2 * np.pi * 1.2 * t) if ppg is None else ppg])
    return {"raw": raw, "mask": np.array([True, True, True])}


def test_filter_marks_flat_ppg_unavailable():
    filtered, mask, statuses = vdata.filter_event(synthetic_event(ppg=np.full(2500, 3.0)))
    assert mask.tolist() == [True, True, False] and statuses[2] == "near_flat_after_filter"
    assert filtered.dtype == np.float32


def test_filter_interpolates_short_gaps():
    event = synthetic_event()
    event["raw"][0, 100:120] = np.nan
    filtered, mask, _ = vdata.filter_event(event)
    assert mask[0] and np.isfinite(filtered).all()


def test_normalize_zeroes_unavailable_and_clips():
    cfg = dict(vdata.DEFAULT_PREPROCESS, ecg_norm={"II": {"mean": 0, "std": 0.01}, "V": {"mean": 0, "std": 1}})
    filtered = np.ones((3, 2500), dtype=np.float32)
    out = vdata.normalize_filtered(filtered, np.array([True, True, False]), cfg)
    assert np.all(out[0] == cfg["clip"]) and np.all(out[1] == 1) and np.all(out[2] == 0)


# ---------------------------------------------------------------- 시간 구간 영향

def test_interval_starts_cover_last_window():
    starts = interval_starts(OcclusionConfig.parse({"window_seconds": 1.0, "stride_seconds": 0.7}))
    assert starts[0] == 0 and starts[-1] == 2500 - 250


@pytest.mark.parametrize("bad", [{"baseline": "noise"}, {"window_seconds": 0.001}, {"stride_seconds": 2, "window_seconds": 1},
                                 {"batch_size": 0}, {"unknown": 1}])
def test_occlusion_config_rejects_invalid(bad):
    with pytest.raises((ValueError, TypeError)):
        OcclusionConfig.parse(bad)


def test_replace_interval_does_not_mutate_input():
    signal = np.arange(10, dtype=np.float32)
    before = signal.copy()
    out = replace_interval(signal, 3, 6, "linear")
    assert np.array_equal(signal, before)
    assert np.allclose(out, [3, 4, 5])


def test_occlusion_requires_eval_model_and_constant_quality(random_model):
    pre = np.zeros((3, 2500), dtype=np.float32)
    mask = np.array([True, True, True])
    with pytest.raises(ValueError, match="q=1"):
        temporal_occlusion(random_model, pre, mask, np.array([1, 0.5, 1], dtype=np.float32))
    training = ReviewFusionCNN().train()
    with pytest.raises(ValueError, match="eval"):
        temporal_occlusion(training, pre, mask, np.ones(3, dtype=np.float32))


def test_occlusion_skips_unavailable_channel(random_model):
    pre = synthetic_batch(1)[0].numpy()
    result = temporal_occlusion(random_model, pre, np.array([True, False, True]), np.ones(3, dtype=np.float32))
    assert {r["channel"] for r in result["intervals"]} == {"II", "PLETH"}
    assert result["channel_maps"][1]["status"] == "unavailable"


# ---------------------------------------------------------------- 검토 기록 (SQLite)

@pytest.fixture()
def journal_folder():
    from app.storage_guard import ACTIVE_RELEASE
    folder = ACTIVE_RELEASE / "outputs" / "fixed_b0_journal" / "pytest_tmp"
    shutil.rmtree(folder, ignore_errors=True)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def test_journal_links_note_to_calculation(journal_folder):
    from app.journal import Journal, JournalError
    journal = Journal(journal_folder / "review.sqlite3")
    context = {"event": {"record": "0060de", "event": "0060de_0560"}, "score": np.float32(0.8887)}
    calc = journal.remember(context, "sig-1")
    assert journal.remember(context, "sig-1") == calc  # 같은 조건은 한 번만 저장
    journal.add_note("0060de", "0060de_0560", "검토 완료", "VT 경보로 보임", "ECG II 의존", calc)
    assert journal.status_index() == {("0060de", "0060de_0560"): "검토 완료"}
    with pytest.raises(JournalError, match="검토자 판단"):
        journal.add_note("0060de", "0060de_0560", "검토 완료", "아직 선택하지 않음", "", calc)
    with pytest.raises(JournalError, match="분석 조건"):
        journal.add_note("other", "other_1", "검토 중", "판단하기 어려움", "", calc)


def test_journal_refuses_paths_outside_its_folder(tmp_path):
    from app.journal import Journal, JournalError
    with pytest.raises(JournalError):
        Journal(tmp_path / "review.sqlite3")


def test_condition_selection_ignores_stale_widget_events():
    from app import condition_selection as cs
    state = {}
    keys = ["all", "-II", "-V"]
    current = cs.ensure(state, "ctx", keys, "all")
    assert cs.choose(state, "ctx", keys, "-II", current["revision"], "all")
    # 이전 렌더(revision 0)에서 온 늦은 이벤트는 무시
    assert not cs.choose(state, "ctx", keys, "-V", current["revision"], "all")
    assert state[cs.slot("ctx")]["value"] == "-II"


# ---------------------------------------------------------------- 학습 코드 1.2.0 (합성 데이터)

def test_validation_threshold_is_midpoint_of_best_f1_partition():
    from vt_review.training import validation_metrics
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    scores = np.array([0.05, 0.2, 0.3, 0.4, 0.55, 0.6, 0.8, 0.9])
    report = validation_metrics(y, scores)
    threshold = report["threshold_selection"]["midpoint"]
    # 선택된 분할을 바꾸지 않는 두 점수 사이의 중간값
    assert report["threshold_selection"]["same_validation_positive_set"]
    assert report["at_val_threshold"]["f1"] == max(
        2 * ((y == 1) & (scores >= t)).sum() / (2 * ((y == 1) & (scores >= t)).sum() + ((y == 0) & (scores >= t)).sum()
                                                 + ((y == 1) & (scores < t)).sum()) for t in scores)
    assert not np.any(np.isclose(scores, threshold))


def test_training_loop_runs_and_saves_contracted_checkpoint(tmp_path):
    from vt_review.training import DEFAULT_TRAINING, train_one
    generator = np.random.default_rng(0)
    n = 48
    y = np.tile([0.0, 1.0], n // 2).astype(np.float32)
    x = generator.normal(size=(n, 3, 2500)).astype(np.float32)
    x[y == 1, 0, ::50] += 4  # 양성 사례에 단순한 패턴
    split = np.array(["train"] * 32 + ["val"] * 16)
    arrays = {"x": x, "y": y, "mask": np.ones((n, 3), dtype=np.float32), "split": split,
              "record": np.array([f"r{i}" for i in range(n)]), "event": np.array([f"r{i}_1" for i in range(n)])}
    config = dict(DEFAULT_TRAINING, max_epochs=2, patience=2, batch_size=16, threads=1)
    report, history = train_one(2027, arrays, config, dict(vdata.DEFAULT_PREPROCESS), tmp_path)
    saved = torch.load(tmp_path / "b0_seed2027_best.pt", map_location="cpu", weights_only=True)
    assert saved["test_locked"] and saved["threshold_rule"] == run_demo.THRESHOLD_RULE
    assert 0 <= saved["threshold"] <= 1 and len(history) >= 1
    assert (tmp_path / "validation_predictions_seed2027.csv").is_file()


def test_training_refuses_test_split(tmp_path):
    from vt_review.training import DEFAULT_TRAINING, train_one
    arrays = {"x": np.zeros((2, 3, 2500), np.float32), "y": np.array([0, 1], np.float32),
              "mask": np.ones((2, 3), np.float32), "split": np.array(["train", "test"]),
              "record": np.array(["a", "b"]), "event": np.array(["a_1", "b_1"])}
    with pytest.raises(ValueError, match="Test"):
        train_one(1, arrays, DEFAULT_TRAINING, {}, tmp_path)


# ---------------------------------------------------------------- 화면 데모

def test_demo_screen_renders_and_reacts_to_input_exclusion():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "demo/app_demo.py"), default_timeout=120).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["0.8887", "0.8887"]
    app.checkbox(key="use_II").uncheck().run()
    assert not app.exception and app.metric[1].value == "0.5809"


# ---------------------------------------------------------------- val 근거 재계산

def test_val_predictions_reproduce_threshold_and_metrics():
    import verify_val_metrics as vm
    report, total, deferred = vm.recompute(vm.load_predictions())
    recorded = json.loads((vm.RESULTS / "validation_report_seed2027.json").read_text(encoding="utf-8"))
    binding = json.loads(vm.BINDING.read_text(encoding="utf-8"))
    assert (total, deferred) == (495, 3)
    assert all(ok for _, _, ok in vm.compare(report, recorded, binding).values())


def test_val_csv_row_matches_demo_sample(demo_result):
    import verify_val_metrics as vm
    row = next(r for r in vm.load_predictions() if r["event"] == "0060de_0560")
    assert float(row["score"]) == run_demo.EXPECTED["score"]
    assert abs(float(row["score"]) - demo_result["score"]) <= run_demo.TOLERANCE
