"""Offline regressions for the actual UI cache and analysis-log block.

Extracting the production AST avoids executing the top-level UI, loading a
checkpoint, reading waveforms, or opening the review database. The cache test
uses Streamlit's real cache_data decorator, not a replacement implementation.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import streamlit


def production_tree():
    source = Path(os.environ.get(
        "VT_TEAM_APP_SOURCE",
        str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
    ))
    return ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))


def execute_node(node, namespace):
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "production_streamlit_app", "exec"), namespace)


def test_same_event_is_recomputed_when_checkpoint_changes():
    current = SimpleNamespace(checkpoint_hash="checkpoint-A")
    calls = []

    def analyze_event(row, bundle):
        calls.append((row, bundle.checkpoint_hash))
        return {"checkpoint_hash": bundle.checkpoint_hash, "score": len(calls)}

    namespace = {
        "st": streamlit,
        "get_meta": lambda: {"event-1": "record-1"},
        "L": SimpleNamespace(lookup_record=lambda meta, event: meta[event]),
        "A": SimpleNamespace(analyze_event=analyze_event),
        "get_model": lambda: current,
    }
    node = next(n for n in production_tree().body
                if isinstance(n, ast.FunctionDef) and n.name == "run_analysis")
    execute_node(node, namespace)
    run_analysis = namespace["run_analysis"]
    run_analysis.clear()
    try:
        first = run_analysis("event-1", "checkpoint-A")
        assert run_analysis("event-1", "checkpoint-A") == first
        assert len(calls) == 1
        current.checkpoint_hash = "checkpoint-B"
        second = run_analysis("event-1", "checkpoint-B")
        assert second["checkpoint_hash"] == "checkpoint-B"
        assert second != first
        assert run_analysis("event-1", "checkpoint-B") == second
        assert len(calls) == 2
    finally:
        run_analysis.clear()


def test_each_event_checkpoint_pair_is_logged_once():
    tree = production_tree()
    logs = []

    class Repo:
        def add_analysis(self, event, record, analysis, model):
            logs.append((event, record, analysis.copy(), model.copy()))

    namespace = {
        "st": SimpleNamespace(session_state={}, warning=lambda message: None),
        "repo": Repo(),
        "chosen": "event-1",
        "StorageError": RuntimeError,
        "bundle": SimpleNamespace(seed=2027, threshold=0.5, checkpoint_hash="checkpoint-A"),
        "an": {"ok": True, "record": "record-1", "score": 0.2},
    }
    model_info = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == "model_info")
    execute_node(model_info, namespace)
    logging_block = next(
        n for n in tree.body if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call)
        and isinstance(n.test.func, ast.Attribute)
        and isinstance(n.test.func.value, ast.Name)
        and n.test.func.value.id == "an"
        and n.test.func.attr == "get"
        and n.test.args and isinstance(n.test.args[0], ast.Constant)
        and n.test.args[0].value == "ok"
    )
    execute_node(logging_block, namespace)
    execute_node(logging_block, namespace)
    assert len(logs) == 1
    namespace["bundle"].checkpoint_hash = "checkpoint-B"
    namespace["an"] = {"ok": True, "record": "record-1", "score": 0.8}
    execute_node(logging_block, namespace)
    execute_node(logging_block, namespace)
    assert len(logs) == 2
    assert [(entry[2]["score"], entry[3]["checkpoint_hash"]) for entry in logs] == [
        (0.2, "checkpoint-A"), (0.8, "checkpoint-B"),
    ]
