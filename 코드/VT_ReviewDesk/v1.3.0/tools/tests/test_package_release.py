"""Final-approval and archive-preservation regression checks; no project mutation."""
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import package_release as package


def contract():
    source = {"app/streamlit_app.py": "a" * 64, "app/replay_component/replay.js": "b" * 64,
              "config/model_binding.json": "c" * 64}
    docs = {"개발기록/report_v1.0.0.md": "d" * 64}
    binding = "c" * 64
    report = {"status": "approved_final", "app_version": "1.3.0", "model_training_code_version": "1.2.0",
              "training_run_id": package.FIXED_RUN, "checkpoint_sha256": package.FIXED_CHECKPOINT,
              "binding_sha256": binding, "source_sha256": dict(source), "document_sha256": dict(docs),
              "unresolved": [], "pending": [], "preservation_exceptions": []}
    return report, source, docs, binding


def test_exact_approved_contract():
    assert package.approval_issues(*contract()) == []


@pytest.mark.parametrize("key,value", [("status", "passed"), ("status", "approved_code"),
    ("app_version", "1.2.0"), ("model_training_code_version", "1.3.0"),
    ("training_run_id", "newest_candidate"), ("checkpoint_sha256", "0" * 64), ("binding_sha256", "0" * 64)])
def test_approval_cannot_substitute_stage_version_or_model(key, value):
    report, source, docs, binding = contract()
    report[key] = value
    assert package.approval_issues(report, source, docs, binding)


@pytest.mark.parametrize("key", ["unresolved", "pending"])
@pytest.mark.parametrize("value", [None, (), 0, ["still pending"]])
def test_present_empty_arrays_are_required(key, value):
    report, source, docs, binding = contract()
    report[key] = value
    assert package.approval_issues(report, source, docs, binding)
    report.pop(key)
    assert package.approval_issues(report, source, docs, binding)


@pytest.mark.parametrize("field", ["source_sha256", "document_sha256"])
@pytest.mark.parametrize("mutation", ["missing", "extra", "changed"])
def test_reviewed_hash_maps_require_the_exact_current_keyset_and_values(field, mutation):
    report, source, docs, binding = contract()
    if mutation == "missing":
        report[field].pop(next(iter(report[field])))
    elif mutation == "extra":
        report[field]["unreviewed"] = "e" * 64
    else:
        report[field][next(iter(report[field]))] = "0" * 64
    assert package.approval_issues(report, source, docs, binding)


def test_plain_text_and_empty_inventory_do_not_authorize_a_bundle():
    report, source, docs, binding = contract()
    assert package.approval_issues("approved_final", source, docs, binding)
    assert package.approval_issues(report, {}, docs, binding)
    assert package.approval_issues(report, source, {}, binding)


def test_legacy_exception_requires_explicit_exact_final_acknowledgement():
    report, source, docs, binding = contract()
    exception = {"kind": "legacy_1_2_database_activity", "resource_project_path": "original/review_desk.sqlite3",
                 "baseline_sha256": package.LEGACY_DB_BASELINE_SHA, "current_sha256": package.LEGACY_DB_OBSERVED_SHA,
                 "evidence_path": "outputs/reviewer/evidence.json", "evidence_sha256": "e" * 64}
    assert package.approval_issues(report, source, docs, binding, [exception])
    report["preservation_exceptions"] = [dict(exception)]
    assert package.approval_issues(report, source, docs, binding, [exception]) == []
    report["preservation_exceptions"][0]["current_sha256"] = "0" * 64
    assert package.approval_issues(report, source, docs, binding, [exception])


def test_source_inventory_includes_replay_binding_and_launch_but_not_outputs(tmp_path):
    expected = {"app/a.py", "app/replay/replay.js", "app/replay/clock.mjs", "app/replay/replay.css",
                "app/replay/replay.html", "config/model_binding.json", ".streamlit/config.toml", "launch_1.3.ps1"}
    for relative in expected | {"outputs/qa/report.json", "__pycache__/cache.py", "SOURCE_PROVENANCE.json", "안내.md"}:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example", encoding="utf-8")
    assert set(package.source_fingerprints(tmp_path)) == expected


def test_path_and_payload_exclusions(tmp_path):
    for relative in ("../outside", "C:/outside", "/outside", "a/../../outside"):
        with pytest.raises(ValueError):
            package.project_path(tmp_path, relative)
    with patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_symlink", return_value=False):
        for relative in ("data/a.dat", "weights/a.pt", "old/review.sqlite3", ".venv/library.py",
                         "00_프로젝트관리/원격소스/app.py", "00_프로젝트관리/참고통합초안/app.py",
                         "코드/v1/1.1/1.1.0/app.py"):
            assert not package.allowed_payload(tmp_path / relative, tmp_path)


def test_existing_checksum_prevents_any_archive_creation(tmp_path):
    destination = tmp_path / "never_created.zip"
    sidecar = destination.with_suffix(".zip.sha256")
    sidecar.write_text("owned existing checksum", encoding="utf-8")
    with pytest.raises(FileExistsError):
        package.write_verified_archive(destination, {"example.txt": b"payload"})
    assert not destination.exists()
    assert sidecar.read_text(encoding="utf-8") == "owned existing checksum"


def test_evidence_is_bound_to_the_same_explicit_model():
    report = {"status": "passed", "app_version": "1.3.0", "training_run_id": package.FIXED_RUN,
              "checkpoint_sha256": package.FIXED_CHECKPOINT, "binding_sha256": "c" * 64,
              "test_waveforms_read": 0, "training_performed": False}
    assert package.evidence_issues("browser", report, "c" * 64) == []
    report["training_run_id"] = "different"
    assert package.evidence_issues("browser", report, "c" * 64)
    report["training_run_id"] = package.FIXED_RUN
    report["test_waveforms_read"] = 1
    assert package.evidence_issues("browser", report, "c" * 64)
