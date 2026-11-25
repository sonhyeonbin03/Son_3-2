"""Final-approval and archive-preservation regression checks; no project mutation."""
from pathlib import Path
import json
from unittest.mock import patch

import pytest

from tools import package_release as package

EVIDENCE_BINDINGS = {"evidence_sha256": {"outputs/actual/report.json": "e" * 64},
                     "evidence_kind": {"outputs/actual/report.json": "qa"},
                     "evidence_payload_sha256": {"outputs/actual/report.json": "e" * 64}}


def approval_issues(report, source, docs, binding, preservation_exceptions=()):
    return package.approval_issues(report, source, docs, binding, preservation_exceptions, EVIDENCE_BINDINGS)


def contract():
    source = {"app/streamlit_app.py": "a" * 64, "app/replay_component/replay.js": "b" * 64,
              "config/model_binding.json": "c" * 64}
    docs = {"개발기록/report_v1.0.0.md": "d" * 64}
    binding = "c" * 64
    report = {"status": "approved_final", "app_version": "1.3.0", "model_training_code_version": "1.2.0",
              "training_run_id": package.FIXED_RUN, "checkpoint_sha256": package.FIXED_CHECKPOINT,
              "binding_sha256": binding, "source_sha256": dict(source), "document_sha256": dict(docs),
              "unresolved": [], "pending": [], "preservation_exceptions": [],
              **{key: dict(value) for key, value in EVIDENCE_BINDINGS.items()}}
    return report, source, docs, binding


def test_exact_approved_contract():
    assert approval_issues(*contract()) == []


@pytest.mark.parametrize("key,value", [("status", "passed"), ("status", "approved_code"),
    ("app_version", "1.2.0"), ("model_training_code_version", "1.3.0"),
    ("training_run_id", "newest_candidate"), ("checkpoint_sha256", "0" * 64), ("binding_sha256", "0" * 64)])
def test_approval_cannot_substitute_stage_version_or_model(key, value):
    report, source, docs, binding = contract()
    report[key] = value
    assert approval_issues(report, source, docs, binding)


@pytest.mark.parametrize("key", ["unresolved", "pending"])
@pytest.mark.parametrize("value", [None, (), 0, ["still pending"]])
def test_present_empty_arrays_are_required(key, value):
    report, source, docs, binding = contract()
    report[key] = value
    assert approval_issues(report, source, docs, binding)
    report.pop(key)
    assert approval_issues(report, source, docs, binding)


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
    assert approval_issues(report, source, docs, binding)


def test_plain_text_and_empty_inventory_do_not_authorize_a_bundle():
    report, source, docs, binding = contract()
    assert approval_issues("approved_final", source, docs, binding)
    assert approval_issues(report, {}, docs, binding)
    assert approval_issues(report, source, {}, binding)


def test_legacy_exception_requires_explicit_exact_final_acknowledgement():
    report, source, docs, binding = contract()
    exception = {"kind": "legacy_1_2_database_activity", "resource_project_path": "original/review_desk.sqlite3",
                 "baseline_sha256": package.LEGACY_DB_BASELINE_SHA, "current_sha256": package.LEGACY_DB_OBSERVED_SHA,
                 "evidence_path": "outputs/reviewer/evidence.json", "evidence_sha256": "e" * 64}
    assert approval_issues(report, source, docs, binding, [exception])
    report["preservation_exceptions"] = [dict(exception)]
    assert approval_issues(report, source, docs, binding, [exception]) == []
    report["preservation_exceptions"][0]["current_sha256"] = "0" * 64
    assert approval_issues(report, source, docs, binding, [exception])


def test_legacy_db_evidence_cannot_expand_to_a_new_hash(tmp_path):
    resource = tmp_path / "original" / "review_desk.sqlite3"
    evidence = tmp_path / "evidence.json"
    report = {"kind": "legacy_1_2_database_activity", "status": "documented",
              "resource_project_path": resource.relative_to(tmp_path).as_posix(),
              "baseline_sha256": package.LEGACY_DB_BASELINE_SHA, "current_sha256": package.LEGACY_DB_OBSERVED_SHA}
    evidence.write_text(json.dumps(report), encoding="utf-8")
    normalized = package.legacy_db_exception(tmp_path, evidence, resource, package.LEGACY_DB_BASELINE_SHA, package.LEGACY_DB_OBSERVED_SHA)
    assert normalized["evidence_sha256"] == package.sha(evidence)
    with pytest.raises(ValueError, match="new independent evidence"):
        package.legacy_db_exception(tmp_path, evidence, resource, package.LEGACY_DB_BASELINE_SHA, "0" * 64)
    report["resource_project_path"] = "different_database.sqlite3"
    evidence.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="narrowly documented"):
        package.legacy_db_exception(tmp_path, evidence, resource, package.LEGACY_DB_BASELINE_SHA, package.LEGACY_DB_OBSERVED_SHA)


def test_source_inventory_includes_replay_binding_and_launch_but_not_outputs(tmp_path):
    expected = {"app/a.py", "app/replay/replay.js", "app/replay/clock.mjs", "app/replay/replay.css",
                "app/replay/replay.html", "config/model_binding.json", ".streamlit/config.toml", "launch_1.3.ps1",
                "requirements.txt", "tools/root_launcher_templates/검토화면_실행.ps1",
                "tools/root_launcher_templates/검토화면_실행.cmd"}
    for relative in expected | {"outputs/qa/report.json", "__pycache__/cache.py", "SOURCE_PROVENANCE.json", "안내.md"}:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example", encoding="utf-8")
    assert set(package.source_fingerprints(tmp_path)) == expected


def test_dependency_manifest_mutation_invalidates_approved_source(tmp_path):
    manifest = tmp_path / "requirements.txt"
    manifest.write_text("streamlit==1.51.0\n", encoding="utf-8")
    before = package.source_fingerprints(tmp_path)
    report, _, docs, binding = contract()
    report["source_sha256"] = before
    assert approval_issues(report, before, docs, binding) == []
    manifest.write_text("streamlit==9.99.0\n", encoding="utf-8")
    assert approval_issues(report, package.source_fingerprints(tmp_path), docs, binding)


def provenance_contract():
    _, source, docs, binding = contract()
    model = {"configuration_sha256": binding, "configuration": {"app_version": "1.3.0"}}
    preserved = {"passed": True, "original_unchanged_count": 150,
                 "preservation_exceptions": [{"evidence_sha256": "f" * 64, "current_sha256": package.LEGACY_DB_OBSERVED_SHA}]}
    value = {"schema_version": 1, "app_version": "1.3.0", "model_training_code_version": "1.2.0",
             "state": "frozen_pending_independent_approval", "source_sha256": source, "document_sha256": docs,
             "binding_sha256": binding, "fixed_model": model["configuration"], "preservation": preserved,
             "weights_copied_into_local_1_3": False, "training_performed": False, "completion_or_approval_claim": False}
    return value, source, docs, model, preserved


def test_current_frozen_provenance_exact_contract():
    assert package.provenance_issues(*provenance_contract()) == []


@pytest.mark.parametrize("mutation", ["binding", "fixed_model", "exceptions", "preserved_count", "preserved_status", "draft"])
def test_stale_or_tampered_provenance_cannot_pass_with_current_source_hashes(mutation):
    import copy
    value, source, docs, model, preserved = provenance_contract()
    value = copy.deepcopy(value)
    if mutation == "binding":
        value["binding_sha256"] = "0" * 64
    elif mutation == "fixed_model":
        value["fixed_model"]["app_version"] = "1.2.0"
    elif mutation == "exceptions":
        value["preservation"]["preservation_exceptions"] = []
    elif mutation == "preserved_count":
        value["preservation"]["original_unchanged_count"] = 151
    elif mutation == "preserved_status":
        value["preservation"]["passed"] = False
    else:
        value["state"] = "draft_pending_final_freeze"
    assert package.provenance_issues(value, source, docs, model, preserved)


@pytest.mark.parametrize("field", ["evidence_sha256", "evidence_kind", "evidence_payload_sha256"])
@pytest.mark.parametrize("mutation", ["missing", "path", "value", "extra"])
def test_approval_binds_exact_selected_evidence_paths_kinds_and_contents(field, mutation):
    report, source, docs, binding = contract()
    if mutation == "missing":
        report.pop(field)
    elif mutation == "path":
        report[field]["outputs/earlier_passed/report.json"] = report[field].pop("outputs/actual/report.json")
    elif mutation == "extra":
        report[field]["outputs/unreviewed/report.json"] = "other"
    else:
        report[field]["outputs/actual/report.json"] = "changed"
    assert approval_issues(report, source, docs, binding)


def test_changed_attachment_and_duplicate_report_are_detected(tmp_path):
    primary = tmp_path / "report.json"
    attachment = tmp_path / "screenshot.png"
    primary.write_text('{"status":"passed"}', encoding="utf-8")
    attachment.write_bytes(b"first actual screenshot")
    reports = [{"path": "report.json", "kind": "browser", "sha256": package.sha(primary)}]
    before = package.selected_evidence_bindings(tmp_path, reports, [primary, attachment])
    attachment.write_bytes(b"different screenshot")
    assert package.selected_evidence_bindings(tmp_path, reports, [primary, attachment]) != before
    with pytest.raises(ValueError, match="selected once"):
        package.selected_evidence_bindings(tmp_path, reports * 2, [primary, attachment])


def test_root_launcher_payload_is_only_the_reviewed_template_bytes(tmp_path):
    release = tmp_path / "release"
    payload = {}
    for destination, relative in package.ROOT_LAUNCHER_TEMPLATES.items():
        path = release / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("reviewed " + destination).encode("utf-8"))
        payload[path.relative_to(tmp_path).as_posix()] = path.read_bytes()
    source = package.source_fingerprints(release)
    aliases = package.add_root_launcher_aliases(payload, source, tmp_path, release)
    for destination, relative in package.ROOT_LAUNCHER_TEMPLATES.items():
        assert payload[destination] == payload[(release / relative).relative_to(tmp_path).as_posix()]
        assert aliases[destination]["sha256"] == source[relative]
    payload.pop(next(iter(package.ROOT_LAUNCHER_TEMPLATES)))
    with pytest.raises(ValueError):
        package.add_root_launcher_aliases(payload, source, tmp_path, release)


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


def test_synthetic_report_is_not_actual_acceptance_evidence():
    report = {"status": "passed", "app_version": "1.3.0", "training_run_id": package.FIXED_RUN,
              "checkpoint_sha256": package.FIXED_CHECKPOINT, "binding_sha256": "c" * 64,
              "source": "synthetic_fixture"}
    assert package.evidence_issues("qa", report, "c" * 64)
