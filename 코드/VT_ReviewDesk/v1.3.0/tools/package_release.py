"""Version 1.3 provenance and final-only packaging; standard library only.

Planning never creates a ZIP. A final bundle requires an independent approval
bound to the exact runtime sources, documents, binding and frozen 1.2 model.
Source 1.2, data, databases, environments and existing archives are never edited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from uuid import uuid4
import zipfile

APP_VERSION = "1.3.0"
MODEL_VERSION = "1.2.0"
FIXED_RUN = "b0_20261117T095155Z_d87d216b"
FIXED_CHECKPOINT = "8c02f2f2948a8494f3419d6a7ca5ee830aa5c3c5095d1e41215d627c9f96e6d3"
LEGACY_DB_BASELINE_SHA = "7cf0c2453cea46a4b4e3eb689f40dcb3f7cfa8ac8bb0653b452334ae10c32720"
LEGACY_DB_OBSERVED_SHA = "d8fa562c15aa59449fd310ba454c7ab862676e20e4cecb13f37811aeaaa38a22"
RELEASE_ROOT = Path(__file__).resolve().parents[1]
BASELINE_REL = Path("코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0")
SOURCE_SUFFIXES = {".py", ".js", ".mjs", ".css", ".html", ".json", ".toml", ".ps1", ".cmd"}
SOURCE_FILENAMES = {"requirements.txt"}
ROOT_LAUNCHER_TEMPLATES = {"검토화면_실행.ps1": "tools/root_launcher_templates/검토화면_실행.ps1",
                           "검토화면_실행.cmd": "tools/root_launcher_templates/검토화면_실행.cmd"}
GENERATED = {"SOURCE_PROVENANCE.json", "SOURCE_DIFF_MANIFEST.json"}
EXCLUDED = {"outputs", ".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", "site-packages"}
FORBIDDEN_SUFFIXES = {".hea", ".dat", ".npz", ".pt", ".sqlite3", ".sqlite", ".db", ".pyc", ".pyo", ".dll", ".exe", ".pyd"}
DOCUMENT_SUFFIXES = {".md", ".html", ".pdf", ".docx", ".hwpx", ".json", ".jsonl", ".txt"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def project_path(root, relative):
    value = str(relative).replace("\\", "/")
    pure = PurePosixPath(value)
    if not pure.parts or pure.is_absolute() or ".." in pure.parts or ":" in value:
        raise ValueError("Use a project-relative child path: " + value)
    path = (root / Path(*pure.parts)).resolve()
    if path == root.resolve() or not path.is_relative_to(root.resolve()):
        raise ValueError("Path leaves the intended project directory: " + value)
    return path


def allowed_payload(path, root):
    relative = path.relative_to(root)
    parts = relative.parts
    if path.is_symlink() or not path.is_file() or set(parts) & (EXCLUDED - {"outputs"}):
        return False
    if {"원격소스", "참고통합초안"} & set(parts):
        return False
    if any(parts[i:i + 3] == ("v1", "1.1", "1.1.0") for i in range(max(0, len(parts) - 2))):
        return False
    return path.suffix.lower() not in FORBIDDEN_SUFFIXES and not path.name.endswith((".tmp", ".part", "-wal", "-shm", "-journal"))


def source_paths(release=RELEASE_ROOT):
    return sorted(path for path in release.rglob("*") if path.is_file() and not path.is_symlink()
                  and not set(path.relative_to(release).parts) & EXCLUDED
                  and path.name not in GENERATED
                  and (path.suffix.lower() in SOURCE_SUFFIXES or path.name in SOURCE_FILENAMES))


def source_fingerprints(release=RELEASE_ROOT):
    return {path.relative_to(release).as_posix(): sha(path) for path in source_paths(release)}


def validate_fixed_model(root, release=RELEASE_ROOT):
    path = release / "config/model_binding.json"
    config = read_json(path)
    if type(config.get("schema_version")) is not int:
        raise ValueError("Binding schema_version must be integer 1")
    required = {"schema_version": 1, "app_version": APP_VERSION, "training_code_version": MODEL_VERSION,
                "run_id": FIXED_RUN, "checkpoint_sha256": FIXED_CHECKPOINT,
                "weights_copied": False, "training_authorized_in_this_release": False}
    for key, value in required.items():
        if config.get(key) != value or (isinstance(value, bool) and config.get(key) is not value):
            raise ValueError("Pinned model binding differs: " + key)
    run = project_path(root, config["model_run_dir"])
    if run != (root / BASELINE_REL / "outputs" / FIXED_RUN).resolve():
        raise ValueError("Model reference must retain the original approved 1.2 run path")
    manifest_path = run / "manifest.json"
    if sha(manifest_path) != config["manifest_sha256"]:
        raise ValueError("Pinned model manifest hash differs")
    manifest = read_json(manifest_path)
    if (manifest.get("status") != "complete" or manifest.get("run_id") != FIXED_RUN or manifest.get("code_version") != MODEL_VERSION
            or manifest.get("test_locked") is not True or manifest.get("model_variant") != "B0"):
        raise ValueError("A completed approved 1.2 model is required")
    checkpoint = manifest["selected_checkpoint"]
    if Path(checkpoint).name != checkpoint or checkpoint != config["checkpoint_name"]:
        raise ValueError("Unsafe or different selected checkpoint")
    if manifest["checkpoint_sha256"] != FIXED_CHECKPOINT or sha(run / checkpoint) != FIXED_CHECKPOINT:
        raise ValueError("Pinned checkpoint hash differs")
    pre_hash = hashlib.sha256(json.dumps(manifest["preprocessing"], sort_keys=True).encode()).hexdigest()
    if pre_hash != config["preprocessing_hash"] or sha(run / "preprocessing.json") != config["preprocessing_file_sha256"]:
        raise ValueError("Pinned preprocessing differs")
    for key in ("architecture_version", "decision_rule_version", "threshold_rule", "threshold"):
        if manifest.get(key) != config.get(key):
            raise ValueError("Pinned model contract differs: " + key)
    saved_sources = {name.replace("\\", "/"): value for name, value in manifest["code_sha256"].items()}
    for name in ("__init__.py", "data.py", "metadata.py", "model.py", "runtime.py", "signals.py"):
        if sha(release / "vt_review" / name) != saved_sources["vt_review/" + name]:
            raise ValueError("Frozen inference core changed: " + name)
    return {"configuration": config, "configuration_sha256": sha(path), "run_dir": run, "manifest": manifest}


def legacy_db_exception(root, evidence_path, resource, baseline_sha, current_sha):
    report = read_json(evidence_path)
    expected = {"kind": "legacy_1_2_database_activity", "status": "documented",
                "resource_project_path": resource.relative_to(root).as_posix(),
                "baseline_sha256": LEGACY_DB_BASELINE_SHA, "current_sha256": LEGACY_DB_OBSERVED_SHA}
    if baseline_sha != LEGACY_DB_BASELINE_SHA or current_sha != LEGACY_DB_OBSERVED_SHA:
        raise ValueError("Legacy DB changed beyond the one documented observation; new independent evidence is required")
    if not isinstance(report, dict) or any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Legacy DB exception evidence does not match the narrowly documented resource/hash pair")
    return {**expected, "evidence_path": evidence_path.relative_to(root).as_posix(), "evidence_sha256": sha(evidence_path)}


def preservation(root, release=RELEASE_ROOT, exception_evidence=()):
    candidates = sorted((release / "outputs").glob("bootstrap_*/original_1_2_full_file_baseline.json"))
    if len(candidates) != 1:
        raise ValueError("Exactly one original bootstrap preservation baseline is required")
    baseline_dir = candidates[0].parent
    baseline = read_json(candidates[0])
    original = Path(baseline["source_release"])
    changed = [name for name, record in baseline["files"].items()
               if not (original / name).is_file() or sha(original / name) != record["sha256"]]
    added = sorted(str(path.relative_to(original)) for path in original.rglob("*")
                   if path.is_file() and str(path.relative_to(original)) not in baseline["files"])
    shared = read_json(baseline_dir / "shared_environment_baseline.json")
    shared_record = read_json(root / "공통환경/shared_python.json")
    python = shared_record["python"]
    if Path(sys.executable).resolve() == Path(python).resolve():
        packages = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in importlib.metadata.distributions()}
    else:
        code = "import importlib.metadata as m,json;print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"
        packages = json.loads(subprocess.check_output([python, "-B", "-c", code], text=True, encoding="utf-8"))
    package_changes = {name: {"before": value, "now": packages.get(name.lower().replace("_", "-"))}
                       for name, value in shared["existing_packages"].items()
                       if packages.get(name.lower().replace("_", "-")) != value}
    data = read_json(baseline_dir / "data_baseline.json")
    data_root = Path(data["root"])
    metadata_changes = [name for name, value in data["metadata_sha256"].items() if sha(data_root / name) != value]
    environment_ok = (shared_record == shared["shared_python_record"] and sha(python) == shared["shared_python_sha256"]
                      and sha(shared_record["kernel_config"]) == shared["kernel_sha256"])
    exceptions = []
    unacknowledged = list(changed)
    if exception_evidence:
        if len(exception_evidence) != 1:
            raise ValueError("Only the one specifically documented legacy DB exception is supported")
        pointer = read_json(original / "outputs/review_desk_workspace.json")
        resource = (original / "outputs" / pointer["folder"] / "review_desk.sqlite3").resolve()
        if not resource.is_relative_to((original / "outputs").resolve()):
            raise ValueError("Unsafe legacy DB pointer")
        key = str(resource.relative_to(original))
        if key not in changed or key not in baseline["files"]:
            raise ValueError("The supplied exception is not the currently changed baseline DB")
        evidence = project_path(root, exception_evidence[0])
        if not evidence.is_relative_to((release / "outputs").resolve()):
            raise ValueError("Exception evidence must belong to this 1.3 outputs directory")
        exceptions.append(legacy_db_exception(root, evidence, resource, baseline["files"][key]["sha256"], sha(resource)))
        unacknowledged.remove(key)
    result = {"original_files_checked": len(baseline["files"]), "original_changed": changed, "original_added": added,
              "original_unchanged_count": len(baseline["files"]) - len(changed),
              "unacknowledged_original_changes": unacknowledged, "preservation_exceptions": exceptions,
              "existing_packages_checked": len(shared["existing_packages"]), "existing_package_changes": package_changes,
              "shared_environment_unchanged": environment_ok, "metadata_changes": metadata_changes,
              "full_waveform_hash_recomputed": False, "bootstrap_baseline": str(candidates[0])}
    result["passed"] = not unacknowledged and not added and not package_changes and not metadata_changes and environment_ok
    result["status"] = "documented_legacy_db_activity_requires_final_acknowledgement" if exceptions else "unchanged"
    if not result["passed"]:
        raise ValueError("Original artifact preservation failed: " + json.dumps(result, ensure_ascii=False))
    return result


def document_paths(root, documents, final_reports, record_dirs):
    selected = set()
    for relative in [*documents, *final_reports]:
        path = project_path(root, relative)
        if not allowed_payload(path, root) or path.suffix.lower() not in DOCUMENT_SUFFIXES:
            raise ValueError("Missing or disallowed document: " + relative)
        selected.add(path)
    for relative in record_dirs:
        directory = project_path(root, relative)
        if not directory.is_dir() or not directory.is_relative_to((root / "개발기록").resolve()):
            raise ValueError("Record directories must be existing children of 개발기록")
        for path in directory.rglob("*"):
            if allowed_payload(path, root):
                selected.add(path)
    return sorted(selected)


def approval_issues(approval, source_map, document_map, binding_hash, preservation_exceptions=(), evidence_bindings=None):
    if not isinstance(approval, dict):
        return ["Final approval must be a JSON object"]
    expected = {"status": "approved_final", "app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION,
                "training_run_id": FIXED_RUN, "checkpoint_sha256": FIXED_CHECKPOINT, "binding_sha256": binding_hash}
    issues = ["Final approval differs: " + key for key, value in expected.items() if approval.get(key) != value]
    for key in ("unresolved", "pending"):
        if type(approval.get(key)) is not list or approval[key] != []:
            issues.append(key + " must be a present empty array")
    if not source_map or approval.get("source_sha256") != source_map:
        issues.append("Final approval source_sha256 must match the exact current source keyset and hashes")
    if not document_map or approval.get("document_sha256") != document_map:
        issues.append("Final approval document_sha256 must match the exact explicit document/record keyset and hashes")
    if approval.get("preservation_exceptions") != list(preservation_exceptions):
        issues.append("Final approval must explicitly match preservation_exceptions, including evidence and baseline/current hashes")
    for key in ("evidence_sha256", "evidence_kind", "evidence_payload_sha256"):
        expected_map = (evidence_bindings or {}).get(key)
        if not expected_map or approval.get(key) != expected_map:
            issues.append("Final approval " + key + " must match the exact explicitly selected evidence keyset and values")
    return issues


def provenance_issues(provenance, source_map, document_map, model, preserved):
    if not isinstance(provenance, dict):
        return ["Current SOURCE_PROVENANCE must be a JSON object"]
    expected = {"schema_version": 1, "app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION,
                "state": "frozen_pending_independent_approval", "source_sha256": source_map,
                "document_sha256": document_map, "binding_sha256": model["configuration_sha256"],
                "fixed_model": model["configuration"], "preservation": preserved,
                "weights_copied_into_local_1_3": False, "training_performed": False,
                "completion_or_approval_claim": False}
    return ["Refresh and freeze current SOURCE_PROVENANCE; differs: " + key for key, value in expected.items()
            if provenance.get(key) != value or (isinstance(value, bool) and provenance.get(key) is not value)]


def selected_evidence_bindings(root, reports, files):
    paths = [item["path"] for item in reports]
    if len(paths) != len(set(paths)):
        raise ValueError("Each representative evidence report must be selected once with one explicit kind")
    return {"evidence_sha256": {item["path"]: item["sha256"] for item in reports},
            "evidence_kind": {item["path"]: item["kind"] for item in reports},
            "evidence_payload_sha256": {path.relative_to(root).as_posix(): sha(path) for path in files}}


def add_root_launcher_aliases(payload, source_map, root, release=RELEASE_ROOT):
    aliases = {}
    for destination, source in ROOT_LAUNCHER_TEMPLATES.items():
        member = (release / source).relative_to(root).as_posix()
        if destination in payload or source not in source_map or member not in payload:
            raise ValueError("Missing reviewed root launcher template or colliding payload: " + source)
        content = payload[member]
        if hashlib.sha256(content).hexdigest() != source_map[source]:
            raise ValueError("Root launcher template differs from the reviewed source: " + source)
        payload[destination] = content
        aliases[destination] = {"source": source, "sha256": source_map[source]}
    return aliases


def model_info(report):
    value = report.get("model_info") or report.get("model") or {}
    return value if isinstance(value, dict) else {}


def evidence_issues(kind, report, binding_hash):
    if not isinstance(report, dict) or report.get("status") != "passed":
        return [kind + " report is not passed"]
    info = model_info(report)
    app = report.get("app_version") or info.get("app_version") or report.get("code_version")
    run = report.get("training_run_id") or info.get("run_id")
    checkpoint = report.get("checkpoint_sha256") or info.get("checkpoint_hash")
    model_binding = info.get("model_binding") or {}
    bound = report.get("binding_sha256") or (model_binding.get("binding_sha256") if isinstance(model_binding, dict) else None)
    issues = []
    if (report.get("is_fixture") or report.get("fixture") or report.get("synthetic")
            or re.search(r"fixture|synthetic", str(report.get("source", "")), re.I)):
        issues.append(kind + " evidence declares fixture/synthetic input")
    for name, actual, expected in (("app", app, APP_VERSION), ("run", run, FIXED_RUN),
                                   ("checkpoint", checkpoint, FIXED_CHECKPOINT), ("binding", bound, binding_hash)):
        if actual != expected:
            issues.append(kind + " evidence differs: " + name)
    if report.get("test_waveforms_read", 0) != 0 or report.get("training_performed", False) is not False:
        issues.append(kind + " evidence reports out-of-scope test use or training")
    if report.get("errors") or report.get("failures") or report.get("exceptions"):
        issues.append(kind + " evidence retains failures")
    return issues


def collect_evidence(root, selections, binding_hash):
    files, reports, blockers = set(), [], []
    for selection in selections:
        if "=" not in selection:
            raise ValueError("Use --evidence kind=project-relative-file-or-folder")
        kind, relative = selection.split("=", 1)
        path = project_path(root, relative)
        if not path.is_relative_to((RELEASE_ROOT / "outputs").resolve()):
            raise ValueError("Evidence must be from this 1.3 outputs directory")
        if re.search(r"(^|[/_-])(fixture|incomplete)([/_.-]|$)", path.as_posix(), re.I):
            raise ValueError("Fixture/incomplete evidence is excluded by default")
        primary = path / "report.json" if path.is_dir() else path
        report = read_json(primary)
        if not isinstance(report, dict):
            raise ValueError("Evidence must be a JSON object: " + str(primary))
        if kind in {"qa", "ui", "browser"}:
            blockers.extend(evidence_issues(kind, report, binding_hash))
        elif report.get("status") not in {"passed", "approved_final", "completed", "complete"}:
            blockers.append(kind + " evidence is incomplete")
        reports.append({"kind": kind, "path": primary.relative_to(root).as_posix(), "sha256": sha(primary), "report": report})
        for candidate in path.rglob("*") if path.is_dir() else [path]:
            if not candidate.is_file():
                continue
            if not allowed_payload(candidate, root):
                raise ValueError("Disallowed file in selected evidence: " + str(candidate))
            files.add(candidate)
    present = {item["kind"] for item in reports}
    blockers.extend("Missing explicit " + kind + " evidence" for kind in sorted({"qa", "ui", "browser"} - present))
    full_validation = any(item["kind"] == "qa" and isinstance(item["report"].get("validation_all"), dict)
                          and item["report"]["validation_all"].get("status") == "passed"
                          and item["report"]["validation_all"].get("official_events") == 495 for item in reports)
    if not full_validation:
        blockers.append("A passed qa report covering the official 495 validation events is required")
    return sorted(files), reports, blockers


def refresh_provenance(root, source_map, document_map, model, preserved, freeze=False):
    value = {"schema_version": 1, "app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION,
             "generated_utc": utc_now(), "client_date": datetime.now(timezone(timedelta(hours=9))).date().isoformat(),
             "state": "frozen_pending_independent_approval" if freeze else "draft_pending_final_freeze",
             "basis": "approved independent local 1.2 plus separate 1.3 review extensions",
             "remote_usage": "reviewed_reference_only; no teammate source or remote mutation",
             "source_sha256": source_map, "document_sha256": document_map,
             "binding_sha256": model["configuration_sha256"], "fixed_model": model["configuration"],
             "preservation": preserved, "weights_copied_into_local_1_3": False,
             "training_performed": False, "completion_or_approval_claim": False}
    comparisons = []
    original = root / BASELINE_REL
    for name, current in source_map.items():
        before_path = original / name
        before = sha(before_path) if before_path.is_file() else None
        comparisons.append({"path": name, "sha256": current, "baseline_1_2_sha256": before,
                            "change": "unchanged" if before == current else "changed" if before else "added"})
    diff = {"app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION,
            "generated_utc": value["generated_utc"], "source_baseline": BASELINE_REL.as_posix(),
            "files": comparisons, "source_1_2_modified": False}
    output = RELEASE_ROOT / "outputs" / ("provenance_" + stamp())
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("SOURCE_PROVENANCE.json", value), ("SOURCE_DIFF_MANIFEST.json", diff)):
        target = RELEASE_ROOT / name
        if target.exists():
            (output / ("previous_" + name)).write_bytes(target.read_bytes())
        temporary = target.with_suffix(".json.tmp")
        temporary.write_bytes(encoded(data))
        temporary.replace(target)
        (output / name).write_bytes(encoded(data))
    return output


def write_verified_archive(output, payload):
    sidecar = output.with_suffix(".zip.sha256")
    if output.exists() or sidecar.exists():
        raise FileExistsError("Existing ZIP or checksum was preserved: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(payload.items()):
            archive.writestr(name, content)
    with zipfile.ZipFile(output, "r") as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(payload):
            raise ValueError("ZIP member/CRC verification failed")
        for name, content in payload.items():
            if hashlib.sha256(archive.read(name)).digest() != hashlib.sha256(content).digest():
                raise ValueError("ZIP payload SHA256 mismatch: " + name)
    digest = sha(output)
    with sidecar.open("x", encoding="utf-8") as stream:
        stream.write(digest + "  " + output.name + "\n")
    return digest


def run(args):
    root = Path(args.root).resolve()
    if not RELEASE_ROOT.is_relative_to(root):
        raise ValueError("Use this release's actual personal project root")
    model = validate_fixed_model(root)
    preserved = preservation(root, exception_evidence=args.preservation_exception)
    source_map = source_fingerprints()
    docs = document_paths(root, args.document, args.final_report, args.record_dir)
    document_map = {path.relative_to(root).as_posix(): sha(path) for path in docs}
    if args.refresh_provenance:
        saved = refresh_provenance(root, source_map, document_map, model, preserved, args.freeze_provenance)
        print("PROVENANCE=" + str(saved))
    if args.provenance_only:
        print(json.dumps({"source_files": len(source_map), "document_files": len(document_map), "preservation": preserved,
                          "status": "inventory_only_not_approval"}, ensure_ascii=False))
        return 0
    evidence_files, reports, blockers = collect_evidence(root, args.evidence, model["configuration_sha256"])
    evidence_bindings = selected_evidence_bindings(root, reports, evidence_files)
    provenance_path = RELEASE_ROOT / "SOURCE_PROVENANCE.json"
    current_provenance = read_json(provenance_path) if provenance_path.is_file() else {}
    blockers.extend(provenance_issues(current_provenance, source_map, document_map, model, preserved))
    if not args.final_report or not args.record_dir or not args.document:
        blockers.append("Explicit versioned final report, development record directory and user documents are required")
    for relative in args.final_report:
        if re.search(r"_v\d+\.\d+\.\d+\.", Path(relative).name) is None:
            blockers.append("Final report filename must state its document version: " + relative)
    approval_path = project_path(root, args.review_report) if args.review_report else None
    if approval_path is None or not approval_path.is_file():
        blockers.append("An explicit independent approved_final report is required")
    else:
        if not approval_path.is_relative_to((RELEASE_ROOT / "outputs").resolve()):
            raise ValueError("Final approval must belong to this 1.3 outputs directory")
        blockers.extend(approval_issues(read_json(approval_path), source_map, document_map, model["configuration_sha256"],
                                        preserved["preservation_exceptions"], evidence_bindings))
    files = set(source_paths()) | set(docs) | set(evidence_files)
    files.add(RELEASE_ROOT / "requirements.txt")
    for name in GENERATED:
        path = RELEASE_ROOT / name
        if path.is_file():
            files.add(path)
    for name in ("shared_python.json", "existing_packages_20261117.json", "environment_verification_20261117.json"):
        files.add(root / "공통환경" / name)
    if approval_path is not None and approval_path.is_file():
        files.add(approval_path)
    for exception in preserved["preservation_exceptions"]:
        files.add(root / exception["evidence_path"])
    payload = {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(files) if allowed_payload(path, root)}
    root_launcher_aliases = add_root_launcher_aliases(payload, source_map, root)
    # Only ZIP payload bytes receive the one original-path model reference set.
    # No weights or original outputs are copied into the local 1.3 folder.
    model_dir = model["run_dir"]
    selected_seed = model["manifest"]["selected_seed"]
    reference_names = ["manifest.json", model["configuration"]["checkpoint_name"], "preprocessing.json", "dataset_summary.json",
                       f"validation_report_seed{selected_seed}.json", f"validation_predictions_seed{selected_seed}.csv"]
    for name in reference_names:
        path = model_dir / name
        payload[path.relative_to(root).as_posix()] = path.read_bytes()
    reference_hashes = {"manifest.json": model["configuration"]["manifest_sha256"],
                        model["configuration"]["checkpoint_name"]: FIXED_CHECKPOINT,
                        "preprocessing.json": model["configuration"]["preprocessing_file_sha256"]}
    for name, expected in reference_hashes.items():
        member = (model_dir / name).relative_to(root).as_posix()
        if hashlib.sha256(payload[member]).hexdigest() != expected:
            raise ValueError("Captured model reference differs from the pinned binding: " + name)
    data_root = root / "데이터셋/VTaC/1.1"
    payload["데이터셋/VTaC/1.1/LICENSE.txt"] = (data_root / "LICENSE.txt").read_bytes()
    payload["COMMON_DATA_LINK.json"] = encoded({"dataset": "VTaC 1.1", "shared_data_root": str(data_root),
                                                "environment_variable": "VTAC_DATA_ROOT", "waveforms_included": False})
    payload["배포_실행안내.txt"] = ("VT Review Desk 1.3.0 / model training code 1.2.0\n"
        "이 ZIP은 별도 폴더에 풀고 기존 파일을 덮어쓰지 마세요. 공유 Python은 공통환경/shared_python.json의 기존 경로를 재사용합니다.\n"
        "같은 PC의 공통 파형은 COMMON_DATA_LINK.json에 기록된 위치에 유지합니다. 새 폴더에서 PowerShell로 다음을 실행합니다:\n"
        "$env:VTAC_DATA_ROOT = '" + str(data_root).replace("'", "''") + "'\n"
        "& '.\\검토화면_실행.ps1' -NoBrowser\n"
        "루트 검토화면_실행.cmd의 기본 실행은 브라우저를 엽니다. 자동 검사는 -NoBrowser로 실행합니다.\n"
        "기본 주소는 127.0.0.1:8502입니다. 가중치 한 세트는 원래1.2 run 경로에 포함하며 현재1.3 코드가 명시적으로 참조합니다.\n"
        "최종 승인 JSON과 명시한 문서·검증 기록을 함께 확인하세요. 새 학습·피드백 학습·임상 효과를 주장하는 배포가 아닙니다.\n").encode("utf-8")
    manifest = {"app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION, "created_utc": utc_now(),
                "package_status": "completed_evidence_bundle" if not blockers else "not_ready_no_zip_created",
                "blockers": blockers, "fixed_training_run_id": FIXED_RUN, "checkpoint_sha256": FIXED_CHECKPOINT,
                "binding_sha256": model["configuration_sha256"], "source_sha256": source_map, "document_sha256": document_map,
                **evidence_bindings, "root_launcher_aliases": root_launcher_aliases,
                "evidence": [{key: value for key, value in item.items() if key != "report"} for item in reports],
                "final_approval": approval_path.relative_to(root).as_posix() if approval_path is not None else None,
                "model_reference_files": [(model_dir / name).relative_to(root).as_posix() for name in reference_names],
                "original_1_2_source_required_at_original_path": False, "shared_data_copied": False,
                "preservation": preserved, "files": {name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                                                       for name, value in sorted(payload.items())}}
    if args.dry_run:
        print(json.dumps({"dry_run": True, "ready_for_final_package": not blockers, "blockers": blockers,
                          "payload_files": len(payload), "payload_bytes": sum(map(len, payload.values())),
                          "model_reference_files": manifest["model_reference_files"],
                          "root_launcher_aliases": root_launcher_aliases,
                          "review_binding_inputs": {"app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION,
                              "training_run_id": FIXED_RUN, "checkpoint_sha256": FIXED_CHECKPOINT,
                              "binding_sha256": model["configuration_sha256"], "source_sha256": source_map,
                              "document_sha256": document_map, "preservation_exceptions": preserved["preservation_exceptions"],
                              **evidence_bindings}}, ensure_ascii=False, indent=2))
        return 0
    if blockers:
        raise ValueError("No ZIP created; final acceptance is incomplete: " + "; ".join(blockers))
    if source_fingerprints() != source_map or any(sha(path) != document_map[path.relative_to(root).as_posix()] for path in docs):
        raise ValueError("Sources or documents changed while planning; freeze and review again")
    for name, expected in source_map.items():
        member = (RELEASE_ROOT / name).relative_to(root).as_posix()
        if hashlib.sha256(payload[member]).hexdigest() != expected:
            raise ValueError("Packaged source differs from reviewed source: " + name)
    for member, expected in document_map.items():
        if hashlib.sha256(payload[member]).hexdigest() != expected:
            raise ValueError("Packaged document differs from reviewed document: " + member)
    for member, expected in evidence_bindings["evidence_payload_sha256"].items():
        if hashlib.sha256(payload[member]).hexdigest() != expected:
            raise ValueError("Evidence changed during packaging: " + member)
    captured_provenance = json.loads(payload[provenance_path.relative_to(root).as_posix()].decode("utf-8-sig"))
    if provenance_issues(captured_provenance, source_map, document_map, model, preserved):
        raise ValueError("Captured SOURCE_PROVENANCE changed during packaging")
    captured_approval = json.loads(payload[approval_path.relative_to(root).as_posix()].decode("utf-8-sig"))
    if approval_issues(captured_approval, source_map, document_map, model["configuration_sha256"],
                       preserved["preservation_exceptions"], evidence_bindings):
        raise ValueError("Captured approval changed during packaging")
    for exception in preserved["preservation_exceptions"]:
        if (sha(root / exception["resource_project_path"]) != exception["current_sha256"]
                or hashlib.sha256(payload[exception["evidence_path"]]).hexdigest() != exception["evidence_sha256"]):
            raise ValueError("The documented legacy DB observation or its evidence changed; review again")
    payload["PACKAGE_MANIFEST.json"] = encoded(manifest)
    payload["SHA256SUMS.txt"] = "".join(hashlib.sha256(value).hexdigest() + "  " + name + "\n"
                                         for name, value in sorted(payload.items())).encode("utf-8")
    destination = project_path(root, "배포/" + (args.output or ("VT_ReviewDesk_v1.3.0_" + stamp() + ".zip")))
    if destination.suffix.lower() != ".zip":
        raise ValueError("A new ZIP filename is required")
    digest = write_verified_archive(destination, payload)
    output = RELEASE_ROOT / "outputs" / ("package_" + stamp())
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "archive_bytes_verified_pending_independent_archive_review", "zip": str(destination),
              "sha256": digest, "members": len(payload), "crc_passed": True, "all_payload_sha256_passed": True,
              "app_version": APP_VERSION, "model_training_code_version": MODEL_VERSION, "finished_utc": utc_now()}
    (output / "report.json").write_bytes(encoded(result))
    print(json.dumps(result, ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--refresh-provenance", action="store_true")
    parser.add_argument("--freeze-provenance", action="store_true")
    parser.add_argument("--provenance-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--review-report", help="Explicit 1.3 approved_final JSON")
    parser.add_argument("--preservation-exception", action="append", default=[], help="Explicit independent evidence for the one documented legacy 1.2 DB activity; final approval must acknowledge its exact object")
    parser.add_argument("--evidence", action="append", default=[], help="kind=project-relative-file-or-folder; required kinds: qa, ui, browser")
    parser.add_argument("--document", action="append", default=[], help="Explicit user/version document; repeatable")
    parser.add_argument("--final-report", action="append", default=[], help="Explicit versioned final report; repeatable")
    parser.add_argument("--record-dir", action="append", default=[], help="Explicit versioned development records and append ledger directory")
    parser.add_argument("--output", help="New unique ZIP filename below 배포; existing files are refused")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError) as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
