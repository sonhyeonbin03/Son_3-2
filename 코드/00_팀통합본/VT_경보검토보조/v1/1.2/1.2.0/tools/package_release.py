"""Build a reviewable VT release ZIP without copying the shared data or kernel.

Use --provenance-only --refresh-provenance after a source change. Final packaging
requires completed actual evidence; --allow-incomplete explicitly labels a draft.
Only generated provenance aliases may be refreshed. ZIPs are always exclusive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import zipfile

if __package__:
    from .download_verified import RELEASE_ROOT, VERSION, checked_target, load_original
else:
    from download_verified import RELEASE_ROOT, VERSION, checked_target, load_original


REMOTE_HEAD = "3ba8d352e032af0a2e5ab12ec313447b1b931aa9"
OLD_REL = Path("코드/00_팀통합본/VT_경보검토보조/v1/1.0/1.0.0")
PREP_REL = Path("00_준비패키지/VT_로컬작업공간_이전_v1.0.0")
GENERATED = {"SOURCE_PROVENANCE.json", "SOURCE_DIFF_MANIFEST.json"}
EXCLUDED_PARTS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"}
EXCLUDED_NAMES = {"trainval_inputs.npz"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_file(path):
    return (path.is_file() and not path.is_symlink()
            and not set(path.parts) & EXCLUDED_PARTS
            and path.name not in EXCLUDED_NAMES
            and path.suffix not in {".pyc", ".pyo"}
            and not path.name.endswith((".vt-download.part", ".tmp", ".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal")))


def source_files():
    return sorted(path for path in RELEASE_ROOT.rglob("*") if safe_file(path)
                  and "outputs" not in path.relative_to(RELEASE_ROOT).parts
                  and path.name not in GENERATED)


def preservation(root):
    baseline_path = root / "공통환경/baseline_preservation_20261117.json"
    baseline = read_json(baseline_path)
    checks = []
    for name, expected in baseline["files"].items():
        path = Path(name)
        actual = sha(path) if path.is_file() else None
        checks.append({"path": name, "expected_sha256": expected, "actual_sha256": actual, "unchanged": actual == expected})
    changed = [row["path"] for row in checks if not row["unchanged"]]
    existing = read_json(root / "공통환경/existing_packages_20261117.json")
    python = baseline["shared_python"]
    if Path(sys.executable).resolve() == Path(python).resolve():
        current = {dist.metadata["Name"].lower().replace("_", "-"): dist.version for dist in importlib.metadata.distributions()}
    else:
        code = "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"
        current = json.loads(subprocess.check_output([python, "-c", code], text=True, encoding="utf-8"))
    changed_packages = {name: {"before": version, "after": current.get(name.lower().replace("_", "-"))}
                        for name, version in existing.items() if current.get(name.lower().replace("_", "-")) != version}
    old = (root / OLD_REL).resolve()
    old_checks = [row for row in checks if Path(row["path"]).is_relative_to(old)]
    return {"baseline_manifest": str(baseline_path), "baseline_file_checks": checks,
            "baseline_files_checked": len(checks), "changed_baseline_files": changed,
            "old_release_files_checked": len(old_checks),
            "old_release_changed_files": [row["path"] for row in old_checks if not row["unchanged"]],
            "shared_python": python, "kernel_config": baseline["kernel_config"],
            "existing_package_count": len(existing), "changed_existing_packages": changed_packages,
            "added_packages": {name: version for name, version in current.items() if name not in {n.lower().replace('_', '-') for n in existing}},
            "new_environment_created": False, "passed": not changed and not changed_packages}


def provenance(root, refresh=False, freeze=False):
    check = preservation(root)
    if not check["passed"]:
        raise ValueError("Baseline/kernel/package preservation failed: " + str(check))
    original = load_original(root)
    records = []
    for path in source_files():
        relative = path.relative_to(RELEASE_ROOT)
        old = root / OLD_REL / relative
        current_hash = sha(path)
        old_hash = sha(old) if old.is_file() else None
        user_source = relative.as_posix() in {"vt_review/metadata.py", "vt_review/signals.py"} and old_hash == current_hash
        records.append({"path": relative.as_posix(), "sha256": current_hash, "bytes": path.stat().st_size,
                        "origin": "user_supplied_original_1.0.0" if user_source else "independently_authored_local_code_or_document_in_current_session",
                        "baseline_1_0_sha256": old_hash,
                        "vs_1_0": "unchanged" if old_hash == current_hash else ("changed" if old_hash else "added")})
    source_map = {row["path"]: row["sha256"] for row in records}
    preparation_zip = original.BUNDLE / "assets" / "VT_경보검토보조_구현시작_v1.0.0.zip"
    value = {
        "schema_version": 1, "code_version": VERSION, "generated_utc": now(),
        "project_root": str(root), "release_root": str(RELEASE_ROOT),
        "state": "code_frozen_pending_final_review" if freeze else "pending_final_code_freeze",
        "implementation_basis": "user_handoff_and_independently_authored_local_implementation",
        "completion_claim": "This source inventory does not assert data download, model training, evaluation or approval completion.",
        "remote": {"usage": "reviewed_reference_only", "not_used_as_implementation_basis": True,
                     "copied_teammate_files": [], "repository": "https://github.com/sonhyeonbin03/Son_3-2",
                     "branch": "upload/first-demo-app", "commit": REMOTE_HEAD,
                     "url": "https://github.com/sonhyeonbin03/Son_3-2/tree/" + REMOTE_HEAD,
                     "reference_source_included_in_package": False},
        "baseline": {"version": "1.0.0", "path": OLD_REL.as_posix(),
                     "original_zip": str(preparation_zip.relative_to(root)), "original_zip_sha256": sha(preparation_zip)},
        "local_changes": {"model": "Independently authored CPU CNN; architecture and actual training configuration are bound by the final local manifest, not a teammate checkpoint.",
                          "selection": "Train-only normalization/training, validation model/threshold selection; local test remains locked.",
                          "ui": "New independently authored settings/controller/journal/views/main implementation; no teammate UI or earlier integration-draft UI files were imported.",
                          "tools": "Verified resumable parallel download and header-only structural audit reuse the preserved preparation contract.",
                          "original_data": "Shared dataset stays at one external common path; no waveform copy per code version."},
        "preservation": check, "source_sha256": source_map,
        "source_diff_manifest": "SOURCE_DIFF_MANIFEST.json",
    }
    diff = {"schema_version": 1, "generated_utc": value["generated_utc"],
            "code_version": VERSION, "remote_usage": "reviewed_reference_only", "files": records,
            "copied_teammate_files": [],
            "baseline_original_files_modified": check["old_release_changed_files"]}
    destinations = {"SOURCE_PROVENANCE.json": value, "SOURCE_DIFF_MANIFEST.json": diff}
    if refresh or not all((RELEASE_ROOT / name).is_file() for name in destinations):
        for name, data in destinations.items():
            target = RELEASE_ROOT / name
            temporary = target.with_suffix(".json.tmp")
            temporary.write_bytes(encoded(data))
            os.replace(temporary, target)
    elif read_json(RELEASE_ROOT / "SOURCE_PROVENANCE.json").get("source_sha256") != source_map:
        raise ValueError("Source hashes changed. Re-run with --refresh-provenance after code freeze.")
    return value


def discover_evidence(root):
    outputs = RELEASE_ROOT / "outputs"
    selected = {}
    candidates = sorted((p for p in outputs.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True) if outputs.exists() else []
    for folder in candidates:
        if "fixture" in folder.name.lower():
            continue
        try:
            if folder.name.startswith("download_") and "download" not in selected:
                record = read_json(folder / "다운로드기록.json")
                if (record.get("tool_version") == VERSION and record.get("status") == "completed"
                        and record.get("all_labeled_waveforms_verified") and record.get("checked_waveform_files") == 10074):
                    selected["download"] = folder
            elif folder.name.startswith("dataset_audit_") and "dataset_audit" not in selected:
                record = read_json(folder / "audit_summary.json")
                if record.get("code_version") == VERSION and record.get("status") == "completed" and record.get("full_header_structure_verified"):
                    selected["dataset_audit"] = folder
            elif folder.name.startswith("b0_") and "training" not in selected:
                record = read_json(folder / "manifest.json")
                coverage = record.get("dataset_summary", {}).get("coverage", {})
                if (record.get("code_version") == VERSION and record.get("status") == "complete" and record.get("test_locked")
                        and Path(record.get("data_root", ".")).resolve() == (root / "데이터셋/VTaC/1.1").resolve()
                        and coverage.get("train", {}).get("official_events") == 4060
                        and coverage.get("val", {}).get("official_events") == 495):
                    selected["training"] = folder
            elif folder.name.startswith("ui_desk_verify_") and "trained_ui" not in selected:
                record = read_json(folder / "report.json")
                if (record.get("code_version") == VERSION and record.get("status") == "passed" and record.get("source") == "actual_local_VTaC_1.1"
                        and record.get("model_info", {}).get("status") == "trained" and not record.get("exceptions")):
                    selected["trained_ui"] = folder
        except (OSError, ValueError, KeyError):
            continue
    if "training" in selected:
        training = read_json(selected["training"] / "manifest.json")
        checkpoint = checked_target(selected["training"], training["selected_checkpoint"])
        if not checkpoint.is_file() or sha(checkpoint) != training.get("checkpoint_sha256"):
            raise ValueError("Selected training checkpoint no longer matches its recorded hash")
        for name, expected in training.get("code_sha256", {}).items():
            path = checked_target(RELEASE_ROOT, name)
            if not path.is_file() or sha(path) != expected:
                raise ValueError("Training source differs from the release source: " + name)
        if "trained_ui" in selected:
            ui = read_json(selected["trained_ui"] / "report.json")["model_info"]
            if ui.get("run_id") != training.get("run_id") or ui.get("checkpoint_hash") != training.get("checkpoint_sha256"):
                del selected["trained_ui"]
    return selected


def final_review_issues(report, training):
    """A code-only or earlier-model review never grants final bundle approval."""
    if not isinstance(report, dict):
        return ["independent review must be a JSON object"]
    issues = []
    if report.get("status") != "approved_final":
        issues.append("review status must be approved_final")
    if report.get("code_version") != VERSION:
        issues.append("review code_version must match " + VERSION)
    for field in ("unresolved", "pending"):
        if type(report.get(field)) is not list or report[field] != []:
            issues.append("review " + field + " must be a present empty array")
    if not isinstance(training, dict):
        issues.append("completed training evidence is required to bind final approval")
    else:
        if not training.get("run_id") or report.get("training_run_id") != training["run_id"]:
            issues.append("review training_run_id differs from selected training")
        expected = training.get("checkpoint_sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected) or report.get("checkpoint_sha256") != expected:
            issues.append("review checkpoint_sha256 differs from selected checkpoint")
    return issues


def independent_source_allowed(root, path):
    """Prevent reference snapshots and the earlier integration draft leaking in."""
    relative = Path(path).relative_to(root)
    parts = relative.parts
    if "원격소스" in parts or "참고통합초안" in parts:
        return False
    return not any(parts[index:index + 3] == ("v1", "1.1", "1.1.0") for index in range(max(0, len(parts) - 2)))


def package(args):
    root = Path(args.root).expanduser().resolve()
    source = provenance(root, refresh=args.refresh_provenance, freeze=args.freeze_provenance)
    if args.provenance_only:
        print(json.dumps({"source_files": len(source["source_sha256"]), "preservation_passed": source["preservation"]["passed"],
                          "old_release_changed": source["preservation"]["old_release_changed_files"]}, ensure_ascii=False))
        return 0
    selected = discover_evidence(root)
    missing = sorted({"download", "dataset_audit", "training", "trained_ui"} - selected.keys())
    review = checked_target(root, args.review_report) if args.review_report else None
    if review is None or not review.is_file():
        missing.append("independent_review_report (--review-report)")
    else:
        if not independent_source_allowed(root, review):
            raise ValueError("Reference/integration-draft evidence cannot enter the independent release")
        try:
            approval = read_json(review)
            training = read_json(selected["training"] / "manifest.json") if "training" in selected else None
            missing.extend("independent_review: " + issue for issue in final_review_issues(approval, training))
        except (OSError, ValueError) as exc:
            missing.append("independent_review must contain valid final approval JSON: " + str(exc))
    if missing and not args.allow_incomplete:
        raise ValueError("Final package evidence is incomplete: " + ", ".join(missing))
    files = {}
    generated = {}

    def add_file(path):
        path = Path(path)
        if safe_file(path):
            if not independent_source_allowed(root, path):
                raise ValueError("Reference/integration-draft file is excluded from this release: " + str(path))
            files[path.relative_to(root).as_posix()] = path

    def add_tree(folder):
        for path in Path(folder).rglob("*"):
            add_file(path)

    for path in source_files():
        add_file(path)
    for name in GENERATED:
        add_file(RELEASE_ROOT / name)
    for name in ("검토화면_실행.ps1", "검토화면_실행.cmd", "AGENTS.md", "AI_프로젝트인수인계_v1.0.0.md"):
        add_file(root / name)
    add_tree(root / PREP_REL)
    add_tree(root / "공통환경")
    for category in ("문서/02_분석", "문서/07_회의록"):
        for document in (root / category).rglob("*"):
            if document.suffix.lower() in {".md", ".html"} and independent_source_allowed(root, document):
                if VERSION in document.read_text(encoding="utf-8-sig")[:1200]:
                    add_file(document)
    for relative in args.document:
        document = checked_target(root, relative)
        if document.suffix.lower() not in {".md", ".html"} or VERSION not in document.read_text(encoding="utf-8-sig")[:1200]:
            raise ValueError("Explicit release documents must identify the independent " + VERSION + " version")
        add_file(document)
    for name in ("AI_프로젝트인수인계_v1.0.0.md", "AI_구현지침_v1.0.0.md"):
        add_file(root / "00_프로젝트관리" / name)
    for folder in selected.values():
        add_tree(folder)
    if review is not None and review.is_file():
        add_file(review)
    for relative in args.include_run:
        folder = checked_target(RELEASE_ROOT / "outputs", relative)
        if not folder.is_dir() or ("fixture" in folder.name.lower() and not args.allow_incomplete):
            raise ValueError("Explicit evidence folder is missing or is a fixture: " + relative)
        add_tree(folder)
    pointer = RELEASE_ROOT / "outputs/review_desk_workspace.json"
    if args.include_review_history and pointer.is_file():
        folder = checked_target(RELEASE_ROOT / "outputs", read_json(pointer)["folder"])
        add_file(pointer)
        add_tree(folder)
    add_file(root / "데이터셋/VTaC/1.1/LICENSE.txt")
    citation = ("# VTaC 1.1 데이터 출처\n\nLehman 등(2026), VTaC (version 1.1), PhysioNet. DOI: https://doi.org/10.13026/jg2e-tf67\n"
                "공식 데이터: https://physionet.org/content/vtac/1.1/\n공식 파일: https://physionet.org/files/vtac/1.1/\n"
                "공식 연구 코드: https://github.com/ML-Health/VTaC\n\n라이선스: Creative Commons Attribution-ShareAlike 4.0 International. LICENSE.txt를 함께 보존합니다.\n"
                "원 논문: Lehman 등(2023), VTaC, NeurIPS Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2023/file/7a53bf4e02022aad32a4019d41b3b476-Paper-Datasets_and_Benchmarks.pdf\n"
                "PhysioNet 인용: Pollard 등(2026), PhysioNet as a global platform for biomedical research. https://doi.org/10.1038/s44360-026-00096-z\n"
                "전체 원본 파형은 ZIP에 포함하지 않습니다. 공통 데이터 경로를 재사용하거나 준비 도구로 공식 파일을 받아 SHA256을 확인하세요.\n")
    generated["데이터셋/VTaC/1.1/DATA_SOURCE.md"] = citation.encode("utf-8")
    generated["데이터셋/VTaC/1.1/DATA_LINK.json"] = encoded({"dataset": "VTaC 1.1", "shared_data_root": str(root / "데이터셋/VTaC/1.1"), "waveforms_included": False})
    generated["배포_시작안내.md"] = ("# VT 경보 검토 보조 " + VERSION + "\n\n"
        "이 압축파일은 프로젝트 폴더 구조를 유지합니다. 기존 프로젝트 파일을 덮어쓰지 말고 별도 폴더에 압축을 풉니다.\n"
        "같은 PC의 원래 프로젝트에서는 검토화면_실행.cmd를 실행합니다. 공유 Python과 데이터는 원래 한 곳에 유지합니다.\n"
        "다른 위치에 복원한 경우 공통환경/shared_python.json의 기존 Python 경로를 확인하고 VTAC_DATA_ROOT 환경변수로 DATA_LINK.json의 공통 데이터 경로를 연결합니다. "
        "다른 PC에서는 기존 통합 Python을 지정하고 필요한 라이브러리만 추가하며 새 버전별 환경을 복제하지 않습니다.\n\n"
        "코드 안내: 코드/00_팀통합본/VT_경보검토보조/v1/1.2/1.2.0/시작안내.md\n"
        "원본 1.0.0 ZIP과 준비 도구 전체는 00_준비패키지/VT_로컬작업공간_이전_v1.0.0에 보존했습니다. "
        "download_verified.py는 이 준비 패키지의 manifest와 assets에 의존하므로 폴더 전체를 함께 유지합니다.\n\n"
        "PACKAGE_MANIFEST.json과 SHA256SUMS.txt에서 포함 파일·선택된 실제 실행 근거·미완료 항목을 확인합니다. "
        "B0는 이번 독립 구현에서 직접 학습하는 연구용 모델입니다. B1 품질 융합 효과와 최종 test 성능은 별도 검증이 필요합니다.\n").encode("utf-8")
    payload = {name: path.read_bytes() for name, path in sorted(files.items())}
    for name, path in files.items():
        if path.suffix == ".sqlite3":
            # A read-only backup captures committed WAL state without changing
            # the live review database or copying transient journal sidecars.
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10) as live:
                with sqlite3.connect(":memory:") as snapshot:
                    live.backup(snapshot)
                    payload[name] = snapshot.serialize()
    payload.update(generated)
    manifest = {"code_version": VERSION, "created_utc": now(),
                "package_status": "incomplete_snapshot" if missing else "completed_evidence_bundle",
                "missing_evidence": missing,
                "selected_actual_runs": {name: folder.relative_to(root).as_posix() for name, folder in selected.items()},
                "independent_review_report": str(review.relative_to(root)) if review is not None and review.is_file() else None,
                "review_contract": {"status": "approved_final", "code_version": VERSION,
                                    "training_run_id": "must match selected training", "checkpoint_sha256": "must match selected checkpoint", "unresolved": [], "pending": []},
                "implementation_basis": "independent local implementation from user handoff; remote reviewed_reference_only",
                "excluded": sorted(EXCLUDED_PARTS | EXCLUDED_NAMES | {"full waveform dataset", "incomplete/fixture outputs by default"}),
                "shared_python": source["preservation"]["shared_python"], "shared_data_root": str(root / "데이터셋/VTaC/1.1"),
                "preservation_passed": source["preservation"]["passed"],
                "files": {name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()} for name, value in payload.items()}}
    if args.dry_run:
        print(json.dumps({"dry_run": True, "file_count": len(payload), "bytes": sum(map(len, payload.values())),
                          "package_status": manifest["package_status"], "missing_evidence": missing,
                          "selected_actual_runs": manifest["selected_actual_runs"]}, ensure_ascii=False, indent=2))
        return 0
    payload["PACKAGE_MANIFEST.json"] = encoded(manifest)
    payload["SHA256SUMS.txt"] = "".join(hashlib.sha256(value).hexdigest() + "  " + name + "\n" for name, value in sorted(payload.items())).encode("utf-8")
    directory = root / "배포"
    directory.mkdir(parents=True, exist_ok=True)
    output = checked_target(directory, args.output or ("VT_경보검토보조_v" + VERSION + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".zip"))
    if output.exists():
        raise FileExistsError("Existing ZIP was preserved: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, value in sorted(payload.items()):
            archive.writestr(name, value)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        for name, value in payload.items():
            if hashlib.sha256(archive.read(name)).digest() != hashlib.sha256(value).digest():
                raise ValueError("ZIP payload verification failed: " + name)
    checksum = sha(output)
    with output.with_suffix(".zip.sha256").open("x", encoding="utf-8") as stream:
        stream.write(checksum + "  " + output.name + "\n")
    print(json.dumps({"zip": str(output), "sha256": checksum, "files": len(payload), "package_status": manifest["package_status"]}, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--refresh-provenance", action="store_true")
    parser.add_argument("--freeze-provenance", action="store_true", help="Mark source inventory frozen; final independent approval is still required separately")
    parser.add_argument("--provenance-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Create an explicitly incomplete snapshot; never claims final completion")
    parser.add_argument("--review-report", help="Project-relative approved_final JSON bound to version, selected training run/checkpoint, with unresolved=[] and pending=[]")
    parser.add_argument("--document", action="append", default=[], help="Additional project-relative Markdown/HTML document explicitly identifying this release version")
    parser.add_argument("--include-run", action="append", default=[], help="Additional output folder relative to this version's outputs; repeatable")
    parser.add_argument("--include-review-history", action="store_true", help="Include the actual independent UI review database referenced by review_desk_workspace.json")
    parser.add_argument("--output", help="New ZIP filename/path relative to the project's 배포 folder; existing ZIPs are never replaced")
    return package(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
