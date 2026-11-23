"""Parallel VTaC 1.1 transfer using the original preservation/checksum contract.

Standard library only. Reuses the original preparation tool without editing it.
Downloads are committed by that tool only after a matching official SHA256.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import socket
import sys
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.parse
import urllib.request


VERSION = "1.2.0"
RELEASE_ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("00_준비패키지") / "VT_로컬작업공간_이전_v1.0.0" / "workspace.py"


class DownloadCircuitOpen(RuntimeError):
    """A repeated DNS outage stops queued transfers, preserving resumable files."""


def checked_target(root: Path, relative: str) -> Path:
    r"""Preserve the original boundary check across Windows extended path spellings.

    Resolving a not-yet-created child concurrently can return a \\?\ prefix on
    Windows while the already-existing parent has the ordinary drive spelling.
    Compare normalized canonical paths, retaining the symlink escape check.
    """
    relative = str(relative).replace("\\", "/")
    pure = PurePosixPath(relative)
    if not pure.parts or pure.is_absolute() or ".." in pure.parts or ":" in relative:
        raise ValueError("Unsafe relative path: " + relative)
    target = (root / Path(*pure.parts)).resolve()

    def canonical(value):
        value = str(Path(value).resolve())
        if value.startswith("\\\\?\\UNC\\"):
            value = "\\\\" + value[8:]
        elif value.startswith("\\\\?\\"):
            value = value[4:]
        return os.path.normcase(os.path.normpath(value))

    parent = canonical(root)
    child = canonical(target)
    if child == parent or os.path.commonpath((parent, child)) != parent:
        raise ValueError("Path escapes the project directory: " + str(target))
    return target


class PersistentTransport:
    """One verified TLS connection per worker; no global urllib monkey-patch."""

    def __init__(self):
        self.local = threading.local()
        self.connections = []
        self.guard = threading.Lock()
        self.pause_until = 0.0
        self.backoff_events = 0
        self.status_counts = Counter()
        self.dns_error_times = []
        self.dns_backoff_events = 0
        self.dns_circuit_open = False
        self.network_backoff_events = 0
        self.network_error_streak = 0
        self.network_circuit_open = False

    def network_failure(self, exc):
        with self.guard:
            current = time.monotonic()
            self.network_backoff_events += 1
            self.network_error_streak += 1
            self.network_circuit_open = self.network_error_streak >= 3
            if isinstance(exc, socket.gaierror):
                self.dns_error_times = [moment for moment in self.dns_error_times if current - moment <= 60]
                self.dns_error_times.append(current)
                self.dns_backoff_events += 1
                self.dns_circuit_open = len(self.dns_error_times) >= 3
            delay = min(30, 10 * self.network_error_streak)
            self.pause_until = max(self.pause_until, current + delay)
            opened = self.dns_circuit_open or self.network_circuit_open
        if opened:
            raise DownloadCircuitOpen("Repeated DNS/connection/timeout failures; queued transfers stopped. Verified and partial files were preserved; retry after the source recovers.") from exc
        print(f"Network {type(exc).__name__}: all workers pause {delay} seconds before retrying", flush=True)

    def discard(self):
        connection = getattr(self.local, "connection", None)
        if connection is not None:
            connection.close()
            self.local.connection = None

    def close(self):
        for connection in self.connections:
            connection.close()

    def begin_transfer(self):
        self.local.completed_body = False

    def verified_transfer(self):
        """Reset failures only after the complete body also passed SHA256."""
        if getattr(self.local, "completed_body", False):
            with self.guard:
                self.network_error_streak = 0
            self.local.completed_body = False

    def urlopen(self, request, timeout=45):
        parsed = urllib.parse.urlsplit(request.full_url)
        if parsed.scheme != "https" or parsed.hostname != "physionet.org" or parsed.port not in (None, 443):
            raise ValueError("Persistent transport only accepts the official HTTPS source.")
        while True:
            with self.guard:
                if self.dns_circuit_open or self.network_circuit_open:
                    raise DownloadCircuitOpen("Repeated network failures: queued downloads stopped; retry after the source recovers.")
                pause = max(0.0, self.pause_until - time.monotonic())
            if pause <= 0:
                break
            time.sleep(min(pause, 30))
        connection = getattr(self.local, "connection", None)
        if connection is None:
            connection = http.client.HTTPSConnection("physionet.org", timeout=timeout)
            self.local.connection = connection
            with self.guard:
                self.connections.append(connection)
        try:
            self.local.completed_body = False
            path = parsed.path + ("?" + parsed.query if parsed.query else "")
            connection.request("GET", path, headers=dict(request.header_items()))
            response = connection.getresponse()
            with self.guard:
                self.status_counts[response.status] += 1
            if response.status >= 400:
                error = urllib.error.HTTPError(request.full_url, response.status, response.reason, response.headers, None)
                if response.status in (429, 503):
                    retry_after = response.headers.get("Retry-After", "")
                    with self.guard:
                        self.backoff_events += 1
                        delay = min(60, max(5, int(retry_after))) if retry_after.isdigit() else min(30, 5 * 2 ** min(self.backoff_events - 1, 3))
                        self.pause_until = max(self.pause_until, time.monotonic() + delay)
                    print(f"HTTP {response.status}: all workers back off for {delay} seconds", flush=True)
                self.discard()
                raise error
            return PersistentResponse(response, self)
        except (OSError, http.client.HTTPException) as exc:
            self.discard()
            if isinstance(exc, urllib.error.HTTPError):
                raise
            self.network_failure(exc)
            raise OSError(str(exc)) from exc


class PersistentResponse:
    def __init__(self, response, owner):
        self.response = response
        self.owner = owner
        self.headers = response.headers
        self.finished = False

    def getcode(self):
        return self.response.status

    def read(self, size=-1):
        try:
            block = self.response.read(size)
            if not block or size < 0:
                self.finished = True
            return block
        except (OSError, http.client.HTTPException) as exc:
            self.owner.discard()
            self.owner.network_failure(exc)
            raise OSError(str(exc)) from exc

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None or not self.finished or self.response.will_close:
            self.owner.discard()
        if kind is None and self.finished and self.response.status in (200, 206):
            self.owner.local.completed_body = True
        self.response.close()


def write_status(path: Path, value: dict) -> None:
    """Atomically replace only this run's own progress file."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_original(root: Path):
    path = root / TOOL_REL
    if not path.is_file():
        path = root / "00_프로젝트관리" / "준비도구" / "v1" / "1.0" / "1.0.0" / "workspace.py"
    if not path.is_file():
        raise FileNotFoundError("Original preparation tool was not found: " + str(path))
    spec = importlib.util.spec_from_file_location("vt_original_workspace", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.package_inventory()
    return module


def confirm_latest(original, run: Path) -> str:
    """Keep the fetched official list as evidence; never replace the pinned list."""
    target = run / "official_SHA256SUMS_fetched.txt"
    last_error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                original.BASE_URL + "SHA256SUMS.txt",
                headers={"User-Agent": "VT-Verified-Download/" + VERSION, "Accept-Encoding": "identity"},
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read()
            with target.open("xb") as stream:
                stream.write(payload)
            expected = original.sha(original.BUNDLE / "assets" / "official_metadata" / "SHA256SUMS.txt")
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise ValueError("The current official checksum list differs from the pinned package; files were preserved.")
            return actual
        except (OSError, ValueError) as exc:
            last_error = exc
            if target.exists():
                raise
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError("Cannot verify the latest official checksum list: " + str(last_error))


def execute(args) -> int:
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Use an existing Windows project directory.")
    original = load_original(root)
    transport = PersistentTransport()
    # Only this imported module receives the adapter. Its preservation, resumable
    # transfer, response-range, and SHA256 logic remain the original functions.
    original.urllib = SimpleNamespace(
        request=SimpleNamespace(Request=urllib.request.Request, urlopen=transport.urlopen),
        error=urllib.error,
    )
    data_root = (root / original.DATA_REL).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    run = RELEASE_ROOT / "outputs" / ("download_" + original.stamp())
    run.mkdir(parents=True, exist_ok=False)
    lock = data_root / ".vt-download.lock"
    acquired = False
    started = time.monotonic()
    result = {
        "tool_version": VERSION, "original_tool_version": original.VERSION,
        "dataset": "VTaC 1.1", "source": original.BASE_URL,
        "timestamp": datetime.now().astimezone().isoformat(), "project_root": str(root),
        "data_root": str(data_root), "output_root": str(run), "scope": "all-labeled",
        "event_limit": 0, "verify_only": args.verify_only, "workers": args.workers,
        "status": "running", "selected_events": 0, "expected_waveform_files": 0,
        "checked_waveform_files": 0, "downloaded_files": 0, "reused_files": 0,
        "checked_bytes": 0, "all_labeled_waveforms_verified": False,
        "model_status": "not_evaluated_by_downloader", "test_usage": "integrity_only",
        "python": sys.executable, "python_version": platform.python_version(),
        "transport": "thread-local persistent HTTPS; original verified transfer",
        "checksum_source_sha256": None, "latest_official_checksum_matches_package": False,
        "errors": [],
    }
    progress_path = run / "progress.json"
    print("RUN_DIR=" + str(run), flush=True)
    try:
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise RuntimeError("Another download owns the data lock; existing files and lock were preserved.") from exc
        acquired = True
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "run": str(run), "started": result["timestamp"]}, stream)
        result["checksum_source_sha256"] = confirm_latest(original, run)
        result["latest_official_checksum_matches_package"] = True
        checksums = original.parse_checksums(original.BUNDLE / "assets" / "official_metadata" / "SHA256SUMS.txt")
        for name in ("SHA256SUMS.txt",) + original.METADATA:
            source = original.BUNDLE / "assets" / "official_metadata" / name
            expected = result["checksum_source_sha256"] if name == "SHA256SUMS.txt" else checksums[name]
            if original.sha(source) != expected:
                raise ValueError("Bundled metadata checksum mismatch: " + name)
            target = data_root / name
            if target.exists():
                if not target.is_file() or original.sha(target) != expected:
                    raise ValueError("Existing metadata differs; it was preserved: " + str(target))
            elif args.verify_only:
                raise FileNotFoundError("Missing metadata: " + str(target))
            else:
                with target.open("xb") as stream:
                    stream.write(source.read_bytes())
        splits, counts = original.catalog(data_root)
        wanted, events = original.selections(checksums, splits, "all-labeled", 0)
        result.update(official_split_counts=counts, selected_events=events, expected_waveform_files=len(wanted))
        write_status(progress_path, result)
        print("Official checksums match. Events=" + str(events) + "; files=" + str(len(wanted)), flush=True)

        def work(name):
            transport.begin_transfer()
            target = checked_target(data_root, name)
            if args.verify_only:
                if not target.is_file() or original.sha(target) != checksums[name]:
                    raise ValueError("File missing or checksum mismatch: " + name)
                return "reused", target.stat().st_size
            outcome = original.transfer(original.BASE_URL + name, target, checksums[name])
            transport.verified_transfer()
            return outcome

        completed = 0
        last_progress = 0.0
        with (run / "files.jsonl").open("x", encoding="utf-8", buffering=1) as journal:
            with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="vtac") as pool:
                futures = {pool.submit(work, name): name for name in wanted}
                try:
                    for future in as_completed(futures):
                        name = futures[future]
                        completed += 1
                        record = {"path": name, "expected_sha256": checksums[name]}
                        stop_for_circuit = False
                        try:
                            state, size = future.result()
                            result[state + "_files"] += 1
                            result["checked_waveform_files"] += 1
                            result["checked_bytes"] += size
                            record.update(status=state, bytes=size)
                        except Exception as exc:
                            message = name + ": " + type(exc).__name__ + ": " + str(exc)
                            result["errors"].append(message)
                            record.update(status="failed", error=message)
                            stop_for_circuit = isinstance(exc, DownloadCircuitOpen)
                            print("FAILED " + message, flush=True)
                        journal.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if stop_for_circuit:
                            for pending in futures:
                                pending.cancel()
                            result["cancelled_tasks"] = sum(pending.cancelled() for pending in futures)
                            print("Network circuit opened; remaining queued files will be retried on the next invocation.", flush=True)
                            break
                        now = time.monotonic()
                        if completed <= 4 or completed % 100 == 0 or now - last_progress >= 20 or completed == len(wanted):
                            result["elapsed_seconds"] = round(now - started, 1)
                            result["completed_tasks"] = completed
                            write_status(progress_path, result)
                            print(f"[{completed}/{len(wanted)}] verified={result['checked_waveform_files']} "
                                  f"MiB={result['checked_bytes']/1024**2:.1f} "
                                  f"errors={len(result['errors'])} seconds={now-started:.0f}", flush=True)
                            last_progress = now
                except KeyboardInterrupt:
                    for future in futures:
                        future.cancel()
                    raise
        result["all_labeled_waveforms_verified"] = not result["errors"] and result["checked_waveform_files"] == 10074
        result["status"] = "completed" if result["all_labeled_waveforms_verified"] else "failed"
    except (Exception, KeyboardInterrupt) as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        result["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        print("STOPPED " + result["errors"][-1], flush=True)
    finally:
        result["finished_at"] = datetime.now().astimezone().isoformat()
        result["elapsed_seconds"] = round(time.monotonic() - started, 1)
        result["http_backoff_events"] = transport.backoff_events
        result["http_status_counts"] = dict(transport.status_counts)
        result["dns_backoff_events"] = transport.dns_backoff_events
        result["dns_circuit_open"] = transport.dns_circuit_open
        result["network_backoff_events"] = transport.network_backoff_events
        result["network_circuit_open"] = transport.network_circuit_open
        try:
            transport.close()
            write_status(progress_path, result)
            original.save_download_report(run, result)
        finally:
            if acquired:
                lock.unlink(missing_ok=True)
    print("STATUS=" + result["status"], flush=True)
    print("REPORT=" + str(run / "다운로드확인.html"), flush=True)
    return 0 if result["status"] == "completed" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="VTaC 1.1 verified parallel download; existing files and shared kernel stay intact.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error("workers must be between 1 and 24; increase above 12 only after a measured throughput benefit")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
