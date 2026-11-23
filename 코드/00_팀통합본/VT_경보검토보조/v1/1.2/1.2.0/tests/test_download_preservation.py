"""독립 다운로드 검토: 기존 원본 보존과 체크섬/경계 실패 시 동작."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import io
import urllib.error
import urllib.request

import pytest

from tools import download_verified as download


PROJECT_ROOT = next((path for path in Path(__file__).resolve().parents
                     if (path / "00_준비패키지").is_dir()), None)


def original_tool():
    if PROJECT_ROOT is None:
        pytest.skip("원본 준비 패키지가 없는 독립 배포 환경")
    return download.load_original(PROJECT_ROOT)


def test_checked_target_accepts_only_project_children(tmp_path):
    assert download.checked_target(tmp_path, "annotated_waveforms/r/e.dat") == tmp_path / "annotated_waveforms/r/e.dat"
    for value in ("../outside", "a/../../outside", "C:/outside", "/outside", "\\outside", "."):
        with pytest.raises(ValueError):
            download.checked_target(tmp_path, value)


def test_existing_checksum_mismatch_is_preserved(tmp_path):
    original = original_tool()
    target = tmp_path / "event.dat"
    target.write_bytes(b"existing user data")
    with pytest.raises(ValueError, match="해시"):
        original.transfer("https://physionet.org/unused", target, "bad")
    assert target.read_bytes() == b"existing user data"


def test_existing_correct_file_is_reused_without_network(tmp_path):
    original = original_tool()
    target = tmp_path / "event.dat"
    payload = b"correct original"
    target.write_bytes(payload)
    with patch.object(original.urllib.request, "urlopen", side_effect=AssertionError("network")):
        status, size = original.transfer("https://physionet.org/unused", target,
                                         hashlib.sha256(payload).hexdigest())
    assert (status, size) == ("reused", len(payload))


def test_complete_owned_partial_is_verified_then_committed(tmp_path):
    original = original_tool()
    target = tmp_path / "event.dat"
    partial = tmp_path / "event.dat.vt-download.part"
    payload = b"finished transfer"
    partial.write_bytes(payload)
    status, size = original.transfer("https://physionet.org/unused", target,
                                     hashlib.sha256(payload).hexdigest())
    assert (status, size) == ("downloaded", len(payload))
    assert target.read_bytes() == payload and not partial.exists()


def test_interruption_keeps_partial_for_resume(tmp_path):
    original = original_tool()
    target = tmp_path / "event.dat"
    partial = tmp_path / "event.dat.vt-download.part"
    partial.write_bytes(b"first chunk")
    with patch.object(original.urllib.request, "urlopen", side_effect=OSError("interrupted")):
        with pytest.raises(RuntimeError, match="interrupted"):
            original.transfer("https://physionet.org/unused", target, "bad", retries=1)
    assert partial.read_bytes() == b"first chunk"
    assert not target.exists()


def test_transport_rejects_nonofficial_or_unencrypted_hosts():
    transport = download.PersistentTransport()
    for url in ("http://physionet.org/files/vtac/1.1/e.dat", "https://example.com/e.dat"):
        with pytest.raises(ValueError, match="official HTTPS"):
            transport.urlopen(urllib.request.Request(url))


def test_changed_official_manifest_stops_and_retains_evidence(tmp_path):
    bundle = tmp_path / "bundle"
    pinned = bundle / "assets/official_metadata/SHA256SUMS.txt"
    pinned.parent.mkdir(parents=True)
    pinned.write_bytes(b"pinned version")
    run = tmp_path / "run"
    run.mkdir()
    original = SimpleNamespace(BASE_URL="https://physionet.org/files/vtac/1.1/", BUNDLE=bundle,
                               sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest())
    response = io.BytesIO(b"changed version")
    with patch.object(download.urllib.request, "urlopen", return_value=response):
        with pytest.raises(ValueError, match="differs"):
            download.confirm_latest(original, run)
    assert pinned.read_bytes() == b"pinned version"
    assert (run / "official_SHA256SUMS_fetched.txt").read_bytes() == b"changed version"
