"""Regressions for partial network bodies and incorrectly bound final approval."""
from pathlib import Path
import urllib.request

import pytest

from tools import download_verified as download
from tools import package_release as release


class Response:
    status = 200
    headers = {}
    will_close = False

    def __init__(self, fail_body=False):
        self.fail_body = fail_body
        self.sent = False

    def read(self, size=-1):
        if self.fail_body:
            raise TimeoutError("body stalled after HTTP 200")
        if not self.sent:
            self.sent = True
            return b"complete body"
        return b""

    def close(self):
        pass


class Connection:
    def __init__(self, response):
        self.response = response

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return self.response

    def close(self):
        pass


REQUEST = urllib.request.Request("https://physionet.org/files/vtac/1.1/example.dat")


def test_repeated_200_headers_and_body_timeouts_open_circuit():
    transport = download.PersistentTransport()
    for attempt in range(3):
        transport.pause_until = 0
        transport.local.connection = Connection(Response(fail_body=True))
        expected = download.DownloadCircuitOpen if attempt == 2 else OSError
        with pytest.raises(expected):
            with transport.urlopen(REQUEST) as response:
                response.read(1024)
    assert transport.network_backoff_events == 3
    assert transport.network_error_streak == 3
    assert transport.network_circuit_open
    with pytest.raises(download.DownloadCircuitOpen):
        transport.urlopen(REQUEST)


def test_header_or_body_without_hash_acceptance_does_not_reset_failures():
    transport = download.PersistentTransport()
    transport.network_error_streak = 2
    transport.local.connection = Connection(Response())
    with transport.urlopen(REQUEST) as response:
        assert transport.network_error_streak == 2
        while response.read(1024):
            pass
    assert transport.network_error_streak == 2
    # The worker invokes this only after the original transfer's SHA256 check.
    transport.verified_transfer()
    assert transport.network_error_streak == 0


def test_partial_body_does_not_reset_failures_even_if_callback_is_attempted():
    transport = download.PersistentTransport()
    transport.network_error_streak = 2
    transport.local.connection = Connection(Response())
    with transport.urlopen(REQUEST) as response:
        assert response.read(3)
    transport.verified_transfer()
    assert transport.network_error_streak == 2


def approval():
    training = {"run_id": "b0_independent_actual", "checkpoint_sha256": "a" * 64}
    report = {"status": "approved_final", "code_version": "1.2.0",
              "training_run_id": training["run_id"], "checkpoint_sha256": training["checkpoint_sha256"],
              "unresolved": [], "pending": []}
    return report, training


def test_complete_version_and_model_bound_approval_is_accepted():
    report, training = approval()
    assert release.final_review_issues(report, training) == []


@pytest.mark.parametrize("status", ["changes_requested", "approved_code", "passed", None])
def test_code_stage_or_failed_review_cannot_authorize_final_package(status):
    report, training = approval()
    report["status"] = status
    assert release.final_review_issues(report, training)


@pytest.mark.parametrize("field", ["unresolved", "pending"])
@pytest.mark.parametrize("value", [None, (), ["still waiting"], 0])
def test_pending_fields_must_be_present_empty_arrays(field, value):
    report, training = approval()
    report[field] = value
    assert release.final_review_issues(report, training)
    report.pop(field)
    assert release.final_review_issues(report, training)


@pytest.mark.parametrize("field,value", [("code_version", "1.1.0"),
                                         ("training_run_id", "different_run"),
                                         ("checkpoint_sha256", "b" * 64)])
def test_approval_must_bind_the_selected_independent_version_and_checkpoint(field, value):
    report, training = approval()
    report[field] = value
    assert release.final_review_issues(report, training)


def test_no_training_or_plain_text_cannot_be_final_approval():
    report, _ = approval()
    assert release.final_review_issues(report, None)
    assert release.final_review_issues("approved_final", {})


def test_reference_and_earlier_integration_files_are_excluded(tmp_path):
    for relative in ("00_프로젝트관리/원격소스/repo/app.py", "00_프로젝트관리/참고통합초안/run.py",
                     "코드/00_팀통합본/VT_경보검토보조/v1/1.1/1.1.0/app.py"):
        assert not release.independent_source_allowed(tmp_path, tmp_path / Path(relative))
    assert release.independent_source_allowed(tmp_path, tmp_path / "코드/v1/1.2/1.2.0/app/main.py")
