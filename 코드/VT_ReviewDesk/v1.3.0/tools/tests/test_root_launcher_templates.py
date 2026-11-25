"""Windows wrapper tests against a fake helper; no server/browser or root writes."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest


TEMPLATES = Path(__file__).resolve().parents[1] / "root_launcher_templates"
pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell/CMD contract")


@pytest.fixture
def fake_root(tmp_path):
    workspace = tmp_path / "개인 루트"
    workspace.mkdir()
    for name in ("검토화면_실행.ps1", "검토화면_실행.cmd"):
        shutil.copyfile(TEMPLATES / name, workspace / name)
    helper = workspace / "코드/VT_ReviewDesk/v1.3.0/launch_1.3.ps1"
    helper.parent.mkdir(parents=True)
    helper.write_text("""param([int]$Port=8502,[switch]$OpenBrowser,[switch]$NoBrowser)
[Console]::WriteLine(('CAPTURE={0},{1},{2}' -f $Port,[int][bool]$OpenBrowser,[int][bool]$NoBrowser))
if ($env:VT_WRAPPER_TEST_FAILURE -eq 'throw') { throw 'Fixture failure before any server' }
if ($env:VT_WRAPPER_TEST_FAILURE -eq 'exit') { exit 17 }
""", encoding="utf-8-sig")
    return workspace


def invoke(workspace, arguments=(), failure=None, cmd=False):
    env = dict(os.environ)
    env.pop("VT_WRAPPER_TEST_FAILURE", None)
    if failure:
        env["VT_WRAPPER_TEST_FAILURE"] = failure
    if cmd:
        # /S /C requires the outer quote pair around a quoted batch pathname.
        command = 'cmd.exe /d /s /c ""' + str(workspace / "검토화면_실행.cmd") + '" ' + " ".join(arguments) + '"'
    else:
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(workspace / "검토화면_실행.ps1"), *arguments]
    return subprocess.run(command, env=env, input="\n", text=True, encoding="utf-8", errors="replace",
                          capture_output=True, timeout=30)


@pytest.mark.parametrize("cmd", [False, True])
@pytest.mark.parametrize("arguments,captured", [((), "CAPTURE=8502,1,0"),
    (("-NoBrowser", "-Port", "8507"), "CAPTURE=8507,0,1")])
def test_thin_root_wrapper_forwards_browser_choice_and_port(fake_root, cmd, arguments, captured):
    result = invoke(fake_root, arguments, cmd=cmd)
    assert result.returncode == 0, result.stderr
    assert captured in result.stdout
    assert not (fake_root / "코드/VT_ReviewDesk/v1.3.0/outputs").exists()


@pytest.mark.parametrize("cmd", [False, True])
@pytest.mark.parametrize("failure,exit_code", [("throw", 1), ("exit", 17)])
def test_thin_root_wrapper_propagates_helper_failure_even_after_cmd_pause(fake_root, cmd, failure, exit_code):
    result = invoke(fake_root, ("-NoBrowser",), failure=failure, cmd=cmd)
    assert result.returncode == exit_code
    assert not (fake_root / "코드/VT_ReviewDesk/v1.3.0/outputs").exists()


def test_windows_powershell_template_preserves_utf8_bom():
    assert (TEMPLATES / "검토화면_실행.ps1").read_bytes().startswith(b"\xef\xbb\xbf")


def test_missing_versioned_helper_is_an_error(fake_root):
    (fake_root / "코드/VT_ReviewDesk/v1.3.0/launch_1.3.ps1").rename(fake_root / "fake_helper_preserved.ps1")
    result = invoke(fake_root, ("-NoBrowser",), cmd=True)
    assert result.returncode == 1
