"""Tests corresponding to launchers/run_dashboard.py."""

from pathlib import Path
import pytest
import subprocess
import sys
from unittest.mock import Mock

from launchers import run_dashboard as launcher


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('entry', ['run_dashboard.py'])
def test_direct_file_help_works_outside_the_package(entry, tmp_path):
    """Direct file help works outside the package."""
    result = subprocess.run([sys.executable, '-B', str(ROOT/'launchers'/entry), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--out-dir' in result.stdout
    assert not list(tmp_path.iterdir())  # Help does not start an API or simulation.


@pytest.mark.parametrize("port", [0, 8088, 9001])
def test_dashboard_entry_forwards_output_root_and_port(tmp_path, monkeypatch, port):
    """Forward explicit paths and ports to the existing service without starting a real API."""
    serve = Mock()
    output = tmp_path / "run results"
    monkeypatch.setattr(launcher, "run_server", serve)
    monkeypatch.setattr(sys, "argv", ["run_dashboard", "--out-dir", str(output), "--port", str(port)])
    assert launcher.main() is None
    serve.assert_called_once_with(str(output), port=port)
    assert not output.exists()


@pytest.mark.parametrize("platform,override,expected", [
    ("linux", None, None),  # None: the personal folder under the (stand-in) workstation scratch root
    ("win32", None, str(launcher.PROJECT_ROOT / "output")),
    ("linux", "/custom/flight-results", "/custom/flight-results"),
])
def test_dashboard_entry_uses_shared_output_default(monkeypatch, tmp_path, platform, override, expected):
    """Direct API startup uses personal scratch on Linux and honors the shared root override."""
    from interface import task_storage

    serve = Mock()
    monkeypatch.setattr(task_storage.sys, "platform", platform)
    monkeypatch.setattr(task_storage, "current_user", lambda: "member")
    monkeypatch.setattr(task_storage, "SCRATCH_ROOT", tmp_path)
    expected = str(tmp_path / "member" / "jwst_output") if expected is None else expected
    monkeypatch.delenv("JWST_OUTPUT_ROOT", raising=False)
    monkeypatch.delenv("JWST_CLI_ROOT", raising=False)
    monkeypatch.delenv("JWST_DASHBOARD_ROOT", raising=False)
    if override is not None:
        monkeypatch.setenv("JWST_DASHBOARD_ROOT", override)
    monkeypatch.setattr(launcher, "run_server", serve)
    monkeypatch.setattr(sys, "argv", ["run_dashboard"])
    launcher.main()
    serve.assert_called_once_with(expected, port=8088)


def test_dashboard_entry_rejects_invalid_port_before_start(monkeypatch):
    """Let argparse reject a non-integer port before the service is called."""
    serve = Mock()
    monkeypatch.setattr(launcher, "run_server", serve)
    monkeypatch.setattr(sys, "argv", ["run_dashboard", "--port", "invalid"])
    with pytest.raises(SystemExit) as captured:
        launcher.main()
    assert captured.value.code == 2
    serve.assert_not_called()


@pytest.mark.parametrize("failure", [False, True])
def test_managed_api_keeps_session_locked_until_http_exits(monkeypatch, capsys, failure):
    """Compose the managed API under its session guard and release the guard even when HTTP startup fails."""
    from contextlib import contextmanager

    events = []
    settings = {"root": "/results", "port": 0, "owner_uid": 42, "identity": {"job_id": "501"}}

    @contextmanager
    def session(path):
        """Observe the ownership context around the HTTP call without starting a service."""
        assert path == "session.json"
        events.append("locked")
        try:
            yield settings
        finally:
            events.append("unlocked")

    def serve(**kwargs):
        """Require the guard to remain held while consuming exactly its checked server settings."""
        assert events == ["locked"]
        assert kwargs == settings
        events.append("http")
        if failure:
            raise RuntimeError("HTTP startup failed")

    monkeypatch.setattr(launcher, "open_api_session", session)
    monkeypatch.setattr(launcher, "run_server", serve)
    monkeypatch.setattr(sys, "argv", ["run_dashboard", "--serve", "session.json"])
    assert launcher.main() == int(failure)
    assert events == ["locked", "http", "unlocked"]
    output = capsys.readouterr()
    assert output.out == ""
    assert ("HTTP startup failed" in output.err) == failure
