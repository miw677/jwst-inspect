"""Exercise artifact isolation, explicit overrides and old qualification publication."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from interface.test_output import TestOutput as OutputLayout
from launchers import run_test
from qualify import report, slurm


def test_new_test_names_do_not_touch_old_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(tmp_path))
    first = OutputLayout.named("cli_dashboard")
    second = OutputLayout.named("cli_dashboard")
    assert first.root.parent == tmp_path / "test" and first.root != second.root
    assert not first.root.exists()
    first.prepare(fresh=True)
    marker = first.runs / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        first.prepare(fresh=True)
    assert marker.read_text() == "keep"


@pytest.mark.parametrize("purpose", ["../outside", "a/b", "", "a b"])
def test_purpose_cannot_escape_output(tmp_path, purpose):
    with pytest.raises(ValueError):
        OutputLayout.named(purpose, parent=tmp_path)
    assert not list(tmp_path.iterdir())


def test_ad_hoc_command_routes_outputs_and_retains_failure(tmp_path):
    code = ("import os,pathlib,sys; "
            "pathlib.Path(os.environ['JWST_OUTPUT_ROOT'],'sample.txt').write_text('sample'); "
            "pathlib.Path(os.environ['TMPDIR'],'temporary.txt').write_text('temp'); "
            "print('diagnostic'); sys.exit(7)")
    assert run_test.main(["--purpose", "cli_dashboard", "--output-root", str(tmp_path),
                          "--", sys.executable, "-B", "-c", code]) == 7
    output = next(tmp_path.iterdir())
    assert (output / "runs/sample.txt").read_text() == "sample"
    assert (output / "tmp/temporary.txt").is_file()
    assert "diagnostic" in (output / "logs/console.log").read_text()
    assert json.loads((output / "reports/command.json").read_text())["state"] == "failed"


def test_qualification_job_uses_standard_pytest_flags_for_older_checkouts(tmp_path):
    session = tmp_path / "with space"
    command = slurm.tests_job_argv(tmp_path, session / "logs/tests.log", test_root=session)[-1]
    assert "JWST_TEST_RUN_ROOT=" in command
    assert "--basetemp" in command and "--junitxml" in command and "--log-file" in command
    assert "--test-run-root" not in command


@pytest.mark.parametrize("explicit", [False, True])
def test_real_pytest_routes_defaults_and_honors_explicit_paths(tmp_path, explicit):
    """Start a tiny separate pytest process so plugin ordering is actually exercised."""
    package = Path(__file__).resolve().parents[2]
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text((package / "tests/conftest.py").read_text(), encoding="utf-8")
    (suite / "test_probe.py").write_text(
        "def test_probe(tmp_path):\n    (tmp_path / 'marker.txt').write_text('kept')\n", encoding="utf-8")
    session = tmp_path / "session"
    session.mkdir()
    (session / "tmp").mkdir()
    (session / "tmp/previous.txt").write_text("keep")
    args = [str(suite), "-q", "--test-run-root", str(session), "--rootdir", str(suite)]
    if explicit:
        args += ["--basetemp", str(tmp_path / "custom_tmp"), "--junitxml", str(tmp_path / "custom.xml"),
                 "--log-file", str(tmp_path / "custom.log"), "-o", f"cache_dir={tmp_path / 'custom_cache'}"]
    # Reuse only this process's already configured interpreter/tool paths; install nothing.
    code = f"import sys; sys.path={sys.path!r}; import pytest; raise SystemExit(pytest.main({args!r}))"
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=package, capture_output=True,
                            text=True, timeout=45, env={**os.environ, "PYTEST_ADDOPTS": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert (session / "tmp/previous.txt").read_text() == "keep"
    assert json.loads((session / "reports/pytest_result.json").read_text())["tests_failed"] == 0
    xml = tmp_path / "custom.xml" if explicit else session / "reports/pytest.xml"
    log = tmp_path / "custom.log" if explicit else session / "logs/pytest.log"
    cache = tmp_path / "custom_cache" if explicit else session / "tmp/pytest_cache"
    assert xml.is_file() and log.is_file() and cache.is_dir()
    assert not (suite / ".pytest_cache").exists()
    if explicit:
        assert not (session / "reports/pytest.xml").exists()


def test_unwritable_default_root_falls_back_to_the_package_output_folder(tmp_path):
    """Off the workstation /data/scratch does not exist; pytest must still run, under the package's output folder."""
    package = Path(__file__).resolve().parents[2]
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text((package / "tests/conftest.py").read_text(), encoding="utf-8")
    (suite / "test_probe.py").write_text("def test_probe():\n    assert True\n", encoding="utf-8")
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the output root should be")       # mkdir below it fails like a missing /data
    args = [str(suite), "-q", "--rootdir", str(suite)]
    code = f"import sys; sys.path={sys.path!r}; import pytest; raise SystemExit(pytest.main({args!r}))"
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=package, capture_output=True, text=True, timeout=45,
                            env={**os.environ, "PYTEST_ADDOPTS": "", "JWST_OUTPUT_ROOT": str(blocked / "jwst_output"),
                                 "JWST_TEST_RUN_ROOT": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Test output fallback" in result.stdout and "JWST_OUTPUT_ROOT" in result.stdout
    sessions = list((tmp_path / "output" / "test").glob("*_unit_*"))     # conftest's ROOT is the suite's parent here
    assert len(sessions) == 1 and (sessions[0] / "reports/pytest_result.json").is_file()


@pytest.mark.parametrize("structured", [False, True])
def test_publication_keeps_flat_team_contract_for_both_layouts(tmp_path, structured):
    source, target = tmp_path / "source", tmp_path / "published"
    output = OutputLayout(source).prepare()
    reports = output.reports if structured else source
    runs = output.runs if structured else source
    logs = output.logs if structured else source
    (reports / "latest.json").write_text("{}")
    (reports / "summary.md").write_text("summary")
    flight = runs / "jwst-050"
    flight.mkdir()
    (flight / "episodes.csv").write_text("episode")
    (flight / "telemetry.csv").write_text("large private recording")
    (logs / "tests.log").write_text("1 passed")
    (output.tmp / "unused.txt").write_text("temporary")
    report.publish(source, target, execute=lambda *args, **kwargs: subprocess.CompletedProcess([], 0, "", ""))
    assert (target / "latest.json").is_file()
    assert (target / "jwst-050/episodes.csv").read_text() == "episode"
    assert (target / "tests.log").is_file()
    assert not (target / "jwst-050/telemetry.csv").exists()
    assert not (target / "tmp").exists()
