"""Local lifecycle tests: scheduler calls are doubles; no workstation jobs."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from interface_web import dashboard_session as session
from interface_web import api
from interface_web.run_manager import RunManager


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    # POSIX-specific file locking is tested separately on Linux. Exercise the
    # real state files, loopback HTTP handshake and orchestration on Windows.
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    if sys.platform != "linux":
        monkeypatch.setattr(session, "exclusive_file", lambda _: nullcontext())
    project = tmp_path / "relocated code"
    (project / "sbatch").mkdir(parents=True)
    (project / "sbatch/run_dashboard.sh").write_text("test source\n")
    root = tmp_path / "private results"
    calls, servers = [], []
    state = {"value": "RUNNING", "serve": True}

    def execute(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[0] == "sbatch":
            if state["value"] in session.TERMINAL:
                state["value"] = "RUNNING"
            identity = session.read_json(argv[-1])
            identity["job_id"] = "501"
            if state["serve"]:
                server = api.make_server(RunManager(root, project=project), port=0, identity=identity)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                servers.append((server, thread))
                session.write_json(root / ".service/ready.json", {"nonce": identity["nonce"], "port": server.server_port})
            return SimpleNamespace(stdout="501;cluster\n", stderr="CPU test scheduler\n")
        if argv[0] == "squeue":
            if state["value"] in session.TERMINAL:
                return SimpleNamespace(stdout="")
            if argv[-1] == "--format=%i|%u|%j|%P":
                record = session.read_json(root / ".service/session.json")
                return SimpleNamespace(stdout=f"501|{session.current_user()}|{record['job_name']}|cpu\n")
            return SimpleNamespace(stdout=f"501|{session.getpass.getuser()}|{state['value']}\n")
        if argv[0] == "scancel":
            state["value"] = "CANCELLED"
            return SimpleNamespace(stdout="")
        return SimpleNamespace(stdout=f"501|{session.getpass.getuser()}|{state['value']}|\n")

    yield SimpleNamespace(root=root, project=project, execute=execute, calls=calls, state=state)
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_submit_and_reconnect_same_personal_cpu_api(scheduler, monkeypatch, capsys):
    monkeypatch.setenv("SLURM_JOB_ID", "old-cpu-job")
    monkeypatch.setenv("SBATCH_PARTITION", "wrong")
    a = session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    b = session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    assert a == b
    submissions = [c for c in scheduler.calls if c[0][0] == "sbatch"]
    assert len(submissions) == 1
    argv, options = submissions[0]
    assert "--partition=cpu" in argv and "--cpus-per-task=1" in argv and "--mem=2G" in argv
    assert "--qos=cpuonly" in argv
    assert not any(arg.startswith("--gres") for arg in argv)
    assert "SLURM_JOB_ID" not in options["env"] and "SBATCH_PARTITION" not in options["env"]
    assert options["env"]["INSPECTION_ROOT"] == str(scheduler.project.resolve())
    assert argv[-3] == str(scheduler.project / "sbatch/run_dashboard.sh")
    assert "Reusing API job" in capsys.readouterr().err


def test_pending_retry_never_submits_duplicate(scheduler):
    scheduler.state.update(value="PENDING", serve=False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="not ready yet"):
            session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert sum(c[0][0] == "sbatch" for c in scheduler.calls) == 1


def test_changed_source_blocks_reuse_and_finished_api_can_restart(scheduler):
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    (scheduler.project / "sbatch/run_dashboard.sh").write_text("updated source\n")
    with pytest.raises(RuntimeError, match="different code version"):
        session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    scheduler.state.update(value="COMPLETED", serve=False)
    with pytest.raises(RuntimeError, match="not ready yet"):
        session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert sum(c[0][0] == "sbatch" for c in scheduler.calls) == 2


def test_manual_stop_after_source_update_retains_results_and_is_repeatable(scheduler, capsys):
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    data = scheduler.root / "saved-flight.csv"
    data.write_text("step,x\n10,1.5\n")
    (scheduler.project / "sbatch/run_dashboard.sh").write_text("updated code\n")
    session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    assert [c[0] for c in scheduler.calls if c[0][0] == "scancel"] == [["scancel", "501"]]
    assert data.read_text() == "step,x\n10,1.5\n"
    assert (scheduler.root / ".service/session.json").is_file()
    assert "already stopped" in capsys.readouterr().err
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    assert sum(c[0][0] == "sbatch" for c in scheduler.calls) == 2


def test_manual_stop_without_session_does_not_submit(scheduler):
    session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    assert scheduler.calls == []
    assert not scheduler.root.exists()


@pytest.mark.parametrize("wrong", ["owner", "name", "partition", "unknown"])
def test_manual_stop_rejects_unverified_live_job(scheduler, wrong):
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    def execute(argv, **kwargs):
        if argv[0] == "squeue" and argv[-1] == "--format=%i|%u|%j|%P":
            record = session.read_json(scheduler.root / ".service/session.json")
            row = ["501", session.current_user(), record["job_name"], "cpu"]
            row[{"owner": 1, "name": 2, "partition": 3}.get(wrong, 1)] = "wrong"
            return SimpleNamespace(stdout="|".join(row))
        if wrong == "unknown" and argv[0] in {"squeue", "sacct"}:
            return SimpleNamespace(stdout="")
        return scheduler.execute(argv, **kwargs)
    with pytest.raises(RuntimeError, match="no job was stopped"):
        session.stop_session(scheduler.project, scheduler.root, execute=execute)
    assert not any(c[0][0] == "scancel" for c in scheduler.calls)


def test_manual_stop_rejects_other_checkout(scheduler):
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    with pytest.raises(RuntimeError, match="member and checkout"):
        session.stop_session(scheduler.project / "other", scheduler.root, execute=scheduler.execute)
    assert not any(c[0][0] == "scancel" for c in scheduler.calls)


def test_manual_stop_requires_confirmed_exit(scheduler):
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    with pytest.raises(RuntimeError, match="exit is not yet confirmed"):
        session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert any(c[0] == ["scancel", "501"] for c in scheduler.calls)


def test_manual_stop_cli_has_no_port_output(monkeypatch, capsys):
    monkeypatch.setattr(session.sys, "platform", "linux")
    monkeypatch.setattr(session.sys, "argv", ["dashboard_session", "--stop"])
    monkeypatch.setattr(session, "current_user", lambda: "member")
    calls = []
    monkeypatch.setattr(session, "stop_session", lambda *a: calls.append(a))
    monkeypatch.setattr(session, "ensure_session", lambda *a, **kw: pytest.fail("Stop must not start an API"))
    assert session.main() == 0
    assert len(calls) == 1
    assert capsys.readouterr().out == ""


def test_ambiguous_submission_is_preserved_and_not_retried(scheduler):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("sbatch", 20)
    with pytest.raises(subprocess.TimeoutExpired):
        session.ensure_session(scheduler.project, scheduler.root, execute=timeout)
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        session.ensure_session(scheduler.project, scheduler.root, execute=timeout)
    assert session.read_json(scheduler.root / ".service/session.json")["state"] == "submitting"


def test_ready_handshake_rejects_stale_or_other_member_endpoint():
    record = dict(nonce="abc", user="member", uid=42, project="/code", root="/runs", fingerprint="sha", job_id="501")
    ready = dict(nonce="abc", port=54321)
    good = {"service": "jwst-autonomous-dashboard", **record}
    assert session.ready_port(record, ready, lambda _: good) == 54321
    for key, wrong in (("uid", 43), ("job_id", "502"), ("project", "/old"), ("fingerprint", "old")):
        assert session.ready_port(record, ready, lambda _: {**good, key: wrong}) is None
    assert session.ready_port(record, {**ready, "nonce": "old"}, lambda _: good) is None


def test_linux_connection_owner_and_owner_only_http(tmp_path, monkeypatch):
    table = tmp_path / "tcp"
    table.write_text("  sl local_address rem_address st tx tr re uid\n"
                     "  1: 0100007F:C350 0100007F:D431 01 0:0 0:0 0 42 0 0\n")
    assert session.connection_uid(("127.0.0.1", 50000), ("127.0.0.1", 54321), table) == 42
    assert session.connection_uid(("127.0.0.1", 50001), ("127.0.0.1", 54321), table) is None
    monkeypatch.setattr(api, "connection_uid", lambda *_: 43)
    server = api.make_server(RunManager(tmp_path / "runs"), port=0, owner_uid=42)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/config", timeout=3)
        assert exc.value.code == 403
        monkeypatch.setattr(api, "connection_uid", lambda *_: 42)
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/config", timeout=3) as response:
            assert response.status == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_shell_locates_moved_project_without_hardcoded_home(tmp_path):
    bash = os.environ.get("JWST_TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    project = tmp_path / "moved checkout with spaces"
    (project / "sbatch").mkdir(parents=True)
    (project / "interface_web").mkdir()
    script = project / "sbatch/run_dashboard.sh"
    script.write_bytes((Path(__file__).resolve().parents[1] / "sbatch/run_dashboard.sh").read_bytes())
    (project / "interface_web/dashboard_session.py").write_text(
        "import json, os, pathlib\nprint(json.dumps({'root':str(pathlib.Path(os.environ['INSPECTION_ROOT']).resolve())}))\n")
    env = os.environ.copy()
    env.update(JWST_DASHBOARD_PYTHON=Path(sys.executable).as_posix(), ISAACLAB_ROOT=str(tmp_path / "no activation"),
               INSPECTION_ROOT="/wrong/old/checkout")
    result = subprocess.run([bash, str(script)], env=env, text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(json.loads(result.stdout)["root"]) == project.resolve()
    # Slurm runs a spool copy. Only submitted worker modes use the exported
    # original root, so relocating the temporary batch script is harmless.
    spool = tmp_path / "slurm spool"
    spool.mkdir()
    spooled_script = spool / "slurm_script"
    spooled_script.write_bytes(script.read_bytes())
    env['INSPECTION_ROOT'] = project.as_posix()
    result = subprocess.run([bash, str(spooled_script), '--serve', 'session.json'], env=env,
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(json.loads(result.stdout)['root']) == project.resolve()


def test_cli_stdout_is_one_port_and_failure_has_no_port(monkeypatch, capsys):
    monkeypatch.setattr(session.sys, 'platform', 'linux')
    monkeypatch.setattr(session.sys, 'argv', ['dashboard_session'])
    monkeypatch.setattr(session, 'current_user', lambda: 'member')
    monkeypatch.setattr(session, 'ensure_session', lambda *a, **kw: 55555)
    assert session.main() == 0
    assert capsys.readouterr().out == '55555\n'
    def fail(*a, **kw):
        raise RuntimeError('still queued')
    monkeypatch.setattr(session, 'ensure_session', fail)
    assert session.main() == 1
    output = capsys.readouterr()
    assert output.out == '' and 'still queued' in output.err


def test_worker_keeps_lease_until_exit_and_requests_cooperative_stop(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '601')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setenv('OUT_DIR', str(tmp_path))
    monkeypatch.setenv('RUN_ID', 'run_simple')
    closed, handlers = [], {}
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: closed.append(True))
    monkeypatch.setattr(session.StreamLease, 'acquire', lambda: lease)
    monkeypatch.setattr(session.signal, 'SIGUSR1', 10, raising=False)
    def register(sig, handler):
        old = handlers.get(sig)
        handlers[sig] = handler
        return old
    monkeypatch.setattr(session.signal, 'signal', register)
    def run(argv, env):
        assert argv == ['bash', str(tmp_path/'sbatch/run_webrtc.sh')]
        assert not closed
        assert env['JWST_STREAM_SIGNAL_PORT'] == '49104'
        handlers[session.signal.SIGUSR1](10, None)
        assert session.read_json(tmp_path/'control.json')['command'] == 'stop'
        return 0
    monkeypatch.setattr(session.subprocess, 'call', run)
    assert session.stream_worker(tmp_path) == 0
    assert closed == [True]
    assert session.read_json(tmp_path/'stream.json') == {
        'run_id': 'run_simple', 'job_id': '601', 'signal_port': 49104, 'media_port': 48002}
    def full():
        raise RuntimeError('No free WebRTC port pair')
    monkeypatch.setattr(session.StreamLease, 'acquire', full)
    with pytest.raises(RuntimeError, match='No free'):
        session.stream_worker(tmp_path)
    assert session.read_json(tmp_path/'status.json')['state'] == 'failed'


@pytest.mark.skipif(sys.platform != "linux", reason="Linux kernel abstract sockets and flock require Linux; no remote test authorized")
def test_real_posix_lock_and_stream_lease_lifetimes(tmp_path):
    with session.exclusive_file(tmp_path / "lock"):
        with pytest.raises(RuntimeError, match="already"):
            with session.exclusive_file(tmp_path / "lock"):
                pass
    first = session.StreamLease.acquire()
    try:
        second = session.StreamLease.acquire()
        assert first.signal_port != second.signal_port
        second.close()
    finally:
        first.close()


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux /proc socket ownership")
def test_real_loopback_socket_uid():
    with socket.socket() as listener, socket.socket() as client:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client.connect(listener.getsockname())
        accepted, _ = listener.accept()
        with accepted:
            assert session.connection_uid(client.getsockname(), listener.getsockname()) == os.getuid()
