"""Tests corresponding to interface/dashboard/dashboard_workstation.py."""

from contextlib import nullcontext
from pathlib import Path
from interface.dashboard import dashboard_web as api
from interface.dashboard import dashboard_workstation as session
from interface.dashboard.dashboard_flights import FlightTasks
from types import SimpleNamespace
import os
import pytest
import socket
import subprocess
import sys
import threading


@pytest.mark.parametrize("failure", ["ports", "spawn", "exit"])
def test_stream_start_failure_preserves_rows_and_releases_ports(tmp_path, monkeypatch, failure):
    """Startup errors become visible without erasing earlier rows or retaining a stream slot."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("RUN_ID", "run_simple")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("JWST_STREAM_PUBLIC_IP", "127.0.0.1")
    monkeypatch.setattr(session.signal, "SIGUSR1", 10, raising=False)
    monkeypatch.setattr(session.signal, "signal", lambda *args: None)
    closed = []
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: closed.append(True))

    def acquire():
        if failure == "ports":
            raise RuntimeError("No free ports")
        return lease

    def launch(*args, **kwargs):
        session.write_json(tmp_path / "status.json", {"state": "running", "saved_rows": 3, "latest": {"step": 3}})
        if failure == "spawn":
            raise OSError("Launch failed")
        return 17

    monkeypatch.setattr(session.StreamLease, "acquire", acquire)
    monkeypatch.setattr(session.subprocess, "call", launch)
    with pytest.raises((OSError, RuntimeError)):
        session.stream_worker(tmp_path)
    status = session.read_json(tmp_path / "status.json")
    assert status["state"] == "failed" and status["error"]
    assert status["saved_rows"] == (0 if failure == "ports" else 3)
    assert closed == ([] if failure == "ports" else [True])


def test_stop_before_stream_start_does_not_launch_isaac(tmp_path, monkeypatch):
    """A stop arriving after allocation but before the worker starts saves a terminal empty run."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    session.write_json(tmp_path / "control.json", {"command": "stop"})
    monkeypatch.setattr(session.StreamLease, "acquire", lambda: pytest.fail("No port needed after stop"))
    monkeypatch.setattr(session.subprocess, "call", lambda *a, **kw: pytest.fail("No Isaac launch after stop"))
    assert session.stream_worker(tmp_path) == 0
    assert session.read_json(tmp_path / "status.json")["state"] == "stopped"


def test_headless_submission_retains_scheduler_rejection(manager, monkeypatch):
    """A batch refusal appears in task history with the scheduler's reason instead of only an exit code."""
    monkeypatch.setattr(manager.backend, "needs_plan", lambda: False)
    def refused(argv, **kwargs):
        raise subprocess.CalledProcessError(1, argv, stderr="GPU plan required by batch policy")
    manager.backend.execute = refused
    with pytest.raises(RuntimeError, match="GPU plan required"):
        manager.start({"stream": False})
    child = manager.list()[0]["children"][0]
    assert child["state"] == "failed" and "GPU plan required" in child["error"]


def test_batch_prepares_automatically_and_live_keeps_direct_allocation(manager, tmp_path, monkeypatch):
    """A missing plan starts a CPU coordinator; it never sends an unmeasured production batch."""
    monkeypatch.setattr(manager.backend, 'needs_plan', lambda: True)
    monkeypatch.delenv('JWST_GPU_PLAN', raising=False)
    monkeypatch.setattr(manager.backend, 'query_job', lambda _: 'PENDING')
    task = manager.start({'stream': False})
    child = task['children'][0]
    request = session.read_json(child['gpu_request'])
    assert request['kind'] == 'flight' and request['slices'] == 4 and request['manual_plan'] == ''
    submissions = [argv for argv, _ in manager.calls if argv[0] == 'sbatch']
    assert len(submissions) == 1 and '--partition=cpu' in submissions[0]
    assert not any(arg.startswith('--gres=') for arg in submissions[0])
    assert submissions[0][-2:] == ['coordinate', child['gpu_request']]
    manager.control(task['id'], 'stop')
    assert Path(child['gpu_request']).with_name('cancel.json').is_file()


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    # POSIX-specific file locking is tested separately on Linux. Exercise the
    # real state files, loopback HTTP handshake and orchestration on Windows.
    """Provide isolated scheduler responses and local HTTP servers; close them after each test."""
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
        """Return controlled scheduler records and effects for this scenario."""
        calls.append((argv, kwargs))
        if argv[0] == "sbatch":
            if state["value"] in session.TERMINAL:
                state["value"] = "RUNNING"
            identity = session.read_json(argv[-1])
            identity["job_id"] = "501"
            if state["serve"]:
                server = api.make_server(FlightTasks(root, project=project), port=0, identity=identity)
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
            return SimpleNamespace(stdout=f"501|{session.current_user()}|{state['value']}\n")
        if argv[0] == "scancel":
            state["value"] = "CANCELLED"
            return SimpleNamespace(stdout="")
        return SimpleNamespace(stdout=f"501|{session.current_user()}|{state['value']}|\n")

    yield SimpleNamespace(root=root, project=project, execute=execute, calls=calls, state=state)
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(3)

def test_submit_and_reconnect_same_personal_cpu_api(scheduler, monkeypatch, capsys):
    """Verify submit and reconnect same personal cpu api."""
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


@pytest.fixture
def managed_session(monkeypatch, tmp_path):
    """Provide a recorded CPU session and observable lock without changing any real allocation."""
    from contextlib import contextmanager

    monkeypatch.setattr(session.sys, "platform", "linux")
    monkeypatch.setattr(session.os, "getuid", lambda: 42, raising=False)
    monkeypatch.setattr(session, "current_user", lambda: "member")
    monkeypatch.setattr(session, "source_fingerprint", lambda project: "current-source")
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "cpu")
    path = tmp_path / "session.json"
    record = {
        "uid": 42, "user": "member", "project": str(Path(session.__file__).resolve().parents[2]),
        "root": str(tmp_path / "results"), "fingerprint": "current-source", "job_id": "pending",
    }
    session.write_json(path, record)
    events = []

    @contextmanager
    def lock(lock_path):
        """Record lock acquisition and release around the actual managed-session implementation."""
        assert lock_path == path.parent / "api.lock"
        events.append("locked")
        try:
            yield
        finally:
            events.append("unlocked")

    monkeypatch.setattr(session, "exclusive_file", lock)
    return SimpleNamespace(path=path, record=record, events=events)


@pytest.mark.parametrize("failure", [False, True])
def test_managed_session_yields_checked_settings_and_releases_lock(managed_session, failure):
    """Keep current allocation identity and the API lock through successful or failing caller execution."""
    fixture = managed_session
    try:
        with session.open_api_session(fixture.path) as settings:
            assert fixture.events == ["locked"]
            assert settings == {
                "root": fixture.record["root"], "port": 0, "owner_uid": 42,
                "identity": {**fixture.record, "job_id": "501"}, "ready_path": fixture.path.parent / "ready.json",
            }
            if failure:
                raise RuntimeError("caller failed")
    except RuntimeError as exc:
        assert failure and str(exc) == "caller failed"
    assert fixture.events == ["locked", "unlocked"]
    assert session.read_json(fixture.path) == fixture.record


@pytest.mark.parametrize("wrong", ["uid", "user", "project", "fingerprint", "partition", "job", "platform"])
def test_managed_session_rejects_wrong_owner_source_or_allocation_before_lock(managed_session, monkeypatch, wrong):
    """Refuse mismatched ownership, code or allocation before any HTTP call can acquire the API lock."""
    fixture = managed_session
    if wrong in fixture.record:
        session.write_json(fixture.path, {**fixture.record, wrong: "other"})
    elif wrong == "partition":
        monkeypatch.setenv("SLURM_JOB_PARTITION", "batch")
    elif wrong == "job":
        monkeypatch.delenv("SLURM_JOB_ID")
    else:
        monkeypatch.setattr(session.sys, "platform", "win32")
    with pytest.raises(RuntimeError):
        with session.open_api_session(fixture.path):
            pytest.fail("Unverified session reached the HTTP caller")
    assert fixture.events == []

def test_pending_retry_never_submits_duplicate(scheduler):
    """Verify pending retry never submits duplicate."""
    scheduler.state.update(value="PENDING", serve=False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="not ready yet"):
            session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert sum(c[0][0] == "sbatch" for c in scheduler.calls) == 1

@pytest.mark.parametrize('changed_file', [
    'sbatch/run_dashboard.sh', 'interface/dashboard/dashboard_flights.py',
    'interface/isaac/isaac_simulation_adapter.py', 'interface/group1/group1_scene/group1_scene.usda',
    'interface/group1/group1_scene/inspector_profile.json',
])
def test_changed_source_blocks_reuse_and_finished_api_can_restart(scheduler, changed_file):
    """Verify changed source blocks reuse and finished api can restart."""
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    path = scheduler.project / changed_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("updated source\n")
    with pytest.raises(RuntimeError, match="different code version"):
        session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    scheduler.state.update(value="COMPLETED", serve=False)
    with pytest.raises(RuntimeError, match="not ready yet"):
        session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert sum(c[0][0] == "sbatch" for c in scheduler.calls) == 2

def test_manual_stop_after_source_update_retains_results_and_is_repeatable(scheduler, capsys):
    """Verify manual stop after source update retains results and is repeatable."""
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
    """Verify manual stop without session does not submit."""
    session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute)
    assert scheduler.calls == []
    assert not scheduler.root.exists()

@pytest.mark.parametrize("wrong", ["owner", "name", "partition", "unknown"])
def test_manual_stop_rejects_unverified_live_job(scheduler, wrong):
    """Verify manual stop rejects unverified live job."""
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    def execute(argv, **kwargs):
        """Return controlled scheduler records and effects for this scenario."""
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
    """Verify manual stop rejects other checkout."""
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    with pytest.raises(RuntimeError, match="member and checkout"):
        session.stop_session(scheduler.project / "other", scheduler.root, execute=scheduler.execute)
    assert not any(c[0][0] == "scancel" for c in scheduler.calls)

def test_manual_stop_requires_confirmed_exit(scheduler):
    """Verify manual stop requires confirmed exit."""
    session.ensure_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=4)
    with pytest.raises(RuntimeError, match="exit is not yet confirmed"):
        session.stop_session(scheduler.project, scheduler.root, execute=scheduler.execute, timeout=0)
    assert any(c[0] == ["scancel", "501"] for c in scheduler.calls)

def test_manual_stop_cli_has_no_port_output(monkeypatch, capsys):
    """Verify manual stop cli has no port output."""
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
    """Verify ambiguous submission is preserved and not retried."""
    def timeout(*args, **kwargs):
        """Simulate a scheduler submission whose outcome is unknown."""
        raise subprocess.TimeoutExpired("sbatch", 20)
    with pytest.raises(subprocess.TimeoutExpired):
        session.ensure_session(scheduler.project, scheduler.root, execute=timeout)
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        session.ensure_session(scheduler.project, scheduler.root, execute=timeout)
    assert session.read_json(scheduler.root / ".service/session.json")["state"] == "submitting"

def test_ready_handshake_rejects_stale_or_other_member_endpoint():
    """Verify ready handshake rejects stale or other member endpoint."""
    record = dict(nonce="abc", user="member", uid=42, project="/code", root="/runs", fingerprint="sha", job_id="501")
    ready = dict(nonce="abc", port=54321)
    good = {"service": "jwst-autonomous-dashboard", **record}
    assert session._verified_api_port(record, ready, lambda _: good) == 54321
    for key, wrong in (("uid", 43), ("job_id", "502"), ("project", "/old"), ("fingerprint", "old")):
        assert session._verified_api_port(record, ready, lambda _: {**good, key: wrong}) is None
    assert session._verified_api_port(record, {**ready, "nonce": "old"}, lambda _: good) is None

def test_cli_stdout_is_one_port_and_failure_has_no_port(monkeypatch, capsys):
    """Verify cli stdout is one port and failure has no port."""
    monkeypatch.setattr(session.sys, 'platform', 'linux')
    monkeypatch.setattr(session.sys, 'argv', ['dashboard_session'])
    monkeypatch.setattr(session, 'current_user', lambda: 'member')
    monkeypatch.setattr(session, 'ensure_session', lambda *a, **kw: 55555)
    assert session.main() == 0
    assert capsys.readouterr().out == '55555\n'
    def fail(*a, **kw):
        """Simulate an API that has not become ready."""
        raise RuntimeError('still queued')
    monkeypatch.setattr(session, 'ensure_session', fail)
    assert session.main() == 1
    output = capsys.readouterr()
    assert output.out == '' and 'still queued' in output.err

@pytest.mark.parametrize('size', [(1920, 1080), (2560, 1440)])
def test_worker_keeps_lease_until_exit_and_requests_cooperative_stop(tmp_path, monkeypatch, size):
    """Verify worker keeps lease until exit and requests cooperative stop."""
    monkeypatch.setenv('SLURM_JOB_ID', '601')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setenv('OUT_DIR', str(tmp_path))
    monkeypatch.setenv('RUN_ID', 'run_simple')
    monkeypatch.setenv('JWST_STREAM_PUBLIC_IP', '127.0.0.1')
    monkeypatch.setenv('STREAM_WIDTH', str(size[0]))
    monkeypatch.setenv('STREAM_HEIGHT', str(size[1]))
    closed, handlers = [], {}
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: closed.append(True))
    monkeypatch.setattr(session.StreamLease, 'acquire', lambda: lease)
    monkeypatch.setattr(session.signal, 'SIGUSR1', 10, raising=False)
    def register(sig, handler):
        """Record signal handler changes without touching process signals."""
        old = handlers.get(sig)
        handlers[sig] = handler
        return old
    monkeypatch.setattr(session.signal, 'signal', register)
    def run(argv, env):
        """Verify the streamed child retains its lease and accepts cooperative stop."""
        assert argv == ['bash', str(tmp_path/'sbatch/run_webrtc.sh')]
        assert not closed
        assert env['JWST_STREAM_SIGNAL_PORT'] == '49104'
        assert (env['STREAM_WIDTH'], env['STREAM_HEIGHT']) == tuple(map(str, size))
        handlers[session.signal.SIGUSR1](10, None)
        assert session.read_json(tmp_path/'control.json')['command'] == 'stop'
        return 0
    monkeypatch.setattr(session.subprocess, 'call', run)
    assert session.stream_worker(tmp_path) == 0
    assert closed == [True]
    assert session.read_json(tmp_path/'stream.json') == {
        'run_id': 'run_simple', 'job_id': '601', 'stream_host': '127.0.0.1', 'signal_port': 49104, 'media_port': 48002,
        'width': size[0], 'height': size[1]}
    (tmp_path / 'control.json').unlink()
    def full():
        """Simulate an exhausted stream port pool."""
        raise RuntimeError('No free WebRTC port pair')
    monkeypatch.setattr(session.StreamLease, 'acquire', full)
    with pytest.raises(RuntimeError, match='No free'):
        session.stream_worker(tmp_path)
    assert session.read_json(tmp_path/'status.json')['state'] == 'failed'

@pytest.mark.skipif(sys.platform != "linux", reason="Linux kernel abstract sockets and flock require Linux; no remote test authorized")
def test_real_posix_lock_and_stream_lease_lifetimes(tmp_path):
    """Verify real posix lock and stream lease lifetimes."""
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
    """Verify real loopback socket uid."""
    with socket.socket() as listener, socket.socket() as client:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client.connect(listener.getsockname())
        accepted, _ = listener.accept()
        with accepted:
            assert session.connection_uid(client.getsockname(), listener.getsockname()) == os.getuid()


def test_stream_worker_restores_handlers_after_partial_registration(tmp_path, monkeypatch):
    """Failed signal setup restores installed handlers and releases the port before propagating the error."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("RUN_ID", "run_simple")
    monkeypatch.setenv("JWST_STREAM_PUBLIC_IP", "127.0.0.1")
    monkeypatch.setattr(session.signal, "SIGUSR1", 10, raising=False)
    events = []
    previous = object()
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: events.append("release"))
    monkeypatch.setattr(session.StreamLease, "acquire", lambda: lease)

    def register(sig, handler):
        """Reject the second installation and allow restoration of the first handler."""
        if sig == session.signal.SIGTERM:
            raise ValueError("signal registration failed")
        events.append("restore" if handler is previous else "install")
        return previous

    monkeypatch.setattr(session.signal, "signal", register)
    monkeypatch.setattr(session.subprocess, "call", lambda *a, **kw: pytest.fail("Worker must not start"))
    with pytest.raises(ValueError, match="signal registration failed"):
        session.stream_worker(tmp_path)
    assert events == ["install", "restore", "release"]


def test_common_command_transport_keeps_subprocess_contract(monkeypatch):
    """The default and injected transports receive the same checked text-mode command contract."""
    calls = []

    def transport(argv, **kwargs):
        """Capture command settings without executing a process."""
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout="done")

    monkeypatch.setattr(session.subprocess, "run", transport)
    session.run_command(["sacct"], cwd="project")
    session.run_command(["sacct"], execute=transport, cwd="project")
    assert calls == [(["sacct"], {
        "check": True, "capture_output": True, "text": True, "timeout": 20, "cwd": "project",
    })] * 2
