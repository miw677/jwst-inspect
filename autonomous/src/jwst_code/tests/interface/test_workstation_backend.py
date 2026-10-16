"""Shared flight submissions and GPU WebRTC lifecycle preserve ownership and partial results."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface import workstation_backend as backend
from interface.task_storage import exclusive_file


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('enabled', [None, False, True])
@pytest.mark.parametrize('policy', ['scripted', 'bc'])
def test_submission_routes_passive_u2_to_shared_group2_root(manager, stream, enabled, policy, tmp_path):
    checkpoint = tmp_path / 'fixture.pt'
    checkpoint.write_bytes(b'not loaded during submission')
    config = {'stream': stream, 'controller': policy,
              'checkpoint': str(checkpoint) if policy == 'bc' else '', 'capture': {'enabled': False}}
    if enabled is not None:
        config['u2_handoff'] = enabled
    task = manager.start(config)
    child = task['children'][0]
    submitted = next(kwargs['env'] for command, kwargs in manager.calls if command[0] == 'sbatch')
    expected = str(manager.root / 'group2/optionA/u2_handoff' / policy / task['id']) if enabled else ''
    assert submitted['U2_HANDOFF_ROOT'] == expected
    assert child.get('u2_handoff_root', '') == expected
    assert not (manager.root / 'group2/optionA/u2_handoff').exists()


@pytest.mark.parametrize("failure", ["ports", "spawn", "exit"])
def test_stream_start_failure_preserves_rows_and_releases_ports(tmp_path, monkeypatch, failure):
    """Startup errors become visible without erasing earlier rows or retaining a stream slot."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("RUN_ID", "run_simple")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("JWST_STREAM_PUBLIC_IP", "127.0.0.1")
    monkeypatch.setattr(backend.signal, "SIGUSR1", 10, raising=False)
    monkeypatch.setattr(backend.signal, "signal", lambda *args: None)
    closed = []
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: closed.append(True))

    def acquire():
        if failure == "ports":
            raise RuntimeError("No free ports")
        return lease

    def launch(*args, **kwargs):
        atomic_json(tmp_path / "status.json", {"state": "running", "saved_rows": 3, "latest": {"step": 3}})
        if failure == "spawn":
            raise OSError("Launch failed")
        return 17

    monkeypatch.setattr(backend.StreamLease, "acquire", acquire)
    monkeypatch.setattr(backend.subprocess, "call", launch)
    with pytest.raises((OSError, RuntimeError)):
        backend.stream_worker(tmp_path)
    status = read_json(tmp_path / "status.json")
    assert status["state"] == "failed" and status["error"]
    assert status["saved_rows"] == (0 if failure == "ports" else 3)
    assert closed == ([] if failure == "ports" else [True])



def test_stop_before_stream_start_does_not_launch_isaac(tmp_path, monkeypatch):
    """A stop arriving after allocation but before the worker starts saves a terminal empty run."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    atomic_json(tmp_path / "control.json", {"command": "stop"})
    monkeypatch.setattr(backend.StreamLease, "acquire", lambda: pytest.fail("No port needed after stop"))
    monkeypatch.setattr(backend.subprocess, "call", lambda *a, **kw: pytest.fail("No Isaac launch after stop"))
    assert backend.stream_worker(tmp_path) == 0
    assert read_json(tmp_path / "status.json")["state"] == "stopped"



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
    request = read_json(child['gpu_request'])
    assert request['kind'] == 'flight' and request['slices'] == 4 and request['manual_plan'] == ''
    submissions = [argv for argv, _ in manager.calls if argv[0] == 'sbatch']
    assert len(submissions) == 1 and '--partition=cpu' in submissions[0]
    assert not any(arg.startswith('--gres=') for arg in submissions[0])
    assert submissions[0][-2:] == ['coordinate', child['gpu_request']]
    manager.control(task['id'], 'stop')
    assert Path(child['gpu_request']).with_name('cancel.json').is_file()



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
    monkeypatch.setattr(backend.StreamLease, 'acquire', lambda: lease)
    monkeypatch.setattr(backend.signal, 'SIGUSR1', 10, raising=False)
    def register(sig, handler):
        """Record signal handler changes without touching process signals."""
        old = handlers.get(sig)
        handlers[sig] = handler
        return old
    monkeypatch.setattr(backend.signal, 'signal', register)
    def run(argv, env):
        """Verify the streamed child retains its lease and accepts cooperative stop."""
        assert argv == ['bash', str(tmp_path/'sbatch/run_webrtc.sh')]
        assert not closed
        assert env['JWST_STREAM_SIGNAL_PORT'] == '49104'
        assert (env['STREAM_WIDTH'], env['STREAM_HEIGHT']) == tuple(map(str, size))
        handlers[backend.signal.SIGUSR1](10, None)
        assert read_json(tmp_path/'control.json')['command'] == 'stop'
        return 0
    monkeypatch.setattr(backend.subprocess, 'call', run)
    assert backend.stream_worker(tmp_path) == 0
    assert closed == [True]
    assert read_json(tmp_path/'stream.json') == {
        'run_id': 'run_simple', 'job_id': '601', 'stream_host': '127.0.0.1', 'signal_port': 49104, 'media_port': 48002,
        'width': size[0], 'height': size[1]}
    (tmp_path / 'control.json').unlink()
    def full():
        """Simulate an exhausted stream port pool."""
        raise RuntimeError('No free WebRTC port pair')
    monkeypatch.setattr(backend.StreamLease, 'acquire', full)
    with pytest.raises(RuntimeError, match='No free'):
        backend.stream_worker(tmp_path)
    assert read_json(tmp_path/'status.json')['state'] == 'failed'



@pytest.mark.skipif(sys.platform != "linux", reason="Linux kernel abstract sockets and flock require Linux; no remote test authorized")
def test_real_posix_lock_and_stream_lease_lifetimes(tmp_path):
    """Verify real posix lock and stream lease lifetimes."""
    with exclusive_file(tmp_path / "lock"):
        with pytest.raises(RuntimeError, match="already"):
            with exclusive_file(tmp_path / "lock"):
                pass
    first = backend.StreamLease.acquire()
    try:
        second = backend.StreamLease.acquire()
        assert first.signal_port != second.signal_port
        second.close()
    finally:
        first.close()



def test_stream_worker_restores_handlers_after_partial_registration(tmp_path, monkeypatch):
    """Failed signal setup restores installed handlers and releases the port before propagating the error."""
    monkeypatch.setenv("SLURM_JOB_ID", "601")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("RUN_ID", "run_simple")
    monkeypatch.setenv("JWST_STREAM_PUBLIC_IP", "127.0.0.1")
    monkeypatch.setattr(backend.signal, "SIGUSR1", 10, raising=False)
    events = []
    previous = object()
    lease = SimpleNamespace(signal_port=49104, media_port=48002, close=lambda: events.append("release"))
    monkeypatch.setattr(backend.StreamLease, "acquire", lambda: lease)

    def register(sig, handler):
        """Reject the second installation and allow restoration of the first handler."""
        if sig == backend.signal.SIGTERM:
            raise ValueError("signal registration failed")
        events.append("restore" if handler is previous else "install")
        return previous

    monkeypatch.setattr(backend.signal, "signal", register)
    monkeypatch.setattr(backend.subprocess, "call", lambda *a, **kw: pytest.fail("Worker must not start"))
    with pytest.raises(ValueError, match="signal registration failed"):
        backend.stream_worker(tmp_path)
    assert events == ["install", "restore", "release"]

@pytest.mark.parametrize('option,primary', [('optionA', 'optionA'), ('optionB', 'optionB'), ('both', 'optionA')])
def test_submission_routes_selected_capture_option_without_creating_other_directories(manager, option, primary):
    item = manager.start({'capture': {'option': option}, 'stream': True})
    env = next(kwargs['env'] for command, kwargs in manager.calls if command[0] == 'sbatch')
    assert env['GROUP2_OPTION'] == option
    assert Path(env['GROUP2_STORAGE_ROOT']) == manager.root / 'group2' / primary / 'auto_capture' / item['id']
    assert Path(env['GROUP2_MANUAL_STORAGE_ROOT']) == manager.root / 'group2' / primary / 'manual_capture' / item['id']
    assert env['U2_HANDOFF_ROOT'] == ''
    assert not (manager.root / 'group2').exists()


