"""Tests corresponding to interface/seat/seat_client.py."""

import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from unittest.mock import MagicMock, Mock

import pytest

from interface.seat import seat_client
from interface.seat.seat_client import SeatClient, SeatError
from launchers.run_autonomous import DEFAULT_SCENE_USD


ROOT = Path(__file__).resolve().parents[3]


def test_checkout_uses_broker_selected_team_and_ports(monkeypatch):
    """Accept the broker-selected team and normalize its port values."""
    monkeypatch.setenv("JWST_SEAT_CLIENT_IP", "100.70.80.90")
    calls = []

    def execute(argv, **kwargs):
        """Record or validate the broker request and return the fixture response."""
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=json.dumps({
            "ok": True, "seat": "bench", "public_ip": "100.99.81.84",
            "signal_port": "49108", "media_port": "48006", "mcp_port": "8767",
        }))

    result = SeatClient(execute=execute).checkout()
    assert calls[0][0] == ["jwst-ov-pool", "checkout", "--client-ip", "100.70.80.90"]
    assert result["seat"] == "bench"
    assert (result["signal_port"], result["media_port"], result["mcp_port"]) == (49108, 48006, 8767)

def test_runtime_start_stops_idle_timeline_then_loads_prepared_file(tmp_path):
    """Keep the stop, specification and reload dispatch order."""
    runtime = tmp_path / "seat_task.py"
    runtime.write_text("# test runtime\n", encoding="utf-8")
    client = SeatClient()
    calls = []

    def call(port, command, params=None, **kwargs):
        """Record a control command without contacting a live seat."""
        calls.append((port, command, params, kwargs))
        return {"status": "success"}

    client.call = call
    spec = {"project": "/shared/source", "config": "/shared/config.json",
            "output": "/shared/out", "run_id": "abc", "seat": "dt"}
    client.start_runtime(mcp_port=8766, runtime_path=runtime, specification=spec)
    assert [entry[1] for entry in calls] == [
        "simulation.stop", "simulation.execute_script", "simulation.reload_script"
    ]
    assert calls[-1][2] == {"file_path": str(runtime)}

def test_workspace_snapshot_contains_only_runtime_roots(tmp_path, monkeypatch):
    """Copy runtime roots without including the project test directory."""
    project = tmp_path / "project"
    for name in ("autonomous", "interface", "launchers"):
        (project / name).mkdir(parents=True)
        (project / name / "marker.txt").write_text(name, encoding="utf-8")
    (project / "tests").mkdir()
    (project / "tests" / "not-runtime.txt").write_text("skip", encoding="utf-8")
    root = tmp_path / "seat-root"
    monkeypatch.setenv("JWST_SEAT_RUN_ROOT", str(root))
    workspace = SeatClient().prepare_workspace(
        project, seat="auto", owner="member-a", run_id="a" * 32
    )
    assert (workspace / "source" / "interface" / "marker.txt").read_text() == "interface"
    assert not (workspace / "source" / "tests").exists()

def test_workspace_does_not_repermission_parents_created_by_another_member(tmp_path, monkeypatch):
    """Apply sharing only to paths created for this flight."""
    project = tmp_path / "project"
    for name in ("autonomous", "interface", "launchers"):
        (project / name).mkdir(parents=True)
    root = tmp_path / "seat-root"
    existing = [root, root / "bench", root / "bench" / "member-b"]
    existing[-1].mkdir(parents=True)
    monkeypatch.setenv("JWST_SEAT_RUN_ROOT", str(root))
    client = SeatClient()
    touched = []
    client.make_shared = lambda path: touched.append(path)

    workspace = client.prepare_workspace(
        project, seat="bench", owner="member-b", run_id="b" * 32
    )

    assert workspace in touched
    assert all(path not in touched for path in existing)

@pytest.mark.parametrize("payload", [
    {"ok": False, "queued": True, "detail": "Another member holds the seat"},
    {"ok": False, "detail": "Seat is STARTING", "status": {"phase": "STARTING"}},
])
def test_broker_nonzero_wait_response_is_not_a_submission_failure(monkeypatch, payload):
    """Keep structured wait responses even when the broker exits nonzero."""
    monkeypatch.setenv("JWST_SEAT_CLIENT_IP", "100.70.80.90")
    def execute(argv, **kwargs):
        """Record or validate the broker request and return the fixture response."""
        assert kwargs["check"] is False
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=1)
    assert SeatClient(execute=execute).checkout() == payload

def test_broker_refusal_keeps_its_reason_and_is_not_retried(monkeypatch):
    """Surface an explicit broker refusal without retrying."""
    monkeypatch.setenv("JWST_SEAT_CLIENT_IP", "100.70.80.90")
    calls = []
    def execute(argv, **kwargs):
        """Record or validate the broker request and return the fixture response."""
        calls.append(argv)
        return SimpleNamespace(stdout='{"ok":false,"detail":"seat belongs to another team"}',
                               stderr="", returncode=1)
    with pytest.raises(SeatError, match="belongs to another team"):
        SeatClient(execute=execute).checkout()
    assert len(calls) == 1


def test_seat_snapshot_loads_the_new_launchers_and_simple_asset(tmp_path, monkeypatch):
    """Load the copied launcher and its bundled scene from the snapshot."""
    monkeypatch.setenv('JWST_SEAT_RUN_ROOT', str(tmp_path/'seats'))
    client = SeatClient()
    monkeypatch.setattr(client, 'make_shared', lambda path: None)
    workspace = client.prepare_workspace(ROOT, seat='team-a', owner='member', run_id='a'*32)
    source = workspace/'source'
    assert (source/'interface/seat/seat_task.py').is_file()
    assert (source/'autonomous/scenes/simple_scene.usd').read_bytes() == DEFAULT_SCENE_USD.read_bytes()
    assert not (source/'output').exists()
    code = 'import json; from launchers.run_autonomous import DEFAULT_SCENE_USD; print(json.dumps(str(DEFAULT_SCENE_USD)))'
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=source,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert Path(json.loads(result.stdout)) == source/'autonomous/scenes/simple_scene.usd'


@pytest.mark.parametrize("explicit,connection,legacy,expected", [
    (" 100.1.2.3 ", "100.4.5.6 1 2 3", "100.7.8.9 1 2", "100.1.2.3"),
    (" ", "100.4.5.6 1 2 3", "100.7.8.9 1 2", "100.4.5.6"),
    ("", "", "100.7.8.9 1 2", "100.7.8.9"),
    ("", "", "", ""),
])
def test_client_ip_follows_explicit_then_ssh_precedence(monkeypatch, explicit, connection, legacy, expected):
    """Resolve the client address without changing the configured fallback order."""
    monkeypatch.setenv("JWST_SEAT_CLIENT_IP", explicit)
    monkeypatch.setenv("SSH_CONNECTION", connection)
    monkeypatch.setenv("SSH_CLIENT", legacy)
    assert SeatClient.client_ip() == expected


@pytest.mark.parametrize("field,value", [
    ("seat", "../team"), ("public_ip", "host/path"), ("signal_port", "bad"),
    ("media_port", 0), ("mcp_port", 65536), ("mcp_port", None),
])
def test_checkout_rejects_invalid_assigned_endpoints(monkeypatch, field, value):
    """Reject malformed broker endpoints before they can be used for workspace or socket access."""
    monkeypatch.setenv("JWST_SEAT_CLIENT_IP", "100.70.80.90")
    payload = dict(ok=True, seat="team-a", public_ip="100.99.81.84", signal_port=49109, media_port=48007, mcp_port=8766)
    payload[field] = value
    execute = Mock(return_value=SimpleNamespace(stdout=json.dumps(payload)))
    with pytest.raises(SeatError):
        SeatClient(execute=execute).checkout()
    assert execute.call_count == 1


@pytest.mark.parametrize("stdout,stderr,message", [
    ("", "broker unavailable", "broker unavailable"),
    ("not JSON", "", "not JSON"), ("", "", "returned invalid JSON"),
    ("[]", "", "returned an invalid response"),
])
def test_release_preserves_invalid_broker_response_errors(stdout, stderr, message):
    """Report the broker's diagnostics without treating malformed output as a successful release."""
    execute = Mock(return_value=SimpleNamespace(stdout=stdout, stderr=stderr, returncode=1))
    with pytest.raises(SeatError, match=message):
        SeatClient(execute=execute).release("team-a")
    assert execute.call_args.args[0] == ["jwst-ov-pool", "release", "--seat", "team-a"]


@pytest.mark.parametrize("fail_at,cleanup_fails,expected_calls", [(1, False, 1), (2, False, 2), (3, False, 4), (3, True, 4)])
def test_runtime_failure_preserves_dispatch_order_and_original_error(tmp_path, fail_at, cleanup_fails, expected_calls):
    """Clear the pending specification after a reload failure without masking its cause or releasing the lease."""
    runtime = tmp_path / "seat_task.py"
    runtime.write_text("# fixture\n", encoding="utf-8")
    client = SeatClient()
    original_error = SeatError("dispatch failed")
    replies = [{"status": "success"}] * (fail_at - 1) + [original_error]
    replies.append(SeatError("cleanup failed") if cleanup_fails else {"status": "success"})
    client.call = Mock(side_effect=replies)
    client.release = Mock()
    with pytest.raises(SeatError) as captured:
        client.start_runtime(mcp_port=8766, runtime_path=runtime, specification={"run_id": "a" * 32})
    assert captured.value is original_error
    assert client.call.call_count == expected_calls
    assert [call.args[1] for call in client.call.call_args_list] == [
        "simulation.stop", "simulation.execute_script", "simulation.reload_script", "simulation.execute_script",
    ][:expected_calls]
    if fail_at == 3:
        cleanup_call = client.call.call_args_list[-1]
        assert "del builtins._jwst_dashboard_pending_spec" in cleanup_call.args[2]["code"]
        assert cleanup_call.kwargs == {"timeout": 10}
    client.release.assert_not_called()


def test_workspace_copies_package_metadata_and_excludes_caches(tmp_path, monkeypatch):
    """Keep required source and optional metadata, excluding generated caches and unrelated top-level data."""
    project = tmp_path / "project"
    for name in ("autonomous", "interface", "launchers", "output"):
        package = project / name
        package.mkdir(parents=True)
        (package / "keep.py").write_text("# fixture\n", encoding="utf-8")
        (package / "skip.pyc").write_bytes(b"cache")
        for cache in ("__pycache__", ".pytest_cache"):
            (package / cache).mkdir()
            (package / cache / "skip").write_bytes(b"cache")
    (project / "pyproject.toml").write_text("# metadata\n", encoding="utf-8")
    monkeypatch.setenv("JWST_SEAT_RUN_ROOT", str(tmp_path / "seats"))
    client = SeatClient()
    client.make_shared = Mock()
    source = client.prepare_workspace(project, seat="team-a", owner="member", run_id="a" * 32) / "source"
    assert sorted(str(path.relative_to(source)).replace("\\", "/") for path in source.rglob("*") if path.is_file()) == [
        "autonomous/keep.py", "interface/keep.py", "launchers/keep.py", "pyproject.toml",
    ]
    assert (source / "pyproject.toml").read_bytes() == (project / "pyproject.toml").read_bytes()


@pytest.mark.parametrize("kind", ["existing-workspace", "parent-file", "missing-source"])
def test_workspace_refuses_existing_or_incomplete_paths(tmp_path, monkeypatch, kind):
    """Fail on unsafe workspace parents or incomplete source, retaining existing user files."""
    root = tmp_path / "seats"
    root.mkdir()
    workspace = root / "team-a" / "member" / ("a" * 32)
    if kind == "existing-workspace":
        workspace.mkdir(parents=True)
        (workspace / "keep.txt").write_text("keep", encoding="utf-8")
    elif kind == "parent-file":
        (root / "team-a").write_text("keep", encoding="utf-8")
    monkeypatch.setenv("JWST_SEAT_RUN_ROOT", str(root))
    client = SeatClient()
    client.make_shared = Mock()
    with pytest.raises(SeatError):
        client.prepare_workspace(tmp_path / "missing-project", seat="team-a", owner="member", run_id="a" * 32)
    if kind == "existing-workspace":
        assert (workspace / "keep.txt").read_text() == "keep"
        client.make_shared.assert_not_called()
    elif kind == "parent-file":
        assert (root / "team-a").read_text() == "keep"
        client.make_shared.assert_not_called()


@pytest.mark.parametrize("directory,mode", [(True, 0o2770), (False, 0o660)])
def test_shared_permissions_keep_service_group_and_modes(monkeypatch, directory, mode):
    """Exercise the POSIX permission contract with doubles, without changing any real file permissions."""
    path = Mock()
    path.is_dir.return_value = directory
    group = SimpleNamespace(getgrnam=Mock(return_value=SimpleNamespace(gr_gid=123)))
    change_owner = Mock()
    monkeypatch.setenv("JWST_SEAT_SHARED_GROUP", "team-services")
    monkeypatch.setitem(sys.modules, "grp", group)
    # Replace the module's OS dependency, leaving pathlib and the test runner's platform untouched.
    monkeypatch.setattr(seat_client, "os", SimpleNamespace(name="posix", environ=seat_client.os.environ, chown=change_owner))
    SeatClient().make_shared(path)
    group.getgrnam.assert_called_once_with("team-services")
    change_owner.assert_called_once_with(path, -1, 123)
    path.chmod.assert_called_once_with(mode)


@pytest.mark.parametrize("result", [{"message": "准备完成"}, [1, 2], None])
def test_control_response_accepts_fragmented_utf8_and_releases_socket(result):
    """Reassemble byte-sized JSON chunks, including split Unicode characters, before reading the result."""
    response = json.dumps({"status": "success", "result": result}, ensure_ascii=False).encode()
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = False
    stream.recv.side_effect = [response[index:index + 1] for index in range(len(response))] + [b""]
    connect = Mock(return_value=stream)
    actual = SeatClient(connect=connect).call(8766, "scene.info", {"camera": "overview"}, timeout=17)
    assert actual == (result if isinstance(result, dict) else {"value": result})
    connect.assert_called_once_with(("127.0.0.1", 8766), timeout=17)
    stream.sendall.assert_called_once_with(b'{"type": "scene.info", "params": {"camera": "overview"}}')
    stream.settimeout.assert_called_once_with(17)
    stream.__exit__.assert_called_once()


@pytest.mark.parametrize("reply,message", [
    (b"", "returned no data"), (b"[]", "returned an invalid response"),
    (b'{"result":', "returned an invalid response"), (b'\xff', "returned an invalid response"),
    (b'{"status":"error","message":"lease denied"}', "lease denied"),
    (b'{"result":{"status":"error","message":"runtime failed"}}', "runtime failed"),
    (b'{"status":"error","result":{"status":"error","message":"inner"}}', "scene.info failed"),
])
def test_control_errors_keep_messages_and_close_socket(reply, message):
    """Surface empty, invalid and explicit error responses through SeatError after closing the socket."""
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = False
    stream.recv.side_effect = [reply, b""]
    with pytest.raises(SeatError, match=message):
        SeatClient(connect=Mock(return_value=stream)).call(8766, "scene.info")
    stream.__exit__.assert_called_once()


def test_control_timeout_closes_socket_and_preserves_cause():
    """Retain the transport error as the cause while releasing the connected socket."""
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = False
    error = TimeoutError("control timed out")
    stream.recv.side_effect = error
    with pytest.raises(SeatError, match="control timed out") as captured:
        SeatClient(connect=Mock(return_value=stream)).call(8766, "scene.info")
    assert captured.value.__cause__ is error
    stream.__exit__.assert_called_once()
