"""Dashboard HTTP contracts, paired images and service lifecycle tests."""

from autonomous.evaluation.recorder import atomic_json
from interface.dashboard import dashboard_web as api
from interface.dashboard import dashboard_workstation as session
from interface.dashboard.dashboard_flights import FlightTasks
from interface.dashboard.dashboard_web import make_server
from interface.group2.group2_storage import Group2Storage
from tests.helpers import add_pair
from tests.helpers import start
import json
import pytest
import threading
import urllib.error
import urllib.request


def test_http_security_static_assets_downloads_and_pinned_image_pair(manager):
    """Verify real page/download responses, paired bytes and write-request protection."""
    item=start(manager,scene='group1');identity=item['id'];folder=manager.root/identity/'metrics'
    atomic_json(folder/'manifest.json',{'runtime':{'group2_capture':{'output':'capture_HTTP'}}})
    (folder/'telemetry.csv').write_text('step,reward\n1,10\n')
    storage=Group2Storage(manager.root/identity/'group2_capture',retention_root=manager.root,cadence_steps=10)
    storage.begin_episode(episode=1,seed=1,run_id='capture_HTTP');add_pair(storage,0)
    server=make_server(manager,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url='http://127.0.0.1:'+str(server.server_port)
    def get(path):
        """Read one endpoint from this loopback test server."""
        return urllib.request.urlopen(url+path,timeout=3)
    try:
        config=json.load(get('/api/config'));assert config['token']
        page=get('/');assert 'script-src \'self\'' in page.headers['Content-Security-Policy']
        assert b'JWST AUTONOMOUS' in page.read()
        assert 'javascript' in get('/app.js').headers['Content-Type']
        pair=json.load(get(f'/api/runs/{identity}/images'));add_pair(storage,10)
        assert get(pair['rt']).read()==b'RT\x00' and get(pair['pt']).read()==b'PT\x00'
        download=get(f'/api/runs/{identity}/download?scene=group1&file=telemetry.csv');assert b'1,10' in download.read()
        with pytest.raises(urllib.error.HTTPError) as error:get('/../schemas.py')
        assert error.value.code==404
        body=json.dumps({'command':'pause'}).encode();route=url+f'/api/runs/{identity}/control'
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(route,data=body))
        assert error.value.code==403
        request = urllib.request.Request(
            route, data=body, headers={'X-JWST-Token': config['token'], 'Origin': 'https://evil.example'},
        )
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==403
        request=urllib.request.Request(route,data=body,headers={'X-JWST-Token':config['token']})
        assert urllib.request.urlopen(request).status==200
    finally:
        server.shutdown();server.server_close();thread.join(2);storage.close()


def test_linux_connection_owner_and_owner_only_http(tmp_path, monkeypatch):
    """Check Linux owner-table parsing and deny HTTP requests from a different connection owner."""
    table = tmp_path / "tcp"
    table.write_text("  sl local_address rem_address st tx tr re uid\n"
                     "  1: 0100007F:C350 0100007F:D431 01 0:0 0:0 0 42 0 0\n")
    assert session.connection_uid(("127.0.0.1", 50000), ("127.0.0.1", 54321), table) == 42
    assert session.connection_uid(("127.0.0.1", 50001), ("127.0.0.1", 54321), table) is None
    monkeypatch.setattr(api, "connection_uid", lambda *_: 43)
    server = api.make_server(FlightTasks(tmp_path / "runs"), port=0, owner_uid=42)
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


# ---- HTTP fixtures and protocol boundaries -----------------------------------------------------

@pytest.fixture
def http_server(manager):
    """Serve a local test manager and always stop its HTTP thread and listening socket."""
    server = make_server(manager, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def http_request(server, method, path, *, payload=b"", headers=None):
    """Return status, headers and body from one fully closed loopback HTTP connection."""
    import http.client
    from types import SimpleNamespace

    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        connection.request(method, path, body=payload, headers=headers or {})
        response = connection.getresponse()
        return SimpleNamespace(status=response.status, headers=dict(response.getheaders()), body=response.read())
    finally:
        connection.close()


def test_http_maneuvers_follow_live_phase_and_preserve_lifecycle(http_server, manager):
    """Send actual HTTP commands twice; unavailable phase requests cannot become deferred actions."""
    item = start(manager, scene="group1")
    folder = manager.root / item["id"] / "metrics"
    control_path = folder / "control.json"
    atomic_json(control_path, {"command": "resume"})
    route = f'/api/runs/{item["id"]}/control'
    config = json.loads(http_request(http_server, "GET", "/api/config").body)
    headers = {"X-JWST-Token": config["token"], "Content-Type": "application/json"}
    for abort_id in (0, 1):
        for phase, command, code in (
            ("inspect", "hover", 200), ("hover", "hover", 400), ("hover", "continue_inspection", 200),
            ("hover", "abort", 200), ("inspect", "continue_inspection", 400),
            ("inspect", "abort", 200), ("abort", "abort", 400), ("abort", "hover", 400),
            ("outer_orbit", "return_to_inspect", 200), ("return", "abort", 400), ("return", "hover", 400),
        ):
            atomic_json(folder / "status.json", {
                "state": "running", "latest": {"phase": phase, "episode_id": 1, "abort_id": abort_id},
            })
            before = control_path.read_bytes()
            response = http_request(http_server, "POST", route,
                                    payload=json.dumps({"command": command}).encode(), headers=headers)
            assert response.status == code, response.body
            if code == 200:
                saved = json.loads(control_path.read_text())
                assert saved["command"] == "resume" and saved["flight_request"]["command"] == command
            else:
                assert control_path.read_bytes() == before


@pytest.mark.parametrize("method,error_type,status", [
    ("GET", ValueError, 400), ("GET", KeyError, 400), ("GET", PermissionError, 403),
    ("GET", FileNotFoundError, 404), ("GET", RuntimeError, 500),
    ("POST", ValueError, 400), ("POST", KeyError, 400), ("POST", PermissionError, 403),
    ("POST", FileNotFoundError, 404), ("POST", RuntimeError, 409),
])
def test_route_errors_preserve_http_status_and_partial_run_id(
    http_server, manager, monkeypatch, method, error_type, status,
):
    """Keep validation/not-found errors distinct from read failures and partially created flights."""
    error = error_type("injected route failure")
    error.run_id = "partial_flight"

    def reject_request(*_):
        """Inject a backend failure after HTTP validation has succeeded."""
        raise error

    monkeypatch.setattr(manager, "get" if method == "GET" else "start", reject_request)
    config = json.loads(http_request(http_server, "GET", "/api/config").body)
    path = "/api/runs/example" if method == "GET" else "/api/runs"
    response = http_request(
        http_server, method, path, payload=b"{}", headers={"X-JWST-Token": config["token"]},
    )
    expected = {"error": str(error)}
    if method == "POST" and status == 409:
        expected["run_id"] = "partial_flight"
    assert response.status == status
    assert json.loads(response.body) == expected
    assert int(response.headers["Content-Length"]) == len(response.body)
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("payload,content_length,path", [
    (b"", "0", "/api/runs"), (b"{}", "65537", "/api/runs"), (b"{", "1", "/api/runs"),
    (b"{}", "2", "/api/runs/example/control"),
])
def test_invalid_write_body_is_rejected_before_flight_dispatch(
    http_server, manager, monkeypatch, payload, content_length, path,
):
    """Reject empty/oversized/malformed JSON and missing commands without calling flight methods."""
    calls = []
    monkeypatch.setattr(manager, "start", lambda body: calls.append(body))
    monkeypatch.setattr(manager, "control", lambda *args: calls.append(args))
    config = json.loads(http_request(http_server, "GET", "/api/config").body)
    response = http_request(
        http_server, "POST", path, payload=payload,
        headers={"X-JWST-Token": config["token"], "Content-Length": content_length},
    )
    assert response.status == 400
    assert calls == []


def test_loopback_host_and_existing_route_shapes(http_server, manager, monkeypatch):
    """Reject a foreign Host and preserve the existing exact creation route and telemetry query parsing."""
    response = http_request(http_server, "GET", "/api/config", headers={"Host": "foreign.example"})
    assert response.status == 403
    config = json.loads(http_request(http_server, "GET", "/api/config").body)
    response = http_request(
        http_server, "POST", "/api/runs?extra=1", payload=b"{}", headers={"X-JWST-Token": config["token"]},
    )
    assert response.status == 404
    calls = []

    def record_query(run_id, scene, cursor, *, episode):
        """Capture the values forwarded to the telemetry reader."""
        calls.append((run_id, scene, cursor, episode))
        return {"rows": [], "cursor": cursor}

    monkeypatch.setattr(manager, "telemetry", record_query)
    response = http_request(http_server, "GET", "/api/runs/example/telemetry?scene=group1&cursor=12&episode=3")
    assert response.status == 200
    assert calls == [("example", "group1", 12, 3)]


def test_pinned_pairs_expire_together_and_cannot_be_requested_as_another_run(http_server, manager, monkeypatch):
    """Keep each RT/PT pair stable while newer captures arrive; expire the oldest of nine manifests."""
    state = {"step": 0}

    def current_pair(_):
        """Provide distinguishable immutable image bytes for each control step."""
        step = state["step"]
        return {
            "record": {"episode_id": 1, "control_step": step},
            "rgb_bytes": {"realtime_rgb": f"RT {step}".encode(), "pathtraced_rgb": f"PT {step}".encode()},
        }

    monkeypatch.setattr(manager, "latest_pair", current_pair)
    manifests = []
    for step in range(9):
        state["step"] = step
        manifests.append(json.loads(http_request(http_server, "GET", "/api/runs/example/images").body))
    for renderer in ("rt", "pt"):
        assert http_request(http_server, "GET", manifests[0][renderer]).status == 404
        response = http_request(http_server, "GET", manifests[1][renderer])
        assert response.status == 200
        assert response.body == f"{renderer.upper()} 1".encode()
        foreign_url = manifests[1][renderer].replace("/runs/example/", "/runs/other/")
        assert http_request(http_server, "GET", foreign_url).status == 404


def test_download_streams_beyond_one_chunk_without_changing_bytes(http_server, manager, monkeypatch, tmp_path):
    """Return an artifact larger than 64 KiB with exact length, filename and contents."""
    content = bytes(range(256)) * 513
    artifact = tmp_path / "telemetry.csv"
    artifact.write_bytes(content)
    monkeypatch.setattr(manager, "artifact_path", lambda *_: artifact)
    response = http_request(http_server, "GET", "/api/runs/example/download?scene=group1&file=telemetry.csv")
    assert response.status == 200
    assert response.body == content
    assert int(response.headers["Content-Length"]) == len(content)
    assert response.headers["Content-Disposition"] == 'attachment; filename="group1-telemetry.csv"'


# ---- Startup, signals and ready-file ownership --------------------------------------------------

@pytest.mark.parametrize("failure", ["ready", "signal", "serve", "interrupt", "normal", "replaced_ready"])
def test_service_lifecycle_closes_resources_and_only_removes_its_ready_file(tmp_path, monkeypatch, failure):
    """Release the socket/polling event and restore installed signals even when startup fails partway."""
    from types import SimpleNamespace

    ready = tmp_path / "ready.json"
    stopping = threading.Event()
    threads = []
    installed = {}
    restored = []
    server_state = {"closed": False, "served": False}

    class FakeServer:
        """Exercise lifecycle cleanup without launching a scheduler or a listening socket."""

        server_port = 54321

        def serve_forever(self):
            """Simulate normal serving, an interrupt or a server exception."""
            server_state["served"] = True
            if failure == "replaced_ready":
                session.write_json(ready, {"nonce": "another-service", "port": 55555})
            if failure in {"serve", "interrupt"}:
                raise KeyboardInterrupt() if failure == "interrupt" else RuntimeError("serve failed")

        def shutdown(self):
            """Provide the callback used by signal-triggered shutdown threads."""
            pass

        def server_close(self):
            """Record listening-socket cleanup."""
            server_state["closed"] = True

    class FakeThread:
        """Record background targets without executing the polling loop in this test."""

        def __init__(self, *, target, daemon):
            """Remember the thread's target for lifecycle assertions."""
            self.target = target
            assert daemon

        def start(self):
            """Record that the service started its background task."""
            threads.append(self.target)

    def register_signal(sig, handler):
        """Fail the second installation if requested; distinguish installs from restoration."""
        if isinstance(handler, str):
            restored.append(sig)
            assert handler == f"previous-{sig}"
            return
        if failure == "signal" and sig == api.signal.SIGINT:
            raise RuntimeError("signal failed")
        installed[sig] = handler
        return f"previous-{sig}"

    def fail_ready_write(*_):
        """Fail before the service has announced readiness."""
        raise OSError("ready failed")

    server = FakeServer()
    monkeypatch.setattr(api, "FlightTasks", lambda _: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(api, "make_server", lambda *args, **kwargs: server)
    monkeypatch.setattr(api.threading, "Event", lambda: stopping)
    monkeypatch.setattr(api.threading, "Thread", FakeThread)
    monkeypatch.setattr(api.signal, "signal", register_signal)
    if failure == "ready":
        monkeypatch.setattr(api, "write_json", fail_ready_write)
    if failure in {"ready", "signal", "serve"}:
        with pytest.raises((OSError, RuntimeError), match=failure):
            api.run_server(tmp_path, identity={"nonce": "own-service"}, ready_path=ready)
    else:
        api.run_server(tmp_path, identity={"nonce": "own-service"}, ready_path=ready)
    assert server_state["closed"]
    assert stopping.is_set()
    assert len(threads) == 1
    assert restored == list(installed)
    assert server_state["served"] == (failure not in {"ready", "signal"})
    if failure == "replaced_ready":
        assert session.read_json(ready)["nonce"] == "another-service"
    else:
        assert not ready.exists()
    if installed:
        installed[api.signal.SIGTERM](api.signal.SIGTERM, None)
        assert threads[-1] == server.shutdown
