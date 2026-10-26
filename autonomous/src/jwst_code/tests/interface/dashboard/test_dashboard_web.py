"""Dashboard HTTP contracts, paired images and service lifecycle tests."""

from autonomous.evaluation.artifact_io import atomic_json
from interface.dashboard import dashboard_web as api
from interface.dashboard import dashboard_workstation as session
from interface.flight_tasks import FlightTasks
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
    item=start(manager,scene='group1');identity=item['id'];folder=manager.storage.directory(identity, 'flight')/'metrics'
    atomic_json(folder/'manifest.json',{'runtime':{'group2_capture':{'output':'capture_HTTP'}}})
    (folder/'telemetry.csv').write_text('step,reward\n1,10\n')
    # This fixture deliberately exercises old saved RGB pairs; current deliveries are checked below.
    images = manager.root / 'group2/auto_capture' / identity
    storage=Group2Storage(images,retention_root=images.parent,cadence_steps=10)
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


@pytest.mark.parametrize('enabled', [None, False, True])
def test_bc_playback_http_forwards_current_u2_choice(http_server, monkeypatch, enabled):
    calls = []
    monkeypatch.setattr(api.LearningTasks, 'playback',
                        lambda self, path, **options: calls.append((path, options)) or {'id': 'fixture'})
    url = f'http://127.0.0.1:{http_server.server_port}'
    with urllib.request.urlopen(url + '/api/config', timeout=3) as response:
        token = json.load(response)['token']
    body = {'path': '/fixture/model'}
    if enabled is not None:
        body['u2_handoff'] = enabled
    request = urllib.request.Request(url + '/api/learning/playback', data=json.dumps(body).encode(),
                                     headers={'X-JWST-Token': token})
    with urllib.request.urlopen(request, timeout=3) as response:
        assert response.status == 201
    assert calls == [('/fixture/model', {'u2_handoff': enabled is True})]


def test_live_flight_http_forwards_policy_seed_and_steps_and_rejects_other_fields(http_server, monkeypatch):
    calls = []
    monkeypatch.setattr(api.LearningTasks, 'playback',
                        lambda self, path, **options: calls.append((path, options)) or {'id': 'fixture'})
    url = f'http://127.0.0.1:{http_server.server_port}'
    with urllib.request.urlopen(url + '/api/config', timeout=3) as response:
        token = json.load(response)['token']

    def post(body):
        request = urllib.request.Request(url + '/api/learning/playback', data=json.dumps(body).encode(),
                                         headers={'X-JWST-Token': token})
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.status

    assert post({'path': '/m', 'policy': 'teacher', 'seed': 20760964, 'steps': 12000, 'u2_handoff': True,
                 'region_history': True}) == 201
    assert calls == [('/m', {'u2_handoff': True, 'policy': 'teacher', 'seed': 20760964, 'steps': 12000,
                             'region_history': True})]
    # A component flight names its mode and regions; the 95% target is fixed by the shared Live config.
    assert post({'path': '/m', 'inspection_mode': 'segment_total_nbv', 'segment_regions': ['mirror']}) == 201
    assert calls[-1] == ('/m', {'u2_handoff': False, 'inspection_mode': 'segment_total_nbv',
                                'segment_regions': ['mirror']})
    for body in ({'path': '/m', 'episodes': 2}, {'policy': 'bc'}, {'path': '/m', 'segment_coverage_target': .9}):
        with pytest.raises(urllib.error.HTTPError) as error:
            post(body)
        assert error.value.code == 400
    assert len(calls) == 2


def test_validation_traces_route_reads_on_request_and_maps_errors(http_server, monkeypatch):
    calls = []

    def traces(self, task_id, *, batch='final'):
        calls.append((task_id, batch))
        if task_id == 'missing':
            raise FileNotFoundError('Learning job not found')
        if batch == 'bad':
            raise ValueError('Validation batch must be final or a development candidate index')
        return {'available': False, 'reason': 'fixture'}

    monkeypatch.setattr(api.LearningTasks, 'validation_traces', traces)
    url = f'http://127.0.0.1:{http_server.server_port}/api/learning'
    with urllib.request.urlopen(url + '/k:20261019_1056_bc_validate_7794/validation-traces', timeout=3) as response:
        assert json.load(response) == {'available': False, 'reason': 'fixture'}
    with urllib.request.urlopen(url + '/k:20261019_1056_bc_validate_7794/validation-traces?batch=2', timeout=3):
        pass
    assert calls == [('k:20261019_1056_bc_validate_7794', 'final'), ('k:20261019_1056_bc_validate_7794', '2')]
    for path, code in (('/missing/validation-traces', 404), ('/k:x/validation-traces?batch=bad', 400)):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url + path, timeout=3)
        assert error.value.code == code


def test_learning_recovery_and_compatibility_routes_keep_shared_ownership_checks(http_server, monkeypatch):
    """New UI actions use the same authenticated manager, without accepting stage/backend overrides."""
    calls = []
    monkeypatch.setattr(api.LearningTasks, 'recovery',
                        lambda self, identity, **options: calls.append(('recovery', identity, options)) or
                        {'available': True, 'verified': True, 'training': [{'saved_epoch': 3}]})
    monkeypatch.setattr(api.LearningTasks, 'start',
                        lambda self, body: calls.append(('start', body)) or {'id': 'compatibility-fixture'})
    config = json.loads(http_request(http_server, 'GET', '/api/config').body)
    headers = {'X-JWST-Token': config['token'], 'Content-Type': 'application/json'}
    payload = json.dumps({'id': '20261014_1200_bc_train_1234'}).encode()
    assert http_request(http_server, 'POST', '/api/learning/recovery', payload=payload).status == 403
    result = http_request(http_server, 'POST', '/api/learning/recovery', payload=payload, headers=headers)
    assert result.status == 200 and json.loads(result.body)['training'][0]['saved_epoch'] == 3
    assert calls[-1] == ('recovery', '20261014_1200_bc_train_1234', {'verify': True})
    body = {'inputs': {'model': '/owned/model'}, 'settings': {'gpu_slices': 2}}
    result = http_request(http_server, 'POST', '/api/learning/compatibility',
                          payload=json.dumps(body).encode(), headers=headers)
    assert result.status == 201
    assert calls[-1] == ('start', {**body, 'stage': 'validate', 'run_all': False, 'purpose': 'cpu_compatibility'})
    result = http_request(http_server, 'POST', '/api/learning/compatibility',
                          payload=json.dumps({**body, 'stage': 'train'}).encode(), headers=headers)
    assert result.status == 400 and len(calls) == 2
    for purpose in ('region_static', 'region_dynamic'):
        result = http_request(http_server, 'POST', '/api/learning/region-check',
                              payload=json.dumps({**body, 'purpose': purpose}).encode(), headers=headers)
        assert result.status == 201
        assert calls[-1] == ('start', {**body, 'purpose': purpose, 'stage': 'validate', 'run_all': False})
    for invalid in ({**body}, {**body, 'purpose': 'training'}, {**body, 'purpose': 'cpu_compatibility'},
                    {**body, 'purpose': 'region_static', 'stage': 'optimize'}):
        result = http_request(http_server, 'POST', '/api/learning/region-check',
                              payload=json.dumps(invalid).encode(), headers=headers)
        assert result.status == 400
    assert len(calls) == 4


@pytest.mark.parametrize('source', ['legacy', 'custom'])
def test_capture_defaults_keep_pinned_source_or_explicit_custom_root(http_server, tmp_path, monkeypatch, source):
    """The HTTP form shares config migration and still permits an explicit reviewed custom Factory."""
    from interface.runtime_assets import runtime_asset_path
    custom = tmp_path / 'reviewed_factory'
    custom.mkdir()
    requested = '/data/groups/benchmark/source/src/generation' if source == 'legacy' else str(custom)
    monkeypatch.setenv('GROUP2_FACTORY_ROOT', requested)
    response = http_request(http_server, 'GET', '/api/config')
    assert response.status == 200
    actual = json.loads(response.body)['defaults']['capture']['factory_root']
    assert actual == (runtime_asset_path('group2_factory').as_posix() if source == 'legacy' else str(custom))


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
    folder = manager.storage.directory(item["id"], "flight") / "metrics"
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


def test_http_and_cli_share_one_manual_photo_reservation(http_server, manager, monkeypatch, capsys):
    """Both entry points reach the same worker; duplicate clicks create no job or second request."""
    from interface.flight_control import FlightControl
    from interface import cli_runtime

    item = start(manager, scene="group1", stream=True)
    folder = manager.storage.directory(item["id"], "flight") / "metrics"
    atomic_json(folder / "status.json", {"state": "running", "latest": {"phase": "inspect", "episode_id": 1}})
    control = FlightControl(folder)
    try:
        control.publish_capture(force=True, available=True, state="running", episode_id=1)
        config = json.loads(http_request(http_server, "GET", "/api/config").body)
        headers = {"X-JWST-Token": config["token"]}
        route = f'/api/runs/{item["id"]}/control'
        response = http_request(http_server, "POST", route, payload=b'{"command":"take_photo"}', headers=headers)
        assert response.status == 200, response.body
        assert json.loads(response.body)["children"][0]["status"]["capture"]["busy"]
        first = control.consume_photo_request(1)
        response = http_request(http_server, "POST", route, payload=b'{"command":"take_photo"}', headers=headers)
        assert response.status == 400
        control.finish_photo(error="test render unavailable")
        monkeypatch.setattr(cli_runtime, "FlightTasks", lambda *args, **kwargs: manager)
        before = len(manager.calls)
        assert cli_runtime.execute_cli(["--command", "take_photo", "--run-id", item["id"]]) == 0
        assert control.consume_photo_request(1)["id"] != first["id"]
        assert len(manager.calls) == before
        capsys.readouterr()
    finally:
        control.close()


def test_http_forwards_operator_values_and_restart_configuration(http_server, manager, monkeypatch):
    """The browser must deliver vectors/configuration, not only the command name, to the shared backend."""
    calls = []
    def record(run_id, command, **values):
        calls.append((run_id, command, values))
        return {"id": run_id}
    monkeypatch.setattr(manager, "control", record)
    token = json.loads(http_request(http_server, "GET", "/api/config").body)["token"]
    for command, values in (("manual_input", {"move": [1, 0, 0], "duration_s": .4}),
                            ("start", {"config": {"episodes": 2}})):
        response = http_request(http_server, "POST", "/api/runs/current/control",
                                payload=json.dumps({"command": command, **values}).encode(),
                                headers={"X-JWST-Token": token})
        assert response.status == 200, response.body
        assert calls[-1] == ("current", command, values)


@pytest.mark.parametrize("identity_shape", ["current", "legacy"])
def test_manual_photos_preview_after_stop_and_same_step_pairs_have_distinct_urls(http_server, manager, identity_shape):
    from interface.group2.manual_capture import ManualCaptureStorage
    from tests.interface.group2.test_manual_capture import save_photo

    item = start(manager, scene="group1", stream=True)
    root = manager.storage.directory(item["id"], "flight")
    (root / 'auto_capture').mkdir()  # Retain historical identity compatibility without inventing camera labels.
    storage = ManualCaptureStorage(root / 'manual_capture')
    capture_id = "capture_" + item["id"]
    atomic_json(root / "metrics/manifest.json", {"runtime": {"group2_capture": {"output": capture_id}}})
    identity = ({"run_id": capture_id} if identity_shape == "current" else
                {"flight_context": {"run_id": item["children"][0]["id"]}})
    first = save_photo(storage, **identity)
    route = f'/api/runs/{item["id"]}/images'
    response = http_request(http_server, "GET", route)
    assert response.status == 200, response.body
    pair1 = json.loads(response.body)
    second = save_photo(storage, **identity)
    storage.close()
    atomic_json(root / "metrics/status.json", {"state": "completed", "latest": None})
    pair2 = json.loads(http_request(http_server, "GET", route).body)
    assert pair1["record"]["capture_id"] == first["capture_id"]
    assert pair2["record"]["capture_id"] == second["capture_id"]
    assert pair1["rt"] != pair2["rt"]
    assert http_request(http_server, "GET", pair1["rt"]).body.startswith(b"\x89PNG")
    assert http_request(http_server, "GET", pair2["pt"]).body.startswith(b"\x89PNG")
    if identity_shape == "current":
        save_photo(storage, run_id="different_capture", flight_context={"run_id": item["children"][0]["id"]})
        assert "record" not in json.loads(http_request(http_server, "GET", route).body)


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


@pytest.mark.parametrize('option,primary', [('optionA', 'optionA'), ('optionB', 'optionB'), ('both', 'optionA')])
def test_http_discovers_selected_options_and_downloads_with_one_episode(http_server, manager, option, primary):
    """Native-style saved camera evidence flows through the real API and its download whitelist."""
    from urllib.parse import urlencode
    from tests.interface.group2.test_option_storage import publish

    item = start(manager, scene='group1', capture={'option': option})
    run_id = item['id']
    root = manager.storage.capture_root(run_id, option=option)
    storage = Group2Storage(root, retention_root=root.parent, cadence_steps=10, delivery_option=option)
    try:
        storage.begin_episode(episode=1, seed=42, run_id='capture_a')
        publish(storage)
        response = http_request(http_server, 'GET', f'/api/runs/{run_id}/archives')
        assert response.status == 200
        data = json.loads(response.body)
        assert len(data['episodes']) == 1 and data['episodes'][0]['option'] == primary
        expected_options = {'optionA', 'optionB'} if option == 'both' else {primary}
        assert {package['option'] for package in data['capture_packages']} == expected_options
        assert {path.name for path in (manager.root / 'group2').iterdir()} == expected_options
        names = set()
        for package in data['capture_packages']:
            for delivery in package['deliveries']:
                for file in delivery['available_files']:
                    route = f'/api/runs/{run_id}/download?' + urlencode({'scene': 'group1', 'file': file['artifact']})
                    response = http_request(http_server, 'GET', route)
                    assert response.status == 200
                    assert response.headers['Content-Disposition'] == f'attachment; filename="group1-{file["name"]}"'
                    assert response.body
                    names.add(file['name'])
        expected_files = {'manifest.json', 'calibration.json'}
        if option != 'optionB':
            expected_files.update({'frames.csv', 'labels.csv'})
        if option != 'optionA':
            expected_files.add('pairs.csv')
        assert names == expected_files
        response = http_request(http_server, 'GET', f'/api/runs/{run_id}/download?' +
                                urlencode({'scene': 'group1', 'file': '../manifest.json'}))
        assert response.status == 400
    finally:
        storage.close()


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
