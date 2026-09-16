"""Tests corresponding to interface/dashboard/dashboard_flights.py."""

from autonomous.evaluation.recorder import atomic_json
from interface.dashboard.dashboard_config import defaults
from interface.dashboard.dashboard_flights import FlightControl
from interface.dashboard.dashboard_flights import FlightTasks
from interface.dashboard.dashboard_web import make_server
from interface.group2.group2_storage import Group2Storage
from pathlib import Path
from tests.helpers import add_pair
from tests.helpers import recorder
from tests.helpers import row
from tests.helpers import start
from types import SimpleNamespace
import csv
import json
import pytest
import signal
import subprocess
import threading
import urllib.error
import urllib.request


@pytest.mark.parametrize("phase,allowed", [
    ("approach", ()), ("hold", ()), ("inspect", ("abort", "hover")), ("abort", ()),
    ("outer_orbit", ("return_to_inspect",)), ("return", ()), ("hover", ("abort", "continue_inspection")),
])
def test_maneuver_commands_are_phase_scoped_and_consumed_once(tmp_path, phase, allowed):
    """Never queue an unavailable maneuver; accepted requests bind to this episode and retreat."""
    atomic_json(tmp_path / "status.json", {
        "state": "running", "latest": {"phase": phase, "episode_id": 3, "abort_id": 2},
    })
    control = FlightControl(tmp_path)
    try:
        for command in ("abort", "return_to_inspect", "hover", "continue_inspection"):
            if command not in allowed:
                with pytest.raises(ValueError, match="unavailable"):
                    FlightControl.request(tmp_path, command)
                continue
            FlightControl.request(tmp_path, command)
            request = control.consume_flight_request()
            assert request["command"] == command and request["episode_id"] == 3 and request["abort_id"] == 2
            assert control.consume_flight_request() is None
            assert control.command() == "resume"
        FlightControl.request(tmp_path, "pause")
        assert control.consume_flight_request() is None
        if allowed:
            with pytest.raises(ValueError, match="unavailable"):
                FlightControl.request(tmp_path, allowed[0])
    finally:
        control.close()


@pytest.mark.parametrize("state", ["completed", "stopped", "failed", "paused", "queued"])
def test_maneuver_is_rejected_after_flight_or_while_not_running(tmp_path, state):
    """An old INSPECT snapshot cannot enable commands on an inactive run."""
    atomic_json(tmp_path / "status.json", {"state": state, "latest": {"phase": "inspect", "episode_id": 1}})
    with pytest.raises(ValueError, match="unavailable"):
        FlightControl.request(tmp_path, "abort")


def test_single_scene_uses_existing_launcher_and_managed_storage(manager):
    """Verify single scene uses existing launcher and managed storage."""
    item=start(manager)
    calls=[c for c in manager.calls if c[0][0]=='sbatch'];assert len(calls)==1
    a=calls[0][1]['env']
    assert a['GROUP2_STORAGE_ROOT']==str(manager.root/item['id']/'group2_capture')
    assert a['GROUP2_RETENTION_ROOT']==str(manager.root)
    assert a['SCENE_SOURCE']=='group1'
    assert json.loads(Path(a['RUN_CONFIG']).read_text())['scene']=='group1'
    with pytest.raises(ValueError,match='current run'):start(manager)
    run_id=item['id'];manager.control(run_id,'pause')
    assert all(json.loads((manager.backend.output_folder(manager.root/run_id,c)/'control.json').read_text())['command']=='pause' for c in item['children'])
    manager.control(run_id,'stop')
    cancellations=[c[0] for c in manager.calls if c[0][0]=='scancel']
    assert all('--state=PENDING' in c for c in cancellations)
    manager.poll()
    assert all(c['state']=='interrupted' for c in manager.get(run_id)['children'])

def test_nbv_values_are_saved_in_the_worker_run_config(manager):
    """Verify nbv values are saved in the worker run config."""
    values={'coverage_half_angle_deg':55,'nbv_travel_weight':.075,'nbv_goal_tolerance_deg':3.5}
    item=start(manager,mission=values)
    call=next(c for c in manager.calls if c[0][0]=='sbatch')
    saved=json.loads(Path(call[1]['env']['RUN_CONFIG']).read_text())
    assert {key:saved['mission'][key] for key in values}==values
    assert {key:manager.get(item['id'])['config']['mission'][key] for key in values}==values

def test_restart_reads_old_comparison_without_submitting_another_scene(manager):
    """Verify restart reads old comparison without submitting another scene."""
    item=start(manager,scene='simple')
    saved=manager.root/item['id']/'comparison.json'
    item['config'].update(scene='both',parallel=False)
    item['children'].append({'id':item['id']+'_group1','scene':'group1','state':'waiting','job_id':None})
    atomic_json(saved,item)
    replacement=FlightTasks(manager.root,execute=manager.execute)
    replacement.capabilities=manager.capabilities
    replacement.poll()
    assert [c['state'] for c in replacement.get(item['id'])['children']]==['interrupted','waiting']
    assert sum(c[0][0]=='sbatch' for c in manager.calls)==1

def test_removed_combined_scene_is_rejected_before_submission(manager):
    """Verify removed combined scene is rejected before submission."""
    with pytest.raises(ValueError,match='Choose one scene'):
        manager.start({'scene':'both','stream':False})
    assert not manager.calls and not manager.list()

@pytest.mark.parametrize('scene',['simple','group1'])
def test_headless_scene_selection_submits_exact_step_configs_without_capture(manager,scene):
    """Verify headless scene selection submits exact step configs without capture."""
    item=manager.start({'scene':scene,'stream':False,'episode_length_steps':17})
    calls=[c for c in manager.calls if c[0][0]=='sbatch']
    assert len(calls)==1
    assert {c['scene'] for c in item['children']}=={scene}
    assert all(c['state']=='queued' for c in item['children'])
    for argv,kwargs in calls:
        assert argv[-1].endswith('run_batch.sbatch') and '--partition=batch' in argv
        assert '--time=60' in argv
        config=json.loads(Path(kwargs['env']['RUN_CONFIG']).read_text())
        assert config['episode_length_steps']==17 and 'duration_minutes' not in config
        assert config['capture']['enabled'] is False and config['display_speed']==4

def test_streamed_run_uses_callers_team_seat_without_submitting_second_isaac(manager, monkeypatch):
    """Verify streamed run uses callers team seat without submitting second isaac."""
    monkeypatch.setenv('SLURM_JOB_ID', 'cpu_api')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'cpu')
    monkeypatch.setenv('SBATCH_GRES', 'none')
    monkeypatch.setenv('GPU_SHARDS', '8')
    item = start(manager, scene='simple', stream=True)
    assert not any(c[0][0] == 'sbatch' for c in manager.calls)
    child = item['children'][0]
    assert child['backend']=='seat' and child['seat']=='team-a'
    assert (child['stream_host'],child['signal_port'],child['media_port'])==('100.64.0.10',49107,48005)
    start_call=next(c for c in manager.seat_double.calls if c[0]=='start')[1]
    assert start_call['specification']['seat']=='team-a'
    assert start_call['runtime_path'].name=='seat_task.py'
    folder=Path(child['output_dir'])
    atomic_json(folder/'status.json',{'state':'completed','saved_rows':1,'latest':None,'summaries':[]})
    atomic_json(folder/'seat_runtime.json',{'state':'completed','seat':'team-a'})
    manager.poll()
    assert ('release','team-a') in manager.seat_double.calls
    assert manager.get(item['id'])['children'][0]['seat_released'] is True

def test_streamed_capture_is_forwarded_to_worker_for_real_frame_validation(manager):
    """Verify streamed capture is forwarded to worker for real frame validation."""
    config=defaults();config['capture']['factory_root']=str(manager.root)
    item=manager.start(config)
    child=item['children'][0]
    saved=json.loads((Path(child['output_dir'])/'config.json').read_text())
    assert saved['capture']['enabled'] is True
    assert child['manifest'] is None  # A lease is not a rendered-frame acknowledgement.

def test_seat_artifact_download_uses_actual_output_and_rejects_traversal(manager):
    """Verify seat artifact download uses actual output and rejects traversal."""
    item=start(manager,scene='simple',stream=True)
    identity=item['id'];folder=Path(item['children'][0]['output_dir'])
    contents=b'step,reward\n1,7\n'
    (folder/'telemetry.csv').write_bytes(contents)
    server=make_server(manager,port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}/api/runs/{identity}/download?scene=simple&file='
    try:
        with urllib.request.urlopen(url+'telemetry.csv',timeout=3) as response:
            assert response.read()==contents
        for name in ('../config.json','config.json'):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url+name,timeout=3)
            assert error.value.code==400
    finally:
        server.shutdown();server.server_close();thread.join(2)

@pytest.mark.parametrize('worker_status', [None, 'running', 'paused'])
def test_cancelled_legacy_streamed_job_does_not_block_new_run(manager, worker_status):
    """Verify cancelled legacy streamed job does not block new run."""
    item = start(manager, scene='simple')
    child = item['children'][0]
    child.pop('backend')  # Persisted before team-seat support was introduced.
    child.pop('result_layout')  # Older runs stored results under the scene name.
    child['state'] = 'running'
    item['config']['stream'] = True
    directory = manager.root/item['id']
    folder = directory/'simple'
    folder.mkdir()
    atomic_json(directory/'comparison.json', item)
    telemetry = b'{"step":1}\n'
    (folder/'telemetry.jsonl').write_bytes(telemetry)
    if worker_status:
        atomic_json(folder/'status.json', {'state': worker_status, 'saved_rows': 1,
                    'latest': {'step': 1}, 'summaries': []})
    execute = manager.execute
    def cancelled(argv, **kwargs):
        """Simulate a cancelled legacy Slurm job while preserving the other command responses."""
        if argv[0] == 'sacct':
            return SimpleNamespace(stdout=child['job_id']+'|CANCELLED by 1019|\n')
        return execute(argv, **kwargs)
    manager.execute = cancelled

    manager.poll()
    ended = manager.get(item['id'])['children'][0]
    assert ended['state'] == ('interrupted' if worker_status else 'cancelled')
    assert ended['slurm_state'] == 'CANCELLED'
    assert ended['status']['state'] in {'interrupted', 'cancelled'}
    assert (folder/'telemetry.jsonl').read_bytes() == telemetry
    assert not manager.seat_double.calls
    assert start(manager, scene='simple')['id'] != item['id']

def test_stop_queued_seat_run_stays_cancelled_without_a_lease(manager, monkeypatch):
    """Verify stop queued seat run stays cancelled without a lease."""
    manager.seat_double.checkout = lambda: {
        'ok': False, 'queued': True, 'detail': 'The caller team seat is busy'
    }
    item = start(manager, scene='simple', stream=True)
    child = item['children'][0]
    assert child['state'] == 'queued' and child['signal_port'] is None

    manager.control(item['id'], 'stop')
    manager.poll()

    child = manager.get(item['id'])['children'][0]
    assert child['state'] == 'cancelled' and child['seat_released'] is True
    assert not any(call[0] == 'release' for call in manager.seat_double.calls)

def test_stop_running_worker_is_cooperative_even_when_scheduler_cache_is_queued(manager):
    """Verify stop running worker is cooperative even when scheduler cache is queued."""
    item=start(manager,scene='simple');folder=manager.root/item['id']/'metrics'
    atomic_json(folder/'status.json',{'state':'running','saved_rows':4,'latest':None,'summaries':[]})
    manager.control(item['id'],'stop')
    assert not any(c[0][0]=='scancel' for c in manager.calls)
    assert json.loads((folder/'control.json').read_text())['command']=='stop'

def test_submission_timeout_blocks_blind_duplicate_start(manager):
    """Verify submission timeout blocks blind duplicate start."""
    def failure(*a,**kw):
        """Simulate a scheduler timeout with an unknown submission outcome."""
        raise subprocess.TimeoutExpired('sbatch',20)
    manager.execute=failure
    with pytest.raises(subprocess.TimeoutExpired):start(manager)
    assert manager.list()[0]['children'][0]['state']=='submission_unknown'
    with pytest.raises(ValueError,match='current run'):start(manager)

def test_scheduler_clamp_warning_and_pending_cancellation_are_preserved(manager):
    """Verify scheduler clamp warning and pending cancellation are preserved."""
    def execute(argv, **kwargs):
        """Return controlled scheduler responses for this scenario."""
        if argv[0] == 'sbatch':
            return SimpleNamespace(stdout='801', stderr='slice request clamped to 4 slices')
        if argv[0] == 'sacct':
            return SimpleNamespace(stdout='801|CANCELLED by 1019|\n')
        return SimpleNamespace(stdout='')
    manager.execute = execute
    item = start(manager, scene='simple')
    assert 'clamped' in item['children'][0]['submission_warning']
    manager.control(item['id'], 'stop')
    manager.poll()
    child = manager.get(item['id'])['children'][0]
    assert child['state'] == child['status']['state'] == 'cancelled'
    assert child['status']['saved_rows'] == 0
    assert child['slurm_state'] == 'CANCELLED'

@pytest.mark.parametrize('state', ['DEADLINE', 'REVOKED'])
def test_terminal_scheduler_states_release_the_comparison(manager, state):
    """Verify terminal scheduler states release the comparison."""
    scheduler = manager.execute
    def execute(argv, **kwargs):
        """Return controlled scheduler responses for this scenario."""
        if argv[0] == 'sacct':
            job_id = argv[argv.index('-j') + 1]
            return SimpleNamespace(stdout=f'{job_id}|{state}|\n')
        return scheduler(argv, **kwargs)
    manager.execute = execute
    item = start(manager, scene='simple')
    manager.poll()
    child = manager.get(item['id'])['children'][0]
    assert child['slurm_state'] == state
    assert child['state'] == child['status']['state'] == 'interrupted'
    # The ended worker must no longer block the next comparison.
    assert start(manager, scene='simple')['id'] != item['id']

def test_incremental_reader_waits_for_complete_line_and_rejects_other_scene(manager):
    """Verify incremental reader waits for complete line and rejects other scene."""
    item=start(manager,scene='simple');p=manager.root/item['id']/'metrics/telemetry.jsonl'
    p.write_bytes(b'{"step":1}\n{"step":2')
    first=manager.telemetry(item['id'],'simple');assert first['rows']==[{'step':1}]
    with p.open('ab') as f:f.write(b'}\n')
    assert manager.telemetry(item['id'],'simple',first['cursor'])['rows']==[{'step':2}]
    with pytest.raises(ValueError):manager.telemetry(item['id'],'group1')
    with pytest.raises(ValueError):manager.get('../elsewhere')


def test_cadence_retention_and_last_pair_survive_shutdown(manager):
    """Verify cadence retention and last pair survive shutdown."""
    item=start(manager,scene='group1');identity=item['id'];folder=manager.root/identity/'metrics'
    atomic_json(folder/'manifest.json',{'runtime':{'group2_capture':{'output':'F:\\run\\capture_A'}}})
    root=manager.root/'images/group1'
    for cadence,keep,episodes in [(1,1,3),(50,2,4),(100,5,6)]:
        storage=Group2Storage(root,cadence_steps=cadence,keep_episodes=keep)
        try:
            for ep in range(1,episodes+1):
                storage.begin_episode(episode=ep,seed=1,run_id='capture_A')
                add_pair(storage,0);add_pair(storage,cadence);storage.end_episode()
            assert len(list((root/f'cadence_{cadence}').glob('episode_*')))==keep
        finally:storage.close()
    inventory=manager.archives(identity)['episodes'];assert len(inventory)==8
    assert all(e['pairs']==2 for e in inventory)
    pair=manager.latest_pair(identity)
    assert pair['record']['episode_id']==6 and pair['record']['control_step']==100
    assert pair['rgb_bytes']['realtime_rgb']==b'RT'+bytes([100])
    # Capture-only mode preserves existing archives and never creates a new set.
    storage=Group2Storage(root,cadence_steps=10,archive_enabled=False,keep_episodes=1)
    storage.begin_episode(episode=7,seed=1,run_id='capture_A');add_pair(storage,0)
    assert manager.latest_pair(identity)['record']['episode_id']==7
    storage.close();assert not (root/'cadence_10').exists()


def test_cooperative_pause_resume_and_stop(tmp_path):
    """Verify cooperative pause resume and stop."""
    paused=threading.Event()
    class Recording:
        state='running'
        def flush(self,*,state):
            """Record the worker state published at a control boundary."""
            self.state=state;paused.set()
    control=FlightControl(tmp_path);rec=Recording();result=[]
    try:
        atomic_json(tmp_path/'control.json',{'command':'pause'})
        thread=threading.Thread(target=lambda:result.append(control.checkpoint(rec)));thread.start()
        assert paused.wait(2) and thread.is_alive() and rec.state=='paused'
        atomic_json(tmp_path/'control.json',{'command':'resume'});thread.join(2)
        assert result==[True] and rec.state=='running'
        control._request_stop_from_signal();assert not control.checkpoint(rec)
    finally:control.close()

def test_history_orders_by_creation_not_poll_file_writes(tmp_path):
    """Verify history orders by creation not poll file writes."""
    from interface.dashboard.dashboard_flights import FlightTasks
    manager=FlightTasks(tmp_path)
    for number in (2,1):
        identity=str(number)*32
        atomic_json(tmp_path/identity/'comparison.json',
                    {'id':identity,'created_at':number,'children':[]})
    assert [r['id'] for r in manager.list()]==['2'*32,'1'*32]

def test_pause_services_display_inside_guard_and_can_stop(tmp_path):
    """Verify pause services display inside guard and can stop."""
    from contextlib import contextmanager
    events=[]
    control=FlightControl(tmp_path)
    class Recording:
        state='running'
        def flush(self, *, state):
            """Record the worker state published at a control boundary."""
            self.state=state
    @contextmanager
    def pause_context():
        """Record the lifetime of the display freeze and restore guard."""
        events.append('freeze')
        def render():
            """Request stop during a paused display update."""
            events.append('render')
            control._request_stop_from_signal()
        try:yield render
        finally:events.append('restore')
    control.pause_context=pause_context
    try:
        atomic_json(tmp_path/'control.json',{'command':'pause'})
        assert not control.checkpoint(Recording())
        assert events==['freeze','render','restore']
    finally:control.close()

@pytest.mark.parametrize('command', ['resume','stop'])
def test_seat_pause_yields_to_kit_until_control_arrives(tmp_path,command):
    """Verify seat pause yields to kit until control arrives."""
    import asyncio
    from contextlib import contextmanager
    from interface.isaac.isaac_camera_display import drive_updates_async
    control=FlightControl(tmp_path);events=[]
    class Recording:
        state='running'
        def flush(self, *, state):
            """Record the worker state published at a control boundary."""
            self.state=state
    rec=Recording()
    @contextmanager
    def frozen():
        """Keep the resident display guard active until the command changes."""
        events.append('freeze')
        try:
            yield lambda: pytest.fail('Seat must not call app.update recursively')
        finally:
            events.append('restore')
    control.pause_context=frozen
    async def next_update():
        """Deliver the command on the next asynchronous Kit update."""
        assert rec.state=='paused' and events==['freeze']
        await asyncio.sleep(0)
        atomic_json(tmp_path/'control.json',{'command':command})
    try:
        atomic_json(tmp_path/'control.json',{'command':'pause'})
        result=asyncio.run(drive_updates_async(control.checkpoint_steps(rec),next_update))
        assert result is (command=='resume')
        assert events==['freeze','restore']
        assert rec.state==('running' if command=='resume' else 'paused')
    finally:
        control.close()

@pytest.mark.parametrize('signal_name', ['SIGINT', 'SIGTERM'])
def test_process_signal_stops_without_web_command_and_keeps_partial_rows(tmp_path, signal_name):
    """Verify process signal stops without web command and keeps partial rows."""
    stop_signal = getattr(signal, signal_name)
    previous_handler = signal.getsignal(stop_signal)
    control = FlightControl(tmp_path)
    rec = recorder(tmp_path)
    try:
        rec.begin_episode()
        rec.append(row(1))
        rec.append(row(2))
        assert not (tmp_path / 'control.json').exists()
        signal.raise_signal(stop_signal)
        assert not control.checkpoint(rec)
        rec.finish(state='stopped')
        status = json.loads((tmp_path / 'status.json').read_text())
        assert status['state'] == 'stopped' and status['saved_rows'] == 2
        with (tmp_path / 'episodes.csv').open(newline='') as stream:
            summary = next(csv.DictReader(stream))
        assert summary['partial'] == 'True' and summary['steps'] == '2'
        assert summary['termination_reason'] == 'manual_stop'
        assert len((tmp_path / 'telemetry.jsonl').read_text().splitlines()) == 2
    finally:
        control.close()
        if not rec.closed:
            rec.finish(state='failed')
    assert signal.getsignal(stop_signal) == previous_handler


def test_seat_release_waits_for_runtime_and_retries_failure(manager, monkeypatch):
    """Keep the lease until Kit finishes, then retry a failed release without restarting the flight."""
    item = start(manager, scene="simple", stream=True)
    run_id = item["id"]
    folder = Path(item["children"][0]["output_dir"])
    atomic_json(folder / "status.json", {"state": "completed"})
    atomic_json(folder / "seat_runtime.json", {"state": "running"})
    manager.poll()
    assert not any(call[0] == "release" for call in manager.seat_double.calls)
    assert manager.get(run_id)["children"][0]["state"] == "completed"

    release_calls = []

    def release(seat):
        """Fail one release attempt before allowing the same lease to be returned."""
        release_calls.append(seat)
        if len(release_calls) == 1:
            raise OSError("temporary broker failure")
        return {"ok": True}

    monkeypatch.setattr(manager.seat_double, "release", release)
    atomic_json(folder / "seat_runtime.json", {"state": "completed"})
    manager._last_poll = 0
    manager.poll()
    failed_release = manager.get(run_id)["children"][0]
    assert failed_release["seat_released"] is False
    assert failed_release["release_error"] == "temporary broker failure"

    manager._last_poll = 0
    manager.poll()
    assert manager.get(run_id)["children"][0]["seat_released"] is True
    manager._last_poll = 0
    manager.poll()
    assert release_calls == ["team-a", "team-a"]
    assert sum(call[0] == "start" for call in manager.seat_double.calls) == 1


@pytest.mark.parametrize("failure_type", [OSError, subprocess.SubprocessError])
def test_queued_seat_failure_becomes_terminal_without_resubmission(manager, monkeypatch, failure_type):
    """A failed retry records the error and stops future acquisition attempts."""
    monkeypatch.setattr(manager.seat_double, "checkout", lambda: {"ok": False, "queued": True})
    item = start(manager, scene="simple", stream=True)
    attempts = []

    def unavailable():
        """Model the broker or its transport failing while a task is waiting."""
        attempts.append("checkout")
        raise failure_type("broker unavailable")

    monkeypatch.setattr(manager.seat_double, "checkout", unavailable)
    manager.poll()
    child = manager.get(item["id"])["children"][0]
    assert child["state"] == "failed" and child["seat_released"] is True
    assert child["error"] == "broker unavailable"
    manager._last_poll = 0
    manager.poll()
    assert attempts == ["checkout"]


@pytest.mark.parametrize("changes, accepted", [
    ({}, True),
    ({"signal_port": 49109, "media_port": 48007}, True),
    ({"run_id": "another-run"}, False),
    ({"job_id": "another-job"}, False),
    ({"signal_port": "49100"}, False),
    ({"signal_port": 49099, "media_port": 47997}, False),
    ({"signal_port": 49110, "media_port": 48008}, False),
    ({"media_port": 47999}, False),
])
def test_stream_metadata_requires_matching_identity_and_valid_port_pair(manager, changes, accepted):
    """Use ports only from this worker and the bounded TCP/UDP allocation pair."""
    item = start(manager, scene="simple")
    child = item["children"][0]
    folder = manager.backend.output_folder(manager.root / item["id"], child)
    stream = {"run_id": child["id"], "job_id": child["job_id"], "signal_port": 49100, "media_port": 47998}
    stream.update(changes)
    atomic_json(folder / "stream.json", stream)
    updated = manager.get(item["id"])["children"][0]
    expected = (stream["signal_port"], stream["media_port"]) if accepted else (49100, 47998)
    assert (updated["signal_port"], updated["media_port"]) == expected


def test_telemetry_episode_boundary_retains_next_record_and_limits_scanned_rows(manager):
    """Episode filtering advances past older rows but leaves the next episode available."""
    item = start(manager, scene="simple")
    path = manager.root / item["id"] / "metrics/telemetry.jsonl"
    rows = [{"episode_id": episode, "step": step} for episode, step in [(1, 1), (2, 1), (2, 2), (3, 1)]]
    lines = [(json.dumps(value) + "\n").encode() for value in rows]
    path.write_bytes(b"".join(lines))

    first = manager.telemetry(item["id"], "simple", cursor=-10, limit=2, episode=2)
    assert first == {"rows": [rows[1]], "cursor": len(lines[0]) + len(lines[1]), "more": True}
    second = manager.telemetry(item["id"], "simple", cursor=first["cursor"], episode=2)
    assert second == {"rows": [rows[2]], "cursor": sum(map(len, lines[:3])), "more": False}
    third = manager.telemetry(item["id"], "simple", cursor=second["cursor"], episode=3)
    assert third == {"rows": [rows[3]], "cursor": path.stat().st_size, "more": False}
    assert manager.telemetry(item["id"], "simple", cursor=99999) == {
        "rows": [], "cursor": path.stat().st_size, "more": False,
    }


def test_worker_completion_is_reconciled_even_if_display_metadata_is_incomplete(manager):
    """An incomplete display manifest cannot prevent recording the worker's terminal state."""
    item = start(manager, scene="simple")
    directory = manager.root / item["id"]
    folder = directory / "metrics"
    atomic_json(folder / "status.json", {"state": "stopped"})
    (folder / "manifest.json").write_text('{"runtime":', encoding="utf-8")
    manager.poll()
    saved = json.loads((directory / "comparison.json").read_text())
    assert saved["children"][0]["state"] == "stopped"
    assert saved["children"][0]["slurm_state"] == "COMPLETED"
