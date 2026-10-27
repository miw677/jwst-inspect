"""Session lifecycle protects old results, exclusive Start and owned GPU cancellation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.flight_control import FlightControl
from interface.flight_session import FlightSession, read_session, request_session
from interface.run_config import defaults, validate_config
from interface.task_storage import TaskStorage


def make_session(root, layout="dashboard"):
    store = TaskStorage(root, layout=layout)
    run_id, directory = store.create("flight", "scripted_webrtc")
    config = defaults()
    config["capture"]["enabled"] = False
    child = {"id": run_id + "_group1", "scene": "group1", "job_id": "123", "backend": "slurm",
             "owns_allocation": True, "state": "running", "result_layout": "metrics"}
    atomic_json(directory / "comparison.json", {"id": run_id, "created_at": 1, "config": config,
                "storage_root": str(root), "storage_layout": layout, "children": [child]})
    args = SimpleNamespace(run_id=child["id"], out_dir=str(directory / "metrics"))
    return FlightSession(args, config), args, config


@pytest.mark.parametrize('option,primary', [('optionA', 'optionA'), ('optionB', 'optionB'), ('both', 'optionA')])
def test_session_new_flight_uses_selected_option_for_auto_and_manual(tmp_path, option, primary):
    session, args, config = make_session(tmp_path)
    config = validate_config({**config, 'capture': {**config['capture'], 'option': option}})
    session.new_flight(args, config)
    run_id = session.state['current_run_id']
    assert args.group2_option == option
    assert Path(args.group2_storage_root) == tmp_path / 'group2' / primary / 'auto_capture' / run_id
    assert Path(args.group2_manual_storage_root) == tmp_path / 'group2' / primary / 'manual_capture' / run_id
    assert args.u2_handoff_root == ''
    assert not (tmp_path / 'group2').exists()


@pytest.mark.parametrize("layout", ["dashboard", "cli"])
def test_restart_has_new_id_keeps_old_csv_and_uses_same_allocation(tmp_path, layout):
    session, args, config = make_session(tmp_path, layout)
    original = Path(args.out_dir)
    (original / "telemetry.csv").write_text("step\n1\n")
    atomic_json(original / "stream.json", {"run_id": args.run_id, "job_id": "123", "signal_port": 49100})
    session.publish("idle")
    requested = deepcopy(config)
    requested['u2_handoff'] = True
    requested["episode_length_steps"] = 6000
    request_session(original, "start", config=requested)
    with pytest.raises(ValueError, match="already requested"):
        request_session(original, "start", config=requested)
    settings = session.next_config()
    assert session.next_config() is None
    session.new_flight(args, settings)
    assert Path(args.out_dir) != original
    assert (original / "telemetry.csv").read_text() == "step\n1\n"
    assert read_session(args.out_dir)["current_run_id"] != read_json(original.parent / "comparison.json")["id"]
    saved = read_json(Path(args.out_dir).parent / "comparison.json")
    assert saved["config"]["episode_length_steps"] == 6000
    assert saved["children"][0]["job_id"] == "123"
    assert read_json(Path(args.out_dir) / "stream.json")["run_id"] == args.run_id
    assert Path(args.group2_storage_root) == tmp_path / 'group2/optionA/auto_capture' / saved['id']
    assert Path(args.group2_manual_storage_root) == tmp_path / 'group2/optionA/manual_capture' / saved['id']
    assert Path(args.group2_retention_root) == tmp_path / 'group2/optionA/auto_capture'
    assert Path(args.u2_handoff_root) == tmp_path / 'group2/optionA/u2_handoff/scripted' / saved['id']


@pytest.mark.parametrize('enabled', [None, False, True])
def test_session_restart_respects_u2_choice(tmp_path, enabled):
    session, args, config = make_session(tmp_path)
    args.u2_handoff_root = str(tmp_path / 'previous_handoff')
    config.pop('u2_handoff')
    if enabled is not None:
        config['u2_handoff'] = enabled
    session.new_flight(args, config)
    assert bool(args.u2_handoff_root) is (enabled is True)
    assert not (tmp_path / 'group2/optionA/u2_handoff').exists()


def test_stop_retains_session_but_close_and_signal_end_it(tmp_path):
    session, args, config = make_session(tmp_path)
    control = FlightControl(args.out_dir, session=session)
    try:
        session.publish("running")
        FlightControl.request(args.out_dir, "stop")
        assert control.command() == "stop" and not session.closing()
        session.publish("idle")
        request_session(args.out_dir, "close_session")
        assert session.closing() and control.command() == "stop"
        with pytest.raises(ValueError, match="Start"):
            request_session(args.out_dir, "start")
    finally:
        control.close()
    session2, args2, _ = make_session(tmp_path)
    control2 = FlightControl(args2.out_dir, session=session2)
    try:
        control2._request_stop_from_signal()
        assert session2.closing()
    finally:
        control2.close()


def test_start_rejects_active_and_resource_changes(tmp_path):
    session, args, config = make_session(tmp_path)
    with pytest.raises(ValueError, match="Start"):
        request_session(args.out_dir, "start")
    session.publish("idle")
    config["gpu_slices"] += 1
    with pytest.raises(ValueError, match="gpu_slices"):
        request_session(args.out_dir, "start", config=config)
    assert not (session.directory / "start_request.json").exists()


def test_session_pointer_cannot_escape_result_siblings(tmp_path):
    folder = tmp_path / "flight/metrics"
    folder.mkdir(parents=True)
    atomic_json(folder / "session_link.json", {"directory": str(tmp_path.parent / "elsewhere")})
    with pytest.raises(ValueError, match="Invalid flight session"):
        read_session(folder)


def test_dashboard_reuses_idle_session_without_second_submission(manager, monkeypatch):
    session, args, config = make_session(manager.root)
    session.publish("idle")
    atomic_json(Path(args.out_dir) / "status.json", {"state": "stopped"})
    monkeypatch.setattr(manager, "capabilities", lambda: {"can_launch": True, "stream_client": True})
    monkeypatch.setattr(manager.backend, "validate_allocation", lambda *args: None)
    item = manager.start(config)
    assert item["id"] == session.state["current_run_id"]
    assert session.next_config() == validate_config(config)
    assert not any(call[0][0] == "sbatch" for call in manager.calls)


def test_close_cancels_owned_allocation_but_not_borrowed(manager):
    session, args, config = make_session(manager.root)
    item_path = Path(args.out_dir).parent / "comparison.json"
    item = read_json(item_path)
    item["children"][0]["owns_allocation"] = False
    atomic_json(item_path, item)
    manager.control(item["id"], "close_session")
    assert session.closing()
    assert not any(call[0][0] == "scancel" for call in manager.calls)
    item["children"][0]["owns_allocation"] = True
    atomic_json(item_path, item)
    manager.control(item["id"], "close_session")
    assert any(call[0][0] == "scancel" for call in manager.calls)


def test_close_during_a_running_flight_stops_it_and_lets_the_worker_finish(manager):
    """The worker closes the U2 package and the capture archive after the flight's status says completed; a cancel
    there leaves them unfinalized, so a running worker is asked to stop and exits by itself."""
    session, args, config = make_session(manager.root)
    session.publish("running")
    manager.control(read_json(Path(args.out_dir).parent / "comparison.json")["id"], "close_session")
    assert session.closing()
    assert not any(call[0][0] == "scancel" for call in manager.calls)
    session.publish("idle")
    manager.control(read_json(Path(args.out_dir).parent / "comparison.json")["id"], "close_session")
    assert any(call[0][0] == "scancel" for call in manager.calls)


@pytest.mark.parametrize('initial_option,next_option,initial_history,next_history,next_scene', [
    pytest.param('optionA', 'optionB', False, True, 'jwst', id='enable-history'),
    pytest.param('optionB', 'both', True, False, 'jwst', id='disable-history'),
    pytest.param('both', 'optionA', True, False, 'roman', id='disable-history-switch-roman'),
])
def test_two_flights_in_one_application_keep_results_and_apply_new_settings(
        tmp_path, monkeypatch, initial_option, next_option, initial_history, next_history, next_scene):
    """Exercise real Start handoff: the new capture, history and scene draft must replace resolved old args."""
    import sys
    from types import ModuleType
    from interface.isaac.isaac_simulation_adapter import run_interactive_session
    import interface.isaac.isaac_flight_controls as ui

    original, args, config = make_session(tmp_path)
    config['capture']['option'] = initial_option
    config['region_history_enabled'] = initial_history
    config['u2_handoff'] = initial_option != 'optionB'
    config = validate_config(config)
    args.group2_option, args.u2_handoff = initial_option, config['u2_handoff']
    args.region_history_enabled = initial_history  # First-flight resolution publishes this even without a CLI flag.
    args.visualizer = ["kit"]
    args.radial_gain_per_s = 0.5  # Old first-launch overrides must not overwrite the second draft.
    args.episodes, args.seed, args.max_steps, args.continuous = 1, 50, 8000, True
    original_metrics = Path(args.out_dir)
    panels, calls, stages = [], [], []
    class Panel:
        def __init__(self, control, *, config, session):
            panels.append(self)
            self.control, self.session = control, session
        def close(self):
            pass
    def update():
        current = panels[-1]
        if len(calls) == 1:
            selected = deepcopy(config)
            selected["episode_length_steps"] = 100
            selected.update(episodes=2, seed=77, continuous=False, region_history_enabled=next_history,
                            group1_scene_mode=next_scene)
            selected['capture']['option'] = next_option
            selected['u2_handoff'] = False
            selected["scripted"]["radial_gain_per_s"] = .4
            request_session(current.control.path.parent, "start", config=selected)
        else:
            request_session(current.control.path.parent, "close_session")
    def fly(arguments, *, run_config, session):
        calls.append((arguments.out_dir, deepcopy(run_config)))
        if len(calls) == 2:
            assert arguments.group2_option == next_option
            assert arguments.region_history_enabled is next_history
            assert arguments.group1_scene_mode == next_scene
            assert not arguments.u2_handoff and arguments.u2_handoff_root == ''
            primary = 'optionB' if next_option == 'optionB' else 'optionA'
            assert Path(arguments.group2_storage_root).parent.parent.name == primary
            assert Path(arguments.group2_manual_storage_root).parent.parent.name == primary
        session.publish("running")
        Path(arguments.out_dir, "telemetry.csv").write_text(f"flight\n{len(calls)}\n")
        return {"gate": {"gate_green": True}}
    monkeypatch.setattr(ui, "IsaacFlightControls", Panel)
    omni, usd = ModuleType("omni"), ModuleType("omni.usd")
    omni.usd = usd
    usd.get_context = lambda: SimpleNamespace(new_stage=lambda: stages.append(True))
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    result = run_interactive_session(args, config, SimpleNamespace(is_running=lambda: True, update=update), fly)
    assert result["gate"]["gate_green"] and len(calls) == 2 and stages == [True]
    assert calls[1][1]["episode_length_steps"] == 100
    assert (calls[1][1]["episodes"], calls[1][1]["seed"], calls[1][1]["continuous"]) == (2, 77, False)
    assert calls[1][1]["scripted"]["radial_gain_per_s"] == .4
    assert calls[1][1]['capture']['option'] == next_option
    assert calls[0][1]['region_history_enabled'] is initial_history
    assert calls[1][1]['region_history_enabled'] is next_history
    assert calls[1][1]['group1_scene_mode'] == next_scene
    saved_config = read_json(Path(calls[1][0]) / 'config.json')
    assert saved_config['region_history_enabled'] is next_history
    assert saved_config['group1_scene_mode'] == next_scene
    assert (original_metrics / "telemetry.csv").read_text() == "flight\n1\n"
    assert read_session(original_metrics)["state"] == "closed"


def test_a_later_flight_of_a_gated_session_is_checked_again_and_refused(tmp_path, monkeypatch):
    """The session keeps --perception-gate for its later flights, and each flight passes the gate settings again."""
    import sys
    from types import ModuleType
    from interface.group2 import perception_gate as gate_module
    from interface.isaac import isaac_simulation_adapter as runner
    import interface.isaac.isaac_flight_controls as ui
    from launchers import run_autonomous as launcher
    from tests.helpers import perception_gate_spec

    _, first, _ = make_session(tmp_path)
    args = launcher.build_parser().parse_args([
        "--no-u2-handoff", "--perception-gate", str(perception_gate_spec(tmp_path / "spec")),
        "--perception-stream", "realtime"])
    args.run_id, args.out_dir, args.device, args.visualizer = first.run_id, first.out_dir, "cpu", ["kit"]
    config = runner.prepare_run_arguments(args)
    built, flown, panels = [], [], []

    class Gate:
        enforce = True

        def __init__(self, spec_path, out_dir, stream):
            built.append(out_dir)

        def runtime_record(self, policy_inputs):
            return {}

    class Panel:
        def __init__(self, control, *, config, session):
            panels.append(self)
            self.control = control

        def close(self):
            pass

    def update():
        # one later flight with another capture option, then close, so a session that accepted it ends the test
        if len(flown) == 1:
            selected = deepcopy(config)
            selected['capture']['option'] = 'optionB'
            request_session(panels[-1].control.path.parent, "start", config=selected)
        else:
            request_session(panels[-1].control.path.parent, "close_session")

    def fly(arguments, *, run_config, session):
        flown.append((arguments.perception_gate, run_config['capture']['option']))
        flight = runner._IsaacFlightRun(arguments, run_config, None, session)
        arguments.runtime_metadata = {"group2_capture": {"model_inference": False}}
        flight.group2_capture = SimpleNamespace()
        flight.controller = SimpleNamespace()
        flight._start_perception_gate()
        flight.gated_controller.close()
        session.publish("running")
        return {"gate": {"gate_green": True}}

    monkeypatch.setattr(gate_module, "PerceptionGate", Gate)
    monkeypatch.setattr(ui, "IsaacFlightControls", Panel)
    omni, usd = ModuleType("omni"), ModuleType("omni.usd")
    omni.usd = usd
    usd.get_context = lambda: SimpleNamespace(new_stage=lambda: None)
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    with pytest.raises(ValueError, match="capture.option 'optionA', detected 'optionB'"):
        runner.run_interactive_session(args, config, SimpleNamespace(is_running=lambda: True, update=update), fly)
    assert [option for _, option in flown] == ["optionA", "optionB"] and flown[0][0] == flown[1][0]
    assert len(built) == 1
