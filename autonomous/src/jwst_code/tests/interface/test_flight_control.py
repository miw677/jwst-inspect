"""Durable operator commands, lifecycle arbitration and assistance evidence without native Isaac."""
import csv
import json
import time

import pytest

from autonomous.evaluation.metrics import recompute_episode_metrics
from autonomous.evaluation.artifact_io import atomic_json
from interface.flight_control import FlightControl
from tests.helpers import recorder, row


@pytest.mark.parametrize("recovery", ["retreat", "return", "failed"])
def test_legacy_phase_fallback_preserves_maneuvers_but_never_grants_regional_commands(recovery):
    from interface.flight_control import available_flight_commands
    from autonomous.environment.task_rules import allowed_flight_commands

    latest = {"episode_id": 1, "phase": "inspect", "recovery_state": recovery,
              "region_inspection_available": True, "control_mode": "automatic",
              "close_up_active": False, "propellant_reserve_active": False}
    assert available_flight_commands({"state": "running", "latest": latest}) == list(allowed_flight_commands("inspect"))


@pytest.mark.parametrize("config", [{"controller": "ppo", "scene": "group1", "group1_scene_mode": "jwst"},
                                    {"controller": "scripted", "scene": "simple", "group1_scene_mode": "jwst"},
                                    {"controller": "scripted", "scene": "group1", "group1_scene_mode": "roman"}])
def test_region_permissions_cannot_escape_the_selected_controller_and_scene(config):
    from interface.flight_control import available_flight_commands

    latest = {"episode_id": 1, "phase": "inspect", "region_inspection_available": True, "control_mode": "automatic",
              "close_up_active": False, "propellant_reserve_active": False}
    commands = available_flight_commands({"state": "running", "latest": latest}, config=config)
    assert "inspection_task" not in commands and "region_history" not in commands


NOMINAL = {"nominal": True, "hover": False, "abort_return": False, "viewpoint": False}
EVERY = {"nominal": True, "hover": True, "abort_return": True, "viewpoint": True}


def bc_config(directory, capabilities, checks=()):
    """A saved BC model whose capability records and passed model checks decide which commands it may receive."""
    atomic_json(directory / "training_report.json", {"capabilities": capabilities})
    atomic_json(directory / "model_info.json", {"validations": {
        name: {"process": {"status": "qualified"}} for name in checks}})
    return {"controller": "bc", "checkpoint": str(directory / "policy.pt"), "scene": "group1",
            "group1_scene_mode": "jwst", "region_history_enabled": True}


REGIONAL_INSPECT = {"episode_id": 1, "phase": "inspect", "region_inspection_available": True,
                    "control_mode": "automatic", "close_up_active": False, "propellant_reserve_active": False}


@pytest.fixture(autouse=True)
def fresh_support(monkeypatch):
    from autonomous.behavior_cloning.p5_validate_flight import REGION_DYNAMIC_CHECK_ENV
    from interface import learning_results

    monkeypatch.delenv(REGION_DYNAMIC_CHECK_ENV, raising=False)
    learning_results._maneuver_support.cache_clear()


@pytest.mark.parametrize("capabilities,checks,expected", [
    (NOMINAL, (), set()),
    (EVERY, (), {"hover", "abort"}),
    (EVERY, ("region_static",), {"hover", "abort"}),                    # component launch only, no in-flight change
    (EVERY, ("region_static", "region_dynamic"), {"hover", "abort", "inspection_task", "region_history"}),
    ({**EVERY, "viewpoint": False}, ("region_static", "region_dynamic"), {"hover", "abort"}),
])
def test_bc_flights_get_only_the_commands_their_capabilities_open(tmp_path, capabilities, checks, expected):
    from interface.flight_control import available_flight_commands

    config = bc_config(tmp_path / "model", capabilities, checks)
    commands = available_flight_commands({"state": "running", "latest": REGIONAL_INSPECT}, config=config)
    gated = {"inspection_task", "region_history", "hover", "close_up", "abort"}
    assert gated & set(commands) == expected


def test_the_region_dynamic_check_opens_component_commands_for_its_own_model(tmp_path, monkeypatch):
    from autonomous.behavior_cloning.p5_validate_flight import REGION_DYNAMIC_CHECK_ENV
    from interface.flight_control import available_flight_commands

    config = bc_config(tmp_path / "model", EVERY, ("region_static",))
    monkeypatch.setenv(REGION_DYNAMIC_CHECK_ENV, str(tmp_path / "model"))
    commands = available_flight_commands({"state": "running", "latest": REGIONAL_INSPECT}, config=config)
    assert {"inspection_task", "region_history"} <= set(commands)


def test_a_direct_flight_without_config_json_is_gated_by_its_recorded_configuration(tmp_path):
    folder = tmp_path / "metrics"
    atomic_json(folder / "manifest.json", {"config": bc_config(tmp_path / "model", NOMINAL)})
    worker_list = ["hover", "abort", "close_up", "inspection_task", "region_history"]
    atomic_json(folder / "status.json", {"state": "running", "latest": {**REGIONAL_INSPECT,
                                                                        "available_commands": worker_list}})
    with pytest.raises(ValueError, match="not available for this flight. Hover, Abort / Return"):
        FlightControl.request(folder, "hover")
    with pytest.raises(ValueError, match="not available for this flight"):
        FlightControl.request(folder, "region_history", enabled=False)
    assert not (folder / "control.json").exists()       # a refused request leaves no command for the worker
    # The config keeps the checkpoint as typed; the worker's resolved path under arguments decides support.
    trained = bc_config(tmp_path / "trained", EVERY, ("region_static", "region_dynamic"))
    atomic_json(folder / "manifest.json", {"config": {**trained, "checkpoint": "relative/policy.pt"},
                                           "arguments": {"checkpoint": trained["checkpoint"]}})
    FlightControl.request(folder, "hover")
    assert json.loads((folder / "control.json").read_text())["flight_request"]["command"] == "hover"
    # Every family is open here (no family reason), yet close_up keeps its own reason.
    with pytest.raises(ValueError, match="close_up is not available for this flight: a timed close-up") as refused:
        FlightControl.request(folder, "close_up")
    assert "None" not in str(refused.value)
    # A component task keeps the checked 95% target for BC from every entrance.
    with pytest.raises(ValueError, match="95%"):
        FlightControl.request(folder, "inspection_task", regions=["mirror"], coverage_target=.9)
    FlightControl.request(folder, "inspection_task", regions=["mirror"])
    assert json.loads((folder / "control.json").read_text())["flight_request"]["parameters"]["coverage_target"] == .95


def test_bc_launch_gate_keeps_total_open_and_checks_component_launches(tmp_path):
    from interface.flight_control import require_bc_flight_capabilities
    from interface.run_config import validate_config

    nominal = validate_config({**bc_config(tmp_path / "nominal", NOMINAL), "stream": False})
    require_bc_flight_capabilities(nominal)                               # Total inspection: every saved model
    require_bc_flight_capabilities({**nominal, "controller": "scripted", "close_up": {"trigger_step": 10}})
    with pytest.raises(ValueError, match="timed close-up"):
        require_bc_flight_capabilities({**nominal, "close_up": {**nominal["close_up"], "trigger_step": 10}})
    segment = {"inspection_mode": "segment_total_nbv", "segment_regions": ["mirror"]}
    with pytest.raises(ValueError, match="Component inspection is not available for this BC model"):
        require_bc_flight_capabilities(validate_config({**nominal, **segment}))
    capable = validate_config({**bc_config(tmp_path / "capable", EVERY, ("region_static",)), **segment,
                               "stream": False})
    require_bc_flight_capabilities(capable)
    with pytest.raises(ValueError, match="95%"):
        require_bc_flight_capabilities({**capable, "segment_coverage_target": 1.0})


@pytest.fixture
def control(tmp_path):
    worker = FlightControl(tmp_path)
    worker.publish_operator({"enabled": True, "state": "running", "active": True, "session": "test",
                             "episode_id": 1, "max_speed_mps": .6, "max_turn_degps": 8}, force=True)
    try:
        yield worker
    finally:
        worker.close()


def test_multiple_writers_do_not_overwrite_requests_or_lifecycle(control, tmp_path):
    first = FlightControl.request(tmp_path, "manual_speed", speed_mps=.2)
    second = FlightControl.request(tmp_path, "lighting", lamp_brightness=2)
    FlightControl.request(tmp_path, "manual_input", move=[1, 0, 0], duration_s=.7)
    FlightControl.request(tmp_path, "stop")
    requests, held = control.operator_requests()
    assert [r["id"] for r in requests] == [first, second]
    assert held["session"] == "test" and held["episode_id"] == 1
    assert held["expires_at"] - held["at"] == pytest.approx(.7)
    assert control.command() == "stop"
    control._operator_poll = 0
    assert control.operator_requests()[0] == []
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual_input", move=[1, 0, 0])


@pytest.mark.parametrize("command,parameters", [
    ("manual_speed", {"speed_mps": .7}), ("lighting", {"fill_brightness": float("nan")}),
    ("manual_input", {"move": [2, 0, 0]}), ("manual_input", {"duration_s": 5}),
    ("manual", {"pose": [1, 2, 3]}),
    ("lighting", {"fill_positive_x_brightness": 2.1}),
    ("lighting", {"fill_negative_y_brightness": float("nan")}),
    ("lighting", {"fill_positive_z_brightness": True}),
    ("lighting", {"fill_positive_w_brightness": 1}),
])
def test_invalid_input_rejected_before_write(control, tmp_path, command, parameters):
    with pytest.raises(ValueError):
        FlightControl.request(tmp_path, command, **parameters)
    assert not (tmp_path / "manual_input.json").exists()
    assert not (tmp_path / "operator_requests").exists()


def test_uniform_and_directional_cli_values_reach_the_durable_lighting_request(control, tmp_path):
    from interface.flight_control import FILL_LIGHT_PARAMETERS, parse_command_parameters

    values = {name: (index + 1) / 4 for index, name in enumerate(FILL_LIGHT_PARAMETERS)}
    parameters = parse_command_parameters({"command_arg": ["fill_brightness=1", *[
        f"{name}={value}" for name, value in values.items()]]})
    request_id = FlightControl.request(tmp_path, "lighting", **parameters)
    requests, _ = control.operator_requests()
    assert len(requests) == 1 and requests[0]["id"] == request_id
    assert requests[0]["parameters"] == {"fill_brightness": 1, **values}


def test_photo_is_one_shot_and_does_not_take_over_or_change_lifecycle(control, tmp_path):
    control.publish_capture(force=True, state="running", available=True, episode_id=1)
    first = FlightControl.request(tmp_path, "take_photo")
    with pytest.raises(ValueError, match="already queued"):
        FlightControl.request(tmp_path, "take_photo")
    request = control.consume_photo_request(1)
    assert request["id"] == first and control.capture_status["busy"]
    assert control.command() == "resume"
    assert control.operator_requests()[0] == []
    control.finish_photo(record={"capture_id": "20261002_153045_27", "captured_at": "2026-10-02T15:30:45-04:00",
                                 "episode_id": 1, "control_step": 20, "sim_time_s": 2,
                                 "realtime_rgb": "a.png", "pathtraced_rgb": "b.png"})
    assert control.capture_status["last_photo"]["control_step"] == 20
    assert control.consume_photo_request(1) is None
    FlightControl.request(tmp_path, "take_photo")
    assert control.consume_photo_request(2) is None
    assert "episode" in control.capture_status["error"].lower() or "changed" in control.capture_status["error"]
    FlightControl.request(tmp_path, "pause")
    with pytest.raises(ValueError, match="running"):
        FlightControl.request(tmp_path, "take_photo")


def test_closed_or_stale_worker_refuses_operator_requests(control, tmp_path):
    control.close()
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual")
    state = {**control.operator_status, "state": "running", "published_at": time.time() - 20}
    atomic_json(tmp_path / "operator_status.json", state)
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual")


def test_pause_discards_queued_takeover_and_preserves_results(control, tmp_path):
    from contextlib import contextmanager
    records = recorder(tmp_path)
    records.begin_episode()
    records.append(row(1))
    FlightControl.request(tmp_path, "manual")
    FlightControl.request(tmp_path, "pause")

    @contextmanager
    def display():
        yield lambda: FlightControl.request(tmp_path, "resume")

    control.pause_context = display
    try:
        assert control.checkpoint(records)
        assert control.motion_reset
        control._operator_poll = 0
        assert control.operator_requests()[0] == []
        events = [json.loads(line) for line in (tmp_path / "operator_events.jsonl").read_text().splitlines()]
        assert len(events) == 1 and not events[0]["accepted"]
        assert records.rows == 1
    finally:
        records.end_episode(partial=True)
        records.finish(state="stopped")


def test_assisted_episode_stays_marked_after_automatic_resume(control, tmp_path):
    records = recorder(tmp_path)
    try:
        records.begin_episode()
        records.append(row(1, control_mode="automatic", manual_assisted=False))
        records.append(row(2, control_mode="manual", manual_assisted=True))
        records.append(row(3, control_mode="automatic", manual_assisted=False))
        records.end_episode()
        records.finish()
        gate = json.loads((tmp_path / "gate.json").read_text())
        assert gate["applicable"] is False and gate["gate_green"] is None
        rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        assert rebuilt["manual_assisted"] and rebuilt["manual_steps"] == 1
        assert rebuilt["task_success"] is None
        with (tmp_path / "telemetry.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[-1]["manual_assisted"] == "True"
        assert rows[-1]["task_success"] == ""
    finally:
        if not records.closed:
            records.finish(state="failed")


def test_cli_mode_parameters_and_repeated_region_commands_use_one_contract(tmp_path):
    from interface.flight_control import parse_command_parameters

    worker = FlightControl(tmp_path)
    atomic_json(tmp_path / "status.json", {"state": "running", "latest": {
        "episode_id": 17, "phase": "inspect", "inspection_mode": "total_nbv",
        "region_inspection_available": True, "control_mode": "automatic",
        "close_up_active": False, "propellant_reserve_active": False,
    }})
    try:
        parameters = parse_command_parameters({"command_arg": [
            "mode=segment_total_nbv", "regions=mirror,bus", "coverage_target=0.95",
        ]})
        first = FlightControl.request(tmp_path, "inspection_task", **parameters)
        first_request = worker.consume_flight_request()
        assert first_request["episode_id"] == 17 and first_request["id"] == first
        assert first_request["parameters"] == {
            "mode": "segment_total_nbv", "regions": ["mirror", "bus"], "planning_mode": "sequential",
            "completion_rule": "per_region", "coverage_target": .95,
        }
        assert worker.consume_flight_request() is None
        second = FlightControl.request(tmp_path, "inspection_task", regions=["mirror"], coverage_target=.95)
        assert second != first
        assert worker.consume_flight_request()["parameters"]["mode"] == "segment_total_nbv"
        parameters = parse_command_parameters({"command_arg": ["mode=total_nbv"]})
        FlightControl.request(tmp_path, "inspection_task", **parameters)
        assert worker.consume_flight_request()["parameters"] == {"mode": "total_nbv"}
        assert worker.command() == "resume"
    finally:
        worker.close()


@pytest.mark.parametrize("state,operator,lifecycle", [
    ({"region_inspection_available": False}, {}, "resume"),
    ({"phase": "abort"}, {}, "resume"),
    ({}, {"active": True}, "resume"),
    ({}, {"recovery_state": "return"}, "resume"),
    ({}, {}, "pause"),
])
def test_mode_command_respects_capability_phase_and_operator_ownership(tmp_path, state, operator, lifecycle):
    latest = {"episode_id": 1, "phase": "inspect", "inspection_mode": "total_nbv",
              "region_inspection_available": True, "control_mode": "automatic",
              "close_up_active": False, "propellant_reserve_active": False, **state}
    atomic_json(tmp_path / "status.json", {"state": "running", "latest": latest})
    atomic_json(tmp_path / "operator_status.json", operator)
    atomic_json(tmp_path / "control.json", {"command": lifecycle})
    with pytest.raises(ValueError):
        FlightControl.request(tmp_path, "inspection_task", mode="segment_total_nbv", regions=["mirror"])
    assert "flight_request" not in json.loads((tmp_path / "control.json").read_text())


def test_restoring_total_does_not_require_region_geometry_capability(tmp_path):
    atomic_json(tmp_path / "status.json", {"state": "running", "latest": {
        "episode_id": 1, "phase": "hover", "inspection_mode": "segment_total_nbv",
        "region_inspection_available": False,
        "control_mode": "automatic", "close_up_active": False, "propellant_reserve_active": False,
    }})
    FlightControl.request(tmp_path, "inspection_task", mode="total_nbv")
    parameters = json.loads((tmp_path / "control.json").read_text())["flight_request"]["parameters"]
    assert parameters == {"mode": "total_nbv"}
    with pytest.raises(ValueError):
        FlightControl.request(tmp_path, "inspection_task", regions=["mirror"])


@pytest.mark.parametrize("parameters", [
    {"mode": "total_nbv", "regions": ["mirror"]},
    {"mode": "unknown"},
    {"regions": ["mirror"], "planning_mode": "global"},
    {"regions": ["mirror"], "completion_rule": "aggregate"},
])
def test_invalid_inspection_mode_parameters_do_not_write(tmp_path, parameters):
    with pytest.raises(ValueError):
        FlightControl.request(tmp_path, "inspection_task", **parameters)
    assert not (tmp_path / "control.json").exists()
