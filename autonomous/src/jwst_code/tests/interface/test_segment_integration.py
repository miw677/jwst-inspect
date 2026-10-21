"""CLI/native configuration parity, durable task commands and offline component coverage summaries."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.flight_loop import _consume_flight_command
from autonomous.environment.segment_nbv_planner import SegmentNBVPlanner
from autonomous.evaluation.artifact_io import atomic_json
from autonomous.evaluation.metrics import recompute_episode_metrics
from interface.flight_control import FlightControl, parse_command_parameters
from interface.run_config import apply_to_args, defaults, mission_config, native_form_fields, validate_config
from launchers.run_autonomous import build_parser
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry, config
from tests.helpers import recorder, row


def test_cli_and_shared_config_resolve_identical_component_tasks():
    payload = {"inspection_mode": "segment_total_nbv", "segment_regions": ["mirror", "bus"],
               "segment_planning_mode": "sequential", "segment_completion_rule": "per_region",
               "segment_coverage_target": 1.}
    args = build_parser().parse_args(["--inspection-mode", "segment_total_nbv", "--segment-regions", "mirror", "bus",
                                     "--segment-coverage-target", "1"])
    cli = apply_to_args(args, raw_config={})
    shared = validate_config(payload)
    for key in payload:
        assert cli[key] == shared[key]
    mission = mission_config(FreeFlyerConfig(), shared)
    assert mission.segment_regions == ("mirror", "bus")
    fields = {item["path"]: item for item in native_form_fields(shared)}
    assert fields["segment_regions"]["kind"] == "multi_choice"
    assert fields["inspection_mode"]["choice_labels"] == ["Total NBV", "Segment NBV"]
    assert "segment_planning_mode" not in fields and "segment_completion_rule" not in fields


# BC may fly Segment NBV structurally; whether a model may is its capability gate (test_flight_control.py).
@pytest.mark.parametrize("extra", [{"scene": "simple"}, {"group1_scene_mode": "roman"},
                                  {"controller": "ppo"}, {"continuous": False}])
def test_unsupported_component_context_fails_before_native_start(extra):
    with pytest.raises(ValueError, match="Segment NBV"):
        validate_config({"inspection_mode": "segment_total_nbv", **extra})


def test_v8_migration_preserves_motion_and_total_nbv():
    old = defaults()
    old["schema"] = "jwst-run-config-v8"
    for name in ("inspection_mode", "segment_regions", "segment_planning_mode", "segment_completion_rule",
                 "segment_coverage_target"):
        old.pop(name)
    resolved = validate_config(old)
    assert resolved["inspection_mode"] == "total_nbv"
    assert resolved["mission"] == old["mission"] and resolved["scripted"] == old["scripted"]


def test_legacy_named_region_migrates_but_ambiguous_hybrid_requires_a_choice():
    for name in ("mirror", "sunshield"):
        config = validate_config({"inspection_target": name, "survey_mode": "regions"})
        assert config["inspection_mode"] == "segment_total_nbv" and config["segment_regions"] == [name]
        assert config["inspection_target"] == "whole" and config["survey_mode"] == "directional"
    with pytest.raises(ValueError, match="retired"):
        validate_config({"survey_mode": "regions"})


def test_gt_switch_is_shared_and_does_not_change_truth_navigation():
    args = build_parser().parse_args(["--capture-semantic-gt"])
    config = apply_to_args(args, raw_config={})
    assert config["capture"]["semantic_gt"] is True and args.observation_source == "truth"
    assert config['capture']['option'] == 'both'
    assert any(field["path"] == "capture.option" for field in native_form_fields(config))
    with pytest.raises(ValueError, match="GT"):
        validate_config({"scene": "simple", "capture": {"semantic_gt": True}})


def test_component_command_is_validated_identity_bound_and_consumed_once(tmp_path):
    worker = FlightControl(tmp_path)
    try:
        atomic_json(tmp_path / "status.json", {"state": "running", "latest": {
            "episode_id": 7, "phase": "hover", "inspection_mode": "total_nbv",
            "region_inspection_available": True, "control_mode": "automatic",
            "close_up_active": False, "propellant_reserve_active": False}})
        params = parse_command_parameters({"command_arg": ["mode=segment_total_nbv", "regions=mirror,bus",
                                                           "coverage_target=0.95"]})
        identity = FlightControl.request(tmp_path, "inspection_task", **params)
        request = worker.consume_flight_request()
        assert request["id"] == identity and request["episode_id"] == 7
        assert request["parameters"]["regions"] == ["mirror", "bus"]
        assert worker.consume_flight_request() is None
        with pytest.raises(ValueError):
            FlightControl.request(tmp_path, "inspection_task", regions=[])
        FlightControl.request(tmp_path, "pause")
        with pytest.raises(ValueError, match="unavailable"):
            FlightControl.request(tmp_path, "inspection_task", regions=["bus"])
    finally:
        worker.close()


def test_csv_recomputes_component_success_and_keeps_task_history(tmp_path):
    cfg = config(segment_regions=("mirror",))
    planner = SegmentNBVPlanner(component_geometry(), cfg, 1)
    covered = np.ones((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [2], covered, steps=[0])
    assert not planner.completed[0]  # Old episode-wide 100% cannot complete a fresh visit.
    planner.update(planner.viewpoints[planner.goal], [2], covered, np.ones_like(covered), steps=[1])
    saved = recorder(tmp_path, cfg)
    saved.record_surface_samples(planner.geometry, planner)
    with np.load(tmp_path / 'surface_samples.npz') as samples:
        np.testing.assert_array_equal(samples['candidate_region_id'],
                                      samples['region_id'][samples['candidate_sample_id']])
        np.testing.assert_allclose(samples['candidate_aim_point_m'],
                                   samples['position_m'][samples['candidate_sample_id']])
    saved.begin_episode()
    sample = row(1, coverage_fraction=.1)
    sample.update({key: value[0] for key, value in planner.telemetry(covered, [1]).items()})
    saved.append(sample)
    saved.end_episode(partial=False, reason="timeout")
    saved.finish()
    offline = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    assert offline["selected_sample_coverage"] == 1 and offline["unique_coverage_fraction"] == .1
    assert offline["task_success"] and offline["completed_task_count"] == 1
    tasks = json.loads((tmp_path / "inspection_tasks.json").read_text())
    assert tasks["tasks"][0]["selected_regions"] == "mirror"
    with (tmp_path / "telemetry.csv").open(newline="") as stream:
        actual = next(csv.DictReader(stream))
    assert actual["inspection_mode"] == "segment_total_nbv" and actual["bus_sample_coverage"] == "1.0"


@pytest.mark.parametrize("accepted", [True, False])
def test_delayed_task_ack_reports_delivery_instead_of_only_queue_acceptance(tmp_path, accepted):
    worker = FlightControl(tmp_path)
    updates = []
    delivery = {}
    environment = SimpleNamespace(flight_state=lambda: {"last_delivered_command": delivery})
    recorder = SimpleNamespace(update_runtime=lambda **fields: updates.append(fields))
    worker.pending_flight_ack = {"id": "request-7", "command": "inspection_task", "due_step_id": 25,
                                 "accepted": True, "queued": True}
    try:
        _consume_flight_command(worker, environment, recorder, episode=1,
                                scenario_scheduler=None, manual_controller=None)
        assert not updates and worker.pending_flight_ack is not None
        delivery.update(command="inspection_task", due_step_id=25, accepted=accepted,
                        reason="" if accepted else "Abort in progress")
        _consume_flight_command(worker, environment, recorder, episode=1,
                                scenario_scheduler=None, manual_controller=None)
        actual = updates[-1]["last_flight_command"]
        assert actual["id"] == "request-7" and actual["accepted"] is accepted and actual["queued"] is False
        assert worker.pending_flight_ack is None and worker.operator_status["last_flight_command"] == actual
    finally:
        worker.close()


def test_native_runtime_failure_finalizes_visit_without_inventing_a_physics_row(tmp_path):
    from interface.isaac.isaac_simulation_adapter import _IsaacFlightRun
    from tests.autonomous.environment.test_region_mode_switching import ready_environment

    core, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    core.segment_planner.update(state.position_m.numpy(), [2], core.regional.observer.covered, steps=[1])
    saved = recorder(tmp_path, core.mission_cfg)
    saved.begin_episode()
    sample = row(1, coverage_fraction=.1)
    sample.update({key: value[0] for key, value in core.segment_planner.telemetry(
        core.regional.observer.covered, [1]).items()})
    saved.append(sample)
    runtime = _IsaacFlightRun(SimpleNamespace(), None, None, None)
    runtime.episode_id, runtime.recorder = 1, saved
    runtime.environment = SimpleNamespace(task=core, note_runtime_failure=lambda reason: {})
    runtime.record_failure(RuntimeError("physics failure"))
    tasks = json.loads((tmp_path / "inspection_tasks.json").read_text())["tasks"]
    assert tasks[0]["status"] == tasks[0]["visits"][0]["status"] == "failed"
    with (tmp_path / "telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["step"] == "1"
    assert rows[0]["episode_status"] == "failed"
