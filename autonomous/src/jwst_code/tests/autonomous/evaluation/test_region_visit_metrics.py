"""Regional visit history survives mode changes, same-step commands and native terminal resets."""
import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch

from autonomous.environment.flight_loop import _consume_flight_command, record_inspection_artifacts
from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS, TASK_SEMANTICS
from autonomous.evaluation.metrics import compute_episode_metrics, recompute_episode_metrics
from autonomous.evaluation.recorder import build_telemetry_row
from interface.flight_control import FlightControl
from tests.autonomous.environment.test_region_mode_switching import ready_environment
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry
from tests.helpers import recorder, row


def visit_row(step, **changes):
    """Build measured CSV inputs with historical Mirror at 100% and a separate fresh visit ledger."""
    values = dict(SEGMENT_TELEMETRY_DEFAULTS)
    values.update(inspection_mode="segment_total_nbv", inspection_task_id=1,
                  inspection_task_semantics=TASK_SEMANTICS, segment_planning_mode="sequential",
                  segment_completion_rule="per_region", segment_coverage_target=.95,
                  selected_regions="mirror", active_region="mirror", inspection_task_status="inspecting",
                  selected_sample_coverage=1., whole_sample_coverage=1., mirror_sample_coverage=1.,
                  region_visit_id=1, region_visit_status="inspecting", region_visit_start_step=1,
                  region_visit_observed_count=0, region_visit_sample_count=512, region_visit_coverage=0.,
                  region_inspection_available=True, coverage_fraction=.2, unique_coverage_fraction=.2)
    values.update(changes)
    return row(step, **values)


def test_history_at_100_percent_never_completes_a_new_zero_visit_and_total_success_is_independent(tmp_path):
    saved = recorder(tmp_path)
    try:
        saved.begin_episode()
        saved.append(visit_row(1))
        assert not saved.episode_metrics.summary()["task_success"]
        saved.append(visit_row(2, inspection_task_status="completed", region_visit_status="completed",
                               region_visit_coverage=487 / 512, region_visit_observed_count=487,
                               region_visit_completed_event=True, inspection_task_completed_event=True))
        assert saved.episode_metrics.summary()["task_success"]
        assert math.isnan(saved.episode_metrics.summary()["time_to_coverage_target_s"])
        saved.append(visit_row(3, inspection_mode="total_nbv", inspection_task_status="completed",
                               active_region="", region_visit_id=0, region_visit_status="",
                               region_visit_coverage=None, region_visit_observed_count=None,
                               region_visit_sample_count=None, region_visit_start_step=None))
        assert not saved.episode_metrics.summary()["task_success"], "Completed Mirror does not complete Total at 20%"
        saved.append(visit_row(4, inspection_task_id=2, region_visit_id=2, region_visit_start_step=4,
                               unique_coverage_fraction=.96, coverage_fraction=.96))
        assert not saved.episode_metrics.summary()["task_success"], "Total at 96% does not complete a fresh Mirror visit"
        assert saved.episode_metrics.summary()["time_to_coverage_target_s"] == pytest.approx(.4)
        saved.append(visit_row(5, inspection_mode="total_nbv", inspection_task_id=2,
                               inspection_task_status="interrupted", region_visit_id=0,
                               region_visit_status="", active_region="", region_visit_coverage=None,
                               region_visit_observed_count=None, region_visit_sample_count=None,
                               region_visit_start_step=None, unique_coverage_fraction=.96, coverage_fraction=.96))
        assert saved.episode_metrics.summary()["task_success"]
        saved.end_episode()
        saved.finish()
        online, offline = saved.summaries[0], recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        for key in ("task_success", "inspection_task_count", "completed_task_count", "region_visit_count",
                    "completed_region_visit_count", "unique_coverage_fraction"):
            assert online[key] == offline[key]
        assert online["inspection_task_count"] == online["region_visit_count"] == 2
        assert online["completed_task_count"] == online["completed_region_visit_count"] == 1
        assert not json.loads((tmp_path / "gate.json").read_text())["applicable"]
    finally:
        if not saved.closed:
            saved.finish(state="failed")


@pytest.mark.parametrize("rule,expected", [("aggregate", True), ("per_region", False)])
def test_old_global_coverage_rows_keep_their_original_completion_rule(tmp_path, rule, expected):
    historical = visit_row(1, selected_regions="mirror|bus", mirror_sample_coverage=.9, bus_sample_coverage=1.,
                           segment_planning_mode="global", segment_completion_rule=rule,
                           selected_sample_coverage=.95)
    for key in tuple(historical):
        if key.startswith("region_visit_") or key in {"inspection_task_semantics", "region_inspection_available"}:
            historical.pop(key)
    path = tmp_path / "telemetry.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(historical))
        writer.writeheader()
        writer.writerow(historical)
    summary = recompute_episode_metrics(path)[0]
    assert summary["task_success"] is expected
    assert summary["completed_task_count"] == int(expected)
    assert summary["region_visit_count"] == 0
    assert summary["segment_planning_mode"] == "global"


def test_same_step_commands_keep_all_tasks_and_pending_visits_in_online_and_offline_summaries(tmp_path):
    environment, state = ready_environment()
    adapter = SimpleNamespace(task=environment, flight_state=environment.flight_state,
                              request_flight_command=lambda command, **kw:
                              environment.request_flight_command(command, state, **kw))
    saved, control = recorder(tmp_path), FlightControl(tmp_path)
    try:
        saved.begin_episode()
        environment.step(state, torch.tensor([1]), step_id=1)
        measured = build_telemetry_row(environment.get_last_telemetry(), backend="test_core")
        measured.update(episode_id=1, seed=73, control_mode="automatic")
        saved.append(measured)
        saved.flush()
        control.publish_operator({**environment.flight_state(), "state": "running", "active": False}, force=True)
        for parameters in ({"regions": ["mirror", "bus"]}, {"regions": ["antenna"]}, {"mode": "total_nbv"}):
            FlightControl.request(tmp_path, "inspection_task", **parameters)
            _consume_flight_command(control, adapter, saved, episode=1,
                                    scenario_scheduler=None, manual_controller=None)
        tasks = json.loads((tmp_path / "inspection_tasks.json").read_text())["tasks"]
        assert [task["status"] for task in tasks] == ["superseded", "interrupted"]
        assert sum(len(task["visits"]) for task in tasks) == 3
        assert all(visit["coverage"] == 0 for task in tasks for visit in task["visits"])
        saved.end_episode(partial=True, reason="manual_stop")
        saved.finish(state="stopped")
        assert saved.summaries[0]["inspection_task_count"] == 2
        assert saved.summaries[0]["region_visit_count"] == 3
        offline = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        assert offline["inspection_task_count"] == 2 and offline["region_visit_count"] == 3
    finally:
        control.close()
        if not saved.closed:
            saved.finish(state="failed")


def test_terminal_auto_reset_does_not_replace_finished_episode_history_with_new_planner_state(tmp_path):
    environment, state = ready_environment(episode_length_steps=2)
    saved = recorder(tmp_path)
    try:
        saved.begin_episode()
        assert environment.request_inspection_task({"regions": ["mirror"]}, state)["accepted"]
        environment.step(state, torch.tensor([1]), step_id=1)
        record_inspection_artifacts(environment, saved, 1, flush=True)
        state.position_m[:] = torch.tensor(environment.segment_planner.viewpoints[environment.segment_planner.goal[0]])
        environment.step(state, torch.tensor([2]), step_id=2)
        expected = environment.segment_planner.history(0)
        # Isaac's automatic reset happens before the loop reads the terminal telemetry and history.
        environment.reset(seed=74, preserve_terminal=True)
        environment.get_last_telemetry()
        record_inspection_artifacts(environment, saved, 1, flush=True)
        actual = json.loads((tmp_path / "inspection_tasks.json").read_text())["tasks"]
        assert actual == [{"episode_id": 1, **task} for task in expected]
    finally:
        saved.finish(state="stopped")


@pytest.mark.parametrize("outcome", ["stopped", "failed"])
def test_terminal_history_updates_summary_status_without_an_extra_physics_row(tmp_path, outcome):
    environment, state = ready_environment()
    saved = recorder(tmp_path)
    try:
        saved.begin_episode()
        assert environment.request_inspection_task({"regions": ["mirror"]}, state)["accepted"]
        environment.step(state, torch.tensor([1]), step_id=1)
        measured = build_telemetry_row(environment.get_last_telemetry(), backend="test_core")
        saved.append(measured)
        record_inspection_artifacts(environment, saved, 1)
        before = saved.episode_metrics.summary()
        assert before["inspection_task_status"] == before["region_visit_status"] == "travelling"
        environment.finish_inspection_tasks(outcome)
        record_inspection_artifacts(environment, saved, 1, flush=True)
        saved.end_episode(partial=True, reason="error" if outcome == "failed" else "manual_stop")
        saved.finish(state=outcome)
        online, offline = saved.summaries[0], recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        for result in (online, offline):
            assert result["inspection_task_status"] == result["region_visit_status"] == outcome
            assert result["steps"] == 1
            assert result["region_visit_coverage"] == before["region_visit_coverage"]
            assert result["task_success"] == before["task_success"]
        with (tmp_path / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
            recorded = list(csv.DictReader(stream))
        assert len(recorded) == 1 and recorded[0]["region_visit_status"] == before["region_visit_status"]
    finally:
        if not saved.closed:
            saved.finish(state="failed")


def test_exported_episode_includes_visit_sidecar_and_recomputable_summary(tmp_path):
    source, output = tmp_path / "run", tmp_path / "export"
    saved = recorder(source)
    try:
        saved.record_surface_samples(component_geometry(samples=512))
        saved.begin_episode()
        saved.append(visit_row(1))
        saved.end_episode()
        saved.export_episode(1, output)
        assert (output / "inspection_tasks.json").is_file()
        exported = recompute_episode_metrics(output / "telemetry.csv")[0]
        assert exported["inspection_task_count"] == exported["region_visit_count"] == 1
    finally:
        saved.finish()


def test_sidecar_requires_matching_run_and_only_merges_the_recorded_episode(tmp_path):
    saved = recorder(tmp_path)
    try:
        saved.begin_episode()
        saved.append(visit_row(1))
        saved.end_episode()
        saved.finish()
        path = tmp_path / "inspection_tasks.json"
        history = json.loads(path.read_text())
        history["run_id"] = "another-run"
        path.write_text(json.dumps(history), encoding="utf-8")
        with pytest.raises(ValueError, match="run_id"):
            recompute_episode_metrics(tmp_path / "telemetry.csv")
        history["run_id"] = saved.run_id
        history["tasks"][0]["episode_id"] = 999
        history["tasks"][0]["inspection_task_id"] = 999
        path.write_text(json.dumps(history), encoding="utf-8")
        summary = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        assert summary["episode_id"] == 1 and summary["inspection_task_count"] == 1
        assert summary["inspection_tasks"][0]["inspection_task_id"] == 1
        with pytest.raises(ValueError, match="another episode"):
            compute_episode_metrics([visit_row(1)], inspection_tasks=history["tasks"])
    finally:
        if not saved.closed:
            saved.finish(state="failed")
