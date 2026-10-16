"""CPU-only acceptance-harness checks; fake physics frames remain owned by the fake runner."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.environment.segment_nbv_planner import REGION_SAMPLE_COLUMNS
from tests.native_segment.run_task_switch import AcceptanceOptions, TaskSwitchAcceptance, verified_run


class ReadOnlyNativeFixture:
    """Expose only passive production-shaped reads; all physical arrays reject mutation."""

    def __init__(self):
        self.position = np.array([[0., 0., 25.]])
        self.surface = np.ones((1, 1024), bool)
        self.regional_surface = np.zeros((1, 4096), bool)
        self.regional_surface[:, :1024] = True
        self.directional = np.ones((1, 256), bool)
        for value in (self.position, self.surface, self.directional, self.regional_surface):
            value.flags.writeable = False
        self.records = []
        self.task = SimpleNamespace(surface_survey=SimpleNamespace(covered=self.surface),
                                    _unique_covered=self.directional, _hover_position_m=self.position,
                                    segment_planner=None, regional=SimpleNamespace(observer=None))
        self.mission_cfg = SimpleNamespace(segment_coverage_target=.95)
        self.flight = None

    def flight_state(self):
        return deepcopy(self.flight)

    def get_true_state(self):
        return SimpleNamespace(position_m=self.position)

    def apply_frame(self, flight, records):
        """Model worker-owned lazy initialization; the acceptance hook only reads these objects."""
        self.flight, self.records = flight, records
        if flight["region_history_enabled"] or records:
            self.task.regional.observer = SimpleNamespace(covered=self.regional_surface)
        if records:
            self.task.segment_planner = SimpleNamespace(history=lambda index: deepcopy(self.records))


def _frames():
    """Model worker acknowledgements and measurements without executing the actual flight algorithms."""
    base = {"episode_id": 1, "phase": "inspect", "inspection_mode": "total_nbv", "inspection_task_id": 0,
            "region_inspection_available": True, "region_history_enabled": False,
            "control_mode": "automatic", "close_up_active": False, "propellant_reserve_active": False,
            "safety_failed": False, "region_visit_id": 0}
    yield {**base, "phase": "approach"}, []
    yield base, []
    yield base, []  # Request passive history while still in Total.
    base = {**base, "region_history_enabled": True}
    yield base, []  # Passive observer exists without a planner.
    yield base, []  # Request Mirror 1.
    last_visit = 0
    for task_id, selected in enumerate((("mirror",), ("mirror",), ("bus", "solar_array")), 1):
        visits = [{"region": name, "region_visit_id": last_visit + i + 1, "status": "pending",
                   "observed_count": 0, "coverage": 0., "observation_start_step": None}
                  for i, name in enumerate(selected)]
        task = {"inspection_task_id": task_id, "visits": visits}
        active = {**base, "inspection_mode": "segment_total_nbv", "inspection_task_id": task_id,
                  "inspection_task_status": "pending", "region_visit_id": 0}
        yield active, [deepcopy(task)]
        for i, visit in enumerate(visits):
            current = {**active, "active_region": visit["region"], "region_visit_id": visit["region_visit_id"],
                       "region_visit_coverage": 0., "inspection_task_status": "travelling"}
            yield current, [deepcopy(task)]
            if task_id == 1:
                base = {**base, "region_history_enabled": False}
                current = {**current, "region_history_enabled": False}
                yield current, [deepcopy(task)]  # Disable acknowledged without changing this zero-start visit.
            visit.update(status="completed", observed_count=512 if task_id < 3 else 64,
                         coverage=1. if task_id < 3 else .125, observation_start_step=4)
            complete = i == len(visits) - 1
            current.update(region_visit_coverage=visit["coverage"], region_visit_completed_event=True,
                           inspection_task_status="completed" if complete else "region_completed",
                           phase="hover" if complete else "inspect")
            yield current, [deepcopy(task)]
        last_visit += len(visits)
        yield {**current, "region_visit_completed_event": False}, [deepcopy(task)]  # Settle; request Total/stop.
        if task_id < 3:
            base = {**base, "inspection_task_id": task_id, "region_visit_id": last_visit}
            yield base, [deepcopy(task)]
            yield base, [deepcopy(task)]  # Request the next fresh task.


def frames():
    """Add the authoritative optional-history availability contract to each synthetic frame."""
    for flight, records in _frames():
        history = .25 if flight["region_history_enabled"] else None
        yield {**flight, **dict.fromkeys(REGION_SAMPLE_COLUMNS, history)}, records


def test_native_harness_only_requests_commands_and_preserves_original_hooks(tmp_path):
    environment, controller, recorder = ReadOnlyNativeFixture(), object(), object()
    args = SimpleNamespace(out_dir=str(tmp_path), episodes=1, segment_coverage_target=.95)
    calls, requests, seen = [], [], set()
    original_end, original_action = object(), object()
    result = {"real_runner_result": True}

    def original_start(episode, seed, step):
        calls.append((episode, seed, step))

    def original(actual_args, actual_env, actual_controller, actual_recorder, **hooks):
        assert (actual_args, actual_env, actual_controller, actual_recorder) == (args, environment, controller, recorder)
        assert hooks["on_step_end"] is original_end and hooks["on_action"] is original_action
        assert "action_transform" not in hooks and "on_transition_start" not in hooks
        for step, (flight, records) in enumerate(frames()):
            environment.apply_frame(flight, records)
            atomic_json(tmp_path / "status.json", {"state": "running", "latest": flight})
            hooks["on_step_start"](1, 73, step)
            assert calls[-1] == (1, 73, step)
            control = read_json(tmp_path / "control.json", {})
            request = control.get("flight_request")
            if request and request["id"] not in seen:
                seen.add(request["id"])
                requests.append(request["parameters"])
            if control.get("command") == "stop":
                requests.append("stop")
        return result

    wrapped = verified_run(original, AcceptanceOptions(hover_steps=1, total_steps=1))
    assert wrapped(args, environment, controller, recorder, on_step_start=original_start,
                   on_step_end=original_end, on_action=original_action) is result
    receipt = read_json(tmp_path / "segment_acceptance.json")
    assert receipt["passed"] and receipt["failure_reason"] == ""
    assert len(requests) == 8 and requests[-1] == "stop"
    assert requests[0] == {"enabled": True} and requests[2] == {"enabled": False}
    assert requests[1]["regions"] == requests[4]["regions"] == ["mirror"]
    assert requests[1]["coverage_target"] == requests[4]["coverage_target"] == .95
    assert requests[3] == requests[5] == {"mode": "total_nbv"}
    assert requests[6]["regions"] == ["bus", "solar_array"] and requests[6]["planning_mode"] == "sequential"
    assert len(receipt["visits"]) == 4 and all(visit["started_zero"] for visit in receipt["visits"].values())
    assert sum(event["event"] == "hover_verified" for event in receipt["events"]) == 3
    assert receipt["history_enable_disable_verified"]
    assert any(event["event"] == "history_enabled_without_planner" for event in receipt["events"])
    assert any(event["event"] == "history_disabled_during_visit" for event in receipt["events"])
    assert environment.surface.all() and environment.directional.all()
    np.testing.assert_array_equal(environment.position, [[0., 0., 25.]])


@pytest.mark.parametrize("runtime_failure", [False, True])
def test_native_harness_always_records_incomplete_scope_and_failure(tmp_path, runtime_failure):
    environment = ReadOnlyNativeFixture()
    args = SimpleNamespace(out_dir=str(tmp_path), episodes=1, segment_coverage_target=.5)

    def unfinished(args, environment, controller, recorder, **hooks):
        environment.apply_frame(*next(frames()))
        hooks["on_step_start"](1, 73, 0)
        if runtime_failure:
            raise RuntimeError("native renderer stopped")
        return {}

    with pytest.raises((AssertionError, RuntimeError)):
        verified_run(unfinished, AcceptanceOptions())(args, environment, object(), object())
    receipt = read_json(tmp_path / "segment_acceptance.json")
    assert not receipt["passed"] and receipt["failure_reason"]
    assert receipt["mirror_coverage_target"] == .5
    assert "not whole-target" in receipt["scope"]
    assert not (tmp_path / "control.json").exists()


@pytest.mark.parametrize("defect", ["eager_observer", "stale_disabled_value", "history_keeps_recording", "visit_reset"])
def test_native_harness_rejects_optional_history_contract_regressions(tmp_path, defect):
    environment = ReadOnlyNativeFixture()
    args = SimpleNamespace(out_dir=str(tmp_path), episodes=1, segment_coverage_target=.95)
    acceptance = TaskSwitchAcceptance(args, environment, AcceptanceOptions(hover_steps=1, total_steps=1))
    with pytest.raises(AssertionError):
        for step, (flight, records) in enumerate(frames()):
            if defect == "stale_disabled_value" and step == 0:
                flight[REGION_SAMPLE_COLUMNS[0]] = .5
            if defect == "visit_reset" and acceptance.history_disable_pending:
                flight["region_visit_id"] += 1
            environment.apply_frame(flight, records)
            if defect == "eager_observer" and step == 0:
                environment.task.regional.observer = SimpleNamespace(covered=environment.regional_surface)
            if defect == "history_keeps_recording" and acceptance.history_cycle_complete:
                corrupted = environment.regional_surface.copy()
                corrupted[0, 1024] = True
                environment.task.regional.observer.covered = corrupted
            atomic_json(tmp_path / "status.json", {"state": "running", "latest": flight})
            acceptance.before_step(1, 73, step)
