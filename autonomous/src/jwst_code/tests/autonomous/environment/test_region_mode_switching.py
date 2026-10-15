"""Core mode switching preserves original Total guidance and separates every fresh regional visit."""
import math

import pytest
import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry


def ready_environment(*, geometry=True, **settings):
    """Start a deterministic core fixture at the normal inspection boundary, without native physics."""
    environment = InspectionEnvironment(FreeFlyerConfig(**settings),
                                        survey_geometry=component_geometry() if geometry else None)
    torch.manual_seed(73)  # reset(seed) records provenance; the caller owns the random generator.
    environment.reset(seed=73)
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = environment.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    return environment, state


def test_inactive_eight_region_capability_preserves_total_controller_and_coverage_cycles():
    baseline, state = ready_environment(geometry=False)
    switchable, _ = ready_environment()
    original = ScriptedFlightController(baseline.mission_cfg)
    adaptive = SegmentScriptedFlightController(switchable.mission_cfg, region_planner=switchable.segment_planner)
    reached = 0
    for step in range(1, 33):
        # Replay the original planner's selected directions. This tests actual goal advancement, not only reset.
        direction = baseline.planner.goal_direction[0].clone()
        state.position_m[:] = direction * baseline.mission_cfg.standoff_m
        state.linear_velocity_mps[:] = torch.tensor([[.02 * math.sin(step), .01, 0.]])
        if step == 16:
            baseline._covered[:] = switchable._covered[:] = True
        left = baseline.step(state, torch.tensor([step]), step_id=step)
        right = switchable.step(state, torch.tensor([step]), step_id=step)
        for expected, actual in zip(left, right):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected = baseline.get_controller_inputs(baseline.build_policy_observation(state), state)
        actual = switchable.get_controller_inputs(switchable.build_policy_observation(state), state)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(adaptive.act(**actual), original.act(**expected), rtol=0, atol=0)
        for key in ("coverage_fraction", "unique_coverage_fraction", "navigation_goal_index",
                    "nbv_goal_reached_event", "task_success"):
            torch.testing.assert_close(switchable.get_last_telemetry()[key],
                                       baseline.get_last_telemetry()[key], rtol=0, atol=0)
        reached += int(baseline.get_last_telemetry()["nbv_goal_reached_event"][0])
    assert reached > 1, "The comparison must exercise Total's changing locked goal"
    assert baseline._cycle_id[0] == switchable._cycle_id[0] and baseline._cycle_id[0] >= 2
    assert switchable.segment_planner.history(0) == [] and not switchable.segment_planner.active[0]


def test_repeated_total_region_switching_keeps_flight_and_history_but_starts_new_visits_at_zero():
    environment, state = ready_environment()
    environment.step(state, torch.tensor([10]), step_id=10)
    assert environment.surface_survey.covered.all()
    environment._propellant_used_kg[:] = .012
    environment._had_violation[:] = True
    environment._abort_id[:] = environment._abort_completed_count[:] = 2
    protected = {name: getattr(environment, name).clone() for name in (
        "step_count", "_episode_id", "_covered", "_unique_covered", "_cycle_id", "_propellant_used_kg",
        "_had_violation", "_abort_id", "_abort_completed_count",
    )}
    position = state.position_m.clone()
    request = {"mode": "segment_total_nbv", "regions": ["mirror"], "coverage_target": .95}
    first = environment.request_inspection_task(request, state, episode_id=int(environment._episode_id[0]))
    assert first["accepted"] and first["inspection_task_id"] == 1
    for name, expected in protected.items():
        torch.testing.assert_close(getattr(environment, name), expected, rtol=0, atol=0)
    torch.testing.assert_close(state.position_m, position, rtol=0, atol=0)
    assert not environment.segment_planner.visit_covered.any()
    environment.step(state, torch.tensor([20]), step_id=20)
    assert environment.flight_state()["region_visit_coverage"] == 0
    state.position_m[:] = torch.tensor(environment.segment_planner.viewpoints[environment.segment_planner.goal[0]])
    environment.step(state, torch.tensor([30]), step_id=30)
    first_visit = environment.flight_state()["region_visit_id"]
    assert environment._phase[0] == MissionPhase.HOVER
    assert environment.flight_state()["region_visit_coverage"] >= .95
    assert environment._had_violation[0] and environment._abort_id[0] == 2
    for sequence in (2, 3):
        previous_position, previous_steps = state.position_m.clone(), environment.step_count.clone()
        assert environment.request_inspection_task({"mode": "total_nbv"}, state)["accepted"]
        assert environment._phase[0] == MissionPhase.INSPECT
        assert environment.flight_state()["inspection_mode"] == "total_nbv"
        torch.testing.assert_close(state.position_m, previous_position, rtol=0, atol=0)
        torch.testing.assert_close(environment.step_count, previous_steps, rtol=0, atol=0)
        next_task = environment.request_inspection_task(request, state)
        assert next_task["inspection_task_id"] == sequence
        assert environment.segment_planner.visit_id[0, 0] > first_visit
        assert not environment.segment_planner.visit_covered.any()
        assert environment.surface_survey.covered.all()
    history = environment.segment_planner.history(0)
    assert [item["status"] for item in history] == ["completed", "interrupted", "pending"]
    assert [item["visits"][0]["coverage"] for item in history] == [1., 0., 0.]
    assert len({item["visits"][0]["region_visit_id"] for item in history}) == 3


@pytest.mark.parametrize("boundary", ["abort", "manual", "reserve", "close_up", "stale_episode"])
def test_switches_cannot_bypass_safety_or_episode_identity(boundary):
    environment, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    environment.step(state, torch.tensor([10]), step_id=10)
    if boundary == "abort":
        assert environment.request_flight_command("abort", state)["accepted"]
    elif boundary == "manual":
        environment.set_manual_control(True)
    elif boundary == "reserve":
        environment._propellant_reserve[:] = True
    elif boundary == "close_up":
        environment._close_up_active[:] = True
    previous = environment.segment_planner.history(0)
    episode = int(environment._episode_id[0]) + (1 if boundary == "stale_episode" else 0)
    for parameters in ({"mode": "total_nbv"}, {"regions": ["mirror"]}):
        result = environment.request_inspection_task(parameters, state, episode_id=episode)
        assert not result["accepted"]
        assert environment.segment_planner.history(0) == previous
        assert environment.step_count[0] == 10


def test_hover_continue_keeps_visit_identity_until_an_explicit_new_region_command():
    environment, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    environment.step(state, torch.tensor([10]), step_id=10)
    task, visit = environment.flight_state()["inspection_task_id"], environment.flight_state()["region_visit_id"]
    assert environment.request_flight_command("hover", state)["accepted"]
    assert environment.request_flight_command("continue_inspection", state)["accepted"]
    assert environment.flight_state()["inspection_task_id"] == task
    assert environment.flight_state()["region_visit_id"] == visit
    assert environment.request_inspection_task({"regions": ["mirror"]}, state)["accepted"]
    assert environment.segment_planner.task_id[0] > task
    assert environment.segment_planner.visit_id[0, 0] > visit
    assert not environment.segment_planner.visit_covered.any()
