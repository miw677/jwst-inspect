"""Core mode switching preserves original Total guidance and separates every fresh regional visit."""
import math

import numpy as np
import pytest
import torch

from autonomous.controllers.manual_controller import ManualFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, Maneuver, MissionPhase, TargetRelativeState
from autonomous.environment.flight_math import rotation_matrix_to_quaternion_xyzw
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from autonomous.environment.surface_survey import COMPONENT_VISIBILITY_PROFILE, SurveyGeometry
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
    adaptive = SegmentScriptedFlightController(switchable.mission_cfg, regional_module=switchable.regional)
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
    assert switchable.segment_planner is None and switchable.regional.observer is None


def test_repeated_total_region_switching_keeps_flight_and_history_but_starts_new_visits_at_zero():
    environment, state = ready_environment(region_history_enabled=True)
    environment.step(state, torch.tensor([10]), step_id=10)
    assert environment.regional.observer.covered.all()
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
        assert environment.regional.observer.covered.all()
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


def test_regional_manual_recovery_preserves_partial_visit_and_rejoins_its_calibrated_view():
    """Use two actual sides to distinguish passive manual observations from resumed fresh-visit credit."""
    triangles = [[[i - 4, 0, 1], [i - 3.5, 0, 1], [i - 4, .5, 1]] for i in range(8)]
    triangles += [[[i - 4, 0, -1], [i - 4, .5, -1], [i - 3.5, 0, -1]] for i in range(8)]
    geometry = SurveyGeometry.from_triangles(
        triangles, list(range(8)) * 2, [False] * 16, camera_rotation=np.eye(3),
        camera_offset_m=np.zeros(3), tan_half_fov=[1, 1], focal_pixels=[5000, 5000], provenance={},
        samples_per_region=8, region_names=SEGMENT_REGIONS, visibility_profile=COMPONENT_VISIBILITY_PROFILE,
    )
    cfg = FreeFlyerConfig(inspection_mode="segment_total_nbv", segment_regions=("mirror",),
                         region_history_enabled=True, hold_min_steps=5)
    environment = InspectionEnvironment(cfg, survey_geometry=geometry)
    environment.reset(seed=73)
    environment.enable_interactive_recovery()
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    for step in (10, 20):
        environment.step(state, torch.tensor([step]), step_id=step)
    planner = environment.segment_planner
    assert planner.visit_covered.sum() == 4 and not planner.completed[0]
    identity = (int(planner.task_id[0]), int(planner.visit_id[0, 0]), environment.flight_state()["episode_id"])
    before_manual = planner.visit_covered.copy()
    directional = environment._unique_covered.clone()
    automatic = SegmentScriptedFlightController(cfg, regional_module=environment.regional)
    manual = ManualFlightController(cfg)
    inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
    manual.handle("manual", {}, inputs)
    environment.set_manual_control(manual.active)

    # Controlled state fixtures test bookkeeping, not a claimed physically flown half-orbit.
    state.position_m[:, 2] = -25.
    state.quaternion_xyzw[:] = torch.tensor([[1., 0., 0., 0.]])
    for step in (30, 40):
        environment.step(state, torch.tensor([step]), step_id=step)
    np.testing.assert_array_equal(planner.visit_covered, before_manual)
    assert environment.regional.observer.covered[0, planner.masks[0]].all()
    assert environment.flight_state()["phase"] == "inspect" and not planner.completed[0]
    assert not environment.request_inspection_task({"mode": "total_nbv"}, state)["accepted"]

    assert environment.request_manual_recovery(state)["accepted"]
    assert manual.handle("automatic", {}, inputs)
    environment.set_manual_control(manual.active)
    automatic.reset()  # The shared loop resets controller memory, never the core's task or visit.
    events = set()
    for step in range(41, cfg.episode_length_steps + 1):
        inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
        action = manual.recovery_action(inputs)
        before = state.position_m.clone()
        force, _ = environment.prepare_action(action)
        state.linear_velocity_mps.add_(force * cfg.dt_s / cfg.mass_kg)
        state.position_m.add_(state.linear_velocity_mps * cfg.dt_s)
        assert torch.isfinite(action).all() and float(action.abs().max()) <= 1
        assert float((state.position_m - before).norm()) < cfg.velocity_limit_mps * cfg.dt_s
        _, done, timeout = environment.step(state, torch.tensor([step]), step_id=step)
        assert not done[0] and not timeout[0]
        flight = environment.flight_state()
        events.add(flight["recovery_state"])
        assert (int(planner.task_id[0]), int(planner.visit_id[0, 0]), flight["episode_id"]) == identity
        if flight["recovery_state"] == "completed":
            break
        np.testing.assert_array_equal(planner.visit_covered, before_manual)
    assert events == {"retreat", "return", "completed"}
    assert flight["phase"] == "inspect" and np.all(planner.visit_covered | ~before_manual)
    assert torch.all(environment._unique_covered | ~directional)
    automatic.reset()
    inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
    assert torch.isfinite(automatic.act(**inputs)).all()
    assert (int(planner.task_id[0]), int(planner.visit_id[0, 0])) == identity[:2]
    assert not planner.completed[0], "Recovery arrival alone cannot replace arrival at the selected part view"

    goal = planner.goal[0]
    state.position_m[:] = torch.tensor(planner.viewpoints[goal], dtype=state.position_m.dtype)
    rotation = torch.tensor(planner._candidate_rotation(goal), dtype=state.position_m.dtype)[None]
    state.quaternion_xyzw[:] = rotation_matrix_to_quaternion_xyzw(rotation)
    state.linear_velocity_mps.zero_()
    environment.step(state, torch.tensor([step + 10]), step_id=step + 10)
    assert planner.completed[0] and environment.flight_state()["phase"] == "hover"
    assert planner.history(0)[0]["visits"][0]["completion_view"]["target_visible"]


def test_completed_region_abort_return_rejoins_part_before_hover_without_reopening_visit():
    """Completed work survives retreat, while the next Hover still requires the original clear part view."""
    environment, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",),
                                           hold_min_steps=2)
    environment.step(state, torch.tensor([10]), step_id=10)
    planner = environment.segment_planner
    goal = planner.goal[0]
    state.position_m[:] = torch.tensor(planner.viewpoints[goal])
    environment.step(state, torch.tensor([20]), step_id=20)
    assert planner.completed[0] and environment.flight_state()["phase"] == "hover"
    history = planner.history(0)
    assert not environment.request_flight_command("continue_inspection", state)["accepted"]
    assert environment.request_flight_command("abort", state)["accepted"]
    state.position_m[:] = torch.tensor([[environment.mission_cfg.abort_orbit_radius_m, 0., 0.]])
    state.linear_velocity_mps[:] = torch.tensor([[0., environment.mission_cfg.maneuver_cruise_speed_mps, 0.]])
    environment.step(state, torch.tensor([30]), step_id=30)
    assert environment.flight_state()["phase"] == "outer_orbit"
    assert environment.request_flight_command("return_to_inspect", state)["accepted"]
    state.position_m[:] = torch.tensor([[environment.mission_cfg.standoff_m, 0., 0.]])
    state.linear_velocity_mps.zero_()
    for step in (40, 50):
        environment.step(state, torch.tensor([step]), step_id=step)
    assert environment.flight_state()["phase"] == "inspect"
    assert planner.history(0) == history and planner.completed[0]
    state.position_m[:] = torch.tensor(planner.viewpoints[goal])
    environment.step(state, torch.tensor([60]), step_id=60)
    assert environment.flight_state()["phase"] == "hover"
    assert planner.history(0) == history and not planner.visit_completed_event[0]
    torch.testing.assert_close(environment._hover_position_m, state.position_m)


def test_live_regional_inputs_carry_the_exact_attitude_the_segment_controller_commands(monkeypatch):
    environment, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    environment.step(state, torch.tensor([10]), step_id=10)
    planner = environment.segment_planner
    assert planner.active[0] and planner.goal[0] >= 0
    controller = SegmentScriptedFlightController(environment.mission_cfg, regional_module=environment.regional)
    captured = []

    def capture_attitude(observation, desired, **kwargs):
        captured.append(desired.clone())
        return torch.zeros((len(observation), 3), dtype=observation.dtype)

    monkeypatch.setattr(controller, "torque_for_attitude", capture_attitude)
    for roll in (.2, 2.4):
        state.quaternion_xyzw[:] = torch.tensor([[math.sin(roll / 2), 0., 0., math.cos(roll / 2)]])
        inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
        assert inputs["region_mode"].tolist() == [True] and inputs["target_attitude_valid"].tolist() == [True]
        controller.reset()
        controller.act(**inputs)
        assert torch.equal(captured[-1], inputs["target_attitude"])
    assert not environment.attitude_polar_cap.any()  # live rows are not training rows
    # Retreat keeps the task (mode bit) but returns attitude to the Total law.
    assert environment.request_flight_command("abort", state)["accepted"]
    inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
    assert inputs["region_mode"].tolist() == [True] and inputs["target_attitude_valid"].tolist() == [False]
    torch.testing.assert_close(inputs["target_attitude"], torch.tensor([[0., 0., 0., 1.]]), rtol=0, atol=0)


def test_component_task_replacing_an_unsettled_hover_is_marked_as_a_continue_interrupt():
    environment, state = ready_environment(inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    environment.step(state, torch.tensor([10]), step_id=10)
    state.linear_velocity_mps[:] = torch.tensor([[.3, 0., 0.]])
    assert environment.request_flight_command("hover", state)["accepted"]
    environment.step(state, torch.tensor([11]), step_id=11)
    assert int(environment._pending_maneuver[0]) == Maneuver.HOVER
    assert environment.request_inspection_task({"regions": ["sunshield"]}, state)["accepted"]
    environment.step(state, torch.tensor([12]), step_id=12)
    telemetry = environment.get_last_telemetry()
    assert telemetry["hover_superseded_event"].tolist() == [True]
    assert telemetry["hover_superseded_command"].tolist() == [1]
