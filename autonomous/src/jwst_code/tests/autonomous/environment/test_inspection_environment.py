"""Tests corresponding to autonomous/environment/test_inspection_environment.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from dataclasses import replace
import numpy as np
import torch
import pytest


def state(position=(25., 0., 0.), count=1):
    return TargetRelativeState(torch.tensor([position]).repeat(count, 1),
                               torch.tensor([[0., 0., 0., 1.]]).repeat(count, 1),
                               torch.zeros(count, 3), torch.zeros(count, 3))

def test_state_sources_use_same_core_without_writing_either_kinematic_input():
    truth, estimate = state((35., 0., 0.)), state((0., 35., 0.))
    environments = [InspectionEnvironment(FreeFlyerConfig(), visual_target_relative_m=(1, 2, 0)) for _ in range(2)]
    inputs = []
    for env, supplied in zip(environments, (truth, estimate)):
        env.reset()
        radial = supplied.position_m / torch.linalg.norm(supplied.position_m, dim=1, keepdim=True)
        env.planner.select_and_lock_goal(torch.tensor([0]), radial, env._covered)
        inputs.append(env.get_controller_inputs(env.build_policy_observation(supplied), supplied))
    assert not torch.allclose(inputs[0]['navigation_goal'], inputs[1]['navigation_goal'])
    torch.testing.assert_close(inputs[1]['pointing_direction'], torch.tensor([[1., -33., 0.]]) / np.sqrt(1090))
    torch.testing.assert_close(inputs[1]['observation'][0, :3], torch.tensor([0., .7, 0.]))
    torch.testing.assert_close(truth.position_m, torch.tensor([[35., 0., 0.]]))
    torch.testing.assert_close(estimate.position_m, torch.tensor([[0., 35., 0.]]))

def test_step_cache_preserves_hold_abort_and_coverage_once_per_step():
    env = InspectionEnvironment(replace(FreeFlyerConfig(), hold_min_steps=2, coverage_target=1.0))
    env.reset()
    env.set_abort_trigger_step(3)
    supplied = state()
    for k in (1, 2, 3):
        env.step(supplied, torch.tensor([k]), step_id=k)
        held = env._hold_steps.clone()
        covered = env._covered.clone()
        goal = env.planner.goal_direction.clone()
        env.step(supplied, torch.tensor([k]), step_id=k)
        torch.testing.assert_close(env._hold_steps, held)
        torch.testing.assert_close(env._covered, covered)
        torch.testing.assert_close(env.planner.goal_direction, goal)
        assert bool(env.build_policy_observation(supplied)[0, 17]) == (k >= 3)
        if k == 2:
            assert bool(env.get_controller_inputs(env.build_policy_observation(supplied), supplied)['inspection_enabled'][0])
    env.reset()
    assert not env._covered.any() and not env._abort_requested.any()
    assert env._phase[0] == MissionPhase.APPROACH

def test_repeat_survey_preserves_motion_latency_and_exact_step_limit():
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, coverage_half_angle_deg=180,
                  coverage_patches=4, view_candidates=4, continuous_inspection=True, episode_length_steps=3)
    env = InspectionEnvironment(cfg)
    env.reset()
    supplied = state()
    pose_before = supplied.position_m.clone()
    for k in range(1, 4):
        action = torch.full((1, 6), .1 * k)
        env.prepare_action(action)
        queue = env._action_buffer.clone()
        env.step(supplied, torch.tensor([k]), step_id=k)
        row = env.get_last_telemetry()
        assert row['cycle_id'][0] == k and row['completed_cycles'][0] == k
        assert row['cycle_completed'][0] and row['coverage_fraction'][0] == 1
        assert not env._covered.any() and env._unique_covered.all()
        assert bool(row['time_out'][0]) == (k == 3)
        torch.testing.assert_close(env._action_buffer, queue)
        torch.testing.assert_close(supplied.position_m, pose_before)
        torch.testing.assert_close(row['applied_action'], torch.full((1, 6), .1 * (k-1)))

def test_terminal_result_survives_native_auto_reset_until_recorded():
    env = InspectionEnvironment(replace(FreeFlyerConfig(), episode_length_steps=1))
    env.reset(seed=13)
    supplied = state((35., 0., 0.))
    env.prepare_action(torch.ones(1, 6))
    env.step(supplied, torch.tensor([1]), step_id=1)
    terminal = {k: v.clone() if torch.is_tensor(v) else v for k, v in env._last_telemetry.items()}
    env.reset(seed=13, preserve_terminal=True)
    # A repeated native reward callback must return the completed step, not
    # accidentally advance coverage against the newly reset body.
    env.step(state((39., 0., 0.)), torch.tensor([0]), step_id=1)
    row = env.get_last_telemetry()
    assert row['step'][0] == 1 and row['episode_id'][0] == 1 and row['time_out'][0]
    torch.testing.assert_close(row['position_m'], terminal['position_m'])
    assert env._terminal_telemetry is None
    env.reset(seed=14)
    assert env.get_last_telemetry() == {}


def test_single_survey_keeps_inspecting_at_full_coverage_without_a_new_mission_cycle():
    cfg = replace(FreeFlyerConfig(), continuous_inspection=False, hold_min_steps=1, episode_length_steps=3)
    env = InspectionEnvironment(cfg)
    env.reset()
    env._covered[:] = True
    env._unique_covered[:] = True
    supplied = state()
    for step in range(1, 4):
        env.step(supplied, torch.tensor([step]), step_id=step)
        row = env.get_last_telemetry()
        assert row['phase_id'][0] == int(MissionPhase.INSPECT)
        assert row['coverage_fraction'][0] == row['unique_coverage_fraction'][0] == 1
        assert row['cycle_id'][0] == 1 and row['completed_cycles'][0] == 0
        assert not row['cycle_completed'][0] and not row['abort_requested'][0]
        assert not row['corridor_violation'][0] and not row['keepout_violation'][0]
        assert bool(row['time_out'][0]) == (step == 3)
    assert env._covered.all() and env._unique_covered.all()
    torch.testing.assert_close(supplied.position_m, torch.tensor([[25., 0., 0.]]))

def test_partial_reset_does_not_clear_other_environment_history():
    env = InspectionEnvironment(FreeFlyerConfig(), num_envs=2)
    env.reset()
    env.prepare_action(torch.ones(2, 6))
    env._covered[1, 0] = True
    goal = env.planner.goal_direction[1].clone()
    env.reset(torch.tensor([0]), preserve_terminal=True)
    assert not env._action_buffer[:, 0].any()
    assert env._action_buffer[:, 1].any() and env._covered[1, 0]
    torch.testing.assert_close(env.planner.goal_direction[1], goal)


def test_multiple_retreats_preserve_coverage_and_use_current_return_position():
    """Exercise two complete maneuvers, invalid requests, fixed planes and history within one episode."""
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1)
    env = InspectionEnvironment(cfg)
    env.reset(seed=42)
    supplied = state()
    supplied.linear_velocity_mps[0, 1] = .4
    env.step(supplied, torch.tensor([1]), step_id=1)
    env._unique_covered[:] = True
    # close_up (C.4) is an operator command during INSPECT, like hover.
    assert env.flight_state()["available_commands"] == ["abort", "hover", "close_up"]

    for abort_id in (1, 2):
        covered_before = env._covered.clone()
        assert env.request_flight_command("abort", supplied, episode_id=1, abort_id=abort_id-1)["accepted"]
        assert not env.request_flight_command("abort", supplied)["accepted"]
        assert not env.request_flight_command("return_to_inspect", supplied)["accepted"]
        env.step(supplied, torch.tensor([abort_id*10]), step_id=abort_id*10)
        row = env.get_last_telemetry()
        assert row["abort_trigger_event"][0] and not row["task_success"][0]
        arrived = state((cfg.abort_orbit_radius_m, 0., 0.))
        env.step(arrived, torch.tensor([abort_id*10+1]), step_id=abort_id*10+1)
        assert env._phase[0] == MissionPhase.OUTER_ORBIT
        row = env.get_last_telemetry()
        assert not row["abort_completed_event"][0] and not row["task_success"][0]
        plane = env._orbit_normal.clone()
        torch.testing.assert_close(plane, torch.tensor([[0., 0., 1.]]))
        around = state((0., cfg.abort_orbit_radius_m, 0.))
        around.linear_velocity_mps[0, 0] = -.4  # Completion requires actual tangential cruising.
        env.step(around, torch.tensor([abort_id*10+2]), step_id=abort_id*10+2)
        row = env.get_last_telemetry()
        assert row["abort_completed_event"][0] and row["task_success"][0]
        torch.testing.assert_close(env._orbit_normal, plane)
        torch.testing.assert_close(env._covered, covered_before)
        assert not env.planner.goal_reached_event.any()
        assert not env.request_flight_command("abort", around)["accepted"]
        assert env.request_flight_command("return_to_inspect", around, episode_id=1, abort_id=abort_id)["accepted"]
        assert not env.request_flight_command("abort", around)["accepted"]
        from autonomous.controllers.scripted_controller import ScriptedFlightController

        inputs = env.get_controller_inputs(env.build_policy_observation(around), around)
        action = ScriptedFlightController(cfg).act(**inputs)
        assert action[0, 1] < 0 and action[0, 0] > 0  # Inward from current Y; brake the existing negative-X cruise.
        env.step(supplied, torch.tensor([abort_id*10+3]), step_id=abort_id*10+3)
        assert env._phase[0] == MissionPhase.INSPECT
        assert env._abort_completed_count[0] == abort_id
        assert env._unique_covered.all()
    assert not env.request_flight_command("abort", supplied, episode_id=0, abort_id=2)["accepted"]


@pytest.mark.parametrize("phase", list(MissionPhase))
@pytest.mark.parametrize("command", ["abort", "return_to_inspect", "hover", "continue_inspection"])
def test_displayed_commands_match_core_acceptance_for_every_phase(phase, command):
    """The UI-facing availability and real command boundary must agree, including unavailable phases."""
    env = InspectionEnvironment(FreeFlyerConfig())
    env.reset()
    env._phase[:] = int(phase)
    available = env.flight_state()["available_commands"]
    result = env.request_flight_command(command, state())
    assert result["accepted"] == (command in available)


def test_hover_locks_request_position_and_preserves_goal_until_repeated_continue_or_abort():
    """Freeze the accepted physical target, not a later drifted state; retain history and the locked NBV goal."""
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1)
    env = InspectionEnvironment(cfg)
    env.reset()
    supplied = state()
    env.step(supplied, torch.tensor([1]), step_id=1)
    original_goal = env.planner.goal_direction.clone()
    for step in (2, 5):
        anchor = supplied.position_m.clone()
        assert env.request_flight_command("hover", supplied)["accepted"]
        assert not env.request_flight_command("hover", supplied)["accepted"]
        supplied.position_m[0, 1] += .2
        for current_step in (step, step + 1):
            env.step(supplied, torch.tensor([current_step]), step_id=current_step)
            inputs = env.get_controller_inputs(env.build_policy_observation(supplied), supplied)
            torch.testing.assert_close(inputs["hover_position_m"], anchor)
            inputs["hover_position_m"].zero_()  # A caller must not modify the core's retained anchor.
            torch.testing.assert_close(env._hover_position_m, anchor)
            torch.testing.assert_close(env.planner.goal_direction, original_goal)
            assert env._phase[0] == MissionPhase.HOVER and not env.planner.goal_reached_event.any()
        history = env._unique_covered.clone()
        assert env.request_flight_command("continue_inspection", supplied)["accepted"]
        assert not env.request_flight_command("continue_inspection", supplied)["accepted"]
        assert env._phase[0] == MissionPhase.INSPECT and not env._hover_position_m.any()
        torch.testing.assert_close(env._unique_covered, history)
    assert env.request_flight_command("hover", supplied)["accepted"]
    assert env.request_flight_command("abort", supplied)["accepted"]
    assert env._phase[0] == MissionPhase.ABORT and env._abort_id[0] == 1
    assert not env._hover_position_m.any()


def test_hover_defers_full_coverage_rollover_without_disabling_safety_or_partial_reset():
    """Hold a full-coverage view without cycling NBV; safety and selected-episode reset remain active."""
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, coverage_half_angle_deg=180)
    env = InspectionEnvironment(cfg, num_envs=2)
    env.reset()
    supplied = state(count=2)
    env.step(supplied, torch.tensor([1, 1]), step_id=1)
    assert env.request_flight_command("hover", supplied)["accepted"]
    goals = env.planner.goal_direction.clone()
    for step in range(2, 5):
        env.step(supplied, torch.tensor([step, step]), step_id=step)
        row = env.get_last_telemetry()
        assert (row["phase_id"] == MissionPhase.HOVER).all()
        assert not row["cycle_completed"].any() and row["unique_coverage_fraction"].eq(1).all()
        if step > 2:
            assert not row["new_coverage"].any()
        torch.testing.assert_close(env.planner.goal_direction, goals)
    supplied.position_m[0, 0] = cfg.max_range_m + 1
    _, terminated, _ = env.step(supplied, torch.tensor([5, 5]), step_id=5)
    assert terminated[0] and not terminated[1]
    anchor = env._hover_position_m[1].clone()
    env.reset(torch.tensor([0]))
    assert not env._hover_position_m[0].any()
    torch.testing.assert_close(env._hover_position_m[1], anchor)
    assert env._phase[1] == MissionPhase.HOVER


@pytest.mark.parametrize("initial_velocity", [(0., .4, 0.), (.25, -.2, .1)])
@pytest.mark.parametrize("anchor_radius", [24.5, 25.0, 25.5])
def test_hover_brakes_drift_and_returns_to_click_position_under_delayed_force(initial_velocity, anchor_radius):
    """Integrate real Scripted forces on CPU: drift first, then recover the original target, without teleporting."""
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=900)
    env = InspectionEnvironment(cfg)
    env.reset(seed=17)
    supplied = state((anchor_radius, 0., 0.))
    supplied.linear_velocity_mps[0] = torch.tensor(initial_velocity)
    env.step(supplied, torch.tensor([1]), step_id=1)
    assert env.request_flight_command("hover", supplied)["accepted"]
    anchor = supplied.position_m.clone()
    controller = ScriptedFlightController(cfg)
    maximum_drift = 0.0
    for step in range(2, 802):
        observation = env.build_policy_observation(supplied)
        force, _ = env.prepare_action(controller.act(**env.get_controller_inputs(observation, supplied)))
        previous_velocity = supplied.linear_velocity_mps.clone()
        supplied.linear_velocity_mps.add_(force * (cfg.dt_s / cfg.mass_kg))
        supplied.position_m.add_(supplied.linear_velocity_mps * cfg.dt_s)
        _, terminated, truncated = env.step(supplied, torch.tensor([step]), step_id=step)
        assert not terminated.any() and not truncated.any()
        maximum_velocity_change = cfg.max_thrust_n / cfg.mass_kg * cfg.dt_s
        assert (supplied.linear_velocity_mps - previous_velocity).abs().max() <= maximum_velocity_change + 1e-6
        maximum_drift = max(maximum_drift, float((supplied.position_m - anchor).norm()))
        torch.testing.assert_close(env._hover_position_m, anchor)
    assert maximum_drift > .2
    assert (supplied.position_m - anchor).norm() < .03
    assert supplied.linear_velocity_mps.norm() < .01
    assert env._phase[0] == MissionPhase.HOVER


@pytest.mark.parametrize("violation", ["velocity", "angular_velocity", "corridor", "keepout", "outside"])
def test_later_violation_revokes_success_and_recovery_does_not_erase_history(violation):
    """Success is cumulative evaluation, not a latched flag or an early completion signal."""
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=10)
    env = InspectionEnvironment(cfg)
    env.reset()
    env._unique_covered[:] = True
    normal = state()
    _, terminated, truncated = env.step(normal, torch.tensor([1]), step_id=1)
    assert env.get_last_telemetry()["task_success"][0] and not terminated[0] and not truncated[0]
    bad = state()
    if violation == "velocity":
        bad.linear_velocity_mps[0, 0] = cfg.velocity_limit_mps + .1
    elif violation == "angular_velocity":
        bad.angular_velocity_radps[0, 0] = cfg.angular_velocity_limit_radps + .1
    else:
        bad.position_m[0] = torch.tensor({"corridor": (0., 35., 0.), "keepout": (19., 0., 0.),
                                        "outside": (51., 0., 0.)}[violation])
    env.step(bad, torch.tensor([2]), step_id=2)
    assert not env.get_last_telemetry()["task_success"][0]
    env.step(normal, torch.tensor([3]), step_id=3)
    assert not env.get_last_telemetry()["task_success"][0]


def test_two_abort_return_cycles_with_integrated_force_and_action_latency():
    """Integrate CPU translation under real delayed forces; this is a controller test, not an Isaac substitute."""
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    cfg = replace(FreeFlyerConfig(), episode_length_steps=6000, hold_min_steps=5)
    env = InspectionEnvironment(cfg)
    env.reset(seed=7)
    controller = ScriptedFlightController(cfg)
    supplied = state()
    supplied.linear_velocity_mps[0, 1] = 0.3
    env._phase[:] = MissionPhase.INSPECT
    retreat_count = orbit_steps = 0
    fixed_normal = None
    previous_phase = "inspect"
    return_position = None
    transitions = []
    for step in range(1, 6001):
        phase = env.flight_state()["phase"]
        if phase == "inspect" and retreat_count < 2:
            assert env.request_flight_command("abort", supplied)["accepted"]
            retreat_count += 1
        if phase == "outer_orbit":
            orbit_steps += 1
            torch.testing.assert_close(env._orbit_normal, fixed_normal)
            assert not env.planner.goal_reached_event.any()
            if orbit_steps == 600:
                return_position = supplied.position_m.clone()
                assert env.request_flight_command("return_to_inspect", supplied)["accepted"]
                orbit_steps = 0
        observation = env.build_policy_observation(supplied)
        force, _ = env.prepare_action(controller.act(**env.get_controller_inputs(observation, supplied)))
        supplied.linear_velocity_mps.add_(force * (cfg.dt_s / cfg.mass_kg))
        supplied.position_m.add_(supplied.linear_velocity_mps * cfg.dt_s)
        _, terminated, truncated = env.step(supplied, torch.tensor([step]), step_id=step)
        assert not terminated.any() and not truncated.any()
        assert cfg.keepout_m < supplied.position_m.norm() < cfg.max_range_m
        phase = env.flight_state()["phase"]
        if phase != previous_phase:
            transitions.append(phase)
            previous_phase = phase
            if phase == "outer_orbit":
                fixed_normal = env._orbit_normal.clone()
                assert abs(float(supplied.position_m.norm()) - cfg.abort_orbit_radius_m) <= cfg.standoff_tolerance_m
            if phase == "inspect":
                assert abs(float(supplied.position_m.norm()) - cfg.standoff_m) <= cfg.standoff_tolerance_m
                radial_speed = (supplied.position_m * supplied.linear_velocity_mps).sum() / supplied.position_m.norm()
                assert abs(float(radial_speed)) <= 0.1
                assert return_position is not None and supplied.position_m[0, 1] > 1.0
                if retreat_count == 2:
                    break
    assert transitions == ["abort", "outer_orbit", "return", "inspect"] * 2
    assert env._abort_id[0] == env._abort_completed_count[0] == 2
