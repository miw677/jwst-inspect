"""Finite-force CPU recovery and strict safety boundaries; these are not native PhysX contact tests."""
from dataclasses import replace

import pytest
import torch

from autonomous.controllers.manual_controller import ManualFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState, TerminationCode
from autonomous.environment.inspection_environment import InspectionEnvironment


def state(radius, speed=0.):
    return TargetRelativeState(torch.tensor([[radius, 0., 0.]], dtype=torch.float32),
                               torch.tensor([[0., 0., 0., 1.]]), torch.tensor([[speed, 0., 0.]]),
                               torch.zeros((1, 3)))


def test_keepout_tolerance_requires_current_manual_ownership_and_preserves_failure_history():
    task = InspectionEnvironment(FreeFlyerConfig())
    task.reset()
    task.enable_interactive_recovery()
    current = state(19.)
    assert bool(task.step(current, torch.tensor([1]), step_id=1)[1][0])
    task.reset()
    task.set_manual_control(True)
    assert not bool(task.step(current, torch.tensor([1]), step_id=2)[1][0])
    row = task.get_last_telemetry()
    assert bool(row['keepout_violation'][0]) and bool(row['safety_failed'][0])
    assert row['termination_code'][0] == TerminationCode.NONE
    assert task.flight_state()['recovery_state'] == 'idle'  # No automatic takeover.
    task.set_manual_control(False)
    assert bool(task.step(current, torch.tensor([2]), step_id=3)[1][0])
    strict = InspectionEnvironment(FreeFlyerConfig())
    strict.reset()
    strict.set_manual_control(True)
    assert bool(strict.step(current, torch.tensor([1]), step_id=1)[1][0])


@pytest.mark.parametrize('radius,speed,lateral', [(19., -.2, .15), (40., .2, -.15)])
def test_requested_recovery_uses_finite_force_retreats_returns_and_keeps_episode_history(radius, speed, lateral):
    cfg = replace(FreeFlyerConfig(), episode_length_steps=12000, hold_min_steps=5,
                  continuous_inspection=False, latency_steps=1)
    task, controller = InspectionEnvironment(cfg), ManualFlightController(cfg)
    task.reset(seed=12)
    task.enable_interactive_recovery()
    task.set_manual_control(True)
    current = state(radius, speed)
    current.linear_velocity_mps[0, 2] = lateral
    task._covered[:, :10] = True
    task._unique_covered[:, :10] = True
    episode_id = task.flight_state()['episode_id']
    _, done, _ = task.step(current, torch.tensor([1]), step_id=1)
    assert not done[0]
    accepted = task.request_manual_recovery(current)
    assert accepted['accepted'] and accepted['recovery_id'] == 1
    assert not task.request_manual_recovery(current)['accepted']
    with pytest.raises(ValueError, match='recovery'):
        task.set_manual_control(True)
    events, radii = [], []
    for step in range(2, 12001):
        inputs = task.get_controller_inputs(task.build_policy_observation(current), current)
        action = controller.recovery_action(inputs)
        previous = current.position_m.clone()
        force, _ = task.prepare_action(action)
        current.linear_velocity_mps.add_(force * cfg.dt_s / cfg.mass_kg)
        current.position_m.add_(current.linear_velocity_mps * cfg.dt_s)
        assert (current.position_m - previous).norm() < cfg.velocity_limit_mps * cfg.dt_s
        _, done, timeout = task.step(current, torch.tensor([step]), step_id=step)
        record = task.get_last_telemetry()
        if record['recovery_event']:
            events.append(record['recovery_event'])
        radii.append(float(current.position_m.norm()))
        assert not done[0] and not timeout[0]
        if record['recovery_state'] == 'completed':
            break
    assert events == ['start', 'return', 'completed']
    assert step > 50 and task.flight_state()['episode_id'] == episode_id
    assert task.flight_state()['phase'] == 'inspect'
    assert task._unique_covered[:, :10].all() and task._covered[:, :10].all()
    assert abs(radii[-1] - cfg.standoff_m) < cfg.standoff_tolerance_m
    assert max(radii) >= cfg.abort_orbit_radius_m - cfg.standoff_tolerance_m
    assert task.flight_state()['safety_failed'] == (radius < cfg.keepout_m)
    current.position_m[:] = torch.tensor([[19., 0., 0.]])
    assert task.step(current, torch.tensor([step + 1]), step_id=step + 1)[1][0]


def test_recovery_deadline_budget_contact_and_outside_range_are_not_success():
    cfg = replace(FreeFlyerConfig(), episode_length_steps=5)
    task = InspectionEnvironment(cfg)
    task.reset()
    task.enable_interactive_recovery(timeout_seconds=1.)
    assert not task.request_manual_recovery(state(30.))['accepted']
    task.set_manual_control(True)
    assert task.request_manual_recovery(state(30.))['accepted']
    task.step(state(30.), torch.tensor([5]), step_id=5)
    row = task.get_last_telemetry()
    assert row['recovery_state'] == 'failed' and 'budget' in row['recovery_failure']
    assert row['termination_code'][0] == TerminationCode.RECOVERY_FAILED
    task.reset()
    task.set_episode_step_limit(100)
    task.set_manual_control(True)
    assert task.request_manual_recovery(state(30.))['accepted']
    assert task.step(state(30.), torch.tensor([11]), step_id=11)[1][0]
    assert task.get_last_telemetry()['recovery_failure'] == 'Recovery timed out'
    task.reset()
    task.set_manual_control(True)
    task.update_collision_observation(None, False)
    task.step(state(30.), torch.tensor([1]), step_id=1)
    assert task.get_last_telemetry()['collision_detected'] is None
    task.update_collision_observation(True, True)
    assert not task.step(state(30.), torch.tensor([2]), step_id=2)[1][0]
    assert task.get_last_telemetry()['safety_failed'][0]
    task.update_collision_observation(False, True)
    task.step(state(30.), torch.tensor([3]), step_id=3)
    assert task.get_last_telemetry()['safety_failed'][0]
    assert task.step(state(51.), torch.tensor([4]), step_id=4)[1][0]
    task.reset()
    task.update_collision_observation(True, True)
    assert task.step(state(30.), torch.tensor([1]), step_id=5)[1][0]
    assert task.get_last_telemetry()['termination_code'][0] == TerminationCode.COLLISION


@pytest.mark.parametrize('bad', ['position', 'quaternion', 'center'])
def test_invalid_state_hard_stops_even_during_manual_control(bad):
    task = InspectionEnvironment(FreeFlyerConfig())
    task.reset()
    task.enable_interactive_recovery()
    task.set_manual_control(True)
    current = state(30.)
    if bad == 'position':
        current.position_m[0, 0] = float('nan')
    elif bad == 'center':
        current.position_m.zero_()
        result = task.request_manual_recovery(current)
        assert not result['accepted'] and 'cannot be recovered' in result['reason']
    else:
        current.quaternion_xyzw.zero_()
        assert not task.request_manual_recovery(current)['accepted']
    assert task.step(current, torch.tensor([1]), step_id=1)[1][0]
    assert task.get_last_telemetry()['termination_code'][0] == TerminationCode.INVALID_STATE


def test_native_failure_latches_recovery_outcome_without_inventing_physics_or_contact():
    task = InspectionEnvironment(FreeFlyerConfig())
    task.reset()
    task.enable_interactive_recovery()
    task.set_manual_control(True)
    task.step(state(30.), torch.tensor([1]), step_id=1)
    before = task.get_last_telemetry()
    assert task.request_manual_recovery(state(30.))['accepted']
    status = task.note_runtime_failure('PhysX returned invalid Inspector state')
    assert status['step'] == 1 and status['safety_failed'] is True
    assert status['recovery_state'] == 'failed' and status['recovery_event'] == 'failed'
    assert status['recovery_failure'] == 'PhysX returned invalid Inspector state'
    assert status['collision_detected'] is None
    torch.testing.assert_close(task.get_last_telemetry()['position_m'], before['position_m'])
