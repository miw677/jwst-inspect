"""Check physical authority, pulse impulse, delay, reset and coordinate conversion independently of policy."""
from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.thruster_actuation import ThrusterActuation, actuator_envelope
from interface.group1.group1_inspector import PROFILE, inspector_mission


def test_coupled_body_wrench_is_realized_by_nonnegative_bounded_valves():
    model = PROFILE['thruster_model']
    force, torque = actuator_envelope(model)
    np.testing.assert_allclose(model['axis_limits'][:6], [.2, .2, .125, .125, math.sqrt(3)*.025, math.sqrt(3)*.025])
    engine = ThrusterActuation(model, 512, .1, 'cpu')
    generator = torch.Generator().manual_seed(41)
    vectors = torch.randn(512, 2, 3, generator=generator)
    vectors /= vectors.norm(dim=2, keepdim=True)
    vectors *= torch.tensor([force, torque])[None, :, None]
    request = vectors.flatten(1)
    duty = engine.allocate(request)
    assert torch.all((duty >= 0) & (duty <= 1))
    torch.testing.assert_close(duty @ engine.matrix.T, request, atol=2e-8, rtol=2e-6)
    excessive = engine.allocate(request * 100)
    assert excessive.min() >= 0 and excessive.max() <= 1
    # A modified certificate or a fictitious available force cannot bypass the same runtime contract.
    broken = deepcopy(model)
    broken['axis_duty_cycles'][0][0] += .2
    with pytest.raises(ValueError, match='certificate'):
        actuator_envelope(broken)
    mission = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    with pytest.raises(ValueError, match='envelope'):
        replace(mission, max_thrust_n=force * 1.01)


def test_fractional_delay_minimum_pulses_and_fuel_balance():
    model = PROFILE['thruster_model']
    engine = ThrusterActuation(model, 2, .1, 'cpu')
    request = torch.zeros(2, 6)
    request[:, 2] = .01
    duty = engine.allocate(request)
    impulse = torch.zeros(2, 6)
    total_on = torch.zeros(2, 28, dtype=torch.float64)
    for _ in range(100):
        actual = engine.advance(request)
        ticks = engine.on_time_s / engine.pulse_s
        torch.testing.assert_close(ticks, ticks.round(), atol=2e-6, rtol=0)
        assert engine.on_time_s.max() <= .1 + 1e-8
        impulse += actual * .1
        total_on += engine.on_time_s.double()
    # 10 s commanded, minus the 0.05 s initial valve delay; only one residual pulse per head can be missing.
    expected_on = duty.double() * 9.95
    assert torch.all((expected_on - total_on).abs() <= engine.pulse_s.double() + 2e-6)
    expected_fuel = (total_on * engine.thrust.double()).sum(dim=1) / (60 * 9.80665)
    torch.testing.assert_close(2 - engine.fuel_kg, expected_fuel, atol=1e-12, rtol=1e-8)
    torch.testing.assert_close(impulse.double(), total_on @ engine.matrix.double().T, atol=2e-7, rtol=1e-5)
    remaining = engine.fuel_kg[1].clone()
    engine.reset(torch.tensor([0]))
    assert engine.fuel_kg[0] == 2 and engine.fuel_kg[1] == remaining
    assert engine.residual_s[0].count_nonzero() == engine.delay[:, 0].count_nonzero() == 0
    engine.fuel_kg[:] = 0
    assert not engine.advance(request).any()
    assert engine.exhausted.all()


def test_body_rotation_and_control_latency_use_actual_wrench():
    mission = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    environment = InspectionEnvironment(mission, num_envs=1, device='cpu')
    command = torch.tensor([[.5, 0, 0, 0, 0, 0]])
    identity = torch.tensor([[0., 0., 0., 1.]])
    rotated = torch.tensor([[0., 0., math.sqrt(.5), math.sqrt(.5)]])
    first, _ = environment.prepare_action(command, identity)
    assert first.count_nonzero() == 0  # One complete control-step transport delay precedes valve delay.
    for _ in range(10):
        force, torque = environment.prepare_action(command, identity)
    turned_force, turned_torque = environment.physical_wrench(rotated)
    torch.testing.assert_close(turned_force[:, 1], force[:, 0], atol=1e-7, rtol=0)
    torch.testing.assert_close(turned_force[:, 0], -force[:, 1], atol=1e-7, rtol=0)
    assert turned_torque.norm() < 2e-4  # Quantized pulses may introduce a small moment ripple.
    torch.testing.assert_close(environment._applied_actions[:, :3] * mission.max_thrust_n, turned_force)


def test_braking_uses_the_explicit_physical_budget():
    from autonomous.environment.parameter_settings import build_scripted_config, experiment_mission
    from autonomous.environment.definitions import ScriptedControllerConfig
    mission = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    base = build_scripted_config(mission, ScriptedControllerConfig(), None)
    reduced = replace(mission, max_thrust_n=mission.max_thrust_n / 2)
    slow = build_scripted_config(reduced, ScriptedControllerConfig(), None)
    delay_distance = mission.velocity_limit_mps * .25 + .1
    assert base.braking_distance_m == pytest.approx(5.)
    assert slow.braking_distance_m - delay_distance == pytest.approx(2*(base.braking_distance_m-delay_distance))
    assert base.abort_speed_mps <= mission.velocity_limit_mps < .03
    with pytest.raises(ValueError, match='envelope'):
        experiment_mission(mission, {'parameters': {'max_thrust_n': 1.}})


def test_physical_maneuver_gates_require_real_settling_and_frozen_time_limits():
    from autonomous.environment.definitions import MissionPhase
    from autonomous.environment.task_rules import evaluate_safety_and_outcome
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from autonomous.behavior_cloning.p1_automl_search import example_settings, validate_settings

    mission = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    assert mission.settled_speed_tolerance_mps == pytest.approx(mission.velocity_limit_mps * .05)
    common = dict(phase=np.array([int(MissionPhase.ABORT)]), abort_requested=np.array([True]),
                  range_m=np.array([mission.abort_orbit_radius_m]), corridor_angle_deg=np.array([0.]), cfg=mission)
    moving = evaluate_safety_and_outcome(**common, speed_mps=np.array([.01]), radial_velocity_mps=np.array([.01]))
    stopped = evaluate_safety_and_outcome(**common, speed_mps=np.array([.0001]), radial_velocity_mps=np.array([.0001]))
    assert not moving.abort_success[0] and stopped.abort_success[0]
    limits = AcceptanceLimits.for_mission(mission)
    assert limits.hover_speed_tolerance_mps == mission.settled_speed_tolerance_mps
    assert limits.maximum_abort_seconds > 180
    assert limits.maximum_hover_settle_seconds > 120
    study = example_settings()
    assert study['limits']['maximum_abort_seconds'] == 180
    assert study['limits']['maximum_hover_settle_seconds'] == 120
    assert validate_settings(study) == study
    study['bounds']['max_thrust_n'][1] = 100
    with pytest.raises(ValueError, match='max_thrust_n'):
        validate_settings(study)
