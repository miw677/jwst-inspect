"""Tests corresponding to autonomous/controllers/guided_scripted_controller.py.

Guided must equal ScriptedFlightController on rows without guidance and SegmentScriptedFlightController on live
region rows; the guidance inputs are built from the real planner exactly as the environment does.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
from autonomous.environment.definitions import (
    OBS_POSITION, OBS_QUATERNION, FreeFlyerConfig, MissionPhase, ScriptedControllerConfig,
    TargetRelativeState, build_observation,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw, rotation_matrix_to_quaternion_xyzw
from autonomous.environment.parameter_settings import BatchedFlightConfig, CONTROLLER_NAMES, MISSION_PARAMETER_NAMES
from autonomous.environment.segment_nbv_planner import SegmentNBVPlanner
from tests.autonomous.environment.test_segment_nbv_planner import config, witness_geometry

GUIDANCE_KEYS = ("region_mode", "target_attitude_valid", "target_attitude")
FLIGHT_PHASES = (MissionPhase.APPROACH, MissionPhase.HOLD, MissionPhase.INSPECT, MissionPhase.ABORT,
                 MissionPhase.OUTER_ORBIT, MissionPhase.RETURN, MissionPhase.HOVER)


def flight_configs(scene, batched):
    """Return (mission, policy, scalar missions, scalar policies) for four rows; batched configs vary per row."""
    base = FreeFlyerConfig()
    if scene == "inspector":
        from interface.group1.group1_inspector import inspector_mission
        base = inspector_mission(base)
    if not batched:
        return base, ScriptedControllerConfig(), [base] * 4, [ScriptedControllerConfig()] * 4
    missions = [replace(base, max_thrust_n=base.max_thrust_n * (1 + .1 * i),
                        max_torque_nm=base.max_torque_nm * (1 + .1 * i), velocity_limit_mps=.4 + .1 * i,
                        angular_velocity_limit_radps=.09 + .01 * i) for i in range(4)]
    policies = [replace(ScriptedControllerConfig(), radial_gain_per_s=.2 + .1 * i, velocity_gain_per_s=.5 + .2 * i,
                        approach_speed_mps=.2 + .03 * i, orbit_speed_mps=.3 + .02 * i, abort_speed_mps=.2 + .04 * i,
                        attitude_gain_per_s2=.6 + .2 * i, angular_velocity_gain_per_s=.8 + .1 * i,
                        braking_distance_m=1. + i * .2) for i in range(4)]
    mission = BatchedFlightConfig(missions, (*MISSION_PARAMETER_NAMES, "angular_braking_angle_rad",
                                             "maneuver_cruise_speed_mps", "episode_length_steps"), "cpu")
    policy = BatchedFlightConfig(policies, (*CONTROLLER_NAMES, "braking_distance_m", "safety_speed_fraction"), "cpu")
    return mission, policy, missions, policies


def random_inputs(generator, count, mission, *, phases=None, dtype=torch.float64):
    """Controller inputs for near-standoff, turning vehicles in every flight phase (environment key layout)."""
    def unit(columns):
        value = torch.randn(count, columns, generator=generator, dtype=dtype)
        return value / value.norm(dim=1, keepdim=True)
    position = unit(3) * (mission.standoff_m + torch.randn(count, 1, generator=generator, dtype=dtype))
    if phases is None:
        phases = torch.tensor(FLIGHT_PHASES)[torch.randint(len(FLIGHT_PHASES), (count,), generator=generator)]
    observation = build_observation(
        position_m=position, quaternion_xyzw=unit(4),
        linear_velocity_mps=.05 * torch.randn(count, 3, generator=generator, dtype=dtype),
        angular_velocity_radps=.01 * torch.randn(count, 3, generator=generator, dtype=dtype),
        coverage_fraction=torch.zeros(count, dtype=dtype), abort_requested=phases == MissionPhase.ABORT, cfg=mission)
    return {"observation": observation, "navigation_goal": unit(3), "pointing_direction": -position + unit(3),
            "inspection_enabled": phases == MissionPhase.INSPECT, "flight_phase": phases, "orbit_normal": unit(3),
            "hover_position_m": position + .1 * unit(3)}


def total_guidance(count, dtype=torch.float64):
    """The guidance keys of Total rows: no region mode, no valid target, identity attitude."""
    identity = torch.zeros((count, 4), dtype=dtype)
    identity[:, 3] = 1.
    return {"region_mode": torch.zeros(count, dtype=torch.bool),
            "target_attitude_valid": torch.zeros(count, dtype=torch.bool), "target_attitude": identity}


def planner_guidance(planner, mission, observation, phases):
    """Build the keys from the live planner on the controller's own observation, as segment_scripted_controller."""
    raw = observation[:, OBS_QUATERNION]
    current = raw / torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
    position = observation[:, OBS_POSITION] * mission.max_range_m
    valid, rotations = planner.attitude_guidance(position.numpy(), torch.as_tensor(phases).numpy(), current.numpy())
    guidance = total_guidance(len(observation), observation.dtype)
    guidance["region_mode"] = torch.as_tensor(planner.active.copy())
    guidance["target_attitude_valid"] = torch.as_tensor(valid)
    if valid.any():
        rotation = torch.as_tensor(rotations[valid], dtype=observation.dtype)
        guidance["target_attitude"][guidance["target_attitude_valid"]] = rotation_matrix_to_quaternion_xyzw(rotation)
    return guidance


def record_requests(controller):
    """Capture each call's target velocity and target attitude; saturated actions can hide differences."""
    requests = {}
    velocity_law, attitude_law = controller._compute_target_velocity, controller.torque_for_attitude

    def target_velocity(*args, **kwargs):
        requests["velocity"] = velocity_law(*args, **kwargs)
        return requests["velocity"]

    def torque(observation, desired, **kwargs):
        requests["attitude"] = desired.clone()
        return attitude_law(observation, desired, **kwargs)
    controller._compute_target_velocity, controller.torque_for_attitude = target_velocity, torque
    return requests


def assert_same_requests(actual, expected, atol=0):
    for key in ("velocity", "attitude"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=atol)


def region_flight():
    """One live planner with a calibrated mirror view and a real (non-identity) camera mount, +Z optical up."""
    cfg = config(segment_regions=("mirror",), camera_up_axis_body="z")
    planner = SegmentNBVPlanner(witness_geometry(), cfg, 1)
    planner.update([[0., 0., 25.]], [MissionPhase.INSPECT], np.zeros((1, 64), bool), steps=[1])
    assert planner.active[0] and planner.goal[0] >= 0
    return cfg, planner


def shell_inputs(cfg, planner, phase, *, arc_rad=.3, roll=.4, radius_m=25.3, dtype=torch.float64):
    """A vehicle near the standoff shell some arc away from the planner's view, aiming roughly at the target.

    The default radius sits inside the standoff tolerance but outside the 1.25 x keep-out early escape (25 m),
    so INSPECT rows exercise the inspection law rather than the escape override.
    """
    view = torch.as_tensor(planner.viewpoints[planner.goal[0]], dtype=dtype)
    along_x = abs(float(view[0])) >= .9 * float(view.norm())
    reference = torch.tensor([0., 1., 0.] if along_x else [1., 0., 0.], dtype=dtype)
    axis = torch.linalg.cross(view, reference, dim=0)
    axis /= axis.norm()
    position = view * np.cos(arc_rad) + torch.linalg.cross(axis, view, dim=0) * np.sin(arc_rad)
    position *= radius_m / view.norm()
    quaternion = torch.tensor([np.sin(roll / 2), .1, 0., np.cos(roll / 2)], dtype=dtype)
    phases = torch.tensor([phase])
    observation = build_observation(
        position_m=position[None], quaternion_xyzw=(quaternion / quaternion.norm())[None],
        linear_velocity_mps=torch.tensor([[.02, -.01, .0]], dtype=dtype),
        angular_velocity_radps=torch.tensor([[.001, 0., -.002]], dtype=dtype),
        coverage_fraction=torch.zeros(1, dtype=dtype), abort_requested=phases == MissionPhase.ABORT, cfg=cfg)
    return {"observation": observation, "navigation_goal": (view / view.norm())[None],
            "pointing_direction": torch.tensor([[.1, -.2, -1.]], dtype=dtype),
            "inspection_enabled": phases == MissionPhase.INSPECT, "flight_phase": phases,
            "orbit_normal": torch.tensor([[0., 1., 0.]], dtype=dtype), "hover_position_m": position[None]}


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("scene", ["simple", "inspector"])
def test_absent_or_total_guidance_is_exactly_scripted_over_a_stateful_sequence(scene, batched):
    """32 steps of every phase, camera-up memory and a partial reset: Guided never departs from Scripted."""
    mission, policy, _, _ = flight_configs(scene, batched)
    scripted = ScriptedFlightController(mission, policy)
    absent, total = GuidedScriptedFlightController(mission, policy), GuidedScriptedFlightController(mission, policy)
    generator = torch.Generator().manual_seed(17)
    for step in range(32):
        if step == 20:
            for controller in (scripted, absent, total):
                controller.reset(torch.tensor([True, False, True, False]))
        inputs = random_inputs(generator, 4, mission)
        expected = scripted.act(**inputs)
        torch.testing.assert_close(absent.act(**inputs), expected, rtol=0, atol=0)
        torch.testing.assert_close(total.act(**inputs, **total_guidance(4)), expected, rtol=0, atol=0)
        assert torch.equal(absent._camera_up, scripted._camera_up)
        assert torch.equal(total._camera_up, scripted._camera_up)
        assert absent._guidance is None and total._guidance is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("phase", FLIGHT_PHASES)
def test_live_region_rows_equal_the_segment_controller(phase, dtype):
    """Guidance from the real planner reproduces Segment value by value in every phase, including inactive Total."""
    cfg, planner = region_flight()
    segment, guided = SegmentScriptedFlightController(cfg, region_planner=planner), GuidedScriptedFlightController(cfg)
    scripted = ScriptedFlightController(cfg)
    segment_requests, guided_requests = record_requests(segment), record_requests(guided)
    for case in ("view", "pending_goal", "total"):
        if case == "pending_goal":
            planner.goal[:] = -1  # Planner still choosing: braked tangent toward the radial, Scripted attitude.
        elif case == "total":
            planner.deactivate(0, step=2)
        inputs = shell_inputs(cfg, planner, phase, dtype=dtype)
        if case == "pending_goal":
            inputs["navigation_goal"] = inputs["observation"][:, OBS_POSITION].clone()
        for controller in (segment, guided, scripted):
            controller.reset()
        guidance = planner_guidance(planner, cfg, inputs["observation"], inputs["flight_phase"])
        expected = segment.act(**inputs)
        actual = guided.act(**inputs, **guidance)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert_same_requests(guided_requests, segment_requests)
        if case == "total" or phase not in (MissionPhase.INSPECT, MissionPhase.HOVER):
            torch.testing.assert_close(actual, scripted.act(**inputs), rtol=0, atol=0)
        elif case == "view":
            assert bool(guidance["target_attitude_valid"][0]) and not torch.equal(actual, scripted.act(**inputs))


def test_region_mode_alone_brakes_into_the_view_and_keeps_the_scripted_attitude():
    """Near the view the tangential request falls below cruise; without a valid target the torque is Scripted."""
    cfg, planner = region_flight()
    inputs = shell_inputs(cfg, planner, MissionPhase.INSPECT, arc_rad=.02)
    guided, scripted = GuidedScriptedFlightController(cfg), ScriptedFlightController(cfg)
    requests = {"guided": record_requests(guided), "scripted": record_requests(scripted)}
    mode_only = dict(total_guidance(1), region_mode=torch.tensor([True]))
    torch.testing.assert_close(guided.act(**inputs, **mode_only)[:, 3:], scripted.act(**inputs)[:, 3:], rtol=0, atol=0)
    torch.testing.assert_close(requests["guided"]["attitude"], requests["scripted"]["attitude"], rtol=0, atol=0)
    radial = inputs["observation"][:, OBS_POSITION] / inputs["observation"][:, OBS_POSITION].norm()
    tangential = {name: (value["velocity"] - (value["velocity"] * radial).sum() * radial).norm()
                  for name, value in requests.items()}
    assert tangential["guided"] < .5 * tangential["scripted"]


def test_region_sequence_stays_exact_and_carries_the_view_roll_into_later_rows():
    """Approach a view over several INSPECT steps, then abort: the roll memory is the target's camera up."""
    cfg, planner = region_flight()
    segment, guided = SegmentScriptedFlightController(cfg, region_planner=planner), GuidedScriptedFlightController(cfg)
    segment_requests, guided_requests = record_requests(segment), record_requests(guided)
    for step, arc in enumerate(np.linspace(.4, .0, 9)):
        inputs = shell_inputs(cfg, planner, MissionPhase.INSPECT, arc_rad=float(arc), roll=.3 + .2 * step)
        guidance = planner_guidance(planner, cfg, inputs["observation"], inputs["flight_phase"])
        torch.testing.assert_close(guided.act(**inputs, **guidance), segment.act(**inputs), rtol=0, atol=0)
        assert_same_requests(guided_requests, segment_requests)
        local_up = torch.tensor([[0., 0., 1.]], dtype=torch.float64)
        assert torch.equal(guided._camera_up, rotate_vectors_xyzw(guidance["target_attitude"], local_up))
        # Segment carries the mount's optical up; both describe the same commanded camera roll.
        torch.testing.assert_close(guided._camera_up, segment._camera_up, rtol=0, atol=1e-12)
    inputs = shell_inputs(cfg, planner, MissionPhase.ABORT, arc_rad=.1)
    guidance = planner_guidance(planner, cfg, inputs["observation"], inputs["flight_phase"])
    assert not guidance["target_attitude_valid"].any() and guidance["region_mode"].all()
    torch.testing.assert_close(guided.act(**inputs, **guidance), segment.act(**inputs), rtol=0, atol=1e-9)
    assert_same_requests(guided_requests, segment_requests, atol=1e-9)


def test_mixed_batch_rows_equal_their_single_row_controllers():
    """A region row and a Total row in one call: per-row selection, no whole-batch switch as in Segment."""
    cfg, planner = region_flight()
    region = shell_inputs(cfg, planner, MissionPhase.INSPECT)
    region_guidance = planner_guidance(planner, cfg, region["observation"], region["flight_phase"])
    expected_region = SegmentScriptedFlightController(cfg, region_planner=planner).act(**region)
    total = shell_inputs(cfg, planner, MissionPhase.INSPECT, arc_rad=.8, roll=1.1)
    expected_total = ScriptedFlightController(cfg).act(**total)
    inputs = {key: torch.cat((region[key], total[key])) for key in region}
    guidance = {key: torch.cat((region_guidance[key], total_guidance(1)[key])) for key in GUIDANCE_KEYS}
    actual = GuidedScriptedFlightController(cfg).act(**inputs, **guidance)
    torch.testing.assert_close(actual, torch.cat((expected_region, expected_total)), rtol=0, atol=0)
    assert not torch.equal(actual[1], GuidedScriptedFlightController(cfg).act(**total, **region_guidance)[0])


def test_target_quaternion_sign_does_not_change_actions_or_roll_memory():
    cfg, planner = region_flight()
    inputs = shell_inputs(cfg, planner, MissionPhase.HOVER)
    guidance = planner_guidance(planner, cfg, inputs["observation"], inputs["flight_phase"])
    positive, negative = GuidedScriptedFlightController(cfg), GuidedScriptedFlightController(cfg)
    expected = positive.act(**inputs, **guidance)
    flipped = dict(guidance, target_attitude=-guidance["target_attitude"])
    torch.testing.assert_close(negative.act(**inputs, **flipped), expected, rtol=0, atol=0)
    assert torch.equal(negative._camera_up, positive._camera_up)


def test_batched_parameters_apply_the_regional_law_per_row():
    """The arc-length braking and attitude target read each row's own gains and limits."""
    mission, policy, missions, policies = flight_configs("simple", True)
    generator = torch.Generator().manual_seed(5)
    inputs = random_inputs(generator, 4, mission, phases=torch.full((4,), int(MissionPhase.INSPECT)))
    quaternion = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    guidance = {"region_mode": torch.tensor([True, True, False, True]),
                "target_attitude_valid": torch.tensor([True, False, False, True]),
                "target_attitude": quaternion / quaternion.norm(dim=1, keepdim=True)}
    actual = GuidedScriptedFlightController(mission, policy).act(**inputs, **guidance)
    expected = torch.cat([GuidedScriptedFlightController(row_mission, row_policy).act(
        **{key: value[i:i + 1] for key, value in {**inputs, **guidance}.items()})
        for i, (row_mission, row_policy) in enumerate(zip(missions, policies))])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_malformed_guidance_is_rejected_and_never_kept_after_the_call():
    cfg, planner = region_flight()
    inputs = shell_inputs(cfg, planner, MissionPhase.INSPECT)
    guided = GuidedScriptedFlightController(cfg)
    with pytest.raises(ValueError, match="requires target_attitude"):
        guided.act(**inputs, target_attitude_valid=torch.tensor([True]))
    with pytest.raises(ValueError, match="target_attitude must have shape"):
        guided.act(**inputs, target_attitude_valid=torch.tensor([True]), target_attitude=torch.ones(1, 3))
    with pytest.raises(ValueError, match="region_mode must be scalar"):
        guided.act(**inputs, region_mode=torch.tensor([True, False]))
    assert guided._guidance is None
    guided.reset()
    # A scalar flag and a single (4,) quaternion broadcast like the other guidance inputs.
    guidance = planner_guidance(planner, cfg, inputs["observation"], inputs["flight_phase"])
    torch.testing.assert_close(
        guided.act(**inputs, region_mode=True, target_attitude_valid=True,
                   target_attitude=guidance["target_attitude"][0]),
        GuidedScriptedFlightController(cfg).act(**inputs, **guidance), rtol=0, atol=0)


def test_environment_guidance_inputs_reproduce_the_live_segment_controller():
    """End to end on the core: the keys the environment emits make Guided fly exactly like the live controller.

    Valid rows match bit for bit. After the view only the roll memory differs at float precision (the target
    quaternion carries the camera's up axis where the planner keeps the mount's), and roll is not scored.
    """
    from autonomous.environment.inspection_environment import InspectionEnvironment

    cfg = config(segment_regions=("mirror",), camera_up_axis_body="z", hold_min_steps=2)
    environment = InspectionEnvironment(cfg, survey_geometry=witness_geometry())
    torch.manual_seed(73)
    environment.reset(seed=73)
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    segment = SegmentScriptedFlightController(cfg, regional_module=environment.regional)
    guided, scripted = GuidedScriptedFlightController(cfg), ScriptedFlightController(cfg)
    segment_requests, guided_requests = record_requests(segment), record_requests(guided)
    valid_rows = later_rows = departs = 0
    for step in range(1, 11):
        # Six steps along the shell toward the view, then off the shell (the core leaves INSPECT).
        radius = 25.3 if step <= 6 else 22.
        state.position_m[:] = radius * torch.tensor([[np.sin(.3 - .05 * step), 0., np.cos(.3 - .05 * step)]])
        state.quaternion_xyzw[:] = torch.tensor([[np.sin(.1 * step), 0., 0., np.cos(.1 * step)]])
        environment.step(state, torch.tensor([step]), step_id=step)
        inputs = environment.get_controller_inputs(environment.build_policy_observation(state), state)
        assert set(GUIDANCE_KEYS) <= set(inputs), "The environment must always emit the three guidance keys"
        assert inputs["target_attitude"].dtype == inputs["observation"].dtype
        actual, expected = guided.act(**inputs), segment.act(**inputs)
        if bool(inputs["target_attitude_valid"][0]):
            valid_rows += 1
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert_same_requests(guided_requests, segment_requests)
            departs += not torch.equal(actual, scripted.act(**inputs))  # Saturated steps can coincide.
        else:
            later_rows += valid_rows > 0
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            assert_same_requests(guided_requests, segment_requests, atol=1e-6)
    assert valid_rows and later_rows, "The comparison must exercise the target attitude and the flight after it"
    assert departs, "The target attitude must change at least one action relative to Total Scripted"
