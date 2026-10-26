"""Batched exported viewpoint goals: per-row overrides, the planner-constant arrival proxy, Hover exits and records."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autonomous.environment.definitions import (
    MANEUVER_EVENT_FIELDS, OBS_POSITION, OBS_QUATERNION, SUPERSEDED_STEP_FIELDS, VIEWPOINT_EVENT_FIELDS,
    VIEWPOINT_STEP_FIELDS, FreeFlyerConfig, Maneuver, MissionPhase, TargetRelativeState,
)
from autonomous.environment.flight_math import rotate_vectors_xyzw, rotation_matrix_to_quaternion_xyzw
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.nbv_planner import select_next_view
from autonomous.environment.segment_nbv_planner import GOAL_DWELL_S, GOAL_REACHED_DISTANCE_M, GOAL_TIMEOUT_S
from autonomous.environment.surface_survey import aim_camera_rotation
from autonomous.environment.viewpoint_goals import ViewpointGoals, _matrix_quaternion_xyzw
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS

# The published Inspector mount: optical forward is body -X, optical up body +Z, with a real lens offset.
CAMERA = {"camera_rotation": [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]],
          "camera_offset_m": [-.27449999547004467, -.31199999153614044, .02499999984866008]}
MOUNT = SimpleNamespace(camera_rotation=np.array(CAMERA["camera_rotation"]),
                        camera_offset_m=np.array(CAMERA["camera_offset_m"]))
STANDOFF = FreeFlyerConfig().standoff_m
SHELL = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.], [0., -.6, .8]])
AIM = torch.tensor([[.4, .1, 3.], [2., 0., .5], [0., 1.5, 0.], [0., 0., 0.]])
NEW_FIELDS = (*VIEWPOINT_STEP_FIELDS, *VIEWPOINT_EVENT_FIELDS, *SUPERSEDED_STEP_FIELDS)


def inspecting(num_envs=4, *, camera=CAMERA, **settings):
    """Seeded batch in automatic INSPECT on the shell, without native physics or a survey."""
    cfg = FreeFlyerConfig(**settings)
    env = InspectionEnvironment(cfg, num_envs, viewpoint_camera=camera)
    torch.manual_seed(5)  # reset() records provenance; the caller owns the generator.
    env.reset(seed=5)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = cfg.hold_min_steps
    return env


def shell_state(directions):
    """Bodies at rest on the standoff shell along the given directions, with identity attitude."""
    directions = torch.as_tensor(directions, dtype=torch.float32)
    position = directions / directions.norm(dim=1, keepdim=True) * STANDOFF
    count = len(position)
    return TargetRelativeState(position, torch.tensor([[0., 0., 0., 1.]]).repeat(count, 1), torch.zeros(count, 3),
                               torch.zeros(count, 3))


def inputs_of(env, state):
    return env.get_controller_inputs(env.build_policy_observation(state), state)


def mask(*rows, count=4):
    return torch.tensor([index in rows for index in range(count)])


def request(env, state, rows, *, final=False, up=None, count=None):
    count = count or env.num_envs
    return env.request_viewpoint_goal(state, SHELL[:count], AIM[:count], up, final=final,
                                      viewpoint_id=torch.arange(count) + 10, env_mask=mask(*rows, count=count))


def step(env, state, index):
    env.step(state, torch.full((env.num_envs,), index), step_id=index)
    return env.get_last_telemetry()


def aim_at_target(env, state):
    """Hold the computed target attitude, so the optical centre aims exactly at each goal's aim point."""
    inputs = inputs_of(env, state)
    valid = inputs["target_attitude_valid"]
    state.quaternion_xyzw[valid] = inputs["target_attitude"][valid].to(state.quaternion_xyzw.dtype)
    return inputs


def test_goal_rows_get_the_override_formulas_and_other_rows_stay_bit_identical_to_total():
    plain = InspectionEnvironment(FreeFlyerConfig(), 4)
    torch.manual_seed(5)
    plain.reset(seed=5)
    plain._phase[:] = MissionPhase.INSPECT
    plain._hold_steps[:] = plain.mission_cfg.hold_min_steps
    env = inspecting()
    state = shell_state([[0., 0., 1.], [.3, .9, .1], [0., 1., 0.], [.6, -.6, .5]])
    state.quaternion_xyzw[:] = torch.tensor([.1, -.2, .3, .9]) / math.sqrt(.95)
    accepted = request(env, state, (0, 2))["accepted"]
    assert accepted.tolist() == [True, False, True, False]
    total, guided = inputs_of(plain, state), inputs_of(env, state)
    others = mask(1, 3)
    for key, value in total.items():
        torch.testing.assert_close(guided[key][others], value[others], rtol=0, atol=0)
    assert guided["region_mode"].tolist() == [True, False, True, False]
    assert guided["target_attitude_valid"].tolist() == [True, False, True, False]
    assert not total["region_mode"].any() and not total["target_attitude_valid"].any()
    torch.testing.assert_close(total["target_attitude"], torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1))
    torch.testing.assert_close(guided["target_attitude"][others], total["target_attitude"][others], rtol=0, atol=0)
    assert guided["target_attitude"].dtype == guided["observation"].dtype
    # Inspect rows navigate to the goal direction; pointing aims the optical centre, not the body, at the aim.
    torch.testing.assert_close(guided["navigation_goal"][0], SHELL[0])
    torch.testing.assert_close(guided["navigation_goal"][2], SHELL[2])
    offset = torch.tensor(CAMERA["camera_offset_m"]).expand(4, -1)
    points = AIM - rotate_vectors_xyzw(state.quaternion_xyzw, offset)
    expected = (points - state.position_m) / (points - state.position_m).norm(dim=1, keepdim=True)
    torch.testing.assert_close(guided["pointing_direction"][[0, 2]], expected[[0, 2]])
    # The target attitude is the scalar planner solve from the controller's own observation position.
    position = (guided["observation"][:, :3] * env.mission_cfg.max_range_m).double().numpy()
    for row in (0, 2):
        goal = SHELL[row].double().numpy() * STANDOFF
        up = (aim_camera_rotation(MOUNT, goal, AIM[row].double().numpy()) @ MOUNT.camera_rotation)[:, 1]
        rotation = aim_camera_rotation(MOUNT, position[row], AIM[row].double().numpy(), up)
        quaternion = rotation_matrix_to_quaternion_xyzw(torch.tensor(rotation[None], dtype=torch.float32))
        torch.testing.assert_close(guided["target_attitude"][row], quaternion[0], rtol=0, atol=1e-6)
    assert not env.attitude_polar_cap.any()

    # Several evaluated steps: Total rows keep every recorded value; goal rows keep their Total goal locked.
    locked = env.planner.goal_index[[0, 2]].clone()
    for index in range(1, 12):
        expected_telemetry, actual = step(plain, state, index), step(env, state, index)
        for key, value in expected_telemetry.items():
            if torch.is_tensor(value) and value.shape[:1] == (4,):
                torch.testing.assert_close(actual[key][others], value[others], rtol=0, atol=0, equal_nan=True)
        assert not actual["nbv_goal_reached_event"][[0, 2]].any()
    torch.testing.assert_close(env.planner.goal_index[[0, 2]], locked, rtol=0, atol=0)


def test_dwell_completes_after_two_seconds_and_the_environment_never_starts_the_hover():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    assert request(env, state, (0, 1), final=True)["accepted"].all()
    rows = []
    for index in range(1, 25):
        aim_at_target(env, state)
        telemetry = step(env, state, index)
        rows.append(telemetry)
    completed = [i + 1 for i, row in enumerate(rows) if row["viewpoint_completed_event"][0]]
    dwell, steps = 0., 0
    while not dwell >= GOAL_DWELL_S:  # the planner's float64 seconds arithmetic, one control step at a time
        dwell, steps = dwell + env.step_dt, steps + 1
    assert completed == [steps] == [20]
    assert rows[0]["viewpoint_reached_event"].all() and not any(r["viewpoint_reached_event"].any() for r in rows[1:])
    assert all(int(row["phase_id"][0]) == MissionPhase.INSPECT for row in rows)  # no automatic Hover in batch
    assert rows[-1]["viewpoint_completed_count"].tolist() == [1, 1]
    assert rows[-1]["viewpoint_final"].all() and rows[-1]["viewpoint_active"].all()
    assert rows[19]["camera_aligned"].all() and (rows[19]["viewpoint_attitude_error_deg"] < .1).all()
    assert rows[19]["viewpoint_arc_m"].abs().max() < 1e-3
    # The goal stays active after completion: navigation, pointing and attitude still hold the view.
    inputs = inputs_of(env, state)
    assert inputs["region_mode"].all() and inputs["target_attitude_valid"].all()


def test_final_goal_hover_exits_only_through_a_new_goal_or_resume_total():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    env.request_viewpoint_goal(state, SHELL[:2], AIM[:2], final=torch.tensor([True, False]),
                               viewpoint_id=torch.tensor([10, 11]), env_mask=mask(0, 1, count=2))
    for index in range(1, 21):
        aim_at_target(env, state)
        step(env, state, index)
    assert env.viewpoint_goals.completed.all()
    assert env.request_flight_command("hover", state, env_mask=mask(0, 1, count=2))["accepted"].all()
    telemetry = step(env, state, 21)
    assert telemetry["hover_completed_event"].all()
    # Continue is refused after the final goal (as after a completed regional task), allowed after an intermediate.
    accepted = env.request_flight_command("continue_inspection", state, env_mask=mask(0, 1, count=2))["accepted"]
    assert accepted.tolist() == [False, True]
    assert int(env._phase[0]) == MissionPhase.HOVER and int(env._phase[1]) == MissionPhase.INSPECT

    radial = state.position_m / state.position_m.norm(dim=1, keepdim=True)
    cleared = env.clear_viewpoint_goal(state, env_mask=mask(0, count=2))["accepted"]
    assert cleared.tolist() == [True, False]
    assert int(env._phase[0]) == MissionPhase.INSPECT and int(env._pending_maneuver[0]) == Maneuver.HOVER_INSPECT
    assert env.viewpoint_goals.active.tolist() == [False, True]
    index, direction = select_next_view(
        current_direction=radial[:1], covered=env._covered[:1], candidate_directions=env.planner.candidate_directions,
        surface_normals=env.planner.surface_normals, half_angle_deg=env.mission_cfg.coverage_half_angle_deg,
        travel_weight=env.mission_cfg.nbv_travel_weight)
    assert int(env.planner.goal_index[0]) == int(index[0])
    torch.testing.assert_close(env.planner.goal_direction[0], direction[0])
    inputs = inputs_of(env, state)
    assert inputs["region_mode"].tolist() == [False, True]
    telemetry = step(env, state, 22)
    assert not telemetry["viewpoint_superseded_event"].any()  # a completed goal is released, not interrupted
    assert telemetry["viewpoint_id"].tolist() == [-1, 11]
    # A clear is idempotent: rows without a goal are accepted and only continue if they were hovering.
    assert env.clear_viewpoint_goal(state, env_mask=mask(0, count=2))["accepted"].tolist() == [True, False]


def test_new_goal_from_hover_continues_and_replacing_an_unfinished_goal_is_superseded():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    request(env, state, (0, 1))
    step(env, state, 1)
    assert env.request_flight_command("hover", state, env_mask=mask(0, count=2))["accepted"].tolist() == [True, False]
    first = env.viewpoint_goals.request_id.clone()
    # A new goal while hovering continues inspecting: the unsettled Hover is replaced by a user interrupt.
    accepted = env.request_viewpoint_goal(state, SHELL[2:4], AIM[2:4], final=False, viewpoint_id=7,
                                          env_mask=mask(0, 1, count=2))["accepted"]
    assert accepted.all() and (env.viewpoint_goals.request_id == first + 1).all()
    assert int(env._phase[0]) == MissionPhase.INSPECT and int(env._pending_maneuver[0]) == Maneuver.HOVER_INSPECT
    telemetry = step(env, state, 2)
    assert telemetry["viewpoint_superseded_event"].all()
    assert telemetry["hover_superseded_event"].tolist() == [True, False]
    assert telemetry["hover_superseded_command"].tolist() == [1, 0]
    assert telemetry["viewpoint_id"].tolist() == [7, 7] and telemetry["viewpoint_dwell_s"].tolist() == [0., 0.]
    torch.testing.assert_close(env.viewpoint_goals.direction, SHELL[2:4].double() / SHELL[2:4].double().norm(
        dim=1, keepdim=True))
    later = step(env, state, 3)
    assert not later["viewpoint_superseded_event"].any() and not later["hover_superseded_event"].any()


def test_hover_freezes_timers_and_leaving_the_radius_restarts_the_dwell():
    env = inspecting(1)
    state = shell_state(SHELL[:1])
    request(env, state, (0,), count=1)
    for index in range(1, 6):
        aim_at_target(env, state)
        step(env, state, index)
    goals = env.viewpoint_goals
    dwell, age = goals.dwell_s.clone(), goals.age_s.clone()
    assert env.request_flight_command("hover", state, env_mask=mask(0, count=1))["accepted"].all()
    for index in range(6, 16):
        aim_at_target(env, state)
        telemetry = step(env, state, index)
        assert int(telemetry["phase_id"][0]) == MissionPhase.HOVER
    torch.testing.assert_close(goals.dwell_s, dwell, rtol=0, atol=0)
    torch.testing.assert_close(goals.age_s, age, rtol=0, atol=0)
    assert inputs_of(env, state)["target_attitude_valid"].all()  # Hover keeps the view attitude
    assert env.request_flight_command("continue_inspection", state, env_mask=mask(0, count=1))["accepted"].all()
    # Outside the 1 m radius the dwell restarts from zero while the INSPECT age keeps counting.
    state.position_m[0, 0] += GOAL_REACHED_DISTANCE_M + .5
    telemetry = step(env, state, 16)
    assert float(telemetry["viewpoint_dwell_s"][0]) == 0 and float(goals.age_s[0]) > float(age[0])
    state.position_m[0, 0] -= GOAL_REACHED_DISTANCE_M + .5
    aim_at_target(env, state)
    telemetry = step(env, state, 17)
    assert telemetry["viewpoint_reached_event"].all() and not goals.completed.any()


def test_abort_and_return_keep_the_goal_but_drop_its_attitude_until_inspection_resumes():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    request(env, state, (0,))
    for index in range(1, 4):
        aim_at_target(env, state)
        step(env, state, index)
    age = env.viewpoint_goals.age_s.clone()
    assert env.request_flight_command("abort", state, env_mask=mask(0, count=2))["accepted"].tolist() == [True, False]
    radial = state.position_m / state.position_m.norm(dim=1, keepdim=True)
    for phase in (MissionPhase.ABORT, MissionPhase.OUTER_ORBIT, MissionPhase.RETURN):
        env._phase[0] = phase
        inputs = inputs_of(env, state)
        assert inputs["region_mode"].tolist() == [True, False]
        assert inputs["target_attitude_valid"].tolist() == [False, False]
        torch.testing.assert_close(inputs["target_attitude"][0], torch.tensor([0., 0., 0., 1.]))
        torch.testing.assert_close(inputs["navigation_goal"][0], radial[0])
    env._phase[0] = MissionPhase.ABORT
    telemetry = step(env, state, 4)
    torch.testing.assert_close(env.viewpoint_goals.age_s, age, rtol=0, atol=0)
    assert telemetry["viewpoint_active"].tolist() == [True, False]
    # Goals may not change during the retreat; after Return the same goal guides inspection again.
    assert not request(env, state, (0,), count=2)["accepted"].any()
    assert not env.clear_viewpoint_goal(state, env_mask=mask(0, count=2))["accepted"].any()
    env._phase[0] = MissionPhase.INSPECT
    inputs = inputs_of(env, state)
    assert inputs["target_attitude_valid"].tolist() == [True, False]
    torch.testing.assert_close(inputs["navigation_goal"][0], SHELL[0])


def test_retired_rows_freeze_goal_state_and_reset_clears_only_selected_rows():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    request(env, state, (0, 1))
    aim_at_target(env, state)
    step(env, state, 1)
    before = {name: getattr(env.viewpoint_goals, name).clone() for name in ViewpointGoals.EPISODE_FIELDS}
    for index in range(2, 6):
        aim_at_target(env, state)
        env.step(state, torch.full((2,), index), step_id=index, active_mask=torch.tensor([True, False]))
    goals = env.viewpoint_goals
    for name, value in before.items():
        torch.testing.assert_close(getattr(goals, name)[1], value[1], rtol=0, atol=0, equal_nan=True)
    assert float(goals.dwell_s[0]) > float(before["dwell_s"][0])
    env.reset(torch.tensor([0]), seed=6)
    assert goals.active.tolist() == [False, True] and goals.viewpoint_id.tolist() == [-1, 11]
    assert goals.request_id.tolist() == [0, 1] and float(goals.dwell_s[0]) == 0


def test_requests_are_batch_only_noops_on_empty_masks_and_refused_during_reserve_or_close_up():
    with pytest.raises(ValueError, match="viewpoint_camera"):
        InspectionEnvironment(FreeFlyerConfig(), 2).clear_viewpoint_goal(shell_state(SHELL[:2]),
                                                                        env_mask=torch.ones(2, dtype=torch.bool))
    delayed = inspecting(2, command_delay_steps=2)
    with pytest.raises(ValueError, match="zero command delay"):
        request(delayed, shell_state(SHELL[:2]), (0,))
    with pytest.raises(ValueError, match="Invalid optical camera calibration"):
        inspecting(1, camera={"camera_rotation": np.eye(3) * 2, "camera_offset_m": [0., 0., 0.]})
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    snapshot = {name: getattr(env.viewpoint_goals, name).clone() for name in ViewpointGoals.EPISODE_FIELDS}
    goal_index, phase = env.planner.goal_index.clone(), env._phase.clone()
    empty = torch.zeros(2, dtype=torch.bool)
    assert not env.request_viewpoint_goal(state, SHELL[:2], AIM[:2], final=True, env_mask=empty)["accepted"].any()
    assert not env.clear_viewpoint_goal(state, env_mask=empty)["accepted"].any()
    for name, value in snapshot.items():
        torch.testing.assert_close(getattr(env.viewpoint_goals, name), value, rtol=0, atol=0)
    torch.testing.assert_close(env.planner.goal_index, goal_index, rtol=0, atol=0)
    torch.testing.assert_close(env._phase, phase, rtol=0, atol=0)
    env._propellant_reserve[0] = True
    env._close_up_active[1] = True
    assert not request(env, state, (0, 1), count=2)["accepted"].any()
    env._propellant_reserve[0] = env._close_up_active[1] = False
    bad = SHELL[:2].clone()
    bad[1] = float("nan")
    accepted = env.request_viewpoint_goal(state, bad, AIM[:2], final=False, env_mask=mask(0, 1, count=2))["accepted"]
    assert accepted.tolist() == [True, False]


def test_pole_cap_rows_are_flagged_for_the_relabeller():
    env = inspecting(2)
    state = shell_state(SHELL[:2])
    # A calibrated up along the sightline is the planner's pole cap: the actual camera up seeds the roll.
    up = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    env.request_viewpoint_goal(state, SHELL[:2], torch.zeros(2, 3), up, final=False, env_mask=mask(0, 1, count=2))
    inputs = inputs_of(env, state)
    assert inputs["target_attitude_valid"].all()
    assert env.attitude_polar_cap.tolist() == [True, False]
    # Identity attitude: the camera up lies on the sightline, so its right axis gives the transit up -X.
    position = (inputs["observation"][0, :3] * env.mission_cfg.max_range_m).double().numpy()
    rotation = aim_camera_rotation(MOUNT, position, np.zeros(3), up=np.array([-1., 0., 0.]))
    expected = rotation_matrix_to_quaternion_xyzw(torch.tensor(rotation[None], dtype=torch.float32))
    torch.testing.assert_close(inputs["target_attitude"][0], expected[0], rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_target_quaternions_are_bitwise_the_shared_conversion_on_every_branch(device, dtype):
    # Random attitudes plus identity and half turns about X, Y and Z, so each of the four branches is taken.
    generator = torch.Generator().manual_seed(3)
    quaternion = torch.cat((torch.randn(512, 4, generator=generator, dtype=torch.float64),
                            torch.eye(4, dtype=torch.float64)[[3, 0, 1, 2]]))
    x, y, z, w = (quaternion / quaternion.norm(dim=1, keepdim=True)).unbind(1)
    matrix = torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), dim=1),
        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), dim=1),
        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), dim=1)), dim=1)
    matrix = matrix.to(device=device, dtype=dtype)
    diagonal = matrix.diagonal(dim1=1, dim2=2)
    trace_case = diagonal.sum(dim=1) > 0
    x_case = ~trace_case & (diagonal[:, 0] > diagonal[:, 1]) & (diagonal[:, 0] > diagonal[:, 2])
    y_case = ~trace_case & ~x_case & (diagonal[:, 1] > diagonal[:, 2])
    assert all(case.any() for case in (trace_case, x_case, y_case, ~(trace_case | x_case | y_case)))
    assert torch.equal(_matrix_quaternion_xyzw(matrix), rotation_matrix_to_quaternion_xyzw(matrix))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode")
def test_target_attitude_never_synchronises_a_cuda_batch():
    goals = ViewpointGoals(CAMERA, 8, "cuda")
    direction = SHELL.repeat(2, 1).to("cuda")
    goals.assign(torch.arange(8, device="cuda") % 2 == 0, direction, AIM.repeat(2, 1).to("cuda"), None, False,
                 None, STANDOFF)
    observation = torch.zeros(8, OBS_QUATERNION.stop, device="cuda")
    observation[:, OBS_POSITION] = direction / direction.norm(dim=1, keepdim=True) * STANDOFF / 50.
    observation[:, OBS_QUATERNION] = torch.tensor([.1, -.2, .3, .9], device="cuda")
    phase = torch.full((8,), int(MissionPhase.INSPECT), device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        valid, quaternion, _ = goals.target_attitude(observation, phase, 50.)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert valid.tolist() == [True, False] * 4 and quaternion.shape == (8, 4)


@pytest.mark.parametrize("command, code", [("continue_inspection", 1), ("abort", 2)])
def test_continue_or_abort_replacing_an_unsettled_hover_is_marked_superseded(command, code):
    env = inspecting(2, camera=None)
    state = shell_state(SHELL[:2])
    state.linear_velocity_mps[:] = torch.tensor([.3, 0., 0.])  # still braking: the Hover has not settled
    assert env.request_flight_command("hover", state, env_mask=mask(0, 1, count=2))["accepted"].all()
    step(env, state, 1)
    assert (env._pending_maneuver == Maneuver.HOVER).all()
    assert env.request_flight_command(command, state, env_mask=mask(0, count=2))["accepted"].tolist() == [True, False]
    telemetry = step(env, state, 2)
    assert telemetry["hover_superseded_event"].tolist() == [True, False]
    assert telemetry["hover_superseded_command"].tolist() == [code, 0]
    assert not telemetry["hover_failed_event"].any()
    assert not step(env, state, 3)["hover_superseded_event"].any()


def test_continue_after_a_settled_hover_is_not_an_interrupt():
    env = inspecting(1, camera=None)
    state = shell_state(SHELL[:1])
    assert env.request_flight_command("hover", state)["accepted"]
    assert step(env, state, 1)["hover_completed_event"].all()
    assert env.request_flight_command("continue_inspection", state)["accepted"]
    telemetry = step(env, state, 2)
    assert not telemetry["hover_superseded_event"].any() and telemetry["hover_superseded_command"].tolist() == [0]


def test_every_flight_records_the_jsonl_fields_without_changing_published_columns():
    env = inspecting(1, camera=None)
    telemetry = step(env, shell_state(SHELL[:1]), 1)
    assert set(NEW_FIELDS) <= set(telemetry) and not set(NEW_FIELDS) & set(TELEMETRY_CSV_COLUMNS)
    assert not any(bool(telemetry[name].any()) for name in (*VIEWPOINT_EVENT_FIELDS, "viewpoint_active",
                                                             "hover_superseded_event"))
    assert int(telemetry["viewpoint_id"][0]) == -1 and math.isnan(float(telemetry["viewpoint_arc_m"][0]))
    assert MANEUVER_EVENT_FIELDS == tuple(f"{prefix}_{outcome}_event" for prefix in (
        "hover", "hover_inspect", "abort", "return") for outcome in ("completed", "failed"))
    assert len(TELEMETRY_CSV_COLUMNS) == 118


def test_module_proxy_needs_a_measured_aligned_step_and_reports_one_timeout():
    goals = ViewpointGoals(CAMERA, 3, "cpu")
    direction = torch.tensor([[0., 0., 2.]]).repeat(3, 1)  # normalised on assignment
    written = goals.assign(torch.ones(3, dtype=torch.bool), direction, torch.zeros(3, 3), None, False,
                           torch.tensor([1, 2, 3]), STANDOFF)
    assert written.all()
    expected_up = (aim_camera_rotation(MOUNT, np.array([0., 0., STANDOFF]), np.zeros(3)) @ MOUNT.camera_rotation)[:, 1]
    np.testing.assert_allclose(goals.optical_up.numpy(), np.repeat(expected_up[None], 3, axis=0), rtol=0, atol=0)
    at_goal = torch.tensor([[0., 0., STANDOFF], [0., 0., STANDOFF], [0., 30., 0.]])
    inspect = torch.full((3,), int(MissionPhase.INSPECT))
    aligned, terminated = torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool)
    quaternion = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
    completed, timeouts = {}, {}
    for k in range(1, 1300):
        # Row 0 is measured on its first step, row 1 only on step 25; row 2 never arrives.
        measured = torch.tensor([k == 1, k == 25, True])
        telemetry = goals.update(at_goal, quaternion, inspect, aligned, measured, terminated, STANDOFF, .1)
        for row in np.flatnonzero(telemetry["viewpoint_completed_event"].numpy()):
            completed.setdefault(int(row), []).append(k)
        for row in np.flatnonzero(telemetry["viewpoint_timeout_event"].numpy()):
            timeouts.setdefault(int(row), []).append(k)
    age, steps = 0., 0
    while not age >= GOAL_TIMEOUT_S:
        age, steps = age + .1, steps + 1
    assert completed == {0: [20], 1: [25]}
    assert timeouts == {2: [steps]}  # once; the goal is kept for the caller to replace
    assert goals.active.all() and goals.timed_out.tolist() == [False, False, True]
    released = goals.release(torch.tensor([True, False, True]))
    assert released.tolist() == [True, False, True]
    assert goals.superseded_event.tolist() == [False, False, True]  # only the unfinished goal was interrupted
