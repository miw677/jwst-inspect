"""The stateless BC contract: stored policy inputs, the derived feature frame and the teacher law it linearizes."""
import math

import pytest
import torch

from autonomous.behavior_cloning import bc_model
from autonomous.behavior_cloning.bc_model import FEATURE_GROUPS, FRAME_SIZE, INPUT_SIZE, FeatureEncoder
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.fixtures import (
    cruise_states, cruise_teacher_config, policy_inputs, tensor_body_mission,
)

OFFSET = {name: sum(size for _, size in FEATURE_GROUPS[:index]) for index, (name, _) in enumerate(FEATURE_GROUPS)}


def block(frame, name):
    size = dict(FEATURE_GROUPS)[name]
    return frame[:, OFFSET[name]:OFFSET[name] + size]


def test_frame_is_stateless_and_carries_no_command():
    encoder = FeatureEncoder(FreeFlyerConfig())
    assert INPUT_SIZE == 38 and FRAME_SIZE == 53
    inputs = policy_inputs(26, MissionPhase.HOVER)
    first = encoder.encode(inputs)
    assert first.shape == (1, FRAME_SIZE)
    assert torch.equal(encoder.encode(inputs), first)
    assert not hasattr(encoder, "record_action") and not hasattr(encoder, "previous_action")
    assert not torch.equal(encoder.encode(policy_inputs(26, MissionPhase.ABORT)), first)


def test_pack_round_trips_and_hover_displacement_points_at_the_saved_position():
    encoder = FeatureEncoder(FreeFlyerConfig())
    inputs = policy_inputs(26, MissionPhase.HOVER)
    packed = encoder.pack(inputs)
    assert packed.shape == (1, INPUT_SIZE)
    assert torch.equal(encoder.pack(encoder.unpack(packed)), packed)
    frame = encoder.frame(packed)
    # 26 m out on +x, hover point 25 m: one metre inward, in units of the 1 m standoff tolerance.
    torch.testing.assert_close(block(frame, "target_displacement"), torch.tensor([[-1.0, 0.0, 0.0]]))
    torch.testing.assert_close(block(frame, "target_distance"), torch.tensor([[1.0]]))
    assert torch.equal(block(frame, "phase_one_hot")[0, int(MissionPhase.HOVER)], torch.tensor(1.0))
    # The hover anchor is masked outside Hover, so the same position in Inspect targets the standoff sphere.
    inspect = encoder.frame(encoder.pack(policy_inputs(26, MissionPhase.INSPECT)))
    torch.testing.assert_close(block(inspect, "target_displacement"), torch.tensor([[-1.0, 0.0, 0.0]]))
    torch.testing.assert_close(block(inspect, "standoff_error"), torch.tensor([[1.0]]))


def test_derived_blocks_follow_the_teacher_geometry():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = cruise_states(mission, policy, 256, seed=3, tilt_deg=2.0)
    packed = encoder.pack(inputs)
    frame = encoder.frame(packed)
    position = inputs["observation"][:, :3] * mission.max_range_m
    radial = position / position.norm(dim=1, keepdim=True)
    torch.testing.assert_close(block(frame, "radial_unit"), radial)
    teacher = ScriptedFlightController(mission, policy)
    torch.testing.assert_close(block(frame, "cruise_tangent"),
                               teacher._inspection_tangent(radial, inputs["navigation_goal"]))
    # A goal parallel to the radial direction falls back to the teacher's spare axis instead of a zero tangent.
    parallel = {**inputs, "navigation_goal": radial.clone()}
    torch.testing.assert_close(block(encoder.encode(parallel), "cruise_tangent"),
                               teacher._inspection_tangent(radial, radial.clone()))
    angle = block(frame, "remaining_angle")
    assert (angle >= 0).all() and (angle <= math.radians(2.0) + 1e-5).all()
    torch.testing.assert_close(block(frame, "attitude_error").norm(dim=1, keepdim=True), 2 * torch.sin(angle / 2))
    aligned = encoder.encode(policy_inputs())
    assert block(aligned, "attitude_error").abs().max() < 1e-6 and block(aligned, "rate_cap").item() == 0


def test_outer_orbit_rows_target_the_abort_ring_and_follow_its_tangent():
    mission = FreeFlyerConfig()
    encoder = FeatureEncoder(mission)
    inputs = policy_inputs(30.0, MissionPhase.OUTER_ORBIT)
    inputs["observation"][:, 2] = 2.0 / mission.max_range_m          # 2 m above the orbit plane (normal +z)
    frame = encoder.frame(encoder.pack(inputs))
    expected = torch.tensor([[mission.abort_orbit_radius_m - 30.0, 0.0, -2.0]]) / mission.standoff_tolerance_m
    torch.testing.assert_close(block(frame, "target_displacement"), expected)
    torch.testing.assert_close(block(frame, "cruise_tangent"), torch.tensor([[0.0, 1.0, 0.0]]))


@pytest.mark.parametrize("mission,policy", [(FreeFlyerConfig(), ScriptedControllerConfig()),
                                            (tensor_body_mission(), cruise_teacher_config())])
def test_teacher_commands_are_linear_in_the_frame_with_the_teacher_gains(mission, policy):
    """The teacher's force and torque laws are linear in the derived blocks, so the learner only fits gains."""
    inputs, actions = cruise_states(mission, policy, 3000, seed=1)
    frame = FeatureEncoder(mission).encode(inputs)
    keep = (actions.abs() < 0.9).all(dim=1)
    assert keep.sum() > 1000
    design = torch.cat((frame[keep], torch.ones((int(keep.sum()), 1))), dim=1).double()
    coefficients = torch.linalg.pinv(design, rtol=1e-10) @ actions[keep].double()
    residual = (design @ coefficients - actions[keep].double()).square().mean(dim=0).sqrt()
    assert (residual[:3] < 1e-5).all() and (residual[3:] < 2e-5).all()
    gain = policy.velocity_gain_per_s * mission.mass_kg / mission.max_thrust_n
    expected = {("target_displacement", 0, 0): gain * policy.radial_gain_per_s * mission.standoff_tolerance_m,
                ("cruise_tangent", 1, 1): gain * policy.orbit_speed_mps,
                ("velocity", 2, 2): -gain * mission.velocity_limit_mps}
    if mission.inertia_tensor_body_kgm2 is not None:   # the isotropic body makes the inertia blocks collinear
        expected.update({("inertia_attitude_error", 0, 3): policy.attitude_gain_per_s2,
                         ("inertia_angular_velocity", 1, 4): -policy.angular_velocity_gain_per_s,
                         ("inertia_sightline_rate", 2, 5): policy.angular_velocity_gain_per_s * policy.pointing_rate_feedforward})
    for (name, component, output), value in expected.items():
        assert coefficients[OFFSET[name] + component, output].item() == pytest.approx(value, rel=0.01)


def test_mission_from_contract_reproduces_the_contract_and_the_frame():
    for mission in (FreeFlyerConfig(), tensor_body_mission(), FreeFlyerConfig(survey_mode="regions"),
                    FreeFlyerConfig(external_dynamics={"model": "test", "epoch": 100})):
        contract = bc_model.mission_contract(mission)
        rebuilt = bc_model.mission_from_contract(contract)
        assert bc_model.contract_hash(bc_model.mission_contract(rebuilt)) == bc_model.contract_hash(contract)
        inputs, _ = cruise_states(mission, ScriptedControllerConfig(), 16, seed=5)
        torch.testing.assert_close(FeatureEncoder(rebuilt).encode(inputs), FeatureEncoder(mission).encode(inputs))


def test_missing_guidance_and_invalid_quaternions_are_rejected():
    encoder = FeatureEncoder(FreeFlyerConfig())
    inputs = policy_inputs()
    inputs.pop("flight_phase")
    with pytest.raises(ValueError, match="flight_phase"):
        encoder.encode(inputs)
    inputs = policy_inputs()
    inputs["observation"][:, 6] = 0
    with pytest.raises(ValueError, match="quaternion"):
        encoder.encode(inputs)


def test_force_and_torque_heads_read_disjoint_blocks_and_ignore_each_others_inputs():
    from autonomous.behavior_cloning import expert_relabel as relabel

    force, torque = set(bc_model.FORCE_FEATURES), set(bc_model.TORQUE_FEATURES)
    phase = set(range(OFFSET["phase_one_hot"], OFFSET["phase_one_hot"] + len(MissionPhase)))
    assert force | torque == set(range(FRAME_SIZE)) and force & torque == phase
    assert (len(force), len(torque)) == (30, 31)
    assert all(bc_model.FEATURE_COLUMNS[name] == slice(OFFSET[name], OFFSET[name] + size)
               for name, size in FEATURE_GROUPS)
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = cruise_states(mission, policy, 64, seed=8)
    packed = encoder.pack(inputs)
    network = bc_model.BCNetwork((16,))
    base = network(encoder.frame(packed))
    boresight, first, _ = relabel.boresight_axes(packed)
    # Attitude, roll, body rate and pointing changes reach only the torque head.
    for rotated in (relabel.rotate_attitude(packed, first, 2.0), relabel.rotate_attitude(packed, boresight, 2.0),
                    relabel.shift_angular_rate(packed, boresight * 0.1), relabel.rotate_pointing(packed, first, 2.0)):
        out = network(encoder.frame(rotated))
        assert torch.equal(out[:, :3], base[:, :3]) and not torch.equal(out[:, 3:], base[:, 3:])
    # The planner goal reaches only the force head; coverage reaches neither.
    goal = network(encoder.frame(relabel.rotate_goal(packed, 5.0)))
    assert torch.equal(goal[:, 3:], base[:, 3:]) and not torch.equal(goal[:, :3], base[:, :3])
    assert torch.equal(network(encoder.frame(relabel.shift_coverage(packed, 0.2))), base)
    assert "force_index" not in network.state_dict() and {k.split(".")[0] for k in network.state_dict()} == {
        "force", "torque", "feature_mean", "feature_std"}


def test_single_head_checkpoints_are_refused(tmp_path):
    mission = FreeFlyerConfig()
    contract = bc_model.mission_contract(mission)
    payload = {"schema": "jwst-bc-mlp-v1", "feature_schema": bc_model.FEATURE_SCHEMA, "frame_size": FRAME_SIZE,
               "hidden_sizes": [8], "mission_contract": contract, "contract_hash": bc_model.contract_hash(contract),
               "state_dict": bc_model.BCNetwork((8,)).state_dict()}
    torch.save(payload, tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="Not a compatible"):
        bc_model.read_checkpoint(tmp_path / "v1.pt")


def test_checkpoints_from_the_previous_frame_layout_are_refused(tmp_path):
    mission = FreeFlyerConfig()
    contract = bc_model.mission_contract(mission)
    payload = {"schema": bc_model.CHECKPOINT_SCHEMA, "feature_schema": "jwst-bc-state-history-v1", "frame_size": 44,
               "hidden_sizes": [8], "mission_contract": contract, "contract_hash": bc_model.contract_hash(contract),
               "state_dict": bc_model.BCNetwork((8,)).state_dict()}
    torch.save(payload, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="feature schema"):
        bc_model.read_checkpoint(tmp_path / "old.pt")
