"""The stateless BC contract: stored policy inputs, the derived feature frame and the teacher law it linearizes."""
import math

import pytest
import torch

from autonomous.behavior_cloning import bc_model, expert_relabel as relabel
from autonomous.behavior_cloning.bc_model import FEATURE_GROUPS, FRAME_SIZE, INPUT_SIZE, FeatureEncoder
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import (
    GOLDEN_MISSIONS, assert_golden, golden, golden_inputs, golden_weights, total_keys, viewpoint_states,
)
from tests.autonomous.behavior_cloning.fixtures import (
    cruise_states, cruise_teacher_config, linear_fit, policy_inputs, tensor_body_mission,
)

OFFSET = {name: sum(size for _, size in FEATURE_GROUPS[:index]) for index, (name, _) in enumerate(FEATURE_GROUPS)}
V2_SIZE = 53


def block(frame, name):
    size = dict(FEATURE_GROUPS)[name]
    return frame[:, OFFSET[name]:OFFSET[name] + size]


def test_frame_is_stateless_and_carries_no_command():
    encoder = FeatureEncoder(FreeFlyerConfig())
    assert INPUT_SIZE == 44 and FRAME_SIZE == 61
    assert bc_model.INPUT_SCHEMA == "jwst-bc-policy-inputs-v2" and bc_model.FEATURE_SCHEMA == "jwst-bc-state-error-v3"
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


def test_absent_viewpoint_keys_are_total_rows_and_guided_rows_round_trip():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs = policy_inputs()
    # Absent keys and explicit Total guidance store the same row: no region, no target, identity quaternion.
    packed = encoder.pack(inputs)
    assert torch.equal(packed, encoder.pack(total_keys(inputs)))
    assert packed[0, bc_model.IN_REGION_MODE.start:].tolist() == list(bc_model.TOTAL_GUIDANCE_INPUTS)
    guided, _ = viewpoint_states(mission, policy, 32, seed=2)
    guided["target_attitude"][::2] *= -1.0               # q and -q are one attitude; w >= 0 is stored
    rows = encoder.pack(guided)
    assert (rows[:, bc_model.IN_TARGET_ATTITUDE][:, 3] >= 0).all()
    assert torch.equal(encoder.pack(encoder.unpack(rows)), rows)
    unpacked = encoder.unpack(rows)
    assert unpacked["region_mode"].all() and unpacked["target_attitude_valid"].all()
    # Rows with a region but no valid target (e.g. Abort) store the identity whatever quaternion was supplied.
    partial = {**guided, "target_attitude_valid": torch.zeros(32, dtype=torch.bool)}
    stored = encoder.pack(partial)[:, bc_model.IN_TARGET_ATTITUDE]
    assert torch.equal(stored, torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(32, -1))
    # Numeric 0/1 flags are accepted like booleans.
    numeric = {**guided, "region_mode": guided["region_mode"].float(),
               "target_attitude_valid": guided["target_attitude_valid"].int()}
    assert torch.equal(encoder.pack(numeric), rows)


@pytest.mark.parametrize("change, message", [
    (lambda i: i.pop("target_attitude"), "together"),
    (lambda i: i.update(region_mode=torch.zeros(4, dtype=torch.bool)), "active region task"),
    (lambda i: i.update(flight_phase=torch.full((4,), int(MissionPhase.ABORT))), "Inspect or Hover"),
    (lambda i: i.update(target_attitude=i["target_attitude"] * 1.5), "normalized XYZW target"),
    (lambda i: i.update(target_attitude=torch.full((4, 4), float("nan"))), "finite"),
    (lambda i: i.update(target_attitude=torch.ones(4, 3)), r"shape \(N, 4\)"),
    (lambda i: i.update(region_mode=torch.ones(3, dtype=torch.bool)), "one flag per environment"),
    (lambda i: i.update(region_mode=torch.full((4,), 2.0)), "boolean flags"),
])
def test_partial_or_inconsistent_viewpoint_guidance_is_rejected(change, message):
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, _ = viewpoint_states(mission, policy, 4, seed=3)
    change(inputs)
    with pytest.raises(ValueError, match=message):
        FeatureEncoder(mission).encode(inputs)


def test_v2_serving_encoder_refuses_guided_rows_only():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission, region_inputs=False)
    encoder.encode(total_keys(policy_inputs()))
    inputs, _ = viewpoint_states(mission, policy, 4, seed=3)
    with pytest.raises(ValueError, match="v3 BC policy"):
        encoder.encode(inputs)
    with pytest.raises(ValueError, match="v3 BC policy"):
        encoder.encode({**inputs, "target_attitude_valid": torch.zeros(4, dtype=torch.bool),
                        "flight_phase": torch.full((4,), int(MissionPhase.ABORT))})


def test_total_rows_reproduce_the_frozen_v2_frames_and_actions():
    """The v3 frame's first 53 columns are the frozen v2 frame, so a frame-v2 (jwst-bc-state-error-v2) checkpoint
    flies unchanged.

    Slicing is exact on any platform (the network reads the same 53 columns); the frozen values were captured
    on one torch build, so they compare within float tolerance.
    """
    data = golden()
    for name, mission in GOLDEN_MISSIONS.items():
        assert str(data[f"{name}__contract_hash"]) == bc_model.contract_hash(bc_model.mission_contract(mission))
        inputs = golden_inputs(data, name)
        frames = [FeatureEncoder(mission).encode(inputs), FeatureEncoder(mission).encode(total_keys(inputs))]
        for frame in frames:
            assert frame.shape[1] == FRAME_SIZE
            assert_golden(frame[:, :V2_SIZE], data[f"{name}__frame"])
            assert not frame[:, V2_SIZE:].any()
        network = bc_model.BCNetwork((16,), bc_model.FEATURE_SCHEMA_V2)
        network.load_state_dict(golden_weights(data, name), strict=True)
        network.eval()
        with torch.inference_mode():
            assert_golden(network(frames[0]), data[f"{name}__actions"])
            assert torch.equal(network(frames[0]), network(frames[0][:, :V2_SIZE].contiguous()))


def test_frame_layouts_slice_the_current_heads():
    groups, size, force, torque = bc_model.frame_layout(bc_model.FEATURE_SCHEMA_V2)
    assert groups == bc_model.FEATURE_GROUPS_V2 and size == V2_SIZE and FEATURE_GROUPS[:len(groups)] == groups
    assert force == tuple(range(30)) and torque == (*range(8), *range(30, 53))
    assert bc_model.frame_layout(bc_model.FEATURE_SCHEMA) == (
        FEATURE_GROUPS, FRAME_SIZE, bc_model.FORCE_FEATURES, bc_model.TORQUE_FEATURES)
    with pytest.raises(ValueError, match="Unknown BC feature schema"):
        bc_model.frame_layout("jwst-bc-state-history-v1")
    v2 = bc_model.BCNetwork((8,), bc_model.FEATURE_SCHEMA_V2)
    assert v2.frame_size == V2_SIZE and v2.feature_mean.shape == (V2_SIZE,)
    assert v2.force[0].in_features == 30 and v2.torque[0].in_features == 31
    v3 = bc_model.BCNetwork((8,))
    assert v3.feature_schema == bc_model.FEATURE_SCHEMA and v3.force[0].in_features == 37
    assert v3.torque[0].in_features == 32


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


def test_regional_arc_features_follow_the_segment_braking_law_and_gate():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = viewpoint_states(mission, policy, 64, seed=4, arc_deg=(0.0, 40.0))
    inputs["navigation_goal"][0] = 0.0                     # a zero goal falls back to the radial: no arc left
    frame = encoder.encode(inputs)
    position = inputs["observation"][:, :3] * mission.max_range_m
    radial = position / position.norm(dim=1, keepdim=True)
    goal = inputs["navigation_goal"] / inputs["navigation_goal"].norm(dim=1, keepdim=True).clamp_min(1e-8)
    goal[0] = radial[0]
    arc_m = torch.atan2(torch.linalg.cross(radial, goal, dim=1).norm(dim=1),
                        (radial * goal).sum(dim=1).clamp(-1, 1))[:, None] * mission.standoff_m
    tangent = block(frame, "cruise_tangent")
    assert (block(frame, "region_inspect") == 1).all() and (block(frame, "target_attitude_valid") == 1).all()
    torch.testing.assert_close(block(frame, "goal_arc_tangent"), tangent * arc_m / mission.standoff_tolerance_m)
    # The column is the braking envelope b(s) of the remaining arc; the Segment law's 0.7 b(s) makes 0.7 a gain,
    # which the guided-teacher fit below recovers.
    acceleration = mission.max_thrust_n * mission.braking_reserve / mission.mass_kg
    envelope = (torch.sqrt((acceleration * mission.braking_delay_s) ** 2 + 2 * acceleration * arc_m)
                - acceleration * mission.braking_delay_s)
    torch.testing.assert_close(block(frame, "goal_braking_tangent"), tangent * envelope / mission.velocity_limit_mps)
    torch.testing.assert_close(block(frame, "goal_arc_tangent")[0], torch.zeros(3), atol=1e-6, rtol=0)
    # The gate: Total rows, Hover rows and rows with an abort request carry zero arc columns.
    gated = [total_keys(inputs), {**inputs, "flight_phase": torch.full((64,), int(MissionPhase.HOVER))}]
    abort = {key: value.clone() if torch.is_tensor(value) else value for key, value in inputs.items()}
    abort["observation"][:, 17] = 1.0
    for other in (*gated, abort):
        other_frame = encoder.encode(other)
        assert not other_frame[:, OFFSET["region_inspect"]:OFFSET["target_attitude_valid"]].any()


def test_valid_rows_carry_the_full_error_to_the_target_attitude_roll_included():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = cruise_states(mission, policy, 64, seed=6)
    current = inputs["observation"][:, 3:7]
    axis = torch.randn(64, 3, generator=torch.Generator().manual_seed(1))
    axis = axis / axis.norm(dim=1, keepdim=True)
    axis[:8] = relabel.boresight_axes(encoder.pack(inputs))[0][:8]   # pure roll about the camera boresight
    angle = torch.linspace(0.2, 6.0, 64)[:, None].deg2rad()
    target = relabel.quaternion_product(torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2)), dim=1),
                                        current)
    guided = {**inputs, "region_mode": torch.ones(64, dtype=torch.bool),
              "target_attitude_valid": torch.ones(64, dtype=torch.bool), "target_attitude": target}
    frame, total = encoder.encode(guided), encoder.encode(inputs)
    # q_err = q_t * q_c^-1 is the applied rotation itself: error 2 sin(theta/2) axis, remaining angle theta.
    torch.testing.assert_close(block(frame, "attitude_error"), 2 * torch.sin(angle / 2) * axis, atol=2e-6, rtol=0)
    torch.testing.assert_close(block(frame, "remaining_angle"), angle, atol=2e-6, rtol=0)
    # Every other v2 column agrees with the same rows flown without a target attitude.
    attitude = set(range(OFFSET["attitude_error"], OFFSET["angular_velocity"]))
    same = [index for index in range(V2_SIZE) if index not in attitude]
    assert torch.equal(frame[:, same], total[:, same])


@pytest.mark.parametrize("mission,policy", [(FreeFlyerConfig(), ScriptedControllerConfig()),
                                            (tensor_body_mission(), cruise_teacher_config())])
def test_teacher_commands_are_linear_in_the_frame_with_the_teacher_gains(mission, policy):
    """The teacher's force and torque laws are linear in the derived blocks, so the learner only fits gains."""
    inputs, actions = cruise_states(mission, policy, 3000, seed=1)
    frame = FeatureEncoder(mission).encode(inputs)
    keep = (actions.abs() < 0.9).all(dim=1)
    assert keep.sum() > 1000
    coefficients, design = linear_fit(frame[keep], actions[keep])
    residual = (design @ coefficients - actions[keep].double()).square().mean(dim=0).sqrt()
    assert (residual[:3] < 1e-5).all() and (residual[3:] < 2e-5).all()
    gain = policy.velocity_gain_per_s * mission.mass_kg / mission.max_thrust_n
    expected = {("target_displacement", 0, 0): gain * policy.radial_gain_per_s * mission.standoff_tolerance_m,
                ("cruise_tangent", 1, 1): gain * policy.orbit_speed_mps,
                ("velocity", 2, 2): -gain * mission.velocity_limit_mps}
    if mission.inertia_tensor_body_kgm2 is not None:   # the isotropic body makes the inertia blocks collinear
        expected.update({("inertia_attitude_error", 0, 3): policy.attitude_gain_per_s2,
                         ("inertia_angular_velocity", 1, 4): -policy.angular_velocity_gain_per_s,
                         ("inertia_sightline_rate", 2, 5):
                             policy.angular_velocity_gain_per_s * policy.pointing_rate_feedforward})
    for (name, component, output), value in expected.items():
        assert coefficients[OFFSET[name] + component, output].item() == pytest.approx(value, rel=0.01)


def test_guided_teacher_is_linear_on_regional_braking_rows_with_a_target_attitude():
    """Regional cruise in the 0.7 b(s) regime and a valid target attitude: the guided teacher is linear in the
    frame, the braking column carrying 0.7 of the velocity gain and the torque the attitude gain."""
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, actions = viewpoint_states(mission, policy, 3000, seed=1)
    frame = FeatureEncoder(mission).encode(inputs)
    assert (actions.abs() < 0.9).all()
    coefficients, design = linear_fit(frame, actions)
    residual = (design @ coefficients - actions.double()).square().mean(dim=0).sqrt()
    assert (residual[:3] < 1e-5).all() and (residual[3:] < 2e-5).all()
    gain = policy.velocity_gain_per_s * mission.mass_kg / mission.max_thrust_n
    expected = {("goal_braking_tangent", 1, 1): gain * 0.7 * mission.velocity_limit_mps,
                ("inertia_attitude_error", 0, 3): policy.attitude_gain_per_s2,
                ("inertia_angular_velocity", 1, 4): -policy.angular_velocity_gain_per_s}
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


def test_regional_missions_share_the_total_contract_and_component_targets_stay_refused():
    segment = FreeFlyerConfig(inspection_mode="segment_total_nbv", segment_regions=("mirror", "bus"))
    assert bc_model.mission_contract(segment) == bc_model.mission_contract(FreeFlyerConfig())
    with pytest.raises(ValueError, match="whole-target"):
        bc_model.mission_contract(FreeFlyerConfig(inspection_target="mirror", survey_mode="regions"))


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
    force, torque = set(bc_model.FORCE_FEATURES), set(bc_model.TORQUE_FEATURES)
    phase = set(range(OFFSET["phase_one_hot"], OFFSET["phase_one_hot"] + len(MissionPhase)))
    assert force | torque == set(range(FRAME_SIZE)) and force & torque == phase
    assert (len(force), len(torque)) == (37, 32)
    assert {*range(53, 60)} <= force and 60 in torque
    assert all(bc_model.FEATURE_COLUMNS[name] == slice(OFFSET[name], OFFSET[name] + size)
               for name, size in FEATURE_GROUPS)
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    network = bc_model.BCNetwork((16,))
    for inputs in (cruise_states(mission, policy, 64, seed=8)[0], viewpoint_states(mission, policy, 64, seed=8)[0]):
        packed = encoder.pack(inputs)
        base = network(encoder.frame(packed))
        boresight, first, _ = relabel.boresight_axes(packed)
        # Attitude, roll, body rate, pointing and target-attitude changes reach only the torque head.
        changes = [relabel.rotate_attitude(packed, first, 2.0), relabel.rotate_attitude(packed, boresight, 2.0),
                   relabel.shift_angular_rate(packed, boresight * 0.1)]
        guided = bool(inputs.get("target_attitude_valid", torch.zeros(1, dtype=torch.bool)).any())
        changes.append(relabel.rotate_target_attitude(packed, first, 2.0) if guided
                       else relabel.rotate_pointing(packed, first, 2.0))
        for rotated in changes:
            out = network(encoder.frame(rotated))
            assert torch.equal(out[:, :3], base[:, :3]) and not torch.equal(out[:, 3:], base[:, 3:])
        # The planner goal (about the radial; along its arc on regional rows) reaches only the force head.
        for moved in (relabel.rotate_goal(packed, 5.0), relabel.rotate_goal_arc(packed, 2.0))[:1 + guided]:
            goal = network(encoder.frame(moved))
            assert torch.equal(goal[:, 3:], base[:, 3:]) and not torch.equal(goal[:, :3], base[:, :3])
        # Total rows ignore the remaining arc (the tangent keeps its direction); coverage reaches neither head.
        if not guided:
            torch.testing.assert_close(encoder.frame(relabel.rotate_goal_arc(packed, 2.0)), encoder.frame(packed),
                                       atol=1e-6, rtol=0)
        assert torch.equal(network(encoder.frame(relabel.shift_coverage(packed, 0.2))), base)
    assert "force_index" not in network.state_dict() and {k.split(".")[0] for k in network.state_dict()} == {
        "force", "torque", "feature_mean", "feature_std"}


def _payload(schema, frame_size, network):
    mission = FreeFlyerConfig()
    contract = bc_model.mission_contract(mission)
    return {"schema": bc_model.CHECKPOINT_SCHEMA, "feature_schema": schema, "frame_size": frame_size,
            "hidden_sizes": [8], "mission_contract": contract, "contract_hash": bc_model.contract_hash(contract),
            "state_dict": network.state_dict()}


def test_single_head_checkpoints_are_refused(tmp_path):
    payload = {**_payload(bc_model.FEATURE_SCHEMA, FRAME_SIZE, bc_model.BCNetwork((8,))), "schema": "jwst-bc-mlp-v1"}
    torch.save(payload, tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="Not a compatible"):
        bc_model.read_checkpoint(tmp_path / "v1.pt")


def test_checkpoints_from_the_previous_frame_layout_are_refused(tmp_path):
    torch.save(_payload("jwst-bc-state-history-v1", 44, bc_model.BCNetwork((8,))), tmp_path / "old.pt")
    with pytest.raises(ValueError, match="feature schema"):
        bc_model.read_checkpoint(tmp_path / "old.pt")


def test_v2_and_v3_checkpoints_load_with_their_own_layouts(tmp_path):
    v2 = bc_model.BCNetwork((8,), bc_model.FEATURE_SCHEMA_V2)
    for name, payload in (("v2", _payload(bc_model.FEATURE_SCHEMA_V2, V2_SIZE, v2)),
                          ("v3", _payload(bc_model.FEATURE_SCHEMA, FRAME_SIZE, bc_model.BCNetwork((8,))))):
        torch.save(payload, tmp_path / f"{name}.pt")
        model, loaded = bc_model.load_checkpoint(tmp_path / f"{name}.pt")
        assert model.feature_schema == loaded["feature_schema"] and model.frame_size == loaded["frame_size"]
    torch.testing.assert_close(bc_model.load_checkpoint(tmp_path / "v2.pt")[0].force[0].weight, v2.force[0].weight)
    # A schema with another layout's size, or a v2 payload carrying v3 weights, is refused.
    for schema, size, network in ((bc_model.FEATURE_SCHEMA_V2, FRAME_SIZE, v2),
                                  (bc_model.FEATURE_SCHEMA, V2_SIZE, v2), (["jwst-bc-state-error-v3"], 61, v2)):
        torch.save(_payload(schema, size, network), tmp_path / "bad.pt")
        with pytest.raises(ValueError, match="feature schema"):
            bc_model.read_checkpoint(tmp_path / "bad.pt")
    mismatched = _payload(bc_model.FEATURE_SCHEMA_V2, V2_SIZE, bc_model.BCNetwork((8,)))
    with pytest.raises(RuntimeError, match="size mismatch"):
        bc_model.model_from_checkpoint(mismatched)
