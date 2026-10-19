"""The feedback-sensitivity gate passes a teacher-like linear policy, fails a policy without feedback, and skips tiny data."""
from dataclasses import asdict, replace

import pytest
import torch

from autonomous.behavior_cloning import expert_relabel as relabel, feedback_probes
from autonomous.behavior_cloning.bc_model import IN_NAVIGATION_GOAL, IN_POINTING, FeatureEncoder
from autonomous.environment.definitions import MissionPhase
from tests.autonomous.behavior_cloning.fixtures import cruise_states, cruise_teacher_config, tensor_body_mission


def _rows(count, seed=11, policy=None):
    mission, policy = tensor_body_mission(), policy or cruise_teacher_config()
    inputs, actions = cruise_states(mission, policy, count, seed=seed)
    encoder = FeatureEncoder(mission)
    packed = encoder.pack(inputs)
    return mission, policy, encoder, packed, actions


def _linear_policy(encoder, packed, actions):
    """Least-squares fit of the teacher on the frame: the policy a correct BC should converge to."""
    frame = encoder.frame(packed).double()
    design = torch.cat((frame, torch.ones((len(frame), 1), dtype=frame.dtype)), dim=1)
    coefficients = torch.linalg.pinv(design, rtol=1e-10) @ actions.double()
    return lambda features: (torch.cat((features.double(), torch.ones((len(features), 1), dtype=torch.float64)), dim=1)
                             @ coefficients).float()


def test_linear_teacher_fit_passes_and_a_feedback_free_policy_fails():
    mission, policy, encoder, packed, actions = _rows(1400)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    passing = feedback_probes.probe_feedback_sensitivity(
        _linear_policy(encoder, packed, actions), encoder, asdict(policy), packed, phases, actions,
        support_inputs=packed, support_phases=phases)
    assert passing["status"] == "passed", passing["failures"]
    assert passing["rows"]["sampled"] == 1400 and passing["skipped_probes"] == []
    # The channel references are the teacher's linear responses to the smallest velocity and angular-rate probes.
    assert passing["reference"]["force"] == pytest.approx(mission.mass_kg * policy.velocity_gain_per_s * 0.01
                                                           / mission.max_thrust_n)
    assert passing["reference"]["torque"] == pytest.approx(mission.inertia_kgm2 * policy.angular_velocity_gain_per_s
                                                            * 0.02 * mission.angular_velocity_limit_radps
                                                            / mission.max_torque_nm)
    assert all(m["passed"] for m in passing["probes"] if m["passed"] is not None)
    # Roll about the boresight is not a frame input: the memoryless teacher ignores it and so must the model.
    roll = [m for m in passing["probes"] if m["kind"] == "roll"]
    assert len(roll) == 4 and all(m["responsive"] is False and m["passed"] for m in roll)
    # Body rate about the boresight is damped by the teacher: a responsive torque probe, quiet in force.
    roll_rate = [m for m in passing["probes"] if m["kind"] == "roll_rate"]
    assert len(roll_rate) == 4 and all(m["responsive"] for m in roll_rate if m["channel"] == "torque")
    assert torch.equal(feedback_probes.probe_row_indices(phases), feedback_probes.probe_row_indices(phases.numpy()))
    assert len(feedback_probes.probe_row_indices(phases)) == 1400
    assert passing["replay_floor"]["force_teacher_mse"] < 1e-12
    assert passing["data_support"]["inspect"]["rows"] == 1400
    feedback_probes.require_feedback_gate({"feedback_sensitivity": passing})

    frozen = actions.mean(dim=0, keepdim=True)
    failing = feedback_probes.probe_feedback_sensitivity(
        lambda features: frozen.expand(len(features), -1), encoder, asdict(policy), packed, phases, actions)
    assert failing["status"] == "failed"
    failed = {m["name"] for m in failing["probes"] if m["passed"] is False}
    assert any(name.startswith("velocity_") for name in failed)
    assert any(name.startswith("attitude_") for name in failed)
    assert any(name.startswith("angular_rate_") for name in failed)
    with pytest.raises(RuntimeError, match="feedback-sensitivity gate"):
        feedback_probes.require_feedback_gate({"feedback_sensitivity": failing})


def test_quiet_channels_compare_the_excess_over_the_teacher_not_the_absolute_response():
    """With a half feedforward the teacher's torque reply to a velocity probe is small but not zero; a faithful
    copy of it must pass, a frozen policy must still fail."""
    policy = replace(cruise_teacher_config(), pointing_rate_feedforward=0.5)
    mission, policy, encoder, packed, actions = _rows(1400, policy=policy)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    result = feedback_probes.probe_feedback_sensitivity(_linear_policy(encoder, packed, actions), encoder,
                                                        asdict(policy), packed, phases, actions)
    assert result["status"] == "passed", result["failures"]
    quiet = [m for m in result["probes"] if m["kind"] == "velocity" and m["channel"] == "torque"]
    assert quiet and all(m["responsive"] is False and m["passed"] and m["teacher_response"] > 0 for m in quiet)
    assert all(m["excess_response"] < m["model_response"] + 1e-9 for m in quiet)


def test_deadband_teacher_keeps_a_positive_reference_and_probes_with_few_rows_are_skipped(monkeypatch):
    policy = replace(cruise_teacher_config(), velocity_deadband_mps=0.02, attitude_deadband_deg=0.5,
                     angular_rate_deadband_radps=0.005)
    mission, policy, encoder, packed, actions = _rows(900, policy=policy)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    result = feedback_probes.probe_feedback_sensitivity(_linear_policy(encoder, packed, actions), encoder,
                                                        asdict(policy), packed, phases, actions)
    assert result["reference"]["force"] > 0 and result["reference"]["torque"] > 0
    assert result["status"] in ("passed", "failed") and not any("limit 0.0000" in f for f in result["failures"])
    monkeypatch.setattr(feedback_probes, "MINIMUM_PROBE_ROWS", 10 ** 6)
    result = feedback_probes.probe_feedback_sensitivity(_linear_policy(encoder, packed, actions), encoder,
                                                        asdict(policy), packed, phases, actions)
    assert result["status"] == "not_evaluated" and len(result["skipped_probes"]) == len(result["probes"])
    assert all(m["passed"] is None for m in result["probes"])
    feedback_probes.require_feedback_gate({"feedback_sensitivity": result})


def test_force_only_feedback_fails_the_attitude_probes():
    mission, policy, encoder, packed, actions = _rows(900)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    linear = _linear_policy(encoder, packed, actions)
    torque_free = lambda features: torch.cat((linear(features)[:, :3], torch.zeros((len(features), 3))), dim=1)
    result = feedback_probes.probe_feedback_sensitivity(torque_free, encoder, asdict(policy), packed, phases, actions)
    assert result["status"] == "failed"
    assert all(m["passed"] for m in result["probes"] if m["channel"] == "force" and m["passed"] is not None)
    assert any(m["channel"] == "torque" and m["passed"] is False for m in result["probes"])


def test_small_fixtures_are_recorded_as_not_evaluated_and_pass_the_gate():
    mission, policy, encoder, packed, actions = _rows(40)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    result = feedback_probes.probe_feedback_sensitivity(lambda features: torch.zeros((len(features), 6)), encoder,
                                                        asdict(policy), packed, phases, actions)
    assert result["status"] == "not_evaluated" and result["probes"] == []
    feedback_probes.require_feedback_gate({"feedback_sensitivity": result})
    feedback_probes.require_feedback_gate({})


def _angle_deg(a, b):
    """Angle between row vectors via atan2: acos loses the near-zero angles the roll probes must leave at zero."""
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a, b, dim=1).norm(dim=1), (a * b).sum(dim=1)))


def test_every_probe_moves_only_its_own_columns_by_its_stated_magnitude():
    """The bands and channel references assume these constants; the shared primitives are pinned to them here."""
    mission, _, _, packed, _ = _rows(200)
    boresight, _, _ = relabel.boresight_axes(packed)
    radial = packed[:, relabel.POSITION] / packed[:, relabel.POSITION].norm(dim=1, keepdim=True)
    probes = feedback_probes.probe_set()
    assert [name for name, *_ in probes] == [
        *(f"velocity_{a}_{d:+.2f}mps" for d in (0.01, 0.05) for a in "xyz"),
        *(f"attitude_axis{w}_{d:g}deg" for d in (0.3, 2.0) for w in (1, 2)),
        *(f"angular_rate_{a}_{f:+.2f}" for f in (0.02, 0.10) for a in "xyz"),
        *(f"pointing_axis{w}_{d:g}deg" for d in (0.3, 2.0) for w in (1, 2)),
        "roll_0.3deg", "roll_2deg", "roll_rate_+0.02", "roll_rate_+0.10", "range_-0.10m", "range_+0.10m",
        "navigation_goal_1deg", "navigation_goal_5deg", "coverage_+0.2"]
    for name, kind, _, perturb in probes:
        probed = perturb(packed, mission)
        delta = probed - packed
        changed = set((delta != 0).any(dim=0).nonzero().flatten().tolist())
        magnitude = float(name.rsplit("_", 1)[1].rstrip("degmps"))
        expected = torch.full((len(packed),), magnitude)
        if kind == "velocity":
            column = relabel.LINEAR_VELOCITY.start + "xyz".index(name.split("_")[1])
            assert changed == {column}
            torch.testing.assert_close(delta[:, column], expected / mission.velocity_limit_mps)
        elif kind == "angular_rate":
            column = relabel.ANGULAR_VELOCITY.start + "xyz".index(name.split("_")[2])
            assert changed == {column}
            torch.testing.assert_close(delta[:, column], expected)
        elif kind == "roll_rate":
            assert changed <= set(range(relabel.ANGULAR_VELOCITY.start, relabel.ANGULAR_VELOCITY.stop))
            torch.testing.assert_close(delta[:, relabel.ANGULAR_VELOCITY], boresight * magnitude)
        elif kind in ("attitude", "roll"):
            assert changed <= set(range(relabel.QUATERNION.start, relabel.QUATERNION.stop))
            tilt = _angle_deg(relabel.boresight_axes(probed)[0], boresight)
            torch.testing.assert_close(tilt, expected if kind == "attitude" else torch.zeros_like(expected),
                                       atol=2e-3, rtol=0)
            assert (probed[:, relabel.QUATERNION][:, 3] >= 0).all()
        elif kind == "pointing":
            assert changed <= set(range(IN_POINTING.start, IN_POINTING.stop))
            torch.testing.assert_close(_angle_deg(probed[:, IN_POINTING], packed[:, IN_POINTING]), expected,
                                       atol=2e-3, rtol=0)
            torch.testing.assert_close(probed[:, IN_POINTING].norm(dim=1), packed[:, IN_POINTING].norm(dim=1))
        elif kind == "range":
            assert changed <= set(range(relabel.POSITION.start, relabel.POSITION.stop))
            torch.testing.assert_close(probed[:, relabel.POSITION].norm(dim=1) - packed[:, relabel.POSITION].norm(dim=1),
                                       expected / mission.max_range_m, atol=1e-6, rtol=0)
        elif kind == "navigation_goal":
            assert changed <= set(range(IN_NAVIGATION_GOAL.start, IN_NAVIGATION_GOAL.stop))
            goal, moved = packed[:, IN_NAVIGATION_GOAL], probed[:, IN_NAVIGATION_GOAL]
            before = goal - (goal * radial).sum(dim=1, keepdim=True) * radial
            after = moved - (moved * radial).sum(dim=1, keepdim=True) * radial
            torch.testing.assert_close(_angle_deg(after, before), expected, atol=2e-3, rtol=0)
            torch.testing.assert_close((moved * radial).sum(dim=1), (goal * radial).sum(dim=1))
        else:
            assert kind == "coverage" and changed == {relabel.COVERAGE}
            torch.testing.assert_close(delta[:, relabel.COVERAGE],
                                       torch.full((len(packed),), feedback_probes.COVERAGE_PROBE))
