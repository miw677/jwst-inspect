"""The feedback-sensitivity gate passes a teacher-like linear policy, fails one without feedback, skips tiny data."""
from dataclasses import asdict, replace

import pytest
import torch

from autonomous.behavior_cloning import expert_relabel as relabel, feedback_probes
from autonomous.behavior_cloning.bc_model import IN_NAVIGATION_GOAL, IN_POINTING, IN_REGION_MODE, FeatureEncoder
from autonomous.environment.definitions import MissionPhase
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import (
    assert_golden_tree, golden, golden_cruise_rows, golden_json, viewpoint_states,
)
from tests.autonomous.behavior_cloning.fixtures import (
    angle_deg, cruise_states, cruise_teacher_config, linear_fit, tensor_body_mission,
)


def _rows(count, seed=11, policy=None):
    mission, policy = tensor_body_mission(), policy or cruise_teacher_config()
    inputs, actions = cruise_states(mission, policy, count, seed=seed)
    encoder = FeatureEncoder(mission)
    packed = encoder.pack(inputs)
    return mission, policy, encoder, packed, actions


def _linear_policy(encoder, packed, actions, columns=slice(None)):
    """Least-squares fit of the teacher on (some columns of) the frame: the policy a correct BC converges to."""
    coefficients, _ = linear_fit(encoder.frame(packed)[:, columns], actions)
    return lambda features: (torch.cat((features[:, columns].double(), torch.ones((len(features), 1),
                                                                                  dtype=torch.float64)), dim=1)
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
    # Total inspection rows alone: the other strata hold no rows and are recorded, not judged.
    assert {name: s["status"] for name, s in passing["strata"].items()} == {
        "total_inspect": "passed", "total_hover": "not_evaluated", "guided_inspect": "not_evaluated",
        "guided_hover": "not_evaluated"}
    assert all(m["stratum"] == "total_inspect" for m in passing["probes"])
    # Roll about the boresight is not a frame input: the memoryless teacher ignores it and so must the model.
    roll = [m for m in passing["probes"] if m["kind"] == "roll"]
    assert len(roll) == 4 and all(m["responsive"] is False and m["passed"] for m in roll)
    # Body rate about the boresight is damped by the teacher: a responsive torque probe, quiet in force.
    roll_rate = [m for m in passing["probes"] if m["kind"] == "roll_rate"]
    assert len(roll_rate) == 4 and all(m["responsive"] for m in roll_rate if m["channel"] == "torque")
    assert torch.equal(feedback_probes.probe_row_indices(phases), feedback_probes.probe_row_indices(phases.numpy()))
    assert len(feedback_probes.probe_row_indices(phases)) == 1400
    assert passing["strata"]["total_inspect"]["replay_floor"]["force_teacher_mse"] < 1e-12
    assert passing["data_support"]["inspect"]["rows"] == 1400 and passing["data_support"]["inspect"]["guided_rows"] == 0
    feedback_probes.require_feedback_gate({"feedback_sensitivity": passing})

    frozen = actions.mean(dim=0, keepdim=True)
    failing = feedback_probes.probe_feedback_sensitivity(
        lambda features: frozen.expand(len(features), -1), encoder, asdict(policy), packed, phases, actions)
    assert failing["status"] == "failed"
    failed = {m["name"] for m in failing["probes"] if m["passed"] is False}
    assert all(failure.startswith("total_inspect: ") for failure in failing["failures"])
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
    assert result["failures"] == ["total_inspect: only 40 rows; the gate needs 500"]
    feedback_probes.require_feedback_gate({"feedback_sensitivity": result})
    feedback_probes.require_feedback_gate({})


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
    assert [name for name, *_ in feedback_probes.probe_set("total_hover")] == [name for name, *_ in probes]
    for stratum in ("guided_inspect", "guided_hover"):
        guided = feedback_probes.probe_set(stratum)
        names = [name for name, *_ in guided]
        arcs = ["goal_arc_0.25deg", "goal_arc_1deg"] if stratum == "guided_inspect" else []
        assert names == [name for name, *_ in probes][:-1] + arcs + ["coverage_+0.2"]
        # A target attitude tracks roll, so roll is judged by the attitude band on guided rows.
        assert {family for _, kind, family, _ in guided if kind == "roll"} == {"attitude"}
    assert {family for _, kind, family, _ in probes if kind == "roll"} == {"invariance"}
    with pytest.raises(ValueError, match="stratum"):
        feedback_probes.probe_set("pooled")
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
            tilt = angle_deg(relabel.boresight_axes(probed)[0], boresight)
            torch.testing.assert_close(tilt, expected if kind == "attitude" else torch.zeros_like(expected),
                                       atol=2e-3, rtol=0)
            assert (probed[:, relabel.QUATERNION][:, 3] >= 0).all()
        elif kind == "pointing":
            assert changed <= set(range(IN_POINTING.start, IN_POINTING.stop))
            torch.testing.assert_close(angle_deg(probed[:, IN_POINTING], packed[:, IN_POINTING]), expected,
                                       atol=2e-3, rtol=0)
            torch.testing.assert_close(probed[:, IN_POINTING].norm(dim=1), packed[:, IN_POINTING].norm(dim=1))
        elif kind == "range":
            assert changed <= set(range(relabel.POSITION.start, relabel.POSITION.stop))
            torch.testing.assert_close(
                probed[:, relabel.POSITION].norm(dim=1) - packed[:, relabel.POSITION].norm(dim=1),
                expected / mission.max_range_m, atol=1e-6, rtol=0)
        elif kind == "navigation_goal":
            assert changed <= set(range(IN_NAVIGATION_GOAL.start, IN_NAVIGATION_GOAL.stop))
            goal, moved = packed[:, IN_NAVIGATION_GOAL], probed[:, IN_NAVIGATION_GOAL]
            before = goal - (goal * radial).sum(dim=1, keepdim=True) * radial
            after = moved - (moved * radial).sum(dim=1, keepdim=True) * radial
            torch.testing.assert_close(angle_deg(after, before), expected, atol=2e-3, rtol=0)
            torch.testing.assert_close((moved * radial).sum(dim=1), (goal * radial).sum(dim=1))
        else:
            assert kind == "coverage" and changed == {relabel.COVERAGE}
            torch.testing.assert_close(delta[:, relabel.COVERAGE],
                                       torch.full((len(packed),), feedback_probes.COVERAGE_PROBE))


def test_goal_arc_probes_move_only_the_goal_along_its_great_circle():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, _ = viewpoint_states(mission, policy, 200, seed=3)
    packed = FeatureEncoder(mission).pack(inputs)
    radial = packed[:, relabel.POSITION] / packed[:, relabel.POSITION].norm(dim=1, keepdim=True)
    for name, kind, family, perturb in feedback_probes.probe_set("guided_inspect"):
        if kind != "goal_arc":
            continue
        probed = perturb(packed, mission)
        changed = set(((probed - packed) != 0).any(dim=0).nonzero().flatten().tolist())
        assert family == "translation" and changed <= set(range(IN_NAVIGATION_GOAL.start, IN_NAVIGATION_GOAL.stop))
        # The remaining arc grows by exactly the probe angle, i.e. by angle * standoff metres along the sphere.
        magnitude = float(name.rsplit("_", 1)[1].rstrip("deg"))
        torch.testing.assert_close(angle_deg(radial, probed[:, IN_NAVIGATION_GOAL])
                                   - angle_deg(radial, packed[:, IN_NAVIGATION_GOAL]),
                                   torch.full((len(packed),), magnitude), atol=2e-3, rtol=0)


def test_rows_are_sampled_per_mode_bit_and_phase_and_pole_cap_rows_are_left_out():
    inspect, hover, abort = (int(phase) for phase in (MissionPhase.INSPECT, MissionPhase.HOVER, MissionPhase.ABORT))
    phases = torch.tensor([inspect] * 6 + [hover] * 4 + [abort] * 2)
    inputs = torch.zeros((12, 44))
    inputs[[3, 4, 5, 8, 9, 10], IN_REGION_MODE.start] = 1.0
    polar = torch.zeros(12, dtype=torch.bool)
    polar[[5, 9]] = True
    strata = feedback_probes.probe_strata(phases, inputs, polar)
    assert {name: (count, sorted(rows.tolist())) for name, (count, rows) in strata.items()} == {
        "total_inspect": (3, [0, 1, 2]), "total_hover": (2, [6, 7]), "guided_inspect": (2, [3, 4]),
        "guided_hover": (1, [8])}
    assert feedback_probes.probe_row_indices(phases, inputs, polar).tolist() == [0, 1, 2, 3, 4, 6, 7, 8]
    assert feedback_probes.probe_row_indices(phases).tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    # On Total data the inspection sample is the one drawn before strata existed (same seed, same order).
    mixed = (torch.arange(5000) * 7) % 8
    inspection = feedback_probes.probe_strata(mixed)["total_inspect"][1]
    assert torch.equal(inspection, torch.from_numpy(golden()["probe__mixed_indices"]))


def test_total_inspection_probes_reproduce_the_results_before_viewpoint_guidance():
    """A fixed linear policy of the v2 columns on Total cruise rows: every Total measurement is unchanged."""
    data = golden()
    packed, actions = golden_cruise_rows(data)
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    coefficients = torch.from_numpy(data["probe__coefficients"])

    def model(features):
        columns = torch.cat((features[:, :53].double(), torch.ones((len(features), 1), dtype=torch.float64)), dim=1)
        return (columns @ coefficients).float()

    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    result = feedback_probes.probe_feedback_sensitivity(model, FeatureEncoder(mission), asdict(policy), packed,
                                                        phases, actions)
    before = golden_json(data, "probe__result")
    stratum = result["strata"]["total_inspect"]
    assert_golden_tree([{key: value for key, value in m.items() if key != "stratum"} for m in result["probes"]],
                       before["probes"])
    assert_golden_tree([result["status"], stratum["damping_balance"], stratum["replay_floor"], stratum["sampled"]],
                       [before["status"], before["damping_balance"], before["replay_floor"], before["rows"]["sampled"]])
    assert result["reference"] == before["reference"] and result["schema"] != before["schema"]


def test_guided_strata_judge_target_attitude_rows_with_roll_in_the_attitude_band():
    """A linear fit of the guided teacher on regional braking rows passes the guided-Inspect stratum, including
    responsive roll and goal-arc probes; a fit without the regional braking columns fails the goal-arc probes."""
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, actions = viewpoint_states(mission, policy, 900, seed=12)
    encoder = FeatureEncoder(mission)
    packed = encoder.pack(inputs)
    phases = inputs["flight_phase"]
    polar = torch.zeros(len(packed), dtype=torch.bool)
    polar[:100] = True
    result = feedback_probes.probe_feedback_sensitivity(_linear_policy(encoder, packed, actions), encoder,
                                                        asdict(policy), packed, phases, actions, polar_cap=polar)
    assert result["status"] == "passed", result["failures"]
    stratum = result["strata"]["guided_inspect"]
    assert stratum["status"] == "passed" and stratum["rows"] == stratum["sampled"] == 800
    assert result["strata"]["total_inspect"]["rows"] == 0
    roll = [m for m in result["probes"] if m["kind"] == "roll" and m["channel"] == "torque"]
    assert roll and all(m["family"] == "attitude" and m["responsive"] and m["passed"] for m in roll)
    arcs = [m for m in result["probes"] if m["kind"] == "goal_arc" and m["channel"] == "force"]
    assert len(arcs) == 2 and all(m["responsive"] and m["passed"] for m in arcs)
    pointing = [m for m in result["probes"] if m["kind"] == "pointing" and m["channel"] == "torque"]
    assert pointing and all(m["responsive"] is False and m["passed"] for m in pointing)
    blind = feedback_probes.probe_feedback_sensitivity(
        _linear_policy(encoder, packed, actions, columns=slice(0, 53)), encoder, asdict(policy), packed, phases,
        actions, polar_cap=polar)
    assert blind["status"] == "failed" and all(f.startswith("guided_inspect: ") for f in blind["failures"])
    assert any("goal_arc_" in failure for failure in blind["failures"])


def test_row_gains_leave_out_rows_where_the_teacher_barely_reacts():
    """A ratio over a near-zero teacher reaction is unbounded; such rows must not set the gain percentiles."""
    reference = 0.1
    dt = torch.tensor([[0.2, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.0, 0.0], [1e-4, 0.0, 0.0], [1e-6, 0.0, 0.0]])
    dm = dt * 0.9 + torch.tensor([[0.01, 0.0, 0.0]])          # a faithful student with a 0.01 offset on every row
    unfloored = feedback_probes._row_gains(dt, dm, 0.0)
    assert unfloored.numel() == 5 and unfloored.max() > 100     # the 1e-6 row alone gives a gain near 10,000
    gains = feedback_probes._row_gains(dt, dm, feedback_probes.GAIN_ROW_FLOOR * reference)
    assert gains.numel() == 3                                   # rows reacting by at least 0.02 stay
    assert gains.min() > 0.9 and gains.max() < 1.2
    assert feedback_probes._row_gains(dt, dm, 10.0).numel() == 0
    # The threshold is recorded with the other gate constants.
    mission, policy, encoder, packed, actions = _rows(1400)
    phases = torch.full((len(packed),), int(MissionPhase.INSPECT))
    report = feedback_probes.probe_feedback_sensitivity(
        _linear_policy(encoder, packed, actions), encoder, asdict(policy), packed, phases, actions,
        support_inputs=packed, support_phases=phases)
    assert report["thresholds"]["gain_row_floor"] == feedback_probes.GAIN_ROW_FLOOR
    judged = report["strata"]["total_inspect"]["judged_gains"]
    assert judged and all(0 <= entry["rows"] <= 1400 for entry in judged.values())
    # On every responsive probe of a faithful linear policy the floored and the recorded gains agree.
    for m in report["probes"]:
        if m["responsive"] and m["passed"] is not None:
            assert judged[f"{m['name']} {m['channel']}"]["median"] == pytest.approx(m["gain"]["median"], abs=1e-3)

def test_band_breach_names_the_bound_that_failed():
    """A tail breach must not be reported as a median breach (seen on job 28120, 2026-10-28)."""
    band = feedback_probes.GAIN_BANDS["translation"]
    tail = {"median": 0.62, "p10": 0.226, "p90": 0.925, "rows": 1383}
    fmt = feedback_probes._fmt
    assert feedback_probes._band_breach(tail, band) == f"p10 {fmt(0.226)} below 0.3"
    both = {"median": 0.5, "p10": 0.1, "p90": 2.5, "rows": 10}
    assert feedback_probes._band_breach(both, band) == (f"median {fmt(0.5)} outside (0.6, 1.4), p10 {fmt(0.1)} below 0.3, "
                                                        f"p90 {fmt(2.5)} above 2.0")
    assert feedback_probes._band_breach({"median": None, "p10": None, "p90": None, "rows": 0}, band).startswith("median")
