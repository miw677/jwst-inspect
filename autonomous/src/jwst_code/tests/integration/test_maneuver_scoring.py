"""Physical-state request outcomes, independent scoring controls and persisted summary reconstruction."""
import csv
import json
import math
from dataclasses import replace

import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, Maneuver, MissionPhase, RewardWeights, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.metrics import compute_episode_metrics, recompute_episode_metrics
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS, build_telemetry_row
from interface.run_config import defaults, mission_config, validate_config
from interface.group2.group2_capture import Group2Capture


def snapshot(radius=25.0, *, offset=0.0, radial=0.0, tangent=0.0, count=1):
    """Build a true-state input; no coordinate writes or controller decisions occur inside the core."""
    return TargetRelativeState(
        torch.tensor([[radius, offset, 0.0]]).repeat(count, 1),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(count, 1),
        torch.tensor([[radial, tangent, 0.0]]).repeat(count, 1), torch.zeros(count, 3),
    )


def environment(**settings):
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, **settings)
    env = InspectionEnvironment(cfg)
    env.reset(seed=9)
    env._phase[:] = MissionPhase.INSPECT
    return env


def record(env, supplied, step):
    env.step(supplied, torch.tensor([step]), step_id=step)
    return build_telemetry_row(env.get_last_telemetry(), backend="state-test")


def test_ordinary_scoring_starts_at_inspection_and_stays_on_until_reset():
    env = InspectionEnvironment(replace(FreeFlyerConfig(), hold_min_steps=2, latency_steps=0))
    env.reset(seed=9)
    env.prepare_action(torch.ones(1, 6))
    approach = record(env, snapshot(36.), 1)
    assert approach["phase"] == "approach" and approach["reward"] == 0
    assert approach["standoff_error_m"] == 11 and approach["translation_effort_ns"] > 0

    hold = record(env, snapshot(25.5), 2)
    assert hold["phase"] == "hold" and hold["new_coverage"] > 0 and hold["reward"] == 0
    inspect = record(env, snapshot(25.5), 3)
    assert inspect["phase"] == "inspect" and inspect["new_coverage"] == 0
    expected = -.5 * .5 - .05 * inspect["translation_effort_ns"] - .5 * inspect["attitude_effort_nms"]
    assert inspect["reward"] == pytest.approx(expected)
    drift = record(env, snapshot(28.), 4)
    assert drift["phase"] == "approach" and drift["reward"] < -1.5
    # Revisiting a view or drifting outward must not restart the initial unscored period.
    assert record(env, snapshot(25.5), 5)["reward"] < 0
    env.reset(seed=10)
    assert record(env, snapshot(36.), 1)["reward"] == 0


@pytest.mark.parametrize("radius,speed,expected", [(36., .81, -.5), (51., 0., -50.), (19., 0., -50.)])
def test_initial_flight_still_scores_safety_violations(radius, speed, expected):
    env = InspectionEnvironment(replace(FreeFlyerConfig(), velocity_limit_mps=.8))
    env.reset(seed=9)
    assert record(env, snapshot(radius, tangent=speed), 1)["reward"] == expected


def test_inspection_scoring_start_is_per_environment_and_partial_reset():
    env = InspectionEnvironment(replace(FreeFlyerConfig(), hold_min_steps=1), num_envs=2)
    env.reset(seed=9)
    state = snapshot(25.5, count=2)
    state.position_m[1, 0] = 36.
    reward, _, _ = env.step(state, torch.tensor([1, 1]), step_id=1)
    assert reward[0] != 0 and reward[1] == 0
    state.position_m[:, 0] = 25.5
    env.step(state, torch.tensor([2, 2]), step_id=2)
    env.reset(torch.tensor([0]), seed=10)
    reward, _, _ = env.step(snapshot(36., count=2), torch.tensor([1, 3]), step_id=3)
    assert reward[0] == 0 and reward[1] < 0


@pytest.mark.parametrize("with_hover", [False, True])
def test_capture_transition_accepts_core_hover_measurement_before_csv_append(tmp_path, with_hover):
    """Persist real core telemetry through the capture callback before writing the flight CSV."""
    from tests.helpers import recorder

    env = environment()
    if with_hover:
        assert env.request_flight_command("hover", snapshot())["accepted"]
    row = record(env, snapshot(offset=.05), 1)
    capture = object.__new__(Group2Capture)
    capture.output = tmp_path
    frame = {"frame_id": 0, "episode_id": row["episode_id"], "control_step": 0}
    action = [[0.0] * 6]
    capture.record_transition(frame, action=action, telemetry=row)
    text = (tmp_path / "transitions.jsonl").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    saved = json.loads(text)
    assert saved["frame_id"] == 0 and saved["commanded_action"] == action
    assert saved["next_telemetry"]["step"] == 1
    assert saved["next_telemetry"]["reward"] == row["reward"]
    if with_hover:
        assert saved["next_telemetry"]["hover_position_error_m"] == pytest.approx(.05)
        assert row["hover_position_error_m"] == pytest.approx(.05)
    else:
        assert saved["next_telemetry"]["hover_position_error_m"] is None
        assert math.isnan(row["hover_position_error_m"])
    records = recorder(tmp_path / "metrics", env.mission_cfg)
    try:
        records.begin_episode()
        records.append(row)
        records.end_episode()
    finally:
        records.finish()
    with (tmp_path / "metrics/telemetry.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    csv_error = float(rows[0]["hover_position_error_m"])
    assert csv_error == pytest.approx(.05) if with_hover else math.isnan(csv_error)


@pytest.mark.parametrize("offset,speed,success", [(.2, 0., False), (0., .1, False), (.199, .099, True)])
def test_hover_uses_strict_distance_and_total_speed_without_dwell(offset, speed, success):
    env = environment()
    assert env.request_flight_command("hover", snapshot())["accepted"]
    row = record(env, snapshot(offset=offset, tangent=speed), 1)
    assert row["hover_completed_event"] is success
    assert row["maneuver_reward"] == (10 if success else 0)
    assert row["reward"] == row["maneuver_reward"]


def test_all_four_successes_wait_for_motion_settle_once_and_rebuild_from_csv(tmp_path):
    cfg = RewardWeights(hover_success=11, hover_inspect_success=22, abort_success=33, abort_inspect_success=44)
    env = environment(reward_weights=cfg)
    rows = []

    def step(supplied):
        row = record(env, supplied, len(rows) + 1)
        rows.append(row)
        return row

    assert env.request_flight_command("hover", snapshot())["accepted"]
    row = step(snapshot())
    assert row["hover_completed_event"] and row["reward"] == 11
    # Repeated engine callbacks return the same snapshot; they do not settle or count again.
    env.step(snapshot(), torch.tensor([1]), step_id=1)
    assert env._pending_maneuver[0] == Maneuver.NONE
    assert step(snapshot(offset=.4))["reward"] == 0  # Drift/recovery cannot claim another bonus.
    assert step(snapshot())["reward"] == 0
    assert env.request_flight_command("continue_inspection", snapshot())["accepted"]
    assert not step(snapshot())["hover_inspect_completed_event"]
    assert not step(snapshot(tangent=.24))["hover_inspect_completed_event"]
    row = step(snapshot(tangent=.3))
    assert row["hover_inspect_completed_event"] and row["reward"] == 22

    assert env.request_flight_command("abort", snapshot(tangent=.3))["accepted"]
    row = step(snapshot(env.mission_cfg.abort_orbit_radius_m))
    assert row["phase"] == "outer_orbit" and not row["abort_completed_event"]
    assert not row["abort_success"] and row["reward"] == 0
    assert not step(snapshot(env.mission_cfg.abort_orbit_radius_m, radial=.2, tangent=.3))["abort_completed_event"]
    row = step(snapshot(env.mission_cfg.abort_orbit_radius_m, tangent=.3))
    assert row["abort_completed_event"] and row["reward"] == 33
    assert step(snapshot(env.mission_cfg.abort_orbit_radius_m, tangent=.3))["reward"] == 0

    assert env.request_flight_command("return_to_inspect", snapshot(env.mission_cfg.abort_orbit_radius_m))["accepted"]
    row = step(snapshot())
    assert row["phase"] == "inspect" and not row["return_completed_event"]
    assert row["reward"] == 0
    row = step(snapshot(tangent=.3))
    assert row["return_completed_event"] and row["reward"] == 44
    assert not step(snapshot(tangent=.3))["return_completed_event"]

    summary = compute_episode_metrics(rows)
    assert summary["maneuver_reward"] == 110
    for key in ("hover_completed_count", "hover_inspect_completed_count", "abort_completed_count", "return_to_inspect_count"):
        assert summary[key] == 1
    path = tmp_path / "telemetry.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TELEMETRY_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(row, episode_status="running") for row in rows)
    rebuilt = recompute_episode_metrics(path)[0]
    for key, value in summary.items():
        if isinstance(value, float):
            assert rebuilt[key] == pytest.approx(value, nan_ok=True)
        else:
            assert rebuilt[key] == value


@pytest.mark.parametrize("command,start_phase,prefix,penalty", [
    ("hover", MissionPhase.INSPECT, "hover", -11),
    ("continue_inspection", MissionPhase.HOVER, "hover_inspect", -22),
    ("abort", MissionPhase.INSPECT, "abort", -33),
    ("return_to_inspect", MissionPhase.OUTER_ORBIT, "return", -44),
])
def test_pending_request_fails_only_once_at_step_limit(command, start_phase, prefix, penalty):
    weights = RewardWeights(hover_failure=-11, hover_inspect_failure=-22, abort_failure=-33, abort_inspect_failure=-44)
    env = environment(episode_length_steps=2, reward_weights=weights)
    env._phase[:] = start_phase
    assert env.request_flight_command(command, snapshot())["accepted"]
    pending = snapshot(radius=29., tangent=.15)
    assert record(env, pending, 1)["reward"] == 0
    row = record(env, pending, 2)
    assert row[f"{prefix}_failed_event"] and not row[f"{prefix}_completed_event"]
    assert row["maneuver_reward"] == penalty and row["reward"] == penalty
    assert record(env, pending, 3)["maneuver_reward"] == 0


def test_cancellation_safety_final_step_and_selected_reset():
    env = environment(episode_length_steps=2)
    env.request_flight_command("hover", snapshot())
    # Replacing an unfinished hover cancels it. It must not consume the resume outcome.
    env.request_flight_command("continue_inspection", snapshot())
    row = record(env, snapshot(tangent=.3), 2)
    assert not row["hover_failed_event"] and row["hover_inspect_completed_event"]
    assert row["maneuver_reward"] == 10  # Success on the final safe step takes precedence over timeout.
    env = environment()
    env.request_flight_command("hover", snapshot())
    bad = snapshot(19.)
    row = record(env, bad, 1)
    assert row["hover_failed_event"] and row["reward"] == -60  # One failure plus existing safety penalty.
    env = environment()
    env.request_flight_command("hover", snapshot())
    spinning = snapshot()
    spinning.angular_velocity_radps[0, 0] = 1
    row = record(env, spinning, 1)
    assert not row["hover_completed_event"] and row["reward"] == -50

    env = InspectionEnvironment(FreeFlyerConfig(), num_envs=2)
    env.reset()
    env._phase[:] = MissionPhase.INSPECT
    env.request_flight_command("hover", snapshot(count=2))
    env.reset(torch.tensor([0]))
    assert env._pending_maneuver.tolist() == [Maneuver.NONE, Maneuver.HOVER]
    env.step(snapshot(count=2), torch.tensor([1, 1]), step_id=1)
    assert env.get_last_telemetry()["hover_completed_event"].tolist() == [False, True]


def test_dashboard_eight_independent_outcomes_and_capped_cruise_target():
    config = defaults()
    for i, name in enumerate(("hover", "hover_inspect", "abort", "abort_inspect"), 1):
        config["reward"][f"{name}_failure"] = -i * 10
        config["reward"][f"{name}_success"] = i * 10
    config["scripted"].update(approach_speed_mps=.5, orbit_speed_mps=.5, abort_speed_mps=.5)
    config["mission"]["velocity_limit_mps"] = .5
    cfg = mission_config(FreeFlyerConfig(), validate_config(config))
    assert cfg.maneuver_cruise_speed_mps == pytest.approx(.5)  # v3 fixes the Scripted cap fraction at 1.0.
    assert cfg.reward_weights.hover_failure == -10 and cfg.reward_weights.abort_inspect_success == 40
    config["controller"] = "ppo"
    config["checkpoint"] = "example/model.pt"
    ppo_cfg = mission_config(FreeFlyerConfig(), validate_config(config))
    assert ppo_cfg.maneuver_cruise_speed_mps == pytest.approx(.45)  # PPO overrides use default Scripted .9 cap.
    for key, value in (("hover_failure", 1), ("abort_success", -1), ("abort_inspect_failure", -51),
                       ("hover_inspect_success", 51), ("hover_failure", float("nan"))):
        invalid = defaults()
        invalid["reward"][key] = value
        with pytest.raises(ValueError):
            validate_config(invalid)


def test_pending_manual_steps_keep_effort_measurements_without_inspection_penalties():
    env = environment()
    env.request_flight_command("hover", snapshot())
    env.prepare_action(torch.ones(1, 6))
    env.prepare_action(torch.ones(1, 6))
    row = record(env, snapshot(27.), 1)
    assert row["translation_effort_ns"] > 0 and row["attitude_effort_nms"] > 0
    assert row["standoff_error_m"] == 2 and row["reward"] == 0
