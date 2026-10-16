"""Tests corresponding to autonomous/evaluation/test_metrics.py."""

from autonomous.evaluation.metrics import compare_actions
from autonomous.evaluation.metrics import compute_episode_metrics
from autonomous.evaluation.metrics import compute_gate_summary
import numpy as np
import pytest


def test_action_metrics_accept_precomputed_actions_and_validate_shapes():
    result = compare_actions(np.zeros((2, 6)), np.ones((2, 6)), np.full((2, 6), .5))
    np.testing.assert_array_equal(result['realtime_minus_truth'], -.5)
    for invalid in (np.zeros(6), np.full((2, 6), np.nan), np.zeros((3, 6))):
        with pytest.raises(ValueError):
            compare_actions(invalid, np.ones((2, 6)), np.zeros((2, 6)))


def _record(step, x, coverage, **overrides):
    record = {
        "episode_id": 1,
        "seed": 10,
        "step": step,
        "dt_s": 0.1,
        "phase": "inspect",
        "position_x_m": x,
        "position_y_m": 0.0,
        "position_z_m": 0.0,
        "range_m": abs(x),
        "speed_mps": 0.1,
        "angular_speed_radps": 0.02,
        "coverage_fraction": coverage,
        "nbv_goal_reached_event": step == 2,
        "camera_pointing_error_deg": 1.0,
        "camera_aligned": True,
        "translation_effort_ns": 0.01,
        "attitude_effort_nms": 0.001,
        "keepout_violation": False,
        "corridor_violation": False,
        "velocity_violation": False,
        "angular_velocity_violation": False,
        "abort_requested": False,
        "abort_trigger_event": False,
        "abort_success": False,
        "task_success": step == 2,
        "termination_reason": "mission_success" if step == 2 else "",
    }
    record.update(overrides)
    return record

def test_episode_metrics_cover_standoff_path_and_safety():
    metrics = compute_episode_metrics(
        [_record(1, 15.0, 0.2), _record(2, 15.1, 0.4)],
        standoff_target_m=15.0,
        coverage_target=0.35,
    )

    assert metrics["task_success"]
    assert metrics["final_coverage"] == 0.4
    assert metrics["standoff_mae_m"] == pytest.approx(0.05)
    assert round(metrics["path_length_m"], 6) == 0.1
    assert metrics["time_to_coverage_target_s"] == pytest.approx(0.2)
    assert metrics["nbv_goals_reached"] == 1
    assert metrics["p95_pointing_error_deg"] == pytest.approx(1.0)
    assert metrics["camera_aligned_fraction"] == pytest.approx(1.0)
    assert metrics["translation_effort_ns"] == pytest.approx(0.02)
    assert metrics["attitude_effort_nms"] == pytest.approx(0.002)


def test_hover_counts_inspection_quality_time_and_safety_without_adding_coverage():
    """Hover remains physical inspection; its repeated view earns no extra coverage or NBV arrivals."""
    records = [
        _record(1, 25., .4, standoff_error_m=0., nbv_goal_reached_event=False),
        _record(2, 25.4, .4, phase="hover", standoff_error_m=.4, camera_pointing_error_deg=5.,
                camera_aligned=False, nbv_goal_reached_event=False),
        _record(3, 25., .4, phase="hover", standoff_error_m=0., nbv_goal_reached_event=False,
                velocity_violation=True),
    ]
    metrics = compute_episode_metrics(records)
    assert metrics["steps"] == 3 and metrics["duration_s"] == pytest.approx(.3)
    assert metrics["standoff_mae_m"] == pytest.approx(.4 / 3)
    assert metrics["camera_aligned_fraction"] == pytest.approx(2 / 3)
    assert metrics["final_coverage"] == .4 and metrics["nbv_goals_reached"] == 0
    assert metrics["velocity_violation_count"] == 1 and not metrics["task_success"]
    assert metrics["keepout_violation_count"] == 0


@pytest.mark.parametrize("phases, expected", [
    (["inspect", "inspect"], (0, 0, 0)),
    (["hover", "hover"], (1, 2, 0)),
    (["inspect", "hover", "hover", "inspect", "hover", "abort", "abort", "outer_orbit", "return"], (2, 3, 2)),
])
def test_maneuver_totals_use_recorded_phases_and_summary_reads_do_not_advance_them(phases, expected):
    """Count segments/rows once, excluding outer orbit and return even when abort_requested remains true."""
    from autonomous.evaluation.metrics import OnlineEpisodeMetrics

    accumulator = OnlineEpisodeMetrics(standoff_target_m=25.)
    records = []
    for step, phase in enumerate(phases, 1):
        record = _record(step, 25., .4, phase=phase, abort_requested=phase in {"abort", "outer_orbit"})
        records.append(record)
        accumulator.append(record)
    first = accumulator.summary()
    accumulator.set_outcome("paused")
    paused = accumulator.summary()
    accumulator.set_outcome("running")
    resumed = accumulator.summary()
    rebuilt = compute_episode_metrics(records, standoff_target_m=25.)
    for result in (first, paused, resumed, rebuilt):
        assert tuple(result[key] for key in ("hover_count", "hover_steps", "abort_steps")) == expected
        assert result["steps"] == len(phases)

def test_gate_requires_all_safety_and_abort_checks():
    nominal = compute_episode_metrics(
        [_record(1, 15.0, 0.2), _record(2, 15.1, 0.4)],
        standoff_target_m=15.0,
        coverage_target=0.35,
    )
    abort = dict(nominal)
    abort.update(
        {
            "episode_id": 2,
            "abort_injected": True,
            "abort_success": True,
            "termination_reason": "abort_success",
        }
    )

    summary = compute_gate_summary(
        [nominal, abort],
        min_episodes=2,
        standoff_target_m=15.0,
        coverage_target=0.35,
    )
    assert summary["gate_green"]
    assert all(summary["checks"].values())


@pytest.mark.parametrize("outside_range", [False, True])
def test_gate_checks_range_after_a_completed_abort(outside_range):
    """A completed retreat cannot hide a later activity-range violation from the run-level gate."""
    nominal = compute_episode_metrics([_record(1, 25., .96)], standoff_target_m=25., coverage_target=.95)
    abort = compute_episode_metrics([
        _record(1, 25., .96, episode_id=2, phase="abort", abort_id=1,
                abort_requested=True, abort_trigger_event=True),
        _record(2, 60., .96, episode_id=2, phase="outer_orbit", abort_id=1,
                abort_requested=True, abort_completed_event=True),
        _record(3, 81. if outside_range else 60., .96, episode_id=2, phase="outer_orbit", abort_id=1,
                abort_requested=True, outside_range=outside_range),
    ], standoff_target_m=25., coverage_target=.95)

    assert nominal["task_success"] and abort["abort_success"]
    assert abort["task_success"] is not outside_range
    summary = compute_gate_summary([nominal, abort], standoff_target_m=25., min_episodes=2, coverage_target=.95)
    assert summary["outside_range_count"] == int(outside_range)
    assert summary["checks"]["zero_outside_range_violations"] is not outside_range
    assert summary["gate_green"] is not outside_range
    assert all(value for key, value in summary["checks"].items()
               if key not in {"zero_outside_range_violations", "no_recorded_safety_failure"})


def test_episode_metrics_measure_abort_response_time():
    records = [
        _record(1, 20.0, 0.1, task_success=False),
        _record(
            2,
            21.0,
            0.1,
            abort_requested=True,
            abort_trigger_event=True,
            task_success=False,
        ),
        _record(
            3,
            22.0,
            0.1,
            abort_requested=True,
            abort_success=True,
            task_success=True,
            termination_reason="abort_success",
        ),
    ]

    metrics = compute_episode_metrics(
        records,
        standoff_target_m=20.0,
        coverage_target=0.35,
    )

    assert metrics["abort_injected"]
    assert metrics["abort_success"]
    assert metrics["abort_response_time_s"] == pytest.approx(0.1)



def test_recovery_failure_and_contact_only_failure_survive_later_success():
    from autonomous.evaluation.metrics import OnlineEpisodeMetrics
    metrics = OnlineEpisodeMetrics(standoff_target_m=25.)
    for step, facts in enumerate([
        dict(control_mode="manual", collision_detected=True, collision_monitor_available=True),
        dict(recovery_id=1, recovery_state="retreat", recovery_event="start"),
        dict(recovery_id=1, recovery_state="failed", recovery_event="failed", recovery_failure="timeout"),
        dict(recovery_id=2, recovery_state="retreat", recovery_event="start"),
        dict(recovery_id=2, recovery_state="completed", recovery_event="completed"),
    ], 1):
        metrics.append(_record(step, 25., .96, **facts))
    summary = metrics.summary()
    assert summary["manual_assisted"] and summary["safety_failed"]
    assert summary["keepout_violation_count"] == 0 and summary["collision_count"] == 1
    assert summary["recovery_count"] == 2
    assert summary["recovery_failed_count"] == summary["recovery_completed_count"] == 1
    assert summary["recovery_failure"] == "timeout"
    gate = compute_gate_summary([summary], standoff_target_m=25., min_episodes=1, require_abort_episode=False)
    assert gate["gate_green"] is False and gate["applicable"] is False


def test_independent_safety_failure_cannot_qualify_an_automatic_run():
    from tests.helpers import row
    from autonomous.evaluation.metrics import compute_episode_metrics, compute_gate_summary

    episode = compute_episode_metrics([
        row(1, coverage_fraction=1., unique_coverage_fraction=1., standoff_error_m=0.,
            safety_failed=True, termination_reason="invalid_state", episode_status="failed")])
    assert not episode["task_success"] and episode["safety_failed"]
    gate = compute_gate_summary([episode], standoff_target_m=15., min_episodes=1, require_abort_episode=False)
    assert gate["gate_green"] is False and not gate["checks"]["no_recorded_safety_failure"]


def test_nominal_step_rule_is_shared_by_episode_metrics_and_reports():
    from autonomous.evaluation.metrics import NOMINAL_INSPECTION_PHASES, is_nominal_inspection_step

    assert NOMINAL_INSPECTION_PHASES == {"hold", "inspect", "hover", "complete"}
    for phase in NOMINAL_INSPECTION_PHASES:
        assert is_nominal_inspection_step({"phase": phase, "abort_requested": False})
        assert is_nominal_inspection_step({"phase": phase, "abort_requested": "False"})  # CSV text
        assert not is_nominal_inspection_step({"phase": phase, "abort_requested": "True"})
    for phase in ("approach", "abort", "outer_orbit", "return", None):
        assert not is_nominal_inspection_step({"phase": phase, "abort_requested": False})
    # Episode standoff statistics use the same rule: the abort-phase step is excluded from the MAE.
    metrics = compute_episode_metrics([_record(1, 15.5, .2), _record(2, 30.0, .3, phase="abort", abort_requested=True)],
                                      standoff_target_m=15.0, coverage_target=.35)
    assert metrics["standoff_mae_m"] == pytest.approx(0.5)
