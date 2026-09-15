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
    assert metrics["keepout_violation_count"] == 0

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
