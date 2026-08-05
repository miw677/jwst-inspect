import pytest

from metrics.trajectory_metrics import (
    compute_episode_metrics,
    compute_gate_summary,
)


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
        "coverage_fraction": coverage,
        "fuel_proxy_ns": 0.01,
        "keepout_violation": False,
        "corridor_violation": False,
        "velocity_violation": False,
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
        [_record(1, 15.0, 0.2), _record(2, 15.1, 0.4)]
    )

    assert metrics["task_success"]
    assert metrics["final_coverage"] == 0.4
    assert metrics["standoff_mae_m"] == pytest.approx(0.05)
    assert round(metrics["path_length_m"], 6) == 0.1
    assert metrics["keepout_violation_count"] == 0


def test_gate_requires_all_safety_and_abort_checks():
    nominal = compute_episode_metrics(
        [_record(1, 15.0, 0.2), _record(2, 15.1, 0.4)]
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
        [nominal, abort], min_episodes=2, coverage_target=0.35
    )
    assert summary["gate_green"]
    assert all(summary["checks"].values())
