from argparse import Namespace
import csv
import json

import numpy as np
import pytest

from autonomous.evaluation.metrics import (
    compute_episode_metrics,
    compute_gate_summary,
)
from autonomous.evaluation.recorder import (
    EPISODE_CSV_GROUPS,
    TELEMETRY_CSV_GROUPS,
    finalize_flight_run,
    json_safe,
    telemetry_row,
)
from autonomous.mission.definitions import (
    FreeFlyerConfig,
    MissionPhase,
    TerminationCode,
    make_telemetry,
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


def _telemetry():
    return make_telemetry(
        episode_id=np.asarray((1,)),
        seed=np.asarray((4,)),
        step=np.asarray((1,)),
        dt_s=np.asarray((0.1,)),
        phase_id=np.asarray((int(MissionPhase.APPROACH),)),
        position_m=np.asarray(((30.0, 0.0, 0.0),)),
        quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
        linear_velocity_mps=np.zeros((1, 3)),
        angular_velocity_radps=np.zeros((1, 3)),
        commanded_action=np.zeros((1, 6)),
        applied_action=np.zeros((1, 6)),
        range_m=np.asarray((30.0,)),
        standoff_error_m=np.asarray((5.0,)),
        speed_mps=np.asarray((0.0,)),
        angular_speed_radps=np.asarray((0.0,)),
        navigation_goal_index=np.asarray((4,)),
        nbv_goal_reached_event=np.asarray((False,)),
        camera_pointing_error_deg=np.asarray((1.0,)),
        camera_aligned=np.asarray((True,)),
        corridor_angle_deg=np.asarray((0.0,)),
        corridor_violation=np.asarray((False,)),
        keepout_violation=np.asarray((False,)),
        velocity_violation=np.asarray((False,)),
        angular_velocity_violation=np.asarray((False,)),
        abort_requested=np.asarray((False,)),
        abort_trigger_event=np.asarray((False,)),
        abort_success=np.asarray((False,)),
        coverage_fraction=np.asarray((0.0,)),
        new_coverage=np.asarray((0.0,)),
        translation_effort_ns=np.asarray((0.0,)),
        attitude_effort_nms=np.asarray((0.0,)),
        reward=np.asarray((0.0,)),
        task_success=np.asarray((False,)),
        outside_range=np.asarray((False,)),
        time_out=np.asarray((False,)),
        termination_code=np.asarray((int(TerminationCode.NONE),)),
    )


def test_recorder_flattens_shared_telemetry_contract():
    telemetry = _telemetry()
    row = telemetry_row(telemetry, backend="isaac_physx")

    assert row["backend"] == "isaac_physx"
    assert row["phase"] == "approach"
    assert row["position_x_m"] == telemetry["position_m"][0, 0]
    assert row["quaternion_w"] == 1.0
    assert "commanded_force_x_normalized" in row
    assert row["camera_pointing_error_deg"] == 1.0


def test_json_safe_replaces_non_finite_values():
    assert json_safe({"value": float("nan")}) == {"value": None}


def test_final_artifact_records_runtime_selection(tmp_path):
    cfg = FreeFlyerConfig()
    rows = [telemetry_row(_telemetry(), backend="isaac_physx")]
    metrics = [
        compute_episode_metrics(
            rows,
            standoff_target_m=cfg.standoff_m,
            coverage_target=cfg.coverage_target,
        )
    ]
    args = Namespace(
        abort_every=0,
        backend="isaac_physx",
        episodes=1,
        gate_min_episodes=1,
        out_dir=str(tmp_path),
        runtime_metadata={
            "controller": "scripted",
            "observation_source": "truth",
        },
        scene_metadata={"scene_source": "simple"},
        seed=7,
    )

    result = finalize_flight_run(args, rows, metrics, cfg)
    persisted = json.loads(
        (tmp_path / "metrics" / f"{result['run_id']}_gate.json").read_text(
            encoding="utf-8"
        )
    )

    assert result["runtime"] == args.runtime_metadata
    assert persisted["runtime"] == args.runtime_metadata
    assert persisted["artifact_schemas"] == {
        "episode_metrics": "jwst-episode-metrics-v2",
        "telemetry": "jwst-telemetry-v2",
    }

    telemetry_columns = [
        column for _, columns in TELEMETRY_CSV_GROUPS for column in columns
    ]
    episode_columns = [
        column for _, columns in EPISODE_CSV_GROUPS for column in columns
    ]
    with open(result["telemetry_path"], newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == telemetry_columns
    with open(
        result["episode_metrics_path"], newline="", encoding="utf-8"
    ) as handle:
        assert next(csv.reader(handle)) == episode_columns
