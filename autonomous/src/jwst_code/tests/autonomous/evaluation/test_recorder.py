"""Tests for telemetry conversion, incremental recording and saved flight artifacts."""

from argparse import Namespace
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import TerminationCode
from autonomous.environment.definitions import build_telemetry
from autonomous.environment.task_rules import compute_reward
from autonomous.evaluation.metrics import compute_episode_metrics
from autonomous.evaluation.metrics import recompute_episode_metrics
from autonomous.evaluation.recorder import EPISODE_CSV_GROUPS
from autonomous.evaluation.recorder import TELEMETRY_CSV_GROUPS
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import build_telemetry_row
from autonomous.evaluation.recorder import json_safe
from interface.dashboard.dashboard_config import defaults
from interface.dashboard.dashboard_config import mission_config
from interface.dashboard.dashboard_config import validate_config
from tests.helpers import evaluation
from tests.helpers import recorder
from tests.helpers import row
import csv
import json
import math
import numpy as np
import pytest


def _telemetry():
    return build_telemetry(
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
    row = build_telemetry_row(telemetry, backend="isaac_physx")

    assert row["backend"] == "isaac_physx"
    assert row["phase"] == "approach"
    assert row["position_x_m"] == telemetry["position_m"][0, 0]
    assert row["quaternion_w"] == 1.0
    assert "commanded_force_x_normalized" in row
    assert row["camera_pointing_error_deg"] == 1.0

def test_json_safe_replaces_non_finite_values():
    assert json_safe({"value": float("nan")}) == {"value": None}

def test_incremental_artifacts_record_runtime_and_current_columns(tmp_path):
    cfg = FreeFlyerConfig()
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

    saved = FlightRunRecorder(args, cfg)
    try:
        saved.begin_episode()
        saved.append(build_telemetry_row(_telemetry(), backend="isaac_physx"))
        saved.end_episode()
        result = saved.finish()
    finally:
        if not saved.closed:
            saved.finish(state="failed", error="test interrupted")
    persisted = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    assert result["runtime"] == args.runtime_metadata
    assert persisted["runtime"] == args.runtime_metadata
    assert persisted["scene"] == args.scene_metadata
    assert persisted["applicable"] is False  # Continuous inspection uses live objective metrics, not the old gate.
    assert persisted["artifact_schemas"] == {
        "episode_metrics": "jwst-episode-metrics-v6",
        "telemetry": "jwst-telemetry-v5",
    }
    assert manifest["telemetry_schema"] == "jwst-telemetry-v5"
    assert manifest["episode_schema"] == "jwst-episode-metrics-v6"
    assert manifest["arguments"]["seed"] == 7
    assert manifest["mission"]["standoff_m"] == cfg.standoff_m
    assert "autonomous/evaluation/recorder.py" in manifest["source_sha256"]

    telemetry_columns = [column for _, columns in TELEMETRY_CSV_GROUPS for column in columns]
    episode_columns = [column for _, columns in EPISODE_CSV_GROUPS for column in columns]
    assert len(telemetry_columns) == len(set(telemetry_columns)) == 64
    assert len(episode_columns) == len(set(episode_columns)) == 38
    with open(result["telemetry_path"], newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == telemetry_columns
    with open(
        result["episode_metrics_path"], newline="", encoding="utf-8"
    ) as handle:
        assert next(csv.reader(handle)) == episode_columns


def test_renderer_readiness_is_persisted_before_browser_connects(tmp_path):
    saved=recorder(tmp_path)
    try:
        saved.update_runtime(viewport_ready=False,viewport_state="warming_up")
        assert json.loads((tmp_path/"manifest.json").read_text())["runtime"]["viewport_ready"] is False
        assert saved.rows == 0
        saved.update_runtime(viewport_ready=True,viewport_state="ready")
        assert json.loads((tmp_path/"manifest.json").read_text())["runtime"]["viewport_state"] == "ready"
    finally: saved.finish(state="stopped")


def test_old_config_keeps_five_term_scoring_and_new_config_uses_six(tmp_path):
    fresh=defaults()
    assert fresh['reward']['attitude_effort']==.5
    old=defaults();del old['reward']['attitude_effort']
    restored=validate_config(old)
    assert restored['reward']['attitude_effort']==0
    assert mission_config(FreeFlyerConfig(),restored).reward_weights.attitude_effort==0
    assert validate_config(restored)==restored
    for invalid in (-.01,2.01,float('nan'),float('inf'),True):
        with pytest.raises(ValueError,match='reward.attitude_effort'):
            validate_config({'reward':{'attitude_effort':invalid}})
    fresh['reward']['attitude_effort']=2
    cfg=mission_config(FreeFlyerConfig(),validate_config(fresh))
    rec=recorder(tmp_path,cfg);rec.begin_episode()
    for step,effort in enumerate((.01,.02,.03),1):
        reward=compute_reward(gained_patches=0,standoff_error_m=0,translation_effort_ns=0,
                              attitude_effort_nms=effort,evaluation=evaluation(cfg),weights=cfg.reward_weights)
        rec.append(row(step,attitude_effort_nms=effort,reward=float(reward[0])))
    rec.end_episode(partial=True);rec.finish()
    assert rec.summaries[0]['episode_return']==pytest.approx(-.12)
    saved=json.loads((rec.root/'manifest.json').read_text())
    assert saved['mission']['reward_weights']['attitude_effort']==2

@pytest.mark.parametrize('abort',[False,True])
def test_online_metrics_and_disk_quantiles_match_offline_analysis(tmp_path,abort):
    records=[row(i,abort_requested=abort and i>=100,abort_trigger_event=abort and i==100,
                  abort_success=abort and i==200,phase='approach' if i<20 else 'inspect',
                  task_success=i==200,termination_reason='abort_success' if abort and i==200 else '') for i in range(1,201)]
    rec=recorder(tmp_path);rec.begin_episode()
    for value in records:rec.append(value)
    rec.end_episode();actual=rec.summaries[0]
    expected=recompute_episode_metrics(tmp_path/'telemetry.csv')[0]
    for key,value in expected.items():
        if isinstance(value,float) and math.isnan(value):assert math.isnan(actual[key]),key
        elif isinstance(value,(int,float)) and not isinstance(value,bool):assert actual[key]==pytest.approx(value),key
        else:assert actual[key]==value,key
    assert actual['episode_return']==sum(r['reward'] for r in records)
    rec.finish()

def test_partial_logs_flush_before_stop_and_keep_cycle_score(tmp_path):
    rec=recorder(tmp_path,FreeFlyerConfig(continuous_inspection=True));rec.begin_episode()
    for i in range(1,1001):
        rec.append(row(i,cycle_id=1+(i-1)//100,completed_cycles=i//100,cycle_completed=i%100==0,
                       coverage_fraction=((i-1)%100+1)/100,unique_coverage_fraction=1.))
    rec.flush()
    status=json.loads((tmp_path/'status.json').read_text())
    assert status['saved_rows']==1000 and status['latest']['episode_return']==1200
    assert len((tmp_path/'telemetry.jsonl').read_text().splitlines())==1000
    assert not hasattr(rec,'all_rows') and not hasattr(rec.episode_metrics,'records')
    result=rec.finish(state='stopped')
    assert not result['gate']['applicable']
    with (tmp_path/'episodes.csv').open(newline='') as f:summary=next(csv.DictReader(f))
    assert summary['partial']=='True' and summary['termination_reason']=='manual_stop'
    assert summary['completed_cycles']=='10' and float(summary['episode_return'])==1200
    assert json.loads((tmp_path/'status.json').read_text())['state']=='stopped'


@pytest.mark.parametrize("state,error,steps", [
    ("completed", None, 0), ("stopped", None, 0),
    ("completed", None, 3), ("stopped", None, 3), ("failed", "worker error", 3),
])
def test_finish_saves_unfinished_episode_without_applying_gate(tmp_path, state, error, steps):
    saved = recorder(tmp_path)
    saved.begin_episode()
    for step in range(1, steps + 1):
        saved.append(row(step))
    result = saved.finish(state=state, error=error)

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == state and status["error"] == error
    assert status["saved_rows"] == steps
    assert result["gate"]["applicable"] is False
    assert result["gate"]["gate_green"] is False
    assert saved.closed
    if steps:
        assert len(status["summaries"]) == 1
        summary = status["summaries"][0]
        assert summary["partial"] is True
        assert summary["steps"] == steps
        assert summary["termination_reason"] == ("error" if error else "manual_stop")
    else:
        assert status["summaries"] == []
        with (tmp_path / "episodes.csv").open(newline='') as stream:
            assert list(csv.DictReader(stream)) == []
    saved.finish()  # Repeated finalization must leave the saved terminal state unchanged.
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8")) == status


def test_episode_quantiles_and_jsonl_offsets_stay_separate(tmp_path):
    samples = ([1.0, 3.0, 8.0, 8.0], [80.0], [math.nan])
    saved = recorder(tmp_path)
    try:
        for episode, errors in enumerate(samples, 1):
            saved.begin_episode()
            for step, error in enumerate(errors, 1):
                saved.append(row(step, episode_id=episode, camera_pointing_error_deg=error))
            saved.end_episode()
        result = saved.finish()
    finally:
        if not saved.closed:
            saved.finish(state="failed", error="test interrupted")

    with (tmp_path / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == 3
    assert float(summaries[0]["p95_pointing_error_deg"]) == pytest.approx(np.percentile(samples[0], 95))
    assert float(summaries[1]["p95_pointing_error_deg"]) == 80.0
    assert math.isnan(float(summaries[2]["p95_pointing_error_deg"]))
    assert result["gate"]["applicable"] is False

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    with (tmp_path / "telemetry.jsonl").open(encoding="utf-8") as stream:
        for episode, offset in status["episode_offsets"].items():
            stream.seek(offset)
            first = json.loads(stream.readline())
            assert first["episode_id"] == int(episode) and first["step"] == 1


def test_live_episode_rows_and_final_csv_are_independently_reconstructible(tmp_path):
    """Rebuild every summary field from CSV alone, including repeated aborts and manual stop metadata."""
    saved = recorder(tmp_path)
    for episode in (1, 2):
        saved.begin_episode()
        for step in range(1, 9):
            abort_id = 0 if step < 2 else 1 if step < 5 else 2
            saved.append(row(
                step, episode_id=episode, abort_id=abort_id, coverage_fraction=.97,
                unique_coverage_fraction=.97, abort_trigger_event=step in (2, 5),
                abort_completed_event=step in (3, 7), return_completed_event=step in (4, 8),
                abort_requested=step in (2, 3, 5, 6, 7), abort_success=step in (3, 4, 7, 8),
                phase="abort" if step in (2, 5, 6) else "inspect", velocity_violation=episode == 2 and step == 8,
            ))
            saved.flush()
            with (tmp_path / "episodes.csv").open(newline='') as stream:
                live = list(csv.DictReader(stream))
            assert len(live) == episode and int(live[-1]["steps"]) == step
        saved.end_episode(partial=episode == 2, reason="manual_stop" if episode == 2 else "timeout")
    saved.finish(state="stopped")
    rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")
    assert len(rebuilt) == 2
    for actual, expected in zip(rebuilt, saved.summaries, strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, float) and math.isnan(value):
                assert math.isnan(actual[key])
            elif isinstance(value, float):
                assert actual[key] == pytest.approx(value), key
            else:
                assert actual[key] == value, key
        assert actual["abort_count"] == actual["abort_completed_count"] == 2
        assert actual["abort_steps"] == 3
        assert actual["return_to_inspect_count"] == 2
        assert actual["abort_response_time_s"] == pytest.approx(.2)
    assert rebuilt[0]["task_success"] and not rebuilt[1]["task_success"]
    assert rebuilt[1]["termination_reason"] == "manual_stop" and rebuilt[1]["partial"]
    with (tmp_path / "telemetry.csv").open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert not {"backend", "observation_version", "phase_id", "episode_return", "completed_cycles"} & set(reader.fieldnames)
        assert len(list(reader)) == 16


def test_hover_and_abort_totals_are_live_episode_columns_rebuilt_from_unchanged_telemetry(tmp_path):
    """Reset totals per episode, retain stopped hover, and derive live/final counters from raw phase rows."""
    phases_by_episode = (
        ("inspect", "hover", "hover", "inspect", "abort", "abort", "outer_orbit", "return", "inspect", "hover"),
        ("hover", "hover", "inspect", "hover", "hover"),
    )
    fields = ("hover_count", "hover_steps", "abort_count", "abort_steps")
    saved = recorder(tmp_path)
    fixed_first = None
    for episode, phases in enumerate(phases_by_episode, 1):
        saved.begin_episode()
        previous = None
        expected = dict.fromkeys(fields, 0)
        for step, phase in enumerate(phases, 1):
            entering_abort = phase == "abort" and previous != "abort"
            expected["hover_count"] += int(phase == "hover" and previous != "hover")
            expected["hover_steps"] += int(phase == "hover")
            expected["abort_count"] += int(entering_abort)
            expected["abort_steps"] += int(phase == "abort")
            saved.append(row(
                step, episode_id=episode, phase=phase, abort_id=expected["abort_count"],
                abort_requested=phase in {"abort", "outer_orbit"}, abort_trigger_event=entering_abort,
                abort_completed_event=phase == "outer_orbit", return_completed_event=previous == "return",
            ))
            saved.flush()
            with (tmp_path / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                assert len(reader.fieldnames) == len(set(reader.fieldnames))
                live = list(reader)
            assert len(live) == episode
            assert {key: int(live[-1][key]) for key in fields} == expected
            if fixed_first is not None:
                assert live[0] == fixed_first
            previous = phase
        saved.end_episode(partial=episode == 2, reason="manual_stop" if episode == 2 else "timeout")
        if episode == 1:
            with (tmp_path / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                fixed_first = next(csv.DictReader(stream))
    saved.finish(state="stopped")

    rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")
    assert [tuple(summary[key] for key in fields) for summary in rebuilt] == [(2, 3, 1, 2), (2, 4, 0, 0)]
    for actual, online in zip(rebuilt, saved.summaries, strict=True):
        for key in fields:
            assert actual[key] == online[key]
    assert rebuilt[-1]["partial"] and rebuilt[-1]["termination_reason"] == "manual_stop"
    with (tmp_path / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert not set(fields) & set(reader.fieldnames)
        assert len(list(reader)) == sum(map(len, phases_by_episode))
