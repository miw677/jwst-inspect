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
from autonomous.evaluation.artifact_io import json_safe
from interface.run_config import defaults
from interface.run_config import mission_config
from interface.run_config import validate_config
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


@pytest.mark.parametrize('target', ['mirror', 'sunshield'])
@pytest.mark.parametrize('continuous', [True, False])
def test_regional_csv_retains_safety_and_does_not_claim_whole_target_success(tmp_path, target, continuous):
    cfg = FreeFlyerConfig(survey_mode="regions", inspection_target=target, continuous_inspection=continuous)
    saved = recorder(tmp_path, cfg)
    saved.begin_episode()
    for step in range(1, 4):
        recorded = saved.append(row(step, coverage_fraction=1., task_success=True,
                                     mirror_coverage_fraction=.6, sunshield_coverage_fraction=.4,
                                     velocity_violation=step == 2))
        assert recorded['task_success'] is None
        assert recorded['coverage_target'] is None
    saved.end_episode(reason='timeout')
    result = saved.finish()
    gate = result['gate']
    assert gate['applicable'] is False and gate['gate_green'] is False
    assert gate['sections']['common']['safety_passed'] is False
    assert gate['velocity_violation_count'] == 1
    assert gate['checks']['nominal_coverage_floor'] is None
    rebuilt = recompute_episode_metrics(tmp_path / 'telemetry.csv')[0]
    assert rebuilt['inspection_target'] == target
    assert rebuilt['task_success'] is None
    assert rebuilt['unique_coverage_fraction'] == 1
    assert rebuilt['mirror_coverage_fraction'] == .6
    assert rebuilt['sunshield_coverage_fraction'] == .4
    assert rebuilt['velocity_violation_count'] == 1
    assert math.isnan(rebuilt['time_to_coverage_target_s'])
    with (tmp_path / 'telemetry.csv').open(newline='', encoding='utf-8') as stream:
        assert all(r['task_success'] == '' and r['inspection_target'] == target for r in csv.DictReader(stream))


def test_mixed_targets_cannot_be_combined_into_a_passed_gate():
    from autonomous.evaluation.metrics import compute_gate_summary
    episodes = [compute_episode_metrics([row(1, inspection_target=target, coverage_fraction=1.)])
                for target in ('whole', 'mirror')]
    gate = compute_gate_summary(episodes, standoff_target_m=25, min_episodes=1, require_abort_episode=False)
    assert gate['applicable'] is False and gate['gate_green'] is None


@pytest.mark.parametrize('target,assisted,failed,continuous', [
    ('whole', False, False, False), ('whole', False, False, True),
    ('whole', True, False, False), ('whole', True, True, False),
    ('mirror', False, False, False), ('mirror', True, True, True),
])
def test_merged_and_individual_recordings_keep_the_same_gate_contract(
    tmp_path, target, assisted, failed, continuous,
):
    from autonomous.evaluation.artifact_io import read_json
    from autonomous.evaluation.recorder import merge_episode_recordings

    source, output = tmp_path / 'flight', tmp_path / 'merged'
    saved = recorder(source, FreeFlyerConfig(survey_mode="regions", inspection_target=target, continuous_inspection=continuous))
    saved.begin_episode()
    saved.append(row(1, coverage_fraction=1., task_success=True, manual_assisted=assisted,
                     keepout_violation=failed, safety_failed=failed))
    saved.end_episode()
    saved.finish()
    merge_episode_recordings([source], output, run_id=saved.run_id)
    assert read_json(output / 'gate.json') == read_json(source / 'gate.json')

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
        "episode_metrics": "jwst-episode-metrics-v14",
        "telemetry": "jwst-telemetry-v13",
    }
    assert manifest["telemetry_schema"] == "jwst-telemetry-v13"
    assert manifest["episode_schema"] == "jwst-episode-metrics-v14"
    assert manifest["reward_schema"] == "jwst-phase-maneuver-reward-v2"
    assert manifest["arguments"]["seed"] == 7
    assert manifest["mission"]["standoff_m"] == cfg.standoff_m
    assert "autonomous/evaluation/recorder.py" in manifest["source_sha256"]

    telemetry_columns = [column for _, columns in TELEMETRY_CSV_GROUPS for column in columns]
    episode_columns = [column for _, columns in EPISODE_CSV_GROUPS for column in columns]
    assert len(telemetry_columns) == len(set(telemetry_columns)) == 118
    assert len(episode_columns) == len(set(episode_columns)) == 97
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


def test_merging_older_manual_rows_upgrades_csv_json_and_episode_counts(tmp_path):
    """Older outputs stay untouched while a newly merged result advertises one consistent schema."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from autonomous.evaluation.recorder import merge_episode_recordings

    source = tmp_path / "old"
    saved = recorder(source)
    saved.begin_episode()
    for step, mode in enumerate(("automatic", "manual", "automatic"), 1):
        value = build_telemetry_row(_telemetry(), backend="cpu_test")
        value.update(step=step, control_mode=mode)
        saved.append(value)
    saved.end_episode()
    saved.finish()
    from autonomous.evaluation.recorder import INTERACTIVE_TELEMETRY_DEFAULTS
    fields = ("manual_steps", "automatic_steps", *INTERACTIVE_TELEMETRY_DEFAULTS)
    with (source / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header, rows = [name for name in reader.fieldnames if name not in fields], list(reader)
    with (source / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    json_rows = [json.loads(line) for line in (source / "telemetry.jsonl").read_text().splitlines()]
    for value in json_rows:
        for key in fields:
            value.pop(key, None)
    (source / "telemetry.jsonl").write_text("".join(json.dumps(value) + "\n" for value in json_rows))
    manifest = read_json(source / "manifest.json")
    manifest.update(telemetry_schema="jwst-telemetry-v9", episode_schema="jwst-episode-metrics-v10")
    atomic_json(source / "manifest.json", manifest)
    status = read_json(source / "status.json")
    for summary in status["summaries"]:
        summary.pop("automatic_steps", None)
    atomic_json(source / "status.json", status)
    original = (source / "telemetry.csv").read_bytes()

    target = tmp_path / "merged"
    merge_episode_recordings([source], target)
    with (target / "telemetry.csv").open(newline="") as stream:
        merged_csv = list(csv.DictReader(stream))
    merged_json = [json.loads(line) for line in (target / "telemetry.jsonl").read_text().splitlines()]
    for values in (merged_csv, merged_json):
        assert [(int(value["manual_steps"]), int(value["automatic_steps"])) for value in values] == [
            (0, 1), (1, 1), (1, 2)]
    assert read_json(target / "status.json")["summaries"][0]["automatic_steps"] == 2
    assert read_json(target / "manifest.json")["telemetry_schema"] == "jwst-telemetry-v13"
    assert (source / "telemetry.csv").read_bytes() == original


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
                              attitude_effort_nms=effort,evaluation=evaluation(cfg),inspection_started=True,weights=cfg.reward_weights)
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


def test_stop_on_coverage_target_episode_is_completed_and_not_partial(tmp_path):
    """An environment-initiated end at the target closes a completed episode measured over its own steps."""
    from dataclasses import replace
    import torch
    from autonomous.environment.definitions import TargetRelativeState
    from autonomous.environment.inspection_environment import InspectionEnvironment

    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=50, stop_on_coverage_target=True)
    env = InspectionEnvironment(cfg)
    env.reset(seed=7)
    station = TargetRelativeState(torch.tensor([[25., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                  torch.zeros(1, 3), torch.zeros(1, 3))
    saved = recorder(tmp_path, cfg)
    saved.begin_episode()
    for step in range(1, cfg.episode_length_steps + 1):
        if step == 4:
            env._unique_covered[:] = True   # the whole surface seen on step 4
        _, terminated, time_out = env.step(station, torch.tensor([step]), step_id=step)
        values = build_telemetry_row(env.get_last_telemetry(), backend="test")
        values.update(episode_id=1, seed=7, control_mode="automatic", manual_assisted=False)
        saved.append(values)
        if bool(terminated[0]) or bool(time_out[0]):
            break
    saved.end_episode()
    saved.finish()
    with (tmp_path / "episodes.csv").open(newline='') as stream:
        summary = next(csv.DictReader(stream))
    assert (summary["termination_reason"], summary["steps"], summary["episode_status"]) == ("mission_success", "4", "completed")
    assert summary["partial"] == "False" and summary["task_success"] == "True"
    assert float(summary["time_to_coverage_target_s"]) == float(summary["duration_s"])
    with (tmp_path / "telemetry.csv").open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r["episode_status"] for r in rows] == ["running"] * 3 + ["completed"]
    assert rows[-1]["termination_reason"] == "mission_success" and rows[-1]["time_out"] == "False"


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


@pytest.mark.parametrize("target", ["whole", "mirror"])
def test_recovered_manual_violation_stays_failed_with_contact_and_csv_evidence(tmp_path, target):
    cfg = FreeFlyerConfig(survey_mode="regions", inspection_target=target)
    saved = recorder(tmp_path, cfg)
    saved.begin_episode()
    facts = [
        dict(control_mode="manual", keepout_violation=True, collision_detected=True),
        dict(control_mode="manual", collision_detected=True),
        dict(control_mode="automatic", recovery_id=1, recovery_state="retreat", recovery_event="start"),
        dict(control_mode="automatic", recovery_id=1, recovery_state="return", recovery_event="return"),
        dict(control_mode="automatic", recovery_id=1, recovery_state="completed", recovery_event="completed"),
        dict(control_mode="automatic", recovery_id=1, recovery_state="completed"),
    ]
    for step, fact in enumerate(facts, 1):
        saved.append(row(step, inspection_target=target, manual_assisted=True,
                         collision_monitor_available=True, **fact))
    saved.end_episode()
    result = saved.finish()
    with (tmp_path / "telemetry.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    assert [r["recovery_event"] for r in samples] == ["", "", "start", "return", "completed", ""]
    assert all(r["safety_failed"] == "True" for r in samples)
    assert rebuilt["steps"] == 6 and rebuilt["manual_steps"] == 2 and rebuilt["automatic_steps"] == 4
    assert rebuilt["collision_steps"] == 2 and rebuilt["collision_count"] == 1
    assert rebuilt["recovery_count"] == rebuilt["recovery_completed_count"] == 1
    assert rebuilt["recovery_steps"] == 3 and rebuilt["recovery_failed_count"] == 0
    assert rebuilt["safety_failed"] and rebuilt["task_success"] is None
    gate = result["gate"]
    assert gate["applicable"] is False and gate["gate_green"] is False and gate["safety_failed"]
    assert gate["checks"]["zero_detected_collisions"] is False
    assert json.loads((tmp_path / "gate.json").read_text())["gate_green"] is False


def test_unavailable_contact_monitor_does_not_claim_collision_free(tmp_path):
    saved = recorder(tmp_path)
    saved.begin_episode()
    saved.append(row(1, control_mode="manual", manual_assisted=True))
    saved.end_episode()
    gate = saved.finish()["gate"]
    with (tmp_path / "telemetry.csv").open(newline="") as f:
        item = next(csv.DictReader(f))
    assert item["collision_detected"] == "" and item["collision_monitor_available"] == "False"
    assert gate["gate_green"] is None and not gate["safety_failed"]
    assert "zero_detected_collisions" not in gate["checks"]


@pytest.mark.parametrize("during_recovery", [False, True])
def test_runtime_failure_retains_last_valid_step_and_recovery_outcome(tmp_path, during_recovery):
    from autonomous.evaluation.metrics import recompute_episode_metrics

    output = recorder(tmp_path)
    output.begin_episode()
    output.append(row(1, control_mode="manual", manual_assisted=True))
    if during_recovery:
        output.append(row(2, phase="abort", control_mode="automatic", manual_assisted=True,
                          recovery_id=1, recovery_state="retreat", recovery_event="start"))
    output.note_runtime_failure("Invalid physical state", recovery={
        "manual_assisted": True, "safety_failed": True, "recovery_id": 1,
        "recovery_state": "failed", "recovery_failure": "Invalid physical state"})
    result = output.finish(state="failed", error="Invalid physical state")
    rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    online = output.summaries[0]
    assert rebuilt["steps"] == 1 + int(during_recovery)
    assert rebuilt["recovery_steps"] == int(during_recovery)
    for key in ("recovery_count", "recovery_steps", "recovery_failed_count", "safety_failed",
                "manual_steps", "automatic_steps", "recovery_failure", "recovery_state"):
        assert rebuilt[key] == online[key]
    assert rebuilt["recovery_failed_count"] == 1 and rebuilt["safety_failed"]
    assert rebuilt["episode_status"] == "failed" and result["gate"]["gate_green"] is False


def test_gate_scene_keeps_identity_and_drops_geometry_bulk():
    """gate.json names the scene by hashes; the per-mesh triangle spans and mesh paths stay in manifest.json only."""
    from autonomous.evaluation.recorder import _gate_scene
    spans = [{'mesh_path': f'Mesh_{i}/Geom', 'semantic_class': 'mirror_segment', 'start': i * 10, 'count': 10} for i in range(400)]
    scene = {'source_usd': 'scene.usda', 'source_contract': {'keepout_m': 19.7, 'surface_survey': {
        'registry_sha256': 'ab' * 32, 'triangle_spans': spans, 'mesh_paths': {'mirror': ['a', 'b'], 'sunshield': ['c']}}}}
    trimmed = _gate_scene(scene)
    survey = trimmed['source_contract']['surface_survey']
    assert survey['triangle_spans'] == {'count': 400, 'sha256': survey['triangle_spans']['sha256'], 'recorded_in': 'manifest.json'}
    assert len(survey['triangle_spans']['sha256']) == 64 and survey['mesh_paths']['count'] == 2
    assert survey['registry_sha256'] == 'ab' * 32 and trimmed['source_contract']['keepout_m'] == 19.7
    assert scene['source_contract']['surface_survey']['triangle_spans'] is spans   # the caller's scene is untouched
    assert _gate_scene({}) == {} and _gate_scene(None) is None


def test_viewpoint_and_hover_interrupt_markers_reach_jsonl_while_the_csv_header_is_unchanged(tmp_path):
    import torch
    from autonomous.environment.definitions import (
        SUPERSEDED_STEP_FIELDS, VIEWPOINT_EVENT_FIELDS, VIEWPOINT_STEP_FIELDS, TargetRelativeState,
    )
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS

    cfg = FreeFlyerConfig()
    env = InspectionEnvironment(cfg)
    torch.manual_seed(3)
    env.reset(seed=3)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., cfg.standoff_m]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.tensor([[.3, 0., 0.]]), torch.zeros(1, 3))  # moving: Hover stays unsettled
    saved = recorder(tmp_path, cfg)
    saved.begin_episode()
    for step in (1, 2, 3):
        if step == 2:
            assert env.request_flight_command("hover", state)["accepted"]
        if step == 3:
            assert env.request_flight_command("continue_inspection", state)["accepted"]
        env.step(state, torch.tensor([step]), step_id=step)
        saved.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
    saved.end_episode()
    saved.finish(state="stopped")
    fields = (*VIEWPOINT_STEP_FIELDS, *VIEWPOINT_EVENT_FIELDS, *SUPERSEDED_STEP_FIELDS)
    assert len(TELEMETRY_CSV_COLUMNS) == 118 and not set(fields) & set(TELEMETRY_CSV_COLUMNS)
    with (tmp_path / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        assert tuple(next(csv.reader(stream))) == TELEMETRY_CSV_COLUMNS
    lines = [json.loads(line) for line in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3 and all(field in line for line in lines for field in fields)
    assert [line["hover_superseded_event"] for line in lines] == [False, False, True]
    assert [line["hover_superseded_command"] for line in lines] == [0, 0, 1]
    assert all(line["viewpoint_active"] is False and line["viewpoint_id"] == -1 for line in lines)
    assert all(line["viewpoint_arc_m"] is None and line["viewpoint_attitude_error_deg"] is None for line in lines)
