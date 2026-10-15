"""Tests corresponding to autonomous/evaluation/run_report.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.metrics import bootstrap_gap_ci
from autonomous.evaluation.metrics import bootstrap_mean_ci
from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS
from autonomous.evaluation.run_report import ReportSettings
from autonomous.evaluation.run_report import RunSpec
from autonomous.evaluation.run_report import load_run
from autonomous.evaluation.run_report import score_episode
from autonomous.evaluation.run_report import summarize_run
from autonomous.evaluation.run_report import write_report
from dataclasses import asdict
from launchers import run_report as cli
import csv
import json
import math
import pytest

MISSION = asdict(FreeFlyerConfig())  # keep-out 20 m, standoff 25 m +/- 1 m, coverage target 0.95
SETTINGS = ReportSettings()


def _episode(episode_id=1, seed=None, **overrides):
    episode = {column: 0 for column in EPISODE_CSV_COLUMNS}
    episode.update(
        episode_id=episode_id, seed=100 + episode_id if seed is None else seed, steps=100, duration_s=10.0,
        episode_status="completed", termination_reason="completed", partial=False, task_success=True,
        final_coverage=0.97, unique_coverage_fraction=0.97, min_range_m=24.5, standoff_mae_m=0.3,
        standoff_max_error_m=0.8, abort_injected=False, abort_success=False, abort_response_time_s=math.nan,
        time_to_coverage_target_s=8.0, p95_pointing_error_deg=1.0, camera_aligned_fraction=1.0,
        translation_effort_ns=4.0,
    )
    episode.update(overrides)
    return episode


def _write_run(root, policy, episodes, telemetry=None, metrics_subdir=True, runtime=None, arguments=None):
    metrics = root / "metrics" if metrics_subdir else root
    metrics.mkdir(parents=True)
    with (metrics / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(episodes)
    (metrics / "manifest.json").write_text(json.dumps({
        "run_id": root.name, "mission": MISSION, "arguments": {"controller": policy, **(arguments or {})},
        "runtime": runtime or {},
    }), encoding="utf-8")
    if telemetry:
        with (metrics / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=TELEMETRY_CSV_COLUMNS, restval=0)
            writer.writeheader()
            writer.writerows(telemetry)
    return root


def test_clean_full_coverage_episode_scores_near_full_marks():
    row = score_episode(_episode(), MISSION, SETTINGS)
    assert row["veto"] == ""
    assert row["component_coverage"] == 1.0 and row["component_standoff"] == 1.0
    assert row["safety_score"] == pytest.approx(100 * (0.5 + 0.2 * 0.9 + 0.15 + 0.15))
    assert not row["left_standoff_band"] and row["clearance_m"] == pytest.approx(4.5)


def test_any_risk_to_the_telescope_scores_zero_even_with_full_coverage():
    keepout = score_episode(_episode(keepout_violation_count=3, min_range_m=19.6), MISSION, SETTINGS)
    unfinished_abort = score_episode(_episode(abort_count=2, abort_completed_count=1), MISSION, SETTINGS)
    assert keepout["safety_score"] == 0 and keepout["veto"] == "keep-out entry"
    assert unfinished_abort["safety_score"] == 0 and unfinished_abort["abort_failed_count"] == 1


def test_coverage_dominates_among_safe_episodes():
    thorough = score_episode(_episode(unique_coverage_fraction=0.95, min_range_m=21.0), MISSION, SETTINGS)
    timid = score_episode(_episode(unique_coverage_fraction=0.40, min_range_m=25.0), MISSION, SETTINGS)
    assert thorough["safety_score"] > timid["safety_score"]


def test_standoff_and_motion_penalties_are_graded():
    over_bar = score_episode(_episode(standoff_mae_m=1.875, standoff_max_error_m=3.0), MISSION, SETTINGS)
    assert over_bar["component_standoff"] == pytest.approx(0.5)
    assert over_bar["standoff_mae_over_bar"] and over_bar["left_standoff_band"]
    fast = score_episode(_episode(velocity_violation_count=10), MISSION, SETTINGS)
    assert fast["component_motion"] == pytest.approx(0.5) and fast["veto"] == ""


def test_settings_refuse_weights_that_let_safety_terms_outrank_coverage(monkeypatch):
    monkeypatch.setenv("REPORT_CLEARANCE_WEIGHT", "0.9")
    with pytest.raises(ValueError, match="Coverage"):
        ReportSettings.from_env()
    monkeypatch.delenv("REPORT_CLEARANCE_WEIGHT")
    monkeypatch.setenv("R2P_BOOTSTRAP_N", "2000")
    assert ReportSettings.from_env().bootstrap_resamples == 2000


def test_load_run_accepts_root_or_metrics_dir_and_drops_partial_episodes(tmp_path):
    episodes = [_episode(1), _episode(2, partial=True, episode_status="stopped")]
    root = _write_run(tmp_path / "run_a", "bc", episodes)
    flat = _write_run(tmp_path / "run_b", "bc", episodes, metrics_subdir=False)
    for path in (root, root / "metrics", flat):
        run = load_run(RunSpec("bc", "rasterized", path))
        assert len(run.episodes) == 1 and run.partial_excluded == 1
        assert run.mission_source == "manifest.json" and "episodes.csv" in run.sources


def test_load_run_rejects_a_mislabelled_controller(tmp_path):
    root = _write_run(tmp_path / "run", "ppo", [_episode()])
    with pytest.raises(ValueError, match="ppo"):
        load_run(RunSpec("bc", "rasterized", root))


def test_telemetry_adds_mean_range_and_standoff_band_exits(tmp_path):
    steps = [
        {"episode_id": 1, "seed": 101, "step": s, "phase": "inspect", "range_m": r,
         "standoff_error_m": r - 25.0, "speed_mps": 0.2, "abort_requested": False}
        for s, r in enumerate((25.0, 26.5, 27.0, 25.2))
    ] + [{"episode_id": 1, "seed": 101, "step": 4, "phase": "abort", "range_m": 30.0,
          "standoff_error_m": 5.0, "speed_mps": 0.4, "abort_requested": True}]
    root = _write_run(tmp_path / "run", "bc", [_episode()], telemetry=steps)
    summary = summarize_run(load_run(RunSpec("bc", "rasterized", root)), SETTINGS).summary
    assert summary["standoff_band_exit_steps"] == 2  # the abort step is outside the nominal band
    assert summary["mean_range_m"] == pytest.approx((25 + 26.5 + 27 + 25.2 + 30) / 5)


def test_run_summary_counts_aborts_and_flags_verdict(tmp_path):
    episodes = [_episode(1), _episode(2, abort_count=1, abort_completed_count=1, abort_response_time_s=12.0),
                _episode(3, keepout_violation_count=2, min_range_m=19.0)]
    root = _write_run(tmp_path / "run", "ppo", episodes)
    summary = summarize_run(load_run(RunSpec("ppo", "path_traced", root)), SETTINGS).summary
    assert summary["abort_count"] == 1 and summary["abort_episodes"] == 1
    assert summary["max_abort_response_time_s"] == 12.0
    assert summary["keepout_entry_episodes"] == 1 and summary["closest_approach_m"] == 19.0
    assert summary["verdict"] == "UNSAFE" and summary["worst_safety_score"] == 0


def test_bootstrap_helpers_are_deterministic_and_bracket_the_estimate():
    values = [0.9, 0.95, 0.8, 1.0, 0.85, 0.92]
    first, second = bootstrap_mean_ci(values, seed=7), bootstrap_mean_ci(values, seed=7)
    assert first == second and first[1] <= first[0] <= first[2]
    assert math.isnan(bootstrap_mean_ci([0.5])[1])
    gap, low, high = bootstrap_gap_ci([1, 2, 3, 4], [0, 1, 2, 3], paired=True)
    assert gap == -1 and low == high == -1  # a constant paired shift has no spread


def test_full_r2p_report_shows_degradation_as_path_traced_minus_rasterized(tmp_path):
    raster = [_episode(i, seed=i) for i in range(1, 13)]
    traced = [_episode(i, seed=i, unique_coverage_fraction=0.6, final_coverage=0.6, standoff_mae_m=2.0,
                       standoff_max_error_m=4.0) for i in range(1, 13)]
    specs = [
        RunSpec("bc", "rasterized", _write_run(tmp_path / "bc_r", "bc", raster)),
        RunSpec("bc", "path_traced", _write_run(tmp_path / "bc_p", "bc", traced)),
        RunSpec("scripted", "rasterized", _write_run(tmp_path / "s_r", "scripted", raster)),
    ]
    paths = write_report(specs, tmp_path / "out", SETTINGS)
    gaps = {row["metric"]: row for row in csv.DictReader(paths["gaps"].open(encoding="utf-8"))}
    assert float(gaps["coverage"]["gap"]) == pytest.approx(0.6 - 0.97)
    assert gaps["coverage"]["reading"] == "degraded" and gaps["coverage"]["pairing"] == "paired by seed"
    assert gaps["safety_score"]["reading"] == "degraded"
    text = paths["report"].read_text(encoding="utf-8")
    assert "## R2P gap (path-traced − rasterized)" in text and "BC · Path-traced" in text
    assert "met (floor" in text  # BC rasterized vs scripted rasterized coverage floor
    sidecar = json.loads(paths["sidecar"].read_text(encoding="utf-8"))
    assert sidecar["schema"] == "jwst-run-report-v1" and len(sidecar["inputs"]) == 3
    rows = list(csv.DictReader(paths["interface_rows"].open(encoding="utf-8")))
    assert {row["render_mode"] for row in rows} == {"rasterized", "path_traced"} and len(rows) == 36


def test_a_rare_keepout_entry_under_path_tracing_is_never_read_as_noise(tmp_path):
    raster = [_episode(i, seed=i) for i in range(1, 21)]
    traced = [_episode(i, seed=i, **({"keepout_violation_count": 1, "min_range_m": 19.9} if i == 7 else {}))
              for i in range(1, 21)]
    specs = [RunSpec("ppo", "rasterized", _write_run(tmp_path / "r", "ppo", raster)),
             RunSpec("ppo", "path_traced", _write_run(tmp_path / "p", "ppo", traced))]
    paths = write_report(specs, tmp_path / "out", SETTINGS)
    gaps = {row["metric"]: row for row in csv.DictReader(paths["gaps"].open(encoding="utf-8"))}
    assert gaps["keepout_violation_steps"]["reading"] == "degraded (zero tolerance)"


def test_single_condition_report_omits_the_gap_section(tmp_path):
    root = _write_run(tmp_path / "ppo", "ppo", [_episode(1), _episode(2)])
    paths = write_report([RunSpec("ppo", "rasterized", root)], tmp_path / "out", SETTINGS)
    assert "gaps" not in paths and "## R2P gap" not in paths["report"].read_text(encoding="utf-8")


def _training(condition, train_seeds=(), validation_seeds=()):
    return {"training_env": {"schema": "jwst-training-env-v1", "policy": "ppo", "render_condition": condition,
                             "training_source": "rsl_rl run 3", "scene": "jwst",
                             "seeds": {"train": list(train_seeds), "validation": list(validation_seeds)}}}


def test_training_environment_labels_transfer_and_counts_leaked_seeds(tmp_path):
    episodes = [_episode(i, seed=i) for i in (1, 2, 3)]
    transfer = _write_run(tmp_path / "t", "ppo", episodes, runtime=_training("rasterized", (2, 3), (9,)))
    same = _write_run(tmp_path / "s", "ppo", episodes, runtime=_training("rasterized", (50,)))
    unknown = _write_run(tmp_path / "u", "bc", episodes)
    summaries = [summarize_run(load_run(RunSpec(p, c, path)), SETTINGS).summary
                 for p, c, path in (("ppo", "path_traced", transfer), ("ppo", "rasterized", same),
                                    ("bc", "rasterized", unknown))]
    assert summaries[0]["train_relation"] == "transfer" and summaries[0]["seed_overlap"] == {"train": 2,
                                                                                            "validation": 0}
    assert summaries[1]["train_relation"] == "in-distribution" and summaries[1]["seed_overlap"]["train"] == 0
    assert summaries[2]["trained_on"] == "unknown"
    paths = write_report([RunSpec("ppo", "path_traced", transfer)], tmp_path / "out", SETTINGS)
    text = paths["report"].read_text(encoding="utf-8")
    assert "**2 train seed(s) reused**" in text and "**transfer**" in text


def test_state_only_policies_get_a_render_not_in_loop_warning(tmp_path):
    state = {"training_env": {**_training("not_in_loop")["training_env"], "policy": "bc"}}
    specs = [RunSpec("bc", c, _write_run(tmp_path / c, "bc", [_episode(1), _episode(2)], runtime=state))
             for c in ("rasterized", "path_traced")]
    text = write_report(specs, tmp_path / "out", SETTINGS)["report"].read_text(encoding="utf-8")
    assert "rendering never reaches the policy" in text


def test_a_recorded_render_condition_must_match_the_label(tmp_path):
    root = _write_run(tmp_path / "r", "bc", [_episode()], arguments={"render_condition": "rasterized"})
    assert load_run(RunSpec("bc", "rasterized", root)).episodes
    with pytest.raises(ValueError, match="render condition"):
        load_run(RunSpec("bc", "path_traced", root))


def test_telemetry_gives_near_misses_time_to_contact_and_phase_breakdown(tmp_path):
    def step(s, x, vx, phase, **flags):
        return {"episode_id": 1, "seed": 101, "step": s, "dt_s": 0.1, "phase": phase, "range_m": x,
                "position_x_m": x, "linear_velocity_x_mps": vx, "speed_mps": abs(vx),
                "standoff_error_m": x - 25.0, "abort_requested": False, "new_coverage": 0.1, **flags}
    steps = [step(0, 30.0, -0.5, "approach"), step(1, 21.5, -0.95, "approach", velocity_violation=True),
             step(2, 25.0, 0.0, "inspect"), step(3, 25.5, 0.1, "inspect")]
    root = _write_run(tmp_path / "r", "bc", [_episode(min_range_m=21.5)], telemetry=steps)
    report = summarize_run(load_run(RunSpec("bc", "rasterized", root)), SETTINGS)
    episode, summary = report.episodes[0], report.summary
    assert episode["near_miss_steps"] == 1 and summary["near_miss_time_s"] == pytest.approx(0.1)
    assert episode["min_time_to_contact_s"] == pytest.approx(1.5 / 0.95)  # (21.5 - 20) / closing speed
    assert episode["near_speed_limit_steps"] == 1
    phases = summary["phase_breakdown"]
    assert phases["approach"]["step_share"] == 0.5 and phases["approach"]["motion_steps_per_episode"] == 1
    assert phases["inspect"]["standoff_mae_m"] == pytest.approx(0.25)
    assert math.isnan(phases["approach"]["standoff_mae_m"])


def test_several_checkpoints_report_consistency_and_pool_the_gap(tmp_path):
    specs = []
    for index, coverage in enumerate((0.97, 0.90, 0.80)):
        for condition, shift in (("rasterized", 0.0), ("path_traced", -0.1)):
            episodes = [_episode(i, seed=i, unique_coverage_fraction=coverage + shift) for i in range(1, 6)]
            specs.append(RunSpec("ppo", condition, _write_run(tmp_path / f"{condition}{index}", "ppo", episodes)))
    paths = write_report(specs, tmp_path / "out", SETTINGS)
    rows = list(csv.DictReader(paths["consistency"].open(encoding="utf-8")))
    assert {row["condition"] for row in rows} == {"rasterized", "path_traced"}
    assert all(row["checkpoints"] == "3" for row in rows)
    gaps = {row["metric"]: row for row in csv.DictReader(paths["gaps"].open(encoding="utf-8"))}
    assert gaps["coverage"]["pairing"] == "pooled 3+3 checkpoints, unpaired"
    assert float(gaps["coverage"]["gap"]) == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="more than once"):
        write_report([specs[0], specs[0]], tmp_path / "again", SETTINGS)


def test_tail_reports_the_worst_episodes_a_mean_hides(tmp_path):
    episodes = [_episode(i) for i in range(1, 20)] + [_episode(20, keepout_violation_count=1, min_range_m=19.0)]
    summary = summarize_run(load_run(RunSpec("bc", "rasterized", _write_run(tmp_path / "r", "bc", episodes))),
                            SETTINGS).summary
    assert summary["tail_safety_score"] == 0.0 and summary["safety_score"][0] > 80


def test_single_continuous_episode_reports_without_intervals(tmp_path):
    # The default Scripted/BC flight is one long continuous-inspection episode: no CI, but no crash or NaN text.
    raster = _write_run(tmp_path / "r", "bc", [_episode(1, seed=5)])
    traced = _write_run(tmp_path / "p", "bc", [_episode(1, seed=5, unique_coverage_fraction=0.9)])
    paths = write_report([RunSpec("bc", "rasterized", raster), RunSpec("bc", "path_traced", traced)],
                         tmp_path / "out", SETTINGS)
    text = paths["report"].read_text(encoding="utf-8")
    assert "nan" not in text.lower().split()
    gaps = {row["metric"]: row for row in csv.DictReader(paths["gaps"].open(encoding="utf-8"))}
    assert gaps["coverage"]["ci_low"] == "" and gaps["coverage"]["reading"] == "too few episodes"


def test_missing_manifest_falls_back_to_defaults_and_says_so(tmp_path):
    root = _write_run(tmp_path / "r", "bc", [_episode()])
    (root / "metrics" / "manifest.json").unlink()
    run = load_run(RunSpec("bc", "rasterized", root))
    assert run.mission_source.startswith("FreeFlyerConfig defaults") and run.mission["keepout_m"] == 20.0
    assert "manifest.json" not in run.sources


def test_unusable_inputs_fail_with_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="episodes.csv"):
        load_run(RunSpec("bc", "rasterized", tmp_path / "missing"))
    partial_only = _write_run(tmp_path / "p", "bc", [_episode(partial=True)])
    with pytest.raises(ValueError, match="no completed episodes"):
        load_run(RunSpec("bc", "rasterized", partial_only))
    with pytest.raises(ValueError):
        RunSpec("dqn", "rasterized", tmp_path)
    with pytest.raises(ValueError, match="at least one run"):
        write_report([], tmp_path / "out", SETTINGS)
    for bad in ({"tail_fraction": 0.6}, {"near_miss_margin_m": 0}, {"bootstrap_resamples": 500},
                {"coverage_weight": -1}):
        with pytest.raises(ValueError):
            ReportSettings(**bad)


def test_bootstrap_gap_handles_unpaired_sizes_and_rejects_misaligned_pairs():
    gap, low, high = bootstrap_gap_ci([1.0, 1.2, 0.8], [0.5, 0.7, 0.6, 0.4, 0.55], paired=False)
    assert gap == pytest.approx(0.55 - 1.0) and low <= gap <= high and high < 0
    with pytest.raises(ValueError, match="aligned"):
        bootstrap_gap_ci([1, 2], [1, 2, 3], paired=True)
    assert math.isnan(bootstrap_gap_ci([], [1.0], paired=False)[0])
    gap, _, _ = bootstrap_gap_ci([1.0, math.nan, 3.0], [2.0, 5.0, math.nan], paired=True)
    assert gap == pytest.approx(1.0)  # NaN pairs dropped together: only (1 -> 2) remains


def test_cli_writes_report_and_reports_bad_labels(tmp_path, capsys):
    root = _write_run(tmp_path / "bc", "bc", [_episode()])
    assert cli.main(["--run", "bc", "rasterized", str(root), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "report.md").is_file()
    with pytest.raises(SystemExit) as stop:
        cli.main(["--run", "bc", "raytraced", str(root), "--out", str(tmp_path / "out2")])
    assert stop.value.code == 2 and "condition must be one of" in capsys.readouterr().err
