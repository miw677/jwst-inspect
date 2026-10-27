"""The qualification tool without Slurm or Isaac: recipe, baseline pointer, judgement, plans, status, launcher."""

from __future__ import annotations

import csv
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.recorder import FlightRunRecorder
from interface import run_config
from launchers import run_qualify
from qualify import capture, recipe, report, runs, slurm, u2_dataset
from qualify.baseline import BASELINE_PATH, HASHED_FILES, build_pointer, expected_hashes, load_baseline, sha256_of
from tests.helpers import row

STEPS = 30  # flights in these tests are short; the recipe's step count is patched to match


# =============================================================================
# RECIPE AND BASELINE POINTER
# =============================================================================
def test_recipe_levels_and_abort_rule():
    assert recipe.level(1).tests and not recipe.level(1).cli and not recipe.level(1).flights
    assert recipe.level(2).cli and not recipe.level(2).flights
    three = recipe.level(3)
    assert [f.name for f in three.flights] == ["jwst-050", "simple-050", "jwst-062", "jwst-065", "jwst-075",
                                                "simple-075", "simple-096", "simple-107", "simple-136"]
    assert [f.name for f in three.smokes] == ["smoke-valves", "smoke-delays", "smoke-cw", "smoke-segment", "smoke-roman", "smoke-u2", "smoke-propellant-saver", "smoke-close-up", "smoke-jwst_eval"]
    assert recipe.SMOKES[-1].scene == "jwst_eval" and recipe.SCENES["jwst_eval"]["group1_scene_mode"] == "jwst_eval"
    assert all(f.scene in recipe.GATE_SCENES for f in three.flights) and recipe.SMOKES[4].scene == "roman"
    assert recipe.SMOKES[3].survey_mode == "directional" and three.flights[0].survey_mode == "directional"
    full = recipe.level(3, full=True)
    assert len(full.flights) == 200 and len({f.name for f in full.flights}) == 200
    assert [s for s in range(50, 150) if recipe.abort_injected(s)] == list(range(54, 150, 5))
    assert sum(f.abort for f in full.flights) == 40
    with pytest.raises(ValueError):
        recipe.level(4)


def test_baseline_pointer_is_well_formed_and_covers_the_recipe():
    baseline = load_baseline()
    assert BASELINE_PATH.name == "baseline.json" and len(baseline["runs"]) == 200
    for flight in recipe.level(3).flights:
        expected = expected_hashes(baseline, flight.name)
        assert expected and set(expected) == set(HASHED_FILES), flight.name
    assert baseline["baseline"]["tag"] == "baseline-2026-10-20" and baseline["baseline"]["main"] == "8f0e083"


def test_load_baseline_rejects_a_malformed_pointer(tmp_path):
    bad = tmp_path / "baseline.json"
    bad.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_baseline(bad)
    bad.write_text(json.dumps({"schema": "g3-qualification-baseline-v1", "baseline": {"tag": "t", "main": "m", "evidence": "e"},
                               "runs": {"jwst-050": {"telemetry_csv_sha256": "zz", "episodes_csv_sha256": "zz"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_baseline(bad)


# =============================================================================
# RECORDED FLIGHTS
# =============================================================================
FAKE_U2_VALIDATOR = "import sys\nprint(\"PASS native.schema  ok\")\nprint(\"PASS=1 FAIL=0 SKIP=0\")\nsys.exit(0)\n"


def _patch_episode(path: Path, **fields) -> None:
    """Overwrite fields of the last episode row the way a real flight would have recorded them."""
    import csv
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle); rows = list(reader); names = reader.fieldnames
    rows[-1].update(fields)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names); writer.writeheader(); writer.writerows(rows)


def _jwst_eval_pins() -> dict:
    """The pins a jwst_eval flight of this checkout records, as interface/isaac/isaac_scene_loader.py writes them."""
    from interface.group1.asset_baseline import published_scene_assets
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES
    from interface.runtime_assets import published_assets_metadata

    return published_assets_metadata(published_scene_assets(GROUP1_SCENE_FILES["jwst_eval"]))


def fly(root: Path, *, seed: int, abort: bool = False, degraded: bool = False) -> Path:
    """Write a real recorder output: a short flight that reaches the coverage target (or not when degraded)."""
    # Bounded mode with an explicit budget, as the gate flights fly (CONTINUOUS=0, MAX_STEPS); the gate is not
    # applicable to continuous or incomplete runs.
    cfg = FreeFlyerConfig(standoff_m=15, keepout_m=10, continuous_inspection=False, episode_length_steps=STEPS)
    args = SimpleNamespace(out_dir=str(root), run_id=root.name, backend="test", gate_min_episodes=1,
                           abort_every=1 if abort else 0, controller="scripted", runtime_metadata={})
    recorder = FlightRunRecorder(args, cfg)
    recorder.begin_episode()
    for step in range(1, STEPS + 1):
        changes = {}
        if abort and 10 <= step <= 14:
            changes = {"phase": "abort", "abort_requested": True, "abort_id": 1, "abort_trigger_event": step == 10,
                       "abort_completed_event": step == 14, "abort_success": step == 14}
        coverage = min(0.99, step / STEPS * 1.1) if not degraded else min(0.5, step / STEPS)
        if step == STEPS:
            changes.update(time_out=True, termination_reason="timeout", episode_status="completed")
        recorder.append(row(step, episode_id=1, seed=seed, range_m=15.2, position_x_m=15.2, standoff_error_m=0.2,
                            coverage_fraction=coverage, unique_coverage_fraction=coverage, speed_mps=0.2, **changes))
    recorder.end_episode()
    recorder.finish()
    return root


@pytest.fixture
def short_recipe(monkeypatch):
    monkeypatch.setattr(recipe, "MAX_STEPS", STEPS)


def test_read_and_judge_a_nominal_flight_against_a_baseline(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-050", seed=50)
    reading = runs.read_run(run_dir)
    assert reading.completed and reading.state == "completed" and reading.events == 0
    assert set(reading.hashes) == set(HASHED_FILES) and reading.source_table_entries > 0
    baseline = build_pointer(tmp_path, tag="t", main="m", evidence="e")
    flight = recipe.Flight("jwst-050", "jwst", 50)
    judgement = runs.judge_flight(reading, flight, baseline)
    assert judgement["green"] and judgement["byte_identical"] is True, judgement
    # A changed telemetry file is reported as a difference, even when the flight is green.
    (run_dir / "telemetry.csv").write_bytes((run_dir / "telemetry.csv").read_bytes() + b"\n")
    judgement = runs.judge_flight(runs.read_run(run_dir), flight, baseline)
    assert judgement["byte_identical"] is False and any("differs" in r for r in judgement["reasons"])
    # No baseline run for the name: not a failure of the flight, but recorded.
    judgement = runs.judge_flight(runs.read_run(run_dir), recipe.Flight("jwst-999", "jwst", 999), baseline)
    assert judgement["byte_identical"] is None


def test_degraded_abort_and_missing_runs_are_judged(tmp_path, short_recipe):
    degraded = runs.read_run(fly(tmp_path / "simple-075", seed=75, degraded=True))
    judgement = runs.judge_flight(degraded, recipe.Flight("simple-075", "simple", 75), None)
    assert not judgement["green"] and any("coverage" in r for r in judgement["reasons"])
    aborted = runs.read_run(fly(tmp_path / "jwst-054", seed=54, abort=True))
    assert runs.judge_flight(aborted, recipe.Flight("jwst-054", "jwst", 54, abort=True), None)["green"]
    assert not runs.judge_flight(aborted, recipe.Flight("jwst-054", "jwst", 54, abort=False), None)["green"]
    missing = runs.read_run(tmp_path / "nowhere")
    assert missing.state == "missing" and not runs.judge_flight(missing, recipe.Flight("x", "jwst", 1), None)["green"]


def test_smoke_judgement_reads_what_each_capability_claims(tmp_path, short_recipe, monkeypatch):
    reading = runs.read_run(fly(tmp_path / "smoke-cw", seed=50))
    cw = recipe.SMOKES[2]
    assert "drift.json missing" in " ".join(runs.judge_smoke(reading, cw)["reasons"])
    (tmp_path / "smoke-cw" / "drift.json").write_text(json.dumps({"target_class_met": True, "final_drift_m": 0.07}), encoding="utf-8")
    manifest = json.loads((tmp_path / "smoke-cw" / "manifest.json").read_text(encoding="utf-8"))
    manifest["mission"]["relative_motion_model"] = "cw"
    (tmp_path / "smoke-cw" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert runs.judge_smoke(runs.read_run(tmp_path / "smoke-cw"), cw)["green"]
    valves = recipe.SMOKES[0]
    reading = runs.read_run(fly(tmp_path / "smoke-valves", seed=50))
    reasons = " ".join(runs.judge_smoke(reading, valves)["reasons"])
    assert "thruster_model" in reasons and "propellant" in reasons
    # A component smoke must record its actual mode and sample population, not directional proxy coverage.
    run_dir = fly(tmp_path / "smoke-segment", seed=50)
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[3])["reasons"])
    assert "inspection_mode" in reasons and "surface_samples.npz sample count" in reasons
    with_bar = recipe.Flight("smoke-bar", "jwst", 50, compare_with_baseline=False, survey_mode="regions")
    monkeypatch.setitem(recipe.SMOKE_EXPECTATIONS, "smoke-bar", {"coverage_at_least": 2.0})
    assert "coverage" in " ".join(runs.judge_smoke(runs.read_run(run_dir), with_bar)["reasons"])
    run_dir = fly(tmp_path / "smoke-roman", seed=50)
    assert "group1_scene_mode" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[4])["reasons"])
    run_dir = fly(tmp_path / "smoke-u2", seed=50)
    assert "u2_handoff.path missing" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])
    package = run_dir / "u2_handoff"; (package / "tools").mkdir(parents=True)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest.setdefault("runtime", {})["u2_handoff"] = {"path": str(package), "status": "completed"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "validator" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])   # no shipped tool
    tool = package / "tools" / "u2_native_validation.py"
    tool.write_text('import sys\nprint("FAIL native.finalized  a running file set is not a final handoff")\nprint("PASS=3 FAIL=1 SKIP=0")\nsys.exit(1)\n')
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[5])["reasons"])
    assert "native.finalized" in reasons and "FAIL=1" in reasons
    tool.write_text(FAKE_U2_VALIDATOR)
    reading = runs.read_run(run_dir)
    assert runs.judge_smoke(reading, recipe.SMOKES[5])["green"] and runs.summary_row(reading)["u2_validation"] == "PASS=1 FAIL=0 SKIP=0"
    close_up = next(f for f in recipe.SMOKES if f.name == "smoke-close-up")
    run_dir = fly(tmp_path / "smoke-close-up", seed=50)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest["mission"]["close_up_trigger_step"] = 900
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    reasons = " ".join(runs.judge_smoke(runs.read_run(run_dir), close_up)["reasons"])
    assert "hover_completed_count" in reasons and "abort_completed_count" in reasons   # a flight that never closed up
    _patch_episode(run_dir / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True")
    assert runs.judge_smoke(runs.read_run(run_dir), close_up)["green"]
    # the evaluation scene must record this checkout's pin of the version its wrapper composes
    evaluation = next(f for f in recipe.SMOKES if f.name == "smoke-jwst_eval")
    run_dir = fly(tmp_path / "smoke-jwst_eval", seed=50)
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest.setdefault("scene", {})["group1_scene_mode"] = "jwst_eval"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "published_assets missing" in " ".join(runs.judge_smoke(runs.read_run(run_dir), evaluation)["reasons"])
    pins = _jwst_eval_pins()
    name = next(iter(pins["entries"]))
    other = {**pins, "entries": {name: {**pins["entries"][name], "manifest_sha256": "0" * 64}}}
    manifest["scene"]["source_contract"] = {"published_assets": other}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert f"entries.{name}" in " ".join(runs.judge_smoke(runs.read_run(run_dir), evaluation)["reasons"])
    manifest["scene"]["source_contract"] = {"published_assets": pins}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert runs.judge_smoke(runs.read_run(run_dir), evaluation)["green"]


# =============================================================================
# SLURM COMMANDS AND PLANS
# =============================================================================
def test_flight_job_sends_scene_mode_only_for_group1_and_quotes_extra_arguments(tmp_path):
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    text = wrapper.read_text()
    assert "run_batch.sbatch" in text and '--set "survey_mode=\\"${SURVEY_MODE}\\""' in text   # two tokens, mode from the environment
    jwst = recipe.Flight("jwst-050", "jwst", 50)
    argv, env = slurm.flight_job(wrapper, tmp_path, jwst, tmp_path / "jwst-050", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert env["GROUP1_SCENE_MODE"] == "jwst" and env["SCENE_SOURCE"] == "group1" and env["ABORT_EVERY"] == "0"
    assert env["SURVEY_MODE"] == "directional"
    _, env_r = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[3], tmp_path / "r", log_path=tmp_path / "l.log",
                                partition="interactive", time_limit="01:00:00")
    assert env_r["SURVEY_MODE"] == "directional" and env_r["GROUP1_SCENE_MODE"] == "jwst"
    _, env_roman = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[4], tmp_path / "ro", log_path=tmp_path / "l.log",
                                    partition="interactive", time_limit="01:00:00")
    assert env_roman["GROUP1_SCENE_MODE"] == "roman" and env_roman["SCENE_SOURCE"] == "group1"
    assert "U2_HANDOFF_ROOT" not in env and "U2_HANDOFF_ROOT" not in env_roman
    _, env_u2 = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[5], tmp_path / "u2", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert env_u2["U2_HANDOFF_ROOT"] == str(tmp_path / "u2" / "u2_handoff") and env_u2["EXTRA_ARGS"] == "--u2-handoff"
    assert env["CONTINUOUS"] == "0" and env["MAX_STEPS"] == str(recipe.MAX_STEPS) and "--comment" not in " ".join(argv)
    assert "--open-mode=append" in argv   # a requeued flight's second attempt is logged after its first
    simple = recipe.Flight("simple-054", "simple", 54, abort=True)
    argv, env = slurm.flight_job(wrapper, tmp_path, simple, tmp_path / "simple-054", log_path=tmp_path / "l.log",
                                 partition="batch", time_limit="04:00:00", comment="gpu_plan:v1 x")
    assert "GROUP1_SCENE_MODE" not in env and env["ABORT_EVERY"] == "1" and "--comment=gpu_plan:v1 x" in argv
    smoke = recipe.SMOKES[2]
    _, env = slurm.flight_job(wrapper, tmp_path, smoke, tmp_path / "s", log_path=tmp_path / "l.log",
                              partition="interactive", time_limit="01:00:00")
    assert env["EXTRA_ARGS"] == "--relative-motion cw --cw-orbit-period-s 5554"


def test_generated_wrapper_hands_the_launcher_the_exact_tokens(tmp_path):
    """Run the real generated wrapper with a fake run_batch.sbatch that records its argument list."""
    tree = tmp_path / "tree"
    package = tree / "autonomous/src/jwst_code"
    (package / "sbatch").mkdir(parents=True)
    fake = package / "sbatch" / "run_batch.sbatch"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$OUT_DIR/args.txt"\n'
                    'mkdir -p "$OUT_DIR"; printf "%s\\n" "$@" > "$OUT_DIR/args.txt"\n'
                    'echo \'{"state": "completed"}\' > "$OUT_DIR/status.json"\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    wrapper = slurm.write_flight_wrapper(tmp_path / "flight.sbatch")
    flight = recipe.SMOKES[1]   # delays: two flags with values
    argv, env = slurm.flight_job(wrapper, tree, flight, tmp_path / "out", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    env = {**dict(os.environ), **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    (tmp_path / "bin").mkdir(); (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/bash\nexit 1\n"); (tmp_path / "bin" / "nvidia-smi").chmod(0o755)
    completed = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    tokens = (tmp_path / "out" / "args.txt").read_text().splitlines()
    assert tokens == ["--set", 'survey_mode="directional"', "--observation-delay-steps", "2", "--command-delay-steps", "5"], tokens
    # The regions smoke: the same wrapper, a different survey mode from the environment.
    argv, env = slurm.flight_job(wrapper, tree, recipe.SMOKES[3], tmp_path / "out2", log_path=tmp_path / "l2.log",
                                 partition="interactive", time_limit="01:00:00")
    env = {**dict(os.environ), **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    assert subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60).returncode == 0
    assert (tmp_path / "out2" / "args.txt").read_text().splitlines() == ["--set", 'survey_mode="directional"', *recipe.SMOKES[3].extra_args]
    measure = json.loads((tmp_path / "out" / "qualify_measure.json").read_text())
    assert measure["state"] == "completed" and measure["launcher_exit"] == 0 and measure["restarts"] == 0
    # A requeued job (SLURM_RESTART_COUNT set) finds its first attempt's files and starts in an empty directory.
    stale = tmp_path / "out3"
    (stale / "u2_handoff").mkdir(parents=True)
    (stale / "telemetry.jsonl").write_text("first attempt\n", encoding="utf-8")
    argv, env = slurm.flight_job(wrapper, tree, flight, stale, log_path=tmp_path / "l3.log",
                                 partition="batch", time_limit="01:00:00")
    env = {**dict(os.environ), **env, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
           "SLURM_RESTART_COUNT": "1", "SLURM_JOB_ID": "77"}
    completed = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0 and "restart 1 of job 77: clearing" in completed.stdout, completed.stdout + completed.stderr
    assert not (stale / "telemetry.jsonl").exists() and not (stale / "u2_handoff").exists()
    assert (stale / "args.txt").read_text().splitlines()[:2] == ["--set", 'survey_mode="directional"']
    assert json.loads((stale / "qualify_measure.json").read_text())["restarts"] == 1


def test_plan_names_its_sources_and_refuses_unmeasured_numbers(tmp_path):
    plan = slurm.write_plan(tmp_path / "plan.json", scene="jwst", wall_s=92, vram_mib=666, source_job="11509")
    assert plan["gres_shards"] == 2 and plan["expected_wall_s"]["value"] == 112
    assert "11509" in plan["single_worker_profile"]["unit_wall_s"]["source"]
    assert json.loads((tmp_path / "plan.json").read_text())["per_worker_vram_mib"]["value"] == 666
    with pytest.raises(ValueError):
        slurm.write_plan(tmp_path / "bad.json", scene="jwst", wall_s=0, vram_mib=666, source_job="x")


def test_tests_job_runs_pytest_from_the_tree_on_the_cpu_lane(tmp_path):
    argv = slurm.tests_job_argv(tmp_path, tmp_path / "tests.log")
    assert argv[:4] == ["sbatch", "--parsable", "-p", "cpu"] and "python -B -m pytest" in argv[-1]
    assert str(tmp_path / "autonomous/src/jwst_code") in argv[-1]


def test_cli_answers_are_judged():
    from qualify.cli_check import check_answer
    assert check_answer("capabilities", {"can_launch": True}) is None and check_answer("capabilities", "text")
    assert check_answer("dry-run-scripted-headless", {"config": run_config.defaults()}) is None
    assert check_answer("dry-run-scripted-headless", {"config": {"schema": "unknown-version", "controller": "scripted"}})
    assert check_answer("list", []) is None and check_answer("list", {})


def test_cli_qualification_accepts_current_resolved_defaults_and_rejects_wrong_policy():
    from qualify.cli_check import check_answer
    config = run_config.validate_config(run_config.defaults())
    assert config["schema"] == run_config.VERSION
    assert check_answer("dry-run-scripted-headless", {"kind": "flight", "config": config}) is None
    config["controller"] = "ppo"
    assert run_config.VERSION in check_answer("dry-run-scripted-headless", {"config": config})
    assert check_answer("dry-run-scripted-headless", {"config": []})


def test_slurm_submit_and_states_parse_the_tools_output():
    calls = []
    def execute(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "sbatch":
            return subprocess.CompletedProcess(argv, 0, "4711;cluster\n", "")
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, "4711|COMPLETED|302|0:0\n4712|RUNNING|10|0:0\n", "")
        if argv[:2] == ["jwst-gpu-plan", "comment"]:
            return subprocess.CompletedProcess(argv, 0, "gpu_plan:v1 shards=2 sha=abc\n", "")
        raise AssertionError(argv)
    s = slurm.Slurm(execute=execute, sleep=lambda _: None)
    assert s.submit(["sbatch", "--parsable", "x"]) == "4711"
    states = s.states(["4711", "4712"])
    assert states["4711"]["state"] == "COMPLETED" and states["4711"]["elapsed_s"] == 302 and states["4712"]["state"] == "RUNNING"
    assert s.plan_comment(Path("p.json")) == "gpu_plan:v1 shards=2 sha=abc"


def test_submit_waits_on_the_qos_submit_cap_and_still_fails_on_other_errors():
    answers = iter([(1, "sbatch: error: QOSMaxSubmitJobPerUserLimit\nsbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)\n"),
                    (1, "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)\n"),
                    (0, "")])
    slept = []
    def execute(argv, **kwargs):
        code, err = next(answers)
        return subprocess.CompletedProcess(argv, code, "4713;cluster\n" if code == 0 else "", err)
    s = slurm.Slurm(execute=execute, sleep=slept.append)
    assert s.submit(["sbatch", "--parsable", "x"]) == "4713" and slept == [slurm.SUBMIT_RETRY_S] * 2
    other = slurm.Slurm(execute=lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "sbatch: error: invalid partition"), sleep=slept.append)
    with pytest.raises(RuntimeError, match="invalid partition"):
        other.submit(["sbatch", "--parsable", "x"])
    assert len(slept) == 2                                        # no waiting on an error that waiting cannot fix


# =============================================================================
# STATUS AND VERDICT
# =============================================================================
def test_verdict_rule():
    green = {"levels": {"tests": {"state": "green", "passed": 10, "failed": 0},
                        "flights": {"state": "green", "runs": {"jwst-050": {"summary": {"state": "completed"}, "judgement": {"green": True, "reasons": []}}}}}}
    assert report.verdict(green) == ("GREEN", [])
    red = {"levels": {"tests": {"state": "red", "passed": 9, "failed": 1}}}
    assert report.verdict(red)[0] == "RED"
    regression = {"levels": {"flights": {"runs": {"simple-075": {"summary": {"state": "completed"}, "judgement": {"green": False, "reasons": ["differs from the baseline: telemetry.csv"]}}}}}}
    assert report.verdict(regression) == ("RED", ["simple-075: differs from the baseline: telemetry.csv"])
    incomplete = {"levels": {"flights": {"runs": {"jwst-050": {"summary": {"state": "missing"}, "judgement": {"green": False, "reasons": ["not completed"]}}}}}}
    assert report.verdict(incomplete)[0] == "INCOMPLETE"
    assert "**GREEN**" in report.render_summary(report.finalize({**green, "identity": {}, "baseline": {}}))


# =============================================================================
# THE LAUNCHER, END TO END WITH A FAKE SCHEDULER
# =============================================================================
class FakeSite:
    """sbatch, sacct, srun, git and the plan tool as the tool sees them; flights write real recorder output."""

    def __init__(self, repo: Path, *, tests_passed=1858, tests_failed=0):
        self.repo, self.jobs, self.calls = repo, {}, []
        self.tests = (tests_passed, tests_failed)
        self.plan_checks = 0
        self.exports, self.validator_failures, self.manifest_bloat = [], 0, False   # the capture smoke's fake CLI, exporter and validators

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[0] == "git":
            answers = {"rev-parse": "abc1234", "branch": "topic", "status": ""}
            return subprocess.CompletedProcess(argv, 0, answers[argv[3]] + "\n", "")
        if argv[0] == "sbatch":
            job = str(5000 + len(self.jobs)); self.jobs[job] = argv
            name = next(a for a in argv if a.startswith("--job-name=")).split("=", 1)[1]
            if "--wait" in argv:   # a blocking CPU job: the CLI checks and the drift check write their outputs
                log = next(a for a in argv if a.startswith("--output=")).split("=", 1)[1]
                script = shlex.split(argv[-1])[-1]   # unwrap "bash -c '<script>'"
                if "run_drift_check" in script:
                    out = Path(shlex.split(script.split("--out", 1)[1])[0]); out.write_text(json.dumps({"target_class_met": True, "final_drift_m": 0.07}))
                if "--capabilities" in script:
                    answer = '{"can_launch": true, "gpu_limits": {}}'
                elif "--dry-run" in script:
                    answer = json.dumps({"kind": "flight", "config": run_config.defaults()})
                elif "--list" in script:
                    answer = "[]"
                else:
                    answer = '{"ok": true}'
                Path(log).write_text(answer + "\n")
                return subprocess.CompletedProcess(argv, 0, f"Submitted batch job {job}\n", "")
            if name == "qualify-tests":   # the test suite: write the log the tool parses
                log = next(a for a in argv if a.startswith("--output=")).split("=", 1)[1]
                passed, failed = self.tests
                Path(log).write_text(f"...\n{failed} failed, {passed} passed in 100.0s\n" if failed else f"...\n{passed} passed in 100.0s\n")
            else:                  # a flight: run the wrapper's effect, a recorder output in OUT_DIR
                env = kwargs.get("env") or {}
                out = Path(env["OUT_DIR"]); fly(out, seed=int(env["SEED"]), abort=env["ABORT_EVERY"] == "1")
                (out / "qualify_measure.json").write_text(json.dumps({"wall_s": 92, "vram_mib": 666, "state": "completed", "job_id": job}))
                # Mirror what the launcher records for the capability flags; the valve smoke is left without a
                # thruster model or ledger on purpose, so the verdict exercises a RED smoke.
                extra = shlex.split(env.get("EXTRA_ARGS", ""))
                manifest = json.loads((out / "manifest.json").read_text())
                if "--relative-motion" in extra:
                    manifest["mission"]["relative_motion_model"] = "cw"
                if "--close-up-at-step" in extra:
                    manifest["mission"]["close_up_trigger_step"] = int(extra[extra.index("--close-up-at-step") + 1])
                    _patch_episode(out / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True")
                if "--observation-delay-steps" in extra:
                    manifest["mission"]["observation_delay_steps"] = int(extra[extra.index("--observation-delay-steps") + 1])
                    manifest["mission"]["command_delay_steps"] = int(extra[extra.index("--command-delay-steps") + 1])
                manifest["mission"]["survey_mode"] = env.get("SURVEY_MODE", "directional")
                manifest.setdefault("scene", {})["group1_scene_mode"] = env.get("GROUP1_SCENE_MODE")
                if env.get("GROUP1_SCENE_MODE") == "jwst_eval":
                    manifest["scene"].setdefault("source_contract", {})["published_assets"] = _jwst_eval_pins()
                if "--u2-handoff" in extra:
                    package = Path(env["U2_HANDOFF_ROOT"]); (package / "tools").mkdir(parents=True, exist_ok=True)
                    (package / "manifest.json").write_text("{}")
                    (package / "contract.json").write_text(json.dumps({"package_schema": "group3-u2-native-package-v2"}))
                    episode = package / "episode_0001"; episode.mkdir(exist_ok=True)
                    (episode / "truth_state.csv").write_text(f"episode_id,seed,step,t_sim_s,phase\n1,{env['SEED']},0,0.0,approach\n")
                    (episode / "events.csv").write_text("episode_id,seed,event_id,step,event_time_s,event_type,detail\n")
                    (episode / "episode.json").write_text(json.dumps({"episode_id": 1, "seed": int(env["SEED"]), "steps": STEPS}))
                    (package / "tools" / "u2_native_validation.py").write_text(FAKE_U2_VALIDATOR)
                    manifest.setdefault("runtime", {})["u2_handoff"] = {"path": str(package), "status": "completed"}
                (out / "manifest.json").write_text(json.dumps(manifest))
            return subprocess.CompletedProcess(argv, 0, f"{job}\n", "")
        if argv[0] == "sacct":
            ids = argv[2].split(","); return subprocess.CompletedProcess(argv, 0, "".join(f"{j}|COMPLETED|302|0:0\n" for j in ids), "")
        if argv[:2] == ["jwst-gpu-plan", "comment"]:
            self.plan_checks += 1; return subprocess.CompletedProcess(argv, 0, "gpu_plan:v1 ok\n", "")
        if argv[0] in ("chgrp", "chmod"):
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0] == sys.executable and "launchers.run_cli" in argv:
            self.cli_environment = kwargs.get("env")
            return self.capture_flight(argv)
        if argv[0] == sys.executable and "interface.group2.component_gt" in argv:
            out = Path(argv[argv.index("--output") + 1]); (out / "tools").mkdir(parents=True)
            (out / "tools" / "delivery_validation.py").write_text("# the validator every delivery ships\n"); (out / "manifest.json").write_text("{}")
            self.exports.append(argv)
            return subprocess.CompletedProcess(argv, 0, "exported\n", "")
        if argv[0] == sys.executable and argv[1:3] == ["tools/delivery_validation.py", "."]:
            return subprocess.CompletedProcess(argv, 0, f"PASS 12 checks\nPASS=12 FAIL={self.validator_failures} SKIP=1\n", "")
        if argv[0] == sys.executable and argv[1:3] == ["tools/u2_native_validation.py", "."]:
            return subprocess.CompletedProcess(argv, 0, "PASS=6 FAIL=0 SKIP=1\n", "")
        raise AssertionError(f"unexpected command {argv}")

    def capture_flight(self, argv):
        """The CLI's streamed capture flight: metrics, the live archives and a U2 package under --output; JSON lines out."""
        value = lambda flag: argv[argv.index(flag) + 1]
        root, steps, seed = Path(value("--output")), int(value("--max-steps")), int(value("--seed"))
        cadence = int(next(a for a in argv if a.startswith("capture.cadence_steps=")).split("=")[1])
        run_id = f"fake_capture_{len(self.jobs)}"; self.jobs[run_id] = argv
        metrics = root / "scripted/cli/webrtc" / run_id / "metrics"
        fly(metrics, seed=seed); _patch_episode(metrics / "episodes.csv", steps=str(steps))
        options = ("optionA", "optionB") if value("--group2-option") in ("both", "B") else ("optionA",)
        at = datetime(2026, 10, 19, 1, 0, tzinfo=timezone.utc)
        for name in options:
            episode = root / "group2" / name / "auto_capture" / run_id / "episode_fake"
            for i in range(steps // cadence):
                step = episode / f"step_{i * cadence:08d}"; step.mkdir(parents=True)
                (step / "frame.json").write_text(json.dumps({"frame_id": i, "control_step": i * cadence, "captured_at": at.isoformat(),
                                                            "render_cost": {"realtime_s": 1.5, "pathtraced_s": 5.0}}))
                for png in ("rgb_rt.png", "rgb_pt.png"):
                    (step / png).write_bytes(b"png")
                at += timedelta(seconds=8.0)                                        # renders 6.5 s + a 1.5 s remainder
            (episode / "episode.json").write_text(json.dumps({"status": "completed", "pairs": steps // cadence}))
            per_pair = 200_000 if self.manifest_bloat else 2_000                     # the 2026-10-16 regression against the fixed archive
            (episode / "manifest.json").write_text(json.dumps({"captures": {str(i): "x" * per_pair for i in range(steps // cadence)}}))
        if "--u2-handoff" in argv:
            package = root / "group2/optionA/u2_handoff/scripted" / run_id; (package / "tools").mkdir(parents=True)
            (package / "manifest.json").write_text("{}"); (package / "tools" / "u2_native_validation.py").write_text("# validator\n")
        lines = ({"kind": "flight"}, {"id": run_id, "state": "starting", "children": [{"state": "starting"}]}, {"id": run_id, "close_session": True})
        return subprocess.CompletedProcess(argv, 0, "".join(json.dumps(line) + "\n" for line in lines), "")


def test_launcher_dry_run_submits_nothing(tmp_path, capsys):
    site = FakeSite(tmp_path)
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--dry-run", "--scratch", str(tmp_path / "scratch")], execute=site)
    assert code == 0
    assert not any(a[0] in ("sbatch", "srun") for a in site.calls)
    assert not (tmp_path / "scratch").exists()
    out = capsys.readouterr().out
    assert "would run" in out and "sbatch" in out and "nothing was submitted" in out


def test_qualifier_uses_shared_output_root_and_preserves_explicit_scratch(tmp_path, monkeypatch):
    shared = tmp_path / "jwst_output"
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(shared))
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--dry-run"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path))
    assert qualifier.root.parent == shared / "test"
    args.scratch = str(tmp_path / "explicit")
    assert run_qualify.Qualifier(args, execute=FakeSite(tmp_path)).root.parent == tmp_path / "explicit"


def test_launcher_level_3_end_to_end_with_a_fake_site(tmp_path, short_recipe, monkeypatch):
    # The baseline for this run is the fake site's own output, so every flight is byte-identical.
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    (tmp_path / "baseline.json").write_text(json.dumps(pointer))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 1, "\n".join(logs)   # the valve smoke cannot pass on a fake flight (no thruster model, no ledger)
    status_path = next((tmp_path / "scratch").glob("*/reports/latest.json"))
    status = json.loads(status_path.read_text())
    root = status_path.parent.parent
    assert all((root / name).is_dir() for name in ("reports", "runs", "logs", "tmp"))
    assert (root / "runs/jwst-050/telemetry.csv").is_file()
    assert (root / "logs/tests.log").is_file()
    assert (root / "tmp/flight.sbatch").is_file()
    assert not (root / "tests.log").exists()
    assert status["levels"]["tests"]["state"] == "green" and status["levels"]["tests"]["passed"] == 1858
    assert status["levels"]["cli"]["state"] == "green" and len(status["levels"]["cli"]["checks"]) == 3
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 9 and all(r["judgement"]["green"] and r["judgement"]["byte_identical"] for r in flights.values())
    smokes = status["levels"]["smokes"]["runs"]
    assert smokes["smoke-cw"]["judgement"]["green"] and smokes["smoke-delays"]["judgement"]["green"]
    assert not smokes["smoke-segment"]["judgement"]["green"] and smokes["smoke-roman"]["judgement"]["green"] and smokes["smoke-u2"]["judgement"]["green"], smokes
    assert smokes["smoke-close-up"]["judgement"]["green"] and smokes["smoke-jwst_eval"]["judgement"]["green"], smokes["smoke-jwst_eval"]
    assert not smokes["smoke-valves"]["judgement"]["green"]
    assert status["verdict"] == "RED" and any("smoke-valves" in r for r in status["reasons"])
    assert site.plan_checks == 2
    published = tmp_path / "team" / "abc1234"
    assert (published / "latest.json").is_file() and (published / "jwst-050" / "episodes.csv").is_file()
    assert not (published / "jwst-050" / "telemetry.csv").exists()   # telemetry stays in scratch
    # The capture smoke flew through the fake CLI, exported both options and validated them; its record is published.
    smoke = status["levels"]["capture"]
    assert smoke["state"] == "green" and smoke["run_id"].startswith("fake_capture_") and smoke["archive"]["optionA"]["pairs"] == 40, smoke.get("judgement")
    assert set(smoke["validators"]) == {"A", "B", "U2"} and (published / "smoke-capture" / "capture.json").is_file()
    assert "**Capture smoke:** green" in (root / "reports/summary.md").read_text()
    assert not any("capture smoke" in r for r in status["reasons"])


def test_publish_failure_keeps_the_verdict_in_scratch(tmp_path, short_recipe, monkeypatch):
    (tmp_path / "team").write_text("not a directory")   # the team folder refuses writes (a full pool does the same)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "1", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    assert status["verdict"] == "GREEN" and "publish_error" in status and "published" not in status
    assert any("publish failed" in line for line in logs)


def test_fly_holds_at_most_the_window_of_unfinished_submissions(tmp_path, short_recipe, monkeypatch):
    # QOS `normal` allows 24 submitted jobs per member: the full gate must be fed through a window, not queued whole.
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--level", "3", "--full",
                                                  "--scratch", str(tmp_path / "scratch"), "--poll", "0", "--window", "3"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path), sleep=lambda _: None, log=lambda _: None)
    qualifier.root.mkdir(parents=True)
    submitted, widest = [], []
    monkeypatch.setattr(qualifier, "submit", lambda argv, env=None: submitted.append(env["SEED"]) or f"j{len(submitted)}")
    def wait(job_ids, *, timeout_s, until_any=False):
        widest.append(len(job_ids)); assert until_any
        return {job_ids[0]: {"state": "COMPLETED"}}                 # the oldest unfinished flight lands
    monkeypatch.setattr(qualifier, "wait", wait)
    flights = recipe.gate_flights("jwst")[:10]
    jobs = qualifier.fly(flights, partition="batch", time_limit="01:00:00", window=3)
    assert len(jobs) == 10 and submitted == [str(f.seed) for f in flights] and max(widest) == 3 and len(widest) == 7
    monkeypatch.setattr(qualifier, "wait", lambda job_ids, **kw: {j: {"state": "RUNNING"} for j in job_ids})
    with pytest.raises(RuntimeError, match="no flight finished"):
        qualifier.fly(flights, partition="batch", time_limit="01:00:00", window=3, timeout_s=1)


def test_startup_abort_signature():
    # The Isaac startup abort: SIGABRT (134) within a minute and no status.json; everything else is a real result.
    assert slurm.startup_abort({"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0})
    assert not slurm.startup_abort({"launcher_exit": 134, "state": "missing", "wall_s": 400, "vram_mib": 0})
    assert not slurm.startup_abort({"launcher_exit": 1, "state": "stopped", "wall_s": 6, "vram_mib": 0})     # a requeued flight
    assert not slurm.startup_abort({"launcher_exit": 0, "state": "completed", "wall_s": 92, "vram_mib": 666})
    assert not slurm.startup_abort(None) and not slurm.startup_abort({})


def test_refly_once_after_an_isaac_startup_abort(tmp_path, short_recipe, monkeypatch):
    args = run_qualify.build_parser().parse_args(["--tree", str(tmp_path), "--level", "3",
                                                  "--scratch", str(tmp_path / "scratch"), "--poll", "0"])
    qualifier = run_qualify.Qualifier(args, execute=FakeSite(tmp_path), sleep=lambda _: None, log=lambda _: None)
    qualifier.root.mkdir(parents=True)
    aborted, landed = recipe.gate_flights("jwst")[:2]
    for flight, measure in ((aborted, {"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0}),
                            (landed, {"launcher_exit": 0, "state": "completed", "wall_s": 92, "vram_mib": 666})):
        out = qualifier.output.runs / flight.directory
        out.mkdir(parents=True)
        (out / "qualify_measure.json").write_text(json.dumps(measure))
        (out / "worker.log").write_text("first attempt")
    flown, waited = [], []
    monkeypatch.setattr(qualifier, "fly", lambda flights, **kw: flown.append((list(flights), kw)) or {f.name: "j-retry" for f in flights})
    monkeypatch.setattr(qualifier, "wait", lambda job_ids, **kw: waited.append(list(job_ids)) or {})
    jobs = {aborted.name: "j1", landed.name: "j2"}
    new = qualifier.refly_startup_aborts([aborted, landed], jobs, partition="batch", time_limit="01:00:00",
                                         comments={"jwst": "gpu_plan:v1 ok"}, timeout_s=7)
    assert new == {aborted.name: "j-retry"} and jobs == {aborted.name: "j-retry", landed.name: "j2"}
    assert flown == [([aborted], {"partition": "batch", "time_limit": "01:00:00", "comments": {"jwst": "gpu_plan:v1 ok"}, "timeout_s": 7})]
    assert waited == [["j-retry"]]
    assert not (qualifier.output.runs / aborted.directory).exists()                       # the retry starts clean
    assert (qualifier.output.runs / landed.directory / "worker.log").is_file()
    assert qualifier.retries[aborted.name]["first_job"] == "j1" and qualifier.status["retries"] is qualifier.retries
    assert qualifier.retries[aborted.name]["first_measure"]["launcher_exit"] == 134
    # Never twice: the same signature after the retry is a real failure for the judge to report.
    (qualifier.output.runs / aborted.directory).mkdir(parents=True)
    (qualifier.output.runs / aborted.directory / "qualify_measure.json").write_text(json.dumps({"launcher_exit": 134, "state": "missing", "wall_s": 1}))
    assert qualifier.refly_startup_aborts([aborted], jobs, partition="batch", time_limit="01:00:00") == {} and len(flown) == 1


class AbortingSite(FakeSite):
    """The first attempt of one flight dies in the Isaac startup abort; its retry flies normally."""

    def __init__(self, repo, aborting="qualify-jwst-050"):
        super().__init__(repo)
        self.aborting, self.aborted = aborting, []

    def __call__(self, argv, **kwargs):
        if argv[0] == "sbatch" and f"--job-name={self.aborting}" in argv and not self.aborted:
            self.calls.append(argv)
            job = str(5000 + len(self.jobs)); self.jobs[job] = argv; self.aborted.append(job)
            out = Path(kwargs["env"]["OUT_DIR"]); out.mkdir(parents=True, exist_ok=True)
            (out / "qualify_measure.json").write_text(json.dumps({"launcher_exit": 134, "state": "missing", "wall_s": 1, "vram_mib": 0, "job_id": job}))
            return subprocess.CompletedProcess(argv, 0, f"{job}\n", "")
        return super().__call__(argv, **kwargs)


def test_level_3_re_flies_a_startup_aborted_measurement_flight_once(tmp_path, short_recipe, monkeypatch):
    probe = tmp_path / "probe"
    for f in recipe.level(3).flights:
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = AbortingSite(tmp_path)
    logs = []
    run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                     execute=site, sleep=lambda _: None, log=logs.append)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 9 and all(r["judgement"]["green"] and r["judgement"]["byte_identical"] for r in flights.values()), flights
    assert status["retries"] == {"jwst-050": flights["jwst-050"]["retry"]}
    assert status["retries"]["jwst-050"]["first_job"] == site.aborted[0] and flights["jwst-050"]["job_id"] != site.aborted[0]
    assert status["retries"]["jwst-050"]["first_measure"]["launcher_exit"] == 134
    assert flights["jwst-050"]["measure"]["state"] == "completed" and site.plan_checks == 2   # the retry's wall wrote the plan
    assert any("re-flying once after an Isaac startup abort: jwst-050" in line for line in logs)
    summary = next((tmp_path / "scratch").glob("*/reports/summary.md")).read_text()
    assert f"Re-flown once after an Isaac startup abort (launcher exit 134 before the first step): jwst-050 (first job {site.aborted[0]})" in summary


def test_level_3_carries_the_capture_smoke():
    assert recipe.level(3).capture is recipe.CAPTURE_SMOKE and recipe.level(2).capture is None and recipe.level(1).capture is None
    assert recipe.CAPTURE_SMOKE.pairs == 40 and recipe.CAPTURE_SMOKE.option == "both" and recipe.CAPTURE_SMOKE.u2_handoff
    argv = capture.cli_argv(recipe.CAPTURE_SMOKE, Path("/out"))
    assert argv[-2:] == ["--output", "/out"] and "--wait" in argv and "capture.cadence_steps=10" in argv
    assert argv[argv.index("--mode") + 1] == "webrtc" and argv[argv.index("--max-steps") + 1] == "400"


def test_capture_smoke_reads_the_archive_and_judges_pairs_validators_and_growth(tmp_path):
    site, smoke = FakeSite(tmp_path), recipe.CAPTURE_SMOKE
    root = tmp_path / "smoke"
    run_id = capture.run_id_from_output(site(capture.cli_argv(smoke, root)).stdout)
    assert run_id == "fake_capture_0" and capture.run_id_from_output("not json\n{\"kind\": \"flight\"}\n") is None
    paths = capture.layout(root, run_id, smoke)
    archive = capture.read_archive(paths["optionA"])
    assert archive["pairs"] == 40 and archive["status"] == "completed" and archive["last_step"] == 390
    assert archive["timing"]["render_mean_s"] == 6.5 and archive["timing"]["remainder_first_s"] == archive["timing"]["remainder_last_s"] == 1.5
    assert 80_000 < archive["manifest_bytes"] < 90_000 and capture.MANIFEST_BYTES_PER_PAIR * 40 > archive["manifest_bytes"]
    assert capture.read_archive(tmp_path / "nowhere") == {"present": False, "pairs": 0, "status": None, "timing": {}}
    assert capture.counts("...\nPASS=12 FAIL=0 SKIP=1\n") == {"pass": 12, "fail": 0, "skip": 1} and capture.counts("nothing") is None
    record = capture.run(smoke, tmp_path / "run1", tmp_path, execute=site, log_dir=tmp_path / "logs")
    assert capture.judge(record, smoke) == {"green": True, "incomplete": False, "reasons": []}
    assert set(record["validators"]) == {"A", "B", "U2"} and record["exports"]["A"]["exit"] == 0 and "--u2-package" in site.exports[0]
    assert (tmp_path / "logs" / "smoke-capture.log").is_file() and record["flight"] == {"state": "completed", "steps": "400", "error": ""}
    # The CLI runs as from a login shell: the driver's own Slurm allocation must not be offered to it.
    assert site.cli_environment is not None and not any(key.startswith("SLURM_") for key in site.cli_environment)
    assert capture.cli_environment({"SLURM_JOB_ID": "7", "SLURM_JOB_PARTITION": "interactive", "PATH": "/bin"}) == {"PATH": "/bin"}
    # A failed check in a shipped validator is red; an archive manifest that grows with every pair is red; a flight that never
    # started is incomplete.
    site.validator_failures = 2
    red = capture.judge(capture.run(smoke, tmp_path / "run2", tmp_path, execute=site, log_dir=tmp_path / "logs"), smoke)
    assert not red["green"] and not red["incomplete"] and any("validator A: 2 failed" in r for r in red["reasons"])
    site.validator_failures, site.manifest_bloat = 0, True
    grown = capture.judge(capture.run(smoke, tmp_path / "run3", tmp_path, execute=site, log_dir=tmp_path / "logs"), smoke)
    assert not grown["green"] and any("manifest.json is 200 KB per pair" in r for r in grown["reasons"]), grown
    assert capture.judge({"run_id": None, "cli_exit": 2}, smoke) == {"green": False, "incomplete": True, "reasons": ["the CLI started no flight (exit 2)"]}
    assert capture.judge({"run_id": "x", "flight": {"state": "running"}}, smoke)["incomplete"]
    assert not capture.judge({"run_id": "x", "flight": {"state": "failed", "error": "boom"}}, smoke)["incomplete"]


def test_campaign_flights_follow_the_gate_seeds_with_the_capability_on():
    valves = recipe.CAMPAIGNS["valves"]
    flights = valves.flights()
    assert len(flights) == 100 and {f.scene for f in flights} == {"jwst"}
    assert all(f.extra_args == ("--published-thrusters",) and not f.compare_with_baseline for f in flights)
    assert [f.seed for f in flights if f.abort] == [s for s in recipe.GATE_SEEDS if recipe.abort_injected(s)]
    assert "regions" not in recipe.CAMPAIGNS  # Historical two-region results remain readable, not runnable.
    assert recipe.CAMPAIGNS["roman"].flights()[0].scene == "roman"
    assert sorted(recipe.CAMPAIGNS) == ["all-constraints-with-valves", "close-up", "coasting", "cw", "delays", "propellant-saver", "roman",
                                        *sorted(f"segment-{r}" for r in ("all", *recipe.SEGMENT_REGIONS)), "valves"]
    assert recipe.CAMPAIGNS["propellant-saver"].reference.endswith("7215016_campaign-valves") and recipe.CAMPAIGNS["coasting"].reference is None
    for name, campaign in recipe.CAMPAIGNS.items():
        assert all(" " not in token for token in campaign.extra_args), name   # the wrapper splits EXTRA_ARGS on spaces


def test_segment_campaigns_cover_every_family_and_mirror_the_planner():
    from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
    assert recipe.SEGMENT_REGIONS == tuple(SEGMENT_REGIONS)
    names = [n for n in recipe.CAMPAIGNS if n.startswith("segment-")]
    assert names == ["segment-all", *(f"segment-{r}" for r in SEGMENT_REGIONS)]
    everything = recipe.CAMPAIGNS["segment-all"].flights()
    assert len(everything) == 100 and everything[0].extra_args == recipe.SEGMENT_ARGS and not everything[0].compare_with_baseline
    mirror = recipe.CAMPAIGNS["segment-mirror"]
    assert mirror.extra_args == (*recipe.SEGMENT_ARGS, "--segment-regions", "mirror") and mirror.scenes == ("jwst",)
    assert all(" " not in token for c in recipe.CAMPAIGNS.values() for token in c.extra_args)


def test_regional_metrics_reach_the_campaign_table_only_when_recorded(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-050", seed=50)
    _patch_episode(run_dir / "episodes.csv", inspection_mode="segment_total_nbv", inspection_task_count="1", completed_task_count="1", region_visit_count="2",
                   completed_region_visit_count="2", region_visit_coverage="0.96", mirror_sample_coverage="0.97")
    metrics = runs.campaign_metrics(runs.read_run(run_dir))
    assert metrics["completed_region_visit_count"] == 2.0 and metrics["mirror_sample_coverage"] == 0.97
    plain = runs.campaign_metrics(runs.read_run(fly(tmp_path / "jwst-051", seed=51)))
    assert all(math.isnan(plain[key]) for key in ("region_visit_coverage", "mirror_sample_coverage", "completed_task_count"))
    comparison = report.campaign_comparison({"jwst-050": metrics}, {"jwst-050": plain})
    rows = {row["key"]: row for row in comparison}
    assert rows["completed_region_visit_count"]["campaign_n"] == 1 and rows["completed_region_visit_count"]["reference_n"] == 0
    status = {"identity": {"head": "abc1234", "tree": "/t"}, "branch": "b", "verdict": "MEASURED", "reasons": [],
              "campaign": {"name": "segment-mirror", "scenes": ["jwst"], "extra_args": list(recipe.SEGMENT_ARGS), "survey_mode": "directional",
                           "note": "n", "reference": "/ref", "reference_count": 1, "comparison": comparison},
              "levels": {"flights": {"state": "red", "runs": {}}}, "baseline": {"tag": "t"}}
    text = report.render_campaign(status)
    assert "| mirror sample coverage |" in text and "| regional visits completed |" in text
    assert "| sunshield sample coverage |" not in text          # no flight recorded it: the row is hidden
    assert "| coverage |" in text




@pytest.mark.parametrize("reference_source", ["explicit", "campaign", "baseline"])
@pytest.mark.parametrize("structured_reference", [False, True])
def test_campaign_measures_a_capability_against_the_reference_runs(
        tmp_path, short_recipe, monkeypatch, reference_source, structured_reference):
    monkeypatch.setattr(recipe, "GATE_SEEDS", tuple(range(50, 56)))        # six seeds: 50 nominal ... 54 abort
    reference = tmp_path / "reference"
    # Exercise the merged precedence: explicit CLI > campaign reference > baseline reference.
    campaign_reference = str(reference if reference_source == "campaign" else tmp_path / "unused_campaign")
    if reference_source == "baseline":
        campaign_reference = None
    monkeypatch.setitem(recipe.CAMPAIGNS, "valves", replace(recipe.CAMPAIGNS["valves"], reference=campaign_reference))
    monkeypatch.setattr(run_qualify, "reference_runs", lambda _: str(
        reference if reference_source == "baseline" else tmp_path / "unused_baseline"))
    for f in recipe.CAMPAIGNS["valves"].flights():
        fly((reference / "runs" if structured_reference else reference) / f.name, seed=f.seed, abort=f.abort)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    reference_args = ["--reference", str(reference)] if reference_source == "explicit" else []
    code = run_qualify.main(["--tree", str(tmp_path), "--campaign", "valves", *reference_args,
                             "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    assert status["verdict"] == "MEASURED" and status["campaign"]["name"] == "valves" and status["campaign"]["reference_count"] == 6
    assert Path(status["campaign"]["reference"]) == reference
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 6 and all("metrics" in r and r["judgement"]["byte_identical"] is None for r in flights.values())
    rows = {row["key"]: row for row in status["campaign"]["comparison"]}
    assert rows["final_coverage"]["pairs"] == 6 and rows["final_coverage"]["campaign_n"] == 6
    assert abs(rows["final_coverage"]["difference"]) < 1e-9             # the fake site flies the reference's own output
    assert rows["abort_success"]["pairs"] == 1 and rows["propellant_used_kg"]["campaign_n"] == 0   # no ledger on a fake flight
    summary = (tmp_path / "team" / "abc1234_campaign-valves" / "summary.md").read_text()
    assert "# Campaign `valves`" in summary and "| coverage |" in summary and "MEASURED" in summary
    assert site.plan_checks == 1                                          # one scene, one plan


def test_campaign_report_without_reference_runs_keeps_the_campaign_numbers():
    status = {"identity": {"head": "abc1234", "tree": "/t"}, "branch": "b", "verdict": "MEASURED", "reasons": [],
              "campaign": {"name": "roman", "scenes": ["roman"], "extra_args": [], "survey_mode": "directional", "note": "n",
                           "reference": "/missing", "reference_count": 0, "comparison": []},
              "levels": {"flights": {"state": "green", "runs": {"roman-050": {"summary": {"state": "completed", "steps": 8000},
                                                                               "judgement": {"green": True, "reasons": []}}}}},
              "baseline": {"tag": "t"}}
    text = report.render_campaign(status)
    assert "No reference runs were readable" in text and "| roman-050 |" in text
    assert report.verdict(status) == ("MEASURED", [])
    status["levels"]["flights"]["runs"]["roman-050"]["summary"]["state"] = "running"
    assert report.verdict(status)[0] == "INCOMPLETE"


def test_u2_export_flights_are_the_gate_flights_with_the_export_on():
    flights = recipe.u2_export_flights("jwst")
    assert len(flights) == 100 and all(f.extra_args == ("--u2-handoff",) and f.compare_with_baseline for f in flights)
    assert [f.seed for f in flights if f.abort] == [s for s in recipe.GATE_SEEDS if recipe.abort_injected(s)]
    assert not recipe.u2_export_flights("roman")[0].compare_with_baseline   # the baseline has no Roman runs


def test_gate_flight_with_the_export_on_needs_a_valid_package(tmp_path, short_recipe):
    run_dir = fly(tmp_path / "jwst-051", seed=51)
    flight = replace(recipe.u2_export_flights("jwst")[1], compare_with_baseline=False)
    judgement = runs.judge_flight(runs.read_run(run_dir), flight, None)
    assert not judgement["green"] and any("u2_handoff.path missing" in r for r in judgement["reasons"])


def test_u2_export_assembles_the_group2_dataset(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "GATE_SEEDS", (50, 51, 54))                  # the measurement seed, one nominal, one abort
    probe = tmp_path / "probe"
    for f in recipe.u2_export_flights("jwst"):
        fly(probe / f.name, seed=f.seed, abort=f.abort)
    pointer = build_pointer(probe, tag="t", main="abc1234", evidence=str(probe))
    monkeypatch.setattr(run_qualify, "load_baseline", lambda: pointer)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    # The qualified tree carries the pinned inspector profile and the runtime asset manifest; the shared assets are faked.
    for rel in ("interface/group1/group1_scene/inspector_profile.json", "interface/runtime_assets.json"):
        target = tmp_path / "autonomous/src/jwst_code" / rel; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(run_qualify.PROJECT_ROOT / rel, target)
    manifest = json.loads((run_qualify.PROJECT_ROOT / "interface/runtime_assets.json").read_text())
    shared = tmp_path / "shared"
    for name in u2_dataset.SCENE_INPUTS["jwst"]:
        path = shared / manifest["entries"][name][len(u2_dataset.SNAPSHOT_PREFIX):]; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    monkeypatch.setattr(u2_dataset, "SHARED_ASSETS", shared)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--u2-export", "jwst", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/reports/latest.json")).read_text())
    export = status["u2_export"]
    assert status["verdict"] == "GREEN" and not export["problems"], status["reasons"]
    assert (export["flights_included"], export["nominal"], export["abort"]) == (3, 2, 1) and export["inputs_hashed"] == 4
    assert all(r["judgement"]["byte_identical"] for r in status["levels"]["flights"]["runs"].values())
    dataset = Path(export["dataset"])
    rows = list(csv.DictReader((dataset / "index.csv").open()))
    assert [r["name"] for r in rows] == ["jwst-050", "jwst-051", "jwst-054"] and [r["abort_injected"] for r in rows] == ["False", "False", "True"]
    assert rows[0]["u2_validation"] == "PASS=1 FAIL=0 SKIP=0" and rows[0]["byte_identical"] == "True"
    assert (dataset / "flights/jwst-054/truth_state.csv").is_file() and (dataset / "flights/jwst-054/episode.json").is_file()
    assert json.loads((dataset / "contract.json").read_text())["package_schema"] == "group3-u2-native-package-v2"
    camera = json.loads((dataset / "camera.json").read_text())
    assert [round(x, 9) for x in camera["boresight_body"]] == [-1.0, 0.0, 0.0] and [round(x, 9) for x in camera["up_body"]] == [0.0, 0.0, 1.0]
    assert [round(x, 4) for x in camera["position_body_m"]] == [-0.2745, -0.312, 0.025]
    assert camera["resolution_pixels"] == [2464, 2056] and camera["intrinsics_pixels"][0][0] > 4600
    reproduce = json.loads((dataset / "REPRODUCE.json").read_text())
    assert reproduce["schema"] == "jwst-asset-reproduce-v1" and reproduce["run_record"] == "slurm:4242"
    assert reproduce["entry_point"].endswith("--u2-export jwst") and reproduce["environment"] == "/data/shared/env/IsaacLab/env_isaaclab"
    assert len(reproduce["inputs"]) == 4 and all(len(i["sha256"]) == 64 for i in reproduce["inputs"])
    card = (dataset / "README.md").read_text()
    assert "2 nominal and 1 with one abort" in card and "camera.json" in card and "/data/scratch" not in card
    summary = (tmp_path / "team" / "abc1234_u2-export-jwst" / "summary.md").read_text()
    assert "# U2 export `jwst`" in summary and "**Group 2 dataset:**" in summary and "3 flights (2 nominal, 1 with the injected abort)" in summary
    assert not (tmp_path / "team" / "abc1234_u2-export-jwst" / "dataset").exists()   # the dataset stays in scratch for the publisher
    # A private path anywhere in the dataset is a problem the verdict reports: the publisher would refuse it.
    # On the workstation this test's own temp folder (and so the fake shared root the record cites) sits under
    # /data/scratch, so the scan is always asked with the shared root allowed, as the tool asks it.
    (dataset / "flights/jwst-051/events.csv").write_text("episode_id,detail\n1,/data/scratch/someone/run\n")
    assert u2_dataset.private_path_hits(dataset, allowed=(str(shared),)) == {"flights/jwst-051/events.csv": 1}
    # Inputs cited under the shared assets root are permitted even when that root itself lives under a scratch path,
    # while any other scratch or home path still counts.
    (dataset / "flights/jwst-051/events.csv").write_text(
        "episode_id,detail\n1,/data/scratch/u/shared/assets/scene.usda\n2,/data/scratch/u/other/run\n3,/home/u/x\n")
    hits = u2_dataset.private_path_hits(dataset, allowed=("/data/scratch/u/shared/assets", str(shared)))
    assert hits == {"flights/jwst-051/events.csv": 2}
    assert u2_dataset.private_path_hits(dataset)["flights/jwst-051/events.csv"] == 3
    status["u2_export"]["problems"] = ["private paths in 1 file(s): flights/jwst-051/events.csv"]
    assert report.verdict(status) == ("RED", ["u2 export: private paths in 1 file(s): flights/jwst-051/events.csv"])


def test_launcher_refuses_a_dirty_tree_unless_allowed(tmp_path):
    def execute(argv, **kwargs):
        if argv[0] == "git" and argv[3] == "status":
            return subprocess.CompletedProcess(argv, 0, " M file.py\n", "")
        return subprocess.CompletedProcess(argv, 0, "abc1234\n", "")
    logs = []
    assert run_qualify.main(["--tree", str(tmp_path), "--level", "1", "--dry-run", "--scratch", str(tmp_path)], execute=execute, log=logs.append) == 2
    assert any("uncommitted" in line for line in logs)


def test_pytest_tail_parser():
    assert run_qualify.parse_pytest_tail("....\n1858 passed, 13 warnings in 141.99s (0:02:21)\n") == (1858, 0)
    assert run_qualify.parse_pytest_tail("3 failed, 1855 passed, 13 warnings in 142.69s\n") == (1855, 3)
    assert run_qualify.parse_pytest_tail("no summary here") == (None, None)
