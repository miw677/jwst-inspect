"""The qualification tool without Slurm or Isaac: recipe, baseline pointer, judgement, plans, status, launcher."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.recorder import FlightRunRecorder
from launchers import run_qualify
from qualify import recipe, report, runs, slurm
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
    assert [f.name for f in three.smokes] == ["smoke-valves", "smoke-delays", "smoke-cw", "smoke-regions", "smoke-roman", "smoke-u2", "smoke-close-up"]
    assert all(f.scene in recipe.GATE_SCENES for f in three.flights) and recipe.SMOKES[4].scene == "roman"
    assert recipe.SMOKES[3].survey_mode == "regions" and three.flights[0].survey_mode == "directional"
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
    assert baseline["baseline"]["tag"] == "baseline-2026-10-06"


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
    monkeypatch.setattr(recipe, "CLOSE_UP_EXTRA_STEPS", 0)     # fake flights record STEPS whatever the budget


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
    # regions: the manifest must say regions; roman: the scene mode; u2: a package where the manifest points.
    run_dir = fly(tmp_path / "smoke-regions", seed=50)   # the recorder's own default is regions
    assert runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[3])["green"]
    manifest = json.loads((run_dir / "manifest.json").read_text()); manifest["mission"]["survey_mode"] = "directional"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert "survey_mode" in " ".join(runs.judge_smoke(runs.read_run(run_dir), recipe.SMOKES[3])["reasons"])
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
    _patch_episode(run_dir / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True", return_to_inspect_count="1")
    assert runs.judge_smoke(runs.read_run(run_dir), close_up)["green"]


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
    assert env_r["SURVEY_MODE"] == "regions" and env_r["GROUP1_SCENE_MODE"] == "jwst"
    _, env_roman = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[4], tmp_path / "ro", log_path=tmp_path / "l.log",
                                    partition="interactive", time_limit="01:00:00")
    assert env_roman["GROUP1_SCENE_MODE"] == "roman" and env_roman["SCENE_SOURCE"] == "group1"
    assert "U2_HANDOFF_ROOT" not in env and "U2_HANDOFF_ROOT" not in env_roman
    _, env_u2 = slurm.flight_job(wrapper, tmp_path, recipe.SMOKES[5], tmp_path / "u2", log_path=tmp_path / "l.log",
                                 partition="interactive", time_limit="01:00:00")
    assert env_u2["U2_HANDOFF_ROOT"] == str(tmp_path / "u2" / "u2_handoff") and env_u2["EXTRA_ARGS"] == "--u2-handoff"
    assert env["CONTINUOUS"] == "0" and env["MAX_STEPS"] == str(recipe.MAX_STEPS) and "--comment" not in " ".join(argv)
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
    assert (tmp_path / "out2" / "args.txt").read_text().splitlines() == ["--set", 'survey_mode="regions"']
    measure = json.loads((tmp_path / "out" / "qualify_measure.json").read_text())
    assert measure["state"] == "completed" and measure["launcher_exit"] == 0


def test_plan_names_its_sources_and_refuses_unmeasured_numbers(tmp_path):
    plan = slurm.write_plan(tmp_path / "plan.json", scene="jwst", wall_s=92, vram_mib=666, source_job="11509")
    assert plan["gres_shards"] == slurm.GPU_SLICES and plan["expected_wall_s"]["value"] == 112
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
    assert check_answer("dry-run-scripted-headless", {"config": {"schema": "jwst-run-config-v8", "controller": "scripted"}}) is None
    assert check_answer("dry-run-scripted-headless", {"config": {"schema": "jwst-run-config-v7"}})
    assert check_answer("list", []) is None and check_answer("list", {})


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
                    answer = '{"kind": "flight", "config": {"schema": "jwst-run-config-v8", "controller": "scripted"}}'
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
                    _patch_episode(out / "episodes.csv", hover_completed_count="1", abort_completed_count="1", abort_success="True", return_to_inspect_count="1")
                if "--observation-delay-steps" in extra:
                    manifest["mission"]["observation_delay_steps"] = int(extra[extra.index("--observation-delay-steps") + 1])
                    manifest["mission"]["command_delay_steps"] = int(extra[extra.index("--command-delay-steps") + 1])
                manifest["mission"]["survey_mode"] = env.get("SURVEY_MODE", "directional")
                if not isinstance(manifest.get("config"), dict):   # the bare recorder writes "config": null
                    manifest["config"] = {}
                manifest["config"].setdefault("scripted", {n: 0.0 for n in runs.SCRIPTED_FIELDS})
                manifest.setdefault("scene", {})["group1_scene_mode"] = env.get("GROUP1_SCENE_MODE")
                if "--u2-handoff" in extra:
                    package = Path(env["U2_HANDOFF_ROOT"]); (package / "tools").mkdir(parents=True, exist_ok=True)
                    (package / "manifest.json").write_text("{}")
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
        raise AssertionError(f"unexpected command {argv}")


def test_launcher_dry_run_submits_nothing(tmp_path, capsys):
    site = FakeSite(tmp_path)
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "3", "--dry-run", "--scratch", str(tmp_path / "scratch")], execute=site)
    assert code == 0
    assert not any(a[0] in ("sbatch", "srun") for a in site.calls)
    out = capsys.readouterr().out
    assert "would run" in out and "sbatch" in out and "nothing was submitted" in out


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
    status_path = next((tmp_path / "scratch").glob("*/latest.json"))
    status = json.loads(status_path.read_text())
    assert status["levels"]["tests"]["state"] == "green" and status["levels"]["tests"]["passed"] == 1858
    assert status["levels"]["cli"]["state"] == "green" and len(status["levels"]["cli"]["checks"]) == 3
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 9 and all(r["judgement"]["green"] and r["judgement"]["byte_identical"] for r in flights.values())
    smokes = status["levels"]["smokes"]["runs"]
    assert smokes["smoke-cw"]["judgement"]["green"] and smokes["smoke-delays"]["judgement"]["green"]
    assert smokes["smoke-regions"]["judgement"]["green"] and smokes["smoke-roman"]["judgement"]["green"] and smokes["smoke-u2"]["judgement"]["green"], smokes
    assert smokes["smoke-close-up"]["judgement"]["green"]
    assert not smokes["smoke-valves"]["judgement"]["green"]
    assert status["verdict"] == "RED" and any("smoke-valves" in r for r in status["reasons"])
    assert site.plan_checks == 2
    published = tmp_path / "team" / "abc1234"
    assert (published / "latest.json").is_file() and (published / "jwst-050" / "episodes.csv").is_file()
    assert not (published / "jwst-050" / "telemetry.csv").exists()   # telemetry stays in scratch


def test_publish_failure_keeps_the_verdict_in_scratch(tmp_path, short_recipe, monkeypatch):
    (tmp_path / "team").write_text("not a directory")   # the team folder refuses writes (a full pool does the same)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--level", "1", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/latest.json")).read_text())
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


def test_campaign_flights_follow_the_gate_seeds_with_the_capability_on():
    cw = recipe.CAMPAIGNS["cw"]
    flights = cw.flights()
    assert len(flights) == 100 and {f.scene for f in flights} == {"jwst"}
    assert all(f.extra_args == ("--relative-motion", "cw", "--cw-orbit-period-s", "5554") and not f.compare_with_baseline
               for f in flights)
    assert [f.seed for f in flights if f.abort] == [s for s in recipe.GATE_SEEDS if recipe.abort_injected(s)]
    assert recipe.CAMPAIGNS["regions"].flights()[0].survey_mode == "regions" and len(recipe.CAMPAIGNS["regions"].flights()) == 200
    assert recipe.CAMPAIGNS["roman"].flights()[0].scene == "roman"
    assert sorted(recipe.CAMPAIGNS) == ["all-features", "close-up", "cw", "delays", "regions", "roman"]
    assert recipe.CAMPAIGNS["all-features"].gate and not any(c.gate for n, c in recipe.CAMPAIGNS.items() if n != "all-features")
    assert recipe.CAMPAIGNS["all-features"].survey_mode == "regions" and "--close-up-at-step" in recipe.CAMPAIGNS["all-features"].extra_args
    assert recipe.CAMPAIGNS["close-up"].reference is None
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser
    for name, campaign in recipe.CAMPAIGNS.items():
        assert all(" " not in token for token in campaign.extra_args), name   # the wrapper splits EXTRA_ARGS on spaces
        # Every campaign must still launch (no removed setting) and fly the ideal 8 N vehicle (no valve model).
        apply_to_args(build_parser().parse_args(list(campaign.extra_args)))
        assert "--published-thrusters" not in campaign.extra_args, name


def test_campaign_measures_a_capability_against_the_reference_runs(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "GATE_SEEDS", tuple(range(50, 56)))        # six seeds: 50 nominal ... 54 abort
    reference = tmp_path / "reference"
    for f in recipe.CAMPAIGNS["cw"].flights():
        fly(reference / f.name, seed=f.seed, abort=f.abort)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--campaign", "cw", "--reference", str(reference),
                             "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/latest.json")).read_text())
    assert status["verdict"] == "MEASURED" and status["campaign"]["name"] == "cw" and status["campaign"]["reference_count"] == 6
    flights = status["levels"]["flights"]["runs"]
    assert len(flights) == 6 and all("metrics" in r and r["judgement"]["byte_identical"] is None for r in flights.values())
    rows = {row["key"]: row for row in status["campaign"]["comparison"]}
    assert rows["final_coverage"]["pairs"] == 6 and rows["final_coverage"]["campaign_n"] == 6
    assert abs(rows["final_coverage"]["difference"]) < 1e-9             # the fake site flies the reference's own output
    assert rows["abort_success"]["pairs"] == 1 and rows["propellant_used_kg"]["campaign_n"] == 0   # no ledger on a fake flight
    summary = (tmp_path / "team" / "abc1234_campaign-cw" / "summary.md").read_text()
    assert "# Campaign `cw`" in summary and "| coverage |" in summary and "MEASURED" in summary
    assert site.plan_checks == 1                                          # one scene, one plan


def test_a_gate_campaign_is_judged_on_the_gate_over_all_its_episodes(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "GATE_SEEDS", tuple(range(50, 56)))        # six seeds: 50 nominal ... 54 abort
    monkeypatch.setattr(recipe, "GATE_EPISODES", 6)
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--campaign", "all-features", "--reference", str(tmp_path / "none"),
                             "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    status = json.loads(next((tmp_path / "scratch").glob("*/latest.json")).read_text())
    assert code == 0 and status["verdict"] == "GREEN", "\n".join(logs)
    block = status["campaign"]["gate"]["scenes"]["jwst"]
    assert block["gate_green"] and block["episodes"] == 6 and block["abort_episode_count"] == 1
    assert any("gate over the campaign, jwst: GREEN (6 episodes" in line for line in logs)
    summary = (tmp_path / "team" / "abc1234_campaign-all-features" / "summary.md").read_text()
    assert "**Gate over the campaign, jwst: GREEN**" in summary
    # Too few episodes for the bar, and a close-up flight that never went back to inspecting, each turn it RED.
    root = Path(status["output_root"])
    flights = recipe.CAMPAIGNS["all-features"].flights()
    monkeypatch.setattr(recipe, "GATE_EPISODES", 7)
    assert "episode_count" in " ".join(runs.judge_campaign_gate(root, flights)["reasons"])
    monkeypatch.setattr(recipe, "GATE_EPISODES", 6)
    _patch_episode(root / "jwst-050" / "episodes.csv", return_to_inspect_count="0")
    judged = runs.judge_campaign_gate(root, flights)
    assert not judged["green"] and "jwst-050: the close-up flight never returned" in " ".join(judged["reasons"])
    assert report.verdict({**status, "campaign": {**status["campaign"], "gate": judged}})[0] == "RED"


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


# =============================================================================
# THE VARIATION MATRIX
# =============================================================================
LEDGER_HEADER = ("episode_id,seed,steps,propellant_model,wet_mass_kg,specific_impulse_s,propellant_initial_kg,"
                 "thruster_impulse_ns,propellant_used_kg,propellant_remaining_kg,delta_v_used_mps,propellant_exhausted,partial\n")


def _with_valves(run_dir: Path, used_kg: float, *, steps: int = STEPS, delta_v: float = 0.05) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["mission"]["thruster_model"] = {"names": ["v1"]}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    (run_dir / "propellant_ledger.csv").write_text(
        LEDGER_HEADER + f"1,50,{steps},valves,162.1,60.0,2.0,10.0,{used_kg},{2.0 - used_kg},{delta_v},False,False\n")


def _ideal_ledger(run_dir: Path, delta_v: float, *, steps: int = STEPS) -> None:
    """The ledger an ideal-actuation flight writes: delta-v and impulse, no propellant."""
    (run_dir / "propellant_ledger.csv").write_text(LEDGER_HEADER + f"1,50,{steps},ideal,162.1,,,10.0,,,{delta_v},False,False\n")


def test_matrix_covers_every_combination_on_both_seeds_on_the_ideal_vehicle():
    from itertools import combinations

    flights = recipe.matrix_flights()
    names = [x.name for x in recipe.MATRIX_FEATURES]
    assert len(flights) == 2 ** len(names) * len(recipe.MATRIX_SEEDS) == 64 and len({f.name for f in flights}) == len(flights)
    assert {f.features for f in flights} == {c for size in range(len(names) + 1) for c in combinations(names, size)}
    assert all(f.scene == recipe.MATRIX_SCENE and not f.compare_with_baseline for f in flights)
    # The ideal 8 N vehicle only (2026-10-16): no flight carries the valve model or a removed saver. Every flight flies
    # the gate's budget, except a nominal flight with a close-up, which adds the close-up's measured excursion
    # (decided 2026-10-16: it comes out of the inspection time); an abort-seed flight never starts its close-up.
    assert not {"valves", "saver"} & set(names)
    assert not any("--published-thrusters" in f.extra_args for f in flights)
    for f in flights:
        extra = recipe.CLOSE_UP_EXTRA_STEPS if "close_up" in f.features and not f.abort else 0
        assert f.steps == recipe.MAX_STEPS + extra, f.name
    assert all((f.survey_mode == "regions") == ("regions" in f.features) for f in flights)
    assert sum(f.abort for f in flights) == len(flights) // 2
    both = next(f for f in flights if f.features == ("cw", "close_up") and not f.abort)
    assert both.extra_args == ("--relative-motion", "cw", "--cw-orbit-period-s", "5554", "--close-up-at-step", "900")
    _, env = slurm.flight_job(Path("w"), Path("t"), both, Path("o"), log_path=Path("l"), partition="batch",
                              time_limit="01:00:00")
    assert env["MAX_STEPS"] == str(recipe.MAX_STEPS + recipe.CLOSE_UP_EXTRA_STEPS)
    for name in ("close-up", "all-features"):        # the campaigns follow the same rule
        assert {(f.abort, f.steps) for f in recipe.CAMPAIGNS[name].flights()} == {
            (False, recipe.MAX_STEPS + recipe.CLOSE_UP_EXTRA_STEPS), (True, recipe.MAX_STEPS)}
    assert {f.steps for f in recipe.CAMPAIGNS["cw"].flights()} == {recipe.MAX_STEPS}


def _matrix_run(root: Path, flight, *, events=None, leak=None, coverage_ok=True):
    """A real recorder output dressed as a matrix flight: records each feature on or off as requested."""
    run_dir = fly(root / flight.name, seed=flight.seed, abort=flight.abort, degraded=not coverage_ok)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    mission = manifest["mission"]
    mission.update(observation_delay_steps=2 if "delays" in flight.features else 0,
                   command_delay_steps=5 if "delays" in flight.features else 0,
                   relative_motion_model="cw" if "cw" in flight.features else "none",
                   close_up_trigger_step=900 if "close_up" in flight.features else -1,
                   survey_mode="regions" if "regions" in flight.features else "directional")
    scripted = {name: 0.0 for name in runs.SCRIPTED_FIELDS}
    if "feedforward" in flight.features:
        scripted.update(pointing_rate_feedforward=1.0)
    manifest["config"] = {"scripted": scripted}
    if leak:
        mission.update(leak)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    _ideal_ledger(run_dir, 0.05)
    marks = dict(events or {})
    if "close_up" in flight.features and not flight.abort and events is None:
        marks = {"close_up_started_event": 1, "close_up_completed_event": 1}
        _patch_episode(run_dir / "episodes.csv", hover_completed_count="1", abort_completed_count="1",
                       return_to_inspect_count="1")
    with (run_dir / "telemetry.jsonl").open("a", encoding="utf-8") as handle:
        for name, count in marks.items():
            for _ in range(count):
                handle.write(json.dumps({name: True}) + "\n")
    return run_dir


def test_matrix_judge_checks_each_feature_with_the_others_on(tmp_path, short_recipe):
    features = tuple(f for f in recipe.MATRIX_FEATURES if f.name in ("delays", "cw", "feedforward", "close_up"))
    flights = recipe.matrix_flights(features)
    for flight in flights:
        _matrix_run(tmp_path, flight)
    readings = {f.name: runs.read_run(tmp_path / f.name, step_events=True) for f in flights}
    judged = runs.judge_matrix(readings, flights)
    assert all(j["green"] for j in judged.values()), {k: v for k, v in judged.items() if not v["green"]}
    # A feedforward that worsens pointing, a feature leaking into a flight that did not ask for it, a close-up that
    # never completed, and a nominal flight below the coverage target are each named.
    pointing = next(f for f in flights if f.features == ("cw", "feedforward") and not f.abort)
    _patch_episode(_matrix_run(tmp_path / "bad", pointing) / "episodes.csv", p95_pointing_error_deg="90.0")   # the twin records 28.55
    leaked = next(f for f in flights if f.features == ("delays",) and not f.abort)
    _matrix_run(tmp_path / "bad", leaked, leak={"relative_motion_model": "cw"})
    close = next(f for f in flights if f.features == ("close_up",) and not f.abort)
    _matrix_run(tmp_path / "bad", close, events={"close_up_started_event": 1, "close_up_timeout_event": 1})
    plain = next(f for f in flights if f.features == () and not f.abort)
    _matrix_run(tmp_path / "bad", plain, coverage_ok=False)
    bad = {**readings, **{f.name: runs.read_run(tmp_path / "bad" / f.name, step_events=True)
                          for f in (pointing, leaked, close, plain)}}
    judged = runs.judge_matrix(bad, flights)
    assert "feedforward: pointing p95 90.000 deg is worse" in " ".join(judged[pointing.name]["reasons"])
    assert "cw off" in " ".join(judged[leaked.name]["reasons"])
    reasons = " ".join(judged[close.name]["reasons"])
    assert "close-up started 1 / completed 0" in reasons and "timed out" in reasons
    assert "coverage" in " ".join(judged[plain.name]["reasons"])
    assert sum(not j["green"] for j in judged.values()) == 4
    # A close-up that never went back to inspecting, an injected abort that did not complete, and the valve model
    # leaking into a matrix flight are named too.
    parked = next(f for f in flights if f.features == ("delays", "close_up") and not f.abort)
    _patch_episode(_matrix_run(tmp_path / "bad2", parked) / "episodes.csv", return_to_inspect_count="0")
    held = next(f for f in flights if f.features == ("cw", "close_up") and f.abort)
    _patch_episode(_matrix_run(tmp_path / "bad2", held) / "episodes.csv", abort_success="False")
    valve_leak = next(f for f in flights if f.features == ("cw",) and not f.abort)
    _with_valves(_matrix_run(tmp_path / "bad2", valve_leak), 0.03)
    judged = runs.judge_matrix({**readings, **{f.name: runs.read_run(tmp_path / "bad2" / f.name, step_events=True)
                                              for f in (parked, held, valve_leak)}}, flights)
    assert "never returned to inspection" in " ".join(judged[parked.name]["reasons"])
    assert "injected abort missing or not completed" in " ".join(judged[held.name]["reasons"])
    assert "valves off" in " ".join(judged[valve_leak.name]["reasons"])


def test_matrix_launcher_end_to_end_with_a_fake_site(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "MATRIX_FEATURES", tuple(f for f in recipe.MATRIX_FEATURES if f.name in ("delays", "cw")))
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    site = FakeSite(tmp_path)
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--matrix", "--scratch", str(tmp_path / "scratch"), "--poll", "0"],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "scratch").glob("*/latest.json")).read_text())
    assert status["verdict"] == "GREEN" and status["matrix"]["flights"] == 8
    assert len(status["levels"]["matrix"]["runs"]) == 8 and site.plan_checks == 1     # one step budget, one plan
    summary = (tmp_path / "team" / "abc1234_matrix" / "summary.md").read_text()
    assert "# Variation matrix" in summary and "| delays+cw | 54 abort |" in summary


def test_matrix_only_flies_the_combinations_that_include_the_named_features(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "MATRIX_FEATURES", tuple(f for f in recipe.MATRIX_FEATURES if f.name in ("delays", "cw", "feedforward")))
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    logs = []
    code = run_qualify.main(["--tree", str(tmp_path), "--matrix", "--matrix-only", "feedforward", "--scratch", str(tmp_path / "scratch"),
                             "--poll", "0"], execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    status = json.loads(next((tmp_path / "scratch").glob("*/latest.json")).read_text())
    # The 8 combinations with feedforward, plus their 8 twins without it, so the pointing comparison has its reference.
    assert status["matrix"]["flights"] == 16 and status["matrix"]["only"] == "feedforward", "\n".join(logs)
    flown = {(tuple(r["features"]), r["seed"]) for r in status["levels"]["matrix"]["runs"].values()}
    assert all((tuple(x for x in f if x != "feedforward"), s) in flown for f, s in flown if "feedforward" in f)
    assert sum("feedforward" in f for f, _ in flown) == 8
    assert (tmp_path / "team" / "abc1234_matrix-feedforward").is_dir() and code in (0, 1)
    assert run_qualify.main(["--tree", str(tmp_path), "--matrix", "--matrix-only", "warp", "--scratch", str(tmp_path / "s2")],
                            execute=FakeSite(tmp_path), log=logs.append) == 2


def test_matrix_flights_flies_named_flights_and_reuse_judges_the_rest_from_an_earlier_run(tmp_path, short_recipe, monkeypatch):
    monkeypatch.setattr(recipe, "MATRIX_FEATURES", tuple(f for f in recipe.MATRIX_FEATURES if f.name in ("delays", "cw")))
    monkeypatch.setattr(report, "TEAM_ROOT", tmp_path / "team")
    common = ["--tree", str(tmp_path), "--matrix", "--poll", "0", "--no-publish"]
    assert run_qualify.main([*common, "--scratch", str(tmp_path / "first")], execute=FakeSite(tmp_path),
                            sleep=lambda _: None, log=lambda _: None) == 0
    earlier = next((tmp_path / "first").glob("*/latest.json")).parent
    site, logs = FakeSite(tmp_path), []
    code = run_qualify.main([*common, "--scratch", str(tmp_path / "second"), "--matrix-flights",
                             "matrix-delays-054,matrix-none-050", "--matrix-reuse", str(earlier)],
                            execute=site, sleep=lambda _: None, log=logs.append)
    assert code == 0, "\n".join(logs)
    status = json.loads(next((tmp_path / "second").glob("*/latest.json")).read_text())
    records = status["levels"]["matrix"]["runs"]
    # Two flights flown, all eight judged; the six others read from the earlier run, the two flown compared with it.
    assert sum(1 for a in site.jobs.values() if any(x.startswith("--job-name=qualify-matrix") for x in a)) == 2
    assert len(records) == 8 and status["matrix"]["reused_from"]["flights"] == 6
    summary = (next((tmp_path / "second").glob("*/latest.json")).parent / "summary.md").read_text()
    assert "6 flight(s) judged from the earlier run" in summary and "8 N / 6 N m vehicle" in summary
    assert {k for k, r in records.items() if r["source"] == "flown"} == {"matrix-delays-054", "matrix-none-050"}
    assert records["matrix-delays-054"]["identical_to_reused"] is True and "identical_to_reused" not in records["matrix-cw-050"]
    assert any("matrix-none-050: byte-identical to the reused run" in line for line in logs)
    # A flown flight whose output differs from the earlier run is reported as such.
    with (earlier / "matrix-none-050" / "telemetry.csv").open("a") as handle:
        handle.write("\n")
    logs = []
    run_qualify.main([*common, "--scratch", str(tmp_path / "third"), "--matrix-flights", "matrix-none-050",
                      "--matrix-reuse", str(earlier)], execute=FakeSite(tmp_path), sleep=lambda _: None, log=logs.append)
    assert any("matrix-none-050: DIFFERS from the reused run" in line for line in logs)
    # Unknown names, and a reuse folder that lacks a flight the run does not fly, are refused before anything flies.
    for extra, message in ((["--matrix-flights", "matrix-valves-050"], "not in the matrix"),
                           (["--matrix-flights", "matrix-none-050", "--matrix-reuse", str(tmp_path / "empty")], "lacks")):
        site, logs = FakeSite(tmp_path), []
        assert run_qualify.main([*common, "--scratch", str(tmp_path / "fourth"), *extra], execute=site,
                                sleep=lambda _: None, log=logs.append) == 2
        assert any(message in line for line in logs) and not any(a[0] == "sbatch" for a in site.calls)


def test_reports_carry_camera_coverage_its_reachable_share_and_ceiling(tmp_path, short_recipe):
    from autonomous.evaluation.coverage_reach import write_camera_coverage

    run_dir = fly(tmp_path / "jwst-050", seed=50)
    assert math.isnan(runs.campaign_metrics(runs.read_run(run_dir))["camera_reachable_coverage"])   # no sidecar
    write_camera_coverage(run_dir, [{"episode_id": 1, "seed": 50, "camera_coverage_fraction": 0.28,
                                     "camera_reachable_coverage_fraction": 0.85, "camera_coverage_ceiling_fraction": 0.33}])
    metrics = runs.campaign_metrics(runs.read_run(run_dir))
    assert (metrics["camera_coverage"], metrics["camera_reachable_coverage"], metrics["camera_coverage_ceiling"]) == (0.28, 0.85, 0.33)
    assert runs.summary_row(runs.read_run(run_dir))["camera_reachable_coverage"] == 0.85
    rows = {r["key"]: r for r in report.campaign_comparison({"jwst-050": metrics}, {})}
    assert rows["camera_coverage_ceiling"]["campaign_mean"] == pytest.approx(0.33)
