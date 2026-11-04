"""Build, submit and await the Slurm jobs of the recipe; write the GPU plans the plan gate requires.

Every external command goes through ``execute`` so tests can replace it. Flights run through the package's own
``sbatch/run_batch.sbatch`` inside a small generated wrapper that measures the wall and the process's own VRAM
peak (the numbers the plan gate wants) and reads completion from ``status.json``.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from qualify import recipe

DEFAULT_ACTIVATE = "/data/shared/env/IsaacLab/env_isaaclab/bin/activate"
TERMINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED",
                   "BOOT_FAIL", "DEADLINE")
GPU_SLICES = 2
FLIGHT_CPUS = 8
FLIGHT_MEMORY = "32G"
MEASURE_PARTITION = "interactive"      # exempt from the plan gate up to its 1 h default
MEASURE_TIME = "01:00:00"
BATCH_PARTITION = "batch"
BATCH_TIME = "04:00:00"
TESTS_PARTITION = "cpu"
# Isaac Lab's AppLauncher reads these from the environment (app_launcher.py _resolve_headless_settings, camera and XR
# settings): an inherited HEADLESS=1 cancels a trailing --viz kit and ENABLE_CAMERAS or XR picks another Kit experience,
# so a visualized flight pins them to the values the R2P harness's arms fly with (its scrubbed APP_LAUNCHER_ENV).
KIT_ENVIRONMENT = {"HEADLESS": "0", "ENABLE_CAMERAS": "0", "XR": "0"}


def run_command(argv: list[str], *, execute: Callable | None = None, **kwargs) -> subprocess.CompletedProcess:
    """Run one command and return its result; ``execute`` replaces subprocess.run in tests."""
    runner = execute or subprocess.run
    return runner(argv, capture_output=True, text=True, **kwargs)


# The member QOS caps submitted jobs (24 on this box). When another run of ours holds the queue, sbatch answers
# QOSMaxSubmitJobPerUserLimit; aborting there leaves every flight already submitted as an orphan that keeps the queue
# full (2026-10-16: eight campaigns died in a row that way). Waiting a minute and asking again is the right response.
SUBMIT_LIMIT_MARKERS = ("QOSMaxSubmitJobPerUserLimit", "job submit limit")
SUBMIT_RETRY_S = 60.0
SUBMIT_RETRIES = 120            # two hours at most: a windowed campaign beside us drains three flights per minute or two


class Slurm:
    """Submit and observe the member's own jobs."""

    def __init__(self, execute: Callable | None = None, sleep: Callable[[float], None] = time.sleep):
        self.execute = execute
        self.sleep = sleep

    def submit(self, argv: list[str], *, env: dict[str, str] | None = None) -> str:
        for attempt in range(SUBMIT_RETRIES + 1):
            result = run_command(argv, execute=self.execute, env={**os.environ, **(env or {})} if env else None)
            if result.returncode == 0:
                break
            if attempt < SUBMIT_RETRIES and any(marker in result.stderr for marker in SUBMIT_LIMIT_MARKERS):
                self.sleep(SUBMIT_RETRY_S)
                continue
            raise RuntimeError(f"sbatch failed ({result.returncode}): {result.stderr.strip()[:300]}")
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            raise RuntimeError(f"sbatch returned no job id: {result.stdout.strip()[:120]!r}")
        return job_id

    def states(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Return {job_id: {state, elapsed_s, exit_code}} from sacct (parent job records only)."""
        if not job_ids:
            return {}
        result = run_command(["sacct", "-j", ",".join(job_ids), "-X", "-n", "-P", "-o", "JobID,State,ElapsedRaw,ExitCode"],
                             execute=self.execute)
        states: dict[str, dict[str, Any]] = {}
        for line in result.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 4 or not parts[0]:
                continue
            states[parts[0]] = {"state": parts[1].split()[0], "elapsed_s": int(parts[2] or 0), "exit_code": parts[3]}
        return states

    def wait(self, job_ids: list[str], *, poll_s: float = 30, timeout_s: float = 4 * 3600,
             progress: Callable[[dict[str, dict[str, Any]]], None] | None = None,
             until_any: bool = False) -> dict[str, dict[str, Any]]:
        """Poll sacct until every job is terminal (or, with ``until_any``, at least one) or the timeout passes."""
        deadline = time.monotonic() + timeout_s
        states = self.states(job_ids)
        def waiting():
            terminal = [states.get(j, {}).get("state", "PENDING") in TERMINAL_STATES for j in job_ids]
            return not any(terminal) if until_any else not all(terminal)
        while waiting():
            if time.monotonic() > deadline:
                break
            self.sleep(poll_s)
            states = self.states(job_ids)
            if progress:
                progress(states)
        return states

    def plan_comment(self, plan_path: Path) -> str:
        """Validate the plan with the site's checker and return the value for ``--comment``."""
        result = run_command(["jwst-gpu-plan", "comment", str(plan_path)], execute=self.execute)
        if result.returncode != 0:
            raise RuntimeError(f"jwst-gpu-plan refused {plan_path.name}: {(result.stderr or result.stdout).strip()[:300]}")
        return result.stdout.strip()


# =============================================================================
# PLAN JSON (the one-episode plan the lane campaigns carried; same fields as measure/write_plan95_v2.py)
# =============================================================================
def write_plan(path: Path, *, scene: str, wall_s: int, vram_mib: int, source_job: str,
               util_pct: float = 23.0, util_source: str = "") -> dict[str, Any]:
    """Write a one-episode, one-worker plan from a measured wall and VRAM peak, naming the job they came from."""
    if wall_s <= 0 or vram_mib <= 0:
        raise ValueError("wall_s and vram_mib must be positive measured numbers")
    plan = {
        "job": (f"G3 qualification: 1 bounded {recipe.MAX_STEPS:,}-step episode (CONTINUOUS=0) on the {scene} scene, "
                f"one Isaac Sim worker, one job per seed"),
        "gres_shards": GPU_SLICES, "workers": 1, "independent_units": 1,
        "per_worker_vram_mib": {"value": int(vram_mib), "source": (
            f"peak used_memory of this job's own GPU process from nvidia-smi --query-compute-apps sampled every "
            f"10 s during job {source_job} (qualify_measure.json in its run directory)")},
        "single_worker_profile": {
            "unit_wall_s": {"value": int(wall_s), "source": (
                f"job {source_job}: one bounded {recipe.MAX_STEPS:,}-step episode on the {scene} scene, launcher wall "
                f"including boot (qualify_measure.json)")},
            "gpu_util_pct": {"value": util_pct, "source": util_source or (
                "jwst-gpu-preflight probe sm_median during job 8305 (2026-09-28), card shared with the seat only; "
                "the probe measures the whole device")}},
        "ladder": [],
        "expected_wall_s": {"value": int(wall_s) + 20, "source": f"1 episode x {int(wall_s)} s from job {source_job}, plus 20 s"},
        "bottleneck": "vram",
        "bottleneck_evidence": (f"one worker peaks at {int(vram_mib)} MiB; two slices give 2 x 2.9 GiB, so a second "
                                f"Isaac Sim worker would exceed the slice budget; the runtime runs one simulation per process"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


# =============================================================================
# JOB SCRIPTS
# =============================================================================
FLIGHT_WRAPPER = r'''#!/bin/bash
# Generated by qualify: one bounded flight through sbatch/run_batch.sbatch, with the wall and the job's own
# GPU memory peak recorded for the plan gate, and completion read from status.json (never the exit code).
# Env: TREE SCENE_SOURCE [GROUP1_SCENE_MODE] SEED ABORT_EVERY OUT_DIR SURVEY_MODE EXTRA_ARGS and the gate variables.
set -u
cd "$TREE/autonomous/src/jwst_code" || exit 70
export INSPECTION_ROOT="$TREE/autonomous/src/jwst_code"
RESTARTS=${SLURM_RESTART_COUNT:-0}
if [ "$RESTARTS" -gt 0 ] && [ -d "$OUT_DIR" ]; then
  # Slurm requeues a preempted job from the top (PreemptMode=REQUEUE) and the recorder refuses a run directory that
  # already holds telemetry, so the restarted flight starts in an empty one; --open-mode=append keeps both logs.
  echo "$(date '+%F %T') restart $RESTARTS of job ${SLURM_JOB_ID:-none}: clearing $OUT_DIR"
  find "$OUT_DIR" -mindepth 1 -delete
fi
mkdir -p "$OUT_DIR"
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} head=$(git rev-parse --short HEAD 2>/dev/null) scene=$SCENE_SOURCE mode=${GROUP1_SCENE_MODE:-} seed=$SEED abort_every=$ABORT_EVERY extra=[$EXTRA_ARGS]"
( max=0; while :; do while IFS=, read -r pid mem; do pid=$(echo "$pid" | tr -d " "); mem=$(echo "$mem" | tr -d " "); if tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -q "^SLURM_JOB_ID=${SLURM_JOB_ID:-x}$"; then [ "$mem" -gt "$max" ] && max=$mem; fi; done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null); echo "$max" > "$OUT_DIR/qualify_vram_mib.txt"; sleep 10; done ) &
SAMPLER=$!
START=$(date +%s)
read -r -a EXTRA <<< "$EXTRA_ARGS"          # capability flags: whitespace-separated tokens without embedded spaces
bash sbatch/run_batch.sbatch --set "survey_mode=\"${SURVEY_MODE}\"" "${EXTRA[@]}"
RC=$?
WALL=$(( $(date +%s) - START ))
state() { python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('state','missing'))" "$OUT_DIR/status.json" 2>/dev/null || echo missing; }
ST=$(state)
if [ "$RC" -eq 0 ] && { [ "$WALL" -lt 20 ] || [ "$ST" = "running" ] || [ "$ST" = "missing" ]; }; then
  echo "launcher returned after ${WALL}s with status '$ST'; waiting on status.json"
  while [ "$(state)" = "running" ] || [ "$(state)" = "missing" ]; do sleep 30; [ $(( $(date +%s) - START )) -gt 13800 ] && break; done
  ST=$(state); WALL=$(( $(date +%s) - START ))
fi
kill $SAMPLER 2>/dev/null; wait $SAMPLER 2>/dev/null
VRAM=$(cat "$OUT_DIR/qualify_vram_mib.txt" 2>/dev/null || echo 0)
echo "$(date '+%F %T') launcher exit=$RC status=$ST wall_s=$WALL own_vram_peak_mib=$VRAM"
python3 - "$OUT_DIR/qualify_measure.json" "$RC" "$ST" "$WALL" "$VRAM" "${SLURM_JOB_ID:-}" "$RESTARTS" <<'EOF'
import json, sys
json.dump({"launcher_exit": int(sys.argv[2]), "state": sys.argv[3], "wall_s": int(sys.argv[4]), "vram_mib": int(sys.argv[5]), "job_id": sys.argv[6], "restarts": int(sys.argv[7])}, open(sys.argv[1], "w"), indent=1)
EOF
[ "$ST" = "completed" ] || exit 73
exit 0
'''


def write_flight_wrapper(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FLIGHT_WRAPPER, encoding="utf-8")
    path.chmod(0o750)
    return path


def bash_wrap(script: str) -> str:
    """``sbatch --wrap`` runs its command under sh, which has no ``source``; run the script under bash instead."""
    return f"bash -c {shlex.quote(script)}"


def job_note() -> list[str]:
    """``--extra=<JWST_JOB_NOTE>`` when the operator set a note for whoever reads a job's record before acting on it.

    Slurm stores the text verbatim in the job's Extra field (``scontrol show job``); unset, nothing is added (2026-11-03).
    """
    note = os.environ.get("JWST_JOB_NOTE", "").strip()
    return [f"--extra={note}"] if note else []


def job_qos() -> list[str]:
    """``--qos=<JWST_JOB_QOS>`` when the operator chose the QOS the tool's jobs run under; unset, nothing is added.

    One setting for both of our submitters: the BC pipeline reads it too (``gpu/slurm_jobs.py`` ``job_command``). The
    site weights the ``interactive`` QOS above ``normal`` (2026-11-04).
    """
    qos = os.environ.get("JWST_JOB_QOS", "").strip()
    return [f"--qos={qos}"] if qos else []


def lane(role: str) -> str:
    """The partition for one class of the tool's jobs: ``JWST_QUALIFY_<ROLE>_PARTITION`` when set, else the default above.

    ``BATCH`` is the gate flights' lane (``BATCH_PARTITION``, ``batch``), ``TESTS`` the tests job's and the CPU steps'
    (``TESTS_PARTITION``, ``cpu``). Set in the shell that runs the tool. The lead's runs since 2026-11-02 put both on
    ``interactive``, which until 2026-11-04 took a hand-edited checkout: an interactive job of any account requeues a
    ``batch`` flight, administrator-QOS jobs requeue ``cpu`` jobs, and the site plugin routes a CPU-only interactive job to
    ``session``, which nothing preempts.
    """
    defaults = {"BATCH": BATCH_PARTITION, "TESTS": TESTS_PARTITION}
    return os.environ.get(f"JWST_QUALIFY_{role}_PARTITION", "").strip() or defaults[role]


def tests_job_argv(tree: Path, log_path: Path, *, activate: str = DEFAULT_ACTIVATE, job_name: str = "qualify-tests",
                   test_root: Path | None = None) -> list[str]:
    """The package test suite on the tests lane (``lane("TESTS")``); the log keeps pytest's full output."""
    script = (f"source {shlex.quote(activate)} && cd {shlex.quote(str(tree / 'autonomous/src/jwst_code'))} && "
              f"echo \"head=$(git rev-parse --short HEAD) modified=$(git status --short | wc -l)\" && "
              f"python -B -m pytest -q -p no:cacheprovider")
    if test_root is not None:
        # Standard pytest options also work when --tree points at a checkout predating our conftest hook.
        test_root = test_root.resolve()
        prefix = f"JWST_TEST_RUN_ROOT={shlex.quote(str(test_root))} "
        script = script.replace("python -B -m pytest", prefix + "python -B -m pytest")
        script += (f" --basetemp {shlex.quote(str(test_root / 'tmp/pytest'))}"
                   f" --junitxml {shlex.quote(str(test_root / 'reports/pytest.xml'))}"
                   f" --log-file {shlex.quote(str(test_root / 'logs/pytest.log'))}")
    return ["sbatch", "--parsable", "-p", lane("TESTS"), "-c", "4", "--mem=8G", "-t", "00:40:00",
            f"--job-name={job_name}", f"--output={log_path}", *job_note(), *job_qos(), "--wrap", bash_wrap(script)]


def flight_job(wrapper: Path, tree: Path, flight: recipe.Flight, out_dir: Path, *, log_path: Path,
               partition: str, time_limit: str, comment: str | None = None,
               job_name: str | None = None) -> tuple[list[str], dict[str, str]]:
    """Return (sbatch argv, environment) for one flight through the generated wrapper."""
    env = flight_environment(tree, flight, out_dir)
    argv = ["sbatch", "--parsable", "-p", partition, f"--gres=shard:{flight.gpu_slices or GPU_SLICES}",
            "-c", str(FLIGHT_CPUS), f"--mem={FLIGHT_MEMORY}", "-t", time_limit,
            f"--job-name={job_name or 'qualify-' + flight.name}",
            f"--output={log_path}", "--open-mode=append"]
    if comment:
        argv.append(f"--comment={comment}")
    argv.extend(job_note())
    argv.extend(job_qos())
    argv.append(str(wrapper))
    return argv, env


def flight_environment(tree: Path, flight: recipe.Flight, out_dir: Path) -> dict[str, str]:
    """The variables the generated wrapper and sbatch/run_batch.sbatch read for one flight, over the member's own."""
    scene = recipe.SCENES[flight.scene]
    env = dict(recipe.FLIGHT_ENVIRONMENT)
    if any(" " in a or "'" in a or '"' in a for a in flight.extra_args):
        raise ValueError("capability flags must be whitespace-free tokens; the wrapper splits EXTRA_ARGS on spaces")
    env.update({
        "TREE": str(tree), "SCENE_SOURCE": scene["scene_source"], "SEED": str(flight.seed),
        "ABORT_EVERY": "1" if flight.abort else "0", "OUT_DIR": str(out_dir), "SURVEY_MODE": flight.survey_mode,
        "EXTRA_ARGS": " ".join(flight.extra_args),
        **({"U2_HANDOFF_ROOT": str(out_dir / "u2_handoff")} if "--u2-handoff" in flight.extra_args else {}),
    })
    if scene["group1_scene_mode"]:
        env["GROUP1_SCENE_MODE"] = scene["group1_scene_mode"]   # never sent for the simple scene
    if flight.max_steps is not None:
        env["MAX_STEPS"] = str(flight.max_steps)
    if flight.images:
        # the capture's managed image folder stays inside this run directory, whatever the member's shell exports
        env["JWST_OUTPUT_ROOT"] = str(out_dir)
        env.update(KIT_ENVIRONMENT)
    return env


# sbatch/run_batch.sbatch's ${NAME:-default} values for the variables a qualification flight may leave unset.
RUN_BATCH_DEFAULTS = {"ABORT_EVERY": "0", "ABORT_TRIGGER_STEP": "600", "DISPLAY_SPEED": "4", "CONTROLLER": "scripted",
                      "OBSERVATION_SOURCE": "truth", "SCENE_SOURCE": "group1", "GROUP1_SCENE_MODE": "jwst"}


def launcher_arguments(environ: dict[str, str], *, run_id: str) -> list[str]:
    """The arguments FLIGHT_WRAPPER and sbatch/run_batch.sbatch hand launchers.run_autonomous from one job environment.

    ``environ`` is what the job sees (the member's shell under flight_environment); ``run_id`` stands in for the
    wrapper's job-dependent RUN_ID when the environment sets none. tests/qualify runs both real scripts to keep this equal.
    """
    def value(name: str) -> str:          # bash ${NAME:-default}
        return environ.get(name) or RUN_BATCH_DEFAULTS.get(name, "")

    if value("BC_WORKFLOW_REQUEST"):
        raise ValueError("BC_WORKFLOW_REQUEST is set: sbatch/run_batch.sbatch would run the BC workflow, not the flight")
    package = f"{environ['TREE']}/autonomous/src/jwst_code"
    arguments = ["--livestream", "0", "--viz", "none"]
    for name, flag in (("EPISODES", "--episodes"), ("SEED", "--seed")):
        if name in environ:               # bash [[ -v NAME ]]
            arguments += [flag, environ[name]]
    arguments += ["--abort-every", value("ABORT_EVERY"), "--abort-trigger-step", value("ABORT_TRIGGER_STEP"),
                  "--gate-min-episodes", environ.get("GATE_MIN_EPISODES") or environ.get("EPISODES") or "1"]
    if "MAX_STEPS" in environ:
        arguments += ["--max-steps", environ["MAX_STEPS"]]
    arguments += ["--display-speed", value("DISPLAY_SPEED"), "--out-dir", environ["OUT_DIR"],
                  "--group2-storage-root", value("GROUP2_STORAGE_ROOT"),
                  "--group2-retention-root", value("GROUP2_RETENTION_ROOT"), "--u2-handoff-root", value("U2_HANDOFF_ROOT"),
                  "--controller", value("CONTROLLER"), "--observation-source", value("OBSERVATION_SOURCE"),
                  "--scene-source", value("SCENE_SOURCE"),
                  "--scene-usd", environ.get("SCENE_USD") or f"{package}/autonomous/scenes/simple_scene.usd",
                  "--group1-scene-usd", value("GROUP1_SCENE_USD"), "--group1-scene-mode", value("GROUP1_SCENE_MODE")]
    if value("GROUP2_OPTION"):
        arguments += ["--group2-option", value("GROUP2_OPTION")]
    if value("RUN_CONFIG"):
        arguments += ["--run-config", str(Path(value("RUN_CONFIG")).resolve())]
    arguments += ["--run-id", value("RUN_ID") or run_id]
    if value("TARGET_USD"):
        arguments += ["--target-usd", value("TARGET_USD")]
    checkpoint = environ["POLICY_CHECKPOINT"] if "POLICY_CHECKPOINT" in environ else value("PPO_CHECKPOINT")
    if checkpoint:
        arguments += ["--checkpoint", str(Path(checkpoint).resolve())]
    if value("REQUIRE_GREEN") == "1":
        arguments.append("--require-green")
    if "CONTINUOUS" in environ:
        arguments += ["--continuous", environ["CONTINUOUS"]]
    return [*arguments, "--set", f'survey_mode="{environ["SURVEY_MODE"]}"', *environ.get("EXTRA_ARGS", "").split()]


def cpu_step_argv(script: str, log_path: Path, *, activate: str = DEFAULT_ACTIVATE, minutes: int = 10,
                  job_name: str = "qualify-step") -> list[str]:
    """A short job on the tests lane that blocks until done (sbatch --wait), for commands that need the package environment.

    A blocking sbatch works from a login shell and from inside another job alike; srun would try to run inside
    the calling job's allocation. The command's output lands in ``log_path``.
    """
    hours, rest = divmod(minutes, 60)
    return ["sbatch", "--wait", "-p", lane("TESTS"), "-c", "2", "--mem=4G", "-t", f"{hours:02d}:{rest:02d}:00",
            f"--job-name={job_name}", f"--output={log_path}", *job_note(), *job_qos(), "--wrap", bash_wrap(f"source {shlex.quote(activate)} && {script}")]


def read_measure(out_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((out_dir / "qualify_measure.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


STARTUP_ABORT_EXIT = 134      # SIGABRT out of Isaac Sim before the first step; about one flight in 700
STARTUP_ABORT_WALL_S = 60


def startup_abort(measure: dict[str, Any] | None) -> bool:
    """True when a flight died in the Isaac startup abort: the launcher left with exit 134 within a minute and the run
    never wrote status.json, so nothing of the flight exists to judge and nothing about the code was tested."""
    if not measure:
        return False
    return (int(measure.get("launcher_exit") or 0) == STARTUP_ABORT_EXIT and measure.get("state") == "missing"
            and int(measure.get("wall_s") or 0) < STARTUP_ABORT_WALL_S)
