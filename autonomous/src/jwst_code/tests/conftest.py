"""Shared fixtures for isolated scheduler and streamed-worker tests."""

from interface.flight_tasks import FlightTasks
from gpu import slurm_jobs
from gpu.gpu_limits import account_limits
from pathlib import Path
from types import SimpleNamespace
import os
import pytest
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def manager(tmp_path,monkeypatch):
    """Model a scheduler without the site's policy/checker; preparation tests opt in explicitly."""
    monkeypatch.setenv('JWST_STREAM_PUBLIC_IP','127.0.0.1')
    monkeypatch.setattr('interface.learning_tasks.learning_history_roots', lambda: [])
    # The command transport is fake, so every manager constructed by this test must
    # also use the test site's configuration rather than a real workstation account.
    monkeypatch.setattr(slurm_jobs, 'account_limits',
                        lambda user: account_limits(user, path=tmp_path / 'no-site-policy.json'))
    monkeypatch.setattr(slurm_jobs.SlurmJobs, 'needs_plan', staticmethod(lambda: False))
    calls=[]
    def execute(argv,**kwargs):
        calls.append((argv,kwargs))
        if argv[0]=='sbatch':return SimpleNamespace(stdout=str(700+sum(c[0][0]=='sbatch' for c in calls)))
        if argv[:3]==['scontrol','show','job']:
            from gpu.slurm_jobs import current_user
            return SimpleNamespace(stdout='UserId='+current_user()+'(1001) JobState=RUNNING')
        if argv[0]=='sacct':return SimpleNamespace(stdout=argv[argv.index('-j')+1]+'|COMPLETED|\n')
        return SimpleNamespace(stdout='')
    m = FlightTasks(tmp_path, execute=execute)
    monkeypatch.setattr(m.backend, 'capabilities', lambda: {'slurm': True})
    m.calls = calls
    return m

@pytest.fixture
def launch(tmp_path):
    git = shutil.which("git")
    bundled_bash = Path(git).parent.parent / "bin/bash.exe" if git else Path("missing")
    bash = str(bundled_bash) if bundled_bash.is_file() else shutil.which("bash")
    if not bash or "WindowsApps" in bash:
        pytest.skip("Bash is unavailable")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    lab = tmp_path / "lab/env_isaaclab/bin"
    lab.mkdir(parents=True)
    (lab / "activate").write_text('export PATH="$G3_FAKE_BIN:$PATH"\n', encoding="utf-8")
    scene = tmp_path / "scene.usd"
    scene.write_text("preflight placeholder", encoding="utf-8")
    scripts = {
        "salloc": '''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" > "$G3_ALLOC_LOG"
if [[ "${G3_ALLOC_EXIT:-0}" != 0 ]]; then exit "$G3_ALLOC_EXIT"; fi
while [[ "$1" == --* ]]; do shift; done
# Model the submit plugin's allocation, not the original request.
export SLURM_JOB_ID=stub-allocation SLURM_JOB_PARTITION=interactive
export SLURM_JOB_GRES="$G3_ALLOCATED_GRES"
exec "$@"
''',
        "srun": '''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" > "$G3_STEP_LOG"
[[ -n "${SLURM_JOB_ID:-}" && "$SLURM_JOB_GRES" == "$G3_ALLOCATED_GRES" ]] || exit 91
if [[ -n "${G3_ALLOCATED_UUID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$G3_ALLOCATED_UUID" NVIDIA_VISIBLE_DEVICES="$G3_ALLOCATED_UUID"
fi
for arg in "$@"; do
    case "$arg" in --gres=*|--partition=*|--cpus-per-task=*|--mem=*|--time=*)
        echo "Step must inherit the awarded allocation" >&2; exit 92;;
    esac
done
if [[ "$1" == bash && "$2" == -lc ]]; then
    shift 2
    exec bash -c "$@"
fi
exec "$@"
''',
        "python": '''#!/usr/bin/env bash
printf '%s\\n' "$@" > "$G3_WORKER_LOG"
exit "${G3_WORKER_EXIT:-0}"
''',
    }
    for name, source in scripts.items():
        executable = fake_bin / name
        executable.write_text(source, encoding="utf-8", newline="\n")
        executable.chmod(0o755)
    allocation_log, step_log, worker_log = (tmp_path / name for name in ("allocation.txt", "step.txt", "worker.txt"))

    def run(launcher="run_webrtc.sh", allocated=None, args=(), **overrides):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}
        env.update(
            USER="local-test", INSPECTION_ROOT=ROOT.as_posix(), ISAACLAB_ROOT=(tmp_path / "lab").as_posix(),
            SCENE_USD=scene.as_posix(), GROUP1_SCENE_USD=scene.as_posix(), SCENE_SOURCE="simple",
            CONTROLLER="scripted", PPO_CHECKPOINT="", RUN_CONFIG="", RUN_ID="local-shell-test",
            OUT_DIR=(tmp_path / "out").as_posix(), KIT_PORTABLE_ROOT=(tmp_path / "kit-cache").as_posix(),
            OBSERVATION_SOURCE="truth", GROUP2_FACTORY_ROOT="", GROUP2_STORAGE_ROOT="",
            GROUP2_RETENTION_ROOT="", VALIDATION_FRAME="", TARGET_USD="", REQUIRE_GREEN="0",
            JWST_STREAM_PUBLIC_IP="127.0.0.1", GPU_SHARDS="", STREAM_PARTITION="interactive",
            TIME_LIMIT="00:05:00", G3_FAKE_BIN=fake_bin.as_posix(), G3_ALLOC_LOG=allocation_log.as_posix(),
            G3_STEP_LOG=step_log.as_posix(), G3_WORKER_LOG=worker_log.as_posix(),
            G3_LAUNCHER=(ROOT / "sbatch" / launcher).as_posix(), G3_ALLOCATED_GRES="shard:user:4",
            G3_ALLOCATED_UUID="GPU-test",
        )
        if allocated:
            env.update(SLURM_JOB_ID="existing-job", SLURM_JOB_PARTITION="interactive",
                       SLURM_JOB_GRES=allocated, G3_ALLOCATED_GRES=allocated)
        env.update(overrides)
        path_keys = ("INSPECTION_ROOT ISAACLAB_ROOT SCENE_USD GROUP1_SCENE_USD OUT_DIR KIT_PORTABLE_ROOT "
                     "G3_FAKE_BIN G3_ALLOC_LOG G3_STEP_LOG G3_WORKER_LOG G3_LAUNCHER")
        prefix = (f'for key in {path_keys}; do export "$key=$(cygpath -u "${{!key}}")"; done; '
                  if os.name == "nt" else "")
        result = subprocess.run(
            [bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER" "$@"',
             "shell-test", *args],
            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30,
        )
        logs = [path.read_text().splitlines() if path.exists() else []
                for path in (allocation_log, step_log, worker_log)]
        return result, *logs

    return run
