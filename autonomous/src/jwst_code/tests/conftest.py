"""Shared fixtures for isolated scheduler and team-seat tests."""

from interface.dashboard.dashboard_flights import FlightTasks
from pathlib import Path
from types import SimpleNamespace
import os
import pytest
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def manager(tmp_path,monkeypatch):
    monkeypatch.setenv('JWST_STREAM_PUBLIC_IP','127.0.0.1')
    seat_root=tmp_path/'seat-runs';monkeypatch.setenv('JWST_SEAT_RUN_ROOT',str(seat_root))
    calls=[]
    def execute(argv,**kwargs):
        calls.append((argv,kwargs))
        if argv[0]=='sbatch':return SimpleNamespace(stdout=str(700+sum(c[0][0]=='sbatch' for c in calls)))
        if argv[0]=='sacct':return SimpleNamespace(stdout=argv[argv.index('-j')+1]+'|COMPLETED|\n')
        return SimpleNamespace(stdout='')
    class FakeSeat:
        def __init__(self):self.calls=[]
        def available(self):return True
        def checkout(self):
            self.calls.append(('checkout',))
            return {'ok':True,'seat':'team-a','public_ip':'100.64.0.10',
                    'signal_port':49107,'media_port':48005,'mcp_port':8766}
        def prepare_workspace(self,project,*,seat,owner,run_id):
            self.calls.append(('prepare',seat,owner,run_id))
            workspace=seat_root/seat/owner/run_id
            (workspace/'source').mkdir(parents=True)
            return workspace
        def make_shared(self,path):pass
        def start_runtime(self,**kwargs):
            self.calls.append(('start',kwargs))
            return {'status':'success'}
        def release(self,seat=None):
            self.calls.append(('release',seat))
            return {'ok':True}
    seat=FakeSeat()
    m=FlightTasks(tmp_path,execute=execute,seat_client=seat)
    monkeypatch.setattr(m,'capabilities',lambda:{'can_launch':True,'stream_client':True,
                                                 'team_seat_capture':False})
    m.calls=calls;m.seat_double=seat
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
    exec bash -c "$1"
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

    def run(launcher="run_webrtc.sh", allocated=None, **overrides):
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
            G3_LAUNCHER=(ROOT / "sbatch" / launcher).as_posix(), G3_ALLOCATED_GRES="mig:auto:8",
            G3_ALLOCATED_UUID="MIG-auto",
        )
        if allocated:
            env.update(SLURM_JOB_ID="existing-job", SLURM_JOB_PARTITION="interactive",
                       SLURM_JOB_GRES=allocated, G3_ALLOCATED_GRES=allocated)
            if not allocated.startswith("mig:"):
                env["G3_ALLOCATED_UUID"] = ""
        env.update(overrides)
        path_keys = ("INSPECTION_ROOT ISAACLAB_ROOT SCENE_USD GROUP1_SCENE_USD OUT_DIR KIT_PORTABLE_ROOT "
                     "G3_FAKE_BIN G3_ALLOC_LOG G3_STEP_LOG G3_WORKER_LOG G3_LAUNCHER")
        prefix = (f'for key in {path_keys}; do export "$key=$(cygpath -u "${{!key}}")"; done; '
                  if os.name == "nt" else "")
        result = subprocess.run(
            [bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30,
        )
        logs = [path.read_text().splitlines() if path.exists() else []
                for path in (allocation_log, step_log, worker_log)]
        return result, *logs

    return run
