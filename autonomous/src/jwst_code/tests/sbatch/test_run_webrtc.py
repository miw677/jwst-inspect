"""Tests corresponding to sbatch/test_run_webrtc.py."""

from pathlib import Path
from tests.helpers import checkpoint_bundle
import os
import pytest
import shutil
import subprocess


@pytest.mark.parametrize('launcher', ['run_webrtc.sh'])
def test_launcher_forwards_checkpoint_after_changing_directory(tmp_path, launcher):
    # Execute the real shell argument construction with fake srun/python, never Isaac.
    git = shutil.which("git")
    bundled_bash = Path(git).parent.parent / "bin/bash.exe" if git else Path("missing")
    bash = str(bundled_bash) if bundled_bash.is_file() else shutil.which("bash")
    if not bash or "WindowsApps" in bash:
        pytest.skip("Bash is unavailable")
    path = checkpoint_bundle(tmp_path)
    project = tmp_path / "project directory"
    project.mkdir()
    (project / "simple.usd").write_text("placeholder for shell preflight")
    lab = tmp_path / "lab"
    (lab / "env_isaaclab/bin").mkdir(parents=True)
    (lab / "env_isaaclab/bin/activate").write_text(
        'python() { printf "%s\\n" "$@" > "$G3_ARGV_LOG"; }\n', encoding="utf-8")
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    srun = fake_bin / "srun"
    srun.write_text('#!/usr/bin/env bash\n'
                    'while [[ "$1" == --* ]]; do shift; done\n'
                    'if [[ "$1" == bash ]]; then\n'
                    '  shift 2\n'
                    '  exec bash -c "$1"\n'
                    'fi\n'
                    'printf "%s\\n" "${@:2}" > "$G3_ARGV_LOG"\n', encoding="utf-8")
    srun.chmod(0o755)
    log = tmp_path / "argv.txt"
    (tmp_path / "out").mkdir()
    (tmp_path / "run config.json").write_text('{}')
    root = Path(__file__).resolve().parents[2]
    # The fake allocation must not inherit a real CPU-only pytest job's Slurm policy.
    shell_env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    env = dict(shell_env, CONTROLLER="ppo", PPO_CHECKPOINT="saved run/model_18.pt",
               INSPECTION_ROOT=project.as_posix(), ISAACLAB_ROOT=lab.as_posix(),
               SCENE_USD=(project / "simple.usd").as_posix(), SCENE_SOURCE="simple",
               OUT_DIR=(tmp_path / "out").as_posix(), SLURM_JOB_ID="local-shell-test",
               RUN_CONFIG="run config.json", RUN_ID="local-web-test",
               KIT_PORTABLE_ROOT=(tmp_path / 'kit-cache').as_posix(),
               JWST_STREAM_PUBLIC_IP="127.0.0.1", VALIDATION_FRAME="", TARGET_USD="",
               OBSERVATION_SOURCE="truth", GROUP2_FACTORY_ROOT="test_factory",
               GROUP2_STORAGE_ROOT=(tmp_path / "images").as_posix(),
               GROUP2_SAVE_MODE="3", GROUP2_KEEP_EPISODES="5",
               G3_FAKE_BIN=fake_bin.as_posix(), G3_ARGV_LOG=log.as_posix(),
               G3_LAUNCHER=(root / "sbatch" / launcher).as_posix())
    prefix = ('for key in G3_FAKE_BIN G3_ARGV_LOG G3_LAUNCHER INSPECTION_ROOT ISAACLAB_ROOT SCENE_USD OUT_DIR GROUP2_STORAGE_ROOT GROUP2_RETENTION_ROOT RUN_OUTPUT_ROOT KIT_PORTABLE_ROOT; '
              'do if [[ -n "${!key:-}" ]]; then export "$key=$(cygpath -u "${!key}")"; fi; done; ') if os.name == "nt" else ""
    result = subprocess.run([bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = log.read_text().splitlines()
    assert argv[argv.index("--controller") + 1] == "ppo"
    assert argv[argv.index("--run-config") + 1].endswith('/run config.json')
    assert argv[argv.index("--run-id") + 1] == 'local-web-test'
    checkpoint = argv[argv.index("--checkpoint") + 1]
    assert checkpoint.startswith("/") and checkpoint.endswith("/saved run/model_18.pt")
    if launcher == "run_webrtc.sh":
        assert argv[argv.index("--group2-save-mode") + 1] == "3"
        assert argv[argv.index("--group2-keep-episodes") + 1] == "5"
        # A dashboard enables capture inside RUN_CONFIG, with the legacy
        # Factory environment variable empty. Storage must still be forwarded.
        env["GROUP2_FACTORY_ROOT"] = ""
        result = subprocess.run([bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
                                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        argv = log.read_text().splitlines()
        assert "--group2-factory-root" not in argv
        assert argv[argv.index("--group2-storage-root") + 1].endswith('/images')
        assert "--run-config" in argv
    # Default manual paths: a single run directory, metrics, sibling images.
    category = 'jwst_batch' if launcher == 'run_batch.sbatch' else 'jwst_webrtc'
    for key in ['OUT_DIR', 'RUN_ID', 'GROUP2_STORAGE_ROOT', 'GROUP2_RETENTION_ROOT', 'RUN_CONFIG']:
        env.pop(key, None)
    env['RUN_OUTPUT_ROOT'] = (tmp_path/category).as_posix()
    result = subprocess.run([bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = log.read_text().splitlines()
    identity = argv[argv.index('--run-id')+1]
    output = argv[argv.index('--out-dir')+1]
    images = argv[argv.index('--group2-storage-root')+1]
    retention = argv[argv.index('--group2-retention-root')+1]
    assert output == retention+'/'+identity+'/metrics'
    assert images == retention+'/'+identity+'/group2_capture'
    assert retention.endswith('/'+category)
    assert '--run-config' not in argv
    # Dashboard streaming retains its explicit dashboard scope, never the manual one.
    env.update(OUT_DIR=(tmp_path/'dashboard/test/group1').as_posix(), RUN_ID='dashboard-child',
               GROUP2_STORAGE_ROOT=(tmp_path/'dashboard/test/group2_capture').as_posix(),
               GROUP2_RETENTION_ROOT=(tmp_path/'dashboard').as_posix())
    result = subprocess.run([bash, "-c", prefix + 'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = log.read_text().splitlines()
    assert argv[argv.index('--out-dir')+1].endswith('/dashboard/test/group1')
    assert argv[argv.index('--group2-storage-root')+1].endswith('/dashboard/test/group2_capture')
    assert argv[argv.index('--group2-retention-root')+1].endswith('/dashboard')
    log.unlink()
    env["PPO_CHECKPOINT"] = "missing.pt"
    result = subprocess.run([bash, str(root / "sbatch" / launcher)], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 66 and "POLICY_CHECKPOINT must be a readable" in result.stderr
    assert not log.exists()

ROOT = Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('launcher', ['run_webrtc.sh'])
@pytest.mark.parametrize("allocated", ["shard:user:4", "shard:user:8"])
def test_gpu_step_inherits_awarded_shard_allocation(launch, launcher, allocated):
    result, allocation, step, worker = launch(launcher, allocated=allocated, GPU_SHARDS="8")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not allocation and step
    assert worker[worker.index("--device") + 1] == "cuda:0"
    assert worker[worker.index("--controller") + 1] == "scripted"

@pytest.mark.parametrize("scene,shards", [("simple", "2"), ("group1", "8")])
def test_manual_webrtc_separates_allocation_from_step(launch, scene, shards):
    result, allocation, step, worker = launch(SCENE_SOURCE=scene)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"--gres=shard:{shards}" in allocation
    assert "--partition=interactive" in allocation and "--time=00:05:00" in allocation
    assert allocation[allocation.index("srun") + 1] == "bash"
    assert step and "--livestream" in worker

def test_existing_gpu_job_ignores_obsolete_shard_setting(launch):
    result, allocation, step, worker = launch(allocated="shard:user:8", GPU_SHARDS="obsolete")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not allocation and step and worker

def test_manual_gpu_request_is_still_validated(launch):
    result, allocation, step, worker = launch(GPU_SHARDS="0")
    assert result.returncode == 64 and "GPU_SHARDS" in result.stderr
    assert not allocation and not step and not worker

@pytest.mark.parametrize("cpu_env", [{"SLURM_JOB_PARTITION": "cpu"}, {"SLURM_JOB_QOS": "cpuonly"}])
def test_webrtc_rejects_cpu_allocation(launch, cpu_env):
    result, allocation, step, worker = launch(allocated="none", **cpu_env)
    assert result.returncode == 64 and "GPU allocation" in result.stderr
    assert not allocation and not step and not worker

def test_allocation_failure_does_not_start_a_worker(launch):
    result, allocation, step, worker = launch(G3_ALLOC_EXIT="37")
    assert result.returncode == 37 and allocation
    assert not step and not worker

@pytest.mark.parametrize('launcher,allocated', [('run_webrtc.sh', None), ('run_webrtc.sh', 'shard:user:8')])
def test_worker_failure_reaches_the_caller(launch, launcher, allocated):
    result, _, step, worker = launch(launcher, allocated=allocated, G3_WORKER_EXIT="17")
    assert result.returncode == 17 and step and worker


@pytest.mark.parametrize("continuous,expected", [(None, "1"), ("0", "0")])
def test_continuous_knob_reaches_the_streamed_worker(launch, continuous, expected):
    overrides = {} if continuous is None else {"CONTINUOUS": continuous}
    result, allocation, step, worker = launch(**overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    assert allocation and step and worker[worker.index("--continuous") + 1] == expected


@pytest.mark.parametrize("latency,expected", [(None, "1"), ("2", "2")])
def test_latency_knob_reaches_the_streamed_worker(launch, latency, expected):
    overrides = {} if latency is None else {"LATENCY_STEPS": latency}
    result, allocation, step, worker = launch(**overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    assert allocation and step and worker[worker.index("--latency-steps") + 1] == expected
