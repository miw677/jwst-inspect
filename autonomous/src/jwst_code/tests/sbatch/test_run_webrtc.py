"""Tests corresponding to sbatch/test_run_webrtc.py."""

from pathlib import Path
from tests.helpers import checkpoint_bundle
import json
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
    assert '/primaryStream/allowDynamicResize=false' in argv[argv.index('--kit_args') + 1]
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
    assert output.endswith('/'+category+'/ppo/flights/cli/webrtc/'+identity+'/metrics')
    assert images == retention == ''  # Learned-policy runs do not allocate new capture directories.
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
    assert "--device" not in worker  # Shared launcher chooses the resolved controller's device.
    assert worker[worker.index("--controller") + 1] == "scripted"

@pytest.mark.parametrize("scene,shards", [("simple", "4"), ("group1", "4")])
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
    result, _, step, worker = launch(launcher, allocated=allocated, G3_WORKER_EXIT="17", CONTINUOUS="1")
    assert result.returncode == 17 and step and worker


@pytest.mark.parametrize("launcher", ["run_webrtc.sh", "run_batch.sbatch"])
def test_group1_launch_does_not_require_simple_file(launch, tmp_path, launcher):
    """Both launchers must forward the selected Group 1 composition without checking Simple."""
    result, _, _, worker = launch(
        launcher, allocated="shard:user:8", SCENE_SOURCE="group1",
        SCENE_USD=str(tmp_path / "missing_simple.usd"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker[worker.index("--scene-source") + 1] == "group1"
    assert "--group1-scene-usd" in worker


@pytest.mark.parametrize("launcher", ["run_webrtc.sh", "run_batch.sbatch"])
@pytest.mark.parametrize("mode", ["jwst", "solar"])
def test_scene_mode_reaches_worker_without_explicit_usd(launch, launcher, mode):
    """Real shell argument construction lets the selected mode choose its own composition."""
    result, _, _, worker = launch(launcher, allocated="shard:user:8", SCENE_SOURCE="group1",
                                 GROUP1_SCENE_MODE=mode, GROUP1_SCENE_USD="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker[worker.index("--group1-scene-mode") + 1] == mode
    assert worker[worker.index("--group1-scene-usd") + 1] == ""


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
def test_terminal_options_survive_real_shell_transport(launch, launcher):
    """The real script forwards values as data through srun, including spaces and shell metacharacters."""
    arguments = ["--max-steps", "8100", "--available-thrust", "8.05", "--angular-speed-limit", "8.15",
                 "--set", 'capture.factory_root="a directory;$(not-a-command)"']
    result, _, _, worker = launch(launcher, allocated="shard:user:4", args=arguments, SCENE_SOURCE="group1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker[-len(arguments):] == arguments
    args, config = _resolve_worker_run(worker)
    assert args.max_steps == 8100 and config["mission"]["max_thrust_n"] == 8.05
    assert config["capture"]["factory_root"] == "a directory;$(not-a-command)"
    if launcher == "run_batch.sbatch":
        assert worker[worker.index("--livestream") + 1] == "0"
        assert worker[worker.index("--viz") + 1] == "none"


def test_webrtc_resource_flags_change_allocation_and_never_reach_python(launch):
    """GPU/time choices resize only the outer allocation, while the worker receives flight options."""
    result, allocation, _, worker = launch(args=["--gpu-slices", "8", "--gpu-time-limit", "120", "--coverage-angle", "41"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--gres=shard:8" in allocation and "--time=120" in allocation
    assert "--gpu-slices" not in worker and "--gpu-time-limit" not in worker
    assert worker[-2:] == ["--coverage-angle", "41"]


def test_scripts_start_with_dashboard_run_defaults(launch, monkeypatch):
    """Shared Python defaults supply omitted controls for standalone scripts without a saved JSON."""
    for key in ("EPISODES", "SEED", "MAX_STEPS", "CONTINUOUS"):
        monkeypatch.delenv(key, raising=False)
    for script in ("run_batch.sbatch", "run_webrtc.sh"):
        result, _, _, worker = launch(script, allocated="shard:user:4", SCENE_SOURCE="", GROUP1_SCENE_MODE="",
                                      GROUP1_SCENE_USD="")
        assert result.returncode == 0, result.stdout + result.stderr
        values = [worker[worker.index(flag) + 1] for flag in
                  ("--scene-source", "--group1-scene-mode", "--display-speed")]
        assert values == ["group1", "jwst", "4"]
        for flag in ("--episodes", "--seed", "--max-steps", "--continuous"):
            assert flag not in worker
        args, config = _resolve_worker_run(worker)
        assert (args.episodes, args.seed, args.max_steps, config["continuous"]) == (1, 20260904, 8000, True)


@pytest.fixture
def saved_run_config(tmp_path, monkeypatch):
    """Give each shell case non-default saved controls and no inherited environment overrides."""
    from interface.run_config import defaults

    for key in ("EPISODES", "SEED", "MAX_STEPS", "CONTINUOUS"):
        monkeypatch.delenv(key, raising=False)
    config = defaults()
    config.update(episodes=3, seed=73, episode_length_steps=9200, continuous=False)
    path = tmp_path / "saved run config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _resolve_worker_run(worker, config_file=None):
    """Resolve the real transported arguments on the host without importing or starting Isaac."""
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    parser = build_parser()
    for flag in ("--viz", "--device", "--kit_args"):
        parser.add_argument(flag)
    parser.add_argument("--livestream", type=int)
    args = parser.parse_args(worker[worker.index("launchers.run_autonomous") + 1:])
    if config_file is not None:
        assert Path(args.run_config).name == config_file.name
        # Git Bash transports a POSIX path; Python on the Windows host uses the original host path.
        args.run_config = str(config_file)
    return args, apply_to_args(args)


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
def test_saved_run_controls_survive_omitted_environment(launch, launcher, saved_run_config):
    """An absent environment option cannot become a default CLI override of the saved JSON."""
    result, _, _, worker = launch(launcher, allocated="shard:user:4", RUN_CONFIG=saved_run_config.name)
    assert result.returncode == 0, result.stdout + result.stderr
    for flag in ("--episodes", "--seed", "--max-steps", "--continuous"):
        assert flag not in worker
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert (args.episodes, args.seed, args.max_steps, config["continuous"]) == (3, 73, 9200, False)


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("equals_form", [False, True])
def test_terminal_run_config_keeps_saved_controls(launch, launcher, equals_form, saved_run_config):
    """Both terminal config spellings preserve a path with spaces and receive no implicit control overrides."""
    arguments = (["--run-config=" + saved_run_config.as_posix()] if equals_form
                 else ["--run-config", saved_run_config.as_posix()])
    result, _, _, worker = launch(launcher, allocated="shard:user:4", args=arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker[-len(arguments):] == arguments
    for flag in ("--episodes", "--seed", "--max-steps", "--continuous"):
        assert flag not in worker
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert (args.episodes, args.seed, args.max_steps, config["continuous"]) == (3, 73, 9200, False)


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("environment,expected", [
    ({"EPISODES": "5"}, (5, 73, 9200)),
    ({"SEED": "91"}, (3, 91, 9200)),
    ({"MAX_STEPS": "9400"}, (3, 73, 9400)),
])
def test_one_environment_override_preserves_other_saved_controls(
        launch, launcher, environment, expected, saved_run_config):
    """Each saved control independently survives when a different environment option is supplied."""
    result, _, _, worker = launch(
        launcher, allocated="shard:user:4", RUN_CONFIG=saved_run_config.name, **environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert (args.episodes, args.seed, args.max_steps) == expected
    assert config["continuous"] is False and "--continuous" not in worker


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("continuous", ["0", "1"])
def test_explicit_environment_overrides_saved_run(launch, launcher, continuous, saved_run_config):
    """Explicit controls and abort/gate diagnostics survive the wrappers and native JSON resolution."""
    result, _, _, worker = launch(
        launcher, allocated="shard:user:4", RUN_CONFIG=saved_run_config.name,
        EPISODES="5", SEED="91", MAX_STEPS="9400", CONTINUOUS=continuous,
        ABORT_EVERY="2", ABORT_TRIGGER_STEP="700", GATE_MIN_EPISODES="4", REQUIRE_GREEN="1",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert (args.episodes, args.seed, args.max_steps, config["continuous"]) == (5, 91, 9400, continuous == "1")
    assert (args.abort_every, args.abort_trigger_step, args.gate_min_episodes, args.require_green) == (2, 700, 4, True)


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("with_final_edit", [False, True])
def test_terminal_controls_override_environment_and_set_applies_last(
        launch, launcher, with_final_edit, saved_run_config):
    """Terminal flags follow generated environment arguments, and shared --set edits keep final priority."""
    arguments = ["--continuous", "1", "--episodes", "7", "--seed", "111", "--max-steps", "9500"]
    if with_final_edit:
        arguments.extend(["--set", "continuous=false"])
    result, _, _, worker = launch(
        launcher, allocated="shard:user:4", args=arguments, RUN_CONFIG=saved_run_config.name,
        EPISODES="5", SEED="91", MAX_STEPS="9400", CONTINUOUS="0",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker[-len(arguments):] == arguments
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert (args.episodes, args.seed, args.max_steps) == (7, 111, 9500)
    assert config["continuous"] is not with_final_edit


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("continuous", ["", "2", "true", "yes", "-1", "1 "])
def test_invalid_continuous_environment_stops_before_worker(launch, launcher, continuous):
    """An explicitly empty or invalid value fails before allocation or a Python worker starts."""
    allocated = "shard:user:4" if launcher == "run_batch.sbatch" else None
    result, allocation, step, worker = launch(launcher, allocated=allocated, CONTINUOUS=continuous)
    assert result.returncode == 64 and "CONTINUOUS must be 0 or 1" in result.stderr
    assert not allocation and not step and not worker


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
@pytest.mark.parametrize("selection", ["saved_json", "environment", "terminal", "terminal_over_environment"])
def test_option_b_survives_real_shell_and_resolves_selected_capture_paths(
        launch, tmp_path, monkeypatch, launcher, selection, saved_run_config):
    """JSON/env/trailing CLI B choices must reach native path resolution without injected A roots or U2."""
    from interface.isaac.isaac_simulation_adapter import _configure_output_paths

    for name in ("GROUP2_OPTION", "GROUP2_MANUAL_STORAGE_ROOT", "U2_HANDOFF_ROOT"):
        monkeypatch.delenv(name, raising=False)
    selected_root = tmp_path / "selected output"
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(selected_root))
    saved = json.loads(saved_run_config.read_text(encoding="utf-8"))
    saved["capture"]["option"] = "optionB" if selection == "saved_json" else "optionA"
    saved["u2_handoff"] = False
    saved_run_config.write_text(json.dumps(saved), encoding="utf-8")
    environment = {
        "RUN_CONFIG": saved_run_config.name, "RUN_OUTPUT_ROOT": selected_root.as_posix(), "OUT_DIR": "",
        "SCENE_SOURCE": "group1", "GROUP1_SCENE_MODE": "jwst", "U2_HANDOFF_ROOT": "",
        "GROUP2_STORAGE_ROOT": "", "GROUP2_RETENTION_ROOT": "",
    }
    if selection == "environment":
        environment["GROUP2_OPTION"] = "B"
    elif selection == "terminal_over_environment":
        environment["GROUP2_OPTION"] = "A"
    terminal = ["--group2-option", "B"] if selection.startswith("terminal") else []
    result, _, _, worker = launch(launcher, allocated="shard:user:4", args=terminal, **environment)
    assert result.returncode == 0, result.stdout + result.stderr
    if terminal:
        assert worker[-len(terminal):] == terminal
    elif selection == "saved_json":
        assert "--group2-option" not in worker
    # These empty transport fields intentionally defer defaults until the final selector is resolved.
    for flag in ("--group2-storage-root", "--group2-retention-root", "--u2-handoff-root"):
        assert worker[worker.index(flag) + 1] == ""
    args, config = _resolve_worker_run(worker, saved_run_config)
    assert args.group2_option == config["capture"]["option"] == "optionB"
    assert config["capture"]["semantic_gt"] is True
    assert config["capture"]["enabled"] is (launcher == "run_webrtc.sh")
    assert args.u2_handoff is False
    _configure_output_paths(args)
    expected = selected_root / "group2/optionB"
    assert Path(args.group2_storage_root) == expected / "auto_capture" / args.run_id
    assert Path(args.group2_retention_root) == expected / "auto_capture"
    assert Path(args.group2_manual_storage_root) == expected / "manual_capture" / args.run_id
    assert args.u2_handoff_root == ""
    assert not (selected_root / "group2").exists()  # Resolution alone creates no capture/GT directories.
