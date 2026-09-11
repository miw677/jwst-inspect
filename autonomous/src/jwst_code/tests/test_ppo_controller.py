"""PPO adapter and shared-loop contracts; Isaac rendering is tested separately."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.controllers import ppo_controller as ppo
from autonomous.mission.definitions import FreeFlyerConfig, TargetRelativeState
from autonomous import run_autonomous as runner


def checkpoint_bundle(tmp_path):
    run = tmp_path / "saved run"
    (run / "params").mkdir(parents=True)
    path = run / "model_18.pt"
    path.write_bytes(b"test fixture; not trained weights")
    config = {"class_name": "OnPolicyRunner", "actor": {"obs_normalization": True}}
    (run / "params/agent.yaml").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_checkpoint_preflight_and_explicit_controller_selection(tmp_path):
    args = runner.build_parser().parse_args([])
    assert args.controller == "scripted" and args.checkpoint == ""
    runner._validate_controller_args(args)
    args.controller = "ppo"
    with pytest.raises(ValueError, match="requires --checkpoint"):
        runner._validate_controller_args(args)
    path = checkpoint_bundle(tmp_path)
    args.checkpoint = str(path)
    runner._validate_controller_args(args)
    assert Path(args.checkpoint).is_absolute()
    args.controller = "scripted"
    with pytest.raises(ValueError, match="requires --controller"):
        runner._validate_controller_args(args)
    (path.parent / "params/agent.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="agent.yaml"):
        ppo.checkpoint_files(path)
    with pytest.raises(FileNotFoundError):
        ppo.checkpoint_files(path.parent / "missing.pt")


def test_default_controller_does_not_import_ppo_backend(monkeypatch):
    mission = FreeFlyerConfig()
    sentinel = object()
    def create(config):
        assert config is mission
        return sentinel
    monkeypatch.setitem(sys.modules, "autonomous.controllers.scripted_controller",
                        SimpleNamespace(ScriptedFlightController=create))
    monkeypatch.setitem(sys.modules, "autonomous.controllers.ppo_controller", None)
    assert runner._create_controller(SimpleNamespace(mission_cfg=mission),
                                     runner.build_parser().parse_args([])) is sentinel


def test_missing_checkpoint_fails_before_simulation_app_starts(monkeypatch):
    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser): pass
        def __init__(self, args): pytest.fail("SimulationApp must not start for missing checkpoint")
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    monkeypatch.setattr(sys, "argv", ["run_autonomous", "--controller", "ppo"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


@pytest.mark.parametrize("empty", ["model_18.pt", "params/agent.yaml"])
def test_empty_ppo_artifacts_are_rejected(tmp_path, empty):
    path = checkpoint_bundle(tmp_path)
    (path.parent / empty).write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        ppo.checkpoint_files(path)


def install_loader_doubles(monkeypatch, *, load_error=None):
    calls = {}
    class Wrapper:
        def __init__(self, environment, **kwargs):
            calls["wrapped"] = environment
            calls["wrapper_options"] = kwargs
    class OnPolicyRunner:
        def __init__(self, wrapper, config, **kwargs):
            calls["config"] = config
            calls["runner_options"] = kwargs
        def load(self, path, **kwargs):
            calls["load"] = (path, kwargs)
            if load_error:
                raise load_error
        def get_inference_policy(self, **kwargs):
            calls["inference"] = kwargs
            return "loaded policy including normalization"
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=json.loads))
    monkeypatch.setitem(sys.modules, "isaaclab_rl.rsl_rl", SimpleNamespace(RslRlVecEnvWrapper=Wrapper))
    monkeypatch.setitem(sys.modules, "rsl_rl.runners", SimpleNamespace(OnPolicyRunner=OnPolicyRunner))
    monkeypatch.setattr(ppo.PPOFlightController, "reset", lambda self: calls.update(reset=True))
    return calls


def test_loader_preserves_saved_config_and_records_actual_artifact_hashes(tmp_path, monkeypatch):
    calls = install_loader_doubles(monkeypatch)
    path = checkpoint_bundle(tmp_path)
    environment = SimpleNamespace(device="cpu", num_envs=1)
    controller = ppo.PPOFlightController(environment, path)
    assert calls["wrapped"] is environment and calls["reset"]
    assert calls["config"]["actor"]["obs_normalization"] is True
    assert calls["load"] == (str(path.resolve()), {"map_location": "cpu"})
    assert calls["runner_options"] == {"log_dir": None, "device": "cpu"}
    assert controller.policy == "loaded policy including normalization"
    assert controller.metadata["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert controller.metadata["uses_navigation_goal"] is False
    assert controller.metadata["uses_pointing_direction"] is False
    assert controller.metadata["policy_quality_verified"] is False


@pytest.mark.parametrize("bad_config", [[], {"class_name": "OtherRunner"}])
def test_loader_rejects_wrong_runner_config(tmp_path, monkeypatch, bad_config):
    calls = install_loader_doubles(monkeypatch)
    path = checkpoint_bundle(tmp_path)
    (path.parent / "params/agent.yaml").write_text(json.dumps(bad_config))
    with pytest.raises(ValueError, match="OnPolicyRunner"):
        ppo.PPOFlightController(SimpleNamespace(device="cpu", num_envs=1), path)
    assert "wrapped" not in calls


def test_weight_load_error_is_not_hidden_by_scripted_fallback(tmp_path, monkeypatch):
    install_loader_doubles(monkeypatch, load_error=RuntimeError("checkpoint shape mismatch"))
    path = checkpoint_bundle(tmp_path)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ppo.PPOFlightController(SimpleNamespace(device="cpu", num_envs=1), path)


def test_actual_torch_inference_uses_supplied_state_and_bounds_all_six_actions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    class Actor:
        def reset(self, mask): self.mask = mask
        def __call__(self, inputs):
            assert not torch.is_grad_enabled()
            return inputs["policy"][:, :6] * 2
    controller = object.__new__(ppo.PPOFlightController)
    controller.device, controller.num_envs, controller.policy = "cpu", 1, Actor()
    controller.reset()
    assert controller.policy.mask.tolist() == [True]
    observation = torch.zeros(1, 18)
    observation[0, :6] = torch.tensor([.2, -.3, .8, -2, .1, -.1])
    action = controller.act(observation, navigation_goal=object(),
                            pointing_direction=object(), inspection_enabled=True)
    torch.testing.assert_close(action, torch.tensor([[.4, -.6, 1., -1., .2, -.2]]))
    assert not torch.equal(action, controller.act(torch.zeros_like(observation)))
    torch.testing.assert_close(observation[0, :6], torch.tensor([.2, -.3, .8, -2, .1, -.1]))


def test_actual_torch_inference_rejects_invalid_inputs_and_outputs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    controller = object.__new__(ppo.PPOFlightController)
    controller.device, controller.num_envs = "cpu", 1
    for invalid in (torch.zeros(1, 17), torch.full((1, 18), float("nan"))):
        with pytest.raises(ValueError):
            controller.act(invalid)
    with pytest.raises(TypeError):
        controller.act(np.zeros((1, 18)))
    for output in (torch.zeros(1, 5), torch.full((1, 6), float("inf")), np.zeros((1, 6))):
        controller.policy = lambda inputs: output
        with pytest.raises(RuntimeError, match="six-action"):
            controller.act(torch.zeros(1, 18))


@pytest.mark.parametrize("capture_enabled", [False, True])
def test_runner_ppo_keeps_episode_capture_and_transition_order(tmp_path, monkeypatch, capture_enabled):
    path = checkpoint_bundle(tmp_path)
    events = []
    class Array(np.ndarray):
        def detach(self): return self
        def cpu(self): return self
    class Environment:
        device, num_envs, step_dt = "cpu", 1, .1
        def __init__(self, cfg): self.mission_cfg = cfg.mission
        def get_scene_metadata(self): return {"visual_target_center_m": [0, 0, 0], "mission_origin_m": [0, 0, 0]}
        def reset(self, seed): self.step_count = 0; return {"policy": np.zeros((1, 18))}, {}
        def set_abort_trigger_step(self, step): pass
        def get_capture_snapshot(self): return {}
        def get_true_state(self):
            return TargetRelativeState(np.array([[35., 0, 0]]), np.array([[0., 0, 0, 1]]), np.zeros((1, 3)), np.zeros((1, 3)))
        def get_controller_inputs(self, observation, *, decision_inputs=None):
            return decision_inputs or {"observation": observation["policy"]}
        def step(self, action):
            events.append("physics")
            np.testing.assert_allclose(action, .25)
            self.step_count += 1
            return {"policy": np.zeros((1, 18))}, 0, np.array([False]), np.array([self.step_count == 2]), {}
        def get_last_telemetry(self): return {"step": self.step_count}
        def close(self): events.append("env_close")
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "autonomous.simulator.isaac_environment",
                        SimpleNamespace(IsaacInspectionEnv=Environment, IsaacInspectionEnvCfg=cfg_factory))
    class Controller:
        def __init__(self, env, checkpoint):
            assert Path(checkpoint) == path.resolve()
            self.metadata = {"checkpoint": str(checkpoint), "uses_navigation_goal": False}
        def reset(self): events.append("reset")
        def act(self, observation, **hints):
            events.append("action")
            assert observation.shape == (1, 18)
            if capture_enabled:
                assert hints.keys() == {"navigation_goal", "pointing_direction", "inspection_enabled"}
                assert observation[0, 0] == pytest.approx(.7)
            return np.full((1, 6), .25).view(Array)
    monkeypatch.setattr(ppo, "PPOFlightController", Controller)
    class Capture:
        def __init__(self, **kwargs): self.output = tmp_path; self.storage = SimpleNamespace(root=tmp_path)
        def begin_episode(self, **kwargs): events.append("begin")
        def capture(self, **kwargs): events.append("capture"); return {"frame_id": kwargs["step"]}
        def record_transition(self, frame, *, action, telemetry):
            events.append("transition")
            assert telemetry["step"] == frame["frame_id"] + 1
        def end_episode(self): events.append("end")
        def close(self): events.append("capture_close")
    from interface_group2 import group2_capture
    monkeypatch.setattr(group2_capture, "Group2Capture", Capture)
    monkeypatch.setattr(runner, "_select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "telemetry_row", lambda row, **kwargs: row)
    # This test isolates controller/capture/physics ordering; recorder persistence
    # is exercised separately with full telemetry rows in test_web_runtime.py.
    class Recorder:
        state, closed = "running", False
        def __init__(self, args, cfg): self.args=args; self.rows=[]; self.summaries=[]
        def begin_episode(self): pass
        def append(self, row): self.rows.append(row)
        def end_episode(self, **kwargs): self.summaries.append({"duration_s": .2, "termination_reason": "timeout"})
        def finish(self, **kwargs): self.closed=True; return {"rows":self.rows,"runtime":self.args.runtime_metadata}
    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    args = runner.build_parser().parse_args(["--controller", "ppo", "--checkpoint", str(path), "--episodes", "2"])
    args.device, args.backend = "cpu", "test_double"
    args.out_dir = str(tmp_path/"run")
    args.group2_factory_root = "test_factory" if capture_enabled else ""
    result = runner._run_isaac(args)
    assert len(result["rows"]) == 4 and result["runtime"]["controller"] == "ppo"
    episode = ["reset", "begin", "capture", "action", "physics", "transition", "capture", "action", "physics", "transition", "end"] if capture_enabled else ["reset", "action", "physics", "action", "physics"]
    assert events == episode * 2 + (["capture_close"] if capture_enabled else []) + ["env_close"]


def test_runner_closes_environment_if_ppo_initialization_fails(tmp_path, monkeypatch):
    path = checkpoint_bundle(tmp_path)
    closed = []
    cfg = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    env = SimpleNamespace(mission_cfg=FreeFlyerConfig(), get_scene_metadata=lambda: {}, close=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "autonomous.simulator.isaac_environment",
                        SimpleNamespace(IsaacInspectionEnv=lambda **kwargs: env, IsaacInspectionEnvCfg=cfg))
    def fail(*args): raise RuntimeError("invalid weights")
    monkeypatch.setattr(runner, "_create_controller", fail)
    args = runner.build_parser().parse_args(["--controller", "ppo", "--checkpoint", str(path)])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match="invalid weights"):
        runner._run_isaac(args)
    assert closed == [True]


@pytest.mark.parametrize("launcher", ["run_batch.sbatch", "run_webrtc.sh"])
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
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CONTROLLER="ppo", PPO_CHECKPOINT="saved run/model_18.pt",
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
    # Default manual paths: a single run directory, scene results, sibling images.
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
    assert output == retention+'/'+identity+'/simple'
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
    assert result.returncode == 66 and "readable PPO_CHECKPOINT" in result.stderr
    assert not log.exists()
