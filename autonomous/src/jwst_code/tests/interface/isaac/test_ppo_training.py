"""Durability and continuation tests for the native adapter with lightweight runner doubles."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.ppo.training_config import build_runner_config, normalize_request
from interface.isaac import isaac_ppo_training as training


def test_checkpoint_restores_all_states_and_resumes_next_index(tmp_path):
    checkpoint = tmp_path / "model_7.pt"
    checkpoint.write_bytes(b"saved learner state")
    calls = []
    runner = SimpleNamespace(current_learning_iteration=7,
                             alg=SimpleNamespace(learning_rate=.003,
                                                 optimizer=SimpleNamespace(param_groups=[{"lr": .0001}])))
    runner.load = lambda *args, **kwargs: calls.append((args, kwargs))
    loaded = training._restore_checkpoint(runner, checkpoint, "cuda:0")
    assert calls[0][1]["load_cfg"] == {"actor": True, "critic": True, "optimizer": True,
                                       "iteration": True, "rnd": True}
    assert calls[0][1]["strict"] is True
    assert runner.current_learning_iteration == 8
    assert runner.alg.learning_rate == .0001
    assert loaded["iteration"] == 7 and loaded["optimizer_restored"]
    assert loaded["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def test_observed_steps_count_only_successful_native_returns():
    class Base:
        def __init__(self): self.num_envs = 3
        def step(self, value):
            if value == "failure": raise RuntimeError("physics failed")
            return value
    wrapped = training._counting_wrapper(Base)()
    assert wrapped.step("step") == "step"
    with pytest.raises(RuntimeError): wrapped.step("failure")
    assert wrapped.observed_transitions == 3


def test_checkpoint_publication_is_atomic_and_phase_counters_follow_resume(tmp_path):
    manifest = {"state": "running", "initial_iteration": 7}
    wrapped = SimpleNamespace(observed_transitions=32)
    class Base:
        current_learning_iteration = 9
        def save(self, path, infos=None): Path(path).write_bytes(b"complete checkpoint")
    runner = training._recording_runner(Base, tmp_path, manifest, wrapped)()
    checkpoint = tmp_path / "model_9.pt"
    runner.save(str(checkpoint))
    progress = read_json(tmp_path / "progress.json")
    assert checkpoint.read_bytes() == b"complete checkpoint"
    assert progress["completed_iterations"] == 2
    assert progress["transitions"] == 32
    assert progress["latest_checkpoint"] == str(checkpoint)
    assert not list(tmp_path.glob("*.partial"))


def test_failed_save_keeps_previous_checkpoint_and_progress(tmp_path):
    previous = tmp_path / "model_1.pt"
    previous.write_bytes(b"previous durable model")
    atomic_json(tmp_path / "progress.json", {"iteration": 1})
    class Base:
        def save(self, path, infos=None):
            Path(path).write_bytes(b"incomplete")
            raise OSError("disk full")
    runner = training._recording_runner(Base, tmp_path, {"initial_iteration": -1}, None)()
    with pytest.raises(OSError, match="disk full"):
        runner.save(str(previous))
    assert previous.read_bytes() == b"previous durable model"
    assert read_json(tmp_path / "progress.json") == {"iteration": 1}
    assert not list(tmp_path.glob("*.partial"))


def test_resume_inherits_architecture_and_optimizer_recipe(tmp_path):
    checkpoint = tmp_path / "model_3.pt"
    checkpoint.write_bytes(b"example")
    (tmp_path / "params").mkdir()
    request = normalize_request({"hidden_dims": [64, 64], "learning_rate": .001}, environ={})
    original = build_runner_config(request)
    (tmp_path / "params/agent.yaml").write_text(yaml.safe_dump(original), encoding="utf-8")
    request = normalize_request({"checkpoint": str(checkpoint), "iterations": 2}, environ={})
    path, restored = training._agent_configuration(request)
    assert path == checkpoint
    assert restored["actor"]["hidden_dims"] == [64, 64]
    assert restored["algorithm"]["learning_rate"] == .001
    assert restored["max_iterations"] == 2
    assert yaml.safe_load((tmp_path / "params/agent.yaml").read_text()) == original


def test_new_checkpoint_cannot_silently_change_frozen_physics(tmp_path):
    checkpoint = tmp_path / "model_3.pt"
    contract = {"mission": {"mass_kg": 162.1}, "scene": "locked"}
    atomic_json(tmp_path / "training_manifest.json", {"environment": contract})
    training._check_resume_environment(checkpoint, deepcopy(contract))
    with pytest.raises(ValueError, match="physics/scene"):
        training._check_resume_environment(checkpoint, {"mission": {"mass_kg": 144.13}, "scene": "locked"})


def test_resume_physics_compares_json_lists_with_native_dataclass_tuples(tmp_path):
    checkpoint = tmp_path / "model_3.pt"
    contract = {"mission": {"center_of_mass_body_m": (.1, .2, .3),
                            "inertia_tensor_body_kgm2": ((2., 0., 0.), (0., 3., 0.), (0., 0., 4.))}}
    atomic_json(tmp_path / "training_manifest.json", {"environment": contract})
    training._check_resume_environment(checkpoint, contract)
    contract["mission"]["center_of_mass_body_m"] = (.2, .2, .3)
    with pytest.raises(ValueError, match="physics/scene"):
        training._check_resume_environment(checkpoint, contract)


def test_runtime_arguments_use_shared_scene_and_disable_capture():
    request = normalize_request({}, environ={})
    args = training._runtime_arguments(request)
    assert isinstance(args, argparse.Namespace)  # Installed AppLauncher only converts this namespace type.
    assert args.controller == "ppo" and args.scene_source == "group1"
    assert args.headless and not args.enable_cameras and args.livestream == 0
    assert args.visualizer == ["none"] and args.device_explicit
    assert args.max_steps == request["run_config"]["episode_length_steps"]


@pytest.mark.parametrize("failure", [None, "environment", "learning", "interrupt"])
def test_native_lifecycle_preserves_results_and_closes_own_resources(tmp_path, monkeypatch, failure):
    """The whole native adapter is exercised with API doubles, never with an invented physics result."""
    import numpy as np
    import torch
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.isaac import runtime_bootstrap

    calls = []
    cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=1), mission=FreeFlyerConfig())
    class Environment:
        def __init__(self, cfg):
            calls.append("create_environment")
            if failure == "environment": raise RuntimeError("setup failed")
            self.mission_cfg = cfg.mission
        def get_scene_metadata(self): return {"scene_source": "group1", "asset": "locked"}
        def close(self): calls.append("close_environment")
    class Wrapper:
        num_envs, num_actions = 1, 6
        def __init__(self, env, **kwargs): self.env = env
        def get_observations(self): return {"policy": np.zeros((1, 18))}
        def step(self, action): return None
    class Runner:
        def __init__(self, env, config, **kwargs):
            self.env = env
            self.current_learning_iteration = 0
            self.alg = SimpleNamespace(learning_rate=.003,
                                       optimizer=SimpleNamespace(param_groups=[{"lr": .0001}]))
            self.logger = SimpleNamespace(stop_logging_writer=lambda: calls.append("stop_logger"))
            # Mirrors the official library's destructive configuration consumption.
            config["actor"].pop("class_name")
            config["algorithm"].pop("class_name")
        def save(self, path, infos=None):
            Path(path).write_text(json.dumps({"iter": self.current_learning_iteration}), encoding="utf-8")
        def load(self, path, load_cfg=None, strict=True, map_location=None):
            self.current_learning_iteration = json.loads(Path(path).read_text())["iter"]
        def learn(self, num_learning_iterations, init_at_random_ep_len):
            assert init_at_random_ep_len is False
            start = self.current_learning_iteration
            for iteration in range(start, start + num_learning_iterations):
                self.env.step(None)
                self.current_learning_iteration = iteration
                self.save(str(tmp_path / f"model_{iteration}.pt"))
                if failure == "learning": raise RuntimeError("update failed")
                if failure == "interrupt": raise KeyboardInterrupt()
    monkeypatch.setattr(training, "_require_gpu_allocation", lambda *args: None)
    monkeypatch.setattr(training, "check_dependencies", lambda: {"test_double": True})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("ENABLE_CAMERAS", "1")
    monkeypatch.setenv("XR", "1")
    monkeypatch.delenv("KIT_PORTABLE_ROOT", raising=False)
    def prepare(args):
        assert str(tmp_path / "kit_cache") == __import__("os").environ["KIT_PORTABLE_ROOT"]
        args.runtime_metadata = {"cache": str(tmp_path / "kit_cache")}
    monkeypatch.setattr(runtime_bootstrap, "prepare_isaac_runtime", prepare)
    def environment_config(args, run_config):
        assert args.device == "cuda:0"  # AppLauncher's destructive pop below must not alter scene inputs.
        assert args.seed == 50 and run_config["controller"] == "ppo"
        return cfg
    def launch(args):
        # Match AppLauncher's real Namespace-to-dict conversion: a SimpleNamespace
        # would otherwise slip through permissive test doubles and fail on pop().
        launch_args = vars(args).copy() if isinstance(args, argparse.Namespace) else args
        assert launch_args.pop("headless") is True
        assert launch_args.pop("livestream") == 0 and launch_args.pop("enable_cameras") is False
        assert launch_args.pop("device") == "cuda:0"
        assert __import__("os").environ["ENABLE_CAMERAS"] == "0"
        assert __import__("os").environ["XR"] == "0"
        return SimpleNamespace(app=SimpleNamespace(close=lambda: calls.append("close_app")))
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launch))
    monkeypatch.setitem(sys.modules, "isaaclab_rl.rsl_rl", SimpleNamespace(RslRlVecEnvWrapper=Wrapper))
    monkeypatch.setitem(sys.modules, "rsl_rl.runners", SimpleNamespace(OnPolicyRunner=Runner))
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=Environment, build_environment_config=environment_config))
    if failure:
        expected = KeyboardInterrupt if failure == "interrupt" else RuntimeError
        with pytest.raises(expected): training.run_training({"iterations": 2}, tmp_path)
    else:
        result = training.run_training({"iterations": 2}, tmp_path)
        assert result["state"] == "completed" and result["completed_iterations"] == 2
    manifest = read_json(tmp_path / "training_manifest.json")
    assert manifest["state"] == ("interrupted" if failure == "interrupt" else "failed" if failure else "completed")
    assert calls[-1] == "close_app"
    if failure != "environment":
        assert "close_environment" in calls
        assert manifest["transitions"] == (1 if failure else 2)
        assert Path(manifest["latest_checkpoint"]).is_file()
        recipe = yaml.safe_load((tmp_path / "params/agent.yaml").read_text())
        assert recipe["actor"]["class_name"] == "MLPModel"
        assert recipe["algorithm"]["class_name"] == "PPO"
    assert "KIT_PORTABLE_ROOT" not in __import__("os").environ
    assert __import__("os").environ["ENABLE_CAMERAS"] == "1"
    assert __import__("os").environ["XR"] == "1"


def test_training_refuses_the_flight_only_stop_on_the_coverage_target(tmp_path, monkeypatch):
    """Training episodes fly the full budget; the refusal comes before the allocation check, any output and Kit."""
    from interface.run_config import defaults

    monkeypatch.setattr(training, "_require_gpu_allocation", lambda *args: pytest.fail("allocation checked"))
    with pytest.raises(ValueError, match="stop_on_coverage_target is a flight option; PPO training flies the full"):
        training.run_training({"iterations": 2, "run_config": {**defaults(), "stop_on_coverage_target": True}},
                              tmp_path / "run")
    assert not (tmp_path / "run").exists()
    assert normalize_request({}, environ={})["run_config"]["stop_on_coverage_target"] is False


def test_training_bootstrap_does_not_import_torch_before_kit(tmp_path):
    """Fresh interpreter verifies the real pre-application import chain, including shared run configuration."""
    script = """
import os, sys
sys.path.insert(0, sys.argv[1])
from autonomous.ppo.training_config import normalize_request
from interface.isaac.isaac_ppo_training import _runtime_arguments
from interface.isaac import runtime_bootstrap
request = normalize_request({}, environ={})
args = _runtime_arguments(request)
runtime_bootstrap.version = lambda package: 'test-version'
os.environ['KIT_PORTABLE_ROOT'] = sys.argv[2]
runtime_bootstrap.prepare_isaac_runtime(args)
assert 'torch' not in sys.modules, 'Torch loaded before AppLauncher'
assert 'isaaclab' not in sys.modules, 'Isaac imported before AppLauncher'
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[3]),
                             str(tmp_path / "cache")], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
