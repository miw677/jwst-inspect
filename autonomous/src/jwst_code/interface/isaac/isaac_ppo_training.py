"""Train PPO against the existing Isaac/PhysX task, with durable checkpoint evidence.

Only this adapter starts Kit and imports RSL-RL. The learning recipe and recovery
supervision live in autonomous.ppo; no alternative mission or physics loop is copied.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from autonomous.environment.definitions import ACTION_SIZE, OBSERVATION_SIZE, OBSERVATION_VERSION
from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.ppo.training_config import build_runner_config, check_dependencies, normalize_request


def run_training(request: dict, output: Path) -> dict:
    """Run additional learner updates in a verified GPU allocation and preserve all completed checkpoints."""
    request = normalize_request(request)
    output = Path(output).expanduser().resolve()
    _require_gpu_allocation(output, request)
    dependencies = check_dependencies()
    if (output / "training_manifest.json").exists() or (output / "params/agent.yaml").exists():
        raise ValueError("Training output already contains a run; choose a new directory to retain its checkpoints")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint, agent_config = _agent_configuration(request)
    args = _runtime_arguments(request)
    from interface.isaac.runtime_bootstrap import prepare_isaac_runtime

    if os.environ.get("KIT_PORTABLE_ROOT"):
        prepare_isaac_runtime(args)
    else:
        os.environ["KIT_PORTABLE_ROOT"] = str(output / "kit_cache")
        try:
            prepare_isaac_runtime(args)
        finally:
            os.environ.pop("KIT_PORTABLE_ROOT", None)
    manifest = {
        "schema": "jwst-ppo-training-v1", "state": "starting", "training_policy": "ppo",
        "request": request, "dependencies": dependencies, "runtime": args.runtime_metadata,
        "source_sha256": _source_fingerprints(),
        "observation_version": OBSERVATION_VERSION, "observation_size": OBSERVATION_SIZE,
        "action_size": ACTION_SIZE, "policy_quality_verified": False,
        "initial_iteration": -1, "iteration": -1, "completed_iterations": 0, "transitions": 0,
        "latest_checkpoint": None, "loaded_checkpoint": None,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "resume_semantics": ("Restore learner and optimizer; start a fresh simulation episode, "
                             "not an exact trajectory replay"),
    }
    atomic_json(output / "training_manifest.json", manifest)
    started = time.monotonic()
    application = environment = runner = None
    try:
        from isaaclab.app import AppLauncher

        # The installed AppLauncher mutates input dictionaries and camera/XR
        # environment variables override false kwargs. Keep this state-only
        # worker headless without changing the shared scene arguments.
        render_environment = {name: os.environ.get(name) for name in ("ENABLE_CAMERAS", "XR")}
        try:
            os.environ.update(ENABLE_CAMERAS="0", XR="0")
            launcher = AppLauncher(deepcopy(vars(args)))
        finally:
            for name, original in render_environment.items():
                if original is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = original
        application = launcher.app
        import torch
        import yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from interface.isaac.isaac_physx_bridge import IsaacInspectionEnv, build_environment_config

        if not torch.cuda.is_available():
            raise RuntimeError("The allocated PPO worker has no usable CUDA device")
        _check_runner_api(OnPolicyRunner)
        # Validation used Scripted only to avoid demanding an inference model
        # before training. Native mission assembly uses the actual PPO defaults.
        cfg = build_environment_config(args, {**request["run_config"], "controller": "ppo"})
        cfg.scene.num_envs = request["num_envs"]
        cfg.log_dir = str(output)
        environment = IsaacInspectionEnv(cfg=cfg)
        contract = json.loads(json.dumps({
            "observation_version": OBSERVATION_VERSION, "observation_size": OBSERVATION_SIZE,
            "action_size": ACTION_SIZE, "mission": asdict(environment.mission_cfg),
            "scene": environment.get_scene_metadata(),
        }, allow_nan=False))
        _check_resume_environment(checkpoint, contract)
        manifest["environment"] = contract
        params = output / "params"
        params.mkdir()
        # RSL-RL consumes class_name entries via pop(). Save an untouched recipe
        # before runner construction so every model remains directly replayable.
        (params / "agent.yaml").write_text(yaml.safe_dump(agent_config, sort_keys=False), encoding="utf-8")
        atomic_json(params / "run_config.json", request["run_config"])
        atomic_json(params / "environment.json", contract)
        wrapped = _counting_wrapper(RslRlVecEnvWrapper)(environment, clip_actions=1.)
        obs = wrapped.get_observations()["policy"]
        if obs.shape[-1] != OBSERVATION_SIZE or wrapped.num_actions != ACTION_SIZE:
            raise RuntimeError("PPO requires the shared 18-observation / 6-action task contract")
        Runner = _recording_runner(OnPolicyRunner, output, manifest, wrapped)
        runner = Runner(wrapped, deepcopy(agent_config), log_dir=str(output), device=request["device"])
        if checkpoint is not None:
            loaded = _restore_checkpoint(runner, checkpoint, request["device"])
            manifest.update(initial_iteration=loaded["iteration"], iteration=loaded["iteration"],
                            loaded_checkpoint=loaded)
        manifest["state"] = "running"
        atomic_json(output / "training_manifest.json", manifest)
        atomic_json(output / "progress.json", manifest)
        runner.learn(num_learning_iterations=request["iterations"], init_at_random_ep_len=False)
        # A logger configuration error must not report training success without a saved model.
        if not manifest["latest_checkpoint"] or manifest["completed_iterations"] != request["iterations"]:
            raise RuntimeError("PPO did not publish the requested completed learner updates and checkpoint")
        manifest["state"] = "completed"
    except KeyboardInterrupt:
        manifest["state"] = "interrupted"
        raise
    except BaseException as exc:
        manifest.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        if runner is not None:
            # Only observed successful env.step calls count; they may exceed the
            # latest durable checkpoint if cancellation happened during a rollout.
            manifest["transitions"] = runner.env.observed_transitions
            if manifest["state"] != "completed":
                try:
                    runner.logger.stop_logging_writer()
                except Exception:
                    pass
        try:
            atomic_json(output / "training_manifest.json", manifest)
            atomic_json(output / "progress.json", manifest)
        finally:
            try:
                if environment is not None:
                    environment.close()
            finally:
                if application is not None:
                    application.close()
    return manifest


def _require_gpu_allocation(output, request):
    """Verify ownership and allocated shards using the same scheduler check as other native workers."""
    from gpu.slurm_jobs import SlurmJobs

    jobs = SlurmJobs(output, Path(__file__).resolve().parents[2])
    jobs.enable_existing_allocation()
    if not jobs.allocation:
        raise RuntimeError("Native PPO training requires a verified Slurm GPU allocation")
    jobs.validate_allocation(request["run_config"]["gpu_slices"], 1)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This launcher supports one PPO training process; "
                         "distributed workers require separate adaptation")


def _runtime_arguments(request):
    """Supply shared scene and application options without invoking a flight controller."""
    from interface.isaac.isaac_scene_loader import DEFAULT_SIMPLE_SCENE_USD

    config = request["run_config"]
    return argparse.Namespace(
        headless=True, livestream=0, enable_cameras=False, device=request["device"], device_explicit=True,
        visualizer=["none"], visualizer_explicit=True, kit_args="",
        scene_source=config["scene"], group1_scene_mode=config["group1_scene_mode"],
        scene_usd=str(DEFAULT_SIMPLE_SCENE_USD), group1_scene_usd="", target_usd="",
        controller="ppo", display_speed=config["display_speed"], seed=request["seed"],
        max_steps=config["episode_length_steps"], experiment_plan=None,
    )


def _agent_configuration(request):
    """Use a fresh recipe, or restore the checkpoint's exact model/algorithm with explicit runtime limits."""
    if not request["checkpoint"]:
        return None, build_runner_config(request)
    import yaml
    from autonomous.controllers.ppo_controller import checkpoint_files

    checkpoint, agent_file = checkpoint_files(request["checkpoint"])
    config = yaml.safe_load(agent_file.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("class_name") != "OnPolicyRunner"
            or config.get("actor", {}).get("class_name") != "MLPModel"
            or config.get("critic", {}).get("class_name") != "MLPModel"
            or config.get("algorithm", {}).get("class_name") != "PPO"):
        raise ValueError("Resume requires the current RSL-RL actor/critic PPO recipe beside its explicit checkpoint")
    config.update(device=request["device"], seed=request["seed"], num_steps_per_env=request["steps_per_env"],
                  max_iterations=request["iterations"], save_interval=request["save_interval"], logger="tensorboard")
    if config.get("clip_actions") != 1.:
        raise ValueError("Resume checkpoint uses a different normalized action range")
    if config["algorithm"].get("rnd_cfg") or config["algorithm"].get("symmetry_cfg"):
        raise ValueError("Resume of RND/symmetry recipes is outside this state-only PPO trainer")
    if request["steps_per_env"] * request["num_envs"] < 2 * config["algorithm"]["num_mini_batches"]:
        raise ValueError("Resume rollout is too small for the saved number of PPO minibatches")
    return checkpoint, config


def _check_runner_api(runner_type):
    """Fail clearly if the installed runner no longer has the verified all-state load interface."""
    parameters = inspect.signature(runner_type.load).parameters
    if not {"load_cfg", "strict", "map_location"}.issubset(parameters):
        raise RuntimeError("Unsupported RSL-RL runner load API; "
                           "native PPO adaptation must be verified for this runtime")


def _check_resume_environment(checkpoint, current):
    """Prevent a new model from silently resuming under different task physics or pinned assets."""
    if checkpoint is None:
        return
    prior = read_json(checkpoint.parent / "training_manifest.json", {})
    previous = prior.get("environment")
    if previous is not None and previous != json.loads(json.dumps(current, allow_nan=False)):
        raise ValueError("Resume checkpoint physics/scene contract differs from the requested environment")


def _restore_checkpoint(runner, checkpoint, device):
    """Restore actor, critic, embedded normalizers and optimizer; continue after its last completed index."""
    digest = _sha256(checkpoint)
    runner.load(str(checkpoint), load_cfg={"actor": True, "critic": True, "optimizer": True,
                                          "iteration": True, "rnd": True}, strict=True, map_location=device)
    if _sha256(checkpoint) != digest:
        raise RuntimeError("Resume checkpoint changed while it was being loaded")
    iteration = int(runner.current_learning_iteration)
    if iteration < 0:
        raise ValueError("Resume checkpoint has an invalid learner iteration")
    runner.current_learning_iteration = iteration + 1
    # Adaptive PPO stores its current LR in optimizer groups. Restore the scalar
    # as well, otherwise the next update starts from the recipe's original LR.
    runner.alg.learning_rate = float(runner.alg.optimizer.param_groups[0]["lr"])
    return {"path": str(checkpoint), "sha256": digest, "iteration": iteration,
            "optimizer_restored": True, "normalizers_restored": True}


def _counting_wrapper(base):
    """Count actual native vector steps without changing RSL-RL's observation or action adaptation."""
    class RecordingEnvironment(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observed_transitions = 0

        def step(self, actions):
            result = super().step(actions)
            self.observed_transitions += self.num_envs
            return result

    return RecordingEnvironment


def _recording_runner(base, output, manifest, wrapped):
    """Make each official checkpoint atomic, then publish progress after the complete bytes exist."""
    class RecordingRunner(base):
        def save(self, path, infos=None):
            target = Path(path)
            temporary = target.with_suffix(target.suffix + ".partial")
            try:
                super().save(str(temporary), infos)
                with temporary.open("r+b") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            iteration = int(self.current_learning_iteration)
            manifest.update(iteration=iteration, completed_iterations=iteration - manifest["initial_iteration"],
                            transitions=wrapped.observed_transitions,
                            checkpoint_transitions=wrapped.observed_transitions,
                            latest_checkpoint=str(target), checkpoint_sha256=_sha256(target))
            atomic_json(output / "training_manifest.json", manifest)
            atomic_json(output / "progress.json", manifest)

    return RecordingRunner


def _sha256(path):
    """Hash a saved checkpoint without loading or duplicating the model in GPU memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_fingerprints():
    """Record uncommitted physics/configuration sources as well as dependency versions and asset identities."""
    root = Path(__file__).resolve().parents[2]
    sources = {*root.joinpath("autonomous/environment").glob("*.py"),
               *root.joinpath("interface/group1").glob("*.py"),
               root / "interface/run_config.py", root / "interface/isaac/isaac_physx_bridge.py",
               root / "interface/isaac/runtime_bootstrap.py",
                root / "interface/isaac/isaac_scene_loader.py",
               root / "autonomous/ppo/training_config.py", Path(__file__)}
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(sources)}
