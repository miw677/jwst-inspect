"""Validate Christian's PPO recipe before allocating a GPU or importing Isaac.

Adapted from ccoffrant/ab-completion, f1d7360, autonomous/learning/ppo_config.py.
The recipe targets the installed RSL-RL 5 actor/critic API. Environment physics
and the 18-observation / six-wrench-action contract remain owned by the shared task.
"""
from __future__ import annotations

from copy import deepcopy
from importlib import metadata
import math
import os
from pathlib import Path
import re
import sys


DEFAULTS = {
    "iterations": 400, "num_envs": 1, "steps_per_env": 16, "save_interval": 10, "seed": 50,
    "device": "cuda:0", "checkpoint": "", "hidden_dims": [128, 128], "activation": "elu",
    "initial_std": .7, "value_coef": 1., "clip": .2, "entropy_coef": .005, "epochs": 5,
    "minibatches": 4, "learning_rate": .0003, "schedule": "adaptive", "gamma": .99,
    "gae_lambda": .95, "desired_kl": .01, "max_grad_norm": 1.,
}
ENV_NAMES = {
    "iterations": "PPO_ITERATIONS", "num_envs": "PPO_NUM_ENVS", "steps_per_env": "PPO_STEPS_PER_ENV",
    "save_interval": "PPO_SAVE_INTERVAL", "seed": "SEED", "hidden_dims": "PPO_HIDDEN_DIMS",
    "activation": "PPO_ACTIVATION", "initial_std": "PPO_INITIAL_STD", "value_coef": "PPO_VALUE_COEF",
    "clip": "PPO_CLIP", "entropy_coef": "PPO_ENTROPY_COEF", "epochs": "PPO_EPOCHS",
    "minibatches": "PPO_MINIBATCHES", "learning_rate": "PPO_LEARNING_RATE", "schedule": "PPO_SCHEDULE",
    "gamma": "PPO_GAMMA", "gae_lambda": "PPO_GAE_LAMBDA", "desired_kl": "PPO_DESIRED_KL",
    "max_grad_norm": "PPO_MAX_GRAD_NORM",
}


def normalize_request(raw, *, environ=None):
    """Resolve explicit settings over legacy environment defaults and validate a headless training request."""
    from interface.run_config import defaults, refuse_stop_on_target, validate_config

    if not isinstance(raw, dict) or set(raw) - {*DEFAULTS, "run_config"}:
        raise ValueError("Unknown PPO training fields; use the documented training request keys")
    environ = os.environ if environ is None else environ
    request = deepcopy(DEFAULTS)
    for name, variable in ENV_NAMES.items():
        if name not in raw and variable in environ:
            text = environ[variable]
            original = DEFAULTS[name]
            try:
                request[name] = ([int(part) for part in text.split(",")] if name == "hidden_dims"
                                 else type(original)(text))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid {variable}: {text!r}") from exc
    request.update(deepcopy(raw))
    integer_bounds = {"iterations": (1, 1000000), "num_envs": (1, 1024), "steps_per_env": (2, 4096),
                      "save_interval": (1, 1000000), "seed": (0, 2147483647), "epochs": (1, 100),
                      "minibatches": (1, 4096)}
    for name, (minimum, maximum) in integer_bounds.items():
        value = request[name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if request["steps_per_env"] * request["num_envs"] < 2 * request["minibatches"]:
        raise ValueError("Each PPO minibatch needs at least two transitions; "
                         "increase rollout size or reduce minibatches")
    positive = ("initial_std", "learning_rate", "desired_kl", "max_grad_norm")
    for name in (*positive, "value_coef", "clip", "entropy_coef", "gamma", "gae_lambda"):
        value = request[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
        if name in positive and value == 0:
            raise ValueError(f"{name} must be positive")
    if not 0 < request["clip"] < 1 or not 0 < request["gamma"] <= 1 or not 0 <= request["gae_lambda"] <= 1:
        raise ValueError("Require 0 < clip < 1, 0 < gamma <= 1 and 0 <= gae_lambda <= 1")
    dims = request["hidden_dims"]
    if (not isinstance(dims, list) or not 1 <= len(dims) <= 8
            or any(type(n) is not int or not 1 <= n <= 4096 for n in dims)):
        raise ValueError("hidden_dims must contain 1..8 positive layer widths, each at most 4096")
    if request["activation"] not in ("elu", "relu", "selu", "leaky_relu", "tanh", "sigmoid"):
        raise ValueError("Unsupported PPO activation")
    if request["schedule"] not in ("adaptive", "fixed"):
        raise ValueError("PPO schedule must be adaptive or fixed")
    if not isinstance(request["device"], str) or not re.fullmatch(r"cuda(?::\d+)?", request["device"]):
        raise ValueError("Native PPO training requires a CUDA device inside a Slurm GPU allocation")
    if not isinstance(request["checkpoint"], (str, Path)):
        raise ValueError("checkpoint must be an explicit saved model path")
    request["checkpoint"] = str(request["checkpoint"])
    config = deepcopy(raw["run_config"] if "run_config" in raw else defaults())
    # A training run does not select an inference checkpoint. Resolve its shared
    # physical configuration through the normal form, with capture disabled.
    if not isinstance(config, dict):
        raise ValueError("run_config must be a shared run configuration object")
    config.update(controller="scripted", checkpoint="", stream=False, seed=request["seed"])
    config.setdefault("capture", {}).update(enabled=False, archive=False)
    config = validate_config(config)
    if config["inspection_target"] != "whole":
        raise ValueError("PPO training currently supports whole-target inspection only")
    if config["solar_dynamics"]:
        raise ValueError("PPO vector training does not yet support Solar orbital dynamics; "
                         "use JWST/Roman or Solar background")
    # Training episodes fly the full budget; refused here, so submission and the worker refuse it alike.
    refuse_stop_on_target(config, "PPO training")
    request["run_config"] = config
    return request


def build_runner_config(request):
    """Build the verified RSL-RL 5 recipe without importing Kit or mutating the caller's request."""
    model = {"class_name": "MLPModel", "hidden_dims": list(request["hidden_dims"]),
             "activation": request["activation"], "obs_normalization": True}
    return {
        "class_name": "OnPolicyRunner", "seed": request["seed"], "device": request["device"],
        "num_steps_per_env": request["steps_per_env"], "max_iterations": request["iterations"],
        "save_interval": request["save_interval"], "experiment_name": "jwst_inspection_ppo",
        "run_name": "", "logger": "tensorboard", "clip_actions": 1., "check_for_nan": True,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": {**deepcopy(model), "distribution_cfg": {"class_name": "GaussianDistribution",
                                                          "init_std": request["initial_std"], "std_type": "scalar"}},
        "critic": {**deepcopy(model), "distribution_cfg": None},
        "algorithm": {
            "class_name": "PPO", "value_loss_coef": request["value_coef"], "use_clipped_value_loss": True,
            "clip_param": request["clip"], "entropy_coef": request["entropy_coef"],
            "num_learning_epochs": request["epochs"], "num_mini_batches": request["minibatches"],
            "learning_rate": request["learning_rate"], "schedule": request["schedule"],
            "gamma": request["gamma"], "lam": request["gae_lambda"], "desired_kl": request["desired_kl"],
            "max_grad_norm": request["max_grad_norm"], "optimizer": "adam",
            "normalize_advantage_per_mini_batch": False, "share_cnn_encoders": False,
            "rnd_cfg": None, "symmetry_cfg": None,
        },
    }


def check_dependencies():
    """Read runtime distribution metadata without importing Isaac before its application is started."""
    packages = ("torch", "isaacsim", "isaaclab", "isaaclab_rl", "rsl-rl-lib", "tensordict", "PyYAML", "tensorboard")
    versions, locations = {}, {}
    try:
        for name in packages:
            distribution = metadata.distribution(name)
            versions[name] = distribution.version
            locations[name] = str(distribution.locate_file(""))
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"PPO dependency missing in {sys.executable}: {exc}. "
                           "Select the workstation Isaac environment.") from exc
    match = re.match(r"(\d+)\.", versions["rsl-rl-lib"])
    if match is None or int(match[1]) != 5:
        raise RuntimeError("This PPO trainer targets the verified RSL-RL 5 actor/critic API; "
                           "select a compatible runtime")
    return {"python": sys.executable, "python_version": sys.version.split()[0],
            "versions": versions, "locations": locations}
