"""Define BC training choices and the shared TPE sampling helpers for the two AutoML stages."""
from __future__ import annotations

from copy import deepcopy
import math

from autonomous.environment.parameter_settings import CONTROL_GRIDS, snap_control_value


DEFAULT_LEARNING_RATE = 0.0003


TRAINING_PARAMETERS = {
    "learning_rate": {"label": "Learning rate", "kind": "float", "low": 0.0001, "high": 0.001,
                      "step": 0.0001, "log": False, "minimum": 0.0001, "maximum": 0.001,
                      "value": DEFAULT_LEARNING_RATE},
    "hidden_width": {"label": "Hidden layer width", "kind": "categorical", "choices": [32, 64, 128, 256, 512],
                     "allowed": [32, 64, 128, 256, 512], "value": 128},
    "hidden_layers": {"label": "Hidden layers", "kind": "categorical", "choices": [1, 2, 3, 4, 5],
                      "allowed": [1, 2, 3, 4, 5], "value": 2},
    "batch_size": {"label": "Batch size", "kind": "categorical", "choices": [32, 64, 128, 256, 512],
                   "allowed": [32, 64, 128, 256, 512, 1024, 2048], "value": 256},
    "history_steps": {"label": "Causal history frames", "kind": "categorical", "choices": [4, 8, 16, 32],
                      "allowed": [1, 2, 4, 8, 16, 32], "value": 4},
    "weight_decay": {"label": "Weight decay", "kind": "categorical", "choices": [0.0, 0.0001, 0.001],
                     "allowed": [0.0, 0.0001, 0.001], "value": 0.0001},
}


def initial_exploration_sets(total):
    """Allocate initial exploration from the total budget; users only choose the total set count."""
    if type(total) is not int or total < 1:
        raise ValueError("Parameter set count must be a positive integer")
    return min(total, max(2, min(16, math.ceil(total / 3))))


def training_space(overrides=None):
    """Validate quantized/categorical BC choices; data splits and evaluation gates stay fixed."""
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(TRAINING_PARAMETERS):
        raise ValueError("Unknown BC training search parameters")
    result = deepcopy(TRAINING_PARAMETERS)
    for name, item in result.items():
        supplied = overrides.get(name, {})
        allowed = {"value", "low", "high"} if item["kind"] == "float" else {"value", "choices"}
        if not isinstance(supplied, dict) or set(supplied) - allowed:
            raise ValueError(f"Invalid training search settings for {name}")
        item.update(supplied)
        if item["kind"] == "categorical":
            choices = item["choices"]
            if (not isinstance(choices, list) or len(choices) < 2
                    or any(type(n) not in (int, float) or not math.isfinite(n) for n in choices)
                    or len(set(choices)) != len(choices) or set(choices) - set(item["allowed"])
                    or type(item["value"]) not in (int, float) or not math.isfinite(item["value"])
                    or item["value"] not in item["allowed"]
                    or (name != "weight_decay" and any(type(n) is not int for n in [*choices, item["value"]]))):
                raise ValueError(f"Choose at least two supported values for {name}")
            if item["value"] not in choices:
                raise ValueError(f"Starting value must be among {name} choices")
        else:
            if any(type(item[f]) not in (int, float) or not math.isfinite(item[f])
                   or not item["minimum"] <= item[f] <= item["maximum"] for f in ("low", "high", "value")):
                raise ValueError(f"Invalid numeric range for {name}")
            if item["low"] >= item["high"] or not item["low"] <= item["value"] <= item["high"]:
                raise ValueError(f"Invalid search interval for {name}")
            if item.get("step"):
                for field in ("low", "high", "value"):
                    index = item[field] / item["step"]
                    if not math.isclose(index, round(index), rel_tol=1e-10, abs_tol=1e-10):
                        raise ValueError(f"{name} {field} must use increments of {item['step']}")
                    item[field] = round(round(index) * item["step"], 12)
    return result


def suggest_parameters(trial, space):
    """Sample continuous, quantized or categorical choices and return values in native control units."""
    result = {}
    for name, item in space.items():
        if item["kind"] == "categorical":
            result[name] = trial.suggest_categorical(name, item["choices"])
        else:
            grid = CONTROL_GRIDS.get(name)
            if grid:
                # Degree distributions avoid floating-point radian steps truncating the upper endpoint.
                low, high = (round(item[key] * grid["scale"], 12) for key in ("low", "high"))
                chosen = trial.suggest_float(name, low, high, step=grid["step"])
                result[name] = snap_control_value(name, chosen / grid["scale"])
            else:
                options = {"step": item["step"]} if item.get("step") else {"log": item.get("log", False)}
                result[name] = trial.suggest_float(name, item["low"], item["high"], **options)
    return result


def require_optuna():
    """Load the optional search dependency only in an experiment worker, never during API startup."""
    from autonomous.behavior_cloning.runtime_dependencies import enable_learning_packages
    enable_learning_packages()
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("AutoML requires the packages in requirements-learning.txt in the worker runtime") from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna
