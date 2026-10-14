"""Record which environment a policy was trained in, so every flight and report can say where it came from.

BC checkpoints carry the record inside policy.pt (and a training_env.json beside it); PPO checkpoints are
produced by RSL-RL outside this package, so their record is a training_env.json sidecar written with
launchers.record_training_env. Controllers copy the record into the run manifest's runtime section.
Standard library only: the Dashboard and report import this without Torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import OBSERVATION_VERSION


TRAINING_ENV_SCHEMA = "jwst-training-env-v1"
SIDECAR_NAME = "training_env.json"
# not_in_loop: the policy reads state only, so no renderer output reached it during training.
RENDER_CONDITIONS = ("rasterized", "path_traced", "not_in_loop", "unknown")
SEED_SPLITS = ("train", "validation", "test")


def validate_training_environment(record: dict[str, Any]) -> dict[str, Any]:
    """Check the fields every consumer relies on; extra fields are kept for later schema versions."""
    if not isinstance(record, dict) or record.get("schema") != TRAINING_ENV_SCHEMA:
        raise ValueError(f"Training environment record must use schema {TRAINING_ENV_SCHEMA}")
    if record.get("render_condition") not in RENDER_CONDITIONS:
        raise ValueError(f"render_condition must be one of {RENDER_CONDITIONS}")
    seeds = record.get("seeds", {})
    if not isinstance(seeds, dict) or set(seeds) - set(SEED_SPLITS) or any(
            not isinstance(values, list) or any(type(seed) is not int for seed in values)
            for values in seeds.values()):
        raise ValueError(f"seeds must map {SEED_SPLITS} to lists of integer seeds")
    return record


def bc_training_environment(payload: dict[str, Any], *, scene: str | None = None) -> dict[str, Any]:
    """Describe a BC checkpoint from its own payload; works for checkpoints saved before this record existed."""
    splits = payload.get("splits") or {}
    return validate_training_environment({
        "schema": TRAINING_ENV_SCHEMA, "policy": "bc", "observation": "state",
        "observation_schema": payload.get("feature_schema", "unknown"), "render_condition": "not_in_loop",
        "training_source": payload.get("training_source", "unknown"), "scene": scene,
        "dataset_manifest_sha256": payload.get("dataset_manifest_sha256"),
        "seeds": {name: [int(seed) for seed in splits[name].get("seeds", [])]
                  for name in SEED_SPLITS if name in splits},
    })


def sidecar_path(checkpoint) -> Path:
    """The record lives beside the checkpoint file."""
    return Path(checkpoint).expanduser().resolve().parent / SIDECAR_NAME


def read_training_sidecar(checkpoint) -> dict[str, Any] | None:
    """Return the validated sidecar for a checkpoint, or None when it has never been recorded."""
    path = sidecar_path(checkpoint)
    if not path.is_file():
        return None
    return validate_training_environment(json.loads(path.read_text(encoding="utf-8")))


def write_training_sidecar(checkpoint, record: dict[str, Any], *, overwrite: bool = False) -> Path:
    """Write a validated record beside the checkpoint; an existing record is replaced only on request."""
    path = sidecar_path(checkpoint)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")
    validate_training_environment(record)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    return path


def ppo_training_environment(checkpoint) -> dict[str, Any]:
    """Return the PPO sidecar record, or an explicit 'unknown' record so reports never guess."""
    return read_training_sidecar(checkpoint) or {
        "schema": TRAINING_ENV_SCHEMA, "policy": "ppo", "observation": "state",
        "observation_schema": OBSERVATION_VERSION, "render_condition": "unknown",
        "training_source": "unrecorded", "scene": None, "seeds": {},
    }
