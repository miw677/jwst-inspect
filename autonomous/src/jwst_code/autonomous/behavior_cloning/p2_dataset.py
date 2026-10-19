"""Save dense, pre-action expert examples separately from flight CSVs and load verified episode shards.

A shard row stores the policy inputs of one control step (observation, phase and planner guidance) with the
teacher's clean command; the feature frame is derived from those inputs at load and flight time.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from autonomous.evaluation.artifact_io import atomic_json

from autonomous.behavior_cloning.bc_model import (
    INPUT_SCHEMA, INPUT_SIZE, FeatureEncoder, contract_hash, mission_contract,
)


DATASET_SCHEMA = "jwst-bc-demonstrations-v3"
# Earlier datasets stored causal windows of 44-value frames (newest frame last); each frame held the same policy
# inputs followed by six previous-command columns. Those recordings remain usable as stored inputs.
LEGACY_SCHEMAS = ("jwst-bc-demonstrations-v1", "jwst-bc-demonstrations-v2")
LEGACY_FEATURE_SCHEMA, LEGACY_FRAME_SIZE, LEGACY_ACTION_COLUMNS = "jwst-bc-state-history-v1", 44, 6
IDENTITY_KEYS = ("contract_hash", "teacher", "input_schema", "planning_parameters", "admission_policy")


def merge_demonstration_batches(sources, output, *, resume=False):
    """Join isolated native case recordings in requested order, preserving admission and shard hashes."""
    output = Path(output)
    sources = list(map(Path, sources))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not resume:
        raise FileExistsError(output)
    merged = None
    shards = []
    for source in sources:
        received = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        if received.get('status') != 'completed':
            raise ValueError('Cannot publish incomplete parallel demonstrations')
        if merged is None:
            merged = {**received, 'episodes': [], 'parallel_sources': list(map(str, sources))}
        if any(received.get(key) != merged.get(key) for key in IDENTITY_KEYS):
            raise ValueError('Parallel demonstrations have different teacher or state contracts')
        for entry in received['episodes']:
            number = len(merged['episodes']) + 1
            name = f'episode_{number:05d}.npz'
            file = (source / entry['file']).resolve(strict=True)
            if not file.is_relative_to(source.resolve()):
                raise ValueError('Demonstration shard escapes its source directory')
            if hashlib.sha256(file.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Parallel demonstration shard hash changed')
            shards.append((file, name))
            merged['episodes'].append({**entry, 'episode': number, 'file': name})
    if merged is None:
        raise ValueError('No demonstration batches to merge')
    if output.exists():
        existing = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        if existing != merged:
            raise ValueError('Existing merged dataset belongs to different committed case outputs')
        for entry in merged['episodes']:
            if hashlib.sha256((output / entry['file']).read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Existing merged demonstration shard hash changed')
        return
    # A crash never exposes half of a dataset at the public target. The temporary sibling is diagnostic only.
    temporary = Path(tempfile.mkdtemp(prefix=f'.{output.name}_merge_', dir=output.parent))
    for file, name in shards:
        shutil.copyfile(file, temporary / name)
    atomic_json(temporary / 'manifest.json', merged, nonfinite="error", sort_keys=True)
    temporary.rename(output)


class DemonstrationWriter:
    """Record one Scripted teacher, one fixed dynamics contract and independently saved episode arrays."""

    def __init__(self, directory, mission, controller_config, *, provenance=None,
                 admission_policy="flight_qualification"):
        """Create a fresh dataset; existing files are never appended or overwritten accidentally."""
        self.directory = Path(directory).expanduser().resolve()
        if admission_policy not in ("flight_qualification", "safe_demonstrations", "dagger_samples"):
            raise ValueError("Unsupported demonstration admission policy")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.encoder = FeatureEncoder(mission)
        contract = mission_contract(mission)
        self.manifest = {
            "schema": DATASET_SCHEMA, "input_schema": INPUT_SCHEMA, "input_size": INPUT_SIZE,
            "admission_policy": admission_policy,
            "mission_contract": contract, "contract_hash": contract_hash(contract),
            "teacher": {"type": "scripted", "parameters": asdict(controller_config)},
            "state_source": "truth", "action_source": "pre_action_scripted_command",
            "planning_parameters": {name: getattr(mission, name)
                                    for name in ("coverage_half_angle_deg", "nbv_travel_weight", "nbv_goal_tolerance_deg")},
            "coordinate_frame": "target_origin_world_axes", "quaternion_order": "xyzw",
            "provenance": provenance or {}, "episodes": [], "status": "recording",
        }
        self.current = self.pending = None
        self._publish()

    def begin_episode(self, episode: int, seed: int) -> None:
        """Start a new contiguous shard."""
        if self.current is not None:
            raise RuntimeError("Finish the current BC episode first")
        self.current = {"episode": episode, "seed": seed, "inputs": [], "actions": [], "phases": [], "steps": []}

    def before_action(self, episode: int, seed: int, step: int, inputs: dict, action: torch.Tensor) -> None:
        """Copy the policy inputs and the teacher's command before physics; commit after that step succeeds."""
        if self.current is None or self.pending is not None:
            raise RuntimeError("BC sample lifecycle mismatch")
        if (episode, seed) != (self.current["episode"], self.current["seed"]) or step != len(self.current["steps"]):
            raise ValueError("BC episode/seed/step mismatch")
        packed = self.encoder.pack(inputs)
        if len(packed) != 1:
            raise ValueError("The shared flight recorder currently records one Inspector per episode")
        if action.shape != (1, 6) or not torch.isfinite(action).all() or (action.abs() > 1.00001).any():
            raise ValueError("Teacher actions must be finite normalized six-axis commands")
        self.pending = (packed[0].cpu().numpy().astype(np.float32, copy=True),
                        action[0].detach().cpu().numpy().astype(np.float32, copy=True),
                        int(torch.as_tensor(inputs["flight_phase"]).reshape(-1)[0]), step)

    def after_step(self, step: int) -> None:
        """Commit the pre-action pair after the corresponding physical step completes."""
        if self.pending is None or self.pending[3] + 1 != step:
            raise ValueError("BC sample does not match completed physics step")
        for key, value in zip(("inputs", "actions", "phases", "steps"), self.pending, strict=True):
            self.current[key].append(value)
        self.pending = None

    def append_encoded_block(self, *, inputs, actions, phases, steps) -> None:
        """Commit an owned CPU block packed on device, after every represented physics step succeeded.

        The batch loop owns device batching; this writer still owns shard shape, step continuity and admission.
        Mixing scalar pending samples with the block interface within an episode is rejected.
        """
        if self.current is None or self.pending is not None:
            raise RuntimeError("BC encoded block lifecycle mismatch")
        arrays = {"inputs": np.asarray(inputs, dtype=np.float32),
                  "actions": np.asarray(actions, dtype=np.float32),
                  "phases": np.asarray(phases), "steps": np.asarray(steps)}
        count = len(arrays["steps"])
        expected_start = len(self.current["steps"])
        if (arrays["inputs"].shape != (count, INPUT_SIZE)
                or arrays["actions"].shape != (count, 6)
                or arrays["phases"].shape != (count,)
                or not np.array_equal(arrays["steps"], np.arange(expected_start, expected_start + count))):
            raise ValueError("Invalid encoded demonstration block shape or step sequence")
        if (not all(np.isfinite(value).all() for value in arrays.values())
                or (np.abs(arrays["actions"]) > 1.00001).any()
                or not np.equal(arrays["phases"], arrays["phases"].astype(np.int64)).all()
                or ((arrays["phases"] < 0) | (arrays["phases"] > 7)).any()):
            raise ValueError("Invalid encoded demonstration block values")
        for name, values in arrays.items():
            self.current[name].extend(values.copy())

    def end_episode(self, *, completed: bool, assessment: dict) -> None:
        """Publish an episode shard and its qualification; incomplete/unsafe examples remain excluded by default."""
        if self.current is None:
            return
        current = self.current
        filename = f"episode_{current['episode']:05d}.npz"
        target = self.directory / filename
        temporary = target.with_suffix(".tmp")
        inputs = np.asarray(current["inputs"], dtype=np.float32).reshape(-1, INPUT_SIZE)
        actions = np.asarray(current["actions"], dtype=np.float32).reshape(-1, 6)
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, inputs=inputs, actions=actions,
                                phases=np.asarray(current["phases"], dtype=np.int64),
                                steps=np.asarray(current["steps"], dtype=np.int64))
        temporary.replace(target)
        admission = assessment.get("demonstration", {})
        dagger = self.manifest["admission_policy"] == "dagger_samples"
        accepted = (admission.get("accepted") is True if self.manifest["admission_policy"] == "safe_demonstrations"
                    else assessment.get("feasible") is True)
        self.manifest["episodes"].append({
            "episode": current["episode"], "seed": current["seed"], "file": filename, "samples": len(inputs),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "completed": completed,
            "qualified": bool(completed and accepted and len(inputs)), "assessment": assessment,
            "training_eligible": bool(len(inputs)) if dagger else bool(completed and accepted and len(inputs)),
            "sample_source": "bc_rollout_teacher_labels" if dagger else "scripted_rollout",
            "teacher_intervention_steps": 0,
            "recovery_perturbation": assessment.get("recovery_perturbation"),
            "rejection_reasons": (admission.get("reasons", ["incomplete_or_unassessed"])
                                  if not completed or not accepted else []),
        })
        self.current = self.pending = None
        self._publish()

    def close(self, *, status: str) -> None:
        """Preserve a partial shard after interruption and finalize the dataset status without deleting evidence."""
        if self.current is not None:
            self.end_episode(completed=False, assessment={"feasible": False, "reason": status})
        self.manifest["status"] = status
        self._publish()

    def _publish(self) -> None:
        """Replace the manifest only after referenced episode files have been written."""
        atomic_json(self.directory / "manifest.json", self.manifest, nonfinite="error", sort_keys=True)


def stored_input_layout(manifest) -> tuple[str, int, slice]:
    """Return the shard array name, its row width and the columns holding the policy inputs for this manifest."""
    schema = manifest.get("schema")
    if schema == DATASET_SCHEMA:
        if manifest.get("input_schema") != INPUT_SCHEMA or manifest.get("input_size") != INPUT_SIZE:
            raise ValueError("Invalid dataset input dimensions")
        return "inputs", INPUT_SIZE, slice(None)
    if schema in LEGACY_SCHEMAS:
        history = manifest.get("history_steps")
        if (manifest.get("feature_schema") != LEGACY_FEATURE_SCHEMA or manifest.get("frame_size") != LEGACY_FRAME_SIZE
                or type(history) is not int or not 1 <= history <= 32):
            raise ValueError("Invalid dataset feature dimensions")
        return "features", LEGACY_FRAME_SIZE * history, slice(-LEGACY_FRAME_SIZE, -LEGACY_ACTION_COLUMNS)
    raise ValueError("Unsupported demonstration schema")


def load_demonstrations(directory) -> tuple[dict, list[dict]]:
    """Load only completed qualified shards; verify hashes, shapes, finite values and contiguous control steps.

    Every returned episode carries ``inputs`` (count, INPUT_SIZE) beside its actions, phases and steps.
    """
    root = Path(directory).expanduser().resolve(strict=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    array_name, width, columns = stored_input_layout(manifest)
    if (manifest.get("schema") != "jwst-bc-demonstrations-v1"
            and manifest.get("admission_policy") not in (
                "flight_qualification", "safe_demonstrations", "dagger_samples", "dagger_aggregate")):
        raise ValueError("Unsupported demonstration admission policy")
    if manifest.get("status") == "recording":
        raise ValueError("Freeze the demonstration dataset before training")
    if manifest.get("contract_hash") != contract_hash(manifest["mission_contract"]):
        raise ValueError("Dataset contract fingerprint mismatch")
    if manifest.get("state_source") != "truth" or manifest.get("action_source") != "pre_action_scripted_command":
        raise ValueError("This training pipeline requires synchronized Scripted truth-state demonstrations")
    episodes, identifiers = [], set()
    for entry in manifest["episodes"]:
        dagger_sample = (manifest.get("admission_policy") in ("dagger_samples", "dagger_aggregate")
                         and entry.get("sample_source") == "bc_rollout_teacher_labels")
        if dagger_sample:
            if entry.get("training_eligible") is not True:
                continue
        elif not entry["qualified"] or not entry["completed"]:
            continue
        if manifest.get("admission_policy") == "safe_demonstrations":
            admission = entry.get("assessment", {}).get("demonstration", {})
            if admission.get("accepted") is not True or admission.get("reasons") != []:
                raise ValueError("Demonstration admission contradicts the recorded decision")
        if entry["episode"] in identifiers:
            raise ValueError("Duplicate episode identity")
        identifiers.add(entry["episode"])
        path = (root / entry["file"]).resolve(strict=True)
        if path.parent != root or path.suffix != ".npz":
            raise ValueError("Episode shard must be a direct child of the dataset directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Episode shard hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in (array_name, "actions", "phases", "steps")}
        count = entry["samples"]
        if (count < 1 or arrays[array_name].shape != (count, width)
                or arrays["actions"].shape != (count, 6)):
            raise ValueError("Invalid BC input/action shapes")
        if arrays["phases"].shape != (count,) or arrays["steps"].shape != (count,):
            raise ValueError("Invalid BC episode metadata shapes")
        if not np.array_equal(arrays["steps"], np.arange(count)):
            raise ValueError("Demonstration steps must be contiguous and begin at zero")
        if (not all(np.isfinite(value).all() for value in arrays.values())
                or (np.abs(arrays["actions"]) > 1.00001).any()):
            raise ValueError("Nonfinite/out-of-range BC data")
        if ((arrays["phases"] < 0) | (arrays["phases"] > 7)).any():
            raise ValueError("Invalid demonstration phase")
        arrays["inputs"] = np.ascontiguousarray(arrays.pop(array_name)[:, columns])
        episodes.append({**entry, **arrays})
    if not episodes:
        raise ValueError("No qualified completed teacher episodes; inspect the flight assessments first")
    return manifest, episodes
