"""Save dense, pre-action expert examples separately from flight CSVs and load verified episode shards."""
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
    FEATURE_SCHEMA, FRAME_SIZE, HistoryEncoder, contract_hash, mission_contract,
)


DATASET_SCHEMA = "jwst-bc-demonstrations-v2"
DATASET_SCHEMAS = ("jwst-bc-demonstrations-v1", DATASET_SCHEMA)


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
        if any(received.get(key) != merged.get(key) for key in (
                'contract_hash', 'teacher', 'history_steps', 'planning_parameters', 'admission_policy')):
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

    def __init__(self, directory, mission, controller_config, *, history_steps=4, provenance=None,
                 admission_policy="flight_qualification"):
        """Create a fresh dataset; existing files are never appended or overwritten accidentally."""
        self.directory = Path(directory).expanduser().resolve()
        if admission_policy not in ("flight_qualification", "safe_demonstrations", "dagger_samples"):
            raise ValueError("Unsupported demonstration admission policy")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.encoder = HistoryEncoder(mission, history_steps)
        contract = mission_contract(mission)
        self.manifest = {
            "schema": DATASET_SCHEMA, "feature_schema": FEATURE_SCHEMA, "frame_size": FRAME_SIZE,
            "admission_policy": admission_policy,
            "history_steps": history_steps, "mission_contract": contract, "contract_hash": contract_hash(contract),
            "teacher": {"type": "scripted", "parameters": asdict(controller_config)},
            "state_source": "truth", "action_source": "pre_action_scripted_command",
            "history_action_source": "command_sent_to_actuator",
            "planning_parameters": {name: getattr(mission, name)
                                    for name in ("coverage_half_angle_deg", "nbv_travel_weight", "nbv_goal_tolerance_deg")},
            "coordinate_frame": "target_origin_world_axes", "quaternion_order": "xyzw",
            "provenance": provenance or {}, "episodes": [], "status": "recording",
        }
        self.current = self.pending = None
        self._publish()

    def begin_episode(self, episode: int, seed: int) -> None:
        """Start a new contiguous shard and clear all previous state/action history."""
        if self.current is not None:
            raise RuntimeError("Finish the current BC episode first")
        self.encoder.reset()
        self.current = {"episode": episode, "seed": seed, "features": [], "actions": [], "phases": [], "steps": []}

    def before_action(self, episode: int, seed: int, step: int, inputs: dict, action: torch.Tensor,
                      *, executed_action: torch.Tensor | None = None) -> None:
        """Copy the teacher input and command before physics; commit only after that physical step succeeds."""
        if self.current is None or self.pending is not None:
            raise RuntimeError("BC sample lifecycle mismatch")
        if (episode, seed) != (self.current["episode"], self.current["seed"]) or step != len(self.current["steps"]):
            raise ValueError("BC episode/seed/step mismatch")
        features = self.encoder.encode(inputs)
        if len(features) != 1:
            raise ValueError("The shared flight recorder currently records one Inspector per episode")
        if action.shape != (1, 6) or not torch.isfinite(action).all() or (action.abs() > 1.00001).any():
            raise ValueError("Teacher actions must be finite normalized six-axis commands")
        executed = action if executed_action is None else executed_action
        if executed.shape != (1, 6) or not torch.isfinite(executed).all() or (executed.abs() > 1.00001).any():
            raise ValueError("Executed commands must be finite normalized six-axis actions")
        self.encoder.record_action(executed)
        self.pending = (features[0].cpu().numpy().astype(np.float32, copy=True),
                        action[0].detach().cpu().numpy().astype(np.float32, copy=True),
                        int(torch.as_tensor(inputs["flight_phase"]).reshape(-1)[0]), step)

    def after_step(self, step: int) -> None:
        """Commit the pre-action pair after the corresponding physical step completes."""
        if self.pending is None or self.pending[3] + 1 != step:
            raise ValueError("BC sample does not match completed physics step")
        for key, value in zip(("features", "actions", "phases", "steps"), self.pending, strict=True):
            self.current[key].append(value)
        self.pending = None

    def append_encoded_block(self, *, features, actions, phases, steps) -> None:
        """Commit an owned CPU block encoded on device, after every represented physics step succeeded.

        The batch loop owns causal history; this writer still owns shard shape, step continuity and admission.
        Mixing scalar pending samples with the block interface within an episode is rejected.
        """
        if self.current is None or self.pending is not None:
            raise RuntimeError("BC encoded block lifecycle mismatch")
        arrays = {"features": np.asarray(features, dtype=np.float32),
                  "actions": np.asarray(actions, dtype=np.float32),
                  "phases": np.asarray(phases), "steps": np.asarray(steps)}
        count = len(arrays["steps"])
        expected_start = len(self.current["steps"])
        if (arrays["features"].shape != (count, self.encoder.input_size)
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
        features = np.asarray(current["features"], dtype=np.float32).reshape(-1, self.encoder.input_size)
        actions = np.asarray(current["actions"], dtype=np.float32).reshape(-1, 6)
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, features=features, actions=actions,
                                phases=np.asarray(current["phases"], dtype=np.int64),
                                steps=np.asarray(current["steps"], dtype=np.int64))
        temporary.replace(target)
        admission = assessment.get("demonstration", {})
        dagger = self.manifest["admission_policy"] == "dagger_samples"
        accepted = (admission.get("accepted") is True if self.manifest["admission_policy"] == "safe_demonstrations"
                    else assessment.get("feasible") is True)
        self.manifest["episodes"].append({
            "episode": current["episode"], "seed": current["seed"], "file": filename, "samples": len(features),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "completed": completed,
            "qualified": bool(completed and accepted and len(features)), "assessment": assessment,
            "training_eligible": bool(len(features)) if dagger else bool(completed and accepted and len(features)),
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


def load_demonstrations(directory) -> tuple[dict, list[dict]]:
    """Load only completed qualified shards; verify hashes, shapes, finite values and contiguous control steps."""
    root = Path(directory).expanduser().resolve(strict=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") not in DATASET_SCHEMAS or manifest.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("Unsupported demonstration schema")
    if (manifest.get("schema") == DATASET_SCHEMA
            and manifest.get("admission_policy") not in (
                "flight_qualification", "safe_demonstrations", "dagger_samples", "dagger_aggregate")):
        raise ValueError("Unsupported demonstration admission policy")
    if manifest.get("status") == "recording":
        raise ValueError("Freeze the demonstration dataset before training")
    if manifest.get("contract_hash") != contract_hash(manifest["mission_contract"]):
        raise ValueError("Dataset contract fingerprint mismatch")
    if manifest.get("state_source") != "truth" or manifest.get("action_source") != "pre_action_scripted_command":
        raise ValueError("This training pipeline requires synchronized Scripted truth-state demonstrations")
    history = manifest["history_steps"]
    if type(history) is not int or not 1 <= history <= 32 or manifest.get("frame_size") != FRAME_SIZE:
        raise ValueError("Invalid dataset feature dimensions")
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
            arrays = {key: data[key].copy() for key in ("features", "actions", "phases", "steps")}
        count = entry["samples"]
        if (count < 1 or arrays["features"].shape != (count, FRAME_SIZE * history)
                or arrays["actions"].shape != (count, 6)):
            raise ValueError("Invalid BC feature/action shapes")
        if arrays["phases"].shape != (count,) or arrays["steps"].shape != (count,):
            raise ValueError("Invalid BC episode metadata shapes")
        if not np.array_equal(arrays["steps"], np.arange(count)):
            raise ValueError("Demonstration steps must be contiguous and begin at zero")
        if (not all(np.isfinite(value).all() for value in arrays.values())
                or (np.abs(arrays["actions"]) > 1.00001).any()):
            raise ValueError("Nonfinite/out-of-range BC data")
        if ((arrays["phases"] < 0) | (arrays["phases"] > 7)).any():
            raise ValueError("Invalid demonstration phase")
        episodes.append({**entry, **arrays})
    if not episodes:
        raise ValueError("No qualified completed teacher episodes; inspect the flight assessments first")
    return manifest, episodes


def reframe_demonstrations(episodes, history_steps):
    """Rebuild causal windows from each shard's current frame; reset padding at every episode boundary.

    The last 44 values already contain the previous command, never the action label being predicted.
    This supports existing dense datasets without changing their files or needing another collection.
    """
    if type(history_steps) is not int or not 1 <= history_steps <= 32:
        raise ValueError("History length must be between 1 and 32")
    result = []
    for entry in episodes:
        frames = entry["features"][:, -FRAME_SIZE:]
        padded = np.pad(frames, ((history_steps - 1, 0), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, history_steps, axis=0)
        features = windows.transpose(0, 2, 1).reshape(len(frames), history_steps * FRAME_SIZE).copy()
        result.append({**entry, "features": features})
    return result
