"""Train a small BC MLP from qualified episode shards with seed-disjoint validation and test sets.

This CPU/GPU numerical training module never starts Isaac. Held-out action errors are diagnostics;
only a separate physical rollout can establish closed-loop flight quality.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.p2_dataset import load_demonstrations, reframe_demonstrations
from autonomous.behavior_cloning.bc_model import BCNetwork, CHECKPOINT_SCHEMA, FEATURE_SCHEMA, FRAME_SIZE
from autonomous.behavior_cloning.automl_settings import DEFAULT_LEARNING_RATE
from autonomous.evaluation.training_provenance import bc_training_environment, write_training_sidecar


def split_episodes(episodes: list[dict], seed: int) -> dict[str, list[dict]]:
    """Keep every episode sharing an initial-state seed in one split; never split neighboring control rows."""
    seeds = np.asarray(sorted({episode["seed"] for episode in episodes}), dtype=np.int64)
    if len(seeds) < 3:
        raise ValueError("BC training requires at least three qualified independent seeds for train/validation/test")
    np.random.default_rng(seed).shuffle(seeds)
    heldout = max(1, int(len(seeds) * 0.15))
    groups = {"validation": set(seeds[:heldout]), "test": set(seeds[heldout:2 * heldout]),
              "train": set(seeds[2 * heldout:])}
    return {name: [episode for episode in episodes if episode["seed"] in values] for name, values in groups.items()}


class PreparedTrainingData:
    """Own one verified dataset/split and at most one history-length tensor cache per training job."""

    def __init__(self, dataset, split_seed):
        """Validate shards once, retain immutable current frames, and freeze seed-disjoint partitions."""
        self.source = Path(dataset).expanduser().resolve(strict=True)
        self.split_seed = split_seed
        self.manifest_sha256 = hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest()
        self.manifest, episodes = load_demonstrations(self.source)
        if hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest() != self.manifest_sha256:
            raise ValueError("Demonstration manifest changed during loading")
        for entry in episodes:
            entry["features"] = entry["features"][:, -FRAME_SIZE:].copy()
            for name in ("features", "actions", "phases", "steps"):
                entry[name].setflags(write=False)
        frozen = self.manifest.get("frozen_splits")
        if frozen is None:
            self.splits = split_episodes(episodes, split_seed)
        else:
            if set(frozen) != {"train", "validation", "test"}:
                raise ValueError("Aggregated demonstrations require all three frozen seed splits")
            assigned = [seed for seeds in frozen.values() for seed in seeds]
            if (len(assigned) != len(set(assigned)) or set(assigned) != {entry["seed"] for entry in episodes}
                    or any(not seeds for seeds in frozen.values())):
                raise ValueError("Frozen dataset splits must be disjoint and cover every admitted episode")
            self.splits = {name: [entry for entry in episodes if entry["seed"] in seeds]
                           for name, seeds in frozen.items()}
        self.split_report = {}
        for name, selected in self.splits.items():
            phases = np.concatenate([entry["phases"] for entry in selected])
            self.split_report[name] = {
                "seeds": sorted({int(entry["seed"]) for entry in selected}),
                "episodes": [entry["episode"] for entry in selected],
                "samples": sum(entry["samples"] for entry in selected),
                "phase_samples": {str(int(phase)): int((phases == phase).sum()) for phase in np.unique(phases)},
            }
        self._history_steps = None
        self._tensors = {}

    def tensors(self, history_steps, *, include_test=False):
        """Prepare windows lazily; changing history drops the previous cache without changing the split."""
        if type(history_steps) is not int or not 1 <= history_steps <= 32:
            raise ValueError("History length must be between 1 and 32")
        if history_steps != self._history_steps:
            self._tensors.clear()
            self._history_steps = history_steps
        names = ("train", "validation", "test") if include_test else ("train", "validation")
        for name in names:
            if name not in self._tensors:
                episodes = reframe_demonstrations(self.splits[name], history_steps)
                self._tensors[name] = tuple(torch.from_numpy(np.concatenate([entry[key] for entry in episodes]))
                                             for key in ("features", "actions", "phases"))
        return self._tensors


def train_candidate(dataset, output, *, epochs=100, batch_size=256, learning_rate=DEFAULT_LEARNING_RATE,
                    patience=15, seed=20260904, hidden_sizes=(128, 128), device="cpu", balance_phases=True,
                    split_seed=None, history_steps=None, weight_decay=0.0, evaluate_test=True, on_epoch=None,
                    training_data: PreparedTrainingData | None = None) -> dict:
    """Train one MLP configuration; select its best validation epoch and optionally measure reserved test error."""
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size, patience)):
        raise ValueError("epochs, batch_size and patience must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or not 0 <= weight_decay <= 0.1:
        raise ValueError("Weight decay must be between 0 and 0.1")
    split_seed = seed if split_seed is None else split_seed
    data = training_data if training_data is not None else PreparedTrainingData(dataset, split_seed)
    if data.source != Path(dataset).expanduser().resolve() or data.split_seed != split_seed:
        raise ValueError("Prepared training data differs from the requested dataset or split seed")
    manifest = data.manifest
    history_steps = manifest["history_steps"] if history_steps is None else history_steps
    tensors = data.tensors(history_steps, include_test=evaluate_test)
    torch.manual_seed(seed)
    model = BCNetwork(FRAME_SIZE * history_steps, hidden_sizes).to(device)
    train_features, train_actions, train_phases = tensors["train"]
    model.feature_mean.copy_(train_features.mean(dim=0).to(device))
    model.feature_std.copy_(train_features.std(dim=0, unbiased=False).clamp_min(1e-3).to(device))
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if balance_phases:
        counts = torch.bincount(train_phases.long(), minlength=8).clamp_min(1)
        weights = counts[train_phases.long()].double().reciprocal()
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    loader = DataLoader(TensorDataset(train_features, train_actions), batch_size=batch_size,
                        sampler=sampler, shuffle=sampler is None, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for features, targets in loader:
            prediction = model(features.to(device, dtype=torch.float32))
            loss = torch.nn.functional.mse_loss(prediction, targets.to(device, dtype=torch.float32))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite BC loss; no checkpoint was selected")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total += loss.item() * len(features)
        validation = evaluate_actions(model, tensors["validation"], device=device, batch_size=batch_size)
        history.append({"epoch": epoch, "train_mse": total / len(train_features), "validation": validation})
        if validation["mse"] < best_loss:
            best_loss = validation["mse"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_epoch, stale = epoch, 0
        else:
            stale += 1
        atomic_json(output / "training_progress.json", {
            "state": "running", "epoch": epoch, "epochs": epochs, "device": str(device),
            "best_epoch": best_epoch, "best_validation_mse": best_loss, "history": history,
        }, nonfinite="error", sort_keys=True)
        if on_epoch is not None:
            on_epoch(epoch, history[-1])
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    test = evaluate_actions(model, tensors["test"], device=device, batch_size=batch_size) if evaluate_test else None
    payload = {
        "schema": CHECKPOINT_SCHEMA, "feature_schema": FEATURE_SCHEMA, "frame_size": FRAME_SIZE,
        "history_steps": history_steps, "hidden_sizes": list(hidden_sizes), "state_dict": best_state,
        "mission_contract": manifest["mission_contract"], "contract_hash": manifest["contract_hash"],
        "training_source": ("dagger_aggregated_demonstrations" if manifest.get("frozen_splits")
                            else "scripted_truth_demonstrations"), "dataset_manifest_sha256": data.manifest_sha256,
        "teacher": manifest["teacher"], "best_epoch": best_epoch, "splits": copy.deepcopy(data.split_report),
        "planning_parameters": manifest.get("planning_parameters", {}),
        "closed_loop_validation": "not_run",
    }
    provenance_config = manifest.get("provenance", {}).get("run_config")
    payload["training_env"] = bc_training_environment(
        payload, scene=provenance_config.get("scene") if isinstance(provenance_config, dict) else None,
    )
    temporary = output / "policy.pt.tmp"
    torch.save(payload, temporary)
    temporary.replace(output / "policy.pt")
    write_training_sidecar(output / "policy.pt", payload["training_env"])
    report = {key: value for key, value in payload.items() if key != "state_dict"}
    report.update(dataset=str(data.source), seed=seed, split_seed=split_seed, weight_decay=weight_decay,
                  test_status="evaluated" if evaluate_test else "reserved_for_final_selection",
                  learning_rate=learning_rate, batch_size=batch_size,
                  balance_phases=balance_phases, best_validation_mse=best_loss, test=test, history=history)
    atomic_json(output / "training_report.json", report, nonfinite="error", sort_keys=True)
    atomic_json(output / "training_progress.json", {
        "state": "completed", "epoch": epoch, "epochs": epochs, "device": str(device),
        "best_epoch": best_epoch, "best_validation_mse": best_loss, "history": history,
    }, nonfinite="error", sort_keys=True)
    source_config = manifest.get("provenance", {}).get("run_config")
    if source_config is not None:
        replay = copy.deepcopy(source_config)
        replay.update(controller="bc", checkpoint=str(output / "policy.pt"))
        atomic_json(output / "bc_run_config.json", replay, nonfinite="error", sort_keys=True)
    return report


@torch.inference_mode()
def evaluate_actions(model, tensors, *, device, batch_size=256) -> dict:
    """Measure unweighted per-component and per-phase errors on an entire held-out split."""
    model.eval()
    features, actions, phases = tensors
    squared = []
    for start in range(0, len(features), batch_size):
        prediction = model(features[start:start + batch_size].to(device, dtype=torch.float32)).cpu()
        squared.append((prediction - actions[start:start + batch_size]).square())
    errors = torch.cat(squared)
    return {"mse": float(errors.mean()), "force_mse": float(errors[:, :3].mean()),
            "torque_mse": float(errors[:, 3:].mean()),
            "phase_mse": {str(int(phase)): float(errors[phases == phase].mean()) for phase in phases.unique()}}


def evaluate_final_test(dataset, checkpoint, *, device="cpu", batch_size=256):
    """Evaluate the selected checkpoint once using its frozen seed split; never use this to rank candidates."""
    from autonomous.behavior_cloning.bc_model import load_checkpoint

    model, payload = load_checkpoint(checkpoint, device=device)
    manifest, episodes = load_demonstrations(dataset)
    digest = hashlib.sha256((Path(dataset) / "manifest.json").read_bytes()).hexdigest()
    if digest != payload["dataset_manifest_sha256"]:
        raise ValueError("Final test dataset differs from the training source")
    episodes = reframe_demonstrations(episodes, payload["history_steps"])
    test_seeds = set(payload["splits"]["test"]["seeds"])
    selected = [entry for entry in episodes if entry["seed"] in test_seeds]
    tensors = tuple(torch.from_numpy(np.concatenate([entry[key] for entry in selected]))
                    for key in ("features", "actions", "phases"))
    return evaluate_actions(model, tensors, device=device, batch_size=batch_size)
