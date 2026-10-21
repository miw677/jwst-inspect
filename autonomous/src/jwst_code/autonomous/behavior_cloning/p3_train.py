"""Train a small BC MLP from qualified episode shards with seed-disjoint validation and test sets.

This CPU/GPU numerical training module never starts Isaac. Held-out action errors are diagnostics;
only a separate physical rollout can establish closed-loop flight quality.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.p2_dataset import load_demonstrations
from autonomous.behavior_cloning.bc_model import (
    BCNetwork, CHECKPOINT_SCHEMA, FEATURE_SCHEMA, FRAME_SIZE, INPUT_SCHEMA, FeatureEncoder, guided_rows,
    mission_from_contract,
)
from autonomous.behavior_cloning.expert_relabel import relabel_perturbed_rows, relabel_settings
from autonomous.behavior_cloning.feedback_probes import probe_feedback_sensitivity, probe_row_indices
from autonomous.behavior_cloning.automl_settings import DEFAULT_LEARNING_RATE
from autonomous.behavior_cloning.training_data import DeviceTrainingData
from autonomous.behavior_cloning.training_checkpoint import (
    TrainingInterrupted, atomic_torch_save, capture_random_state, cpu_snapshot,
    load_training_checkpoint, restore_random_state, save_training_checkpoint, training_identity,
    training_stop_requested, training_initialization, require_initial_epoch_replay,
)
from autonomous.behavior_cloning.workflow_checkpoint import run_lock
from autonomous.evaluation.training_provenance import (
    bc_training_environment, read_training_sidecar, write_training_sidecar,
)


# Training objective. Each command component's error is divided by that component's RMS in the training split,
# so small attitude torques (about 1% of full scale) count as much as forces. Rare flight phases, and the rarer
# viewpoint-guided rows of each phase, are oversampled by the inverse square root of their row count instead of
# being equalized with the dominant Total inspection rows.
TRAINING_OBJECTIVE = "component_scaled_mse_v1"
ACTION_SCALE_FLOOR = 0.005    # normalized command units; a nearly silent component is not upweighted beyond this
PHASE_BALANCE_POWER = 0.5     # sampling weight of a row = (training rows in its stratum) ** -PHASE_BALANCE_POWER
BALANCE_STRATA = "phase_x_guided"   # stratum = flight phase x viewpoint-guided (bc_model.guided_rows)


def action_error_scale(actions):
    """Return each command component's training-split RMS, floored, as the error scale of the objective."""
    return actions.double().square().mean(dim=0).sqrt().clamp_min(ACTION_SCALE_FLOOR).float()


def phase_sampling_weights(phases, guided=None):
    """Oversample rare strata (phase, or phase x ``guided`` (N,) bool) by the inverse square root of their row
    count; Total inspection keeps most draws. Without guided rows the weights equal the phase-only ones."""
    strata = phases.long() + (8 * guided.long() if guided is not None else 0)
    counts = torch.bincount(strata, minlength=16).clamp_min(1)
    return counts[strata].double().pow(-PHASE_BALANCE_POWER)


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
    """Own one verified dataset/split, its derived feature frames, the expert-relabelled copies and one device tensor
    cache per training job."""

    def __init__(self, dataset, split_seed):
        """Validate shards once, derive immutable feature frames from the stored inputs, freeze seed-disjoint splits
        and relabel a seeded sample of each learning split."""
        self.source = Path(dataset).expanduser().resolve(strict=True)
        self.split_seed = split_seed
        self.manifest_sha256 = hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest()
        self.manifest, episodes = load_demonstrations(self.source)
        if hashlib.sha256((self.source / "manifest.json").read_bytes()).hexdigest() != self.manifest_sha256:
            raise ValueError("Demonstration manifest changed during loading")
        # The same derivation runs at flight time from the flight configuration, which this contract reproduces.
        self.encoder = FeatureEncoder(mission_from_contract(self.manifest["mission_contract"]))
        for entry in episodes:
            entry["features"] = self.encoder.frame(torch.from_numpy(entry["inputs"])).numpy()
            for name in ("inputs", "features", "actions", "phases", "steps", "polar_cap"):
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
            guided = guided_rows(torch.from_numpy(np.concatenate([entry["features"] for entry in selected]))).numpy()
            self.split_report[name] = {
                "seeds": sorted({int(entry["seed"]) for entry in selected}),
                "episodes": [entry["episode"] for entry in selected],
                "samples": sum(entry["samples"] for entry in selected),
                "phase_samples": {str(int(phase)): int((phases == phase).sum()) for phase in np.unique(phases)},
                "guided_samples": {str(int(phase)): int((phases[guided] == phase).sum())
                                   for phase in np.unique(phases[guided])},
            }
        # Stage 3 learns from the recorded rows plus expert-relabelled copies of a seeded sample of them (see
        # expert_relabel): the copies make the gains identifiable that the teacher's own flights hide. Validation
        # copies never descend from the rows the feedback gate perturbs; rows() stays recorded-only.
        self.relabelled = {}
        teacher_parameters = self.manifest["teacher"]["parameters"]
        for index, name in enumerate(("train", "validation")):
            inputs, phases, polar = (self.rows(name, key) for key in ("inputs", "phases", "polar_cap"))
            exclude = probe_row_indices(phases, inputs, polar) if name == "validation" else None
            copies, labels, phases, report = relabel_perturbed_rows(
                self.encoder, teacher_parameters, inputs, phases,
                generator=torch.Generator().manual_seed(split_seed + index + 1), exclude=exclude, polar_cap=polar)
            self.relabelled[name] = (self.encoder.frame(copies), labels, phases)
            self.split_report[name]["relabelled"] = report
        self._tensors = {}
        self._device_data = None
        self._device_key = None

    def rows(self, split, key):
        """Concatenate one stored array (inputs, actions, phases, steps, polar_cap) over a split's recorded
        episodes only."""
        return np.concatenate([entry[key] for entry in self.splits[split]])

    def tensors(self, *, include_test=False):
        """Prepare split tensors lazily: recorded rows first, then the relabelled copies (train and validation);
        the test split holds recorded rows only and is materialized only for the final evaluation."""
        names = ("train", "validation", "test") if include_test else ("train", "validation")
        for name in names:
            if name not in self._tensors:
                recorded = tuple(torch.from_numpy(self.rows(name, key)) for key in ("features", "actions", "phases"))
                copies = self.relabelled.get(name)
                self._tensors[name] = (recorded if copies is None else
                                       tuple(torch.cat((real, extra)) for real, extra in zip(recorded, copies)))
        return self._tensors

    def device_data(self, device, mode="auto", memory_workers=1, memory_budget_bytes=None):
        """Reuse one device cache per worker; test rows stay on CPU until final evaluation."""
        tensors = self.tensors()
        key = (str(torch.device(device)), mode, memory_workers, memory_budget_bytes)
        if self._device_key != key:
            self._device_data = None
            self._device_data = DeviceTrainingData(tensors, device, mode, memory_workers, memory_budget_bytes)
            self._device_key = key
        return self._device_data


def train_candidate(dataset, output, *, epochs=100, batch_size=256, learning_rate=DEFAULT_LEARNING_RATE,
                    patience=15, seed=20260904, hidden_sizes=(128, 128), device="cpu", balance_phases=True,
                    split_seed=None, weight_decay=0.0, evaluate_test=True, on_epoch=None,
                    training_data: PreparedTrainingData | None = None, resume=False, continue_from=None,
                    training_data_device="auto", checkpoint_every=1, stop_requested=None, memory_workers=1,
                    memory_budget_bytes=None, continue_from_sha256=None) -> dict:
    """Train or explicitly resume complete epochs; continuation starts a distinct experiment from parent weights."""
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size, patience)):
        raise ValueError("epochs, batch_size and patience must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or not 0 <= weight_decay <= 0.1:
        raise ValueError("Weight decay must be between 0 and 0.1")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    output = Path(output).expanduser().resolve()
    if output.exists() and not resume:
        raise FileExistsError(f"Training output already exists; explicitly request resume: {output}")
    output.mkdir(parents=True, exist_ok=resume)
    with run_lock(output, name="training.lock"):
        return _train_candidate(dataset, output, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
            patience=patience, seed=seed, hidden_sizes=hidden_sizes, device=device, balance_phases=balance_phases,
            split_seed=split_seed, weight_decay=weight_decay, evaluate_test=evaluate_test,
            on_epoch=on_epoch, training_data=training_data, resume=resume, continue_from=continue_from,
            training_data_device=training_data_device, checkpoint_every=checkpoint_every, stop_requested=stop_requested,
            memory_workers=memory_workers, memory_budget_bytes=memory_budget_bytes,
            continue_from_sha256=continue_from_sha256)


def _train_candidate(dataset, output, *, epochs, batch_size, learning_rate, patience, seed, hidden_sizes, device,
                     balance_phases, split_seed, weight_decay, evaluate_test, on_epoch,
                     training_data, resume, continue_from, training_data_device, checkpoint_every, stop_requested,
                     memory_workers, memory_budget_bytes, continue_from_sha256):
    """Own one model lifecycle under the output writer lock; only complete validated epochs can be committed."""
    split_seed = seed if split_seed is None else split_seed
    data = training_data if training_data is not None else PreparedTrainingData(dataset, split_seed)
    if data.source != Path(dataset).expanduser().resolve() or data.split_seed != split_seed:
        raise ValueError("Prepared training data differs from the requested dataset or split seed")
    manifest = data.manifest
    tensors = data.tensors()
    initialization = training_initialization(output) if resume else None
    has_index = (output / "checkpoints/index.json").exists()
    if resume and not has_index:
        require_initial_epoch_replay(output, initialization)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    model = BCNetwork(hidden_sizes).to(device)
    train_features, _, train_phases = tensors["train"]
    parent = initialization["parent"] if initialization is not None else None
    if initialization is not None and continue_from is not None:
        requested = Path(continue_from).expanduser().resolve()
        if parent is None or parent["path"] not in (str(requested), str(requested / "policy.pt")):
            raise ValueError("Continuation parent changed from the recorded training initialization")
    if parent is not None and continue_from_sha256 is not None and parent["sha256"] != continue_from_sha256:
        raise ValueError("Continuation parent hash differs from the submitted training initialization")
    if not has_index:
        parent_source = parent["path"] if parent is not None else continue_from
        if parent_source is not None:
            loaded = _load_continuation(model, parent_source, hidden_sizes, manifest["contract_hash"])
            if parent is not None and loaded != parent:
                raise ValueError("Continuation parent changed before the initial checkpoint committed")
            if continue_from_sha256 is not None and loaded["sha256"] != continue_from_sha256:
                raise ValueError("Continuation parent changed since submission")
            parent = loaded
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if balance_phases:
        weights = phase_sampling_weights(train_phases, guided_rows(train_features))
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    # Keep DataLoader's CPU generator consumption and sampler semantics, but gather the rows on their device.
    loader = DataLoader(TensorDataset(torch.arange(len(train_features))), batch_size=batch_size,
                        sampler=sampler, shuffle=sampler is None, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    mode = training_data_device
    if initialization is not None and mode == "auto":
        mode = initialization["identity"]["numerical"]["training_data_device"]
    supply = data.device_data(device, mode, memory_workers, memory_budget_bytes)
    saved_statistics = (tuple(torch.tensor(value, dtype=torch.float32) for value in initialization["normalization"])
                        if initialization is not None else None)
    feature_mean, feature_std = supply.normalization(saved_statistics)
    model.feature_mean.copy_(feature_mean.to(device))
    model.feature_std.copy_(feature_std.to(device))
    # The error scale describes the recorded commands; relabelled copies (large deliberate errors) do not widen it.
    # The feature statistics, by contrast, come from the train tensor as trained (recorded rows and kept copies);
    # the gate and its data-support figures read recorded rows only.
    scale = action_error_scale(torch.from_numpy(data.rows("train", "actions")))
    objective = {"loss": TRAINING_OBJECTIVE, "action_scale": scale.tolist(), "action_scale_floor": ACTION_SCALE_FLOOR,
                 "action_scale_rows": "recorded_train_rows",
                 "phase_balance_power": PHASE_BALANCE_POWER if balance_phases else None,
                 "balance_strata": BALANCE_STRATA if balance_phases else None}
    scale = scale.to(device)
    recipe = {"epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate, "patience": patience,
              "seed": seed, "split_seed": split_seed, "hidden_sizes": list(hidden_sizes), "weight_decay": weight_decay,
              "balance_phases": balance_phases, "evaluate_test": evaluate_test, "objective": objective,
              "relabel": relabel_settings()}
    identity = training_identity(data, recipe, device, supply.residency, (feature_mean, feature_std), parent)
    if initialization is not None:
        training_initialization(output, identity=identity)
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    best_epoch, completed_epoch = 0, 0
    if resume and has_index:
        recovered = load_training_checkpoint(output, identity)
        model.load_state_dict(recovered["model"])
        optimizer.load_state_dict(recovered["optimizer"])
        best_loss, best_state = recovered["best_loss"], recovered["best_model"]
        best_epoch, stale, history = recovered["best_epoch"], recovered["stale"], recovered["history"]
        completed_epoch, parent = recovered["epoch"], recovered.get("parent")
        restore_random_state(recovered["rng"], generator)
        # Reconcile a crash after epoch commit but before reporting/pruning; replay also detects mismatched reports.
        if on_epoch is not None:
            for metrics in history:
                on_epoch(metrics["epoch"], metrics)
    if initialization is None:
        training_initialization(output, identity=identity, parent=parent, normalization=(feature_mean, feature_std))

    def commit(epoch, improved=False):
        """Snapshot the current completed epoch before callbacks can prune, stop or fail."""
        save_training_checkpoint(output, {
            "identity": identity, "epoch": epoch, "model": cpu_snapshot(model.state_dict()),
            "optimizer": cpu_snapshot(optimizer.state_dict()), "rng": capture_random_state(generator),
            "best_loss": best_loss, "best_model": best_state, "best_epoch": best_epoch,
            "stale": stale, "history": history, "parent": parent,
        }, improved=improved)

    if not (output / "checkpoints/index.json").is_file():
        commit(0)
    for epoch in range(completed_epoch + 1, epochs + 1):
        if stale >= patience:
            break
        if training_stop_requested(stop_requested):
            commit(completed_epoch)
            _training_progress(output, "interrupted", completed_epoch, epochs, device, best_epoch,
                               best_loss, history, supply)
            raise TrainingInterrupted("BC training stopped at a complete epoch boundary")
        model.train()
        total = torch.zeros((), device=device)
        for (indices,) in loader:
            features, targets, _ = supply.batch("train", indices)
            prediction = model(features.float())
            loss = ((prediction - targets.float()) / scale).square().mean()
            _require_finite(loss, "Nonfinite BC loss; previous complete epoch remains recoverable")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            _require_finite(norm, "Nonfinite BC gradient; previous complete epoch remains recoverable")
            optimizer.step()
            total.add_(loss.detach() * len(features))
        validation = evaluate_actions(model, tensors["validation"], device=device, batch_size=batch_size,
                                      supply=supply, action_scale=scale,
                                      recorded_rows=data.split_report["validation"]["samples"])
        # train_mse and the selection value (best_validation_mse) are the scaled objective over the recorded
        # validation rows and their relabelled copies; validation["recorded"] keeps the recorded-only figure, and
        # validation also keeps the raw mse, force/torque and per-phase errors as diagnostics.
        history.append({"epoch": epoch, "train_mse": float(total.cpu()) / len(train_features),
                        "validation": validation})
        improved = validation["scaled_mse"] < best_loss
        if improved:
            best_loss = validation["scaled_mse"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_epoch, stale = epoch, 0
        else:
            stale += 1
        completed_epoch = epoch
        stopped = training_stop_requested(stop_requested)
        if epoch % checkpoint_every == 0 or improved or stale >= patience or epoch == epochs or stopped:
            commit(epoch, improved)
        _training_progress(output, "interrupted" if stopped else "running", epoch, epochs, device,
                           best_epoch, best_loss, history, supply)
        if on_epoch is not None:
            on_epoch(epoch, history[-1])
        if stopped:
            raise TrainingInterrupted("BC training stopped at a complete epoch boundary")
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    test = (evaluate_actions(model, data.tensors(include_test=True)["test"],
                             device=device, batch_size=batch_size, action_scale=scale) if evaluate_test else None)
    # Offline error cannot see feedback gains; the probes compare the model's response to perturbed held-out
    # states with the memoryless teacher's and gate publication (feedback_probes.require_feedback_gate).
    feedback = probe_feedback_sensitivity(
        model, data.encoder, manifest["teacher"]["parameters"], data.rows("validation", "inputs"),
        data.rows("validation", "phases"), data.rows("validation", "actions"), device=device,
        support_inputs=data.rows("train", "inputs"), support_phases=data.rows("train", "phases"),
        polar_cap=data.rows("validation", "polar_cap"))
    payload = {
        "schema": CHECKPOINT_SCHEMA, "feature_schema": FEATURE_SCHEMA, "frame_size": FRAME_SIZE,
        "input_schema": INPUT_SCHEMA, "hidden_sizes": list(hidden_sizes), "state_dict": best_state,
        "training_objective": objective, "training_relabel": relabel_settings(), "feedback_sensitivity": feedback,
        "mission_contract": manifest["mission_contract"], "contract_hash": manifest["contract_hash"],
        "training_source": ("dagger_aggregated_demonstrations" if manifest.get("frozen_splits")
                            else "scripted_truth_demonstrations"), "dataset_manifest_sha256": data.manifest_sha256,
        "teacher": manifest["teacher"], "best_epoch": best_epoch, "splits": copy.deepcopy(data.split_report),
        "planning_parameters": manifest.get("planning_parameters", {}),
        "closed_loop_validation": "not_run",
        "training_numerical_settings": identity["numerical"],
    }
    if parent is not None:
        payload["continuation_parent"] = parent
    provenance_config = manifest.get("provenance", {}).get("run_config")
    payload["training_env"] = bc_training_environment(
        payload, scene=provenance_config.get("scene") if isinstance(provenance_config, dict) else None,
    )
    # A restart can revisit publication after the sidecar committed but before the final report did.
    # Reuse identical provenance; refuse a changed record before replacing the policy artifact.
    recorded_environment = read_training_sidecar(output / "policy.pt")
    if recorded_environment is not None and recorded_environment != payload["training_env"]:
        raise ValueError("Recorded BC training environment differs from the resumed training artifact")
    atomic_torch_save(output / "policy.pt", payload)
    if recorded_environment is None:
        write_training_sidecar(output / "policy.pt", payload["training_env"])
    report = {key: value for key, value in payload.items() if key != "state_dict"}
    report.update(dataset=str(data.source), seed=seed, split_seed=split_seed, weight_decay=weight_decay,
                  test_status="evaluated" if evaluate_test else "reserved_for_final_selection",
                  learning_rate=learning_rate, batch_size=batch_size,
                  balance_phases=balance_phases, best_validation_mse=best_loss,
                  best_validation_recorded_mse=next((entry["validation"].get("recorded", {}).get("scaled_mse")
                                                     for entry in history if entry["epoch"] == best_epoch), None),
                  test=test, history=history,
                  training_data_device=supply.residency, training_data_bytes=supply.bytes)
    atomic_json(output / "training_report.json", report, nonfinite="error", sort_keys=True)
    _training_progress(output, "completed", completed_epoch, epochs, device, best_epoch, best_loss, history, supply)
    source_config = manifest.get("provenance", {}).get("run_config")
    if source_config is not None:
        replay = copy.deepcopy(source_config)
        replay.update(controller="bc", checkpoint=str(output / "policy.pt"))
        atomic_json(output / "bc_run_config.json", replay, nonfinite="error", sort_keys=True)
    return report


@torch.inference_mode()
def evaluate_actions(model, tensors, *, device, batch_size=256, supply=None, action_scale=None,
                     recorded_rows=None) -> dict:
    """Measure unweighted per-component and per-phase errors on an entire held-out split.

    With the training action scale, ``scaled_mse`` is the same component-scaled objective that training minimizes;
    the raw errors stay comparable with models trained before that objective existed. When the split holds
    relabelled copies after its first ``recorded_rows`` rows, ``recorded`` repeats the errors over those rows only.
    """
    model.eval()
    features, actions, phases = tensors
    scale = (torch.ones(6, device=device) if action_scale is None
             else torch.as_tensor(action_scale, device=device, dtype=torch.float32))
    totals = torch.zeros((8, 8), device=device, dtype=torch.float64)
    recorded = torch.zeros_like(totals) if recorded_rows is not None else None
    for start in range(0, len(features), batch_size):
        selection = slice(start, start + batch_size)
        rows = (supply.batch("validation", selection) if supply is not None
                else tuple(value[selection].to(device) for value in tensors))
        prediction = model(rows[0].float())
        error = prediction - rows[1]
        scaled = (error / scale).square().sum(dim=1, keepdim=True)
        values = torch.cat((error.square().double(), torch.ones((len(error), 1), device=device),
                            scaled.double()), dim=1)
        totals.index_add_(0, rows[2].long(), values)
        if recorded is not None and start < recorded_rows:
            within = min(recorded_rows - start, len(error))
            recorded.index_add_(0, rows[2][:within].long(), values[:within])

    def reduce(table):
        summary = table.cpu().numpy()
        if not np.isfinite(summary).all():
            raise RuntimeError("Nonfinite BC validation error; previous complete epoch remains recoverable")
        count = summary[:, 6].sum()
        reduced = {"rows": int(count), "mse": float(summary[:, :6].sum() / (count * 6)),
                   "force_mse": float(summary[:, :3].sum() / (count * 3)),
                   "torque_mse": float(summary[:, 3:6].sum() / (count * 3)),
                   "phase_mse": {str(phase): float(row[:6].sum() / (row[6] * 6))
                                 for phase, row in enumerate(summary) if row[6] > 0}}
        if action_scale is not None:
            reduced["scaled_mse"] = float(summary[:, 7].sum() / (count * 6))
        return reduced

    result = reduce(totals)
    if recorded is not None:
        result["recorded"] = reduce(recorded)
    return result


def _require_finite(value, message):
    """Keep the per-batch failure guard without reading CUDA scalars back to Python on the success path."""
    finite = torch.isfinite(value)
    if value.is_cuda:
        torch._assert_async(finite, message)
    elif not finite:
        raise RuntimeError(message)


def _training_progress(output, state, epoch, epochs, device, best_epoch, best_loss, history, supply):
    """Publish human-readable progress separately from the authoritative recovery generation."""
    atomic_json(output / "training_progress.json", {
        "state": state, "epoch": epoch, "epochs": epochs, "device": str(device),
        "best_epoch": best_epoch, "best_validation_mse": best_loss if math.isfinite(best_loss) else None,
        "history": history, "training_data_device": supply.residency, "training_data_bytes": supply.bytes,
    }, nonfinite="error", sort_keys=True)


def validate_continuation(source, hidden_sizes, contract_hash):
    """Verify a selected parent before submission and return the immutable identity used at worker startup."""
    from autonomous.behavior_cloning.bc_model import model_from_checkpoint

    weights, parent = _read_continuation(source, hidden_sizes, contract_hash)
    # Reuse the inference model owner's strict shape and converted-value checks for either parent format.
    # Preflight must not consume the caller's training RNG while constructing the temporary CPU network.
    with torch.random.fork_rng(devices=[]):
        try:
            model_from_checkpoint({"hidden_sizes": hidden_sizes, "state_dict": weights}, device="cpu")
        except RuntimeError as exc:
            raise ValueError(f"Continuation checkpoint weights are incompatible: {exc}") from exc
    return parent


def _load_continuation(model, source, hidden_sizes, contract_hash):
    """Warm-start compatible parent weights; optimizer, sampler and epoch counters remain fresh."""
    weights, parent = _read_continuation(source, hidden_sizes, contract_hash)
    model.load_state_dict(weights)
    return parent


def _read_continuation(source, hidden_sizes, contract_hash):
    """Read and validate parent weights once, rejecting a concurrent edit to their file or committed index."""
    from autonomous.behavior_cloning.bc_model import read_checkpoint

    source = Path(source).expanduser().resolve(strict=True)
    if source.is_dir() and not (source / "checkpoints/index.json").is_file():
        source = (source / "policy.pt").resolve(strict=True)
    identity_path = source / "checkpoints/index.json" if source.is_dir() else source
    digest = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    if source.is_dir():
        saved = load_training_checkpoint(source)
        identity = saved["identity"]
        recipe, weights = identity["recipe"], saved["best_model"]
        if weights is None:
            raise ValueError("Continuation requires at least one completed parent epoch")
        # A parent trained on an older frame has narrower normalization statistics than the current frame.
        compatible = (recipe["hidden_sizes"] == list(hidden_sizes) and identity["contract_hash"] == contract_hash
                      and getattr(weights.get("feature_mean"), "shape", None) == (FRAME_SIZE,))
    else:
        saved = read_checkpoint(source)
        compatible = (saved["hidden_sizes"] == list(hidden_sizes) and saved["contract_hash"] == contract_hash
                      and saved["feature_schema"] == FEATURE_SCHEMA)
        weights = saved["state_dict"]
    if hashlib.sha256(identity_path.read_bytes()).hexdigest() != digest:
        raise ValueError("Continuation parent changed while loading")
    if not compatible:
        raise ValueError("Continuation model architecture, feature frame or mission contract differs")
    return weights, {"path": str(source), "sha256": digest, "optimizer": "reset",
                     "normalization": "current_training_split"}


def evaluate_final_test(dataset, checkpoint, *, device="cpu", batch_size=256):
    """Evaluate the selected checkpoint once using its frozen seed split; never use this to rank candidates."""
    from autonomous.behavior_cloning.bc_model import load_checkpoint

    model, payload = load_checkpoint(checkpoint, device=device)
    manifest, episodes = load_demonstrations(dataset)
    digest = hashlib.sha256((Path(dataset) / "manifest.json").read_bytes()).hexdigest()
    if digest != payload["dataset_manifest_sha256"]:
        raise ValueError("Final test dataset differs from the training source")
    encoder = FeatureEncoder(mission_from_contract(manifest["mission_contract"]))
    test_seeds = set(payload["splits"]["test"]["seeds"])
    selected = [entry for entry in episodes if entry["seed"] in test_seeds]
    tensors = (encoder.frame(torch.from_numpy(np.concatenate([entry["inputs"] for entry in selected]))),
               *(torch.from_numpy(np.concatenate([entry[key] for entry in selected])) for key in ("actions", "phases")))
    objective = payload.get("training_objective") or {}
    return evaluate_actions(model, tensors, device=device, batch_size=batch_size,
                            action_scale=objective.get("action_scale"))
