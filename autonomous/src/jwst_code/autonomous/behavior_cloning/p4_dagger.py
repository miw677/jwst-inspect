"""Aggregate teacher labels on BC-induced states while preserving the original held-out splits.

Every round executes one BC policy through the native runner. Scripted labels those same states without
taking control; safety termination remains active. Failed flights retain their valid pre-action samples.
Only new training seeds are added. Final flight acceptance belongs to stage 5, not to this training stage.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from autonomous.behavior_cloning.flight_cases import selected_scenarios, validate_episode_count
from autonomous.behavior_cloning.p2_dataset import load_demonstrations
from autonomous.behavior_cloning.p3_train import train_candidate
from autonomous.environment.parameter_settings import MISSION_PARAMETER_NAMES
from autonomous.evaluation.artifact_io import atomic_json, read_json


def aggregate_training_data(source, additions, output, splits):
    """Copy verified original/new shards and add only BC rollout seeds to the frozen training partition."""
    base, original = load_demonstrations(source)
    new, collected = load_demonstrations(additions)
    if new.get("admission_policy") != "dagger_samples":
        raise ValueError("DAgger requires teacher-labelled BC rollouts")
    for key in ("contract_hash", "teacher", "planning_parameters"):
        if base.get(key) != new.get(key):
            raise ValueError(f"DAgger sample {key} differs from the original demonstrations")
    frozen = {name: list(value["seeds"]) for name, value in splits.items()}
    if set(frozen) != {"train", "validation", "test"}:
        raise ValueError("DAgger needs the model's original seed-disjoint training split")
    known = {seed for seeds in frozen.values() for seed in seeds}
    added = {episode["seed"] for episode in collected}
    if known & added:
        raise ValueError("DAgger rollout seeds overlap existing training or held-out seeds")
    if {entry["seed"] for entry in original} != known:
        raise ValueError("DAgger dataset differs from the model's frozen split")
    frozen["train"] = sorted(set(frozen["train"]) | added)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {**base, "admission_policy": "dagger_aggregate", "status": "completed", "episodes": [],
                "frozen_splits": frozen, "aggregation": {"source": str(source), "additions": str(additions),
                "teacher_intervention_steps": 0, "selection": "valid_pre_action_samples"}}
    # Current frames preserve actual previous actions. Use one frame in the aggregate and rebuild history
    # causally in training; a model may have selected a different history length than the original collection.
    import numpy as np
    from autonomous.behavior_cloning.bc_model import FRAME_SIZE

    manifest["history_steps"] = 1
    for directory, episodes in ((Path(source), original), (Path(additions), collected)):
        for entry in episodes:
            number = len(manifest["episodes"]) + 1
            name = f"episode_{number:05d}.npz"
            destination = output / name
            np.savez_compressed(destination, features=entry["features"][:, -FRAME_SIZE:],
                                actions=entry["actions"], phases=entry["phases"], steps=entry["steps"])
            metadata = {key: value for key, value in entry.items()
                        if key not in ("features", "actions", "phases", "steps")}
            manifest["episodes"].append({**metadata, "episode": number, "file": name,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "source_episode": entry["episode"], "source_dataset": str(directory)})
    atomic_json(output / "manifest.json", manifest)
    return manifest


def run_dagger(reference, options, folder, *, services, teacher_reference=None):
    """Run a bounded sequence of BC rollouts and retraining; return the last completed round's model."""
    if not torch.cuda.is_available():
        raise RuntimeError("DAgger requested but CUDA is unavailable in this allocation")
    model = services.verify_reference(reference)
    context = read_json(model / "learning_context.json", {})
    teacher_reference = context.get("teacher") or teacher_reference
    if teacher_reference is None or "dataset" not in context:
        raise ValueError("DAgger requires the model's original teacher and dataset lineage")
    teacher = services.verify_reference(teacher_reference)
    dataset = services.verify_reference(context["dataset"])
    report = read_json(model / "training_report.json")
    if hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest() != report["dataset_manifest_sha256"]:
        raise ValueError("DAgger dataset does not match the model's training report")
    teacher_config = read_json(teacher / "teacher_run_config.json")
    config = read_json(model / "bc_run_config.json")
    for key in ("scene", "group1_scene_mode", "mission", "reward", "scripted"):
        if config[key] != teacher_config[key]:
            raise ValueError(f"DAgger teacher and model differ in {key}")
    settings = read_json(teacher / "settings.json")
    names = sorted({case["name"].rsplit("_", 1)[0] for case in settings["scenarios"]})
    validate_episode_count(options["dagger_episodes"], names, "dagger")
    forbidden = set(context.get("excluded_seeds", []))
    forbidden.update(entry["seed"] for entry in read_json(dataset / "manifest.json")["episodes"])
    forbidden.update(case["seed"] for key in ("scenarios", "validation_scenarios") for case in settings[key])
    limits = read_json(teacher / "acceptance_limits.json")
    parameters = {key: value for key, value in read_json(teacher / "teacher_experiment.json")["parameters"].items()
                  if key in MISSION_PARAMETER_NAMES}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    progress = {"state": "running", "round": 0, "rounds": options["dagger_rounds"], "phase": "collecting",
                "input_model": reference, "round_results": [], "teacher_intervention_steps": 0}
    try:
        for number in range(1, options["dagger_rounds"] + 1):
            current = folder / f"round_{number:02d}"
            current.mkdir()
            # Separate from collection, candidate selection and final-test seed ranges. Repeated invocation
            # skips already used seeds; no seed that trained or evaluated this model is reused for collection.
            start = options["seed"] + 700000 + (number - 1) * 1000
            while True:
                scenarios = selected_scenarios(start, names, options["dagger_episodes"],
                                               episode_steps=teacher_config["episode_length_steps"])
                seeds = {case["seed"] for case in scenarios}
                if max(seeds) > 2147483647:
                    raise ValueError("DAgger seed range exceeds supported simulator limits")
                if not forbidden & seeds:
                    break
                start += 1000
            progress.update(round=number, phase="collecting")
            atomic_json(folder / "dagger_progress.json", progress)
            replay = deepcopy(config)
            replay.update(checkpoint=str(model / "policy.pt"), stream=False,
                          episode_length_steps=teacher_config["episode_length_steps"])
            replay["capture"]["enabled"] = False
            additions = current / "dataset"
            runner = services.runner_factory({"base_config": replay, "limits": limits,
                "timeout_seconds": options.get("wall_minutes", 240) * 60}, runtime_args=(
                "--bc-dataset-dir", str(additions),
                "--bc-history-steps", str(report["history_steps"]),
                "--bc-dagger-teacher-config", str(teacher / "teacher_run_config.json")))
            flight = runner.run(current / "flights", parameters, scenarios)
            aggregate = current / "training_dataset"
            combined = aggregate_training_data(dataset, additions, aggregate, report["splits"])
            forbidden.update(seeds)
            progress.update(phase="training")
            atomic_json(folder / "dagger_progress.json", progress)
            round_model = current / "round_model"
            report = train_candidate(aggregate, round_model, epochs=options["dagger_epochs"],
                patience=options["patience"], seed=options["seed"] + number, split_seed=report["split_seed"],
                hidden_sizes=tuple(report["hidden_sizes"]), batch_size=report["batch_size"],
                learning_rate=report["learning_rate"], history_steps=report["history_steps"],
                weight_decay=report.get("weight_decay", 0), balance_phases=report.get("balance_phases", True),
                device="cuda:0", evaluate_test=False)
            context = {**context, "teacher": teacher_reference,
                       "excluded_seeds": sorted(forbidden), "dagger": {"round": number,
                       "original_model": reference, "teacher_intervention_steps": 0}}
            atomic_json(aggregate / "learning_context.json", {key: value for key, value in context.items()
                                                              if key != "dataset"})
            # Pin after publishing the dataset context; otherwise the next independent stage rejects it.
            context["dataset"] = services.artifact_reference("dataset", aggregate)
            atomic_json(round_model / "learning_context.json", context)
            model = round_model
            dataset = aggregate
            config = read_json(model / "bc_run_config.json")
            chosen = services.artifact_reference("model", model)
            progress["round_results"].append({"round": number, "model": chosen,
                "rollout": flight, "new_samples": sum(ep["samples"] for ep in
                    read_json(additions / "manifest.json")["episodes"]),
                "training_samples": sum(ep["samples"] for ep in combined["episodes"]),
                "validation_mse": report["best_validation_mse"], "scenarios": scenarios})
            progress["model"] = chosen
            atomic_json(folder / "dagger_progress.json", progress)
        progress.update(state="completed", phase="completed")
        atomic_json(folder / "result.json", {"schema": "jwst-bc-dagger-v1", "model": chosen,
            "selected_round": options["dagger_rounds"], "selection": "last_completed_round",
            "validation_status": "not_run", "original_model": reference,
            "rounds": progress["round_results"]})
        return chosen
    except BaseException as exc:
        progress.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(folder / "dagger_progress.json", progress)
