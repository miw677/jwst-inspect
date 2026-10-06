"""Dispatch BC stages and retain verified teacher, dataset and model references.

The API and CLI share artifact identity checks here. Stages receive the native runner and publication
services explicitly; subprocesses and platform startup remain in the interface layer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Callable

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.group1.group1_inspector import PHYSICS_PROFILE


STAGES = ("optimize", "collect", "train", "dagger", "validate")
FINISHED = {"completed", "failed", "cancelled", "interrupted", "rejected"}

ARTIFACT_FILES = {
    "teacher": ("result.json", "settings.json", "teacher_run_config.json", "teacher_experiment.json",
                "acceptance_limits.json"),
    "dataset": ("manifest.json",),
    "model": ("policy.pt", "training_report.json", "bc_run_config.json"),
}


def artifact_reference(kind, directory):
    """Read a user's selected published result and pin its small metadata files by hash."""
    if kind not in ARTIFACT_FILES:
        raise ValueError("Unknown artifact kind")
    path = Path(directory).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Select the result directory, not an individual file")
    hashes = {}
    filenames = list(ARTIFACT_FILES[kind])
    if (path / "learning_context.json").is_file():
        filenames.append("learning_context.json")
    if kind == "model" and (path / "automl_search.json").is_file():
        filenames.append("automl_search.json")
    for name in filenames:
        file = path / name
        if not file.is_file():
            raise ValueError(f"Missing {name} in {path}")
        hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    if kind == "teacher" and read_json(path / "result.json").get("teacher_exported") is not True:
        raise ValueError("Teacher has not passed held-out flight validation")
    if kind == "teacher" and read_json(path / "teacher_run_config.json").get("scene") == "group1":
        if read_json(path / "settings.json").get("physical_profile") != PHYSICS_PROFILE:
            raise ValueError("Teacher physics profile changed; optimize and qualify a new Group 1 teacher")
    if kind == "dataset":
        manifest = read_json(path / "manifest.json")
        if (manifest.get("schema") not in ("jwst-bc-demonstrations-v1", "jwst-bc-demonstrations-v2")
                or manifest.get("status") != "completed"):
            raise ValueError("Select a completed BC demonstration dataset")
        if sum(bool(ep.get("qualified") and ep.get("completed")) for ep in manifest.get("episodes", [])) < 3:
            raise ValueError("Dataset needs at least three qualified episodes")
    if kind == "model" and read_json(path / "bc_run_config.json").get("controller") != "bc":
        raise ValueError("Model needs a BC playback configuration")
    return {"kind": kind, "path": str(path), "metadata_sha256": hashes, "label": path.name}


def verify_reference(reference):
    """Reject edited metadata after submission; dataset shards and weights are checked by their own loaders."""
    current = artifact_reference(reference["kind"], reference["path"])
    if current["metadata_sha256"] != reference["metadata_sha256"]:
        raise ValueError("Selected artifact changed after submission; select it again")
    return Path(current["path"])


def describe_learning_workload(task, *, stage, inputs=None):
    """Describe stage work and its independent lanes without moving scheduling into the learning core."""
    from autonomous.behavior_cloning.p1_automl_search import optimization_settings
    from autonomous.behavior_cloning.automl_settings import training_space

    options = task['settings']
    inputs = inputs or task['inputs']
    identity = {'stage': stage}
    extra = {}
    recording = stage == 'collect'
    if stage == 'train':
        dataset = verify_reference(inputs['dataset'])
        space = training_space(options['training_space'])
        if not options.get('training_automl', True):
            # Resource sampling of an ordinary model uses only its actual fixed configuration.
            space = {name: {**item, 'choices': [item['value']], 'low': item['value'], 'high': item['value']}
                     for name, item in space.items()}
        trials = options['training_trials'] if options.get('training_automl', True) else 1
        identity.update(dataset=inputs['dataset'], patience=options['patience'],
                        training_automl=options.get('training_automl', True))
        return {'kind': 'training', 'description': 'BC candidate models on a frozen dataset split',
                'independent_units': trials, 'max_workers': trials,
                'dataset': str(dataset), 'space': space, 'epochs': options['epochs'], 'seed': options['seed'],
                'identity': identity}
    if stage == 'optimize':
        study = task.get('study_settings') or optimization_settings(options)
        # Settings for later collection/training are not part of this flight-search workload.
        identity['study'] = {key: value for key, value in study.items()
                             if key not in ('timeout_seconds', 'actuator_assumption')}
        config = deepcopy(study['base_config'])
        units = min(len(study['scenarios']), len(study['validation_scenarios']))
        factor = ((study['budget'] + 1) * len(study['scenarios']) + len(study['validation_scenarios'])) / units
    elif stage == 'collect':
        teacher = verify_reference(inputs['teacher'])
        identity.update(teacher=inputs['teacher'], seed=options['seed'])
        config = read_json(teacher / 'teacher_run_config.json')
        units = options['episodes']
        factor = 9  # Three replacement rounds, each bounded by three base budgets; no timing calibration.
    else:
        model = verify_reference(inputs['model'])
        identity.update(model=inputs['model'], teacher=inputs.get('teacher'), seed=options['seed'])
        config = read_json(model / 'bc_run_config.json')
        config['checkpoint'] = str(model / 'policy.pt')
        if stage == 'dagger':
            units = options['dagger_episodes']
            factor = options['dagger_rounds']
            recording = True
            context = read_json(model / 'learning_context.json', {})
            teacher = verify_reference(context.get('teacher') or inputs['teacher'])
            dataset = verify_reference(context['dataset'])
            report = read_json(model / 'training_report.json')
            extra.update(dagger_teacher_config=str(teacher / 'teacher_run_config.json'),
                         dagger_training={'dataset': str(dataset), 'seed': report['split_seed'],
                             'epochs': options['dagger_epochs'], 'rounds': options['dagger_rounds'],
                             'episodes': units, 'full_steps': config['episode_length_steps'],
                             'parameters': {key: report[key] for key in
                                 ('hidden_sizes', 'batch_size', 'learning_rate', 'history_steps', 'weight_decay')}})
            identity.update(dagger_rounds=options['dagger_rounds'], dagger_episodes=units,
                            dagger_epochs=options['dagger_epochs'])
        else:
            units = options['validation_episodes']
            candidates = read_json(model / 'automl_search.json', {}).get('shortlist', [])
            context = read_json(model / 'learning_context.json', {})
            factor = (3 if context.get('dagger', {}).get('original_model') else 2) * (len(candidates) + 1)
    if stage != 'collect':
        factor *= min(3, 864000 / config['episode_length_steps'])  # Bound actual maneuver compensation.
    config.update(stream=False, episodes=1)
    config['capture']['enabled'] = False
    return {'kind': 'simulation', 'description': 'Independent episode lanes; adaptive stages retain their ordering',
            'independent_units': units, 'max_workers': units, 'config': config, 'recording': recording,
            'full_steps': config['episode_length_steps'], 'unit_factor': factor, 'identity': identity, **extra}


@dataclass(frozen=True)
class WorkflowServices:
    """Supply native execution and artifact identity checks without coupling stages to their caller."""

    runner_factory: Callable
    artifact_reference: Callable = artifact_reference
    verify_reference: Callable = verify_reference
    publish_model: Callable | None = None
    record_model_validation: Callable | None = None


def run_workflow(request_path, *, validate_settings, services: WorkflowServices):
    """Execute requested stages in order; advance only after a reusable result passes its own checks."""
    from autonomous.behavior_cloning import (
        p1_automl_search, p2_collect_demonstrations, p3_automl_search, p4_dagger, p5_validate_flight,
    )

    request_path = Path(request_path).resolve()
    request = read_json(request_path)
    folder = request_path.parent
    options = validate_settings(request["settings"])
    budget = request.get("time_budget")
    if budget is not None and (not isinstance(budget, dict)
                               or budget.get("schema") != "jwst-learning-time-budget-v1"):
        raise ValueError("Invalid automatic time budget")
    wall_minutes = budget.get("wall_minutes") if budget else request["settings"].get("wall_minutes", 240)
    if type(wall_minutes) is not int or wall_minutes < 1:
        raise ValueError("Worker requires a positive recorded job time budget")
    options["wall_minutes"] = wall_minutes
    refs = deepcopy(request["inputs"])
    # A managed stage shares its parent's output root and must retain earlier completed stages while it runs.
    # Only the coordinator's explicit handoff is inherited; a standalone rerun starts fresh.
    previous = request.get("prior_workflow_progress", {})
    progress = {"state": "running", "stage": request["stages"][0],
                "completed_stages": deepcopy(previous.get("completed_stages", [])),
                "artifacts": deepcopy(previous.get("artifacts", {})),
                "stage_timings": deepcopy(previous.get("stage_timings", {})),
                "stage_artifacts": deepcopy(previous.get("stage_artifacts", {}))}
    try:
        for stage in request["stages"]:
            stage_started = time.monotonic()
            progress.update(stage=stage)
            atomic_json(folder / "progress.json", progress)
            if stage == "optimize":
                settings = request.get("study_settings") or p1_automl_search.optimization_settings(options)
                study_output = Path(request.get("study_output", folder / stage))
                result = p1_automl_search.run_study(settings, study_output,
                                   runner=services.runner_factory(settings, runtime_args=()))
                if not result["teacher_exported"]:
                    raise ValueError(result.get("reason", "Teacher failed independent flight validation"))
                refs["teacher"] = services.artifact_reference("teacher", study_output)
                progress["artifacts"]["teacher"] = refs["teacher"]
            elif stage == "collect":
                refs["dataset"] = p2_collect_demonstrations.collect_demonstrations(
                    refs["teacher"], options, folder / stage, services=services)
                progress["artifacts"]["dataset"] = refs["dataset"]
            elif stage == "train":
                refs["model"] = p3_automl_search.run_training_search(
                    refs["dataset"], options, folder / stage, services=services)
                progress["artifacts"]["model"] = refs["model"]
            elif stage == "dagger":
                refs["model"] = p4_dagger.run_dagger(refs["model"], options, folder / stage,
                    services=services, teacher_reference=refs.get("teacher"))
                progress["artifacts"]["model"] = refs["model"]
            elif stage == "validate":
                comparison = p5_validate_flight.validate_model(
                    refs["model"], refs.get("teacher"), options, folder / stage, services=services)
                comparison.setdefault("model", refs["model"])
                selected = Path(comparison["model"]["path"])
                if getattr(services, "publish_model", None) is not None:
                    destination = services.publish_model(selected, stage=stage, task_id=folder.name)
                    comparison["model"] = services.artifact_reference("model", destination)
                    atomic_json(folder / stage / "comparison.json", comparison)
                refs["model"] = comparison["model"]
                progress["artifacts"]["model"] = refs["model"]
                progress["stage_artifacts"][stage] = {"model": refs["model"]}
                if getattr(services, "record_model_validation", None) is not None:
                    services.record_model_validation(Path(refs["model"]["path"]),
                        folder / stage / "comparison.json", comparison["qualified"])
                if not comparison["qualified"]:
                    raise ValueError("Closed-loop qualification failed; inspect the teacher/BC comparison")
            else:
                raise ValueError("Unknown workflow stage")
            if stage in ("train", "dagger") and getattr(services, "publish_model", None) is not None:
                destination = services.publish_model(Path(refs["model"]["path"]), stage=stage, task_id=folder.name)
                refs["model"] = services.artifact_reference("model", destination)
                progress["artifacts"]["model"] = refs["model"]
                result_path = folder / stage / "result.json"
                exported = read_json(result_path, {})
                exported.update(model=refs["model"], validation_status="not_run")
                atomic_json(result_path, exported)
            kind = {"optimize": "teacher", "collect": "dataset"}.get(stage, "model")
            if kind in progress["artifacts"]:
                progress["stage_artifacts"][stage] = {kind: progress["artifacts"][kind]}
            progress["stage_timings"][stage] = {"elapsed_seconds": time.monotonic() - stage_started}
            progress["completed_stages"].append(stage)
            atomic_json(folder / "progress.json", progress)
        progress["state"] = "completed"
    except BaseException as exc:
        progress.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(folder / "progress.json", progress)
    return progress
