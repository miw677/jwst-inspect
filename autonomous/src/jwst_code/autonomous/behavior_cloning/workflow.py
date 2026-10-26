"""Dispatch BC stages and retain verified teacher, dataset and model references.

The API and CLI share artifact identity checks here. Stages receive the native runner and publication
services explicitly; subprocesses and platform startup remain in the interface layer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Callable

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.flight_cases import max_case_steps
from autonomous.behavior_cloning.flight_evaluation import scenario_family
from autonomous.behavior_cloning.p5_region_checks import (
    FLOW_REGION, REGION_CHECK_RECEIPTS, assess_region_dynamic, assess_region_static, component_flight_fields,
    region_check_workload,
)
from autonomous.behavior_cloning.workflow_checkpoint import (
    StageCheckpoint, raise_if_stopping, run_lock, scientific_options,
)
from interface.group1.group1_inspector import PHYSICS_PROFILE


STAGES = ("optimize", "collect", "train", "dagger", "validate")
FINISHED = {"completed", "failed", "cancelled", "interrupted", "rejected"}
# Validate-only checks of one published model on the process backend; only "training" selects and publishes.
MODEL_CHECK_PURPOSES = ("cpu_compatibility", *REGION_CHECK_RECEIPTS)      # region_static, region_dynamic
# The automatic time budget learning_requests records with every new request. The worker reads only its
# wall_minutes, so it also accepts the earlier schema and older requests still resume.
TIME_BUDGET_SCHEMA = "jwst-learning-time-budget-v2"
ACCEPTED_TIME_BUDGET_SCHEMAS = ("jwst-learning-time-budget-v1", TIME_BUDGET_SCHEMA)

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
        # Torch-free selection pre-check; p2_dataset.stored_input_layout is the authority at load time.
        if (manifest.get("schema") not in ("jwst-bc-demonstrations-v1", "jwst-bc-demonstrations-v2",
                                           "jwst-bc-demonstrations-v3")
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
    purpose = task.get('purpose', 'training')
    identity = {'stage': stage, 'purpose': purpose}
    execution = {name: options.get(name, default) for name, default in (
        ('flight_backend', 'process'), ('batch_environments', 32), ('training_data_device', 'auto'),
        ('checkpoint_every', 1))}
    identity['execution'] = execution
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
                'training_data_device': execution['training_data_device'],
                'checkpoint_every': execution['checkpoint_every'], 'identity': identity}
    if stage == 'optimize':
        study = task.get('study_settings') or optimization_settings(options)
        # Settings for later collection/training are not part of this flight-search workload.
        identity['study'] = {key: value for key, value in study.items()
                             if key not in ('timeout_seconds', 'actuator_assumption')}
        config = deepcopy(study['base_config'])
        config.update(stream=False, episodes=1)
        config['capture']['enabled'] = False
        batch_size = study.get('search_batch_size', 1)
        if batch_size > 1 and execution['flight_backend'] != 'gpu_batch':
            raise ValueError('Parameter batch size greater than one requires the GPU batch flight backend')
        if execution['flight_backend'] == 'gpu_batch':
            from autonomous.behavior_cloning.p1_automl_search import validate_settings, validation_policies
            study = validate_settings(study)
            capacity = min(execution['batch_environments'],
                           max(batch_size * len(study['scenarios']), len(study['validation_scenarios'])))
            # Search and held-out teacher validation share the measured GPU scene capacity.
            batches = (math.ceil(len(study['scenarios']) / capacity)
                       + math.ceil((study['budget'] - 1) / batch_size)
                       * math.ceil(batch_size * len(study['scenarios']) / capacity)
                       + validation_policies(study['budget'])
                       * math.ceil(len(study['validation_scenarios']) / capacity))
            return {'kind': 'simulation', 'description': 'Stage 1 GPU physics batches with independent task loops',
                    'independent_units': 1, 'max_workers': 1, 'config': config, 'recording': False,
                    'full_steps': config['episode_length_steps'], 'unit_factor': batches,
                    'batch_environments': capacity,
                    'bc_search_settings': {key: value for key, value in study.items() if key != 'timeout_seconds'},
                    'identity': identity}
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
        config.update(stream=False, episodes=1)
        config['capture']['enabled'] = False
        if purpose in REGION_CHECK_RECEIPTS:
            # Fixed ordinary component flights of both policies, one native process each, at the check budget. The
            # resource sample flies one representative component flight: its inspection fields stand for every case.
            workload = region_check_workload(purpose)
            config.update(**component_flight_fields([FLOW_REGION]), episode_length_steps=workload['steps'])
            return {'kind': 'simulation', 'description': 'Ordinary native component flights of one model check',
                    'independent_units': workload['flights'], 'max_workers': workload['flights'], 'config': config,
                    'recording': False, 'full_steps': workload['steps'], 'unit_factor': 1, 'identity': identity}
        context = read_json(model / 'learning_context.json', {})
        teacher = verify_reference(context.get('teacher') or inputs['teacher'])
        # Both production stages plan flights from the teacher budget, including older model artifacts.
        config['episode_length_steps'] = read_json(teacher / 'teacher_run_config.json')['episode_length_steps']
        if stage == 'dagger':
            units = options['dagger_episodes']
            factor = options['dagger_rounds']
            recording = True
            dataset = verify_reference(context['dataset'])
            report = read_json(model / 'training_report.json')
            extra.update(dagger_teacher_config=str(teacher / 'teacher_run_config.json'),
                         dagger_training={'dataset': str(dataset), 'seed': report['split_seed'],
                             'epochs': options['dagger_epochs'], 'rounds': options['dagger_rounds'],
                             'episodes': units, 'full_steps': config['episode_length_steps'],
                             'parameters': {key: report[key] for key in
                                 ('hidden_sizes', 'batch_size', 'learning_rate', 'weight_decay')}})
            identity.update(dagger_rounds=options['dagger_rounds'], dagger_episodes=units,
                            dagger_epochs=options['dagger_epochs'])
        else:
            units = options['validation_episodes']
            candidates = ([] if purpose != 'training' else
                          read_json(model / 'automl_search.json', {}).get('shortlist', []))
            policies = 3 if purpose == 'training' and context.get('dagger', {}).get('original_model') else 2
            factor = policies * (len(candidates) + 1)
    if stage != 'collect':
        factor *= max_case_steps(config['episode_length_steps']) / config['episode_length_steps']
    config.update(stream=False, episodes=1)
    config['capture']['enabled'] = False
    if execution['flight_backend'] == 'gpu_batch':
        from autonomous.behavior_cloning.flight_cases import SCENARIO_FAMILIES, selected_scenarios
        from autonomous.behavior_cloning.p2_collect_demonstrations import collection_quotas, collection_round
        from autonomous.environment.parameter_settings import MISSION_PARAMETER_NAMES

        settings = read_json(teacher / 'settings.json')
        table = settings.get('viewpoint_table')
        searched = {scenario_family(case['name']) for case in settings['scenarios']}
        parameters = read_json(teacher / 'teacher_experiment.json')['parameters']
        limits = read_json(teacher / 'acceptance_limits.json')
        if stage == 'collect':
            # The first collection round exactly as Stage 2 plans it (weighted quotas, mixed and recovery cases).
            validated = {scenario_family(case['name']) for case in settings['validation_scenarios']}
            names = [name for name in SCENARIO_FAMILIES if name in searched & validated]
            _, mixed, recovery = collection_quotas(names, units)
            scenarios = collection_round(options['seed'] + 200000, names, recovery, mixed,
                                         base_steps=config['episode_length_steps'], viewpoint_table=table)
        else:
            scenarios = selected_scenarios(options['seed'] + (700000 if stage == 'dagger' else 500000),
                                           sorted(searched), units, episode_steps=config['episode_length_steps'],
                                           viewpoint_table=table)
            parameters = {key: value for key, value in parameters.items() if key in MISSION_PARAMETER_NAMES}
        capacity = min(execution['batch_environments'], len(scenarios))
        # The batch profiler flies shortened plans without maneuvers and scales them to the full base budget;
        # remaining factors count replacement rounds, DAgger rounds and policy comparisons.
        if stage == 'collect':
            batch_factor = 3
        elif stage == 'dagger':
            batch_factor = options['dagger_rounds']
        else:
            policies = 3 if context.get('dagger', {}).get('original_model') else 2
            # Each candidate flies once, with one cached development teacher; final cases have their
            # own teacher and frozen winner. DAgger also compares its original model in each scope.
            batch_factor = policies + ((policies - 1) * len(candidates) + 1 if candidates else 0)
        if 'dagger_training' in extra:
            extra['dagger_training'].update(training_data_device=execution['training_data_device'],
                                            checkpoint_every=execution['checkpoint_every'])
        return {'kind': 'bc_flight_batch', 'description': 'BC native GPU batch with production policy and recording',
            'independent_units': 1, 'max_workers': 1, 'case_count': units,
            'config': config, 'parameters': parameters, 'limits': limits, 'scenarios': scenarios,
            'recording': recording, 'batch_environments': capacity,
            'full_steps': config['episode_length_steps'], 'unit_factor': math.ceil(units / capacity) * batch_factor,
            'identity': identity, **extra}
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
    training_memory_budget_bytes: int | None = None


def completed_stage(folder, stage, options, inputs, *, study_settings=None, purpose="training"):
    """Verify a managed stage handoff before allocating a GPU merely to rediscover its completion."""
    name = "workflow_" + stage
    if not (Path(folder) / "checkpoints" / name / "plan.json").is_file():
        return None
    checkpoint = StageCheckpoint(folder, {"stages": [stage], "purpose": purpose, "inputs": inputs,
        "options": scientific_options(options), "study_settings": study_settings}, resume=True, name=name)
    result = checkpoint.load(stage)
    if result is not None:
        for reference in result["artifacts"].values():
            verify_reference(reference)
    return result


def worker_wall_minutes(request):
    """The job time a worker runs under: its recorded automatic time budget, else the request's manual minutes."""
    budget = request.get("time_budget")
    if budget is not None and (not isinstance(budget, dict)
                               or budget.get("schema") not in ACCEPTED_TIME_BUDGET_SCHEMAS):
        raise ValueError("Invalid automatic time budget")
    wall_minutes = budget.get("wall_minutes") if budget else request["settings"].get("wall_minutes", 240)
    if type(wall_minutes) is not int or wall_minutes < 1:
        raise ValueError("Worker requires a positive recorded job time budget")
    return wall_minutes


def run_workflow(request_path, *, validate_settings, services: WorkflowServices):
    """Execute requested stages in order; advance only after a reusable result passes its own checks."""
    with run_lock(Path(request_path).resolve().parent / "checkpoints"):
        return _run_workflow(request_path, validate_settings=validate_settings, services=services)


def _run_workflow(request_path, *, validate_settings, services):
    """Run under exclusive ownership; each completed stage is a verified durable handoff."""
    from autonomous.behavior_cloning import (
        p1_automl_search, p2_collect_demonstrations, p3_automl_search, p4_dagger, p5_validate_flight,
    )

    request_path = Path(request_path).resolve()
    request = read_json(request_path)
    folder = request_path.parent
    purpose = request.get("purpose", "training")
    if purpose not in {"training", *MODEL_CHECK_PURPOSES}:
        raise ValueError("Unknown BC task purpose")
    if purpose in MODEL_CHECK_PURPOSES and request["stages"] != ["validate"]:
        raise ValueError("Model checks only assess a frozen model")
    options = validate_settings(request["settings"])
    if purpose in MODEL_CHECK_PURPOSES and options["flight_backend"] != "process":
        raise ValueError("Model checks require the process flight backend")
    options["wall_minutes"] = worker_wall_minutes(request)
    options["resume"] = bool(request.get("resume", False))
    refs = deepcopy(request["inputs"])
    checkpoint = StageCheckpoint(folder, {"stages": request["stages"], "purpose": purpose, "inputs": refs,
        "options": scientific_options(options), "study_settings": request.get("study_settings")},
        resume=options["resume"], name="workflow_" + "_".join(request["stages"]))
    # A managed stage shares its parent's output root and must retain earlier completed stages while it runs.
    # Only the coordinator's explicit handoff is inherited; a standalone rerun starts fresh.
    previous = request.get("prior_workflow_progress", {})
    progress = {"state": "running", "purpose": purpose, "stage": request["stages"][0],
                "completed_stages": deepcopy(previous.get("completed_stages", [])),
                "artifacts": deepcopy(previous.get("artifacts", {})),
                "stage_timings": deepcopy(previous.get("stage_timings", {})),
                "stage_artifacts": deepcopy(previous.get("stage_artifacts", {}))}
    try:
        for stage in request["stages"]:
            raise_if_stopping()
            committed = checkpoint.load(stage)
            if committed is not None:
                for reference in committed["artifacts"].values():
                    services.verify_reference(reference)
                refs.update(committed["artifacts"])
                progress["artifacts"].update(committed["artifacts"])
                progress["stage_artifacts"][stage] = committed["artifacts"]
                progress["stage_timings"][stage] = committed["timing"]
                if stage not in progress["completed_stages"]:
                    progress["completed_stages"].append(stage)
                continue
            stage_started = time.monotonic()
            progress.update(stage=stage)
            atomic_json(folder / "progress.json", progress)
            if stage == "optimize":
                settings = request.get("study_settings") or p1_automl_search.optimization_settings(options)
                study_output = Path(request.get("study_output", folder / stage))
                runner = services.runner_factory(settings, runtime_args=())
                result = p1_automl_search.run_study(settings, study_output, runner=runner)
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
                    refs["dataset"], options, folder / stage, services=services,
                    memory_budget_bytes=getattr(services, "training_memory_budget_bytes", None))
                progress["artifacts"]["model"] = refs["model"]
            elif stage == "dagger":
                refs["model"] = p4_dagger.run_dagger(refs["model"], options, folder / stage,
                    services=services, teacher_reference=refs.get("teacher"))
                progress["artifacts"]["model"] = refs["model"]
            elif stage == "validate":
                evaluator = {"training": p5_validate_flight.validate_model,
                             "cpu_compatibility": p5_validate_flight.assess_model,
                             "region_static": assess_region_static, "region_dynamic": assess_region_dynamic}[purpose]
                comparison = evaluator(refs["model"], refs.get("teacher"),
                    {**options, "purpose": purpose}, folder / stage, services=services)
                comparison.setdefault("model", refs["model"])
                selected = Path(comparison["model"]["path"])
                if purpose == "training" and getattr(services, "publish_model", None) is not None:
                    destination = services.publish_model(selected, stage=stage, task_id=folder.name)
                    comparison["model"] = services.artifact_reference("model", destination)
                    atomic_json(folder / stage / "comparison.json", comparison)
                refs["model"] = comparison["model"]
                progress["artifacts"]["model"] = refs["model"]
                progress["stage_artifacts"][stage] = {"model": refs["model"]}
                if getattr(services, "record_model_validation", None) is not None:
                    # Region checks write their own receipt; every other purpose records its flight comparison.
                    services.record_model_validation(Path(refs["model"]["path"]),
                        folder / stage / REGION_CHECK_RECEIPTS.get(purpose, "comparison.json"), comparison["qualified"])
                if purpose == "training" and not comparison["qualified"]:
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
            if stage not in progress["completed_stages"]:
                progress["completed_stages"].append(stage)
            checkpoint.commit(stage, {"artifacts": progress["stage_artifacts"].get(stage, {}),
                                     "timing": progress["stage_timings"][stage]})
            atomic_json(folder / "progress.json", progress)
        progress["state"] = "completed"
    except BaseException as exc:
        interrupted = isinstance(exc, (KeyboardInterrupt, InterruptedError))
        progress.update(state="interrupted" if interrupted else "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(folder / "progress.json", progress)
    return progress
