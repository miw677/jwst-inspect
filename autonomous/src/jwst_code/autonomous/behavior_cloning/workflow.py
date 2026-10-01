"""Dispatch BC stages and retain verified teacher, dataset and model references.

The API and CLI share artifact identity checks here. The CPU native-flight runner delegates all physics
to the existing launcher. Stages receive services explicitly and do not import the Dashboard API.
"""
from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from queue import Queue
from pathlib import Path
from threading import Event, Lock
import subprocess
import sys
import time
from typing import Callable

from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, validate_experiment
from autonomous.environment.parameter_settings import MISSION_PARAMETER_NAMES
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.evaluation.recorder import atomic_json, read_json
from interface.group1.group1_inspector import PHYSICS_PROFILE


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGES = ("optimize", "collect", "train", "validate")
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
    recording = stage == 'collect'
    if stage == 'train':
        dataset = verify_reference(inputs['dataset'])
        space = training_space(options['training_space'])
        identity.update(dataset=inputs['dataset'], patience=options['patience'], shortlist=options['shortlist'])
        return {'kind': 'training', 'description': 'BC candidate models on a frozen dataset split',
                'independent_units': options['training_trials'], 'max_workers': options['training_trials'],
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
        units = options['validation_episodes']
        candidates = read_json(model / 'automl_search.json', {}).get('shortlist', [])
        factor = 2 * (len(candidates) + 1)
    if stage != 'collect':
        factor *= min(3, 864000 / config['episode_length_steps'])  # Bound actual maneuver compensation.
    config.update(stream=False, episodes=1)
    config['capture']['enabled'] = False
    return {'kind': 'simulation', 'description': 'Independent episode lanes; adaptive stages retain their ordering',
            'independent_units': units, 'max_workers': units, 'config': config, 'recording': recording,
            'full_steps': config['episode_length_steps'], 'unit_factor': factor, 'identity': identity}


class NativeFlightRunner:
    """Translate one trial into existing launcher files, run it synchronously and verify its assessment receipt."""

    def __init__(self, settings, *, python=sys.executable, runtime_args=(), execute=subprocess.run):
        """Keep the native interpreter/arguments separate from the CPU optimizer environment."""
        self.settings = settings
        self.python = str(python)
        self.runtime_args = list(runtime_args)
        self.execute = execute
        self._processes = set()
        self._process_lock = Lock()
        self._stopping = Event()

    def run(self, directory: Path, parameters: dict, scenarios: list[dict]) -> dict:
        """Run independent cases with measured concurrency, isolated processes and stable output order."""
        workers = min(int(os.environ.get('JWST_GPU_WORKERS', '1')), len(scenarios))
        variable_budgets = len({case.get('base_steps', case.get('episode_steps')) for case in scenarios}) > 1
        if workers <= 1 and not variable_budgets:
            return self._run_serial(directory, parameters, scenarios)
        if workers < 1:
            raise ValueError('Native flight worker count must be positive')
        from autonomous.evaluation.recorder import merge_episode_recordings
        from autonomous.behavior_cloning.p2_dataset import merge_demonstration_batches

        directory.mkdir(parents=True, exist_ok=False)
        plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters, 'scenarios': scenarios})
        atomic_json(directory / 'experiment.json', plan)
        paths = [directory / 'workers' / f'case_{index:05d}' for index in range(len(scenarios))]
        (directory / 'workers').mkdir()
        recording = '--bc-dataset-dir' in self.runtime_args
        slots = Queue()
        for index in range(workers):
            slots.put(index)

        def run_case(index):
            """Give each native case a separate output and optional demonstration destination."""
            arguments = list(self.runtime_args)
            if recording:
                arguments[arguments.index('--bc-dataset-dir') + 1] = str(paths[index] / 'dataset')
            slot = slots.get()
            try:
                cache = Path(os.environ.get('KIT_PORTABLE_ROOT', Path.home() / '.cache/jwst_inspect')) / f'worker_{slot}'
                return self._run_serial(paths[index], parameters, [scenarios[index]], cache_root=cache,
                                        runtime_args=arguments)
            finally:
                slots.put(slot)

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            results = list(pool.map(run_case, range(len(scenarios))))
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        reports = [read_json(path / 'metrics/flight_assessment.json') for path in paths]
        episodes = [episode for result in results for episode in result['episodes']]
        merge_episode_recordings([path / 'metrics' for path in paths], directory / 'metrics', run_id=directory.name,
                                  allow_variable_budget=variable_budgets)
        atomic_json(directory / 'metrics/flight_assessment.json', {**reports[0], 'plan': plan, 'episodes': episodes,
            'aggregate': aggregate_assessments(episodes),
            'scenarios': [case for report in reports for case in report.get('scenarios', [])]})
        if recording:
            target = Path(self.runtime_args[self.runtime_args.index('--bc-dataset-dir') + 1])
            merge_demonstration_batches([path / 'dataset' for path in paths], target)
        return {**aggregate_assessments(episodes), 'episodes': episodes}

    def _run_serial(self, directory: Path, parameters: dict, scenarios: list[dict], *, cache_root=None,
                    runtime_args=None) -> dict:
        """Run real PhysX through run_autonomous; a crash/missing receipt is an infrastructure failure."""
        directory.mkdir(parents=True, exist_ok=False)
        config = deepcopy(self.settings["base_config"])
        config["episodes"] = len(scenarios)
        if len(scenarios) == 1:
            case = scenarios[0]
            config['episode_length_steps'] = case.get('base_steps', case.get('episode_steps',
                                                                           config['episode_length_steps']))
        plan = validate_experiment({"schema": EXPERIMENT_SCHEMA, "parameters": parameters, "scenarios": scenarios})
        config_path, plan_path, limits_path = (
            directory / name for name in ("run_config.json", "experiment.json", "limits.json")
        )
        atomic_json(config_path, config)
        atomic_json(plan_path, plan)
        atomic_json(limits_path, self.settings["limits"])
        metrics = directory / "metrics"
        # The selected workstation Isaac Lab runtime is headless unless visualization is requested.
        arguments = self.runtime_args if runtime_args is None else runtime_args
        command = [self.python, "-m", "launchers.run_autonomous", *arguments,
                   "--run-config", str(config_path), "--flight-experiment", str(plan_path),
                   "--acceptance-limits", str(limits_path), "--run-id", directory.name, "--out-dir", str(metrics)]
        atomic_json(directory / "command.json", {"argv": command, "cwd": str(PROJECT_ROOT)})
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            self._execute_native(command, log, {**os.environ, 'JWST_GPU_WORKERS': '1',
                **({'KIT_PORTABLE_ROOT': str(cache_root)} if cache_root is not None else {})},
                startup_status=metrics / 'status.json')
        report_path = metrics / "flight_assessment.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("schema") != "jwst-flight-assessment-v1" or report.get("plan") != plan
                or report.get("limits") != self.settings["limits"]
                or len(report.get("episodes", [])) != len(scenarios)):
            raise ValueError("Flight assessment does not match the requested experiment")
        for name, value in parameters.items():
            applied = report["mission" if name in MISSION_PARAMETER_NAMES else "controller_parameters"]
            if not math.isclose(applied[name], value, rel_tol=1e-9):
                raise ValueError(f"Native run did not apply requested {name}")
        return {**aggregate_assessments(report["episodes"]), "episodes": report["episodes"]}

    def _execute_native(self, command, log, environment, *, startup_status=None):
        """Bound startup separately from flight time and stop owned children on interruption or failure."""
        with self._process_lock:
            if self._stopping.is_set():
                raise InterruptedError('Native flight batch is stopping')
            if self.execute is not subprocess.run:
                process = None
            else:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env=environment)
                self._processes.add(process)
        if process is None:
            return self.execute(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                                timeout=self.settings['timeout_seconds'], env=environment)
        try:
            started = time.monotonic()
            deadline = started + self.settings['timeout_seconds']
            startup_deadline = started + self.settings.get('startup_timeout_seconds', 180)
            ready = startup_status is None
            while True:
                now = time.monotonic()
                ready = ready or startup_status.is_file()
                if now >= deadline:
                    raise subprocess.TimeoutExpired(command, self.settings['timeout_seconds'])
                if not ready and now >= startup_deadline:
                    raise TimeoutError('Isaac startup did not publish flight status within '
                                       f'{startup_deadline - started:g} seconds; inspect worker.log. '
                                       'Existing flight outputs are retained.')
                try:
                    code = process.wait(timeout=min(1.0, deadline - now))
                    break
                except subprocess.TimeoutExpired:
                    pass
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            with self._process_lock:
                self._processes.discard(process)

    def _stop_native_workers(self):
        """Prevent later cases from starting and close this runner's active native processes only."""
        with self._process_lock:
            self._stopping.set()
            processes = list(self._processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@dataclass(frozen=True)
class WorkflowServices:
    """Supply native execution and artifact identity checks without coupling stages to their caller."""

    runner_factory: Callable = NativeFlightRunner
    artifact_reference: Callable = artifact_reference
    verify_reference: Callable = verify_reference


def run_workflow(request_path, *, validate_settings, services=None):
    """Execute requested stages in order; advance only after a reusable result passes its own checks."""
    from autonomous.behavior_cloning import (
        p1_automl_search, p2_collect_demonstrations, p3_automl_search, p4_validate_flight,
    )

    services = services or WorkflowServices()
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
    progress = {"state": "running", "stage": request["stages"][0], "completed_stages": [], "artifacts": {},
                "stage_timings": {}}
    try:
        for stage in request["stages"]:
            stage_started = time.monotonic()
            progress.update(stage=stage)
            atomic_json(folder / "progress.json", progress)
            if stage == "optimize":
                settings = request.get("study_settings") or p1_automl_search.optimization_settings(options)
                study_output = Path(request.get("study_output", folder / stage))
                result = p1_automl_search.run_study(settings, study_output,
                                   runner=services.runner_factory(settings, runtime_args=("--device=cuda:0",)))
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
            elif stage == "validate":
                comparison = p4_validate_flight.validate_model(
                    refs["model"], refs.get("teacher"), options, folder / stage, services=services)
                if not comparison["qualified"]:
                    raise ValueError("Closed-loop qualification failed; inspect the teacher/BC comparison")
                if "model" in comparison:
                    refs["model"] = comparison["model"]
                    progress["artifacts"]["model"] = refs["model"]
            else:
                raise ValueError("Unknown workflow stage")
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
