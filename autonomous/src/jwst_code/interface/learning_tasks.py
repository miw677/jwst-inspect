"""Manage owned learning jobs and history; requests and recorded-result readers live in sibling modules."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from itertools import combinations
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.workflow import (
    ARTIFACT_FILES, FINISHED, MODEL_CHECK_PURPOSES, STAGES, artifact_reference, verify_reference,
)
from autonomous.behavior_cloning.p1_automl_search import teacher_control_space
from autonomous.behavior_cloning.automl_settings import training_space
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.behavior_cloning.p5_validate_flight import (
    BC_FAMILIES, CAPABILITY_LABELS, REGION_CHECK_PREREQUISITES, REGION_CHECKS,
)
from interface import learning_results
from interface.learning_requests import (
    INTEGER_RANGES, SCENARIOS, SETTINGS, STAGE_INPUTS, available_scenarios,
    learning_base_config, learning_episode_plan, live_flight_config, prepare_learning_request,
    segment_flight_available,
)
from interface.task_storage import TaskStorage, default_output_root
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from gpu.slurm_jobs import TERMINAL, clean_job_environment


def scenario_episode_previews():
    """Publish every selectable scenario set so browser ranges use the same rules as submissions."""
    return {",".join(names): {stage: learning_episode_plan(names, stage)
                             for stage in ("collect", "dagger", "validate")}
            for count in range(1, len(SCENARIOS) + 1) for names in combinations(SCENARIOS, count)}


def learning_history_roots():
    """List this account's default and explicitly registered roots without creating directories."""
    roots = TaskStorage(default_output_root()).history_roots
    roots.extend(Path(value) for value in os.environ.get("JWST_LEARNING_HISTORY_ROOTS", "").split(os.pathsep) if value)
    return roots


def learning_storages(root, *, layout="dashboard", history_roots=None):
    """Registered result roots by key: the given output root first, then this account's history roots.

    LearningTasks reads its history here, and the CLI reads the same roots before creating anything.
    """
    if history_roots is None:
        history_roots = learning_history_roots()
    current = TaskStorage(root, layout=layout, include_history=False)
    storages = {_root_key(current): current}
    for path in history_roots:
        storage = TaskStorage(path, include_history=False)
        storages.setdefault(_root_key(storage), storage)
    return storages


def _root_key(storage):
    """Namespace result IDs by registered root, including rare cross-root ID collisions."""
    return hashlib.sha256(str(storage.root).encode()).hexdigest()[:16]


def owned_learning_records(storages):
    """Yield (root key, storage, request path) of managed records this account owns in the registered roots."""
    for key, storage in storages.items():
        for path in storage.records("learning"):
            if hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
                continue
            yield key, storage, path


def learning_records(storages, *, errors=None):
    """Read every owned task's request and progress receipts, newest first, without Slurm or result readers.

    Dashboard and CLI pass these to the time estimator as timing history, and the CLI's "latest" orders the
    reusable results from them (the overview passes its tasks, which carry the same fields). An unreadable record
    raises unless ``errors`` collects it for display.
    """
    records, problems = [], []
    try:
        for _key, _storage, path in owned_learning_records(storages):
            try:
                records.append({**read_json(path), **read_json(path.parent / "progress.json", {})})
            except (OSError, ValueError, TypeError) as exc:
                problems.append(f"{path.parent}: {exc}")
    except (OSError, ValueError) as exc:
        problems.append(str(exc))
    if problems and errors is None:
        raise ValueError("Cannot read learning history: " + "; ".join(problems))
    if errors is not None:
        errors.extend(problems)
    return sorted(records, key=lambda record: record.get("created_at", 0), reverse=True)


def learning_artifacts(storages, records, *, reference=artifact_reference, errors=None):
    """Yield reusable artifacts in the Dashboard's order, whose "Use latest" takes the first one of a kind.

    Results of the newest tasks come first (a model check's frozen model is skipped, so checking an older model
    never makes it the next task's latest), then registered imports, then published model bundles.
    """
    errors = [] if errors is None else errors
    seen = []
    for record in records:
        if record.get("purpose") in MODEL_CHECK_PURPOSES:
            continue
        for ref in [*record.get("artifacts", {}).values(),
                    *(ref for stage in record.get("stage_artifacts", {}).values() for ref in stage.values())]:
            if ref not in seen:
                seen.append(ref)
                yield deepcopy(ref)
    for storage in storages.values():
        for registry in storage.artifact_registries():
            if registry.exists() and hasattr(os, "getuid") and registry.stat().st_uid != os.getuid():
                continue
            try:
                registered = read_json(registry, [])
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{registry}: {exc}")
                continue
            for ref in registered:
                if ref not in seen:
                    seen.append(ref)
                    yield ref
        for directory in storage.models():
            try:
                ref = reference("model", directory)
                fresh = not any(item["kind"] == "model" and item["path"] == ref["path"] for item in seen)
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{directory}: {exc}")
                continue
            if fresh:
                seen.append(ref)
                yield ref


def latest_artifact(storages, kind, *, records=None):
    """The newest reusable artifact of one kind, exactly as the Dashboard's "Use latest" picks it, or None.

    ``records`` are learning_records(storages) when the caller already read them.
    """
    records = learning_records(storages) if records is None else records
    return next((ref for ref in learning_artifacts(storages, records) if ref["kind"] == kind), None)


def check_learning_resources(backend, prepared):
    """Check a prepared request's time estimate against this account's GPU slices and Slurm limits; submit nothing.

    LearningTasks.start and the CLI dry-run share this estimate-based pre-check. With automatic GPU preparation
    each stage is its own batch job and its estimate must fit the batch partition, although the job is later sized
    from that stage's measured GPU plan; otherwise (a manual limit or an existing allocation) one allocation spends
    the task's whole time. Returns the partition fields recorded in the time budget.
    """
    budget, slices = prepared["time_budget"], prepared["settings"]["gpu_slices"]
    backend.validate_allocation(slices, budget["wall_minutes"])
    maximum = None if backend.allocation else backend.partition_time_limit("batch")
    staged = budget["source"] == "automatic" and backend.needs_plan() and not backend.allocation
    jobs = ({f"Stage {stage}": item["wall_minutes"] for stage, item in budget["stages"].items()} if staged
            else {"Job": budget["wall_minutes"]})
    policy = backend.limits()["partitions"].get("batch", {}).get("max_wall_minutes")
    limit = min((value for value in (maximum, policy) if value), default=None)    # MaxTime 0 is unlimited
    for label, minutes in jobs.items():
        if limit and minutes > limit:
            size = f"is estimated at {minutes}" if staged else f"requests {minutes}"
            raise ValueError(f"{label} {size} minutes, but batch allows {limit}. "
                             + ("Reduce this stage's trial, episode or epoch count." if staged else
                                "Run stages separately or reduce the trial/episode/epoch count."))
        backend.validate_request("batch", slices, minutes)
    return {"partition_max_minutes": maximum, "partition_limit_checked": maximum is not None}


class LearningTasks:
    """Persist independent stages or a sequential pipeline, using the flight backend's Slurm transport."""

    def __init__(self, flights, *, history_roots=None):
        """Share the API's ownership lock, root and scheduler rather than creating a second service."""
        self.flights = flights
        self.backend = flights.backend
        self.root = flights.storage.learning_root
        flights.learning = self
        self.storages = learning_storages(flights.storage.root, layout=flights.storage.layout,
                                          history_roots=history_roots)
        self._display_references = {}

    def _display_reference(self, kind, directory, expected=None):
        """Cache display-only artifact hashes by file metadata; submission always verifies afresh."""
        directory = Path(directory).resolve(strict=True)
        names = [*ARTIFACT_FILES[kind], "learning_context.json"]
        if kind == "model":
            names.append("automl_search.json")
        signature = []
        for name in names:
            path = directory / name
            stat = path.stat() if path.is_file() else None
            signature.append((name, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) if stat else None))
        key = (kind, str(directory))
        cached = self._display_references.get(key)
        if cached is None or cached[0] != signature:
            cached = (signature, artifact_reference(kind, directory))
            self._display_references[key] = cached
        if expected is not None and cached[1]["metadata_sha256"] != expected["metadata_sha256"]:
            raise ValueError("Selected artifact changed after submission; select it again")
        return deepcopy(cached[1])

    def overview(self):
        """Return actual job history and registered results, trimmed to the workbench's fields; no synthetic values.

        get() keeps each task's full records; learning_results.overview_view decides what the 4 s poll carries.
        """
        tasks, errors = [], []
        try:
            for key, storage, path in owned_learning_records(self.storages):
                try:
                    tasks.append(self.get(f"{key}:{path.parent.name}"))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append(f"{path.parent}: {exc}")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        tasks.sort(key=lambda task: task["created_at"], reverse=True)
        # The tasks just read carry each record's purpose and artifacts, newest first, the order the CLI resolves
        # "latest" in; an unreadable record is already reported above.
        artifacts = list(learning_artifacts(self.storages, tasks, reference=self._display_reference, errors=errors))
        teachers, models, plans, dagger_plans, dataset_plans = {}, {}, {}, {}, {}
        for ref in artifacts:
            if ref["kind"] == "teacher":
                try:
                    directory = self._display_reference("teacher", ref["path"], ref)["path"]
                    summary = teachers[ref["path"]] = learning_results.optimization_summary(directory, teacher=True)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    teachers[ref["path"]] = {"error": str(exc)}
                    continue
                try:
                    # An older four-family teacher keeps its summary card; only its new-request plans fail.
                    summary.update(assessment_plan=learning_episode_plan(summary["scenarios"], "validate"),
                                   collection_plan=learning_episode_plan(summary["collection_families"], "collect"),
                                   dagger_plan=learning_episode_plan(summary["scenarios"], "dagger"))
                except (ValueError, KeyError, TypeError) as exc:
                    summary["plans_error"] = str(exc)
            elif ref["kind"] == "model":
                try:
                    directory = Path(self._display_reference("model", ref["path"], ref)["path"])
                    models[ref["path"]] = learning_results.training_summary(directory)
                    if models[ref["path"]] is not None:
                        # Step 6 offers a component flight (teacher or BC) only where its scene can fly one.
                        models[ref["path"]]["segment_available"] = segment_flight_available(directory)
                    info = read_json(directory / "model_info.json", {})
                    report = read_json(directory / "training_report.json", {})
                    source = info.get("stage") or ("dagger" if report.get("dagger") else
                              "train" if report.get("training_source") else "legacy")
                    status = info.get("validation_status")
                    if status is None:
                        qualified = report.get("training_final_qualified")
                        status = "qualified" if qualified is True else "failed" if qualified is False else "unvalidated"
                    ref.update(source_kind=source, validation_status=status)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    models[ref["path"]] = {"error": str(exc)}
                    plans[ref["path"]] = {"error": str(exc)}
                    dagger_plans[ref["path"]] = {"error": str(exc)}
                    continue
                try:
                    inherited = learning_results.artifact_episode_plans(directory)
                    plans[ref["path"]] = inherited["validate"] if inherited else None
                    dagger_plans[ref["path"]] = inherited["dagger"] if inherited else None
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    plans[ref["path"]] = {"error": str(exc)}
                    dagger_plans[ref["path"]] = {"error": str(exc)}
            elif ref["kind"] == "dataset":
                try:
                    directory = self._display_reference("dataset", ref["path"], ref)["path"]
                    dataset_plans[ref["path"]] = learning_results.artifact_episode_plans(directory)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    dataset_plans[ref["path"]] = {"error": str(exc)}
        return learning_results.overview_view({
            "settings": deepcopy(SETTINGS), "can_launch": self.backend.capabilities()["slurm"],
            "gpu_limits": self.backend.limits(), "scenario_families": list(SCENARIOS),
            "scene_scenarios": {scene: available_scenarios(scene) for scene in ("simple", *GROUP1_SCENE_MODES)},
            "tasks": tasks, "history_errors": errors, "artifacts": artifacts, "teacher_summaries": teachers,
            "model_summaries": models, "assessment_plans": plans, "dagger_plans": dagger_plans,
            "dataset_plans": dataset_plans, "scenario_previews": scenario_episode_previews(),
            "integer_ranges": {name: list(bounds) for name, bounds in INTEGER_RANGES.items()},
            "stage_inputs": {stage: list(kinds) for stage, kinds in STAGE_INPUTS.items()},
            "region_check_prerequisites": {name: list(needs) for name, needs in REGION_CHECK_PREREQUISITES.items()},
            # Read-only rule values the workbench shows: default flight-check limits and the capability names.
            "acceptance_limits": asdict(AcceptanceLimits()), "capability_labels": dict(CAPABILITY_LABELS),
            "command_family_labels": {name: family["label"] for name, family in BC_FAMILIES.items()},
            "search_catalog": {"control": {scene: teacher_control_space(learning_base_config(scene))
                                           for scene in ("simple", *GROUP1_SCENE_MODES)},
                               "training": training_space()}})

    def status_history(self):
        """Read owned task lifecycle states with Slurm reconciliation; malformed records block new submissions."""
        tasks, errors = [], []
        try:
            for key, _storage, path in owned_learning_records(self.storages):
                try:
                    tasks.append(self.status(f"{key}:{path.parent.name}"))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append(f"{path.parent}: {exc}")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        if errors:
            raise ValueError("Cannot verify existing learning jobs: " + "; ".join(errors))
        return sorted(tasks, key=lambda task: task["created_at"], reverse=True)

    def has_active_job(self):
        """Check lifecycle state without assembling historical models, curves or native flight summaries."""
        return any(task["state"] not in FINISHED for task in self.status_history())

    def register(self, kind, path):
        """Register an existing teacher/dataset/model without copying data or loading a model in the API."""
        ref = artifact_reference(kind, path)
        with self.flights.lock:
            refs = read_json(self.root / "artifacts.json", [])
            refs = [item for item in refs if (item["kind"], item["path"]) != (kind, ref["path"])]
            atomic_json(self.root / "artifacts.json", [ref, *refs][:100])
        return ref

    def start(self, body, *, prepared=None):
        """Freeze inputs and submit one managed task; prepare each GPU workload before execution."""
        prepared = prepared or prepare_learning_request(body, history=learning_records(self.storages))
        settings, refs, stages = (prepared[key] for key in ("settings", "inputs", "stages"))
        if not self.backend.capabilities()["slurm"]:
            raise ValueError("Local preview: GPU jobs can only start on the workstation through Slurm")
        if (prepared.get("purpose") in REGION_CHECKS
                and Path(refs["model"]["path"]).resolve().parent != self.flights.storage.model_root.resolve()):
            # Only a model published under this output root can record the capability a region check measures.
            raise ValueError("Region checks need a model published in this output's model library")
        with self.flights.lock, self.backend.submission_guard():
            if self.has_active_job():
                raise ValueError("Finish or cancel the current learning job first")
            if any(run.get("session", {}).get("state") in {"starting", "running", "paused", "idle", "closing"}
                   or any(c["state"] not in FINISHED | {"stopped"} for c in run["children"])
                   for run in self.flights.list()):
                raise ValueError("Stop the active flight before starting learning")
            time_budget = prepared["time_budget"]
            time_budget.update(check_learning_resources(self.backend, prepared))
            label = stages[0] if len(stages) == 1 else "pipeline"
            task_id, folder = self.flights.storage.create("learning", f"bc_{label}")
            request = {"id": task_id, "created_at": time.time(), "settings": settings, "inputs": refs,
                       "stages": stages, "state": "submitting", "job_id": None, "time_budget": time_budget,
                       "purpose": prepared.get("purpose", "training"),
                       "entrypoint": self.flights.storage.layout, "storage_layout": self.flights.storage.layout,
                       "storage_root": str(self.flights.storage.root)}
            for key in ("study_settings", "study_output", "resume", "continuation"):
                if key in prepared:
                    request[key] = prepared[key]
            atomic_json(folder / "request.json", request)
            return self._submit(folder, request)

    def _submit(self, folder, request, *, history_id=None):
        """Submit a prepared owned request; fresh runs and explicit recovery share one scheduler path."""
        settings, time_budget = request['settings'], request['time_budget']
        task_id, stage = request['id'], request['stages'][0]
        automatic_preparation = self.backend.needs_plan() and not self.backend.allocation
        env = clean_job_environment()
        env.update(INSPECTION_ROOT=str(self.backend.project), BC_WORKFLOW_REQUEST=str(folder / "request.json"),
                   RUN_CONFIG="", POLICY_CHECKPOINT="", PPO_CHECKPOINT="", SCENE_SOURCE="simple",
                   SCENE_USD=str(self.backend.project / "autonomous/scenes/simple_scene.usd"),
                   CONTROLLER="scripted", OBSERVATION_SOURCE="truth", TARGET_USD="", OUT_DIR=str(folder))
        command = self.backend.job_command("jwst-bc-" + stage, partition="batch",
            slices=settings["gpu_slices"], minutes=1 if automatic_preparation else time_budget["wall_minutes"],
            log_path=folder / "worker.log", script=self.backend.project / "sbatch/run_batch.sbatch")
        try:
            result = self.backend.submit_gpu(
                command, env=env, record=request, log_path=folder / "worker.log",
                slices=settings["gpu_slices"], minutes=time_budget["wall_minutes"],
                persist=lambda: atomic_json(folder / "request.json", request),
                preparation={"kind": "learning", "request_path": str(folder / "request.json")})
            job_id = result.stdout.strip().split(";")[0]
            if not re.fullmatch(r"\d+", job_id):
                raise RuntimeError("Slurm submission returned no unambiguous job ID")
            state = (read_json(folder / "progress.json", {}).get("state", "interrupted")
                     if getattr(result, "inline", False) else "queued")
            request.update(state=state, job_id=job_id)
        except subprocess.CalledProcessError as exc:
            request.update(state="failed", error=(exc.stderr or str(exc)).strip())
            atomic_json(folder / "request.json", request)
            exc.run_id = task_id
            raise
        except BaseException as exc:
            state = "interrupted" if request.get("owns_allocation") is False else "submission_unknown"
            request.update(state=state, error=str(exc))
            atomic_json(folder / "request.json", request)
            exc.run_id = task_id
            raise
        atomic_json(folder / "request.json", request)
        return self.get(history_id or task_id)

    def status(self, task_id):
        """Read lifecycle receipts and Slurm state without loading model summaries or flight result trees."""
        folder = self._folder(task_id)
        request = read_json(folder / "request.json")
        if request is None:
            raise FileNotFoundError("Learning job not found")
        progress = read_json(folder / "progress.json", {})
        item = {**request, **progress}
        item["purpose"] = request.get("purpose", "training")
        item["directory"] = str(folder)
        storage = self.storages[task_id.split(":", 1)[0]] if ":" in task_id else self.flights.storage
        item["history_id"] = f"{_root_key(storage)}:{request['id']}"
        entrypoint = request.get("entrypoint", request.get("storage_layout"))
        item["source"] = ("CLI" if entrypoint == "cli" or
                          entrypoint is None and folder.parent == storage.root / "headless/bc" else "Dashboard")
        gpu = read_json(folder / "gpu/status.json", {})
        if request.get('gpu_request') and gpu:
            item['gpu_preparation'] = gpu
            item['stage'] = gpu.get('stage') or item.get('stage') or request['stages'][0]
            if gpu.get('state') in {'failed', 'cancelled', 'submission_unknown'}:
                item.update(state=gpu['state'], error=gpu.get('error'))
            elif gpu.get('state') != 'completed':
                # A coordinator's queued receipt can outlive the child worker's startup.
                worker_started = progress.get('stage') == item['stage'] and progress.get('state') == 'running'
                item.update(state='running' if gpu['state'] == 'queued' and worker_started else gpu['state'])
            receipt = read_json(folder / 'gpu' / item['stage'] / 'worker_receipt.json', {})
            if item['state'] == 'failed' and receipt.get('error'):
                item['error'] = receipt['error']
        # Submission/foreground transport outcomes belong to this execution attempt. Retained
        # progress is useful for artifacts, but cannot turn a failed or unknown submission active.
        if request['state'] in {'failed', 'submission_unknown', 'interrupted'}:
            item.update(state=request['state'], error=request.get('error'))
        item.setdefault('stage', request['stages'][0])
        if (item["state"] not in FINISHED | {'submission_unknown'} and request.get("job_id")
                and self.backend.capabilities()["slurm"]):
            scheduler = self.backend.query_job(request["job_id"])
            item["scheduler_state"] = scheduler
            if scheduler in TERMINAL:
                item.update(state="cancelled" if scheduler.startswith("CANCELLED") else "interrupted",
                            error="GPU worker ended before a final receipt. Completed artifacts are retained.")
            elif scheduler == 'PENDING':
                item['state'] = 'queued'
            elif gpu.get('active_job_id'):
                child_state = self.backend.query_job(gpu['active_job_id'])
                item['worker_scheduler_state'] = child_state
                if child_state == 'PENDING':
                    item['state'] = 'queued'
                elif child_state == 'RUNNING' and item['state'] == 'queued':
                    item['state'] = 'starting'
        cancellation = read_json(folder / 'cancellation.json', {})
        if cancellation and item['state'] not in FINISHED:
            item['state'] = 'cancelling'
        stamps = [path.stat().st_mtime for path in (folder / 'progress.json', folder / 'gpu/status.json')
                  if path.is_file()]
        finished_at = max(stamps, default=request['created_at'])
        item['elapsed_seconds'] = max(0, (finished_at if item['state'] in FINISHED else time.time())
                                      - request['created_at'])
        return item

    def resume(self, task_id):
        """Resume an owned stopped workflow with its frozen scientific settings and a new execution attempt."""
        from autonomous.behavior_cloning.workflow_checkpoint import run_lock

        if not self.backend.capabilities()['slurm']:
            raise ValueError('BC recovery requires the workstation Slurm backend')
        with self.flights.lock, self.backend.submission_guard():
            item = self.status(task_id)
            recovery = self._recovery(item, verify=True)
            if not recovery['available']:
                raise ValueError(recovery['reason'])
            folder = self._folder(task_id)
            request = read_json(folder / 'request.json')
            self.backend.validate_allocation(request['settings']['gpu_slices'], request['time_budget']['wall_minutes'])
            with run_lock(folder / 'checkpoints'):
                self._prepare_resume_attempt(folder, request, recovery)
            return self._submit(folder, request, history_id=task_id)

    def _prepare_resume_attempt(self, folder, request, recovery):
        """Archive execution evidence and freeze one attempt while holding the workflow writer lock."""
        attempt = len(request.get('execution_attempts', [])) + 1
        # A previous crash may have archived scheduler files before request.json was replaced.
        # Retain that evidence and allocate a new attempt instead of blocking recovery forever.
        while (folder / 'execution_attempts' / f'attempt_{attempt:04d}').exists():
            attempt += 1
        request.setdefault('execution_attempts', []).append({
            'attempt': attempt, 'previous_job_id': request.get('job_id'), 'resumed_at': time.time(),
            'recovery': recovery})
        # Preserve scheduler evidence in the same task; never move scientific stage artifacts.
        archive = folder / 'execution_attempts' / f'attempt_{attempt:04d}'
        if not archive.resolve().is_relative_to(folder.resolve()):
            raise ValueError('Recovery archive escaped its owned task directory')
        archive.mkdir(parents=True, exist_ok=False)
        for name in ('gpu', 'worker.log', 'cancellation.json', 'stop_requested.json'):
            path = folder / name
            if path.exists():
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError('Recovery output escaped its owned task directory')
                path.rename(archive / name)
        request.update(resume=True, state='submitting', job_id=None)
        for key in ('error', 'gpu_request', 'owns_allocation', 'submission_error'):
            request.pop(key, None)
        previous = read_json(folder / 'progress.json', {})
        previous.update(state='preparing', error=None)
        atomic_json(folder / 'progress.json', previous)
        atomic_json(folder / 'request.json', request)

    def recovery(self, task_id, *, verify=True):
        """Return the shared recovery decision used by task selection, CLI inspection and Resume."""
        with self.flights.lock:
            return self._recovery(self.status(task_id), verify=verify)

    def _recovery(self, item, *, verify=False):
        """Separate cheap history metadata from explicit verification without weakening worker identity checks."""
        from autonomous.behavior_cloning.workflow_checkpoint import run_lock, source_fingerprint

        summary = {"available": False, "reason": None, "verified": verify, "stage": item.get("stage"),
                   "completed_stages": item.get("completed_stages", []), "training": [],
                   "cases": {"completed": 0, "total": 0},
                   "restart_scope": "Incomplete epochs and flight cases may run again; committed work is reused."}
        folder = Path(item['directory'])
        try:
            if verify:
                source_fingerprint.cache_clear()
            summary.update(learning_results.recovery_summary(item, verify=False))
            if summary.get('reason'):
                raise ValueError(summary['reason'])
            if item['state'] not in {'interrupted', 'cancelled', 'failed'}:
                raise ValueError('Only an interrupted, cancelled or failed workflow can be resumed')
            if not self.backend.capabilities()['slurm']:
                raise ValueError('BC recovery requires the workstation Slurm backend')
            gpu = read_json(folder / 'gpu/status.json', {})
            for job_id in {item.get('job_id'), gpu.get('active_job_id')} - {None}:
                if self.backend.query_job(job_id) not in TERMINAL:
                    raise ValueError('The previous allocation is still active or its state is unknown')
            if not summary.get('has_plan'):
                raise ValueError('This historical workflow has no recovery checkpoints; start a new run')
            for reference in item.get('inputs', {}).values():
                if not Path(reference['path']).is_dir():
                    raise ValueError('A recorded learning input is missing: ' + reference['path'])
            if verify:
                if self.has_active_job():
                    raise ValueError('Finish or cancel the active learning job first')
                if any(run.get('session', {}).get('state') in {'starting', 'running', 'paused', 'idle', 'closing'}
                       or any(c['state'] not in FINISHED | {'stopped'} for c in run['children'])
                       for run in self.flights.list()):
                    raise ValueError('Stop the active flight before resuming learning')
                with run_lock(folder / 'checkpoints'):
                    for reference in item.get('inputs', {}).values():
                        verify_reference(reference)
                    summary.update(learning_results.recovery_summary(item, verify=True))
                    if summary.get('reason'):
                        raise ValueError(summary['reason'])
            summary.update(available=True, reason=None, verified=verify)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            summary.update(available=False, reason=str(exc), verified=verify)
        return summary

    def get(self, task_id):
        """Combine owned lifecycle state with recorded results for Dashboard and CLI inspection."""
        item = self.status(task_id)
        storage = self.storages[task_id.split(":", 1)[0]] if ":" in task_id else self.flights.storage
        item["handoff_packages"] = storage.handoff_packages(Path(item["directory"]).name)
        item = learning_results.read_learning_results(item)
        item['recovery'] = self._recovery(item)
        return item

    def cancel(self, task_id):
        """Cancel this owned allocation; already completed artifacts remain reusable."""
        with self.flights.lock:
            item = self.status(task_id)
            if item['state'] == 'cancelling':
                return self.get(task_id)
            if item["state"] not in FINISHED:
                if item.get("owns_allocation") is False:
                    raise ValueError("This workflow uses an existing allocation; interrupt its foreground CLI, not Slurm")
                if not item.get("job_id"):
                    raise ValueError("Submission outcome is unknown; inspect Slurm before retrying")
                atomic_json(self._folder(task_id) / 'stop_requested.json', {'stop_requested': True})
                if not self.backend.request_preparation_stop(item):
                    self.backend.cancel_job(item['job_id'])
                atomic_json(self._folder(task_id) / 'cancellation.json', {'requested_at': time.time()})
            return self.get(task_id)

    def log_tail(self, task_id):
        """Include the current stage's actual error, with a bounded coordinator/worker log tail."""
        folder = self._folder(task_id)
        item = self.get(task_id)
        paths = [folder / 'worker.log', folder / 'gpu' / item['stage'] / 'worker.log']
        chunks = []
        for path in paths:
            if path.is_file() and path.resolve().is_relative_to(folder.resolve()):
                with path.open('rb') as handle:
                    handle.seek(max(0, path.stat().st_size - 30000))
                    chunks.append(str(path.relative_to(folder)) + '\n' + handle.read(30000).decode('utf-8', errors='replace'))
        return {'text': '\n\n'.join(chunks) or 'The GPU worker has not written a log yet.'}

    def validation_traces(self, task_id, *, batch="final"):
        """Read one recorded stage 5 comparison's per-seed traces on request; status polling never calls this."""
        folder = self._folder(task_id)
        if not (folder / "request.json").is_file():
            raise FileNotFoundError("Learning job not found")
        return learning_results.validation_traces(folder, batch)

    def playback(self, path, *, policy="bc", seed=None, steps=None, u2_handoff=False, region_history=None,
                 inspection_mode="total_nbv", segment_regions=None):
        """Start a saved BC model or its teacher on one seed in the live flight lifecycle, apart from assessment."""
        config = live_flight_config(path, policy=policy, seed=seed, steps=steps, u2_handoff=u2_handoff,
                                    region_history=region_history, inspection_mode=inspection_mode,
                                    segment_regions=segment_regions)
        if self.has_active_job():
            raise ValueError("Finish the learning job before opening a live flight")
        return self.flights.start(config)

    def _folder(self, task_id):
        """Resolve only current or explicitly registered history roots, never caller-supplied paths."""
        if ":" in task_id:
            key, task_id = task_id.split(":", 1)
            if key not in self.storages:
                raise ValueError("Unknown learning history root")
            storage = self.storages[key]
        else:
            storage = self.storages[_root_key(self.flights.storage)]
        folder = storage.directory(task_id, "learning")
        request = folder / "request.json"
        if request.exists() and hasattr(os, "getuid") and request.stat().st_uid != os.getuid():
            raise PermissionError("Learning history belongs to another account")
        return folder
