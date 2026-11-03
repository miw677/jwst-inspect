"""Search BC training configurations against one frozen dataset split and publish reusable candidates.

This module trains numerical models only. Native candidate flights and final held-out testing are
orchestrated by the workflow launcher; test errors never guide the search.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
import multiprocessing
import os
import hashlib
import json
from pathlib import Path
import shutil
import math

import torch

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.p3_train import PreparedTrainingData, train_candidate
from autonomous.behavior_cloning.feedback_probes import require_feedback_gate
from autonomous.behavior_cloning.automl_settings import require_optuna, suggest_parameters, training_space
from autonomous.behavior_cloning.training_checkpoint import (
    TrainingInterrupted, training_stop_requested, training_signal_handlers,
)
from autonomous.behavior_cloning.workflow_checkpoint import run_lock


def run_training_search(reference, options, folder, *, services, memory_budget_bytes=None):
    """Run stage 3 on the allocated GPU and bind its model artifact to the verified dataset lineage."""
    dataset = services.verify_reference(reference)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requested but CUDA is unavailable in this allocation")
    if options.get("training_automl", True):
        tune_bc(dataset, folder, space=options["training_space"], trials=options["training_trials"],
                epochs=options["epochs"], patience=options["patience"], seed=options["seed"],
                shortlist=options["shortlist"], device="cuda:0", resume=options.get("resume", False),
                training_data_device=options.get("training_data_device", "auto"),
                checkpoint_every=options.get("checkpoint_every", 1), memory_budget_bytes=memory_budget_bytes)
    else:
        parameters = {name: item["value"] for name, item in training_space(options["training_space"]).items()}
        report = train_candidate(dataset, folder, epochs=options["epochs"], patience=options["patience"],
                        seed=options["seed"], split_seed=options["seed"], device="cuda:0", evaluate_test=False,
                        hidden_sizes=(parameters["hidden_width"],) * parameters["hidden_layers"],
                        learning_rate=parameters["learning_rate"], batch_size=parameters["batch_size"],
                        weight_decay=parameters["weight_decay"], resume=options.get("resume", False),
                        continue_from=options.get("continue_from") or None,
                        continue_from_sha256=options.get("continue_from_sha256") or None,
                        training_data_device=options.get("training_data_device", "auto"),
                        checkpoint_every=options.get("checkpoint_every", 1), memory_budget_bytes=memory_budget_bytes)
        require_feedback_gate(report)
    context = read_json(dataset / "learning_context.json", {})
    context["dataset"] = reference
    dataset_seeds = {episode["seed"] for episode in read_json(dataset / "manifest.json")["episodes"]}
    context["excluded_seeds"] = sorted(set(context.get("excluded_seeds", [])) | dataset_seeds)
    atomic_json(folder / "learning_context.json", context)
    return services.artifact_reference("model", folder)


def tune_bc(dataset, output, *, space=None, trials=12, epochs=100, patience=15,
            seed=20260904, device="cuda:0", shortlist=3, resume=False, training_data_device="auto",
            checkpoint_every=1, stop_requested=None, memory_budget_bytes=None):
    """Run or explicitly resume TPE under one study writer; completed and interrupted trials keep their identity."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output, name="study.lock"):
        if not resume and any((output / name).exists() for name in ("automl_search.json", "training.sqlite3")):
            raise FileExistsError("BC search already exists; explicitly request resume")
        return _tune_bc(dataset, output, space=space, trials=trials, epochs=epochs, patience=patience,
                        seed=seed, device=device, shortlist=shortlist, resume=resume,
                        training_data_device=training_data_device, checkpoint_every=checkpoint_every,
                        stop_requested=stop_requested, memory_budget_bytes=memory_budget_bytes)


def _tune_bc(dataset, output, *, space, trials, epochs, patience, seed, device, shortlist, resume,
             training_data_device, checkpoint_every, stop_requested, memory_budget_bytes):
    """Own ask/tell receipts while numerical workers own epoch state and idempotent intermediate reports."""
    if type(trials) is not int or trials < 1 or type(shortlist) is not int or not 1 <= shortlist <= trials:
        raise ValueError("Positive trial budget and a shortlist within that budget are required")
    optuna = require_optuna()
    source, output = Path(dataset).resolve(strict=True), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    require_training_study(output, verify=True)
    space = training_space(space)
    settings = {"space": space, "trials": trials, "epochs": epochs, "patience": patience, "seed": seed,
                "shortlist": shortlist, "dataset": str(source),
                "dataset_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in Path(__file__).parent.glob("*.py")}}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    path = output / "automl_search.json"
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("BC search configuration changed; use a new result directory")
    else:
        state = {"schema": "jwst-bc-automl-v1", "fingerprint": fingerprint, "settings": settings,
                 "candidate_root": str(output / "candidates"),
                 "state": "running", "trials": [], "importance": {}, "selected": None}
    study = optuna.create_study(
        study_name="bc-training", storage="sqlite:///" + (output / "training.sqlite3").as_posix(),
        direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(6, trials)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=min(4, trials), n_warmup_steps=5),
    )
    if study.user_attrs.get("fingerprint") not in (None, fingerprint):
        raise ValueError("BC study database differs from its frozen configuration")
    study.set_user_attr("fingerprint", fingerprint)
    if not study.trials:
        study.enqueue_trial({key: item["value"] for key, item in space.items()})
    atomic_json(path, state, nonfinite="error", sort_keys=True)
    workers = min(trials, int(os.environ.get("JWST_GPU_WORKERS", "1")))
    if workers < 1:
        raise ValueError("Measured GPU worker count must be positive")
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            if workers > 1 else None)
    pending = {}
    training_data = None
    state['workers'] = workers
    stop_file = output / "training_stop_requested.json"
    stop_file.unlink(missing_ok=True)
    index = 0
    try:
        while index < trials or pending:
            if training_stop_requested(stop_requested):
                raise TrainingInterrupted("BC training search stop requested")
            while index < trials and len(pending) < workers:
                if index < len(state['trials']) and state['trials'][index]['state'] in ('completed', 'pruned'):
                    entry = state['trials'][index]
                    if entry['state'] == 'completed' and candidate_hashes(entry['directory']) != entry['artifact_sha256']:
                        raise ValueError('Completed BC candidate artifacts changed; refusing unsafe reuse')
                    index += 1
                    continue
                if index < len(state['trials']):
                    entry = state['trials'][index]
                    frozen = next(t for t in study.trials if t.number == entry['number'])
                    if frozen.state.is_finished():
                        if frozen.state == optuna.trial.TrialState.COMPLETE:
                            report = read_json(Path(entry['directory']) / 'training_report.json')
                            if (report is None or not (Path(entry['directory']) / 'policy.pt').is_file()
                                    or report['best_validation_mse'] != frozen.value
                                    or candidate_hashes(entry['directory']) !=
                                    frozen.user_attrs.get('bc_candidate_artifact_sha256')):
                                raise ValueError('Committed Optuna trial differs from its completed training artifacts')
                            entry.update(state='completed', validation_mse=report['best_validation_mse'],
                                         best_epoch=report['best_epoch'],
                                         feedback_gate=report.get('feedback_sensitivity', {}).get('status'),
                                         artifact_sha256=candidate_hashes(entry['directory']))
                        elif frozen.state == optuna.trial.TrialState.PRUNED:
                            entry['state'] = 'pruned'
                        else:
                            raise ValueError('Cannot resume a failed training trial')
                        atomic_json(path, state, nonfinite="error", sort_keys=True)
                        index += 1
                        continue
                    trial = optuna.trial.Trial(study, frozen._trial_id)
                else:
                    recorded = {entry['number'] for entry in state['trials']}
                    orphaned = [trial for trial in study.trials
                                if trial.state == optuna.trial.TrialState.RUNNING and trial.number not in recorded]
                    trial = optuna.trial.Trial(study, orphaned[0]._trial_id) if orphaned else study.ask()
                    entry = {'index': index, 'number': trial.number, 'state': 'running', 'attempts': [],
                             'parameters': suggest_parameters(trial, space), 'validation_mse': None}
                    state['trials'].append(entry)
                directory = (Path(entry['directory']) if entry.get('directory') else
                             output / 'candidates' / f"trial_{index:04d}_attempt_01")
                if not entry['attempts']:
                    entry['attempts'].append(str(directory))
                entry.update(state='running', directory=str(directory))
                state.update(state='running', active_trial=index + 1)
                atomic_json(path, state, nonfinite="error", sort_keys=True)
                task = {'source': str(source), 'directory': str(directory), 'parameters': entry['parameters'],
                        'epochs': epochs, 'patience': patience, 'seed': seed, 'index': index, 'device': device,
                        'dataset_sha256': settings['dataset_sha256'], 'trial_id': trial._trial_id,
                        'storage': 'sqlite:///' + (output / 'training.sqlite3').as_posix(), 'trials': trials,
                        'resume': resume and directory.exists(), 'training_data_device': training_data_device,
                        'checkpoint_every': checkpoint_every, 'stop_file': str(stop_file), 'memory_workers': workers,
                        'memory_budget_bytes': (memory_budget_bytes // workers
                                                if memory_budget_bytes is not None else None)}
                index += 1
                if pool:
                    pending[pool.submit(train_search_candidate, task)] = (entry, trial)
                else:
                    if training_data is None:
                        training_data = PreparedTrainingData(source, seed)
                    result = train_search_candidate(task, training_data=training_data, trial=trial,
                                                    stop_requested=stop_requested)
                    finish_search_candidate(result, entry, trial, study)
                    state['current'] = read_json(directory / 'training_progress.json')
                    atomic_json(path, state, nonfinite="error", sort_keys=True)
            if pending:
                finished, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    entry, trial = pending.pop(future)
                    finish_search_candidate(future.result(), entry, trial, study)
                    state['current'] = read_json(Path(entry['directory']) / 'training_progress.json')
                atomic_json(path, state, nonfinite="error", sort_keys=True)
    except BaseException as exc:
        atomic_json(stop_file, {'requested': True})
        for entry in state['trials']:
            if entry['state'] == 'running':
                entry.update(state='interrupted', error=str(exc))
        state.update(state='interrupted')
        atomic_json(path, state, nonfinite="error", sort_keys=True)
        if pool:
            # Workers can finish their epoch and commit. A wedged worker cannot block cancellation indefinitely.
            wait(pending, timeout=30)
            for process in pool._processes.values():
                if process.is_alive():
                    # SIGTERM is cooperative in numerical workers; use a hard stop after the grace period.
                    process.kill()
        raise
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    completed = sorted((t for t in state["trials"] if t["state"] == "completed"), key=lambda t: t["validation_mse"])
    if not completed:
        raise RuntimeError("No BC candidate completed training")
    # Validation error ranks the candidates; a failed feedback-sensitivity gate removes one from publication.
    eligible = [t for t in completed if t.get("feedback_gate") != "failed"]
    if not eligible:
        state.update(state="failed")
        atomic_json(path, state, nonfinite="error", sort_keys=True)
        raise RuntimeError("No BC candidate passed the feedback-sensitivity gate")
    state.update(state="completed", selected=eligible[0]["index"], shortlist=eligible[:shortlist])
    if len(completed) >= 8:
        try:
            state["importance"] = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=seed))
        except (ValueError, RuntimeError):
            state["importance"] = {}
    publish_candidate(eligible[0]["directory"], output)
    state.update(active_trial=eligible[0]["index"] + 1,
                 current=json.loads((output / "training_progress.json").read_text(encoding="utf-8")))
    atomic_json(path, state, nonfinite="error", sort_keys=True)
    return state


def publish_candidate(source, output):
    """Copy one completed candidate into the standard model artifact layout and fix its playback path."""
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("policy.pt", "training_report.json", "bc_run_config.json", "training_progress.json",
                 "training_env.json"):
        if (source / name).is_file():
            temporary = output / (name + ".tmp")
            shutil.copyfile(source / name, temporary)
            temporary.replace(output / name)
    config = output / "bc_run_config.json"
    if config.is_file():
        value = json.loads(config.read_text(encoding="utf-8"))
        value["checkpoint"] = str(output / "policy.pt")
        atomic_json(config, value, nonfinite="error", sort_keys=True)


def candidate_hashes(directory):
    """Bind candidate weights and playback metadata to the search receipt before flight selection."""
    return {name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
            for name in ("policy.pt", "training_report.json", "bc_run_config.json")
            if (Path(directory) / name).is_file()}


def require_training_study(directory, *, verify=False):
    """A recorded AutoML search must retain its original database; never silently create a replacement."""
    directory = Path(directory)
    if not (directory / "automl_search.json").is_file():
        return
    database = directory / "training.sqlite3"
    if not database.is_file() or database.stat().st_size == 0:
        raise ValueError("The original AutoML study database is missing; restore it before resuming")
    if verify:
        import sqlite3
        optuna = require_optuna()
        from sqlalchemy.exc import SQLAlchemyError

        try:
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("The original AutoML study database is damaged")
        except sqlite3.DatabaseError as exc:
            raise ValueError("The original AutoML study database is unreadable: " + str(exc)) from exc
        # Read through Optuna's own schema with SQLite enforcing read-only access. No missing study,
        # schema table or fingerprint may be created merely by selecting an interrupted task.
        storage = None
        try:
            storage = optuna.storages.RDBStorage(
                "sqlite:///" + database.resolve().as_uri() + "?mode=ro&uri=true", skip_table_creation=True)
            study = optuna.load_study(study_name="bc-training", storage=storage)
            saved = read_json(directory / "automl_search.json")
            if study.user_attrs.get("fingerprint") != saved.get("fingerprint") or not saved.get("fingerprint"):
                raise ValueError("The original AutoML study fingerprint differs from its saved search")
            trials = {trial.number: trial for trial in study.get_trials(deepcopy=False)}
            for entry in saved.get("trials", []):
                trial = trials.get(entry["number"])
                if trial is None or trial.params != entry["parameters"]:
                    raise ValueError("The original AutoML study is missing a recorded trial or its parameters changed")
                if trial.state == optuna.trial.TrialState.FAIL:
                    raise ValueError("Cannot resume a failed training trial")
                if entry["state"] in ("completed", "pruned"):
                    expected = (optuna.trial.TrialState.COMPLETE if entry["state"] == "completed"
                                else optuna.trial.TrialState.PRUNED)
                    if trial.state != expected:
                        raise ValueError("The original AutoML trial state differs from its committed search receipt")
                if entry["state"] == "completed" and candidate_hashes(entry["directory"]) != entry["artifact_sha256"]:
                    raise ValueError("Completed BC candidate artifacts changed; refusing unsafe reuse")
        except (KeyError, RuntimeError, SQLAlchemyError) as exc:
            raise ValueError("The original AutoML study cannot be recovered: " + str(exc)) from exc
        finally:
            if storage is not None:
                storage.remove_session()
                storage.engine.dispose()


# A spawned candidate worker verifies and retains one dataset; the parent owns study proposals and results.
_worker_data = None


def train_search_candidate(task, *, training_data=None, trial=None, stop_requested=None):
    """Train one proposed candidate in an isolated process and report pruning against the same frozen split."""
    with training_signal_handlers() as signalled:
        return _train_search_candidate(task, training_data=training_data, trial=trial,
            stop_requested=lambda: signalled() or (stop_requested is not None and stop_requested()))


def _train_search_candidate(task, *, training_data, trial, stop_requested):
    """Keep trial setup, epoch reporting and training inside the worker's cooperative signal lifetime."""
    global _worker_data
    optuna = require_optuna()
    if trial is None:
        study = optuna.load_study(study_name='bc-training', storage=task['storage'],
            pruner=optuna.pruners.MedianPruner(n_startup_trials=min(4, task['trials']), n_warmup_steps=5))
        trial = optuna.trial.Trial(study, task['trial_id'])
    if training_data is None:
        key = (task['source'], task['seed'], task['dataset_sha256'])
        if _worker_data is None or _worker_data[0] != key:
            _worker_data = (key, PreparedTrainingData(task['source'], task['seed']))
        training_data = _worker_data[1]
    if training_data.manifest_sha256 != task['dataset_sha256']:
        raise ValueError('Demonstration manifest changed after search configuration was frozen')
    frozen = trial._get_latest_trial()
    previous = dict(frozen.intermediate_values)
    decisions = {int(key.removeprefix('bc_prune_epoch_')): value for key, value in frozen.user_attrs.items()
                 if key.startswith('bc_prune_epoch_')}

    def report_epoch(epoch, metrics):
        """Reconcile committed epochs and recheck pruning after a report/prune crash without conflicting values."""
        value = metrics['validation']['scaled_mse']     # the objective training minimizes and ranks by
        if epoch in previous:
            if not math.isclose(previous[epoch], value, rel_tol=1e-6, abs_tol=1e-10):
                raise ValueError("Resumed BC epoch conflicts with its Optuna intermediate report")
        else:
            trial.report(value, epoch)
            previous[epoch] = value
        if epoch not in decisions:
            if epoch < max(previous, default=0):
                raise ValueError("BC pruning decision missing before a later committed epoch")
            decisions[epoch] = bool(trial.should_prune())
            trial.set_user_attr(f'bc_prune_epoch_{epoch}', decisions[epoch])
        # An accepted epoch cannot be retroactively pruned after other candidates finish during downtime.
        if decisions[epoch]:
            raise optuna.TrialPruned()

    parameters = task['parameters']
    try:
        report = train_candidate(task['source'], Path(task['directory']), epochs=task['epochs'],
            patience=task['patience'], device=task['device'], seed=task['seed'] + task['index'],
            split_seed=task['seed'], evaluate_test=False, on_epoch=report_epoch,
            hidden_sizes=(parameters['hidden_width'],) * parameters['hidden_layers'],
            learning_rate=parameters['learning_rate'], batch_size=parameters['batch_size'],
            weight_decay=parameters['weight_decay'],
            training_data=training_data, resume=task.get('resume', False),
            training_data_device=task.get('training_data_device', 'auto'),
            memory_workers=task.get('memory_workers', 1),
            memory_budget_bytes=task.get('memory_budget_bytes'),
            checkpoint_every=task.get('checkpoint_every', 1),
            stop_requested=lambda: (bool(task.get('stop_file') and Path(task['stop_file']).is_file())
                                    or (stop_requested is not None and stop_requested())))
        return {'state': 'completed', 'validation_mse': report['best_validation_mse'],
                'best_epoch': report['best_epoch'], 'feedback_gate': report['feedback_sensitivity']['status'],
                'artifact_sha256': candidate_hashes(Path(task['directory']))}
    except optuna.TrialPruned:
        return {'state': 'pruned'}


def finish_search_candidate(result, entry, trial, study):
    """Let the study owner commit one finished candidate before updating its JSON receipt."""
    optuna = require_optuna()
    if result['state'] == 'pruned':
        study.tell(trial, state=optuna.trial.TrialState.PRUNED, skip_if_finished=True)
    else:
        if 'artifact_sha256' in result:
            trial.set_user_attr('bc_candidate_artifact_sha256', result['artifact_sha256'])
        study.tell(trial, result['validation_mse'], skip_if_finished=True)
    entry.update(result)
