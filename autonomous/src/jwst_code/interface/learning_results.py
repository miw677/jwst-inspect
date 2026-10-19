"""Read saved BC artifacts and recorded progress for shared Dashboard and CLI presentation."""
from __future__ import annotations

import math
import os
from pathlib import Path

from autonomous.behavior_cloning.automl_settings import TRAINING_PARAMETERS
from autonomous.behavior_cloning.flight_cases import episode_count_plan
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, candidate_rank
from autonomous.behavior_cloning.p2_collect_demonstrations import COLLECTION_FAMILIES
from autonomous.behavior_cloning.p5_validate_flight import maneuver_outcomes
from autonomous.behavior_cloning.workflow import FINISHED, verify_reference
from autonomous.behavior_cloning.workflow_checkpoint import case_identifier
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from autonomous.evaluation.artifact_io import read_json


def read_learning_results(item):
    """Attach recorded stage details to an owned task after its lifecycle state has been resolved."""
    folder = Path(item["directory"])
    for stage, relative in (("optimize", "optimize/search.json"), ("collect", "collect/dataset/manifest.json"),
                            ("train", "train/training_progress.json"), ("dagger", "dagger/dagger_progress.json"),
                            ("validate", "validate/comparison.json")):
        item[stage + "_progress"] = read_json(folder / relative)
    item["dagger_result"] = read_json(folder / "dagger/result.json")
    item["automl_progress"] = read_json(folder / "train/automl_search.json")
    search = item['automl_progress']
    if search and search.get('state') == 'running':
        active = [entry for entry in search.get('trials', []) if entry.get('state') == 'running']
        search['running_trials'] = []
        for entry in active:
            candidate = Path(entry['directory']).resolve()
            if not candidate.is_relative_to((folder / 'train/candidates').resolve()):
                raise ValueError('Training progress path escapes its model task')
            progress = read_json(candidate / 'training_progress.json')
            search['running_trials'].append({'index': entry['index'], 'progress': progress})
        if search['running_trials']:
            current = search['running_trials'][0]
            search.update(current=current['progress'], active_trial=current['index'] + 1)
    item["selection_progress"] = read_json(folder / "validate/candidate_selection.json")
    item["development_comparisons"] = []
    for candidate in (item["selection_progress"] or {}).get("candidates", []):
        directory = (folder / "validate" / f"candidate_{candidate['index']:04d}" / "flight").resolve()
        if not directory.is_relative_to((folder / "validate").resolve()):
            raise ValueError("Candidate comparison escapes its task")
        comparison = read_json(directory / "comparison.json")
        if comparison:
            comparison_maneuver_outcomes(comparison)
            item["development_comparisons"].append({"index": candidate["index"], "comparison": comparison})
    comparison_maneuver_outcomes(item["validate_progress"])
    item["collection_progress"] = read_json(folder / "collect/collection_progress.json")
    collection = item["collection_progress"]
    if collection and collection.get("state") == "running" and collection.get("active_batch"):
        batch = (folder / "collect" / collection["active_batch"]).resolve()
        if batch.parent != (folder / "collect").resolve():
            raise ValueError("Invalid active collection batch")
        live = read_json(batch / "dataset/manifest.json")
        plan = read_json(batch / "experiment.json", {}).get("scenarios", [])
        # Parallel native cases publish individual shards before the batch merge is available.
        indexed = list(enumerate(live['episodes'])) if live else []
        checkpoint_cases = _checkpoint_case_paths(batch)
        if not live and checkpoint_cases is not None:
            for index, paths in checkpoint_cases.items():
                if paths.get('dataset'):
                    shard = read_json(paths['dataset'] / 'manifest.json', {})
                    indexed.extend((index, entry) for entry in shard.get('episodes', []))
        elif not live and (batch / 'workers').is_dir():
            for index in range(len(plan)):
                child = batch / 'workers' / f'case_{index:05d}'
                if not child.resolve().is_relative_to(batch):
                    raise ValueError('Demonstration progress path escapes its batch')
                shard = read_json(child / 'dataset/manifest.json', {})
                indexed.extend((index, entry) for entry in shard.get('episodes', []))
        offset = collection["recorded_before_batch"]
        saved = (item["collect_progress"] or {}).get("episodes", [])
        # Completed shards are visible immediately while the native batch is still flying later episodes.
        if indexed and len(saved) == offset:
            entries = [{**entry, "episode": offset + index + 1,
                        "scenario_family": plan[index]["name"].rsplit("_", 1)[0],
                        "episode_steps": collection["episode_steps"]}
                       for index, entry in indexed if index < len(plan)]
            item["collect_progress"] = {**(live or {}), "episodes": saved + entries}
            collection["qualified"] = {**collection["qualified"]}
            for entry in entries:
                collection["qualified"][entry["scenario_family"]] += bool(entry["qualified"] and entry["completed"])
        status = read_json(batch / "metrics/status.json", {})
        latest = status.get("latest") or {}
        if latest.get("episode_id"):
            collection.update(current_episode=offset + latest["episode_id"], current_step=latest["step"],
                              current_phase=latest["phase"])
    if collection and item["state"] in FINISHED and collection.get("state") in ("running", "calibrating"):
        collection.update(state=item["state"], error=item.get("error"))
    study_output = Path(item.get("study_output", folder / "optimize"))
    item["optimization_summary"] = optimization_summary(study_output)
    item["optimize_progress"] = read_json(study_output / "search.json")
    model = (item.get("stage_artifacts", {}).get("train", {}).get("model")
             or item.get("artifacts", {}).get("model") or item.get("inputs", {}).get("model"))
    model_directory = (folder / "train" if item["automl_progress"] or item["train_progress"]
                       else Path(model["path"]) if model else None)
    # Validation after refinement describes the DAgger model, not the earlier training checkpoint.
    refined = "dagger" in item.get("completed_stages", [])
    item["training_summary"] = (training_summary(model_directory, selection=None if refined else item["selection_progress"],
                                                comparison=None if refined else item["validate_progress"])
                                if model_directory is not None else None)
    teacher = item.get("artifacts", {}).get("teacher") or item.get("inputs", {}).get("teacher")
    if teacher and "collect" in item["stages"]:
        try:
            item["collection_teacher_summary"] = optimization_summary(verify_reference(teacher), teacher=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            item["collection_teacher_summary"] = {"error": str(exc)}
    item["folder"] = str(folder)
    item['flight_activity'] = learning_flight_activity(folder, item, study_output)
    return item


def optimization_summary(directory, *, teacher=False):
    """Present frozen search receipts or a verified teacher's executable parameters, never live form edits."""
    directory = Path(directory)
    settings = read_json(directory / "settings.json")
    if settings is None:
        return None
    result = read_json(directory / "result.json", {})
    config = (read_json(directory / "teacher_run_config.json", {}) if teacher else settings.get("base_config", {}))
    # A reusable teacher uses pinned export files. Its optional, mutable search history is not a source of truth.
    search = {} if teacher else read_json(directory / "search.json", {})
    feasible = [trial for trial in search.get("trials", []) if (trial.get("result") or {}).get("feasible")]
    best = max(feasible, key=lambda trial: candidate_rank(trial["result"]), default=None)
    if result.get("best_trial") is not None:
        best = next((trial for trial in feasible if trial["index"] == result["best_trial"]), None)
    selected = result.get("parameters", best["parameters"] if best else None)
    if teacher:
        selected = read_json(directory / "teacher_experiment.json", {}).get("parameters", {})
    # Old qualified exports may predate all-parameter search. Unsearched values came from their frozen config.
    fixed = settings.get("fixed_parameters", {})
    rows = []
    for name, (section, label, unit, *_rest) in CONTROL_PARAMETERS.items():
        baseline = config.get(section, {}).get(name)
        rows.append({"name": name, "label": label, "unit": unit,
                     "initial": settings.get("initial_parameters", {}).get(name, fixed.get(name, baseline)),
                     "range": settings.get("bounds", {}).get(name),
                     "selected": selected.get(name, fixed.get(name, baseline)) if selected is not None else None})
    validation = result.get("validation", {} if teacher else read_json(directory / "validation.json", {}))
    tested = {item["name"].rsplit("_", 1)[0] for item in settings.get("scenarios", [])}
    validated = {item["name"].rsplit("_", 1)[0] for item in settings.get("validation_scenarios", [])}
    return {"path": str(directory), "rows": rows,
            "status": result.get("status", "validated_teacher" if teacher else
                                 "feasible_unvalidated" if best else "searching"),
            "teacher_exported": result.get("teacher_exported") is True,
            "best_trial": result.get("best_trial", best["index"] if best else None),
            "search_result": result.get("search_result", best["result"] if best else None),
            "validation": validation,
            "scene": config.get("group1_scene_mode") if config.get("scene") == "group1" else config.get("scene"),
            "scenarios": sorted(tested),
            "collection_families": [name for name in COLLECTION_FAMILIES if name in tested & validated]}


def feedback_gate_summary(result):
    """Reduce a stored feedback-sensitivity result to the status and failures the Dashboard and CLI show."""
    if not isinstance(result, dict):
        return None
    return {"status": result.get("status"), "failed": result.get("status") == "failed",
            "failures": list(result.get("failures", [])),
            "skipped_probes": list(result.get("skipped_probes", []))}


def relabelled_rows(report):
    """Count the expert-relabelled copies a training report learned from, per split; None for older reports."""
    splits = report.get("splits") if isinstance(report, dict) else None
    if not isinstance(splits, dict):
        return None
    counts = {name: splits.get(name, {}).get("relabelled", {}).get("kept") for name in ("train", "validation")}
    return counts if all(isinstance(value, int) for value in counts.values()) else None


def training_summary(directory, *, selection=None, comparison=None):
    """Present recorded model choices and search ranges, distinguishing action-error and flight selection."""
    directory = Path(directory)
    search = read_json(directory / "automl_search.json", {})
    report = read_json(directory / "training_report.json", {})
    if not search and not report:
        return None
    space = search.get("settings", {}).get("space") or report.get("training_search_space", {})
    # The search receipt owns candidate selection; a trial that failed the feedback gate is never published.
    eligible = [trial for trial in search.get("trials", []) if trial.get("state") == "completed"
                and trial.get("feedback_gate") != "failed"
                and type(trial.get("validation_mse")) in (int, float) and math.isfinite(trial["validation_mse"])]
    selected = (next((trial for trial in eligible if trial["index"] == search["selected"]), None)
                if search.get("selected") is not None
                else min(eligible, key=lambda trial: trial["validation_mse"], default=None))
    status = ("training_selected" if search.get("state") == "completed" else
              "training_gate_failed" if search.get("state") == "failed" else
              "best_observed" if selected else "training_pending") if search else "saved_model"
    if selection:
        if selection.get("selected") is not None:
            index = selection["selected"]
            flight = next((entry for entry in selection.get("candidates", []) if entry["index"] == index), {})
            trained = next((entry for entry in search.get("trials", search.get("shortlist", []))
                            if entry["index"] == index), {})
            selected = {**trained, **flight}
            if not selected.get("parameters"):
                selected["parameters"] = trained.get("parameters", {})
            if flight.get("directory"):
                report = read_json(Path(flight["directory"]) / "training_report.json", {})
            status = "flight_selected"
            if comparison is not None:
                status = "flight_validated" if comparison.get("qualified") else "final_validation_failed"
        elif selection.get("state") == "rejected":
            status, selected, report = "flight_selection_failed", None, {}
        else:
            status = "flight_selection_running"
    elif report.get("training_selection") == "flight_selected":
        status = "flight_selected"
        if type(report.get("training_final_qualified")) is bool:
            status = "flight_validated" if report["training_final_qualified"] else "final_validation_failed"
    sizes = report.get("hidden_sizes", [])
    parameters = {key: report.get(key) for key in ("learning_rate", "batch_size", "weight_decay")}
    parameters.update(hidden_width=sizes[0] if sizes and len(set(sizes)) == 1 else None,
                      hidden_layers=len(sizes) if sizes else None)
    parameters.update((selected or {}).get("parameters", {}))
    rows = []
    for name, base in TRAINING_PARAMETERS.items():
        saved = space.get(name, {})
        rows.append({"name": name, "label": base["label"], "initial": saved.get("value"),
                     "range": [saved["low"], saved["high"]] if "low" in saved and "high" in saved else None,
                     "choices": saved.get("choices"), "step": saved.get("step"),
                     "selected": parameters.get(name)})
    return {"path": str(directory), "rows": rows, "status": status,
            "trial": (selected or {}).get("index", report.get("training_trial")),
            "validation_mse": (selected or {}).get("validation_mse", report.get("best_validation_mse")),
            "best_epoch": (selected or {}).get("best_epoch") or report.get("best_epoch"),
            "validation_recorded_mse": report.get("best_validation_recorded_mse"),
            "relabelled_rows": relabelled_rows(report),
            "feedback_gate": feedback_gate_summary(report.get("feedback_sensitivity")),
            "continuation_parent": report.get("continuation_parent"),
            "lineage": read_json(directory / "learning_context.json", {})}


def recovery_summary(item, *, verify=False):
    """Read owned checkpoint metadata; explicit verification uses the original checkpoint owners.

    Ignore captures, data shards, per-case attempts and archived scheduler trees. Routine polling reads
    small JSON records only; it never loads or hashes tensor generations or committed flight artifacts.
    """
    from autonomous.behavior_cloning.training_checkpoint import inspect_training_recovery
    from autonomous.behavior_cloning.p3_automl_search import require_training_study
    from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint, scientific_options

    folder = Path(item["directory"]).resolve()
    result = {"available": False, "reason": None, "verified": verify, "stage": item.get("stage"),
              "completed_stages": list(item.get("completed_stages", [])), "training": [],
              "cases": {"completed": 0, "total": 0},
              "restart_scope": "Incomplete epochs and flight cases may run again; committed work is reused."}
    plans = []
    for current, directories, _files in os.walk(folder, followlinks=False):
        parent = Path(current)
        if "checkpoints" in directories:
            plans.extend((parent / "checkpoints").glob("*/plan.json"))
        directories[:] = [name for name in directories if name not in
                          {"checkpoints", "metrics", "dataset", "group2_capture", "execution_attempts", ".git"}
                          and not name.startswith("case_") and not (parent / name).is_symlink()]
    result["has_plan"] = any(path.parent.name.startswith("workflow_") and
                             path.parent.parent.parent == folder for path in plans)
    for path in sorted(plans):
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Checkpoint plan escapes its owned task")
        plan = read_json(path)
        try:
            store = StageCheckpoint.open_saved(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if verify:
                raise
            result["reason"] = result["reason"] or str(exc)
            store = None
        if path.parent.name.startswith("workflow_"):
            identity = plan["identity"]
            if "options" in identity and identity["options"] != scientific_options(item["settings"]):
                result["reason"] = result["reason"] or "Workflow scientific settings changed since the saved plan"
            if identity.get("purpose", "training") != item.get("purpose", "training"):
                result["reason"] = result["reason"] or "Workflow purpose differs from the saved plan"
        if path.parent.name == "cases":
            cases = plan["identity"]["cases"]
            result["cases"]["total"] += len(cases)
            for number, case in enumerate(cases):
                receipt = read_json(path.parent / ("case_" + case_identifier(number, case) + ".json"))
                if receipt is not None:
                    if receipt.get("fingerprint") != plan["fingerprint"]:
                        raise ValueError("Flight receipt differs from its case plan")
                    result["cases"]["completed"] += 1
        if path.parent.name.startswith("workflow_"):
            for stage in plan["identity"].get("stages", []):
                receipt = read_json(path.parent / (stage + ".json"))
                if receipt is not None and receipt.get("fingerprint") == plan["fingerprint"]:
                    if stage not in result["completed_stages"]:
                        result["completed_stages"].append(stage)
        if verify:
            for receipt in path.parent.glob("*.json"):
                if receipt.name != "plan.json":
                    store.load(receipt.stem)
    training = folder / "train"
    search = read_json(training / "automl_search.json", {})
    try:
        require_training_study(training, verify=verify)
    except (OSError, ValueError) as exc:
        if verify:
            raise
        result["reason"] = result["reason"] or str(exc)
    rows = [(Path(entry["directory"]), entry.get("index"), None, entry.get("state"))
            for entry in search.get("trials", []) if entry.get("directory")]
    if not search and training.is_dir():
        rows.append((training, None, None, None))
    rows.extend((path / "round_model", None, int(path.name.split("_")[-1]), None)
                for path in sorted((folder / "dagger").glob("round_*")) if (path / "round_model").is_dir())
    for directory, trial, round_number, state in rows:
        if not directory.resolve().is_relative_to(folder):
            raise ValueError("Training checkpoint path escapes its owned task")
        progress = read_json(directory / "training_progress.json", {})
        saved = inspect_training_recovery(directory, verify=verify)
        result["training"].append({"directory": str(directory), "trial": trial, "round": round_number,
            "state": state or progress.get("state", "not_started"), "current_epoch": progress.get("epoch"), **saved})
    return result


def artifact_episode_plans(directory):
    """Read saved dataset/model lineage once; absent legacy lineage cannot supply inferred scenarios."""
    context = read_json(Path(directory) / "learning_context.json", {})
    reference = context.get("teacher")
    if reference is None:
        return None
    teacher = verify_reference(reference)
    scenarios = read_json(teacher / "settings.json")["scenarios"]
    names = sorted({case["name"].rsplit("_", 1)[0] for case in scenarios})
    return {**{stage: {**episode_count_plan(names, stage), "teacher_path": str(teacher)}
               for stage in ("collect", "dagger", "validate")}, "teacher_path": str(teacher)}


def comparison_maneuver_outcomes(comparison):
    """Enrich in-memory display episodes from recorded cases without rewriting comparison artifacts."""
    if not comparison:
        return
    limits = AcceptanceLimits(**comparison.get("limits", {}))
    scenarios = {(case["name"], case["seed"]): case for case in comparison.get("scenarios", [])}
    for report in comparison.get("reports", {}).values():
        for episode in report.get("episodes", []):
            case = scenarios.get((episode.get("scenario"), episode.get("seed")))
            episode["maneuver_outcomes"] = maneuver_outcomes(episode, case, limits)


def flight_batch_progress(directory):
    """Read case-level native receipts without loading telemetry or treating a partial flight as complete."""
    directory = Path(directory).resolve()
    plan = read_json(directory / 'experiment.json', {}).get('scenarios', [])
    rows = []
    checkpoint_cases = _checkpoint_case_paths(directory)
    parallel = (directory / 'workers').is_dir()
    shared_status = read_json(directory / 'metrics/status.json', {}) if not parallel else {}
    shared_config = read_json(directory / 'run_config.json', {}) if not parallel else {}
    for index, case in enumerate(plan):
        checkpointed = checkpoint_cases.get(index) if checkpoint_cases is not None else None
        child = (checkpointed['metrics'].parent if checkpointed else
                 directory / 'workers' / f'case_{index:05d}' if parallel else directory)
        if not child.resolve().is_relative_to(directory):
            raise ValueError('Flight progress path escapes its batch')
        isolated = parallel or checkpoint_cases is not None
        status = read_json(child / 'metrics/status.json', {}) if isolated else shared_status
        config = read_json(child / 'run_config.json', {}) if isolated else shared_config
        episode = 1 if isolated else index + 1
        summary = next((s for s in status.get('summaries', []) if s.get('episode_id') == episode), {})
        latest = status.get('latest') or {}
        completed = summary.get('episode_status') == 'completed' and not summary.get('partial', False)
        current = latest.get('episode_id') == episode and not completed
        budget = status.get('flight_budgets', {}).get(str(episode))
        state = 'completed' if completed else status.get('state', 'starting') if current else 'waiting'
        if not status and (isolated or index == 0) and (child / 'command.json').is_file():
            state = 'starting'
        rows.append({'index': index, 'scenario': case['name'].rsplit('_', 1)[0], 'state': state,
                     'step': latest.get('step') if current else summary.get('steps'),
                     'steps': case.get('base_steps', case.get('episode_steps')) or config.get('episode_length_steps'),
                     'budget': budget,
                     'phase': latest.get('phase') if current else None})
    return {'total': len(rows), 'completed': sum(row['state'] == 'completed' for row in rows), 'cases': rows}


def _checkpoint_case_paths(directory):
    """Resolve only an owned case's committed or latest attempt; retain legacy layout readers separately."""
    directory = Path(directory).resolve()
    for root in (directory, directory / 'workers'):
        if not root.resolve().is_relative_to(directory):
            raise ValueError('Checkpoint progress root escapes its batch')
        plan = read_json(root / 'checkpoints/cases/plan.json')
        if plan is None:
            continue
        paths = {}
        for index, case in enumerate(plan['identity']['cases']):
            identifier = 'case_' + case_identifier(index, case)
            owner = (root / identifier).resolve()
            if not owner.is_relative_to(directory):
                raise ValueError('Checkpoint case path escapes its batch')
            receipt = read_json(root / 'checkpoints/cases' / (identifier + '.json'))
            if receipt is not None and receipt.get('fingerprint') != plan['fingerprint']:
                raise ValueError('Flight receipt differs from its case plan')
            result = receipt['result'] if receipt is not None else None
            if result is not None:
                if result.get('directory'):
                    attempt = Path(result['directory'])
                    metrics, dataset = attempt / 'metrics', attempt / 'dataset'
                else:
                    metrics, dataset = Path(result['metrics']), result.get('dataset')
            else:
                attempts = sorted((root / identifier).glob('attempt_*'))
                if not attempts:
                    attempts = [owner / 'pending']
                attempt = attempts[-1]
                metrics = attempt / ('flight/metrics' if (attempt / 'flight').is_dir() else 'metrics')
                dataset = attempt / 'dataset'
            resolved = {'metrics': Path(metrics).resolve(),
                        'dataset': Path(dataset).resolve() if dataset else None}
            if any(path is not None and not path.is_relative_to(owner)
                   for path in resolved.values()):
                raise ValueError('Checkpoint progress path escapes its owned case')
            paths[index] = resolved
        return paths
    return None


def learning_flight_activity(folder, item, study_output):
    """Locate the current known workflow batch and expose serial/parallel progress using existing receipts."""
    stage = item['stage']
    directory, label = None, None
    if stage == 'optimize':
        trials = (item.get('optimize_progress') or {}).get('trials', [])
        active = next((trial for trial in trials if not trial.get('result')), None)
        if active and active.get('attempts'):
            directory = Path(active['attempts'][-1]['directory']).resolve()
            if not directory.is_relative_to(study_output.resolve()):
                raise ValueError('Search progress path escapes its study')
            label = f"Parameter set {active['index'] + 1}"
        else:
            paths = [p for p in study_output.glob('validation_*_*') if p.is_dir()]
            if paths:
                directory = max(paths, key=lambda path: path.stat().st_mtime)
                label = 'Teacher validation' if 'candidate' in directory.name else 'Baseline validation'
    elif stage == 'collect':
        collection = item.get('collection_progress') or {}
        name = 'calibration' if collection.get('state') == 'calibrating' else collection.get('active_batch')
        if name:
            directory = (folder / 'collect' / name).resolve()
            if directory.parent != (folder / 'collect').resolve():
                raise ValueError('Collection progress path escapes its stage')
            label = 'Measuring maneuver duration' if name == 'calibration' else 'Collecting demonstrations'
    elif stage == 'dagger':
        progress = item.get('dagger_progress') or {}
        round_number = progress.get('round')
        if type(round_number) is int and round_number > 0 and progress.get('phase') == 'collecting':
            directory = folder / 'dagger' / f'round_{round_number:02d}' / 'flights'
            label = f'DAgger round {round_number} · collecting teacher labels'
    elif stage == 'validate':
        root = folder / 'validate'
        if (root / 'final').is_dir():
            directory, label = root / 'final', 'Final assessment'
        else:
            candidates = [p for p in root.glob('candidate_*') if (p / 'flight').is_dir()]
            if candidates:
                candidate = max(candidates, key=lambda path: (path / 'flight').stat().st_mtime)
                directory, label = candidate / 'flight', f"Candidate {int(candidate.name.split('_')[-1]) + 1} selection"
            elif (root / 'teacher').is_dir():
                directory, label = root, 'Final assessment'
        if directory:
            comparison = read_json(directory / 'comparison.json', {})
            recorded = comparison.get('flight_directories') or read_json(
                directory / 'flight_progress.json', {}).get('flight_directories', {})
            names = tuple(recorded) if recorded else ('teacher', 'bc', 'original_bc') if (
                directory / 'original_bc').is_dir() else ('teacher', 'bc')
            if any(name not in ('teacher', 'bc', 'original_bc') for name in names):
                raise ValueError('Unknown validation policy progress')
            paths = {name: Path(recorded.get(name, directory / name)).resolve() for name in names}
            if any(not path.is_relative_to(root.resolve()) for path in paths.values()):
                raise ValueError('Validation progress path escapes its task')
            policies = {name: flight_batch_progress(path) for name, path in paths.items()}
            done = [{row['index'] for row in batch['cases'] if row['state'] == 'completed'}
                    for batch in policies.values()]
            rows = [{**row, 'policy': name} for name, batch in policies.items() for row in batch['cases']]
            return {'label': label, 'total': max(batch['total'] for batch in policies.values()),
                    'completed': len(set.intersection(*done)), 'cases': rows}
    return {'label': label, **flight_batch_progress(directory)} if directory else None
