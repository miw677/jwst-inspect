"""Resolve CLI commands through shared configuration and task managers; no physics or ML algorithms."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.run_config import apply_to_args
from interface.flight_tasks import FlightTasks, TERMINAL as FLIGHT_FINISHED
from interface.learning_tasks import FINISHED, STAGES, LearningTasks
from interface.learning_requests import SETTINGS, estimate_learning_time, prepare_learning_request
from interface.task_storage import RECORD_NAMES, TaskStorage, default_output_root
from interface.flight_control import parse_command_parameters
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from launchers.run_autonomous import build_parser as build_flight_parser


NATIVE_DIAGNOSTICS = {
    "abort_every", "abort_trigger_step", "gate_min_episodes", "flight_experiment", "acceptance_limits",
    "bc_dataset_dir", "bc_history_steps", "scene_usd", "target_usd", "group1_scene_usd", "capture_frame",
    "group2_save_mode", "group2_storage_root", "group2_retention_root", "u2_handoff_root", "u2_context",
    "require_green", "control_dir",
}


def build_parser():
    """Reuse native flight options and add workflow/resource operations; omitted values stay omitted."""
    parser = build_flight_parser()
    parser.description = "Run Scripted/BC on the workstation with shared Dashboard defaults and Slurm submission."
    parser.allow_abbrev = False
    for action in parser._actions:
        action.default = argparse.SUPPRESS
        if action.dest in NATIVE_DIAGNOSTICS:
            action.help = argparse.SUPPRESS
        elif action.dest == "run_config":
            action.help = "Saved JSON configuration; explicit run_cli flags take precedence."
        elif action.dest == "run_id":
            action.help = "Existing managed flight ID for --command."
        elif action.dest == "episodes":
            action.help = ("Flight episodes (default 1); BC collection: total flights, default 10 per scenario. "
                           "Use a multiple of the effective scenario count N, at least 3 flights and at most 100.")
        elif action.dest == "config_edits":
            action.help = "Shared flight FIELD=JSON override; BC learning also accepts u2_handoff=true/false."
    parser.add_argument("--config", dest="run_config", default=argparse.SUPPRESS,
                        help="Saved flight configuration or BC settings/workflow JSON; explicit flags take precedence.")
    parser.add_argument("--mode", choices=("headless", "webrtc"), default=argparse.SUPPRESS)
    parser.add_argument("--scene", choices=("simple", *GROUP1_SCENE_MODES), default=argparse.SUPPRESS)
    parser.add_argument("--gpu-slices", type=int, default=argparse.SUPPRESS,
                        help="Requested Slurm slices, 1..32; default 4. Allocation remains subject to server limits.")
    time_options = parser.add_mutually_exclusive_group()
    time_options.add_argument("--gpu-time-limit", type=int, default=argparse.SUPPRESS, metavar="MINUTES",
                              help="Manual wall time. Omitted: flight 60 minutes; BC automatic estimate.")
    time_options.add_argument("--auto-gpu-time", dest="gpu_time_limit", action="store_const", const=None,
                              default=argparse.SUPPRESS, help="Clear a saved manual limit; use default/estimated time.")
    parser.add_argument("--gpu-plan", default=argparse.SUPPRESS, help="Existing measured workstation GPU-plan JSON.")
    parser.add_argument("--output", default=argparse.SUPPRESS,
                        help="Shared output root (default /data/scratch/<user>/jwst_output); flight and BC results stay grouped.")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default=argparse.SUPPRESS)
    parser.add_argument("--run-remaining", action="store_true", default=argparse.SUPPRESS)
    for kind in ("teacher", "dataset", "model"):
        parser.add_argument("--" + kind, default=argparse.SUPPRESS, help=f"Existing workstation {kind} directory.")
    learning_help = {
        "epochs": "Stage 3 maximum training epochs per configuration: 1..500, default 100; independent of DAgger.",
        "validation_episodes": ("Validation cases: default 2 per scenario; a positive multiple of the effective "
                                "scenario count N, at most 100. Each compared policy flies the same cases."),
        "dagger_rounds": "DAgger collection/retraining rounds: 1..10, default 1; independent of scenario count.",
        "dagger_episodes": ("DAgger flights per round: default 1 per scenario; a positive multiple of the effective "
                            "scenario count N, at most 100, equally allocated among scenarios."),
        "dagger_epochs": "DAgger maximum retraining epochs per round: 1..500, default 100; independent of --epochs.",
    }
    for flag, key in (("trials", "trials"), ("steps", "steps"), ("training-trials", "training_trials"),
                      ("epochs", "epochs"), ("validation-episodes", "validation_episodes"), ("shortlist", "shortlist"),
                      ("dagger-rounds", "dagger_rounds"), ("dagger-episodes", "dagger_episodes"),
                      ("dagger-epochs", "dagger_epochs")):
        parser.add_argument("--" + flag, type=int, dest=key, default=argparse.SUPPRESS,
                            help=learning_help.get(key, f"BC {key}; Dashboard default {SETTINGS[key]}."))
    parser.add_argument("--training-automl", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help="Search training configurations (default on); --no-training-automl trains one configuration.")
    parser.add_argument("--dagger", dest="dagger_enabled", action=argparse.BooleanOptionalAction,
                        default=argparse.SUPPRESS,
                        help="Include DAgger in remaining steps (default off). --stage dagger runs it explicitly.")
    parser.add_argument("--scenarios", nargs="+", choices=("nominal", "hover", "abort_return", "combined"),
                        default=argparse.SUPPRESS,
                        help=("Teacher search scenarios; nominal (Inspection) is always included, default all four. "
                              "Later stages use their saved teacher/model scenarios."))
    parser.add_argument("--learning-set", action="append", default=argparse.SUPPRESS, metavar="FIELD=JSON",
                        help="Validated BC settings, including parameter_space/training_space when loading studies.")
    parser.add_argument("--keep-capture", action="append", default=argparse.SUPPRESS, metavar="CADENCE=COUNT",
                        help="Image retention per cadence, e.g. 100=5. Repeat for 1, 10, 50 and 100.")
    parser.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS,
                        help="Resolve and print configuration without creating jobs or output directories.")
    parser.add_argument("--wait", action="store_true", default=argparse.SUPPRESS,
                        help="Watch real progress until this submitted task finishes; Ctrl+C stops watching only.")
    parser.add_argument("--status", default=argparse.SUPPRESS, metavar="RUN_ID", help="Read an existing task.")
    parser.add_argument("--task-type", choices=("flight", "learning"), default="flight")
    parser.add_argument("--cancel", default=argparse.SUPPRESS, metavar="RUN_ID", help="Stop/cancel an owned task.")
    parser.add_argument("--init-study", default=argparse.SUPPRESS, metavar="DIRECTORY",
                        help="Write stage-1 study settings without starting a GPU job.")
    parser.add_argument("--study-settings", default=argparse.SUPPRESS, metavar="JSON",
                        help="Run an authored stage-1 study through the same allocated worker.")
    parser.add_argument("--resume-study", default=argparse.SUPPRESS, metavar="DIRECTORY",
                        help="Resume the existing authored study directory; only stage optimize is allowed.")
    parser.epilog = ("Windows forwards to SSH host jwst-ws. Transport: --host ALIAS --project SERVER_PATH "
                     "--remote-python SERVER_PYTHON; --local runs here. Flight defaults: JWST Group 1, "
                     "8000 steps, 1 episode, continuous=true. BC: optimize, collect, train, optional dagger, validate. "
                     "Training AutoML is on; DAgger is off unless enabled or selected explicitly. "
                     "For N=3 scenarios, flight counts use 3, 6, 9, ... 99; epochs/trials/rounds increment by 1. "
                     "Omit BC flight counts to adapt defaults to selected or inherited scenarios. "
                     "Use --dry-run to inspect every effective value, including inherited artifact settings.")
    return parser


def execute_cli(argv, *, config=None):
    """Validate on the execution host, then submit through the same managers used by the browser."""
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    if "output" in args and "out_dir" in args and args["output"] != args["out_dir"]:
        raise ValueError("Choose one output root using --output or --out-dir")
    explicit_root = "output" in args or "out_dir" in args
    root = Path(args.get("output", args.get("out_dir", default_cli_output_root()))).expanduser().resolve()
    operations = [name for name in ("status", "cancel", "command", "init_study") if name in args]
    if len(operations) > 1:
        raise ValueError("Choose one management operation at a time")
    if {"command_params", "command_arg"} & args.keys() and "command" not in args:
        raise ValueError("--command-params/--command-arg requires --command")
    if operations and operations[0] != "init_study":
        allowed = {operations[0], "task_type", "run_id", "output", "out_dir", "dry_run"}
        if operations[0] == "command":
            allowed.update({"command_params", "command_arg"})
        if set(args) - allowed:
            raise ValueError("Status/control operations do not accept new flight or learning settings")
        operation = operations[0]
        task_id = args.get("run_id") if operation == "command" else args[operation]
        if not task_id:
            raise ValueError("--command requires --run-id")
        kind = args["task_type"]
        path = TaskStorage(root, layout="cli").directory(task_id, kind) / RECORD_NAMES[kind]
        if not explicit_root and not path.is_file():
            legacy_root = Path(default_output_root()).expanduser().resolve()
            legacy_path = TaskStorage(legacy_root).directory(task_id, kind) / RECORD_NAMES[kind]
            if legacy_path.is_file():
                root = legacy_root
        parameters = parse_command_parameters(args)
        if operation == "command" and args["task_type"] != "flight":
            raise ValueError("--command controls flight tasks only")
        if args.get("dry_run"):
            _print({"operation": operation, "task_id": task_id, "root": str(root), "task_type": args["task_type"]})
            return 0
        manager = FlightTasks(root, layout="cli")
        owner = LearningTasks(manager) if args["task_type"] == "learning" else manager
        if operation == "status":
            if owner is manager:
                manager.poll()
            result = owner.get(task_id)
        elif operation == "cancel":
            result = owner.cancel(task_id) if owner is not manager else manager.control(task_id, "close_session")
        else:
            if owner is not manager:
                raise ValueError("--command controls flight tasks only")
            result = manager.control(task_id, args["command"], **parameters)
        _print(result)
        return 0
    if config is None and args.get("run_config"):
        config = json.loads(Path(args["run_config"]).expanduser().read_text(encoding="utf-8-sig"))
    config = deepcopy({} if config is None else config)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    if args["task_type"] != "flight":
        raise ValueError("--task-type is for status/cancel; select --stage to start BC learning")
    if args.get("init_study"):
        from autonomous.behavior_cloning.p1_automl_search import optimization_settings, validate_settings

        study_args = {key: value for key, value in args.items() if key != "init_study"}
        prepared = prepare_learning_request(learning_body(study_args, config))
        if prepared["stages"] != ["optimize"] or "study_settings" in args or "resume_study" in args:
            raise ValueError("--init-study creates a new optimize study only")
        options = {**prepared["settings"], "wall_minutes": prepared["time_budget"]["wall_minutes"]}
        settings = validate_settings(optimization_settings(options))
        if not args.get("dry_run"):
            target = Path(args["init_study"]).expanduser()
            target.mkdir(parents=True, exist_ok=False)
            atomic_json(target / "settings.json", settings)
        _print(settings)
        return 0
    learning = "stage" in args or "study_settings" in args or "resume_study" in args
    if learning:
        body = learning_body(args, config)
        prepared = prepare_learning_request(body, history=_learning_history(root))
        if args.get("study_settings") or args.get("resume_study"):
            prepared = _authored_study(args, prepared, history=_learning_history(root))
        preview = {"kind": "learning", "root": str(root), **prepared,
                   "effective_flight_config": _learning_flight_config(prepared)}
    else:
        resolved = flight_config(args, config)
        preview = {"kind": "flight", "root": str(root), "config": resolved}
        if resolved["controller"] == "bc":
            preview["model_contract"] = ("The GPU worker restores and verifies trained dynamics/planner settings "
                                         "from the checkpoint; this preview reads the saved flight configuration.")
    preview["resources"] = ({"gpu_slices": prepared["settings"]["gpu_slices"],
                              "wall_minutes": prepared["time_budget"]["wall_minutes"],
                              "time_source": prepared["time_budget"]["source"]} if learning else
                             {"gpu_slices": resolved["gpu_slices"], "wall_minutes": resolved["wall_time_minutes"],
                              "time_source": "manual" if resolved["wall_time_override"] else "default"})
    if learning:
        _print_learning_allocation(prepared)
    if args.get("dry_run"):
        _print(preview)
        return 0
    manager = FlightTasks(root, layout="cli")
    tasks = LearningTasks(manager)
    if args.get("gpu_plan"):
        os.environ["JWST_GPU_PLAN"] = str(Path(args["gpu_plan"]).expanduser().resolve(strict=True))
    _print(preview)
    # A standalone CLI has no API polling loop to reconcile its previous flight records.
    manager.poll()
    manager.backend.enable_existing_allocation()
    if learning:
        result = tasks.start(body, prepared=prepared)
    else:
        result = manager.start(resolved)
    _print(result)
    if args.get("wait"):
        return _watch(tasks if learning else manager, result["id"], learning=learning)
    state = result["state"] if learning else result["children"][0]["state"]
    return 2 if state in (FINISHED | FLIGHT_FINISHED) - {"completed"} else 0


def default_cli_output_root():
    """Use the same result root and explicit environment overrides as the Dashboard."""
    return default_output_root()


def flight_config(args, saved):
    """Apply explicit CLI values to a saved/default flight, then reuse the native validation/formulas."""
    if "settings" in saved:
        raise ValueError("A BC settings file requires --stage")
    if {"command_params", "command_arg"} & args.keys():
        raise ValueError("--command-params/--command-arg requires --command")
    forbidden = {"trials", "steps", "training_trials", "epochs", "validation_episodes", "shortlist", "scenarios",
                 "learning_set", "teacher", "dataset", "run_remaining", "training_automl", "dagger_enabled",
                 "dagger_rounds", "dagger_episodes", "dagger_epochs"}
    if forbidden & args.keys():
        raise ValueError("BC learning options require --stage")
    if "run_id" in args:
        raise ValueError("New runs receive an ID automatically; --run-id is for --command")
    if "scene" in args and ("scene_source" in args or "group1_scene_mode" in args):
        raise ValueError("Use --scene or the native scene flags, not both")
    raw = deepcopy(saved)
    if args.get("model"):
        if saved or "checkpoint" in args or args.get("controller", "bc") != "bc":
            raise ValueError("BC playback uses --model alone, or --checkpoint with --config; choose one source")
        model = Path(args["model"]).expanduser().resolve()
        raw = read_json(model / "bc_run_config.json")
        if raw is None:
            raise ValueError("Model directory needs bc_run_config.json")
        raw.update(controller="bc", checkpoint=str(model / "policy.pt"))
    elif args.get("controller", raw.get("controller")) == "bc" and args.get("checkpoint") and not saved:
        checkpoint = Path(args["checkpoint"]).expanduser().resolve()
        raw = read_json(checkpoint.parent / "bc_run_config.json")
        if raw is None:
            raise ValueError("BC flight needs its bc_run_config.json alongside the checkpoint, or --config")
    for source, destination in (("controller", "controller"), ("checkpoint", "checkpoint"),
                                ("episodes", "episodes"), ("seed", "seed"), ("max_steps", "episode_length_steps"),
                                ("display_speed", "display_speed"), ("continuous", "continuous"),
                                ("scene_source", "scene"), ("group1_scene_mode", "group1_scene_mode"),
                                ("gpu_slices", "gpu_slices")):
        if source in args:
            raw[destination] = args[source]
    if "scene" in args:
        raw.update(scene="simple" if args["scene"] == "simple" else "group1")
        if args["scene"] != "simple":
            raw["group1_scene_mode"] = args["scene"]
    if "gpu_time_limit" in args:
        raw["wall_time_override"] = args["gpu_time_limit"] is not None
        if raw["wall_time_override"]:
            raw["wall_time_minutes"] = args["gpu_time_limit"]
    if "mode" in args:
        raw["stream"] = args["mode"] == "webrtc"
    capture = deepcopy(raw.get("capture", {}))
    for source, destination in (("capture", "enabled"), ("capture_archive", "archive"),
                                ("group2_capture_every", "cadence_steps"), ("group2_factory_root", "factory_root"),
                                ("group2_resolution", "resolution"), ("group2_pt_spp", "pt_spp")):
        if source in args:
            capture[destination] = args[source]
    for edit in args.get("keep_capture", []):
        cadence, separator, value = edit.partition("=")
        if not separator:
            raise ValueError("--keep-capture requires CADENCE=COUNT")
        capture.setdefault("keep_by_cadence", {})[cadence] = int(value)
    if "group2_keep_episodes" in args:
        cadence = str(capture.get("cadence_steps", 100))
        capture.setdefault("keep_by_cadence", {})[cadence] = args["group2_keep_episodes"]
    raw["capture"] = capture
    if NATIVE_DIAGNOSTICS & args.keys():
        raise ValueError("Native diagnostics use run_autonomous: " + ", ".join(sorted(NATIVE_DIAGNOSTICS & args.keys())))
    namespace = build_flight_parser().parse_args([])
    vars(namespace).update(args)
    namespace.livestream = 2 if raw.get("stream", True) else 0
    namespace.viz = "kit" if namespace.livestream else "none"
    return apply_to_args(namespace, raw_config=raw)


def learning_body(args, saved):
    """Map stage options to the browser's request contract; reject flight options instead of ignoring them."""
    allowed = {"controller", "stage", "run_remaining", "run_config", "output", "out_dir", "scene", "seed",
               "gpu_slices", "gpu_time_limit", "gpu_plan", "continuous", "teacher", "dataset", "model",
               "trials", "steps", "max_steps", "episodes", "training_trials", "epochs", "validation_episodes",
               "shortlist", "scenarios", "learning_set", "dry_run", "wait", "task_type", "study_settings",
               "resume_study", "training_automl", "dagger_enabled", "dagger_rounds", "dagger_episodes", "dagger_epochs",
               "u2_handoff", "config_edits"}
    if set(args) - allowed:
        raise ValueError("Options do not apply to BC learning: " + ", ".join(sorted(set(args) - allowed)))
    if args.get("controller", "bc") != "bc":
        raise ValueError("--stage is for --controller bc")
    settings = deepcopy(saved.get("settings", saved))
    inputs = deepcopy(saved.get("inputs", {})) if "settings" in saved else {}
    # Exported requests contain pinned references; regenerate identity from the directory before a new job.
    inputs = {kind: value["path"] if isinstance(value, dict) else value for kind, value in inputs.items()}
    for key in SETTINGS:
        if key in args:
            settings[key] = args[key]
    if "max_steps" in args:
        if "steps" in args and args["steps"] != args["max_steps"]:
            raise ValueError("Choose one consistent steps value")
        settings["steps"] = args["max_steps"]
    if "gpu_time_limit" in args:
        settings["wall_time_override"] = args["gpu_time_limit"] is not None
        if settings["wall_time_override"]:
            settings["wall_minutes"] = args["gpu_time_limit"]
    for edit in args.get("learning_set", []):
        key, separator, value = edit.partition("=")
        if not separator or key not in SETTINGS:
            raise ValueError("--learning-set requires a supported FIELD=JSON")
        settings[key] = json.loads(value)
    for edit in args.get("config_edits", []):
        key, separator, value = edit.partition("=")
        if not separator or key != "u2_handoff":
            raise ValueError("BC learning --set supports u2_handoff only; use --learning-set for learning settings")
        settings[key] = json.loads(value)
    for kind in ("teacher", "dataset", "model"):
        if kind in args:
            inputs[kind] = args[kind]
    stage = args.get("stage", "optimize")
    changes_continuous = "continuous" in args or any(
        edit.partition("=")[0] in ("continuous", "survey_mode", "solar_dynamics") for edit in args.get("learning_set", []))
    if stage not in ("all", "optimize") and changes_continuous:
        raise ValueError("A later stage inherits continuous, survey_mode and solar_dynamics from its teacher; set them during optimize")
    return {"stage": "optimize" if stage == "all" else stage,
            "run_all": stage == "all" or args.get("run_remaining", False), "settings": settings, "inputs": inputs}


def _learning_flight_config(request):
    """Show inherited mission settings without loading datasets or deserializing a model."""
    from autonomous.behavior_cloning.p1_automl_search import optimization_settings

    if request["stages"][0] == "optimize":
        study = request.get("study_settings") or optimization_settings(request["settings"])
        base = {**study["base_config"], "episodes": len(study["scenarios"]), "u2_handoff": False}
        return flight_config(study["initial_parameters"], base)
    refs = request["inputs"]
    for kind in ("model", "dataset"):
        if kind in refs:
            context = read_json(Path(refs[kind]["path"]) / "learning_context.json", {})
            if "teacher" in context:
                refs = {**refs, "teacher": context["teacher"]}
    if "teacher" in refs:
        directory = Path(refs["teacher"]["path"])
        base = read_json(directory / "teacher_run_config.json")
        base['u2_handoff'] = False  # This preview describes the internal teacher's inherited mission settings.
        overrides = read_json(directory / "teacher_experiment.json")["parameters"]
        return flight_config(overrides, base)
    if "model" in refs:
        return {**read_json(Path(refs["model"]["path"]) / "bc_run_config.json"),
                'u2_handoff': request['settings'].get('u2_handoff', False)}
    if "dataset" in refs:
        return {"source": "dataset has no saved teacher lineage; inspect manifest", "continuous": None}
    raise ValueError("The selected stage is missing its preceding artifact")


def _authored_study(args, request, *, history=()):
    """Load frozen settings and plan resources for an authored or resumed stage-1 study."""
    from autonomous.behavior_cloning.p1_automl_search import validate_settings

    if request["stages"] != ["optimize"]:
        raise ValueError("Authored studies require --stage optimize alone")
    conflicts = {"trials", "steps", "max_steps", "seed", "scene", "continuous", "scenarios", "learning_set",
                 "validation_episodes", "episodes", "training_trials", "epochs", "shortlist", "run_config",
                 "training_automl", "dagger_enabled", "dagger_rounds", "dagger_episodes", "dagger_epochs"}
    if conflicts & args.keys():
        raise ValueError("Edit the authored study instead of overriding: " + ", ".join(sorted(conflicts & args.keys())))
    directory = Path(args["resume_study"]).expanduser().resolve(strict=True) if args.get("resume_study") else None
    source = Path(args["study_settings"]).expanduser() if args.get("study_settings") else directory / "settings.json"
    settings = validate_settings(json.loads(source.read_text(encoding="utf-8-sig")))
    request["study_settings"] = settings
    # Frozen studies retain their original cases, including historical unequal allocations.
    request["episode_plans"] = {}
    request["authored_validation_allocations"] = dict(Counter(
        case["name"].rsplit("_", 1)[0] for case in settings["validation_scenarios"]))
    request["time_budget"] = estimate_learning_time(request["settings"], request["stages"], request["inputs"],
                                                     history, study_settings=settings)
    if directory:
        request["study_output"] = str(directory)
    return request


def _learning_history(root):
    """Read bounded durable timing records without creating a manager/output directory for dry-run."""
    history = []
    for historical_root in TaskStorage(root, layout="cli").history_roots:
        for path in TaskStorage(historical_root, layout="cli", include_history=False).records("learning"):
            history.append({**read_json(path, {}), **read_json(path.parent / "progress.json", {})})
    return sorted(history, key=lambda item: item.get("created_at", 0), reverse=True)[:50]


def _print_learning_allocation(request):
    """Explain effective shared plans on stderr while preserving machine-readable stdout JSON."""
    if request.get("authored_validation_allocations"):
        allocations = request["authored_validation_allocations"]
        details = ", ".join(f"{family}: {count}" for family, count in allocations.items())
        print(f"Teacher validation (saved study): {sum(allocations.values())} flights; {details}.", file=sys.stderr)
    for stage, plan in request.get("episode_plans", {}).items():
        label = {"optimize": "Teacher validation", "collect": "Collection", "dagger": "DAgger per round",
                 "validate": "Final validation per policy"}[stage]
        families = ", ".join(plan["families"])
        print(f"{label}: {plan['count']} flights = {plan['scenario_count']} scenarios "
              f"x {plan['per_scene_count']} each ({families}); allowed {plan['min']}..{plan['max']} "
              f"in steps of {plan['step']}.", file=sys.stderr)
    if "dagger" in request["stages"]:
        settings = request["settings"]
        print(f"DAgger: {settings['dagger_rounds']} rounds, up to {settings['dagger_epochs']} retraining epochs "
              "per round. Stage 3 --epochs is independent.", file=sys.stderr)


def _watch(owner, task_id, *, learning):
    """Print changed measured progress only; never invent percentages or stop a job on Ctrl+C."""
    previous = None
    try:
        while True:
            if not learning:
                owner.poll()
            item = owner.get(task_id)
            if learning:
                state = item["state"]
                progress = {key: item.get(key) for key in (
                    "id", "state", "stage", "completed_stages", "error", "train_progress", "collection_progress",
                    "dagger_progress")}
            else:
                child = item["children"][0]
                state = child["status"]["state"]
                progress = {"id": task_id, "state": state, "status": child["status"],
                            "stream_host": child.get("stream_host"), "signal_port": child.get("signal_port")}
            text = json.dumps(progress, sort_keys=True)
            if text != previous:
                print(text, flush=True)
                previous = text
            if state in FINISHED | FLIGHT_FINISHED:
                return 0 if state == "completed" else 2
            time.sleep(5)
    except KeyboardInterrupt:
        print("Stopped watching. The submitted job is unchanged; use --status or --cancel with its ID.")
        return 0


def _print(value):
    """Emit inspectable JSON for people and AI CLI clients."""
    print(json.dumps(value, indent=2, ensure_ascii=True), flush=True)
