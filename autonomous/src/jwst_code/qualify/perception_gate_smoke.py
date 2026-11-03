"""The perception-gated dwell smoke: CPU preflight of the pinned spec and of the launcher's own settings checks, and the
judgement of the gated flight's own artifacts and of its ungated twin; imports nothing of the R2P harness (D-jwei-055).

The smoke flies in shadow (enforce false), so the bar is free of tolerances: every capture is scored from the flight's
own archived images, every mask decodes to its recorded class pixels, every decision replays through the base rule,
every policy row is tied to the telemetry the recorder wrote, with no override and at least one would-be override, and
the telemetry and episode rows equal the ungated twin's byte for byte, so the gate is the only difference (D-jwei-062).
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import redirect_stderr
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

from autonomous.environment.definitions import PHASE_NAMES, MissionPhase
from autonomous.evaluation.recorder import VECTOR_TELEMETRY_COLUMNS
from interface.group2 import perception_gate as gate_module
from interface.group2 import perception_gate_rule as rule
from interface.group2.component_gt import GT_FIELDS
from interface.group2.perception_gated_controller import INPUT_PROVENANCE
from qualify import recipe
from qualify.baseline import HASHED_FILES

PACKAGE = Path("autonomous/src/jwst_code")
LAW_FILE = Path("autonomous/controllers/scripted_controller.py")
LAW_CLASS, LAW_METHOD = "ScriptedFlightController", "act"
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# Ledger header fields the flight copies from the spec's top level and from its model block.
SPEC_FIELDS = ("enforce", "counterfactual", "theta", "max_dwell_captures", "target_families", "excluded_families",
               "cudnn_deterministic")
MODEL_FIELDS = ("model_id", "input_mode", "checkpoint_sha256", "classes")
CAPTURE_SETTINGS = {"option": "optionA", "semantic_gt": False, "archive": True}
INSPECT = PHASE_NAMES[MissionPhase.INSPECT]
COMMANDED_ACTION = dict(VECTOR_TELEMETRY_COLUMNS)["commanded_action"]
SHOWN_STEPS = 5   # failing steps named per check
MALFORMED = (KeyError, TypeError, IndexError, AttributeError)   # a value of the wrong type or shape
UNREADABLE = (OSError, ValueError, *MALFORMED)
QUOTES = "'\""    # slurm.flight_job refuses a token holding either
# Until a spec names its calibration file, an override must carry the pinned spec's calibration and theta (D-jwei-055).
CALIBRATION_FIELDS = ("calibration_sha256", "theta")


def gated(flight: recipe.Flight) -> bool:
    """True when the smoke's expectation carries a perception-gate block."""
    return "perception_gate" in recipe.SMOKE_EXPECTATIONS.get(flight.name, {})


def _token(flight: recipe.Flight, flag: str) -> str:
    """The value that follows ``flag`` in the flight's launcher arguments."""
    arguments = list(flight.extra_args)
    return arguments[arguments.index(flag) + 1]


def with_spec(flight: recipe.Flight, path) -> recipe.Flight:
    """The same flight with another --perception-gate value (``run_qualify --gate-spec``)."""
    arguments = list(flight.extra_args)
    arguments[arguments.index("--perception-gate") + 1] = str(path)
    return dataclasses.replace(flight, extra_args=tuple(arguments))


def refused_record(gate: dict[str, Any]) -> dict[str, Any]:
    """The smoke's record when the preflight refused its spec: no job was submitted and report.verdict reads RED."""
    return {"job_id": None, "summary": {"state": "refused"},
            "judgement": {"green": False, "reasons": [f"refused before submission: {gate['refusal']}"]},
            "measure": None, "metrics": {}, "retry": None}


def _law_inputs(tree) -> list[str]:
    """The Scripted law's act() argument names in the qualified tree, read with ast so torch is never imported."""
    path = Path(tree) / PACKAGE / LAW_FILE
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name == LAW_CLASS:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == LAW_METHOD:
                    arguments = item.args
                    names = [a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]
                    return sorted(name for name in names if name != "self")
    raise ValueError(f"{path}: {LAW_CLASS}.{LAW_METHOD} not found")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inside(path, root) -> bool:
    """True when ``path`` resolves inside ``root``."""
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _one_line(error: BaseException) -> str:
    return " ".join(str(error).split())


# =============================================================================
# PREFLIGHT (CPU, before anything is submitted)
# =============================================================================
def prepare(flight: recipe.Flight, tree, *, override=None) -> dict[str, Any]:
    """Load and check the smoke's spec on the CPU; ``refusal`` names the first problem, or is None when accepted.

    ``token`` is what goes into the flight's argv: the pinned path relative to the package root (so a ``--tree``
    qualification flies that tree's own file), or the absolute ``--gate-spec`` path, which must carry the pinned spec's
    calibration_sha256 and theta because a spec names no calibration file whose theta could be read back.
    """
    pinned = _token(flight, "--perception-gate")
    pinned_path = (Path(tree) / PACKAGE / pinned).resolve()
    if override:
        path = Path(override).expanduser().resolve()
        token = str(path)
    else:
        path = pinned_path
        token = pinned
    expectation = recipe.SMOKE_EXPECTATIONS[flight.name]["perception_gate"]
    gate: dict[str, Any] = {"path": str(path), "token": token, "sha256": None, "theta": None, "enforce": None,
                            "calibration_sha256": None, "checkpoint_sha256": None, "spec": None, "refusal": None}
    try:
        if any(character.isspace() or character in QUOTES for character in token):
            raise ValueError(f"spec path {token!r} holds whitespace or a quote; the flight wrapper splits EXTRA_ARGS on "
                             "spaces and slurm.flight_job refuses quoted tokens")
        spec, digest = gate_module.load_spec(path)
        gate.update(sha256=digest, theta=spec["theta"], enforce=spec["enforce"],
                    calibration_sha256=spec.get("calibration_sha256"),
                    checkpoint_sha256=spec["model"]["checkpoint_sha256"])
        try:
            gate_module.check_class_table(spec)
            gate_module.check_checkpoint(spec)
        except (ValueError, ImportError, OSError, *MALFORMED) as error:
            raise ValueError(f"spec {path}: {_one_line(error)}") from error
        if spec["enforce"] != expectation["enforce"]:
            raise ValueError(f"spec {path}: enforce {spec['enforce']!r}, expected {expectation['enforce']!r}: "
                             "the qualification smoke flies a shadow spec")
        calibration = spec.get("calibration_sha256")
        if not isinstance(calibration, str) or not SHA256_HEX.fullmatch(calibration):
            raise ValueError(f"spec {path}: calibration_sha256 {calibration!r}, expected 64 lowercase hex: "
                             "the spec names no calibration")
        if override:
            try:
                reference, _ = gate_module.load_spec(pinned_path)
            except ValueError as error:
                raise ValueError(f"the pinned spec to compare --gate-spec with is unreadable: {_one_line(error)}") from error
            differing = [key for key in CALIBRATION_FIELDS if spec.get(key) != reference.get(key)]
            if differing:
                raise ValueError(f"spec {path}: {', '.join(f'{key} {spec.get(key)!r}' for key in differing)} differ from "
                                 f"the pinned spec's {', '.join(repr(reference.get(key)) for key in differing)}; a spec "
                                 "names no calibration file, so --gate-spec flies only the pinned calibration")
        gate["spec"] = spec
    except (ValueError, ImportError, OSError) as error:
        gate["refusal"] = _one_line(error)
    except MALFORMED as error:
        gate["refusal"] = f"spec {path} is malformed: {type(error).__name__}: {_one_line(error)}"
    return gate


def launcher_refusal(flight: recipe.Flight, tree, gate: dict[str, Any], out_dir, *, environ=None) -> str | None:
    """Run the launcher's own pre-Kit gate checks on the arguments this flight's job would get; None when accepted.

    The arguments are composed from the environment the job inherits (the member's shell under the flight's own
    variables) and parsed by run_autonomous's parser with Isaac Lab's real AppLauncher arguments, so a settings
    regression is refused here instead of exiting 2 inside the 4-slice job. The spec token is replaced by its resolved
    path because the driver does not run from the package root; the launcher's Scripted policy load, which needs torch
    and sets nothing the gate reads, is left out.
    """
    try:
        from isaaclab.app import AppLauncher
    except ImportError as error:
        return (f"the launcher's gate settings checks need isaaclab.app in the driver's environment ({_one_line(error)}); "
                "run run_qualify from the Isaac Lab environment")
    from interface import run_config
    from interface.group2.group2_storage import SAVE_INTERVALS
    from launchers import run_autonomous
    from qualify import slurm

    try:
        environment = {**(os.environ if environ is None else environ), **slurm.flight_environment(Path(tree), flight, Path(out_dir))}
        arguments = slurm.launcher_arguments(
            environment, run_id=f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_preflight")
    except ValueError as error:
        return f"the flight's job could not start the launcher: {_one_line(error)}"
    arguments[arguments.index("--perception-gate") + 1] = gate["path"]
    parser = run_autonomous.build_parser()
    AppLauncher.add_app_launcher_args(parser)
    usage = io.StringIO()
    try:
        with redirect_stderr(usage):
            args = parser.parse_args(arguments)
    except SystemExit:
        said = [line for line in usage.getvalue().splitlines() if line.strip()]
        return f"the launcher would refuse the flight's arguments: {said[-1] if said else 'argparse exit'}"
    try:
        config = run_config.apply_to_args(args)
        gate_module.require_gate_settings(args, config, SAVE_INTERVALS)
    except (ValueError, OSError) as error:    # what run_autonomous.main turns into parser.error, exit 2
        return f"the launcher would refuse the flight before Kit: {_one_line(error)}"
    except (*MALFORMED, ImportError) as error:
        return f"the launcher would fail before Kit: {type(error).__name__}: {_one_line(error)}"
    return None


LAUNCHER_REFUSAL_EXIT = 2   # argparse's exit status: run_autonomous.main refuses its settings with parser.error


def launcher_exit_refusal(measure: dict[str, Any] | None, log_path) -> str | None:
    """The launcher's own refusal when the flight left with exit 2 before writing status.json; None otherwise."""
    if (not measure or measure.get("state") != "missing"
            or int(measure.get("launcher_exit") or 0) != LAUNCHER_REFUSAL_EXIT):
        return None
    try:
        lines = [line.strip() for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    except OSError:
        lines = []
    said = next((line for line in reversed(lines) if ": error: " in line), lines[-1] if lines else f"no log at {log_path}")
    return f"the launcher refused the flight (exit {LAUNCHER_REFUSAL_EXIT}, no status.json): {said}"


# =============================================================================
# JUDGEMENT (the flight's own artifacts only)
# =============================================================================
def gate_reasons(reading, flight: recipe.Flight, expectation: dict[str, Any], *, tree, gate: dict[str, Any] | None,
                 runs_root=None) -> tuple[list[str], dict[str, Any]]:
    """Return (reasons, report record): the judged checks G0 to G10 and the numbers reported beside them."""
    if not gate or gate.get("refusal") or gate.get("spec") is None:
        detail = f": {gate['refusal']}" if gate and gate.get("refusal") else ""
        return [f"gate spec not accepted{detail}"], {}
    record: dict[str, Any] = {}
    try:
        reasons = _judge(reading, flight, expectation, Path(tree), gate, runs_root, record)
    except UNREADABLE as error:
        reasons = [f"gate artifacts unreadable: {type(error).__name__}: {_one_line(error)}"]
    return reasons, record


def _failed(label: str, steps: list) -> list[str]:
    """One reason per check, naming the first failing steps."""
    if not steps:
        return []
    shown = ", ".join(str(step) for step in steps[:SHOWN_STEPS])
    return [f"{label} at step(s) {shown}" + (f" and {len(steps) - SHOWN_STEPS} more" if len(steps) > SHOWN_STEPS else "")]


def _judge(reading, flight, expectation, tree: Path, gate, runs_root, record) -> list[str]:
    """The checks in order; a missing artifact ends the judgement with its own reason."""
    spec = gate["spec"]
    model = spec["model"]
    steps = flight.max_steps or recipe.MAX_STEPS
    cadence = int(_token(flight, "--group2-capture-every"))
    stream = _token(flight, "--perception-stream")
    other = next(name for name in gate_module.STREAMS if name != stream)
    captures = list(range(0, steps, cadence))
    counterfactual = bool(spec["counterfactual"])
    record.update(captures_expected=len(captures), masks_expected=len(captures) * (2 if counterfactual else 1))
    run = Path(reading.directory)
    package = tree / PACKAGE
    reasons: list[str] = []

    # G1 identity: the ledger header, the manifest and the qualified tree describe the same gate.
    ledger_path = run / gate_module.LEDGER_FILE
    if not ledger_path.is_file():
        return reasons + [f"{gate_module.LEDGER_FILE} missing"]
    ledger_bytes = ledger_path.read_bytes()
    record.update(ledger_sha256=_sha256(ledger_bytes), ledger_bytes=len(ledger_bytes))
    rows = [json.loads(line) for line in ledger_bytes.decode("utf-8").splitlines()]
    if not rows or rows[0].get("type") != "header" or rows[0].get("schema") != gate_module.LEDGER_SCHEMA:
        return reasons + [f"{gate_module.LEDGER_FILE} does not open with a {gate_module.LEDGER_SCHEMA} header"]
    header, captured = rows[0], rows[1:]
    expected = {
        "spec_sha256": gate["sha256"], "spec_path": gate["path"], "stream": stream,
        "image_key": gate_module.STREAM_KEYS[stream][0], "counterfactual_key": gate_module.STREAM_KEYS[stream][1],
        **{key: spec[key] for key in SPEC_FIELDS}, **{key: model[key] for key in MODEL_FIELDS},
        "batch_size": 1, "navigation_source": gate_module.NAVIGATION_SOURCE,
        "decision_inputs": gate_module.DECISION_INPUTS,
    }
    reasons += [f"ledger header {key} = {header.get(key)!r}, expected {value!r}"
                for key, value in expected.items() if header.get(key) != value]
    modules = {name: _sha256((package / name).read_bytes()) for name in gate_module.MODULE_FILES}
    recorded = header.get("module_sha256") or {}
    reasons += [f"ledger header module_sha256 {name} differs from the qualified tree"
                for name in sorted(set(modules) | set(recorded)) if recorded.get(name) != modules.get(name)]
    g2_code = {f"{folder}/{path.name}": _sha256(path.read_bytes())
               for folder in gate_module.G2_CODE_FOLDERS
               for path in sorted((package / "G2_benchmark" / folder).glob("*.py"))}
    recorded = header.get("g2_code_sha256") or {}
    differing = sorted(name for name in set(g2_code) | set(recorded) if recorded.get(name) != g2_code.get(name))
    if differing:
        reasons.append(f"ledger header g2_code_sha256 differs from the qualified tree's G2_benchmark: {differing[:SHOWN_STEPS]}")
    manifest_path = run / "manifest.json"
    if not manifest_path.is_file():
        return reasons + ["manifest.json missing"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = manifest.get("runtime") or {}
    described = {key: value for key, value in header.items() if key != "type"}
    described["policy_inputs_path"] = str(run.resolve() / gate_module.POLICY_INPUTS_FILE)
    block = runtime.get("perception_gate")
    if not isinstance(block, dict):
        reasons.append("manifest runtime.perception_gate missing")
    elif block != described:
        keys = sorted(key for key in set(block) | set(described) if block.get(key) != described.get(key))
        reasons.append(f"manifest runtime.perception_gate differs from the ledger header in {keys}")
    capture_runtime = runtime.get("group2_capture") or {}
    if capture_runtime.get("model_inference") is not True:
        reasons.append(f"manifest runtime.group2_capture.model_inference = {capture_runtime.get('model_inference')!r}, "
                       "expected True")
    capture_config = (manifest.get("config") or {}).get("capture") or {}
    for key, value in {**CAPTURE_SETTINGS, "cadence_steps": cadence}.items():
        if capture_config.get(key) != value:
            reasons.append(f"manifest config.capture.{key} = {capture_config.get(key)!r}, expected {value!r}")
    arguments = manifest.get("arguments") or {}
    for key, value in (("perception_stream", stream), ("perception_gate", gate["token"])):
        if arguments.get(key) != value:
            reasons.append(f"manifest arguments.{key} = {arguments.get(key)!r}, expected {value!r}")

    # G2 captures: one ledger row per capture step, in order, and the archive holds exactly those captures.
    keys = [(row.get("type"), row.get("episode_id"), row.get("control_step"), row.get("frame_id")) for row in captured]
    if keys != [("capture", 1, step, index) for index, step in enumerate(captures)]:
        return reasons + [f"{len(captured)} ledger capture rows at steps "
                          f"{[row.get('control_step') for row in captured][:SHOWN_STEPS + 1]}, expected {len(captures)} "
                          f"(episode 1, steps {captures[:3]} ... every {cadence}, frame ids 0..{len(captures) - 1})"]
    record["captures"] = len(captured)
    found, storage, episode, frames = _archive(run, capture_runtime, captures, record)
    reasons += found
    if frames is None:
        return reasons

    # G3 own image: the gate scored the image this flight archived at that step, and the other renderer's.
    bad_image, bad_counterfactual, same = [], [], []
    for row in captured:
        step, frame, acting = row["control_step"], frames[row["control_step"]], row["acting"]
        data = (episode / frame[stream]["rgb"]).read_bytes()
        if (acting["stream"] != stream or not _inside(acting["image_path"], storage)
                or acting["image_sha256"] != _sha256(data) or acting["image_bytes"] != len(data)):
            bad_image.append(step)
        if counterfactual:
            shadow = row["counterfactual"] or {}
            data = (episode / frame[other]["rgb"]).read_bytes()
            if (shadow.get("stream") != other or not _inside(shadow.get("image_path", "/"), storage)
                    or shadow.get("image_sha256") != _sha256(data) or shadow.get("image_bytes") != len(data)):
                bad_counterfactual.append(step)
            if shadow.get("image_sha256") == acting["image_sha256"]:
                same.append(step)
    reasons += _failed(f"the acting ({stream}) image is not the flight's own archived image", bad_image)
    reasons += _failed(f"the counterfactual ({other}) image is not the flight's own archived image", bad_counterfactual)
    reasons += _failed("the acting and counterfactual images are identical", same)

    # G4 masks: every mask file decodes to the recorded hash and class pixels.
    classes = model["classes"]
    bad_mask, masks = [], 0
    for row in captured:
        for assessment in (row["acting"], row["counterfactual"]) if counterfactual else (row["acting"],):
            masks += 1
            if not _mask_matches(run, assessment, len(classes)):
                bad_mask.append(f"{row['control_step']}/{assessment.get('stream')}")
    record["masks"] = masks
    reasons += _failed("a mask does not decode to its recorded hash and class pixels", bad_mask)

    # G5 replay: the base rule reproduces every fraction, decision and streak from the recorded class pixels.
    theta, cap, targets = spec["theta"], spec["max_dwell_captures"], spec["target_families"]
    streak, bad_replay = 0, []
    for row in captured:
        acting = row["acting"]
        fraction = rule.target_fraction(acting["class_px"], classes, targets)
        decision, after = rule.gate_decision(fraction, theta, streak, cap)
        ok = (fraction == acting["target_fraction"] and acting["decision"] == decision
              and (row["streak_before"], row["streak_after"]) == (streak, after)
              and row["theta"] == theta and row["enforce"] == spec["enforce"])
        if counterfactual:
            shadow = row["counterfactual"]
            shadow_fraction = rule.target_fraction(shadow["class_px"], classes, targets)
            ok = ok and shadow_fraction == shadow["target_fraction"] and (
                shadow["decision"] == rule.gate_decision(shadow_fraction, theta, streak, cap)[0])
            ok = ok and shadow["decision"] in rule.DECISIONS
        if not (ok and acting["decision"] in rule.DECISIONS):
            bad_replay.append(row["control_step"])
        streak = after
    reasons += _failed("the recorded decision does not replay through the base rule", bad_replay)

    # G6 policy inputs: one row per control step, the law's own inputs, the decision in force, no override.
    policy_path = run / gate_module.POLICY_INPUTS_FILE
    if not policy_path.is_file():
        return reasons + [f"{gate_module.POLICY_INPUTS_FILE} missing"]
    policy_bytes = policy_path.read_bytes()
    record.update(policy_inputs_sha256=_sha256(policy_bytes), policy_inputs_bytes=len(policy_bytes))
    policy = [json.loads(line) for line in policy_bytes.decode("utf-8").splitlines()]
    if [(row.get("episode_id"), row.get("step")) for row in policy] != [(1, step) for step in range(steps)]:
        return reasons + [f"{gate_module.POLICY_INPUTS_FILE} holds {len(policy)} rows, expected episode 1 steps 0..{steps - 1}"]
    record["policy_rows"] = len(policy)
    law = _law_inputs(tree)
    in_force = {row["control_step"]: row["acting"] for row in captured}
    bad_inputs, bad_link, bad_override = [], [], []
    for row in policy:
        step = row["step"]
        if row["input_keys"] != law or row["provenance"] != {key: INPUT_PROVENANCE for key in law}:
            bad_inputs.append(step)
        evidence = step - step % cadence
        if (row["decision"], row["evidence_step"], row["evidence_image_sha256"]) != (
                in_force[evidence]["decision"], evidence, in_force[evidence]["image_sha256"]):
            bad_link.append(step)
        overrides = [rule.override(flag, row["decision"], spec["enforce"]) for flag in row["inspection_enabled_in"]]
        if (row["enforce"] != spec["enforce"] or row["override"] != overrides
                or row["inspection_enabled_out"] != [flag and not o for flag, o in zip(row["inspection_enabled_in"], overrides)]):
            bad_override.append(step)
    reasons += _failed(f"policy input keys or provenance differ from {LAW_CLASS}.{LAW_METHOD} {law}", bad_inputs)
    reasons += _failed("the policy row's decision is not the capture decision in force", bad_link)
    reasons += _failed("the policy row's override does not follow the rule", bad_override)

    # G7 telemetry link: the action each row records is the command the recorder wrote, and the flag is INSPECT.
    telemetry_path = run / "telemetry.csv"
    if not telemetry_path.is_file():
        return reasons + ["telemetry.csv missing"]
    record["telemetry_sha256"] = _sha256(telemetry_path.read_bytes())
    with telemetry_path.open(newline="", encoding="utf-8") as handle:
        telemetry = {int(row["step"]): row for row in csv.DictReader(handle) if row.get("episode_id") == "1"}
    bad_action, bad_phase = [], []
    for row in policy:
        step = row["step"]
        written = telemetry.get(step + 1)
        if written is None or row["action"] != [[float(written[column]) for column in COMMANDED_ACTION]]:
            bad_action.append(step)
        if step >= 1 and (step not in telemetry or row["inspection_enabled_in"] != [telemetry[step]["phase"] == INSPECT]):
            bad_phase.append(step)
    reasons += _failed("the policy row's action is not the telemetry's commanded action of the next row", bad_action)
    reasons += _failed(f"inspection_enabled_in disagrees with the telemetry phase {INSPECT!r}", bad_phase)

    # G8 non-vacuity: at least one inspecting row had a dwell in force, so the shadow equality says something.
    would = sum(1 for row in policy if any(rule.override(flag, row["decision"], True) for flag in row["inspection_enabled_in"]))
    record["would_override_rows"] = would
    if would < expectation["would_override_at_least"]:
        reasons.append(f"{would} row(s) with a dwell in force on an inspecting row, expected at least "
                       f"{expectation['would_override_at_least']}; the shadow equality is vacuous")

    # G9 no label reachable: the flight wrote no ground-truth file anywhere in its run directory.
    labels = sorted(str(path.relative_to(run)) for name in GT_FIELDS.values() for path in run.rglob(name))
    if labels:
        reasons.append(f"label files reachable in the run: {labels[:SHOWN_STEPS]}")

    # G10 sole actor: the shadow flight's telemetry and episode rows equal its ungated twin's byte for byte (D-jwei-048).
    twin_name = expectation["ungated_twin"]
    twin = Path(runs_root) / twin_name if runs_root is not None else None
    if twin is None or not all((twin / name).is_file() for name in HASHED_FILES):
        reasons.append(f"the ungated twin {twin_name} left no {' and '.join(HASHED_FILES)} in this session; the shadow "
                       "flight's equality with the ungated flight is unjudged")
    else:
        differing = [name for name in HASHED_FILES if _sha256((run / name).read_bytes()) != _sha256((twin / name).read_bytes())]
        prefix = _prefix(telemetry_path, twin / "telemetry.csv", None)
        record["ungated_twin"] = {"run": str(twin), "differing": differing, "telemetry": prefix}
        if differing:
            first = prefix["first_difference"]
            where = (f" (telemetry first differs at step {first['step']} in {first['columns_differing']} column(s) "
                     f"{first['columns']})" if first else "")
            reasons.append(f"{', '.join(differing)} {'differs' if len(differing) == 1 else 'differ'} from the ungated "
                           f"twin {twin_name}'s{where}; the gate is not the only difference between the flights")

    record.update(_numbers(captured, counterfactual))
    if runs_root is not None:
        reference = Path(runs_root) / f"{flight.scene}-{flight.seed:03d}" / "telemetry.csv"
        if reference.is_file():
            record["prefix_vs_reference"] = _prefix(telemetry_path, reference, steps - 1)
    return reasons


def twin_reasons(reading, flight: recipe.Flight) -> tuple[list[str], dict[str, Any]]:
    """Why the gate smoke's ungated twin is no reference: it flew gated, or it did not capture on the same cadence."""
    run = Path(reading.directory)
    steps = flight.max_steps or recipe.MAX_STEPS
    cadence = int(_token(flight, "--group2-capture-every"))
    captures = list(range(0, steps, cadence))
    record: dict[str, Any] = {"captures_expected": len(captures)}
    try:
        reasons = [f"{name} present: the ungated twin flew gated"
                   for name in (gate_module.LEDGER_FILE, gate_module.POLICY_INPUTS_FILE) if (run / name).exists()]
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        runtime = manifest.get("runtime") or {}
        if runtime.get("perception_gate") is not None or (manifest.get("arguments") or {}).get("perception_gate"):
            reasons.append("the manifest records a perception gate: the ungated twin flew gated")
        capture_config = (manifest.get("config") or {}).get("capture") or {}
        for key, value in {**CAPTURE_SETTINGS, "cadence_steps": cadence}.items():
            if capture_config.get(key) != value:
                reasons.append(f"manifest config.capture.{key} = {capture_config.get(key)!r}, expected {value!r}")
        reasons += _archive(run, runtime.get("group2_capture") or {}, captures, record)[0]
    except UNREADABLE as error:
        reasons = [f"ungated twin artifacts unreadable: {type(error).__name__}: {_one_line(error)}"]
    return reasons, record


def unflown_twin_record(gate: dict[str, Any]) -> dict[str, Any]:
    """The twin's record when the gate smoke was refused: not submitted, judged neither way (the refusal is RED already)."""
    return {"job_id": None, "summary": {"state": "not flown"},
            "judgement": {"green": None, "reasons": [f"not flown: its gated flight was refused before submission "
                                                     f"({gate['refusal']})"]},
            "measure": None, "metrics": {}, "retry": None}


def _archive(run: Path, capture_runtime: dict[str, Any], captures: list[int], record: dict[str, Any]):
    """Return (reasons, storage, episode, frames by control step) for the run's one archived episode; frames is None
    when the archive cannot be read against ``captures``."""
    storage_text = capture_runtime.get("image_storage_root")
    if not storage_text or not _inside(storage_text, run):
        return [f"manifest runtime.group2_capture.image_storage_root {storage_text!r} is not inside the run"], None, None, None
    storage = Path(storage_text)
    episodes = sorted(storage.glob("episode_*"))
    if len(episodes) != 1:
        return [f"{len(episodes)} archived episode folders under {storage}, expected 1"], storage, None, None
    episode = episodes[0]
    from qualify import capture   # it imports qualify.runs, which imports this module

    archive = capture.read_archive(episode)
    record["archive"] = {"pairs": archive["pairs"], "status": archive["status"], "episode": str(episode)}
    reasons = []
    if archive["pairs"] != len(captures) or archive["status"] != "completed":
        reasons.append(f"archive {episode.name}: {archive['pairs']} pairs, status {archive['status']!r}; "
                       f"expected {len(captures)} pairs, completed")
    frames = {}
    for path in sorted(episode.glob("step_*/frame.json")):
        frame = json.loads(path.read_text(encoding="utf-8"))
        frames[int(frame["control_step"])] = frame
    if sorted(frames) != captures:
        return reasons + [f"archived control steps {sorted(frames)[:SHOWN_STEPS + 1]} differ from the capture steps "
                          f"{captures[:SHOWN_STEPS + 1]}"], storage, episode, None
    return reasons, storage, episode, frames


def _mask_matches(run: Path, assessment: dict[str, Any], classes: int) -> bool:
    """True when the mask PNG hashes, decodes (mode L, recorded size) and counts to what its ledger row records."""
    path = run / assessment["mask_file"]
    if not _inside(path, run) or not path.is_file():
        return False
    data = path.read_bytes()
    if _sha256(data) != assessment["mask_file_sha256"]:
        return False
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.mode != "L" or image.size != (assessment["width"], assessment["height"]):
            return False
        mask = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    counts = np.bincount(mask.reshape(-1), minlength=classes).tolist()
    return (_sha256(mask.tobytes()) == assessment["mask_sha256"] and counts == assessment["class_px"]
            and sum(counts) == assessment["pixels"] == assessment["width"] * assessment["height"])


def _numbers(captured: list[dict[str, Any]], counterfactual: bool) -> dict[str, Any]:
    """The reported, not judged, numbers: decisions per stream, their agreement, inference time and reserved memory."""
    acting = [row["acting"] for row in captured]
    numbers: dict[str, Any] = {
        "decisions": dict(Counter(a["decision"] for a in acting)),
        "inference_s_mean": round(sum(a["inference_s"] for a in acting) / len(acting), 6) if acting else None,
        "inference_s_max": max((a["inference_s"] for a in acting), default=None),
        "cuda_max_reserved_mib": captured[-1].get("cuda_max_reserved_mib") if captured else None,
    }
    if counterfactual:
        shadow = [row["counterfactual"] for row in captured]
        numbers["counterfactual_decisions"] = dict(Counter(s["decision"] for s in shadow))
        numbers["decision_agreement"] = {"agree": sum(a["decision"] == s["decision"] for a, s in zip(acting, shadow)),
                                         "compared": len(acting)}
    return numbers


def _prefix(ours: Path, reference: Path, rows: int | None) -> dict[str, Any]:
    """Compare this flight's first ``rows`` telemetry rows (all when None) with another flight's, line for line."""
    mine = ours.read_text(encoding="utf-8").splitlines()
    theirs = reference.read_text(encoding="utf-8").splitlines()
    compared = max(0, min(len(mine) - 1, len(theirs) - 1, *(() if rows is None else (rows,))))
    identical, first = 0, None
    names = next(csv.reader([mine[0]])) if mine else []
    for index in range(1, compared + 1):
        if mine[index] == theirs[index]:
            identical += 1
        elif first is None:
            a, b = next(csv.reader([mine[index]])), next(csv.reader([theirs[index]]))
            columns = [name for name, x, y in zip(names, a, b) if x != y]
            first = {"step": a[names.index("step")] if "step" in names else index, "columns": columns[:12],
                     "columns_differing": len(columns)}
    return {"reference": str(reference), "header_equal": bool(mine and theirs and mine[0] == theirs[0]),
            "compared": compared, "identical": identical, "first_difference": first}
