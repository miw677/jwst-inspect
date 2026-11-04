"""We hold version 1.4's perception-gated dwell on the harness side: the gate block and gate_spec.json a gated plan carries, the launcher flags of its arms, the ledger checks verify_arm applies, an independent replay of the base's dwell rule, the calibration of theta from a scripted null attempt and the report over the five pilot attempts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from r2p_harness import base, export, pairs, streams
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

SPEC_FILE = "gate_spec.json"
# G interface/group2/perception_gate.py SPEC_SCHEMA: the spec the base gate refuses under any other schema
SPEC_SCHEMA = "group3-perception-gate-spec-v1"
GATE_BLOCK_SCHEMA = "r2p-gate-block-v1"
CALIBRATION_SCHEMA = "r2p-gate-calibration-v1"
REPORT_SCHEMA = "r2p-gate-report-v1"
CALIBRATION_DIR = "gate_calibration"
CALIBRATION_FILE = "calibration.json"
SENSITIVITY_FILE = "sensitivity.csv"
REPORT_DIR = "gate_report"
REPORT_FILE = "report.json"
FLIPS_FILE = "decision_flips.csv"
SIDECAR_FILE = "sidecar.json"
# G launchers/run_autonomous.py: the two launcher-only flags of a gated arm, argparse.SUPPRESS so a default flight's arguments carry neither
GATE_FLAG = "--perception-gate"
STREAM_FLAG = "--perception-stream"
LAUNCH_FLAGS = (GATE_FLAG, STREAM_FLAG)
# R2P_GATE_STREAMS: own lets each arm act on its own renderer's image; an arm label lets both arms act on that renderer's image, the same-stream nulls
STREAMS_OWN = "own"
STREAM_CHOICES = (STREAMS_OWN, *pairs.ARMS)
# base.RENDERERS: each arm label's frame.json section, which is the --perception-stream value the base takes
RENDERER_SECTIONS = {label: section for label, section, _key, _code in base.RENDERERS}
SECTION_LABELS = {section: label for label, section in RENDERER_SECTIONS.items()}
# G interface/group2/perception_gate.py MODULE_FILES: the gate, the rule and the wrapper, relative to the base root
GATE_MODULE = "interface/group2/perception_gate.py"
RULE_MODULE = "interface/group2/perception_gate_rule.py"
WRAPPER_MODULE = "interface/group2/perception_gated_controller.py"
BASE_MODULES = (GATE_MODULE, RULE_MODULE, WRAPPER_MODULE)
# G autonomous/controllers/scripted_controller.py: the law whose act signature names the controller inputs the environment hands it
SCRIPTED_MODULE = "autonomous/controllers/scripted_controller.py"
# G interface/group2/component_gt.py GT_FIELDS: the label files a semantic capture writes and option A never archives
COMPONENT_GT_MODULE = "interface/group2/component_gt.py"
# the base sources truth_firewall F2 and F5 read, copied into the attempt at plan time so a later edit or checkout of the base cannot change what a validation reads
SOURCE_SNAPSHOT_DIR = "gate_sources"
SNAPSHOT_MODULES = (GATE_MODULE, RULE_MODULE, SCRIPTED_MODULE, COMPONENT_GT_MODULE)
G2_PACKAGE = "G2_benchmark"
# the run-config fields a gated plan never lets R2P_CONFIG_SET edit: option A drops the label files and semantic_gt renders them
GATE_PINNED_CONFIG = ("capture.option", "capture.semantic_gt")
# G interface/group2/perception_gate_rule.py: the decisions the base rule returns, replayed here without importing it
DWELL, PROCEED, PROCEED_FORCED = "dwell", "proceed", "proceed_forced"
DECISIONS = (DWELL, PROCEED, PROCEED_FORCED)
LEDGER_HEADER = "header"
LEDGER_CAPTURE = "capture"
# truth_firewall reads this phrase to tell a gated attempt waiting for its offline recompute from a failing one; cli provisional_only, cli receipt and perception.discover read it too
AWAITING_RECOMPUTE = "awaiting offline recompute"
NAVIGATION_LABEL = "declared oracle navigation: observation, goal, pointing, phase, hover point and inspection_enabled from truth; dwell decision from the arm's own image only"
CAVEATS = (
    "theta is a quantile of the calibration attempt's RealTimePathTracing target fractions over its INSPECT captures, so it is fitted to rasterized frames; each gated arm's measured dwell fraction over its own INSPECT captures is in dwell_rates (gate ledgers and step_records), and only the PathTracing minus RealTimePathTracing difference is informative",
    "the model was trained on scene v2 RealTimePathTracing renders without lighting randomisation (model card), and the pilot scene may be v3",
    "this is an oracle-navigation reference with one perception-gated dwell decision: navigation, pointing, phase and where a dwell applies come from truth",
)
_KNOBS = (
    ("R2P_GATE_CALIBRATION", knob_str, ""),
    ("R2P_GATE_QUANTILE", knob_float, 0.5),
    ("R2P_GATE_SENSITIVITY_QUANTILES", knob_str, "0.1 0.25 0.5 0.75 0.9"),
    ("R2P_GATE_MODEL", knob_str, "deeplabv3_r50"),
    # model card frozen/../model_card.md lines 42-46: antenna, sensor and solar_array are unsupported; background and the Inspector itself are not target
    ("R2P_GATE_EXCLUDED_FAMILIES", knob_str, "background inspector antenna sensor solar_array"),
    ("R2P_GATE_MAX_DWELL_CAPTURES", knob_int, 1),
    ("R2P_GATE_ENFORCE", knob_bool, True),
    ("R2P_GATE_STREAMS", knob_str, STREAMS_OWN),
    ("R2P_GATE_COUNTERFACTUAL", knob_bool, True),
    ("R2P_GATE_DEVICE", knob_str, "cuda"),
    # the telemetry phase value of the INSPECT phase (G autonomous/environment/definitions.py MissionPhase), the captures theta is calibrated on
    ("R2P_GATE_INSPECT_PHASE", knob_str, "inspect"),
    # README section 12: a path-traced image brighter than this multiple of its real-time partner's mean (D6), whose cause is not established under capture.pt_wait frames or converged
    ("R2P_GATE_BRIGHT_PT_RATIO", knob_float, 1.25),
    # off by default: theta is fitted under the plan's own flight conditions (CALIBRATION_CONDITION_KEYS); 1 accepts a calibration flown under others, and the plan records which differ
    ("R2P_GATE_ALLOW_CROSS_CONDITION", knob_bool, False),
)
# the plan settings that shape the frames and states theta is fitted on: scene, cadence, resolution, path-tracing samples, run-config edits (render profile and path-tracing wait among them), survey pin and condition flags; the seed-defining and mission-length fields are left out, since a calibration flies other seeds by design, and so is the stop_on_coverage_target edit, a mission-length field like max_steps that leaves every frame before the stop unchanged
CALIBRATION_CONDITION_KEYS = ("scene_source", "group1_scene_mode", "capture_every", "resolution_w", "resolution_h", "pt_spp", pairs.CONFIG_SET_KEY, pairs.SURVEY_MODE_KEY, *base.CONDITION_NEUTRAL)
KNOB_NAMES = tuple(name for name, _reader, _default in _KNOBS)
# the perception knobs a gated arm shares with the offline scorer, so the in-flight and offline masks are made alike
SHARED_PERCEPTION_KNOBS = ("R2P_PERCEPTION_G2_PACKAGE", "R2P_PERCEPTION_ORIGINAL_INPUT_MODE", "R2P_PERCEPTION_MASK_PNG_COMPRESS", "R2P_PERCEPTION_CUDNN_DETERMINISTIC")
_DEVICE = re.compile(r"^(cpu|cuda|cuda:\d+)$")


def problems_listed() -> int:
    """We read how many problems of one kind a check names before it only counts them."""
    listed = knob_int("R2P_GATE_PROBLEMS_LISTED", 5)
    if listed < 1:
        raise ValueError(f"R2P_GATE_PROBLEMS_LISTED={listed} must be at least 1; documented default 5")
    return listed


def calibration_conditions(settings: dict) -> dict:
    """We pick the flight conditions a calibration records and a gated plan is held to, in their JSON form, with the stop_on_coverage_target edit taken out of the run-config edits and an edit list it empties read as None, the value of a calibration flown without edits."""
    picked = {key: settings.get(key) for key in CALIBRATION_CONDITION_KEYS}
    edits = picked[pairs.CONFIG_SET_KEY]
    if isinstance(edits, list):
        stop_path = base.DIMENSION_PATHS[base.STOP_DIMENSION_KEY]
        picked[pairs.CONFIG_SET_KEY] = [edit for edit in edits if not (isinstance(edit, (list, tuple)) and edit and edit[0] == stop_path)] or None
    return json.loads(json.dumps(picked))


def knob_value(name: str):
    """We read one gate knob with its documented default, without the range checks and print of gate_knobs."""
    reader, default = next((reader, default) for knob, reader, default in _KNOBS if knob == name)
    return reader(name, default)


def gate_knobs() -> dict:
    """We read every gate knob with its documented default and refuse a value outside its range, naming detected against the default."""
    values = {name: reader(name, default) for name, reader, default in _KNOBS}
    defaults = {name: default for name, _reader, default in _KNOBS}
    quantile = values["R2P_GATE_QUANTILE"]
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"R2P_GATE_QUANTILE={quantile} must lie in 0..1; documented default {defaults['R2P_GATE_QUANTILE']}")
    sensitivity = parse_quantiles(values["R2P_GATE_SENSITIVITY_QUANTILES"])
    values["R2P_GATE_SENSITIVITY_QUANTILES"] = sensitivity
    if values["R2P_GATE_MAX_DWELL_CAPTURES"] < 1:
        raise ValueError(f"R2P_GATE_MAX_DWELL_CAPTURES={values['R2P_GATE_MAX_DWELL_CAPTURES']} must be at least 1; documented default {defaults['R2P_GATE_MAX_DWELL_CAPTURES']}")
    if values["R2P_GATE_STREAMS"] not in STREAM_CHOICES:
        raise ValueError(f"R2P_GATE_STREAMS={values['R2P_GATE_STREAMS']!r} is not one of {STREAM_CHOICES}; documented default {defaults['R2P_GATE_STREAMS']!r}")
    if not _DEVICE.match(values["R2P_GATE_DEVICE"]):
        raise ValueError(f"R2P_GATE_DEVICE={values['R2P_GATE_DEVICE']!r} must be cuda, cuda:<index> or cpu; documented default {defaults['R2P_GATE_DEVICE']!r}")
    if not values["R2P_GATE_BRIGHT_PT_RATIO"] > 0:
        raise ValueError(f"R2P_GATE_BRIGHT_PT_RATIO={values['R2P_GATE_BRIGHT_PT_RATIO']} must be positive; documented default {defaults['R2P_GATE_BRIGHT_PT_RATIO']}")
    values["R2P_GATE_EXCLUDED_FAMILIES"] = values["R2P_GATE_EXCLUDED_FAMILIES"].split()
    print(f"gate knobs calibration={values['R2P_GATE_CALIBRATION']!r} quantile={quantile} model={values['R2P_GATE_MODEL']!r} excluded={values['R2P_GATE_EXCLUDED_FAMILIES']} max_dwell_captures={values['R2P_GATE_MAX_DWELL_CAPTURES']} enforce={values['R2P_GATE_ENFORCE']} streams={values['R2P_GATE_STREAMS']} counterfactual={values['R2P_GATE_COUNTERFACTUAL']} device={values['R2P_GATE_DEVICE']} sensitivity={sensitivity}", flush=True)
    return values


def parse_quantiles(text: str) -> list[float]:
    """We read a whitespace-separated list of quantiles in 0..1, refusing an empty list or a value outside the range."""
    try:
        values = [float(part) for part in str(text).split()]
    except ValueError as exc:
        raise ValueError(f"R2P_GATE_SENSITIVITY_QUANTILES={text!r} is not a list of numbers") from exc
    if not values or any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"R2P_GATE_SENSITIVITY_QUANTILES={text!r} must list quantiles in 0..1")
    return values


def stream_map(knob: str) -> dict[str, str]:
    """We map each arm label to the --perception-stream it passes: its own renderer, or one renderer for both arms."""
    if knob == STREAMS_OWN:
        return {label: RENDERER_SECTIONS[label] for label in pairs.ARMS}
    if knob in pairs.ARMS:
        return {label: RENDERER_SECTIONS[knob] for label in pairs.ARMS}
    raise ValueError(f"R2P_GATE_STREAMS={knob!r} is not one of {STREAM_CHOICES}")


def class_names(classes: dict) -> list[str]:
    """We list the class names by id, refusing a table whose ids are not 0..n-1 once each."""
    if not isinstance(classes, dict) or sorted(classes.values()) != list(range(len(classes))):
        raise ValueError(f"gate class table {classes!r} must map names to the ids 0..n-1 once each")
    return [name for name, _id in sorted(classes.items(), key=lambda item: item[1])]


def replay_fraction(class_px, classes: dict, families) -> float:
    """We recompute a target fraction as the base rule defines it, one division of two integer sums, without importing the base."""
    counts = [int(value) for value in class_px]
    total = sum(counts)
    if total <= 0 or any(value < 0 for value in counts):
        raise ValueError(f"class pixel counts {counts} must be non-negative with a positive sum")
    ids = sorted({int(classes[name]) for name in families})
    return float(sum(counts[index] for index in ids)) / float(total)


def replay_decision(fraction: float, theta: float, streak: int, cap: int) -> tuple[str, int]:
    """We recompute one dwell decision and the streak after it as the base rule defines them, without importing the base."""
    if fraction >= theta and streak < cap:
        return DWELL, streak + 1
    if fraction >= theta:
        return PROCEED_FORCED, 0
    return PROCEED, 0


def spec_from_block(block: dict) -> dict:
    """We derive the gate_spec.json document the base gate reads from a plan's gate block."""
    model = block["model"]
    return {
        "schema": SPEC_SCHEMA, "policy_id": block["policy_id"],
        "model": {"kind": model["model"], "model": model["model"], "variant": model["variant"], "model_id": model["model_id"], "input_mode": model["input_mode"], "checkpoint": model["checkpoint"], "checkpoint_sha256": model["checkpoint_sha256"], "classes": model["classes"]},
        "class_names": model["class_names"], "target_families": block["target_families"], "excluded_families": block["excluded_families"],
        "theta": block["theta"], "max_dwell_captures": block["max_dwell_captures"], "enforce": block["enforce"], "counterfactual": block["counterfactual"],
        "device": block["device"], "batch_size": block["batch_size"], "cudnn_deterministic": block["cudnn_deterministic"], "mask_png_compress": block["mask_png_compress"],
        "calibration_sha256": block["calibration"]["sha256"],
    }


def spec_text(spec: dict) -> str:
    """We serialize a spec the one way the harness writes it, so its sha256 is known before the file exists."""
    return json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"


def spec_sha256(spec: dict) -> str:
    """We digest the bytes spec_text writes."""
    return hashlib.sha256(spec_text(spec).encode("utf-8")).hexdigest()


def write_spec(plan: dict) -> Path:
    """We write the gate_spec.json of a gated plan into its attempt root, refusing bytes whose digest differs from the block's."""
    block = plan[pairs.GATE_KEY]
    text = spec_text(spec_from_block(block))
    target = export.atomic_write_text(Path(plan["attempt_root"]) / SPEC_FILE, text)
    written = export.sha256_file(target)
    if written != block["spec_sha256"]:
        raise ValueError(f"write_spec: {target} hashes to {written}, detected against the gate block's spec_sha256 {block['spec_sha256']}")
    print(f"write_spec path={target} sha256={written[:16]} theta={block['theta']} enforce={block['enforce']} streams={block['streams']}", flush=True)
    return target


def snapshot_expectations(block: dict, tree_entries: dict) -> dict[str, str | None]:
    """We name the digest each snapshot source must hash to: the gate block's for the gate and the rule, the base tree's for the Scripted law and the label-file table."""
    return {relative: block["base_modules"][relative] if relative in block["base_modules"] else tree_entries.get(relative) for relative in SNAPSHOT_MODULES}


def write_source_snapshot(plan: dict, tree: dict) -> Path:
    """We copy the base sources truth_firewall F2 and F5 read into the attempt's gate_sources/, byte for byte and each held to the probed base, so a validation run after the base is edited, merged or checked out elsewhere reads what the arms flew."""
    expected = snapshot_expectations(plan[pairs.GATE_KEY], tree.get(base.TREE_ENTRIES_KEY) or {})
    source_root = Path(plan[pairs.BASE_KEY]["root"])
    target_root = Path(plan["attempt_root"]) / SOURCE_SNAPSHOT_DIR
    for relative, digest in expected.items():
        data = (source_root / relative).read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if digest is None or found != digest:
            raise ValueError(f"write_source_snapshot: {source_root / relative} hashes to {found}, detected against the planned base's {digest}; the base changed between the probe and the snapshot, so plan again")
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        export.atomic_write_text(target, data.decode("utf-8"))
        if export.sha256_file(target) != digest:
            raise ValueError(f"write_source_snapshot: {target} does not hold the bytes of {source_root / relative}")
    print(f"write_source_snapshot root={target_root} files={len(expected)} sources={list(expected)}", flush=True)
    return target_root


def spec_path(plan: dict) -> Path:
    """We name the spec file every arm of a gated plan passes, the same path in both arms."""
    return Path(plan["attempt_root"]) / SPEC_FILE


def launcher_items(plan: dict, arm_label: str) -> list[str]:
    """We return the argv items a gated plan's arm appends after its config edits, and none for an ungated plan."""
    block = plan.get(pairs.GATE_KEY)
    if block is None:
        return []
    return [GATE_FLAG, spec_path(plan).as_posix(), STREAM_FLAG, block["streams"][arm_label]]


def perception_model_knobs() -> dict:
    """We read the perception knobs the gate shares with the offline scorer, with the scorer's documented defaults."""
    from r2p_harness import perception
    return perception.read_knobs(SHARED_PERCEPTION_KNOBS)


def resolve_gate_model(token: str, model_knobs: dict) -> dict:
    """We resolve the gate model through the offline scorer's own resolver, refusing anything but a Group 2 package original."""
    from r2p_harness import perception
    specs = perception.resolve_models([token], model_knobs)
    spec = specs[0]
    if spec["source"] != perception.SOURCE_PACKAGE:
        raise ValueError(f"R2P_GATE_MODEL={token!r} resolves to a {spec['source']} model; the base gate loads only a Group 2 package original through G2_benchmark checkpoints.load_original")
    names = class_names(spec["classes"])
    model = {key: spec[key] for key in ("model_id", "source", "model", "seed", "variant", "input_mode", "checkpoint", "checkpoint_sha256", "checkpoint_bytes", "classes", "classes_source", "package")}
    model["class_names"] = names
    return model


def read_calibration(path_text: str, model: dict, excluded: list[str], quantile: float, settings: dict, allow_cross_condition: bool = False) -> dict:
    """We read the calibration file R2P_GATE_CALIBRATION names and refuse one of another schema, model, class table, family split or quantile, or one fitted under other flight conditions than SETTINGS unless ALLOW_CROSS_CONDITION, printing both sets of conditions."""
    if not path_text:
        raise ValueError("R2P_GATE_CALIBRATION is empty: a gated plan fixes theta from a calibration.json written by cli gate-calibrate on seeds disjoint from this plan's")
    path = Path(path_text).expanduser()
    if not path.is_file():
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: no file there")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: schema {doc.get('schema')!r}, expected {CALIBRATION_SCHEMA!r}")
    found = doc.get("model") or {}
    for key in ("checkpoint_sha256", "classes"):
        if found.get(key) != model[key]:
            raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: calibrated with model {key} {found.get(key)!r}, detected against the gate model's {model[key]!r}")
    if doc.get("excluded_families") != excluded:
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: calibrated with excluded families {doc.get('excluded_families')}, detected against R2P_GATE_EXCLUDED_FAMILIES {excluded}")
    if doc.get("quantile") != quantile:
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: calibrated at quantile {doc.get('quantile')!r}, detected against R2P_GATE_QUANTILE {quantile}")
    theta = doc.get("theta")
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta):
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: theta {theta!r} is not a finite number")
    seeds = doc.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: seeds {seeds!r} must be the calibration attempt's episode seeds")
    recorded = doc.get("conditions")
    if not isinstance(recorded, dict) or set(recorded) != set(CALIBRATION_CONDITION_KEYS):
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: records flight conditions {None if not isinstance(recorded, dict) else sorted(recorded)}, expected the keys {list(CALIBRATION_CONDITION_KEYS)}; run cli gate-calibrate again so theta names the conditions it was fitted under")
    planned = calibration_conditions(settings)
    differing = [key for key in CALIBRATION_CONDITION_KEYS if recorded.get(key) != planned.get(key)]
    print(f"gate calibration conditions calibration={recorded} plan={planned} differing={differing} R2P_GATE_ALLOW_CROSS_CONDITION={allow_cross_condition}", flush=True)
    if differing and not allow_cross_condition:
        raise ValueError(f"R2P_GATE_CALIBRATION={path_text!r}: theta was fitted under {', '.join(f'{key}={recorded.get(key)!r}' for key in differing)}, detected against this plan's {', '.join(f'{key}={planned.get(key)!r}' for key in differing)}; calibrate under the plan's own conditions, or set R2P_GATE_ALLOW_CROSS_CONDITION=1 (documented default 0), which the gate block records")
    return {"path": path.resolve().as_posix(), "sha256": export.sha256_file(path), "attempt_id": doc.get("attempt_id"), "seeds": sorted(seeds), "captures": doc.get("captures"), "theta": float(theta), "quantile": doc["quantile"], "conditions": recorded, "conditions_differing": differing, "cross_condition_allowed": bool(allow_cross_condition)}


def g2_code_entries(entries: dict) -> dict[str, str]:
    """We pick the base tree entries of the G2_benchmark modules that shape a mask, the files G2_benchmark checkpoints.code_hashes hashes."""
    from r2p_harness import perception
    pattern = re.compile(rf"^{G2_PACKAGE}/({'|'.join(perception.G2_CODE_FOLDERS)})/[^/]+\.py$")
    return {path: digest for path, digest in sorted(entries.items()) if pattern.match(path)}


def build_gate_block(policy_id: str, settings: dict, plan_pairs: list[dict], seed_max: int, gate_inputs) -> dict:
    """We build a gated plan's gate block from the gate knobs, the offline scorer's model resolution, the calibration file and the probed base, refusing what the plan could not fly or audit."""
    if not isinstance(gate_inputs, dict) or not isinstance(gate_inputs.get("tree"), dict) or not isinstance(gate_inputs.get("profile"), dict):
        raise ValueError(f"build_plan for gated policy {policy_id!r} needs the probed base tree and profile as gate_inputs, detected {type(gate_inputs).__name__}")
    knobs = gate_knobs()
    profile, tree = gate_inputs["profile"], gate_inputs["tree"]
    flags = profile.get("flags") or {}
    absent = [flag for flag in LAUNCH_FLAGS if flag not in flags]
    if absent:
        raise ValueError(f"build_plan for gated policy {policy_id!r}: the probed parser of the base at {profile.get('base_root')} offers no {absent}; that base predates the perception gate")
    for key in ("observation_delay_steps", "command_delay_steps"):
        if settings.get(key, base.CONDITION_NEUTRAL[key]) != base.CONDITION_NEUTRAL[key]:
            raise ValueError(f"build_plan for gated policy {policy_id!r} refuses R2P_{key.upper()}={settings[key]}: the decision-to-command timing is audited only at the neutral {base.CONDITION_NEUTRAL[key]}")
    for field, value in settings.get(pairs.CONFIG_SET_KEY, []):
        clash = [path for path in GATE_PINNED_CONFIG if pairs._overlaps(field, path)]
        if clash:
            raise ValueError(f"build_plan for gated policy {policy_id!r} refuses the R2P_CONFIG_SET edit {field}={json.dumps(value)}: a gated arm flies option A without semantic labels ({list(GATE_PINNED_CONFIG)})")
    model_knobs = perception_model_knobs()
    model = resolve_gate_model(knobs["R2P_GATE_MODEL"], model_knobs)
    names = model["class_names"]
    excluded = knobs["R2P_GATE_EXCLUDED_FAMILIES"]
    unknown = [name for name in excluded if name not in names]
    if unknown:
        raise ValueError(f"R2P_GATE_EXCLUDED_FAMILIES names {unknown}, which the model's class table {names} lacks")
    target = [name for name in names if name not in excluded]
    if not target:
        raise ValueError(f"R2P_GATE_EXCLUDED_FAMILIES {excluded} leaves no target family of {names}")
    calibration = read_calibration(knobs["R2P_GATE_CALIBRATION"], model, excluded, knobs["R2P_GATE_QUANTILE"], settings, knobs["R2P_GATE_ALLOW_CROSS_CONDITION"])
    episodes = int(settings["episodes"])
    plan_seeds = sorted({seed for pair in plan_pairs for seed in streams.episode_seeds(pair["launcher_seed"], episodes, seed_max)})
    shared = sorted(set(plan_seeds) & set(calibration["seeds"]))
    if shared:
        raise ValueError(f"build_plan for gated policy {policy_id!r}: the calibration {calibration['path']} was fitted on episode seeds {shared} that this plan flies; theta must come from disjoint seeds, so calibrate under the same conditions on other seeds (another JWST_PROJECT_SEED)")
    entries = tree.get(base.TREE_ENTRIES_KEY) or {}
    missing = [path for path in BASE_MODULES if path not in entries]
    if missing:
        raise ValueError(f"build_plan for gated policy {policy_id!r}: the base tree {tree.get('root')} holds no {missing}")
    g2_code = g2_code_entries(entries)
    if not g2_code:
        raise ValueError(f"build_plan for gated policy {policy_id!r}: the base tree {tree.get('root')} holds no {G2_PACKAGE} model code")
    block = {
        "schema": GATE_BLOCK_SCHEMA, "policy_id": policy_id, "spec_file": SPEC_FILE, "model": model,
        "excluded_families": excluded, "target_families": target, "theta": calibration["theta"], "quantile": knobs["R2P_GATE_QUANTILE"], "calibration": calibration,
        "max_dwell_captures": knobs["R2P_GATE_MAX_DWELL_CAPTURES"], "enforce": knobs["R2P_GATE_ENFORCE"], "counterfactual": knobs["R2P_GATE_COUNTERFACTUAL"], "device": knobs["R2P_GATE_DEVICE"],
        "batch_size": 1, "cudnn_deterministic": bool(model_knobs["R2P_PERCEPTION_CUDNN_DETERMINISTIC"]), "mask_png_compress": int(model_knobs["R2P_PERCEPTION_MASK_PNG_COMPRESS"]),
        "streams_knob": knobs["R2P_GATE_STREAMS"], "streams": stream_map(knobs["R2P_GATE_STREAMS"]),
        "base_modules": {path: entries[path] for path in BASE_MODULES}, "g2_code": g2_code,
    }
    block["spec_sha256"] = spec_sha256(spec_from_block(block))
    print(f"gate block policy={policy_id} model={model['model_id']} checkpoint_sha256={model['checkpoint_sha256'][:16]} target={target} excluded={excluded} theta={block['theta']} quantile={block['quantile']} calibration_sha256={calibration['sha256'][:16]} calibration_seeds={len(calibration['seeds'])} plan_seeds={len(plan_seeds)} shared_seeds=0 conditions_differing={calibration['conditions_differing']} enforce={block['enforce']} streams={block['streams']} counterfactual={block['counterfactual']} device={block['device']} spec_sha256={block['spec_sha256'][:16]} g2_code_files={len(g2_code)}", flush=True)
    return block


def check_gate_block(block: dict, policy_id: str, plan_dir: Path, label: str) -> None:
    """We refuse a gate block of another schema or policy, whose streams, families or spec digest no longer follow from its own record, or whose gate_spec.json beside the plan holds other bytes."""
    if block.get("schema") != GATE_BLOCK_SCHEMA or block.get("policy_id") != policy_id:
        raise ValueError(f"{label}: gate block schema {block.get('schema')!r} policy {block.get('policy_id')!r}, expected {GATE_BLOCK_SCHEMA!r} for {policy_id!r}")
    if block["streams"] != stream_map(block["streams_knob"]):
        raise ValueError(f"{label}: gate block streams {block['streams']} do not follow from streams_knob {block['streams_knob']!r}")
    names = class_names(block["model"]["classes"])
    if names != block["model"]["class_names"] or block["target_families"] != [name for name in names if name not in block["excluded_families"]]:
        raise ValueError(f"{label}: gate block target families {block['target_families']} do not follow from the class table {names} and the excluded {block['excluded_families']}")
    if block["theta"] != block["calibration"]["theta"]:
        raise ValueError(f"{label}: gate block theta {block['theta']} differs from its calibration's {block['calibration']['theta']}")
    derived = spec_sha256(spec_from_block(block))
    if derived != block["spec_sha256"]:
        raise ValueError(f"{label}: gate block spec digests to {derived}, detected against the recorded spec_sha256 {block['spec_sha256']}")
    path = Path(plan_dir) / SPEC_FILE
    if not path.is_file():
        raise ValueError(f"{label}: a gated plan keeps {SPEC_FILE} beside plan.json, and {path} is absent")
    found = export.sha256_file(path)
    if found != block["spec_sha256"]:
        raise ValueError(f"{label}: {path} hashes to {found}, detected against the gate block's spec_sha256 {block['spec_sha256']}; the spec was edited after the plan was built")


def read_jsonl(path: Path) -> list[dict]:
    """We read a JSON-lines ledger, refusing a line that is not a JSON object."""
    rows = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {number} is not a JSON object")
            rows.append(row)
    return rows


def read_ledger(path: Path) -> tuple[dict, list[dict]]:
    """We read a gate ledger into its header and its capture rows, refusing a ledger without exactly one leading header."""
    rows = read_jsonl(path)
    if not rows or rows[0].get("type") != LEDGER_HEADER or any(row.get("type") != LEDGER_CAPTURE for row in rows[1:]):
        raise ValueError(f"{path}: a gate ledger holds one {LEDGER_HEADER!r} row and then {LEDGER_CAPTURE!r} rows; detected types {[row.get('type') for row in rows[:5]]}")
    return rows[0], rows[1:]


def captured_steps(settings: dict, flown: dict | None = None) -> set[tuple[int, int]]:
    """We list every (episode, control step) the base captures, control steps 0..N-1 on the cadence, N being max_steps or, with FLOWN, the episode's flown steps under stop_on_coverage_target."""
    return {(episode, step) for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + int(settings["episodes"])) for step in range(0, _episode_steps(settings, flown, episode), int(settings["capture_every"]))}


def control_steps(settings: dict, flown: dict | None = None) -> set[tuple[int, int]]:
    """We list every (episode, control step) the policy acts at, 0..N-1 with N as in captured_steps."""
    return {(episode, step) for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + int(settings["episodes"])) for step in range(_episode_steps(settings, flown, episode))}


def _episode_steps(settings: dict, flown: dict | None, episode: int) -> int:
    """We return the control steps one episode flew: max_steps, or its FLOWN entry when given, which an episode the map lacks also reads as max_steps."""
    planned = int(settings["max_steps"])
    return planned if flown is None else int(flown.get(episode, planned))


def attempt_flown_steps(inputs) -> dict | None:
    """We read, for an attempt whose plan pins stop_on_coverage_target on, each arm's flown steps per episode from its plan-mode episode_records rows through base.flown_steps, as {(pair_id, arm): (flown, problems)}; None when the stop is off, so every caller keeps its max_steps path."""
    plan = inputs.plan
    if not base.stop_on_target((plan.get(pairs.BASE_KEY) or {}).get(pairs.DIMENSIONS_KEY)):
        return None
    cache = inputs.__dict__.setdefault("_flown_steps", {})
    if "arms" in cache:
        return cache["arms"]
    max_steps = int(plan["settings"]["max_steps"])
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in inputs.table("episode_records") or []:
        if row["mode"] == plan["mode"]:
            grouped.setdefault((row["pair_id"], row["arm"]), []).append(row)
    out = {}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            key = (pair["pair_id"], arm["arm"])
            flown, problems = base.flown_steps(grouped.get(key, []), max_steps, True)
            out[key] = (flown, [f"pair {key[0]} arm {key[1]}: {problem}" for problem in problems])
    print(f"attempt_flown_steps attempt_id={plan.get('attempt_id')} arms={len(out)} max_steps={max_steps} stopped={ {f'{key[0]}/{key[1]}': {episode: steps for episode, steps in flown.items() if steps != max_steps} for key, (flown, _problems) in out.items()} } problems={sum(len(problems) for _flown, problems in out.values())}", flush=True)
    cache["arms"] = out
    return out


def runtime_expectations(block: dict, arm_label: str) -> dict:
    """We list the runtime.perception_gate values a gated arm's manifest must hold for this plan and arm."""
    prefix = f"{G2_PACKAGE}/"
    return {
        "spec_sha256": block["spec_sha256"], "stream": block["streams"][arm_label], "enforce": block["enforce"],
        "checkpoint_sha256": block["model"]["checkpoint_sha256"], "module_sha256": block["base_modules"],
        "g2_code_sha256": {path[len(prefix):]: digest for path, digest in block["g2_code"].items()},
    }


def verify_arm_gate(manifest, outputs: dict, block: dict, arm_label: str, settings: dict, reasons: list, flown: dict | None = None) -> dict:
    """We hold one gated arm's manifest gate block to the plan, and its two ledgers to one row per captured step and one per control step, of each episode's FLOWN steps when the plan stops at the coverage target, adding a named reason for each departure and returning each ledger's digest and row count."""
    runtime = base._get_path(manifest or {}, base.GATE_RUNTIME_PATH, None)
    record = {"runtime_matches": False, "ledger": None, "policy_inputs": None}
    if not isinstance(runtime, dict):
        reasons.append(f"perception gate: manifest {'.'.join(base.GATE_RUNTIME_PATH)} is absent although the plan gates this arm")
        return record
    departures = [f"{key} detected {runtime.get(key)!r} expected {value!r}" for key, value in runtime_expectations(block, arm_label).items() if runtime.get(key) != value]
    for departure in departures:
        reasons.append(f"perception gate: manifest {'.'.join(base.GATE_RUNTIME_PATH)} {departure}")
    record["runtime_matches"] = not departures
    for name, expected_keys, reader in (("perception_gate_ledger", captured_steps(settings, flown), _ledger_steps), ("policy_inputs", control_steps(settings, flown), _policy_steps)):
        path = outputs.get(name)
        found = (outputs.get("found") or {}).get(name)
        if path is None:
            reasons.append(f"perception gate: {name} not located (found {found}); the gated flight writes it beside its telemetry")
            continue
        try:
            keys, header = reader(Path(path))
        except (OSError, ValueError) as exc:
            reasons.append(f"perception gate: {path} unreadable: {exc}")
            continue
        repeated = len(keys) - len(set(keys))
        if repeated or set(keys) != expected_keys:
            absent, extra = sorted(expected_keys - set(keys)), sorted(set(keys) - expected_keys)
            listed = problems_listed()
            reasons.append(f"perception gate: {name} rows detected {len(keys)} expected {len(expected_keys)}, repeated {repeated}, missing {len(absent)} first {absent[:listed]}, extra {len(extra)} first {extra[:listed]}")
        if header is not None and header.get("spec_sha256") != block["spec_sha256"]:
            reasons.append(f"perception gate: {name} header spec_sha256 {header.get('spec_sha256')!r} expected {block['spec_sha256']}")
        record[name if name == "policy_inputs" else "ledger"] = {"path": str(path), "found": found, "sha256": export.sha256_file(path), "rows": len(keys)}
    print(f"verify_arm perception gate arm={arm_label} runtime_matches={record['runtime_matches']} ledger_rows={(record['ledger'] or {}).get('rows')} policy_input_rows={(record['policy_inputs'] or {}).get('rows')}", flush=True)
    return record


def _ledger_steps(path: Path):
    """We key the capture rows of a gate ledger by episode and control step and return its header."""
    header, rows = read_ledger(path)
    return [(int(row["episode_id"]), int(row["control_step"])) for row in rows], header


def _policy_steps(path: Path):
    """We key the rows of a policy-input ledger by episode and step."""
    return [(int(row["episode_id"]), int(row["step"])) for row in read_jsonl(path)], None


def arm_renderer_decisions(row: dict, acting_stream: str) -> dict:
    """We read one capture row's decision per renderer label: the acting image's under its stream and the other image's, None without a counterfactual."""
    acting_label = SECTION_LABELS[acting_stream]
    other_label = next(label for label in pairs.ARMS if label != acting_label)
    other = row.get("counterfactual") or {}
    return {acting_label: row["acting"]["decision"], other_label: other.get("decision")}


def attribution(rows: dict[str, dict], streams_of: dict[str, str]) -> str:
    """We label a decision difference at one frozen state of both arms: process_noise when both arms act on the same stream (one renderer's image of one state, decided twice), renderer when both arms' RealTimePathTracing and PathTracing decisions differ in the same direction, process_noise when each arm's two renderers agree, mixed otherwise, and unattributed when a counterfactual is missing."""
    if len({streams_of[arm] for arm in rows}) == 1:
        return "process_noise"
    per_arm = {}
    for arm, row in rows.items():
        decisions = arm_renderer_decisions(row, streams_of[arm])
        if any(value is None for value in decisions.values()):
            return "unattributed"
        per_arm[arm] = tuple(decisions[label] for label in pairs.ARMS)
    differ = [first != second for first, second in per_arm.values()]
    if all(differ) and len(set(per_arm.values())) == 1:
        return "renderer"
    if not any(differ):
        return "process_noise"
    return "mixed"


def read_csv_rows(path: Path) -> list[dict]:
    """We read a CSV with a header into dict rows."""
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def calibrate(attempt_root: Path, plan: dict, scores_root_text: str | None, out_root_text: str | None) -> Path:
    """We fix theta from a passing scripted closed_loop_null attempt: the R2P_GATE_QUANTILE quantile (numpy, linear) of the rasterized arm's RealTimePathTracing target fraction over its INSPECT captures, read from the offline scorer's sealed frames.csv, and write calibration.json with the report-only sensitivity.csv."""
    import numpy as np
    from r2p_harness import perception
    knobs = gate_knobs()
    root = Path(attempt_root)
    if plan["policy"]["consumes_images"] or plan["mode"] != "closed_loop_null":
        raise ValueError(f"gate-calibrate needs a scripted closed_loop_null attempt; {root} plans policy {plan['policy']['policy_id']!r} in mode {plan['mode']!r}")
    exports = root / perception.EXPORTS_DIR
    report_path = exports / perception.VALIDATION_FILE
    if not report_path.is_file() or json.loads(report_path.read_text(encoding="utf-8")).get("overall") != perception.VALIDATION_PASS:
        raise ValueError(f"gate-calibrate needs a passing attempt; {report_path} is absent or its overall is not {perception.VALIDATION_PASS!r}")
    sealed = perception.read_export_manifest(exports / export.MANIFEST_NAME)
    inputs = {}
    for name in ("step_records.csv", perception.FRAME_RECORDS_FILE, perception.VALIDATION_FILE):
        digest = export.sha256_file(exports / name)
        if sealed.get(name) != digest:
            raise ValueError(f"gate-calibrate: {exports / name} hashes to {digest}, not the {sealed.get(name)} the export manifest seals")
        inputs[name] = digest
    model = resolve_gate_model(knobs["R2P_GATE_MODEL"], perception_model_knobs())
    names, classes = model["class_names"], model["classes"]
    excluded = knobs["R2P_GATE_EXCLUDED_FAMILIES"]
    if unknown := [name for name in excluded if name not in names]:
        raise ValueError(f"R2P_GATE_EXCLUDED_FAMILIES names {unknown}, which the model's class table {names} lacks")
    target = [name for name in names if name not in excluded]
    if not target:
        raise ValueError(f"R2P_GATE_EXCLUDED_FAMILIES {excluded} leaves no target family of {names}")
    scores_root = Path(scores_root_text).expanduser().resolve() if scores_root_text else root
    tables = scores_root / perception.PERCEPTION_DIR / model["model_id"] / perception.TABLES_DIR
    tables_sealed = perception.read_export_manifest(tables / export.MANIFEST_NAME)
    for name in (perception.FRAMES_FILE, perception.SIDECAR_FILE):
        digest = export.sha256_file(tables / name)
        if tables_sealed.get(name) != digest:
            raise ValueError(f"gate-calibrate: {tables / name} hashes to {digest}, not the {tables_sealed.get(name)} its manifest seals")
        inputs[f"perception/{name}"] = digest
    sidecar = json.loads((tables / perception.SIDECAR_FILE).read_text(encoding="utf-8"))
    scored = sidecar.get("model") or {}
    if scored.get("model_id") != model["model_id"] or scored.get("checkpoint_sha256") != model["checkpoint_sha256"] or scored.get("classes") != classes:
        raise ValueError(f"gate-calibrate: {tables} was scored with model {scored.get('model_id')!r} checkpoint {scored.get('checkpoint_sha256')!r}, detected against the gate model {model['model_id']!r} {model['checkpoint_sha256']!r}")
    if (sidecar.get("scoring_key_inputs") or {}).get("frame_records_sha256") != inputs[perception.FRAME_RECORDS_FILE]:
        raise ValueError(f"gate-calibrate: {tables} scored other frame records than {root}'s sealed export")
    phase = knobs["R2P_GATE_INSPECT_PHASE"]
    phases = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["step"])): row["phase"] for row in read_csv_rows(exports / "step_records.csv") if row["mode"] == plan["mode"]}
    fractions = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]), row["renderer_label"]): replay_fraction([int(row[f"px_{name}"]) for name in names], classes, target) for row in read_csv_rows(tables / perception.FRAMES_FILE)}
    inspect = {key[:4] for key in fractions if phases.get(key[:4]) == phase}
    rasterized, path_traced = pairs.ARMS
    sample = [fractions[(*key, rasterized)] for key in sorted(inspect) if key[1] == rasterized and (*key, rasterized) in fractions]
    if not sample:
        raise ValueError(f"gate-calibrate: {root} holds no {rasterized} arm capture in phase {phase!r} with a scored {rasterized} image")
    quantile = knobs["R2P_GATE_QUANTILE"]
    values = np.asarray(sample, dtype=np.float64)
    theta = float(np.quantile(values, quantile, method="linear"))
    rows = []
    for level in sorted({*knobs["R2P_GATE_SENSITIVITY_QUANTILES"], quantile}):
        cut = float(np.quantile(values, level, method="linear"))
        rows.append({"quantile": level, "theta": cut, "rt_sample": len(sample), **_flip_counts(fractions, inspect, cut)})
    seeds = sorted({seed for pair in plan["pairs"] for seed in streams.episode_seeds(pair["launcher_seed"], int(plan["settings"]["episodes"]), int(plan["seed_max"]))})
    out_root = pairs.check_run_root(Path(out_root_text).expanduser().resolve() if out_root_text else root)
    out_dir = out_root / CALIBRATION_DIR / f"{model['model_id']}_q{quantile}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sensitivity = export.write_csv(out_dir / SENSITIVITY_FILE, rows, list(rows[0]))
    doc = {
        "schema": CALIBRATION_SCHEMA, "attempt_id": plan["attempt_id"], "attempt_root": root.as_posix(), "scenario_digest": plan["scenario_digest"], "scores_root": scores_root.as_posix(), "conditions": calibration_conditions(plan["settings"]),
        "model": {"model_id": model["model_id"], "checkpoint_sha256": model["checkpoint_sha256"], "classes": classes, "class_names": names},
        "excluded_families": excluded, "target_families": target, "inspect_phase": phase, "quantile": quantile, "theta": theta,
        "method": f"numpy {np.__version__} quantile(method='linear') of the {rasterized} arm's {rasterized} target fraction over its {phase} captures",
        "captures": len(sample), "fraction_min": float(values.min()), "fraction_max": float(values.max()), "seeds": seeds, "pairs": [pair["pair_id"] for pair in plan["pairs"]],
        "inputs": inputs, "sensitivity_file": SENSITIVITY_FILE, "sensitivity_sha256": export.sha256_file(sensitivity),
        "sensitivity_definition": "report only: a flip is a capture whose fraction-at-or-above-theta indicator differs between the two images compared; rt_pt flips compare the two renderers of one arm at one frozen state, rt_rt and pt_pt flips one renderer across the two arms of a pair",
    }
    path = export.atomic_write_json(out_dir / CALIBRATION_FILE, doc)
    export.write_manifest(out_dir)
    print(f"gate-calibrate done attempt={root} model={model['model_id']} quantile={quantile} theta={theta!r} captures={len(sample)} seeds={len(seeds)} calibration={path} sensitivity_rows={len(rows)}", flush=True)
    return path


def _flip_counts(fractions: dict, inspect: set, theta: float) -> dict:
    """We count, over INSPECT captures, the renderer flips inside each arm and the same-renderer flips across the two arms of a pair at THETA."""
    rasterized, path_traced = pairs.ARMS
    above = {key: value >= theta for key, value in fractions.items()}
    out = {}
    for arm in pairs.ARMS:
        steps = [key for key in inspect if key[1] == arm and (*key, rasterized) in above and (*key, path_traced) in above]
        out[f"inspect_captures_{arm}"] = len(steps)
        out[f"rt_pt_flips_{arm}"] = sum(above[(*key, rasterized)] != above[(*key, path_traced)] for key in steps)
    shared = sorted({(key[0], key[2], key[3]) for key in inspect if key[1] == rasterized and (key[0], path_traced, key[2], key[3]) in inspect})
    out["cross_arm_steps"] = len(shared)
    for label, column in ((rasterized, "rt_rt_flips"), (path_traced, "pt_pt_flips")):
        compared = [(pair_id, episode, step) for pair_id, episode, step in shared if (pair_id, rasterized, episode, step, label) in above and (pair_id, path_traced, episode, step, label) in above]
        out[column] = sum(above[(pair_id, rasterized, episode, step, label)] != above[(pair_id, path_traced, episode, step, label)] for pair_id, episode, step in compared)
    return out


REPORT_ROLES = ("treatment", "shadow", "default", "null_1", "null_2")
GATED_ROLES = tuple(role for role in REPORT_ROLES if role != "default")
# the one spec field the four gated attempts of one pilot may differ in (the shadow's enforcement); their streams are a block field outside the spec
REPORT_SPEC_VARYING = ("enforce",)


def check_one_pilot(plans: dict, gates: dict) -> None:
    """We refuse five attempts that are not one pilot: gated specs that differ in anything but enforcement, a gated attempt without the counterfactual, or attempts flown from different bases."""
    specs = {role: {key: value for key, value in spec_from_block(gate).items() if key not in REPORT_SPEC_VARYING} for role, gate in gates.items()}
    differing = {role: sorted(key for key in set(spec) | set(specs["treatment"]) if spec.get(key) != specs["treatment"].get(key)) for role, spec in specs.items()}
    differing = {role: keys for role, keys in differing.items() if keys}
    if differing:
        raise ValueError(f"gate-report: the gated attempts' specs differ from the treatment's in {differing}; one pilot flies one model, class table, theta, dwell cap, counterfactual, device, cuDNN mode and mask compression and differs only in enforcement and streams")
    off = [role for role, gate in gates.items() if not gate["counterfactual"]]
    if off:
        raise ValueError(f"gate-report: R2P_GATE_COUNTERFACTUAL is off in {off}; the RealTimePathTracing-PathTracing flips and the shadow floor need both images scored at every capture")
    trees = {role: plan[pairs.BASE_KEY]["tree_sha256"] for role, plan in plans.items()}
    if len(set(trees.values())) != 1:
        raise ValueError(f"gate-report: the five attempts fly different bases (tree_sha256 {trees}); a default from another base would read base drift as a gate effect")


def sole_actor(loaded: dict, gated_roles, own_found) -> dict:
    """We hold every gated arm's telemetry to the ungated default attempt's same (pair_id, arm) at tolerance 0: equal through the row of the first step whose override is set (the action at step s is telemetry row s+1), and equal throughout when no override is ever set; any earlier difference is a command the gate did not make, and gate-report refuses."""
    from r2p_harness import divergence, firewall, records
    default = loaded["default"]
    default_arms = {pair["pair_id"]: default.arms_of(pair) for pair in default.plan["pairs"]}
    rows, problems = [], []
    for role in gated_roles:
        inputs = loaded[role]
        for pair in inputs.plan["pairs"]:
            for arm in pair["arms"]:
                label = f"{role} pair {pair['pair_id']} arm {arm['arm']}"
                record = firewall.arm_record(inputs, pair, arm, own_found)
                paths = [inputs.telemetry_path(arm), default.telemetry_path(default_arms[pair["pair_id"]][arm["arm"]])]
                if record["policy"] is None or None in paths:
                    problems.append(f"{label}: policy inputs {'read' if record['policy'] is not None else 'missing'}, telemetry {paths}; the comparison with the default needs both")
                    continue
                first_override = min(((int(row["episode_id"]), int(row["step"])) for row in record["policy"] if any(row["override"])), default=None)
                result = divergence.compare_steps(records.read_harness_rows("step_records", paths[0]), records.read_harness_rows("step_records", paths[1]), 0.0)
                first = firewall.divergence_point(result)
                allowed = None if first_override is None else (first_override[0], first_override[1] + base.FIRST_TELEMETRY_STEP)
                passed = first is None or (allowed is not None and (first["episode_id"], first["step"]) >= allowed)
                rows.append({"role": role, "pair_id": pair["pair_id"], "arm": arm["arm"], "first_override": first_override, "first_difference_from_default": first, "passed": passed})
                if not passed:
                    problems.append(f"{label}: telemetry first differs from the default's at {(first['episode_id'], first['step'])} in {first['columns']}, before any in-force dwell could act (first override {first_override}, earliest row an override can change {allowed}); a command changed without the gate")
    print(f"gate-report sole_actor arms={len(rows)} passed={sum(row['passed'] for row in rows)} problems={len(problems)}", flush=True)
    if problems:
        raise ValueError(f"gate-report refuses: the sole-actor comparison with the default attempt failed in {len(problems)} arm(s): " + " | ".join(problems[:problems_listed()]))
    return {"arms": len(rows), "passed": len(rows), "rows": rows}


def sole_channel(loaded: dict, own_found) -> dict:
    """We check the gate as the only channel over the whole flight: for every two arms of one pair across the pilot's attempts (an ungated arm overriding no step of the steps it flew, to its own end when the plan stops at the coverage target), the telemetry is identical at tolerance 0 exactly when the override sequences are identical, and otherwise first differs at the row after the first override difference (the action of step s is telemetry row s+1); a difference elsewhere is a command the gate did not make, an override difference with identical telemetry an override that changed nothing, and gate-report refuses either."""
    import itertools
    from r2p_harness import divergence, firewall, records
    entries_of: dict[str, list[dict]] = {}
    problems = []
    for role in REPORT_ROLES:
        inputs = loaded[role]
        gated_role = firewall.gated(inputs.plan)
        ungated_policy = None if gated_role else _ungated_policy(control_steps(inputs.plan["settings"]))
        # an ungated arm of a plan that stops at the coverage target acts only up to its own flown steps, so its rows follow its own episode_records end
        flown_by_arm = None if gated_role else attempt_flown_steps(inputs)
        for pair in inputs.plan["pairs"]:
            for arm in pair["arms"]:
                label = f"{role}/{arm['arm']}"
                if gated_role:
                    policy = firewall.arm_record(inputs, pair, arm, own_found)["policy"]
                elif flown_by_arm is None:
                    policy = ungated_policy
                else:
                    flown, flown_problems = flown_by_arm[(pair["pair_id"], arm["arm"])]
                    problems.extend(f"{role}: {problem}" for problem in flown_problems)
                    policy = _ungated_policy(control_steps(inputs.plan["settings"], flown))
                path = inputs.telemetry_path(arm)
                if policy is None or path is None:
                    problems.append(f"pair {pair['pair_id']} {label}: policy inputs {'read' if policy is not None else 'missing'}, telemetry {path}; the whole-flight comparison needs both")
                    continue
                entries_of.setdefault(pair["pair_id"], []).append({"label": label, "path": Path(path), "policy": policy, "sha256": divergence.telemetry_data_sha256(path), "rows": None})
    rows = []
    for pair_id, entries in entries_of.items():
        for first, second in itertools.combinations(entries, 2):
            k_o = divergence.first_override_difference(first["policy"], second["policy"])
            expected = None if k_o is None else (int(k_o["episode_id"]), int(k_o["step"]) + base.FIRST_TELEMETRY_STEP)
            found = None
            if first["sha256"] != second["sha256"]:
                for entry in (first, second):
                    if entry["rows"] is None:
                        entry["rows"] = records.read_harness_rows("step_records", entry["path"])
                found = firewall.divergence_point(divergence.compare_steps(first["rows"], second["rows"], 0.0))
            at = None if found is None else (int(found["episode_id"]), int(found["step"]))
            consistent = at == expected
            rows.append({"pair_id": pair_id, "a": first["label"], "b": second["label"], "first_override_difference": None if k_o is None else (int(k_o["episode_id"]), int(k_o["step"])), "expected_first_difference": expected, "first_difference": found, "consistent": consistent})
            if consistent:
                continue
            if expected is None:
                kind = f"telemetry first differs at {at} in {found['columns']} while the override sequences are identical; a command changed without the gate"
            elif found is None:
                kind = f"override sequences first differ at {rows[-1]['first_override_difference']} while the telemetry stays identical; an override changed no command"
            else:
                kind = f"telemetry first differs at {at} in {found['columns']}, expected {expected}, the row after the first override difference; a command changed before or without the gate"
            problems.append(f"pair {pair_id} {first['label']} against {second['label']}: {kind}")
        # one pair's rows at a time, so the whole flight of every arm is never held at once
        for entry in entries:
            entry["rows"] = None
    identical = sum(row["first_override_difference"] is None for row in rows)
    print(f"gate-report sole_channel pairs={len(entries_of)} comparisons={len(rows)} identical_override_sequences={identical} consistent={sum(row['consistent'] for row in rows)} problems={len(problems)}", flush=True)
    if problems:
        raise ValueError(f"gate-report refuses: the whole-flight sole-channel comparison failed in {len(problems)} case(s): " + " | ".join(problems[:problems_listed()]))
    return {"comparisons": len(rows), "identical_override_sequences": identical, "consistent": len(rows), "violations": 0, "rows": rows}


def _ungated_policy(steps) -> list[dict]:
    """We write the policy-input rows of an ungated arm, which overrides no step, at the (episode, step) keys of STEPS in order."""
    return [{"episode_id": episode, "step": step, "decision": None, "override": [False]} for episode, step in sorted(steps)]


# the per-arm counts dwell_rates sums; override_steps is split into the steps of dwells decided in INSPECT, the steps of dwells carried from a capture outside INSPECT, and the rest, which F5's linkage keeps at 0
DWELL_COUNT_KEYS = ("captures", "inspect_captures", "inspect_dwells", "dwells_outside_inspect", "forced_after_outside_dwell", "phase_unknown_captures",
                    "override_steps", "inspect_dwell_override_steps", "carried_dwells", "carried_override_steps", "override_steps_unlinked")


def step_phases(inputs) -> dict:
    """We map (pair_id, arm, episode, step) to the telemetry phase of the plan's mode rows; the phase at capture k is telemetry row k, as calibrate reads it."""
    return {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["step"])): row["phase"] for row in inputs.table("step_records") or [] if row["mode"] == inputs.plan["mode"]}


def arm_dwell_counts(record: dict, phases: dict, pair_id: str, arm_label: str, phase_name: str) -> dict[int, dict]:
    """We count one gated arm's captures, INSPECT dwells, dwells decided outside INSPECT and override steps per episode, linking each overridden step to the capture in force (its evidence_step): a dwell holds until the next capture whatever phase it was decided in, so a dwell decided outside INSPECT that overrode a step is a carried dwell."""
    per_episode: dict[int, dict] = {}

    def counts(episode: int) -> dict:
        return per_episode.setdefault(episode, dict.fromkeys(DWELL_COUNT_KEYS, 0))

    overridden: dict[tuple[int, int | None], int] = {}
    for row in record["policy"] or []:
        if any(row["override"]):
            episode = int(row["episode_id"])
            counts(episode)["override_steps"] += 1
            evidence = row.get("evidence_step")
            key = (episode, None if evidence is None else int(evidence))
            overridden[key] = overridden.get(key, 0) + 1
    outside_dwell: dict[int, bool] = {}
    for row in sorted(record["captures"] or [], key=lambda item: (int(item["episode_id"]), int(item["control_step"]))):
        episode, step = int(row["episode_id"]), int(row["control_step"])
        rate = counts(episode)
        phase = phases.get((pair_id, arm_label, episode, step))
        decision = row["acting"]["decision"]
        inspecting = phase == phase_name
        rate["captures"] += 1
        rate["phase_unknown_captures"] += int(phase is None)
        steps = overridden.get((episode, step), 0) if decision == DWELL else 0
        if inspecting:
            rate["inspect_captures"] += 1
            rate["inspect_dwells"] += int(decision == DWELL)
            rate["forced_after_outside_dwell"] += int(decision == PROCEED_FORCED and outside_dwell.get(episode, False))
            rate["inspect_dwell_override_steps"] += steps
        else:
            rate["dwells_outside_inspect"] += int(decision == DWELL)
            rate["carried_dwells"] += int(steps > 0)
            rate["carried_override_steps"] += steps
        outside_dwell[episode] = decision == DWELL and not inspecting
    for rate in per_episode.values():
        rate["override_steps_unlinked"] = rate["override_steps"] - rate["inspect_dwell_override_steps"] - rate["carried_override_steps"]
    return per_episode


def dwell_rates(inputs, own_found) -> dict:
    """We count, per arm label of one gated attempt, its INSPECT captures, the dwells decided at them and their fraction, the dwells decided outside INSPECT (which use up the cap), the INSPECT captures forced to proceed right after such a dwell, the captures whose phase is unknown (step 0 has no telemetry row), the control steps an override changed, and how those steps split: the steps of dwells decided in INSPECT, the carried dwells (decided outside INSPECT, still in force on INSPECT rows before the next capture) with their steps, and any step linked to neither, which F5 keeps at 0."""
    from r2p_harness import firewall
    phase_name = knob_value("R2P_GATE_INSPECT_PHASE")
    phases = step_phases(inputs)
    rates = {}
    for pair in inputs.plan["pairs"]:
        for arm in pair["arms"]:
            record = firewall.arm_record(inputs, pair, arm, own_found)
            rate = rates.setdefault(arm["arm"], dict.fromkeys(DWELL_COUNT_KEYS, 0))
            for counts in arm_dwell_counts(record, phases, pair["pair_id"], arm["arm"], phase_name).values():
                for key in DWELL_COUNT_KEYS:
                    rate[key] += counts[key]
    for rate in rates.values():
        rate["inspect_dwell_fraction"] = rate["inspect_dwells"] / rate["inspect_captures"] if rate["inspect_captures"] else None
    return rates


def in_process_flips(role: str, inputs, gate: dict, ratio: float, own_found) -> tuple[dict, list[dict], dict]:
    """We compare, at every capture of one gated attempt, the RealTimePathTracing and PathTracing images' decisions at the same frozen state and return the role's counts, its decision_flips.csv rows and its ledger digests; an action flip is dwell against proceed or proceed_forced, a relabel flip proceed against proceed_forced, which changes no command."""
    from r2p_harness import firewall
    rasterized, path_traced = pairs.ARMS
    means = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]), row["renderer_label"]): float(row["mean_intensity"]) for row in inputs.table("frame_records") if row["mode"] == inputs.plan["mode"] and row.get("mean_intensity") not in (None, "")}
    counts = dict.fromkeys(("captures", "rt_pt_compared", "rt_pt_decision_flips", "rt_pt_action_flips", "rt_pt_relabel_flips", "bright_pt_captures", "bright_pt_at_flips", "bright_pt_at_action_flips"), 0)
    flips, ledgers = [], {}
    for pair in inputs.plan["pairs"]:
        for arm in pair["arms"]:
            record = firewall.arm_record(inputs, pair, arm, own_found)
            if record["captures"] is None:
                raise ValueError(f"gate-report: {role} pair {pair['pair_id']} arm {arm['arm']} has no readable gate ledger: {record['problems']}")
            ledgers.update({f"{role}/{path}": export.sha256_file(Path(path)) for path in record["paths"]})
            for row in record["captures"]:
                decisions = arm_renderer_decisions(row, gate["streams"][arm["arm"]])
                key = (pair["pair_id"], arm["arm"], int(row["episode_id"]), int(row["control_step"]))
                rt_mean, pt_mean = means.get((*key, rasterized)), means.get((*key, path_traced))
                bright = rt_mean is not None and pt_mean is not None and pt_mean > ratio * rt_mean
                compared = None not in decisions.values()
                flip = compared and decisions[rasterized] != decisions[path_traced]
                action = compared and (decisions[rasterized] == DWELL) != (decisions[path_traced] == DWELL)
                counts["captures"] += 1
                counts["rt_pt_compared"] += int(compared)
                counts["rt_pt_decision_flips"] += int(flip)
                counts["rt_pt_action_flips"] += int(action)
                counts["rt_pt_relabel_flips"] += int(flip and not action)
                counts["bright_pt_captures"] += int(bright)
                counts["bright_pt_at_flips"] += int(bright and flip)
                counts["bright_pt_at_action_flips"] += int(bright and action)
                other = row.get("counterfactual") or {}
                flips.append({"role": role, "attempt_id": inputs.plan["attempt_id"], "pair_id": key[0], "arm": key[1], "episode_id": key[2], "control_step": key[3], "acting_stream": row["acting"]["stream"], "acting_fraction": row["acting"]["target_fraction"], "counterfactual_fraction": other.get("target_fraction"), "theta": row["theta"], "acting_decision": row["acting"]["decision"], "counterfactual_decision": other.get("decision"), "rt_decision": decisions[rasterized], "pt_decision": decisions[path_traced], "rt_pt_flip": flip, "rt_mean_intensity": rt_mean, "pt_mean_intensity": pt_mean, "bright_pt": bright, "rt_pt_action_flip": action})
    print(f"gate-report in_process role={role} captures={counts['captures']} compared={counts['rt_pt_compared']} action_flips={counts['rt_pt_action_flips']} relabel_flips={counts['rt_pt_relabel_flips']} decision_flips={counts['rt_pt_decision_flips']} bright_pt_at_action_flips={counts['bright_pt_at_action_flips']}", flush=True)
    return counts, flips, ledgers


def gate_report(treatment: Path, shadow: Path, default: Path, nulls: list[Path]) -> Path:
    """We compare the five pilot attempts (treatment, shadow, default and the two same-stream nulls) of one scenario, calibration, spec and base, hold every gated arm to the default's telemetry up to its first override (sole_actor) and every two arms of a pair to their override sequences over the whole flight (sole_channel), and write gate_report/ under the treatment: report.json, decision_flips.csv and a sidecar of every input digest."""
    from r2p_harness import divergence, firewall, validate
    if len(nulls) != 2:
        raise ValueError(f"gate-report takes two --null attempts, the rasterized and the path_traced same-stream nulls; detected {len(nulls)}")
    knobs = gate_knobs()
    roots = dict(zip(REPORT_ROLES, [Path(treatment), Path(shadow), Path(default), *[Path(path) for path in nulls]]))
    loaded, digests = {}, {}
    for role, root in roots.items():
        inputs = validate.AttemptInputs(root)
        if inputs.plan is None:
            raise ValueError(f"gate-report: {role} attempt {root} holds no plan.json")
        report_path = inputs.exports / validate.REPORT_FILE
        if not report_path.is_file() or json.loads(report_path.read_text(encoding="utf-8")).get("overall") != validate.OVERALL_PASS:
            raise ValueError(f"gate-report: {role} attempt {root} has no passing {report_path.name}; validate it after its perception recompute first")
        loaded[role] = inputs
        digests[role] = {"plan_sha256": export.sha256_file(inputs.plan_path), "validation_sha256": export.sha256_file(report_path), "frame_records_sha256": export.sha256_file(inputs.table_path("frame_records"))}
    plans = {role: inputs.plan for role, inputs in loaded.items()}
    if len({plan["scenario_digest"] for plan in plans.values()}) != 1 or len({tuple(pair["pair_id"] for pair in plan["pairs"]) for plan in plans.values()}) != 1:
        raise ValueError(f"gate-report: the attempts differ in scenario digest {[plan['scenario_digest'] for plan in plans.values()]} or pair ids; the five attempts fly one scenario and its seeds, and since R2P_CONFIG_SET enters the digest, all five carry the same {base.STOP_DIMENSION_KEY} edit or none")
    if firewall.gated(plans["default"]) or not all(firewall.gated(plans[role]) for role in GATED_ROLES):
        raise ValueError("gate-report: the default attempt must be ungated and the other four gated")
    gates = {role: plans[role][pairs.GATE_KEY] for role in GATED_ROLES}
    if len({gate["calibration"]["sha256"] for gate in gates.values()}) != 1:
        raise ValueError(f"gate-report: the gated attempts use calibrations {sorted({gate['calibration']['sha256'] for gate in gates.values()})}; one pilot fixes one theta")
    check_one_pilot(plans, gates)
    expected = {"treatment": (True, STREAMS_OWN), "shadow": (False, STREAMS_OWN)}
    for role, (enforce, knob) in expected.items():
        if (gates[role]["enforce"], gates[role]["streams_knob"]) != (enforce, knob):
            raise ValueError(f"gate-report: the {role} attempt has enforce={gates[role]['enforce']} streams={gates[role]['streams_knob']!r}, expected {enforce} {knob!r}")
    if sorted(gates[role]["streams_knob"] for role in ("null_1", "null_2")) != sorted(pairs.ARMS) or not all(gates[role]["enforce"] for role in ("null_1", "null_2")):
        raise ValueError(f"gate-report: the two nulls are enforced same-stream attempts covering {list(pairs.ARMS)}; detected {[(gates[role]['streams_knob'], gates[role]['enforce']) for role in ('null_1', 'null_2')]}")
    sole = sole_actor(loaded, GATED_ROLES, validate.OWN_RUN_FOUND)
    channel = sole_channel(loaded, validate.OWN_RUN_FOUND)
    ratio = knobs["R2P_GATE_BRIGHT_PT_RATIO"]
    theta = gates["treatment"]["theta"]
    flips, in_process, ledgers, rates = [], {}, {}, {}
    for role, gate in gates.items():
        inputs = loaded[role]
        counts, role_flips, role_ledgers = in_process_flips(role, inputs, gate, ratio, validate.OWN_RUN_FOUND)
        flips.extend(role_flips)
        ledgers.update(role_ledgers)
        in_process[role] = counts
        rates[role] = dwell_rates(inputs, validate.OWN_RUN_FOUND)
    action_flips = {role: {"action_flips": counts["rt_pt_action_flips"], "relabel_flips": counts["rt_pt_relabel_flips"], "decision_flips": counts["rt_pt_decision_flips"], "compared": counts["rt_pt_compared"]} for role, counts in in_process.items()}
    floor = _shadow_floor(flips, theta)
    tolerance = divergence.divergence_tolerance()
    traces = {role: [_trace_summary(firewall.pair_trace(loaded[role], pair, validate.OWN_RUN_FOUND, tolerance)) for pair in loaded[role].plan["pairs"]] for role in ("treatment", "null_1", "null_2")}
    unchanged = []
    for pair in plans["default"]["pairs"]:
        for arm in pair["arms"]:
            shadow_arm = loaded["shadow"].arms_of(next(entry for entry in loaded["shadow"].plan["pairs"] if entry["pair_id"] == pair["pair_id"]))[arm["arm"]]
            paths = [loaded["default"].telemetry_path(arm), loaded["shadow"].telemetry_path(shadow_arm)]
            shas = [None if path is None else divergence.telemetry_data_sha256(path) for path in paths]
            unchanged.append({"pair_id": pair["pair_id"], "arm": arm["arm"], "default_sha256": shas[0], "shadow_sha256": shas[1], "equal": shas[0] is not None and shas[0] == shas[1]})
    out_dir = Path(treatment) / REPORT_DIR
    flips_path = export.write_csv(out_dir / FLIPS_FILE, flips, list(flips[0]) if flips else ["role"])
    report = {
        "schema": REPORT_SCHEMA, "claim": "oracle-navigation reference with one perception-gated dwell decision", "renderer_names": dict(pairs.RENDERER_CODE_NAMES),
        "attempts": {role: {"attempt_id": inputs.plan["attempt_id"], "root": inputs.root.as_posix(), "policy": inputs.plan["policy"]["policy_id"], "mode": inputs.plan["mode"], "streams": (gates.get(role) or {}).get("streams"), "enforce": (gates.get(role) or {}).get("enforce"), "base_tree_sha256": inputs.plan[pairs.BASE_KEY]["tree_sha256"], **digests[role]} for role, inputs in loaded.items()},
        "scenario_digest": plans["treatment"]["scenario_digest"], "pair_ids": [pair["pair_id"] for pair in plans["treatment"]["pairs"]],
        "calibration_sha256": gates["treatment"]["calibration"]["sha256"], "calibration_conditions_differing": gates["treatment"]["calibration"]["conditions_differing"], "theta": theta, "bright_pt_ratio": ratio,
        "sole_actor": sole, "sole_channel": channel, "dwell_rates": rates,
        "rt_pt_action_flips": action_flips, "in_process_decision_flips": in_process, "cross_process_floor_shadow": floor, "traces": traces,
        "defaults_unchanged": {"pairs_arms": len(unchanged), "equal": sum(entry["equal"] for entry in unchanged), "rows": unchanged},
        "definitions": {
            "sole_actor": "every gated arm's telemetry equals the ungated default's same (pair_id, arm) at tolerance 0 through the row of its first step with an override (the action of step s is row s+1), and throughout when no override is set; a gate-side change after the first override is not seen by this comparison; sole_channel covers the whole flight",
            "sole_channel": "for every two arms of one pair across the five attempts (an ungated arm overriding no step of the steps it flew, which under stop_on_coverage_target end at its own episode_records end; the one scenario digest of the five attempts holds them all to the same stop edit), the telemetry is identical at tolerance 0 exactly when the two override sequences are identical, and otherwise first differs at the row after the first override difference; telemetry that differs with identical overrides, or overrides that differ with identical telemetry, refuses the report",
            "dwell_rates": "per arm label, over the gate ledger's captures with the phase of telemetry row k at capture k (step 0 has no row): INSPECT captures, dwells decided there and their fraction, dwells decided outside INSPECT, which use up max_dwell_captures, the INSPECT captures forced to proceed right after one, and control steps whose override is set (override_steps); a decision holds until the next capture whatever phase it was decided in and the wrapper overrides every row the environment inspects while an enforced dwell holds, so override_steps equals inspect_dwell_override_steps (steps of dwells decided in INSPECT) plus carried_override_steps (steps of the carried_dwells, dwells decided outside INSPECT that overrode at least one INSPECT row before the next capture) plus override_steps_unlinked, which F5's linkage of every override to the capture in force keeps at 0; inspect_dwell_fraction counts INSPECT decisions only",
            "rt_pt_action_flip": "at one capture of one arm, one image's decision is dwell and the other's proceed or proceed_forced at the same frozen state (same streak); the only difference between the two renderers' decisions that can change a command, and only where the gate is enforced on a row the environment inspects; counted only where both images were scored (rt_pt_compared); rt_pt_action_flips is the headline",
            "rt_pt_decision_flip": "at one capture of one arm, the decision labels of the RealTimePathTracing image and of the PathTracing image at the same frozen state differ (same streak); it also counts proceed against proceed_forced (rt_pt_relabel_flips), which share the acting streak and change no command; counted only where both images were scored (rt_pt_compared)",
            "cross_process_floor_shadow": "in the shadow attempt both arms fly one state; a flip is a capture where one renderer's fraction-at-or-above-theta indicator differs between the arms, counted only where both arms scored that renderer (rt_rt_compared, pt_pt_compared)",
            "bright_pt": f"PathTracing mean intensity above {ratio} times the RealTimePathTracing mean of the same capture (D6), a confound of the flips whose cause is not established: under capture.pt_wait frames it was hypothesised to be a frame saved before its samples converged, which no run has shown, and under converged it persists at recorded convergence (progression equal to totalSpp)",
            "attribution": "process_noise whenever both arms act on the same stream, keeping the walk below and its note when it stopped; otherwise renderer, process_noise, mixed or unattributed, read at the capture in force at the first override difference (k_o) or, when the arms' dwell streaks differ there, at the latest earlier capture of that episode with equal streaks (method streak_carried, root_capture, carried_through) provided both acting fractions lie on the same side of theta at every capture after it up to and including the capture in force; unattributed, with a note, when a k_o policy row is missing, the arms hold different captures at k_o or none, the capture in force is missing from one arm's ledger, the decisions in force agree, a capture on the way is missing or differs in both streak and fraction side, no capture of the episode holds equal streaks, the decisions at the labelled capture agree, the telemetry already differs at or before it or a counterfactual is missing there; k_d, the first decision difference, is descriptive; never a pass or fail condition",
        },
        "caveats": list(CAVEATS), "flips_file": FLIPS_FILE, "flips_sha256": export.sha256_file(flips_path),
    }
    report_path = export.atomic_write_json(out_dir / REPORT_FILE, report)
    export.atomic_write_json(out_dir / SIDECAR_FILE, {"schema": REPORT_SCHEMA, "inputs": digests, "ledgers": ledgers, "calibration": gates["treatment"]["calibration"], "outputs": {REPORT_FILE: export.sha256_file(report_path), FLIPS_FILE: export.sha256_file(flips_path)}})
    print(f"gate-report done out={out_dir} rt_pt_action_flips={ {role: str(entry['action_flips']) + '/' + str(entry['decision_flips']) for role, entry in action_flips.items()} } (action/decision flips) captures={ {role: counts['captures'] for role, counts in in_process.items()} } rt_pt_flips={ {role: counts['rt_pt_decision_flips'] for role, counts in in_process.items()} } shadow_floor={floor} sole_actor_arms={sole['arms']} sole_channel_comparisons={channel['comparisons']} sole_channel_identical_overrides={channel['identical_override_sequences']} sole_channel_violations={channel['violations']} dwell_fractions={ {role: {arm: rate['inspect_dwell_fraction'] for arm, rate in by_arm.items()} for role, by_arm in rates.items()} } defaults_equal={report['defaults_unchanged']['equal']}/{len(unchanged)}", flush=True)
    return report_path


def _shadow_floor(flips: list[dict], theta: float) -> dict:
    """We count the shadow attempt's same-renderer threshold flips across its two arms, which fly one state, and how many captures each renderer could be compared at."""
    rasterized, path_traced = pairs.ARMS
    rows = {(row["pair_id"], row["arm"], row["episode_id"], row["control_step"]): row for row in flips if row["role"] == "shadow"}
    out = {"captures": 0, "rt_rt_compared": 0, "rt_rt_threshold_flips": 0, "pt_pt_compared": 0, "pt_pt_threshold_flips": 0}
    for (pair_id, arm, episode, step), row in rows.items():
        other = rows.get((pair_id, path_traced, episode, step))
        if arm != rasterized or other is None:
            continue
        values = {}
        for entry in (row, other):
            own = SECTION_LABELS[entry["acting_stream"]]
            values[entry["arm"]] = {own: entry["acting_fraction"], next(label for label in pairs.ARMS if label != own): entry["counterfactual_fraction"]}
        out["captures"] += 1
        for label, prefix in ((rasterized, "rt_rt"), (path_traced, "pt_pt")):
            first, second = values[rasterized].get(label), values[path_traced].get(label)
            if first is None or second is None:
                continue
            out[f"{prefix}_compared"] += 1
            out[f"{prefix}_threshold_flips"] += int((first >= theta) != (second >= theta))
    return out


def _trace_summary(trace: dict) -> dict:
    """We keep the reportable fields of one pair's causal trace."""
    k_d, k_o, first = trace["k_d"], trace["k_o"], trace["first_divergence"]
    return {"pair_id": trace["pair_id"], "k_d": None if k_d is None else {key: k_d[key] for key in ("episode_id", "control_step", "decisions", "target_fraction", "acting_image_sha256", "theta")}, "k_o": None if k_o is None else {"episode_id": k_o["episode_id"], "step": k_o["step"]}, "capture_in_force_at_k_o": trace.get("k_o_capture"), "attribution": trace["attribution"], "first_divergence": first, "first_divergence_at_tolerance": trace.get("first_divergence_at_tolerance"), "tolerance": trace.get("tolerance"), "decisions_differ": trace.get("decisions_differ"), "decisions_differ_at_one_state": trace.get("decisions_differ_at_one_state"), "override_steps_differ": trace.get("override_steps_differ"), "notes": trace.get("notes", []), "problems": trace["problems"]}
