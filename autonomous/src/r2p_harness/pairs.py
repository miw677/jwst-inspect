"""We turn the scenario knobs into a plan of pairs and arms with seeds derived under the base's seed range, record the base the plan was validated against, and write and read that plan."""

from __future__ import annotations

import copy
import datetime
import getpass
import hashlib
import json
import os
import re
import secrets
from pathlib import Path

from r2p_harness import base, knobs, schema, streams
from r2p_harness.knobs import knob_bool, knob_int, knob_str

# README section 1 names this version in its title; the refusal messages name it so they never outlive the version they describe
HARNESS_VERSION = "1.5"
POLICIES = {
    "scripted": {"policy_kind": "scripted", "consumes_images": False},
    "bc": {"policy_kind": "learned", "consumes_images": False},
    "ppo": {"policy_kind": "learned", "consumes_images": False},
    # version 1.4: the unchanged Scripted law on truth navigation with one dwell decision gated by the frozen Group 2 segmenter on the arm's own image (G interface/group2/perception_gate.py); its base controller is scripted, so its pair ids and seeds equal an ungated scripted plan's
    "scripted_gated_dwell": {"policy_kind": "oracle_navigation_perception_gated", "consumes_images": True, "base_controller": "scripted", "navigation_source": "truth", "track": "oracle reference (project_alignment.md:1953)"},
    "ppo_nbv": {"policy_kind": "learned", "consumes_images": False},
}
# change plan B15 and section 13, kept through version 1.4: on the in-tree base _create_group2_capture returns no capture for a bc flight (N interface/isaac/isaac_simulation_adapter.py:530-531 / G interface/isaac/isaac_simulation_adapter.py:603-604), so its arms would archive no frame pairs, and ppo has no verified run; the harness plans Scripted and the gated Scripted dwell only
# G3-07: ppo_nbv is the PPO viewpoint chooser, a state-only learned NBV choice that Scripted flies; the base captures its flights as it captures Scripted ones (only bc is excluded, interface/isaac/isaac_simulation_adapter.py _create_group2_capture), so its arms archive frame pairs and it is planned beside Scripted
SUPPORTED_POLICIES = ("scripted", "scripted_gated_dwell", "ppo_nbv")
ARMS = ("rasterized", "path_traced")
# README section 5: the renderer tokens frame.json records beside the protocol labels, a base fact held in base.RENDERERS
RENDERER_CODE_NAMES = base.RENDERER_CODE_NAMES
MODES = ("replay", "closed_loop_null", "closed_loop")
# the top-level plan keys holding a gated policy's gate block and its digest, kept out of the settings so the scenario digest, the pair ids and R2P_CONTROLLER equal an ungated plan's
GATE_KEY = "gate"
GATE_BLOCK_DIGEST_KEY = "gate_block_sha256"
# the scenario key holding the R2P_CONFIG_SET edits as [field, value] pairs in argv order, present only when non-empty so default scenarios keep their digests
CONFIG_SET_KEY = "config_set"
# the scenario key holding R2P_SEED_MAX, present only when it differs from SEED_MAX_DEFAULT so default scenarios keep their digests and pair ids while a changed seed ceiling, which changes every seed, gets new ones
SEED_MAX_KEY = "seed_max"
# the scenario key and the top-level plan key holding R2P_SEED_MIN, present only when it differs from SEED_MIN_DEFAULT, so default scenarios and plans keep their digests, pair ids, seeds and keys while a raised floor, which changes every seed, gets new ones (D-jwei-076)
SEED_MIN_KEY = "seed_min"
# the top-level plan key holding the seed registry check of seed_registry.exclusion_block, present only when R2P_SEED_EXCLUDE_FILE is set (D-jwei-083)
SEED_EXCLUSION_KEY = "seed_exclusion"
BASE_KEY = "base"
DRY_VALIDATION_KEY = "dry_validation"
# the base block key holding the planned survey pin and condition flags, which build_plan derives from the scenario settings and the capability keys base_block records from the probe profile
CONDITIONS_KEY = "conditions"
CAPABILITY_KEYS = ("survey_mode_offered", "survey_mode_base_default", "condition_flags_offered", "dimension_defaults")
# the base block key holding the planned value of every run-config dimension of base.CONFIG_DIMENSIONS, which build_plan derives from the R2P_CONFIG_SET edits and the base defaults the probe read
DIMENSIONS_KEY = "dimensions"
# the scenario key holding R2P_SURVEY_MODE, present only when it leaves the inherent directional navigation
SURVEY_MODE_KEY = base.SURVEY_MODE_FIELD
# sha256 of the canonical base block, so a hand edit of any recorded base fact is refused at load
BASE_BLOCK_DIGEST_KEY = "base_block_sha256"
# the seed range both bases reported when v1.1 was planned; build_plan refuses a value above the range the probe discovers
SEED_MAX_DEFAULT = 2147483647
# the floor of the r2p-seeds-v2 derivation, under which seeds keep the values they had before the floor existed
SEED_MIN_DEFAULT = 0
# the per-arm verdict keys of the validate probe we keep in the plan; the resolved config is kept once, seed tokenized, for the whole plan
ARM_VERDICT_KEYS = ("ok", "stage", "seed", "config_sha256", "argv_sha256", "device_parsed", "device_effective", "device_resolver", "factory_root_arg", "missing_fields")
NORMALIZED_DIGEST_KEY = "normalized_config_sha256"
CONFIG_KEY = "config"
SEED_TOKEN = "<seed>"
_SEED_FIELD = "seed"
_CONFIG_SET_SEPARATOR = ";"
_CONFIG_SET_ASSIGN = "="
_CONFIG_FIELD = re.compile(r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")
# settings the base rewrites after the flags, so we refuse an edit of their path but never compare their value: both bases resolve the checkpoint through the policy module
PATH_ONLY_SETTINGS = ("checkpoint",)
_POSITIVE_SETTINGS = ("episodes", "max_steps", "display_speed", "capture_every", "resolution_w", "resolution_h", "pt_spp", "keep_episodes")
_NON_NEGATIVE_SETTINGS = ("save_mode", "abort_every", "abort_trigger_step")
_ATTEMPT_PREFIX = "r2p_"
_ATTEMPT_HEX_BYTES = 4
_TMP_HEX_BYTES = 6
_REFUSED_PREFIXES = ("/data/shared",)
_GROUP_ROOT_PARENT = "/data/groups"
_RECORDS_COMPONENT = "records"
_TEAM_RUNS_ROOT = "/data/groups/autonomous/runs"
_SCRATCH_PARENT = "/data/scratch"
# the second private scratch area on its own drive (slurm_policy.md section 21, since 2026-10-28), where a large attempt set goes when /data/scratch is full (D-jwei-095)
_SCRATCH2_PARENT = "/data/scratch2"
_PROJECT_SEED_KNOB = "JWST_PROJECT_SEED"
_PROJECT_SEED_DEFAULT = 50
_SEED_MAX_KNOB = "R2P_SEED_MAX"
_SEED_MIN_KNOB = "R2P_SEED_MIN"
_CONFIG_SET_KNOB = "R2P_CONFIG_SET"
_DEVICE_KNOB = "R2P_DEVICE"


def parse_config_set(text: str) -> list[list]:
    """We parse R2P_CONFIG_SET text, FIELD=JSON_VALUE edits separated by ';', into [field, value] pairs in order, refusing a malformed edit, two edits of overlapping paths or a field the harness pins itself."""
    edits: list[list] = []
    source = text or ""
    decoder = json.JSONDecoder()
    position = 0
    # a value is decoded as JSON before the separator is looked for, so a ';' inside a JSON string stays part of the value
    while source[position:].strip():
        assign = source.find(_CONFIG_SET_ASSIGN, position)
        separator = source.find(_CONFIG_SET_SEPARATOR, position)
        if assign < 0 or (0 <= separator < assign):
            end = len(source) if separator < 0 else separator
            raise ValueError(f"{_CONFIG_SET_KNOB} edit {source[position:end].strip()!r} at character {position} has no '{_CONFIG_SET_ASSIGN}'; expected FIELD=JSON_VALUE edits separated by '{_CONFIG_SET_SEPARATOR}', detected {source!r}")
        field = source[position:assign].strip()
        if not _CONFIG_FIELD.match(field):
            raise ValueError(f"{_CONFIG_SET_KNOB} field {field!r} is not a dotted name of letters, digits and underscores; detected {source!r}")
        start = assign + 1
        while start < len(source) and source[start].isspace():
            start += 1
        try:
            value, end = decoder.raw_decode(source, start)
        except ValueError as exc:
            raise ValueError(f"{_CONFIG_SET_KNOB} edit {field!r}: value at character {start} is not JSON ({exc}); strings need double quotes, for example {field}=\"text\"") from exc
        rest = end
        while rest < len(source) and source[rest].isspace():
            rest += 1
        if rest < len(source) and source[rest] != _CONFIG_SET_SEPARATOR:
            raise ValueError(f"{_CONFIG_SET_KNOB} edit {field!r}: unexpected text {source[rest:rest + 20]!r} after the JSON value; separate edits with '{_CONFIG_SET_SEPARATOR}'")
        edits.append([field, value])
        position = rest + 1 if rest < len(source) else rest
        if rest < len(source) and not source[position:].strip():
            raise ValueError(f"{_CONFIG_SET_KNOB} ends with an empty edit after '{_CONFIG_SET_SEPARATOR}'; detected {source!r}")
    fields = [field for field, _value in edits]
    for index, field in enumerate(fields):
        # the base applies edits in order, so a later edit of the same path, a parent or a child replaces or rewrites the earlier one
        overlapping = [(later, other) for later, other in enumerate(fields) if later > index and _overlaps(field, other)]
        if overlapping:
            later, other = overlapping[0]
            raise ValueError(f"{_CONFIG_SET_KNOB} edits {field!r} (edit {index + 1}) and {other!r} (edit {later + 1}) write overlapping config paths; the base applies edits in order, so the later one replaces or rewrites the earlier; give each path one edit, detected {source!r}")
    for field in fields:
        clash = [pin for pin in base.PINNED_CONFIG_FIELDS if _overlaps(field, pin)]
        if clash:
            raise ValueError(f"{_CONFIG_SET_KNOB} field {field!r} would override the harness pins on {clash} (base.PINNED_CONFIG_FIELDS {list(base.PINNED_CONFIG_FIELDS)}: the --set pins {list(base.HARNESS_SET_PINS)} and the fields of the optional pin flags {base.OPTIONAL_PIN_FIELDS}), which every arm passes before the edits and the base would let the later --set undo")
    return edits


def scenario_settings() -> dict:
    """We read every scenario-defining knob of README section 3 and return the dict the scenario digest covers, leaving the base's own value sets and ranges to the plan-time probe and dry validation."""
    resolution_text = knob_str("R2P_RESOLUTION", "2464 2056")
    parts = resolution_text.split()
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"R2P_RESOLUTION expects two positive integers separated by whitespace, detected {resolution_text!r}")
    settings = {
        "scene_source": knob_str("R2P_SCENE_SOURCE", "group1"),
        "group1_scene_mode": knob_str("R2P_GROUP1_SCENE_MODE", "jwst"),
        "controller": knob_str("R2P_CONTROLLER", "scripted"),
        "checkpoint": knob_str("R2P_CHECKPOINT", ""),
        "episodes": knob_int("R2P_EPISODES", 1),
        "max_steps": knob_int("R2P_MAX_STEPS", 2400),
        "abort_every": knob_int("R2P_ABORT_EVERY", 0),
        "abort_trigger_step": knob_int("R2P_ABORT_TRIGGER_STEP", 600),
        "display_speed": knob_int("R2P_DISPLAY_SPEED", 4),
        "capture_every": knob_int("R2P_CAPTURE_EVERY", 100),
        "resolution_w": int(parts[0]),
        "resolution_h": int(parts[1]),
        "pt_spp": knob_int("R2P_PT_SPP", 128),
        "save_mode": knob_int("R2P_SAVE_MODE", 3),
        "keep_episodes": knob_int("R2P_KEEP_EPISODES", 5),
        "device": _device_setting(),
    }
    config_set = parse_config_set(knob_str("R2P_CONFIG_SET", ""))
    if config_set:
        settings[CONFIG_SET_KEY] = config_set
    seed_max = knob_int("R2P_SEED_MAX", SEED_MAX_DEFAULT)
    if seed_max != SEED_MAX_DEFAULT:
        settings[SEED_MAX_KEY] = seed_max
    seed_min = knob_int("R2P_SEED_MIN", SEED_MIN_DEFAULT)
    if seed_min < 0 or seed_min > seed_max:
        raise ValueError(f"R2P_SEED_MIN={seed_min} must lie in [0, R2P_SEED_MAX={seed_max}]: seeds are drawn from [R2P_SEED_MIN, R2P_SEED_MAX]")
    if seed_min != SEED_MIN_DEFAULT:
        settings[SEED_MIN_KEY] = seed_min
    # the survey pin and the condition flags join the settings, and so the scenario digest, only when they leave the directional navigation and the neutral values, so default scenarios keep their v1 digests
    survey_mode = knob_str("R2P_SURVEY_MODE", "directional")
    if survey_mode != base.SURVEY_MODE_INHERENT:
        settings[SURVEY_MODE_KEY] = survey_mode
    for key, value in condition_knobs().items():
        if value != base.CONDITION_NEUTRAL[key]:
            settings[key] = value
    if settings["controller"] not in POLICIES:
        raise ValueError(f"R2P_CONTROLLER={settings['controller']!r} is not a known policy; known {sorted(POLICIES)}")
    _check_supported(settings["controller"], "R2P_CONTROLLER")
    for name in _POSITIVE_SETTINGS:
        if settings[name] < 1:
            raise ValueError(f"scenario setting {name}={settings[name]} must be at least 1")
    for name in _NON_NEGATIVE_SETTINGS:
        if settings[name] < 0:
            raise ValueError(f"scenario setting {name}={settings[name]} must be non-negative")
    # verify_arm counts the frame pairs of every episode, and the base evicts archives down to keep_episodes as each episode begins (O interface/group2/group2_storage.py:278 / N :281)
    if settings["episodes"] > settings["keep_episodes"]:
        raise ValueError(f"R2P_EPISODES={settings['episodes']} exceeds R2P_KEEP_EPISODES={settings['keep_episodes']}: the base retention keeps only the newest keep_episodes episode archives per arm run, so verify_arm would find fewer frame pairs than {settings['episodes']} episodes produce; raise R2P_KEEP_EPISODES within the range the base storage guard accepts or plan more pairs with fewer episodes each")
    _check_config_set_paths(settings, "scenario_settings")
    _check_config_set_survey(settings, "scenario_settings")
    non_neutral = {key: settings[key] for key in base.CONDITION_KEYS if key in settings}
    print(f"scenario_settings scene={settings['scene_source']}/{settings['group1_scene_mode']} controller={settings['controller']} episodes={settings['episodes']} keep_episodes={settings['keep_episodes']} max_steps={settings['max_steps']} capture_every={settings['capture_every']} resolution={settings['resolution_w']}x{settings['resolution_h']} pt_spp={settings['pt_spp']} save_mode={settings['save_mode']} device={settings['device']!r} config_set={settings.get(CONFIG_SET_KEY, [])} seed_max={settings.get(SEED_MAX_KEY, SEED_MAX_DEFAULT)} seed_min={settings.get(SEED_MIN_KEY, SEED_MIN_DEFAULT)} survey_mode={settings.get(SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT)} non_neutral_conditions={non_neutral}", flush=True)
    return settings


def condition_knobs() -> dict:
    """We read the operational-condition knobs, each defaulting to the base's neutral value, where an empty orbit rate or period means the flag is omitted."""
    values = {
        "observation_delay_steps": knob_int("R2P_OBSERVATION_DELAY_STEPS", 0),
        "command_delay_steps": knob_int("R2P_COMMAND_DELAY_STEPS", 0),
        "relative_motion": knob_str("R2P_RELATIVE_MOTION", "none"),
        "cw_mean_motion_radps": _optional_float("R2P_CW_MEAN_MOTION_RADPS"),
        "cw_orbit_period_s": _optional_float("R2P_CW_ORBIT_PERIOD_S"),
        "published_thrusters": knob_bool("R2P_PUBLISHED_THRUSTERS", False),
    }
    if list(values) != list(base.CONDITION_KEYS):
        raise ValueError(f"condition_knobs reads {list(values)}, detected against the base flag table keys {list(base.CONDITION_KEYS)}")
    return values


def planned_conditions(block: dict, settings: dict) -> dict:
    """We derive the survey pin and the condition flags every arm of the plan passes from the scenario SETTINGS and the capabilities the base BLOCK records, refusing a value that base cannot fly with every reason named."""
    capabilities = {key: block[key] for key in CAPABILITY_KEYS}
    values = {key: settings.get(key, neutral) for key, neutral in base.CONDITION_NEUTRAL.items()}
    record, problems = base.resolve_conditions(capabilities, settings.get(SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT), values, block["root"])
    if problems:
        raise ValueError(f"planned conditions refused on the base at {block['root']}: " + "; ".join(problems[key] for key in sorted(problems)))
    survey = record[SURVEY_MODE_KEY]
    print(f"planned_conditions survey_mode={survey['value']} route={survey['route']} base_default={survey['base_default']} passed={[key for key, entry in record['flags'].items() if entry['passed']]} omitted_not_offered={[key for key, entry in record['flags'].items() if not entry['offered']]} non_neutral={record['non_neutral']} argv={base.condition_argv(record)}", flush=True)
    return record


def recorded_dimensions_view(derived: dict, recorded, caller: str) -> dict:
    """We restrict the DERIVED dimensions record to the keys a RECORDED plan block carries, since a plan built before a dimension joined base.CONFIG_DIMENSIONS planned its inherent neutral behaviour, refusing a missing key the settings would fly at another value."""
    items = (recorded or {}).get("items") if isinstance(recorded, dict) else None
    if not isinstance(items, dict):
        return derived
    missing = [key for key in derived["items"] if key not in items]
    departing = [key for key in missing if derived["items"][key]["value"] != derived["items"][key]["neutral"]]
    if departing:
        raise ValueError(f"{caller}: the plan records no run-config dimension {departing}, yet its settings plan {[(key, derived['items'][key]['value']) for key in departing]}; plan again with this harness")
    if missing:
        print(f"recorded_dimensions_view caller={caller} plan_predates={missing} held_at_neutral={[derived['items'][key]['neutral'] for key in missing]}", flush=True)
    kept = {key: entry for key, entry in derived["items"].items() if key in items}
    return {"items": kept, "non_neutral": [key for key in derived["non_neutral"] if key in kept]}


def planned_dimensions(block: dict, settings: dict) -> dict:
    """We derive the value every arm must fly for each run-config dimension from the scenario SETTINGS and the base defaults the BLOCK records, the neutral pin unless R2P_CONFIG_SET edits that path, refusing a value that base cannot fly with every reason named."""
    record, problems = base.resolve_dimensions(block["dimension_defaults"], settings.get(CONFIG_SET_KEY, []), block["root"])
    if problems:
        raise ValueError(f"planned dimensions refused on the base at {block['root']}: " + "; ".join(f"{key}: {problems[key]}" for key in sorted(problems)))
    print(f"planned_dimensions offered={[key for key, entry in record['items'].items() if entry['offered']]} not_offered={[key for key, entry in record['items'].items() if not entry['offered']]} non_neutral={ {key: record['items'][key]['value'] for key in record['non_neutral']} }", flush=True)
    return record


def default_run_root() -> Path:
    """We resolve the attempt root parent from R2P_RUN_ROOT, defaulting to the member's private scratch."""
    return Path(knob_str("R2P_RUN_ROOT", f"{_SCRATCH_PARENT}/{getpass.getuser()}/jwst_output/r2p_harness"))


def refuse_forbidden_root(path: Path, purpose: str) -> Path:
    """We refuse PATH when it lies under the shared tree, any records tree or any group tree other than our team run folder, checking the path as given and as resolved."""
    given = Path(os.path.abspath(os.path.expanduser(str(path))))
    candidates = {given, given.resolve(strict=False)}
    group_parts = Path(_GROUP_ROOT_PARENT).parts
    runs_root = Path(_TEAM_RUNS_ROOT)
    for candidate in sorted(candidates):
        text = candidate.as_posix()
        parts = candidate.parts
        for prefix in _REFUSED_PREFIXES:
            if text == prefix or text.startswith(prefix + "/"):
                raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies under {prefix}, which is the published copy")
        if _RECORDS_COMPONENT in parts:
            raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies in a records tree")
        if parts[: len(group_parts)] == group_parts:
            if candidate == runs_root or runs_root in candidate.parents:
                continue
            team_root = Path(*parts[: len(group_parts) + 1]) if len(parts) > len(group_parts) else candidate
            raise ValueError(f"{purpose} refuses {given} (resolves to {candidate}): it lies under the published group root {team_root}; the only group tree the harness writes is {runs_root}")
    return given


def check_run_root(path: Path) -> Path:
    """We accept a run root only inside the member's private scratch, the member's second scratch area or the team run folder, after the forbidden-tree check."""
    given = refuse_forbidden_root(path, "run root")
    allowed = (Path(_SCRATCH_PARENT) / getpass.getuser(), Path(_SCRATCH2_PARENT) / getpass.getuser(), Path(_TEAM_RUNS_ROOT))
    for root in allowed:
        if given == root or root in given.parents:
            print(f"run root accepted path={given} under={root}", flush=True)
            return given
    raise ValueError(f"run root refuses {given}: allowed roots are {[r.as_posix() for r in allowed]}")


def new_attempt_id(now_utc: datetime.datetime | None = None) -> str:
    """We mint an attempt id from the UTC clock and a short random hex, used only when no attempt root is given."""
    stamp = (now_utc or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{_ATTEMPT_PREFIX}{stamp}_{secrets.token_hex(_ATTEMPT_HEX_BYTES)}"


def base_controller(policy_id: str) -> str:
    """We name the base controller a policy flies, the one R2P_CONTROLLER sets and its pair ids derive from: the policy itself unless its table entry names another."""
    return POLICIES[policy_id].get("base_controller", policy_id)


def is_gated(policy_id: str) -> bool:
    """We tell whether a policy is a perception-gated wrapper of a base controller, the only kind of image-consuming policy this harness plans."""
    entry = POLICIES.get(policy_id) or {}
    return bool(entry.get("consumes_images")) and "base_controller" in entry


def plan_mode(policy: dict, gate: dict | None = None) -> str:
    """We derive the plan mode: closed_loop_null unless the policy consumes images; for a gated policy closed_loop only when its gate is enforced on each arm's own stream, so the shadow and the same-stream nulls stay closed_loop_null."""
    if not policy["consumes_images"]:
        return "closed_loop_null"
    if gate is None:
        return "closed_loop"
    from r2p_harness import perception_gate
    return "closed_loop" if gate["enforce"] is True and gate["streams_knob"] == perception_gate.STREAMS_OWN else "closed_loop_null"


def arm_root_for(attempt_root: Path, pair_id: str, arm: str) -> str:
    """We derive the arm root of README section 4 from the attempt root, the pair id and the arm label."""
    return (Path(attempt_root) / "pairs" / pair_id / arm).as_posix()


def base_block(root, tree: dict, profile: dict, storage: dict, git: dict, profile_file: str) -> dict:
    """We compose the plan's base block, without its dry validation, from the resolved base root, its tree digest, its profile and storage probe documents and its git record, refusing documents that describe another base."""
    if not isinstance(root, base.BaseRoot):
        raise ValueError(f"base_block expects a base.BaseRoot from base.resolve_base_root, detected {type(root).__name__}")
    resolved = root.path.resolve()
    for label, doc, key in (("tree digest", tree, "root"), ("profile", profile, "base_root"), ("storage probe", storage, "base_root")):
        if not isinstance(doc, dict) or not doc.get(key):
            raise ValueError(f"base_block: the {label} document carries no {key!r}; expected the output of base.tree_digest or base.run_probe for {root.path}")
        if Path(str(doc[key])).resolve() != resolved:
            raise ValueError(f"base_block: the {label} describes base root {doc[key]}, detected against the resolved base root {root.path} (resolves to {resolved}); probe the base the plan resolves")
    if not isinstance(git, dict) or not git:
        raise ValueError(f"base_block expects a non-empty git record of the base, detected {git!r}")
    if not isinstance(profile_file, str) or not profile_file or Path(profile_file).name != profile_file:
        raise ValueError(f"base_block expects the profile file name inside the attempt root, detected {profile_file!r}")
    interpreter = (profile.get("probe_run") or {}).get("interpreter")
    if not interpreter:
        raise ValueError(f"base_block: the profile of {root.path} carries no probe_run.interpreter; pass the document base.run_probe returned")
    block = {
        "contract_version": base.BASE_CONTRACT_VERSION,
        "root": root.path.as_posix(),
        "root_source": root.source,
        "tree_sha256": tree["sha256"],
        "tree_files": tree["files"],
        "git": copy.deepcopy(git),
        "interpreter": str(interpreter),
        "profile_file": profile_file,
        "profile_digest": base.profile_digest(profile),
        "seed_range": base.seed_range(profile),
        "session_close_supported": profile.get("session_close_supported") is True,
        "storage_dir_name": base.storage_choice(storage),
        # JSON object keys are strings, so the save modes are stored as strings and the block digests the same after a round trip
        "save_intervals": {str(mode): interval for mode, interval in sorted(base.save_intervals(profile).items())},
        "optional_pins": base.optional_pins(profile),
        **base.condition_capabilities(profile),
    }
    print(f"base_block root={block['root']} source={block['root_source']} tree_sha256={block['tree_sha256'][:16]} tree_files={block['tree_files']} profile_digest={block['profile_digest'][:16]} seed_range={block['seed_range']} session_close_supported={block['session_close_supported']} storage_dir_name={block['storage_dir_name']} optional_pins={block['optional_pins']} survey_mode_offered={block['survey_mode_offered']} survey_mode_base_default={block['survey_mode_base_default']} condition_flags_offered={block['condition_flags_offered']} interpreter={block['interpreter']}", flush=True)
    return block


def build_plan(scenario_id: str, pairs: int, policy_id: str, attempt_root: Path | None, knob_snapshot: dict, base_block: dict, gate_inputs: dict | None = None) -> dict:
    """We build the draft plan for PAIRS pairs of POLICY_ID under ATTEMPT_ROOT with seeds derived in [R2P_SEED_MIN, R2P_SEED_MAX], checked against the seed registry R2P_SEED_EXCLUDE_FILE names when set, and the draft base block recorded, plus the gate block of a gated policy from GATE_INPUTS (the probed tree and profile); attach_dry_validation completes it once the base has judged its arm argvs."""
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError(f"build_plan expects a non-empty scenario_id, detected {scenario_id!r}")
    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < 1:
        raise ValueError(f"build_plan expects pairs >= 1, detected {pairs!r}")
    if policy_id not in POLICIES:
        raise ValueError(f"build_plan refuses policy_id={policy_id!r}; known policies {sorted(POLICIES)}")
    if not isinstance(knob_snapshot, dict):
        raise ValueError(f"build_plan expects a dict knob_snapshot, detected {type(knob_snapshot).__name__}")
    # a JSON round trip turns tuples into lists and keys into strings, so the digest taken here is the one load_plan recomputes
    block = _check_base_block(_json_copy(base_block, "build_plan base_block"), "build_plan", require_dry=False)
    if DRY_VALIDATION_KEY in block:
        raise ValueError(f"build_plan takes the draft base block without {DRY_VALIDATION_KEY}: the dry validation judges this plan's own arm argvs, so attach_dry_validation adds it after the build")
    if CONDITIONS_KEY in block or DIMENSIONS_KEY in block:
        raise ValueError(f"build_plan takes the base block without {CONDITIONS_KEY} and {DIMENSIONS_KEY}: the planned survey pin, condition flags and run-config dimensions follow from this plan's scenario settings, so build_plan derives them")
    policy = {"policy_id": policy_id, **POLICIES[policy_id]}
    gated = is_gated(policy_id)
    if not gated and plan_mode(policy) == "closed_loop":
        print(f"build_plan refuses mode=closed_loop policy_id={policy_id}: harness version {HARNESS_VERSION} has a perception-action path only for the gated policies {[name for name in POLICIES if is_gated(name)]}; the harness launches identically configured arms otherwise (README section 1)", flush=True)
        raise ValueError(f"mode 'closed_loop' refused in harness version {HARNESS_VERSION} for policy {policy_id!r}; only closed_loop_null (plus derived replay) is supported for a policy that is not a gated base controller")
    _check_supported(policy_id, "build_plan policy_id")
    settings = scenario_settings()
    if settings["controller"] != base_controller(policy_id):
        raise ValueError(f"policy_id={policy_id!r} (argument) flies base controller {base_controller(policy_id)!r}, which disagrees with R2P_CONTROLLER={settings['controller']!r} (knob); set R2P_CONTROLLER to the policy's base controller")
    project_seed = knob_int(_PROJECT_SEED_KNOB, _PROJECT_SEED_DEFAULT)
    seed_max = settings.get(SEED_MAX_KEY, SEED_MAX_DEFAULT)
    seed_min = settings.get(SEED_MIN_KEY, SEED_MIN_DEFAULT)
    _check_seed_max(seed_max, block["seed_range"], block["root"], "build_plan", seed_min)
    block[CONDITIONS_KEY] = planned_conditions(block, settings)
    block[DIMENSIONS_KEY] = planned_dimensions(block, settings)
    modulus = streams.seed_modulus(seed_max, settings["episodes"], seed_min)
    if attempt_root is None:
        run_root = check_run_root(default_run_root())
        attempt_id = new_attempt_id()
        root = run_root / attempt_id
    else:
        root = check_run_root(Path(attempt_root))
        attempt_id = root.name
    digest = streams.scenario_digest(settings)
    print(f"build_plan scenario_id={scenario_id} scenario_digest={digest} policy={policy_id} base_controller={base_controller(policy_id)} pairs={pairs} project_seed={project_seed} seed_min={seed_min} seed_max={seed_max} seed_range={block['seed_range']} modulus={modulus} base_root={block['root']} attempt_root={root}", flush=True)
    plan_pairs = []
    for pair_index in range(pairs):
        # the pair id names the base controller, so the gated, shadow, null and ungated plans of one scenario fly the same seeds
        pid = streams.pair_id(digest, base_controller(policy_id), pair_index)
        seeds = streams.substream_seeds(project_seed, pid, modulus, seed_min)
        per_episode = streams.episode_seeds(seeds["initial_conditions"], settings["episodes"], seed_max)
        records = streams.seed_records(project_seed, pid, settings["abort_every"], settings["abort_trigger_step"], modulus, seed_min)
        arms = []
        for arm in ARMS:
            arms.append({
                "arm": arm,
                "renderer_code_name": RENDERER_CODE_NAMES[arm],
                "run_id": f"{pid}_{arm}",
                "arm_root": arm_root_for(root, pid, arm),
            })
        plan_pairs.append({
            "pair_id": pid,
            "pair_index": pair_index,
            "launcher_seed": seeds["initial_conditions"],
            "seeds": seeds,
            "seed_records": records,
            "arms": arms,
        })
        print(f"build_plan pair {pair_index + 1}/{pairs} pair_id={pid} launcher_seed={seeds['initial_conditions']} episode_seeds={per_episode[0]}..{per_episode[-1]} arms={[a['run_id'] for a in arms]}", flush=True)
    from r2p_harness import seed_registry
    exclusion = seed_registry.exclusion_block(plan_pairs, settings["episodes"], seed_max)
    gate = None
    if gated:
        from r2p_harness import perception_gate
        gate = perception_gate.build_gate_block(policy_id, settings, plan_pairs, seed_max, gate_inputs)
    mode = plan_mode(policy, gate)
    print(f"build_plan mode={mode} gated={gated} gate_streams={None if gate is None else gate['streams']} gate_enforce={None if gate is None else gate['enforce']}", flush=True)
    plan = {
        "attempt_id": attempt_id,
        "attempt_root": root.as_posix(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenario_id": scenario_id,
        "scenario_digest": digest,
        "policy": policy,
        "mode": mode,
        "derivation_version": streams.DERIVATION_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "project_seed": project_seed,
        "seed_max": seed_max,
        "settings": settings,
        "knob_snapshot": knob_snapshot,
        BASE_KEY: block,
        BASE_BLOCK_DIGEST_KEY: base_block_digest(block),
        "pairs": plan_pairs,
    }
    if gate is not None:
        plan[GATE_KEY] = gate
        plan[GATE_BLOCK_DIGEST_KEY] = _digest(gate)
    # both keys are written only when their knob leaves the default, so a default plan keeps every key and value it had before they existed
    if seed_min != SEED_MIN_DEFAULT:
        plan[SEED_MIN_KEY] = seed_min
    if exclusion is not None:
        plan[SEED_EXCLUSION_KEY] = exclusion
    _check_draft(plan, "build_plan")
    print(f"build_plan done attempt_id={attempt_id} pairs={len(plan_pairs)} arms={len(plan_pairs) * len(ARMS)} draft=true awaiting={DRY_VALIDATION_KEY} base_block_sha256={plan[BASE_BLOCK_DIGEST_KEY][:16]}", flush=True)
    return plan


def dry_validation_block(plan: dict, result: dict) -> dict:
    """We turn the base validator's verdicts on every planned arm argv, keyed by run id, into the plan's dry validation, refusing a refused argv, a seed other than the launcher seed, capture turned off or arms whose resolved configs differ beyond the seed."""
    verdicts = (result or {}).get("results")
    if not isinstance(verdicts, dict):
        raise ValueError(f"dry_validation_block expects the document of base.run_probe(root, 'validate', ...) with a results mapping, detected keys {sorted(result) if isinstance(result, dict) else type(result).__name__}")
    judged = Path(str(result.get("base_root") or "")).resolve() if result.get("base_root") else None
    planned_root = Path(plan[BASE_KEY]["root"]).resolve()
    if judged != planned_root:
        raise ValueError(f"dry validation was run by the base at {result.get('base_root')!r}, detected against the planned base root {plan[BASE_KEY]['root']}; validate with the base the plan recorded")
    planned = _planned_arms(plan)
    missing = sorted(set(planned) - set(verdicts))
    extra = sorted(set(verdicts) - set(planned))
    if missing or extra:
        raise ValueError(f"dry validation of plan {plan.get('attempt_id')!r} judged run ids {sorted(verdicts)}, expected exactly the planned {sorted(planned)}: missing {missing}, extra {extra}")
    seed_path = base.MANIFEST_FIELDS[_SEED_FIELD][1:]
    arms, normalized, fields = {}, {}, {}
    for run_id in sorted(planned):
        verdict = verdicts[run_id]
        if verdict.get("ok") is not True:
            raise ValueError(f"the base refused the argv of {run_id} at stage {verdict.get('stage')!r} ({verdict.get('error_type')}): {verdict.get('error')}")
        expected_seed = planned[run_id]
        if verdict.get(_SEED_FIELD) != expected_seed:
            raise ValueError(f"the base resolved seed {verdict.get(_SEED_FIELD)!r} for {run_id}, detected against the planned launcher seed {expected_seed}; an edit or flag overrides the derived seed")
        if verdict.get("capture_enabled") is not True:
            raise ValueError(f"the base resolves capture_enabled={verdict.get('capture_enabled')!r} stream={verdict.get('stream')!r} for {run_id}, expected capture enabled: the arm would archive no frame pairs, so choose an R2P_LAUNCH_MODE whose validation enables capture")
        planned_device = plan["settings"].get("device")
        if planned_device and verdict.get("device_effective") is not None and verdict.get("device_effective") != planned_device:
            raise ValueError(f"the base resolves the physics device {verdict.get('device_effective')!r} (parsed {verdict.get('device_parsed')!r}, resolver {verdict.get('device_resolver')!r}) for {run_id}, detected against the planned R2P_DEVICE={planned_device!r}; verify_arm would reject the arm after its flight, so set R2P_DEVICE to the device the base flies or leave it empty to follow the base")
        for flag, (field, pinned) in base.OPTIONAL_PIN_FIELDS.items():
            if flag in plan[BASE_KEY]["optional_pins"] and verdict.get(field) != pinned:
                raise ValueError(f"the base resolves {field}={verdict.get(field)!r} for {run_id}, detected against {pinned!r}, the value the plan pins with {flag}; an edit or flag undoes a harness pin")
        _check_verdict_conditions(plan, verdict, run_id)
        config = verdict.get(CONFIG_KEY)
        if not isinstance(config, dict):
            raise ValueError(f"the verdict for {run_id} carries no resolved config dict, detected {type(config).__name__}")
        resolved_dimensions = _check_verdict_dimensions(plan, config, run_id)
        normalized[run_id] = _set_path(config, seed_path, SEED_TOKEN)
        fields[run_id] = {name: verdict.get(name) for name in base.CONFIG_FIELDS if name != _SEED_FIELD}
        fields[run_id][CONDITIONS_KEY] = copy.deepcopy(verdict.get(CONDITIONS_KEY))
        fields[run_id][DIMENSIONS_KEY] = resolved_dimensions
        arms[run_id] = {key: copy.deepcopy(verdict.get(key)) for key in ARM_VERDICT_KEYS}
        arms[run_id][NORMALIZED_DIGEST_KEY] = _digest(normalized[run_id])
    first = sorted(planned)[0]
    _check_flag_fields(normalized[first], plan["settings"], f"dry validation of {first}")
    for run_id in sorted(planned):
        differing = sorted(name for name in fields[first] if fields[run_id][name] != fields[first][name])
        if differing:
            raise ValueError(f"the base resolves {run_id} differently from {first} on {differing}: detected {[fields[run_id][name] for name in differing]} against {[fields[first][name] for name in differing]}; every arm of a plan flies one configuration")
        if arms[run_id][NORMALIZED_DIGEST_KEY] != arms[first][NORMALIZED_DIGEST_KEY]:
            keys = sorted(_differing_keys(normalized[run_id], normalized[first]))
            raise ValueError(f"the resolved config of {run_id} differs from {first} beyond the seed at {keys[:10]}; every arm of a plan flies one configuration")
    block = {**copy.deepcopy(fields[first]), "config_sha256": arms[first][NORMALIZED_DIGEST_KEY], CONFIG_KEY: normalized[first], "arms": arms}
    print(f"dry_validation_block attempt_id={plan.get('attempt_id')} arms={len(arms)} config_schema={block.get('config_schema')} stream={block.get('stream')} capture_enabled={block.get('capture_enabled')} survey_mode={block.get('survey_mode')} continuous={block.get('continuous')} u2_handoff={block.get('u2_handoff')} factory_root_effective={block.get('factory_root_effective')} conditions_parsed={(block.get(CONDITIONS_KEY) or {}).get('parsed')} conditions_mission={(block.get(CONDITIONS_KEY) or {}).get('mission')} dimensions={block.get(DIMENSIONS_KEY)} config_sha256={block['config_sha256'][:16]}", flush=True)
    return block


def _check_verdict_conditions(plan: dict, verdict: dict, run_id: str) -> None:
    """We refuse a validator verdict whose resolved survey mode, parsed condition flags or composed mission fields differ from the conditions the plan pins, naming the value the base resolved and the planned one."""
    conditions = plan[BASE_KEY].get(CONDITIONS_KEY)
    if not isinstance(conditions, dict):
        raise ValueError(f"plan {plan.get('attempt_id')!r} base block carries no {CONDITIONS_KEY}; build_plan derives the planned survey pin and condition flags, so plan again")
    survey = conditions[SURVEY_MODE_KEY]
    resolved = verdict.get(base.SURVEY_MODE_FIELD)
    if survey["route"] == base.SURVEY_ROUTE_SET and resolved != survey["value"]:
        raise ValueError(f"the base resolves {base.SURVEY_MODE_FIELD}={resolved!r} for {run_id}, detected against the planned {survey['value']!r} the arm passes as {base.SET_FLAG} {survey['edit']}; an edit or flag undoes the survey pin")
    if survey["route"] == base.SURVEY_ROUTE_INHERENT and resolved is not None:
        raise ValueError(f"the base resolves {base.SURVEY_MODE_FIELD}={resolved!r} for {run_id}, but the plan recorded its run config as offering no such field and the survey as the inherent {base.SURVEY_MODE_INHERENT!r}; the probe profile and the validator disagree, so plan again")
    found = verdict.get(CONDITIONS_KEY)
    if not isinstance(found, dict):
        raise ValueError(f"the verdict for {run_id} carries no {CONDITIONS_KEY} record from the probe's condition stage, detected {type(found).__name__}; the probe and the harness are of different versions, so plan again")
    parsed = found.get("parsed") or {}
    for key, entry in conditions["flags"].items():
        if not entry["offered"]:
            continue
        detected = parsed.get(key)
        # an offered flag the arm omits keeps the parser's own default, None for the orbit rate and period
        if detected != entry["value"]:
            raise ValueError(f"the base parsed {key}={detected!r} for {run_id} from {entry['argv'] or 'no flag'}, detected against the planned {entry['value']!r}; the arm argv does not carry the planned condition")
    mission = found.get("mission")
    if isinstance(mission, dict):
        for key, (path, rule) in base.CONDITION_MISSION_CHECKS.items():
            if rule != "equal" or path[-1] not in mission:
                continue
            if mission[path[-1]] != conditions["flags"][key]["value"]:
                raise ValueError(f"the base composes mission.{path[-1]}={mission[path[-1]]!r} for {run_id}, detected against the planned {key}={conditions['flags'][key]['value']!r}")


def _check_verdict_dimensions(plan: dict, config: dict, run_id: str) -> dict:
    """We refuse a resolved config whose run-config dimensions differ from the plan's pins, the neutral value or the member's R2P_CONFIG_SET edit, and return the resolved value of every dimension, None where the base offers none."""
    dimensions = plan[BASE_KEY].get(DIMENSIONS_KEY)
    if not isinstance(dimensions, dict):
        raise ValueError(f"plan {plan.get('attempt_id')!r} base block carries no {DIMENSIONS_KEY}; build_plan derives the planned run-config dimensions, so plan again")
    resolved, departures = {}, []
    for key, entry in dimensions["items"].items():
        present, value = base.dimension_value(config, entry["path"])
        resolved[key] = value
        if not present:
            if entry["offered"]:
                departures.append(f"{entry['path']} absent although the base defaults offer it")
            continue
        # a bool pin must resolve to a bool, since False == 0 in Python would hide a numeric departure
        if value != entry["value"] or (isinstance(entry["value"], bool) and type(value) is not bool):
            asked = "the member's R2P_CONFIG_SET edit" if entry["source"] == base.DIMENSION_SOURCE_CONFIG_SET else "the neutral pin"
            departures.append(f"{entry['path']}={value!r} detected against {entry['value']!r}, {asked}")
    if departures:
        raise ValueError(f"the base resolves run-config dimensions for {run_id} that depart from the plan: {'; '.join(departures)}; a departure from the neutral value plans only when R2P_CONFIG_SET asks for it at that exact path, and an edit of another field the base couples to it, such as capture.semantic_gt with capture.option, must name both")
    return resolved


def attach_dry_validation(plan: dict, dry_validation: dict) -> dict:
    """We return a copy of the draft PLAN whose base block carries DRY_VALIDATION, re-checked against the planned run ids and seeds, digested and validated against the schema."""
    _check_block_digest(plan, "attach_dry_validation")
    block = plan.get(BASE_KEY) or {}
    if DRY_VALIDATION_KEY in block:
        raise ValueError(f"attach_dry_validation: plan {plan.get('attempt_id')!r} already carries a dry validation; a plan is validated once, so build it again to validate again")
    completed = copy.deepcopy(plan)
    completed[BASE_KEY][DRY_VALIDATION_KEY] = _json_copy(dry_validation, "dry_validation")
    completed[BASE_BLOCK_DIGEST_KEY] = base_block_digest(completed[BASE_KEY])
    schema.validate_document("plan", completed)
    _check_dry_validation(completed, "attach_dry_validation")
    print(f"attach_dry_validation attempt_id={completed.get('attempt_id')} arms={len(completed[BASE_KEY][DRY_VALIDATION_KEY]['arms'])} base_block_sha256={completed[BASE_BLOCK_DIGEST_KEY][:16]}", flush=True)
    return completed


def base_block_digest(block: dict) -> str:
    """We digest the base block as canonical JSON so the plan can refuse a block edited after it was built."""
    return _digest(block)


def write_plan(plan: dict, path: Path) -> Path:
    """We validate a complete PLAN and write it to PATH through a temporary file and os.replace, honoring the umask so teammates can read it, never under a forbidden tree."""
    target = refuse_forbidden_root(Path(path), "write_plan")
    block = plan.get(BASE_KEY)
    if isinstance(block, dict) and DRY_VALIDATION_KEY not in block:
        raise ValueError(f"write_plan refuses draft plan {plan.get('attempt_id')!r}: its base block has no {DRY_VALIDATION_KEY}; dry-validate the arm argvs and call attach_dry_validation first")
    schema.validate_document("plan", plan)
    _check_block_digest(plan, "write_plan")
    _check_dry_validation(plan, "write_plan")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan, indent=2, sort_keys=False) + "\n"
    tmp = target.parent / f".{target.name}.{secrets.token_hex(_TMP_HEX_BYTES)}.tmp"
    # os.open with mode 0o666 lets the process umask decide the final bits, unlike mkstemp which fixes 0o600 and would hide the plan from teammates under the team run folder.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    print(f"write_plan path={target} bytes={target.stat().st_size} mode={oct(target.stat().st_mode & 0o777)} attempt_id={plan['attempt_id']} pairs={len(plan['pairs'])} base_block_sha256={plan[BASE_BLOCK_DIGEST_KEY][:16]}", flush=True)
    return target


def load_plan(path: Path) -> dict:
    """We read a plan, validate its shape, and refuse one whose digests, ids, seeds, seed ceiling or floor, seed registry copy, base block, roots, policy or mode no longer follow from its own record."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"load_plan: no plan at {source}")
    with open(source, encoding="utf-8") as fh:
        plan = json.load(fh)
    schema.validate_document("plan", plan)
    if plan["derivation_version"] != streams.DERIVATION_VERSION:
        raise ValueError(f"load_plan {source}: derivation_version {plan['derivation_version']!r} differs from this harness {streams.DERIVATION_VERSION!r}")
    if plan["schema_version"] != schema.SCHEMA_VERSION:
        raise ValueError(f"load_plan {source}: schema_version {plan['schema_version']!r} differs from this harness {schema.SCHEMA_VERSION!r}")
    block = _check_base_block(plan[BASE_KEY], f"load_plan {source}", require_dry=True)
    _check_block_digest(plan, f"load_plan {source}")
    policy = plan["policy"]
    policy_id = policy["policy_id"]
    if policy_id not in POLICIES:
        raise ValueError(f"load_plan {source}: policy_id {policy_id!r} is not in the policy table {sorted(POLICIES)}")
    _check_supported(policy_id, f"load_plan {source}")
    expected_policy = {"policy_id": policy_id, **POLICIES[policy_id]}
    if policy != expected_policy:
        raise ValueError(f"load_plan {source}: policy recorded {policy} but the policy table gives {expected_policy}")
    settings = plan["settings"]
    if settings.get("controller") != base_controller(policy_id):
        raise ValueError(f"load_plan {source}: settings.controller {settings.get('controller')!r} disagrees with policy_id {policy_id!r}, whose base controller is {base_controller(policy_id)!r}")
    gate = _check_gate(plan, source, policy_id)
    expected_mode = plan_mode(policy, gate)
    if plan["mode"] != expected_mode:
        raise ValueError(f"load_plan {source}: mode recorded {plan['mode']!r} but the policy (consumes_images={policy['consumes_images']}) derives {expected_mode!r}")
    if expected_mode == "closed_loop" and gate is None:
        raise ValueError(f"load_plan {source}: mode {expected_mode!r} is refused in harness version {HARNESS_VERSION} for policy {policy_id!r}; only the gated policies carry a perception-action path (README section 1)")
    expected_digest = streams.scenario_digest(settings)
    if plan["scenario_digest"] != expected_digest:
        raise ValueError(f"load_plan {source}: scenario_digest recorded {plan['scenario_digest']} but settings digest to {expected_digest}")
    snapshot = plan["knob_snapshot"]
    project_seed = plan["project_seed"]
    if isinstance(project_seed, bool) or not isinstance(project_seed, int):
        raise ValueError(f"load_plan {source}: project_seed {project_seed!r} is not an int")
    snapshot_seed = _snapshot_int(snapshot, _PROJECT_SEED_KNOB, _PROJECT_SEED_DEFAULT, source)
    if snapshot_seed is not None and snapshot_seed != project_seed:
        raise ValueError(f"load_plan {source}: project_seed recorded {project_seed} but the knob snapshot resolves {_PROJECT_SEED_KNOB} to {snapshot_seed}")
    seed_max = plan["seed_max"]
    seed_min = plan_seed_min(plan, f"load_plan {source}")
    _check_seed_max(seed_max, block["seed_range"], block["root"], f"load_plan {source}", seed_min)
    snapshot_max = _snapshot_int(snapshot, _SEED_MAX_KNOB, SEED_MAX_DEFAULT, source)
    if snapshot_max is not None and snapshot_max != seed_max:
        raise ValueError(f"load_plan {source}: seed_max recorded {seed_max} but the knob snapshot resolves {_SEED_MAX_KNOB} to {snapshot_max}")
    # the scenario digest, and so every pair id, covers a seed ceiling other than the default, so the recorded ceiling must be the one the settings carry
    if settings.get(SEED_MAX_KEY) == SEED_MAX_DEFAULT:
        raise ValueError(f"load_plan {source}: settings carry {SEED_MAX_KEY}={SEED_MAX_DEFAULT}, the default, which scenario_settings leaves out so default scenarios keep their digests")
    if seed_max != settings.get(SEED_MAX_KEY, SEED_MAX_DEFAULT):
        raise ValueError(f"load_plan {source}: seed_max recorded {seed_max} but the settings the scenario digest covers give {settings.get(SEED_MAX_KEY, SEED_MAX_DEFAULT)} ({SEED_MAX_KEY} {'present' if SEED_MAX_KEY in settings else 'absent, meaning the default'})")
    # the seed floor follows the ceiling's rule: the digest covers a floor other than the default, so the recorded floor must be the one the settings carry and the snapshot resolved
    snapshot_min = _snapshot_int(snapshot, _SEED_MIN_KNOB, SEED_MIN_DEFAULT, source)
    if snapshot_min is not None and snapshot_min != seed_min:
        raise ValueError(f"load_plan {source}: seed_min recorded {seed_min} ({SEED_MIN_KEY} {'present' if SEED_MIN_KEY in plan else 'absent, meaning the default'}) but the knob snapshot resolves {_SEED_MIN_KNOB} to {snapshot_min}")
    if settings.get(SEED_MIN_KEY) == SEED_MIN_DEFAULT:
        raise ValueError(f"load_plan {source}: settings carry {SEED_MIN_KEY}={SEED_MIN_DEFAULT}, the default, which scenario_settings leaves out so default scenarios keep their digests")
    if seed_min != settings.get(SEED_MIN_KEY, SEED_MIN_DEFAULT):
        raise ValueError(f"load_plan {source}: seed_min recorded {seed_min} but the settings the scenario digest covers give {settings.get(SEED_MIN_KEY, SEED_MIN_DEFAULT)} ({SEED_MIN_KEY} {'present' if SEED_MIN_KEY in settings else 'absent, meaning the default'})")
    if isinstance(snapshot, dict) and _CONFIG_SET_KNOB in snapshot:
        snapshot_edits = parse_config_set("" if snapshot[_CONFIG_SET_KNOB] is None else str(snapshot[_CONFIG_SET_KNOB]))
        if snapshot_edits != settings.get(CONFIG_SET_KEY, []):
            raise ValueError(f"load_plan {source}: settings {CONFIG_SET_KEY} {settings.get(CONFIG_SET_KEY, [])} differ from the knob snapshot {_CONFIG_SET_KNOB}={snapshot[_CONFIG_SET_KNOB]!r}, which parses to {snapshot_edits}")
    _check_config_set_paths(settings, f"load_plan {source}")
    _check_config_set_survey(settings, f"load_plan {source}")
    for key, neutral in ((SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT), *base.CONDITION_NEUTRAL.items()):
        # the digest covers a survey mode or condition only when it leaves the directional navigation or the neutral value, so a recorded default would name a scenario the digest rule never writes
        if key in settings and settings[key] == neutral:
            raise ValueError(f"load_plan {source}: settings carry {key}={neutral!r}, the default, which scenario_settings leaves out so default scenarios keep their digests")
    if isinstance(snapshot, dict) and snapshot.get("R2P_SURVEY_MODE") not in (None, "") and snapshot["R2P_SURVEY_MODE"] != settings.get(SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT):
        raise ValueError(f"load_plan {source}: settings give survey_mode {settings.get(SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT)!r} but the knob snapshot resolves R2P_SURVEY_MODE to {snapshot['R2P_SURVEY_MODE']!r}")
    for key, _flags, kind, neutral in base.CONDITION_FLAGS:
        knob_name = f"R2P_{key.upper()}"
        if not isinstance(snapshot, dict) or knob_name not in snapshot or snapshot[knob_name] is None:
            continue
        recorded = _snapshot_condition(snapshot[knob_name], kind, neutral, knob_name, source)
        if recorded != settings.get(key, neutral):
            raise ValueError(f"load_plan {source}: settings give {key} {settings.get(key, neutral)!r} but the knob snapshot resolves {knob_name} to {snapshot[knob_name]!r}, which reads as {recorded!r}")
    derived = planned_conditions(block, settings)
    if block[CONDITIONS_KEY] != derived:
        differing = sorted(_differing_keys(block[CONDITIONS_KEY], derived))
        raise ValueError(f"load_plan {source}: base block {CONDITIONS_KEY} differ from the conditions the settings and the recorded capabilities derive at {differing[:10]}; the plan was edited after it was built, so plan again")
    derived_dimensions = recorded_dimensions_view(planned_dimensions(block, settings), block[DIMENSIONS_KEY], f"load_plan {source}")
    if block[DIMENSIONS_KEY] != derived_dimensions:
        differing = sorted(_differing_keys(block[DIMENSIONS_KEY], derived_dimensions))
        raise ValueError(f"load_plan {source}: base block {DIMENSIONS_KEY} differ from the run-config dimensions the settings and the recorded base defaults derive at {differing[:10]}; the plan was edited after it was built, so plan again")
    modulus = streams.seed_modulus(seed_max, settings["episodes"], seed_min)
    root = check_run_root(Path(plan["attempt_root"]))
    if root.as_posix() != plan["attempt_root"]:
        raise ValueError(f"load_plan {source}: attempt_root {plan['attempt_root']!r} is not the normalized path {root.as_posix()!r}")
    if root.name != plan["attempt_id"]:
        raise ValueError(f"load_plan {source}: attempt_id {plan['attempt_id']!r} differs from the attempt_root name {root.name!r}")
    for position, pair in enumerate(plan["pairs"]):
        if pair["pair_index"] != position:
            raise ValueError(f"load_plan {source}: pairs[{position}] records pair_index {pair['pair_index']!r}, expected {position}; pairs are written in index order without gaps or repeats")
        expected_pid = streams.pair_id(expected_digest, base_controller(policy_id), position)
        if pair["pair_id"] != expected_pid:
            raise ValueError(f"load_plan {source}: pair_index {position} records pair_id {pair['pair_id']} but derives {expected_pid}")
        expected_seeds = streams.substream_seeds(project_seed, expected_pid, modulus, seed_min)
        if pair["seeds"] != expected_seeds:
            raise ValueError(f"load_plan {source}: pair {expected_pid} records seeds {pair['seeds']} but project_seed {project_seed} with {'' if seed_min == SEED_MIN_DEFAULT else f'seed_min {seed_min} and '}seed_max {seed_max} (modulus {modulus}) derives {expected_seeds}")
        if pair["launcher_seed"] != expected_seeds["initial_conditions"]:
            raise ValueError(f"load_plan {source}: pair {expected_pid} records launcher_seed {pair['launcher_seed']!r} but its initial_conditions seed is {expected_seeds['initial_conditions']}")
        streams.episode_seeds(expected_seeds["initial_conditions"], settings["episodes"], seed_max)
        expected_records = streams.seed_records(project_seed, expected_pid, settings["abort_every"], settings["abort_trigger_step"], modulus, seed_min)
        if pair["seed_records"] != expected_records:
            differing = [(index, [c for c in streams.SEED_RECORD_COLUMNS if index >= len(pair["seed_records"]) or pair["seed_records"][index].get(c) != expected[c]]) for index, expected in enumerate(expected_records)]
            raise ValueError(f"load_plan {source}: pair {expected_pid} seed_records differ from the derivation at {[d for d in differing if d[1]]}; recorded {len(pair['seed_records'])} records, derived {len(expected_records)}")
        arm_labels = tuple(a["arm"] for a in pair["arms"])
        if arm_labels != ARMS:
            raise ValueError(f"load_plan {source}: pair {expected_pid} arms {arm_labels} differ from {ARMS}")
        for arm in pair["arms"]:
            expected_run_id = f"{expected_pid}_{arm['arm']}"
            if arm["run_id"] != expected_run_id:
                raise ValueError(f"load_plan {source}: arm run_id {arm['run_id']!r} differs from {expected_run_id!r}")
            if arm["renderer_code_name"] != RENDERER_CODE_NAMES[arm["arm"]]:
                raise ValueError(f"load_plan {source}: arm {arm['arm']} records renderer_code_name {arm['renderer_code_name']!r} but the token table gives {RENDERER_CODE_NAMES[arm['arm']]!r}")
            expected_arm_root = arm_root_for(root, expected_pid, arm["arm"])
            if arm["arm_root"] != expected_arm_root:
                raise ValueError(f"load_plan {source}: arm {arm['arm']} of pair {expected_pid} records arm_root {arm['arm_root']!r} but the attempt root derives {expected_arm_root!r}")
    _check_seed_exclusion(plan, snapshot, source, seed_max)
    _check_dry_validation(plan, f"load_plan {source}")
    print(f"load_plan path={source} attempt_id={plan['attempt_id']} attempt_root={root} scenario_digest={plan['scenario_digest']} policy={policy_id} pairs={len(plan['pairs'])} mode={plan['mode']} project_seed={project_seed} seed_min={seed_min} seed_max={seed_max} seed_exclusion={SEED_EXCLUSION_KEY in plan} base_root={block['root']} base_tree_sha256={block['tree_sha256'][:16]}", flush=True)
    return plan


def _check_gate(plan: dict, source, policy_id: str):
    """We refuse a gate block on an ungated plan, a gated plan without one, a block whose digest or spec no longer follows from its record, and a gate_spec.json beside the plan whose bytes differ from the block's spec; we return the block or None."""
    gate = plan.get(GATE_KEY)
    if not is_gated(policy_id):
        if gate is not None or GATE_BLOCK_DIGEST_KEY in plan:
            raise ValueError(f"load_plan {source}: policy {policy_id!r} is not gated but the plan carries {GATE_KEY!r} or {GATE_BLOCK_DIGEST_KEY!r}")
        return None
    if not isinstance(gate, dict):
        raise ValueError(f"load_plan {source}: gated policy {policy_id!r} but the plan carries no {GATE_KEY!r} block")
    detected = _digest(gate)
    if detected != plan.get(GATE_BLOCK_DIGEST_KEY):
        raise ValueError(f"load_plan {source}: gate block digests to {detected}, detected against the recorded {GATE_BLOCK_DIGEST_KEY} {plan.get(GATE_BLOCK_DIGEST_KEY)}; the gate block was edited after the plan was built, so plan again")
    from r2p_harness import perception_gate
    perception_gate.check_gate_block(gate, policy_id, Path(source).parent, f"load_plan {source}")
    return gate


def _base_required_keys(require_dry: bool) -> list[str]:
    """We read the base block keys the schema requires, leaving out the dry validation, the planned conditions and the planned dimensions for the block base_block composes, which build_plan and attach_dry_validation complete."""
    keys = list(schema.load_schema()["documents"]["plan"]["items"][BASE_KEY]["required_keys"])
    return keys if require_dry else [key for key in keys if key not in (DRY_VALIDATION_KEY, CONDITIONS_KEY, DIMENSIONS_KEY)]


def _check_base_block(block, label: str, require_dry: bool) -> dict:
    """We refuse a base block that lacks a required key or names another contract, root source or a malformed seed range, and return it."""
    if not isinstance(block, dict):
        raise ValueError(f"{label}: base block must be a dict from pairs.base_block, detected {type(block).__name__}")
    missing = [key for key in _base_required_keys(require_dry) if key not in block]
    if missing:
        raise ValueError(f"{label}: base block lacks {missing}; detected keys {sorted(block)}, required {_base_required_keys(require_dry)}")
    if block["contract_version"] != base.BASE_CONTRACT_VERSION:
        raise ValueError(f"{label}: base block contract_version {block['contract_version']!r} differs from this harness {base.BASE_CONTRACT_VERSION!r}")
    if block["root_source"] not in (base.SOURCE_KNOB, base.SOURCE_IN_TREE):
        raise ValueError(f"{label}: base block root_source {block['root_source']!r} is not one of {(base.SOURCE_KNOB, base.SOURCE_IN_TREE)}")
    seed_range = block["seed_range"]
    if not isinstance(seed_range, list) or len(seed_range) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in seed_range) or seed_range[0] > seed_range[1]:
        raise ValueError(f"{label}: base block seed_range {seed_range!r} is not [low, high] integers with low <= high from base.seed_range")
    return block


def _check_seed_max(seed_max, seed_range: list, root: str, label: str, seed_min: int = SEED_MIN_DEFAULT) -> None:
    """We refuse a seed ceiling that is not an int or lies above the seed range the base reported, and a seed floor below that range."""
    if isinstance(seed_max, bool) or not isinstance(seed_max, int):
        raise ValueError(f"{label}: seed_max {seed_max!r} is not an int")
    low, high = seed_range
    if seed_max > high:
        raise ValueError(f"{label}: {_SEED_MAX_KNOB} detected {seed_max} against the base's {high}: the base at {root} reports the seed range [{low}, {high}] and turns a launcher seed above it into parser.error before Kit starts; set {_SEED_MAX_KNOB} at or below {high}")
    if low > seed_min:
        raise ValueError(f"{label}: the base at {root} reports the seed range [{low}, {high}], detected low {low} against the derivation's {seed_min}; the derivation reduces seeds into [{_SEED_MIN_KNOB}, {_SEED_MAX_KNOB}], so set {_SEED_MIN_KNOB} at or above {low}")


def plan_seed_min(plan: dict, label: str = "plan") -> int:
    """We return the seed floor a plan derived its seeds under: the recorded seed_min, or the default when the key is absent, refusing a recorded default or a value that is not a non-negative int."""
    if SEED_MIN_KEY not in plan:
        return SEED_MIN_DEFAULT
    value = plan[SEED_MIN_KEY]
    streams.check_seed_min(value, f"{label} {SEED_MIN_KEY}")
    if value == SEED_MIN_DEFAULT:
        raise ValueError(f"{label}: plan records {SEED_MIN_KEY}={SEED_MIN_DEFAULT}, the default, which build_plan leaves out so default plans keep their keys")
    return value


def seed_guarded(plan: dict) -> bool:
    """We tell whether a plan raised the seed floor or checked a seed registry, the plans whose knob snapshot records the seed guard knobs."""
    return SEED_MIN_KEY in plan or SEED_EXCLUSION_KEY in plan


def _check_seed_exclusion(plan: dict, snapshot, source, seed_max: int) -> None:
    """We hold a plan's seed registry check to its knob snapshot and to the registry copy beside it, refusing a copy that changed or now lists a plan seed."""
    from r2p_harness import seed_registry
    block = plan.get(SEED_EXCLUSION_KEY)
    if isinstance(snapshot, dict) and snapshot.get(seed_registry.KNOB) is not None:
        recorded = snapshot[seed_registry.KNOB]
        if bool(recorded) != (block is not None) or (block is not None and block.get("knob_value") != recorded):
            raise ValueError(f"load_plan {source}: the knob snapshot resolves {seed_registry.KNOB} to {recorded!r} but the plan {'records no' if block is None else 'records the'} {SEED_EXCLUSION_KEY} block{'' if block is None else ' of ' + repr(block.get('knob_value'))}")
    if block is None:
        return
    seed_registry.check_block(block, plan["pairs"], plan["settings"]["episodes"], seed_max, Path(source).parent, f"load_plan {source}")


def _check_block_digest(plan: dict, label: str) -> None:
    """We refuse a plan whose base block no longer digests to the recorded base_block_sha256."""
    block = plan.get(BASE_KEY)
    recorded = plan.get(BASE_BLOCK_DIGEST_KEY)
    if not isinstance(block, dict) or not recorded:
        raise ValueError(f"{label}: plan {plan.get('attempt_id')!r} carries base={type(block).__name__} {BASE_BLOCK_DIGEST_KEY}={recorded!r}; this harness records the base block and its digest at build time, so plan again")
    detected = base_block_digest(block)
    if detected != recorded:
        raise ValueError(f"{label}: base block digests to {detected}, detected against the recorded {BASE_BLOCK_DIGEST_KEY} {recorded}; the base block was edited after the plan was built, so plan again against the base")


def _check_dry_validation(plan: dict, label: str) -> None:
    """We refuse a dry validation whose arms differ from the planned run ids, carry a refused verdict or another seed, disagree on the resolved config, or show capture off."""
    dry = plan[BASE_KEY][DRY_VALIDATION_KEY]
    arms = dry.get("arms")
    if not isinstance(arms, dict):
        raise ValueError(f"{label}: dry validation arms must map run id to verdict, detected {type(arms).__name__}")
    planned = _planned_arms(plan)
    if set(arms) != set(planned):
        raise ValueError(f"{label}: dry validation covers run ids {sorted(arms)}, expected exactly the planned {sorted(planned)}")
    config = dry.get(CONFIG_KEY)
    if not isinstance(config, dict) or _digest(config) != dry["config_sha256"]:
        raise ValueError(f"{label}: dry validation config digests to {_digest(config) if isinstance(config, dict) else None}, detected against the recorded config_sha256 {dry['config_sha256']!r}")
    _check_flag_fields(config, plan["settings"], label)
    for run_id, verdict in sorted(arms.items()):
        if not isinstance(verdict, dict) or verdict.get("ok") is not True:
            raise ValueError(f"{label}: dry validation verdict for {run_id} is not ok: {verdict!r}")
        if verdict.get(_SEED_FIELD) != planned[run_id]:
            raise ValueError(f"{label}: dry validation resolved seed {verdict.get(_SEED_FIELD)!r} for {run_id}, detected against the planned launcher seed {planned[run_id]}")
        if verdict.get(NORMALIZED_DIGEST_KEY) != dry["config_sha256"]:
            raise ValueError(f"{label}: dry validation of {run_id} resolved config {verdict.get(NORMALIZED_DIGEST_KEY)!r}, detected against the plan's {dry['config_sha256']}")
    if dry["capture_enabled"] is not True:
        raise ValueError(f"{label}: dry validation shows capture_enabled={dry['capture_enabled']!r} stream={dry['stream']!r}, expected capture enabled; the arms would archive no frame pairs")


def _check_flag_fields(config: dict, settings: dict, label: str) -> None:
    """We refuse a resolved config that does not hold every flag-carried scenario setting at its run-config path, which a base ignoring a flag or an edit applied after the flags would cause."""
    paths = _flag_config_paths(settings)
    compared = []
    for key, path in sorted(paths.items()):
        if key in PATH_ONLY_SETTINGS:
            continue
        detected = _config_value(config, path, f"{label}: the resolved config lacks {path!r}, the run-config path the scenario's {key} is recorded at")
        expected = _planned_value(settings, key)
        if detected != expected:
            raise ValueError(f"{label}: the base resolved {path}={detected!r}, detected against the scenario's {key}={expected!r}; an R2P_CONFIG_SET edit applied after the flags, or a base that ignores the flag, overrides a value the harness passes by flag")
        compared.append(key)
    print(f"{label} flag fields compared={len(compared)} path_only={list(PATH_ONLY_SETTINGS)} all match the scenario settings", flush=True)


def _check_config_set_paths(settings: dict, label: str) -> None:
    """We refuse an R2P_CONFIG_SET edit whose field overlaps the run-config path of a flag-carried scenario setting, since the base applies --set after the flags and the plan's settings would describe a scenario the base does not fly."""
    edits = settings.get(CONFIG_SET_KEY, [])
    if not isinstance(edits, list) or any(not isinstance(edit, list) or len(edit) != 2 or not isinstance(edit[0], str) for edit in edits):
        raise ValueError(f"{label}: settings {CONFIG_SET_KEY} must be a list of [field, value] pairs from parse_config_set, detected {edits!r}")
    paths = _flag_config_paths(settings)
    for field, value in edits:
        clash = sorted(key for key, path in paths.items() if _overlaps(field, path))
        if clash:
            planned = {key: _planned_value(settings, key) for key in clash}
            raise ValueError(f"{label}: {_CONFIG_SET_KNOB} edit {field}={value!r} overlaps the run-config paths {[paths[key] for key in clash]} of the scenario settings {planned}, which the harness passes by flag and the base would override with the later --set; set them through their R2P_ scenario knobs instead")


def _flag_config_paths(settings: dict) -> dict[str, str]:
    """We map every flag-carried scenario setting to the dotted run-config path the base records it at, with the planned cadence filled in."""
    return {key: path.format(capture_every=settings["capture_every"]) for key, path in base.SETTING_CONFIG_PATHS.items()}


def _check_supported(policy_id: str, label: str) -> None:
    """We refuse a policy the harness does not plan, naming why its arms would not yield paired frames."""
    if policy_id not in SUPPORTED_POLICIES:
        raise ValueError(f"{label}={policy_id!r} is refused in harness version {HARNESS_VERSION}, which plans only {list(SUPPORTED_POLICIES)}: the in-tree base creates no capture for a bc flight (_create_group2_capture, N interface/isaac/isaac_simulation_adapter.py:530-531 / G interface/isaac/isaac_simulation_adapter.py:603-604), so every arm would be rejected after its GPU flight for want of frame pairs, and ppo has no verified run (change plan B15, section 13)")


def _planned_value(settings: dict, key: str):
    """We return the value the harness passes by flag for a settings key, a list for space-joined keys such as the resolution."""
    names = key.split()
    return [settings[name] for name in names] if len(names) > 1 else settings[key]


def _config_value(config: dict, path: str, message: str):
    """We read the value at a dotted path of the resolved config, refusing with MESSAGE when the path is absent."""
    target = config
    for part in path.split("."):
        if not isinstance(target, dict) or part not in target:
            raise ValueError(f"{message}; detected top-level keys {sorted(config) if isinstance(config, dict) else type(config).__name__}")
        target = target[part]
    return target


def _overlaps(field: str, other: str) -> bool:
    """We tell whether two dotted config paths are the same path or one lies inside the other."""
    return field == other or field.startswith(f"{other}.") or other.startswith(f"{field}.")


def _check_draft(plan: dict, label: str) -> None:
    """We refuse a draft plan that lacks a key the schema requires, the dry validation aside, which write_plan still refuses until attach_dry_validation adds it."""
    required = schema.load_schema()["documents"]["plan"]["required_keys"]
    missing = [key for key in required if key not in plan]
    if missing:
        raise ValueError(f"{label}: draft plan lacks {missing}")
    print(f"{label} draft attempt_id={plan['attempt_id']} keys={len(plan)} base_keys={len(plan[BASE_KEY])} awaiting={DRY_VALIDATION_KEY}: write_plan refuses it until attach_dry_validation records the base validator's verdict on every arm argv", flush=True)


def _planned_arms(plan: dict) -> dict[str, int]:
    """We map every planned arm run id to the launcher seed of its pair."""
    return {arm["run_id"]: pair["launcher_seed"] for pair in plan["pairs"] for arm in pair["arms"]}


def _set_path(doc: dict, path, value) -> dict:
    """We return a deep copy of DOC with the key path set to VALUE, refusing a path the document lacks."""
    out = copy.deepcopy(doc)
    target = out
    for key in path[:-1]:
        if not isinstance(target, dict) or key not in target:
            raise ValueError(f"resolved config lacks {'.'.join(path)}; detected top-level keys {sorted(doc)}")
        target = target[key]
    if not isinstance(target, dict) or path[-1] not in target:
        raise ValueError(f"resolved config lacks {'.'.join(path)}; detected top-level keys {sorted(doc)}")
    target[path[-1]] = value
    return out


def _differing_keys(left, right, prefix: str = "") -> list[str]:
    """We list the dotted key paths at which two JSON values differ."""
    if isinstance(left, dict) and isinstance(right, dict):
        out = []
        for key in sorted(set(left) | set(right)):
            out += _differing_keys(left.get(key), right.get(key), f"{prefix}.{key}" if prefix else str(key))
        return out
    return [] if left == right else [prefix or "<root>"]


def _digest(obj) -> str:
    """We return the sha256 of the canonical JSON of OBJ."""
    return hashlib.sha256(streams.canonical_json(obj).encode("utf-8")).hexdigest()


def _json_copy(obj, label: str):
    """We return OBJ after a JSON round trip, refusing a value JSON cannot carry."""
    try:
        return json.loads(json.dumps(obj, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be plain JSON: {exc}") from exc


def _optional_float(name: str):
    """We read an optional float knob, returning None for an empty or unset value so the flag it feeds is omitted, and refusing text that is not a finite number."""
    raw = knob_str(name, "")
    if raw == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number; leave it empty to omit the flag or give a finite float") from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name}={raw!r} is not finite; leave it empty to omit the flag or give a finite float")
    return value


def _check_config_set_survey(settings: dict, label: str) -> None:
    """We refuse an R2P_CONFIG_SET edit of the survey field, which the harness pins itself from R2P_SURVEY_MODE and passes before the edits, so one knob owns the navigation and the scenario digest names it once."""
    planned = settings.get(SURVEY_MODE_KEY, base.SURVEY_MODE_INHERENT)
    for field, value in settings.get(CONFIG_SET_KEY, []):
        if _overlaps(field, base.SURVEY_MODE_FIELD):
            relation = "conflicts with" if value != planned else "repeats"
            raise ValueError(f"{label}: {_CONFIG_SET_KNOB} edit {field}={json.dumps(value)} {relation} the survey pin R2P_SURVEY_MODE={planned!r}; the harness passes {base.SURVEY_MODE_FIELD} itself from R2P_SURVEY_MODE, so set the navigation there and drop the edit")


def _device_setting() -> str:
    """We read R2P_DEVICE, keeping an explicitly empty value empty so the launcher omits --device and the base chooses the physics device (DEC-8)."""
    # knobs.knob reads an empty value as unset and would return the default, so the explicit empty choice is taken from the environment before the knob is read
    if os.environ.get(_DEVICE_KNOB) == "":
        print(f"knob {_DEVICE_KNOB}='' source=env: --device is omitted and the base chooses the physics device", flush=True)
        return ""
    return knob_str("R2P_DEVICE", "cuda:0")


def _snapshot_condition(raw, kind: str, neutral, name: str, source: Path):
    """We read one condition knob as the knob snapshot recorded it, the resolved value condition_knobs returned, back into the value scenario_settings compares, an empty orbit rate or period being the omitted neutral None."""
    try:
        if kind == "bool":
            return raw if isinstance(raw, bool) else knobs.cast_value(name, str(raw), bool)
        if kind == "int":
            return int(raw)
        if kind == "float":
            return None if raw == "" else float(raw)
        return neutral if raw == "" else str(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"load_plan {source}: knob snapshot {name}={raw!r} does not read as a {kind} condition value: {exc}") from exc


def _snapshot_int(knob_snapshot: dict, name: str, default: int, source: Path) -> int | None:
    """We resolve the integer the knob snapshot implies for NAME, its documented default when recorded empty, or None when the snapshot does not carry that knob."""
    if not isinstance(knob_snapshot, dict) or name not in knob_snapshot:
        return None
    raw = knob_snapshot[name]
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"load_plan {source}: knob snapshot {name}={raw!r} does not cast to int") from exc
