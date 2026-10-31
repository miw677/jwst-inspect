"""We test argv construction against the real bases and their own validator, plan fidelity, the session-close decision, liveness probing and output verification of one arm against real run outputs, launching no Kit."""

from __future__ import annotations

import collections
import copy
import datetime
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import pytest

from r2p_harness import arms, base, knobs, pairs, schema, slurm, streams

SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED", "R2P_CONFIG_SET", "R2P_SEED_MAX",
    # the survey pin and the condition flags of version 1.2
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
]
LAUNCH_KNOBS = [
    "R2P_BASE_ROOT", "R2P_ISAACLAB_ROOT", "R2P_FACTORY_ROOT", "R2P_LAUNCH_MODE", "R2P_STREAM_PUBLIC_IP",
    "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "KIT_PORTABLE_ROOT",
    "R2P_SKIP_COMPLETED", "R2P_POLL_S", "R2P_PROGRESS_PRINT_S", "R2P_STALL_WINDOW_S", slurm.KILL_GRACE_KNOB, "R2P_LOG_TAIL_LINES",
    "R2P_PROBE_STALL_S", "R2P_SESSION_CLOSE_STALL_S",
]
# a scratch-shaped attempt root; argv construction and the base validator create nothing under it
ATTEMPT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness") / "r2p_20261004T000000Z_cafef00d"
SCRATCH_TEST_BASE = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_pytest")
# the older-snapshot run nests its metrics under the launcher-minted run id (agent4.md, question set 1, section 4)
HEADLESS_METRICS = Path("metrics") / "20261004T034413Z_f9718a7d" / "metrics"
SCENARIO_ID = "jwst_nominal"
PROJECT_SEED = 50
TEST_STREAM_IP = "100.100.100.100"
PASSTHROUGH_KIT_ROOT = (SCRATCH_TEST_BASE / "kit_cache_for_test").as_posix()
ALTERED_SEED = 12345
OTHER_DEVICE = "cuda:1"
# the launch mode the case plans are validated in, the run-verified streamed mode, whose argv carries the stream knobs these tests vary
PLANNED_MODE = "livestream"
OTHER_SIGNAL_PORT = "49101"
FLAG = re.compile(r"^--[A-Za-z]")
# supervision cadence cases: a poll short against a print cadence and a stall window the healthy cases never reach, and the moment a stall or a stop arrives after the first poll
CADENCE_POLL_S = 0.1
CADENCE_PRINT_S = 60.0
CADENCE_STALL_S = 60.0
CADENCE_EVENT_S = 1.2
CADENCE_GRACE_S = 5.0
PROGRESS_IDLE = re.compile(r" idle_s=(\d+) ")
# a member shell that set Isaac Lab and scene variables must not reach the launcher (base.SCRUBBED_ENV)
MEMBER_SHELL = {"ENABLE_CAMERAS": "1", "LIVESTREAM": "2", "HEADLESS": "1", "GROUP1_SCENE_MODE": "solar"}
# an R2P_CONFIG_SET edit of a field the harness neither pins nor passes by flag; the survey field is pinned through R2P_SURVEY_MODE and refused as an edit
WHOLE_TARGET = {"inspection_target": "whole"}
UNKNOWN_FIELD_TEXT = "Unknown configuration field"
# dry validation of every launch mode: the base grants capture only to a visualized launch, on both bases (F/compat_evidence/dry_validate_modes.out)
CAPTURE_BY_MODE = {"livestream": True, "viz_kit": True, "headless_cameras": False}
EXPECTED = {
    "in_tree": {"optional_pins": ["--no-u2-handoff"], "session_close_supported": True, "u2_handoff": False, "config_set_accepted": True, "device_without_flag": "cpu", "capture_prefix": "capture_",
                "survey_route": base.SURVEY_ROUTE_SET, "condition_argv": ["--observation-delay-steps", "0", "--command-delay-steps", "0", "--relative-motion", "none", "--no-published-thrusters"]},
    "old": {"optional_pins": [], "session_close_supported": False, "u2_handoff": None, "config_set_accepted": False, "device_without_flag": "cuda:0", "capture_prefix": "group2_capture_",
            "survey_route": base.SURVEY_ROUTE_INHERENT, "condition_argv": []},
}


def _clear(patch) -> None:
    """We remove every scenario, launch and scrubbed knob from the environment through PATCH."""
    for name in SCENARIO_KNOBS + LAUNCH_KNOBS + list(base.SCRUBBED_ENV):
        patch.delenv(name, raising=False)


def _use(patch, root: base.BaseRoot) -> None:
    """We point the harness resolver at ROOT through PATCH: the in-tree base needs no knob, any other base takes R2P_BASE_ROOT."""
    if root.source == base.SOURCE_IN_TREE:
        patch.delenv("R2P_BASE_ROOT", raising=False)
    else:
        patch.setenv("R2P_BASE_ROOT", root.path.as_posix())


def _plan(settings: dict, block: dict, attempt: Path = ATTEMPT, count: int = 1) -> dict:
    """We build a schema v2 plan document from SETTINGS and a base block with the harness derivation functions, as plan construction records it."""
    policy_id = settings["controller"]
    policy = {"policy_id": policy_id, **pairs.POLICIES[policy_id]}
    digest = streams.scenario_digest(settings)
    seed_max = int(block["seed_range"][1])
    modulus = streams.seed_modulus(seed_max, int(settings["episodes"]))
    plan_pairs = []
    for index in range(count):
        pid = streams.pair_id(digest, policy_id, index)
        seeds = streams.substream_seeds(PROJECT_SEED, pid, modulus)
        plan_pairs.append({
            "pair_id": pid,
            "pair_index": index,
            "launcher_seed": seeds["initial_conditions"],
            "seeds": seeds,
            "seed_records": streams.seed_records(PROJECT_SEED, pid, settings["abort_every"], settings["abort_trigger_step"], modulus),
            "arms": [{"arm": arm, "renderer_code_name": pairs.RENDERER_CODE_NAMES[arm], "run_id": f"{pid}_{arm}", "arm_root": pairs.arm_root_for(attempt, pid, arm)} for arm in pairs.ARMS],
        })
    return {
        "attempt_id": attempt.name,
        "attempt_root": attempt.as_posix(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenario_id": SCENARIO_ID,
        "scenario_digest": digest,
        "policy": policy,
        "mode": pairs.plan_mode(policy),
        "derivation_version": streams.DERIVATION_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "project_seed": PROJECT_SEED,
        "seed_max": seed_max,
        "settings": settings,
        "knob_snapshot": {},
        "base": block,
        "pairs": plan_pairs,
    }


def _base_block(root: base.BaseRoot, profile: dict, storage: dict) -> dict:
    """We record the plan-time base block from a real profile and storage probe, with save intervals in their JSON form, before dry validation fills its last key."""
    tree = base.tree_digest(root)
    head = subprocess.run(["git", "-C", root.path.as_posix(), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return {
        "contract_version": base.BASE_CONTRACT_VERSION,
        "root": root.path.as_posix(),
        "root_source": root.source,
        "tree_sha256": tree["sha256"],
        "tree_files": tree["files"],
        "git": {"head": head},
        "interpreter": str(base.interpreter()),
        "profile_file": (ATTEMPT / "base_profile.json").as_posix(),
        "profile_digest": base.profile_digest(profile),
        "seed_range": base.seed_range(profile),
        "session_close_supported": profile.get("session_close_supported") is True,
        "storage_dir_name": base.storage_choice(storage),
        "save_intervals": json.loads(json.dumps(base.save_intervals(profile))),
        "optional_pins": base.optional_pins(profile),
        **base.condition_capabilities(profile),
    }


def _draft_block(block: dict) -> dict:
    """We copy a base block without its dry validation, the draft form plan construction builds argvs from before the base judges them."""
    draft = copy.deepcopy(block)
    draft.pop(pairs.DRY_VALIDATION_KEY, None)
    return draft


def _draft(plan: dict) -> dict:
    """We copy a plan with its base block in the draft form, so argvs of another launch mode or Factory root can be built and judged."""
    draft = copy.deepcopy(plan)
    draft["base"] = _draft_block(plan["base"])
    return draft


def _flags(argv: list[str]) -> dict[str, list[str]]:
    """We group argv after the module name into flag -> values, appending repeated flags' values, treating a token as a flag only when it looks like a launcher option."""
    parsed: dict[str, list[str]] = {}
    current = None
    for token in argv[5:]:
        if FLAG.match(token):
            current = token
            parsed.setdefault(current, [])
        elif current is not None:
            parsed[current].append(token)
    return parsed


def _arrange(tmp_path: Path, pair_id: str, arm: str = "rasterized") -> tuple[Path, str]:
    """We mirror pairs/<pair_id>/<arm> under tmp_path, the shape arm_run_id reads the run id from."""
    arm_root = tmp_path / "pairs" / pair_id / arm
    (arm_root / arms.RUN_DIR).mkdir(parents=True)
    return arm_root, f"{pair_id}_{arm}"


def _attempt_settings(arm_root: Path) -> dict:
    """We read the scenario settings the attempt holding ARM_ROOT really planned and ran with."""
    return json.loads((arm_root.parents[2] / "plan.json").read_text(encoding="utf-8"))["settings"]


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario, launch and scrubbed knob so each test starts from the documented defaults."""
    _clear(monkeypatch)


@pytest.fixture
def no_subprocess(monkeypatch):
    """We make any subprocess.run call fail the test, so argv construction must not run the interface lookup or anything else."""
    def refuse(*args, **kwargs):
        """We fail the test on the first subprocess.run call."""
        raise AssertionError(f"a subprocess.run call happened while building argv: {args[0] if args else kwargs}")
    monkeypatch.setattr(arms.subprocess, "run", refuse)


@pytest.fixture(scope="module")
def case(request) -> dict:
    """We bundle one base under test with its real profile, storage choice, a plan built on that base block, the argvs of every mode and arm and the base's own verdict on them."""
    label = request.param
    root = request.getfixturevalue("old_base_root" if label == "old" else "base_root")
    if label == "in_tree" and root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={root.path}, not the in-tree base, so the in-tree expectations do not apply")
    SCRATCH_TEST_BASE.mkdir(parents=True, exist_ok=True)
    scratch = SCRATCH_TEST_BASE / f"arms_{label}_{uuid.uuid4().hex[:8]}"
    scratch.mkdir()
    try:
        profile = base.run_probe(root, "profile")
        storage = base.run_probe(root, "storage", {"scratch": scratch.as_posix()})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    block = _base_block(root, profile, storage)
    with pytest.MonkeyPatch.context() as patch:
        _clear(patch)
        _use(patch, root)
        patch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
        settings = pairs.scenario_settings()
        # build_plan derives the planned survey pin, condition flags and run-config dimensions from the settings and the block's capabilities
        block[pairs.CONDITIONS_KEY] = pairs.planned_conditions(block, settings)
        block[pairs.DIMENSIONS_KEY] = pairs.planned_dimensions(block, settings)
        plan = _plan(settings, block)
        pair = plan["pairs"][0]
        argvs, specs = {}, {}
        for mode in arms.LAUNCH_MODES:
            patch.setenv("R2P_LAUNCH_MODE", mode)
            for arm in pairs.ARMS:
                spec = arms.launcher_argv(plan, pair, arm, settings)
                specs[f"{mode}/{arm}"] = spec
                argvs[f"{mode}/{arm}"] = spec["argv"]
        judged = base.run_probe(root, "validate", {"argvs": argvs})
        # the plan records the knobs of its own launch mode, the default, as plan construction snapshots them after building the argvs
        patch.setenv("R2P_LAUNCH_MODE", PLANNED_MODE)
        arms.launch_mode()
        plan["knob_snapshot"] = knobs.snapshot(list(arms.ARGV_KNOBS))
    validation = judged["results"]
    # plan construction validates the argvs of its own launch mode keyed by run id, so the real verdicts of that mode become the plan's dry validation
    planned = {specs[f"{PLANNED_MODE}/{arm}"]["run_id"]: validation[f"{PLANNED_MODE}/{arm}"] for arm in pairs.ARMS}
    block[pairs.DRY_VALIDATION_KEY] = pairs.dry_validation_block(plan, {**judged, "results": planned})
    schema.validate_document("plan", plan)
    print(f"case label={label} base_root={root.path} storage_dir_name={block['storage_dir_name']} optional_pins={block['optional_pins']} validated={sorted(validation)}", flush=True)
    return {"label": label, "root": root, "profile": profile, "block": block, "settings": settings, "plan": plan, "specs": specs, "validation": validation, "expected": EXPECTED[label]}


def pytest_generate_tests(metafunc):
    """We run every test that takes the case fixture once on the in-tree base and once on the GitLab base."""
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", ["in_tree", "old"], indirect=True, scope="module")


@pytest.fixture
def use_case_base(case, monkeypatch) -> dict:
    """We point the resolver at the case's base, select the launch mode the case plan was validated in and give the livestream mode a fixed public address."""
    _use(monkeypatch, case["root"])
    monkeypatch.setenv("R2P_LAUNCH_MODE", PLANNED_MODE)
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    return case


@pytest.fixture(scope="module")
def in_tree_intervals(base_root) -> dict:
    """We read the in-tree base's storage save intervals from its real profile probe."""
    return base.save_intervals(base.run_probe(base_root, "profile"))


def test_lifecycle_names_match_the_schema_and_decide_who_ended_the_launcher():
    # the receipt's lifecycle values are the schema v2 enum, and the decision follows termination, an accepted close request and the flight state at exit in that order
    assert {arms.LIFECYCLE_EXITED, arms.LIFECYCLE_CLOSED, arms.LIFECYCLE_TERMINATED} == set(schema.enum_values("lifecycle"))
    terminal = {"terminal": True, "state": "completed", "reason": "x"}
    early = {"terminal": False, "state": "running", "reason": "x"}
    assert arms.lifecycle_of({"stall_s": 901.0}, {"outcome": "requested"}, terminal) == arms.LIFECYCLE_TERMINATED
    for outcome in arms.CLOSE_ACCEPTED_OUTCOMES:
        assert arms.lifecycle_of(None, {"outcome": outcome}, terminal) == arms.LIFECYCLE_CLOSED
    for outcome in ("refused", "unknown", "error"):
        assert arms.lifecycle_of(None, {"outcome": outcome}, terminal) == arms.LIFECYCLE_EXITED
        assert arms.lifecycle_of(None, {"outcome": outcome}, early) is None
    assert arms.lifecycle_of(None, None, terminal) == arms.LIFECYCLE_EXITED
    assert arms.lifecycle_of(None, None, early) is None


def test_launcher_argv_follows_the_base_flag_table(use_case_base, no_subprocess, monkeypatch):
    # every mode head and scenario flag comes from the base adapter in its order; the pins follow; the Factory root flag is omitted so the base default applies; paths and storage name come from the plan
    case = use_case_base
    monkeypatch.setenv("KIT_PORTABLE_ROOT", PASSTHROUGH_KIT_ROOT)
    plan, settings, block = case["plan"], case["settings"], case["block"]
    pair = plan["pairs"][0]
    spec = arms.launcher_argv(plan, pair, "rasterized", settings)
    argv = spec["argv"]
    assert argv[:5] == [str(base.interpreter()), *base.PYTHON_FLAGS, "-m", base.LAUNCHER_MODULE]
    assert argv[5:11] == ["--livestream", "2", "--viz", "kit", "--device", settings["device"]]
    flags = _flags(argv)
    kit_parts = flags["--kit_args"][0].split(" ")
    assert kit_parts[0] == f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={TEST_STREAM_IP}" and len(kit_parts) == 8
    positions = [argv.index(flag) for _source, flag in base.LAUNCH_FLAGS if flag in argv]
    assert positions == sorted(positions)
    run_id = f"{pair['pair_id']}_rasterized"
    arm_root = ATTEMPT / "pairs" / pair["pair_id"] / "rasterized"
    assert flags["--scene-source"] == [settings["scene_source"]] and flags["--group1-scene-mode"] == [settings["group1_scene_mode"]]
    assert flags["--controller"] == [settings["controller"]] and flags["--observation-source"] == [base.OBSERVATION_SOURCE]
    assert flags["--seed"] == [str(pair["launcher_seed"])] == [str(pair["seeds"]["initial_conditions"])]
    assert flags["--max-steps"] == [str(settings["max_steps"])] and flags["--gate-min-episodes"] == [str(settings["episodes"])]
    assert flags["--run-id"] == [run_id] and flags["--out-dir"] == [(arm_root / "run" / run_id / "metrics").as_posix()]
    assert flags["--group2-resolution"] == [str(settings["resolution_w"]), str(settings["resolution_h"])]
    assert flags["--group2-storage-root"] == [(arm_root / "run" / run_id / block["storage_dir_name"]).as_posix()]
    assert flags["--group2-retention-root"] == [(arm_root / "run").as_posix()]
    assert "--group2-factory-root" not in flags and "--checkpoint" not in flags and "--enable_cameras" not in flags
    assert spec["omitted_flags"] == ["--checkpoint", base.FACTORY_ROOT_FLAG]
    tail = argv[argv.index("--group2-retention-root") + 2:]
    conditions = block[pairs.CONDITIONS_KEY]
    survey = conditions[base.SURVEY_MODE_FIELD]
    survey_items = [base.SET_FLAG, f'{base.SURVEY_MODE_FIELD}="directional"'] if case["label"] == "in_tree" else []
    assert tail == [*case["expected"]["condition_argv"], base.SET_FLAG, "continuous=true", *case["expected"]["optional_pins"], *survey_items]
    assert spec["condition_argv"] == base.condition_argv(conditions) == case["expected"]["condition_argv"]
    assert (spec["survey_mode"], spec["survey_route"]) == ("directional", case["expected"]["survey_route"]) == (survey["value"], survey["route"])
    assert spec["optional_pins"] == case["expected"]["optional_pins"] == block["optional_pins"]
    assert ("--no-u2-handoff" in argv) is (case["label"] == "in_tree")
    assert spec["cwd"] == spec["base_root"] == case["root"].path.as_posix() and spec["base_root_source"] == case["root"].source
    env = spec["env"]
    assert (env["OMNI_KIT_ACCEPT_EULA"], env["ACCEPT_EULA"], env["PRIVACY_CONSENT"]) == ("Y", "Y", "Y")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == case["root"].path.as_posix()
    assert env["KIT_PORTABLE_ROOT"] == PASSTHROUGH_KIT_ROOT and spec["env_subset"]["inherited"] == {"KIT_PORTABLE_ROOT": PASSTHROUGH_KIT_ROOT}
    assert spec["launch_mode"] == "livestream" and spec["seed"] == pair["launcher_seed"] and spec["storage_dir_name"] == block["storage_dir_name"]
    assert spec["argv_sha256"] == spec["argv_sha256_planned"] == block[pairs.DRY_VALIDATION_KEY]["arms"][run_id]["argv_sha256"]
    monkeypatch.setenv("R2P_LAUNCH_MODE", "headless_cameras")
    headless = _flags(arms.launcher_argv(_draft(plan), pair, pair["arms"][1], settings)["argv"])
    assert "--enable_cameras" in headless and "--viz" not in headless and "--livestream" not in headless
    assert headless["--run-id"] == [f"{pair['pair_id']}_path_traced"]
    monkeypatch.setenv("R2P_LAUNCH_MODE", "webrtc")
    with pytest.raises(ValueError, match="R2P_LAUNCH_MODE"):
        arms.launcher_argv(plan, pair, "rasterized", settings)


def test_launcher_argv_is_accepted_by_the_base_validator(case):
    # the base's own parser and validator accept every argv we build, give capture only to visualized modes, keep the launcher seed and continuous, and apply the base's own Factory root
    validation, plan, expected = case["validation"], case["plan"], case["expected"]
    pair = plan["pairs"][0]
    assert sorted(validation) == sorted(f"{mode}/{arm}" for mode in arms.LAUNCH_MODES for arm in pairs.ARMS)
    for label, verdict in validation.items():
        mode = label.split("/")[0]
        assert verdict["ok"] is True, f"{case['label']} {label}: {verdict['error']}"
        assert verdict["stream"] is CAPTURE_BY_MODE[mode] and verdict["capture_enabled"] is CAPTURE_BY_MODE[mode]
        assert verdict["seed"] == pair["launcher_seed"] and verdict["continuous"] is True
        assert base.FACTORY_ROOT_FLAG not in case["specs"][label]["argv"] and verdict["factory_root_effective"]
        assert verdict["u2_handoff"] == expected["u2_handoff"]
        assert verdict["device_parsed"] == case["settings"]["device"]
    for mode in arms.LAUNCH_MODES:
        # the two arms of a pair resolve to the same run config, so they fly the same conditions
        assert validation[f"{mode}/rasterized"]["config_sha256"] == validation[f"{mode}/path_traced"]["config_sha256"]
    assert not ATTEMPT.exists(), f"the base validator created {ATTEMPT}"


def test_device_factory_root_and_config_set_reach_the_base(use_case_base, no_subprocess, monkeypatch):
    # an empty device omits --device so the launcher's own device step decides, a Factory root knob adds the flag, and a config_set edit follows the pins as --set; the base judges all three
    case = use_case_base
    block, settings = case["block"], case["settings"]
    effective = case["validation"]["livestream/rasterized"]["factory_root_effective"]
    # each variant is a new draft plan, built before the base judges it as plan construction does
    block = _draft_block(block)
    no_device = dict(settings, device="")
    plan = _plan(no_device, block)
    spec = arms.launcher_argv(plan, plan["pairs"][0], "rasterized", no_device)
    assert base.DEVICE_FLAG not in spec["argv"] and base.DEVICE_FLAG in spec["omitted_flags"] and spec["device"] == ""
    argvs = {"no_device": spec["argv"]}
    monkeypatch.setenv("R2P_FACTORY_ROOT", effective)
    plan = _plan(settings, block)
    factory = arms.launcher_argv(plan, plan["pairs"][0], "rasterized", settings)
    assert _flags(factory["argv"])[base.FACTORY_ROOT_FLAG] == [effective] and factory["factory_root_requested"] == effective
    argvs["factory_root"] = factory["argv"]
    monkeypatch.delenv("R2P_FACTORY_ROOT")
    targeted = dict(settings, config_set=dict(WHOLE_TARGET))
    plan = _plan(targeted, block)
    edited = arms.launcher_argv(plan, plan["pairs"][0], "rasterized", targeted)
    survey = block[pairs.CONDITIONS_KEY][base.SURVEY_MODE_FIELD]
    survey_items = [base.SET_FLAG, survey["edit"]] if survey["route"] == base.SURVEY_ROUTE_SET else []
    assert edited["argv"][-2:] == [base.SET_FLAG, 'inspection_target="whole"'] and edited["config_set"] == ['inspection_target="whole"']
    # the edits follow the --set pins, the optional pins and the survey pin, so an edit can never precede a pin it might be mistaken for
    assert edited["argv"][-2 - len(block["optional_pins"]) - 2 - len(survey_items):-2] == [base.SET_FLAG, "continuous=true", *block["optional_pins"], *survey_items]
    argvs["targeted"] = edited["argv"]
    verdicts = base.run_probe(case["root"], "validate", {"argvs": argvs})["results"]
    assert verdicts["no_device"]["ok"] is True and verdicts["no_device"]["device_effective"] == case["expected"]["device_without_flag"]
    assert verdicts["factory_root"]["ok"] is True and verdicts["factory_root"]["factory_root_arg"] == effective == verdicts["factory_root"]["factory_root_effective"]
    if case["expected"]["config_set_accepted"]:
        assert verdicts["targeted"]["ok"] is True and verdicts["targeted"]["inspection_target"] == "whole" and verdicts["targeted"]["survey_mode"] == "directional"
    else:
        assert verdicts["targeted"]["ok"] is False and UNKNOWN_FIELD_TEXT in verdicts["targeted"]["error"]


def test_config_set_edits_accept_three_shapes_and_refuse_others():
    # the scenario's config_set may arrive as a mapping, as field and value pairs or as edit strings; each gives the same FIELD=JSON_VALUE edits in recorded order
    expected = ['survey_mode="directional"', "capture.keep_by_cadence.100=5"]
    assert arms.config_set_edits({"config_set": {"survey_mode": "directional", "capture.keep_by_cadence.100": 5}}) == expected
    assert arms.config_set_edits({"config_set": [["survey_mode", "directional"], ["capture.keep_by_cadence.100", 5]]}) == expected
    assert arms.config_set_edits({"config_set": ['survey_mode="directional"', "capture.keep_by_cadence.100=5"]}) == expected
    assert arms.config_set_edits({}) == [] and arms.config_set_edits({"config_set": {}}) == []
    with pytest.raises(ValueError, match="no '='"):
        arms.config_set_edits({"config_set": ["survey_mode"]})
    with pytest.raises(ValueError, match="is not JSON"):
        arms.config_set_edits({"config_set": ["survey_mode=directional"]})
    with pytest.raises(ValueError, match="expected a mapping"):
        arms.config_set_edits({"config_set": "survey_mode=1"})
    with pytest.raises(ValueError, match="dotted name"):
        arms.config_set_edits({"config_set": {"a=b": 1}})


def test_member_shell_does_not_reach_the_child(use_case_base, no_subprocess, monkeypatch, scratch_tmp_root):
    # Isaac Lab and scene variables in the member's shell are removed from the launcher environment and named in launcher.argv.json, which never records the whole environment
    case = use_case_base
    for name, value in MEMBER_SHELL.items():
        monkeypatch.setenv(name, value)
    plan, settings = case["plan"], case["settings"]
    spec = arms.launcher_argv(plan, plan["pairs"][0], "rasterized", settings)
    assert not set(MEMBER_SHELL) & set(spec["env"])
    assert spec["env_subset"]["scrubbed"] == sorted(MEMBER_SHELL)
    arm_root = scratch_tmp_root / "pairs" / plan["pairs"][0]["pair_id"] / "rasterized"
    doc = json.loads(arms.write_argv(arm_root, spec).read_text(encoding="utf-8"))
    assert doc["env_subset"]["scrubbed"] == sorted(MEMBER_SHELL) and "env" not in doc
    assert set(doc["env_subset"]["set"]) == {*base.KIT_EULA_ENV, "PYTHONPATH"} and "PATH" not in doc["env_subset"]["set"]
    assert doc["argv"] == spec["argv"] and doc["base_root"] == case["root"].path.as_posix() and doc["optional_pins"] == case["expected"]["optional_pins"]
    assert doc["run_id"] == spec["run_id"] and doc["launch_mode"] == "livestream" and "written_utc" in doc


def test_launcher_argv_refuses_foreign_pair_settings_and_arm(use_case_base, no_subprocess):
    # the pair id derives from the plan settings, so a pair outside the plan, changed settings, an unknown arm or incomplete settings are refused
    plan, settings = use_case_base["plan"], use_case_base["settings"]
    pair = plan["pairs"][0]
    changed = dict(settings, max_steps=settings["max_steps"] + 1)
    with pytest.raises(ValueError, match="differ from the plan"):
        arms.launcher_argv(plan, pair, "rasterized", changed)
    with pytest.raises(ValueError, match="not in plan"):
        arms.launcher_argv(plan, dict(pair, pair_id="0000000000000000"), "rasterized", settings)
    with pytest.raises(ValueError, match="has no arm"):
        arms.launcher_argv(plan, pair, "raytraced", settings)
    with pytest.raises(ValueError, match="settings lack"):
        arms.launcher_argv(plan, pair, "rasterized", {"episodes": 1})


def test_launcher_argv_refuses_altered_and_unplanned_inputs(use_case_base, no_subprocess, monkeypatch):
    # edited seeds, arm roots, run ids, a v1 plan, a missing or incomplete base block, an unknown pin and another interpreter are refused before anything launches
    case = use_case_base
    plan, settings = case["plan"], case["settings"]
    pair = plan["pairs"][0]
    reseeded = copy.deepcopy(pair)
    reseeded["seeds"]["initial_conditions"] = reseeded["launcher_seed"] = ALTERED_SEED
    with pytest.raises(ValueError, match="differs from the plan entry on \\['launcher_seed', 'seeds'\\]"):
        arms.launcher_argv(plan, reseeded, "rasterized", settings)
    moved = copy.deepcopy(pair)
    moved["arms"][0]["arm_root"] = (ATTEMPT.parent / "elsewhere").as_posix()
    with pytest.raises(ValueError, match="differs from the plan entry on \\['arms'\\]"):
        arms.launcher_argv(plan, moved, "rasterized", settings)
    edited = copy.deepcopy(plan)
    edited["pairs"][0]["seeds"]["initial_conditions"] = edited["pairs"][0]["launcher_seed"] = ALTERED_SEED
    with pytest.raises(ValueError, match=f"but project_seed {PROJECT_SEED} with seed_max {plan['seed_max']} derives"):
        arms.launcher_argv(edited, edited["pairs"][0], "rasterized", settings)
    relabeled = copy.deepcopy(plan)
    relabeled["pairs"][0]["arms"][1]["run_id"] = "wrong_run_id"
    with pytest.raises(ValueError, match="records run_id 'wrong_run_id'"):
        arms.launcher_argv(relabeled, relabeled["pairs"][0], "rasterized", settings)
    v1_plan = copy.deepcopy(plan)
    v1_plan["derivation_version"] = "r2p-seeds-v1"
    del v1_plan["seed_max"]
    with pytest.raises(ValueError, match="derivation_version 'r2p-seeds-v1' and seed_max None"):
        arms.launcher_argv(v1_plan, v1_plan["pairs"][0], "rasterized", settings)
    bare = copy.deepcopy(plan)
    del bare["base"]
    with pytest.raises(ValueError, match="has no base block"):
        arms.launcher_argv(bare, bare["pairs"][0], "rasterized", settings)
    partial = copy.deepcopy(plan)
    del partial["base"]["storage_dir_name"]
    with pytest.raises(ValueError, match="base block lacks \\['storage_dir_name'\\]"):
        arms.launcher_argv(partial, partial["pairs"][0], "rasterized", settings)
    pinned = copy.deepcopy(plan)
    pinned["base"]["optional_pins"] = ["--u2-handoff"]
    with pytest.raises(ValueError, match="outside the base adapter"):
        arms.launcher_argv(pinned, pinned["pairs"][0], "rasterized", settings)
    other = copy.deepcopy(plan)
    other["base"]["interpreter"] = shutil.which("python3") or "/usr/bin/python3"
    with pytest.raises(ValueError, match="differs from the planned"):
        arms.launcher_argv(other, other["pairs"][0], "rasterized", settings)


def test_launcher_argv_refuses_a_base_root_other_than_the_planned(case, request, no_subprocess, monkeypatch):
    # a plan made on one base never launches on another: the resolver names both roots
    if case["label"] != "in_tree":
        pytest.skip("the drift case points the in-tree plan at the GitLab base")
    old = request.getfixturevalue("old_base_root")
    monkeypatch.setenv("R2P_BASE_ROOT", old.path.as_posix())
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    plan = case["plan"]
    with pytest.raises(ValueError, match="differs from the planned"):
        arms.launcher_argv(plan, plan["pairs"][0], "rasterized", case["settings"])


def test_archived_steps_and_expected_frame_pairs(case):
    # the archive interval comes from the base's own SAVE_INTERVALS through the plan, in integer or JSON string form, and an unknown save mode is refused naming the base modes
    intervals = base.save_intervals(case["profile"])
    assert arms.archived_steps(300, 100, 3, intervals) == [0, 100, 200]
    assert len(arms.archived_steps(2400, 100, 3, intervals)) == 24
    assert arms.archived_steps(2400, 10, 3, intervals) == list(range(0, 2400, 100))
    assert arms.archived_steps(2400, 1, 1, case["block"]["save_intervals"]) == list(range(2400))
    assert arms.archived_steps(300, 100, 0, intervals) == []
    with pytest.raises(ValueError, match="not one of the base save modes"):
        arms.archived_steps(300, 100, max(intervals) + 1, intervals)
    with pytest.raises(ValueError, match="max_steps"):
        arms.archived_steps(0, 100, 3, intervals)
    with pytest.raises(ValueError, match="non-empty mapping"):
        arms.archived_steps(300, 100, 3, {})
    settings = case["settings"]
    expected = int(settings["episodes"]) * len(arms.archived_steps(settings["max_steps"], settings["capture_every"], settings["save_mode"], intervals))
    assert arms.expected_frame_pairs(case["plan"]) == expected == 24
    bare = {key: value for key, value in case["plan"].items() if key != "base"}
    with pytest.raises(ValueError, match="has no base block"):
        arms.expected_frame_pairs(bare)


def test_settings_refuse_more_episodes_than_kept(tmp_path, in_tree_intervals):
    # the base keeps only keep_episodes archives, so verify_arm refuses episodes above keep_episodes with the detected values while equal counts pass the settings check
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, _run_id = _arrange(tmp_path, pair_id)
    with pytest.raises(ValueError, match="episodes=6 exceed keep_episodes=5"):
        arms.verify_arm(arm_root, dict(settings, episodes=6, keep_episodes=5), in_tree_intervals)
    verdict = arms.verify_arm(arm_root, dict(settings, episodes=5, keep_episodes=5), in_tree_intervals)
    assert verdict["accepted"] is False
    assert verdict["counts"]["expected_episodes"] == 5 and verdict["counts"]["expected_frame_pairs"] == 5 * 24
    assert any("run directory missing" in reason for reason in verdict["reasons"])


def test_kill_grace_has_one_definition(monkeypatch):
    # the SIGTERM to SIGKILL grace is read through slurm.kill_grace_s, so the default literal lives in one place and arms carries no copy of it
    assert slurm.KILL_GRACE_KNOB == "R2P_KILL_GRACE_S" and slurm.kill_grace_s() == 60.0
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "5")
    assert slurm.kill_grace_s() == 5.0
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "-1")
    with pytest.raises(ValueError, match="must be non-negative"):
        slurm.kill_grace_s()
    source = Path(arms.__file__).read_text(encoding="utf-8")
    assert slurm.KILL_GRACE_KNOB not in source and "knob_float(\"R2P_KILL_GRACE" not in source
    assert "slurm.kill_grace_s()" in source


def test_arms_names_no_base_launcher_fact():
    # the launcher module, observation source, Kit variables and save intervals now live in base.py only
    source = Path(arms.__file__).read_text(encoding="utf-8")
    for literal in ('"launchers.run_autonomous"', '"truth"', '"OMNI_KIT_ACCEPT_EULA"', "SAVE_INTERVAL_STEPS", "INSPECTION_ROOT", "def base_root(", "def interpreter("):
        assert literal not in source, literal


def test_check_device_index_against_visible_devices():
    # a cuda ordinal outside the exposed devices is refused with the detected count, a non-cuda device string passes through, and a malformed ordinal is refused
    arms._check_device_index("cuda:0", 1)
    arms._check_device_index("cpu", 1)
    with pytest.raises(ValueError, match="ordinal 1 but the allocation exposes 1 device"):
        arms._check_device_index("cuda:1", 1)
    with pytest.raises(ValueError, match="not cuda:<ordinal>"):
        arms._check_device_index("cuda:x", 1)


def test_process_tree_and_liveness_probe_on_real_process(tmp_path):
    # the probe reads our own process tree from /proc, tells a live child from an exited one, and records a None GPU and scheduler block when no uuid or job id is given
    own = arms._process_tree(os.getpid())
    assert own and own[0]["pid"] == os.getpid() and own[0]["state"] in {"R", "S", "D"} and own[0]["cpu_s"] >= 0
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, run_id = _arrange(tmp_path, pair_id)
    paths = arms.arm_paths(arm_root, run_id)
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        probe = arms._liveness_probe(proc, paths, time.time(), None, None)
        assert probe["alive"] is True and probe["pid"] == proc.pid
        assert [entry["pid"] for entry in probe["process_tree"]][0] == proc.pid
        assert probe["process_state"] in {"R", "S", "D"} and probe["tree_cpu_s"] >= 0
        assert probe["gpu"] is None and probe["tree_gpu_mib"] is None and probe["scheduler"] is None
        assert probe["log_bytes"] is None and probe["status_age_s"] is None and probe["newest_image_age_s"] is None
        signals = arms._terminate(proc, 5.0, pair_id, "rasterized")
        assert signals == ["SIGTERM"] and proc.returncode == -15
        after = arms._liveness_probe(proc, paths, time.time(), None, None)
        assert after["alive"] is False and after["process_tree"] == [] and after["process_state"] is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_stream_public_ip_configured_skips_lookup(monkeypatch, no_subprocess):
    # a configured address is returned without any interface lookup
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    assert arms.stream_public_ip() == TEST_STREAM_IP


def test_stream_public_ip_fails_loudly_without_interface(monkeypatch):
    # without a configured address, the real ip tool on a missing interface is a loud failure that names the knob to set
    if shutil.which("ip") is None:
        pytest.skip("ip tool not on PATH")
    monkeypatch.setattr(arms, "_TAILSCALE_INTERFACE", "r2pnosuchif0")
    with pytest.raises(RuntimeError, match="R2P_STREAM_PUBLIC_IP"):
        arms.stream_public_ip()


def test_arm_paths_and_run_id(tmp_path):
    # README section 4 fixes every arm path from pairs/<pair_id>/<arm>, run_id = <pair_id>_<arm> and the storage folder the plan chose
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, run_id = _arrange(tmp_path, pair_id, "path_traced")
    assert arms.arm_run_id(arm_root) == run_id
    paths = arms.arm_paths(arm_root, run_id)
    assert paths["out_dir"] == arm_root / "run" / run_id / "metrics"
    assert paths["storage_root"] == arm_root / "run" / run_id / arms.STORAGE_DIR
    assert arms.arm_paths(arm_root, run_id, base.STORAGE_DIR_CANDIDATES[1])["storage_root"].name == base.STORAGE_DIR_CANDIDATES[1]
    assert paths["retention_root"] == arm_root / "run" and paths["status_json"] == paths["out_dir"] / base.STATUS_FILE
    assert paths["argv_json"].name == arms.ARGV_NAME and paths["receipt"].name == arms.RECEIPT_NAME and paths["session_close_log"].name == arms.SESSION_CLOSE_LOG_NAME
    with pytest.raises(ValueError, match="not one of the base candidates"):
        arms.arm_paths(arm_root, run_id, "captures")
    with pytest.raises(ValueError, match="pairs/<pair_id>/<arm>"):
        arms.arm_run_id(tmp_path / "somewhere" / "rasterized")
    with pytest.raises(ValueError, match="pairs/<pair_id>/<arm>"):
        arms.arm_run_id(tmp_path / "pairs" / pair_id / "raytraced")


def test_verify_arm_accepts_the_real_probe_livestream_arm(probe_arm_roots, in_tree_intervals):
    # the in-tree livestream arm of job 11103 passes every condition with its own settings; its outputs are found through its manifest and its telemetry shows automatic control
    arm_root = probe_arm_roots["livestream"]
    verdict = arms.verify_arm(arm_root, _attempt_settings(arm_root), in_tree_intervals)
    assert verdict["reasons"] == [] and verdict["accepted"] is True
    counts, conditions = verdict["counts"], verdict["conditions"]
    assert (counts["saved_rows"], counts["telemetry_rows"], counts["episode_rows"]) == (300, 300, 1)
    assert (counts["frame_pairs"], counts["expected_frame_pairs"], counts["png_checked"]) == (3, 3, 6)
    assert verdict["control_ownership"]["status"] == base.CONTROL_AUTOMATIC and conditions["manual_controls_attached"] is True
    assert conditions["stream"] is True and conditions["capture_enabled"] is True and conditions["capture_runtime_present"] is True
    assert conditions["simulation_device"] == conditions["planned_device"] == "cuda:0" and conditions["sensor_noise_std"] == 0.0
    assert conditions["episode_termination"] == [{"episode_id": "1", "episode_status": "completed", "termination_reason": "timeout"}]
    assert Path(verdict["paths"]["capture_stream"]).name.startswith(EXPECTED["in_tree"]["capture_prefix"]) and verdict["outputs_found"]["capture_stream"] == "manifest"
    assert verdict["paths"]["status_json"] == (arm_root / "run" / verdict["run_id"] / "metrics" / base.STATUS_FILE).as_posix()
    assert "storage_root" not in verdict["paths"]


def test_verify_arm_rejects_the_real_probe_headless_arm(probe_arm_roots, in_tree_intervals):
    # the in-tree headless arm of job 11109 flew its whole budget but the base disabled capture, which the verdict names with the three manifest fields
    arm_root = probe_arm_roots["headless_cameras"]
    verdict = arms.verify_arm(arm_root, _attempt_settings(arm_root), in_tree_intervals)
    assert verdict["accepted"] is False
    disabled = [reason for reason in verdict["reasons"] if reason.startswith("capture disabled by the base")]
    assert len(disabled) == 1
    assert "config.stream detected False" in disabled[0] and "config.capture.enabled detected False" in disabled[0] and "runtime.group2_capture detected null" in disabled[0]
    assert any("capture image root missing" in reason for reason in verdict["reasons"]) and len(verdict["reasons"]) == 2
    assert verdict["counts"]["saved_rows"] == 300 and verdict["control_ownership"]["status"] == base.CONTROL_AUTOMATIC


def test_verify_arm_accepts_both_v1_arms_through_the_probed_intervals(v1_arm_roots):
    # the GitLab-base arms of job 10451 pass unchanged; without a plan the save intervals come from a profile probe of the base their own argv record names, run once and reused
    settings = _attempt_settings(v1_arm_roots["rasterized"])
    recorded = json.loads((v1_arm_roots["rasterized"] / arms.ARGV_NAME).read_text(encoding="utf-8"))["cwd"]
    if not (Path(recorded) / Path(*base.LAUNCHER_MODULE.split("."))).with_suffix(".py").is_file():
        pytest.skip(f"real artifact absent: the GitLab base {recorded} the v1 arms ran on")
    for label, arm_root in v1_arm_roots.items():
        verdict = arms.verify_arm(arm_root, settings)
        assert verdict["reasons"] == [] and verdict["accepted"] is True, (label, verdict["reasons"])
        assert verdict["control_ownership"]["status"] == base.CONTROL_NOT_RECORDED
        assert verdict["conditions"]["simulation_device"] is None and verdict["conditions"]["manual_controls_attached"] is False
        assert (verdict["counts"]["saved_rows"], verdict["counts"]["frame_pairs"], verdict["counts"]["png_checked"]) == (2400, 24, 48)
        assert Path(verdict["paths"]["capture_stream"]).name.startswith(EXPECTED["old"]["capture_prefix"])
        assert arms.recorded_base_root(arm_root).path.as_posix() == Path(recorded).as_posix()
    assert Path(recorded).as_posix() in arms._PROBED_INTERVALS


def test_verify_arm_names_device_and_early_end(probe_arm_roots, in_tree_intervals):
    # a planned device other than the recorded one, and a run short of its budget, are named with detected and expected values and the episode's own termination reason
    arm_root = probe_arm_roots["livestream"]
    settings = _attempt_settings(arm_root)
    moved = arms.verify_arm(arm_root, dict(settings, device=OTHER_DEVICE), in_tree_intervals)
    assert moved["reasons"] == [f"simulation device detected 'cuda:0' (manifest runtime.simulation_device) differs from the planned {OTHER_DEVICE!r}"]
    unplanned = arms.verify_arm(arm_root, dict(settings, device=""), in_tree_intervals)
    assert unplanned["accepted"] is True and unplanned["conditions"]["planned_device"] is None
    longer = dict(settings, max_steps=settings["max_steps"] + settings["capture_every"])
    short = arms.verify_arm(arm_root, longer, in_tree_intervals)
    early = [reason for reason in short["reasons"] if reason.startswith("saved_rows detected 300 expected ")]
    assert len(early) == 1 and "'termination_reason': 'timeout'" in early[0]
    assert any(reason.startswith("frame pairs detected 3 expected 4") for reason in short["reasons"]) and len(short["reasons"]) == 2


def test_verify_arm_holds_the_recorded_survey_and_conditions_to_the_plan(probe_arm_roots, v1_arm_roots, in_tree_intervals, base_root):
    # the v1.1 livestream arm flew the regional survey on a base that offers no condition flag: conditions pinning directional reject it by name, conditions pinning regions with the flags that base lacks accept it, and a flag passed to a base whose manifest does not record it is missing, never accepted; without planned conditions nothing is held
    all_flags = [flag for _key, flags, _kind, _neutral in base.CONDITION_FLAGS for flag in flags]
    gittemu_like = {"survey_mode_offered": True, "survey_mode_base_default": "regions", "condition_flags_offered": []}
    arm_root = probe_arm_roots["livestream"]
    settings = _attempt_settings(arm_root)
    directional, problems = base.resolve_conditions(gittemu_like, "directional", dict(base.CONDITION_NEUTRAL), base_root.path)
    assert problems == {}
    pinned = arms.verify_arm(arm_root, settings, in_tree_intervals, directional)
    assert pinned["accepted"] is False and pinned["reasons"] == ["planned condition survey_mode: manifest config.survey_mode detected 'regions' expected the planned 'directional' (rule equal); the base flew another survey_mode than the plan pins"]
    statuses = {key: check["status"] for key, check in pinned["conditions"]["planned_checks"].items()}
    assert statuses == {"survey_mode": base.CONDITION_DIFFERS, "observation_delay_steps": base.CONDITION_NOT_RECORDED, "command_delay_steps": base.CONDITION_NOT_RECORDED, "relative_motion": base.CONDITION_NOT_RECORDED, "published_thrusters": base.CONDITION_MATCHED}
    assert pinned["conditions"]["survey_mode"] == "regions" and pinned["conditions"]["survey_mode_planned"] == "directional"
    regions, _problems = base.resolve_conditions(gittemu_like, "regions", dict(base.CONDITION_NEUTRAL), base_root.path)
    assert arms.verify_arm(arm_root, settings, in_tree_intervals, regions)["accepted"] is True
    # had the plan passed the condition flags, a manifest without the delay and motion fields could not show the flight took them
    offered, _problems = base.resolve_conditions({**gittemu_like, "condition_flags_offered": all_flags}, "regions", dict(base.CONDITION_NEUTRAL), base_root.path)
    missing = arms.verify_arm(arm_root, settings, in_tree_intervals, offered)
    assert missing["accepted"] is False and [reason.split(":")[0] for reason in missing["reasons"]] == [f"planned condition {key}" for key in ("observation_delay_steps", "command_delay_steps", "relative_motion")]
    assert all("is absent although the arm passed" in reason for reason in missing["reasons"])
    valves, _problems = base.resolve_conditions({**gittemu_like, "condition_flags_offered": ["--published-thrusters", "--no-published-thrusters"]}, "regions", {**base.CONDITION_NEUTRAL, "published_thrusters": True}, base_root.path)
    assert arms.verify_arm(arm_root, settings, in_tree_intervals, valves)["reasons"] == ["planned condition published_thrusters: manifest mission.thruster_model detected None expected the planned True (rule present); the base flew another published_thrusters than the plan pins"]
    unplanned = arms.verify_arm(arm_root, settings, in_tree_intervals)
    assert unplanned["accepted"] is True and unplanned["conditions"]["planned_checks"] is None
    # the GitLab base writes no survey field and passes no flag, so the inherent directional pin and the neutral values are not recorded there and the arm stays accepted
    inherent, _problems = base.resolve_conditions({"survey_mode_offered": False, "survey_mode_base_default": None, "condition_flags_offered": []}, "directional", dict(base.CONDITION_NEUTRAL), base_root.path)
    v1_root = v1_arm_roots["rasterized"]
    v1 = arms.verify_arm(v1_root, _attempt_settings(v1_root), in_tree_intervals, inherent)
    assert v1["accepted"] is True, v1["reasons"]
    assert {key: check["status"] for key, check in v1["conditions"]["planned_checks"].items()} == {**{key: base.CONDITION_NOT_RECORDED for key in ("survey_mode", "observation_delay_steps", "command_delay_steps", "relative_motion")}, "published_thrusters": base.CONDITION_MATCHED}


def test_verify_arm_older_probe_layouts(tmp_path, latest_run_root, headless_run_root, monkeypatch, in_tree_intervals):
    # the older probe runs still verify: the flat latest-code run at its own 300-step budget, short at the default budget, and the mode_3 layout at its own resolution
    monkeypatch.setenv("R2P_MAX_STEPS", "300")
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "100")
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, run_id = _arrange(tmp_path / "flat", pair_id)
    (arm_root / "run" / run_id).symlink_to(latest_run_root, target_is_directory=True)
    verdict = arms.verify_arm(arm_root, settings, in_tree_intervals)
    assert verdict["reasons"] == [] and verdict["accepted"] is True
    assert (verdict["counts"]["saved_rows"], verdict["counts"]["frame_pairs"], verdict["counts"]["png_checked"]) == (300, 3, 6)
    full = dict(settings, max_steps=2400)
    short = arms.verify_arm(arm_root, full, in_tree_intervals)
    assert any(reason.startswith("saved_rows detected 300 expected 2400") for reason in short["reasons"])
    assert any(reason.startswith("frame pairs detected 3 expected 24") for reason in short["reasons"]) and len(short["reasons"]) == 2
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    small = pairs.scenario_settings()
    arm_root, run_id = _arrange(tmp_path / "mode", streams.pair_id(streams.scenario_digest(small), small["controller"], 0))
    run_dir = arm_root / "run" / run_id
    run_dir.mkdir()
    (run_dir / "metrics").symlink_to(headless_run_root / HEADLESS_METRICS, target_is_directory=True)
    (run_dir / arms.STORAGE_DIR).symlink_to(headless_run_root / arms.STORAGE_DIR, target_is_directory=True)
    verdict = arms.verify_arm(arm_root, small, in_tree_intervals)
    assert verdict["reasons"] == [] and verdict["accepted"] is True
    assert all("/mode_3/" in path for path in verdict["paths"]["step_dirs"]) and verdict["counts"]["png_checked"] == 6
    wrong = arms.verify_arm(arm_root, dict(small, resolution_w=2464, resolution_h=2056), in_tree_intervals)
    assert len([reason for reason in wrong["reasons"] if "size detected 1920x1080 expected 2464x2056" in reason]) == 6 == len(wrong["reasons"])


def test_control_ownership_reasons_on_real_headers(probe_arm_roots, v1_arm_roots):
    # the real job 11103 manifest attached manual controls; read against the real job 10451 header, which has no ownership columns, the arm is named unverifiable, an unread table stays not_recorded, and its own telemetry is automatic with no reason
    keep = (*base.CONTROL_OWNERSHIP, *base.TELEMETRY_KEY_ROLES)
    live = probe_arm_roots["livestream"]
    live_outputs = base.output_map(live / "run" / arms.arm_run_id(live) / "metrics")
    manifest = json.loads(live_outputs["manifest"].read_text(encoding="utf-8"))
    assert base.manifest_field(manifest, "manual_controls") is not None
    old = v1_arm_roots["rasterized"]
    old_header, old_rows = arms._read_table(base.output_map(old / "run" / arms.arm_run_id(old) / "metrics")["telemetry"], keep)
    reasons: list[str] = []
    control = arms._control_ownership(manifest, old_header, old_rows, reasons)
    assert control["status"] == base.CONTROL_VIOLATED and control["details"]["missing_columns"] == list(base.CONTROL_OWNERSHIP)
    assert len(reasons) == 1 and reasons[0].startswith("operator control unverifiable") and ".".join(base.MANIFEST_FIELDS["manual_controls"]) in reasons[0]
    reasons = []
    unread = arms._control_ownership(manifest, None, None, reasons)
    assert unread["status"] == base.CONTROL_NOT_RECORDED and unread["details"]["manual_controls_attached"] is True and reasons == []
    live_header, live_rows = arms._read_table(live_outputs["telemetry"], keep)
    own = arms._control_ownership(manifest, live_header, live_rows, reasons)
    assert own["status"] == base.CONTROL_AUTOMATIC and own["details"]["rows"] == len(live_rows) == 300 and reasons == []


def test_verify_arm_missing_outputs_are_reasons_not_zeros(tmp_path, in_tree_intervals):
    # an arm with no run directory fails every output condition and reports None, never a zero, for what it could not read
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, _run_id = _arrange(tmp_path, pair_id)
    verdict = arms.verify_arm(arm_root, settings, in_tree_intervals)
    assert verdict["accepted"] is False
    joined = "\n".join(verdict["reasons"])
    for fragment in ("run directory missing", "status.json missing", "episodes table missing", "manifest.json missing", "telemetry table missing", "capture image root missing"):
        assert fragment in joined
    counts = verdict["counts"]
    assert counts["saved_rows"] is None and counts["episode_rows"] is None and counts["frame_pairs"] is None and counts["telemetry_rows"] is None
    assert counts["png_checked"] is None and counts["status_state"] is None
    assert verdict["control_ownership"]["status"] == base.CONTROL_NOT_RECORDED


def test_close_decision_and_flight_state_on_real_files(probe_arm_roots, v1_arm_roots, tmp_path):
    # the closed livestream session is never closed again, a base without a session link keeps the v1 exit path, and every real arm ended in a terminal flight state
    live = probe_arm_roots["livestream"]
    live_metrics = live / "run" / arms.arm_run_id(live) / "metrics"
    due, why = arms.close_due(live_metrics)
    assert due is False and "close already requested" in why and "'closed'" in why
    assert base.flight_done(live_metrics)[0] is False
    for arm_root in (probe_arm_roots["headless_cameras"], *v1_arm_roots.values()):
        metrics = arm_root / "run" / arms.arm_run_id(arm_root) / "metrics"
        due, why = arms.close_due(metrics)
        assert due is False and base.SESSION_LINK_FILE in why
        assert base.flight_done(metrics)[0] is True
        state = arms.flight_state_at_exit(metrics / base.STATUS_FILE)
        assert state["terminal"] is True and state["state"] == arms.COMPLETED_STATE
    absent = arms.flight_state_at_exit(tmp_path / base.STATUS_FILE)
    assert absent["terminal"] is False and absent["state"] is None and "missing" in absent["reason"]


def test_session_heartbeat_never_counts_as_progress(probe_arm_roots):
    # session.json kept beating after the flight in job 11103; the progress clock reads only the log, status.json and images, and the heartbeat line reads the session separately
    arm_root = probe_arm_roots["livestream"]
    run_id = arms.arm_run_id(arm_root)
    paths = arms.arm_paths(arm_root, run_id)
    session_file = paths["run_dir"] / base.SESSION_FILE
    newest, newest_path = arms._newest_change(paths)
    assert newest is not None and Path(newest_path).name != base.SESSION_FILE
    assert session_file.stat().st_mtime > newest
    now = time.time()
    heartbeat = arms._session_heartbeat(paths["out_dir"], now)
    state = json.loads(session_file.read_text(encoding="utf-8"))
    assert heartbeat["state"] == state["state"] and heartbeat["age_s"] == round(now - state["updated_at"], 1)
    assert arms._session_heartbeat(arms.arm_paths(probe_arm_roots["headless_cameras"], run_id)["out_dir"], now) == {"state": None, "age_s": None}


def _tree_state(root: Path) -> dict:
    """We record every file under ROOT by relative path with its size, modification time and sha256."""
    state = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            state[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
    return state


def test_close_request_records_the_base_refusal_and_never_retries(probe_arm_roots, base_root, scratch_tmp_root):
    # the base's own close command refuses the session job 11103 already closed; the arm records argv, exit status, output tail and delay after the flight, marks no retry, and the real evidence stays byte-identical
    live = probe_arm_roots["livestream"]
    run_id = arms.arm_run_id(live)
    real = arms.arm_paths(live, run_id)
    before = _tree_state(real["run_dir"])
    paths = dict(real, launcher_log=scratch_tmp_root / arms.LOG_NAME, session_close_log=scratch_tmp_root / arms.SESSION_CLOSE_LOG_NAME)
    env, _subset = base.child_env(base_root)
    status_age = time.time() - real["status_json"].stat().st_mtime
    # a real idle process stands in only for the liveness line before the close, never for launcher output
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        record = arms._request_close(proc, paths, time.time(), live.parent.name, live.name, None, None, {"base_root": base_root, "env": env}, "status 'completed' and session idle")
    finally:
        proc.kill()
        proc.wait()
    assert record["outcome"] == "refused" and record["exit_status"] not in (0, None) and record["retried"] is False
    assert record["argv"][-4:] == [base.COMMAND_FLAG, base.SESSION_CLOSE_COMMAND, base.CONTROL_DIR_FLAG, real["out_dir"].as_posix()]
    if base_root.source == base.SOURCE_IN_TREE:
        assert any("The interactive session has ended" in line for line in record["output_tail"]), record["output_tail"]
    assert record["delay_after_flight_s"] >= round(status_age) - 1 and record["liveness_before_close"]["alive"] is True
    assert record["flight_done_reason"] == "status 'completed' and session idle" and Path(record["log"]) == paths["session_close_log"]
    assert paths["session_close_log"].is_file() and record["session_after"]["state"] == record["session_before"]["state"] == "closed"
    assert arms.lifecycle_of(None, record, arms.flight_state_at_exit(real["status_json"])) == arms.LIFECYCLE_EXITED
    # a launcher the stall window ends after this failed close names the base's refusal, not a bare stall
    cause = arms._close_cause(record)
    assert cause.startswith("the harness close request failed") and "close outcome 'refused'" in cause and f"exit_status {record['exit_status']}" in cause
    assert repr(record["output_tail"][-1]) in cause and str(paths["session_close_log"]) in cause
    assert _tree_state(real["run_dir"]) == before


def test_log_tail_reads_the_last_lines_of_a_real_launcher_log(probe_arm_roots, monkeypatch, tmp_path):
    # the receipt tail is the last R2P_LOG_TAIL_LINES lines of the real job 11103 launcher log with tabs replaced, a missing log yields a note and a zero count is refused
    log = probe_arm_roots["livestream"].parents[2] / arms.LOG_NAME
    if not log.is_file():
        pytest.skip(f"real artifact absent: {log}")
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    assert arms.log_tail(log) == [line.replace("\t", " ") for line in lines[-20:]]
    monkeypatch.setenv("R2P_LOG_TAIL_LINES", "5")
    assert arms.log_tail(log) == [line.replace("\t", " ") for line in collections.deque(lines, maxlen=5)]
    assert arms.log_tail(tmp_path / arms.LOG_NAME) == [f"no launcher log at {tmp_path / arms.LOG_NAME}"]
    monkeypatch.setenv("R2P_LOG_TAIL_LINES", "0")
    with pytest.raises(ValueError, match="must be at least 1"):
        arms.log_tail(log)


def test_receipt_round_trip_and_required_keys(tmp_path):
    # the receipt carries every contract key, is written atomically and reads back unchanged; an absent receipt reads as None
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, run_id = _arrange(tmp_path, pair_id)
    assert arms.load_receipt(arm_root) is None
    receipt = {
        "pair_id": pair_id, "arm": "rasterized", "run_id": run_id, "wall_s": 12.5, "exit_status": 0,
        "started_utc": "2026-10-04T00:00:00Z", "ended_utc": "2026-10-04T00:00:12Z", "accepted": False,
        "reasons": ["status.json missing"], "paths": {"arm_root": arm_root.as_posix()}, "lifecycle": None,
    }
    path = arms.write_receipt(arm_root, receipt)
    assert path == arm_root / arms.RECEIPT_NAME
    assert json.loads(path.read_text(encoding="utf-8")) == receipt
    assert arms.load_receipt(arm_root) == receipt
    assert not list(arm_root.glob(".arm_receipt.json.*"))
    with pytest.raises(ValueError, match="required keys"):
        arms.write_receipt(arm_root, {"pair_id": "x"})


@pytest.mark.parametrize("umask_bits, expected_mode", [(0o002, 0o664), (0o022, 0o644)])
def test_receipt_and_argv_writer_honor_the_umask(tmp_path, umask_bits, expected_mode):
    # receipts and launcher.argv.json share one writer, which creates files under the umask instead of mkstemp's owner-only 0600, so teammates can read an attempt
    settings = pairs.scenario_settings()
    pair_id = streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0)
    arm_root, run_id = _arrange(tmp_path, pair_id)
    receipt = {
        "pair_id": pair_id, "arm": "rasterized", "run_id": run_id, "wall_s": 1.0, "exit_status": 0,
        "started_utc": "2026-10-04T00:00:00Z", "ended_utc": "2026-10-04T00:00:01Z", "accepted": False,
        "reasons": ["status.json missing"], "paths": {"arm_root": arm_root.as_posix()}, "lifecycle": None,
    }
    previous = os.umask(umask_bits)
    try:
        path = arms.write_receipt(arm_root, receipt)
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == expected_mode, oct(path.stat().st_mode & 0o777)
    assert json.loads(path.read_text(encoding="utf-8")) == receipt
    assert not list(arm_root.glob(".arm_receipt.json.*"))


def test_run_arm_refuses_outside_slurm_job(use_case_base, no_subprocess, monkeypatch):
    # GPU access comes from the scheduler, so run_arm stops before creating anything or touching nvidia-smi when SLURM_JOB_ID is unset
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    plan = use_case_base["plan"]
    with pytest.raises(RuntimeError, match="SLURM_JOB_ID is unset"):
        arms.run_arm(plan, plan["pairs"][0], "rasterized", use_case_base["settings"])
    assert not ATTEMPT.exists()


def test_argv_digest_is_the_validators_and_a_changed_knob_is_refused(use_case_base, no_subprocess, monkeypatch):
    # our argv digest equals the one the base validator recorded for every mode and arm; once the plan carries its dry validation, a launch mode, Factory root or stream knob other than the planned one is refused before anything launches
    case = use_case_base
    plan, settings, validation = case["plan"], case["settings"], case["validation"]
    pair = plan["pairs"][0]
    for label, spec in case["specs"].items():
        assert arms.argv_sha256(spec["argv"]) == spec["argv_sha256"] == validation[label]["argv_sha256"], label
    assert plan["knob_snapshot"]["R2P_LAUNCH_MODE"] == PLANNED_MODE and plan["knob_snapshot"]["R2P_FACTORY_ROOT"] == ""
    monkeypatch.setenv("R2P_LAUNCH_MODE", "headless_cameras")
    with pytest.raises(ValueError, match=f"argv_sha256 detected .* differs from the planned .*launch mode now 'headless_cameras' against the plan's R2P_LAUNCH_MODE='{PLANNED_MODE}'"):
        arms.launcher_argv(plan, pair, "rasterized", settings)
    monkeypatch.setenv("R2P_LAUNCH_MODE", PLANNED_MODE)
    effective = validation[f"{PLANNED_MODE}/rasterized"]["factory_root_effective"]
    monkeypatch.setenv("R2P_FACTORY_ROOT", effective)
    with pytest.raises(ValueError, match=f"factory root now '{re.escape(effective)}' against the plan's R2P_FACTORY_ROOT=''"):
        arms.launcher_argv(plan, pair, "path_traced", settings)
    monkeypatch.delenv("R2P_FACTORY_ROOT")
    monkeypatch.setenv("R2P_STREAM_SIGNAL_PORT", OTHER_SIGNAL_PORT)
    with pytest.raises(ValueError, match=f"kit_args now .*signalPort={OTHER_SIGNAL_PORT}"):
        arms.launcher_argv(plan, pair, "rasterized", settings)
    monkeypatch.delenv("R2P_STREAM_SIGNAL_PORT")
    assert arms.launcher_argv(plan, pair, "rasterized", settings)["argv_sha256_planned"] is not None
    unjudged = copy.deepcopy(plan)
    del unjudged["base"][pairs.DRY_VALIDATION_KEY]["arms"][f"{pair['pair_id']}_rasterized"]
    with pytest.raises(ValueError, match="has no argv_sha256 for"):
        arms.launcher_argv(unjudged, unjudged["pairs"][0], "rasterized", settings)
    assert arms.launcher_argv(_draft(plan), pair, "rasterized", settings)["argv_sha256_planned"] is None
    # run_arm refuses a draft plan before it reads the scheduler, because only a validated argv may launch
    with pytest.raises(ValueError, match=f"base block lacks \\['{pairs.DRY_VALIDATION_KEY}'\\]"):
        arms.run_arm(_draft(plan), pair, "rasterized", settings)
    assert not ATTEMPT.exists()


def test_verify_arm_probes_the_base_its_argv_record_names(case, probe_arm_roots, scratch_tmp_root, tmp_path):
    # without plan intervals the base comes from the arm's own argv record: the probe arm names the in-tree base through its cwd, a v1.1 record names its base root and source, and an arm with no record falls back to the configured base
    live = probe_arm_roots["livestream"]
    recorded = arms.recorded_base_root(live)
    assert recorded.path.as_posix() == json.loads((live / arms.ARGV_NAME).read_text(encoding="utf-8"))["cwd"] and recorded.source == base.SOURCE_KNOB
    verdict = arms.verify_arm(live, _attempt_settings(live))
    assert verdict["accepted"] is True and recorded.path.as_posix() in arms._PROBED_INTERVALS
    plan = case["plan"]
    spec = case["specs"][f"{PLANNED_MODE}/rasterized"]
    arm_root = scratch_tmp_root / "pairs" / plan["pairs"][0]["pair_id"] / "rasterized"
    arms.write_argv(arm_root, spec)
    written = arms.recorded_base_root(arm_root)
    assert (written.path, written.source) == (case["root"].path, case["root"].source)
    settings = pairs.scenario_settings()
    bare, _run_id = _arrange(tmp_path, streams.pair_id(streams.scenario_digest(settings), settings["controller"], 0))
    assert arms.recorded_base_root(bare) is None


def test_close_is_not_sent_to_a_launcher_that_already_exited(probe_arm_roots, scratch_tmp_root):
    # a launcher gone between the poll and the close decision gets no close command; the record says not_sent and the lifecycle falls through to the flight state at exit
    live = probe_arm_roots["livestream"]
    real = arms.arm_paths(live, arms.arm_run_id(live))
    before = _tree_state(real["run_dir"])
    paths = dict(real, launcher_log=scratch_tmp_root / arms.LOG_NAME, session_close_log=scratch_tmp_root / arms.SESSION_CLOSE_LOG_NAME)
    # a real process that has already ended stands in only for the liveness probe, never for launcher output
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    proc.kill()
    proc.wait()
    record = arms._request_close(proc, paths, time.time(), live.parent.name, live.name, None, None, {"base_root": None, "env": None}, "status 'completed' and session idle")
    assert record["outcome"] == arms.CLOSE_NOT_SENT and record["argv"] is None and record["exit_status"] is None and record["retried"] is False
    assert record["liveness_before_close"]["alive"] is False and f"pid {proc.pid} already exited" in record["reason"]
    assert not paths["session_close_log"].exists()
    assert arms.lifecycle_of(None, record, arms.flight_state_at_exit(real["status_json"])) == arms.LIFECYCLE_EXITED
    assert _tree_state(real["run_dir"]) == before


def test_unsettled_close_outcome_is_resolved_from_the_session_latch(probe_arm_roots):
    # an unknown or errored close counts as the harness's close only when read-only evidence shows the latch: the record's own session_after or the session read at exit; job 11103 left the latch, job 11109 links no session
    live = probe_arm_roots["livestream"]
    live_session = base.session_state(live / "run" / arms.arm_run_id(live) / "metrics")
    assert live_session["linked"] is True and live_session["close_requested"] is True
    terminal = arms.flight_state_at_exit(live / "run" / arms.arm_run_id(live) / "metrics" / base.STATUS_FILE)
    for outcome in arms.CLOSE_UNSETTLED_OUTCOMES:
        by_record = {"outcome": outcome, "session_after": live_session}
        assert "session_after.close_requested true" in arms.close_resolution(by_record)
        assert arms.lifecycle_of(None, by_record, terminal) == arms.LIFECYCLE_CLOSED
        bare = {"outcome": outcome}
        assert "read at launcher exit" in arms.close_resolution(bare, live_session)
        assert arms.lifecycle_of(None, bare, terminal, live_session) == arms.LIFECYCLE_CLOSED
        assert arms.close_resolution(bare) is None and arms.lifecycle_of(None, bare, terminal) == arms.LIFECYCLE_EXITED
    headless = probe_arm_roots["headless_cameras"]
    unlinked = base.session_state(headless / "run" / arms.arm_run_id(headless) / "metrics")
    assert unlinked["linked"] is False and arms.close_resolution({"outcome": "unknown"}, unlinked) is None
    # a refused close is settled already, so the latch left by an earlier close never relabels it
    assert arms.close_resolution({"outcome": "refused", "session_after": live_session}, live_session) is None
    assert arms.lifecycle_of(None, {"outcome": "refused", "session_after": live_session}, terminal, live_session) == arms.LIFECYCLE_EXITED


def test_abandon_arm_ends_the_launcher_and_writes_a_rejecting_receipt(use_case_base, no_subprocess, scratch_tmp_root):
    # when supervision raises, the launcher's process group is probed and ended before the error propagates, and the receipt names the error with lifecycle terminated_by_harness
    case = use_case_base
    plan = case["plan"]
    spec = arms.launcher_argv(plan, plan["pairs"][0], "rasterized", case["settings"])
    arm_root = scratch_tmp_root / "pairs" / spec["pair_id"] / spec["arm"]
    paths = arms.arm_paths(arm_root, spec["run_id"], spec["storage_dir_name"])
    paths["retention_root"].mkdir(parents=True)
    supervision = arms.supervision_knobs()
    # a real process in its own session stands in only for the process group run_arm must end, never for launcher output
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        receipt = arms._abandon_arm(proc, paths, spec, time.time(), "2026-10-05T00:00:00Z", None, None, None, supervision, None, KeyboardInterrupt("operator interrupt"))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == -15 and receipt["terminated"] is True and receipt["termination"]["signals"] == ["SIGTERM"]
    assert receipt["termination"]["probe"]["alive"] is True and receipt["termination"]["cause"] == "KeyboardInterrupt: operator interrupt"
    assert receipt["lifecycle"] == arms.LIFECYCLE_TERMINATED and receipt["accepted"] is False and receipt["supervision_error"] == "KeyboardInterrupt: operator interrupt"
    assert len(receipt["reasons"]) == 1 and "harness supervision raised KeyboardInterrupt: operator interrupt" in receipt["reasons"][0] and "the harness ended the launcher" in receipt["reasons"][0]
    assert arms.load_receipt(arm_root) == json.loads(json.dumps(receipt, default=str)) and receipt["argv_sha256"] == spec["argv_sha256"]
    assert receipt["launcher_log_tail"] == [f"no launcher log at {paths['launcher_log']}"]
    assert set(arms.RECEIPT_REQUIRED) <= set(receipt) and not ATTEMPT.exists()


def _cadence_lines(out: str, pair_id: str) -> list[str]:
    """We keep the supervision lines one cadence case printed, in order."""
    return [line for line in out.splitlines() if line.startswith("arm ") and f"pair_id={pair_id} " in line]


def test_supervise_paces_the_progress_line_and_prints_it_on_exit(scratch_tmp_root, monkeypatch, capsys):
    # a real short process with no arm files yet: the first poll prints, the paced polls stay silent, the exit prints a progress line before the exited line, and a cadence of zero prints at every poll
    paths = arms.arm_paths(scratch_tmp_root / "arm", "cadence_run")
    proc = subprocess.Popen(["sleep", "1.5"], stdin=subprocess.DEVNULL, start_new_session=True)
    outcome = arms._supervise(proc, paths, time.time(), CADENCE_POLL_S, CADENCE_STALL_S, CADENCE_GRACE_S, "cadence_paced", "rasterized", print_s=CADENCE_PRINT_S)
    paced = _cadence_lines(capsys.readouterr().out, "cadence_paced")
    # print_s omitted reads R2P_PROGRESS_PRINT_S, the value run_arm passes from supervision_knobs
    monkeypatch.setenv(base.PROGRESS_PRINT_KNOB, "0")
    assert arms.supervision_knobs()["progress_print_s"] == 0.0
    proc_every = subprocess.Popen(["sleep", "1.5"], stdin=subprocess.DEVNULL, start_new_session=True)
    arms._supervise(proc_every, paths, time.time(), CADENCE_POLL_S, CADENCE_STALL_S, CADENCE_GRACE_S, "cadence_every", "rasterized")
    every = _cadence_lines(capsys.readouterr().out, "cadence_every")
    print(f"supervise cadence paced_lines={len(paced)} every_progress={sum(line.startswith('arm progress') for line in every)} poll_s={CADENCE_POLL_S} print_s={CADENCE_PRINT_S}", flush=True)
    assert outcome == {"termination": None, "session_close": None} and proc.returncode == 0 == proc_every.returncode
    assert [line.split(" pair_id=")[0] for line in paced] == ["arm progress", "arm progress", "arm exited"], paced
    assert sum(line.startswith("arm progress") for line in every) >= 5 and every[-1].startswith("arm exited")


def test_supervise_prints_progress_before_raising_on_a_stop(scratch_tmp_root, capsys):
    # the stop event set between paced prints still gets its progress line before ArmInterrupted leaves the loop
    paths = arms.arm_paths(scratch_tmp_root / "arm", "cadence_run")
    stop = threading.Event()
    timer = threading.Timer(CADENCE_EVENT_S, stop.set)
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    timer.start()
    try:
        with pytest.raises(arms.ArmInterrupted, match="cli run was interrupted while pair_id=cadence_stop arm=path_traced"):
            arms._supervise(proc, paths, time.time(), CADENCE_POLL_S, CADENCE_STALL_S, CADENCE_GRACE_S, "cadence_stop", "path_traced", stop=stop, print_s=CADENCE_PRINT_S)
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
    lines = _cadence_lines(capsys.readouterr().out, "cadence_stop")
    print(f"supervise stop lines={len(lines)} last={lines[-1][:80] if lines else None}", flush=True)
    assert len(lines) == 2 and all(line.startswith("arm progress") for line in lines), lines
    assert "elapsed=0s" in lines[0] and "elapsed=0s" not in lines[1]


def test_supervise_prints_progress_before_judging_a_stall(scratch_tmp_root, capsys):
    # a live process that writes nothing passes the stall window between paced prints; the stall poll prints its progress line, then the liveness line, and the process is ended
    paths = arms.arm_paths(scratch_tmp_root / "arm", "cadence_run")
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        outcome = arms._supervise(proc, paths, time.time(), CADENCE_POLL_S, CADENCE_EVENT_S, CADENCE_GRACE_S, "cadence_stall", "rasterized", print_s=CADENCE_PRINT_S)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    lines = _cadence_lines(capsys.readouterr().out, "cadence_stall")
    print(f"supervise stall lines={[line.split(' pair_id=')[0] for line in lines]}", flush=True)
    kinds = [line.split(" pair_id=")[0] for line in lines]
    assert kinds[:3] == ["arm progress", "arm progress", "arm liveness"], kinds
    assert int(PROGRESS_IDLE.search(lines[0]).group(1)) == 0 and int(PROGRESS_IDLE.search(lines[1]).group(1)) >= 1
    assert outcome["termination"]["signals"] == ["SIGTERM"] and outcome["termination"]["probe"]["alive"] is True and proc.returncode == -15


def _stop_only(value: bool) -> dict:
    """We plan the one stop_on_coverage_target dimension at VALUE on a base that does not offer it, the record a plan of that base would carry for it."""
    record, _problems = base.resolve_dimensions({}, [] if value is False else [[base.STOP_DIMENSION_KEY, value]], "test")
    return {"items": {base.STOP_DIMENSION_KEY: record["items"][base.STOP_DIMENSION_KEY]}, "non_neutral": [base.STOP_DIMENSION_KEY] if value else []}


def test_verify_arm_counts_each_episodes_flown_steps_only_under_a_stop_on_plan(probe_arm_roots, in_tree_intervals):
    # the livestream arm of job 11103 flew its whole 300 steps to the timeout before the stop existed: held to a stop-on plan it keeps its counts, reads its flown steps from its own
    # episodes.csv and is refused by name for the stop its base did not offer; held to the stop off it is accepted with the counts and receipt keys of every earlier version
    arm_root = probe_arm_roots["livestream"]
    settings = _attempt_settings(arm_root)
    off = arms.verify_arm(arm_root, settings, in_tree_intervals, dimensions=_stop_only(False))
    assert off["accepted"] is True and off["reasons"] == [] and "flown_steps" not in off["counts"]
    assert off["conditions"]["dimension_checks"][base.STOP_DIMENSION_KEY]["status"] == base.CONDITION_MATCHED
    on = arms.verify_arm(arm_root, settings, in_tree_intervals, dimensions=_stop_only(True))
    assert on["reasons"] == ["planned dimension stop_on_coverage_target: manifest config.stop_on_coverage_target is absent and the base does not offer it, so it flew the inherent False, expected the planned True"]
    assert on["counts"]["flown_steps"] == {"1": 300} and {key: on["counts"][key] for key in ("expected_rows", "expected_frame_pairs", "saved_rows", "frame_pairs")} == {key: off["counts"][key] for key in ("expected_rows", "expected_frame_pairs", "saved_rows", "frame_pairs")}
    # the reason texts of the planned budget hold when the stop is off, and name the flown steps when it is on
    longer = dict(settings, max_steps=settings["max_steps"] + settings["capture_every"])
    short_off = arms.verify_arm(arm_root, longer, in_tree_intervals, dimensions=_stop_only(False))
    assert [reason.split(" (")[0] for reason in short_off["reasons"]] == ["saved_rows detected 300 expected 400", "frame pairs detected 3 expected 4"]
    assert "(episodes 1 x max_steps 400)" in short_off["reasons"][0] and "(episodes 1 x archived steps 4 at capture_every " in short_off["reasons"][1]
    short_on = arms.verify_arm(arm_root, longer, in_tree_intervals, dimensions=_stop_only(True))
    assert short_on["counts"]["flown_steps"] == {"1": 400}
    assert any(reason.startswith("saved_rows detected 300 expected 400 (the flown steps {'1': 400} of 1 episodes under stop_on_coverage_target, each at most max_steps 400)") for reason in short_on["reasons"])
    assert any(reason.startswith("telemetry episode 1 rows detected 300 ending at step 300, expected 400 rows ending at step 400") for reason in short_on["reasons"])
    assert any(reason.startswith("frame pairs detected 3 expected 4 (the archived steps below each episode's flown steps {'1': 400} under stop_on_coverage_target") for reason in short_on["reasons"])


def test_flown_telemetry_and_stop_columns_are_read_from_real_tables(probe_arm_roots):
    # the real job 11103 tables: its episodes.csv carries every stop column, an episode flown to step 300 holds 300 telemetry rows ending at 300, and a flown step the rows do not reach is named
    outputs = base.output_map(probe_arm_roots["livestream"] / "run" / arms.arm_run_id(probe_arm_roots["livestream"]) / "metrics")
    header, rows = arms._read_table(outputs["episodes"])
    reasons: list[str] = []
    assert arms._stop_flown_steps(header, rows, 300, reasons) == {1: 300} and reasons == []
    stripped = [column for column in header if column != "time_to_coverage_target_s"]
    assert arms._stop_flown_steps(stripped, rows, 300, reasons) == {} and len(reasons) == 1 and reasons[0].startswith("episodes table stop columns unresolved under stop_on_coverage_target: resolve_roles: missing roles [('time_to_coverage_target_s'")
    keep = tuple(alias for role in base.TELEMETRY_KEY_ROLES for alias in base.TELEMETRY_ROLES[role])
    telemetry_header, telemetry_rows = arms._read_table(outputs["telemetry"], keep)
    reasons = []
    arms._check_flown_telemetry(telemetry_header, telemetry_rows, {1: 300}, 1, 300, reasons)
    assert reasons == []
    arms._check_flown_telemetry(telemetry_header, telemetry_rows, {1: 250}, 1, 300, reasons)
    assert reasons == ["telemetry episode 1 rows detected 300 ending at step 300, expected 250 rows ending at step 250, its flown steps under stop_on_coverage_target"]
    reasons = []
    arms._check_flown_telemetry(telemetry_header, telemetry_rows, {}, 2, 300, reasons)
    assert reasons == ["telemetry episode 2 rows detected 0 ending at step None, expected 300 rows ending at step 300, its flown steps under stop_on_coverage_target"]


def test_verify_arm_accepts_the_real_arms_of_a_stop_on_attempt(stop_attempt):
    # design item 3: every arm of the collected stop-on attempt is accepted again from its own outputs, each episode that ended mission_success counted to its own flown step below max_steps with its frame pairs at 0..N-1, and every other episode to max_steps
    plan = pairs.load_plan(stop_attempt / "plan.json")
    block = plan[pairs.BASE_KEY]
    assert base.stop_on_target(block[pairs.DIMENSIONS_KEY]) is True
    max_steps = int(plan["settings"]["max_steps"])
    stopped = 0
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            verdict = arms.verify_arm(Path(arm["arm_root"]), plan["settings"], block["save_intervals"], block[pairs.CONDITIONS_KEY], block[pairs.DIMENSIONS_KEY])
            assert verdict["accepted"] is True, (arm["run_id"], verdict["reasons"])
            ends = {int(item["episode_id"]): item["termination_reason"] for item in verdict["conditions"]["episode_termination"]}
            flown = {int(episode): steps for episode, steps in verdict["counts"]["flown_steps"].items()}
            for episode, reason in ends.items():
                assert (flown[episode] < max_steps) is (reason == base.STOP_END_REASON), (arm["run_id"], episode, reason, flown[episode])
            stopped += sum(1 for reason in ends.values() if reason == base.STOP_END_REASON)
            counts = verdict["counts"]
            assert counts["saved_rows"] == counts["telemetry_rows"] == counts["expected_rows"] == sum(flown.values()) and counts["frame_pairs"] == counts["expected_frame_pairs"]
    assert stopped >= 1, "the stop-on attempt holds no episode that ended at its coverage target"
