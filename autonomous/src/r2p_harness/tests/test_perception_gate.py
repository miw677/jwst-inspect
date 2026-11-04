"""We test version 1.4's perception-gated dwell on the harness side, with version 1.5's flown steps of a plan that stops at the coverage target: the policy table and modes, gated plans built and dry-validated on the real base with a calibration fitted on the real v3 ladder scoring, the plan loader's gate checks, the arm argv, the manifest normalization, the calibration, the firewall's source checks on the real base and the explained-divergence rule; the checks of a flown gated attempt skip by name until R2P_TEST_GATE_ATTEMPT names one."""

from __future__ import annotations

import ast
import copy
import csv
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest

from r2p_harness import arms, base, cli, divergence, export, firewall, knobs, pairs, perception, perception_gate, streams, validate

USER = getpass.getuser()
SCRATCH_ROOT = Path(f"/data/scratch/{USER}/jwst_output/r2p_harness")
SCRATCH_TEST_BASE = SCRATCH_ROOT / "_pytest"
ATTEMPT = SCRATCH_ROOT / "r2p_20261004T000000Z_deadbeef"
# the v3 worker-ladder attempt (Slurm job 27323) scored by cli perception (job 27360): the calibration source of these tests
LADDER = Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{USER}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
# the archived version 1.3 file-modes attempt (job 26804), whose plan must still load
MODES_PLAN = Path(os.environ.get("R2P_TEST_MODES_PLAN") or "/data/groups/autonomous/runs/g3-08_v13_75b8fbd_modes/w2_job26804/plan.json")
# a gated attempt flown on the GPU and collected (proof runs J2 and J3), absent until one exists
GATE_ATTEMPT = os.environ.get("R2P_TEST_GATE_ATTEMPT", "")
# a folder holding the five attempts of one gate pilot (proof run J3), read only; each attempt's role is read from its plan
GATE_PILOT = os.environ.get("R2P_TEST_GATE_PILOT", "")
# the J3 attempts, whose reviewed counts (J5 review) the pilot tests assert when the folder holds exactly them
J3_ATTEMPTS = {"default": "r2p_20261027T182813Z_3d0fd88d", "shadow": "r2p_20261027T182816Z_33f8ee17", "treatment": "r2p_20261027T182819Z_3034f9fa", "null_1": "r2p_20261027T182822Z_c5c8b66b", "null_2": "r2p_20261027T182825Z_4732272d"}
GATED = "scripted_gated_dwell"
SETTING_KNOBS = {
    "scene_source": "R2P_SCENE_SOURCE", "group1_scene_mode": "R2P_GROUP1_SCENE_MODE", "controller": "R2P_CONTROLLER", "checkpoint": "R2P_CHECKPOINT",
    "episodes": "R2P_EPISODES", "max_steps": "R2P_MAX_STEPS", "abort_every": "R2P_ABORT_EVERY", "abort_trigger_step": "R2P_ABORT_TRIGGER_STEP",
    "display_speed": "R2P_DISPLAY_SPEED", "capture_every": "R2P_CAPTURE_EVERY", "pt_spp": "R2P_PT_SPP", "save_mode": "R2P_SAVE_MODE",
    "keep_episodes": "R2P_KEEP_EPISODES", "device": "R2P_DEVICE",
}
CLEARED = (*SETTING_KNOBS.values(), "R2P_RESOLUTION", "R2P_CONFIG_SET", "R2P_SEED_MAX", "JWST_PROJECT_SEED", "R2P_RUN_ROOT", "R2P_LAUNCH_MODE", "R2P_FACTORY_ROOT",
           "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
           "R2P_ARM_WORKERS", *perception_gate.KNOB_NAMES, *perception_gate.SHARED_PERCEPTION_KNOBS, "R2P_GATE_PROBLEMS_LISTED")


def _clear(mp) -> None:
    """We clear every scenario, launch and gate knob so the documented defaults apply."""
    for name in CLEARED:
        mp.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    _clear(monkeypatch)


def _require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"real artifact absent: {path}")
    return path


def _git_record(root: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()
    prefix = git("rev-parse", "--show-prefix").rstrip("/")
    return {"commit": git("rev-parse", "HEAD"), "prefix": prefix, "subtree": git("rev-parse", f"HEAD:{prefix}")}


@pytest.fixture(scope="module")
def probed(base_root) -> dict:
    """We probe the base under test once: tree digest, profile, storage guard and git record."""
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        settings = pairs.scenario_settings()
    scratch = SCRATCH_TEST_BASE / f"gate_{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True)
    try:
        storage = base.run_probe(base_root, "storage", {"scratch": scratch.as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"root": base_root, "tree": base.tree_digest(base_root), "profile": base.run_probe(base_root, "profile"), "storage": storage, "git": _git_record(base_root.path)}


def _block(probed: dict) -> dict:
    return pairs.base_block(probed["root"], probed["tree"], probed["profile"], probed["storage"], probed["git"], "base_profile.json")


def _inputs(probed: dict) -> dict:
    return {"tree": probed["tree"], "profile": probed["profile"]}


def _complete(draft: dict, root) -> dict:
    """We dry-validate a draft plan through the real base validator and attach the verdict."""
    argvs = {arm["run_id"]: arms.launcher_argv(draft, pair, arm["arm"], draft["settings"])["argv"] for pair in draft["pairs"] for arm in pair["arms"]}
    return pairs.attach_dry_validation(draft, pairs.dry_validation_block(draft, base.run_probe(root, "validate", {"argvs": argvs})))


@pytest.fixture(scope="module")
def calibration() -> Path:
    """We fit a real calibration on the ladder attempt's sealed scoring with the documented gate defaults, under the member's scratch."""
    _require(LADDER / "perception" / "deeplabv3_r50_s1_g2_squash" / "tables" / "frames.csv")
    out = SCRATCH_TEST_BASE / f"gatecal_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        path = perception_gate.calibrate(LADDER, pairs.load_plan(LADDER / "plan.json"), None, out.as_posix())
    yield path
    shutil.rmtree(out, ignore_errors=True)


def _gate_env(mp, calibration: Path) -> None:
    """We name the ladder calibration and allow its conditions: it was fitted on jwst_eval with the production render profile, while these plans fly the documented defaults."""
    mp.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
    mp.setenv("R2P_GATE_ALLOW_CROSS_CONDITION", "1")


def _ladder_knobs(mp) -> None:
    """We set the scenario knobs to the ladder plan's own settings, so a plan of them derives the ladder's pair ids and seeds."""
    settings = pairs.load_plan(LADDER / "plan.json")["settings"]
    for key, name in SETTING_KNOBS.items():
        mp.setenv(name, str(settings[key]))
    mp.setenv("R2P_RESOLUTION", f"{settings['resolution_w']} {settings['resolution_h']}")
    mp.setenv("R2P_CONFIG_SET", ";".join(f"{field}={json.dumps(value)}" for field, value in settings.get(pairs.CONFIG_SET_KEY, [])))


def test_policy_table_keeps_the_ungated_entries_and_adds_the_gated_dwell():
    assert pairs.HARNESS_VERSION == "1.5"
    assert pairs.POLICIES["scripted"] == {"policy_kind": "scripted", "consumes_images": False}
    assert pairs.POLICIES["bc"] == {"policy_kind": "learned", "consumes_images": False}
    assert pairs.POLICIES["ppo"] == {"policy_kind": "learned", "consumes_images": False}
    assert pairs.POLICIES[GATED]["consumes_images"] is True and pairs.POLICIES[GATED]["navigation_source"] == "truth"
    assert pairs.SUPPORTED_POLICIES == ("scripted", GATED)
    assert [name for name in pairs.POLICIES if pairs.is_gated(name)] == [GATED]
    assert {name: pairs.base_controller(name) for name in pairs.POLICIES} == {"scripted": "scripted", "bc": "bc", "ppo": "ppo", GATED: "scripted"}


@pytest.mark.parametrize("consumes, gate, expected", [
    (False, None, "closed_loop_null"),
    (True, None, "closed_loop"),
    (True, {"enforce": True, "streams_knob": "own"}, "closed_loop"),
    (True, {"enforce": False, "streams_knob": "own"}, "closed_loop_null"),
    (True, {"enforce": True, "streams_knob": "rasterized"}, "closed_loop_null"),
    (True, {"enforce": True, "streams_knob": "path_traced"}, "closed_loop_null"),
])
def test_plan_mode_table(consumes, gate, expected):
    assert pairs.plan_mode({"consumes_images": consumes}, gate) == expected


def test_gated_plan_shares_the_scripted_plan_seeds_and_passes_the_real_validator(monkeypatch, probed, calibration):
    scripted = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {}, _block(probed))
    _gate_env(monkeypatch, calibration)
    gated = pairs.build_plan("jwst_nominal", 2, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    assert gated["mode"] == "closed_loop" and pairs.GATE_KEY not in scripted
    for key in ("scenario_digest", "settings", "project_seed", "seed_max"):
        assert gated[key] == scripted[key], key
    assert [pair["pair_id"] for pair in gated["pairs"]] == [pair["pair_id"] for pair in scripted["pairs"]]
    assert [pair["seeds"] for pair in gated["pairs"]] == [pair["seeds"] for pair in scripted["pairs"]]
    block = gated[pairs.GATE_KEY]
    doc = json.loads(calibration.read_text(encoding="utf-8"))
    assert block["theta"] == doc["theta"] and block["calibration"]["sha256"] == export.sha256_file(calibration)
    assert block["streams"] == {"rasterized": "realtime", "path_traced": "pathtraced"}
    assert block["target_families"] == doc["target_families"] and block["excluded_families"] == doc["excluded_families"]
    assert block["base_modules"] == {path: probed["tree"][base.TREE_ENTRIES_KEY][path] for path in perception_gate.BASE_MODULES}
    complete_scripted, complete_gated = _complete(scripted, probed["root"]), _complete(gated, probed["root"])
    dry_scripted, dry_gated = complete_scripted[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY], complete_gated[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]
    # the gate flags change the argv only; the base resolves one configuration for both plans
    assert dry_gated["config_sha256"] == dry_scripted["config_sha256"]
    for pair in gated["pairs"]:
        for arm in pair["arms"]:
            argv_gated = arms.launcher_argv(gated, pair, arm["arm"], gated["settings"])["argv"]
            argv_scripted = arms.launcher_argv(scripted, pair, arm["arm"], scripted["settings"])["argv"]
            assert argv_gated == argv_scripted + [perception_gate.GATE_FLAG, (ATTEMPT / perception_gate.SPEC_FILE).as_posix(), perception_gate.STREAM_FLAG, block["streams"][arm["arm"]]]


def test_same_stream_null_and_shadow_plans_are_closed_loop_null(monkeypatch, probed, calibration):
    _gate_env(monkeypatch, calibration)
    monkeypatch.setenv("R2P_GATE_STREAMS", "path_traced")
    null = pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    assert null["mode"] == "closed_loop_null" and null[pairs.GATE_KEY]["streams"] == {"rasterized": "pathtraced", "path_traced": "pathtraced"}
    monkeypatch.setenv("R2P_GATE_STREAMS", "own")
    monkeypatch.setenv("R2P_GATE_ENFORCE", "0")
    shadow = pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    assert shadow["mode"] == "closed_loop_null" and shadow[pairs.GATE_KEY]["enforce"] is False
    assert shadow["pairs"][0]["pair_id"] == null["pairs"][0]["pair_id"]


def test_gate_block_refusals(monkeypatch, probed, calibration):
    block = _block(probed)
    with pytest.raises(ValueError, match="R2P_GATE_CALIBRATION is empty"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))
    _gate_env(monkeypatch, calibration)
    with pytest.raises(ValueError, match="needs the probed base tree and profile"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block)
    stripped = copy.deepcopy(probed["profile"])
    stripped["flags"].pop(perception_gate.STREAM_FLAG)
    with pytest.raises(ValueError, match="predates the perception gate"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs={"tree": probed["tree"], "profile": stripped})
    for edit in ('capture.option="both"', "capture.semantic_gt=true"):
        monkeypatch.setenv("R2P_CONFIG_SET", edit)
        with pytest.raises(ValueError, match="option A without semantic labels"):
            pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))
    monkeypatch.delenv("R2P_CONFIG_SET")
    monkeypatch.setenv("R2P_COMMAND_DELAY_STEPS", "1")
    with pytest.raises(ValueError, match="R2P_COMMAND_DELAY_STEPS=1"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))
    monkeypatch.delenv("R2P_COMMAND_DELAY_STEPS")
    monkeypatch.setenv("R2P_GATE_QUANTILE", "0.25")
    with pytest.raises(ValueError, match="calibrated at quantile 0.5"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))
    monkeypatch.delenv("R2P_GATE_QUANTILE")
    monkeypatch.setenv("R2P_GATE_EXCLUDED_FAMILIES", "background")
    with pytest.raises(ValueError, match="calibrated with excluded families"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))
    monkeypatch.delenv("R2P_GATE_EXCLUDED_FAMILIES")
    monkeypatch.setenv("R2P_CONTROLLER", "bc")
    with pytest.raises(ValueError, match="R2P_CONTROLLER='bc' is refused"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, block, gate_inputs=_inputs(probed))


def test_calibration_seeds_flown_by_the_plan_are_refused(monkeypatch, probed, calibration):
    # a plan of the ladder's own scenario derives the ladder's pair ids, so theta would be fitted on the seeds it flies
    _ladder_knobs(monkeypatch)
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
    with pytest.raises(ValueError, match="was fitted on episode seeds"):
        pairs.build_plan("jwst_eval_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))


def test_load_plan_holds_the_gate_block_and_its_spec(monkeypatch, probed, calibration, tmp_path):
    _gate_env(monkeypatch, calibration)
    plan = _complete(pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed)), probed["root"])
    spec_text = perception_gate.spec_text(perception_gate.spec_from_block(plan[pairs.GATE_KEY]))
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    with pytest.raises(ValueError, match="gate_spec.json beside plan.json"):
        pairs.load_plan(path)
    spec = tmp_path / perception_gate.SPEC_FILE
    spec.write_text(spec_text, encoding="utf-8")
    assert hashlib.sha256(spec.read_bytes()).hexdigest() == plan[pairs.GATE_KEY]["spec_sha256"]
    assert pairs.load_plan(path)[pairs.GATE_KEY] == plan[pairs.GATE_KEY]

    def write(doc, name="tampered.json"):
        target = tmp_path / name
        target.write_text(json.dumps(doc), encoding="utf-8")
        return target

    doc = json.loads(path.read_text(encoding="utf-8"))
    doc[pairs.GATE_KEY]["max_dwell_captures"] = 2
    with pytest.raises(ValueError, match="gate block digests to"):
        pairs.load_plan(write(doc))
    doc[pairs.GATE_BLOCK_DIGEST_KEY] = pairs._digest(doc[pairs.GATE_KEY])
    with pytest.raises(ValueError, match="gate block spec digests to"):
        pairs.load_plan(write(doc))
    spec.write_text(spec_text.replace('"enforce": true', '"enforce": false'), encoding="utf-8")
    with pytest.raises(ValueError, match="the spec was edited after the plan was built"):
        pairs.load_plan(path)
    spec.write_text(spec_text, encoding="utf-8")
    scripted = json.loads(path.read_text(encoding="utf-8"))
    scripted["policy"] = {"policy_id": "scripted", **pairs.POLICIES["scripted"]}
    scripted["mode"] = "closed_loop_null"
    with pytest.raises(ValueError, match="is not gated but the plan carries"):
        pairs.load_plan(write(scripted))


def test_the_archived_modes_plan_still_loads():
    plan = pairs.load_plan(_require(MODES_PLAN))
    assert plan["mode"] == "closed_loop_null" and pairs.GATE_KEY not in plan and plan["policy"]["policy_id"] == "scripted"


def test_cli_plan_writes_the_spec_before_the_plan(monkeypatch, capsys, calibration, base_root):
    root = SCRATCH_TEST_BASE / f"gateplan_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    try:
        monkeypatch.setenv("R2P_RUN_ROOT", root.as_posix())
        _gate_env(monkeypatch, calibration)
        rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1", "--policy", GATED])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_OK, out[-3000:]
        attempt = Path(out.strip().splitlines()[-1].split("=", 1)[1])
        plan = pairs.load_plan(attempt / cli.PLAN_FILE)
        assert export.sha256_file(attempt / perception_gate.SPEC_FILE) == plan[pairs.GATE_KEY]["spec_sha256"]
        assert set(cli.GATE_PLAN_KNOBS) <= set(plan["knob_snapshot"]) and plan["knob_snapshot"]["R2P_GATE_CALIBRATION"] == calibration.as_posix()
        argv = json.loads(json.dumps(arms.launcher_argv(plan, plan["pairs"][0], "path_traced", plan["settings"])["argv"]))
        assert argv[-4:] == [perception_gate.GATE_FLAG, (attempt / perception_gate.SPEC_FILE).as_posix(), perception_gate.STREAM_FLAG, "pathtraced"]
        # the sources F2 and F5 read are copied beside the plan, byte for byte as the probed base held them
        entries = json.loads((attempt / cli.BASE_TREE_FILE).read_text(encoding="utf-8"))[base.TREE_ENTRIES_KEY]
        expected = perception_gate.snapshot_expectations(plan[pairs.GATE_KEY], entries)
        assert {relative: export.sha256_file(attempt / perception_gate.SOURCE_SNAPSHOT_DIR / relative) for relative in perception_gate.SNAPSHOT_MODULES} == expected
        assert plan[pairs.GATE_KEY]["calibration"]["cross_condition_allowed"] is True and plan[pairs.GATE_KEY]["calibration"]["conditions_differing"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_calibration_equals_numpy_quantile_of_the_stored_cells(calibration):
    doc = json.loads(calibration.read_text(encoding="utf-8"))
    tables = LADDER / "perception" / doc["model"]["model_id"] / "tables"
    names, classes = doc["model"]["class_names"], doc["model"]["classes"]
    with open(LADDER / "exports" / "step_records.csv", newline="", encoding="utf-8") as stream:
        phase = {(row["pair_id"], row["arm"], row["episode_id"], row["step"]): row["phase"] for row in csv.DictReader(stream) if row["mode"] == "closed_loop_null"}
    values = []
    with open(tables / "frames.csv", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] == row["renderer_label"] == "rasterized" and phase.get((row["pair_id"], row["arm"], row["episode_id"], row["control_step"])) == doc["inspect_phase"]:
                target = sum(int(row[f"px_{name}"]) for name in doc["target_families"])
                values.append(target / sum(int(row[f"px_{name}"]) for name in names))
    assert len(values) == doc["captures"] and set(doc["target_families"]) | set(doc["excluded_families"]) == set(classes)
    assert doc["theta"] == float(np.quantile(np.asarray(values), doc["quantile"], method="linear"))
    plan = pairs.load_plan(LADDER / "plan.json")
    assert doc["seeds"] == sorted(pair["launcher_seed"] for pair in plan["pairs"])
    with open(calibration.parent / perception_gate.SENSITIVITY_FILE, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["quantile"]) for row in rows] == sorted({0.1, 0.25, 0.5, 0.75, 0.9})
    assert float(next(row for row in rows if float(row["quantile"]) == doc["quantile"])["theta"]) == doc["theta"]
    assert doc["conditions"] == perception_gate.calibration_conditions(plan["settings"])


def test_normalize_manifest_of_a_real_default_arm_is_unchanged_and_tokens_only_a_gate(probed):
    plan = pairs.load_plan(_require(LADDER / "plan.json"))
    with open(LADDER / "exports" / "pair_manifest.csv", newline="", encoding="utf-8") as stream:
        cells = {(row["pair_id"], row["arm"]): row["effective_conditions_sha256"] for row in csv.DictReader(stream)}
    pair = plan["pairs"][0]
    for arm in pair["arms"]:
        outputs = base.output_map(Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR)
        assert not [name for name in base.GATE_LEDGER_KEYS if name in outputs]
        # the digest the version 1.3 collect wrote is the one this normalization recomputes
        assert validate.effective_conditions(Path(arm["arm_root"]), outputs)["sha256"] == cells[(pair["pair_id"], arm["arm"])]
    outputs = base.output_map(Path(pair["arms"][0]["arm_root"]) / arms.RUN_DIR / pair["arms"][0]["run_id"] / arms.METRICS_DIR)
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    stream_name = outputs["capture_stream"].name
    normalized = []
    # base.RENDERERS: each stream's own image key and the other renderer's, the two keys a gated manifest records
    image_keys = {section: key for _label, section, key, _code in base.RENDERERS}
    for stream in image_keys:
        other = next(key for section, key in image_keys.items() if section != stream)
        gated = {**manifest, "arguments": {**manifest["arguments"], "perception_stream": stream}, "runtime": {**manifest["runtime"], "perception_gate": {"stream": stream, "image_key": image_keys[stream], "counterfactual_key": other, "spec_sha256": "a" * 64}}}
        normalized.append(base.normalize_manifest(gated, Path(pair["arms"][0]["arm_root"]), outputs["run_id"], stream_name))
    assert validate.manifest_differences(*normalized) == []
    assert normalized[0]["runtime"]["perception_gate"]["stream"] == base.NORMALIZE_TOKENS["perception_stream"]
    assert normalized[0]["runtime"]["perception_gate"]["spec_sha256"] == "a" * 64


def test_static_firewall_sources_of_the_real_base(monkeypatch, probed, calibration, tmp_path):
    _gate_env(monkeypatch, calibration)
    plan = pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    plan["attempt_root"] = tmp_path.as_posix()
    entries = probed["tree"][base.TREE_ENTRIES_KEY]
    problems = []
    firewall.static_sources(plan, entries, problems, tmp_path / perception_gate.SOURCE_SNAPSHOT_DIR)
    assert len(problems) == 1 and "plan the attempt again" in problems[0]
    snapshot = perception_gate.write_source_snapshot(plan, probed["tree"])
    problems = []
    static = firewall.static_sources(plan, entries, problems, snapshot)
    assert problems == []
    assert len(static["input_keys"]) == 10 and "inspection_enabled" in static["input_keys"] and "observation" in static["input_keys"]
    assert static["gt_files"] and all(name.endswith((".png", ".json")) for name in static["gt_files"])
    altered = copy.deepcopy(plan)
    altered[pairs.GATE_KEY]["base_modules"][perception_gate.RULE_MODULE] = "0" * 64
    problems = []
    firewall.static_sources(altered, entries, problems, snapshot)
    assert len(problems) == 1 and "the snapshot was edited after the plan" in problems[0]


@pytest.mark.parametrize("source, flagged", [
    ("from interface.group2 import perception_gate_rule as rule", False),
    ("import numpy\nfrom G2_benchmark.models import infer", False),
    ("from . import group2_capture", True),
    ("from .group2_storage import SAVE_INTERVALS", True),
    ("from .. import isaac", True),
    ("import interface", True),
    ("import interface.group2.perception_gate_rule", True),
    ("from interface import group2", True),
    ("import autonomous.environment.definitions as definitions", True),
])
def test_gate_import_check_resolves_relative_imports_and_bound_packages(source, flagged):
    found = firewall.forbidden_imports(ast.parse(source), firewall._package_of(perception_gate.GATE_MODULE))
    assert bool(found) is flagged, found


@pytest.mark.parametrize("source, found", [
    ("x = 1", []),
    ("import importlib\nimportlib.import_module('a')", ["importlib", "importlib"]),
    ("module = __import__('a')", ["__import__"]),
    ("import sys\nsys.modules['a']", ["sys.modules"]),
    ("from builtins import open", ["builtins"]),
])
def test_dynamic_imports_are_named(source, found):
    assert sorted(firewall._dynamic_imports(ast.parse(source))) == sorted(found)


def test_gate_g2_code_hashes_equal_the_planned_tree_entries(probed):
    """The flight records G2_benchmark checkpoints.code_hashes of the folders the gate names; F1 expects them equal to the plan's tree entries, so the two key sets must agree on the real base."""
    script = "import json; from G2_benchmark.models import checkpoints; from interface.group2.perception_gate import G2_CODE_FOLDERS; print(json.dumps(checkpoints.code_hashes(*G2_CODE_FOLDERS)))"
    done = subprocess.run([str(base.interpreter()), "-B", "-c", script], cwd=probed["root"].path, capture_output=True, text=True, check=True)
    flown = json.loads(done.stdout.strip().splitlines()[-1])
    planned = perception_gate.g2_code_entries(probed["tree"][base.TREE_ENTRIES_KEY])
    assert flown and flown == {path[len(f"{perception_gate.G2_PACKAGE}/"):]: digest for path, digest in planned.items()}


def test_parser_offers_the_gate_flags(probed):
    flags = probed["profile"]["flags"]
    assert all(flag in flags for flag in perception_gate.LAUNCH_FLAGS)
    assert flags[perception_gate.STREAM_FLAG]["choices"] == list(perception_gate.SECTION_LABELS)


def _trace(k_d=None, k_o=None, first=None, overrides=({}, {})):
    return {"pair_id": "f" * 16, "problems": [], "notes": [], "k_d": k_d, "k_o": k_o, "first_divergence": first, "attribution": None, "overrides": list(overrides)}


def test_explained_divergence_rule():
    sha, other = "a" * 64, "b" * 64
    quiet = {"divergence_detected": "false"}
    loud = {"divergence_detected": "true"}
    assert firewall.explained(_trace(), sha, sha, quiet) == []
    assert firewall.explained(_trace(), sha, other, quiet)
    assert firewall.explained(_trace(first={"episode_id": 1, "step": 51, "columns": ["commanded_force_x_normalized"]}), sha, other, loud)
    k_d = {"episode_id": 1, "control_step": 50}
    k_o = {"episode_id": 1, "step": 50}
    split = ({(1, 50): [True]}, {(1, 50): [False]})
    action = {"episode_id": 1, "step": 51, "columns": ["commanded_force_x_normalized", "applied_force_x_normalized"]}
    assert firewall.explained(_trace(k_d, k_o, action, split), sha, other, loud) == []
    # tolerance 0 is what judges a gated pair, so a divergence the configured tolerance hides still needs an explanation
    assert firewall.explained(_trace(k_d, k_o, action, split), sha, other, quiet) == []
    assert firewall.explained(_trace(first=action), sha, other, quiet)
    assert firewall.explained(_trace(k_d, k_o, None, split), sha, other, quiet)
    # an override difference that changed no command leaves the telemetry identical: a pass, noted in the trace
    unchanged = _trace(k_d, k_o, None, split)
    assert firewall.explained(unchanged, sha, sha, quiet) == [] and unchanged["notes"][0].startswith("override difference without effect")
    assert firewall.explained(_trace(k_d, k_o, {**action, "columns": ["position_x_m"]}, split), sha, other, loud)
    assert firewall.explained(_trace(k_d, k_o, {**action, "step": 60}, split), sha, other, loud)
    assert firewall.explained(_trace({"episode_id": 1, "control_step": 100}, k_o, action, split), sha, other, loud)


@pytest.mark.parametrize("decisions, expected", [
    ({"rasterized": ("dwell", "proceed"), "path_traced": ("dwell", "proceed")}, "renderer"),
    ({"rasterized": ("dwell", "dwell"), "path_traced": ("proceed", "proceed")}, "process_noise"),
    ({"rasterized": ("dwell", "proceed"), "path_traced": ("proceed", "proceed")}, "mixed"),
    ({"rasterized": ("dwell", None), "path_traced": ("proceed", "proceed")}, "unattributed"),
])
def test_attribution_labels(decisions, expected):
    # each arm acts on its own stream; decisions are listed as (RealTimePathTracing, PathTracing)
    streams_of = {"rasterized": "realtime", "path_traced": "pathtraced"}
    rows = {}
    for arm, (rt, pt) in decisions.items():
        acting, other = (rt, pt) if arm == "rasterized" else (pt, rt)
        rows[arm] = {"acting": {"decision": acting}, "counterfactual": None if other is None else {"decision": other}}
    assert perception_gate.attribution(rows, streams_of) == expected


def test_same_stream_divergence_is_process_noise():
    # both arms act on one renderer's image of one state, so a difference between them cannot be the renderer, whatever the counterfactuals say
    rows = {"rasterized": {"acting": {"decision": "proceed"}, "counterfactual": {"decision": "dwell"}}, "path_traced": {"acting": {"decision": "dwell"}, "counterfactual": None}}
    assert perception_gate.attribution(rows, {"rasterized": "pathtraced", "path_traced": "pathtraced"}) == "process_noise"
    assert perception_gate.attribution(rows, {"rasterized": "realtime", "path_traced": "pathtraced"}) == "unattributed"


def _ledger_rows(decisions: dict, streaks: dict, stream: str = "realtime", fractions: dict | None = None) -> list[dict]:
    """Capture rows of episode 1, each (acting, counterfactual) decision, streak_before and acting target fraction (0.5 unless given) per control step."""
    return [{"episode_id": 1, "control_step": step, "streak_before": streaks[step], "acting": {"stream": stream, "decision": acting, "target_fraction": (fractions or {}).get(step, 0.5), "image_sha256": "a" * 64}, "counterfactual": {"decision": other}} for step, (acting, other) in decisions.items()]


def _policy_rows(evidence: int, overrides: dict) -> list[dict]:
    return [{"episode_id": 1, "step": step, "evidence_step": evidence if step >= evidence else 0, "override": [value]} for step, value in overrides.items()]


def test_attribution_is_read_at_the_capture_in_force_at_the_first_override_difference():
    block = {"streams": {"rasterized": "realtime", "path_traced": "pathtraced"}, "theta": 0.3}
    k_o = {"episode_id": 1, "step": 55}
    overrides = {54: False, 55: True}
    # a decision difference at step 0, outside INSPECT, is k_d; the override difference at 55 comes from capture 50
    rasterized = {"captures": _ledger_rows({0: ("dwell", "proceed"), 50: ("dwell", "proceed")}, {0: 0, 50: 0}), "policy": _policy_rows(50, overrides)}
    path_traced = {"captures": _ledger_rows({0: ("proceed", "dwell"), 50: ("proceed", "dwell")}, {0: 0, 50: 0}, "pathtraced"), "policy": _policy_rows(50, {54: False, 55: False})}
    label, info = firewall.attribution_at_override(k_o, rasterized, path_traced, block)
    assert label == "renderer" and info["control_step"] == 50 and info["decisions"] == ["dwell", "proceed"]
    assert info["method"] == "capture_in_force" and info["root_capture"]["control_step"] == 50 and info["carried_through"] == []
    # equal decisions in force cannot explain an override difference
    path_traced["captures"] = _ledger_rows({0: ("proceed", "dwell"), 50: ("proceed", "dwell")}, {0: 0, 50: 0}, "pathtraced")
    rasterized["captures"] = _ledger_rows({0: ("dwell", "proceed"), 50: ("proceed", "proceed")}, {0: 0, 50: 0})
    assert firewall.attribution_at_override(k_o, rasterized, path_traced, block)[0] == "unattributed"


def test_a_decision_difference_carried_by_the_dwell_streak_is_read_where_the_streaks_were_equal():
    # cap 1, theta 0.3: at capture 0 the RealTimePathTracing image proceeds and the PathTracing image dwells in both arms; both arms' images stay rich after it,
    # so the streaks alternate out of step and the capture in force at k_o (100) differs only through the streak
    block = {"streams": {"rasterized": "realtime", "path_traced": "pathtraced"}, "theta": 0.3}
    k_o = {"episode_id": 1, "step": 105}
    rasterized = {"captures": _ledger_rows({0: ("proceed", "dwell"), 50: ("dwell", "dwell"), 100: ("proceed_forced", "proceed_forced")}, {0: 0, 50: 0, 100: 1}, fractions={0: 0.2}),
                  "policy": _policy_rows(100, {104: False, 105: False})}
    path_traced = {"captures": _ledger_rows({0: ("dwell", "proceed"), 50: ("proceed_forced", "proceed_forced"), 100: ("dwell", "dwell")}, {0: 0, 50: 1, 100: 0}, "pathtraced", fractions={0: 0.4}),
                   "policy": _policy_rows(100, {104: False, 105: True})}
    label, info = firewall.attribution_at_override(k_o, rasterized, path_traced, block)
    assert label == "renderer" and info["method"] == "streak_carried" and info["root_capture"]["control_step"] == 0 and info["carried_through"] == [50, 100]
    assert info["control_step"] == 100 and info["streak_before"] == [1, 0] and info["root_capture"]["decisions"] == ["proceed", "dwell"]
    # a telemetry divergence at or before the labelled capture means the two arms were not at one state there
    assert firewall.attribution_at_override(k_o, rasterized, path_traced, block, {"episode_id": 1, "step": 0})[0] == "unattributed"
    assert firewall.attribution_at_override(k_o, rasterized, path_traced, block, {"episode_id": 1, "step": 106})[0] == "renderer"
    # in a same-stream null the carried difference is process noise
    same = {**block, "streams": {"rasterized": "pathtraced", "path_traced": "pathtraced"}}
    assert firewall.attribution_at_override(k_o, rasterized, path_traced, same)[0] == "process_noise"
    # an image that falls below theta on the way is a second cause, so the label is not read through it
    rasterized["captures"] = _ledger_rows({0: ("proceed", "dwell"), 50: ("proceed", "proceed"), 100: ("proceed_forced", "proceed_forced")}, {0: 0, 50: 0, 100: 1}, fractions={0: 0.2, 50: 0.2})
    label, info = firewall.attribution_at_override(k_o, rasterized, path_traced, block)
    assert label == "unattributed" and info["note"] == "streak and fraction side both differ at capture 50"


def test_a_same_stream_pair_reads_process_noise_wherever_the_walk_stops():
    # both arms act on pathtraced, theta 0.3, cap 1: noise flips the decision at capture 0 and again at capture 50, so the walk from capture 100 stops on capture 50
    block = {"streams": {"rasterized": "pathtraced", "path_traced": "pathtraced"}, "theta": 0.3}
    k_o = {"episode_id": 1, "step": 105}
    first = {"captures": _ledger_rows({0: ("dwell", "proceed"), 50: ("proceed", "proceed"), 100: ("dwell", "proceed")}, {0: 0, 50: 1, 100: 0}, "pathtraced", {0: 0.31, 50: 0.29, 100: 0.4}), "policy": _policy_rows(100, {104: False, 105: True})}
    second = {"captures": _ledger_rows({0: ("proceed", "proceed"), 50: ("dwell", "proceed"), 100: ("proceed_forced", "proceed")}, {0: 0, 50: 0, 100: 1}, "pathtraced", {0: 0.29, 50: 0.31, 100: 0.4}), "policy": _policy_rows(100, {104: False, 105: False})}
    label, info = firewall.attribution_at_override(k_o, first, second, block)
    assert label == "process_noise" and info["root_capture"] is None and info["control_step"] == 100
    assert info["note"] == "both arms act on the pathtraced stream; the walk stopped: streak and fraction side both differ at capture 50"
    # the same rows read on two streams hold two causes the walk cannot separate
    two = {**block, "streams": {"rasterized": "realtime", "path_traced": "pathtraced"}}
    label, info = firewall.attribution_at_override(k_o, first, second, two)
    assert label == "unattributed" and info["note"] == "streak and fraction side both differ at capture 50"
    # one stream also covers a k_o row missing from one arm, where nothing else can be read
    second["policy"] = _policy_rows(100, {104: False})
    assert firewall.attribution_at_override(k_o, first, second, block) == ("process_noise", None)


@pytest.mark.parametrize("case, note", [
    ("missing_k_o_row", None),
    ("different_captures", "the arms hold different captures at k_o"),
    ("no_capture", "no capture is in force at k_o in either arm"),
    ("missing_in_force", "capture 100 in force at k_o is missing from one arm's ledger"),
    ("missing_on_the_way", "capture 50 is missing from one arm's ledger"),
    ("no_equal_streaks", "no capture of this episode holds equal streaks"),
    ("equal_root_decisions", "equal decisions at capture 50 with equal streaks cannot start the carried difference"),
    ("missing_counterfactual", "a counterfactual is missing at capture 100"),
])
def test_each_unattributed_case_names_its_reason(case, note):
    # two streams, theta 0.3, fractions 0.5 unless given, so only the case's own defect stops the walk
    block = {"streams": {"rasterized": "realtime", "path_traced": "pathtraced"}, "theta": 0.3}
    k_o = {"episode_id": 1, "step": 105}
    overrides = {104: False, 105: True}
    carried = ({0: ("proceed", "dwell"), 50: ("dwell", "dwell"), 100: ("proceed_forced", "proceed_forced")}, {0: 0, 50: 0, 100: 1}, {0: 0.2})
    other = ({0: ("dwell", "proceed"), 50: ("proceed_forced", "proceed_forced"), 100: ("dwell", "dwell")}, {0: 0, 50: 1, 100: 0}, {0: 0.4})
    if case == "no_equal_streaks":
        carried = ({50: ("proceed_forced", "x"), 100: ("dwell", "x")}, {50: 1, 100: 0}, None)
        other = ({50: ("dwell", "x"), 100: ("proceed_forced", "x")}, {50: 0, 100: 1}, None)
    if case == "equal_root_decisions":
        carried = ({50: ("dwell", "x"), 100: ("dwell", "x")}, {50: 0, 100: 0}, None)
        other = ({50: ("dwell", "x"), 100: ("proceed_forced", "x")}, {50: 0, 100: 1}, None)
    if case == "missing_counterfactual":
        carried = ({100: ("dwell", None)}, {100: 0}, None)
        other = ({100: ("proceed", "dwell")}, {100: 0}, {100: 0.2})
    first = {"captures": _ledger_rows(carried[0], carried[1], "realtime", carried[2]), "policy": _policy_rows(100, {104: False, 105: False})}
    second = {"captures": _ledger_rows(other[0], other[1], "pathtraced", other[2]), "policy": _policy_rows(100, overrides)}
    if case == "missing_k_o_row":
        second["policy"] = _policy_rows(100, {104: False})
    if case == "different_captures":
        second["policy"] = _policy_rows(50, overrides)
    if case == "no_capture":
        for arm in (first, second):
            arm["policy"] = [{**row, "evidence_step": None} for row in arm["policy"]]
    if case == "missing_in_force":
        second["captures"] = [row for row in second["captures"] if row["control_step"] != 100]
    if case == "missing_on_the_way":
        second["captures"] = [row for row in second["captures"] if row["control_step"] != 50]
    label, info = firewall.attribution_at_override(k_o, first, second, block)
    assert label == "unattributed" and (info is None if note is None else info["note"] == note), info
    # the same defect on one stream still reads process noise, keeping the walk's reason; one stream needs no counterfactual, so that walk completes
    same = {**block, "streams": {"rasterized": "pathtraced", "path_traced": "pathtraced"}}
    label, info = firewall.attribution_at_override(k_o, first, second, same)
    if case == "missing_counterfactual":
        assert label == "process_noise" and info["note"] is None and info["method"] == "capture_in_force", info
    else:
        assert label == "process_noise" and (info is None if note is None else info["note"] == f"both arms act on the pathtraced stream; the walk stopped: {note}"), info


def test_disagreement_counts_of_two_arms():
    first = _ledger_rows({0: ("dwell", "proceed"), 50: ("proceed", "proceed"), 100: ("dwell", "dwell")}, {0: 0, 50: 1, 100: 0})
    second = _ledger_rows({0: ("proceed", "dwell"), 50: ("proceed", "proceed"), 100: ("proceed", "proceed")}, {0: 0, 50: 0, 100: 0}, "pathtraced")
    assert divergence.decision_difference_counts(first, second) == {"compared": 3, "differ": 2, "compared_before": 3, "differ_before": 2}
    # a capture at the first divergent row already saw two states, so only earlier captures count at one state
    assert divergence.decision_difference_counts(first, second, (1, 100)) == {"compared": 3, "differ": 2, "compared_before": 2, "differ_before": 1}
    overrides = divergence.override_difference_count(_policy_rows(0, {0: False, 1: True, 2: True}), _policy_rows(0, {0: False, 1: False, 2: True, 3: True}))
    assert overrides == {"compared": 3, "differ": 1}
    trace = {**_trace(), "decisions_differ": {"differ": 6, "compared": 48}, "decisions_differ_at_one_state": {"differ": 1, "compared": 35}, "override_steps_differ": {"differ": 150, "compared": 2400}}
    assert "decisions_differ=6/48 at_one_state=1/35 override_steps_differ=150/2400" in firewall.trace_text(trace)
    assert firewall.disagreement_text(_trace()) == "decisions_differ=unknown at_one_state=unknown override_steps_differ=unknown"


def test_calibration_must_match_the_plan_conditions_unless_allowed(monkeypatch, probed, calibration):
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
    # the ladder flew jwst_eval with the production render profile; a plan of the documented defaults flies jwst
    with pytest.raises(ValueError, match="theta was fitted under .*group1_scene_mode='jwst_eval'.*R2P_GATE_ALLOW_CROSS_CONDITION=1"):
        pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    # the ladder's own conditions under another project seed fly other seeds, so they need no override
    _ladder_knobs(monkeypatch)
    monkeypatch.setenv("JWST_PROJECT_SEED", "51")
    plan = pairs.build_plan("jwst_eval_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    recorded = plan[pairs.GATE_KEY]["calibration"]
    assert recorded["conditions_differing"] == [] and recorded["cross_condition_allowed"] is False
    doc = json.loads(calibration.read_text(encoding="utf-8"))
    stale = calibration.parent / "stale_calibration.json"
    stale.write_text(json.dumps({key: value for key, value in doc.items() if key != "conditions"}), encoding="utf-8")
    monkeypatch.setenv("R2P_GATE_CALIBRATION", stale.as_posix())
    with pytest.raises(ValueError, match="run cli gate-calibrate again"):
        pairs.build_plan("jwst_eval_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))


def test_gated_workers_need_a_measured_gated_peak(monkeypatch):
    gated, plain = {pairs.GATE_KEY: {}, "attempt_id": "a"}, {"attempt_id": "b"}
    arms.check_gated_worker_peak(gated, 1)
    arms.check_gated_worker_peak(plain, 2)
    monkeypatch.delenv(arms.ARM_PEAK_MIB_KNOB, raising=False)
    with pytest.raises(ValueError, match="measured without the segmentation model"):
        arms.check_gated_worker_peak(gated, 2)
    default = knobs.default_of(arms.ARM_PEAK_MIB_KNOB)
    # plan records the unset knob at its default and run adopts it, so the default is refused even when it is set
    monkeypatch.setenv(arms.ARM_PEAK_MIB_KNOB, str(default))
    with pytest.raises(ValueError, match="measured without the segmentation model"):
        arms.check_gated_worker_peak(gated, 2)
    monkeypatch.setenv(arms.ARM_PEAK_MIB_KNOB, str(default + 1))
    arms.check_gated_worker_peak(gated, 2)


def test_one_pilot_shares_spec_counterfactual_and_base(monkeypatch, probed, calibration):
    _gate_env(monkeypatch, calibration)
    gated = pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    scripted = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, _block(probed))
    plans = {"treatment": gated, "shadow": copy.deepcopy(gated), "default": scripted, "null_1": copy.deepcopy(gated), "null_2": copy.deepcopy(gated)}
    plans["shadow"][pairs.GATE_KEY]["enforce"] = False
    gates = {role: plans[role][pairs.GATE_KEY] for role in perception_gate.GATED_ROLES}
    perception_gate.check_one_pilot(plans, gates)
    for key, value, message in (("max_dwell_captures", 2, "max_dwell_captures"), ("device", "cpu", "device"), ("counterfactual", False, "counterfactual")):
        changed = copy.deepcopy(gates)
        changed["null_1"][key] = value
        with pytest.raises(ValueError, match=message):
            perception_gate.check_one_pilot(plans, changed)
    everywhere = {role: {**gate, "counterfactual": False} for role, gate in gates.items()}
    with pytest.raises(ValueError, match="R2P_GATE_COUNTERFACTUAL is off"):
        perception_gate.check_one_pilot(plans, everywhere)
    moved = copy.deepcopy(plans)
    moved["default"][pairs.BASE_KEY]["tree_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fly different bases"):
        perception_gate.check_one_pilot(moved, gates)


class _GatedView:
    """A real ungated attempt's plan, tables and arms with gate records placed in the firewall's per-arm cache, and each arm's telemetry taken from TELEMETRY_OF."""

    def __init__(self, real, records: dict, telemetry_of=None, plan=None):
        self._real = real
        self.plan = plan or real.plan
        self._gate_arms = records
        self._telemetry_of = telemetry_of or real.telemetry_path

    def telemetry_path(self, arm):
        return self._telemetry_of(arm)

    def table(self, name):
        return self._real.table(name)

    def arms_of(self, pair):
        return self._real.arms_of(pair)


def test_sole_actor_holds_each_gated_arm_to_the_default_until_its_first_override():
    real = validate.AttemptInputs(_require(LADDER))
    pairs_list = real.plan["pairs"]
    first, second = pairs_list[0], pairs_list[1]
    no_override = {(pair["pair_id"], arm["arm"]): {"policy": [{"episode_id": 1, "step": 0, "override": [False]}], "captures": [], "problems": [], "paths": []} for pair in pairs_list for arm in pair["arms"]}
    # the default's own telemetry under a gate that never acted: equal throughout
    assert perception_gate.sole_actor({"default": real, "shadow": _GatedView(real, no_override)}, ("shadow",), validate.OWN_RUN_FOUND)["passed"] == 2 * len(pairs_list)
    # another pair's telemetry differs from row 1: refused while no override was in force
    other = {arm["arm"]: arm for arm in second["arms"]}
    swapped = lambda arm: real.telemetry_path(other[arm["arm"]]) if arm["run_id"].startswith(first["pair_id"]) else real.telemetry_path(arm)
    with pytest.raises(ValueError, match="a command changed without the gate"):
        perception_gate.sole_actor({"default": real, "treatment": _GatedView(real, no_override, swapped)}, ("treatment",), validate.OWN_RUN_FOUND)
    # with an override set at step 0, row 1 is the first row the gate could change
    early = dict(no_override)
    for arm in first["arms"]:
        early[(first["pair_id"], arm["arm"])] = {**no_override[(first["pair_id"], arm["arm"])], "policy": [{"episode_id": 1, "step": 0, "override": [True]}]}
    result = perception_gate.sole_actor({"default": real, "treatment": _GatedView(real, early, swapped)}, ("treatment",), validate.OWN_RUN_FOUND)
    assert result["passed"] == result["arms"] == 2 * len(pairs_list)


def test_sole_channel_ties_every_telemetry_difference_to_an_override_difference_over_the_whole_flight():
    real = validate.AttemptInputs(_require(LADDER))
    pairs_list = real.plan["pairs"]
    first, second = pairs_list[0], pairs_list[1]
    gated_plan = {**real.plan, pairs.GATE_KEY: {}}
    steps = sorted(perception_gate.control_steps(real.plan["settings"]))

    def policy(override_at=None):
        return [{"episode_id": episode, "step": step, "decision": None, "override": [(episode, step) == override_at]} for episode, step in steps]

    def records(changed=None):
        out = {(pair["pair_id"], arm["arm"]): {"policy": policy(), "captures": [], "problems": [], "paths": []} for pair in pairs_list for arm in pair["arms"]}
        out.update(changed or {})
        return out

    def loaded(treatment_records, telemetry_of=None):
        views = {role: _GatedView(real, records(), plan=gated_plan) for role in perception_gate.GATED_ROLES}
        views["treatment"] = _GatedView(real, treatment_records, telemetry_of, plan=gated_plan)
        return {"default": real, **views}

    # ten arms per pair, every override sequence empty and every null pair's telemetry equal: all 45 comparisons per pair agree
    result = perception_gate.sole_channel(loaded(records()), validate.OWN_RUN_FOUND)
    assert result["comparisons"] == 45 * len(pairs_list) == result["identical_override_sequences"] == result["consistent"] and result["violations"] == 0
    victim = (first["pair_id"], first["arms"][0]["arm"])
    other = {arm["arm"]: arm for arm in second["arms"]}
    swapped = lambda arm: real.telemetry_path(other[arm["arm"]]) if (arm["run_id"].startswith(first["pair_id"]) and arm["arm"] == victim[1]) else real.telemetry_path(arm)
    # another pair's telemetry with the same overrides is a command the gate did not make
    with pytest.raises(ValueError, match="while the override sequences are identical"):
        perception_gate.sole_channel(loaded(records(), swapped), validate.OWN_RUN_FOUND)
    # an override at step 0 with unchanged telemetry is an override that changed nothing
    overridden = {victim: {"policy": policy((1, 0)), "captures": [], "problems": [], "paths": []}}
    with pytest.raises(ValueError, match="while the telemetry stays identical"):
        perception_gate.sole_channel(loaded(records(overridden)), validate.OWN_RUN_FOUND)
    # the same override with telemetry that first differs at row 1 is explained in each of its nine comparisons
    result = perception_gate.sole_channel(loaded(records(overridden), swapped), validate.OWN_RUN_FOUND)
    split = [row for row in result["rows"] if row["first_override_difference"] is not None]
    assert len(split) == 9 and all(row["expected_first_difference"] == (1, 1) and (row["first_difference"]["episode_id"], row["first_difference"]["step"]) == (1, 1) for row in split)
    # an override difference at step 10 cannot explain telemetry that already differs at row 1: a command changed before the gate acted
    late = {victim: {"policy": policy((1, 10)), "captures": [], "problems": [], "paths": []}}
    with pytest.raises(ValueError, match=r"telemetry first differs at \(1, 1\) .* expected \(1, 11\), the row after the first override difference; a command changed before or without the gate"):
        perception_gate.sole_channel(loaded(records(late), swapped), validate.OWN_RUN_FOUND)
    # an arm whose policy ledger is missing cannot be compared, and the report is refused naming it
    missing = {victim: {"policy": None, "captures": None, "problems": ["missing in this test"], "paths": []}}
    with pytest.raises(ValueError, match="policy inputs missing, telemetry .*; the whole-flight comparison needs both"):
        perception_gate.sole_channel(loaded(records(missing)), validate.OWN_RUN_FOUND)


def _stop_on(plan: dict) -> dict:
    """We copy a real plan with its dimensions record pinning stop_on_coverage_target on, as a plan asking for it through R2P_CONFIG_SET records it."""
    stopped = copy.deepcopy(plan)
    stopped[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]["items"][base.STOP_DIMENSION_KEY] = {"path": base.STOP_DIMENSION_KEY, "neutral": False, "value": True, "source": base.DIMENSION_SOURCE_CONFIG_SET, "offered": True, "base_default": False}
    return stopped


class _StopView(_GatedView):
    """A real ungated attempt under a stop-on copy of its plan, with its episode_records rows changed by EDIT."""

    def __init__(self, real, edit=None):
        super().__init__(real, {}, plan=_stop_on(real.plan))
        self._episodes = [dict(row) for row in real.table("episode_records")]
        for row in self._episodes:
            (edit or (lambda row: None))(row)

    def table(self, name):
        return self._episodes if name == "episode_records" else self._real.table(name)


def test_flown_steps_map_the_captured_and_control_steps_of_each_episode():
    # without a flown map every episode captures and acts to max_steps; with one, an episode acts at 0..N-1 of its own flown steps N and captures on the cadence below N, and an episode the map lacks keeps max_steps
    settings = {"episodes": 2, "max_steps": 300, "capture_every": 100}
    assert perception_gate.captured_steps(settings) == perception_gate.captured_steps(settings, None) == {(episode, step) for episode in (1, 2) for step in (0, 100, 200)}
    assert perception_gate.captured_steps(settings, {1: 250, 2: 101}) == {(1, 0), (1, 100), (1, 200), (2, 0), (2, 100)}
    assert perception_gate.control_steps(settings, {1: 250}) == {(1, step) for step in range(250)} | {(2, step) for step in range(300)}
    assert perception_gate.control_steps(settings) == perception_gate.control_steps(settings, None)


def test_calibration_conditions_leave_out_the_stop_edit(calibration):
    # the stop is a mission-length field like max_steps: a plan asking for it is held to the conditions a calibration flown without it recorded, and the other edits stay conditions
    doc = json.loads(calibration.read_text(encoding="utf-8"))
    ladder = pairs.load_plan(LADDER / "plan.json")["settings"]
    stopped = {**ladder, pairs.CONFIG_SET_KEY: [*ladder[pairs.CONFIG_SET_KEY], [base.STOP_DIMENSION_KEY, True]]}
    assert perception_gate.calibration_conditions(stopped) == perception_gate.calibration_conditions(ladder) == doc["conditions"]
    assert doc["conditions"][pairs.CONFIG_SET_KEY] == ladder[pairs.CONFIG_SET_KEY]
    plain = {key: value for key, value in ladder.items() if key != pairs.CONFIG_SET_KEY}
    only_stop = {**plain, pairs.CONFIG_SET_KEY: [[base.STOP_DIMENSION_KEY, False]]}
    assert perception_gate.calibration_conditions(only_stop) == perception_gate.calibration_conditions(plain) and perception_gate.calibration_conditions(plain)[pairs.CONFIG_SET_KEY] is None


def test_attempt_flown_steps_read_each_arms_own_end_only_when_the_plan_stops():
    # the ladder plan pins no stop, so every caller keeps its max_steps path; under a stop-on copy its arms, which all ended at their timeout, fly max_steps, and an edited mission_success row flies its own steps
    real = validate.AttemptInputs(_require(LADDER))
    assert perception_gate.attempt_flown_steps(real) is None
    flown = perception_gate.attempt_flown_steps(_StopView(real))
    assert set(flown) == {(pair["pair_id"], arm["arm"]) for pair in real.plan["pairs"] for arm in pair["arms"]}
    assert all(steps == {1: real.plan["settings"]["max_steps"]} and problems == [] for steps, problems in flown.values())
    victim = real.plan["pairs"][0]["pair_id"]

    def stop_at_1500(row):
        if row["pair_id"] == victim and row["arm"] == pairs.ARMS[0] and row["mode"] == real.plan["mode"]:
            row.update({"termination_reason": base.STOP_END_REASON, "steps": "1500", "duration_s": "150.00000223517418", "time_to_coverage_target_s": "150.00000223517418"})

    edited = perception_gate.attempt_flown_steps(_StopView(real, stop_at_1500))
    assert edited[(victim, pairs.ARMS[0])] == ({1: 1500}, []) and edited[(victim, pairs.ARMS[1])] == ({1: real.plan["settings"]["max_steps"]}, [])


def test_sole_channel_builds_an_ungated_arms_rows_from_its_own_flown_steps():
    # with a stop-on default whose arms flew their whole budget the whole-flight comparison is the one without the stop; when one default arm stopped at step 1500 its rows end there,
    # so against gated arms that flew on with identical telemetry the override sequences differ at step 1500 and the report is refused by name
    real = validate.AttemptInputs(_require(LADDER))
    gated_plan = {**real.plan, pairs.GATE_KEY: {}}
    steps = sorted(perception_gate.control_steps(real.plan["settings"]))
    gated = {(pair["pair_id"], arm["arm"]): {"policy": [{"episode_id": episode, "step": step, "decision": None, "override": [False]} for episode, step in steps], "captures": [], "problems": [], "paths": []}
             for pair in real.plan["pairs"] for arm in pair["arms"]}

    def loaded(default):
        return {"default": default, **{role: _GatedView(real, gated, plan=gated_plan) for role in perception_gate.GATED_ROLES}}

    plain = perception_gate.sole_channel(loaded(real), validate.OWN_RUN_FOUND)
    assert perception_gate.sole_channel(loaded(_StopView(real)), validate.OWN_RUN_FOUND) == plain
    victim = real.plan["pairs"][0]["pair_id"]

    def stop_at_1500(row):
        if row["pair_id"] == victim and row["arm"] == pairs.ARMS[0] and row["mode"] == real.plan["mode"]:
            row.update({"termination_reason": base.STOP_END_REASON, "steps": "1500", "duration_s": "150.00000223517418", "time_to_coverage_target_s": "150.00000223517418"})

    with pytest.raises(ValueError, match=r"treatment/rasterized against default/rasterized: override sequences first differ at \(1, 1500\) while the telemetry stays identical"):
        perception_gate.sole_channel(loaded(_StopView(real, stop_at_1500)), validate.OWN_RUN_FOUND)


def test_dwell_rates_count_inspect_dwells_and_dwells_that_used_up_the_cap():
    real = validate.AttemptInputs(_require(LADDER))
    steps = {(row["pair_id"], row["arm"], int(row["step"])): row["phase"] for row in real.table("step_records") if row["mode"] == real.plan["mode"] and int(row["episode_id"]) == 1}
    pair = real.plan["pairs"][0]
    arm = pair["arms"][0]
    cadence = int(real.plan["settings"]["capture_every"])
    phases = {step: steps.get((pair["pair_id"], arm["arm"], step)) for step in range(0, int(real.plan["settings"]["max_steps"]), cadence)}
    inspect = [step for step, phase in phases.items() if phase == "inspect"]
    outside = [step for step, phase in phases.items() if phase not in (None, "inspect")]
    candidates = [step for step in inspect if step - cadence in outside]
    if not candidates:
        pytest.skip("the ladder pair holds no INSPECT capture right after a non-INSPECT one")
    after = candidates[0]
    held = next((step for step in inspect if step not in (after, after - cadence)), None)
    if held is None:
        pytest.skip("the ladder pair holds no second INSPECT capture")
    decisions = {step: "proceed" for step in phases}
    decisions[after - cadence], decisions[after] = "dwell", "proceed_forced"
    decisions[held] = "dwell"
    captures = [{"episode_id": 1, "control_step": step, "streak_before": 0, "acting": {"decision": decision}} for step, decision in decisions.items()]
    # the dwell decided outside INSPECT is still in force on three overridden rows before the next capture; the INSPECT dwell overrides two
    policy = [{"episode_id": 1, "step": 0, "evidence_step": 0, "override": [False]}]
    policy += [{"episode_id": 1, "step": after - cadence + offset, "evidence_step": after - cadence, "override": [True]} for offset in (1, 2, 3)]
    policy += [{"episode_id": 1, "step": held + offset, "evidence_step": held, "override": [True]} for offset in (1, 2)]

    def view(rows):
        return _GatedView(real, {(entry["pair_id"], leg["arm"]): {"policy": rows if (entry["pair_id"], leg["arm"]) == (pair["pair_id"], arm["arm"]) else [], "captures": captures if (entry["pair_id"], leg["arm"]) == (pair["pair_id"], arm["arm"]) else [], "problems": [], "paths": []} for entry in real.plan["pairs"] for leg in entry["arms"]})

    rate = perception_gate.dwell_rates(view(policy), validate.OWN_RUN_FOUND)[arm["arm"]]
    assert rate["dwells_outside_inspect"] == 1 and rate["forced_after_outside_dwell"] == 1 and rate["inspect_dwells"] == 1
    assert rate["inspect_captures"] == len(inspect) and rate["phase_unknown_captures"] == sum(phase is None for phase in phases.values())
    assert (rate["override_steps"], rate["inspect_dwell_override_steps"], rate["carried_dwells"], rate["carried_override_steps"], rate["override_steps_unlinked"]) == (5, 2, 1, 3, 0)
    # an override whose capture in force is no dwell is linked to neither, so the counts no longer reconcile
    stray = policy + [{"episode_id": 1, "step": after + 1, "evidence_step": after, "override": [True]}]
    rate = perception_gate.dwell_rates(view(stray), validate.OWN_RUN_FOUND)[arm["arm"]]
    assert (rate["override_steps"], rate["carried_override_steps"], rate["override_steps_unlinked"]) == (6, 3, 1)


def test_in_process_flips_count_action_flips_apart_from_relabels():
    real = validate.AttemptInputs(_require(LADDER))
    pair = real.plan["pairs"][0]
    arm = next(leg for leg in pair["arms"] if leg["arm"] == pairs.ARMS[0])
    # (acting RealTimePathTracing decision, counterfactual PathTracing decision) per capture of the rasterized arm on its own stream
    decisions = {0: ("dwell", "proceed"), 50: ("proceed", "proceed_forced"), 100: ("proceed_forced", "dwell"), 150: ("dwell", "dwell"), 200: ("proceed", None)}
    captures = [{"episode_id": 1, "control_step": step, "theta": 0.3, "acting": {"stream": "realtime", "decision": acting, "target_fraction": 0.4}, "counterfactual": None if other is None else {"decision": other, "target_fraction": 0.5}} for step, (acting, other) in decisions.items()]
    records = {(entry["pair_id"], leg["arm"]): {"policy": [], "captures": captures if (entry["pair_id"], leg["arm"]) == (pair["pair_id"], arm["arm"]) else [], "problems": [], "paths": []} for entry in real.plan["pairs"] for leg in entry["arms"]}
    gate = {"streams": {"rasterized": "realtime", "path_traced": "pathtraced"}}
    counts, rows, ledgers = perception_gate.in_process_flips("treatment", _GatedView(real, records), gate, 1.25, validate.OWN_RUN_FOUND)
    assert (counts["captures"], counts["rt_pt_compared"], counts["rt_pt_decision_flips"], counts["rt_pt_action_flips"], counts["rt_pt_relabel_flips"]) == (5, 4, 3, 2, 1)
    assert [row["rt_pt_action_flip"] for row in rows] == [True, False, True, False, False] and [row["rt_pt_flip"] for row in rows] == [True, True, True, False, False]
    assert list(rows[0])[-1] == "rt_pt_action_flip" and ledgers == {}


def test_replayed_rule_matches_the_base_definition():
    classes = {"background": 0, "a": 1, "b": 2}
    assert perception_gate.replay_fraction([5, 3, 2], classes, ["a", "b"]) == 0.5
    assert perception_gate.replay_decision(0.4, 0.3, 0, 1) == ("dwell", 1)
    assert perception_gate.replay_decision(0.4, 0.3, 1, 1) == ("proceed_forced", 0)
    assert perception_gate.replay_decision(0.2, 0.3, 1, 1) == ("proceed", 0)


def test_awaiting_recompute_relaxation_is_scoped():
    report = json.loads(_require(LADDER / "exports" / "validation_report.json").read_text(encoding="utf-8"))
    assert report["overall"] == "pass" and perception.awaiting_only(report) is False
    waiting = copy.deepcopy(report)
    check = next(item for item in waiting["checks"] if item["name"] == "truth_firewall")
    check.update(status="not_run", details=f"{perception_gate.AWAITING_RECOMPUTE}: perception tables absent")
    assert perception.awaiting_only(waiting) is True
    assert cli.provisional_only(waiting, gated=True) is True and cli.provisional_only(waiting) is False
    other = copy.deepcopy(waiting)
    next(item for item in other["checks"] if item["name"] == "truth_firewall")["details"] = "policy declares consumes_images"
    assert perception.awaiting_only(other) is False and cli.provisional_only(other, gated=True) is False
    failing = copy.deepcopy(waiting)
    next(item for item in failing["checks"] if item["name"] == "null_control")["status"] = "fail"
    assert perception.awaiting_only(failing) is False


def test_discover_scores_a_gated_attempt_awaiting_its_recompute_only(tmp_path):
    source = _require(LADDER / "exports")
    exports = tmp_path / "exports"
    exports.mkdir()
    for name in ("frame_records.csv", "episode_records.csv"):
        shutil.copyfile(source / name, exports / name)
    report = json.loads((source / "validation_report.json").read_text(encoding="utf-8"))
    next(item for item in report["checks"] if item["name"] == "truth_firewall").update(status="not_run", details=f"{perception_gate.AWAITING_RECOMPUTE}: tables absent")
    report["overall"] = "fail"
    (exports / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    export.write_manifest(exports)
    missions = perception.missions_from_plan(pairs.load_plan(LADDER / "plan.json"))
    found = perception.discover(tmp_path, missions, True, gated=True)
    assert found["validation"]["relaxed"].startswith("truth_firewall not_run")
    with pytest.raises(ValueError, match="a result is citable only from a passing attempt"):
        perception.discover(tmp_path, missions, True, gated=False)


class _RelabeledInputs:
    """The plan and two real export tables of the ladder attempt with its flown rows relabeled into another plan mode, for the mode bookkeeping of modes_distinguishable."""

    def __init__(self, mode: str, rows_mode: str):
        self.plan = {**pairs.load_plan(LADDER / "plan.json"), "mode": mode}
        self.plan_path = LADDER / "plan.json"
        self.exports = LADDER / "exports"
        self._tables = {}
        for name in ("step_records", "frame_records"):
            with open(self.exports / f"{name}.csv", newline="", encoding="utf-8") as stream:
                self._tables[name] = [{**row, "mode": rows_mode if row["mode"] == "closed_loop_null" else row["mode"]} for row in csv.DictReader(stream)]

    def table(self, name):
        return self._tables.get(name)

    def table_path(self, name):
        return self.exports / f"{name}.csv"

    def header(self, name):
        with open(self.table_path(name), newline="", encoding="utf-8") as stream:
            return next(csv.reader(stream))


def test_modes_distinguishable_reads_the_plan_mode():
    _require(LADDER / "exports" / "step_records.csv")
    assert validate.check_modes_distinguishable(_RelabeledInputs("closed_loop", "closed_loop"))["status"] == "pass"
    result = validate.check_modes_distinguishable(_RelabeledInputs("closed_loop_null", "closed_loop"))
    assert result["status"] == "fail" and "closed_loop_null rows detected 0" in result["details"]


def _pilot_role(plan: dict) -> str:
    """We name an attempt's pilot role from its plan: ungated default, shadow, own-stream treatment or a same-stream null (null_1 rasterized, null_2 path_traced)."""
    block = plan.get(pairs.GATE_KEY)
    if block is None:
        return "default"
    if not block["enforce"]:
        return "shadow"
    if block["streams_knob"] == perception_gate.STREAMS_OWN:
        return "treatment"
    return "null_1" if block["streams_knob"] == pairs.ARMS[0] else "null_2"


@pytest.fixture(scope="module")
def gate_pilot() -> dict:
    if not GATE_PILOT:
        pytest.skip("R2P_TEST_GATE_PILOT is unset: no folder of five pilot attempts (proof run J3) is named")
    loaded = {}
    for plan_path in sorted(_require(Path(GATE_PILOT)).glob("*/plan.json")):
        inputs = validate.AttemptInputs(plan_path.parent)
        role = _pilot_role(inputs.plan)
        assert role not in loaded, f"two attempts of role {role} in {GATE_PILOT}"
        loaded[role] = inputs
    assert sorted(loaded) == sorted(perception_gate.REPORT_ROLES), sorted(loaded)
    return loaded


def _is_j3(loaded: dict) -> bool:
    return {role: inputs.plan["attempt_id"] for role, inputs in loaded.items()} == J3_ATTEMPTS


def test_pilot_dwell_rates_reconcile_override_steps_with_carried_dwells(gate_pilot):
    rates = {role: perception_gate.dwell_rates(gate_pilot[role], validate.OWN_RUN_FOUND) for role in perception_gate.GATED_ROLES}
    for role, by_arm in rates.items():
        for arm, rate in by_arm.items():
            assert rate["override_steps_unlinked"] == 0, (role, arm, rate)
            assert rate["override_steps"] == rate["inspect_dwell_override_steps"] + rate["carried_override_steps"], (role, arm, rate)
            assert rate["carried_dwells"] <= rate["dwells_outside_inspect"]
    assert all(rate["override_steps"] == 0 and rate["carried_dwells"] == 0 for rate in rates["shadow"].values())
    if _is_j3(gate_pilot):
        # (INSPECT dwells, carried dwells, carried override steps, INSPECT-dwell override steps, override steps), J5 review findings_spotcheck.out
        expected = {
            ("treatment", "rasterized"): (50, 2, 54, 2500, 2554), ("treatment", "path_traced"): (58, 1, 49, 2900, 2949),
            ("null_1", "rasterized"): (51, 2, 54, 2550, 2604), ("null_1", "path_traced"): (51, 2, 54, 2550, 2604),
            ("null_2", "rasterized"): (58, 1, 49, 2900, 2949), ("null_2", "path_traced"): (59, 1, 49, 2950, 2999),
            ("shadow", "rasterized"): (44, 0, 0, 0, 0), ("shadow", "path_traced"): (56, 0, 0, 0, 0),
        }
        found = {(role, arm): (rate["inspect_dwells"], rate["carried_dwells"], rate["carried_override_steps"], rate["inspect_dwell_override_steps"], rate["override_steps"]) for role, by_arm in rates.items() for arm, rate in by_arm.items()}
        assert found == expected


def test_pilot_action_flips_are_the_dwell_changing_part_of_the_decision_flips(gate_pilot):
    labels = {"realtime": pairs.ARMS[0], "pathtraced": pairs.ARMS[1]}
    found = {}
    for role in perception_gate.GATED_ROLES:
        inputs = gate_pilot[role]
        gate = inputs.plan[pairs.GATE_KEY]
        counts, rows, _ledgers = perception_gate.in_process_flips(role, inputs, gate, 1.25, validate.OWN_RUN_FOUND)
        # an independent count from the ledger rows: each capture's two images, labelled by their own stream
        action = relabel = 0
        for pair in inputs.plan["pairs"]:
            for arm in pair["arms"]:
                for row in firewall.arm_record(inputs, pair, arm, validate.OWN_RUN_FOUND)["captures"]:
                    by_label = {labels[image["stream"]]: image["decision"] for image in (row["acting"], row["counterfactual"])}
                    rt, pt = by_label[pairs.ARMS[0]], by_label[pairs.ARMS[1]]
                    action += int((rt == "dwell") != (pt == "dwell"))
                    relabel += int(rt != pt and (rt == "dwell") == (pt == "dwell"))
        assert (counts["rt_pt_action_flips"], counts["rt_pt_relabel_flips"]) == (action, relabel)
        assert counts["rt_pt_action_flips"] + counts["rt_pt_relabel_flips"] == counts["rt_pt_decision_flips"] == sum(row["rt_pt_flip"] for row in rows)
        found[role] = (counts["rt_pt_action_flips"], counts["rt_pt_decision_flips"])
    if _is_j3(gate_pilot):
        # J5 review gate_report_recompute: dwell against non-dwell flips over all flips
        assert found == {"treatment": (26, 34), "shadow": (38, 49), "null_1": (30, 32), "null_2": (21, 34)}


def test_pilot_sole_channel_holds_over_the_whole_flight(gate_pilot):
    result = perception_gate.sole_channel(gate_pilot, validate.OWN_RUN_FOUND)
    pair_count = len(gate_pilot["treatment"].plan["pairs"])
    assert result["comparisons"] == 45 * pair_count and result["violations"] == 0 and result["consistent"] == result["comparisons"]
    if _is_j3(gate_pilot):
        # J5 review claim1_refute/sole_cause.json: 135 comparisons, 32 with identical override sequences and telemetry, 103 first differing one row after the first override difference
        assert (result["comparisons"], result["identical_override_sequences"]) == (135, 32)


def test_pilot_traces_attribute_carried_and_same_stream_divergences(gate_pilot):
    labels = {}
    for role in ("treatment", "null_1", "null_2"):
        inputs = gate_pilot[role]
        for pair in inputs.plan["pairs"]:
            trace = firewall.pair_trace(inputs, pair, validate.OWN_RUN_FOUND, 0.0)
            capture = trace["k_o_capture"]
            labels[(role, pair["pair_id"][:4])] = None if trace["k_o"] is None else (trace["attribution"], capture["method"], capture["root_capture"]["control_step"] if capture["root_capture"] else None)
            if role != "treatment" and trace["k_o"] is not None:
                # a same-stream null can only diverge through process noise
                assert trace["attribution"] == "process_noise", trace
    if _is_j3(gate_pilot):
        # the three treatment pairs were carried from captures 100, 300 and 250 (J5 review); the path-traced null split at capture 1700 with fractions 0.26738 and 0.26844 against theta 0.26771
        assert labels == {
            ("treatment", "1cf8"): ("renderer", "streak_carried", 100), ("treatment", "6695"): ("renderer", "streak_carried", 300), ("treatment", "ef28"): ("renderer", "streak_carried", 250),
            ("null_1", "1cf8"): None, ("null_1", "6695"): None, ("null_1", "ef28"): None,
            ("null_2", "1cf8"): ("process_noise", "capture_in_force", 1700), ("null_2", "6695"): None, ("null_2", "ef28"): None,
        }


def test_pilot_null_control_reports_its_disagreements(gate_pilot):
    found = {}
    for role in perception_gate.GATED_ROLES:
        inputs = gate_pilot[role]
        result = validate.check_null_control(inputs)
        assert result["status"] == "pass", result["details"]
        assert "disagreements: " in result["details"] and result["details"].count("decisions_differ=") == 2 * len(inputs.plan["pairs"])
        for pair in inputs.plan["pairs"]:
            trace = firewall.pair_trace(inputs, pair, validate.OWN_RUN_FOUND, 0.0)
            found[(role, pair["pair_id"][:4])] = (trace["decisions_differ"]["differ"], trace["decisions_differ_at_one_state"]["differ"], trace["override_steps_differ"]["differ"])
            assert trace["override_steps_differ"]["differ"] == 0 or trace["k_o"] is not None
    if _is_j3(gate_pilot):
        # (captures whose decisions differ of 48, of them before the first telemetry divergence, control steps whose overrides differ of 2400): this code's recorded output on J3 (commit abaaf85), which the J5 review does not hold
        assert found == {
            ("null_2", "1cf8"): (6, 1, 150), ("null_2", "6695"): (0, 0, 0), ("null_2", "ef28"): (0, 0, 0),
            ("treatment", "1cf8"): (34, 6, 1043), ("treatment", "6695"): (42, 2, 2011), ("treatment", "ef28"): (43, 3, 2049),
            ("null_1", "1cf8"): (0, 0, 0), ("null_1", "6695"): (0, 0, 0), ("null_1", "ef28"): (0, 0, 0),
            ("shadow", "1cf8"): (27, 27, 0), ("shadow", "6695"): (42, 42, 0), ("shadow", "ef28"): (42, 42, 0),
        }


def test_pilot_firewall_holds_each_attempt_to_the_sources_its_arms_flew(gate_pilot):
    # F1 and F2 read the plan's digests, the attempt's base_tree.json, the arms' manifests and receipts and the plan-time gate_sources/ copy, never the live base,
    # so an edit of the base rule after the flights (its docstring, commit "Carried dwell wording in the base") leaves the recorded attempts re-checkable
    live_rule = Path(__file__).resolve().parents[2] / "jwst_code" / perception_gate.RULE_MODULE
    for role in perception_gate.GATED_ROLES:
        inputs = gate_pilot[role]
        block = inputs.plan[pairs.GATE_KEY]
        entries = json.loads((inputs.root / firewall.BASE_TREE_FILE).read_text(encoding="utf-8"))[base.TREE_ENTRIES_KEY]
        problems = []
        static = firewall.static_sources(inputs.plan, entries, problems, inputs.root / perception_gate.SOURCE_SNAPSHOT_DIR)
        assert problems == [] and static["input_keys"] and static["gt_files"], (role, problems)
        assert hashlib.sha256((inputs.root / perception_gate.SOURCE_SNAPSHOT_DIR / perception_gate.RULE_MODULE).read_bytes()).hexdigest() == block["base_modules"][perception_gate.RULE_MODULE]
        for pair in inputs.plan["pairs"]:
            for arm in pair["arms"]:
                record = firewall.arm_record(inputs, pair, arm, validate.OWN_RUN_FOUND)
                firewall._f1(record, block, arm["arm"], entries, f"{role} {pair['pair_id']} {arm['arm']}", problems)
                firewall._f1_sealed(record, inputs.receipt(pair, arm), f"{role} {pair['pair_id']} {arm['arm']}", problems)
        assert problems == [], (role, problems)
    if _is_j3(gate_pilot):
        recorded = gate_pilot["treatment"].plan[pairs.GATE_KEY]["base_modules"][perception_gate.RULE_MODULE]
        assert recorded.startswith("e7b047ab6d99") and hashlib.sha256(live_rule.read_bytes()).hexdigest() != recorded


def test_pilot_gate_report_leads_with_action_flips_and_holds_the_whole_flight(gate_pilot, tmp_path, monkeypatch, capsys):
    # read only: the report folder is redirected under tmp_path and every other export write refused, so the pilot attempts are untouched
    target = export._target

    def guarded(path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(tmp_path.resolve()):
            raise AssertionError(f"a write outside {tmp_path}: {resolved}")
        return target(path)

    monkeypatch.setattr(export, "_target", guarded)
    monkeypatch.setattr(perception_gate, "REPORT_DIR", str(tmp_path / "gate_report"))
    for name in ("R2P_GATE_BRIGHT_PT_RATIO", "R2P_GATE_INSPECT_PHASE", "R2P_DIVERGENCE_TOLERANCE"):
        monkeypatch.delenv(name, raising=False)
    roots = {role: inputs.root for role, inputs in gate_pilot.items()}
    path = perception_gate.gate_report(roots["treatment"], roots["shadow"], roots["default"], [roots["null_1"], roots["null_2"]])
    assert path == tmp_path / "gate_report" / perception_gate.REPORT_FILE
    report = json.loads(path.read_text(encoding="utf-8"))
    sidecar = json.loads((tmp_path / "gate_report" / perception_gate.SIDECAR_FILE).read_text(encoding="utf-8"))
    assert sidecar["outputs"][perception_gate.REPORT_FILE] == hashlib.sha256(path.read_bytes()).hexdigest()
    flips = report["rt_pt_action_flips"]
    assert sorted(flips) == sorted(perception_gate.GATED_ROLES)
    for role, entry in flips.items():
        counts = report["in_process_decision_flips"][role]
        assert entry["action_flips"] + entry["relabel_flips"] == entry["decision_flips"] == counts["rt_pt_decision_flips"] and entry["compared"] == counts["rt_pt_compared"]
    # the printed line leads with the action flips over all flips per role
    line = next(text for text in capsys.readouterr().out.splitlines() if text.startswith("gate-report done "))
    # report.json sorts its keys, while the line prints the roles in their pilot order
    headline = {role: f"{flips[role]['action_flips']}/{flips[role]['decision_flips']}" for role in perception_gate.GATED_ROLES}
    assert line.startswith(f"gate-report done out={tmp_path / 'gate_report'} rt_pt_action_flips={headline} (action/decision flips) ")
    channel = report["sole_channel"]
    pair_count = len(report["pair_ids"])
    assert channel["violations"] == 0 and channel["comparisons"] == channel["consistent"] == 45 * pair_count == len(channel["rows"])
    assert "sole_channel" in report["definitions"] and "rt_pt_action_flip" in report["definitions"]
    for role in ("null_1", "null_2"):
        assert all(trace["attribution"] == "process_noise" for trace in report["traces"][role] if trace["k_o"] is not None)
    for by_arm in report["dwell_rates"].values():
        assert all(rate["override_steps"] == rate["inspect_dwell_override_steps"] + rate["carried_override_steps"] for rate in by_arm.values())
    if _is_j3(gate_pilot):
        assert {role: (entry["action_flips"], entry["decision_flips"]) for role, entry in flips.items()} == {"treatment": (26, 34), "shadow": (38, 49), "null_1": (30, 32), "null_2": (21, 34)}
        assert (channel["comparisons"], channel["identical_override_sequences"]) == (135, 32)


@pytest.fixture(scope="module")
def gate_attempt() -> Path:
    if not GATE_ATTEMPT:
        pytest.skip("R2P_TEST_GATE_ATTEMPT is unset: no collected gated attempt is named (a copy of a J2 or J3 attempt, since validate rewrites its report)")
    return _require(Path(GATE_ATTEMPT) / "plan.json").parent


def test_firewall_and_null_on_a_real_gated_attempt(gate_attempt):
    report = validate.run_checks(gate_attempt)
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["truth_firewall"]["status"] in ("pass", "not_run"), checks["truth_firewall"]["details"]
    if checks["truth_firewall"]["status"] == "not_run":
        assert checks["truth_firewall"]["details"].startswith(perception_gate.AWAITING_RECOMPUTE)
    assert checks["null_control"]["status"] == "pass", checks["null_control"]["details"]
    assert checks["modes_distinguishable"]["status"] == "pass", checks["modes_distinguishable"]["details"]


def test_first_override_difference_on_real_ledgers(gate_attempt):
    inputs = validate.AttemptInputs(gate_attempt)
    for pair in inputs.plan["pairs"]:
        records = [firewall.arm_record(inputs, pair, arm, validate.OWN_RUN_FOUND) for arm in pair["arms"]]
        assert all(record["policy"] is not None for record in records), [record["problems"] for record in records]
        found = divergence.first_override_difference(records[0]["policy"], records[1]["policy"])
        if inputs.plan[pairs.GATE_KEY]["enforce"] is False:
            assert found is None
        decision = divergence.first_decision_difference(records[0]["captures"], records[1]["captures"])
        assert found is None or (decision is not None and (found["episode_id"], found["step"]) >= (decision["episode_id"], decision["control_step"]))


def _real_gate_arm(gate_attempt):
    inputs = validate.AttemptInputs(gate_attempt)
    pair = inputs.plan["pairs"][0]
    arm = pair["arms"][0]
    record = firewall.arm_record(inputs, pair, arm, validate.OWN_RUN_FOUND)
    assert record["captures"] and record["policy"], record["problems"]
    steps = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["step"])): row for row in inputs.table("step_records") if row["mode"] == inputs.plan["mode"]}
    frames = {(row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]), row["renderer_label"]): row for row in inputs.table("frame_records") if row["mode"] == inputs.plan["mode"]}
    entries = json.loads((gate_attempt / cli.BASE_TREE_FILE).read_text(encoding="utf-8"))[base.TREE_ENTRIES_KEY]
    static = firewall.static_sources(inputs.plan, entries, [], gate_attempt / perception_gate.SOURCE_SNAPSHOT_DIR)
    return inputs, pair, arm, record, steps, frames, static


def test_each_firewall_check_names_a_tampered_real_ledger(gate_attempt, tmp_path):
    inputs, pair, arm, record, steps, frames, static = _real_gate_arm(gate_attempt)
    block, settings, label = inputs.plan[pairs.GATE_KEY], inputs.plan["settings"], "real arm"
    receipt = inputs.receipt(pair, arm)
    for check in (lambda r, out: firewall._f1_sealed(r, receipt, label, out), lambda r, out: firewall._f3(r, frames, pair["pair_id"], arm["arm"], block, label, out),
                  lambda r, out: firewall._f4(r, block, label, out), lambda r, out: firewall._f5(r, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, out)):
        problems = []
        check(record, problems)
        assert problems == []
    # F5 under a stop-on plan expects each episode's flown control steps: the whole budget passes as before, and a flown end one step short names the extra policy row
    budget = int(settings["max_steps"])
    episodes = range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + int(settings["episodes"]))
    problems = []
    firewall._f5(record, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, problems, flown={episode: budget for episode in episodes})
    assert problems == []
    firewall._f5(record, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, problems, flown={episode: budget - 1 for episode in episodes})
    assert any(problem.startswith(f"{label}: policy inputs rows {len(record['policy'])} unique {len(record['policy'])} against {len(record['policy']) - len(episodes)} control steps") for problem in problems), problems
    edited = copy.deepcopy(record)
    edited["captures"][0]["acting"]["class_px"][0] += 1
    problems = []
    firewall._f4(edited, block, label, problems)
    assert any("replay gives" in problem or "class pixels" in problem for problem in problems)
    problems = []
    firewall._f3(edited, frames, pair["pair_id"], arm["arm"], block, label, problems)
    assert any("decodes to" in problem for problem in problems)
    dropped = copy.deepcopy(record)
    dropped["captures"].pop()
    problems = []
    firewall._f3(dropped, frames, pair["pair_id"], arm["arm"], block, label, problems)
    assert any("ledger captures" in problem for problem in problems)
    flipped = copy.deepcopy(record)
    flipped["policy"][-1]["override"] = [not value for value in flipped["policy"][-1]["override"]]
    problems = []
    firewall._f5(flipped, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, problems)
    assert any("override" in problem for problem in problems)
    nudged = copy.deepcopy(record)
    nudged["policy"][0]["action"][0][0] += 1.0
    problems = []
    firewall._f5(nudged, steps, pair["pair_id"], arm["arm"], block, settings, static, receipt, label, problems)
    assert any("action" in problem for problem in problems)
    rewritten = copy.deepcopy(record)
    copy_path = tmp_path / "perception_gate.jsonl"
    copy_path.write_bytes(Path(record["outputs"]["perception_gate_ledger"]).read_bytes() + b"\n")
    rewritten["outputs"] = {**record["outputs"], "perception_gate_ledger": copy_path}
    problems = []
    firewall._f1_sealed(rewritten, receipt, label, problems)
    assert any("changed after the arm was accepted" in problem for problem in problems)


def test_gate_cli_calibrates_and_refuses_a_report_of_ungated_attempts(capsys):
    _require(LADDER / "perception")
    out = SCRATCH_TEST_BASE / f"gatecli_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    try:
        assert cli.main(["gate-calibrate", "--attempt", LADDER.as_posix(), "--out-root", out.as_posix()]) == cli.EXIT_OK
        printed = capsys.readouterr().out.strip().splitlines()[-1]
        assert printed.startswith("CALIBRATION=") and Path(printed.split("=", 1)[1]).is_file()
        ladder = LADDER.as_posix()
        assert cli.main(["gate-report", "--treatment", ladder, "--shadow", ladder, "--default", ladder, "--null", ladder, "--null", ladder]) == cli.EXIT_REFUSED
        assert "the default attempt must be ungated and the other four gated" in capsys.readouterr().out
        assert not (LADDER / perception_gate.REPORT_DIR).exists()
        assert cli.main(["gate-report", "--treatment", (out / "absent").as_posix(), "--shadow", ladder, "--default", ladder, "--null", ladder, "--null", ladder]) == cli.EXIT_REFUSED
    finally:
        shutil.rmtree(out, ignore_errors=True)
