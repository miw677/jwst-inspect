"""We test version 1.4's perception-gated dwell on the harness side: the policy table and modes, gated plans built and dry-validated on the real base with a calibration fitted on the real v3 ladder scoring, the plan loader's gate checks, the arm argv, the manifest normalization, the calibration, the firewall's source checks on the real base and the explained-divergence rule; the checks of a flown gated attempt skip by name until R2P_TEST_GATE_ATTEMPT names one."""

from __future__ import annotations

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

from r2p_harness import arms, base, cli, divergence, export, firewall, pairs, perception, perception_gate, streams, validate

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


def _ladder_knobs(mp) -> None:
    """We set the scenario knobs to the ladder plan's own settings, so a plan of them derives the ladder's pair ids and seeds."""
    settings = pairs.load_plan(LADDER / "plan.json")["settings"]
    for key, name in SETTING_KNOBS.items():
        mp.setenv(name, str(settings[key]))
    mp.setenv("R2P_RESOLUTION", f"{settings['resolution_w']} {settings['resolution_h']}")
    mp.setenv("R2P_CONFIG_SET", ";".join(f"{field}={json.dumps(value)}" for field, value in settings.get(pairs.CONFIG_SET_KEY, [])))


def test_policy_table_keeps_the_ungated_entries_and_adds_the_gated_dwell():
    assert pairs.HARNESS_VERSION == "1.4"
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
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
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
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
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
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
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
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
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
        monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
        rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1", "--policy", GATED])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_OK, out[-3000:]
        attempt = Path(out.strip().splitlines()[-1].split("=", 1)[1])
        plan = pairs.load_plan(attempt / cli.PLAN_FILE)
        assert export.sha256_file(attempt / perception_gate.SPEC_FILE) == plan[pairs.GATE_KEY]["spec_sha256"]
        assert set(cli.GATE_PLAN_KNOBS) <= set(plan["knob_snapshot"]) and plan["knob_snapshot"]["R2P_GATE_CALIBRATION"] == calibration.as_posix()
        argv = json.loads(json.dumps(arms.launcher_argv(plan, plan["pairs"][0], "path_traced", plan["settings"])["argv"]))
        assert argv[-4:] == [perception_gate.GATE_FLAG, (attempt / perception_gate.SPEC_FILE).as_posix(), perception_gate.STREAM_FLAG, "pathtraced"]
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


def test_static_firewall_sources_of_the_real_base(monkeypatch, probed, calibration):
    monkeypatch.setenv("R2P_GATE_CALIBRATION", calibration.as_posix())
    plan = pairs.build_plan("jwst_nominal", 1, GATED, ATTEMPT, {}, _block(probed), gate_inputs=_inputs(probed))
    problems = []
    static = firewall.static_sources(plan, probed["tree"][base.TREE_ENTRIES_KEY], problems)
    assert problems == []
    assert len(static["input_keys"]) == 10 and "inspection_enabled" in static["input_keys"] and "observation" in static["input_keys"]
    assert static["gt_files"] and all(name.endswith((".png", ".json")) for name in static["gt_files"])
    altered = copy.deepcopy(plan)
    altered[pairs.GATE_KEY]["base_modules"][perception_gate.RULE_MODULE] = "0" * 64
    problems = []
    firewall.static_sources(altered, probed["tree"][base.TREE_ENTRIES_KEY], problems)
    assert len(problems) == 1 and "the base changed after the flight" in problems[0]


def test_parser_offers_the_gate_flags(probed):
    flags = probed["profile"]["flags"]
    assert all(flag in flags for flag in perception_gate.LAUNCH_FLAGS)
    assert flags[perception_gate.STREAM_FLAG]["choices"] == list(perception_gate.SECTION_LABELS)


def _trace(k_d=None, k_o=None, first=None, overrides=({}, {})):
    return {"pair_id": "f" * 16, "problems": [], "k_d": k_d, "k_o": k_o, "first_divergence": first, "attribution": None, "overrides": list(overrides)}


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
    assert firewall.explained(_trace(k_d, k_o, None, split), sha, other, quiet)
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


@pytest.fixture(scope="module")
def gate_attempt() -> Path:
    if not GATE_ATTEMPT:
        pytest.skip("R2P_TEST_GATE_ATTEMPT is unset: no gated attempt has been flown and collected yet (proof runs J2 and J3)")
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
