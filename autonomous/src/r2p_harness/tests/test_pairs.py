"""We test the plan builder, the base block, the dry validation, the run-root policy, the plan round trip and every re-derivation load_plan applies, against the real base and real run outputs, without touching any allocation."""

from __future__ import annotations

import copy
import getpass
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import uuid
from pathlib import Path

import pytest

from r2p_harness import arms, base, export, pairs, schema, seed_registry, streams

SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED", "R2P_SEED_MAX", "R2P_CONFIG_SET",
    # the seed floor and the seed registry check (D-jwei-076, D-jwei-083)
    "R2P_SEED_MIN", "R2P_SEED_EXCLUDE_FILE",
    # launcher_argv reads these when the tests build the arm argvs the base validator judges
    "R2P_LAUNCH_MODE", "R2P_FACTORY_ROOT",
    # the survey pin and the condition flags of version 1.2
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
]
# a scratch-shaped attempt root that build_plan accepts without creating anything on disk
SCRATCH_ROOT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness")
ATTEMPT = SCRATCH_ROOT / "r2p_20261004T000000Z_deadbeef"
OTHER_ATTEMPT = SCRATCH_ROOT / "r2p_20261005T000000Z_cafebabe"
# probes that construct the base's storage guard need a real folder under the member's scratch
SCRATCH_TEST_BASE = SCRATCH_ROOT / "_pytest"
PROFILE_FILE = "base_profile.json"
PAIR_ID = re.compile(r"^[0-9a-f]{16}$")
ATTEMPT_ID = re.compile(r"^r2p_\d{8}T\d{6}Z_[0-9a-f]{8}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
# the superseded refusal wording, assembled from parts so this file does not match itself
STALE_TEXTS = (re.compile("version" + r"\s+" + "one", re.IGNORECASE),)
STALE_SCAN_SUFFIXES = (".py", ".md", ".json")
STALE_SCAN_SKIP = ("decisions.md",)
# the package holds 18 modules, the README, FOR_HUMANS, the design document, the schema and 18 test files
STALE_SCAN_MIN_FILES = 30
# change plan W04 and section 12 acceptance: the v1 scenario digest and the first three pairs under the base seed range
V1_SCENARIO_DIGEST = "7a2e52a274caffb2"
V1_PAIR_IDS = ("d8885337608b48cb", "512aa181b084c53c", "823cb591437f8a2d")
V1_LAUNCHER_SEEDS = (194284856, 1793652487, 360475905)
# O interface/dashboard/dashboard_config.py:61 / N interface/run_config.py:79
BASE_SEED_RANGE = [0, 2147483647]
ABOVE_RANGE_SEED_MAX = 4294967295
DIRECTIONAL_SET = 'survey_mode="directional"'
# an R2P_CONFIG_SET edit of a field neither pinned nor passed by flag, and a second one to show that edit order is part of the scenario
TARGET_SET = 'inspection_target="whole"'
KEEP_50_SET = "capture.keep_by_cadence.50=2"
# the knob values of the non-neutral condition plans; the qualification smokes fly the same values (jwst_code qualify/recipe.py smoke-delays and smoke-cw)
NON_NEUTRAL_KNOBS = {"R2P_OBSERVATION_DELAY_STEPS": "2", "R2P_COMMAND_DELAY_STEPS": "5", "R2P_RELATIVE_MOTION": "cw", "R2P_CW_ORBIT_PERIOD_S": "5554", "R2P_PUBLISHED_THRUSTERS": "1"}
# D-jwei-076: G3-12's held-out seeds lie above R01's ceiling 1073741823 and at or below the base range
HELD_OUT_MIN = 1073741824
# the v3 ladder attempt (Slurm job 27323) whose real arm receipt marks a copied pair as flown for the registry tests
LADDER = Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
# O and N run-config validators refuse a --set field the config does not hold with this text (F/compat_evidence/dry_validate_set.out)
UNKNOWN_FIELD_TEXT = "Unknown configuration field"


def _clear(mp) -> None:
    """We clear every scenario and launch knob on a monkeypatch so the documented defaults apply."""
    for name in SCENARIO_KNOBS:
        mp.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario knob so each test starts from the documented defaults."""
    _clear(monkeypatch)


def _scratch_dir() -> Path:
    """We create a fresh folder under the member's private scratch for one probe, the only place the storage guard probe runs."""
    root = SCRATCH_TEST_BASE / f"pairs_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    return root


def _git_record(root: Path) -> dict:
    """We read the base checkout's commit and the tree id of the base subtree with git, read-only."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()
    prefix = git("rev-parse", "--show-prefix").rstrip("/")
    return {"commit": git("rev-parse", "HEAD"), "prefix": prefix, "subtree": git("rev-parse", f"HEAD:{prefix}")}


def _probe(root: base.BaseRoot, settings: dict) -> dict:
    """We take the tree digest, the profile, the storage verdict and the git record of a real base."""
    scratch = _scratch_dir()
    try:
        storage = base.run_probe(root, "storage", {"scratch": scratch.as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"root": root, "tree": base.tree_digest(root), "profile": base.run_probe(root, "profile"), "storage": storage, "git": _git_record(root.path)}


def _block(probed: dict) -> dict:
    """We compose a draft base block from the real probe documents."""
    return pairs.base_block(probed["root"], probed["tree"], probed["profile"], probed["storage"], probed["git"], PROFILE_FILE)


def _argvs(plan: dict) -> dict:
    """We build every planned arm argv with the real launcher_argv, keyed by run id."""
    return {arm["run_id"]: arms.launcher_argv(plan, pair, arm["arm"], plan["settings"])["argv"] for pair in plan["pairs"] for arm in pair["arms"]}


def _validate(plan: dict, root: base.BaseRoot) -> dict:
    """We let the base's own validator judge every planned arm argv."""
    return base.run_probe(root, "validate", {"argvs": _argvs(plan)})


def _complete(draft: dict, root: base.BaseRoot) -> dict:
    """We dry-validate a draft plan through the real base and attach the verdict."""
    return pairs.attach_dry_validation(draft, pairs.dry_validation_block(draft, _validate(draft, root)))


@pytest.fixture(scope="module")
def probed(base_root) -> dict:
    """We probe the base under test once for this module: tree digest, profile, storage guard and git record."""
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        settings = pairs.scenario_settings()
    return _probe(base_root, settings)


@pytest.fixture(scope="module")
def complete_plan(probed) -> dict:
    """We build one two-pair plan with the documented defaults and dry-validate it through the real base validator."""
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        draft = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_SEED_MAX": None, "R2P_CONFIG_SET": None, "JWST_PROJECT_SEED": None}, _block(probed))
        return _complete(draft, probed["root"])


@pytest.fixture
def block(probed) -> dict:
    """We compose a fresh draft base block for one test."""
    return _block(probed)


@pytest.fixture
def plan(complete_plan) -> dict:
    """We hand each test its own copy of the dry-validated plan."""
    return copy.deepcopy(complete_plan)


def _tampered(path: Path, mutate) -> Path:
    """We copy the written plan, apply MUTATE to the dict, and write the copy beside it."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    mutate(doc)
    target = path.parent / f"tampered_{_tampered.counter}.json"
    _tampered.counter += 1
    target.write_text(json.dumps(doc), encoding="utf-8")
    return target


_tampered.counter = 0


def _reseal(doc: dict) -> None:
    """We recompute the base block digest after an edit, as a careful hand edit would, so the later checks are the ones under test."""
    doc[pairs.BASE_BLOCK_DIGEST_KEY] = pairs.base_block_digest(doc[pairs.BASE_KEY])


def test_package_texts_carry_no_superseded_version_wording():
    # the refusals once said "version" plus "one"; they now name pairs.HARNESS_VERSION, and decisions.md keeps its dated wording
    package = Path(pairs.__file__).resolve().parent
    files = sorted(path for path in package.rglob("*") if path.is_file() and path.suffix in STALE_SCAN_SUFFIXES and path.name not in STALE_SCAN_SKIP and "__pycache__" not in path.parts)
    hits = [f"{path.relative_to(package)}:{number}: {pattern.pattern}" for path in files for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) for pattern in STALE_TEXTS if pattern.search(line)]
    print(f"stale text scan package={package} files={len(files)} patterns={[pattern.pattern for pattern in STALE_TEXTS]} hits={hits}", flush=True)
    assert len(files) >= STALE_SCAN_MIN_FILES and hits == []


def test_harness_version_is_the_readme_scope_title():
    # the refusal messages name pairs.HARNESS_VERSION, so it must be the version README section 1 describes
    readme = (Path(pairs.__file__).resolve().parent / "README.md").read_text(encoding="utf-8")
    assert f"\n## 1. Scope Of Version {pairs.HARNESS_VERSION}\n" in readme


def test_policies_and_arms_match_contract():
    # README section 6 fixes the policy table and the arm labels; the only policy that consumes images is the gated Scripted dwell of version 1.4;
    # the G3-07 state-only viewpoint chooser (ppo_nbv) consumes none
    assert set(pairs.POLICIES) == {"scripted", "bc", "ppo", "scripted_gated_dwell", "ppo_nbv"}
    assert pairs.POLICIES["scripted"] == {"policy_kind": "scripted", "consumes_images": False}
    assert [name for name, p in pairs.POLICIES.items() if p["consumes_images"] is not False] == ["scripted_gated_dwell"]
    assert pairs.ARMS == ("rasterized", "path_traced")
    assert pairs.RENDERER_CODE_NAMES == {"rasterized": "RealTimePathTracing", "path_traced": "PathTracing"}
    assert pairs.MODES == ("replay", "closed_loop_null", "closed_loop")
    # the mirrored base acceptance sets and their citations are gone; the probe and the base validator judge those values
    for name in ("CAPTURE_EVERY_ACCEPTED", "SAVE_MODE_ACCEPTED", "KEEP_EPISODES_ACCEPTED", "RESOLUTION_RANGE", "PT_SPP_RANGE"):
        assert not hasattr(pairs, name), name
    source = Path(pairs.__file__).read_text(encoding="utf-8")
    assert "dashboard_config" not in source and "\t" not in source and "\u2014" not in source


def test_scenario_settings_defaults():
    # the documented defaults of README section 3 come back when no knob is set, with no config_set key
    settings = pairs.scenario_settings()
    assert settings == {
        "scene_source": "group1", "group1_scene_mode": "jwst", "controller": "scripted", "checkpoint": "",
        "episodes": 1, "max_steps": 2400, "abort_every": 0, "abort_trigger_step": 600, "display_speed": 4,
        "capture_every": 100, "resolution_w": 2464, "resolution_h": 2056, "pt_spp": 128, "save_mode": 3,
        "keep_episodes": 5, "device": "cuda:0",
    }


def test_v1_knob_set_keeps_v1_digest_and_pair_ids(v1_arm_roots, monkeypatch, block):
    # plan W04 acceptance: the v1 knob set with an empty R2P_CONFIG_SET digests to 7a2e52a274caffb2 and pair 0 is the v1 pair, as V1/plan.json recorded them
    v1_plan = json.loads((v1_arm_roots["rasterized"].parents[2] / "plan.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("R2P_CONFIG_SET", "")
    settings = pairs.scenario_settings()
    assert settings == v1_plan["settings"]
    assert streams.scenario_digest(settings) == v1_plan["scenario_digest"] == V1_SCENARIO_DIGEST
    draft = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert draft["scenario_digest"] == V1_SCENARIO_DIGEST
    assert tuple(p["pair_id"] for p in draft["pairs"]) == V1_PAIR_IDS
    assert draft["pairs"][0]["pair_id"] == v1_plan["pairs"][0]["pair_id"]
    # the v1 pair keeps its launcher seed; pair 2 had a seed above the base range under v1 and is now reduced into it
    assert tuple(p["launcher_seed"] for p in draft["pairs"]) == V1_LAUNCHER_SEEDS
    assert draft["pairs"][0]["launcher_seed"] == v1_plan["pairs"][0]["launcher_seed"]
    assert draft["seed_max"] == pairs.SEED_MAX_DEFAULT == block["seed_range"][1]


def test_scenario_settings_reads_env_and_refuses_harness_owned_values(monkeypatch):
    # knobs override defaults; malformed resolution, non-positive counts, negative modes, unknown controller and episodes above retention are refused
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    monkeypatch.setenv("R2P_MAX_STEPS", "300")
    monkeypatch.setenv("R2P_PT_SPP", "64")
    settings = pairs.scenario_settings()
    assert (settings["resolution_w"], settings["resolution_h"], settings["max_steps"], settings["pt_spp"]) == (1920, 1080, 300, 64)
    monkeypatch.setenv("R2P_RESOLUTION", "1920x1080")
    with pytest.raises(ValueError, match="R2P_RESOLUTION"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_RESOLUTION", "1920 0")
    with pytest.raises(ValueError, match="resolution_h=0 must be at least 1"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    for name, setting in (("R2P_CAPTURE_EVERY", "capture_every"), ("R2P_PT_SPP", "pt_spp"), ("R2P_MAX_STEPS", "max_steps"), ("R2P_DISPLAY_SPEED", "display_speed")):
        monkeypatch.setenv(name, "0")
        with pytest.raises(ValueError, match=f"{setting}=0 must be at least 1"):
            pairs.scenario_settings()
        monkeypatch.delenv(name)
    monkeypatch.setenv("R2P_SAVE_MODE", "-1")
    with pytest.raises(ValueError, match="save_mode=-1 must be non-negative"):
        pairs.scenario_settings()
    monkeypatch.delenv("R2P_SAVE_MODE")
    monkeypatch.setenv("R2P_ABORT_EVERY", "-2")
    with pytest.raises(ValueError, match="abort_every=-2 must be non-negative"):
        pairs.scenario_settings()
    monkeypatch.delenv("R2P_ABORT_EVERY")
    monkeypatch.setenv("R2P_CONTROLLER", "random")
    with pytest.raises(ValueError, match="R2P_CONTROLLER"):
        pairs.scenario_settings()
    monkeypatch.delenv("R2P_CONTROLLER")
    monkeypatch.setenv("R2P_EPISODES", "6")
    monkeypatch.setenv("R2P_KEEP_EPISODES", "5")
    with pytest.raises(ValueError, match="R2P_EPISODES=6 exceeds R2P_KEEP_EPISODES=5"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_EPISODES", "5")
    assert pairs.scenario_settings()["episodes"] == 5
    # an explicitly empty R2P_DEVICE stays empty, so the launcher omits --device and follows the base default device (DEC-8), and the scenario digest records the choice
    default_digest = streams.scenario_digest(pairs.scenario_settings())
    monkeypatch.setenv("R2P_DEVICE", "")
    empty = pairs.scenario_settings()
    assert empty["device"] == "" and streams.scenario_digest(empty) != default_digest
    monkeypatch.setenv("R2P_DEVICE", "cuda:1")
    assert pairs.scenario_settings()["device"] == "cuda:1"


def test_scenario_settings_leaves_base_value_sets_to_the_base(monkeypatch, probed):
    # values only the base can judge pass scenario_settings and are refused by the base's own profile and storage guard
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "25")
    monkeypatch.setenv("R2P_KEEP_EPISODES", "6")
    settings = pairs.scenario_settings()
    assert (settings["capture_every"], settings["keep_episodes"]) == (25, 6)
    findings = {finding.item: finding for finding in base.check_profile(probed["profile"], settings, "livestream")}
    assert findings["range:capture_every"].status == "fail" and findings["range:capture_every"].detected == 25, findings["range:capture_every"].as_dict()
    scratch = _scratch_dir()
    try:
        storage = base.run_probe(probed["root"], "storage", {"scratch": scratch.as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    assert all("keep_episodes" in verdict["error"] for verdict in storage["results"].values()), storage["results"]
    with pytest.raises(ValueError, match="accepted none"):
        base.storage_choice(storage)


def test_parse_config_set_accepts_ordered_json_edits():
    # FIELD=JSON_VALUE edits come back in order as [field, value] pairs, and a ';' inside a JSON string stays in the value
    assert pairs.parse_config_set("") == []
    assert pairs.parse_config_set("   ") == []
    assert pairs.parse_config_set(DIRECTIONAL_SET) == [["survey_mode", "directional"]]
    edits = pairs.parse_config_set(' note="a;b" ; capture.keep_by_cadence.100=5;scripted.orbit_speed_mps=0.5;flag=false;items=[1, 2]')
    assert edits == [["note", "a;b"], ["capture.keep_by_cadence.100", 5], ["scripted.orbit_speed_mps", 0.5], ["flag", False], ["items", [1, 2]]]
    # sibling paths that share a name prefix but not a dotted parent do not overlap
    assert pairs.parse_config_set("capture.archive=false;capture.archived=1;scripted.a=1;scripted.b=2") == [["capture.archive", False], ["capture.archived", 1], ["scripted.a", 1], ["scripted.b", 2]]


@pytest.mark.parametrize("text, message", [
    ("survey_mode", "has no '='"),
    ("survey_mode=directional", "is not JSON"),
    ('survey_mode="a" extra', "unexpected text"),
    ('survey_mode="a";survey_mode="b"', r"edits 'survey_mode' \(edit 1\) and 'survey_mode' \(edit 2\) write overlapping config paths"),
    # a later parent edit replaces an earlier child edit, and a later child edit rewrites an earlier parent, so either order is refused naming both fields
    ("capture.archive=false;capture={}", r"edits 'capture.archive' \(edit 1\) and 'capture' \(edit 2\) write overlapping"),
    ('scripted={};note="x";scripted.orbit_speed_mps=0.5', r"edits 'scripted' \(edit 1\) and 'scripted.orbit_speed_mps' \(edit 3\) write overlapping"),
    ("continuous=false", "would override the harness pins"),
    ("continuous.flag=1", "would override the harness pins"),
    # the field the --no-u2-handoff pin sets is pinned too, since the base applies --set after the flags
    ("u2_handoff=true", "would override the harness pins"),
    ('bad field="x"', "is not a dotted name"),
    ("a..b=1", "is not a dotted name"),
    ("a=1;", "ends with an empty edit"),
    ("a=1;;b=2", "has no '='"),
    ("a=", "is not JSON"),
])
def test_parse_config_set_refuses(text, message):
    # a malformed, overlapping or pin-overriding edit is refused with the knob named
    with pytest.raises(ValueError, match=message) as info:
        pairs.parse_config_set(text)
    assert "R2P_CONFIG_SET" in str(info.value)


def test_seed_max_enters_the_digest_only_when_changed(monkeypatch, block):
    # a seed ceiling other than the default changes every seed, so it joins the scenario and gives new pair ids, while the default keeps the v1 digest and pair ids
    default = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert pairs.SEED_MAX_KEY not in default["settings"]
    monkeypatch.setenv("R2P_SEED_MAX", str(pairs.SEED_MAX_DEFAULT))
    assert pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)["scenario_digest"] == default["scenario_digest"]
    lowered_max = pairs.SEED_MAX_DEFAULT - 1
    monkeypatch.setenv("R2P_SEED_MAX", str(lowered_max))
    lowered = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert lowered["settings"][pairs.SEED_MAX_KEY] == lowered["seed_max"] == lowered_max
    assert lowered["scenario_digest"] != default["scenario_digest"] and lowered["pairs"][0]["pair_id"] != default["pairs"][0]["pair_id"]


def test_dry_validation_refuses_an_undone_pin_and_another_device(probed, block, plan):
    # the real base resolves u2_handoff true when a later flag undoes the --no-u2-handoff pin, and a plan whose device differs from the one the base resolves is refused before any flight
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    pinned = [flag for flag in base.OPTIONAL_PIN_FIELDS if flag in draft["base"]["optional_pins"]]
    if pinned:
        undone = {run_id: [*argv, "--u2-handoff"] for run_id, argv in _argvs(draft).items()}
        result = base.run_probe(probed["root"], "validate", {"argvs": undone})
        assert all(verdict["ok"] and verdict["u2_handoff"] is True for verdict in result["results"].values()), result["results"]
        with pytest.raises(ValueError, match=r"resolves u2_handoff=True .* detected against False, the value the plan pins with --no-u2-handoff"):
            pairs.dry_validation_block(draft, result)
    result = _validate(draft, probed["root"])
    effective = {verdict["device_effective"] for verdict in result["results"].values()}
    assert effective == {draft["settings"]["device"]}, effective
    other = copy.deepcopy(draft)
    other["settings"]["device"] = "cuda:1"
    with pytest.raises(ValueError, match=r"resolves the physics device 'cuda:0' .* detected against the planned R2P_DEVICE='cuda:1'"):
        pairs.dry_validation_block(other, result)


def test_config_set_enters_the_digest_only_when_set(monkeypatch, block):
    # an R2P_CONFIG_SET edit joins the scenario, changing the digest and pair ids, and edit order is part of the scenario
    default = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    monkeypatch.setenv("R2P_CONFIG_SET", TARGET_SET)
    targeted = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert targeted["settings"][pairs.CONFIG_SET_KEY] == [["inspection_target", "whole"]]
    assert targeted["scenario_digest"] != default["scenario_digest"]
    assert targeted["pairs"][0]["pair_id"] != default["pairs"][0]["pair_id"]
    monkeypatch.setenv("R2P_CONFIG_SET", f"{TARGET_SET};{KEEP_50_SET}")
    forward = pairs.scenario_settings()
    monkeypatch.setenv("R2P_CONFIG_SET", f"{KEEP_50_SET};{TARGET_SET}")
    reverse = pairs.scenario_settings()
    assert streams.scenario_digest(forward) != streams.scenario_digest(reverse)
    # the edits reach the argv as --set FIELD=JSON_VALUE after the harness pins
    assert arms.config_set_edits(forward) == [TARGET_SET, KEEP_50_SET]


def test_survey_pin_and_neutral_conditions_keep_the_v1_digest(monkeypatch, block):
    # the directional pin and the neutral condition values stay out of the settings, so the v1 digest, pair ids and seeds hold whether the knobs are unset or set to their defaults; any other value joins the digest
    default = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert default["scenario_digest"] == V1_SCENARIO_DIGEST and tuple(p["pair_id"] for p in default["pairs"]) == V1_PAIR_IDS
    assert tuple(p["launcher_seed"] for p in default["pairs"]) == V1_LAUNCHER_SEEDS
    assert pairs.SURVEY_MODE_KEY not in default["settings"] and not set(base.CONDITION_KEYS) & set(default["settings"])
    explicit = {"R2P_SURVEY_MODE": "directional", "R2P_OBSERVATION_DELAY_STEPS": "0", "R2P_COMMAND_DELAY_STEPS": "0", "R2P_RELATIVE_MOTION": "none", "R2P_CW_MEAN_MOTION_RADPS": "", "R2P_CW_ORBIT_PERIOD_S": "", "R2P_PUBLISHED_THRUSTERS": "0"}
    for name, value in explicit.items():
        monkeypatch.setenv(name, value)
    assert pairs.scenario_settings() == default["settings"]
    # the inline knob defaults are the base's neutral values, so an unset knob and the base default never disagree
    for name in explicit:
        monkeypatch.delenv(name)
    assert pairs.condition_knobs() == base.CONDITION_NEUTRAL
    monkeypatch.setenv("R2P_SURVEY_MODE", "regions")
    regions = pairs.scenario_settings()
    assert regions[pairs.SURVEY_MODE_KEY] == "regions" and streams.scenario_digest(regions) != V1_SCENARIO_DIGEST
    monkeypatch.delenv("R2P_SURVEY_MODE")
    digests = {V1_SCENARIO_DIGEST}
    for name, value in NON_NEUTRAL_KNOBS.items():
        monkeypatch.setenv(name, value)
        settings = pairs.scenario_settings()
        key = name.removeprefix("R2P_").lower()
        assert settings[key] == pairs.condition_knobs()[key] != base.CONDITION_NEUTRAL[key]
        digests.add(streams.scenario_digest(settings))
        monkeypatch.delenv(name)
    assert len(digests) == len(NON_NEUTRAL_KNOBS) + 1
    for name, value, message in (("R2P_CW_ORBIT_PERIOD_S", "long", "is not a number"), ("R2P_CW_MEAN_MOTION_RADPS", "nan", "is not finite"), ("R2P_OBSERVATION_DELAY_STEPS", "two", "does not cast to int")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=message):
            pairs.scenario_settings()
        monkeypatch.delenv(name)


def test_config_set_survey_edit_is_refused_against_the_pin(monkeypatch):
    # the harness owns the survey field through R2P_SURVEY_MODE, so an edit of it conflicts with the pin or repeats it, and neither is a second route to the same navigation
    monkeypatch.setenv("R2P_CONFIG_SET", 'survey_mode="regions"')
    with pytest.raises(ValueError, match=re.escape("""edit survey_mode="regions" conflicts with the survey pin R2P_SURVEY_MODE='directional'""")):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_CONFIG_SET", DIRECTIONAL_SET)
    with pytest.raises(ValueError, match=re.escape("""edit survey_mode="directional" repeats the survey pin R2P_SURVEY_MODE='directional'""")):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_SURVEY_MODE", "regions")
    monkeypatch.setenv("R2P_CONFIG_SET", f"{TARGET_SET};{DIRECTIONAL_SET}")
    with pytest.raises(ValueError, match=re.escape("""edit survey_mode="directional" conflicts with the survey pin R2P_SURVEY_MODE='regions'""")):
        pairs.scenario_settings()


def test_base_block_from_real_probes(probed, block):
    # the draft block carries every schema key but the planned conditions, the planned dimensions and the dry validation, read from the real tree digest, profile and storage guard
    required = schema.load_schema()["documents"]["plan"]["items"]["base"]["required_keys"]
    assert list(block) == [key for key in required if key not in (pairs.CONDITIONS_KEY, pairs.DIMENSIONS_KEY, pairs.DRY_VALIDATION_KEY)]
    assert {key: block[key] for key in pairs.CAPABILITY_KEYS} == base.condition_capabilities(probed["profile"])
    root = probed["root"]
    assert block["contract_version"] == base.BASE_CONTRACT_VERSION
    assert block["root"] == root.path.as_posix() and block["root_source"] == root.source
    assert block["tree_sha256"] == probed["tree"]["sha256"] and HEX64.match(block["tree_sha256"]) and block["tree_files"] == probed["tree"]["files"] > 0
    assert block["git"] == probed["git"] and block["git"] is not probed["git"]
    assert block["interpreter"] == str(base.interpreter())
    assert block["profile_file"] == PROFILE_FILE and block["profile_digest"] == base.profile_digest(probed["profile"])
    assert block["seed_range"] == BASE_SEED_RANGE
    assert block["session_close_supported"] is (probed["profile"].get("session_close_supported") is True)
    assert block["storage_dir_name"] == "group2_capture"
    assert block["save_intervals"] == {str(mode): interval for mode, interval in base.save_intervals(probed["profile"]).items()}
    assert block["optional_pins"] == base.optional_pins(probed["profile"])
    assert arms.save_intervals_from(block["save_intervals"]) == base.save_intervals(probed["profile"])


def test_base_block_refuses_documents_of_another_base(probed):
    # a profile, tree or storage document of another root, a path for the root, an empty git record, a nested profile file name and a profile without its probe run are refused
    root, tree, profile, storage, git = probed["root"], probed["tree"], probed["profile"], probed["storage"], probed["git"]
    elsewhere = {**profile, "base_root": "/data/shared/env"}
    with pytest.raises(ValueError, match="the profile describes base root /data/shared/env"):
        pairs.base_block(root, tree, elsewhere, storage, git, PROFILE_FILE)
    with pytest.raises(ValueError, match="the tree digest describes base root"):
        pairs.base_block(root, {**tree, "root": "/data/shared/env"}, profile, storage, git, PROFILE_FILE)
    with pytest.raises(ValueError, match="the storage probe document carries no 'base_root'"):
        pairs.base_block(root, tree, profile, {}, git, PROFILE_FILE)
    with pytest.raises(ValueError, match="expects a base.BaseRoot"):
        pairs.base_block(root.path, tree, profile, storage, git, PROFILE_FILE)
    with pytest.raises(ValueError, match="non-empty git record"):
        pairs.base_block(root, tree, profile, storage, {}, PROFILE_FILE)
    with pytest.raises(ValueError, match="profile file name"):
        pairs.base_block(root, tree, profile, storage, git, f"job/{PROFILE_FILE}")
    with pytest.raises(ValueError, match="probe_run.interpreter"):
        pairs.base_block(root, tree, {key: value for key, value in profile.items() if key != "probe_run"}, storage, git, PROFILE_FILE)


def test_build_plan_structure_and_identifiers(block):
    # run ids and arm roots follow README section 4; seeds follow the v2 derivation under seed_max; the base block is recorded with its digest
    snapshot = {"R2P_MAX_STEPS": None}
    draft = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, snapshot, block)
    assert draft["attempt_id"] == ATTEMPT.name
    assert draft["attempt_root"] == ATTEMPT.as_posix()
    assert draft["mode"] == "closed_loop_null"
    assert draft["policy"] == {"policy_id": "scripted", "policy_kind": "scripted", "consumes_images": False}
    assert draft["derivation_version"] == streams.DERIVATION_VERSION
    assert draft["schema_version"] == schema.SCHEMA_VERSION
    assert draft["project_seed"] == 50
    assert draft["seed_max"] == pairs.SEED_MAX_DEFAULT
    assert draft["scenario_digest"] == streams.scenario_digest(draft["settings"])
    assert draft["knob_snapshot"] == snapshot
    # build_plan adds the planned conditions and dimensions it derives from the settings and the block's capabilities, and copies everything else
    assert {key: value for key, value in draft["base"].items() if key not in (pairs.CONDITIONS_KEY, pairs.DIMENSIONS_KEY)} == block and draft["base"] is not block
    assert pairs.CONDITIONS_KEY not in block and draft["base"][pairs.CONDITIONS_KEY] == pairs.planned_conditions(block, draft["settings"])
    assert pairs.DIMENSIONS_KEY not in block and draft["base"][pairs.DIMENSIONS_KEY] == pairs.planned_dimensions(block, draft["settings"])
    assert draft[pairs.BASE_BLOCK_DIGEST_KEY] == pairs.base_block_digest(draft["base"]) != pairs.base_block_digest(block)
    assert pairs.DRY_VALIDATION_KEY not in draft["base"]
    assert list(draft)[list(draft).index("project_seed") + 1] == "seed_max"
    modulus = streams.seed_modulus(draft["seed_max"], draft["settings"]["episodes"])
    assert len(draft["pairs"]) == 2
    for index, pair in enumerate(draft["pairs"]):
        assert pair["pair_index"] == index
        assert PAIR_ID.match(pair["pair_id"])
        assert pair["pair_id"] == streams.pair_id(draft["scenario_digest"], "scripted", index)
        assert pair["seeds"] == streams.substream_seeds(50, pair["pair_id"], modulus)
        assert pair["launcher_seed"] == pair["seeds"]["initial_conditions"] <= draft["seed_max"]
        assert pair["seed_records"] == streams.seed_records(50, pair["pair_id"], 0, 600, modulus)
        assert [r["stream"] for r in pair["seed_records"]] == list(streams.STREAMS)
        assert [a["arm"] for a in pair["arms"]] == list(pairs.ARMS)
        for arm in pair["arms"]:
            assert arm["run_id"] == f"{pair['pair_id']}_{arm['arm']}"
            assert arm["arm_root"] == (ATTEMPT / "pairs" / pair["pair_id"] / arm["arm"]).as_posix()
            assert arm["arm_root"] == pairs.arm_root_for(ATTEMPT, pair["pair_id"], arm["arm"])
            assert arm["renderer_code_name"] == pairs.RENDERER_CODE_NAMES[arm["arm"]]
    assert draft["pairs"][0]["pair_id"] != draft["pairs"][1]["pair_id"]
    # a later edit of the caller's block does not reach the plan
    block["storage_dir_name"] = "auto_capture"
    assert draft["base"]["storage_dir_name"] == "group2_capture"


def test_build_plan_pair_ids_independent_of_attempt_root_and_time(block):
    # the same scenario and policy give the same pair ids under any attempt root and at any time
    first = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    second = pairs.build_plan("jwst_nominal", 3, "scripted", OTHER_ATTEMPT, {}, block)
    assert [p["pair_id"] for p in first["pairs"]] == [p["pair_id"] for p in second["pairs"]]
    assert [p["seeds"] for p in first["pairs"]] == [p["seeds"] for p in second["pairs"]]
    assert first["scenario_digest"] == second["scenario_digest"]
    assert first["pairs"][0]["arms"][0]["arm_root"] != second["pairs"][0]["arms"][0]["arm_root"]


def test_build_plan_digest_changes_with_knob(monkeypatch, block):
    # a changed scenario knob changes the digest and every pair id
    original = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    monkeypatch.setenv("R2P_PT_SPP", "256")
    changed = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert changed["settings"]["pt_spp"] == 256
    assert changed["scenario_digest"] != original["scenario_digest"]
    assert changed["pairs"][0]["pair_id"] != original["pairs"][0]["pair_id"]


def test_build_plan_mints_attempt_id_under_run_root(monkeypatch, block):
    # with no attempt root the id follows r2p_<UTC>_<8 hex> under R2P_RUN_ROOT, and nothing is created on disk
    run_root = SCRATCH_ROOT / "r2p_tests_never_created"
    monkeypatch.setenv("R2P_RUN_ROOT", run_root.as_posix())
    first = pairs.build_plan("jwst_nominal", 1, "scripted", None, {}, block)
    assert ATTEMPT_ID.match(first["attempt_id"]), first["attempt_id"]
    assert Path(first["attempt_root"]).parent == run_root
    assert Path(first["attempt_root"]).name == first["attempt_id"]
    assert not Path(first["attempt_root"]).exists()
    again = pairs.build_plan("jwst_nominal", 1, "scripted", None, {}, block)
    assert again["attempt_id"] != first["attempt_id"]
    assert again["pairs"][0]["pair_id"] == first["pairs"][0]["pair_id"]


def test_build_plan_refuses_bad_arguments(monkeypatch, block):
    # unknown policy, zero pairs, empty scenario, a controller knob that disagrees with the policy and a missing or foreign base block are refused
    with pytest.raises(ValueError, match="policy_id='random'"):
        pairs.build_plan("jwst_nominal", 1, "random", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="pairs >= 1"):
        pairs.build_plan("jwst_nominal", 0, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="scenario_id"):
        pairs.build_plan(" ", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="base block must be a dict"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, None)
    with pytest.raises(ValueError, match=r"base block lacks \['storage_dir_name'\]"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {k: v for k, v in block.items() if k != "storage_dir_name"})
    with pytest.raises(ValueError, match="contract_version 'r2p-base-contract-v0' differs"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {**block, "contract_version": "r2p-base-contract-v0"})
    with pytest.raises(ValueError, match="root_source 'home'"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {**block, "root_source": "home"})
    with pytest.raises(ValueError, match="seed_range"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {**block, "seed_range": [BASE_SEED_RANGE[1], BASE_SEED_RANGE[0]]})
    with pytest.raises(ValueError, match="must be plain JSON"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {**block, "git": {"commit": object()}})
    # the harness plans Scripted only (change plan B15): bc captures nothing on the in-tree base and ppo is unverified, so both are refused before any flight
    for learned in ("bc", "ppo"):
        monkeypatch.setenv("R2P_CONTROLLER", learned)
        with pytest.raises(ValueError, match=f"R2P_CONTROLLER='{learned}' is refused in harness version {pairs.HARNESS_VERSION}"):
            pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
        with pytest.raises(ValueError, match=f"build_plan policy_id='{learned}' is refused in harness version {pairs.HARNESS_VERSION}"):
            pairs.build_plan("jwst_nominal", 1, learned, ATTEMPT, {}, block)
    monkeypatch.delenv("R2P_CONTROLLER")
    assert pairs.SUPPORTED_POLICIES == ("scripted", "scripted_gated_dwell", "ppo_nbv")
    # G3-07: the state-only viewpoint chooser is Scripted-flown and captured, so it plans in closed_loop_null
    assert pairs.plan_mode(pairs.POLICIES["ppo_nbv"]) == "closed_loop_null"
    pairs._check_supported("ppo_nbv", "build_plan policy_id")


def test_build_plan_refuses_perception_action_mode(monkeypatch, capsys, block):
    # a policy that declares it consumes images selects closed_loop, which this harness version refuses with a printed reason
    monkeypatch.setitem(pairs.POLICIES, "ppo", {"policy_kind": "learned", "consumes_images": True})
    monkeypatch.setenv("R2P_CONTROLLER", "ppo")
    assert pairs.plan_mode({"consumes_images": True}) == "closed_loop"
    assert pairs.plan_mode({"consumes_images": False}) == "closed_loop_null"
    with pytest.raises(ValueError, match="closed_loop"):
        pairs.build_plan("jwst_nominal", 1, "ppo", ATTEMPT, {}, block)
    assert "refuses mode=closed_loop" in capsys.readouterr().out


def test_build_plan_refuses_seed_max_above_the_base_range(monkeypatch, block):
    # R2P_SEED_MAX above the range the base reports is refused with detected and expected side by side, and one below the episodes cannot derive distinct seeds
    monkeypatch.setenv("R2P_SEED_MAX", str(ABOVE_RANGE_SEED_MAX))
    with pytest.raises(ValueError, match=f"R2P_SEED_MAX detected {ABOVE_RANGE_SEED_MAX} against the base's {BASE_SEED_RANGE[1]}"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    monkeypatch.setenv("R2P_SEED_MAX", str(BASE_SEED_RANGE[1]))
    assert pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)["seed_max"] == BASE_SEED_RANGE[1]
    monkeypatch.setenv("R2P_EPISODES", "5")
    monkeypatch.setenv("R2P_SEED_MAX", "4")
    with pytest.raises(ValueError, match="seed_modulus refuses seed_max=4 with episodes=5"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match=r"seed range \[1, 2147483647\], detected low 1 against the derivation's 0"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, {**block, "seed_range": [1, BASE_SEED_RANGE[1]]})


def test_build_plan_keeps_every_episode_seed_under_seed_max(monkeypatch, block):
    # with five episodes and a small ceiling every pair's last episode seed stays at or below R2P_SEED_MAX, and the ceiling is reached
    monkeypatch.setenv("R2P_EPISODES", "5")
    seed_max = 9
    monkeypatch.setenv("R2P_SEED_MAX", str(seed_max))
    draft = pairs.build_plan("jwst_nominal", 40, "scripted", ATTEMPT, {}, block)
    assert draft["seed_max"] == seed_max
    last = [streams.episode_seeds(pair["launcher_seed"], 5, seed_max)[-1] for pair in draft["pairs"]]
    assert max(last) == seed_max and min(pair["launcher_seed"] for pair in draft["pairs"]) >= 0
    assert all(seed <= seed_max for pair in draft["pairs"] for seed in pair["seeds"].values())


def test_dry_validation_from_the_real_validator(plan, probed):
    # the base's own validator accepted every planned argv: one verdict per run id with its launcher seed, capture on, and one resolved config beyond the seed
    dry = plan["base"][pairs.DRY_VALIDATION_KEY]
    required = schema.load_schema()["documents"]["plan"]["items"]["base.dry_validation"]["required_keys"]
    assert all(key in dry for key in required)
    run_ids = sorted(arm["run_id"] for pair in plan["pairs"] for arm in pair["arms"])
    assert sorted(dry["arms"]) == run_ids
    seeds = {arm["run_id"]: pair["launcher_seed"] for pair in plan["pairs"] for arm in pair["arms"]}
    for run_id, verdict in dry["arms"].items():
        assert set(verdict) == set(pairs.ARM_VERDICT_KEYS) | {pairs.NORMALIZED_DIGEST_KEY}
        assert verdict["ok"] is True and verdict["seed"] == seeds[run_id]
        assert verdict[pairs.NORMALIZED_DIGEST_KEY] == dry["config_sha256"] and HEX64.match(verdict["config_sha256"])
        assert verdict["device_parsed"] == plan["settings"]["device"]
    # the two arms of a pair resolve the same raw config; different pairs differ only in the seed
    pair_ids = [pair["pair_id"] for pair in plan["pairs"]]
    raw = [dry["arms"][f"{pid}_{arm}"]["config_sha256"] for pid in pair_ids for arm in pairs.ARMS]
    assert raw[0] == raw[1] and raw[2] == raw[3] and raw[0] != raw[2]
    assert dry["capture_enabled"] is True and dry["stream"] is True and dry["continuous"] is True
    assert dry["config"]["seed"] == pairs.SEED_TOKEN
    assert dry["config_schema"] == probed["profile"]["run_config"]["VERSION"]
    assert dry["episodes"] == plan["settings"]["episodes"]
    assert HEX64.match(dry["config_sha256"])


def test_dry_validation_block_refuses_real_refusals(monkeypatch, probed, block):
    # capture off in headless_cameras, a pt_spp the base range refuses, a --set that overrides the seed and a missing verdict are refused with the base's own verdict
    root = probed["root"]
    monkeypatch.setenv("R2P_LAUNCH_MODE", "headless_cameras")
    headless = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="capture_enabled=False stream=False"):
        pairs.dry_validation_block(headless, _validate(headless, root))
    monkeypatch.delenv("R2P_LAUNCH_MODE")
    monkeypatch.setenv("R2P_PT_SPP", "4096")
    wide = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="the base refused the argv of .* at stage 'apply' .*pt_spp"):
        pairs.dry_validation_block(wide, _validate(wide, root))
    monkeypatch.delenv("R2P_PT_SPP")
    monkeypatch.setenv("R2P_CONFIG_SET", "seed=5")
    overridden = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="resolved seed 5 for .* detected against the planned launcher seed"):
        pairs.dry_validation_block(overridden, _validate(overridden, root))
    monkeypatch.delenv("R2P_CONFIG_SET")
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    result = _validate(draft, root)
    dropped = copy.deepcopy(result)
    missing = sorted(dropped["results"])[0]
    del dropped["results"][missing]
    with pytest.raises(ValueError, match=f"missing \\['{missing}'\\]"):
        pairs.dry_validation_block(draft, dropped)
    # one arm's resolved config edited in a copy of the real result disagrees with its partner beyond the seed
    edited = copy.deepcopy(result)
    edited["results"][missing]["config"]["checkpoint"] = "edited"
    with pytest.raises(ValueError, match=r"differs from .* beyond the seed at \['checkpoint'\]"):
        pairs.dry_validation_block(draft, edited)
    with pytest.raises(ValueError, match="results mapping"):
        pairs.dry_validation_block(draft, {"base_root": result["base_root"]})
    # a verdict from a base other than the planned one is refused, whatever it says
    with pytest.raises(ValueError, match="detected against the planned base root"):
        pairs.dry_validation_block(draft, {**result, "base_root": "/data/shared/env"})


def _other_scene_mode(probed: dict, planned: str) -> str:
    """We pick a scene mode the probed base offers other than the planned one, so the base itself accepts the edit."""
    modes = sorted(mode for mode in probed["profile"]["scene_files"] if mode != planned)
    assert modes, f"the base at {probed['root'].path} offers no scene mode beside {planned}"
    return modes[0]


@pytest.mark.parametrize("edit, setting", [
    ("episode_length_steps=300", "max_steps"),
    ("episodes=3", "episodes"),
    ("display_speed=2", "display_speed"),
    ('survey_mode="regions";capture.cadence_steps=50', "capture_every"),
    ("capture.pt_spp=256", "pt_spp"),
    ("capture.resolution=[64, 64]", "resolution_w resolution_h"),
    ("capture.keep_by_cadence.100=2", "keep_episodes"),
    ('group1_scene_mode="roman"', "group1_scene_mode"),
    ('scene="simple"', "scene_source"),
    ('controller="bc"', "controller"),
    ('checkpoint="edited"', "checkpoint"),
    ('capture={"pt_spp": 128}', "pt_spp"),
])
def test_config_set_refuses_edits_of_flag_carried_settings(monkeypatch, block, edit, setting):
    # an edit of the run-config path of a value the harness passes by flag, or of a parent of that path, is refused before any plan exists, naming the setting and its planned value
    monkeypatch.setenv("R2P_CONFIG_SET", edit)
    with pytest.raises(ValueError, match="overlaps the run-config paths") as info:
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert f"'{setting}':" in str(info.value) and "R2P_CONFIG_SET" in str(info.value)


def test_config_set_keeps_edits_beside_flag_carried_paths(monkeypatch, probed, block):
    # the retention of a cadence the scenario does not fly is not passed by flag, so the base applies the edit and dry validation accepts it, until that cadence is planned
    monkeypatch.setenv("R2P_CONFIG_SET", "capture.keep_by_cadence.50=2")
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    dry = pairs.dry_validation_block(draft, _validate(draft, probed["root"]))
    assert dry["config"]["capture"]["keep_by_cadence"]["50"] == 2
    assert dry["config"]["capture"]["keep_by_cadence"]["100"] == draft["settings"]["keep_episodes"]
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "50")
    with pytest.raises(ValueError, match=r"'capture.keep_by_cadence.50'\] of the scenario settings \{'keep_episodes': 5\}"):
        pairs.scenario_settings()


def test_config_set_paths_refuse_malformed_settings():
    # a recorded config_set that is not [field, value] pairs is refused before its paths are compared
    settings = pairs.scenario_settings()
    for bad in ({"survey_mode": "regions"}, [["survey_mode"]], ['survey_mode="regions"'], [[1, 2]]):
        with pytest.raises(ValueError, match=r"must be a list of \[field, value\] pairs"):
            pairs._check_config_set_paths({**settings, pairs.CONFIG_SET_KEY: bad}, "test")


def test_dry_validation_compares_flag_carried_settings_through_the_real_validator(probed, block):
    # an edit appended after the planned flags is applied last by the base's own validator, and dry validation refuses the resolved value against the planned setting
    root = probed["root"]
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    settings = draft["settings"]
    other_mode = _other_scene_mode(probed, settings["group1_scene_mode"])
    cases = [
        ("capture.pt_spp=256", f"the base resolved capture.pt_spp=256, detected against the scenario's pt_spp={settings['pt_spp']}"),
        (f'group1_scene_mode="{other_mode}"', f"the base resolved group1_scene_mode='{other_mode}', detected against the scenario's group1_scene_mode='{settings['group1_scene_mode']}'"),
        ("capture.cadence_steps=50", f"the base resolved capture.cadence_steps=50, detected against the scenario's capture_every={settings['capture_every']}"),
        ("episode_length_steps=300", f"the base resolved episode_length_steps=300, detected against the scenario's max_steps={settings['max_steps']}"),
        ("capture.keep_by_cadence.100=2", f"the base resolved capture.keep_by_cadence.100=2, detected against the scenario's keep_episodes={settings['keep_episodes']}"),
        ("capture.resolution=[1920, 1080]", f"the base resolved capture.resolution=[1920, 1080], detected against the scenario's resolution_w resolution_h=[{settings['resolution_w']}, {settings['resolution_h']}]"),
    ]
    argvs = _argvs(draft)
    labelled = {f"{index}|{run_id}": [*argv, base.SET_FLAG, edit] for index, (edit, _message) in enumerate(cases) for run_id, argv in argvs.items()}
    result = base.run_probe(root, "validate", {"argvs": labelled})
    for index, (edit, message) in enumerate(cases):
        verdicts = {run_id: result["results"][f"{index}|{run_id}"] for run_id in argvs}
        assert all(verdict["ok"] is True for verdict in verdicts.values()), (edit, verdicts)
        with pytest.raises(ValueError, match=re.escape(message)):
            pairs.dry_validation_block(draft, {**result, "results": verdicts})


# O interface/dashboard/dashboard_config.py:252-270 / N interface/run_config.py:366-391: the base publishes no run-config field back for these launcher flags, so no --set edit reaches them
ARGS_ONLY_SETTINGS = ("abort_every", "abort_trigger_step", "save_mode")


# base.SETTING_CONFIG_PATHS follows O interface/dashboard/dashboard_config.py:192-211,252-270 / N interface/run_config.py:265-283,366-384, and both resolve the checkpoint after the flags at O :485 / N :632
def test_flag_config_paths_cover_every_launch_flag_and_follow_the_real_base(monkeypatch, probed, block):
    # every flag-carried setting moved off its default lands at its table path in the config the real base resolves, and every scenario flag is in the table or carries no run-config field
    root = probed["root"]
    default = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    default_config = pairs.dry_validation_block(default, _validate(default, root))["config"]
    moved_knobs = {"R2P_EPISODES": "2", "R2P_KEEP_EPISODES": "2", "R2P_MAX_STEPS": "1200", "R2P_DISPLAY_SPEED": "2", "R2P_CAPTURE_EVERY": "50", "R2P_RESOLUTION": "1920 1080", "R2P_PT_SPP": "64", "R2P_GROUP1_SCENE_MODE": _other_scene_mode(probed, default["settings"]["group1_scene_mode"])}
    for name, value in moved_knobs.items():
        monkeypatch.setenv(name, value)
    moved = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    config = pairs.dry_validation_block(moved, _validate(moved, root))["config"]
    paths = pairs._flag_config_paths(moved["settings"])
    unmoved = ("scene_source", "controller")
    for key, path in sorted(paths.items()):
        if key in pairs.PATH_ONLY_SETTINGS:
            continue
        value = pairs._config_value(config, path, path)
        assert value == pairs._planned_value(moved["settings"], key), (key, path, value)
        if key not in unmoved:
            assert value != pairs._config_value(default_config, path, path), (key, path, value)
    flagged = {source for source, _flag in base.LAUNCH_FLAGS if not source.startswith("harness.")}
    assert flagged == set(paths) | set(ARGS_ONLY_SETTINGS), sorted(flagged ^ (set(paths) | set(ARGS_ONLY_SETTINGS)))
    argv = next(iter(_argvs(default).values()))
    result = base.run_probe(root, "validate", {"argvs": {name: [*argv, base.SET_FLAG, f"{name}=1"] for name in ARGS_ONLY_SETTINGS}})
    for name in ARGS_ONLY_SETTINGS:
        assert result["results"][name]["ok"] is False and UNKNOWN_FIELD_TEXT in result["results"][name]["error"], result["results"][name]


def test_survey_pin_judged_by_the_base(monkeypatch, probed, block, plan):
    # the survey pin passes as --set when the base's run-config defaults carry the field, which its own validator then resolves, and is the inherent directional navigation on a base without it; the base itself refuses the retired regions planner, and a verdict that resolves another value than the pin is refused
    survey = plan["base"][pairs.CONDITIONS_KEY][base.SURVEY_MODE_FIELD]
    dry = plan["base"][pairs.DRY_VALIDATION_KEY]
    if not block["survey_mode_offered"]:
        assert survey["route"] == base.SURVEY_ROUTE_INHERENT and survey["edit"] is None and dry["survey_mode"] is None
        return
    assert survey == {"value": "directional", "route": base.SURVEY_ROUTE_SET, "offered": True, "base_default": block["survey_mode_base_default"], "edit": DIRECTIONAL_SET}
    assert dry["survey_mode"] == "directional" and all(DIRECTIONAL_SET in argv for argv in _argvs(plan).values())
    monkeypatch.setenv("R2P_SURVEY_MODE", "regions")
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    assert draft["settings"][pairs.SURVEY_MODE_KEY] == "regions"
    # GitLab main retired the two-region planner (!20), so the base's own validator refuses the pin at its apply stage
    with pytest.raises(ValueError, match=r"the base refused the argv of .* at stage 'apply' \(ValueError\)"):
        pairs.dry_validation_block(draft, _validate(draft, probed["root"]))
    # a verdict resolved under another survey value than the plan pins is refused by name; the real directional verdict carries the other value only in this copy
    monkeypatch.delenv("R2P_SURVEY_MODE")
    directional = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    altered = copy.deepcopy(_validate(directional, probed["root"]))
    for verdict in altered["results"].values():
        verdict["survey_mode"] = "regions"
    with pytest.raises(ValueError, match=r"the base resolves survey_mode='regions' for .* detected against the planned 'directional' the arm passes as --set survey_mode=\"directional\""):
        pairs.dry_validation_block(directional, altered)
    monkeypatch.setenv("R2P_SURVEY_MODE", "spiral")
    spiral = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="survey_mode must be directional or regions"):
        pairs.dry_validation_block(spiral, _validate(spiral, probed["root"]))


def test_conditions_pass_offered_flags_and_the_base_judges_them(monkeypatch, probed, block, plan):
    # every condition flag the parser offers is passed at its neutral value, which the base parses and composes into its mission; non-neutral values the base accepts pass dry validation unflown, and values it refuses fail with its own text
    conditions = plan["base"][pairs.CONDITIONS_KEY]
    dry = plan["base"][pairs.DRY_VALIDATION_KEY]
    offered = set(block["condition_flags_offered"])
    for key, flags, _kind, neutral in base.CONDITION_FLAGS:
        entry = conditions["flags"][key]
        assert entry["value"] == neutral and entry["offered"] is (entry["flag"] in offered)
        assert entry["passed"] is (entry["offered"] and neutral is not None)
        if entry["offered"]:
            assert dry[pairs.CONDITIONS_KEY]["parsed"][key] == neutral
    if not offered:
        assert dry[pairs.CONDITIONS_KEY]["parsed"] == {} and dry[pairs.CONDITIONS_KEY]["mission"] is None
        return
    assert dry[pairs.CONDITIONS_KEY]["mission"] == {"command_delay_steps": 0, "observation_delay_steps": 0, "relative_motion_model": "none"}
    for name, value in NON_NEUTRAL_KNOBS.items():
        monkeypatch.setenv(name, value)
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    moved = pairs.dry_validation_block(draft, _validate(draft, probed["root"]))
    assert moved[pairs.CONDITIONS_KEY]["parsed"] == {"observation_delay_steps": 2, "command_delay_steps": 5, "relative_motion": "cw", "cw_mean_motion_radps": None, "cw_orbit_period_s": 5554.0, "published_thrusters": True}
    mission = moved[pairs.CONDITIONS_KEY]["mission"]
    assert (mission["observation_delay_steps"], mission["command_delay_steps"], mission["relative_motion_model"]) == (2, 5, "cw") and mission["cw_mean_motion_radps"] > 0
    assert draft["base"][pairs.CONDITIONS_KEY]["non_neutral"] == ["observation_delay_steps", "command_delay_steps", "relative_motion", "cw_orbit_period_s", "published_thrusters"]
    monkeypatch.delenv("R2P_CW_ORBIT_PERIOD_S")
    no_rate = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match=r"at stage 'conditions' \(ValueError\): relative_motion_model='cw' needs a positive cw_mean_motion_radps"):
        pairs.dry_validation_block(no_rate, _validate(no_rate, probed["root"]))
    monkeypatch.setenv("R2P_CW_ORBIT_PERIOD_S", "5554")
    monkeypatch.setenv("R2P_CW_MEAN_MOTION_RADPS", "0.001")
    both = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="not allowed with argument --cw-mean-motion-radps"):
        pairs.dry_validation_block(both, _validate(both, probed["root"]))


def test_attach_and_write_refuse_drafts_and_edited_blocks(block, plan, tmp_path):
    # a draft is not written, a plan is dry-validated once, and a base block edited after the build is refused before attaching or writing
    draft = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_SEED_MAX": None, "R2P_CONFIG_SET": None, "JWST_PROJECT_SEED": None}, block)
    with pytest.raises(ValueError, match="write_plan refuses draft plan"):
        pairs.write_plan(draft, tmp_path / "plan.json")
    assert not (tmp_path / "plan.json").exists()
    dry = plan["base"][pairs.DRY_VALIDATION_KEY]
    completed = pairs.attach_dry_validation(draft, dry)
    assert pairs.DRY_VALIDATION_KEY not in draft["base"]
    assert completed["base"][pairs.DRY_VALIDATION_KEY] == dry
    assert completed[pairs.BASE_BLOCK_DIGEST_KEY] == pairs.base_block_digest(completed["base"]) != draft[pairs.BASE_BLOCK_DIGEST_KEY]
    with pytest.raises(ValueError, match="already carries a dry validation"):
        pairs.attach_dry_validation(completed, dry)
    edited = copy.deepcopy(draft)
    edited["base"]["storage_dir_name"] = "auto_capture"
    with pytest.raises(ValueError, match="base block was edited after the plan was built"):
        pairs.attach_dry_validation(edited, dry)
    one_pair = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    with pytest.raises(ValueError, match="dry validation covers run ids"):
        pairs.attach_dry_validation(one_pair, dry)
    written = copy.deepcopy(completed)
    written["base"]["tree_files"] += 1
    with pytest.raises(ValueError, match="base block was edited after the plan was built"):
        pairs.write_plan(written, tmp_path / "plan.json")
    # the dry validation judges one plan's own argvs, so a block that already carries one does not start a new plan
    with pytest.raises(ValueError, match="takes the draft base block without dry_validation"):
        pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {}, completed["base"])
    assert pairs.load_plan(pairs.write_plan(completed, tmp_path / "completed.json")) == completed


@pytest.mark.parametrize("bad", [
    "/data/shared/anything/r2p_x",
    "/data/shared",
    "/data/groups/autonomous/source/r2p_x",
    "/data/groups/autonomous/records/milestones/r2p_x",
    "/data/groups/autonomous",
    "/data/groups/autonomous/agent_logs/r2p_x",
    "/data/groups/benchmark",
    "/data/groups/benchmark/runs/r2p_x",
    "/data/groups/digital_twin/runs/r2p_x",
    "/data/groups/digital_twin/notebooks/r2p_x",
    "/data/groups",
    f"/data/scratch/{getpass.getuser()}/records/r2p_x",
    f"/data/scratch2/{getpass.getuser()}/records/r2p_x",
    "/data/scratch2/someone_else/r2p_x",
    "/data/scratch2",
    "/tmp/r2p_x",
])
def test_check_run_root_refuses(bad):
    # shared, source, records, published group roots, other teams, agent logs and non-scratch locations are refused
    with pytest.raises(ValueError, match="refuses"):
        pairs.check_run_root(Path(bad))


@pytest.mark.parametrize("good", [
    f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_x",
    f"/data/scratch/{getpass.getuser()}",
    f"/data/scratch2/{getpass.getuser()}/jwst_output/r2p_harness/r2p_x",
    f"/data/scratch2/{getpass.getuser()}",
    "/data/groups/autonomous/runs/r2p_x",
    "/data/groups/autonomous/runs",
])
def test_check_run_root_accepts(good):
    # the member's two private scratch areas and the team run folder are the allowed roots
    assert pairs.check_run_root(Path(good)) == Path(good)


@pytest.mark.parametrize("bad", [
    "/data/groups/digital_twin/notebooks/plan.json",
    "/data/groups/digital_twin/runs/x/plan.json",
    "/data/groups/digital_twin",
    "/data/groups/benchmark/runs/x/plan.json",
    "/data/groups/autonomous/agent_logs/plan.json",
    "/data/groups/autonomous/source/x",
    "/data/groups/autonomous/records/x",
    "/data/groups/autonomous",
    "/data/groups",
    "/data/shared/agent_logs/plan.json",
])
def test_refuse_forbidden_root_refuses_every_group_tree_but_team_runs(bad):
    # every path under /data/groups other than the team run folder is a published copy or another team's tree
    with pytest.raises(ValueError, match="refuses"):
        pairs.refuse_forbidden_root(Path(bad), "write_plan")


@pytest.mark.parametrize("good", [
    "/data/groups/autonomous/runs",
    "/data/groups/autonomous/runs/r2p_x/plan.json",
    f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_x/plan.json",
    "/tmp/r2p_plan_test/plan.json",
])
def test_refuse_forbidden_root_accepts_team_runs_scratch_and_tmp(good):
    # the forbidden-tree check is not the allow-list; it passes the team run folder, scratch and ordinary temporary paths
    assert pairs.refuse_forbidden_root(Path(good), "write_plan") == Path(good)


def test_refuse_forbidden_root_follows_symlinks(tmp_path):
    # a benign-looking path whose symlink resolves into the shared tree is refused through the resolved candidate
    link = tmp_path / "shared_link"
    link.symlink_to("/data/shared")
    given = link / "plan.json"
    with pytest.raises(ValueError, match="resolves to /data/shared/plan.json"):
        pairs.refuse_forbidden_root(given, "write_plan")
    plain = tmp_path / "plain" / "plan.json"
    assert pairs.refuse_forbidden_root(plain, "write_plan") == plain


def test_write_plan_honors_umask_and_is_atomic(plan, tmp_path):
    # the plan lands with the umask-derived mode, not mkstemp's 0600, and no temporary file survives
    path = tmp_path / "attempt" / "plan.json"
    written = pairs.write_plan(plan, path)
    assert written == path and path.is_file()
    current_umask = os.umask(0)
    os.umask(current_umask)
    expected_mode = 0o666 & ~current_umask
    detected_mode = stat.S_IMODE(path.stat().st_mode)
    assert detected_mode == expected_mode, f"detected {oct(detected_mode)} expected {oct(expected_mode)} umask {oct(current_umask)}"
    assert not [p for p in path.parent.iterdir() if p.name.startswith(".plan.json.")]
    assert json.loads(path.read_text(encoding="utf-8")) == plan


def test_write_and_load_plan_round_trip(plan, tmp_path):
    # a written plan reads back equal and validates; the derivations refuse pair_id, settings, seeds and missing keys
    path = tmp_path / "attempt" / "plan.json"
    pairs.write_plan(plan, path)
    loaded = pairs.load_plan(path)
    assert loaded == plan

    def set_pair_id(doc):
        doc["pairs"][1]["pair_id"] = "f" * 16

    with pytest.raises(ValueError, match="records pair_id"):
        pairs.load_plan(_tampered(path, set_pair_id))

    def set_max_steps(doc):
        doc["settings"]["max_steps"] = 300

    with pytest.raises(ValueError, match="scenario_digest recorded"):
        pairs.load_plan(_tampered(path, set_max_steps))

    def bump_faults(doc):
        doc["pairs"][0]["seeds"]["faults"] += 1

    with pytest.raises(ValueError, match="records seeds"):
        pairs.load_plan(_tampered(path, bump_faults))

    def drop_pairs(doc):
        del doc["pairs"]

    with pytest.raises(ValueError, match="missing required key 'pairs'"):
        pairs.load_plan(_tampered(path, drop_pairs))
    with pytest.raises(FileNotFoundError):
        pairs.load_plan(tmp_path / "absent.json")


def test_load_plan_refuses_edited_seeds_and_launcher_seed(plan, tmp_path):
    # launcher_seed and every seed_records entry are re-derived; an edited seed, consumed_by or note is refused
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def set_launcher_seed(doc):
        doc["pairs"][0]["launcher_seed"] = 12345

    with pytest.raises(ValueError, match="records launcher_seed 12345"):
        pairs.load_plan(_tampered(path, set_launcher_seed))

    def set_record_seed(doc):
        doc["pairs"][0]["seed_records"][0]["seed"] = 1

    with pytest.raises(ValueError, match="seed_records differ from the derivation"):
        pairs.load_plan(_tampered(path, set_record_seed))

    def set_consumed_by(doc):
        doc["pairs"][0]["seed_records"][2]["consumed_by"] = "launcher_seed"

    with pytest.raises(ValueError, match="seed_records differ"):
        pairs.load_plan(_tampered(path, set_consumed_by))

    def drop_record(doc):
        doc["pairs"][0]["seed_records"].pop()

    with pytest.raises(ValueError, match="recorded 3 records, derived 4"):
        pairs.load_plan(_tampered(path, drop_record))

    def consistent_seed_edit(doc):
        # every record of pair 0 agrees on a new launcher seed, but the base validated the old one
        pair = doc["pairs"][0]
        pair["launcher_seed"] = pair["seeds"]["initial_conditions"] = pair["launcher_seed"] + 1
        pair["seed_records"][0]["seed"] = pair["launcher_seed"]

    with pytest.raises(ValueError, match="records seeds"):
        pairs.load_plan(_tampered(path, consistent_seed_edit))


def test_load_plan_refuses_edited_seed_max(plan, tmp_path):
    # seed_max is the ceiling the seeds derive under: an edit is refused by the base range, by the derivation or by the knob snapshot
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def above_range(doc):
        doc["seed_max"] = ABOVE_RANGE_SEED_MAX

    with pytest.raises(ValueError, match=f"R2P_SEED_MAX detected {ABOVE_RANGE_SEED_MAX} against the base's {BASE_SEED_RANGE[1]}"):
        pairs.load_plan(_tampered(path, above_range))

    def lower(doc):
        # without the knob in the snapshot the settings the scenario digest covers refuse the edit, because a ceiling other than the default is part of the scenario
        doc["seed_max"] = BASE_SEED_RANGE[1] - 1
        del doc["knob_snapshot"]["R2P_SEED_MAX"]

    with pytest.raises(ValueError, match=f"seed_max recorded {BASE_SEED_RANGE[1] - 1} but the settings the scenario digest covers give {BASE_SEED_RANGE[1]}"):
        pairs.load_plan(_tampered(path, lower))

    def lower_in_settings(doc):
        # a ceiling written into the settings without re-deriving the digest is refused by the digest, and with it the derivation refuses the recorded seeds
        doc["seed_max"] = BASE_SEED_RANGE[1] - 1
        doc["settings"][pairs.SEED_MAX_KEY] = BASE_SEED_RANGE[1] - 1
        del doc["knob_snapshot"]["R2P_SEED_MAX"]

    with pytest.raises(ValueError, match="scenario_digest recorded"):
        pairs.load_plan(_tampered(path, lower_in_settings))

    def not_int(doc):
        doc["seed_max"] = str(BASE_SEED_RANGE[1])

    with pytest.raises(ValueError, match="seed_max '2147483647' is not an int"):
        pairs.load_plan(_tampered(path, not_int))

    def recomputed(doc):
        # every seed and record re-derived under the edited ceiling still disagrees with the recorded knob
        doc["seed_max"] = BASE_SEED_RANGE[1] - 1
        modulus = streams.seed_modulus(doc["seed_max"], doc["settings"]["episodes"])
        for pair in doc["pairs"]:
            pair["seeds"] = streams.substream_seeds(doc["project_seed"], pair["pair_id"], modulus)
            pair["launcher_seed"] = pair["seeds"]["initial_conditions"]
            pair["seed_records"] = streams.seed_records(doc["project_seed"], pair["pair_id"], 0, 600, modulus)

    with pytest.raises(ValueError, match=f"seed_max recorded {BASE_SEED_RANGE[1] - 1} but the knob snapshot resolves R2P_SEED_MAX to {BASE_SEED_RANGE[1]}"):
        pairs.load_plan(_tampered(path, recomputed))

    def bad_snapshot(doc):
        doc["knob_snapshot"]["R2P_SEED_MAX"] = "max"

    with pytest.raises(ValueError, match="R2P_SEED_MAX='max' does not cast to int"):
        pairs.load_plan(_tampered(path, bad_snapshot))


def test_load_plan_holds_the_survey_and_condition_knobs_of_the_snapshot_to_the_settings(plan, tmp_path):
    # every survey and condition knob the snapshot records must read back as the value the settings carry, so a plan whose snapshot names another delay, motion model, orbit period or valve switch than it flies is refused by name
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    neutral = {"R2P_SURVEY_MODE": "directional", "R2P_OBSERVATION_DELAY_STEPS": 0, "R2P_COMMAND_DELAY_STEPS": 0, "R2P_RELATIVE_MOTION": "none", "R2P_CW_MEAN_MOTION_RADPS": "", "R2P_CW_ORBIT_PERIOD_S": "", "R2P_PUBLISHED_THRUSTERS": False}

    def recorded(values):
        """We return a mutation that records VALUES in the knob snapshot."""
        def mutate(doc):
            doc["knob_snapshot"].update(values)
        return mutate

    assert pairs.load_plan(_tampered(path, recorded(neutral)))["settings"] == plan["settings"]
    for name, value, reads_as in (("R2P_COMMAND_DELAY_STEPS", 5, "5"), ("R2P_RELATIVE_MOTION", "cw", "'cw'"), ("R2P_CW_ORBIT_PERIOD_S", "5554", "5554.0"), ("R2P_PUBLISHED_THRUSTERS", "true", "True")):
        with pytest.raises(ValueError, match=re.escape(f"the knob snapshot resolves {name} to {value!r}, which reads as {reads_as}")):
            pairs.load_plan(_tampered(path, recorded({**neutral, name: value})))
    with pytest.raises(ValueError, match="knob snapshot R2P_PUBLISHED_THRUSTERS='maybe' does not read as a bool condition value"):
        pairs.load_plan(_tampered(path, recorded({**neutral, "R2P_PUBLISHED_THRUSTERS": "maybe"})))


def test_load_plan_refuses_edited_base_block(plan, tmp_path):
    # any hand edit of the base block breaks its digest, and an edit resealed with a new digest is still refused by the check it breaks
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def storage_name(doc):
        doc["base"]["storage_dir_name"] = "auto_capture"

    with pytest.raises(ValueError, match="base block was edited after the plan was built"):
        pairs.load_plan(_tampered(path, storage_name))

    def drop_digest(doc):
        del doc[pairs.BASE_BLOCK_DIGEST_KEY]

    with pytest.raises(ValueError, match="records the base block and its digest at build time"):
        pairs.load_plan(_tampered(path, drop_digest))

    def drop_dry(doc):
        del doc["base"][pairs.DRY_VALIDATION_KEY]

    with pytest.raises(ValueError, match="missing required key 'dry_validation'"):
        pairs.load_plan(_tampered(path, drop_dry))

    def drop_profile_digest(doc):
        del doc["base"]["profile_digest"]

    with pytest.raises(ValueError, match="missing required key 'profile_digest'"):
        pairs.load_plan(_tampered(path, drop_profile_digest))

    def foreign_contract(doc):
        doc["base"]["contract_version"] = "r2p-base-contract-v0"
        _reseal(doc)

    with pytest.raises(ValueError, match="contract_version"):
        pairs.load_plan(_tampered(path, foreign_contract))

    def narrower_range(doc):
        doc["base"]["seed_range"] = [0, 1000]
        _reseal(doc)

    with pytest.raises(ValueError, match="R2P_SEED_MAX detected 2147483647 against the base's 1000"):
        pairs.load_plan(_tampered(path, narrower_range))

    def dry_seed(doc):
        verdict = next(iter(doc["base"][pairs.DRY_VALIDATION_KEY]["arms"].values()))
        verdict["seed"] += 1
        _reseal(doc)

    with pytest.raises(ValueError, match="dry validation resolved seed .* detected against the planned launcher seed"):
        pairs.load_plan(_tampered(path, dry_seed))

    def dry_refused(doc):
        verdict = next(iter(doc["base"][pairs.DRY_VALIDATION_KEY]["arms"].values()))
        verdict["ok"] = False
        _reseal(doc)

    with pytest.raises(ValueError, match="is not ok"):
        pairs.load_plan(_tampered(path, dry_refused))

    def dry_capture_off(doc):
        doc["base"][pairs.DRY_VALIDATION_KEY]["capture_enabled"] = False
        _reseal(doc)

    with pytest.raises(ValueError, match="capture_enabled=False"):
        pairs.load_plan(_tampered(path, dry_capture_off))

    def dry_config(doc):
        doc["base"][pairs.DRY_VALIDATION_KEY]["config"]["display_speed"] += 1
        _reseal(doc)

    with pytest.raises(ValueError, match="dry validation config digests to"):
        pairs.load_plan(_tampered(path, dry_config))

    def dry_config_resealed(section, field, value):
        # a consistent edit of the recorded config, its digest and every arm digest still disagrees with the scenario it was planned from
        def mutate(doc):
            dry = doc["base"][pairs.DRY_VALIDATION_KEY]
            (dry["config"][section] if section else dry["config"])[field] = value
            dry["config_sha256"] = hashlib.sha256(streams.canonical_json(dry["config"]).encode("utf-8")).hexdigest()
            for verdict in dry["arms"].values():
                verdict[pairs.NORMALIZED_DIGEST_KEY] = dry["config_sha256"]
            _reseal(doc)
        return mutate

    for section, field, value, message in (
        (None, "episode_length_steps", 2401, "the base resolved episode_length_steps=2401, detected against the scenario's max_steps=2400"),
        ("capture", "pt_spp", 256, "the base resolved capture.pt_spp=256, detected against the scenario's pt_spp=128"),
        (None, "group1_scene_mode", "roman", "the base resolved group1_scene_mode='roman', detected against the scenario's group1_scene_mode='jwst'"),
        (None, "scene", "simple", "the base resolved scene='simple', detected against the scenario's scene_source='group1'"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            pairs.load_plan(_tampered(path, dry_config_resealed(section, field, value)))

    def dry_extra_arm(doc):
        arms_map = doc["base"][pairs.DRY_VALIDATION_KEY]["arms"]
        arms_map["f" * 16 + "_rasterized"] = copy.deepcopy(next(iter(arms_map.values())))
        _reseal(doc)

    with pytest.raises(ValueError, match="dry validation covers run ids"):
        pairs.load_plan(_tampered(path, dry_extra_arm))


def test_load_plan_refuses_edited_mode_and_policy(plan, tmp_path):
    # mode is re-derived from the policy table; a plan relabeled closed_loop or replay, or a policy claiming images, is refused
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def set_closed_loop(doc):
        doc["mode"] = "closed_loop"

    with pytest.raises(ValueError, match="mode recorded 'closed_loop' but the policy"):
        pairs.load_plan(_tampered(path, set_closed_loop))

    def set_replay(doc):
        doc["mode"] = "replay"

    with pytest.raises(ValueError, match="key 'mode' is 'replay'"):
        pairs.load_plan(_tampered(path, set_replay))

    def claim_images(doc):
        doc["policy"]["consumes_images"] = True
        doc["mode"] = "closed_loop"

    with pytest.raises(ValueError, match="policy recorded .* but the policy table gives"):
        pairs.load_plan(_tampered(path, claim_images))

    def set_policy_kind(doc):
        doc["policy"]["policy_kind"] = "learned"

    with pytest.raises(ValueError, match="policy table gives"):
        pairs.load_plan(_tampered(path, set_policy_kind))

    def set_controller(doc):
        doc["settings"]["controller"] = "ppo"
        doc["scenario_digest"] = streams.scenario_digest(doc["settings"])

    with pytest.raises(ValueError, match="settings.controller 'ppo' disagrees with policy_id 'scripted'"):
        pairs.load_plan(_tampered(path, set_controller))


def test_load_plan_refuses_perception_action_even_when_consistent(plan, tmp_path, monkeypatch):
    # a plan whose policy table legitimately consumes images derives closed_loop, which load_plan refuses in this harness version
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    monkeypatch.setitem(pairs.POLICIES, "scripted", {"policy_kind": "scripted", "consumes_images": True})

    def consistent_closed_loop(doc):
        doc["policy"]["consumes_images"] = True
        doc["mode"] = "closed_loop"

    with pytest.raises(ValueError, match=f"'closed_loop' is refused in harness version {pairs.HARNESS_VERSION}"):
        pairs.load_plan(_tampered(path, consistent_closed_loop))


def test_load_plan_refuses_edited_roots_and_ids(plan, tmp_path):
    # attempt_root, attempt_id, arm_root, run_id, renderer_code_name and pair order are re-derived or policy-checked
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def shared_attempt_root(doc):
        doc["attempt_root"] = "/data/shared/evil"

    with pytest.raises(ValueError, match="run root refuses /data/shared/evil"):
        pairs.load_plan(_tampered(path, shared_attempt_root))

    def digital_twin_attempt_root(doc):
        doc["attempt_root"] = "/data/groups/digital_twin/runs/r2p_20261004T000000Z_deadbeef"

    with pytest.raises(ValueError, match="published group root /data/groups/digital_twin"):
        pairs.load_plan(_tampered(path, digital_twin_attempt_root))

    def other_scratch_attempt_root(doc):
        doc["attempt_root"] = OTHER_ATTEMPT.as_posix()
        doc["attempt_id"] = OTHER_ATTEMPT.name

    with pytest.raises(ValueError, match="records arm_root .* but the attempt root derives"):
        pairs.load_plan(_tampered(path, other_scratch_attempt_root))

    def unnormalized_attempt_root(doc):
        doc["attempt_root"] = ATTEMPT.as_posix() + "/"

    with pytest.raises(ValueError, match="is not the normalized path"):
        pairs.load_plan(_tampered(path, unnormalized_attempt_root))

    def wrong_attempt_id(doc):
        doc["attempt_id"] = "r2p_20261004T000000Z_feedface"

    with pytest.raises(ValueError, match="differs from the attempt_root name"):
        pairs.load_plan(_tampered(path, wrong_attempt_id))

    # a foreign scratch root composed at runtime, so no private path literal sits in source
    foreign = (SCRATCH_ROOT.parents[2] / f"{getpass.getuser()}_other" / "evil").as_posix()

    def foreign_arm_root(doc):
        doc["pairs"][0]["arms"][0]["arm_root"] = foreign

    with pytest.raises(ValueError, match=f"records arm_root '{re.escape(foreign)}'"):
        pairs.load_plan(_tampered(path, foreign_arm_root))

    def swap_renderer_token(doc):
        doc["pairs"][0]["arms"][0]["renderer_code_name"] = "PathTracing"

    with pytest.raises(ValueError, match="records renderer_code_name 'PathTracing' but the token table gives 'RealTimePathTracing'"):
        pairs.load_plan(_tampered(path, swap_renderer_token))

    def unknown_renderer_token(doc):
        doc["pairs"][0]["arms"][1]["renderer_code_name"] = "Iray"

    with pytest.raises(ValueError, match="renderer_code_name is 'Iray'"):
        pairs.load_plan(_tampered(path, unknown_renderer_token))

    def duplicate_pair(doc):
        doc["pairs"].append(json.loads(json.dumps(doc["pairs"][0])))

    with pytest.raises(ValueError, match=r"pairs\[2\] records pair_index 0, expected 2"):
        pairs.load_plan(_tampered(path, duplicate_pair))

    def swap_pairs(doc):
        doc["pairs"].reverse()

    with pytest.raises(ValueError, match=r"pairs\[0\] records pair_index 1, expected 0"):
        pairs.load_plan(_tampered(path, swap_pairs))

    def drop_arm(doc):
        doc["pairs"][1]["arms"].pop()

    with pytest.raises(ValueError, match="arms \\('rasterized',\\) differ from"):
        pairs.load_plan(_tampered(path, drop_arm))


def test_load_plan_refuses_version_and_snapshot_edits(plan, tmp_path):
    # schema_version and derivation_version must be this harness's; project_seed and config_set must agree with the knob snapshot even when seeds are recomputed
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def old_schema(doc):
        doc["schema_version"] = "r2p-records-v1"

    with pytest.raises(ValueError, match="schema_version 'r2p-records-v1' differs from this harness 'r2p-records-v2'"):
        pairs.load_plan(_tampered(path, old_schema))

    def drop_schema_version(doc):
        del doc["schema_version"]

    with pytest.raises(ValueError, match="missing required key 'schema_version'"):
        pairs.load_plan(_tampered(path, drop_schema_version))

    def old_derivation(doc):
        doc["derivation_version"] = "r2p-seeds-v1"

    with pytest.raises(ValueError, match="derivation_version 'r2p-seeds-v1' differs from this harness 'r2p-seeds-v2'"):
        pairs.load_plan(_tampered(path, old_derivation))

    def recomputed_project_seed(doc):
        doc["project_seed"] = 51
        modulus = streams.seed_modulus(doc["seed_max"], doc["settings"]["episodes"])
        for pair in doc["pairs"]:
            pair["seeds"] = streams.substream_seeds(51, pair["pair_id"], modulus)
            pair["launcher_seed"] = pair["seeds"]["initial_conditions"]
            pair["seed_records"] = streams.seed_records(51, pair["pair_id"], 0, 600, modulus)

    with pytest.raises(ValueError, match="project_seed recorded 51 but the knob snapshot resolves JWST_PROJECT_SEED to 50"):
        pairs.load_plan(_tampered(path, recomputed_project_seed))

    def bad_snapshot_seed(doc):
        doc["knob_snapshot"]["JWST_PROJECT_SEED"] = "fifty"

    with pytest.raises(ValueError, match="does not cast to int"):
        pairs.load_plan(_tampered(path, bad_snapshot_seed))

    def config_set_snapshot(doc):
        doc["knob_snapshot"]["R2P_CONFIG_SET"] = DIRECTIONAL_SET

    with pytest.raises(ValueError, match="settings config_set \\[\\] differ from the knob snapshot R2P_CONFIG_SET"):
        pairs.load_plan(_tampered(path, config_set_snapshot))


def test_load_plan_accepts_project_seed_and_config_set_from_snapshot(tmp_path, monkeypatch, probed, plan):
    # a plan built with JWST_PROJECT_SEED and R2P_CONFIG_SET set records both and loads when the snapshot carries the same values
    monkeypatch.setenv("JWST_PROJECT_SEED", "7")
    edits = TARGET_SET if plan["base"][pairs.DRY_VALIDATION_KEY]["inspection_target"] is not None else ""
    monkeypatch.setenv("R2P_CONFIG_SET", edits)
    draft = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {"JWST_PROJECT_SEED": "7", "R2P_CONFIG_SET": edits, "R2P_SEED_MAX": None}, _block(probed))
    assert draft["project_seed"] == 7
    seeded = _complete(draft, probed["root"])
    pairs.write_plan(seeded, tmp_path / "plan.json")
    assert pairs.load_plan(tmp_path / "plan.json") == seeded
    pairs.write_plan(plan, tmp_path / "plan2.json")
    assert pairs.load_plan(tmp_path / "plan2.json") == plan


def test_load_plan_refuses_v1_plans_naming_both_versions(v1_arm_roots, probe_arm_roots):
    # plan W04 acceptance: the real v1 plan and both v1.1 probe plans were written by harness v1 and are refused naming the derivation and schema versions
    plans = [v1_arm_roots["rasterized"].parents[2] / "plan.json"] + [root.parents[2] / "plan.json" for root in probe_arm_roots.values()]
    for path in plans:
        assert path.is_file(), path
        with pytest.raises(ValueError) as info:
            pairs.load_plan(path)
        message = str(info.value)
        assert "schema_version 'r2p-records-v1' differs from this harness 'r2p-records-v2'" in message, message
        assert "derivation_version 'r2p-seeds-v1' differs from this harness 'r2p-seeds-v2'" in message, message
        assert "never migrated" in message


def test_write_plan_refuses_forbidden_target_and_invalid_plan(plan, tmp_path):
    # writing under the shared tree or a published group root is refused before any file is touched, and an invalid plan is refused
    with pytest.raises(ValueError, match="refuses"):
        pairs.write_plan(plan, Path("/data/shared/agent_logs/plan.json"))
    with pytest.raises(ValueError, match="published group root /data/groups/digital_twin"):
        pairs.write_plan(plan, Path("/data/groups/digital_twin/plan.json"))
    broken = dict(plan)
    del broken["pairs"]
    with pytest.raises(ValueError, match="missing required key 'pairs'"):
        pairs.write_plan(broken, tmp_path / "plan.json")
    assert not (tmp_path / "plan.json").exists()


def test_plan_flow_on_the_gitlab_base(old_base_root, tmp_path, monkeypatch):
    # the GitLab base, named by R2P_TEST_OLD_BASE_ROOT, yields its own base block, a dry-validated plan with the same pair ids and seeds, and a clean round trip
    monkeypatch.setenv("R2P_BASE_ROOT", old_base_root.path.as_posix())
    root = base.resolve_base_root()
    assert root.source == base.SOURCE_KNOB
    probed_old = _probe(root, pairs.scenario_settings())
    draft = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, _block(probed_old))
    assert draft["scenario_digest"] == V1_SCENARIO_DIGEST
    assert tuple(p["pair_id"] for p in draft["pairs"]) == V1_PAIR_IDS
    assert tuple(p["launcher_seed"] for p in draft["pairs"]) == V1_LAUNCHER_SEEDS
    assert draft["base"]["root_source"] == base.SOURCE_KNOB and draft["base"]["seed_range"] == BASE_SEED_RANGE
    completed = _complete(draft, root)
    dry = completed["base"][pairs.DRY_VALIDATION_KEY]
    assert dry["capture_enabled"] is True and dry["survey_mode"] is None and dry["u2_handoff"] is None
    assert pairs.load_plan(pairs.write_plan(completed, tmp_path / "plan.json")) == completed
    conditions = completed["base"][pairs.CONDITIONS_KEY]
    assert conditions[base.SURVEY_MODE_FIELD]["route"] == base.SURVEY_ROUTE_INHERENT and base.condition_argv(conditions) == []
    assert not any(entry["offered"] for entry in conditions["flags"].values())
    monkeypatch.setenv("R2P_CONFIG_SET", TARGET_SET)
    targeted = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, _block(probed_old))
    with pytest.raises(ValueError, match=UNKNOWN_FIELD_TEXT):
        pairs.dry_validation_block(targeted, _validate(targeted, root))
    monkeypatch.delenv("R2P_CONFIG_SET")
    # the GitLab base flies the inherent directional navigation and offers no condition flag, so any other survey mode or condition value is refused before any argv exists
    monkeypatch.setenv("R2P_SURVEY_MODE", "regions")
    with pytest.raises(ValueError, match="R2P_SURVEY_MODE='regions' needs the run-config field 'survey_mode', which the base at .* does not offer"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, _block(probed_old))
    monkeypatch.delenv("R2P_SURVEY_MODE")
    for name, value in NON_NEUTRAL_KNOBS.items():
        monkeypatch.setenv(name, value)
        key = name.removeprefix("R2P_").lower()
        with pytest.raises(ValueError, match=f"R2P_{key.upper()}=.* needs the launcher flag --.*, which the base at .* does not offer"):
            pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, _block(probed_old))
        monkeypatch.delenv(name)


def test_a_plan_built_before_a_dimension_existed_holds_it_at_neutral():
    # a recorded dimensions block without the capture dimensions loads against the derived record restricted to its keys, while a missing dimension the settings would fly off neutral is refused
    defaults = {key: {"offered": True, "value": neutral} for key, _path, neutral in base.CONFIG_DIMENSIONS}
    derived, _ = base.resolve_dimensions(defaults, [], "test")
    older = {"items": {key: entry for key, entry in derived["items"].items() if key not in base.RENDER_DIMENSION_KEYS}, "non_neutral": []}
    assert pairs.recorded_dimensions_view(derived, older, "test") == older
    assert pairs.recorded_dimensions_view(derived, derived, "test") == derived
    asked, _ = base.resolve_dimensions(defaults, [["capture.pt_wait", "converged"]], "test")
    with pytest.raises(ValueError, match=r"records no run-config dimension \['capture_pt_wait'\]"):
        pairs.recorded_dimensions_view(asked, older, "test")


def test_a_plan_built_before_the_stop_dimension_holds_it_off():
    # a recorded dimensions block without stop_on_coverage_target loads against the derived record restricted to its keys, and a plan whose settings ask for the stop refuses that block by name
    defaults = {key: {"offered": True, "value": neutral} for key, _path, neutral in base.CONFIG_DIMENSIONS}
    derived, _ = base.resolve_dimensions(defaults, [], "test")
    older = {"items": {key: entry for key, entry in derived["items"].items() if key != base.STOP_DIMENSION_KEY}, "non_neutral": []}
    assert pairs.recorded_dimensions_view(derived, older, "test") == older and base.stop_on_target(older) is False
    asked, _ = base.resolve_dimensions(defaults, [[base.STOP_DIMENSION_KEY, True]], "test")
    with pytest.raises(ValueError, match=r"records no run-config dimension \['stop_on_coverage_target'\]"):
        pairs.recorded_dimensions_view(asked, older, "test")


def test_the_stop_edit_enters_the_digest_and_the_argv_only_when_set(monkeypatch, probed, block):
    # unset, the stop leaves the v1 digest, pair ids and seeds and no stop edit reaches the argv; asked for through R2P_CONFIG_SET it plans on, joins the digest and the pair ids,
    # reaches the argv as the last --set after the harness pins, and the base's own validator resolves it on
    default = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert default["scenario_digest"] == V1_SCENARIO_DIGEST and tuple(p["pair_id"] for p in default["pairs"]) == V1_PAIR_IDS
    assert base.stop_on_target(default[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]) is False
    assert not any("stop_on_coverage_target" in item for argv in _argvs(default).values() for item in argv)
    monkeypatch.setenv("R2P_CONFIG_SET", "stop_on_coverage_target=true")
    stopped = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert stopped["settings"][pairs.CONFIG_SET_KEY] == [["stop_on_coverage_target", True]]
    entry = stopped[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]["items"][base.STOP_DIMENSION_KEY]
    assert (entry["value"], entry["source"], entry["offered"], entry["base_default"]) == (True, base.DIMENSION_SOURCE_CONFIG_SET, True, False)
    assert base.stop_on_target(stopped[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]) is True
    assert stopped["scenario_digest"] != default["scenario_digest"] and not {p["pair_id"] for p in stopped["pairs"]} & set(V1_PAIR_IDS)
    for argv in _argvs(stopped).values():
        assert argv[-2:] == [base.SET_FLAG, "stop_on_coverage_target=true"], argv[-6:]
    result = _validate(stopped, probed["root"])
    assert all(verdict["ok"] for verdict in result["results"].values()), result["results"]
    complete = pairs.attach_dry_validation(stopped, pairs.dry_validation_block(stopped, result))
    assert complete[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY][pairs.DIMENSIONS_KEY][base.STOP_DIMENSION_KEY] is True


def _without_time(plan: dict) -> str:
    """We render a draft plan as canonical JSON without its creation stamp, the one field two builds of one scenario may differ in."""
    return streams.canonical_json({key: value for key, value in plan.items() if key != "created_utc"})


def test_seed_min_enters_the_digest_and_the_plan_only_when_changed(monkeypatch, block):
    # D-jwei-076: an unset or default R2P_SEED_MIN leaves the draft plan, its digest, pair ids, seeds and keys as before the floor existed; a raised floor joins the scenario, gives new pair ids and draws every seed inside [floor, ceiling]
    default = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert pairs.SEED_MIN_KEY not in default["settings"] and pairs.SEED_MIN_KEY not in default and pairs.SEED_EXCLUSION_KEY not in default
    assert pairs.plan_seed_min(default) == pairs.SEED_MIN_DEFAULT == 0
    monkeypatch.setenv("R2P_SEED_MIN", str(pairs.SEED_MIN_DEFAULT))
    assert _without_time(pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)) == _without_time(default)
    monkeypatch.setenv("R2P_SEED_MIN", str(HELD_OUT_MIN))
    floored = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {}, block)
    assert floored["settings"][pairs.SEED_MIN_KEY] == floored[pairs.SEED_MIN_KEY] == pairs.plan_seed_min(floored) == HELD_OUT_MIN
    assert floored["scenario_digest"] != default["scenario_digest"]
    assert not {pair["pair_id"] for pair in floored["pairs"]} & {pair["pair_id"] for pair in default["pairs"]}
    for pair in floored["pairs"]:
        assert all(HELD_OUT_MIN <= seed <= pairs.SEED_MAX_DEFAULT for seed in pair["seeds"].values()), pair["seeds"]
        note = {record["stream"]: record["note"] for record in pair["seed_records"]}["initial_conditions"]
        assert f"plus the seed floor {HELD_OUT_MIN};" in note


def test_build_plan_refuses_a_seed_floor_outside_the_range(monkeypatch, block):
    # a floor below 0 or above the ceiling, a range too narrow for the episodes and a base range starting above the floor are refused with detected and expected side by side
    for value in ("-1", str(pairs.SEED_MAX_DEFAULT + 1)):
        monkeypatch.setenv("R2P_SEED_MIN", value)
        with pytest.raises(ValueError, match=rf"R2P_SEED_MIN={value} must lie in \[0, R2P_SEED_MAX={pairs.SEED_MAX_DEFAULT}\]"):
            pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    monkeypatch.setenv("R2P_EPISODES", "5")
    monkeypatch.setenv("R2P_SEED_MAX", "10")
    monkeypatch.setenv("R2P_SEED_MIN", "7")
    with pytest.raises(ValueError, match="seed_modulus refuses seed_max=10 and seed_min=7 with episodes=5: modulus detected 0"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, block)
    monkeypatch.setenv("R2P_SEED_MIN", "5")
    narrow = pairs.build_plan("jwst_nominal", 20, "scripted", ATTEMPT, {}, block)
    assert {pair["launcher_seed"] for pair in narrow["pairs"]} == {5, 6}
    assert max(streams.episode_seeds(pair["launcher_seed"], 5, 10)[-1] for pair in narrow["pairs"]) == 10
    for name in ("R2P_EPISODES", "R2P_SEED_MAX", "R2P_SEED_MIN"):
        monkeypatch.delenv(name)
    raised_low = {**block, "seed_range": [1, BASE_SEED_RANGE[1]]}
    with pytest.raises(ValueError, match=r"seed range \[1, 2147483647\], detected low 1 against the derivation's 0; .* set R2P_SEED_MIN at or above 1"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, raised_low)
    monkeypatch.setenv("R2P_SEED_MIN", "1")
    assert min(seed for pair in pairs.build_plan("jwst_nominal", 5, "scripted", ATTEMPT, {}, raised_low)["pairs"] for seed in pair["seeds"].values()) >= 1


def test_load_plan_holds_the_seed_floor_to_its_settings_and_snapshot(monkeypatch, probed, tmp_path):
    # the real base validator accepts every floored launcher seed, the floored plan loads, and a floor dropped, changed, recorded at its default or derived away is refused
    monkeypatch.setenv("R2P_SEED_MIN", str(HELD_OUT_MIN))
    draft = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_SEED_MIN": HELD_OUT_MIN, "R2P_SEED_MAX": None}, _block(probed))
    floored = _complete(draft, probed["root"])
    for pair in floored["pairs"]:
        spec = arms.launcher_argv(floored, pair, pairs.ARMS[0], floored["settings"])
        assert str(pair["launcher_seed"]) in spec["argv"] and pair["launcher_seed"] >= HELD_OUT_MIN
    path = tmp_path / "plan.json"
    pairs.write_plan(floored, path)
    assert pairs.load_plan(path) == floored

    def dropped(doc):
        del doc[pairs.SEED_MIN_KEY]

    with pytest.raises(ValueError, match=f"seed_min recorded 0 \\(seed_min absent, meaning the default\\) but the knob snapshot resolves R2P_SEED_MIN to {HELD_OUT_MIN}"):
        pairs.load_plan(_tampered(path, dropped))

    def dropped_with_snapshot(doc):
        del doc[pairs.SEED_MIN_KEY]
        del doc["knob_snapshot"]["R2P_SEED_MIN"]

    with pytest.raises(ValueError, match=f"seed_min recorded 0 but the settings the scenario digest covers give {HELD_OUT_MIN}"):
        pairs.load_plan(_tampered(path, dropped_with_snapshot))

    def recorded_default(doc):
        doc[pairs.SEED_MIN_KEY] = pairs.SEED_MIN_DEFAULT

    with pytest.raises(ValueError, match="plan records seed_min=0, the default"):
        pairs.load_plan(_tampered(path, recorded_default))

    def not_int(doc):
        doc[pairs.SEED_MIN_KEY] = str(HELD_OUT_MIN)

    with pytest.raises(ValueError, match="non-negative int seed_min"):
        pairs.load_plan(_tampered(path, not_int))

    def derived_without_floor(doc):
        # the seeds the floor-free derivation gives under the narrower modulus are refused against the recorded floor
        modulus = streams.seed_modulus(doc["seed_max"], doc["settings"]["episodes"], HELD_OUT_MIN)
        for pair in doc["pairs"]:
            pair["seeds"] = streams.substream_seeds(doc["project_seed"], pair["pair_id"], modulus)
            pair["launcher_seed"] = pair["seeds"]["initial_conditions"]

    with pytest.raises(ValueError, match=f"records seeds .* with seed_min {HELD_OUT_MIN} and seed_max {pairs.SEED_MAX_DEFAULT}"):
        pairs.load_plan(_tampered(path, derived_without_floor))

    def bad_snapshot(doc):
        doc["knob_snapshot"]["R2P_SEED_MIN"] = "min"

    with pytest.raises(ValueError, match="R2P_SEED_MIN='min' does not cast to int"):
        pairs.load_plan(_tampered(path, bad_snapshot))


def _flown_registry(plan: dict, root: Path) -> tuple[Path, dict, dict]:
    """We write PLAN as a copied attempt under ROOT whose first pair holds a real arm receipt of the v3 ladder, scan ROOT and write the registry, returning its path, the flown pair and the scan summary."""
    receipts = sorted(LADDER.glob(f"pairs/*/{pairs.ARMS[0]}/{arms.RECEIPT_NAME}"))
    if not receipts:
        pytest.skip(f"no real arm receipt under {LADDER}; set R2P_TEST_GATE_LADDER_ATTEMPT to a flown attempt")
    attempt = root / "attempts" / plan["attempt_id"]
    pairs.write_plan(plan, attempt / "plan.json")
    flown = plan["pairs"][0]
    arm_root = attempt / "pairs" / flown["pair_id"] / pairs.ARMS[0]
    arm_root.mkdir(parents=True)
    shutil.copy2(receipts[0], arm_root / arms.RECEIPT_NAME)
    rows, summary = seed_registry.scan([root / "attempts"])
    registry, _sidecar = seed_registry.write_registry(rows, summary, root / "registry" / "flown_seeds.csv", {"commit": "pytest"})
    return registry, flown, summary


def test_seed_registry_check_refuses_a_flown_seed_and_records_the_registry(monkeypatch, probed, plan, scratch_tmp_root):
    # D-jwei-083: a plan any of whose seeds a registry lists is refused naming each distinct seed (the flown pair's four substream seeds, its launcher seed also its episode 1 seed), the pair and the stream; a plan clear of it records the registry's path, sha256, rows and the seeds it checked
    registry, flown, summary = _flown_registry(plan, scratch_tmp_root)
    assert summary["pairs_flown_receipt"] == 1 and summary["pairs_planned"] == len(plan["pairs"])
    monkeypatch.setenv(seed_registry.KNOB, registry.as_posix())
    shown = re.escape(f"seed {flown['launcher_seed']} at pair {flown['pair_id']} stream initial_conditions, pair {flown['pair_id']} episode 1")
    with pytest.raises(ValueError, match=rf"build_plan: 4 seeds this plan derives appear in the seed registry {re.escape(registry.as_posix())} .*{shown}"):
        pairs.build_plan("jwst_nominal", len(plan["pairs"]), "scripted", ATTEMPT, {}, _block(probed))
    monkeypatch.setenv("R2P_SEED_MIN", str(HELD_OUT_MIN))
    clear = pairs.build_plan("jwst_nominal", len(plan["pairs"]), "scripted", ATTEMPT, {}, _block(probed))
    block = clear[pairs.SEED_EXCLUSION_KEY]
    sidecar = seed_registry.sidecar_path(registry)
    assert block == {"schema": seed_registry.BLOCK_SCHEMA, "knob_value": registry.as_posix(), "source": registry.as_posix(), "file": seed_registry.COPY_FILE, "sha256": export.sha256_file(registry), "rows": summary["rows"], "distinct_seeds": summary["distinct_seeds"], "plan_seeds": len(seed_registry.plan_seed_origins(clear["pairs"], 1, pairs.SEED_MAX_DEFAULT)),
                     "sidecar_file": seed_registry.COPY_SIDECAR_FILE, "sidecar_sha256": export.sha256_file(sidecar), "scan": seed_registry.read_exclusion(registry)["scan"]}
    # the block names what the registry scanned and when, so a held-out claim can name the folders its plan was checked against
    assert block["scan"]["roots"] == [(scratch_tmp_root / "attempts").as_posix()] and block["scan"]["harness_commit"] == "pytest" and block["scan"]["unread"] == 0 and block["scan"]["registry_schema"] == seed_registry.REGISTRY_SCHEMA
    monkeypatch.setenv(seed_registry.KNOB, (scratch_tmp_root / "absent.csv").as_posix())
    with pytest.raises(ValueError, match="names no file"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {}, _block(probed))


def test_load_plan_holds_the_seed_registry_copy_beside_the_plan(monkeypatch, probed, plan, scratch_tmp_root):
    # the registry copy and its sidecar copy beside plan.json must exist and keep their recorded bytes, rows, seed count and scan record, the snapshot must name the same registry, and a copy resealed to list a plan seed is refused by the check itself
    registry, _flown, _summary = _flown_registry(plan, scratch_tmp_root)
    monkeypatch.setenv(seed_registry.KNOB, registry.as_posix())
    monkeypatch.setenv("R2P_SEED_MIN", str(HELD_OUT_MIN))
    draft = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_SEED_MIN": HELD_OUT_MIN, seed_registry.KNOB: registry.as_posix()}, _block(probed))
    checked = _complete(draft, probed["root"])
    folder = scratch_tmp_root / "checked"
    copy_path = seed_registry.write_copy(checked[pairs.SEED_EXCLUSION_KEY], folder)
    assert copy_path.read_bytes() == registry.read_bytes()
    side_copy = folder / seed_registry.COPY_SIDECAR_FILE
    assert side_copy.read_bytes() == seed_registry.sidecar_path(registry).read_bytes()
    path = folder / "plan.json"
    pairs.write_plan(checked, path)
    assert pairs.load_plan(path) == checked

    def snapshot_off(doc):
        doc["knob_snapshot"][seed_registry.KNOB] = ""

    with pytest.raises(ValueError, match="resolves R2P_SEED_EXCLUDE_FILE to '' but the plan records the seed_exclusion block"):
        pairs.load_plan(_tampered(path, snapshot_off))

    def rows_edited(doc):
        doc[pairs.SEED_EXCLUSION_KEY]["rows"] += 1

    with pytest.raises(ValueError, match="the copy was edited after the plan was built"):
        pairs.load_plan(_tampered(path, rows_edited))

    def scan_edited(doc):
        doc[pairs.SEED_EXCLUSION_KEY]["scan"]["roots"] = ["/data/scratch/elsewhere"]

    with pytest.raises(ValueError, match="the copy was edited after the plan was built"):
        pairs.load_plan(_tampered(path, scan_edited))
    original = copy_path.read_bytes()
    original_side = side_copy.read_bytes()
    side_copy.unlink()
    with pytest.raises(ValueError, match=f"has no sidecar {seed_registry.COPY_SIDECAR_FILE} beside it"):
        pairs.load_plan(path)
    side_copy.write_bytes(original_side)
    listed = checked["pairs"][1]["launcher_seed"]
    copy_path.write_bytes(original + f"{listed},pytest,{checked['pairs'][1]['pair_id']},initial_conditions,,,,\n".encode("utf-8"))
    with pytest.raises(ValueError, match=f"does not describe {seed_registry.COPY_FILE}"):
        pairs.load_plan(path)
    side_doc = json.loads(original_side.decode("utf-8"))
    side_doc.update({"csv_sha256": export.sha256_file(copy_path), "rows": side_doc["rows"] + 1, "distinct_seeds": side_doc["distinct_seeds"] + 1})
    export.atomic_write_json(side_copy, side_doc)
    found = seed_registry.read_exclusion(copy_path)

    def resealed(doc):
        doc[pairs.SEED_EXCLUSION_KEY].update({"sha256": found["sha256"], "rows": found["rows"], "distinct_seeds": len(found["seeds"]), "sidecar_sha256": found["sidecar_sha256"]})

    with pytest.raises(ValueError, match=f"1 seeds this plan derives appear in the seed registry {re.escape(copy_path.as_posix())}.*seed {listed} at pair {checked['pairs'][1]['pair_id']} stream initial_conditions"):
        pairs.load_plan(_tampered(path, resealed))
    copy_path.unlink()
    with pytest.raises(ValueError, match=f"keeps {seed_registry.COPY_FILE} beside plan.json"):
        pairs.load_plan(path)
