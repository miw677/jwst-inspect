"""We test the plan builder, the run-root policy, the plan round trip and every re-derivation load_plan applies, without touching any allocation."""

from __future__ import annotations

import getpass
import json
import os
import re
import stat
from pathlib import Path

import pytest

from r2p_harness import pairs, schema, streams

SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED",
]
# a scratch-shaped attempt root that build_plan accepts without creating anything on disk
SCRATCH_ROOT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness")
ATTEMPT = SCRATCH_ROOT / "r2p_20261004T000000Z_deadbeef"
OTHER_ATTEMPT = SCRATCH_ROOT / "r2p_20261005T000000Z_cafebabe"
PAIR_ID = re.compile(r"^[0-9a-f]{16}$")
ATTEMPT_ID = re.compile(r"^r2p_\d{8}T\d{6}Z_[0-9a-f]{8}$")


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario knob so each test starts from the documented defaults."""
    for name in SCENARIO_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _tampered(path: Path, mutate) -> Path:
    """We copy the written plan, apply MUTATE to the dict, and write the copy beside it."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    mutate(doc)
    target = path.parent / f"tampered_{_tampered.counter}.json"
    _tampered.counter += 1
    target.write_text(json.dumps(doc), encoding="utf-8")
    return target


_tampered.counter = 0


def test_policies_and_arms_match_contract():
    # README section 6 fixes the policy table and the arm labels; no version one policy consumes images
    assert set(pairs.POLICIES) == {"scripted", "bc", "ppo"}
    assert pairs.POLICIES["scripted"] == {"policy_kind": "scripted", "consumes_images": False}
    assert all(p["consumes_images"] is False for p in pairs.POLICIES.values())
    assert pairs.ARMS == ("rasterized", "path_traced")
    assert pairs.RENDERER_CODE_NAMES == {"rasterized": "RealTimePathTracing", "path_traced": "PathTracing"}
    assert pairs.MODES == ("replay", "closed_loop_null", "closed_loop")


def test_base_code_acceptance_sets_match_group2_storage():
    # the mirrored acceptance sets equal the literals Group2Storage.__init__ and dashboard_config validate, read from the base code when it is present
    candidates = [Path(v).expanduser() for v in (os.environ.get("R2P_BASE_ROOT"), os.environ.get("INSPECTION_ROOT")) if v] + [Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code"]
    base = next((c for c in candidates if (c / "launchers" / "run_autonomous.py").is_file()), candidates[-1])
    storage = base / "interface" / "group2" / "group2_storage.py"
    config = base / "interface" / "dashboard" / "dashboard_config.py"
    if not storage.is_file() or not config.is_file():
        pytest.skip(f"base code absent: {storage} or {config}")
    storage_text = storage.read_text(encoding="utf-8")
    config_text = config.read_text(encoding="utf-8")
    assert "keep_episodes not in (1, 2, 3, 4, 5)" in storage_text
    assert "cadence_steps must be 1, 10, 50 or 100" in storage_text
    assert "CADENCES = (1, 10, 50, 100)" in config_text
    assert '_validate_number(value, 64, 4096, "resolution", integer=True)' in config_text
    assert '_validate_number(capture["pt_spp"], 1, 2048, "pt_spp", integer=True)' in config_text
    assert pairs.CAPTURE_EVERY_ACCEPTED == (1, 10, 50, 100)
    assert pairs.KEEP_EPISODES_ACCEPTED == (1, 2, 3, 4, 5)
    assert pairs.RESOLUTION_RANGE == (64, 4096)
    assert pairs.PT_SPP_RANGE == (1, 2048)


def test_scenario_settings_defaults():
    # the documented defaults of README section 3 come back when no knob is set
    settings = pairs.scenario_settings()
    assert settings == {
        "scene_source": "group1", "group1_scene_mode": "jwst", "controller": "scripted", "checkpoint": "",
        "episodes": 1, "max_steps": 2400, "abort_every": 0, "abort_trigger_step": 600, "display_speed": 4,
        "capture_every": 100, "resolution_w": 2464, "resolution_h": 2056, "pt_spp": 128, "save_mode": 3,
        "keep_episodes": 5, "device": "cuda:0",
    }


def test_scenario_settings_reads_env_and_refuses_bad_values(monkeypatch):
    # knobs override defaults; unaccepted cadence, save mode, resolution and controller are refused
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    monkeypatch.setenv("R2P_MAX_STEPS", "300")
    monkeypatch.setenv("R2P_PT_SPP", "64")
    settings = pairs.scenario_settings()
    assert (settings["resolution_w"], settings["resolution_h"], settings["max_steps"], settings["pt_spp"]) == (1920, 1080, 300, 64)
    monkeypatch.setenv("R2P_RESOLUTION", "1920x1080")
    with pytest.raises(ValueError, match="R2P_RESOLUTION"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "25")
    with pytest.raises(ValueError, match="R2P_CAPTURE_EVERY=25"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "50")
    monkeypatch.setenv("R2P_SAVE_MODE", "4")
    with pytest.raises(ValueError, match="R2P_SAVE_MODE=4"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_SAVE_MODE", "3")
    monkeypatch.setenv("R2P_CONTROLLER", "random")
    with pytest.raises(ValueError, match="R2P_CONTROLLER"):
        pairs.scenario_settings()


def test_scenario_settings_refuses_base_code_ranges(monkeypatch):
    # resolution outside 64..4096 per axis and pt_spp outside 1..2048 are refused at plan time, at both ends
    monkeypatch.setenv("R2P_RESOLUTION", "8192 8192")
    with pytest.raises(ValueError, match="resolution_w=8192 is outside the base code range 64..4096"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_RESOLUTION", "1920 32")
    with pytest.raises(ValueError, match="resolution_h=32 is outside"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_RESOLUTION", "4096 64")
    assert pairs.scenario_settings()["resolution_h"] == 64
    monkeypatch.setenv("R2P_PT_SPP", "4096")
    with pytest.raises(ValueError, match="R2P_PT_SPP=4096 is outside the base code range 1..2048"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_PT_SPP", "0")
    with pytest.raises(ValueError, match="R2P_PT_SPP=0 is outside"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_PT_SPP", "2048")
    assert pairs.scenario_settings()["pt_spp"] == 2048


def test_scenario_settings_refuses_episodes_above_retention(monkeypatch):
    # the base code keeps only the newest keep_episodes archives, so episodes above it would lose frames before verification
    monkeypatch.setenv("R2P_EPISODES", "6")
    monkeypatch.setenv("R2P_KEEP_EPISODES", "5")
    with pytest.raises(ValueError, match="R2P_EPISODES=6 exceeds R2P_KEEP_EPISODES=5"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_EPISODES", "3")
    monkeypatch.setenv("R2P_KEEP_EPISODES", "2")
    with pytest.raises(ValueError, match="R2P_EPISODES=3 exceeds R2P_KEEP_EPISODES=2"):
        pairs.scenario_settings()
    monkeypatch.setenv("R2P_EPISODES", "5")
    monkeypatch.setenv("R2P_KEEP_EPISODES", "5")
    assert pairs.scenario_settings()["episodes"] == 5
    monkeypatch.setenv("R2P_KEEP_EPISODES", "6")
    with pytest.raises(ValueError, match="R2P_KEEP_EPISODES=6"):
        pairs.scenario_settings()


def test_build_plan_structure_and_identifiers():
    # run ids and arm roots follow README section 4; seeds and digest follow section 5; schema_version is recorded
    plan = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_MAX_STEPS": None})
    assert plan["attempt_id"] == ATTEMPT.name
    assert plan["attempt_root"] == ATTEMPT.as_posix()
    assert plan["mode"] == "closed_loop_null"
    assert plan["policy"] == {"policy_id": "scripted", "policy_kind": "scripted", "consumes_images": False}
    assert plan["derivation_version"] == streams.DERIVATION_VERSION
    assert plan["schema_version"] == schema.SCHEMA_VERSION
    assert plan["project_seed"] == 50
    assert plan["scenario_digest"] == streams.scenario_digest(plan["settings"])
    assert plan["knob_snapshot"] == {"R2P_MAX_STEPS": None}
    assert len(plan["pairs"]) == 2
    for index, pair in enumerate(plan["pairs"]):
        assert pair["pair_index"] == index
        assert PAIR_ID.match(pair["pair_id"])
        assert pair["pair_id"] == streams.pair_id(plan["scenario_digest"], "scripted", index)
        assert pair["seeds"] == streams.substream_seeds(50, pair["pair_id"])
        assert pair["launcher_seed"] == pair["seeds"]["initial_conditions"]
        assert [r["stream"] for r in pair["seed_records"]] == list(streams.STREAMS)
        assert [a["arm"] for a in pair["arms"]] == list(pairs.ARMS)
        for arm in pair["arms"]:
            assert arm["run_id"] == f"{pair['pair_id']}_{arm['arm']}"
            assert arm["arm_root"] == (ATTEMPT / "pairs" / pair["pair_id"] / arm["arm"]).as_posix()
            assert arm["arm_root"] == pairs.arm_root_for(ATTEMPT, pair["pair_id"], arm["arm"])
            assert arm["renderer_code_name"] == pairs.RENDERER_CODE_NAMES[arm["arm"]]
    assert plan["pairs"][0]["pair_id"] != plan["pairs"][1]["pair_id"]
    schema.validate_document("plan", plan)


def test_build_plan_pair_ids_independent_of_attempt_root_and_time():
    # the same scenario and policy give the same pair ids under any attempt root and at any time
    first = pairs.build_plan("jwst_nominal", 3, "scripted", ATTEMPT, {})
    second = pairs.build_plan("jwst_nominal", 3, "scripted", OTHER_ATTEMPT, {})
    assert [p["pair_id"] for p in first["pairs"]] == [p["pair_id"] for p in second["pairs"]]
    assert [p["seeds"] for p in first["pairs"]] == [p["seeds"] for p in second["pairs"]]
    assert first["scenario_digest"] == second["scenario_digest"]
    assert first["pairs"][0]["arms"][0]["arm_root"] != second["pairs"][0]["arms"][0]["arm_root"]


def test_build_plan_digest_changes_with_knob(monkeypatch):
    # a changed scenario knob changes the digest and every pair id
    base = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    monkeypatch.setenv("R2P_PT_SPP", "256")
    changed = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    assert changed["settings"]["pt_spp"] == 256
    assert changed["scenario_digest"] != base["scenario_digest"]
    assert changed["pairs"][0]["pair_id"] != base["pairs"][0]["pair_id"]


def test_build_plan_mints_attempt_id_under_run_root(monkeypatch):
    # with no attempt root the id follows r2p_<UTC>_<8 hex> under R2P_RUN_ROOT, and nothing is created on disk
    run_root = SCRATCH_ROOT / "r2p_tests_never_created"
    monkeypatch.setenv("R2P_RUN_ROOT", run_root.as_posix())
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", None, {})
    assert ATTEMPT_ID.match(plan["attempt_id"]), plan["attempt_id"]
    assert Path(plan["attempt_root"]).parent == run_root
    assert Path(plan["attempt_root"]).name == plan["attempt_id"]
    assert not Path(plan["attempt_root"]).exists()
    again = pairs.build_plan("jwst_nominal", 1, "scripted", None, {})
    assert again["attempt_id"] != plan["attempt_id"]
    assert again["pairs"][0]["pair_id"] == plan["pairs"][0]["pair_id"]


def test_build_plan_refuses_bad_arguments(monkeypatch):
    # unknown policy, zero pairs, empty scenario and a controller knob that disagrees with the policy are refused
    with pytest.raises(ValueError, match="policy_id='random'"):
        pairs.build_plan("jwst_nominal", 1, "random", ATTEMPT, {})
    with pytest.raises(ValueError, match="pairs >= 1"):
        pairs.build_plan("jwst_nominal", 0, "scripted", ATTEMPT, {})
    with pytest.raises(ValueError, match="scenario_id"):
        pairs.build_plan(" ", 1, "scripted", ATTEMPT, {})
    monkeypatch.setenv("R2P_CONTROLLER", "ppo")
    with pytest.raises(ValueError, match="disagrees with R2P_CONTROLLER='ppo'"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    plan = pairs.build_plan("jwst_nominal", 1, "ppo", ATTEMPT, {})
    assert plan["policy"]["policy_kind"] == "learned"


def test_build_plan_refuses_perception_action_mode(monkeypatch, capsys):
    # a policy that declares it consumes images selects closed_loop, which version one refuses with a printed reason
    monkeypatch.setitem(pairs.POLICIES, "ppo", {"policy_kind": "learned", "consumes_images": True})
    monkeypatch.setenv("R2P_CONTROLLER", "ppo")
    assert pairs.plan_mode({"consumes_images": True}) == "closed_loop"
    assert pairs.plan_mode({"consumes_images": False}) == "closed_loop_null"
    with pytest.raises(ValueError, match="closed_loop"):
        pairs.build_plan("jwst_nominal", 1, "ppo", ATTEMPT, {})
    assert "refuses mode=closed_loop" in capsys.readouterr().out


def test_build_plan_refuses_episode_seed_overflow(monkeypatch):
    # a pair whose initial_conditions seed sits at numpy's ceiling cannot run two episodes, and the plan says so before any launch
    real = streams.substream_seeds

    def ceiling_seeds(project_seed, pid):
        seeds = real(project_seed, pid)
        seeds["initial_conditions"] = streams.SEED_MAX
        return seeds

    monkeypatch.setattr(streams, "substream_seeds", ceiling_seeds)
    monkeypatch.setenv("R2P_EPISODES", "1")
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    assert plan["pairs"][0]["launcher_seed"] == streams.SEED_MAX
    monkeypatch.setenv("R2P_EPISODES", "2")
    with pytest.raises(ValueError, match="above numpy's ceiling"):
        pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})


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
    "/tmp/r2p_x",
])
def test_check_run_root_refuses(bad):
    # shared, source, records, published group roots, other teams, agent logs and non-scratch locations are refused
    with pytest.raises(ValueError, match="refuses"):
        pairs.check_run_root(Path(bad))


@pytest.mark.parametrize("good", [
    f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_x",
    f"/data/scratch/{getpass.getuser()}",
    "/data/groups/autonomous/runs/r2p_x",
    "/data/groups/autonomous/runs",
])
def test_check_run_root_accepts(good):
    # the member's private scratch and the team run folder are the allowed roots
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


def test_write_plan_honors_umask_and_is_atomic(tmp_path):
    # the plan lands with the umask-derived mode, not mkstemp's 0600, and no temporary file survives
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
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


def test_write_and_load_plan_round_trip(tmp_path):
    # a written plan reads back equal and validates; the derivations refuse pair_id, settings, seeds and missing keys
    plan = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {"R2P_RUN_ROOT": None, "JWST_PROJECT_SEED": None})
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


def test_load_plan_refuses_edited_seeds_and_launcher_seed(tmp_path):
    # launcher_seed and every seed_records entry are re-derived; an edited seed, consumed_by or note is refused
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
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


def test_load_plan_refuses_edited_mode_and_policy(tmp_path):
    # mode is re-derived from the policy table; a plan relabeled closed_loop or replay, or a policy claiming images, is refused
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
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


def test_load_plan_refuses_perception_action_even_when_consistent(tmp_path, monkeypatch):
    # a plan whose policy table legitimately consumes images derives closed_loop, which load_plan refuses in version one
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    monkeypatch.setitem(pairs.POLICIES, "scripted", {"policy_kind": "scripted", "consumes_images": True})

    def consistent_closed_loop(doc):
        doc["policy"]["consumes_images"] = True
        doc["mode"] = "closed_loop"

    with pytest.raises(ValueError, match="'closed_loop' is refused in version one"):
        pairs.load_plan(_tampered(path, consistent_closed_loop))


def test_load_plan_refuses_edited_roots_and_ids(tmp_path):
    # attempt_root, attempt_id, arm_root, run_id, renderer_code_name and pair order are re-derived or policy-checked
    plan = pairs.build_plan("jwst_nominal", 2, "scripted", ATTEMPT, {})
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

    def foreign_arm_root(doc):
        doc["pairs"][0]["arms"][0]["arm_root"] = "/data/scratch/someone_else/evil"

    with pytest.raises(ValueError, match="records arm_root '/data/scratch/someone_else/evil'"):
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


def test_load_plan_refuses_version_and_project_seed_edits(tmp_path):
    # schema_version and derivation_version must be this harness's; project_seed must agree with the knob snapshot even when seeds are recomputed
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {"JWST_PROJECT_SEED": None})
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)

    def future_schema(doc):
        doc["schema_version"] = "r2p-records-v2"

    with pytest.raises(ValueError, match="schema_version 'r2p-records-v2' differs from this harness 'r2p-records-v1'"):
        pairs.load_plan(_tampered(path, future_schema))

    def drop_schema_version(doc):
        del doc["schema_version"]

    with pytest.raises(ValueError, match="missing required key 'schema_version'"):
        pairs.load_plan(_tampered(path, drop_schema_version))

    def future_derivation(doc):
        doc["derivation_version"] = "r2p-seeds-v2"

    with pytest.raises(ValueError, match="derivation_version 'r2p-seeds-v2'"):
        pairs.load_plan(_tampered(path, future_derivation))

    def recomputed_project_seed(doc):
        doc["project_seed"] = 51
        pid = doc["pairs"][0]["pair_id"]
        doc["pairs"][0]["seeds"] = streams.substream_seeds(51, pid)
        doc["pairs"][0]["launcher_seed"] = doc["pairs"][0]["seeds"]["initial_conditions"]
        doc["pairs"][0]["seed_records"] = streams.seed_records(51, pid, 0, 600)

    with pytest.raises(ValueError, match="project_seed recorded 51 but the knob snapshot resolves JWST_PROJECT_SEED to 50"):
        pairs.load_plan(_tampered(path, recomputed_project_seed))

    def bad_snapshot_seed(doc):
        doc["knob_snapshot"]["JWST_PROJECT_SEED"] = "fifty"

    with pytest.raises(ValueError, match="does not cast to int"):
        pairs.load_plan(_tampered(path, bad_snapshot_seed))


def test_load_plan_accepts_project_seed_from_snapshot(tmp_path, monkeypatch):
    # a plan built with JWST_PROJECT_SEED set records that seed and loads when the snapshot carries the same value
    monkeypatch.setenv("JWST_PROJECT_SEED", "7")
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {"JWST_PROJECT_SEED": "7"})
    assert plan["project_seed"] == 7
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    assert pairs.load_plan(path) == plan
    without = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    pairs.write_plan(without, tmp_path / "plan2.json")
    assert pairs.load_plan(tmp_path / "plan2.json") == without


def test_load_plan_refuses_episode_seed_overflow(tmp_path, monkeypatch):
    # a plan whose episodes would reseed past numpy's ceiling is refused at load as at build
    real = streams.substream_seeds

    def ceiling_seeds(project_seed, pid):
        seeds = real(project_seed, pid)
        seeds["initial_conditions"] = streams.SEED_MAX
        return seeds

    monkeypatch.setattr(streams, "substream_seeds", ceiling_seeds)
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    path = tmp_path / "plan.json"
    pairs.write_plan(plan, path)
    assert pairs.load_plan(path) == plan

    def two_episodes(doc):
        doc["settings"]["episodes"] = 2
        doc["settings"]["keep_episodes"] = 5
        doc["scenario_digest"] = streams.scenario_digest(doc["settings"])
        for index, pair in enumerate(doc["pairs"]):
            pair["pair_id"] = streams.pair_id(doc["scenario_digest"], "scripted", index)
            pair["seeds"] = streams.substream_seeds(50, pair["pair_id"])
            pair["launcher_seed"] = pair["seeds"]["initial_conditions"]

    with pytest.raises(ValueError, match="above numpy's ceiling"):
        pairs.load_plan(_tampered(path, two_episodes))


def test_write_plan_refuses_forbidden_target_and_invalid_plan(tmp_path):
    # writing under the shared tree or a published group root is refused before any file is touched, and an invalid plan is refused
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    with pytest.raises(ValueError, match="refuses"):
        pairs.write_plan(plan, Path("/data/shared/agent_logs/plan.json"))
    with pytest.raises(ValueError, match="published group root /data/groups/digital_twin"):
        pairs.write_plan(plan, Path("/data/groups/digital_twin/plan.json"))
    broken = dict(plan)
    del broken["pairs"]
    with pytest.raises(ValueError, match="missing required key 'pairs'"):
        pairs.write_plan(broken, tmp_path / "plan.json")
    assert not (tmp_path / "plan.json").exists()
