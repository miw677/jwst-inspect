"""We test the doctor, plan and run subcommands against the real base under test (and the GitLab base when configured), the collect and receipt helpers against real probe outputs and real accounting, and every refusal through the command line itself."""

from __future__ import annotations

import ast
import csv
import getpass
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, export, identity, pairs, records, schema, seed_registry, slurm, streams, validate
from r2p_harness.knobs import knob_float

SRC = Path(__file__).resolve().parents[2]
SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "JWST_PROJECT_SEED", "R2P_REPLAY_SOURCE_ARM", "R2P_DIVERGENCE_TOLERANCE",
    "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_LAUNCH_MODE", "R2P_SEED_MAX", "R2P_CONFIG_SET", "R2P_FACTORY_ROOT", cli.ARM_WORKERS_KNOB,
    "R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "R2P_STREAM_PORT_STRIDE",
    "R2P_SESSION_CLOSE_STALL_S", "R2P_GPU_SAMPLE_S", "R2P_PROBE_SECONDS", "R2P_PROBE_WARMUP_S", "R2P_ARM_WALL_S_PER_STEP", "R2P_ARM_PEAK_MIB", "R2P_STALL_WINDOW_S", "R2P_POLL_S", "R2P_PROGRESS_PRINT_S",
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
    "R2P_KIT_CACHE_ISOLATION", "R2P_KIT_CACHE_ROOT", "R2P_KIT_CACHE_SLOTS",
    # the seed floor and the seed registry check (D-jwei-076, D-jwei-083)
    *cli.SEED_GUARD_KNOBS,
]
# the readers of the knobs plan resolves ahead of run, collect and the job script; the plan snapshot must repeat each reader's inline default
DEFERRED_KNOB_READERS = {
    "R2P_SESSION_CLOSE_STALL_S": "base.py", "R2P_IMAGE_STATS": "records.py", "R2P_SATURATION_LEVEL": "records.py",
    "R2P_GPU_SAMPLE_S": "slurm.py", "R2P_DIVERGENCE_TOLERANCE": "cli.py", "R2P_REPLAY_SOURCE_ARM": "cli.py",
    "R2P_ARM_PEAK_MIB": "arms.py", "R2P_KIT_CACHE_SLOTS": "base.py",
}
JOB_SCRIPT = SRC.parent / "sbatch" / "r2p_pairs.sbatch"
# the job script exports these with its own default, which overrides the reader default inside every job, so the two must agree
JOB_SCRIPT_KNOBS = ("R2P_PROBE_SECONDS", "R2P_PROBE_WARMUP_S", "R2P_GPU_SAMPLE_S", "R2P_POLL_S")
ATTEMPT_COMMANDS = ("run", "collect", "receipt", "validate", "perception")
# the doctor steps that stand behind the settings and the scratch folder, and the settings-free base steps that must report whatever else failed
GATED_STEPS = tuple(item for item, _expected in cli.DOCTOR_GATED_STEPS)
STATIC_BASE_ITEMS = ("base_root", "interpreter", "tree", "probe:profile")
BAD_RESOLUTION = "abc"
BOGUS_LAUNCH_MODE = "bogus"
ATTEMPT_ID = re.compile(r"^r2p_\d{8}T\d{6}Z_[0-9a-f]{8}$")
# a scratch-shaped attempt root that build_plan accepts without creating anything on disk
ATTEMPT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_20261004T000000Z_deadbeef")
SCRATCH_TEST_BASE = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_pytest")
# the latest-code capture run: 300 telemetry rows, steps 0, 100 and 200 archived at 2464x2056 with 128 spp (agent0.md section 0, agent4.md section 1)
R2_MAX_STEPS = "300"
R2_CAPTURED_STEPS = (0, 100, 200)
R2_TELEMETRY_ROWS = 300
# agent2.md (scheduler) section 5: job 10138 completed with one step whose MaxRSS was 6290628K, and sacct --noconvert prints that cell as 6441603072 bytes
COMPLETED_JOB_ID = "10138"
COMPLETED_JOB_STEP = "10138.0"
COMPLETED_JOB_MAX_RSS_KIB = 6290628
COMPLETED_JOB_MAX_RSS_BYTES = 6441603072
# change plan section 12: the v1 scenario under the v1 knob set gives this digest and these first three pairs with their launcher seeds under the base seed range
V1_SCENARIO_DIGEST = "7a2e52a274caffb2"
V1_PAIR_IDS = ("d8885337608b48cb", "512aa181b084c53c", "823cb591437f8a2d")
V1_LAUNCHER_SEEDS = (194284856, 1793652487, 360475905)
# O interface/dashboard/dashboard_config.py:61 / N interface/run_config.py:79
BASE_SEED_RANGE = [0, 2147483647]
ABOVE_RANGE_SEED_MAX = "4294967295"
DIRECTIONAL_SET = 'survey_mode="directional"'
# both run-config validators refuse a --set field the config does not hold with this text (F/compat_evidence/dry_validate_set.out)
UNKNOWN_FIELD_TEXT = "Unknown configuration field"
# N interface/run_config.py:417: the regional survey the v1.1 probe flew as the GitTemu base default; version 1.2 pins the directional navigation unless R2P_SURVEY_MODE names another, and GitLab main retired regions (!20)
V11_FLOWN_SURVEY = "regions"
PINNED_SURVEY = "directional"
# a value of R2P_SURVEY_MODE the in-tree base of GitLab main refuses at its apply stage since !20 retired the two-region planner
RETIRED_SURVEY = "regions"
# the condition flag items every arm passes on the in-tree base, each at its neutral value; the orbit rate and period stay omitted
IN_TREE_CONDITION_ARGV = ["--observation-delay-steps", "0", "--command-delay-steps", "0", "--relative-motion", "none", "--no-published-thrusters"]
# an R2P_CONFIG_SET edit of a field the in-tree run config holds and the GitLab base's does not
TARGET_SET = 'inspection_target="whole"'
HEADLESS_MODE = "headless_cameras"
# version 1.3 plans the portless viz_kit launch by default (job 26422) and keeps the run-verified livestream launch on request
DEFAULT_MODE = "viz_kit"
STREAMED_MODE = "livestream"
# G interface/run_config.py:553: the run-config default a scratch copy of the base flips to show a departing default refused
DEFAULT_REGION_HISTORY = '"region_history_enabled": False,'
# a stream knob value no plan here seals, so an environment that sets it in a livestream run is refused by plan_knobs
OTHER_SIGNAL_PORT = "49101"
# a stream knob value set while a portless plan is made, which knobs.snapshot records as raw text although no argv read it
PLAN_TIME_SIGNAL_PORT = "49200"
# the G3-09 arm length whose serialized wait behind a second worker passes the default stall window
LONG_ARM_STEPS = "8000"
# the matching_start problem of a stored conditions cell that differs from the digest the code under test recomputes
STALE_CELL_TEXT = f"pair_manifest {validate.CONDITIONS_COLUMN} detected "
FINDING_STATUSES = ("pass", "fail", "warn", "absent")
PRIVATE_PREFIXES = (f"/home/{getpass.getuser()}", f"/data/scratch/{getpass.getuser()}")


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear the scenario and run knobs so every plan comes from the documented defaults."""
    for name in SCENARIO_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _attempt_root_line(stdout: str) -> Path:
    """We read the attempt root from the final ATTEMPT_ROOT line of the plan output."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines and lines[-1].startswith("ATTEMPT_ROOT="), lines[-3:]
    return Path(lines[-1].split("=", 1)[1])


def _plan_under(scratch_root: Path, monkeypatch, capsys, pairs_count: int = 1, scenario: str = "jwst_nominal") -> tuple[Path, dict]:
    """We plan one attempt under SCRATCH_ROOT through the CLI and return its root and loaded plan."""
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_root.as_posix())
    rc = cli.main(["plan", "--scenario", scenario, "--pairs", str(pairs_count)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    root = _attempt_root_line(out)
    return root, cli.load_attempt(root)


def _refused_plan(scratch_root: Path, monkeypatch, capsys) -> str:
    """We run plan under SCRATCH_ROOT, require exit 3 with nothing created there, and return its output."""
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_root.as_posix())
    before = sorted(scratch_root.iterdir())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED, out[-3000:]
    assert sorted(scratch_root.iterdir()) == before
    assert "nothing was written under the run root" in out
    return out


def _tree_listing(root: Path) -> list[str]:
    """We list every path under ROOT relative to it, the evidence that a refusal wrote nothing."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def _doctor(tmp_path: Path, capsys, *extra: str) -> tuple[int, dict, str]:
    """We run doctor with a JSON report under TMP_PATH and return its exit status, the report and the output."""
    report_path = tmp_path / f"doctor_{uuid.uuid4().hex[:8]}.json"
    rc = cli.main(["doctor", "--json", report_path.as_posix(), *extra])
    out = capsys.readouterr().out
    assert report_path.is_file(), out[-3000:]
    return rc, json.loads(report_path.read_text(encoding="utf-8")), out


def _items(report: dict) -> dict:
    """We index the doctor findings by item, refusing a repeated item."""
    items = {}
    for entry in report["items"]:
        assert entry["item"] not in items, entry["item"]
        items[entry["item"]] = entry
    return items


def _arrange_real_run(arm_root: Path, source_root: Path, run_id: str) -> None:
    """We arrange a real launcher run into the README section 4 arm layout by copying its metrics and linking its image archive."""
    source = records.find_run_dir(source_root)
    run_dir = arm_root / "run" / run_id
    run_dir.mkdir(parents=True)
    shutil.copytree(source["metrics"], run_dir / "metrics")
    (run_dir / "group2_capture").symlink_to(source["storage_root"], target_is_directory=True)


def _sampler_process_peaks(path: Path) -> dict[str, int]:
    """We compute the per-process peak MiB of a probe-script sampler file independently of the module."""
    peaks: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(\d+), (\d+) MiB$", line.strip())
        if match:
            peaks[match.group(1)] = max(peaks.get(match.group(1), 0), int(match.group(2)))
    return peaks


def _real_sacct_rows(job_id: str) -> list[dict]:
    """We fetch real accounting rows for JOB_ID and skip when sacct is unavailable or holds nothing for it."""
    rows = slurm.sacct_rows(job_id)
    if not rows:
        pytest.skip(f"sacct holds no rows for job {job_id} on this host")
    return rows


def _require_in_tree(base_root: base.BaseRoot) -> None:
    """We skip a test whose expected values are facts of the in-tree base when R2P_BASE_ROOT names another base."""
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}, not the in-tree base these values describe")


@pytest.fixture(scope="module")
def module_scratch():
    """We hold one private scratch folder for the attempts this module plans once and reads many times."""
    SCRATCH_TEST_BASE.mkdir(parents=True, exist_ok=True)
    root = SCRATCH_TEST_BASE / f"cli_{uuid.uuid4().hex[:8]}"
    root.mkdir()
    yield root
    # rmtree unlinks a symlink without following it, so the real runs an attempt links stay untouched
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def planned(base_root, module_scratch) -> dict:
    """We plan one default one-pair attempt on the base under test through the CLI, for tests that only read it."""
    with pytest.MonkeyPatch.context() as mp:
        for name in SCENARIO_KNOBS:
            mp.delenv(name, raising=False)
        mp.setenv("R2P_RUN_ROOT", (module_scratch / "planned").as_posix())
        rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
    assert rc == cli.EXIT_OK
    roots = sorted((module_scratch / "planned").iterdir())
    assert len(roots) == 1
    root = roots[0]
    return {"root": root, "plan": cli.load_attempt(root), "base_root": base_root}


def test_plan_writes_layout_base_block_profile_and_tree(scratch_tmp_root, monkeypatch, capsys, base_root):
    # plan writes job/, exports/, every arm root, base_profile.json and base_tree.json beside plan.json, records resolved knobs and a base block whose digests name those files
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_tmp_root.as_posix())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "2"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    root = _attempt_root_line(out)
    assert root.parent == scratch_tmp_root and ATTEMPT_ID.match(root.name), root
    assert (root / "job").is_dir() and (root / "exports").is_dir()
    plan = pairs.load_plan(root / cli.PLAN_FILE)
    assert plan["scenario_id"] == "jwst_nominal" and len(plan["pairs"]) == 2 and plan["attempt_root"] == root.as_posix()
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            assert Path(arm["arm_root"]) == root / "pairs" / pair["pair_id"] / arm["arm"] and Path(arm["arm_root"]).is_dir()
    snapshot = plan["knob_snapshot"]
    assert set(snapshot) == set(cli.PLAN_KNOBS)
    assert snapshot["R2P_RUN_ROOT"] == scratch_tmp_root.as_posix() and snapshot["R2P_LAUNCH_MODE"] == DEFAULT_MODE and snapshot[cli.ARM_WORKERS_KNOB] == 1
    assert snapshot["R2P_SEED_MAX"] == plan["seed_max"] and snapshot["R2P_CONFIG_SET"] == ""
    assert snapshot["R2P_SKIP_COMPLETED"] is not None and snapshot["R2P_STALL_WINDOW_S"] is not None and snapshot["R2P_PROBE_STALL_S"] is not None
    block = plan[pairs.BASE_KEY]
    assert block["root"] == base_root.path.as_posix() and block["root_source"] == base_root.source
    assert block["profile_file"] == cli.BASE_PROFILE_FILE
    profile = json.loads((root / cli.BASE_PROFILE_FILE).read_text(encoding="utf-8"))
    assert base.profile_digest(profile) == block["profile_digest"]
    tree = json.loads((root / cli.BASE_TREE_FILE).read_text(encoding="utf-8"))
    assert tree["sha256"] == block["tree_sha256"] and tree["files"] == block["tree_files"] == len(tree[base.TREE_ENTRIES_KEY])
    assert base.tree_diff(tree, base.tree_digest(base_root)) == []
    dry = block[pairs.DRY_VALIDATION_KEY]
    assert dry["capture_enabled"] is True and set(dry["arms"]) == {arm["run_id"] for pair in plan["pairs"] for arm in pair["arms"]}
    # every run-config dimension is pinned at its neutral value and the base resolved exactly that value for every arm
    dimensions = block[pairs.DIMENSIONS_KEY]
    assert dimensions["non_neutral"] == [] and all(entry["source"] == base.DIMENSION_SOURCE_NEUTRAL for entry in dimensions["items"].values())
    assert dry[pairs.DIMENSIONS_KEY] == {key: (entry["value"] if entry["offered"] else None) for key, entry in dimensions["items"].items()}
    assert "plan base root=" in out and "plan done" in out and "plan start" in out and "plan dimensions non_neutral=[]" in out


def test_plan_shows_the_section_12_values_on_the_in_tree_base(scratch_tmp_root, monkeypatch, capsys, base_root):
    # change plan section 12: the v1 knob set gives the v1 digest and pairs, the formerly refused pair reduced into range, and a base block naming the in-tree base, its session close, capture on the stream and the snapshot Factory
    _require_in_tree(base_root)
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys, pairs_count=len(V1_PAIR_IDS))
    assert plan["scenario_digest"] == V1_SCENARIO_DIGEST
    assert tuple(pair["pair_id"] for pair in plan["pairs"]) == V1_PAIR_IDS
    assert tuple(pair["launcher_seed"] for pair in plan["pairs"]) == V1_LAUNCHER_SEEDS
    block = plan[pairs.BASE_KEY]
    dry = block[pairs.DRY_VALIDATION_KEY]
    assert block["root_source"] == base.SOURCE_IN_TREE and block["session_close_supported"] is True
    assert block["seed_range"] == BASE_SEED_RANGE and plan["seed_max"] == BASE_SEED_RANGE[1]
    assert dry["stream"] is True and dry["capture_enabled"] is True and dry["survey_mode"] == PINNED_SURVEY
    profile = json.loads((root / cli.BASE_PROFILE_FILE).read_text(encoding="utf-8"))
    conditions = block[pairs.CONDITIONS_KEY]
    # the base default the plan records is the one the probe read from the base's own run-config defaults, never a value frozen here
    assert conditions[base.SURVEY_MODE_FIELD] == {"value": PINNED_SURVEY, "route": base.SURVEY_ROUTE_SET, "offered": True, "base_default": profile[base.RUN_CONFIG_DEFAULTS_SECTION][base.SURVEY_MODE_FIELD], "edit": DIRECTIONAL_SET}
    assert base.condition_argv(conditions) == IN_TREE_CONDITION_ARGV and conditions["non_neutral"] == []
    assert dry[pairs.CONDITIONS_KEY]["mission"] == {"command_delay_steps": 0, "observation_delay_steps": 0, "relative_motion_model": "none"}
    assert block[pairs.DIMENSIONS_KEY]["non_neutral"] == [] and dry[pairs.DIMENSIONS_KEY] == base.DIMENSION_NEUTRAL
    snapshot_root = Path(profile["runtime_assets"]["root"])
    assert snapshot_root in Path(dry["factory_root_effective"]).parents, (dry["factory_root_effective"], snapshot_root)


def test_plan_run_root_argument_overrides_knob(scratch_tmp_root, monkeypatch, capsys):
    # --run-root places the attempt under the given root even when R2P_RUN_ROOT names another one
    other = scratch_tmp_root / "knob_root"
    chosen = scratch_tmp_root / "arg_root"
    monkeypatch.setenv("R2P_RUN_ROOT", other.as_posix())
    rc = cli.main(["plan", "--scenario", "s1", "--pairs", "1", "--run-root", chosen.as_posix()])
    root = _attempt_root_line(capsys.readouterr().out)
    assert rc == cli.EXIT_OK and root.parent == chosen and not other.exists()


def test_plan_refuses_forbidden_run_root_and_bad_policy(monkeypatch, capsys):
    # a run root under the shared tree is refused in one line before anything is created, and an unknown policy is an argparse error
    forbidden = "/data/shared/assets/r2p_never"
    monkeypatch.setenv("R2P_RUN_ROOT", forbidden)
    assert cli.main(["plan", "--scenario", "s1", "--pairs", "1"]) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "plan refuses: ValueError: run root refuses" in out and not Path(forbidden).exists()
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", "--scenario", "s1", "--pairs", "1", "--policy", "random"])
    assert exc.value.code == 2
    capsys.readouterr()


def test_plan_refuses_a_launch_mode_the_base_runs_without_capture(scratch_tmp_root, monkeypatch, capsys):
    # change plan W10: the base's own validator turns capture off for headless_cameras, so plan exits 3 naming the dry validation and writes nothing
    monkeypatch.setenv("R2P_LAUNCH_MODE", HEADLESS_MODE)
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dry_validation" in out and "capture_enabled=False stream=False" in out


def test_plan_refuses_a_seed_ceiling_above_the_base_range(scratch_tmp_root, monkeypatch, capsys):
    # change plan W10: R2P_SEED_MAX above the range the base reports is refused with detected against the base's value
    monkeypatch.setenv("R2P_SEED_MAX", ABOVE_RANGE_SEED_MAX)
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert f"R2P_SEED_MAX detected {ABOVE_RANGE_SEED_MAX} against the base's {BASE_SEED_RANGE[1]}" in out and "plan refuses item=plan:build" in out
    # a run root that does not exist yet stays absent after a refusal behind the probes, and its parent keeps no probe folder
    fresh = scratch_tmp_root / "fresh_run_root"
    before = sorted(scratch_tmp_root.iterdir())
    monkeypatch.setenv("R2P_RUN_ROOT", fresh.as_posix())
    assert cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"]) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "plan refuses item=plan:build" in out and "nothing was written under the run root" in out and "run_root_exists=False" in out
    assert not fresh.exists() and sorted(scratch_tmp_root.iterdir()) == before


def test_plan_refuses_an_arm_worker_count_below_one(scratch_tmp_root, monkeypatch, capsys):
    # a worker count no run can use is refused by plan in one line, with the configured value against the minimum, before the run root is touched
    fresh = scratch_tmp_root / "workers_run_root"
    monkeypatch.setenv("R2P_RUN_ROOT", fresh.as_posix())
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "0")
    assert cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"]) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert f"plan refuses: ValueError: {cli.ARM_WORKERS_KNOB}=0: configured 0 workers, at least 1 required" in out and "nothing was written under the run root" in out
    assert not fresh.exists()


def test_plan_seals_workers_and_gives_each_livestream_worker_its_own_ports(scratch_tmp_root, monkeypatch, capsys):
    # two workers plan on the portless default with the same argvs as one, while a livestream plan gives the two arms of a pair, which sit on different workers, the base and the strided ports, each argv judged by the real base validator; a stride that repeats a port is refused
    from r2p_harness import arms
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "1")
    _root, single = _plan_under(scratch_tmp_root / "one", monkeypatch, capsys)
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    _root, double = _plan_under(scratch_tmp_root / "two", monkeypatch, capsys)
    assert double["knob_snapshot"][cli.ARM_WORKERS_KNOB] == 2 and double["scenario_digest"] == single["scenario_digest"] == V1_SCENARIO_DIGEST
    portless = {}
    monkeypatch.delenv(cli.ARM_WORKERS_KNOB)
    for label, plan in (("one", single), ("two", double)):
        with arms.plan_knobs(plan):
            specs = [arms.launcher_argv(plan, plan["pairs"][0], arm, plan["settings"]) for arm in pairs.ARMS]
        assert all(spec["stream_ports"] is None and spec["argv_sha256"] == spec["argv_sha256_planned"] for spec in specs)
        # the attempt roots differ between the two plans, so the argvs are compared with each attempt root named by one token
        portless[label] = [[item.replace(plan["attempt_root"], "<attempt>") for item in spec["argv"]] for spec in specs]
    assert portless["two"] == portless["one"]
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    monkeypatch.setenv("R2P_LAUNCH_MODE", STREAMED_MODE)
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", "100.100.100.100")
    _root, streamed = _plan_under(scratch_tmp_root / "streamed", monkeypatch, capsys)
    assert arms.worker_assignment(streamed, 2) == {0: [streamed["pairs"][0]["arms"][0]["run_id"]], 1: [streamed["pairs"][0]["arms"][1]["run_id"]]}
    monkeypatch.delenv("R2P_LAUNCH_MODE")
    monkeypatch.delenv(cli.ARM_WORKERS_KNOB)
    with arms.plan_knobs(streamed):
        specs = [arms.launcher_argv(streamed, streamed["pairs"][0], arm, streamed["settings"]) for arm in pairs.ARMS]
    assert [spec["worker_index"] for spec in specs] == [0, 1] and specs[0]["stream_ports"] != specs[1]["stream_ports"]
    assert specs[1]["stream_ports"]["signal_port"] - specs[0]["stream_ports"]["signal_port"] == specs[1]["stream_ports"]["udp_port"] - specs[0]["stream_ports"]["udp_port"] > 0
    assert all(spec["argv_sha256"] == spec["argv_sha256_planned"] for spec in specs)
    assert "R2P_LAUNCH_MODE" not in os.environ and cli.ARM_WORKERS_KNOB not in os.environ
    monkeypatch.setenv("R2P_LAUNCH_MODE", STREAMED_MODE)
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    monkeypatch.setenv("R2P_STREAM_PORT_STRIDE", "0")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=plan:argv" in out and "repeated ports [47998, 49100]" in out


def test_plan_refuses_a_survey_or_condition_the_gitlab_base_cannot_fly(scratch_tmp_root, monkeypatch, capsys, old_base_root, factory_pin_drift, old_base_factory_root):
    # the GitLab base has no survey field and no condition flag: its default plan keeps the v1 digest with the inherent directional navigation, or, while Group 2's live Factory differs from that base's pin, stops at identity naming each drifted Factory file; a regions pin or a non-neutral condition exits 3 naming what the base lacks, and an edit of a field its run config lacks is refused with the base's own text
    monkeypatch.setenv("R2P_BASE_ROOT", old_base_root.path.as_posix())
    drifted = factory_pin_drift(base.run_probe(old_base_root, "profile"), old_base_factory_root)
    if drifted:
        # historical lane: the base reads Group 2's live source, republished on 2026-10-25, so the harness names the pin it no longer matches instead of planning
        out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
        assert f"scenario_digest={V1_SCENARIO_DIGEST}" in out and "planned_conditions survey_mode=directional route=inherent" in out
        assert "plan refuses item=identity:pins" in out and all(f"{name}: " in out for name in drifted), drifted
    else:
        _root, plan = _plan_under(scratch_tmp_root / "default", monkeypatch, capsys)
        conditions = plan[pairs.BASE_KEY][pairs.CONDITIONS_KEY]
        assert plan["scenario_digest"] == V1_SCENARIO_DIGEST and conditions[base.SURVEY_MODE_FIELD]["route"] == base.SURVEY_ROUTE_INHERENT
        assert base.condition_argv(conditions) == [] and plan[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]["survey_mode"] is None
    monkeypatch.setenv("R2P_SURVEY_MODE", "regions")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=survey_mode" in out and "R2P_SURVEY_MODE='regions' needs the run-config field 'survey_mode'" in out
    monkeypatch.delenv("R2P_SURVEY_MODE")
    monkeypatch.setenv("R2P_OBSERVATION_DELAY_STEPS", "2")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=condition:observation_delay_steps" in out and "R2P_OBSERVATION_DELAY_STEPS=2 differs from the neutral 0 and needs the launcher flag --observation-delay-steps" in out
    monkeypatch.delenv("R2P_OBSERVATION_DELAY_STEPS")
    monkeypatch.setenv("R2P_CONFIG_SET", TARGET_SET)
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dry_validation" in out and UNKNOWN_FIELD_TEXT in out


def test_plan_pins_the_survey_mode_and_refuses_a_conflicting_edit(scratch_tmp_root, monkeypatch, capsys, base_root):
    # the in-tree plan passes the directional pin by default and the plan prints what the base resolved; an R2P_CONFIG_SET edit of the survey field is refused before any probe, and R2P_SURVEY_MODE=regions joins the digest while the base itself refuses the retired two-region planner at its apply stage
    _require_in_tree(base_root)
    _root, plan = _plan_under(scratch_tmp_root / "default", monkeypatch, capsys)
    assert pairs.CONFIG_SET_KEY not in plan["settings"] and plan["scenario_digest"] == V1_SCENARIO_DIGEST
    assert plan[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]["survey_mode"] == PINNED_SURVEY
    monkeypatch.setenv("R2P_CONFIG_SET", 'survey_mode="regions"')
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert """plan refuses: ValueError: scenario_settings: R2P_CONFIG_SET edit survey_mode="regions" conflicts with the survey pin R2P_SURVEY_MODE='directional'""" in out
    monkeypatch.delenv("R2P_CONFIG_SET")
    monkeypatch.setenv("R2P_SURVEY_MODE", RETIRED_SURVEY)
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    digest = re.search(r"build_plan scenario_id=jwst_nominal scenario_digest=([0-9a-f]{16})", out).group(1)
    assert digest != V1_SCENARIO_DIGEST and f"planned_conditions survey_mode={RETIRED_SURVEY} route=set" in out
    assert "plan refuses item=dry_validation" in out and "at stage 'apply' (ValueError)" in out


def test_plan_holds_every_run_config_dimension_to_its_pin(scratch_tmp_root, monkeypatch, capsys, base_root):
    # the in-tree base resolves every run-config dimension at its neutral pin by default; an R2P_CONFIG_SET edit of a dimension's own path plans with that value, names it non-neutral and changes the digest, an edit the base couples to another dimension is refused naming the departure until both are asked for, and the pair ids of the default scenario stay the v1 ones
    _require_in_tree(base_root)
    monkeypatch.setenv("R2P_CONFIG_SET", "close_up.trigger_step=1200")
    _root, close_up = _plan_under(scratch_tmp_root / "close_up", monkeypatch, capsys)
    block = close_up[pairs.BASE_KEY]
    assert block[pairs.DIMENSIONS_KEY]["non_neutral"] == ["close_up_trigger_step"] and close_up["scenario_digest"] != V1_SCENARIO_DIGEST
    entry = block[pairs.DIMENSIONS_KEY]["items"]["close_up_trigger_step"]
    assert (entry["value"], entry["source"], entry["neutral"]) == (1200, base.DIMENSION_SOURCE_CONFIG_SET, -1) and block[pairs.DRY_VALIDATION_KEY][pairs.DIMENSIONS_KEY]["close_up_trigger_step"] == 1200
    # the base turns capture.option to both when capture.semantic_gt alone is set, so that plan departs from the optionA pin the edit did not ask about
    monkeypatch.setenv("R2P_CONFIG_SET", "capture.semantic_gt=true")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dry_validation" in out and "capture.option='both' detected against 'optionA', the neutral pin" in out
    monkeypatch.setenv("R2P_CONFIG_SET", 'capture.option="both";capture.semantic_gt=true')
    _root, both = _plan_under(scratch_tmp_root / "both", monkeypatch, capsys)
    assert both[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]["non_neutral"] == ["capture_option", "capture_semantic_gt"]
    assert {key: both[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY][pairs.DIMENSIONS_KEY][key] for key in ("capture_option", "capture_semantic_gt")} == {"capture_option": "both", "capture_semantic_gt": True}
    # an edit that replaces a whole section holding a dimension is refused before any probe can judge it
    monkeypatch.setenv("R2P_CONFIG_SET", 'close_up={"trigger_step": -1}')
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dimension:close_up_trigger_step" in out and "edit close_up.trigger_step itself" in out


def test_plan_refuses_a_base_whose_default_departs_from_a_pin(scratch_tmp_root, monkeypatch, capsys, base_root):
    # a scratch copy of the real base whose run config defaults region history on is refused by doctor and plan naming the default against the neutral pin, and plans once R2P_CONFIG_SET asks for that value
    copy = scratch_tmp_root / "base_copy" / base.IN_TREE_BASE_NAME
    shutil.copytree(base_root.path, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS, *(f"*{suffix}" for suffix in base.TREE_SKIP_SUFFIXES)))
    run_config = copy / "interface" / "run_config.py"
    text = run_config.read_text(encoding="utf-8")
    assert text.count(DEFAULT_REGION_HISTORY) == 1, DEFAULT_REGION_HISTORY
    run_config.write_text(text.replace(DEFAULT_REGION_HISTORY, DEFAULT_REGION_HISTORY.replace("False", "True")), encoding="utf-8")
    monkeypatch.setenv("R2P_BASE_ROOT", copy.as_posix())
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dimension:region_history_enabled" in out and f"the base at {copy.as_posix()} defaults region_history_enabled to True, detected against the neutral False the harness pins" in out
    monkeypatch.setenv("R2P_CONFIG_SET", "region_history_enabled=true")
    _root, asked = _plan_under(scratch_tmp_root / "asked", monkeypatch, capsys)
    entry = asked[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]["items"]["region_history_enabled"]
    assert (entry["value"], entry["source"], entry["base_default"]) == (True, base.DIMENSION_SOURCE_CONFIG_SET, True)


def test_plan_module_entry_point_prints_attempt_root(scratch_tmp_root):
    # python -m r2p_harness.cli plan works from the src directory and its last line is ATTEMPT_ROOT=
    env = dict(os.environ)
    for name in SCENARIO_KNOBS:
        env.pop(name, None)
    env["R2P_RUN_ROOT"] = scratch_tmp_root.as_posix()
    proc = subprocess.run([sys.executable, "-m", "r2p_harness.cli", "plan", "--scenario", "jwst_nominal", "--pairs", "1"], cwd=SRC, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (proc.stdout[-3000:], proc.stderr[-3000:])
    root = _attempt_root_line(proc.stdout)
    assert (root / "plan.json").is_file() and (root / cli.BASE_PROFILE_FILE).is_file()
    assert json.loads((root / "plan.json").read_text(encoding="utf-8"))["attempt_root"] == root.as_posix()


def test_doctor_passes_on_the_base_under_test(tmp_path, capsys, base_root):
    # change plan W10: doctor exits 0 within the budget, prints one line per item and writes every item with status, detected, expected and evidence
    budget_s = knob_float("R2P_TEST_DOCTOR_BUDGET_S", 10.0)
    rc, report, out = _doctor(tmp_path, capsys)
    assert rc == cli.EXIT_OK, [entry for entry in report["items"] if entry["status"] == "fail"]
    assert report["overall"] == "pass" and report["base_root"] == base_root.path.as_posix() and report["base_root_source"] == base_root.source
    assert report["elapsed_s"] <= budget_s, f"doctor took {report['elapsed_s']} s, budget {budget_s} s (R2P_TEST_DOCTOR_BUDGET_S)"
    items = _items(report)
    for entry in report["items"]:
        assert entry["status"] in FINDING_STATUSES and set(entry) == {"item", "status", "detected", "expected", "evidence"}
    for name in ("base_root", "interpreter", "tree", "probe:profile", "probe:storage", "base_block", "plan:build", "dry_validation", "identity:pins", "identity:scene", "scene_mode", "launch_mode", "session_close"):
        assert name in items, name
    assert items["dry_validation"]["status"] == "pass" and items["dry_validation"]["detected"]["capture_enabled"] is True
    assert items["identity:pins"]["detected"]["mismatches"] == []
    assert len(re.findall(r"^doctor item \d+/\d+ ", out, re.MULTILINE)) == len(report["items"])
    assert sum(report["counts"].values()) == len(report["items"])


def test_doctor_passes_on_the_gitlab_base(tmp_path, capsys, monkeypatch, old_base_root, factory_pin_drift, old_base_factory_root):
    # change plan W10: doctor exits 0 on the GitLab base, where the session, runtime inventory and optional pin are absent rather than failing; while Group 2's live Factory differs from that base's pin, the one failing item is identity:pins naming each drifted file
    monkeypatch.setenv("R2P_BASE_ROOT", old_base_root.path.as_posix())
    budget_s = knob_float("R2P_TEST_DOCTOR_BUDGET_S", 10.0)
    drifted = factory_pin_drift(base.run_probe(old_base_root, "profile"), old_base_factory_root)
    rc, report, _out = _doctor(tmp_path, capsys)
    failed = [entry for entry in report["items"] if entry["status"] == "fail"]
    if drifted:
        assert rc == cli.EXIT_DOCTOR_FAILED and [entry["item"] for entry in failed] == ["identity:pins"], failed
        assert [line.split(":", 1)[0] for line in failed[0]["detected"]["mismatches"]] == drifted
    else:
        assert rc == cli.EXIT_OK, failed
    assert report["base_root_source"] == base.SOURCE_KNOB and report["elapsed_s"] <= budget_s
    items = _items(report)
    assert items["session_close"]["status"] == "absent" and items["runtime_assets"]["status"] == "absent"
    assert items[f"optional_pin:{base.OPTIONAL_PINS[0]}"]["status"] == "absent"


def test_doctor_against_the_v1_proof_arm(tmp_path, capsys, v1_arm_roots):
    # change plan W10: the output map and the record readers accept the v1 arm on the configured base, and a recorder header of another version is a warning, not a failure
    rc, report, _out = _doctor(tmp_path, capsys, "--against-run", v1_arm_roots["rasterized"].as_posix())
    assert rc == cli.EXIT_OK, [entry for entry in report["items"] if entry["status"] == "fail"]
    items = _items(report)
    for name in ("run:arm_root", "run:settings", "run:find_run_dir", "run:step_records", "run:episode_records", "run:frame_records", "run:control_ownership", *(f"run:output:{output}" for output in cli.AGAINST_RUN_REQUIRED_OUTPUTS)):
        assert items[name]["status"] == "pass", (name, items[name])
    assert items["run:find_run_dir"]["detected"]["capture_dir"].startswith("group2_capture_")
    assert items["run:control_ownership"]["detected"] == base.CONTROL_NOT_RECORDED
    assert items["run:step_records"]["detected"]["rows"] == json.loads((v1_arm_roots["rasterized"].parents[2] / cli.PLAN_FILE).read_text(encoding="utf-8"))["settings"]["max_steps"]


def test_doctor_against_the_v11_livestream_arm(tmp_path, capsys, probe_arm_roots):
    # change plan W10: the in-tree livestream arm (job 11103) reads through the renamed capture folder, with automatic control and every frame stamped
    rc, report, _out = _doctor(tmp_path, capsys, "--against-run", probe_arm_roots["livestream"].as_posix())
    assert rc == cli.EXIT_OK, [entry for entry in report["items"] if entry["status"] == "fail"]
    items = _items(report)
    assert items["run:find_run_dir"]["detected"]["capture_dir"].startswith("capture_")
    assert items["run:control_ownership"]["detected"] == base.CONTROL_AUTOMATIC
    frames = items["run:frame_records"]["detected"]
    assert frames["rows"] > 0 and frames["captured_at_filled"] == frames["rows"]


def test_doctor_names_the_failing_item(tmp_path, capsys, monkeypatch):
    # doctor prints every item and exits non-zero naming the dry validation the base refuses, and an arm root outside the layout fails by name
    monkeypatch.setenv("R2P_LAUNCH_MODE", HEADLESS_MODE)
    rc, report, out = _doctor(tmp_path, capsys, "--against-run", tmp_path.as_posix())
    assert rc == cli.EXIT_DOCTOR_FAILED and report["overall"] == "fail"
    items = _items(report)
    assert items["dry_validation"]["status"] == "fail" and "capture_enabled=False" in items["dry_validation"]["detected"]
    assert items["run:arm_root"]["status"] == "fail"
    assert "doctor done" in out and "failed=['dry_validation', 'run:arm_root']" in out


def test_doctor_names_a_forbidden_run_root_instead_of_raising(tmp_path, capsys, monkeypatch):
    # doctor needs a scratch folder under the run root for the storage guard probe, and a run root under the shared tree is a named failing item, never a traceback or a write there; every base check that needs no scratch still reports
    forbidden = "/data/shared/assets/r2p_never"
    monkeypatch.setenv("R2P_RUN_ROOT", forbidden)
    rc, report, out = _doctor(tmp_path, capsys)
    assert rc == cli.EXIT_DOCTOR_FAILED and not Path(forbidden).exists()
    items = _items(report)
    assert items["run_root"]["status"] == "fail" and "run root refuses" in items["run_root"]["detected"]
    for name in (*STATIC_BASE_ITEMS, "scene_mode", "role:launcher"):
        assert items[name]["status"] == "pass", (name, items[name])
    for name in GATED_STEPS:
        assert items[name]["status"] == "warn" and items[name]["detected"] == cli.NOT_EVALUATED and "run_root" in items[name]["evidence"], (name, items[name])
    assert "failed=['run_root']" in out


def test_doctor_reports_the_base_when_a_scenario_knob_is_refused(tmp_path, capsys, monkeypatch):
    # change plan section 5.5: a malformed scenario knob fails as settings while every base check that needs no settings still reports, and each item that reads the settings says it was not evaluated
    monkeypatch.setenv("R2P_RESOLUTION", BAD_RESOLUTION)
    rc, report, out = _doctor(tmp_path, capsys)
    assert rc == cli.EXIT_DOCTOR_FAILED
    items = _items(report)
    assert items["settings"]["status"] == "fail" and f"detected {BAD_RESOLUTION!r}" in items["settings"]["detected"]
    for name in (*STATIC_BASE_ITEMS, "role:launcher", "app_launcher_args", "range:seed"):
        assert items[name]["status"] == "pass", (name, items[name])
    for name in (*cli.PROFILE_SETTINGS_ITEMS, *(f"range:{key}" for key in base.RANGE_SETTINGS)):
        assert items[name]["status"] == "warn" and items[name]["detected"] == cli.NOT_EVALUATED and "settings failed" in items[name]["evidence"], (name, items[name])
    for name in GATED_STEPS:
        assert items[name]["status"] == "warn" and "settings" in items[name]["evidence"], (name, items[name])
    assert "failed=['settings']" in out


def test_doctor_names_a_refused_launch_mode_once(tmp_path, capsys, monkeypatch):
    # a launch mode the harness does not know is one failing launch_mode item carrying the operator's value, and the per-mode flag checks say they were not evaluated
    monkeypatch.setenv("R2P_LAUNCH_MODE", BOGUS_LAUNCH_MODE)
    rc, report, out = _doctor(tmp_path, capsys)
    assert rc == cli.EXIT_DOCTOR_FAILED
    items = _items(report)
    assert items[cli.LAUNCH_MODE_ITEM]["status"] == "fail" and repr(BOGUS_LAUNCH_MODE) in items[cli.LAUNCH_MODE_ITEM]["detected"]
    assert items[f"{cli.LAUNCH_MODE_ITEM}:flags"]["status"] == "warn" and items[f"{cli.LAUNCH_MODE_ITEM}:flags"]["detected"] == cli.NOT_EVALUATED
    for name in (*STATIC_BASE_ITEMS, "probe:storage", "scene_mode"):
        assert items[name]["status"] == "pass", (name, items[name])
    assert f"failed=['{cli.LAUNCH_MODE_ITEM}']" in out


def test_run_outside_slurm_passes_every_gate_and_writes_nothing(planned, monkeypatch, capsys):
    # run checks the base, the argvs and the identity before it refuses outside an allocation, and writes nothing
    root = planned["root"]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    before = _tree_listing(root)
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert "run base gate passed" in out and "run argv gate passed" in out and "identity_document" in out
    assert "SLURM_JOB_ID is unset" in out and "run refuses" in out
    assert _tree_listing(root) == before


def test_run_outside_slurm_via_module_entry_point(planned):
    # the same refusal through python -m exits 3 and the reason is on stdout
    env = dict(os.environ)
    for name in SCENARIO_KNOBS + ["SLURM_JOB_ID"]:
        env.pop(name, None)
    proc = subprocess.run([sys.executable, "-m", "r2p_harness.cli", "run", "--attempt", planned["root"].as_posix()], cwd=SRC, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == cli.EXIT_REFUSED, (proc.stdout[-3000:], proc.stderr[-3000:])
    assert "SLURM_JOB_ID is unset" in proc.stdout


def test_run_refuses_an_environment_launch_mode_other_than_the_planned_one(planned, monkeypatch, capsys):
    # run takes R2P_LAUNCH_MODE from plan.json, so an environment that sets another value, a valid mode or not, is refused naming both before identity.json or any job file exists
    root = planned["root"]
    before = _tree_listing(root)
    for value in ("headless", STREAMED_MODE):
        monkeypatch.setenv("R2P_LAUNCH_MODE", value)
        rc = cli.main(["run", "--attempt", root.as_posix()])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_REFUSED
        assert f"run refuses attempt={root}: plan_knobs refuses" in out and f"R2P_LAUNCH_MODE: the environment sets {value!r} but plan.json sealed {DEFAULT_MODE!r}" in out
        assert "identity_document" not in out and _tree_listing(root) == before


def test_run_takes_the_argv_knobs_from_a_real_plan(scratch_tmp_root, monkeypatch, capsys):
    # a plan sealed in livestream runs with R2P_LAUNCH_MODE and every stream knob unset, the job environment default being viz_kit, because run takes them from plan.json and every argv digest matches the one the base validated; a set knob of the same value passes, another value is refused naming both, and the environment is restored afterwards
    monkeypatch.setenv("R2P_LAUNCH_MODE", STREAMED_MODE)
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", "100.100.100.100")
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    assert plan["knob_snapshot"]["R2P_LAUNCH_MODE"] == STREAMED_MODE and plan["knob_snapshot"]["R2P_STREAM_SIGNAL_PORT"] == 49100
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("R2P_LAUNCH_MODE")
    monkeypatch.delenv("R2P_STREAM_PUBLIC_IP")
    before = _tree_listing(root)
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED and "SLURM_JOB_ID is unset" in out
    assert "run argv gate passed" in out and f"mode={STREAMED_MODE}" in out and "R2P_LAUNCH_MODE': 'livestream'" in out
    assert "R2P_LAUNCH_MODE" not in os.environ and "R2P_STREAM_PUBLIC_IP" not in os.environ and _tree_listing(root) == before
    monkeypatch.setenv("R2P_LAUNCH_MODE", STREAMED_MODE)
    assert cli.main(["run", "--attempt", root.as_posix()]) == cli.EXIT_REFUSED and "run argv gate passed" in capsys.readouterr().out
    monkeypatch.setenv("R2P_STREAM_SIGNAL_PORT", OTHER_SIGNAL_PORT)
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED and f"R2P_STREAM_SIGNAL_PORT: the environment sets {OTHER_SIGNAL_PORT!r} but plan.json sealed 49100" in out
    assert "run argv gate passed" not in out and _tree_listing(root) == before


def test_run_refuses_a_worker_count_other_than_the_planned_one(planned, monkeypatch, capsys):
    # the worker count is sealed by plan.json: another count, zero or a non-integer is refused with exit 3 and no traceback before any file is written
    root = planned["root"]
    before = _tree_listing(root)
    for value, expected in (("2", "R2P_ARM_WORKERS: the environment sets '2' but plan.json sealed 1"), ("0", "R2P_ARM_WORKERS: the environment sets '0' but plan.json sealed 1"), ("two", "does not cast to int")):
        monkeypatch.setenv(cli.ARM_WORKERS_KNOB, value)
        rc = cli.main(["run", "--attempt", root.as_posix()])
        out = capsys.readouterr().out
        assert rc == cli.EXIT_REFUSED, out[-2000:]
        assert f"run refuses attempt={root}: " in out and expected in out and "nothing was written" in out
        assert _tree_listing(root) == before
    assert "R2P_STREAM_PORT_STRIDE" in cli.ARM_WORKERS_CODE_PATH


def test_run_refuses_base_drift_and_a_moved_base_root(scratch_tmp_root, monkeypatch, capsys, base_root):
    # change plan section 5.4: a plan made on a copy of the real base refuses to run once a file of that copy changed, naming the path, and once R2P_BASE_ROOT points elsewhere
    copy = scratch_tmp_root / "base_copy" / base.IN_TREE_BASE_NAME
    shutil.copytree(base_root.path, copy, symlinks=True, ignore=shutil.ignore_patterns(*base.TREE_SKIP_DIRS, *(f"*{suffix}" for suffix in base.TREE_SKIP_SUFFIXES)))
    monkeypatch.setenv("R2P_BASE_ROOT", copy.as_posix())
    root, plan = _plan_under(scratch_tmp_root / "runs", monkeypatch, capsys)
    assert plan[pairs.BASE_KEY]["root"] == copy.as_posix()
    launcher = Path(*base.LAUNCHER_MODULE.split(".")).with_suffix(".py").as_posix()
    with open(copy / launcher, "a", encoding="utf-8") as fh:
        fh.write("\n# r2p drift gate test edit\n")
    before = _tree_listing(root)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert f"run drift path={launcher}" in out and "1 path(s) differ" in out and f"detected against the planned {plan[pairs.BASE_KEY]['tree_sha256']}" in out
    assert _tree_listing(root) == before
    monkeypatch.delenv("R2P_BASE_ROOT")
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED and f"differs from the planned {copy}" in out
    assert _tree_listing(root) == before
    # without the plan-time tree sidecar the drift is still refused, and the refusal says the paths cannot be named instead of counting one
    monkeypatch.setenv("R2P_BASE_ROOT", copy.as_posix())
    (root / cli.BASE_TREE_FILE).unlink()
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert f"the differing paths could not be named: {root / cli.BASE_TREE_FILE} is absent" in out
    assert "path(s) differ" not in out and "run drift path=" not in out


def test_run_refuses_an_identity_it_cannot_build(scratch_tmp_root, monkeypatch, capsys, planned):
    # change plan B11: a plan on a copy of the real Factory whose copy disappears before run refuses with exit 3 and the identity error, not a traceback, and writes no identity.json
    effective = Path(planned["plan"][pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]["factory_root_effective"])
    copy = scratch_tmp_root / "factory_copy"
    shutil.copytree(effective, copy, symlinks=True)
    monkeypatch.setenv("R2P_FACTORY_ROOT", copy.as_posix())
    root, plan = _plan_under(scratch_tmp_root / "runs", monkeypatch, capsys)
    assert plan[pairs.BASE_KEY][pairs.DRY_VALIDATION_KEY]["factory_root_effective"] == copy.as_posix()
    # copytree keeps the read-only folder modes of the published GitLab Factory alias, so we grant ourselves write on the copy before removing it
    for folder in (copy, *(path for path in copy.rglob("*") if path.is_dir() and not path.is_symlink())):
        folder.chmod(folder.stat().st_mode | stat.S_IWUSR)
    shutil.rmtree(copy)
    before = _tree_listing(root)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert "identity.json could not be built: FileNotFoundError" in out and copy.as_posix() in out
    assert not (root / cli.IDENTITY_FILE).exists() and _tree_listing(root) == before


def _refused_attempt(command: str, attempt: Path, capsys) -> str:
    """We run one --attempt subcommand that must refuse, require exit 3 with its one refusal line, and return its output."""
    rc = cli.main([command, "--attempt", attempt.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED, (command, out[-2000:])
    assert f"{command} refuses attempt={attempt}: " in out and "nothing was written" in out, (command, out[-2000:])
    return out


def test_attempt_commands_refuse_missing_moved_or_foreign_plan(scratch_tmp_root, monkeypatch, capsys, v1_arm_roots):
    # every --attempt command exits 3 with one named line, never a traceback, for an absent plan.json, a plan whose attempt_root points elsewhere and the real v1 proof plan of another schema version, and writes nothing
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    missing = scratch_tmp_root / "nowhere"
    for command in ATTEMPT_COMMANDS:
        assert f"FileNotFoundError: attempt root {missing} has no {cli.PLAN_FILE}" in _refused_attempt(command, missing, capsys)
    assert not missing.exists()
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    moved = scratch_tmp_root / "moved"
    root.rename(moved)
    before = _tree_listing(moved)
    for command in ATTEMPT_COMMANDS:
        assert f"ValueError: attempt root {moved} differs from plan attempt_root {root}" in _refused_attempt(command, moved, capsys)
    assert _tree_listing(moved) == before
    # a copy of the v1 proof plan.json, so a regression can never write into the proof attempt itself
    v1_plan_path = v1_arm_roots["rasterized"].parents[2] / cli.PLAN_FILE
    v1_plan = json.loads(v1_plan_path.read_text(encoding="utf-8"))
    foreign = scratch_tmp_root / "v1_plan_copy"
    foreign.mkdir()
    shutil.copyfile(v1_plan_path, foreign / cli.PLAN_FILE)
    before = _tree_listing(foreign)
    for command in ATTEMPT_COMMANDS:
        out = _refused_attempt(command, foreign, capsys)
        assert f"schema_version {v1_plan['schema_version']!r} differs from this harness {schema.SCHEMA_VERSION!r}" in out, out[-2000:]
    assert _tree_listing(foreign) == before


def test_receipt_refuses_a_job_identity_without_a_job_id(scratch_tmp_root, monkeypatch, capsys):
    # the job identity slurm.job_identity writes outside an allocation carries no job id, and receipt refuses it in one line with exit 3 instead of raising
    root, _plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    export.atomic_write_json(root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE, slurm.job_identity())
    capsys.readouterr()
    before = _tree_listing(root)
    out = _refused_attempt("receipt", root, capsys)
    assert f"{root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE} carries no job id under {cli.JOB_ID_KEYS}" in out
    assert _tree_listing(root) == before


def test_plan_snapshot_records_every_deferred_knob_at_its_reader_default(planned):
    # change plan section 8: plan.json records each knob; the ones read only by run, collect or the job script carry the default their reader applies, and only the base pass-through names stay raw
    snapshot = planned["plan"]["knob_snapshot"]
    assert set(snapshot) == set(cli.PLAN_KNOBS) and set(cli.deferred_knobs()) <= set(cli.PLAN_KNOBS)
    # the stream knobs shape no argv of a portless launch mode, so such a plan leaves them unread and run leaves them to the environment
    from r2p_harness import arms
    unread = set(base.BASE_READ_ENV) | (set() if snapshot["R2P_LAUNCH_MODE"] in arms.PORT_MODES else set(arms.STREAM_KNOBS))
    assert {name for name, value in snapshot.items() if value is None} <= unread, snapshot
    package = Path(cli.__file__).resolve().parent
    for name, module in DEFERRED_KNOB_READERS.items():
        defaults = set(re.findall(rf'knob_\w+\("{name}",\s*([^)]+?)\)', (package / module).read_text(encoding="utf-8")))
        assert len(defaults) == 1, (name, module, defaults)
        assert snapshot[name] == ast.literal_eval(defaults.pop()), (name, snapshot[name])
    script = JOB_SCRIPT.read_text(encoding="utf-8")
    for name in JOB_SCRIPT_KNOBS:
        defaults = set(re.findall(rf'{name}="\$\{{{name}:-([^}}]+)\}}"', script))
        assert len(defaults) == 1 and snapshot[name] == float(defaults.pop()), (name, snapshot[name], defaults)
    # the poll is read by base.poll_interval_s, so its job script default is held to base.POLL_DEFAULT_S as well as to the snapshot
    assert snapshot["R2P_POLL_S"] == base.POLL_DEFAULT_S, (snapshot["R2P_POLL_S"], base.POLL_DEFAULT_S)


def test_schema_keys_every_mode_table_by_mode():
    # README section 7 fixes mode in the key of the three tables that hold both modes, and the schema file must agree
    for table in cli.MODE_KEYED_TABLES:
        assert "mode" in schema.keys(table), (table, schema.keys(table))


def test_collect_and_receipt_refuse_a_never_run_attempt_in_one_line(planned, capsys):
    # change plan B11: collect and receipt on a planned attempt that never ran refuse in one line naming the absent file, and write no export
    root = planned["root"]
    assert cli.main(["collect", "--attempt", root.as_posix()]) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert f"collect refuses attempt={root}: {root / cli.IDENTITY_FILE} is absent" in out
    assert not any((root / "exports").iterdir())
    assert cli.main(["receipt", "--attempt", root.as_posix()]) == cli.EXIT_REFUSED
    assert f"receipt refuses attempt={root}: {root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE} is absent" in capsys.readouterr().out


def test_helpers_first_present_and_process_peak():
    # the key-candidate helper returns the first non-empty value, and the process peak lookup follows summarize_samples' per_process_peak_mib shape
    assert cli.first_present({"job_id": "", "slurm_job_id": "10038"}, cli.JOB_ID_KEYS) == "10038"
    assert cli.first_present({"job_id": "10138"}, cli.JOB_ID_KEYS) == "10138"
    assert cli.first_present({}, cli.JOB_ID_KEYS) is None
    assert cli.first_present(None, cli.JOB_ID_KEYS) is None
    summary = {"per_process_peak_mib": {"2643056": 4383}}
    assert cli.process_peak_mib(summary, 2643056) == 4383
    assert cli.process_peak_mib(summary, "2643056") == 4383
    assert cli.process_peak_mib(summary, 5) is None
    assert cli.process_peak_mib(None, 2643056) is None
    assert cli.process_peak_mib(summary, None) is None
    assert cli.process_peak_mib({"per_process_peak_mib": None}, 2643056) is None


def test_require_mode_key_accepts_the_schema_and_refuses_a_key_without_mode(monkeypatch):
    # the collect precheck returns the schema keys for every mode table, and names the schema file when a key lacks mode
    for table in cli.MODE_KEYED_TABLES:
        assert cli.require_mode_key(table) == schema.keys(table)
    monkeypatch.setattr(schema, "keys", lambda table: ["pair_id", "arm", "episode_id", "step"])
    with pytest.raises(ValueError, match=f"keys step_records by mode.*schemas/{schema.SCHEMA_PATH.name}"):
        cli.require_mode_key("step_records")


def test_replay_source_arm_knob(monkeypatch):
    # the replay source arm defaults to rasterized and refuses a label that is not an arm
    assert cli.replay_source_arm() == "rasterized"
    monkeypatch.setenv("R2P_REPLAY_SOURCE_ARM", "path_traced")
    assert cli.replay_source_arm() == "path_traced"
    monkeypatch.setenv("R2P_REPLAY_SOURCE_ARM", "realtime")
    with pytest.raises(ValueError, match="not an arm label"):
        cli.replay_source_arm()


def test_harness_repo_is_the_package_repository(monkeypatch):
    # identity describes the code that ran: the repository is three levels above the package and no environment variable moves it
    monkeypatch.setenv("R2P_HARNESS_REPO", "/elsewhere")
    assert cli.harness_repo() == SRC.parents[1]
    assert (cli.harness_repo() / "autonomous" / "src" / "r2p_harness" / "cli.py").is_file()


def test_arm_workers_knob(monkeypatch):
    # the knob defaults to one, accepts more, and refuses zero with configured against the minimum, for the caller to report
    assert cli.arm_workers_knob() == 1
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "3")
    assert cli.arm_workers_knob() == 3
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "0")
    with pytest.raises(ValueError, match="configured 0 workers, at least 1 required"):
        cli.arm_workers_knob()


def test_relative_path_helpers():
    # paths under the attempt root become relative, paths outside stay absolute, and published text loses the root prefix while the base root becomes its token
    root = ATTEMPT
    assert cli.relative_to_root(root / "job" / "probe.json", root) == "job/probe.json"
    assert cli.relative_to_root("/data/shared/assets/x.usd", root) == "/data/shared/assets/x.usd"
    base_path = (Path.home() / "clone" / "jwst_code").as_posix()
    text = f"no arm_receipt.json under {root}/pairs/abc/rasterized; root {root}; traceback {base_path}/launchers/run_autonomous.py"
    tokens = cli.public_path_tokens({"base_root": base_path})
    assert cli.public_value(text, root, tokens) == "no arm_receipt.json under pairs/abc/rasterized; root .; traceback ${R2P_BASE_ROOT}/launchers/run_autonomous.py"
    assert cli.public_value({"k": [text, 3]}, root, tokens)["k"][1] == 3


def test_tokenize_identity_paths():
    # the base root named in identity.json is replaced by its knob token while the Factory root, a team path, stays as written (change plan W10)
    base_path = (Path.home() / "clone" / "autonomous" / "src" / "jwst_code").as_posix()
    factory = "/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation"
    doc = {"base_root": base_path, "factory_root_effective": factory, "inputs": {}}
    tokens = cli.identity_path_tokens(doc)
    assert tokens == [(base_path, cli.BASE_ROOT_TOKEN)] and cli.BASE_ROOT_TOKEN == validate.BASE_ROOT_TOKEN
    assert cli.tokenize_path(f"{base_path}/interface/x.json", tokens) == "${R2P_BASE_ROOT}/interface/x.json"
    assert cli.tokenize_path(base_path, tokens) == "${R2P_BASE_ROOT}"
    assert cli.tokenize_path(f"{factory}/factory/replicator.py", tokens) == f"{factory}/factory/replicator.py"
    assert cli.identity_path_tokens({"base_root": "relative/path"}) == []
    names = [name for _, name in cli.public_path_tokens(doc)]
    assert names.index(cli.BASE_ROOT_TOKEN) < names.index(cli.HOME_TOKEN) and cli.HARNESS_REPO_TOKEN in names


def test_public_value_names_the_real_accounting_paths_by_token(v1_arm_roots):
    # the real sacct rows of job 10451 name the clone in WorkDir and the attempt root in SubmitLine; the published copy names the attempt relative and every other private root by token, and the stored rows stay as written
    v1_root = v1_arm_roots["rasterized"].parents[2]
    rows = json.loads((v1_root / cli.JOB_DIR / cli.SACCT_FILE).read_text(encoding="utf-8"))
    raw = json.dumps(rows)
    assert any(prefix in raw for prefix in PRIVATE_PREFIXES)
    tokens = cli.public_path_tokens({"base_root": "/nowhere/jwst_code"})
    published = cli.public_value(rows, v1_root, tokens)
    text = json.dumps(published)
    assert not any(prefix in text for prefix in PRIVATE_PREFIXES), text
    assert [row["State"] for row in published] == [row["State"] for row in rows] and json.dumps(rows) == raw
    assert published[0]["WorkDir"].startswith(("${HARNESS_REPO}", "${HOME}")) and published[0]["SubmitLine"].endswith(" .")
    elsewhere = cli.public_value(rows, ATTEMPT, tokens)
    assert f"${{{cli.SCRATCH_TOKEN}}}/" in elsewhere[0]["SubmitLine"]


def test_parse_max_rss_kib_units():
    # a bare sacct cell is bytes, a suffix names its unit, an empty cell is None and anything else is refused
    assert cli.parse_max_rss_kib(str(COMPLETED_JOB_MAX_RSS_BYTES)) == COMPLETED_JOB_MAX_RSS_KIB
    assert cli.parse_max_rss_kib(f"{COMPLETED_JOB_MAX_RSS_KIB}K") == COMPLETED_JOB_MAX_RSS_KIB
    assert cli.parse_max_rss_kib("2M") == 2048 and cli.parse_max_rss_kib("1.5G") == 1572864
    assert cli.parse_max_rss_kib("") is None and cli.parse_max_rss_kib(None) is None and cli.parse_max_rss_kib("  ") is None
    with pytest.raises(ValueError, match="not a number"):
        cli.parse_max_rss_kib("6290628KB")


def test_max_rss_from_real_sacct_steps():
    # the real accounting of job 10138 yields the step peak agent2.md section 5 records, and a job with no step rows yields None
    rows = _real_sacct_rows(COMPLETED_JOB_ID)
    kib, steps = cli.max_rss_kib_from_sacct(rows, COMPLETED_JOB_ID)
    assert steps == [COMPLETED_JOB_STEP] and kib == COMPLETED_JOB_MAX_RSS_KIB
    assert cli.max_rss_kib_from_sacct(rows, "1") == (None, [])
    assert cli.max_rss_kib_from_sacct(rows, None) == (None, [])
    assert cli.max_rss_kib_from_sacct([], COMPLETED_JOB_ID) == (None, [])


def test_identity_helpers_refuse_documents_without_the_identity_shape():
    # a document without the inputs block, without a list of hashed inputs, with an empty list or without the summary values is refused by name, and both summary placements are read
    with pytest.raises(ValueError, match="no inputs block"):
        cli.identity_rows_from({})
    with pytest.raises(ValueError, match="no inputs block"):
        cli.identity_summary({"inputs": {"summary": {}}})
    with pytest.raises(ValueError, match="holds no identity rows"):
        cli.identity_rows_from({"inputs": {"records": []}})
    with pytest.raises(ValueError, match="holds no identity rows"):
        cli.identity_rows_from({"inputs": {"items": []}})
    with pytest.raises(ValueError, match=r"lacks the summary values \['inspector_spec_sha256'"):
        cli.identity_summary({"inputs": {"records": [], "inspector_profile_sha256": "0a" * 32}})
    flat = {column: f"v_{column}" for column in cli.IDENTITY_SUMMARY_COLUMNS}
    assert cli.identity_summary({"inputs": {"items": [], **flat}}) == flat
    assert cli.identity_summary({"inputs": {"items": [], "summary": flat}}) == flat
    assert cli.IDENTITY_SUMMARY_COLUMNS == identity.SUMMARY_KEYS
    assert all(column in schema.columns("pair_manifest") for column in cli.IDENTITY_SUMMARY_COLUMNS)


def test_identity_rows_and_summary_from_the_planned_identity(planned):
    # the rows and the eight manifest columns come straight from the identity run builds for the planned attempt, with the base root tokenized and no private path left
    plan, root = planned["plan"], planned["root"]
    profile = cli.load_base_profile(root, plan)
    doc = cli.identity_document(plan, "", "livestream", planned["base_root"], profile, cli.harness_repo(), "")
    assert doc["pin_mismatches"] == [] and doc["base_tree_matches_plan"] is True
    rows = cli.identity_rows_from(doc)
    plain = identity.identity_records(doc["inputs"])
    assert [row["name"] for row in rows] == [row["name"] for row in plain]
    base_path = planned["base_root"].path.as_posix()
    for row, original in zip(rows, plain):
        if original["path"].startswith(base_path + "/") or original["path"] == base_path:
            assert row["path"].startswith("${R2P_BASE_ROOT}"), row["path"]
        assert not row["path"].startswith(PRIVATE_PREFIXES), row["path"]
    schema.validate_table("identity_records", rows)
    summary = cli.identity_summary(doc)
    assert summary == {column: doc["inputs"][column] for column in cli.IDENTITY_SUMMARY_COLUMNS}
    by_name = {row["name"]: row for row in rows}
    assert summary["factory_replicator_sha256"] == by_name[identity.RECORD_FACTORY_REPLICATOR]["sha256"]
    assert summary["inspector_spec_sha256"] == by_name[identity.RECORD_INSPECTOR_SPEC]["sha256"]
    assert "versions" in Path(summary["scene_resolved_version_path"]).parts


def test_collect_arm_tables_on_arranged_latest_run(latest_run_root, scratch_tmp_root, monkeypatch, capsys):
    # the real latest-code run arranged under the replay source arm yields null-mode rows for every step, replay rows at the captured steps only, both renderer labels per step, frame divergence rows and the launcher header of the plan mode
    monkeypatch.setenv("R2P_MAX_STEPS", R2_MAX_STEPS)
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    pair = plan["pairs"][0]
    source = next(arm for arm in pair["arms"] if arm["arm"] == "rasterized")
    other = next(arm for arm in pair["arms"] if arm["arm"] == "path_traced")
    _arrange_real_run(Path(source["arm_root"]), latest_run_root, source["run_id"])
    _arrange_real_run(Path(other["arm_root"]), latest_run_root, other["run_id"])
    built, run, launcher = cli.collect_arm_tables(root, plan, pair, source, plan["settings"], "rasterized")
    out = capsys.readouterr().out
    assert run["telemetry"] == Path(source["arm_root"]) / "run" / source["run_id"] / "metrics" / "telemetry.csv"
    assert len(run["step_dirs"]) == len(R2_CAPTURED_STEPS)
    assert "run_id detected" in out
    with open(run["telemetry"], newline="", encoding="utf-8") as fh:
        telemetry_header = next(csv.reader(fh))
    assert set(launcher) == {"step_records", "episode_records"} and launcher["step_records"].header == telemetry_header
    null_steps = [row for row in built["step_records"] if row["mode"] == "closed_loop_null"]
    replay_steps = [row for row in built["step_records"] if row["mode"] == "replay"]
    assert len(null_steps) == R2_TELEMETRY_ROWS
    assert sorted(int(row["step"]) for row in replay_steps) == [step for step in R2_CAPTURED_STEPS if step >= 1]
    assert {row["pair_id"] for row in built["step_records"]} == {pair["pair_id"]}
    assert [row["mode"] for row in built["episode_records"]] == ["closed_loop_null", "replay"]
    frames = built["frame_records"]
    assert len(frames) == 2 * len(R2_CAPTURED_STEPS) * 2
    for mode in ("closed_loop_null", "replay"):
        subset = [row for row in frames if row["mode"] == mode]
        assert sorted({row["control_step"] for row in subset}) == list(R2_CAPTURED_STEPS)
        assert {row["renderer_label"] for row in subset} == set(pairs.ARMS)
    for row in frames:
        assert not Path(row["image_path"]).is_absolute()
        assert row["image_path"].startswith(f"pairs/{pair['pair_id']}/rasterized/run/{source['run_id']}/group2_capture/episode_")
        assert (root / row["image_path"]).is_file()
    divergence_rows = built["frame_divergence"]
    assert [row["control_step"] for row in divergence_rows] == list(R2_CAPTURED_STEPS)
    assert all(row["identical_digest"] == "false" and row["mean_abs_pixel_diff"] > 0.0 for row in divergence_rows)
    for name in ("step_records", "episode_records"):
        schema.validate_table(name, built[name], passthrough=launcher[name].header)
    built_other, _, launcher_other = cli.collect_arm_tables(root, plan, pair, other, plan["settings"], "rasterized")
    assert {row["mode"] for row in built_other["step_records"]} == {"closed_loop_null"}
    assert len(built_other["frame_records"]) == 2 * len(R2_CAPTURED_STEPS) and built_other["frame_divergence"] == []
    assert launcher_other["step_records"].header_sha256 == launcher["step_records"].header_sha256
    assert cli.attempt_header("step_records", {("p", "a"): launcher["step_records"], ("p", "b"): launcher_other["step_records"]}, None) == telemetry_header
    schema.validate_table("frame_records", built["frame_records"] + built_other["frame_records"])


def test_attempt_header_falls_back_to_the_probed_recorder_and_refuses_two_headers(planned, v1_arm_roots, probe_arm_roots):
    # with no accepted arm the table carries the base's own recorder columns; two arms with different launcher headers have no attempt header
    profile = cli.load_base_profile(planned["root"], planned["plan"])
    expected = profile[cli.PROFILE_RECORDER_SECTION][cli.PROFILE_HEADER_KEYS["step_records"]]
    assert cli.attempt_header("step_records", {}, profile) == expected
    tables = {}
    for name, arm_root in (("v1", v1_arm_roots["rasterized"]), ("v11", probe_arm_roots["livestream"])):
        run = records.find_run_dir(arm_root)
        tables[(name, "rasterized")] = records.step_records(arm_root.parent.name, "rasterized", "closed_loop_null", run)
    assert len({table.header_sha256 for table in tables.values()}) == 2
    assert cli.attempt_header("step_records", tables, profile) is None


def test_pair_divergence_row_null_control_on_real_same_configuration_runs(old_group1_run_roots, capsys):
    # the two older same-configuration group1 runs are byte-identical after the header, so the row reports no divergence at tolerance 0 over every telemetry row
    path_a, path_b = (root / "metrics" / "telemetry.csv" for root in old_group1_run_roots)
    rows_a, rows_b = records.read_csv_rows(path_a), records.read_csv_rows(path_b)
    assert rows_a and len(rows_a) == len(rows_b)
    pair_id = streams.pair_id(streams.digest16("x"), "scripted", 0)
    row = cli.pair_divergence_row(pair_id, "closed_loop_null", path_a, path_b, 0.0)
    assert list(row) == schema.columns("divergence")
    assert row["divergence_detected"] == "false" and row["first_divergence_step"] == "" and row["explanation"] == "none"
    assert row["telemetry_sha256_a"] == row["telemetry_sha256_b"]
    assert row["steps_compared"] == len(rows_a) and row["differing_column_count"] == 0
    assert "sha_equal=True" in capsys.readouterr().out


def test_pair_divergence_row_detects_real_different_scene_runs(old_group1_run_roots, simple_nocapture_run_root):
    # the simple-scene run against a group1 run diverges from the first row, and the explanation names observation fields
    path_a = simple_nocapture_run_root / "metrics" / "telemetry.csv"
    path_b = old_group1_run_roots[1] / "metrics" / "telemetry.csv"
    pair_id = streams.pair_id(streams.digest16("y"), "scripted", 1)
    row = cli.pair_divergence_row(pair_id, "closed_loop_null", path_a, path_b, 0.0)
    assert row["divergence_detected"] == "true" and row["first_divergence_step"] == 1
    assert row["telemetry_sha256_a"] != row["telemetry_sha256_b"]
    assert row["differing_column_count"] > 0 and "observation fields" in row["explanation"]
    assert row["differing_columns_at_first"]


def test_build_run_receipt_with_real_sampler(gpu_sampler_txt, planned, monkeypatch):
    # the receipt summarizes the real sampler file under its README name, marks every arm without a receipt as not accepted with relative paths only, republishes the planned base by token and validates as a run_receipt document
    from r2p_harness import arms
    root, plan = planned["root"], planned["plan"]
    sampler = root / "job" / cli.SAMPLER_FILE
    shutil.copyfile(gpu_sampler_txt, sampler)
    try:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        job_identity = slurm.job_identity()
        doc = {"base_root": plan[pairs.BASE_KEY]["root"]}
        receipt = cli.build_run_receipt(root, plan, doc, job_identity, [], arms, slurm)
    finally:
        sampler.unlink()
    assert receipt["attempt_id"] == plan["attempt_id"] and receipt["job_identity"]["inside_job"] is False
    assert receipt["sampler_path"] == f"job/{cli.SAMPLER_FILE}" and receipt["probe_path"] is None and receipt["probe_samples_path"] is None
    assert receipt["gpu_summary"]["path"] == f"job/{cli.SAMPLER_FILE}"
    assert receipt["workers_requested"] is None and receipt["workers_effective"] == 0 and receipt["run_summary_path"] is None
    assert receipt["workers_code_path"] == cli.ARM_WORKERS_CODE_PATH and receipt["max_rss_source"].startswith("no sacct step row")
    # a never-run attempt holds no ECC snapshot, so the receipt names the missing job snapshots and counts no clean arm
    ecc = receipt["ecc"]
    assert ecc["arms_clean"] == 0 and ecc["arms_without_snapshots"] == [entry["run_id"] for entry in receipt["arms"]]
    assert len(ecc["problems"]) == len(ecc["job"]["problems"]) == 2 and all("so the run cannot claim clean memory" in problem for problem in ecc["problems"])
    assert [(entry["pair_id"], entry["arm"]) for entry in receipt["arms"]] == [(plan["pairs"][0]["pair_id"], arm) for arm in pairs.ARMS]
    for entry in receipt["arms"]:
        assert entry["accepted"] is False and entry["gpu_peak_process_mib"] is None and entry["wall_s"] is None and entry["lifecycle"] is None
        assert entry["max_rss_kib"] is None and entry["max_rss_steps"] == [] and entry["receipt_path"] is None
        assert entry["reasons"] == [f"no arm_receipt.json under pairs/{plan['pairs'][0]['pair_id']}/{entry['arm']}"]
    block = plan[pairs.BASE_KEY]
    assert receipt["base"]["root"] == "${R2P_BASE_ROOT}" and receipt["base"]["tree_sha256"] == block["tree_sha256"]
    assert receipt["base"][pairs.DRY_VALIDATION_KEY]["config_sha256"] == block[pairs.DRY_VALIDATION_KEY]["config_sha256"]
    text = json.dumps(receipt)
    assert root.as_posix() not in text and not any(prefix in text for prefix in PRIVATE_PREFIXES)
    expected_peaks = _sampler_process_peaks(gpu_sampler_txt)
    assert expected_peaks and receipt["gpu_summary"]["per_process_peak_mib"] == expected_peaks
    assert receipt["gpu_summary"]["sample_count"] == gpu_sampler_txt.read_text(encoding="utf-8").count(" %, ")
    schema.validate_document("run_receipt", receipt)
    assert cli.concurrent_arms_from_receipts(plan, arms, "1") == 0


def test_pair_manifest_row_from_the_real_v11_run(scratch_tmp_root, monkeypatch, capsys, base_root, probe_arm_roots):
    # one row joins the plan, its base block, the identity run builds, the real job 11103 status and manifest, the launcher header digests and the normalized-manifest digest, and reads not accepted without a receipt
    _require_in_tree(base_root)
    source = probe_arm_roots["livestream"]
    source_plan = json.loads((source.parents[2] / cli.PLAN_FILE).read_text(encoding="utf-8"))
    monkeypatch.setenv("R2P_MAX_STEPS", str(source_plan["settings"]["max_steps"]))
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    pair, arm = plan["pairs"][0], plan["pairs"][0]["arms"][0]
    assert pair["pair_id"] == source.parent.name
    doc = cli.identity_document(plan, "", "livestream", base_root, cli.load_base_profile(root, plan), cli.harness_repo(), "")
    run = records.find_run_dir(source)
    status = json.loads(Path(run["status"]).read_text(encoding="utf-8"))
    manifest = json.loads(Path(run["manifest"]).read_text(encoding="utf-8"))
    step = records.step_records(pair["pair_id"], arm["arm"], plan["mode"], run)
    episode = records.episode_records(pair["pair_id"], arm["arm"], plan["mode"], run)
    digests = {"telemetry_header_sha256": step.header_sha256, "episode_header_sha256": episode.header_sha256}
    conditions = validate.effective_conditions(source, base.output_map(run["metrics"]))["sha256"]
    row = cli.pair_manifest_row(plan, pair, arm, doc, None, status, manifest, {"job_id": "11103"}, None, digests, conditions)
    assert set(row) == set(schema.columns("pair_manifest"))
    schema.validate_table("pair_manifest", [row])
    block = plan[pairs.BASE_KEY]
    assert row["accepted"] is False and row["acceptance_reasons"] == f"no arm_receipt.json under pairs/{pair['pair_id']}/{arm['arm']}"
    assert row["base_root_source"] == base.SOURCE_IN_TREE and row["base_tree_sha256"] == block["tree_sha256"] and row["base_profile_digest"] == block["profile_digest"]
    for column in cli.MANIFEST_COLUMNS:
        assert row[column] == base.manifest_field(manifest, column, ""), column
    assert row["continuous"] is True and row["simulation_device"] == plan["settings"]["device"] and row["survey_mode"] == V11_FLOWN_SURVEY
    assert {key: row[key] for key in base.DIMENSION_KEYS} == base.DIMENSION_NEUTRAL
    # the probe arm flew the base default, so the row shows it beside the directional pin a version 1.2 plan records
    assert row[cli.SURVEY_PLANNED_COLUMN] == PINNED_SURVEY and {key: row[key] for key in base.CONDITION_KEYS} == {key: "" if value is None else value for key, value in base.CONDITION_NEUTRAL.items()}
    assert row["factory_root_effective"] == block[pairs.DRY_VALIDATION_KEY]["factory_root_effective"]
    assert row["telemetry_header_sha256"] == step.header_sha256 and len(step.header) > len(base.TELEMETRY_ROLES)
    assert row[cli.CONDITIONS_COLUMN] == conditions and row["lifecycle"] == "" and row["control_ownership"] == ""
    assert row["telemetry_schema"] == manifest["telemetry_schema"] and row["slurm_job_id"] == "11103"
    summary = cli.identity_summary(doc)
    assert all(row[column] == summary[column] for column in cli.IDENTITY_SUMMARY_COLUMNS)
    with pytest.raises(ValueError, match="no inputs block"):
        cli.pair_manifest_row(plan, pair, arm, {}, None, status, manifest, {}, None, digests, conditions)


class _WholeLinesSink:
    """We record every write a stream passes on and refuse one that does not end a line, which a pass-through stream fails on print's separate newline write."""

    def __init__(self):
        self.writes: list[str] = []

    def write(self, text: str) -> int:
        """We keep TEXT, requiring it to end a line."""
        assert text.endswith("\n"), f"a partial line reached the console: {text!r}"
        self.writes.append(text)
        return len(text)

    def flush(self) -> None:
        """We have nothing buffered."""


def test_receipt_of_the_resumed_reboot_attempt_lists_every_job_and_passes(v13_reboot_attempt):
    # after the reboot ended job 26524, two cancelled jobs, one job that flew the rest and one run with nothing left to fly, job/previous_jobs/ holds each earlier run's files; the receipt lists every run summary oldest first, takes its concurrency only from jobs that flew an arm still accepted, and every check passes
    root = v13_reboot_attempt
    summaries = cli.job_summaries(root)
    if len(summaries) < 2 or cli.flew_accepted_arms(summaries[-1]):
        pytest.skip(f"real artifact absent: {root} has not yet been resumed and run again with nothing to fly")
    folders = sorted(path.name for path in (root / cli.JOB_DIR / cli.PREVIOUS_JOBS_DIR).iterdir())
    assert any(name.startswith("26524_") for name in folders) and len(folders) >= len(summaries)
    plan = cli.load_attempt(root)
    receipt = _receipt_now(root, plan)
    assert [entry["slurm_job_id"] for entry in receipt["job_summaries"]] == [summary["slurm_job_id"] for summary in summaries]
    flying = [summary for summary in summaries if cli.flew_accepted_arms(summary)]
    assert flying and receipt["workers_effective"] == max(summary["workers_effective"] for summary in flying)
    assert receipt["kit_cache_isolation"] == summaries[-1].get("kit_cache_isolation")
    by_name = _verdicts_now(root)
    assert _failing(by_name) == {} and by_name["clean_memory"]["status"] == "pass"


def test_line_atomic_stream_passes_on_only_whole_lines_and_is_installed_for_concurrent_workers():
    # print writes its text and its newline separately; the stream holds each thread's text until its newline, so even with threads switching every microsecond every write reaching the console is whole lines, and _fly_workers installs it while two workers run
    import threading
    sink = _WholeLinesSink()
    stream = cli.LineAtomicStream(sink)
    lines = {name: [f"{name} line {index} " + "x" * 400 for index in range(400)] for name in ("worker0", "worker1")}

    def emit(name):
        """We print one worker's lines with flush, as the harness prints."""
        for line in lines[name]:
            print(line, file=stream, flush=True)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=emit, args=(name,)) for name in lines]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert sorted("".join(sink.writes).splitlines()) == sorted(line for group in lines.values() for line in group)
    seen = {}

    def worker(index):
        """We record which stream a concurrent worker prints to."""
        seen[index] = type(sys.stdout).__name__

    cli._fly_workers([0, 1], worker, threading.Event(), 0.1)
    assert seen == {0: "LineAtomicStream", 1: "LineAtomicStream"}


def test_plan_and_doctor_refuse_fewer_kit_cache_slots_than_workers_and_a_relative_root(scratch_tmp_root, tmp_path, monkeypatch, capsys):
    # two isolated workers need two Kit cache slots, and the slot root must be absolute; plan writes nothing and doctor fails run_knobs naming the configured value
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "1")
    assert "R2P_KIT_CACHE_SLOTS=1" in _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    _rc, report, _out = _doctor(tmp_path, capsys)
    run_knobs = _items(report)["run_knobs"]
    assert run_knobs["status"] == "fail" and "R2P_KIT_CACHE_SLOTS=1" in str(run_knobs["detected"])
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "8")
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", "kitcache")
    assert "relative path" in _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    monkeypatch.setenv("R2P_KIT_CACHE_ISOLATION", "0")
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "1")
    monkeypatch.delenv("R2P_KIT_CACHE_ROOT")
    _rc, report, _out = _doctor(tmp_path, capsys)
    assert _items(report)["run_knobs"]["status"] == "pass"


def test_capture_overlap_leaves_out_rejected_arms_without_frames(v13_interrupt_attempts, v13_concurrent_attempt, tmp_path):
    # the arms job 26444 interrupted were rejected; once their frames are unreadable they are left out of the overlap by name, and the accepted arms of job 26433 still count; with no stamped arm left the overlap is unknown
    import copy
    from r2p_harness import arms
    root = v13_interrupt_attempts["workers2"]
    plan = copy.deepcopy(cli.load_attempt(root))
    job_id = json.loads((root / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))["slurm_job_id"]
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            source = Path(arm["arm_root"])
            receipt = arms.load_receipt(source)
            if receipt is None:
                continue
            assert receipt["accepted"] is False
            target = tmp_path / pair["pair_id"] / arm["arm"]
            metrics = source / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR
            shutil.copytree(metrics, target / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR, ignore=shutil.ignore_patterns("*.csv", "*.sqlite", "telemetry.jsonl"))
            shutil.copyfile(source / arms.RECEIPT_NAME, target / arms.RECEIPT_NAME)
            arm["arm_root"] = target.as_posix()
    for frames in tmp_path.rglob("frames.jsonl"):
        text = frames.read_text(encoding="utf-8")
        frames.write_text(text[: len(text) - len(text.splitlines()[-1]) // 2 - 1], encoding="utf-8")
    assert cli.concurrent_captures_from_frames(plan, arms, job_id) is None
    accepted = cli.load_attempt(v13_concurrent_attempt)
    accepted_job = json.loads((v13_concurrent_attempt / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))["slurm_job_id"]
    assert cli.concurrent_captures_from_frames(accepted, arms, accepted_job) == 2


def _verdicts_now(root: Path) -> dict:
    """We evaluate every check of a retained attempt with the code under test, without writing a report into it, so no verdict comes from a file older code wrote."""
    inputs = validate.AttemptInputs(root)
    return {name: getattr(validate, f"check_{name}")(inputs) for name in validate.CHECK_NAMES}


def _failing(by_name: dict) -> dict:
    """We keep the checks whose status is neither pass nor not_applicable, with their details, leaving out a matching_start whose arms' manifests compare equal and whose only problems are pair_manifest conditions cells an earlier normalization wrote."""
    failing = {name: result["details"] for name, result in by_name.items() if result["status"] not in (validate.STATUS_PASS, validate.STATUS_NOT_APPLICABLE)}
    details = failing.get("matching_start", "")
    problems = details.split(": ", 1)[1].split("; ") if ": " in details else []
    # exports collected before D-jwei-027 hold conditions cells hashed without the Kit cache base token; cli collect rewrites them
    if " manifest_keys_differing=0 " in details and problems and all(STALE_CELL_TEXT in problem for problem in problems):
        failing.pop("matching_start")
    return failing


def _receipt_now(root: Path, plan: dict) -> dict:
    """We build a retained attempt's run receipt with the code under test from its own identity, job identity and stored accounting rows, without writing it."""
    from r2p_harness import arms
    sacct = json.loads((root / cli.JOB_DIR / cli.SACCT_FILE).read_text(encoding="utf-8"))
    rows = sacct.get("rows", sacct) if isinstance(sacct, dict) else sacct
    return cli.build_run_receipt(root, plan, json.loads((root / cli.IDENTITY_FILE).read_text(encoding="utf-8")), json.loads((root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE).read_text(encoding="utf-8")), rows, arms, slurm)


def test_two_worker_attempt_of_job_26431_ran_its_arms_on_their_workers_with_clean_memory(v13_workers_attempt, capsys):
    # the first two-worker run placed each arm on its planned worker under the plan's sealed viz_kit mode, every ECC snapshot of the job and of both arms reads clean and the sampler heartbeats carry the counts; the receipts overlap while the capture windows do not, because the second Kit process waited for the first to exit, which workers_capturing records against workers_effective
    from r2p_harness import arms
    root = v13_workers_attempt
    plan = cli.load_attempt(root)
    summary = json.loads((root / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    job_id = summary["slurm_job_id"]
    assert plan["knob_snapshot"]["R2P_LAUNCH_MODE"] == DEFAULT_MODE and plan["knob_snapshot"][cli.ARM_WORKERS_KNOB] == summary["workers_requested"] == summary["workers_started"] == 2
    assignment = arms.worker_assignment(plan, 2)
    assert summary["worker_assignment"] == {str(index): run_ids for index, run_ids in assignment.items()}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            receipt = arms.load_receipt(Path(arm["arm_root"]))
            assert receipt["accepted"] is True and receipt["slurm_job_id"] == job_id and receipt["stream_ports"] is None
            assert arm["run_id"] in assignment[receipt["worker_index"]] and receipt["ecc"]["problems"] == [] and receipt["ecc"]["counts"]["clean"] is True
    assert summary["ecc"]["problems"] == [] and validate.ecc_attempt_problems(root, plan) == []
    assert cli.concurrent_arms_from_receipts(plan, arms, job_id) == summary["workers_effective"] == 2
    assert cli.concurrent_captures_from_frames(plan, arms, job_id) == 1
    samples = slurm.summarize_samples(root / cli.JOB_DIR / cli.SAMPLER_FILE)
    assert samples["ecc_heartbeat_rows"] == samples["stamp_count"] > 0 and samples["ecc_uncorrected_max"] == samples["ecc_uncorrected_first"] == 0
    by_name = _verdicts_now(root)
    assert _failing(by_name) == {} and by_name["clean_memory"]["status"] == "pass" and " problems=0" in by_name["clean_memory"]["details"]
    divergence = records.read_csv_rows(root / cli.EXPORTS_DIR / "divergence.csv")
    assert all(row["telemetry_sha256_a"] == row["telemetry_sha256_b"] for row in divergence)
    # run_summary.json of this run predates workers_capturing, so the receipt the code under test builds counts it from the arms' frames as it counts workers_effective
    assert "workers_capturing" not in summary
    receipt = _receipt_now(root, plan)
    assert receipt["workers_effective"] == 2 and receipt["workers_capturing"] == 1


def test_two_workers_of_job_26433_captured_at_once_and_pass_all_ten_checks(v13_concurrent_attempt):
    # the second two-worker run flew 2400 steps per arm with both arms capturing at once, so the capture windows overlap as the receipts do, every check the code under test evaluates passes, and the grant covers two arms at the R2P_ARM_PEAK_MIB default (job 26431's peak; this run sampled no per-arm peak)
    from r2p_harness import arms
    root = v13_concurrent_attempt
    plan = cli.load_attempt(root)
    summary = json.loads((root / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert plan["knob_snapshot"][cli.ARM_WORKERS_KNOB] == summary["workers_requested"] == 2 and summary["interrupted"] is None
    assert summary["workers_effective"] == summary["workers_capturing"] == cli.concurrent_captures_from_frames(plan, arms, summary["slurm_job_id"]) == 2
    receipt = _receipt_now(root, plan)
    assert receipt["workers_capturing"] == 2 and all(entry["accepted"] is True for entry in receipt["arms"])
    by_name = _verdicts_now(root)
    assert list(by_name) == list(validate.CHECK_NAMES) and _failing(by_name) == {}
    job = json.loads((root / cli.JOB_DIR / cli.JOB_IDENTITY_FILE).read_text(encoding="utf-8"))
    budget = arms.check_worker_budget(2, job["budget_mib"])
    assert budget["need_mib"] == 2 * arms.arm_peak_mib() and budget["need_mib"] <= job["budget_mib"]


def test_interrupted_two_worker_run_ends_both_launchers_with_rejecting_receipts(v13_interrupt_attempts):
    # SIGINT reached only the main thread of cli run, which set the stop event; each worker ended its own live launcher, wrote a rejecting receipt naming ArmInterrupted, and the run still wrote its end ECC snapshot and summary before exiting on the interrupt
    root = v13_interrupt_attempts["workers2"]
    summary = json.loads((root / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["interrupted"].startswith("KeyboardInterrupt") and summary["arms_failed"] == 2 and summary["arms_accepted"] == 0
    assert (root / cli.JOB_DIR / cli.ECC_END_FILE).is_file() and summary["ecc"]["problems"] == []
    plan = cli.load_attempt(root)
    from r2p_harness import arms
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            receipt = arms.load_receipt(Path(arm["arm_root"]))
            assert receipt["accepted"] is False and receipt["lifecycle"] == arms.LIFECYCLE_TERMINATED and receipt["terminated"] is True
            assert receipt["supervision_error"].startswith("ArmInterrupted: cli run was interrupted") and receipt["termination"]["signals"][0] == "SIGTERM"
            assert receipt["ecc"]["after"] is not None and receipt["ecc"]["problems"] == []
    # the operator captured this console by hand while sending SIGINT; an attempt without it skips by name
    console = root / "interrupt_probe" / "cli_run.log"
    if not console.is_file():
        pytest.skip(f"real artifact absent: {console}")
    log = console.read_text(encoding="utf-8")
    assert "run stopping workers=2" in log and log.count("arm abandoned ") == 2


def test_interrupted_one_worker_run_ends_its_launcher_and_starts_no_further_arm(v13_interrupt_attempts):
    # on the main-thread path KeyboardInterrupt ends the flying launcher through run_arm, the second arm never starts, and the summary counts the interrupted arm as failed
    root = v13_interrupt_attempts["workers1"]
    summary = json.loads((root / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["interrupted"].startswith("KeyboardInterrupt") and summary["workers_requested"] == 1 and summary["arms_failed"] == 1
    plan = cli.load_attempt(root)
    from r2p_harness import arms
    receipts = [arms.load_receipt(Path(arm["arm_root"])) for pair in plan["pairs"] for arm in pair["arms"]]
    flown = [receipt for receipt in receipts if receipt is not None]
    assert len(flown) == 1 and flown[0]["accepted"] is False and flown[0]["supervision_error"].startswith("KeyboardInterrupt") and flown[0]["lifecycle"] == arms.LIFECYCLE_TERMINATED


def test_capture_overlap_of_an_arm_cut_mid_append_is_unknown_not_a_crash(v13_workers_attempt, tmp_path):
    # an accepted arm whose frames.jsonl ends in a truncated line makes the overlap unknown rather than crashing, so cli run still writes its summary (a rejected arm is left out instead, as the next tests show)
    import copy
    from r2p_harness import arms
    plan = copy.deepcopy(cli.load_attempt(v13_workers_attempt))
    job_id = json.loads((v13_workers_attempt / cli.JOB_DIR / cli.RUN_SUMMARY_FILE).read_text(encoding="utf-8"))["slurm_job_id"]
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            source = Path(arm["arm_root"])
            target = tmp_path / pair["pair_id"] / arm["arm"]
            metrics = source / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR
            shutil.copytree(metrics, target / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR, ignore=shutil.ignore_patterns("*.csv", "*.sqlite", "telemetry.jsonl"))
            shutil.copyfile(source / arms.RECEIPT_NAME, target / arms.RECEIPT_NAME)
            arm["arm_root"] = target.as_posix()
    assert cli.concurrent_captures_from_frames(plan, arms, job_id) == 1
    frames = next(tmp_path.rglob("frames.jsonl"))
    text = frames.read_text(encoding="utf-8")
    frames.write_text(text[: len(text) - len(text.splitlines()[-1]) // 2 - 1], encoding="utf-8")
    assert cli.concurrent_captures_from_frames(plan, arms, job_id) is None


def test_plan_knobs_leave_the_stream_knobs_of_a_portless_plan_to_the_environment(scratch_tmp_root, monkeypatch, capsys):
    # a viz_kit plan made while a stream knob was set seals a value for it (the raw text, or the value an earlier reader in this process resolved), which shaped no argv, so a run whose environment sets another value is not refused and keeps its own value
    from r2p_harness import arms
    monkeypatch.setenv("R2P_STREAM_SIGNAL_PORT", PLAN_TIME_SIGNAL_PORT)
    _root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    sealed = plan["knob_snapshot"]["R2P_STREAM_SIGNAL_PORT"]
    assert plan["knob_snapshot"]["R2P_LAUNCH_MODE"] == DEFAULT_MODE and sealed is not None and str(sealed) != OTHER_SIGNAL_PORT
    monkeypatch.setenv("R2P_STREAM_SIGNAL_PORT", OTHER_SIGNAL_PORT)
    with arms.plan_knobs(plan) as adopted:
        assert adopted["R2P_STREAM_SIGNAL_PORT"]["planned"] is None and os.environ["R2P_STREAM_SIGNAL_PORT"] == OTHER_SIGNAL_PORT
        specs = [arms.launcher_argv(plan, plan["pairs"][0], arm, plan["settings"]) for arm in pairs.ARMS]
    assert all(spec["argv_sha256"] == spec["argv_sha256_planned"] for spec in specs)


def test_plan_refuses_workers_whose_serialized_wait_passes_the_stall_window(scratch_tmp_root, monkeypatch, capsys):
    # two workers sharing one Kit cache on G3-09 length arms would leave a waiting arm silent past the stall window if they serialize as in job 26431, so plan refuses with both values named; one worker plans
    monkeypatch.setenv("R2P_MAX_STEPS", LONG_ARM_STEPS)
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    monkeypatch.setenv("R2P_KIT_CACHE_ISOLATION", "0")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert f"plan refuses: ValueError: {cli.ARM_WORKERS_KNOB}=2 refused: in job 26431" in out and "against the configured stall window R2P_STALL_WINDOW_S=900.0" in out
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "1")
    _root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    assert plan["settings"]["max_steps"] == int(LONG_ARM_STEPS) and plan["knob_snapshot"]["R2P_ARM_WALL_S_PER_STEP"] == 0.236


def test_plan_accepts_long_concurrent_workers_with_isolated_kit_caches(scratch_tmp_root, monkeypatch, capsys):
    # with a Kit cache slot per worker (the default) the two-worker pairs of 2026-10-26 captured at once, so plan accepts two workers on G3-09 length arms and records the isolation
    monkeypatch.setenv("R2P_MAX_STEPS", LONG_ARM_STEPS)
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    _root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    assert plan["settings"]["max_steps"] == int(LONG_ARM_STEPS) and plan["knob_snapshot"][cli.ARM_WORKERS_KNOB] == 2
    assert plan["knob_snapshot"]["R2P_KIT_CACHE_ISOLATION"] is True


def test_worker_budget_holds_workers_to_the_grant_of_job_26431(v13_workers_attempt):
    # the 12-slice grant of job 26431 holds two arms at the measured peak and refuses four, naming detected against configured
    from r2p_harness import arms
    job = json.loads((v13_workers_attempt / cli.JOB_DIR / cli.JOB_IDENTITY_FILE).read_text(encoding="utf-8"))
    peaks = [entry["gpu_peak_process_mib"] for entry in json.loads((v13_workers_attempt / cli.EXPORTS_DIR / cli.RUN_RECEIPT_FILE).read_text(encoding="utf-8"))["arms"]]
    assert len(peaks) == 2 and arms.arm_peak_mib() == max(peaks)
    assert arms.check_worker_budget(2, job["budget_mib"])["need_mib"] == 2 * arms.arm_peak_mib()
    with pytest.raises(ValueError, match=rf"R2P_ARM_WORKERS=4 refused: 4 arms at {arms.arm_peak_mib()} MiB each \(R2P_ARM_PEAK_MIB\) need detected {4 * arms.arm_peak_mib()} MiB against the grant's configured budget_mib {job['budget_mib']}"):
        arms.check_worker_budget(4, job["budget_mib"])


def test_read_json_helpers(tmp_path, capsys):
    # a required JSON file that is absent fails loudly while an optional one prints that it is absent and returns None
    with pytest.raises(FileNotFoundError, match="required file missing"):
        cli.read_json(tmp_path / "absent.json")
    assert cli.read_json_if_present(tmp_path / "absent.json") is None
    assert "optional file absent" in capsys.readouterr().out
    assert cli.required_json(tmp_path / "absent.json", tmp_path, "collect", "why") is None
    assert "collect refuses" in capsys.readouterr().out
    (tmp_path / "d.json").write_text('{"k": 1}', encoding="utf-8")
    assert cli.read_json(tmp_path / "d.json") == {"k": 1}
    assert cli.count_csv_rows(_write_small_csv(tmp_path / "t.csv")) == 2
    assert cli.read_run_summary(tmp_path) is None


def _write_small_csv(path: Path) -> Path:
    """We write a two-row CSV for the row counter test."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows([["a", "b"], ["1", "2"], ["3", "4"]])
    return path


def test_provisional_only_accepts_pending_accounting_and_nothing_else():
    # a collect inside the job exits clean only when clean_headless_export is the single check left not_run
    pending = {"checks": [{"name": "null_control", "status": "pass"}, {"name": "truth_firewall", "status": "not_applicable"}, {"name": "clean_headless_export", "status": "not_run"}]}
    failing = {"checks": [{"name": "null_control", "status": "fail"}, {"name": "clean_headless_export", "status": "not_run"}]}
    other_not_run = {"checks": [{"name": "frame_pairing", "status": "not_run"}, {"name": "clean_headless_export", "status": "not_run"}]}
    assert cli.provisional_only(pending) is True
    assert cli.provisional_only(failing) is False
    assert cli.provisional_only(other_not_run) is False


def test_plan_asks_for_the_capture_wait_and_render_profile_through_config_set(scratch_tmp_root, monkeypatch, capsys, base_root):
    # the in-tree base offers capture.pt_wait and capture.render_profile at the frames and legacy pins; R2P_CONFIG_SET asks for converged and production_v1, the base's own validator resolves them, the digest moves and the identity's renderer digest names them, while production_v1 at another sample count is refused by the base
    _require_in_tree(base_root)
    monkeypatch.setenv("R2P_CONFIG_SET", 'capture.pt_wait="converged";capture.render_profile="production_v1"')
    root, plan = _plan_under(scratch_tmp_root / "capture_profile", monkeypatch, capsys)
    block = plan[pairs.BASE_KEY]
    assert block[pairs.DIMENSIONS_KEY]["non_neutral"] == ["capture_pt_wait", "capture_render_profile"] and plan["scenario_digest"] != V1_SCENARIO_DIGEST
    assert {key: block["dimension_defaults"][key]["value"] for key in base.RENDER_DIMENSION_KEYS} == {"capture_pt_wait": "frames", "capture_render_profile": "legacy"}
    assert {key: block[pairs.DRY_VALIDATION_KEY][pairs.DIMENSIONS_KEY][key] for key in base.RENDER_DIMENSION_KEYS} == {"capture_pt_wait": "converged", "capture_render_profile": "production_v1"}
    document = cli.identity_document(plan, "", "livestream", base_root, cli.load_base_profile(root, plan), cli.harness_repo(), "")
    renderer = document["renderer_settings"]
    assert renderer["settings"]["capture_render_profile"]["value"] == "production_v1" and renderer["settings"]["capture_pt_wait"]["value"] == "converged"
    assert all(entry["planned"] for entry in renderer["capture_dimensions"].values())
    # production_v1's own switches replace the Factory denoiser, and the published exposure record it reads is an input held to the manifest digest the base pins
    assert renderer["settings"]["pt_denoiser"]["value"] is True and renderer["superseded"]["pt_denoiser"]["value"] is False
    assert renderer["settings"]["pt_firefly_filter"]["value"] is False and renderer["settings"]["auto_exposure"]["value"] is False
    records = {record["name"]: record for record in document["inputs"]["records"]}
    manifest, exposure = records[identity.RECORD_RENDER_EXPOSURE_MANIFEST], records[identity.RECORD_RENDER_EXPOSURE]
    assert manifest["matches_expected"] is True and manifest["sha256"] == renderer["settings"]["exposure_manifest_sha256"]["value"]
    assert exposure["matches_expected"] is True and exposure["path"].endswith("/lighting_exposure_v1.json") and "row lighting_exposure_v1.json" in exposure["source"]
    assert not [line for line in document["pin_mismatches"] if "render_profile" in line]
    monkeypatch.setenv("R2P_PT_SPP", "64")
    out = _refused_plan(scratch_tmp_root, monkeypatch, capsys)
    assert "plan refuses item=dry_validation" in out and "128 samples per pixel" in out


def test_plan_refuses_a_flown_seed_and_records_the_floor_and_the_registry(scratch_tmp_root, monkeypatch, capsys, base_root):
    # D-jwei-076 and D-jwei-083 through the command line: a default plan records neither guard knob; a registry made by cli seed-registry from that attempt once a real receipt marks its pair flown refuses the same scenario with nothing written; a raised floor clears it, and the plan keeps a byte copy of the registry and both knobs in its snapshot
    receipts = sorted(Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7").glob(f"pairs/*/{pairs.ARMS[0]}/{arms.RECEIPT_NAME}"))
    if not receipts:
        pytest.skip("no real arm receipt of the v3 ladder attempt; set R2P_TEST_GATE_LADDER_ATTEMPT")
    first_root, first = _plan_under(scratch_tmp_root / "development", monkeypatch, capsys)
    assert set(first["knob_snapshot"]) == set(cli.PLAN_KNOBS) and not pairs.seed_guarded(first)
    flown = first["pairs"][0]
    shutil.copy2(receipts[0], Path(flown["arms"][0]["arm_root"]) / arms.RECEIPT_NAME)
    registry = scratch_tmp_root / "registry" / "flown_seeds.csv"
    rc = cli.main(["seed-registry", "--scan", (scratch_tmp_root / "development").as_posix(), "--out", registry.as_posix()])
    assert rc == cli.EXIT_OK, capsys.readouterr().out[-2000:]
    capsys.readouterr()
    monkeypatch.setenv(seed_registry.KNOB, registry.as_posix())
    held_out = scratch_tmp_root / "held_out"
    monkeypatch.setenv("R2P_RUN_ROOT", held_out.as_posix())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED, out[-2000:]
    assert f"seed {flown['launcher_seed']} at pair {flown['pair_id']} stream initial_conditions" in out and not held_out.exists()
    held_out_min = 1073741824
    monkeypatch.setenv("R2P_SEED_MIN", str(held_out_min))
    root, plan = _plan_under(held_out, monkeypatch, capsys)
    assert plan[pairs.SEED_MIN_KEY] == held_out_min and plan["pairs"][0]["launcher_seed"] >= held_out_min
    assert (root / seed_registry.COPY_FILE).read_bytes() == registry.read_bytes()
    assert plan[pairs.SEED_EXCLUSION_KEY]["sha256"] == export.sha256_file(registry)
    assert set(plan["knob_snapshot"]) == set(cli.PLAN_KNOBS) | set(cli.SEED_GUARD_KNOBS)
    assert plan["knob_snapshot"]["R2P_SEED_MIN"] == held_out_min and plan["knob_snapshot"][seed_registry.KNOB] == registry.as_posix()
    assert first_root.parent != root.parent


def test_plan_refuses_a_registry_changed_before_its_copy_and_removes_a_partial_root(scratch_tmp_root, monkeypatch, capsys, base_root):
    # a registry rewritten after build_plan checked it refuses with exit 3 before the attempt root exists; a refusal raised after the root was created removes that partial root and exits 3 instead of a traceback and folders without plan.json
    receipts = sorted(Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7").glob(f"pairs/*/{pairs.ARMS[0]}/{arms.RECEIPT_NAME}"))
    if not receipts:
        pytest.skip("no real arm receipt of the v3 ladder attempt; set R2P_TEST_GATE_LADDER_ATTEMPT")
    _first_root, first = _plan_under(scratch_tmp_root / "development", monkeypatch, capsys)
    shutil.copy2(receipts[0], Path(first["pairs"][0]["arms"][0]["arm_root"]) / arms.RECEIPT_NAME)
    registry = scratch_tmp_root / "registry" / "flown_seeds.csv"
    assert cli.main(["seed-registry", "--scan", (scratch_tmp_root / "development").as_posix(), "--out", registry.as_posix()]) == cli.EXIT_OK
    capsys.readouterr()
    original = registry.read_bytes()
    monkeypatch.setenv(seed_registry.KNOB, registry.as_posix())
    monkeypatch.setenv("R2P_SEED_MIN", "1073741824")
    held_out = scratch_tmp_root / "held_out"
    held_out.mkdir()
    checked = seed_registry.exclusion_block

    def checked_then_rewritten(*args, **kwargs):
        block = checked(*args, **kwargs)
        registry.write_bytes(original + b"7,pytest,,initial_conditions,,,,\n")
        return block

    monkeypatch.setattr(seed_registry, "exclusion_block", checked_then_rewritten)
    out = _refused_plan(held_out, monkeypatch, capsys)
    assert f"the seed registry {registry} hashes to {export.sha256_file(registry)} now" in out and "the plan was checked on; plan again" in out
    monkeypatch.setattr(seed_registry, "exclusion_block", checked)
    registry.write_bytes(original)

    def copy_refused(block, plan_dir, staged=None):
        raise OSError(f"pytest: copy into {plan_dir} refused after the attempt root was created")

    monkeypatch.setattr(seed_registry, "write_copy", copy_refused)
    monkeypatch.setenv("R2P_RUN_ROOT", held_out.as_posix())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "1"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED, out[-3000:]
    assert "copy into" in out and "this plan created was removed (exists_now=False)" in out
    assert list(held_out.iterdir()) == []
