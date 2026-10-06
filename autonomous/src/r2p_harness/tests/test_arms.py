"""We test argv construction, path derivation, plan fidelity, liveness probing and output verification of one arm against the real probe runs on disk, launching no Kit."""

from __future__ import annotations

import copy
import getpass
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from r2p_harness import arms, pairs, slurm

SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED",
]
LAUNCH_KNOBS = [
    "R2P_BASE_ROOT", "R2P_ISAACLAB_ROOT", "R2P_FACTORY_ROOT", "R2P_LAUNCH_MODE", "R2P_STREAM_PUBLIC_IP",
    "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "KIT_PORTABLE_ROOT",
    "R2P_SKIP_COMPLETED", "R2P_POLL_S", "R2P_STALL_WINDOW_S", slurm.KILL_GRACE_KNOB,
]
# README section 2 resolves the base root from R2P_BASE_ROOT, then INSPECTION_ROOT, then the team default clone path; the latest checkout the fact reports read is the last candidate, so the tests exercise a real launcher wherever one exists
_ENV_AT_IMPORT = dict(os.environ)
BASE_ROOT_CANDIDATES = [
    Path(value).expanduser() for value in (_ENV_AT_IMPORT.get("R2P_BASE_ROOT"), _ENV_AT_IMPORT.get("INSPECTION_ROOT")) if value
] + [Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code"]
ISAACLAB_PYTHON = Path("/data/shared/env/IsaacLab/env_isaaclab/bin/python")
# a scratch-shaped attempt root that build_plan accepts; argv construction creates nothing under it
ATTEMPT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness") / "r2p_20261004T000000Z_cafef00d"
# the older-snapshot run nests its metrics under the launcher-minted run id (agent4.md, question set 1, section 4)
HEADLESS_METRICS = Path("metrics") / "20261004T034413Z_f9718a7d" / "metrics"
TEST_STREAM_IP = "100.100.100.100"
FLAG = re.compile(r"^--[A-Za-z]")
PASSTHROUGH_KIT_ROOT = "/data/scratch/nobody/kit_cache_for_test"
ALTERED_SEED = 12345


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every scenario and launch knob so each test starts from the documented defaults."""
    for name in SCENARIO_KNOBS + LAUNCH_KNOBS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def base_root(monkeypatch) -> Path:
    """We point R2P_BASE_ROOT at the first candidate holding the real launcher module and skip, naming every candidate, when none does or the Isaac Lab interpreter is absent."""
    launcher_rel = Path(*arms.LAUNCHER_MODULE.split(".")).with_suffix(".py")
    found = next((root for root in BASE_ROOT_CANDIDATES if (root / launcher_rel).is_file()), None)
    if found is None:
        pytest.skip(f"real base code absent: no {launcher_rel} under any of {[c.as_posix() for c in BASE_ROOT_CANDIDATES]}")
    if not ISAACLAB_PYTHON.is_file():
        pytest.skip(f"Isaac Lab interpreter absent: {ISAACLAB_PYTHON}")
    monkeypatch.setenv("R2P_BASE_ROOT", found.as_posix())
    return found


@pytest.fixture
def no_subprocess(monkeypatch):
    """We make any subprocess call from arms fail the test, so a configured public IP must bypass the interface lookup."""
    def refuse(*args, **kwargs):
        """We fail the test on the first subprocess call."""
        raise AssertionError(f"arms ran a subprocess while building argv: {args[0] if args else kwargs}")
    monkeypatch.setattr(arms.subprocess, "run", refuse)


def _plan() -> dict:
    """We build a one-pair scripted plan under the scratch-shaped attempt root."""
    return pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})


def _flags(argv: list[str]) -> dict[str, list[str]]:
    """We group argv after the module name into flag -> values, treating a token as a flag only when it looks like a launcher option."""
    parsed: dict[str, list[str]] = {}
    current = None
    for token in argv[5:]:
        if FLAG.match(token):
            current = token
            parsed.setdefault(current, [])
        elif current is not None:
            parsed[current].append(token)
    return parsed


def _arrange(tmp_path: Path, plan: dict, arm: str = "rasterized") -> tuple[Path, str]:
    """We mirror pairs/<pair_id>/<arm> under tmp_path, the shape arm_run_id reads the run id from."""
    pair = plan["pairs"][0]
    arm_root = tmp_path / "pairs" / pair["pair_id"] / arm
    (arm_root / arms.RUN_DIR).mkdir(parents=True)
    return arm_root, f"{pair['pair_id']}_{arm}"


def test_launcher_argv_livestream_matches_template(base_root, no_subprocess, monkeypatch):
    # README section 2 and 4 plus the run-verified template: interpreter, mode flags, scenario flags, run id, paths, capture flags, cwd and env
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    monkeypatch.setenv("KIT_PORTABLE_ROOT", PASSTHROUGH_KIT_ROOT)
    plan = _plan()
    pair = plan["pairs"][0]
    spec = arms.launcher_argv(plan, pair, "rasterized", plan["settings"])
    argv = spec["argv"]
    assert argv[:5] == [ISAACLAB_PYTHON.as_posix(), "-u", "-B", "-m", "launchers.run_autonomous"]
    assert argv[5:11] == ["--livestream", "2", "--viz", "kit", "--device", "cuda:0"]
    flags = _flags(argv)
    kit = flags["--kit_args"]
    assert len(kit) == 1
    kit_parts = kit[0].split(" ")
    assert kit_parts == [
        f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={TEST_STREAM_IP}",
        "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
        "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
        "--/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=false",
        "--/app/window/width=1920",
        "--/app/window/height=1080",
        "--/app/renderer/resolution/width=1920",
        "--/app/renderer/resolution/height=1080",
    ]
    run_id = f"{pair['pair_id']}_rasterized"
    arm_root = ATTEMPT / "pairs" / pair["pair_id"] / "rasterized"
    assert flags["--scene-source"] == ["group1"]
    assert flags["--group1-scene-mode"] == ["jwst"]
    assert flags["--controller"] == ["scripted"]
    assert flags["--observation-source"] == ["truth"]
    assert flags["--episodes"] == ["1"]
    assert flags["--seed"] == [str(pair["seeds"]["initial_conditions"])] == [str(pair["launcher_seed"])]
    assert flags["--max-steps"] == ["2400"]
    assert flags["--abort-every"] == ["0"]
    assert flags["--abort-trigger-step"] == ["600"]
    assert flags["--display-speed"] == ["4"]
    assert flags["--gate-min-episodes"] == ["1"]
    assert flags["--run-id"] == [run_id]
    assert flags["--out-dir"] == [(arm_root / "run" / run_id / "metrics").as_posix()]
    assert flags["--group2-factory-root"] == ["/data/groups/benchmark/source/src/generation"]
    assert flags["--group2-capture-every"] == ["100"]
    assert flags["--group2-resolution"] == ["2464", "2056"]
    assert flags["--group2-pt-spp"] == ["128"]
    assert flags["--group2-save-mode"] == ["3"]
    assert flags["--group2-keep-episodes"] == ["5"]
    assert flags["--group2-storage-root"] == [(arm_root / "run" / run_id / "group2_capture").as_posix()]
    assert flags["--group2-retention-root"] == [(arm_root / "run").as_posix()]
    assert "--enable_cameras" not in flags and "--checkpoint" not in flags
    assert spec["cwd"] == base_root.as_posix()
    env = spec["env"]
    assert (env["OMNI_KIT_ACCEPT_EULA"], env["ACCEPT_EULA"], env["PRIVACY_CONSENT"]) == ("Y", "Y", "Y")
    assert env["PYTHONPATH"].split(":")[0] == base_root.as_posix()
    assert env["KIT_PORTABLE_ROOT"] == PASSTHROUGH_KIT_ROOT
    assert spec["env_subset"]["KIT_PORTABLE_ROOT"] == PASSTHROUGH_KIT_ROOT
    assert spec["launch_mode"] == "livestream" and spec["run_id"] == run_id and spec["seed"] == pair["launcher_seed"]
    assert spec["paths"]["retention_root"] == (arm_root / "run").as_posix()


def test_launcher_argv_other_modes_and_checkpoint(base_root, no_subprocess, monkeypatch):
    # viz_kit carries no livestream flags, headless_cameras carries only --enable_cameras, and a checkpoint knob adds --checkpoint
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    plan = _plan()
    pair = plan["pairs"][0]
    monkeypatch.setenv("R2P_LAUNCH_MODE", "viz_kit")
    flags = _flags(arms.launcher_argv(plan, pair, pair["arms"][1], plan["settings"])["argv"])
    assert flags["--viz"] == ["kit"] and flags["--device"] == ["cuda:0"]
    assert "--livestream" not in flags and "--kit_args" not in flags and "--enable_cameras" not in flags
    assert flags["--run-id"] == [f"{pair['pair_id']}_path_traced"]
    monkeypatch.setenv("R2P_LAUNCH_MODE", "headless_cameras")
    flags = _flags(arms.launcher_argv(plan, pair, "rasterized", plan["settings"])["argv"])
    assert "--enable_cameras" in flags and "--viz" not in flags and "--livestream" not in flags
    monkeypatch.setenv("R2P_LAUNCH_MODE", "webrtc")
    with pytest.raises(ValueError, match="R2P_LAUNCH_MODE"):
        arms.launcher_argv(plan, pair, "rasterized", plan["settings"])


def test_launcher_argv_refuses_foreign_pair_settings_and_arm(base_root, no_subprocess, monkeypatch):
    # the pair id derives from the plan settings, so a pair outside the plan, changed settings or an unknown arm are refused
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    plan = _plan()
    pair = plan["pairs"][0]
    changed = dict(plan["settings"], max_steps=plan["settings"]["max_steps"] + 1)
    with pytest.raises(ValueError, match="differ from the plan"):
        arms.launcher_argv(plan, pair, "rasterized", changed)
    foreign = dict(pair, pair_id="0000000000000000")
    with pytest.raises(ValueError, match="not in plan"):
        arms.launcher_argv(plan, foreign, "rasterized", plan["settings"])
    with pytest.raises(ValueError, match="has no arm"):
        arms.launcher_argv(plan, pair, "raytraced", plan["settings"])
    with pytest.raises(ValueError, match="settings lack"):
        arms.launcher_argv(plan, pair, "rasterized", {"episodes": 1})


def test_launcher_argv_refuses_altered_pair_and_rederives_seeds(no_subprocess):
    # a pair whose seeds, launcher seed or arm root were edited after planning is refused before any path or interpreter is resolved, and a plan whose own entry was edited fails the seed re-derivation
    plan = _plan()
    pair = plan["pairs"][0]
    reseeded = copy.deepcopy(pair)
    reseeded["seeds"]["initial_conditions"] = ALTERED_SEED
    reseeded["launcher_seed"] = ALTERED_SEED
    with pytest.raises(ValueError, match="differs from the plan entry on \\['launcher_seed', 'seeds'\\]"):
        arms.launcher_argv(plan, reseeded, "rasterized", plan["settings"])
    moved = copy.deepcopy(pair)
    moved["arms"][0]["arm_root"] = "/data/scratch/nobody/elsewhere"
    with pytest.raises(ValueError, match="differs from the plan entry on \\['arms'\\]"):
        arms.launcher_argv(plan, moved, "rasterized", plan["settings"])
    edited_plan = copy.deepcopy(plan)
    edited_plan["pairs"][0]["seeds"]["initial_conditions"] = ALTERED_SEED
    edited_plan["pairs"][0]["launcher_seed"] = ALTERED_SEED
    with pytest.raises(ValueError, match="records seeds .* but project_seed 50 derives"):
        arms.launcher_argv(edited_plan, edited_plan["pairs"][0], "rasterized", edited_plan["settings"])
    relabeled_plan = copy.deepcopy(plan)
    relabeled_plan["pairs"][0]["arms"][1]["run_id"] = "wrong_run_id"
    with pytest.raises(ValueError, match="records run_id 'wrong_run_id'"):
        arms.launcher_argv(relabeled_plan, relabeled_plan["pairs"][0], "rasterized", relabeled_plan["settings"])


def test_settings_refuse_more_episodes_than_kept(tmp_path):
    # group2_storage.py:243-280 keeps only keep_episodes archives, so launcher_argv and verify_arm both refuse episodes above keep_episodes with the detected values, while equal counts pass the settings check
    plan = _plan()
    pair = plan["pairs"][0]
    over = dict(plan["settings"], episodes=6, keep_episodes=5)
    with pytest.raises(ValueError, match="episodes=6 exceed keep_episodes=5"):
        arms.launcher_argv(plan, pair, "rasterized", over)
    arm_root, _run_id = _arrange(tmp_path, plan)
    with pytest.raises(ValueError, match="episodes=6 exceed keep_episodes=5"):
        arms.verify_arm(arm_root, over)
    equal = dict(plan["settings"], episodes=5, keep_episodes=5)
    verdict = arms.verify_arm(arm_root, equal)
    assert verdict["accepted"] is False
    assert verdict["counts"]["expected_episodes"] == 5 and verdict["counts"]["expected_frame_pairs"] == 5 * 24
    assert any("run directory missing" in reason for reason in verdict["reasons"])


def test_kill_grace_has_one_definition(monkeypatch):
    # the SIGTERM to SIGKILL grace is read through slurm.kill_grace_s by both modules, so the default literal lives in one place and arms carries no copy of it
    assert slurm.KILL_GRACE_KNOB == "R2P_KILL_GRACE_S" and slurm.kill_grace_s() == 60.0
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "5")
    assert slurm.kill_grace_s() == 5.0
    monkeypatch.setenv(slurm.KILL_GRACE_KNOB, "-1")
    with pytest.raises(ValueError, match="must be non-negative"):
        slurm.kill_grace_s()
    source = Path(arms.__file__).read_text(encoding="utf-8")
    assert slurm.KILL_GRACE_KNOB not in source and "knob_float(\"R2P_KILL_GRACE" not in source
    assert "slurm.kill_grace_s()" in source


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
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan)
    paths = arms.arm_paths(arm_root, run_id)
    proc = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        probe = arms._liveness_probe(proc, paths, time.time(), None, None)
        assert probe["alive"] is True and probe["pid"] == proc.pid
        assert [entry["pid"] for entry in probe["process_tree"]][0] == proc.pid
        assert probe["process_state"] in {"R", "S", "D"} and probe["tree_cpu_s"] >= 0
        assert probe["gpu"] is None and probe["tree_gpu_mib"] is None and probe["scheduler"] is None
        assert probe["log_bytes"] is None and probe["status_age_s"] is None and probe["newest_image_age_s"] is None
        signals = arms._terminate(proc, 5.0, plan["pairs"][0]["pair_id"], "rasterized")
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


def test_archived_steps_matches_real_run_and_defaults():
    # the R2 run archived steps 0, 100 and 200 for 300 steps at cadence 100 (agent0.md, question set 2, section 3.1)
    assert arms.archived_steps(300, 100, 3) == [0, 100, 200]
    assert len(arms.archived_steps(2400, 100, 3)) == 24
    assert arms.archived_steps(2400, 10, 3) == list(range(0, 2400, 100))
    assert arms.archived_steps(2400, 1, 1) == list(range(2400))
    assert arms.archived_steps(300, 100, 0) == []
    with pytest.raises(ValueError, match="save_mode"):
        arms.archived_steps(300, 100, 4)
    with pytest.raises(ValueError, match="max_steps"):
        arms.archived_steps(0, 100, 3)


def test_arm_paths_and_run_id(tmp_path):
    # README section 4 fixes every arm path from pairs/<pair_id>/<arm> and run_id = <pair_id>_<arm>
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan, "path_traced")
    assert arms.arm_run_id(arm_root) == run_id
    paths = arms.arm_paths(arm_root, run_id)
    assert paths["out_dir"] == arm_root / "run" / run_id / "metrics"
    assert paths["storage_root"] == arm_root / "run" / run_id / "group2_capture"
    assert paths["retention_root"] == arm_root / "run"
    assert paths["status_json"] == paths["out_dir"] / "status.json"
    assert paths["episodes_csv"] == paths["out_dir"] / "episodes.csv"
    assert paths["argv_json"].name == "launcher.argv.json" and paths["receipt"].name == "arm_receipt.json"
    with pytest.raises(ValueError, match="pairs/<pair_id>/<arm>"):
        arms.arm_run_id(tmp_path / "somewhere" / "rasterized")
    with pytest.raises(ValueError, match="pairs/<pair_id>/<arm>"):
        arms.arm_run_id(tmp_path / "pairs" / plan["pairs"][0]["pair_id"] / "raytraced")


def test_verify_arm_accepts_real_latest_run(tmp_path, latest_run_root, monkeypatch):
    # the latest-code run had 300 steps, 1 episode and 3 archived pairs at 2464x2056; at that step budget every condition of README section 2 holds
    monkeypatch.setenv("R2P_MAX_STEPS", "300")
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "100")
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan)
    (arm_root / "run" / run_id).symlink_to(latest_run_root, target_is_directory=True)
    verdict = arms.verify_arm(arm_root, plan["settings"])
    assert verdict["reasons"] == []
    assert verdict["accepted"] is True
    assert verdict["run_id"] == run_id
    counts = verdict["counts"]
    assert counts["status_state"] == "completed"
    assert counts["saved_rows"] == 300 and counts["expected_rows"] == 300
    assert counts["episode_rows"] == 1 and counts["expected_episodes"] == 1
    assert counts["frame_pairs"] == 3 and counts["expected_frame_pairs"] == 3
    assert counts["png_checked"] == 6
    assert counts["expected_resolution"] == [2464, 2056]
    assert len(verdict["paths"]["step_dirs"]) == 3
    assert verdict["paths"]["status_json"] == (arm_root / "run" / run_id / "metrics" / "status.json").as_posix()


def test_verify_arm_rejects_default_step_budget(tmp_path, latest_run_root):
    # at the documented 2400-step budget the same run is short on rows and pairs; detected values stay in the counts, never zeroed
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan)
    (arm_root / "run" / run_id).symlink_to(latest_run_root, target_is_directory=True)
    verdict = arms.verify_arm(arm_root, plan["settings"])
    assert verdict["accepted"] is False
    reasons = verdict["reasons"]
    assert any("saved_rows detected 300 expected 2400" in reason for reason in reasons)
    assert any("frame pairs detected 3 expected 24" in reason for reason in reasons)
    assert len(reasons) == 2
    assert verdict["counts"]["saved_rows"] == 300 and verdict["counts"]["frame_pairs"] == 3
    assert verdict["counts"]["png_checked"] == 6


def test_verify_arm_mode_layout_and_resolution(tmp_path, headless_run_root, monkeypatch):
    # the older-snapshot run archived under mode_3/ at 1920x1080; the walk finds its pairs and the resolution check reads the configured size
    monkeypatch.setenv("R2P_MAX_STEPS", "300")
    monkeypatch.setenv("R2P_CAPTURE_EVERY", "100")
    monkeypatch.setenv("R2P_RESOLUTION", "1920 1080")
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan)
    run_dir = arm_root / "run" / run_id
    run_dir.mkdir()
    (run_dir / "metrics").symlink_to(headless_run_root / HEADLESS_METRICS, target_is_directory=True)
    (run_dir / "group2_capture").symlink_to(headless_run_root / "group2_capture", target_is_directory=True)
    verdict = arms.verify_arm(arm_root, plan["settings"])
    assert verdict["reasons"] == [] and verdict["accepted"] is True
    assert verdict["counts"]["frame_pairs"] == 3 and verdict["counts"]["png_checked"] == 6
    assert all("/mode_3/" in path for path in verdict["paths"]["step_dirs"])
    monkeypatch.delenv("R2P_RESOLUTION")
    high = pairs.scenario_settings()
    verdict = arms.verify_arm(arm_root, high)
    assert verdict["accepted"] is False
    size_reasons = [reason for reason in verdict["reasons"] if "size detected 1920x1080 expected 2464x2056" in reason]
    assert len(size_reasons) == 6 and len(verdict["reasons"]) == 6
    assert verdict["counts"]["png_checked"] == 0


def test_verify_arm_missing_outputs_are_reasons_not_zeros(tmp_path):
    # an arm with no run directory fails every output condition and reports None, never a zero, for what it could not read
    plan = _plan()
    arm_root, _run_id = _arrange(tmp_path, plan)
    verdict = arms.verify_arm(arm_root, plan["settings"])
    assert verdict["accepted"] is False
    joined = "\n".join(verdict["reasons"])
    for fragment in ("run directory missing", "status.json missing", "episodes.csv missing", "capture storage root missing"):
        assert fragment in joined
    counts = verdict["counts"]
    assert counts["saved_rows"] is None and counts["episode_rows"] is None and counts["frame_pairs"] is None
    assert counts["png_checked"] is None and counts["status_state"] is None


def test_receipt_round_trip_and_required_keys(tmp_path):
    # the receipt carries every contract key, is written atomically and reads back unchanged; an absent receipt reads as None
    plan = _plan()
    arm_root, run_id = _arrange(tmp_path, plan)
    assert arms.load_receipt(arm_root) is None
    receipt = {
        "pair_id": plan["pairs"][0]["pair_id"], "arm": "rasterized", "run_id": run_id, "wall_s": 12.5, "exit_status": 0,
        "started_utc": "2026-10-04T00:00:00Z", "ended_utc": "2026-10-04T00:00:12Z", "accepted": False,
        "reasons": ["status.json missing"], "paths": {"arm_root": arm_root.as_posix()},
    }
    path = arms.write_receipt(arm_root, receipt)
    assert path == arm_root / "arm_receipt.json"
    assert json.loads(path.read_text(encoding="utf-8")) == receipt
    assert arms.load_receipt(arm_root) == receipt
    assert not list(arm_root.glob(".arm_receipt.json.*"))
    with pytest.raises(ValueError, match="required keys"):
        arms.write_receipt(arm_root, {"pair_id": "x"})


def test_write_argv_records_subset_not_full_environment(tmp_path, base_root, no_subprocess, monkeypatch):
    # launcher.argv.json records argv, cwd and the environment subset the harness set, never the whole inherited environment
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    plan = _plan()
    pair = plan["pairs"][0]
    spec = arms.launcher_argv(plan, pair, "rasterized", plan["settings"])
    arm_root, _run_id = _arrange(tmp_path, plan)
    path = arms.write_argv(arm_root, spec)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["argv"] == spec["argv"] and doc["cwd"] == spec["cwd"]
    assert set(doc["env_subset"]) == {"OMNI_KIT_ACCEPT_EULA", "ACCEPT_EULA", "PRIVACY_CONSENT", "PYTHONPATH"}
    assert "env" not in doc and "PATH" not in doc["env_subset"]
    assert doc["run_id"] == spec["run_id"] and doc["launch_mode"] == "livestream" and "written_utc" in doc


def test_run_arm_refuses_outside_slurm_job(base_root, no_subprocess, monkeypatch):
    # GPU access comes from the scheduler, so run_arm stops before creating anything or touching nvidia-smi when SLURM_JOB_ID is unset
    monkeypatch.setenv("R2P_STREAM_PUBLIC_IP", TEST_STREAM_IP)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    plan = _plan()
    pair = plan["pairs"][0]
    with pytest.raises(RuntimeError, match="SLURM_JOB_ID is unset"):
        arms.run_arm(plan, pair, "rasterized", plan["settings"])
    assert not ATTEMPT.exists()
