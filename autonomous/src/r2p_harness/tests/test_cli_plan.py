"""We test the plan subcommand's layout and final line, the run subcommand's refusals, and the collect and receipt helpers against real probe outputs and real accounting."""

from __future__ import annotations

import csv
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from r2p_harness import cli, identity, pairs, records, schema, slurm, streams

SRC = Path(__file__).resolve().parents[2]
# the base code follows the knob contract (README section 2): R2P_BASE_ROOT, else INSPECTION_ROOT, else the team clone path
BASE = cli.base_root_knob()
FACTORY = cli.factory_root_knob()
SCENARIO_KNOBS = [
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "JWST_PROJECT_SEED", "R2P_REPLAY_SOURCE_ARM", "R2P_DIVERGENCE_TOLERANCE",
    "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_LAUNCH_MODE", cli.ARM_WORKERS_KNOB,
]
ATTEMPT_ID = re.compile(r"^r2p_\d{8}T\d{6}Z_[0-9a-f]{8}$")
# a scratch-shaped attempt root that build_plan accepts without creating anything on disk
ATTEMPT = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/r2p_20261004T000000Z_deadbeef")
# the latest-code capture run: 300 telemetry rows, steps 0, 100 and 200 archived at 2464x2056 with 128 spp (agent0.md section 0, agent4.md section 1)
R2_MAX_STEPS = "300"
R2_CAPTURED_STEPS = (0, 100, 200)
R2_TELEMETRY_ROWS = 300
# agent2.md (scheduler) section 5: job 10138 completed with one step whose MaxRSS was 6290628K, and sacct --noconvert prints that cell as 6441603072 bytes
COMPLETED_JOB_ID = "10138"
COMPLETED_JOB_STEP = "10138.0"
COMPLETED_JOB_MAX_RSS_KIB = 6290628
COMPLETED_JOB_MAX_RSS_BYTES = 6441603072
needs_base = pytest.mark.skipif(not (BASE / identity.CAPTURE_MODULE).is_file(), reason=f"base code absent at {BASE}; set R2P_BASE_ROOT")
needs_factory = pytest.mark.skipif(not (FACTORY / identity.FACTORY_REPLICATOR).is_file(), reason=f"factory absent at {FACTORY}; set R2P_FACTORY_ROOT")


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


def _plan_under(scratch_root: Path, monkeypatch, capsys, pairs_count: int = 1) -> tuple[Path, dict]:
    """We plan one attempt under SCRATCH_ROOT through the CLI and return its root and loaded plan."""
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_root.as_posix())
    assert cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", str(pairs_count)]) == 0
    root = _attempt_root_line(capsys.readouterr().out)
    return root, cli.load_attempt(root)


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


def test_plan_creates_layout_under_run_root_knob(scratch_tmp_root, monkeypatch, capsys):
    # plan writes the attempt root under R2P_RUN_ROOT with job/, exports/, pairs/<pair_id>/<arm>/ and plan.json, and ends with ATTEMPT_ROOT=
    monkeypatch.setenv("R2P_RUN_ROOT", scratch_tmp_root.as_posix())
    rc = cli.main(["plan", "--scenario", "jwst_nominal", "--pairs", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    root = _attempt_root_line(out)
    assert root.parent == scratch_tmp_root
    assert ATTEMPT_ID.match(root.name), root.name
    assert (root / "plan.json").is_file()
    assert (root / "job").is_dir() and (root / "exports").is_dir()
    plan = pairs.load_plan(root / "plan.json")
    assert plan["scenario_id"] == "jwst_nominal" and len(plan["pairs"]) == 2
    assert plan["attempt_root"] == root.as_posix()
    assert set(plan["knob_snapshot"]) == set(cli.PLAN_KNOBS)
    assert cli.ARM_WORKERS_KNOB in plan["knob_snapshot"]
    assert plan["knob_snapshot"]["R2P_RUN_ROOT"] == scratch_tmp_root.as_posix()
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            assert Path(arm["arm_root"]).is_dir()
            assert Path(arm["arm_root"]) == root / "pairs" / pair["pair_id"] / arm["arm"]
    assert sorted(p.name for p in (root / "pairs").iterdir()) == sorted(p["pair_id"] for p in plan["pairs"])
    assert "plan done" in out and "plan start" in out


def test_plan_knob_snapshot_records_resolved_values(scratch_tmp_root, monkeypatch, capsys):
    # with no run-time knob set, the snapshot should still carry the documented defaults, not null
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    snapshot = plan["knob_snapshot"]
    assert snapshot["R2P_LAUNCH_MODE"] == "livestream"
    assert snapshot["R2P_SKIP_COMPLETED"] is not None and snapshot["R2P_STALL_WINDOW_S"] is not None


def test_plan_run_root_argument_overrides_knob(scratch_tmp_root, monkeypatch, capsys):
    # --run-root places the attempt under the given root even when R2P_RUN_ROOT names another one
    other = scratch_tmp_root / "knob_root"
    chosen = scratch_tmp_root / "arg_root"
    monkeypatch.setenv("R2P_RUN_ROOT", other.as_posix())
    rc = cli.main(["plan", "--scenario", "s1", "--pairs", "1", "--run-root", chosen.as_posix()])
    root = _attempt_root_line(capsys.readouterr().out)
    assert rc == 0 and root.parent == chosen and not other.exists()


def test_plan_refuses_forbidden_run_root_and_bad_policy(monkeypatch, capsys):
    # a run root under the shared tree is refused before anything is created, and an unknown policy is an argparse error
    monkeypatch.setenv("R2P_RUN_ROOT", "/data/shared/assets/r2p_never")
    with pytest.raises(ValueError, match="refuses"):
        cli.main(["plan", "--scenario", "s1", "--pairs", "1"])
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", "--scenario", "s1", "--pairs", "1", "--policy", "random"])
    assert exc.value.code == 2
    capsys.readouterr()


def test_plan_module_entry_point_prints_attempt_root(scratch_tmp_root):
    # python -m r2p_harness.cli plan works from the src directory and its last line is ATTEMPT_ROOT=
    env = dict(os.environ)
    for name in SCENARIO_KNOBS:
        env.pop(name, None)
    env["R2P_RUN_ROOT"] = scratch_tmp_root.as_posix()
    proc = subprocess.run([sys.executable, "-m", "r2p_harness.cli", "plan", "--scenario", "jwst_nominal", "--pairs", "1"], cwd=SRC, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    root = _attempt_root_line(proc.stdout)
    assert (root / "plan.json").is_file()
    assert json.loads((root / "plan.json").read_text(encoding="utf-8"))["attempt_root"] == root.as_posix()


def test_run_outside_slurm_exits_nonzero_with_reason(scratch_tmp_root, monkeypatch, capsys):
    # run refuses without SLURM_JOB_ID, prints the reason, writes nothing, and never imports the allocation-only modules
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert "SLURM_JOB_ID is unset" in out and "refuses" in out
    assert not (root / "identity.json").exists() and not (root / "job" / "job_identity.json").exists()
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before


def test_run_outside_slurm_via_module_entry_point(scratch_tmp_root):
    # the same refusal through python -m exits non-zero and the reason is on stdout
    env = dict(os.environ)
    for name in SCENARIO_KNOBS + ["SLURM_JOB_ID"]:
        env.pop(name, None)
    env["R2P_RUN_ROOT"] = scratch_tmp_root.as_posix()
    planned = subprocess.run([sys.executable, "-m", "r2p_harness.cli", "plan", "--scenario", "s1", "--pairs", "1"], cwd=SRC, env=env, capture_output=True, text=True, check=False)
    assert planned.returncode == 0, planned.stderr
    root = _attempt_root_line(planned.stdout)
    proc = subprocess.run([sys.executable, "-m", "r2p_harness.cli", "run", "--attempt", root.as_posix()], cwd=SRC, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == cli.EXIT_REFUSED, (proc.stdout, proc.stderr)
    assert "SLURM_JOB_ID is unset" in proc.stdout


def test_run_refuses_invalid_launch_mode_before_writing_identity(scratch_tmp_root, monkeypatch, capsys):
    # an invalid R2P_LAUNCH_MODE is refused once through arms.launch_mode before identity.json or any job file exists
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("R2P_LAUNCH_MODE", "headless")
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert "R2P_LAUNCH_MODE='headless' is not one of" in out and "run refuses" in out
    assert not (root / "identity.json").exists() and not (root / "job" / "job_identity.json").exists()
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before


def test_run_refuses_more_than_one_arm_worker_in_version_one(scratch_tmp_root, monkeypatch, capsys):
    # a worker count above one is refused with configured against supported and the named constraint, before any file is written
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "2")
    rc = cli.main(["run", "--attempt", root.as_posix()])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_REFUSED
    assert f"run refuses {cli.ARM_WORKERS_KNOB}=2: configured 2 workers, supported 1" in out
    assert "R2P_STREAM_SIGNAL_PORT" in out
    assert not (root / "identity.json").exists()


def test_arm_workers_knob(monkeypatch, capsys):
    # the knob defaults to one, refuses more with the constraint printed, and rejects zero loudly
    assert cli.arm_workers_knob() == 1
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "3")
    assert cli.arm_workers_knob() is None
    assert cli.ARM_WORKERS_CONSTRAINT in capsys.readouterr().out
    monkeypatch.setenv(cli.ARM_WORKERS_KNOB, "0")
    with pytest.raises(ValueError, match="must be at least 1"):
        cli.arm_workers_knob()


def test_attempt_commands_refuse_missing_or_moved_plan(scratch_tmp_root, monkeypatch, capsys):
    # every --attempt command needs a plan.json, and a plan whose attempt_root points elsewhere is refused
    with pytest.raises(FileNotFoundError, match="has no plan.json"):
        cli.main(["collect", "--attempt", (scratch_tmp_root / "nowhere").as_posix()])
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    moved = scratch_tmp_root / "moved"
    root.rename(moved)
    with pytest.raises(ValueError, match="differs from plan attempt_root"):
        cli.load_attempt(moved)


def test_schema_keys_every_mode_table_by_mode():
    # README section 7 fixes mode in the key of the three tables that hold both modes, and the schema file must agree
    for table in cli.MODE_KEYED_TABLES:
        assert "mode" in schema.keys(table), (table, schema.keys(table))


def test_collect_requires_identity_and_job_files(scratch_tmp_root, monkeypatch, capsys):
    # collect on a planned attempt that never ran stops on the missing identity.json, never writing an empty table
    root, _ = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    with pytest.raises(FileNotFoundError, match="identity.json"):
        cli.main(["collect", "--attempt", root.as_posix()])
    assert not any((root / "exports").iterdir())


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
    with pytest.raises(ValueError, match="keys step_records by mode"):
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


def test_relative_path_helpers():
    # paths under the attempt root become relative, paths outside stay absolute, and text loses the root prefix
    root = ATTEMPT
    assert cli.relative_to_root(root / "job" / "probe.json", root) == "job/probe.json"
    assert cli.relative_to_root("/data/shared/assets/x.usd", root) == "/data/shared/assets/x.usd"
    text = f"no arm_receipt.json under {root}/pairs/abc/rasterized; root {root}"
    assert cli.relativize_text(text, root) == "no arm_receipt.json under pairs/abc/rasterized; root ."


def test_tokenize_identity_paths():
    # a root named in identity.json is replaced by its knob token, the longest root first, and other paths are untouched
    doc = {"base_root": "/home/someone/jwst_inspect/autonomous/src/jwst_code", "factory_root": "/data/groups/benchmark/source/src/generation", "inputs": {}}
    tokens = cli.identity_path_tokens(doc)
    assert [name for _, name in tokens] == ["R2P_BASE_ROOT", "R2P_FACTORY_ROOT"]
    assert cli.tokenize_path("/home/someone/jwst_inspect/autonomous/src/jwst_code/interface/x.json", tokens) == "${R2P_BASE_ROOT}/interface/x.json"
    assert cli.tokenize_path("/data/groups/benchmark/source/src/generation/factory/replicator.py", tokens) == "${R2P_FACTORY_ROOT}/factory/replicator.py"
    assert cli.tokenize_path("/data/groups/benchmark/source/src/generation", tokens) == "${R2P_FACTORY_ROOT}"
    assert cli.tokenize_path("/data/shared/assets/jwst_inspect_scene_v1.usd", tokens) == "/data/shared/assets/jwst_inspect_scene_v1.usd"
    assert cli.identity_path_tokens({"base_root": "relative/path"}) == []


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


@needs_base
@needs_factory
def test_identity_rows_and_summary_from_real_identity():
    # the rows and the eight manifest columns come straight from identity.input_identity on the real base code and Factory, with every root path tokenized by its knob
    ident = identity.input_identity(BASE, FACTORY, {"scene_source": "group1", "group1_scene_mode": "jwst"})
    doc = {"inputs": ident, "base_root": BASE.as_posix(), "factory_root": FACTORY.as_posix()}
    rows = cli.identity_rows_from(doc)
    hashed = next(ident[key] for key in cli.IDENTITY_ROWS_KEYS if isinstance(ident.get(key), list))
    assert [row["name"] for row in rows] == [record["name"] for record in hashed]
    plain = identity.identity_records(ident)
    assert [{k: v for k, v in row.items() if k != "path"} for row in rows] == [{k: v for k, v in row.items() if k != "path"} for row in plain]
    for row, original in zip(rows, plain):
        if original["path"].startswith(BASE.as_posix() + "/"):
            assert row["path"] == "${R2P_BASE_ROOT}/" + original["path"][len(BASE.as_posix()) + 1:]
        elif original["path"].startswith(FACTORY.as_posix() + "/"):
            assert row["path"] == "${R2P_FACTORY_ROOT}/" + original["path"][len(FACTORY.as_posix()) + 1:]
        else:
            assert row["path"] == original["path"]
        assert not row["path"].startswith(f"/home/{getpass.getuser()}") and not row["path"].startswith(f"/data/scratch/{getpass.getuser()}")
    assert set(rows[0]) == set(schema.columns("identity_records"))
    schema.validate_table("identity_records", rows)
    summary = cli.identity_summary(doc)
    assert tuple(summary) == cli.IDENTITY_SUMMARY_COLUMNS
    source = ident if all(column in ident for column in cli.IDENTITY_SUMMARY_COLUMNS) else ident["summary"]
    assert summary == {column: source[column] for column in cli.IDENTITY_SUMMARY_COLUMNS}
    by_name = {row["name"]: row for row in rows}
    assert summary["factory_replicator_sha256"] == by_name[identity.RECORD_FACTORY_REPLICATOR]["sha256"]
    assert summary["factory_labels_sha256"] == by_name[identity.RECORD_FACTORY_LABELS]["sha256"]
    assert summary["inspector_spec_sha256"] == by_name[identity.RECORD_INSPECTOR_SPEC]["sha256"]
    assert "versions" in Path(summary["scene_resolved_version_path"]).parts


def test_collect_arm_tables_on_arranged_latest_run(latest_run_root, scratch_tmp_root, monkeypatch, capsys):
    # the real latest-code run arranged under the replay source arm yields null-mode rows for every step, replay rows at the captured steps only, both renderer labels per step and frame divergence rows
    monkeypatch.setenv("R2P_MAX_STEPS", R2_MAX_STEPS)
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    pair = plan["pairs"][0]
    source = next(arm for arm in pair["arms"] if arm["arm"] == "rasterized")
    other = next(arm for arm in pair["arms"] if arm["arm"] == "path_traced")
    _arrange_real_run(Path(source["arm_root"]), latest_run_root, source["run_id"])
    _arrange_real_run(Path(other["arm_root"]), latest_run_root, other["run_id"])
    built, run = cli.collect_arm_tables(root, plan, pair, source, plan["settings"], "rasterized")
    out = capsys.readouterr().out
    assert run["telemetry"] == Path(source["arm_root"]) / "run" / source["run_id"] / "metrics" / "telemetry.csv"
    assert len(run["step_dirs"]) == len(R2_CAPTURED_STEPS)
    assert "run_id detected" in out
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
    for name, rows in built.items():
        for row in rows:
            assert set(row) == set(schema.columns(name)), name
    built_other, _ = cli.collect_arm_tables(root, plan, pair, other, plan["settings"], "rasterized")
    assert {row["mode"] for row in built_other["step_records"]} == {"closed_loop_null"}
    assert len(built_other["frame_records"]) == 2 * len(R2_CAPTURED_STEPS) and built_other["frame_divergence"] == []
    for name in ("step_records", "episode_records", "frame_records"):
        schema.validate_table(name, built[name] + built_other[name])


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


def test_build_run_receipt_with_real_sampler(gpu_sampler_txt, scratch_tmp_root, monkeypatch, capsys):
    # the receipt summarizes the real sampler file under its README name, marks every arm without a receipt as not accepted with relative paths only, and validates as a run_receipt document
    from r2p_harness import arms
    root, plan = _plan_under(scratch_tmp_root, monkeypatch, capsys)
    assert cli.SAMPLER_FILE == "gpu_samples.csv"
    shutil.copyfile(gpu_sampler_txt, root / "job" / cli.SAMPLER_FILE)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    job_identity = slurm.job_identity()
    receipt = cli.build_run_receipt(root, plan, {}, job_identity, [], arms, slurm)
    assert receipt["attempt_id"] == plan["attempt_id"]
    assert receipt["job_identity"]["inside_job"] is False
    assert receipt["sampler_path"] == f"job/{cli.SAMPLER_FILE}" and receipt["probe_path"] is None and receipt["probe_samples_path"] is None
    assert receipt["gpu_summary"]["path"] == f"job/{cli.SAMPLER_FILE}"
    assert receipt["workers_requested"] is None and receipt["workers_effective"] == 0 and receipt["run_summary_path"] is None
    assert receipt["workers_constraint"] == cli.ARM_WORKERS_CONSTRAINT
    assert receipt["max_rss_source"].startswith("no sacct step row")
    assert [(entry["pair_id"], entry["arm"]) for entry in receipt["arms"]] == [(plan["pairs"][0]["pair_id"], arm) for arm in pairs.ARMS]
    for entry in receipt["arms"]:
        assert entry["accepted"] is False and entry["gpu_peak_process_mib"] is None and entry["wall_s"] is None
        assert entry["max_rss_kib"] is None and entry["max_rss_steps"] == [] and entry["receipt_path"] is None
        assert entry["reasons"] == [f"no arm_receipt.json under pairs/{plan['pairs'][0]['pair_id']}/{entry['arm']}"]
    assert root.as_posix() not in json.dumps(receipt)
    expected_peaks = _sampler_process_peaks(gpu_sampler_txt)
    assert expected_peaks and receipt["gpu_summary"]["per_process_peak_mib"] == expected_peaks
    assert receipt["gpu_summary"]["sample_count"] == gpu_sampler_txt.read_text(encoding="utf-8").count(" %, ")
    schema.validate_document("run_receipt", receipt)
    assert cli.process_peak_mib(receipt["gpu_summary"], next(iter(expected_peaks))) == max(expected_peaks.values())
    assert cli.concurrent_arms_from_receipts(plan, arms, "1") == 0


@needs_base
@needs_factory
def test_pair_manifest_row_from_real_run_files(latest_run_root):
    # one manifest row joins the plan, the real identity, the real status.json and manifest.json, and reads not accepted without a receipt
    plan = pairs.build_plan("jwst_nominal", 1, "scripted", ATTEMPT, {})
    pair, arm = plan["pairs"][0], plan["pairs"][0]["arms"][0]
    ident = identity.input_identity(BASE, FACTORY, plan["settings"])
    doc = {"inputs": ident, "base_identity": identity.git_identity(BASE), "harness_identity": identity.harness_identity(SRC.parents[1]), "launch_mode": "livestream", "renderer_settings_digest": "0" * 16}
    status = json.loads((latest_run_root / "metrics" / "status.json").read_text(encoding="utf-8"))
    manifest = json.loads((latest_run_root / "metrics" / "manifest.json").read_text(encoding="utf-8"))
    job_identity = {"job_id": "10038"}
    row = cli.pair_manifest_row(plan, pair, arm, doc, None, status, manifest, job_identity, None)
    assert set(row) == set(schema.columns("pair_manifest"))
    schema.validate_table("pair_manifest", [row])
    assert row["accepted"] is False and row["acceptance_reasons"] == f"no arm_receipt.json under pairs/{pair['pair_id']}/{arm['arm']}"
    assert ATTEMPT.as_posix() not in row["acceptance_reasons"]
    assert row["frame_pairs"] == "" and row["wall_s"] == "" and row["exit_status"] == ""
    assert row["status_state"] == status["state"] and row["saved_rows"] == status["saved_rows"]
    assert row["isaac_sim_version"] == manifest["runtime"]["isaac_sim_version"]
    assert row["isaac_lab_version"] == manifest["runtime"]["isaac_lab_version"]
    assert row["telemetry_schema"] == manifest["telemetry_schema"] and row["episode_schema"] == manifest["episode_schema"]
    assert row["slurm_job_id"] == "10038" and row["launch_mode"] == "livestream"
    harness_git = doc["harness_identity"] if "commit" in doc["harness_identity"] else doc["harness_identity"]["git"]
    assert row["base_code_commit"] == doc["base_identity"]["commit"] and row["harness_commit"] == harness_git["commit"]
    assert row["harness_dirty"] == harness_git["dirty"] and row["base_code_dirty"] == doc["base_identity"]["dirty"]
    summary = cli.identity_summary(doc)
    assert row["factory_replicator_sha256"] == summary["factory_replicator_sha256"] == identity.sha256_file(FACTORY / identity.FACTORY_REPLICATOR)
    assert row["scene_resolved_version_path"] == summary["scene_resolved_version_path"]
    assert all(row[column] == summary[column] for column in cli.IDENTITY_SUMMARY_COLUMNS)
    assert row["launcher_seed"] == pair["launcher_seed"] and row["seed_initial_conditions"] == pair["seeds"]["initial_conditions"]
    with_count = cli.pair_manifest_row(plan, pair, arm, doc, None, status, manifest, job_identity, 3)
    assert with_count["frame_pairs"] == 3
    with pytest.raises(ValueError, match="no inputs block"):
        cli.pair_manifest_row(plan, pair, arm, {}, None, status, manifest, job_identity, None)


def test_read_json_helpers(tmp_path, capsys):
    # a required JSON file that is absent fails loudly while an optional one prints that it is absent and returns None
    with pytest.raises(FileNotFoundError, match="required file missing"):
        cli.read_json(tmp_path / "absent.json")
    assert cli.read_json_if_present(tmp_path / "absent.json") is None
    assert "optional file absent" in capsys.readouterr().out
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
