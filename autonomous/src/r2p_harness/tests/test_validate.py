"""We test the acceptance checks against attempt roots arranged from real probe runs by symlink, with receipts from the real verifier, the real identity document, collect-shaped exports and real accounting rows, skipping when a real artifact is absent."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import os

import pytest

from r2p_harness import arms, cli, divergence, export, identity, pairs, records, schema, slurm, streams, validate

# README section 2 resolves the base code through identity.default_base_root (R2P_BASE_ROOT, INSPECTION_ROOT, team clone); the checkout the fact reports read is the last resort on this workstation
# README section 2 resolves the base root from R2P_BASE_ROOT, then INSPECTION_ROOT, then the team default clone path; tests skip when none holds the launcher
_BASE_CANDIDATES = [Path(v).expanduser() for v in (os.environ.get("R2P_BASE_ROOT"), os.environ.get("INSPECTION_ROOT")) if v] + [Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code"]
FACT_REPORT_BASE = next((c for c in _BASE_CANDIDATES if (c / "launchers" / "run_autonomous.py").is_file()), _BASE_CANDIDATES[-1])
FACTORY = Path("/data/groups/benchmark/source/src/generation")
LEGACY_POINTER = Path("/data/shared/assets/jwst_inspect_scene_v1.usd")
SCENARIO_KNOBS = (
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED",
    "R2P_DIVERGENCE_TOLERANCE", "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_REPLAY_SOURCE_ARM", "R2P_HASH_CHUNK_BYTES",
    "R2P_FACTORY_ROOT", "R2P_HARNESS_REPO",
)
# the older probe runs flew 300 steps at 1920x1080; every other scenario knob keeps its documented default
PROBE_MAX_STEPS = "300"
PROBE_RESOLUTION = "1920 1080"
PROBE_LAUNCHER_SEED = 50
# agent4.md (scheduler) section 5 verified job 10138 as COMPLETED with one step; section 6 names the cancelled sampler steps of jobs 9905 to 9910
COMPLETED_JOB = "10138"
CANCELLED_SAMPLER_JOB = "9905"
# an explanation whose only named groups are the agreeing ones, the shape the phrase check must refuse
AGREEING_ONLY_EXPLANATION = "At step 1 the arms differ somewhere; observation, timing, action fields agree."
needs_sacct = pytest.mark.skipif(shutil.which("sacct") is None, reason="sacct not on PATH")


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every knob the plan, the collector and the checks read so each test starts from the documented defaults."""
    for name in SCENARIO_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _base_root() -> Path:
    """We resolve the base code as README section 2 does, then fall back to the checkout the fact reports read, and skip naming the knob when neither holds the capture module."""
    candidates = [identity.default_base_root(), FACT_REPORT_BASE]
    for candidate in candidates:
        if (candidate / identity.CAPTURE_MODULE).is_file():
            return candidate
    pytest.skip(f"base code absent: set R2P_BASE_ROOT to the jwst_code directory; tried {[c.as_posix() for c in candidates]}")


@pytest.fixture
def real_base() -> Path:
    """We point at the real base code, Factory root and legacy scene pointer the identity document hashes, skipping when any is absent."""
    base = _base_root()
    if not (FACTORY / identity.FACTORY_REPLICATOR).is_file():
        pytest.skip(f"Factory root absent: {FACTORY}")
    if not LEGACY_POINTER.is_file():
        pytest.skip(f"legacy scene pointer absent: {LEGACY_POINTER}")
    return base


def _write_plan(root: Path, scenario: str) -> dict:
    """We build and write a one-pair scripted plan under ROOT with the job and exports directories the plan step creates."""
    plan = pairs.build_plan(scenario, 1, "scripted", root, {})
    pairs.write_plan(plan, root / validate.PLAN_FILE)
    for sub in (validate.JOB_DIR, validate.EXPORTS_DIR):
        (root / sub).mkdir(exist_ok=True)
    return plan


def _arm(plan: dict, label: str) -> dict:
    """We fetch the arm entry of the plan's only pair."""
    return {entry["arm"]: entry for entry in plan["pairs"][0]["arms"]}[label]


def _link_run(plan: dict, label: str, source_root: Path) -> dict:
    """We arrange a real capture run into the README section 4 arm layout by linking its metrics and image archive."""
    source = records.find_run_dir(source_root)
    arm = _arm(plan, label)
    run_dir = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"]
    run_dir.mkdir(parents=True)
    (run_dir / arms.METRICS_DIR).symlink_to(source["metrics"], target_is_directory=True)
    (run_dir / arms.STORAGE_DIR).symlink_to(source["storage_root"], target_is_directory=True)
    return arm


def _link_metrics(plan: dict, label: str, source_root: Path) -> dict:
    """We link only the metrics directory of a real run, for a run that captured no images."""
    arm = _arm(plan, label)
    metrics = source_root / "metrics"
    if not (metrics / records.TELEMETRY_FILE).is_file():
        pytest.skip(f"real telemetry absent: {metrics}")
    run_dir = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"]
    run_dir.mkdir(parents=True)
    (run_dir / arms.METRICS_DIR).symlink_to(metrics, target_is_directory=True)
    return arm


def _write_verified_receipt(plan: dict, arm: dict, source_root: Path | None) -> dict:
    """We judge a linked run with the real verifier and write its receipt; wall clock and exit status stay None because the harness did not launch this run."""
    arm_root = Path(arm["arm_root"])
    arm_root.mkdir(parents=True, exist_ok=True)
    verdict = arms.verify_arm(arm_root, plan["settings"])
    receipt = {
        "pair_id": plan["pairs"][0]["pair_id"],
        "arm": arm["arm"],
        "run_id": arm["run_id"],
        "wall_s": None,
        "exit_status": None,
        "started_utc": None,
        "ended_utc": None,
        "accepted": verdict["accepted"],
        "reasons": verdict["reasons"],
        "paths": verdict["paths"],
        "counts": verdict["counts"],
        "launched_by_harness": False,
        "arranged_from": None if source_root is None else source_root.as_posix(),
    }
    arms.write_receipt(arm_root, receipt)
    return receipt


def _write_identity(root: Path, plan: dict, base: Path) -> dict:
    """We write identity.json in the shape cli run writes it, from the real base code, Factory root and scene pointer."""
    inputs = identity.input_identity(base, FACTORY, plan["settings"])
    renderer = identity.renderer_settings(plan["settings"], FACTORY, base)
    harness_repo = cli.harness_repo()
    document = {
        "schema_version": schema.SCHEMA_VERSION,
        "attempt_id": plan["attempt_id"],
        "recorded_utc": cli.utc_now(),
        "slurm_job_id": "",
        "base_root": base.as_posix(),
        "factory_root": FACTORY.as_posix(),
        "harness_repo": harness_repo.as_posix(),
        "launch_mode": "",
        "base_identity": identity.git_identity(base),
        "harness_identity": identity.harness_identity(harness_repo),
        "inputs": inputs,
        "renderer_settings": renderer,
        "renderer_settings_digest": identity.renderer_settings_digest(renderer),
        "pin_mismatches": identity.pin_check(inputs),
    }
    identity.write_identity(root / validate.IDENTITY_FILE, document)
    return document


def _telemetry_rows(arm: dict) -> tuple[Path, list[dict]]:
    """We read the telemetry an arm exposes through the harness layout."""
    path = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR / records.TELEMETRY_FILE
    return path, records.read_csv_rows(path)


def _write_divergence(root: Path, plan: dict, arm_a: dict, arm_b: dict) -> dict:
    """We compare the two arms' telemetry with the divergence module at the documented tolerance and write divergence.csv."""
    path_a, rows_a = _telemetry_rows(arm_a)
    path_b, rows_b = _telemetry_rows(arm_b)
    tolerance = divergence.divergence_tolerance()
    result = divergence.compare_steps(rows_a, rows_b, tolerance)
    row = divergence.divergence_row(plan["pairs"][0]["pair_id"], plan["mode"], arm_a["arm"], arm_b["arm"], result, tolerance, divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b))
    export.write_csv(root / validate.EXPORTS_DIR / "divergence.csv", [row], schema.columns("divergence"))
    return result


def _rewrite_table(root: Path, name: str, keep) -> int:
    """We rewrite one export table keeping the rows KEEP accepts and return the row count written."""
    path = root / validate.EXPORTS_DIR / f"{name}.csv"
    rows = [row for row in records.read_csv_rows(path) if keep(row)]
    export.write_csv(path, rows, schema.columns(name))
    return len(rows)


def _write_sacct(root: Path, job_id: str) -> list[dict]:
    """We store the real accounting rows of JOB_ID where the receipt step writes them, skipping when sacct answers nothing."""
    rows = slurm.sacct_rows(job_id)
    if not rows:
        pytest.skip(f"sacct returned no rows for job {job_id}")
    export.atomic_write_json(root / validate.JOB_DIR / validate.SACCT_FILE, rows)
    return rows


@pytest.fixture
def null_attempt(scratch_tmp_root, monkeypatch, old_group1_run_roots, headless_run_root, real_base) -> tuple[Path, dict]:
    """We arrange a real same-configuration pair (webrtc group1 run and headless group1 run) as one attempt, judge both arms with the real verifier, write the real identity document and let cli collect build every export."""
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    monkeypatch.setenv("R2P_RESOLUTION", PROBE_RESOLUTION)
    root = scratch_tmp_root / "null_attempt"
    root.mkdir()
    plan = _write_plan(root, "null_probe_1920")
    arm_a = _link_run(plan, "rasterized", old_group1_run_roots[1])
    arm_b = _link_run(plan, "path_traced", headless_run_root)
    for arm, source in ((arm_a, old_group1_run_roots[1]), (arm_b, headless_run_root)):
        receipt = _write_verified_receipt(plan, arm, source)
        assert receipt["accepted"] is True, receipt["reasons"]
    _write_identity(root, plan, real_base)
    export.atomic_write_json(root / validate.JOB_DIR / cli.JOB_IDENTITY_FILE, slurm.job_identity())
    cli.main(["collect", "--attempt", root.as_posix()])
    return root, plan


def _by_name(report: dict) -> dict:
    """We index the report's checks by name."""
    return {check["name"]: check for check in report["checks"]}


def test_run_checks_empty_root_marks_everything_not_run(tmp_path):
    # with no plan and no exports every check is not_run, the overall verdict is fail, and the report is still written and schema-valid
    report = validate.run_checks(tmp_path)
    assert [check["name"] for check in report["checks"]] == list(validate.CHECK_NAMES)
    assert all(check["status"] == validate.STATUS_NOT_RUN for check in report["checks"])
    assert all(check["details"].startswith("inputs missing") for check in report["checks"])
    assert all(check["evidence"] == [] for check in report["checks"])
    assert report["overall"] == validate.OVERALL_FAIL
    assert report["attempt_id"] == tmp_path.name and report["plan_present"] is False
    assert report["counts"] == {"pass": 0, "fail": 0, "not_applicable": 0, "not_run": len(validate.CHECK_NAMES)}
    written = tmp_path / validate.EXPORTS_DIR / validate.REPORT_FILE
    assert written.is_file()
    loaded = json.loads(written.read_text(encoding="utf-8"))
    assert schema.validate_document("validation_report", loaded) == loaded
    assert loaded["checks"] == report["checks"]
    with pytest.raises(FileNotFoundError):
        validate.run_checks(tmp_path / "absent")


def test_run_checks_plan_only(scratch_tmp_root):
    # a planned attempt that never ran answers the firewall question from the plan and leaves every other check not_run
    root = scratch_tmp_root / "planned"
    root.mkdir()
    plan = _write_plan(root, "planned_only")
    report = validate.run_checks(root)
    checks = _by_name(report)
    assert report["attempt_id"] == plan["attempt_id"] and report["plan_present"] is True
    assert checks["truth_firewall"]["status"] == validate.STATUS_NOT_APPLICABLE
    assert validate.TRUTH_FIREWALL_NOTE in checks["truth_firewall"]["details"]
    # the report is published inside exports/, so its evidence is relative to the attempt root
    assert checks["truth_firewall"]["evidence"] == [validate.PLAN_FILE]
    for name in validate.CHECK_NAMES:
        if name != "truth_firewall":
            assert checks[name]["status"] == validate.STATUS_NOT_RUN, name
    assert "arm_receipt.json" in checks["clean_headless_export"]["details"]
    assert report["overall"] == validate.OVERALL_FAIL


def test_run_checks_arranged_null_pair(null_attempt):
    # the collect-shaped export of two real same-configuration runs passes the null control, trace, modes, pairing, schema and pin checks; the start check fails only on the seed the old runs were given and the export check waits for accounting
    root, plan = null_attempt
    exports = root / validate.EXPORTS_DIR
    assert (exports / export.MANIFEST_NAME).is_file() and (exports / export.README_NAME).is_file()
    report = validate.run_checks(root)
    checks = _by_name(report)
    assert checks["null_control"]["status"] == validate.STATUS_PASS, checks["null_control"]["details"]
    assert f"tolerance={divergence.TOLERANCE_DEFAULT}" in checks["null_control"]["details"]
    assert checks["divergence_trace"]["status"] == validate.STATUS_PASS, checks["divergence_trace"]["details"]
    modes = checks["modes_distinguishable"]
    assert modes["status"] == validate.STATUS_PASS, modes["details"]
    assert "modes=['closed_loop_null', 'replay']" in modes["details"]
    assert "null_groups=2 replay_step_groups=1 replay_frame_groups=1" in modes["details"]
    step_rows = records.read_csv_rows(exports / "step_records.csv")
    replay_steps = sorted(int(r["step"]) for r in step_rows if r["mode"] == validate.REPLAY_MODE)
    replay_frames = sorted({int(r["control_step"]) for r in records.read_csv_rows(exports / "frame_records.csv") if r["mode"] == validate.REPLAY_MODE})
    assert replay_steps == [s for s in replay_frames if s >= validate.FIRST_TELEMETRY_STEP]
    assert {r["arm"] for r in step_rows if r["mode"] == validate.REPLAY_MODE} == {"rasterized"}
    assert checks["frame_pairing"]["status"] == validate.STATUS_PASS, checks["frame_pairing"]["details"]
    assert "captured_steps=9" in checks["frame_pairing"]["details"]
    assert checks["schema_valid"]["status"] == validate.STATUS_PASS, checks["schema_valid"]["details"]
    pinned = checks["inputs_pinned"]
    assert pinned["status"] == validate.STATUS_PASS, pinned["details"]
    identity_doc = json.loads((root / validate.IDENTITY_FILE).read_text(encoding="utf-8"))
    identity_rows = identity.identity_records(identity_doc["inputs"])
    assert len(records.read_csv_rows(exports / "identity_records.csv")) == len(identity_rows)
    pinned_count = sum(1 for r in identity_rows if r["expected_sha256"])
    assert f"rows={len(identity_rows)} pinned={pinned_count} matching={pinned_count}" in pinned["details"]
    pointer = identity_doc["inputs"]["scene"]["pointers"][0]
    assert f"scene_version={pointer['version_path']}" in pinned["details"]
    if pointer["resolved_is_current"] is False:
        assert "scene_is_current=false" in pinned["details"] and "flag: the legacy scene pointer resolved to" in pinned["details"]
        assert f"current_version={pointer['current_version_path']}" in pinned["details"]
    else:
        assert "flag:" not in pinned["details"]
    assert checks["truth_firewall"]["status"] == validate.STATUS_NOT_APPLICABLE
    export_check = checks["clean_headless_export"]
    assert export_check["status"] == validate.STATUS_NOT_RUN
    assert "inputs missing (1)" in export_check["details"] and validate.SACCT_FILE in export_check["details"]
    assert "arms=2 receipts=2 accepted=2" in export_check["details"] and "provisional" in export_check["details"]
    assert sum(1 for path in export_check["evidence"] if path.endswith(arms.RECEIPT_NAME)) == 2
    start = checks["matching_start"]
    assert start["status"] == validate.STATUS_FAIL
    assert "problems=2" in start["details"]
    assert f"telemetry seed detected {PROBE_LAUNCHER_SEED} expected {plan['pairs'][0]['launcher_seed']}" in start["details"]
    for phrase in ("true_state differs", "telemetry row 1 differs", "seed record differs", "no frame record", "lacks stream"):
        assert phrase not in start["details"], phrase
    assert sum(1 for path in start["evidence"] if path.endswith(records.FRAME_FILE)) == 2
    assert report["overall"] == validate.OVERALL_FAIL
    assert report["counts"] == {"pass": 6, "fail": 1, "not_applicable": 1, "not_run": 1}
    written = json.loads((exports / validate.REPORT_FILE).read_text(encoding="utf-8"))
    assert written["overall"] == report["overall"] and len(written["checks"]) == len(validate.CHECK_NAMES)


@needs_sacct
def test_clean_headless_export_reads_real_accounting(null_attempt):
    # with accepted receipts the verdict follows the accounting: the completed job passes, a job with a cancelled step fails by step id, and the accounting file joins the evidence
    root, _ = null_attempt
    completed = _write_sacct(root, COMPLETED_JOB)
    check = _by_name(validate.run_checks(root))["clean_headless_export"]
    assert check["status"] == validate.STATUS_PASS, check["details"]
    assert f"sacct_rows={len(completed)} states=['{validate.SACCT_COMPLETED}']" in check["details"]
    assert f"{validate.JOB_DIR}/{validate.SACCT_FILE}" in check["evidence"]
    assert not any(path.startswith("/") for path in check["evidence"])
    cancelled = _write_sacct(root, CANCELLED_SAMPLER_JOB)
    if all(row[validate.SACCT_STATE_COLUMN] == validate.SACCT_COMPLETED for row in cancelled):
        pytest.skip(f"job {CANCELLED_SAMPLER_JOB} shows no non-completed step in this accounting database")
    check = _by_name(validate.run_checks(root))["clean_headless_export"]
    assert check["status"] == validate.STATUS_FAIL
    assert f"sacct row {CANCELLED_SAMPLER_JOB}.1: State detected" in check["details"]
    assert "accepted=2" in check["details"]


def test_clean_headless_export_rejected_receipt_fails_before_accounting(scratch_tmp_root, monkeypatch, old_group1_run_roots):
    # an arm whose receipt says not accepted fails the check even while the accounting is still absent, naming the verifier's reasons
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    monkeypatch.setenv("R2P_RESOLUTION", PROBE_RESOLUTION)
    root = scratch_tmp_root / "rejected_arm"
    root.mkdir()
    plan = _write_plan(root, "rejected_arm")
    arm_a = _link_run(plan, "rasterized", old_group1_run_roots[1])
    arm_b = _arm(plan, "path_traced")
    assert _write_verified_receipt(plan, arm_a, old_group1_run_roots[1])["accepted"] is True
    rejected = _write_verified_receipt(plan, arm_b, None)
    assert rejected["accepted"] is False and rejected["reasons"]
    check = _by_name(validate.run_checks(root))["clean_headless_export"]
    assert check["status"] == validate.STATUS_FAIL
    assert "receipt problems decide the verdict before accounting" in check["details"]
    assert "arm path_traced: receipt accepted=False" in check["details"] and "run directory missing" in check["details"]
    assert "accepted=1" in check["details"]


def test_modes_distinguishable_cross_checks_replay_step_and_frame_rows(null_attempt):
    # replay step rows without replay frame rows, and replay frame rows without replay step rows, each fail by name instead of passing on one table alone
    root, _ = null_attempt
    exports = root / validate.EXPORTS_DIR
    frame_backup = (exports / "frame_records.csv").read_bytes()
    kept = _rewrite_table(root, "frame_records", lambda row: row["mode"] != validate.REPLAY_MODE)
    assert kept == 12
    check = _by_name(validate.run_checks(root))["modes_distinguishable"]
    assert check["status"] == validate.STATUS_FAIL
    assert "replay step rows but no replay frame rows name a captured step" in check["details"]
    (exports / "frame_records.csv").write_bytes(frame_backup)
    kept = _rewrite_table(root, "step_records", lambda row: row["mode"] != validate.REPLAY_MODE)
    assert kept == 600
    check = _by_name(validate.run_checks(root))["modes_distinguishable"]
    assert check["status"] == validate.STATUS_FAIL
    assert "step_records.csv holds no replay row for this arm and episode" in check["details"]
    assert "replay_step_groups=0 replay_frame_groups=1" in check["details"]


def test_modes_distinguishable_refuses_replay_row_at_uncaptured_step(null_attempt):
    # a replay step row at a cadence step that no frame was captured for is named with the captured steps it should have matched
    root, _ = null_attempt
    exports = root / validate.EXPORTS_DIR
    rows = records.read_csv_rows(exports / "step_records.csv")
    moved = 0
    for row in rows:
        if row["mode"] == validate.REPLAY_MODE and int(row["step"]) == 200:
            row["step"] = "300"
            moved += 1
    assert moved == 1
    export.write_csv(exports / "step_records.csv", rows, schema.columns("step_records"))
    check = _by_name(validate.run_checks(root))["modes_distinguishable"]
    assert check["status"] == validate.STATUS_FAIL
    assert "replay step rows detected [100, 300] but the captured steps at or above 1 are [100, 200]" in check["details"]
    assert "1 rows at uncaptured steps first 300" in check["details"] and "1 captured steps without a replay row first 200" in check["details"]


def test_run_checks_different_scene_pair_fails_null_control(scratch_tmp_root, monkeypatch, simple_nocapture_run_root, old_group1_run_roots):
    # the simple-scene versus group1-scene telemetry fails the null control with the hash and step named, while the trace row itself is well formed
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "scene_mismatch"
    root.mkdir()
    plan = _write_plan(root, "scene_mismatch")
    arm_a = _link_metrics(plan, "rasterized", simple_nocapture_run_root)
    arm_b = _link_metrics(plan, "path_traced", old_group1_run_roots[1])
    result = _write_divergence(root, plan, arm_a, arm_b)
    assert result["divergence_detected"] is True and result["first_divergence_step"] == 1
    report = validate.run_checks(root)
    checks = _by_name(report)
    null = checks["null_control"]
    assert null["status"] == validate.STATUS_FAIL
    assert "telemetry data sha256 differ" in null["details"]
    assert "divergence_detected true at step 1" in null["details"]
    assert "standoff_error_m" in null["details"]
    assert sum(1 for path in null["evidence"] if path.endswith(records.TELEMETRY_FILE)) == 2
    assert checks["divergence_trace"]["status"] == validate.STATUS_PASS, checks["divergence_trace"]["details"]
    assert "detected=1" in checks["divergence_trace"]["details"]
    for name in ("matching_start", "modes_distinguishable", "clean_headless_export", "frame_pairing", "schema_valid", "inputs_pinned"):
        assert checks[name]["status"] == validate.STATUS_NOT_RUN, name
    assert report["overall"] == validate.OVERALL_FAIL


def test_divergence_trace_requires_the_differing_group_phrases(scratch_tmp_root, monkeypatch, simple_nocapture_run_root, old_group1_run_roots):
    # an explanation that names the agreeing groups but not the differing ones is refused, and the required phrases follow from the first differing columns
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "agreeing_only"
    root.mkdir()
    plan = _write_plan(root, "agreeing_only")
    arm_a = _link_metrics(plan, "rasterized", simple_nocapture_run_root)
    arm_b = _link_metrics(plan, "path_traced", old_group1_run_roots[1])
    _write_divergence(root, plan, arm_a, arm_b)
    path = root / validate.EXPORTS_DIR / "divergence.csv"
    rows = records.read_csv_rows(path)
    rows[0]["differing_columns_at_first"] = "reward"
    rows[0]["explanation"] = AGREEING_ONLY_EXPLANATION
    export.write_csv(path, rows, schema.columns("divergence"))
    check = _by_name(validate.run_checks(root))["divergence_trace"]
    assert check["status"] == validate.STATUS_FAIL
    assert "explanation lacks the differing phrases ['in other fields']" in check["details"]
    assert "omits first differing columns ['reward']" in check["details"]
    assert validate.expected_explanation_phrases(["standoff_error_m", "commanded_torque_x_normalized", divergence.ROW_PRESENCE_COLUMN, "reward", "dt_s"]) == ["in observation fields", "in action fields", "row presence", "in other fields", "in timing fields"]
    assert validate.expected_explanation_phrases([]) == []


def test_null_control_reports_tolerance_mismatch(scratch_tmp_root, monkeypatch, old_group1_run_roots, headless_run_root):
    # a divergence row computed at one tolerance is refused when the configured knob says another, detected and configured side by side
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "tolerance_mismatch"
    root.mkdir()
    plan = _write_plan(root, "tolerance_mismatch")
    arm_a = _link_metrics(plan, "rasterized", old_group1_run_roots[1])
    arm_b = _link_metrics(plan, "path_traced", headless_run_root / "metrics" / "20261004T034413Z_f9718a7d")
    _write_divergence(root, plan, arm_a, arm_b)
    monkeypatch.setenv(divergence.TOLERANCE_KNOB, "0.5")
    checks = _by_name(validate.run_checks(root))
    assert checks["null_control"]["status"] == validate.STATUS_FAIL
    assert f"tolerance detected {divergence.TOLERANCE_DEFAULT} configured {divergence.TOLERANCE_KNOB} 0.5" in checks["null_control"]["details"]
    assert "sha256 differ" not in checks["null_control"]["details"]


@needs_sacct
def test_sacct_problems_on_real_accounting_rows():
    # the completed headless job has no problem rows, a job with a cancelled sampler step names that step, and empty accounting is a problem
    completed = slurm.sacct_rows(COMPLETED_JOB)
    if not completed:
        pytest.skip(f"sacct returned no rows for job {COMPLETED_JOB}")
    assert validate.sacct_problems(completed) == []
    assert all(row[validate.SACCT_STATE_COLUMN] == validate.SACCT_COMPLETED for row in completed)
    cancelled = slurm.sacct_rows(CANCELLED_SAMPLER_JOB)
    if not cancelled or all(row[validate.SACCT_STATE_COLUMN] == validate.SACCT_COMPLETED for row in cancelled):
        pytest.skip(f"job {CANCELLED_SAMPLER_JOB} shows no non-completed step in this accounting database")
    problems = validate.sacct_problems(cancelled)
    assert problems and all("State detected" in line for line in problems)
    assert any(f"{CANCELLED_SAMPLER_JOB}.1" in line for line in problems)
    assert len(validate.sacct_problems([])) == 1
    with pytest.raises(ValueError, match="lacks 'State'"):
        validate.sacct_problems([{"JobID": "1"}])


def test_result_shape_and_key_finder():
    # results carry the four report keys with sorted unique evidence, and the nested key finder reads identity.json layouts
    result = validate._result("schema_valid", validate.STATUS_PASS, "ok", ["/b", "/a", "/a"])
    assert result == {"name": "schema_valid", "status": "pass", "details": "ok", "evidence": ["/a", "/b"]}
    with pytest.raises(ValueError, match="unknown check name"):
        validate._result("other", validate.STATUS_PASS, "", [])
    with pytest.raises(ValueError, match="not one of"):
        validate._result("schema_valid", "maybe", "", [])
    doc = {"inputs": {"summary": {validate.SCENE_VERSION_KEY: "/data/shared/assets/x/versions/v1"}, "records": [{"name": "a"}]}}
    assert validate._find_key(doc, validate.SCENE_VERSION_KEY) == "/data/shared/assets/x/versions/v1"
    assert validate._find_key({"inputs": {validate.SCENE_VERSION_KEY: ""}}, validate.SCENE_VERSION_KEY) is None
    assert validate._find_key([{"a": 1}, {validate.SCENE_VERSION_KEY: "/y"}], validate.SCENE_VERSION_KEY) == "/y"
    assert validate._find_key({}, validate.SCENE_VERSION_KEY) is None
