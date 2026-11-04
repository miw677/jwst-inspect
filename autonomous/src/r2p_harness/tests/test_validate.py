"""We test the ten acceptance checks against attempt roots arranged by symlink from real runs (the v1 proof pair on the GitLab base, the v1.1 livestream probe arm on the in-tree base, the older probe runs), with plans dry-validated by the real base, receipts from the real verifier, identities hashed from the real base and exports built by the real record readers."""

from __future__ import annotations

import contextlib
import copy
import getpass
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import pytest

from r2p_harness import arms, base, cli, divergence, export, identity, pairs, records, schema, slurm, streams, validate
from r2p_harness.knobs import knob_str

SCENARIO_KNOBS = (
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT", "R2P_EPISODES", "R2P_MAX_STEPS",
    "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED", "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP",
    "R2P_SAVE_MODE", "R2P_KEEP_EPISODES", "R2P_DEVICE", "R2P_RUN_ROOT", "JWST_PROJECT_SEED", "R2P_SEED_MAX", "R2P_CONFIG_SET",
    "R2P_LAUNCH_MODE", "R2P_FACTORY_ROOT", "R2P_DIVERGENCE_TOLERANCE", "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL",
    "R2P_REPLAY_SOURCE_ARM", "R2P_HASH_CHUNK_BYTES", "R2P_HARNESS_REPO",
    # the survey pin and the condition flags of version 1.2
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
    # the worker, stream and Kit cache knobs of version 1.3, so a member's shell cannot move the ports or slots a test holds a real manifest to
    "R2P_ARM_WORKERS", "R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "R2P_STREAM_PORT_STRIDE",
    "R2P_KIT_CACHE_ISOLATION", "R2P_KIT_CACHE_ROOT", "R2P_KIT_CACHE_SLOTS",
)
# the only run roots the harness accepts are the member's private scratch and the team run folder
SCRATCH_TEST_BASE = Path(f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_pytest")
PROFILE_FILE = "base_profile.json"
# the older probe runs flew 300 steps at 1920x1080; every other scenario knob keeps its documented default
PROBE_MAX_STEPS = "300"
PROBE_RESOLUTION = "1920 1080"
# agent4.md (scheduler) section 5 verified job 10138 as COMPLETED with one step; section 6 names the cancelled sampler steps of jobs 9905 to 9910
COMPLETED_JOB = "10138"
CANCELLED_SAMPLER_JOB = "9905"
# the v1.1 livestream probe keeps its accounting as sacct text beside its attempt; the first cell of its first row is the job id
PROBE_SACCT_FILE = "sacct.txt"
# change plan Check 1: the two v1 arm manifests differ in exactly these many flattened keys before normalization
V1_RAW_MANIFEST_DIFFERENCES = 12
# the Slurm job the workstation's reboot of 2026-10-26 ended after one accepted arm (R2P_TEST_V13_REBOOT_ATTEMPT)
REBOOT_JOB_ID = "26524"
# the non-volatile key the swap test exchanges between the two v1 manifests, and a volatile one the normalization drops
SWAPPED_KEY = ("arguments", "run_id")
VOLATILE_KEY = ".".join(base.VOLATILE_MANIFEST_KEYS[0])
# an explanation whose only named groups are the agreeing ones, the shape the phrase check must refuse
AGREEING_ONLY_EXPLANATION = "At step 1 the arms differ somewhere; observation, timing, action fields agree."
needs_sacct = pytest.mark.skipif(shutil.which("sacct") is None, reason="sacct not on PATH")


def _clear(mp) -> None:
    """We clear every scenario, launch and collect knob on a monkeypatch so the documented defaults apply."""
    for name in SCENARIO_KNOBS:
        mp.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def clean_knobs(monkeypatch):
    """We clear every knob the plan, the collector and the checks read so each test starts from the documented defaults."""
    _clear(monkeypatch)


@contextlib.contextmanager
def _scratch_dir(prefix: str):
    """We yield a fresh folder under the member's private scratch for a module's attempts and remove it, never the linked real runs, afterwards."""
    try:
        SCRATCH_TEST_BASE.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        pytest.skip(f"private scratch not writable: {SCRATCH_TEST_BASE} ({exc})")
    root = SCRATCH_TEST_BASE / f"{prefix}_{uuid.uuid4().hex[:8]}"
    root.mkdir()
    try:
        yield root
    finally:
        # rmtree unlinks a symlink without following it, so the real runs the attempts link stay untouched
        shutil.rmtree(root, ignore_errors=True)


def _probe(root: base.BaseRoot, scratch: Path) -> dict:
    """We take the tree digest, the profile, the storage verdict and the git record of a real base, the inputs of its plan base block."""
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        settings = pairs.scenario_settings()
    storage_dir = scratch / f"storage_probe_{uuid.uuid4().hex[:8]}"
    storage_dir.mkdir()
    storage = base.run_probe(root, "storage", {"scratch": storage_dir.as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
    return {"root": root, "tree": base.tree_digest(root), "profile": base.run_probe(root, "profile"), "storage": storage, "git": identity.git_identity(root.path)}


def _write_plan(attempt_root: Path, probed: dict, scenario: str) -> dict:
    """We build a one-pair scripted plan under ATTEMPT_ROOT for the current knobs, let the real base validate every arm argv, write it with the profile and the job and exports folders the plan step creates, and load it back."""
    attempt_root.mkdir(parents=True, exist_ok=True)
    block = pairs.base_block(probed["root"], probed["tree"], probed["profile"], probed["storage"], probed["git"], PROFILE_FILE)
    draft = pairs.build_plan(scenario, 1, "scripted", attempt_root, {}, block)
    argvs = {arm["run_id"]: arms.launcher_argv(draft, pair, arm["arm"], draft["settings"])["argv"] for pair in draft["pairs"] for arm in pair["arms"]}
    verdicts = base.run_probe(probed["root"], "validate", {"argvs": argvs})
    plan = pairs.attach_dry_validation(draft, pairs.dry_validation_block(draft, verdicts))
    pairs.write_plan(plan, attempt_root / validate.PLAN_FILE)
    export.atomic_write_json(attempt_root / PROFILE_FILE, probed["profile"])
    # the plan step writes the base's per-file tree beside the plan, which inputs_pinned holds every arm's own source hashes to
    export.atomic_write_json(attempt_root / validate.BASE_TREE_FILE, probed["tree"])
    for sub in (validate.JOB_DIR, validate.EXPORTS_DIR):
        (attempt_root / sub).mkdir(exist_ok=True)
    return pairs.load_plan(attempt_root / validate.PLAN_FILE)


def _arm(plan: dict, label: str) -> dict:
    """We fetch the arm entry of the plan's only pair."""
    return {entry["arm"]: entry for entry in plan["pairs"][0]["arms"]}[label]


def _source_metrics(arm_root: Path) -> Path:
    """We return the one launcher metrics folder under a real arm root."""
    found = sorted((Path(arm_root) / arms.RUN_DIR).glob(f"*/{arms.METRICS_DIR}"))
    if len(found) != 1:
        pytest.fail(f"expected one metrics folder under {Path(arm_root) / arms.RUN_DIR}, detected {[p.as_posix() for p in found]}")
    return found[0]


def _link_run(plan: dict, label: str, source_arm_root: Path) -> dict:
    """We arrange a real capture run into the planned arm by linking its metrics folder and its image archive, so the output map finds both by basename under the attempt."""
    source = records.find_run_dir(source_arm_root)
    arm = _arm(plan, label)
    run_dir = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"]
    run_dir.mkdir(parents=True)
    (run_dir / arms.METRICS_DIR).symlink_to(source["metrics"], target_is_directory=True)
    (run_dir / Path(source["storage_root"]).name).symlink_to(source["storage_root"], target_is_directory=True)
    return arm


def _link_metrics(plan: dict, label: str, metrics: Path) -> dict:
    """We link only the metrics folder of a real run, for a run that captured no images or a check that reads telemetry alone."""
    if not (Path(metrics) / base.STATUS_FILE).is_file():
        pytest.skip(f"real metrics absent: {metrics}")
    arm = _arm(plan, label)
    run_dir = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"]
    run_dir.mkdir(parents=True)
    (run_dir / arms.METRICS_DIR).symlink_to(metrics, target_is_directory=True)
    return arm


def _write_verified_receipt(plan: dict, arm: dict, source) -> dict:
    """We judge a linked arm's outputs with the real verifier, without the planned conditions run_arm also holds it to, so the validation checks alone must catch a survey mode or condition the plan does not pin; wall clock and exit status stay None because the harness launched none of these runs."""
    arm_root = Path(arm["arm_root"])
    arm_root.mkdir(parents=True, exist_ok=True)
    verdict = arms.verify_arm(arm_root, plan["settings"], plan["base"]["save_intervals"])
    receipt = {
        "pair_id": plan["pairs"][0]["pair_id"], "arm": arm["arm"], "run_id": arm["run_id"],
        "wall_s": None, "exit_status": None, "started_utc": None, "ended_utc": None,
        "accepted": verdict["accepted"], "reasons": verdict["reasons"], "paths": verdict["paths"], "counts": verdict["counts"],
        "control_ownership": verdict["control_ownership"]["status"], "launched_by_harness": False,
        "arranged_from": None if source is None else Path(source).as_posix(),
    }
    arms.write_receipt(arm_root, receipt)
    return receipt


def _identity_document(plan: dict, probed: dict, settings: dict, effective: str, requested: str) -> dict:
    """We hash the real inputs of the base for SETTINGS with the Factory at EFFECTIVE in the identity.json shape cli run writes."""
    inputs = identity.input_identity(probed["root"], probed["profile"], settings, effective, requested)
    renderer = identity.renderer_settings(settings, effective, probed["profile"])
    return {
        "schema_version": schema.SCHEMA_VERSION, "attempt_id": plan["attempt_id"], "slurm_job_id": "",
        "base_root": probed["root"].path.as_posix(), "launch_mode": arms.launch_mode(),
        "base_identity": inputs["base_git"], "harness_identity": identity.harness_identity(),
        "inputs": inputs, "renderer_settings": renderer, "renderer_settings_digest": identity.renderer_settings_digest(renderer),
        "pin_mismatches": identity.pin_check(inputs),
    }


def _pair_manifest_row(plan: dict, pair: dict, arm: dict, identity_doc: dict, receipt: dict, run: dict, step: records.LauncherTable, episode: records.LauncherTable, job_id: str) -> dict:
    """We join plan, base block, identity, receipt and the run's own manifest and status into one pair_manifest row of README section 7."""
    settings, seeds, policy, block = plan["settings"], pair["seeds"], plan["policy"], plan["base"]
    manifest = json.loads(Path(run["manifest"]).read_text(encoding="utf-8"))
    status = json.loads(Path(run["status"]).read_text(encoding="utf-8"))
    runtime = manifest.get("runtime") or {}
    conditions = validate.effective_conditions(arm["arm_root"], base.output_map(run["metrics"]))
    row = {
        "pair_id": pair["pair_id"], "pair_index": pair["pair_index"], "mode": plan["mode"], "scenario_id": plan["scenario_id"], "scenario_digest": plan["scenario_digest"],
        "policy_id": policy["policy_id"], "policy_kind": policy["policy_kind"], "policy_consumes_images": policy["consumes_images"],
        "arm": arm["arm"], "renderer_arm_label": arm["arm"], "renderer_code_name": arm["renderer_code_name"], "project_seed": plan["project_seed"],
        "seed_initial_conditions": seeds["initial_conditions"], "seed_faults": seeds["faults"], "seed_sensing_noise": seeds["sensing_noise"], "seed_policy_sampling": seeds["policy_sampling"],
        "seed_derivation_version": plan["derivation_version"], "launcher_seed": pair["launcher_seed"],
        **{key: settings[key] for key in ("episodes", "max_steps", "capture_every", "resolution_w", "resolution_h", "pt_spp", "save_mode", "scene_source", "group1_scene_mode", "controller", "checkpoint")},
        "launch_mode": identity_doc["launch_mode"], "base_code_commit": identity_doc["base_identity"]["commit"], "base_code_dirty": identity_doc["base_identity"]["dirty"],
        "harness_commit": identity_doc["harness_identity"]["commit"], "harness_dirty": identity_doc["harness_identity"]["dirty"],
        **identity_doc["inputs"]["summary"],
        "renderer_settings_digest": identity_doc["renderer_settings_digest"],
        "isaac_sim_version": runtime.get("isaac_sim_version", ""), "isaac_lab_version": runtime.get("isaac_lab_version", ""),
        "telemetry_schema": manifest.get("telemetry_schema", ""), "episode_schema": manifest.get("episode_schema", ""), "observation_version": manifest.get("observation_version", ""),
        "run_id": arm["run_id"], "slurm_job_id": job_id, "status_state": status.get("state", ""), "saved_rows": status.get("saved_rows", ""),
        "frame_pairs": receipt["counts"]["frame_pairs"], "accepted": receipt["accepted"], "acceptance_reasons": "; ".join(receipt["reasons"]),
        "wall_s": receipt["wall_s"], "exit_status": receipt["exit_status"],
        "base_root_source": block["root_source"], "base_tree_sha256": block["tree_sha256"], "base_profile_digest": block["profile_digest"],
        **{name: base.manifest_field(manifest, name, "") for name in ("config_schema", "survey_mode", "inspection_target", "continuous", "simulation_device", "policy_device", "factory_root_effective", "runtime_assets_manifest_sha256")},
        "telemetry_header_sha256": step.header_sha256, "episode_header_sha256": episode.header_sha256,
        "effective_conditions_sha256": conditions["sha256"], "lifecycle": receipt.get("lifecycle", ""), "control_ownership": receipt["control_ownership"],
        "survey_mode_planned": block[pairs.CONDITIONS_KEY][base.SURVEY_MODE_FIELD]["value"],
        **{key: "" if entry["value"] is None else entry["value"] for key, entry in block[pairs.CONDITIONS_KEY]["flags"].items()},
        **{key: "" if entry["value"] is None else entry["value"] for key, entry in block[pairs.DIMENSIONS_KEY]["items"].items()},
    }
    return row


def _collect(root: Path, plan: dict, identity_doc: dict, sacct_rows: list) -> dict:
    """We build every export table of README section 7 from the accepted arms with the real record readers, with one launcher header per pass-through table, and the run receipt document, and write them under exports/."""
    exports = root / validate.EXPORTS_DIR
    tables = {name: [] for name in schema.tables()}
    headers: dict[str, list[str]] = {}
    tables["identity_records"] = identity.identity_records(identity_doc["inputs"])
    source_arm = knob_str("R2P_REPLAY_SOURCE_ARM", pairs.ARMS[0])
    tolerance = divergence.divergence_tolerance()
    job_id = sacct_rows[0][validate.SACCT_ID_COLUMN] if sacct_rows else ""
    receipt_arms = []
    for pair in plan["pairs"]:
        pid = pair["pair_id"]
        tables["seed_records"].extend(pair["seed_records"])
        telemetry = {}
        for arm in pair["arms"]:
            arm_root = Path(arm["arm_root"])
            receipt = arms.load_receipt(arm_root)
            assert receipt is not None and receipt["accepted"] is True, f"arranged arm {arm_root} was not accepted: {receipt}"
            run = records.find_run_dir(arm_root)
            # README section 5: the source arm yields both modes, and the record readers select the capture-step subset themselves in replay mode
            modes = (plan["mode"], records.REPLAY_MODE) if arm["arm"] == source_arm else (plan["mode"],)
            launcher_tables = {}
            for mode in modes:
                for name, reader in (("step_records", records.step_records), ("episode_records", records.episode_records)):
                    table = reader(pid, arm["arm"], mode, run)
                    if headers.setdefault(name, table.header) != table.header:
                        pytest.fail(f"arm {arm_root} {name} header differs from the attempt's first header; one attempt carries one launcher header")
                    tables[name].extend(table.rows)
                    launcher_tables[name] = table
                frames = records.frame_records(pid, arm["arm"], mode, run, plan["settings"], image_root=root)
                tables["frame_records"].extend(frames)
                if mode == records.REPLAY_MODE:
                    tables["frame_divergence"].extend(divergence.frame_divergence_rows(frames, root=root))
            telemetry[arm["arm"]] = Path(run["telemetry"])
            tables["pair_manifest"].append(_pair_manifest_row(plan, pair, arm, identity_doc, receipt, run, launcher_tables["step_records"], launcher_tables["episode_records"], job_id))
            receipt_arms.append({"pair_id": pid, "arm": arm["arm"], "run_id": arm["run_id"], "wall_s": receipt["wall_s"], "exit_status": receipt["exit_status"], "max_rss_kib": None, "gpu_peak_process_mib": None, "accepted": receipt["accepted"], "lifecycle": receipt.get("lifecycle")})
        arm_a, arm_b = pairs.ARMS
        rows_a, rows_b = records.read_csv_rows(telemetry[arm_a]), records.read_csv_rows(telemetry[arm_b])
        result = divergence.compare_steps(rows_a, rows_b, tolerance)
        tables["divergence"].append(divergence.divergence_row(pid, plan["mode"], arm_a, arm_b, result, tolerance, divergence.telemetry_data_sha256(telemetry[arm_a]), divergence.telemetry_data_sha256(telemetry[arm_b])))
    for name, rows in tables.items():
        header = headers.get(name)
        schema.validate_table(name, rows, passthrough=header)
        export.write_csv(exports / f"{name}{validate.TABLE_SUFFIX}", rows, schema.columns(name, header))
    # the harness launched none of these arms, so the job, sampler, probe and ECC fields are recorded absent rather than invented
    receipt_doc = {
        "attempt_id": plan["attempt_id"], "job_identity": None, "sacct_rows": sacct_rows, "workers_requested": None, "workers_effective": None, "ecc": None,
        "arms": receipt_arms, "gpu_summary": None, "probe_path": None, "sampler_path": None,
        "harness_identity": identity_doc["harness_identity"], "base_identity": identity_doc["base_identity"],
    }
    schema.validate_document("run_receipt", receipt_doc)
    export.atomic_write_json(exports / validate.RUN_RECEIPT_FILE, receipt_doc)
    return {"headers": headers, "tables": {name: len(rows) for name, rows in tables.items()}}


def _arranged_attempt(scratch: Path, probed: dict, sources: dict, sacct_rows: list, name: str) -> dict:
    """We plan one pair on the probed base, link each arm to its real source arm, judge both with the real verifier, hash the real identity at the effective Factory root the base resolved, store the real accounting and collect every export."""
    root = scratch / name
    plan = _write_plan(root, probed, name)
    for label, source in sources.items():
        arm = _link_run(plan, label, source)
        receipt = _write_verified_receipt(plan, arm, source)
        assert receipt["accepted"] is True, receipt["reasons"]
    effective = plan["base"]["dry_validation"]["factory_root_effective"]
    identity_doc = _identity_document(plan, probed, plan["settings"], effective, knob_str("R2P_FACTORY_ROOT", ""))
    identity.write_identity(root / validate.IDENTITY_FILE, identity_doc)
    if sacct_rows:
        export.atomic_write_json(root / validate.JOB_DIR / validate.SACCT_FILE, sacct_rows)
    collected = _collect(root, plan, identity_doc, sacct_rows)
    return {"root": root, "plan": plan, "identity": identity_doc, "probed": probed, "sources": sources, "sacct_rows": sacct_rows, **collected}


def _without_ecc(attempt: dict) -> dict:
    """We name the clean_memory problems of an arranged attempt: its runs predate ECC recording, so no arm receipt and no job carries a snapshot and none of them can claim clean memory."""
    root, plan = attempt["root"], attempt["plan"]
    lines = [f"pair {pair['pair_id']} arm {arm['arm']}: {Path(arm['arm_root']) / arms.RECEIPT_NAME} carries no ECC snapshots before launch and after close, so the arm cannot claim clean memory" for pair in plan["pairs"] for arm in pair["arms"]]
    lines += [f"job snapshots {validate.JOB_DIR}/{validate.JOB_ECC_FILES[0][1]} and {validate.JOB_DIR}/{validate.JOB_ECC_FILES[1][1]}: no ECC snapshot at {phase} (detected NoneType), so the run cannot claim clean memory" for phase, _name in validate.JOB_ECC_FILES]
    return {"clean_memory": _published_lines(lines, root)}


def _by_name(report: dict) -> dict:
    """We index the report's checks by name."""
    return {check["name"]: check for check in report["checks"]}


def _rewrite_table(root: Path, name: str, keep) -> int:
    """We rewrite one export table under its own written header keeping the rows KEEP accepts, and return the row count written."""
    path = root / validate.EXPORTS_DIR / f"{name}{validate.TABLE_SUFFIX}"
    header = validate.AttemptInputs(root).header(name)
    rows = [row for row in records.read_csv_rows(path) if keep(row)]
    export.write_csv(path, rows, header)
    return len(rows)


@contextlib.contextmanager
def _restored(*paths: Path):
    """We keep the bytes of every file in PATHS and put them back after the block, so one module attempt serves every mutation test."""
    saved = {path: path.read_bytes() for path in paths}
    try:
        yield
    finally:
        for path, data in saved.items():
            path.write_bytes(data)


@pytest.fixture(scope="module")
def module_scratch():
    """We hold one private scratch folder for the attempts of this module."""
    with _scratch_dir("validate") as root:
        yield root


@pytest.fixture(scope="module")
def probed(base_root, module_scratch) -> dict:
    """We probe the base under test once for this module."""
    return _probe(base_root, module_scratch)


@pytest.fixture(scope="module")
def v11_attempt(v11_base_root, probe_arm_roots, module_scratch) -> dict:
    """We arrange the v1.1 livestream probe arm (job 11103) as both arms of its own pair on the base it flew, the GitTemu in-tree base, with the job's real accounting when sacct answers; it flew that base's default regional survey, which the directional pin of a version 1.2 plan names as a failure."""
    source = probe_arm_roots["livestream"]
    source_plan = json.loads((source.parents[2] / validate.PLAN_FILE).read_text(encoding="utf-8"))
    sacct_text = (source.parents[2] / PROBE_SACCT_FILE).read_text(encoding="utf-8").splitlines()
    job_id = sacct_text[1].split("|")[0]
    sacct_rows = slurm.sacct_rows(job_id)
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        mp.setenv("R2P_BASE_ROOT", v11_base_root.path.as_posix())
        mp.setenv("R2P_MAX_STEPS", str(source_plan["settings"]["max_steps"]))
        assert pairs.scenario_settings() == source_plan["settings"], "the v1.1 probe flew settings the knobs here do not reproduce"
        probed_v11 = _probe(v11_base_root, module_scratch)
        attempt = _arranged_attempt(module_scratch, probed_v11, {label: source for label in pairs.ARMS}, sacct_rows, "v11_livestream_both_arms")
    attempt["source_plan"] = source_plan
    attempt["job_id"] = job_id
    return attempt


@pytest.fixture(scope="module")
def v1_attempt(old_base_root, v1_arm_roots, module_scratch) -> dict:
    """We arrange the two arms of the v1 proof pair (job 10451) on the GitLab base it ran on, with the job's own stored accounting."""
    v1_root = v1_arm_roots["rasterized"].parents[2]
    sacct_rows = json.loads((v1_root / validate.JOB_DIR / validate.SACCT_FILE).read_text(encoding="utf-8"))
    with pytest.MonkeyPatch.context() as mp:
        _clear(mp)
        mp.setenv("R2P_BASE_ROOT", old_base_root.path.as_posix())
        probed_old = _probe(old_base_root, module_scratch)
        attempt = _arranged_attempt(module_scratch, probed_old, dict(v1_arm_roots), sacct_rows, "v1_proof_pair")
    attempt["v1_plan"] = json.loads((v1_root / validate.PLAN_FILE).read_text(encoding="utf-8"))
    return attempt


def _assert_all_checks_pass(report: dict, accounting: bool = True, failing: dict | None = None, named: dict | None = None) -> dict:
    """We require every check to pass or be not applicable, except each check FAILING names, which must fail with exactly the named problems, and each check NAMED names, which must fail naming at least the given texts, the accounting check to wait provisionally when ACCOUNTING is false, and no evidence path to name the private tree the attempt ran in."""
    checks = _by_name(report)
    failing = failing or {}
    named = named or {}
    assert [check["name"] for check in report["checks"]] == list(validate.CHECK_NAMES)
    for name, check in checks.items():
        if name in failing:
            assert check["status"] == validate.STATUS_FAIL and f"problems={len(failing[name])}" in check["details"], check["details"]
            for line in failing[name]:
                assert line in check["details"], (line, check["details"])
            continue
        if name in named:
            assert check["status"] == validate.STATUS_FAIL, check["details"]
            for text in named[name]:
                assert text in check["details"], (text, check["details"])
            continue
        expected = validate.STATUS_NOT_APPLICABLE if name == "truth_firewall" else validate.STATUS_PASS
        if name == "clean_headless_export" and not accounting:
            assert check["status"] == validate.STATUS_NOT_RUN and "provisional" in check["details"], check["details"]
            continue
        assert check["status"] == expected, f"{name}: {check['details']}"
    if accounting or "clean_headless_export" in failing or "clean_headless_export" in named:
        failed = len(failing) + len(named)
        assert report["overall"] == (validate.OVERALL_FAIL if failed else validate.OVERALL_PASS)
        assert report["counts"] == {"pass": len(validate.CHECK_NAMES) - 1 - failed, "fail": failed, "not_applicable": 1, "not_run": 0}
    private = (f"/home/{getpass.getuser()}", f"/data/scratch/{getpass.getuser()}")
    leaks = [(check["name"], prefix) for check in report["checks"] for prefix in private if prefix in check["details"] or any(prefix in path for path in check["evidence"])]
    assert leaks == [], leaks
    return checks


def _published_lines(lines: list[str], root: Path) -> list[str]:
    """We render each expected problem line the way the published report renders details."""
    return [_published(line, root) for line in lines]


def _flown_survey_lines(plan: dict, flown: str) -> list[str]:
    """We name the inputs_pinned problem of every arm of PLAN whose manifest records the FLOWN survey mode against the plan's pin."""
    planned = plan["base"][pairs.CONDITIONS_KEY][base.SURVEY_MODE_FIELD]["value"]
    field = ".".join(base.MANIFEST_FIELDS["survey_mode"])
    return [f"pair {pair['pair_id']} arm {arm['arm']}: planned condition survey_mode: manifest {field} detected {flown!r} expected the planned {planned!r} (rule equal, {base.CONDITION_DIFFERS})" for pair in plan["pairs"] for arm in pair["arms"]]


def _published(text: str, root: Path) -> str:
    """We render expected TEXT the way the published report renders details: attempt paths relative, the base root and home as tokens."""
    return validate.public_text(text, root, validate.public_path_tokens(validate.AttemptInputs(root)))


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


def test_run_checks_plan_only(scratch_tmp_root, probed):
    # a planned attempt that never ran answers the firewall question from the plan and leaves every other check not_run, the pin check naming identity.json
    root = scratch_tmp_root / "planned"
    plan = _write_plan(root, probed, "planned_only")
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
    assert arms.RECEIPT_NAME in checks["clean_headless_export"]["details"] and arms.RECEIPT_NAME in checks["clean_memory"]["details"]
    assert validate.IDENTITY_FILE in checks["inputs_pinned"]["details"] and "identity_records.csv" in checks["inputs_pinned"]["details"]
    assert report["overall"] == validate.OVERALL_FAIL


def test_effective_conditions_of_the_v1_arms_agree(v1_arm_roots):
    # change plan Check 1: the two real v1 manifests differ in 12 flattened keys as written and in none once each arm's root, run id and capture folder are tokens
    found = {}
    for label, arm_root in v1_arm_roots.items():
        outputs = base.output_map(_source_metrics(arm_root))
        found[label] = validate.effective_conditions(arm_root, outputs)
        assert found[label]["capture_stream"].startswith("group2_capture_")
    arm_a, arm_b = pairs.ARMS
    raw_a = json.loads(found[arm_a]["manifest_path"].read_text(encoding="utf-8"))
    raw_b = json.loads(found[arm_b]["manifest_path"].read_text(encoding="utf-8"))
    raw = validate.manifest_differences(raw_a, raw_b)
    assert len(raw) == V1_RAW_MANIFEST_DIFFERENCES, [key for key, _, _ in raw]
    assert VOLATILE_KEY in [key for key, _, _ in raw] and ".".join(SWAPPED_KEY) in [key for key, _, _ in raw]
    assert validate.manifest_differences(found[arm_a]["normalized"], found[arm_b]["normalized"]) == []
    assert found[arm_a]["sha256"] == found[arm_b]["sha256"]


def _portable_root_key() -> str:
    """We name the dotted manifest key the base records its Kit portable root under."""
    return ".".join(base.MANIFEST_FIELDS["kit_portable_root"])


def test_effective_conditions_of_isolated_kit_cache_workers_agree(v13_isolated_attempt, v13_concurrent_attempt):
    # job 26469 flew its two arms on two workers with their own Kit cache slots, which the base writes into kit_args and kit_portable_root; with the cache base a token the manifests agree, and an arm of job 26433 on the shared default cache normalizes to the same path
    plan = cli.load_attempt(v13_isolated_attempt)
    pair = plan["pairs"][0]
    found, raw = {}, {}
    for arm in pair["arms"]:
        arm_root = Path(arm["arm_root"])
        found[arm["arm"]] = validate.effective_conditions(arm_root, base.output_map(_source_metrics(arm_root)))
        raw[arm["arm"]] = json.loads(found[arm["arm"]]["manifest_path"].read_text(encoding="utf-8"))
    arm_a, arm_b = pairs.ARMS
    raw_keys = [key for key, _, _ in validate.manifest_differences(raw[arm_a], raw[arm_b])]
    assert "arguments.kit_args" in raw_keys and _portable_root_key() in raw_keys
    slots = [Path(base.manifest_field(raw[label], "kit_portable_root")).parents[base.KIT_PORTABLE_ROOT_LEVELS - 1].name for label in (arm_a, arm_b)]
    assert all(name.startswith(base.KIT_CACHE_SLOT_PREFIX) for name in slots) and slots[0] != slots[1]
    assert validate.manifest_differences(found[arm_a]["normalized"], found[arm_b]["normalized"]) == []
    assert found[arm_a]["sha256"] == found[arm_b]["sha256"]
    shared_root = sorted(v13_concurrent_attempt.glob("pairs/*/rasterized"))[0]
    shared = validate.effective_conditions(shared_root, base.output_map(_source_metrics(shared_root)))
    tokenized = base.manifest_field(found[arm_a]["normalized"], "kit_portable_root")
    assert tokenized.startswith(base.NORMALIZE_TOKENS["kit_cache_base"] + "/") and base.manifest_field(shared["normalized"], "kit_portable_root") == tokenized


def test_dimension_checks_name_a_differing_and_a_missing_field_on_a_real_manifest(v13_isolated_attempt):
    # the arms of job 26469 flew the neutral close_up.trigger_step; a plan pinning another value through R2P_CONFIG_SET names the difference and rejects the arm, and an offered field a manifest lacks is named missing
    plan = cli.load_attempt(v13_isolated_attempt)
    block = plan[pairs.BASE_KEY]
    if pairs.DIMENSIONS_KEY not in block or "dimension_defaults" not in block:
        pytest.skip(f"plan of {v13_isolated_attempt} records no run-config dimensions")
    arm_root = Path(plan["pairs"][0]["arms"][0]["arm_root"])
    manifest = json.loads(base.output_map(_source_metrics(arm_root))["manifest"].read_text(encoding="utf-8"))
    neutral = base.dimension_checks(manifest, block[pairs.DIMENSIONS_KEY])
    assert {check["status"] for check in neutral.values()} == {base.CONDITION_MATCHED}, neutral
    path = base.DIMENSION_PATHS["close_up_trigger_step"]
    flown = base.dimension_value(manifest[base.MANIFEST_CONFIG_KEY], path)[1]
    pinned, problems = base.resolve_dimensions(block["dimension_defaults"], [(path, flown + 1200)], block["root"])
    assert problems == {} and pinned["items"]["close_up_trigger_step"]["value"] == flown + 1200
    checks = base.dimension_checks(manifest, pinned)
    assert checks["close_up_trigger_step"]["status"] == base.CONDITION_DIFFERS and [key for key, check in checks.items() if check["status"] != base.CONDITION_MATCHED] == ["close_up_trigger_step"]
    reasons: list = []
    arms._dimension_checks(manifest, pinned, reasons)
    assert len(reasons) == 1 and reasons[0].startswith(f"planned dimension close_up_trigger_step: manifest {base.MANIFEST_CONFIG_KEY}.{path} detected {flown!r} expected the planned {flown + 1200!r}")
    stripped = json.loads(json.dumps(manifest))
    head, _, leaf = path.rpartition(".")
    del base._get_path(stripped[base.MANIFEST_CONFIG_KEY], tuple(head.split(".")), None)[leaf]
    assert base.dimension_checks(stripped, block[pairs.DIMENSIONS_KEY])["close_up_trigger_step"]["status"] == base.CONDITION_MISSING


def test_a_dimension_the_manifest_predates_reads_as_its_neutral_value_on_a_real_manifest(v13_isolated_attempt):
    # the arms of job 26469 flew before capture.pt_wait existed, so a plan of their base defaults holds that field unoffered: the neutral pin matches, while a plan asking for converged differs and names the inherent value the arm flew
    plan = cli.load_attempt(v13_isolated_attempt)
    block = plan[pairs.BASE_KEY]
    arm_root = Path(plan["pairs"][0]["arms"][0]["arm_root"])
    manifest = json.loads(base.output_map(_source_metrics(arm_root))["manifest"].read_text(encoding="utf-8"))
    path = base.DIMENSION_PATHS["capture_pt_wait"]
    assert base.dimension_value(manifest[base.MANIFEST_CONFIG_KEY], path) == (False, None) and "capture_pt_wait" not in block["dimension_defaults"]
    asked, problems = base.resolve_dimensions(block["dimension_defaults"], [(path, "converged")], block["root"])
    assert "capture_pt_wait" in problems and asked["items"]["capture_pt_wait"]["offered"] is False
    check = base.dimension_checks(manifest, asked)["capture_pt_wait"]
    assert (check["status"], check["rule"], check["inherent"], check["detected"]) == (base.CONDITION_DIFFERS, base.DIMENSION_RULE_INHERENT, "frames", None)
    reasons: list = []
    arms._dimension_checks(manifest, asked, reasons)
    assert reasons == [f"planned dimension capture_pt_wait: manifest {base.MANIFEST_CONFIG_KEY}.{path} is absent and the base does not offer it, so it flew the inherent 'frames', expected the planned 'converged'"]


def test_schema_valid_reads_a_dimension_column_the_plan_predates_as_empty(v13_concurrent_attempt):
    # job 26433 exported pair_manifest before the two capture dimensions and the stop dimension joined the table and its plan records none of them, so their columns read as empty, while a missing column the plan does record stays an error
    inputs = validate.AttemptInputs(v13_concurrent_attempt)
    predated = validate.predated_dimension_columns(inputs.plan)
    assert predated == (*base.RENDER_DIMENSION_KEYS, base.STOP_DIMENSION_KEY)
    rows = inputs.table("pair_manifest")
    assert rows and all(key not in row for row in rows for key in predated)
    with pytest.raises(ValueError, match="missing column 'capture_pt_wait'"):
        schema.validate_table("pair_manifest", rows)
    assert schema.validate_table("pair_manifest", validate.lift_predated_columns(rows, predated)) == len(rows)
    stripped = [{key: value for key, value in row.items() if key != "close_up_trigger_step"} for row in rows]
    with pytest.raises(ValueError, match="missing column 'close_up_trigger_step'"):
        schema.validate_table("pair_manifest", validate.lift_predated_columns(stripped, predated))
    assert validate.predated_dimension_columns({}) == () and validate.predated_dimension_columns(None) == ()


def test_clean_memory_names_job_snapshots_of_two_jobs(v13_isolated_attempt, v13_workers_attempt, scratch_tmp_root):
    # the start snapshot of job 26469 beside the end snapshot of job 26431, the pairing a resumed run left before retire_job_files, is named instead of read as one clean window; the two real snapshots of job 26469 are not
    job = scratch_tmp_root / validate.JOB_DIR
    job.mkdir()
    start, end = (name for _, name in validate.JOB_ECC_FILES)
    shutil.copy2(v13_isolated_attempt / validate.JOB_DIR / start, job / start)
    shutil.copy2(v13_workers_attempt / validate.JOB_DIR / end, job / end)
    starts, ends = (json.loads((source / validate.JOB_DIR / name).read_text(encoding="utf-8"))["job_id"] for source, name in ((v13_isolated_attempt, start), (v13_workers_attempt, end)))
    problems = validate.ecc_attempt_problems(scratch_tmp_root, {"pairs": []})
    assert any(f"start names job {starts!r} and end names job {ends!r}" in problem for problem in problems), problems
    shutil.copy2(v13_isolated_attempt / validate.JOB_DIR / end, job / end)
    assert validate.ecc_attempt_problems(scratch_tmp_root, {"pairs": []}) == []


def test_an_earlier_job_without_an_end_snapshot_is_covered_by_its_accepted_arms(v13_reboot_attempt, scratch_tmp_root):
    # job 26524 accepted one arm with its own clean before and after snapshots and then died with the workstation's reboot, writing no end snapshot; moved to previous_jobs/ by a later run, its window names no problem, while the latest run's own missing end snapshot still does, and a fault its snapshots show would still be named
    plan = cli.load_attempt(v13_reboot_attempt)
    start_name, end_name = (name for _, name in validate.JOB_ECC_FILES)
    # job 26524's lone start snapshot sits in job/ until a later run of the attempt moves it to previous_jobs/26524_<utc>/
    folders = [v13_reboot_attempt / validate.JOB_DIR, *sorted((v13_reboot_attempt / validate.JOB_DIR / validate.PREVIOUS_JOBS_DIR).glob(f"{REBOOT_JOB_ID}_*"))]
    source = next((folder for folder in folders if (folder / start_name).is_file() and str(json.loads((folder / start_name).read_text(encoding="utf-8"))["job_id"]) == REBOOT_JOB_ID), None)
    if source is None:
        pytest.skip(f"real artifact absent: the job {REBOOT_JOB_ID} start snapshot under {v13_reboot_attempt / validate.JOB_DIR}")
    start = json.loads((source / start_name).read_text(encoding="utf-8"))
    assert not (source / end_name).exists()
    receipts = [arms.load_receipt(Path(arm["arm_root"])) for pair in plan["pairs"] for arm in pair["arms"]]
    of_job = [receipt for receipt in receipts if receipt is not None and str(receipt["slurm_job_id"]) == REBOOT_JOB_ID and receipt["accepted"] is True]
    assert of_job and all(receipt["ecc"]["problems"] == [] for receipt in of_job)
    earlier = scratch_tmp_root / validate.JOB_DIR / validate.PREVIOUS_JOBS_DIR / f"{REBOOT_JOB_ID}_20261026T142500Z"
    earlier.mkdir(parents=True)
    shutil.copy2(source / start_name, earlier / start_name)
    problems = validate.ecc_attempt_problems(scratch_tmp_root, plan)
    assert not [problem for problem in problems if validate.PREVIOUS_JOBS_DIR in problem], problems
    assert any(problem.startswith(f"job snapshots {validate.JOB_DIR}/{start_name}") for problem in problems), problems
    risen = {**start, "uncorrected_volatile": start["uncorrected_volatile"] + 1, "phase": "end"}
    (earlier / end_name).write_text(json.dumps(risen), encoding="utf-8")
    assert any(validate.PREVIOUS_JOBS_DIR in problem and "uncorrected_volatile rose" in problem for problem in validate.ecc_attempt_problems(scratch_tmp_root, plan))


def test_retire_job_files_moves_an_earlier_runs_job_files_aside(v13_isolated_attempt, scratch_tmp_root):
    # a new cli run of an attempt moves the job 26469 snapshots, run summary and the accounting rows its receipt wrote into previous_jobs/ under that job's id, and finds nothing to move the second time
    job = scratch_tmp_root / cli.JOB_DIR
    job.mkdir()
    names = (cli.ECC_START_FILE, cli.ECC_END_FILE, cli.RUN_SUMMARY_FILE, cli.SACCT_FILE)
    for name in names:
        shutil.copy2(v13_isolated_attempt / cli.JOB_DIR / name, job / name)
    previous = json.loads((job / cli.ECC_START_FILE).read_text(encoding="utf-8"))["job_id"]
    moved = cli.retire_job_files(scratch_tmp_root, "0")
    assert sorted(path.name for path in moved) == sorted(names) and not any((job / name).exists() for name in names)
    assert all(path.parent.parent == job / cli.PREVIOUS_JOBS_DIR and path.parent.name.startswith(f"{previous}_") for path in moved)
    assert cli.retire_job_files(scratch_tmp_root, "0") == [] and cli.PREVIOUS_JOBS_DIR == validate.PREVIOUS_JOBS_DIR


def test_retire_unaccepted_arms_moves_an_earlier_jobs_arm_outputs_aside(v13_isolated_attempt, scratch_tmp_root):
    # a requeued job finds a preempted arm's run directory and launcher files without an accepted receipt; the run moves them under retired_arms/ with a record, so the arm can fly again
    plan = json.loads((v13_isolated_attempt / validate.PLAN_FILE).read_text(encoding="utf-8"))
    source = Path(plan["pairs"][0]["arms"][0]["arm_root"])
    arm_root = scratch_tmp_root / "pairs" / source.parent.name / source.name
    arm_root.mkdir(parents=True)
    for name in (arms.ARGV_NAME, arms.LOG_NAME):
        shutil.copy2(source / name, arm_root / name)
    (arm_root / arms.RUN_DIR / "partial").mkdir(parents=True)
    receipt = json.loads((source / arms.RECEIPT_NAME).read_text(encoding="utf-8"))
    (arm_root / arms.RECEIPT_NAME).write_text(json.dumps({**receipt, "accepted": False, "reasons": ["status.json missing"]}), encoding="utf-8")
    untouched = scratch_tmp_root / "pairs" / source.parent.name / "never_started"
    planned = [{"run_id": "r_preempted", "arm_root": str(arm_root)}, {"run_id": "r_new", "arm_root": str(untouched)}]
    retired = cli.retire_unaccepted_arms(scratch_tmp_root, planned, "27341")
    assert [entry["run_id"] for entry in retired] == ["r_preempted"] and retired[0]["previous_accepted"] is False
    target = Path(retired[0]["to"])
    assert target.parent.parent == scratch_tmp_root / cli.RETIRED_ARMS_DIR and target.parent.name.endswith("_job27341")
    assert not any((arm_root / name).exists() for name in (arms.RUN_DIR, arms.ARGV_NAME, arms.LOG_NAME, arms.RECEIPT_NAME))
    assert (target / arms.RUN_DIR / "partial").is_dir() and (target / arms.LOG_NAME).read_bytes() == (source / arms.LOG_NAME).read_bytes()
    record = json.loads((target / cli.RETIRED_RECORD).read_text(encoding="utf-8"))
    assert record["previous_reasons"] == ["status.json missing"] and record["previous_job"] == receipt["slurm_job_id"] and record["retired_by_job"] == "27341"
    assert cli.retire_unaccepted_arms(scratch_tmp_root, planned, "27342") == []


def test_livestream_worker_ports_normalize_equal_on_a_real_manifest(v13_arm_roots, monkeypatch):
    # job 26417 flew livestream on worker 0's ports; the same manifest carrying worker 1's ports, as a second livestream worker writes it, normalizes to the same document, while any other kit argument still differs
    arm_root = v13_arm_roots["rasterized"]
    outputs = base.output_map(_source_metrics(arm_root))
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    kit_args = manifest["arguments"]["kit_args"]
    # the ports come from the knob values job 26417's version 1.2 plan sealed, read as plain JSON since version 1.3 loads only its own plans, never from the caller's environment
    snapshot = json.loads((arm_root.parents[2] / validate.PLAN_FILE).read_text(encoding="utf-8")).get("knob_snapshot") or {}
    for name in ("R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_PORT_STRIDE"):
        if snapshot.get(name) is not None:
            monkeypatch.setenv(name, str(snapshot[name]))
    first, second = arms.stream_ports(0, 2), arms.stream_ports(1, 2)
    assert f"signalPort={first['signal_port']}" in kit_args and f"streamPort={first['udp_port']}" in kit_args
    other = json.loads(json.dumps(manifest))
    other["arguments"]["kit_args"] = kit_args.replace(f"signalPort={first['signal_port']}", f"signalPort={second['signal_port']}").replace(f"streamPort={first['udp_port']}", f"streamPort={second['udp_port']}")
    stream = outputs["capture_stream"].name if outputs.get("capture_stream") is not None else ""
    left = base.normalize_manifest(manifest, arm_root, outputs["run_id"], stream)
    assert f"signalPort={base.NORMALIZE_TOKENS['stream_port']}" in left["arguments"]["kit_args"]
    assert validate.manifest_differences(left, base.normalize_manifest(other, arm_root, outputs["run_id"], stream)) == []
    widened = json.loads(json.dumps(manifest))
    widened["arguments"]["kit_args"] = kit_args.replace("/app/window/width=", "/app/window/width=1")
    assert [key for key, _, _ in validate.manifest_differences(left, base.normalize_manifest(widened, arm_root, outputs["run_id"], stream))] == ["arguments.kit_args"]


def test_matching_start_names_every_route_difference_of_real_v11_manifests(probe_arm_roots, tmp_path):
    # the livestream and headless_cameras arms of one v1.1 pair differ in stream, capture and launch arguments, and every such key is named with both values
    inputs = validate.AttemptInputs(tmp_path)
    routes = {"rasterized": probe_arm_roots["livestream"], "path_traced": probe_arm_roots["headless_cameras"]}
    pair = {"pair_id": probe_arm_roots["livestream"].parent.name, "arms": []}
    for label, arm_root in routes.items():
        metrics = _source_metrics(arm_root)
        pair["arms"].append({"arm": label, "arm_root": arm_root.as_posix(), "run_id": metrics.parent.name})
    evidence: list[str] = []
    found, differing, verified, problems = validate._compare_conditions(inputs, pair, {}, evidence)
    assert found == len(pairs.ARMS) and differing > 0 and verified == 0 and len(problems) == 1, problems
    stream_key, capture_key, runtime_key = ".".join(base.MANIFEST_FIELDS["stream"]), ".".join(base.MANIFEST_FIELDS["capture_enabled"]), ".".join(base.CAPTURE_RUNTIME_PATH)
    for key in (stream_key, capture_key, runtime_key):
        assert f"'{key}'" in problems[0], key
    assert f"{stream_key}: rasterized true versus path_traced false" in problems[0]
    assert f"{capture_key}: rasterized true versus path_traced false" in problems[0]
    # the headless manifest carries no runtime.group2_capture key at all, so that side is named absent
    assert f"{runtime_key}: rasterized {{" in problems[0] and f"versus path_traced {validate.ABSENT_TEXT}" in problems[0]
    assert f"in {differing} keys" in problems[0]
    assert len(evidence) == len(pairs.ARMS) and all(path.endswith(base.MANIFEST_FILE) for path in evidence)


def test_matching_start_holds_conditions_cells_to_each_arms_own_record(probe_arm_roots, tmp_path):
    # with the livestream run standing for both arms, a written pair_manifest digest must equal the one recomputed from that arm's manifest; the headless run's real digest stands for a stale or foreign cell
    inputs = validate.AttemptInputs(tmp_path)
    source, foreign = probe_arm_roots["livestream"], probe_arm_roots["headless_cameras"]
    run_id = _source_metrics(source).parent.name
    pid = source.parent.name
    pair = {"pair_id": pid, "arms": [{"arm": label, "arm_root": source.as_posix(), "run_id": run_id} for label in pairs.ARMS]}
    own = validate.effective_conditions(source, base.output_map(_source_metrics(source)))["sha256"]
    stale = validate.effective_conditions(foreign, base.output_map(_source_metrics(foreign)))["sha256"]
    assert own != stale
    arm_a, arm_b = pairs.ARMS
    column = validate.CONDITIONS_COLUMN

    def compare(cell_a: str, cell_b: str) -> tuple[int, list[str]]:
        """We compare the pair with the two given cells and return the cells verified and the problems."""
        found, differing, verified, problems = validate._compare_conditions(inputs, pair, {(pid, arm_a): cell_a, (pid, arm_b): cell_b}, [])
        assert found == len(pairs.ARMS) and differing == 0
        return verified, problems

    assert compare(own, own) == (2, [])
    assert compare("", "") == (0, [])
    # two equal cells that name another flight's conditions pass the agreement test and fail against each arm's own record
    verified, problems = compare(stale, stale)
    assert verified == 2 and problems == [f"pair {pid} arm {label}: pair_manifest {column} detected {stale} expected {own}, the sha256 recomputed from the arm's own normalized {base.MANIFEST_FILE}" for label in pairs.ARMS]
    # disagreeing cells are named as a pair and the wrong one against its record
    verified, problems = compare(own, stale)
    assert verified == 2 and problems == [
        f"pair {pid}: pair_manifest {column} differs between arms, {arm_a} {own} versus {arm_b} {stale}",
        f"pair {pid} arm {arm_b}: pair_manifest {column} detected {stale} expected {own}, the sha256 recomputed from the arm's own normalized {base.MANIFEST_FILE}",
    ]
    # one written cell and one empty cell leave the pair's claim half made
    verified, problems = compare(own, "")
    assert verified == 1 and problems == [f"pair {pid}: pair_manifest {column} is filled for ['{arm_a}'] and empty for ['{arm_b}']; a pair carries the digest for both arms or for neither"]


def test_effective_conditions_refuses_a_run_without_its_manifest(tmp_path):
    # a metrics folder that holds no manifest.json cannot be normalized, and the refusal names what the output map found
    metrics = tmp_path / arms.RUN_DIR / "run_x" / arms.METRICS_DIR
    metrics.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=f"no {base.MANIFEST_FILE} for arm root"):
        validate.effective_conditions(tmp_path, base.output_map(metrics))


def test_v11_arranged_attempt_fails_only_on_the_survey_it_flew(v11_attempt):
    # the GitTemu in-tree base's livestream run stands for both arms on the base it flew: every check passes but inputs_pinned, which names the regional survey the arm flew against the directional pin, and clean_memory, which names the ECC snapshots a run of 2026-10-06 never took; the launcher headers are v11 and v12, the arms' own source hashes equal the planned tree, and the scene is pinned through the lock chain from the team snapshot
    root, plan, doc = v11_attempt["root"], v11_attempt["plan"], v11_attempt["identity"]
    source_pair = v11_attempt["source_plan"]["pairs"][0]
    assert plan["pairs"][0]["pair_id"] == source_pair["pair_id"] and plan["pairs"][0]["launcher_seed"] == source_pair["launcher_seed"]
    accounting = bool(v11_attempt["sacct_rows"])
    # a version 1.2 plan that pinned regions would name survey_mode in its digest and so derive other seeds than the probe flew, so the arranged plan keeps the pin and the check names the difference
    checks = _assert_all_checks_pass(validate.run_checks(root), accounting, {**_without_ecc(v11_attempt), "inputs_pinned": _published_lines(_flown_survey_lines(plan, "regions"), root)})
    modulus = streams.seed_modulus(plan["seed_max"], plan["settings"]["episodes"])
    assert f"manifests_compared=1 manifest_keys_differing=0 seed_modulus={modulus} problems=0" in checks["matching_start"]["details"]
    # every pair_manifest conditions cell collect wrote was recomputed from its arm's own manifest
    assert f"conditions_cells_verified={len(pairs.ARMS)} " in checks["matching_start"]["details"]
    headers = v11_attempt["headers"]
    source_metrics = _source_metrics(v11_attempt["sources"]["rasterized"])
    with open(base.output_map(source_metrics)["telemetry"], newline="", encoding="utf-8") as fh:
        telemetry_header = fh.readline().rstrip("\r\n").split(",")
    assert headers["step_records"] == telemetry_header
    schema_details = checks["schema_valid"]["details"]
    assert f"step_records launcher_columns={len(headers['step_records'])} header_sha256={base.header_sha256(telemetry_header)[:16]}" in schema_details
    assert f"episode_records launcher_columns={len(headers['episode_records'])}" in schema_details
    manifest = json.loads((source_metrics / base.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert f"telemetry_schema=['{manifest['telemetry_schema']}']" in schema_details and f"episode_schema=['{manifest['episode_schema']}']" in schema_details
    pinned = checks["inputs_pinned"]["details"]
    pointer = doc["inputs"]["scene"]["pointers"][0]
    chain = pointer["chain"]
    rewritten = sum(1 for hop in chain if hop["source_sha256"] and hop["sha256"] != hop["source_sha256"])
    # whether the flown scene version is still current is read from the live asset tree, never frozen: Group 1 published JWST v3 over the v2 these arms flew on 2026-10-26 (D-apmc5-699, D-apmc5-702)
    live_current = os.path.realpath(Path(pointer["version_path"]).parent.parent / "current") == os.path.realpath(pointer["version_path"])
    assert pointer["resolution_method"] == base.METHOD_LOCK_CHAIN and pointer["resolved_is_current"] is live_current and rewritten >= 1
    assert f"scene_version={pointer['version_path']} scene_method={base.METHOD_LOCK_CHAIN} scene_hops={len(chain)} scene_is_current={'true' if live_current else 'false'}" in pinned
    if not live_current:
        # a retired version is flagged in the check's details rather than failing it (README section 12); this attempt fails inputs_pinned only on the survey it flew
        assert "the run composed a retired asset version" in pinned
    assert _published(f"main_entry={doc['inputs']['scene']['main_entry']} factory_root_effective={doc['inputs']['factory_root_effective']} arms_cross_checked=2", root) in pinned
    assert "scene_entry_compared={'same_path+content': 2}" in pinned and f"base_tree={validate.BASE_TREE_FILE}" in pinned
    assert "profile_pins=4 " in pinned and "pin_check_mismatches=0" in pinned
    assert f"flag: the run composed {pointer['pointer_path']}, a team snapshot copy outside the published version {pointer['version_path']}, which it reaches through {len(chain)} lock hop(s)" in pinned
    assert f"{rewritten} of them are rewritten copies" in pinned and ("retired asset version" in pinned) is not live_current
    if not accounting:
        pytest.skip(f"sacct returned no rows for job {v11_attempt['job_id']}, so the accounting verdict stays provisional; the other checks were judged above")
    export_check = checks["clean_headless_export"]["details"]
    assert f"sacct_rows={len(v11_attempt['sacct_rows'])} states=['{validate.SACCT_COMPLETED}']" in export_check and "accepted=2" in export_check


def test_v1_arranged_attempt_passes_every_check_but_ecc_and_the_group2_republish(v1_attempt, factory_pin_drift, old_base_factory_root):
    # change plan W09 acceptance, kept as a historical lane: the v1 proof pair arranged under a v2 plan on the GitLab base passes every check, the normalized manifests included, except clean_memory, which names the ECC snapshots a run of 2026-10-04 never took, and, while Group 2's live Factory differs from that base's pin, inputs_pinned, which names each drifted file
    root, plan, doc = v1_attempt["root"], v1_attempt["plan"], v1_attempt["identity"]
    v1_pair = v1_attempt["v1_plan"]["pairs"][0]
    assert plan["pairs"][0]["pair_id"] == v1_pair["pair_id"] and plan["pairs"][0]["launcher_seed"] == v1_pair["launcher_seed"]
    assert plan["scenario_digest"] == v1_attempt["v1_plan"]["scenario_digest"]
    drifted = factory_pin_drift(v1_attempt["probed"]["profile"], old_base_factory_root)
    named = {"inputs_pinned": [*(f"{name}: " for name in drifted), *(f"identity.json pin_check: {name}: " for name in drifted), f"pin_check_mismatches={len(drifted)}"]} if drifted else {}
    checks = _assert_all_checks_pass(validate.run_checks(root), failing=_without_ecc(v1_attempt), named=named)
    modulus = streams.seed_modulus(plan["seed_max"], plan["settings"]["episodes"])
    assert f"conditions_cells_verified={len(pairs.ARMS)} arms_compared=1 manifests_compared=1 manifest_keys_differing=0 seed_modulus={modulus} problems=0" in checks["matching_start"]["details"]
    assert sum(1 for path in checks["matching_start"]["evidence"] if path.endswith(base.MANIFEST_FILE)) == len(pairs.ARMS)
    headers = v1_attempt["headers"]
    schema_details = checks["schema_valid"]["details"]
    assert f"step_records launcher_columns={len(headers['step_records'])} header_sha256={base.header_sha256(headers['step_records'])[:16]}" in schema_details
    assert f"episode_records launcher_columns={len(headers['episode_records'])}" in schema_details
    pinned = checks["inputs_pinned"]["details"]
    pointer = doc["inputs"]["scene"]["pointers"][0]
    assert pointer["resolution_method"] != base.METHOD_LOCK_CHAIN and pointer["resolved_is_current"] is False
    assert f"scene_version={pointer['version_path']} scene_method={pointer['resolution_method']} scene_hops=0 scene_is_current=false current_version={pointer['current_version_path']}" in pinned
    assert f"flag: the legacy scene pointer resolved {pointer['pointer_path']} to {pointer['version_path']} while current is {pointer['current_version_path']}" in pinned
    assert "team snapshot copy" not in pinned and "lock_pins=0 " in pinned and f"pin_check_mismatches={len(drifted)}" in pinned
    # the v1 arms flew from the GitLab clone at e62cbf7 while the plan and identity describe the worktree of that commit: the entry agrees relative to each root and every source hash the arms recorded equals the planned tree
    assert "scene_entry_compared={'base_relative+content': 2}" in pinned and f"base_tree={validate.BASE_TREE_FILE}" in pinned
    # the GitLab base writes no survey or delay field and records no valve model, so the inherent directional pin and the neutral values are not recorded or matched
    assert "conditions_compared={'matched': 2, 'not_recorded': 8}" in pinned
    assert _published(f"main_entry={doc['inputs']['scene']['main_entry']} factory_root_effective={doc['inputs']['factory_root_effective']} arms_cross_checked=2", root) in pinned
    assert f"sacct_rows={len(v1_attempt['sacct_rows'])} states=['{validate.SACCT_COMPLETED}']" in checks["clean_headless_export"]["details"]


def _relink_metrics_without(arm: dict, skipped: str) -> tuple[Path, Path]:
    """We replace one arm's metrics link with a real folder of links to every file of the same run but SKIPPED, returning the link and its target to restore."""
    link = Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR
    target = Path(os.readlink(link))
    link.unlink()
    link.mkdir()
    for entry in sorted(target.iterdir()):
        if entry.name != skipped:
            (link / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    return link, target


def _with_edited_manifests(attempt: dict, edit) -> list[Path]:
    """We replace each arm's metrics link with a real folder of links to the same files and an edited copy of manifest.json, returning the links to restore."""
    replaced = []
    for arm in attempt["plan"]["pairs"][0]["arms"]:
        link, target = _relink_metrics_without(arm, base.MANIFEST_FILE)
        manifest = json.loads((target / base.MANIFEST_FILE).read_text(encoding="utf-8"))
        export.atomic_write_json(link / base.MANIFEST_FILE, edit(arm["arm"], manifest))
        replaced.append((link, target))
    return replaced


def _restore_links(replaced) -> None:
    """We put each arm's metrics link back after an edited-manifest test."""
    for link, target in replaced:
        shutil.rmtree(link)
        link.symlink_to(target, target_is_directory=True)


def test_matching_start_names_a_manifest_key_swapped_between_arms(v1_attempt, factory_pin_drift, old_base_factory_root):
    # change plan W09 acceptance: one real non-volatile value swapped between the two v1 manifests in a scratch copy fails matching_start naming the key while every other check keeps its verdict on the unedited attempt; a swapped volatile key does not
    arm_a, arm_b = pairs.ARMS
    sources = {label: json.loads((_source_metrics(v1_attempt["sources"][label]) / base.MANIFEST_FILE).read_text(encoding="utf-8")) for label in pairs.ARMS}
    parent, leaf = SWAPPED_KEY
    values = {label: sources[label][parent][leaf] for label in pairs.ARMS}
    assert values[arm_a] != values[arm_b]

    def swap(key_path):
        """We return an edit that gives each arm the other arm's real value at KEY_PATH."""
        def edit(label, manifest):
            other = arm_b if label == arm_a else arm_a
            node, source = manifest, sources[other]
            for key in key_path[:-1]:
                node, source = node[key], source[key]
            node[key_path[-1]] = source[key_path[-1]]
            return manifest
        return edit

    replaced = _with_edited_manifests(v1_attempt, swap(SWAPPED_KEY))
    try:
        checks = _by_name(validate.run_checks(v1_attempt["root"]))
    finally:
        _restore_links(replaced)
    start = checks["matching_start"]
    key = ".".join(SWAPPED_KEY)
    cells = {row["arm"]: row[validate.CONDITIONS_COLUMN] for row in records.read_csv_rows(v1_attempt["root"] / validate.EXPORTS_DIR / "pair_manifest.csv")}
    assert start["status"] == validate.STATUS_FAIL
    assert "manifests_compared=1 manifest_keys_differing=1" in start["details"] and "problems=3" in start["details"]
    assert f"normalized {base.MANIFEST_FILE} differs between arms in 1 keys ['{key}']: {key}: {arm_a} {json.dumps(values[arm_b])} versus {arm_b} {json.dumps(values[arm_a])}" in start["details"]
    # the conditions cells collect wrote from the unedited manifests no longer match either edited arm's own record
    for label in pairs.ARMS:
        assert f"arm {label}: pair_manifest {validate.CONDITIONS_COLUMN} detected {cells[label]} expected " in start["details"]
    # the arranged v1 run took no ECC snapshot, and while Group 2's live Factory differs from the GitLab base's pin inputs_pinned names it, neither of which the swap touches
    drifted = factory_pin_drift(v1_attempt["probed"]["profile"], old_base_factory_root)
    ecc_lines = _without_ecc(v1_attempt)["clean_memory"]
    for name in validate.CHECK_NAMES:
        if name == "clean_memory":
            assert checks[name]["status"] == validate.STATUS_FAIL and f" problems={len(ecc_lines)}" in checks[name]["details"], checks[name]["details"]
        elif name == "inputs_pinned" and drifted:
            assert checks[name]["status"] == validate.STATUS_FAIL and all(f"identity.json pin_check: {record}: " in checks[name]["details"] for record in drifted), checks[name]["details"]
        elif name not in ("matching_start", "truth_firewall"):
            assert checks[name]["status"] == validate.STATUS_PASS, f"{name}: {checks[name]['details']}"
    replaced = _with_edited_manifests(v1_attempt, swap((VOLATILE_KEY,)))
    try:
        start = _by_name(validate.run_checks(v1_attempt["root"]))["matching_start"]
    finally:
        _restore_links(replaced)
    assert start["status"] == validate.STATUS_PASS and "manifest_keys_differing=0" in start["details"], start["details"]


def test_schema_valid_holds_pair_manifest_to_the_written_launcher_header(v11_attempt):
    # a pair_manifest row whose telemetry header digest names another real header fails with detected and expected side by side
    root = v11_attempt["root"]
    path = root / validate.EXPORTS_DIR / "pair_manifest.csv"
    expected = base.header_sha256(v11_attempt["headers"]["step_records"])
    with _restored(path):
        rows = records.read_csv_rows(path)
        other = rows[0]["episode_header_sha256"]
        rows[0]["telemetry_header_sha256"] = other
        export.write_csv(path, rows, schema.columns("pair_manifest"))
        check = _by_name(validate.run_checks(root))["schema_valid"]
    assert check["status"] == validate.STATUS_FAIL
    assert f"table step_records: pair_manifest row pair {rows[0]['pair_id']} arm {rows[0]['arm']} (accepted true) telemetry_header_sha256 detected {other} expected {expected}" in check["details"]
    assert "problems=1" in check["details"]


def test_schema_valid_refuses_a_step_table_without_a_required_launcher_column(v11_attempt):
    # a step table written without the launcher's seed column is refused by name, and the header digest problem follows from the header it then carries
    root = v11_attempt["root"]
    path = root / validate.EXPORTS_DIR / "step_records.csv"
    with _restored(path):
        rows = records.read_csv_rows(path)
        header = [column for column in validate.AttemptInputs(root).header("step_records") if column != "seed"]
        export.write_csv(path, [{column: row[column] for column in header} for row in rows], header)
        checks = _by_name(validate.run_checks(root))
    check = checks["schema_valid"]
    assert check["status"] == validate.STATUS_FAIL
    assert "table step_records: table step_records: launcher header of" in check["details"] and "lacks required columns ['seed']" in check["details"]
    # the checks that read launcher columns by name report the unreadable header instead of failing the whole report
    for name in ("matching_start", "modes_distinguishable"):
        assert checks[name]["status"] == validate.STATUS_FAIL
        assert "step_records.csv header: table step_records: launcher header of" in checks[name]["details"] and "lacks required columns ['seed']" in checks[name]["details"]


def test_inputs_pinned_cross_checks_the_effective_factory_root_and_scene_entry(v11_attempt):
    # an identity hashed at the Factory alias the probe requested, not the snapshot the base loaded, and one hashed for another scene mode, are each refused against every arm's manifest
    root, plan, probed = v11_attempt["root"], v11_attempt["plan"], v11_attempt["probed"]
    argv = base.launcher_args(json.loads((v11_attempt["sources"]["rasterized"] / arms.ARGV_NAME).read_text(encoding="utf-8"))["argv"])
    requested = argv[argv.index(base.FACTORY_ROOT_FLAG) + 1]
    effective = plan["base"]["dry_validation"]["factory_root_effective"]
    assert requested != effective
    path = root / validate.IDENTITY_FILE
    field = ".".join(base.MANIFEST_FIELDS["factory_root_effective"])
    with _restored(path):
        identity.write_identity(path, _identity_document(plan, probed, plan["settings"], requested, requested))
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
        # the expected lines are rendered against this identity; the Factory alias and snapshot are team paths, so they stay as written
        expected = [_published(f"arm {label}: manifest {field} detected '{effective}' expected the identity's effective Factory root {requested}", root) for label in pairs.ARMS]
    assert check["status"] == validate.STATUS_FAIL
    for line in expected:
        assert line in check["details"]
    assert requested in expected[0] and effective in expected[0] and "${R2P_FACTORY_ROOT}" not in check["details"]
    modes = [mode for mode in sorted(probed["profile"]["scene_files"]) if mode != plan["settings"]["group1_scene_mode"]]
    other_mode = modes[0]
    with _restored(path):
        other = _identity_document(plan, probed, {**plan["settings"], "group1_scene_mode": other_mode}, effective, "")
        identity.write_identity(path, other)
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
    field = ".".join(base.MANIFEST_FIELDS["scene_source_usd"])
    # the probe arm flew from another clone, so its manifest names the entry under that clone's base root, which it records through its --scene-usd default
    manifest = json.loads(Path(records.find_run_dir(v11_attempt["sources"]["rasterized"])["manifest"]).read_text(encoding="utf-8"))
    flown, flown_root = base.manifest_field(manifest, "scene_source_usd"), base.manifest_base_root(manifest)
    other_entry, other_root = other["inputs"]["scene"]["main_entry"], other["inputs"]["base_root"]
    flown_relative, other_relative = Path(flown).relative_to(flown_root).as_posix(), Path(other_entry).relative_to(other_root).as_posix()
    assert flown_relative != other_relative
    assert check["status"] == validate.STATUS_FAIL
    assert _published(f"arm rasterized: manifest {field} detected '{flown}' expected the identity's main scene entry {other_entry}; base-relative '{flown_relative}' under the arm's base root {flown_root} (manifest arguments.scene_usd) against '{other_relative}' under the identity's base root {other_root}", root) in check["details"]
    assert f"/home/{getpass.getuser()}" not in check["details"]
    # with the identity restored only the survey the probe flew remains
    restored = _by_name(validate.run_checks(root))["inputs_pinned"]
    assert restored["status"] == validate.STATUS_FAIL and f"problems={len(pairs.ARMS)}" in restored["details"]
    assert all(line in restored["details"] for line in _published_lines(_flown_survey_lines(plan, "regions"), root))


def test_inputs_pinned_holds_each_arms_own_source_hashes_to_the_planned_tree(probed, base_root, probe_arm_roots, module_scratch, monkeypatch):
    # the v1.1 probe arm flew the GitTemu in-tree base; arranged under a plan, identity and tree of this clone's in-tree base its scene entry agrees relative to each base root, but the source hashes its own manifest recorded differ from the planned tree in real files, which inputs_pinned names with both roots
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}, not this clone's in-tree base")
    source = probe_arm_roots["livestream"]
    source_plan = json.loads((source.parents[2] / validate.PLAN_FILE).read_text(encoding="utf-8"))
    manifest = json.loads((_source_metrics(source) / base.MANIFEST_FILE).read_text(encoding="utf-8"))
    flown_root, sources = base.manifest_base_root(manifest), manifest[base.MANIFEST_SOURCES_KEY]
    differing = sorted(relative for relative, sha in sources.items() if probed["tree"][base.TREE_ENTRIES_KEY].get(relative) != sha)
    if not differing:
        pytest.skip(f"the base the probe flew, {flown_root}, holds the same sources as {base_root.path}, so no difference exists to name")
    _clear(monkeypatch)
    monkeypatch.setenv("R2P_MAX_STEPS", str(source_plan["settings"]["max_steps"]))
    attempt = _arranged_attempt(module_scratch, probed, {label: source for label in pairs.ARMS}, [], "v11_on_this_clone")
    check = _by_name(validate.run_checks(attempt["root"]))["inputs_pinned"]
    assert check["status"] == validate.STATUS_FAIL
    assert "scene_entry_compared={'base_relative+content': 2}" in check["details"]
    field = ".".join(base.MANIFEST_FIELDS["scene_source_usd"])
    entry = base.manifest_field(manifest, "scene_source_usd")
    for pair in attempt["plan"]["pairs"]:
        for arm in pair["arms"]:
            line = f"pair {pair['pair_id']} arm {arm['arm']}: manifest {field} detected {entry!r} expected the identity's main scene entry {attempt['identity']['inputs']['scene']['main_entry']}; the arm flew from {flown_root} (manifest arguments.scene_usd) and its manifest {base.MANIFEST_SOURCES_KEY} lists {len(differing)} of {len(sources)} files whose sha256 differs from the plan's {validate.BASE_TREE_FILE} of {base_root.path.as_posix()}: {differing[:8]}"
            assert _published(line, attempt["root"]) in check["details"]


def test_inputs_pinned_names_an_absent_foreign_or_unreadable_base_tree(v11_attempt, base_root):
    # the plan-time tree is the only record of the code the plan validated, so its absence, a real tree of another base, or a truncated copy each fail inputs_pinned by name instead of passing or raising
    root, plan = v11_attempt["root"], v11_attempt["plan"]
    sidecar = root / validate.BASE_TREE_FILE
    with _restored(sidecar):
        original = sidecar.read_bytes()
        sidecar.unlink()
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
        assert check["status"] == validate.STATUS_FAIL and f"{validate.BASE_TREE_FILE} is absent from the attempt root" in check["details"]
        other = base.tree_digest(base_root)
        assert other["sha256"] != plan["base"]["tree_sha256"]
        export.atomic_write_json(sidecar, other)
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
        assert check["status"] == validate.STATUS_FAIL
        assert f"{validate.BASE_TREE_FILE} records tree {other['sha256']} with {other['files']} entries, detected against the plan's tree_sha256 {plan['base']['tree_sha256']}" in check["details"]
        # a copy cut short in transfer
        sidecar.write_bytes(original[: len(original) // 2])
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
        assert check["status"] == validate.STATUS_FAIL and "is unreadable: ValueError:" in check["details"]


def test_inputs_pinned_matches_by_suffix_only_without_a_recorded_root(v1_attempt, v11_base_root, factory_pin_drift, old_base_factory_root):
    # an arm that recorded no base root is matched by the suffix of its entry, adding no problem to the Group 2 drift the GitLab base may carry; one whose recorded root does not hold its entry is refused naming that root rather than matched by suffix; an argv record cut short is named, never raised
    root = v1_attempt["root"]
    field = ".".join(base.MANIFEST_FIELDS["arguments_scene_usd"])
    entry = base.manifest_field(json.loads((_source_metrics(v1_attempt["sources"]["rasterized"]) / base.MANIFEST_FILE).read_text(encoding="utf-8")), "scene_source_usd")

    def without_root(_label, manifest):
        """We drop the --scene-usd default the root is read from."""
        manifest["arguments"].pop("scene_usd")
        return manifest

    def elsewhere(_label, manifest):
        """We record the GitTemu clone's base as the arm's root, a real base root that does not hold the entry the arm names."""
        manifest["arguments"]["scene_usd"] = v11_base_root.path.joinpath(*base.BASE_ROOT_ANCHOR).as_posix()
        return manifest

    replaced = _with_edited_manifests(v1_attempt, without_root)
    try:
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
    finally:
        _restore_links(replaced)
    drifted = factory_pin_drift(v1_attempt["probed"]["profile"], old_base_factory_root)
    # each drifted Factory pin is one identity_records row and one pin_check line, and the suffix match adds none
    assert check["status"] == (validate.STATUS_FAIL if drifted else validate.STATUS_PASS) and f" problems={2 * len(drifted)}" in check["details"], check["details"]
    assert "scene_entry_compared={'suffix+content': 2}" in check["details"]
    replaced = _with_edited_manifests(v1_attempt, elsewhere)
    try:
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
    finally:
        _restore_links(replaced)
    assert check["status"] == validate.STATUS_FAIL and "scene_entry_compared={'unrooted': 2}" in check["details"]
    assert _published(f"; the path lies under none of the base roots the arm recorded ['{v11_base_root.path.as_posix()} (manifest {field})'], so it is not compared by suffix", root) in check["details"]
    assert entry and _published(entry, root) in check["details"]
    # the real argv record of the source arm, cut short in transfer, beside each arranged arm
    real = (v1_attempt["sources"]["rasterized"] / arms.ARGV_NAME).read_bytes()
    written = []
    try:
        for arm in v1_attempt["plan"]["pairs"][0]["arms"]:
            target = Path(arm["arm_root"]) / arms.ARGV_NAME
            target.write_bytes(real[: len(real) // 2])
            written.append(target)
        check = _by_name(validate.run_checks(root))["inputs_pinned"]
    finally:
        for target in written:
            target.unlink(missing_ok=True)
    assert check["status"] == validate.STATUS_FAIL and check["details"].count(f"{arms.ARGV_NAME} is unreadable: ValueError:") == len(pairs.ARMS)


def test_validate_command_refuses_unreadable_inputs_in_one_line(v1_attempt, capsys):
    # an accounting file cut short in transfer stops the checks, which the validate command reports as one refusal line with exit 3, never a traceback
    root = v1_attempt["root"]
    sacct = root / validate.JOB_DIR / validate.SACCT_FILE
    with _restored(sacct):
        sacct.write_bytes(sacct.read_bytes()[:40])
        assert cli.main(["validate", "--attempt", root.as_posix()]) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert f"validate refuses attempt={root}: the acceptance checks could not read their inputs: ValueError: {sacct} is not valid JSON" in out
    assert "Traceback" not in out


@needs_sacct
def test_clean_headless_export_reads_real_accounting(v11_attempt):
    # with accepted receipts the verdict follows the accounting alone: a completed job passes although the arranged run took no ECC snapshot, which clean_memory names instead, a job with a cancelled step fails by step id, and the accounting file joins the evidence
    root = v11_attempt["root"]
    path = root / validate.JOB_DIR / validate.SACCT_FILE
    completed = slurm.sacct_rows(COMPLETED_JOB)
    if not completed:
        pytest.skip(f"sacct returned no rows for job {COMPLETED_JOB}")
    cancelled = slurm.sacct_rows(CANCELLED_SAMPLER_JOB)
    original = path.read_bytes() if path.is_file() else None
    try:
        export.atomic_write_json(path, completed)
        report = _by_name(validate.run_checks(root))
        check, memory = report["clean_headless_export"], report["clean_memory"]
        assert check["status"] == validate.STATUS_PASS and " problems=0" in check["details"], check["details"]
        ecc_lines = _without_ecc(v11_attempt)["clean_memory"]
        assert memory["status"] == validate.STATUS_FAIL and f" problems={len(ecc_lines)}" in memory["details"] and all(line in memory["details"] for line in ecc_lines), memory["details"]
        assert f"sacct_rows={len(completed)} states=['{validate.SACCT_COMPLETED}']" in check["details"]
        assert f"{validate.JOB_DIR}/{validate.SACCT_FILE}" in check["evidence"]
        if all(row[validate.SACCT_STATE_COLUMN] == validate.SACCT_COMPLETED for row in cancelled):
            pytest.skip(f"job {CANCELLED_SAMPLER_JOB} shows no non-completed step in this accounting database")
        export.atomic_write_json(path, cancelled)
        check = _by_name(validate.run_checks(root))["clean_headless_export"]
        assert check["status"] == validate.STATUS_FAIL
        assert f"sacct row {CANCELLED_SAMPLER_JOB}.1: State detected" in check["details"]
        assert "accepted=2" in check["details"]
    finally:
        if original is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(original)


def test_clean_headless_export_rejected_receipt_fails_before_accounting(scratch_tmp_root, probed, base_root, probe_arm_roots, monkeypatch):
    # the headless_cameras probe arm, which the base flew without capture, is rejected by the real verifier and fails the check while the accounting is still absent
    if base_root.source != base.SOURCE_IN_TREE:
        pytest.skip(f"base under test comes from R2P_BASE_ROOT={base_root.path}, not the in-tree base the v1.1 probe flew")
    source_plan = json.loads((probe_arm_roots["livestream"].parents[2] / validate.PLAN_FILE).read_text(encoding="utf-8"))
    monkeypatch.setenv("R2P_MAX_STEPS", str(source_plan["settings"]["max_steps"]))
    plan = _write_plan(scratch_tmp_root / "rejected_arm", probed, "rejected_arm")
    arm_a = _link_run(plan, "rasterized", probe_arm_roots["livestream"])
    arm_b = _link_metrics(plan, "path_traced", _source_metrics(probe_arm_roots["headless_cameras"]))
    assert _write_verified_receipt(plan, arm_a, probe_arm_roots["livestream"])["accepted"] is True
    rejected = _write_verified_receipt(plan, arm_b, probe_arm_roots["headless_cameras"])
    assert rejected["accepted"] is False and rejected["reasons"]
    check = _by_name(validate.run_checks(scratch_tmp_root / "rejected_arm"))["clean_headless_export"]
    assert check["status"] == validate.STATUS_FAIL
    assert "in the receipts decide the verdict before accounting" in check["details"]
    assert "arm path_traced: receipt accepted=False" in check["details"] and "accepted=1" in check["details"]


def test_modes_distinguishable_cross_checks_replay_step_and_frame_rows(v11_attempt):
    # replay step rows without replay frame rows, and replay frame rows without replay step rows, each fail by name instead of passing on one table alone
    root = v11_attempt["root"]
    exports = root / validate.EXPORTS_DIR
    frame_path, step_path = exports / "frame_records.csv", exports / "step_records.csv"
    tables = v11_attempt["tables"]
    with _restored(frame_path, step_path):
        replay_frames = sum(1 for row in records.read_csv_rows(frame_path) if row["mode"] == validate.REPLAY_MODE)
        kept = _rewrite_table(root, "frame_records", lambda row: row["mode"] != validate.REPLAY_MODE)
        assert replay_frames > 0 and kept == tables["frame_records"] - replay_frames
        check = _by_name(validate.run_checks(root))["modes_distinguishable"]
        assert check["status"] == validate.STATUS_FAIL
        assert "replay step rows but no replay frame rows name a captured step" in check["details"]
    with _restored(frame_path, step_path):
        replay_steps = sum(1 for row in records.read_csv_rows(step_path) if row["mode"] == validate.REPLAY_MODE)
        kept = _rewrite_table(root, "step_records", lambda row: row["mode"] != validate.REPLAY_MODE)
        assert replay_steps > 0 and kept == tables["step_records"] - replay_steps
        check = _by_name(validate.run_checks(root))["modes_distinguishable"]
        assert check["status"] == validate.STATUS_FAIL
        assert "step_records.csv holds no replay row for this arm and episode" in check["details"]
        assert "replay_step_groups=0 replay_frame_groups=1" in check["details"]


def test_modes_distinguishable_refuses_replay_row_at_uncaptured_step(v11_attempt):
    # a replay step row moved to a cadence step that no frame was captured for is named with the captured steps it should have matched
    root = v11_attempt["root"]
    plan = v11_attempt["plan"]
    path = root / validate.EXPORTS_DIR / "step_records.csv"
    capture_every = int(plan["settings"]["capture_every"])
    header = validate.AttemptInputs(root).header("step_records")
    with _restored(path):
        rows = records.read_csv_rows(path)
        replay = sorted(int(row["step"]) for row in rows if row["mode"] == validate.REPLAY_MODE)
        assert len(replay) >= 2, replay
        moved_from = replay[-1]
        uncaptured = int(plan["settings"]["max_steps"]) + capture_every
        for row in rows:
            if row["mode"] == validate.REPLAY_MODE and int(row["step"]) == moved_from:
                row["step"] = str(uncaptured)
        export.write_csv(path, rows, header)
        check = _by_name(validate.run_checks(root))["modes_distinguishable"]
    assert check["status"] == validate.STATUS_FAIL
    detected = replay[:-1] + [uncaptured]
    assert f"replay step rows detected {detected} but the captured steps at or above 1 are {replay}" in check["details"]
    assert f"1 rows at uncaptured steps first {uncaptured}" in check["details"] and f"1 captured steps without a replay row first {moved_from}" in check["details"]


# the 1-worker v3 ladder attempt of Slurm job 27323: three accepted closed_loop_null pairs of one 2400-step episode, every arm ended at its timeout
LADDER_ATTEMPT = Path(os.environ.get("R2P_TEST_GATE_LADDER_ATTEMPT") or f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")


class _StopOnInputs:
    """The ladder attempt's real plan and export tables under a plan record that pins stop_on_coverage_target on, with episode_records rows changed by EDIT, for the per-episode step ranges of modes_distinguishable."""

    def __init__(self, edit=None, tables=("step_records", "frame_records", "episode_records")):
        real = validate.AttemptInputs(LADDER_ATTEMPT)
        self._real = real
        self.root, self.exports, self.plan_path = real.root, real.exports, real.plan_path
        self.plan = copy.deepcopy(real.plan)
        items = self.plan[pairs.BASE_KEY][pairs.DIMENSIONS_KEY]["items"]
        items[base.STOP_DIMENSION_KEY] = {"path": base.STOP_DIMENSION_KEY, "neutral": False, "value": True, "source": base.DIMENSION_SOURCE_CONFIG_SET, "offered": True, "base_default": False}
        self._tables = {name: [dict(row) for row in real.table(name)] for name in tables}
        for row in self._tables.get("episode_records", []):
            (edit or (lambda row: None))(row)

    def table(self, name):
        return self._tables.get(name)

    def table_path(self, name):
        return self._real.table_path(name) if name in self._tables else self.root / "absent" / f"{name}.csv"

    def header(self, name):
        return self._real.header(name)


def test_modes_distinguishable_expects_each_episodes_flown_steps_under_a_stop_on_plan():
    # a stop-on plan reads each arm's flown steps from episode_records: the ladder's arms all ended at their timeout, so 1..2400 still passes; an episode row ending mission_success
    # at step 1500 makes 1..1500 the expected rows of that arm, which the real 2400 rows then fail by name; without episode_records the check does not run
    if not (LADDER_ATTEMPT / "exports" / "episode_records.csv").is_file():
        pytest.skip(f"real artifact absent: {LADDER_ATTEMPT}")
    assert validate.check_modes_distinguishable(_StopOnInputs())["status"] == validate.STATUS_PASS
    victim = validate.AttemptInputs(LADDER_ATTEMPT).plan["pairs"][0]["pair_id"]

    def stop_at_1500(row):
        if row["pair_id"] == victim and row["arm"] == pairs.ARMS[0] and row["mode"] == "closed_loop_null":
            row.update({"termination_reason": base.STOP_END_REASON, "steps": "1500", "duration_s": "150.00000223517418", "time_to_coverage_target_s": "150.00000223517418"})

    result = validate.check_modes_distinguishable(_StopOnInputs(stop_at_1500))
    assert result["status"] == validate.STATUS_FAIL and result["details"].count("problems=1:") == 1
    assert f"pair {victim} arm rasterized episode 1: closed_loop_null steps detected 2400 (min 1 max 2400) expected 1500 steps 1..1500, the episode's flown steps under stop_on_coverage_target; missing 0 first None; extra 900 first 1501" in result["details"]

    def last_step_stop(row):
        if row["pair_id"] == victim and row["arm"] == pairs.ARMS[0] and row["mode"] == "closed_loop_null":
            row.update({"termination_reason": base.STOP_END_REASON, "time_to_coverage_target_s": "nan"})

    named = validate.check_modes_distinguishable(_StopOnInputs(last_step_stop))
    assert named["status"] == validate.STATUS_FAIL and f"pair {victim} arm rasterized: episode 1 ended mission_success at steps 2400, expected 1 .. 2399" in named["details"]
    absent = validate.check_modes_distinguishable(_StopOnInputs(tables=("step_records", "frame_records")))
    assert absent["status"] == validate.STATUS_NOT_RUN and "episode_records" in absent["details"]


def _write_divergence(root: Path, plan: dict, arm_a: dict, arm_b: dict) -> dict:
    """We compare the two linked arms' telemetry, located through the output map, at the documented tolerance and write divergence.csv."""
    inputs = validate.AttemptInputs(root)
    path_a, path_b = inputs.telemetry_path(arm_a), inputs.telemetry_path(arm_b)
    tolerance = divergence.divergence_tolerance()
    result = divergence.compare_steps(records.read_csv_rows(path_a), records.read_csv_rows(path_b), tolerance)
    row = divergence.divergence_row(plan["pairs"][0]["pair_id"], plan["mode"], arm_a["arm"], arm_b["arm"], result, tolerance, divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b))
    export.write_csv(root / validate.EXPORTS_DIR / "divergence.csv", [row], schema.columns("divergence"))
    return result


def test_run_checks_different_scene_pair_fails_null_control(scratch_tmp_root, monkeypatch, probed, simple_nocapture_run_root, old_group1_run_roots):
    # the simple-scene versus group1-scene telemetry fails the null control with the hash and step named, while the trace row itself is well formed
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "scene_mismatch"
    plan = _write_plan(root, probed, "scene_mismatch")
    arm_a = _link_metrics(plan, "rasterized", simple_nocapture_run_root / arms.METRICS_DIR)
    arm_b = _link_metrics(plan, "path_traced", old_group1_run_roots[1] / arms.METRICS_DIR)
    result = _write_divergence(root, plan, arm_a, arm_b)
    assert result["divergence_detected"] is True and result["first_divergence_step"] == 1
    report = validate.run_checks(root)
    checks = _by_name(report)
    null = checks["null_control"]
    assert null["status"] == validate.STATUS_FAIL
    assert "telemetry data sha256 differ" in null["details"]
    assert "divergence_detected true at step 1" in null["details"]
    assert "standoff_error_m" in null["details"]
    # the output map found each telemetry file under the attempt by basename, so the evidence is relative
    assert sum(1 for path in null["evidence"] if path.endswith(records.TELEMETRY_FILE) and path.startswith("pairs/")) == 2
    assert checks["divergence_trace"]["status"] == validate.STATUS_PASS, checks["divergence_trace"]["details"]
    assert "detected=1" in checks["divergence_trace"]["details"]
    for name in ("matching_start", "modes_distinguishable", "clean_headless_export", "clean_memory", "frame_pairing", "schema_valid", "inputs_pinned"):
        assert checks[name]["status"] == validate.STATUS_NOT_RUN, name
    assert report["overall"] == validate.OVERALL_FAIL


def test_null_control_not_run_when_the_output_map_finds_no_telemetry(scratch_tmp_root, monkeypatch, probed, old_group1_run_roots):
    # an arm with no launcher outputs leaves the null control not run, naming the metrics folder and what the output map found
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "one_arm_only"
    plan = _write_plan(root, probed, "one_arm_only")
    arm_a = _link_metrics(plan, "rasterized", old_group1_run_roots[1] / arms.METRICS_DIR)
    arm_b = _link_metrics(plan, "path_traced", old_group1_run_roots[0] / arms.METRICS_DIR)
    _write_divergence(root, plan, arm_a, arm_b)
    absent = validate.AttemptInputs(root).metrics_dir(arm_b)
    absent.unlink()
    check = _by_name(validate.run_checks(root))["null_control"]
    assert check["status"] == validate.STATUS_NOT_RUN
    assert f"{absent.relative_to(root).as_posix()} telemetry (output map found missing)" in check["details"]


def test_null_control_refuses_telemetry_found_outside_the_arms_run_directory(v11_attempt):
    # an arm whose own run folder lacks its telemetry while its manifest names a file elsewhere (here the partner arm's) leaves the null control not run instead of passing on one file hashed twice
    root, plan = v11_attempt["root"], v11_attempt["plan"]
    arm_a, arm_b = (_arm(plan, label) for label in pairs.ARMS)
    inputs = validate.AttemptInputs(root)
    own = inputs.telemetry_path(arm_a)
    assert inputs.outputs(arm_a)["found"]["telemetry"] in validate.OWN_RUN_FOUND
    replaced = [_relink_metrics_without(arm_b, own.name)]
    try:
        moved = validate.AttemptInputs(root)
        located = moved.telemetry_path(arm_b)
        found = moved.outputs(arm_b)["found"]["telemetry"]
        assert found not in validate.OWN_RUN_FOUND and os.path.realpath(located) == os.path.realpath(own), (found, located)
        assert divergence.telemetry_data_sha256(located) == divergence.telemetry_data_sha256(own)
        check = _by_name(validate.run_checks(root))["null_control"]
    finally:
        _restore_links(replaced)
    assert check["status"] == validate.STATUS_NOT_RUN, check["details"]
    metrics_b = moved.metrics_dir(arm_b).relative_to(root).as_posix()
    run_dir_b = moved.outputs(arm_b)["run_dir"].relative_to(root).as_posix()
    assert _published(f"inputs missing (1): {metrics_b} telemetry (output map found {found} at {located.as_posix()}, outside the arm's own run directory {run_dir_b}; expected one of {list(validate.OWN_RUN_FOUND)})", root) == check["details"]
    assert _by_name(validate.run_checks(root))["null_control"]["status"] == validate.STATUS_PASS


def test_divergence_trace_requires_the_differing_group_phrases(scratch_tmp_root, monkeypatch, probed, simple_nocapture_run_root, old_group1_run_roots):
    # an explanation that names the agreeing groups but not the differing ones is refused, and the required phrases follow from the first differing columns
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "agreeing_only"
    plan = _write_plan(root, probed, "agreeing_only")
    arm_a = _link_metrics(plan, "rasterized", simple_nocapture_run_root / arms.METRICS_DIR)
    arm_b = _link_metrics(plan, "path_traced", old_group1_run_roots[1] / arms.METRICS_DIR)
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


def test_null_control_reports_tolerance_mismatch(scratch_tmp_root, monkeypatch, probed, old_group1_run_roots, headless_run_root):
    # a divergence row computed at one tolerance is refused when the configured knob says another, detected and configured side by side
    monkeypatch.setenv("R2P_MAX_STEPS", PROBE_MAX_STEPS)
    root = scratch_tmp_root / "tolerance_mismatch"
    plan = _write_plan(root, probed, "tolerance_mismatch")
    arm_a = _link_metrics(plan, "rasterized", old_group1_run_roots[1] / arms.METRICS_DIR)
    arm_b = _link_metrics(plan, "path_traced", headless_run_root / arms.METRICS_DIR / "20261004T034413Z_f9718a7d" / arms.METRICS_DIR)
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


def test_public_result_names_the_base_root_and_home_by_token(tmp_path):
    # a published report names attempt paths relative to the attempt, a path under the base root by its knob token, a Factory root in private scratch by the scratch token and any other path under home by the home token, nested base first; a team path stays as written
    home = Path.home().as_posix()
    scratch = f"/data/scratch/{getpass.getuser()}"
    base_root = f"{home}/clone/jwst_code"
    factory_root = f"{scratch}/factory_copy/generation"
    team_root = "/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation"
    tokens = [(base_root, validate.BASE_ROOT_TOKEN), (scratch, cli.SCRATCH_TOKEN), (home, cli.HOME_TOKEN)]
    result = {"name": "inputs_pinned", "status": "pass", "details": f"main_entry={base_root}/a.usda factory_root_effective={factory_root} team={team_root} cache={home}/.cache table={tmp_path}/exports/t.csv", "evidence": [f"{tmp_path}/identity.json", f"{base_root}/m.json", f"{factory_root}/replicator.py", "/data/shared/x"]}
    public = validate.public_result(result, tmp_path, tokens)
    assert public["details"] == f"main_entry=${{{validate.BASE_ROOT_TOKEN}}}/a.usda factory_root_effective=${{{cli.SCRATCH_TOKEN}}}/factory_copy/generation team={team_root} cache=${{{cli.HOME_TOKEN}}}/.cache table=exports/t.csv"
    assert public["evidence"] == sorted([f"${{{validate.BASE_ROOT_TOKEN}}}/m.json", f"${{{cli.SCRATCH_TOKEN}}}/factory_copy/generation/replicator.py", "identity.json", "/data/shared/x"])
    assert validate.public_result(result, tmp_path)["details"].startswith(f"main_entry={base_root}/a.usda")
    # without a plan or identity.json the report still replaces every root cli replaces in published documents
    assert validate.public_path_tokens(validate.AttemptInputs(tmp_path)) == cli.public_path_tokens(None)


def test_published_report_names_a_private_factory_root_by_token(v11_attempt, module_scratch):
    # a member who points R2P_FACTORY_ROOT at a Factory reached through private scratch gets an identity hashed there, and the published report names that root by the scratch token, never by the private path
    root, plan, probed = v11_attempt["root"], v11_attempt["plan"], v11_attempt["probed"]
    effective = plan["base"]["dry_validation"]["factory_root_effective"]
    private = module_scratch / f"factory_alias_{uuid.uuid4().hex[:8]}"
    private.symlink_to(effective, target_is_directory=True)
    path = root / validate.IDENTITY_FILE
    with _restored(path):
        doc = _identity_document(plan, probed, plan["settings"], private.as_posix(), private.as_posix())
        assert doc["inputs"]["factory_root_effective"] == private.as_posix() and doc["pin_mismatches"] == []
        identity.write_identity(path, doc)
        inputs = validate.AttemptInputs(root)
        tokens = validate.public_path_tokens(inputs)
        report = validate.run_checks(root)
    # the report's tokens cover every root cli tokenizes for the same identity, among them the scratch root that holds the private Factory alias, plus the planned base root
    assert set(cli.public_path_tokens(doc)) <= set(tokens)
    scratch = [(root_path, name) for root_path, name in tokens if name == cli.SCRATCH_TOKEN]
    assert scratch and private.as_posix().startswith(scratch[0][0] + "/")
    assert (plan["base"]["root"], validate.BASE_ROOT_TOKEN) in tokens
    checks = _assert_all_checks_pass(report, bool(v11_attempt["sacct_rows"]), {**_without_ecc(v11_attempt), "inputs_pinned": _published_lines(_flown_survey_lines(plan, "regions"), root)})
    assert f"factory_root_effective=${{{cli.SCRATCH_TOKEN}}}/{private.relative_to(scratch[0][0]).as_posix()} arms_cross_checked=2" in checks["inputs_pinned"]["details"]
    written = (root / validate.EXPORTS_DIR / validate.REPORT_FILE).read_text(encoding="utf-8")
    assert private.as_posix() not in written and f"/data/scratch/{getpass.getuser()}" not in written and f"/home/{getpass.getuser()}" not in written


def test_result_shape_and_value_rendering():
    # results carry the four report keys with sorted unique evidence, and a manifest value is rendered as JSON or as absent
    result = validate._result("schema_valid", validate.STATUS_PASS, "ok", ["/b", "/a", "/a"])
    assert result == {"name": "schema_valid", "status": "pass", "details": "ok", "evidence": ["/a", "/b"]}
    with pytest.raises(ValueError, match="unknown check name"):
        validate._result("other", validate.STATUS_PASS, "", [])
    with pytest.raises(ValueError, match="not one of"):
        validate._result("schema_valid", "maybe", "", [])
    assert validate._shown(validate.ABSENT) == validate.ABSENT_TEXT
    assert validate._shown(None) == "null" and validate._shown(True) == "true" and validate._shown("a") == '"a"'
    assert validate.manifest_differences({"a": {"b": 1}}, {"a": {"b": 1, "c": None}}) == [("a.c", validate.ABSENT, None)]
    assert validate.manifest_differences({"a": {"b": 1}}, {"a": None}) == [("a", {"b": 1}, None)]


def test_scene_flags_name_in_place_versions_and_retired_references():
    # a version read in place is flagged only when the base pins no such version, a retired composed reference is flagged once per version unless it is a scene target's own, and a current one is not flagged
    v3 = "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3"
    pinned = {"pointer_path": f"{v3}/jwst_inspect_scene_v3.usda", "version_path": v3, "resolution_method": base.METHOD_LOCK_CHAIN, "chain": [], "resolved_is_current": True, "current_version_path": v3, "manifest_sha256": "a" * 64, "base_published_pin": "jwst_v3"}
    assert validate._scene_flags([pinned]) == []
    unpinned = {**pinned, "base_published_pin": ""}
    flags = validate._scene_flags([unpinned])
    assert len(flags) == 1 and f"in place from the published version {v3}, which the base's published-asset pins do not name" in flags[0] and "a" * 64 in flags[0]
    # an identity written before the base pin existed carries no pin key, so it raises no in-place flag
    assert validate._scene_flags([{key: value for key, value in pinned.items() if key != "base_published_pin"}]) == []
    inspector_v2 = "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"
    retired = {"resolved_is_current": False, "version_path": inspector_v2, "current_version_path": inspector_v2.replace("/v2", "/v3")}
    references = [
        {"path": "/snapshot/inspector_microsat_v2.usd", "from": "/base/inspector.usda", "provenance": retired},
        {"path": "/snapshot/other_copy.usd", "from": "/base/inspector.usda", "provenance": retired},
        {"path": f"{v3}/layers/physics_v1.usda", "from": pinned["pointer_path"], "provenance": {"resolved_is_current": False, "version_path": v3}},
        {"path": f"{v3}/layers/a.usda", "from": pinned["pointer_path"], "provenance": {"resolved_is_current": True, "version_path": v3}},
        {"path": "/data/shared/raw/mesh.usdc", "from": pinned["pointer_path"], "provenance": {"resolved_is_current": "", "version_path": ""}},
        {"path": "OmniPBR.mdl", "from": pinned["pointer_path"]},
    ]
    flags = validate._reference_flags(references, [pinned])
    assert flags == [f"flag: the run composed /snapshot/inspector_microsat_v2.usd (referenced from /base/inspector.usda), which resolves to {inspector_v2} while the current version is {retired['current_version_path']}; a composed reference other than the scene target, whose version is reported above (README section 12)"]
    assert all("retired asset version" not in flag for flag in flags)


def test_published_pin_problems_hold_each_arm_to_the_identitys_pin():
    # an arm of a scene read in place must record the identity's pinned version, manifest digest and pin document; a missing record, a missing entry, another version or another pin document is named
    v3 = "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3"
    pointer = {"version_path": v3, "manifest_sha256": "a" * 64, "base_published_pin": "jwst_v3", "base_published_pins_sha256": "b" * 64}
    flown = {"schema": "jwst-published-assets-v1", "pins_sha256": "b" * 64, "entries": {"jwst_v3": {"path": f"{v3}/jwst_inspect_scene_v3.usda", "version": v3, "manifest_sha256": "a" * 64, "publication_sha256": "c" * 64}}}
    manifest = {"scene": {"source_contract": {"published_assets": flown}}}
    field = ".".join(base.MANIFEST_FIELDS["published_assets"])
    assert field == "scene.source_contract.published_assets"
    assert validate._published_pin_problems(manifest, {"jwst_v3": pointer}) == []
    assert "absent" in validate._published_pin_problems({"scene": {"source_contract": {}}}, {"jwst_v3": pointer})[0]
    other = {"scene": {"source_contract": {"published_assets": {**flown, "entries": {}}}}}
    assert "records no 'jwst_v3'" in validate._published_pin_problems(other, {"jwst_v3": pointer})[0]
    v4 = copy.deepcopy(manifest)
    v4["scene"]["source_contract"]["published_assets"]["entries"]["jwst_v3"].update(version=v3.replace("/v3", "/v4"), manifest_sha256="d" * 64)
    assert [line.split(" expected")[0] for line in validate._published_pin_problems(v4, {"jwst_v3": pointer})] == [f"manifest {field}.entries.jwst_v3 detected version '{v3.replace('/v3', '/v4')}' manifest_sha256 '{'d' * 64}'"]
    repinned = copy.deepcopy(manifest)
    repinned["scene"]["source_contract"]["published_assets"]["pins_sha256"] = "e" * 64
    assert validate._published_pin_problems(repinned, {"jwst_v3": pointer}) == [f"manifest {field}.pins_sha256 detected '{'e' * 64}' expected the base's pin document {'b' * 64} the identity recorded for jwst_v3"]
    # an identity written before the pin document digest existed holds the version and manifest only
    assert validate._published_pin_problems(repinned, {"jwst_v3": {key: value for key, value in pointer.items() if key != "base_published_pins_sha256"}}) == []


def _clean_ecc_snapshot(job_id: str, phase: str) -> dict:
    """We build one readable ECC snapshot of an enabled card with no fault, as slurm.ecc_snapshot records it, for JOB_ID at PHASE."""
    return {"uuid": "GPU-synthetic", "mode": slurm.ECC_MODE_ENABLED, "corrected_volatile": 0, "uncorrected_volatile": 0, "remapped_uncorrectable": 0,
            "remapped_pending": "No", "remapped_failure": "No", "read_utc": f"2026-10-26T12:00:0{0 if phase == 'start' else 1}Z", "requested_uuid": None,
            "raw": None, "error": None, "job_id": job_id, "phase": phase}


def test_a_runs_window_is_judged_by_its_accounting_state_not_by_a_later_run(scratch_tmp_root):
    # a start snapshot with no end: strict while the latest run has no accounting; excused once accounting says the scheduler ended that job; still strict when it COMPLETED; an earlier run is judged the same way, so moving the window aside changes nothing
    plan = {"pairs": []}
    job = scratch_tmp_root / validate.JOB_DIR
    job.mkdir()
    start_name, end_name = (name for _, name in validate.JOB_ECC_FILES)
    (job / start_name).write_text(json.dumps(_clean_ecc_snapshot("501", "start")), encoding="utf-8")
    latest = f"job snapshots {validate.JOB_DIR}/{start_name}"
    assert any(problem.startswith(latest) and "no ECC snapshot at end" in problem for problem in validate.ecc_attempt_problems(scratch_tmp_root, plan))
    sacct = job / validate.SACCT_FILE
    sacct.write_text(json.dumps([{"JobID": "501", "State": "TIMEOUT"}, {"JobID": "501.batch", "State": "CANCELLED"}]), encoding="utf-8")
    assert validate.ecc_attempt_problems(scratch_tmp_root, plan) == []
    sacct.write_text(json.dumps([{"JobID": "501", "State": "COMPLETED"}]), encoding="utf-8")
    assert any(problem.startswith(latest) and "no ECC snapshot at end" in problem for problem in validate.ecc_attempt_problems(scratch_tmp_root, plan))
    # a fault in the start-to-end window is named whatever the state
    sacct.write_text(json.dumps([{"JobID": "501", "State": "TIMEOUT"}]), encoding="utf-8")
    (job / end_name).write_text(json.dumps({**_clean_ecc_snapshot("501", "end"), "uncorrected_volatile": 1}), encoding="utf-8")
    assert any("uncorrected_volatile rose" in problem for problem in validate.ecc_attempt_problems(scratch_tmp_root, plan))
    (job / end_name).unlink()
    # the same run moved aside by a later run: its window counts only for a job with an accepted arm, judged by the same rule
    earlier = job / validate.PREVIOUS_JOBS_DIR / "501_20261026T120500Z"
    earlier.mkdir(parents=True)
    (job / start_name).rename(earlier / start_name)
    arm_root = scratch_tmp_root / "pairs" / "p" / "rasterized"
    arm_root.mkdir(parents=True)
    receipt = {"accepted": True, "slurm_job_id": "501", "ecc": {"before": _clean_ecc_snapshot("501", "start"), "after": _clean_ecc_snapshot("501", "end")}}
    (arm_root / arms.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
    plan = {"pairs": [{"pair_id": "p", "arms": [{"arm": "rasterized", "arm_root": arm_root.as_posix()}]}]}
    (job / start_name).write_text(json.dumps(_clean_ecc_snapshot("502", "start")), encoding="utf-8")
    (job / end_name).write_text(json.dumps(_clean_ecc_snapshot("502", "end")), encoding="utf-8")
    sacct.write_text(json.dumps([{"JobID": "501", "State": "COMPLETED"}, {"JobID": "502", "State": "COMPLETED"}]), encoding="utf-8")
    assert any(validate.PREVIOUS_JOBS_DIR in problem and "no ECC snapshot at end" in problem for problem in validate.ecc_attempt_problems(scratch_tmp_root, plan))
    sacct.write_text(json.dumps([{"JobID": "501", "State": "TIMEOUT"}, {"JobID": "502", "State": "COMPLETED"}]), encoding="utf-8")
    assert validate.ecc_attempt_problems(scratch_tmp_root, plan) == []
    assert validate._window_faults_only({}, "501", latest=False) is True and validate._window_faults_only({}, "501", latest=True) is False
