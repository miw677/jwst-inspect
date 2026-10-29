"""We drive the paired harness from the command line: check a base, plan an attempt the base validated, run its arms inside an allocation, collect the exports, append the accounting receipt and rerun the checks."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import getpass
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from r2p_harness import base, export, knobs, pairs, perception_gate, schema, seed_registry
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

# README section 3 and change plan section 8: every knob the plan snapshot records, including the arm worker knob this module reads
PLAN_KNOBS = (
    "R2P_BASE_ROOT", "R2P_ISAACLAB_ROOT", "R2P_RUN_ROOT", "JWST_PROJECT_SEED", "R2P_SEED_MAX", "R2P_CONFIG_SET",
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT",
    "R2P_EPISODES", "R2P_MAX_STEPS", "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED",
    "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP", "R2P_SAVE_MODE", "R2P_KEEP_EPISODES",
    "R2P_FACTORY_ROOT", "R2P_LAUNCH_MODE", "R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT",
    "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "R2P_STREAM_PORT_STRIDE", "R2P_DEVICE", "KIT_PORTABLE_ROOT",
    "R2P_STALL_WINDOW_S", "R2P_POLL_S", "R2P_PROGRESS_PRINT_S", "R2P_KILL_GRACE_S", "R2P_PROBE_STALL_S", "R2P_SESSION_CLOSE_STALL_S", "R2P_LOG_TAIL_LINES",
    "R2P_DIVERGENCE_TOLERANCE", "R2P_REPLAY_SOURCE_ARM",
    "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_GPU_SAMPLE_S", "R2P_PROBE_SECONDS", "R2P_PROBE_WARMUP_S",
    "R2P_SKIP_COMPLETED", "R2P_ARM_WORKERS", "R2P_ARM_WALL_S_PER_STEP", "R2P_ARM_PEAK_MIB", "R2P_KIT_CACHE_ISOLATION", "R2P_KIT_CACHE_ROOT", "R2P_KIT_CACHE_SLOTS",
    "R2P_SURVEY_MODE", "R2P_OBSERVATION_DELAY_STEPS", "R2P_COMMAND_DELAY_STEPS", "R2P_RELATIVE_MOTION", "R2P_CW_MEAN_MOTION_RADPS", "R2P_CW_ORBIT_PERIOD_S", "R2P_PUBLISHED_THRUSTERS",
)
# version 1.4: the gate knobs and the perception knobs a gated arm shares with the offline scorer, which only a gated plan reads and so only its snapshot records
GATE_PLAN_KNOBS = (*perception_gate.KNOB_NAMES, *perception_gate.SHARED_PERCEPTION_KNOBS)
# the seed floor and the seed registry knobs (D-jwei-076, D-jwei-083), recorded only by a plan that set either, so a default plan's snapshot keeps the PLAN_KNOBS keys it had before they existed
SEED_GUARD_KNOBS = ("R2P_SEED_MIN", seed_registry.KNOB)
# README section 7: the pair_manifest columns that identity.input_identity publishes in its summary block
IDENTITY_SUMMARY_COLUMNS = (
    "inspector_profile_sha256", "inspector_spec_sha256", "inspector_asset_sha256", "factory_replicator_sha256",
    "factory_labels_sha256", "scene_entry_sha256", "scene_resolved_version_path", "scene_resolved_manifest_sha256",
)
# change plan section 9: the pair_manifest columns read from each arm's own manifest.json through base.MANIFEST_FIELDS, empty where the base did not write them
MANIFEST_COLUMNS = ("config_schema", "survey_mode", "inspection_target", "continuous", "simulation_device", "policy_device", "factory_root_effective", "runtime_assets_manifest_sha256")
CONDITIONS_COLUMN = "effective_conditions_sha256"
# the plan base block facts each pair_manifest row carries
BASE_BLOCK_COLUMNS = (("base_root_source", "root_source"), ("base_tree_sha256", "tree_sha256"), ("base_profile_digest", "profile_digest"))
# identity.input_identity keeps its hashed inputs under one of these list keys and its summary flat or under this key
IDENTITY_ROWS_KEYS = ("items", "records")
IDENTITY_SUMMARY_KEY = "summary"
# identity.harness_identity may nest its git fields under this key
IDENTITY_GIT_KEY = "git"
# README section 5: the replay rows are the source arm's rows relabeled, so these tables must key by mode
MODE_KEYED_TABLES = ("step_records", "episode_records", "frame_records")
REPLAY_MODE = "replay"
# the profile document's recorder column lists, in the order of the two pass-through tables, the header a table carries when no arm was accepted
PROFILE_HEADER_KEYS = {"step_records": base.RECORDER_TELEMETRY_ATTR, "episode_records": base.RECORDER_EPISODE_ATTR}
PROFILE_RECORDER_SECTION = base.ROLES["recorder"]["section"]
JOB_ID_KEYS = ("job_id", "slurm_job_id")
PROCESS_PEAK_KEY = "per_process_peak_mib"
PLAN_FILE = "plan.json"
IDENTITY_FILE = "identity.json"
RECEIPT_FILE = "arm_receipt.json"
MANIFEST_FILE = "manifest.json"
# change plan section 5.4: the probe profile the plan recorded, whose digest the base block carries
BASE_PROFILE_FILE = "base_profile.json"
# the plan-time tree digest with its per-file entries, so the drift gate can name the paths that changed; the base block keeps only its sha256 and file count
BASE_TREE_FILE = "base_tree.json"
JOB_DIR = "job"
EXPORTS_DIR = "exports"
JOB_IDENTITY_FILE = "job_identity.json"
SACCT_FILE = "sacct.json"
# README section 4 names the job files; the sampler file keeps the probe-script line format slurm.summarize_samples parses
SAMPLER_FILE = "gpu_samples.csv"
PROBE_FILE = "probe.json"
PROBE_SAMPLES_FILE = "probe.json.samples.json"
RUN_SUMMARY_FILE = "run_summary.json"
# standard section 17: the granted card's ECC state at the start and end of cli run inside the job
ECC_START_FILE = "ecc_start.json"
ECC_END_FILE = "ecc_end.json"
# an earlier cli run's ECC snapshots and run summary, moved aside by the next run of the same attempt
PREVIOUS_JOBS_DIR = "previous_jobs"
# an earlier job's outputs of an arm this run flies again are moved here, outside pairs/, so find_run_dir still sees one run per arm
RETIRED_ARMS_DIR = "retired_arms"
RETIRED_RECORD = "RETIRED.json"
# the run summary fields the receipt lists for every job that ran the attempt
JOB_SUMMARY_KEYS = ("slurm_job_id", "workers_requested", "workers_started", "workers_effective", "workers_capturing", "kit_cache_isolation", "arms_accepted", "arms_skipped", "arms_failed", "interrupted", "started_utc", "ended_utc")
RUN_RECEIPT_FILE = "run_receipt.json"
VALIDATION_FILE = "validation_report.json"
EXIT_OK = 0
EXIT_ARM_FAILED = 1
EXIT_VALIDATION_FAILED = 1
EXIT_DOCTOR_FAILED = 1
EXIT_REFUSED = 3
# change plan section 5.3: the status vocabulary of base.Finding; only fail stops a plan or fails a doctor run
STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_WARN = "warn"
# the scenario id of the in-memory plan doctor dry-validates; it never reaches disk
DOCTOR_SCENARIO = "doctor"
DOCTOR_PAIRS = 1
# the output map entries an accepted arm needs; the gate table is recorded but no reader consumes it
AGAINST_RUN_REQUIRED_OUTPUTS = ("status", "manifest", "telemetry", "episodes", "capture_stream", "image_root")
AGAINST_RUN_OPTIONAL_OUTPUTS = ("gate",)
# refusals a plan, run or doctor step turns into one named line; a TypeError, AttributeError or other defect still raises with its traceback
REFUSALS = (OSError, ValueError, RuntimeError, ImportError)
# change plan B11: identity failures that run reports as EXIT_REFUSED with the message instead of a traceback
IDENTITY_REFUSALS = (OSError, ValueError, RuntimeError, KeyError)
# an absent, moved or foreign plan.json behind --attempt, which every attempt subcommand reports as EXIT_REFUSED in one line; a plan of another harness version can also lack a key load_plan reads
ATTEMPT_REFUSALS = (OSError, ValueError, RuntimeError, KeyError)
# the item name doctor gives a refused R2P_LAUNCH_MODE, which base.check_profile also uses for its own launch mode verdict
LAUNCH_MODE_ITEM = "launch_mode"
# the detected value of a doctor step that did not run because an earlier item failed
NOT_EVALUATED = "not evaluated"
# base.check_profile items that read the scenario settings besides the profile: these three, range:<key> per base.RANGE_SETTINGS key, and the parser-choice flag of each single settings key of base.LAUNCH_FLAGS
PROFILE_SETTINGS_ITEMS = ("storage:save_mode", "scene_mode", "range:capture_every")
# base.LAUNCH_FLAGS names a value the harness supplies with this prefix and a settings key without it
HARNESS_SOURCE_PREFIX = "harness."
# the doctor steps that need the scenario settings, the scratch folder or an earlier step, each reported as not evaluated, naming the failed items, when it did not run
DOCTOR_GATED_STEPS = (
    ("probe:storage", f"the base storage guard accepts one of {list(base.STORAGE_DIR_CANDIDATES)}"),
    ("base_block", "a base block composed from this base's own probe documents"),
    ("plan:build", "a plan whose seeds fit the base seed range"),
    ("dry_validation", "the base validator's verdict on every arm argv"),
    ("identity", "every pinned and composed input hashed at the effective roots"),
)
# the arm worker knob, the same name arms.ARM_WORKERS_KNOB reads, and the code path that consumes it, recorded in run_summary.json and run_receipt.json
ARM_WORKERS_KNOB = "R2P_ARM_WORKERS"
ARM_WORKERS_CODE_PATH = "cli.cmd_run runs one concurrent.futures.ThreadPoolExecutor thread per worker, worker w running in plan order the arms at plan positions p with p % R2P_ARM_WORKERS == w (arms.worker_assignment), each through arms.run_arm with its own launcher process, arm root, receipt, supervision, session close and stall window; arms.launcher_argv gives livestream worker w the ports R2P_STREAM_SIGNAL_PORT and R2P_STREAM_UDP_PORT plus w times R2P_STREAM_PORT_STRIDE, and viz_kit binds no stream port"
# the Kit cache clause of the code path, chosen by R2P_KIT_CACHE_ISOLATION and the worker count the run used
KIT_CACHE_CODE_PATHS = {
    True: "; cli.cmd_run reserves one Kit cache slot per busy worker (base.kit_cache_slot) before any launcher starts and gives each launch of that worker KIT_PORTABLE_ROOT set to it",
    False: "; every worker's launcher uses the Kit cache KIT_PORTABLE_ROOT names in the job environment, or the base default, shared by all workers",
}


def workers_code_path(workers: int, isolation: bool) -> str:
    """We describe the worker code path a run used, with the Kit cache clause its worker count and R2P_KIT_CACHE_ISOLATION select."""
    return ARM_WORKERS_CODE_PATH + KIT_CACHE_CODE_PATHS[bool(isolation) and workers > 1]
# identity.json keys whose absolute paths the exports replace with the knob that set them; the Factory root is a team path and stays as written (change plan W10), and validate.BASE_ROOT_TOKEN names the same knob
BASE_ROOT_TOKEN = "R2P_BASE_ROOT"
IDENTITY_PATH_TOKENS = (("base_root", BASE_ROOT_TOKEN),)
# the roots that no knob names: the repository holding this package, the account home that the git toplevels sit under, and the member's private scratch that sacct WorkDir and SubmitLine cells and foreign attempt roots name
HARNESS_REPO_TOKEN = "HARNESS_REPO"
HOME_TOKEN = "HOME"
SCRATCH_TOKEN = "SCRATCH"
# pairs.check_run_root allows attempts under <this>/<account> or the team run folder; a stable workstation path, not a private one
SCRATCH_PARENT = Path("/data/scratch")
# pairs.check_run_root also allows attempts under <this>/<account>, the second scratch area, so its paths get their own token
SCRATCH2_TOKEN = "SCRATCH2"
SCRATCH2_PARENT = Path("/data/scratch2")
# sacct MaxRSS cells: a bare number is bytes (sacct --noconvert on job 10138 printed 6441603072 for 6290628K), a suffix names the unit
SACCT_MAX_RSS_COLUMN = "MaxRSS"
SACCT_JOB_ID_COLUMN = "JobID"
SACCT_STATE_COLUMN = "State"
_MAX_RSS_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)([KMGTP]?)$")
_MAX_RSS_KIB_PER_UNIT = {"K": 1, "M": 1024, "G": 1024 ** 2, "T": 1024 ** 3, "P": 1024 ** 4}
_BYTES_PER_KIB = 1024
# Slurm job states that mean the accounting is not final yet, so receipt refuses to record it
SACCT_NON_FINAL_STATES = ("PENDING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "RESV_DEL_HOLD", "SIGNALING", "STAGE_OUT", "STOPPED", "CONFIGURING")
_PACKAGE_DIR = Path(__file__).resolve().parent
# the repository that holds this package: identity describes the code that ran, so no knob may point it elsewhere
_HARNESS_REPO = _PACKAGE_DIR.parents[2]
# the plan base block facts the run receipt republishes so G3-09 can tell two bases' attempts apart
RECEIPT_BASE_KEYS = ("contract_version", "root", "root_source", "tree_sha256", "tree_files", "profile_digest", "seed_range", "session_close_supported", "storage_dir_name", "optional_pins", *pairs.CAPABILITY_KEYS, pairs.CONDITIONS_KEY, pairs.DIMENSIONS_KEY)
# README section 7: the pair_manifest columns that name the planned survey mode and condition flags of the plan base block, empty for an orbit rate or period the plan omits
SURVEY_PLANNED_COLUMN = "survey_mode_planned"
RECEIPT_DRY_KEYS = ("config_schema", "stream", "capture_enabled", "factory_root_effective", "survey_mode", "inspection_target", "continuous", "u2_handoff", pairs.DIMENSIONS_KEY, "config_sha256")


def main(argv: list[str] | None = None) -> int:
    """We parse the subcommand and dispatch to it, returning the process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"doctor": cmd_doctor, "plan": cmd_plan, "run": cmd_run, "collect": cmd_collect, "receipt": cmd_receipt, "validate": cmd_validate, "perception": cmd_perception, "intervals": cmd_intervals, "gate-calibrate": cmd_gate_calibrate, "gate-report": cmd_gate_report, "seed-registry": cmd_seed_registry}
    return int(handlers[args.command](args))


def build_parser() -> argparse.ArgumentParser:
    """We build the argparse tree of README section 6."""
    parser = argparse.ArgumentParser(prog="python -m r2p_harness.cli", description="G3-08 paired rasterized-versus-path-traced harness")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="check the configured base against everything the harness relies on, in seconds and without a GPU")
    doctor.add_argument("--json", default=None, help="write every finding to this JSON file")
    doctor.add_argument("--against-run", default=None, help="also apply the output map and the record readers to this real prior arm root (pairs/<pair_id>/<arm>)")
    plan = sub.add_parser("plan", help="probe the base, dry-validate every arm argv with it and write an attempt root with its plan.json")
    plan.add_argument("--scenario", required=True, help="short scenario identifier recorded as scenario_id")
    plan.add_argument("--pairs", type=int, required=True, help="number of pairs to plan")
    plan.add_argument("--policy", default="scripted", choices=sorted(pairs.POLICIES), help="policy identifier; its base controller must equal R2P_CONTROLLER (scripted for scripted_gated_dwell)")
    plan.add_argument("--run-root", default=None, help="attempt root parent; default is the R2P_RUN_ROOT knob")
    for name, text in (("run", "execute every arm not yet accepted inside a Slurm allocation"), ("collect", "build every export and the validation report from accepted arms"), ("receipt", "append final sacct rows after the job ended"), ("validate", "rerun the acceptance checks")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--attempt", required=True, help="attempt root written by plan")
    perception = sub.add_parser("perception", help="score every capture step's rasterized and path-traced images of a collected attempt with a frozen segmentation model on the GPU, outside the validated export")
    perception.add_argument("--attempt", required=True, help="attempt root written by plan and collected by collect")
    perception.add_argument("--model", action="append", default=None, metavar="deeplabv3_r50[_s<seed>]|NAME[:TAG]=BEST_PT", help="model to score with, repeatable; default the R2P_PERCEPTION_MODELS knob (Group 2's package original at its recommended seed)")
    perception.add_argument("--out-root", default=None, help="write perception/ under this root instead of the attempt root, for a repeat or an attempt we cannot write; relative to the working directory")
    intervals = sub.add_parser("intervals", help="write paired mission-level confidence intervals of a collected attempt under intervals/ (README section 1)")
    intervals.add_argument("--attempt", required=True, help="attempt root written by plan and collected by collect")
    calibrate = sub.add_parser("gate-calibrate", help="fix the perception gate's theta from a passing scripted closed_loop_null attempt scored by cli perception, on seeds a gated plan must not fly (README section 9)")
    calibrate.add_argument("--attempt", required=True, help="the calibration attempt root")
    calibrate.add_argument("--scores-root", default=None, help="the --out-root its cli perception wrote perception/ under; default the attempt root")
    calibrate.add_argument("--out-root", default=None, help="write gate_calibration/ under this root; default the attempt root")
    report = sub.add_parser("gate-report", help="compare a gated treatment with its shadow, default and two same-stream nulls and write gate_report/ under the treatment (README section 9)")
    report.add_argument("--treatment", required=True, help="the closed_loop scripted_gated_dwell attempt")
    report.add_argument("--shadow", required=True, help="the R2P_GATE_ENFORCE=0 attempt of the same scenario")
    report.add_argument("--default", required=True, help="the ungated scripted attempt of the same scenario")
    report.add_argument("--null", action="append", required=True, help="a same-stream null (R2P_GATE_STREAMS=rasterized or path_traced); give both")
    registry = sub.add_parser("seed-registry", help="list every seed the attempts under the scan roots already flew, for R2P_SEED_EXCLUDE_FILE (README section 5)")
    registry.add_argument("--scan", action="append", required=True, help="a folder whose attempt roots (folders holding plan.json) are read, repeatable; nothing under it is written")
    registry.add_argument("--out", required=True, help="the registry CSV to write; its sidecar JSON is written beside it")
    return parser


def cmd_doctor(args) -> int:
    """We check the configured base item by item, print every finding with detected, expected and evidence, optionally read a real prior arm, write the JSON report and exit 0 only when no item failed."""
    started = time.monotonic()
    from r2p_harness import arms
    findings: list[base.Finding] = []
    against = Path(os.path.abspath(os.path.expanduser(args.against_run))) if args.against_run else None
    print(f"doctor start json={args.json or 'none'} against_run={against or 'none'}", flush=True)
    launch_mode = settings = None
    try:
        launch_mode = arms.launch_mode()
    except ValueError as exc:
        _add(findings, LAUNCH_MODE_ITEM, STATUS_FAIL, str(exc), list(arms.LAUNCH_MODES), "R2P_LAUNCH_MODE")
    settings = None
    try:
        settings = pairs.scenario_settings()
    except ValueError as exc:
        _add(findings, "settings", STATUS_FAIL, str(exc), "scenario knobs the harness accepts", "pairs.scenario_settings")
    run_knob_source = "arms.supervision_knobs, cli.arm_workers_knob, cli.deferred_knobs, arms.check_worker_wait, arms.check_kit_cache_slots"
    try:
        # plan resolves and checks these before it writes anything, so doctor names the same refusals
        resolved = {"supervision": arms.supervision_knobs(), ARM_WORKERS_KNOB: arm_workers_knob(), **deferred_knobs()}
        if settings is not None:
            resolved["worker_wait"] = arms.check_worker_wait(settings, resolved[ARM_WORKERS_KNOB], resolved["supervision"]["stall_window_s"])
        resolved["kit_cache_slots"] = arms.check_kit_cache_slots(resolved[ARM_WORKERS_KNOB])
    except ValueError as exc:
        _add(findings, "run_knobs", STATUS_FAIL, str(exc), "every supervision, worker, collect and job knob plan resolves and checks", run_knob_source)
    else:
        _add(findings, "run_knobs", STATUS_PASS, resolved, "every supervision, worker, collect and job knob plan resolves and checks", run_knob_source)
    run_root = None
    try:
        run_root = pairs.check_run_root(pairs.default_run_root())
    except REFUSALS as exc:
        _add(findings, "run_root", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "the member's private scratch or the team run folder", "pairs.check_run_root")
    # the base checks need neither the scenario knobs nor the scratch folder, so a refused knob never hides a base finding
    probed = probe_base_static(findings)
    if "profile" in probed:
        doctor_profile_findings(probed["profile"], settings, launch_mode, findings)
        offered = [flag for flag in perception_gate.LAUNCH_FLAGS if flag in (probed["profile"].get("flags") or {})]
        # a gated plan needs both flags and an ungated plan neither, so a base without them is reported, not failed
        _add(findings, "perception_gate_flags", STATUS_PASS if len(offered) == len(perception_gate.LAUNCH_FLAGS) else "absent", offered, list(perception_gate.LAUNCH_FLAGS), "base parser options a scripted_gated_dwell plan passes")
    else:
        _skip(findings, "check_profile", "the profile checked against the flags, roles, pins and ranges the harness needs")
    if "profile" in probed and settings is not None and run_root is not None:
        # the storage guard probe and the in-memory plan need a folder in the member's scratch; it is removed on exit
        # doctor writes only its --json and this folder, so it borrows the nearest existing ancestor of the run root as plan does and never creates the run root
        with tempfile.TemporaryDirectory(prefix="r2p_doctor_", dir=_existing_ancestor(run_root)) as tmp:
            print(f"doctor scratch={tmp} (removed on exit)", flush=True)
            probe_storage(probed, settings, Path(tmp), findings)
            plan = specs = None
            if probed.get("block") is not None and launch_mode is not None:
                plan, specs = validated_plan(DOCTOR_SCENARIO, DOCTOR_PAIRS, settings["controller"], Path(tmp) / pairs.new_attempt_id(), probed, findings)
            if plan is not None:
                identity_findings(plan, launch_mode, probed, _requested_factory_root(specs), findings)
    ran = {finding.item for finding in findings}
    for item, expected in DOCTOR_GATED_STEPS:
        # a step that ran left its own item or items named <step>:<part>, such as identity:pins
        if item not in ran and not any(name.startswith(f"{item}:") for name in ran):
            _skip(findings, item, expected)
    if against is not None:
        against_run_findings(against, probed.get("profile"), settings, findings)
    elapsed = round(time.monotonic() - started, 2)
    counts = {status: sum(1 for finding in findings if finding.status == status) for status in sorted({finding.status for finding in findings})}
    overall = STATUS_FAIL if any(finding.status == STATUS_FAIL for finding in findings) else STATUS_PASS
    for index, finding in enumerate(findings, start=1):
        print(f"doctor item {index}/{len(findings)} {finding.item} status={finding.status} detected={_short(finding.detected)} expected={_short(finding.expected)} evidence={finding.evidence}", flush=True)
    root = probed.get("root")
    report = {
        "command": "doctor",
        "contract_version": base.BASE_CONTRACT_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "written_utc": utc_now(),
        "elapsed_s": elapsed,
        "base_root": None if root is None else root.path.as_posix(),
        "base_root_source": None if root is None else root.source,
        "launch_mode": launch_mode,
        "settings": settings,
        "against_run": None if against is None else against.as_posix(),
        "counts": counts,
        "overall": overall,
        "items": [_plain(finding.as_dict()) for finding in findings],
    }
    if args.json:
        export.atomic_write_json(Path(os.path.abspath(os.path.expanduser(args.json))), report)
    failed = [finding.item for finding in findings if finding.status == STATUS_FAIL]
    print(f"doctor done base_root={report['base_root']} source={report['base_root_source']} launch_mode={launch_mode} items={len(findings)} counts={counts} overall={overall} failed={failed} elapsed_s={elapsed} json={args.json or 'none'}", flush=True)
    return EXIT_OK if overall == STATUS_PASS else EXIT_DOCTOR_FAILED


def cmd_plan(args) -> int:
    """We probe the base, build the plan, let the base validate every arm argv, preview the identity, and only then create the attempt layout of README section 4 and print the attempt root on the final line."""
    started = time.monotonic()
    print(f"plan start scenario={args.scenario} pairs={args.pairs} policy={args.policy} run_root={args.run_root or 'knob R2P_RUN_ROOT'}", flush=True)
    from r2p_harness import arms
    findings: list[base.Finding] = []
    try:
        # run, collect and job knobs are resolved here through their owning readers so the plan records values, not raw environment strings, and a refused one stops the plan before anything is written
        launch_mode = arms.launch_mode()
        supervision = arms.supervision_knobs()
        workers = arm_workers_knob()
        deferred_knobs()
        settings = pairs.scenario_settings()
        arms.check_worker_wait(settings, workers, supervision["stall_window_s"])
        arms.check_kit_cache_slots(workers)
        run_root = pairs.check_run_root(Path(args.run_root) if args.run_root else pairs.default_run_root())
        attempt_root = run_root / pairs.new_attempt_id()
        if attempt_root.exists():
            raise FileExistsError(f"the attempt root {attempt_root} already exists; attempt ids are minted fresh so a collision means a stale directory")
        # the storage guard probe works in a temporary folder under the run root's nearest existing directory, so a refused plan leaves the run root as it found it, absent included
        with tempfile.TemporaryDirectory(prefix="r2p_plan_", dir=_existing_ancestor(run_root)) as tmp:
            print(f"plan scratch={tmp} (removed on exit) run_root={run_root} run_root_exists={run_root.is_dir()}", flush=True)
            probed = probe_base(settings, launch_mode, Path(tmp), findings)
        if _refuse_failed("plan", findings):
            return EXIT_REFUSED
        plan, specs = validated_plan(args.scenario, args.pairs, args.policy, attempt_root, probed, findings)
        if _refuse_failed("plan", findings):
            return EXIT_REFUSED
        identity_findings(plan, launch_mode, probed, _requested_factory_root(specs), findings)
        if _refuse_failed("plan", findings):
            return EXIT_REFUSED
        # the registry and its sidecar are read and held to the block now, so a registry changed since build_plan read it refuses before anything is created
        staged = seed_registry.stage_copy(plan[pairs.SEED_EXCLUSION_KEY]) if pairs.SEED_EXCLUSION_KEY in plan else None
    except REFUSALS as exc:
        print(f"plan refuses: {type(exc).__name__}: {exc}; nothing was written under the run root", flush=True)
        return EXIT_REFUSED
    root = Path(plan["attempt_root"])
    root.mkdir(parents=True, exist_ok=False)
    created = [root]
    try:
        for sub in (JOB_DIR, EXPORTS_DIR):
            (root / sub).mkdir()
            created.append(root / sub)
        for pair in plan["pairs"]:
            for arm in pair["arms"]:
                arm_root = Path(arm["arm_root"])
                arm_root.mkdir(parents=True, exist_ok=False)
                created.append(arm_root)
        export.atomic_write_json(root / BASE_PROFILE_FILE, probed["profile"])
        export.atomic_write_json(root / BASE_TREE_FILE, probed["tree"])
        if pairs.GATE_KEY in plan:
            # the spec every gated arm names is written before plan.json, whose loader holds its bytes to the gate block
            perception_gate.write_spec(plan)
            # the sources truth_firewall F2 and F5 read are copied now, so a later edit or checkout of the base cannot change a validation
            perception_gate.write_source_snapshot(plan, probed["tree"])
        if staged is not None:
            # the registry the plan was checked against is copied from the held text before plan.json, whose loader holds its bytes to the exclusion block
            seed_registry.write_copy(plan[pairs.SEED_EXCLUSION_KEY], root, staged)
        # plan.json is written last, so an attempt root holding a plan always holds the profile and tree it names
        pairs.write_plan(plan, root / PLAN_FILE)
    except REFUSALS as exc:
        # this process created the attempt root above (exist_ok=False), so removing it leaves the run root as a refused plan before it found it
        shutil.rmtree(root, ignore_errors=True)
        print(f"plan refuses: {type(exc).__name__}: {exc}; the partial attempt root {root} this plan created was removed (exists_now={root.exists()})", flush=True)
        return EXIT_REFUSED
    block = plan[pairs.BASE_KEY]
    dry = block[pairs.DRY_VALIDATION_KEY]
    print(f"plan base root={block['root']} root_source={block['root_source']} tree_sha256={block['tree_sha256'][:16]} tree_files={block['tree_files']} session_close_supported={block['session_close_supported']} storage_dir_name={block['storage_dir_name']} optional_pins={block['optional_pins']} seed_range={block['seed_range']} config_schema={dry['config_schema']} stream={dry['stream']} capture_enabled={dry['capture_enabled']} factory_root_effective={dry['factory_root_effective']} survey_mode={dry['survey_mode']} inspection_target={dry['inspection_target']} continuous={dry['continuous']} u2_handoff={dry['u2_handoff']}", flush=True)
    conditions = block[pairs.CONDITIONS_KEY]
    survey = conditions[base.SURVEY_MODE_FIELD]
    print(f"plan survey_mode planned={survey['value']} route={survey['route']} base_default={survey['base_default']} resolved_by_dry_validation={dry['survey_mode']}", flush=True)
    for key, entry in conditions["flags"].items():
        print(f"plan condition {key} value={entry['value']!r} neutral={entry['neutral']!r} flag={entry['flag']} offered={entry['offered']} passed={entry['passed']} argv={entry['argv']} parsed_by_base={((dry.get(pairs.CONDITIONS_KEY) or {}).get('parsed') or {}).get(key, 'not offered')!r}", flush=True)
    print(f"plan condition mission composed_by_base={(dry.get(pairs.CONDITIONS_KEY) or {}).get('mission')} non_neutral={conditions['non_neutral']}", flush=True)
    dimensions = block[pairs.DIMENSIONS_KEY]
    for key, entry in dimensions["items"].items():
        print(f"plan dimension {key} path={entry['path']} planned={entry['value']!r} neutral={entry['neutral']!r} source={entry['source']} offered={entry['offered']} base_default={entry['base_default']!r} resolved_by_dry_validation={(dry.get(pairs.DIMENSIONS_KEY) or {}).get(key)!r}", flush=True)
    print(f"plan dimensions non_neutral={dimensions['non_neutral']}", flush=True)
    for pair in plan["pairs"]:
        print(f"plan pair index={pair['pair_index']} pair_id={pair['pair_id']} launcher_seed={pair['launcher_seed']} run_ids={[arm['run_id'] for arm in pair['arms']]}", flush=True)
    warned = [finding.item for finding in findings if finding.status != STATUS_PASS]
    print(f"plan done attempt_id={plan['attempt_id']} scenario_digest={plan['scenario_digest']} seed_min={pairs.plan_seed_min(plan)} seed_max={plan['seed_max']} seed_exclusion={(plan.get(pairs.SEED_EXCLUSION_KEY) or {}).get('source', 'off')} pairs={len(plan['pairs'])} arms={sum(len(p['arms']) for p in plan['pairs'])} directories={len(created)} findings={len(findings)} not_pass={warned} profile={root / BASE_PROFILE_FILE} tree={root / BASE_TREE_FILE} plan={root / PLAN_FILE} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    print(f"ATTEMPT_ROOT={root}", flush=True)
    return EXIT_OK


def cmd_run(args) -> int:
    """We take the plan's argv-shaping knobs, refuse a drifted base, a changed argv or an unbuildable identity before anything is written, refuse outside an allocation, record identity, job and ECC files, then run every arm not yet accepted on its planned worker."""
    loaded = attempt_from(args.attempt, "run")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    from r2p_harness import arms
    stack = contextlib.ExitStack()
    try:
        stack.enter_context(attempt_lock(root, "run"))
    except AttemptLocked as exc:
        print(f"run refuses attempt={root}: {exc}; nothing was written", flush=True)
        return EXIT_REFUSED
    try:
        adopted = stack.enter_context(arms.plan_knobs(plan))
    except ValueError as exc:
        stack.close()
        print(f"run refuses attempt={root}: {exc}; nothing was written because the plan's knobs are taken before identity.json", flush=True)
        return EXIT_REFUSED
    # the environment returns to the caller's values, and every reserved Kit cache slot is released, when the run ends, whatever the outcome
    with stack:
        return _run_with_plan_knobs(root, plan, adopted, stack)


def _run_with_plan_knobs(root: Path, plan: dict, adopted: dict, stack: contextlib.ExitStack) -> int:
    """We run the gates, the identity and every arm of cmd_run while the plan's argv-shaping knobs are in force, holding each busy worker's Kit cache slot on STACK."""
    from r2p_harness import arms, identity, slurm
    settings = plan["settings"]
    try:
        launch_mode = arms.launch_mode()
    except ValueError as exc:
        print(f"run refuses attempt={root}: {exc}; nothing was written because the mode is validated before identity.json", flush=True)
        return EXIT_REFUSED
    try:
        workers = arm_workers_knob()
        # the stall window is read at run time, so the serialized wait is held to the window this run supervises with
        arms.check_worker_wait(settings, workers, arms.supervision_knobs()["stall_window_s"])
        arms.check_kit_cache_slots(workers)
    except ValueError as exc:
        print(f"run refuses attempt={root}: {exc}; nothing was written because the worker count is validated before identity.json", flush=True)
        return EXIT_REFUSED
    gate = base_gate(plan, root, "run")
    if gate is None:
        return EXIT_REFUSED
    base_root, profile = gate
    specs = argv_gate(plan, root, "run")
    if specs is None:
        return EXIT_REFUSED
    repo = harness_repo()
    job_id = os.environ.get("SLURM_JOB_ID", "")
    print(f"run identity job_id={job_id or 'unset'} base_root={base_root.path} source={base_root.source} harness_repo={repo} launch_mode={launch_mode} workers={workers} plan_knobs={ {name: entry['planned'] for name, entry in adopted.items() if entry['planned'] is not None} }", flush=True)
    try:
        document = identity_document(plan, job_id, launch_mode, base_root, profile, repo, _requested_factory_root(specs))
    except IDENTITY_REFUSALS as exc:
        print(f"run refuses attempt={root}: identity.json could not be built: {type(exc).__name__}: {exc}; nothing was written and no arm launched", flush=True)
        return EXIT_REFUSED
    if not job_id:
        print(f"run refuses attempt={root}: SLURM_JOB_ID is unset, so this shell is not inside a Slurm allocation and no GPU is reachable; the base, argv and identity gates passed and nothing was written; README section 9 names the srun and sbatch forms", flush=True)
        return EXIT_REFUSED
    mismatches = document["pin_mismatches"]
    identity.write_identity(root / IDENTITY_FILE, document)
    if mismatches:
        for mismatch in mismatches:
            print(f"run pin mismatch: {mismatch}", flush=True)
        print(f"run stops attempt={root}: {len(mismatches)} pinned input(s) differ from what the base code expects; {root / IDENTITY_FILE} records the detected and expected hashes", flush=True)
        return EXIT_REFUSED
    job = slurm.job_identity()
    export.atomic_write_json(root / JOB_DIR / JOB_IDENTITY_FILE, job)
    try:
        arms.check_gated_worker_peak(plan, workers)
        arms.check_worker_budget(workers, job.get("budget_mib"))
    except ValueError as exc:
        print(f"run refuses attempt={root}: {exc}; {root / JOB_DIR / JOB_IDENTITY_FILE} records the grant and no arm launched", flush=True)
        return EXIT_REFUSED
    skip_completed = knob_bool("R2P_SKIP_COMPLETED", True)
    assignment = arms.worker_assignment(plan, workers)
    total = sum(len(pair["arms"]) for pair in plan["pairs"])
    pending = {index: [] for index in assignment}
    skipped = 0
    position = 0
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            position += 1
            existing = load_receipt_if_present(arms, Path(arm["arm_root"]))
            if skip_completed and existing is not None and existing.get("accepted") is True:
                skipped += 1
                print(f"run arm {position}/{total} pair_id={pair['pair_id']} arm={arm['arm']} skipped: accepted receipt at {Path(arm['arm_root']) / RECEIPT_FILE} and R2P_SKIP_COMPLETED is on", flush=True)
                continue
            pending[arms.arm_worker_index(plan, arm["run_id"], workers)].append((position, pair, arm))
    started_workers = sum(1 for items in pending.values() if items)
    busy = [index for index, items in pending.items() if items]
    isolation = arms.kit_cache_isolation()
    worker_slots: dict[int, str] = {}
    if workers > 1 and isolation:
        try:
            # every busy worker's slot is reserved here, before any launcher starts, so a slot shortage refuses the run instead of ending another worker's live arm
            for index in busy:
                worker_slots[index] = str(stack.enter_context(base.kit_cache_slot(f"worker={index}/{workers}")))
        except (RuntimeError, OSError) as exc:
            print(f"run refuses attempt={root}: the Kit cache slots of busy workers {busy} could not all be reserved: {type(exc).__name__}: {exc}; no arm launched and job/ holds no snapshot of this run", flush=True)
            return EXIT_REFUSED
    retire_job_files(root, job_id)
    retired_arms = retire_unaccepted_arms(root, [arm for items in pending.values() for _, _, arm in items], job_id) if knob_bool("R2P_RETIRE_UNACCEPTED", True) else []
    ecc_start = {"job_id": job_id, "phase": "start", **slurm.ecc_snapshot(job.get("gpu_uuid"))}
    export.atomic_write_json(root / JOB_DIR / ECC_START_FILE, ecc_start)
    ecc_refusal = slurm.ecc_snapshot_problems(ecc_start, f"job {job_id}")
    if ecc_refusal:
        for problem in ecc_refusal:
            print(f"run ecc problem: {problem}", flush=True)
        print(f"run refuses attempt={root}: the card's ECC state at job start rules it out; for the administrator: card={ecc_start.get('uuid') or job.get('gpu_uuid')} job_id={job_id} mode={ecc_start.get('mode')} corrected={ecc_start.get('corrected_volatile')} uncorrected={ecc_start.get('uncorrected_volatile')} remapped_uncorrectable={ecc_start.get('remapped_uncorrectable')} remapped_pending={ecc_start.get('remapped_pending')} remapped_failure={ecc_start.get('remapped_failure')} error={ecc_start.get('error')!r}; {root / JOB_DIR / ECC_START_FILE} records it and no arm launched", flush=True)
        return EXIT_REFUSED
    code_path = workers_code_path(workers, isolation)
    started_utc = utc_now()
    print(f"run start attempt={root} arms={total} to_run={sum(len(items) for items in pending.values())} skipped={skipped} skip_completed={skip_completed} launch_mode={launch_mode} workers_requested={workers} workers_started={started_workers} assignment={ {index: len(items) for index, items in pending.items()} } kit_cache_isolation={isolation} worker_slots={worker_slots} code_path={code_path!r}", flush=True)
    outcomes: list[bool] = []
    # set once the run is interrupted, so every worker ends its live launcher and starts no further arm
    stop = threading.Event()

    def _worker(index: int) -> None:
        """We run worker INDEX's arms in plan order inside the Kit cache slot reserved for it, recording every outcome and carrying on after a refused or failed arm until the run is interrupted."""
        if index in worker_slots:
            arms.WORKER_ENV[index] = {base.KIT_CACHE_ENV: worker_slots[index]}
        try:
            _worker_arms(index)
        finally:
            arms.WORKER_ENV.pop(index, None)

    def _worker_arms(index: int) -> None:
        """We run worker INDEX's arms in plan order."""
        for position, pair, arm in pending[index]:
            if stop.is_set():
                print(f"run arm {position}/{total} worker={index} pair_id={pair['pair_id']} arm={arm['arm']} not started: the run was interrupted", flush=True)
                continue
            print(f"run arm {position}/{total} start worker={index}/{workers} pair_id={pair['pair_id']} arm={arm['arm']} run_id={arm['run_id']} launcher_seed={pair['launcher_seed']} arm_root={arm['arm_root']}", flush=True)
            try:
                receipt = arms.run_arm(plan, pair, arm, settings, stop)
            except Exception as exc:
                outcomes.append(False)
                print(f"run arm {position}/{total} worker={index} pair_id={pair['pair_id']} arm={arm['arm']} raised {type(exc).__name__}: {exc}; continuing with the worker's next arm so the receipt records every outcome", flush=True)
                continue
            except BaseException:
                # an interruption (ArmInterrupted in a worker thread, KeyboardInterrupt on the main thread) leaves a rejecting receipt from run_arm for an arm whose launcher had started, and no receipt for an arm stopped before its launch, so the arm counts as failed while it ends this worker
                outcomes.append(False)
                raise
            ok = receipt.get("accepted") is True
            outcomes.append(ok)
            print(f"run arm {position}/{total} finish worker={index} pair_id={pair['pair_id']} arm={arm['arm']} accepted={ok} wall_s={receipt.get('wall_s')} exit_status={receipt.get('exit_status')} lifecycle={receipt.get('lifecycle')} reasons={receipt.get('reasons')}", flush=True)

    interrupted = None
    try:
        _fly_workers(busy, _worker, stop, arms.supervision_knobs()["poll_s"])
    except BaseException as exc:
        # Python delivers SIGINT to the main thread only, so the workers learn of it through STOP and end their own launchers
        interrupted = exc
        print(f"run interrupted attempt={root} by {type(exc).__name__}: {exc}; every worker has ended its live launcher with a rejecting receipt, an arm stopped before its launch has no receipt and its run directory was never created, now recording the end ECC snapshot and the run summary", flush=True)
    ecc_end = {"job_id": job_id, "phase": "end", **slurm.ecc_snapshot(job.get("gpu_uuid"))}
    export.atomic_write_json(root / JOB_DIR / ECC_END_FILE, ecc_end)
    ecc_problems = slurm.ecc_problems(ecc_start, ecc_end, f"job {job_id}")
    for problem in ecc_problems:
        print(f"run ecc problem: {problem}", flush=True)
    accepted = skipped + sum(1 for ok in outcomes if ok)
    failed = sum(1 for ok in outcomes if not ok)
    effective = concurrent_arms_from_receipts(plan, arms, job_id)
    # the receipts overlap while launchers start or close, so the capture windows show how many arms flew at once
    capturing = concurrent_captures_from_frames(plan, arms, job_id)
    summary = {
        "schema_version": schema.SCHEMA_VERSION,
        "attempt_id": plan["attempt_id"],
        "slurm_job_id": job_id,
        "launch_mode": launch_mode,
        "workers_requested": workers,
        "workers_started": started_workers,
        "workers_effective": effective,
        "workers_capturing": capturing,
        "workers_code_path": code_path,
        "kit_cache_isolation": isolation,
        "worker_kit_cache_slots": {str(index): slot for index, slot in worker_slots.items()},
        "worker_assignment": {str(index): run_ids for index, run_ids in assignment.items()},
        "retired_arms": retired_arms,
        "plan_knobs": {name: entry["planned"] for name, entry in adopted.items()},
        "ecc": {"start": ecc_start, "end": ecc_end, "problems": ecc_problems, "counts": slurm.ecc_counts(ecc_start, ecc_end)},
        "arms_total": total,
        "arms_accepted": accepted,
        "arms_skipped": skipped,
        "arms_failed": failed,
        "interrupted": None if interrupted is None else f"{type(interrupted).__name__}: {interrupted}",
        "started_utc": started_utc,
        "ended_utc": utc_now(),
    }
    export.atomic_write_json(root / JOB_DIR / RUN_SUMMARY_FILE, summary)
    print(f"run done attempt={root} arms={total} accepted={accepted} skipped={skipped} failed={failed} workers_requested={workers} workers_started={started_workers} workers_effective={effective} workers_capturing={capturing} ecc_clean={not ecc_problems} interrupted={summary['interrupted']} summary={root / JOB_DIR / RUN_SUMMARY_FILE}", flush=True)
    if interrupted is not None:
        raise interrupted
    return EXIT_OK if failed == 0 and not ecc_problems else EXIT_ARM_FAILED


def retire_job_files(root: Path, job_id: str) -> list[Path]:
    """We move the ECC snapshots, run summary and accounting rows an earlier cli run of this attempt left under job/ into job/previous_jobs/<job>_<utc>/, so this run's start snapshot is never paired with another run's end snapshot or summary."""
    # sacct.json is written by cli receipt after a job ends, so it holds the accounting of the earlier job; left in place, the in-job collect of this run would judge that job's states (resume of 2026-10-26, job 26575)
    names = (ECC_START_FILE, ECC_END_FILE, RUN_SUMMARY_FILE, SACCT_FILE)
    present = [root / JOB_DIR / name for name in names if (root / JOB_DIR / name).is_file()]
    if not present:
        return []
    previous = None
    for path in present:
        doc = read_json_if_present(path)
        if isinstance(doc, dict):
            previous = doc.get("job_id") or doc.get("slurm_job_id") or previous
    target = root / JOB_DIR / PREVIOUS_JOBS_DIR / f"{previous or 'unknown'}_{utc_now().replace(':', '').replace('-', '')}"
    target.mkdir(parents=True, exist_ok=False)
    moved = []
    for path in present:
        destination = target / path.name
        os.replace(path, destination)
        moved.append(destination)
    print(f"retire_job_files attempt={root} job_id={job_id or 'unset'} previous_job={previous} moved={[path.name for path in moved]} to={target}", flush=True)
    return moved


def retire_unaccepted_arms(root: Path, planned_arms: list, job_id: str) -> list[dict]:
    """We move the outputs an earlier job left for each arm this run will fly again (a preempted, rebooted or rejected arm) into retired_arms/<utc>_job<job>/<run_id>/ with a RETIRED.json, so a requeued job resumes instead of refusing the arm."""
    from r2p_harness import arms

    names = (arms.RUN_DIR, arms.ARGV_NAME, arms.LOG_NAME, arms.RECEIPT_NAME, arms.SESSION_CLOSE_LOG_NAME)
    batch = root / RETIRED_ARMS_DIR / f"{utc_now().replace(':', '').replace('-', '')}_job{job_id or 'unset'}"
    retired = []
    for arm in planned_arms:
        arm_root = pairs.refuse_forbidden_root(Path(arm["arm_root"]), "retire_unaccepted_arms")
        present = [name for name in names if (arm_root / name).exists()]
        if not present:
            continue
        receipt = load_receipt_if_present(arms, arm_root)
        target = batch / arm["run_id"]
        target.mkdir(parents=True, exist_ok=False)
        for name in present:
            os.replace(arm_root / name, target / name)
        record = {"run_id": arm["run_id"], "arm_root": arm_root.as_posix(), "retired_by_job": job_id, "retired_utc": utc_now(), "moved": present,
                  "previous_accepted": None if receipt is None else receipt.get("accepted"),
                  "previous_reasons": None if receipt is None else receipt.get("reasons"),
                  "previous_job": None if receipt is None else receipt.get("slurm_job_id")}
        export.atomic_write_json(target / RETIRED_RECORD, record)
        retired.append({"run_id": arm["run_id"], "to": target.as_posix(), "previous_accepted": record["previous_accepted"]})
        print(f"retire_unaccepted_arms run_id={arm['run_id']} moved={present} previous_accepted={record['previous_accepted']} to={target}", flush=True)
    print(f"retire_unaccepted_arms attempt={root} job_id={job_id or 'unset'} retired={len(retired)} planned_to_fly={len(planned_arms)}", flush=True)
    return retired


def _fly_workers(busy: list, worker, stop: threading.Event, poll_s: float) -> None:
    """We run the busy workers, one on the main thread or each on its own thread, and on any interruption set STOP and wait until every worker has ended its launcher before re-raising."""
    if len(busy) <= 1:
        try:
            for index in busy:
                worker(index)
        except BaseException:
            stop.set()
            raise
        return
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(busy), thread_name_prefix="r2p_arm_worker")
    # print writes its text and its newline separately, so concurrent workers' lines would otherwise share a line (job 26433's console)
    with contextlib.redirect_stdout(LineAtomicStream(sys.stdout)):
        futures = [pool.submit(worker, index) for index in busy]
        try:
            waiting = set(futures)
            # the main thread waits in bounded slices so a SIGINT reaches it between them instead of inside an uninterruptible join
            while waiting:
                done, waiting = concurrent.futures.wait(waiting, timeout=poll_s, return_when=concurrent.futures.FIRST_EXCEPTION)
                for future in done:
                    future.result()
        except BaseException:
            stop.set()
            print(f"run stopping workers={len(busy)}: each ends its live launcher within one poll window of {poll_s} s plus the kill grace, then starts no further arm", flush=True)
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)


class LineAtomicStream:
    """We hold each thread's partial line until its newline and write whole lines under one lock, so lines printed by concurrent workers never share a line."""

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()
        self._local = threading.local()

    def write(self, text: str) -> int:
        """We buffer TEXT per thread and write every completed line at once."""
        *lines, rest = (getattr(self._local, "pending", "") + text).split("\n")
        self._local.pending = rest
        if lines:
            with self._lock:
                self._stream.write("".join(line + "\n" for line in lines))
        return len(text)

    def flush(self) -> None:
        """We flush the underlying stream; a partial line stays with its thread until its newline."""
        with self._lock:
            self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def cmd_collect(args) -> int:
    """We build every table from accepted arms under the attempt guards (guarded) and seal the package."""
    loaded = attempt_from(args.attempt, "collect")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    return guarded(root, plan, "collect", _collect, lock=True)


def _collect(root: Path, plan: dict) -> int:
    """We build every table from accepted arms with one launcher header per pass-through table, validate each against the schema, write the receipt, run the checks and seal the package."""
    for table in MODE_KEYED_TABLES:
        require_mode_key(table)
    from r2p_harness import arms, slurm, validate
    identity_doc = required_json(root / IDENTITY_FILE, root, "collect", "run writes it inside the allocation before any arm launches, so this attempt never ran or stopped at its gates")
    if identity_doc is None:
        return EXIT_REFUSED
    job_identity = required_json(root / JOB_DIR / JOB_IDENTITY_FILE, root, "collect", "run writes it once identity.json passed its pin check, so this attempt stopped before any arm launched")
    if job_identity is None:
        return EXIT_REFUSED
    try:
        profile = load_base_profile(root, plan)
    except (OSError, ValueError) as exc:
        print(f"collect refuses attempt={root}: {exc}", flush=True)
        return EXIT_REFUSED
    exports = root / EXPORTS_DIR
    exports.mkdir(exist_ok=True)
    sacct_path = root / JOB_DIR / SACCT_FILE
    sacct_rows = read_json(sacct_path) if sacct_path.is_file() else []
    settings = plan["settings"]
    mode = plan["mode"]
    block = plan[pairs.BASE_KEY]
    tolerance = divergence_tolerance()
    source_arm = replay_source_arm()
    print(f"collect start attempt={root} pairs={len(plan['pairs'])} mode={mode} replay_source_arm={source_arm} tolerance={tolerance} sacct_rows={len(sacct_rows)} base_root_source={block['root_source']} storage_dir_name={block['storage_dir_name']}", flush=True)
    tables = {name: [] for name in schema.tables()}
    tables["identity_records"] = identity_rows_from(identity_doc)
    cache = collect_cache(root, plan, settings, source_arm, tolerance)
    launcher: dict[str, dict[tuple, object]] = {name: {} for name in PROFILE_HEADER_KEYS}
    joined = []
    for pair in plan["pairs"]:
        pair_id = pair["pair_id"]
        tables["seed_records"].extend(pair["seed_records"])
        telemetry: dict[str, Path] = {}
        conditions: dict[str, str] = {}
        arm_rows = []
        for arm in pair["arms"]:
            label = arm["arm"]
            arm_root = Path(arm["arm_root"])
            paths = arms.arm_paths(arm_root, arm["run_id"], block["storage_dir_name"])
            outputs = base.output_map(paths["out_dir"])
            receipt = load_receipt_if_present(arms, arm_root)
            accepted = receipt is not None and receipt.get("accepted") is True
            status = read_json_if_present(outputs["status"] or paths["status_json"])
            manifest = read_json_if_present(outputs["manifest"] or paths["out_dir"] / MANIFEST_FILE)
            frame_pairs_seen = None
            if outputs["manifest"] is not None:
                try:
                    conditions[label] = validate.effective_conditions(arm_root, outputs)["sha256"]
                except (OSError, ValueError) as exc:
                    print(f"collect conditions pair_id={pair_id} arm={label} unavailable: {exc}", flush=True)
            if accepted:
                built, run, tables_by_name = cached_arm_tables(cache, root, plan, pair, arm, settings, source_arm)
                for name, rows in built.items():
                    tables[name].extend(rows)
                for name, table in tables_by_name.items():
                    launcher[name][(pair_id, label)] = table
                telemetry[label] = Path(run["telemetry"])
                frame_pairs_seen = len(run["step_dirs"])
                if run["manual_frames"]:
                    print(f"collect manual_frames pair_id={pair_id} arm={label} count={len(run['manual_frames'])}: the base recorded operator photos, which frame_records reports and leaves out of frame_records.csv; rows {run['manual_frames']}", flush=True)
            else:
                reason = f"no {RECEIPT_FILE}" if receipt is None else f"receipt reasons={receipt.get('reasons')}"
                print(f"collect arm pair_id={pair_id} arm={label} accepted=False ({reason}); its records are not exported and the pair manifest row says so", flush=True)
            arm_rows.append((pair, arm, receipt, status, manifest, frame_pairs_seen))
        # validate.matching_start reads a pair's conditions digest for both arms or for neither
        if len(conditions) != len(pairs.ARMS):
            if conditions:
                print(f"collect conditions pair_id={pair_id} written for neither arm: normalized manifests exist for {sorted(conditions)} only, and a pair carries the digest for both arms or for neither", flush=True)
            conditions = {}
        joined.extend((*entry, conditions.get(entry[1]["arm"], "")) for entry in arm_rows)
        arm_a, arm_b = pairs.ARMS
        if arm_a in telemetry and arm_b in telemetry:
            tables["divergence"].append(pair_divergence_row(pair_id, mode, telemetry[arm_a], telemetry[arm_b], tolerance))
        else:
            print(f"collect divergence pair_id={pair_id} skipped: accepted telemetry for {arm_a}={arm_a in telemetry} {arm_b}={arm_b in telemetry}", flush=True)
    headers = {}
    for name, found in launcher.items():
        header = attempt_header(name, found, profile)
        if header is None:
            print(f"collect refuses attempt={root}: the accepted arms of this attempt carry {len({table.header_sha256 for table in found.values()})} different {name} launcher headers {sorted({(key, table.header_sha256[:16]) for key, table in found.items()})}; one attempt carries one launcher header, so its arms ran on different bases", flush=True)
            return EXIT_REFUSED
        headers[name] = header
    digests = {schema.passthrough(name)["header_digest_column"]: base.header_sha256(header) for name, header in headers.items()}
    for pair, arm, receipt, status, manifest, seen, conditions_sha256 in joined:
        tables["pair_manifest"].append(pair_manifest_row(plan, pair, arm, identity_doc, receipt, status, manifest, job_identity, seen, digests, conditions_sha256))
    written = []
    for name in schema.tables():
        rows = tables[name]
        header = headers.get(name)
        schema.validate_table(name, rows, passthrough=header)
        written.append((export.write_csv(exports / f"{name}.csv", rows, schema.columns(name, header)), f"rows={len(rows)}" + ("" if header is None else f" launcher_columns={len(header)}")))
    receipt_doc = build_run_receipt(root, plan, identity_doc, job_identity, sacct_rows, arms, slurm)
    receipt_path = export.atomic_write_json(exports / RUN_RECEIPT_FILE, receipt_doc)
    written.append((receipt_path, f"arms={len(receipt_doc['arms'])} sacct_rows={len(sacct_rows)}"))
    validation = checks_or_refusal(validate, root, "collect")
    if validation is None:
        return EXIT_REFUSED
    written.append((exports / VALIDATION_FILE, f"checks={len(validation['checks'])} overall={validation['overall']}"))
    written.append((export.write_package_readme(exports, plan, validation), "readme"))
    manifest_path = export.write_manifest(exports)
    written.append((manifest_path, f"files={count_csv_rows(manifest_path)}"))
    for path, detail in written:
        print(f"collect wrote {path} {detail}", flush=True)
    if not sacct_path.is_file():
        print(f"collect provisional attempt={root}: {sacct_path} is absent, so the clean_headless_export check did not evaluate the scheduler accounting and validation_overall={validation['overall']} is provisional until receipt runs after the job ended and re-evaluates every check", flush=True)
    if cache is not None:
        print(f"collect cache summary hits={cache['hits']} misses={cache['misses']} saved_s={cache['saved_s']:.1f} dir={cache['dir']}", flush=True)
    print(f"collect done attempt={root} validation_overall={validation['overall']} files={len(written)} accounting_evaluated={sacct_path.is_file()}", flush=True)
    if validation["overall"] == "pass":
        return EXIT_OK
    if not sacct_path.is_file() and provisional_only(validation, gated=pairs.GATE_KEY in plan):
        print(f"collect exit 0 provisional attempt={root}: every check except clean_headless_export passed or was not applicable; the accounting verdict belongs to receipt after the job ends", flush=True)
        return EXIT_OK
    return EXIT_VALIDATION_FAILED


def cmd_receipt(args) -> int:
    """We take the final accounting and rerun every check under the attempt guards (guarded)."""
    loaded = attempt_from(args.attempt, "receipt")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    return guarded(root, plan, "receipt", _receipt, lock=True)


def _receipt(root: Path, plan: dict) -> int:
    """We fetch the final sacct rows for the recorded job id, store them, rewrite the run receipt, rerun every check against the accounting and reseal the package."""
    from r2p_harness import arms, slurm, validate
    job_identity = required_json(root / JOB_DIR / JOB_IDENTITY_FILE, root, "receipt", "run writes it once identity.json passed its pin check, so no job of this attempt launched an arm")
    if job_identity is None:
        return EXIT_REFUSED
    job_id = first_present(job_identity, JOB_ID_KEYS)
    if not job_id:
        print(f"receipt refuses attempt={root}: {root / JOB_DIR / JOB_IDENTITY_FILE} carries no job id under {JOB_ID_KEYS}, detected keys {sorted(job_identity) if isinstance(job_identity, dict) else type(job_identity).__name__}; run writes it inside the allocation, so no job of this attempt launched an arm; nothing was written", flush=True)
        return EXIT_REFUSED
    identity_doc = required_json(root / IDENTITY_FILE, root, "receipt", "run writes it before any arm launches")
    if identity_doc is None:
        return EXIT_REFUSED
    print(f"receipt start attempt={root} job_id={job_id}", flush=True)
    rows = slurm.sacct_rows(str(job_id))
    if not rows:
        print(f"receipt refuses attempt={root} job_id={job_id}: sacct returned no rows, detected 0 against at least 1, and the receipt never records an empty accounting; rerun it once sacct answers for the job; nothing was written", flush=True)
        return EXIT_REFUSED
    states = sorted({str(row.get(SACCT_STATE_COLUMN, "")).strip() for row in rows})
    non_final = sorted(state for state in states if state and state.split()[0] in SACCT_NON_FINAL_STATES)
    if non_final:
        print(f"receipt refuses attempt={root} job_id={job_id}: accounting states {states} include non-final {non_final}; the receipt records only a job that has ended, so rerun it after the job leaves {sorted(SACCT_NON_FINAL_STATES)}", flush=True)
        return EXIT_REFUSED
    export.atomic_write_json(root / JOB_DIR / SACCT_FILE, rows)
    receipt_doc = build_run_receipt(root, plan, identity_doc, job_identity, rows, arms, slurm)
    exports = root / EXPORTS_DIR
    export.atomic_write_json(exports / RUN_RECEIPT_FILE, receipt_doc)
    report = checks_or_refusal(validate, root, "receipt")
    if report is None:
        return EXIT_REFUSED
    for check in report["checks"]:
        print(f"receipt check name={check['name']} status={check['status']} details={check.get('details')}", flush=True)
    export.write_package_readme(exports, plan, report)
    export.write_manifest(exports)
    print(f"receipt done attempt={root} job_id={job_id} sacct_rows={len(rows)} states={states} validation_overall={report['overall']} checks={len(report['checks'])}", flush=True)
    if report["overall"] != "pass" and pairs.GATE_KEY in plan and awaiting_recompute(report):
        print(f"receipt exit 0 awaiting recompute attempt={root}: every check passes or is not applicable except truth_firewall, which waits for cli perception's offline recompute (F6); score the attempt, then run cli validate", flush=True)
        return EXIT_OK
    return EXIT_OK if report["overall"] == "pass" else EXIT_VALIDATION_FAILED


def cmd_validate(args) -> int:
    """We rerun the acceptance checks with the collect-time knobs plan.json sealed (guarded)."""
    loaded = attempt_from(args.attempt, "validate")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    return guarded(root, plan, "validate", _validate, lock=False)


def _validate(root: Path, plan: dict) -> int:
    """We rerun the acceptance checks, print each verdict and refresh the package README and manifest when exports exist."""
    from r2p_harness import validate
    print(f"validate start attempt={root}", flush=True)
    report = checks_or_refusal(validate, root, "validate")
    if report is None:
        return EXIT_REFUSED
    for check in report["checks"]:
        print(f"validate check name={check['name']} status={check['status']} details={check.get('details')}", flush=True)
    exports = root / EXPORTS_DIR
    if exports.is_dir() and any(p.is_file() for p in exports.iterdir()):
        export.write_package_readme(exports, plan, report)
        export.write_manifest(exports)
    print(f"validate done attempt={root} checks={len(report['checks'])} overall={report['overall']}", flush=True)
    return EXIT_OK if report["overall"] == "pass" else EXIT_VALIDATION_FAILED


def cmd_perception(args) -> int:
    """We score the collected attempt's paired images with each requested frozen segmentation model through perception.run, which prints one refusal line and exits 3 on a refused input."""
    loaded = attempt_from(args.attempt, "perception")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    from r2p_harness import perception
    return perception.run(root, plan, args.model, args.out_root)


def cmd_intervals(args) -> int:
    """We write the paired path-traced minus rasterized intervals, safety-event bounds and perception intervals of a collected attempt through intervals.run."""
    loaded = attempt_from(args.attempt, "intervals")
    if loaded is None:
        return EXIT_REFUSED
    root, _plan = loaded
    from r2p_harness import intervals
    try:
        intervals.run(root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"intervals refuses attempt={root}: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_REFUSED
    return EXIT_OK


def cmd_gate_calibrate(args) -> int:
    """We fix the gate's theta from a passing scripted closed_loop_null attempt through perception_gate.calibrate, printing one refusal line and exiting 3 on a refused input."""
    loaded = attempt_from(args.attempt, "gate-calibrate")
    if loaded is None:
        return EXIT_REFUSED
    root, plan = loaded
    try:
        path = perception_gate.calibrate(root, plan, args.scores_root, args.out_root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"gate-calibrate refuses attempt={root}: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_REFUSED
    print(f"CALIBRATION={path}", flush=True)
    return EXIT_OK


def cmd_gate_report(args) -> int:
    """We write the gate report of the five pilot attempts through perception_gate.gate_report, printing one refusal line and exiting 3 on a refused input."""
    try:
        paths = [attempt_root_from(text) for text in (args.treatment, args.shadow, args.default, *args.null)]
        path = perception_gate.gate_report(paths[0], paths[1], paths[2], paths[3:])
    except (OSError, ValueError, KeyError) as exc:
        print(f"gate-report refuses treatment={args.treatment}: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_REFUSED
    print(f"GATE_REPORT={path}", flush=True)
    return EXIT_OK


def cmd_seed_registry(args) -> int:
    """We scan the --scan folders for attempts whose pairs flew and write the seed registry CSV and its sidecar, printing one refusal line and exiting 3 on a refused input or a scan that left anything unread."""
    started = time.monotonic()
    roots = [Path(os.path.abspath(os.path.expanduser(text))) for text in args.scan]
    out = Path(os.path.abspath(os.path.expanduser(args.out)))
    print(f"seed-registry start scan={[root.as_posix() for root in roots]} out={out}", flush=True)
    try:
        from r2p_harness import identity
        out = pairs.refuse_forbidden_root(out, "seed-registry")
        rows, summary = seed_registry.scan(roots)
        # a scan that left a plan, a folder or an outside evidence file unread writes nothing unless R2P_SEED_REGISTRY_ACCEPT_UNREAD=1
        seed_registry.refuse_unread(summary)
        csv_path, sidecar = seed_registry.write_registry(rows, summary, out, identity.git_identity(harness_repo()))
    except REFUSALS as exc:
        print(f"seed-registry refuses scan={args.scan} out={args.out}: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_REFUSED
    print(f"seed-registry done rows={summary['rows']} distinct_seeds={summary['distinct_seeds']} attempts_flown={summary['attempts_flown']} plans_skipped={len(summary['plans_skipped'])} unread={summary['unread']} accept_unread={summary['accept_unread']} evidence_outside_attempts={len(summary['orphans'])} seed_mismatches={len(summary['seed_mismatches'])} csv={csv_path} sidecar={sidecar} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    print(f"SEED_REGISTRY={csv_path}", flush=True)
    return EXIT_OK


def awaiting_recompute(validation: dict) -> bool:
    """We report whether a gated attempt's only check short of pass is truth_firewall not_run waiting for the offline recompute."""
    from r2p_harness import perception
    return perception.awaiting_only(validation)


def checks_or_refusal(validate, root: Path, label: str):
    """We run the acceptance checks of the attempt ROOT and turn an unreadable or malformed input they raise on into one refusal line naming it, returning the report or None."""
    try:
        return validate.run_checks(root)
    except ATTEMPT_REFUSALS as exc:
        print(f"{label} refuses attempt={root}: the acceptance checks could not read their inputs: {type(exc).__name__}: {exc}; repair or remove the named file and rerun {label}", flush=True)
        return None


def probe_base(settings: dict, launch_mode, scratch_parent: Path, findings: list) -> dict:
    """We resolve the base and its interpreter, digest its tree, probe its profile and storage guard, check the profile against SETTINGS in LAUNCH_MODE and compose the draft base block, adding one finding per item and stopping at the first step later steps depend on."""
    out = probe_base_static(findings)
    if "profile" not in out:
        return out
    findings.extend(base.check_profile(out["profile"], settings, str(launch_mode)))
    return probe_storage(out, settings, scratch_parent, findings)


def probe_base_static(findings: list) -> dict:
    """We resolve the base and its interpreter, digest its tree, read its git identity and probe its profile, the steps that need neither the scenario settings nor a scratch folder, adding one finding per item and stopping at the first failure."""
    from r2p_harness import identity
    out: dict = {"block": None}
    try:
        root = base.resolve_base_root()
    except REFUSALS as exc:
        _add(findings, "base_root", STATUS_FAIL, f"{type(exc).__name__}: {exc}", f"R2P_BASE_ROOT or the in-tree {base.IN_TREE_BASE_NAME} holding {base.LAUNCHER_MODULE}", "base.resolve_base_root")
        return out
    out["root"] = root
    _add(findings, "base_root", STATUS_PASS, root.path.as_posix(), f"a {base.IN_TREE_BASE_NAME} directory holding {base.LAUNCHER_MODULE}", f"source {root.source}")
    try:
        python = base.interpreter()
    except REFUSALS as exc:
        _add(findings, "interpreter", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "the Isaac Lab interpreter under R2P_ISAACLAB_ROOT", "base.interpreter")
        return out
    _add(findings, "interpreter", STATUS_PASS, str(python), "the Isaac Lab interpreter under R2P_ISAACLAB_ROOT", "base.interpreter")
    try:
        tree = base.tree_digest(root)
    except REFUSALS as exc:
        _add(findings, "tree", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "file content, no Git LFS pointer", "base.tree_digest")
        return out
    out["tree"] = tree
    _add(findings, "tree", STATUS_PASS, {"files": tree["files"], "bytes": tree["bytes"], "sha256": tree["sha256"]}, "file content, no Git LFS pointer", "base.tree_digest")
    try:
        git = identity.git_identity(root.path)
    except REFUSALS as exc:
        _add(findings, "git", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "a readable git identity or a directory outside any repository", "identity.git_identity")
        return out
    out["git"] = git
    git_detected = {"commit": git["commit"], "subtree": git["subtree"], "dirty": git["dirty"], "branch": git["branch"]}
    _add(findings, "git", STATUS_PASS if git["is_repository"] else STATUS_WARN, git_detected, "a committed base subtree", git["git_error"] or f"toplevel {git['toplevel']}")
    try:
        profile = base.run_probe(root, "profile")
    except REFUSALS as exc:
        _add(findings, "probe:profile", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "exit 0 with a profile document", base.PROBE_MODULE)
        return out
    out["profile"] = profile
    _add(findings, "probe:profile", STATUS_PASS, {"elapsed_s": profile["probe_run"]["elapsed_s"], "digest": base.profile_digest(profile)}, "exit 0 with a profile document", f"{base.PROBE_MODULE} profile")
    return out


def probe_storage(out: dict, settings: dict, scratch_parent: Path, findings: list) -> dict:
    """We probe the base storage guard of the statically probed base OUT inside SCRATCH_PARENT for the SETTINGS save mode and compose the draft base block when no item has failed, adding one finding per step."""
    root, tree, profile, git = out["root"], out["tree"], out["profile"], out["git"]
    try:
        storage = base.run_probe(root, "storage", {"scratch": Path(scratch_parent).as_posix(), "save_mode": settings["save_mode"], "keep_episodes": settings["keep_episodes"]})
        chosen = base.storage_choice(storage)
    except REFUSALS as exc:
        _add(findings, "probe:storage", STATUS_FAIL, f"{type(exc).__name__}: {exc}", f"the base storage guard accepts one of {list(base.STORAGE_DIR_CANDIDATES)}", f"{base.PROBE_MODULE} storage")
        return out
    out["storage"] = storage
    _add(findings, "probe:storage", STATUS_PASS, chosen, list(base.STORAGE_DIR_CANDIDATES), f"{storage.get('storage_module')} verdicts {storage.get('results')}")
    if any(finding.status == STATUS_FAIL for finding in findings):
        return out
    try:
        block = pairs.base_block(root, tree, profile, storage, git, BASE_PROFILE_FILE)
    except REFUSALS as exc:
        _add(findings, "base_block", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "a base block composed from this base's own probe documents", "pairs.base_block")
        return out
    out["block"] = block
    _add(findings, "base_block", STATUS_PASS, {key: block[key] for key in ("root_source", "seed_range", "session_close_supported", "storage_dir_name", "optional_pins")}, base.BASE_CONTRACT_VERSION, "pairs.base_block")
    return out


def doctor_profile_findings(profile: dict, settings, launch_mode, findings: list) -> None:
    """We check the probed profile through base.check_profile, reporting the items it reads from the scenario settings as not evaluated when the settings failed and leaving a refused launch mode to the one finding doctor already holds, so every item name stays unique."""
    derived = settings_profile_items(profile) if settings is None else set()
    checked = base.check_profile(profile, settings or {}, str(launch_mode))
    skipped = []
    for finding in checked:
        if launch_mode is None and finding.item == LAUNCH_MODE_ITEM:
            continue
        if finding.item in derived:
            skipped.append(finding.item)
            _add(findings, finding.item, STATUS_WARN, NOT_EVALUATED, finding.expected, "skipped because settings failed, so the scenario value this item checks is unknown")
            continue
        findings.append(finding)
    if launch_mode is None:
        _add(findings, f"{LAUNCH_MODE_ITEM}:flags", STATUS_WARN, NOT_EVALUATED, "the per-mode flags of base.LAUNCH_MODE_FLAGS among the parser options", f"skipped because {LAUNCH_MODE_ITEM} failed, so no mode names its flags")
    print(f"doctor profile_check items={len(checked)} settings_evaluated={settings is not None} launch_mode_evaluated={launch_mode is not None} not_evaluated={skipped}", flush=True)


def settings_profile_items(profile: dict) -> set[str]:
    """We name the base.check_profile items that read the scenario settings for PROFILE: PROFILE_SETTINGS_ITEMS, one range per base.RANGE_SETTINGS key and the parser-choice flag of each single settings key in base.LAUNCH_FLAGS."""
    flags = profile.get("flags") or {}
    items = set(PROFILE_SETTINGS_ITEMS) | {f"range:{key}" for key in base.RANGE_SETTINGS} | {base.SURVEY_MODE_FIELD} | {f"condition:{key}" for key in base.CONDITION_KEYS} | {f"dimension:{key}" for key in base.DIMENSION_KEYS}
    for source, flag in base.LAUNCH_FLAGS:
        if len(source.split()) == 1 and not source.startswith(HARNESS_SOURCE_PREFIX) and (flags.get(flag) or {}).get("choices"):
            items.add(f"flag:{flag}")
    return items


def validated_plan(scenario: str, pairs_count: int, policy: str, attempt_root: Path, probed: dict, findings: list):
    """We build the draft plan on the probed base block, build every arm argv, let the base's own validator judge them all in one probe call and attach its verdict, returning the complete plan and the launch specs or None with a failed finding."""
    from r2p_harness import arms
    try:
        draft = pairs.build_plan(scenario, pairs_count, policy, attempt_root, {}, probed["block"], gate_inputs={"tree": probed["tree"], "profile": probed["profile"]})
    except REFUSALS as exc:
        _add(findings, "plan:build", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "a plan whose seeds fit [R2P_SEED_MIN, R2P_SEED_MAX] inside the base seed range and miss the seed registry R2P_SEED_EXCLUDE_FILE names", "pairs.build_plan")
        return None, None
    _add(findings, "plan:build", STATUS_PASS, {"scenario_digest": draft["scenario_digest"], "seed_max": draft["seed_max"], "pairs": len(draft["pairs"])}, f"seed_max within {probed['block']['seed_range']}", "pairs.build_plan")
    specs = {}
    try:
        for pair in draft["pairs"]:
            for arm in pair["arms"]:
                specs[arm["run_id"]] = arms.launcher_argv(draft, pair, arm["arm"], draft["settings"])
    except REFUSALS as exc:
        _add(findings, "plan:argv", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "an argv for every arm from base.LAUNCH_FLAGS", "arms.launcher_argv")
        return None, None
    # the launch knobs are read by now and plan and doctor read the run, collect and job knobs first, so the snapshot records values; only the base.BASE_READ_ENV names pass through as raw environment entries
    draft["knob_snapshot"] = knobs.snapshot(list(PLAN_KNOBS) + (list(GATE_PLAN_KNOBS) if pairs.is_gated(policy) else []) + (list(SEED_GUARD_KNOBS) if pairs.seed_guarded(draft) else []))
    try:
        verdicts = base.run_probe(probed["root"], "validate", {"argvs": {run_id: spec["argv"] for run_id, spec in specs.items()}})
    except REFUSALS as exc:
        _add(findings, "probe:validate", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "exit 0 with a verdict per argv", f"{base.PROBE_MODULE} validate")
        return None, None
    try:
        dry = pairs.dry_validation_block(draft, verdicts)
        plan = pairs.attach_dry_validation(draft, dry)
    except REFUSALS as exc:
        _add(findings, "dry_validation", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "every argv accepted with capture enabled, the launcher seed and one resolved config", f"{verdicts.get('run_config_module')}.{base.ROLES['run_config']['apply']}")
        return None, None
    detected = {key: dry[key] for key in RECEIPT_DRY_KEYS}
    _add(findings, "dry_validation", STATUS_PASS, detected, "every argv accepted with capture enabled, the launcher seed and one resolved config", f"{verdicts.get('run_config_module')}.{base.ROLES['run_config']['apply']} arms={len(specs)}")
    return plan, specs


def identity_findings(plan: dict, launch_mode: str, probed: dict, factory_root_requested: str, findings: list):
    """We preview the identity of PLAN on the probed base and add the pin, scene and renderer findings, returning the identity document or None."""
    try:
        document = identity_document(plan, "", launch_mode, probed["root"], probed["profile"], harness_repo(), factory_root_requested)
    except IDENTITY_REFUSALS as exc:
        _add(findings, "identity", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "every pinned and composed input hashed at the effective roots", "identity.input_identity")
        return None
    inputs = document["inputs"]
    pinned = sum(1 for record in inputs["records"] if record["expected_sha256"])
    matched = sum(1 for record in inputs["records"] if record["matches_expected"] is True)
    mismatches = document["pin_mismatches"]
    _add(findings, "identity:pins", STATUS_FAIL if mismatches else STATUS_PASS, {"pinned": pinned, "matched": matched, "mismatches": mismatches}, "every pin matches the bytes at the effective roots", f"factory_root_effective {inputs['factory_root_effective']}")
    scene = inputs.get("scene") or {}
    pointer = (scene.get("pointers") or [{}])[0]
    _add(findings, "identity:scene", STATUS_PASS if inputs.get("scene_resolved_version_path") else STATUS_FAIL, {"main_entry": scene.get("main_entry"), "version_path": inputs.get("scene_resolved_version_path"), "method": pointer.get("resolution_method"), "is_current": pointer.get("resolved_is_current")}, "the scene resolves to a published version", "identity.input_identity scene")
    unknown = document["renderer_settings"]["unknown"]
    _add(findings, "identity:renderer", STATUS_WARN if unknown else STATUS_PASS, {"digest": document["renderer_settings_digest"], "unknown": unknown}, "every renderer setting read from the code that renders", "identity.renderer_settings")
    return document


def against_run_findings(arm_root: Path, profile, fallback_settings, findings: list) -> None:
    """We apply the output map, the run locator, the three record readers and the control ownership check to a real prior arm in the README section 4 layout, reading its settings from its own attempt plan when one exists."""
    from r2p_harness import arms, records
    root = Path(arm_root)
    try:
        run_id = arms.arm_run_id(root)
    except ValueError as exc:
        _add(findings, "run:arm_root", STATUS_FAIL, str(exc), "pairs/<pair_id>/<arm>", "arms.arm_run_id")
        return
    pair_id, label = root.parent.name, root.name
    _add(findings, "run:arm_root", STATUS_PASS if root.is_dir() else STATUS_FAIL, root.as_posix(), "an existing arm root pairs/<pair_id>/<arm>", f"planned run id {run_id}")
    if not root.is_dir():
        return
    plan_path = root.parents[2] / PLAN_FILE
    plan_doc = read_json(plan_path) if plan_path.is_file() else None
    settings = (plan_doc or {}).get("settings") or fallback_settings
    _add(findings, "run:settings", STATUS_PASS if settings else STATUS_FAIL, None if not settings else {key: settings.get(key) for key in ("max_steps", "capture_every", "resolution_w", "resolution_h", "pt_spp")}, "the settings the run flew", plan_path.as_posix() if plan_doc else "the current scenario knobs, because the attempt holds no plan.json")
    if not settings:
        return
    if not (plan_doc or {}).get("mode") and settings.get("controller") not in pairs.POLICIES:
        _add(findings, "run:mode", STATUS_FAIL, settings.get("controller"), sorted(pairs.POLICIES), "the attempt names no mode and its controller is not a known policy")
        return
    mode = (plan_doc or {}).get("mode") or pairs.plan_mode(pairs.POLICIES[settings["controller"]])
    metrics = root / arms.RUN_DIR / run_id / arms.METRICS_DIR
    if not metrics.is_dir():
        found = sorted((root / arms.RUN_DIR).glob(f"*/{arms.METRICS_DIR}"))
        metrics = found[0] if len(found) == 1 else metrics
    outputs = base.output_map(metrics)
    for name in (*AGAINST_RUN_REQUIRED_OUTPUTS, *AGAINST_RUN_OPTIONAL_OUTPUTS):
        found = outputs[name] is not None
        status = STATUS_PASS if found else (STATUS_WARN if name in AGAINST_RUN_OPTIONAL_OUTPUTS else STATUS_FAIL)
        _add(findings, f"run:output:{name}", status, None if outputs[name] is None else Path(outputs[name]).as_posix(), "located through the run's own manifest and status", f"found by {outputs['found'].get(name, 'missing')}")
    try:
        run = records.find_run_dir(root)
    except REFUSALS as exc:
        _add(findings, "run:find_run_dir", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "one metrics directory with capture outputs", "records.find_run_dir")
        return
    _add(findings, "run:find_run_dir", STATUS_PASS, {"run_id": run["run_id"], "state": run["state"], "steps": len(run["step_dirs"]), "capture_dir": run["capture_dir"].name}, "one metrics directory with capture outputs", f"capture found by {run['found'].get('capture_stream')}")
    _add(findings, "run:manual_frames", STATUS_WARN if run["manual_frames"] else STATUS_PASS, len(run["manual_frames"]), 0, "frames.jsonl capture_kind")
    tables = {}
    for name, reader in (("step_records", records.step_records), ("episode_records", records.episode_records)):
        try:
            table = reader(pair_id, label, mode, run)
        except REFUSALS as exc:
            _add(findings, f"run:{name}", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "every required launcher role resolved", f"records.{name}")
            continue
        tables[name] = table
        _add(findings, f"run:{name}", STATUS_PASS, {"rows": len(table.rows), "launcher_columns": len(table.header), "schema": table.schema, "header_sha256": table.header_sha256}, "every required launcher role resolved", table.source.as_posix())
        expected = ((profile or {}).get(PROFILE_RECORDER_SECTION) or {}).get(PROFILE_HEADER_KEYS[name])
        if expected is not None:
            same = list(expected) == table.launcher_header
            _add(findings, f"run:{name}:header", STATUS_PASS if same else STATUS_WARN, f"{len(table.launcher_header)} columns {table.schema} renamed {table.renamed}", f"{len(expected)} columns of the configured base's recorder", "the run was recorded by this base's recorder" if same else "the run was recorded by another recorder version; consumers read by column name")
    try:
        frames = records.frame_records(pair_id, label, mode, run, settings)
    except REFUSALS as exc:
        _add(findings, "run:frame_records", STATUS_FAIL, f"{type(exc).__name__}: {exc}", "two rows per automatic committed capture step", "records.frame_records")
    else:
        _add(findings, "run:frame_records", STATUS_PASS, {"rows": len(frames), "captured_at_filled": sum(1 for row in frames if row["captured_at"])}, "two rows per automatic committed capture step", run["frames"].as_posix())
    if "step_records" in tables:
        manifest = read_json(outputs["manifest"]) if outputs["manifest"] is not None else {}
        control = base.control_ownership(manifest, tables["step_records"].header, tables["step_records"].rows)
        _add(findings, "run:control_ownership", STATUS_FAIL if control["status"] == base.CONTROL_VIOLATED else STATUS_PASS, control["status"], [base.CONTROL_AUTOMATIC, base.CONTROL_NOT_RECORDED], json.dumps(control["details"], default=str))


def base_gate(plan: dict, root: Path, label: str):
    """We refuse a base root that moved, an interpreter that changed, a base tree whose digest differs from the plan's, naming every differing path, and a profile that no longer digests to the plan's, returning the base root and profile or None."""
    block = plan[pairs.BASE_KEY]
    try:
        base_root = base.resolve_base_root(planned=block["root"])
        python = base.interpreter()
        tree = base.tree_digest(base_root)
    except REFUSALS as exc:
        print(f"{label} refuses attempt={root}: {type(exc).__name__}: {exc}; nothing was written", flush=True)
        return None
    if base_root.source != block["root_source"]:
        print(f"{label} notice base root {base_root.path} resolved from {base_root.source}, planned from {block['root_source']}; the path is the planned one", flush=True)
    if str(python) != str(block["interpreter"]):
        print(f"{label} refuses attempt={root}: Isaac Lab interpreter detected {python} differs from the planned {block['interpreter']}; the base was probed and validated with the planned one, so set R2P_ISAACLAB_ROOT back or plan again", flush=True)
        return None
    if tree["sha256"] != block["tree_sha256"]:
        drifted, unnamed = drifted_paths(root, block, tree)
        for path in drifted or ():
            print(f"{label} drift path={path}", flush=True)
        detail = f"the differing paths could not be named: {unnamed}" if drifted is None else f"{len(drifted)} path(s) differ, first {drifted[:5]}"
        print(f"{label} refuses attempt={root}: base tree {base_root.path} digests to {tree['sha256']} over {tree['files']} files, detected against the planned {block['tree_sha256']} over {block['tree_files']} files; {detail}; the plan's profile and dry validation describe another base, so restore it or plan again", flush=True)
        return None
    try:
        profile = load_base_profile(root, plan)
    except (OSError, ValueError) as exc:
        print(f"{label} refuses attempt={root}: {exc}", flush=True)
        return None
    print(f"{label} base gate passed root={base_root.path} source={base_root.source} tree_sha256={tree['sha256'][:16]} files={tree['files']} profile_digest={block['profile_digest'][:16]} interpreter={python}", flush=True)
    return base_root, profile


def drifted_paths(root: Path, block: dict, current: dict) -> tuple[list[str] | None, str]:
    """We name every path that differs between the plan-time tree sidecar and the CURRENT tree digest, returning None with the reason instead of a count when the sidecar is absent, unreadable or does not digest to the plan's tree."""
    sidecar = root / BASE_TREE_FILE
    if not sidecar.is_file():
        return None, f"{sidecar} is absent"
    try:
        planned = read_json(sidecar)
        if not isinstance(planned, dict) or planned.get("sha256") != block["tree_sha256"]:
            return None, f"{sidecar} records {planned.get('sha256') if isinstance(planned, dict) else type(planned).__name__}, not the planned {block['tree_sha256']}"
        return base.tree_diff(planned, current), ""
    except (OSError, ValueError) as exc:
        return None, f"{sidecar} is unreadable: {type(exc).__name__}: {exc}"


def argv_gate(plan: dict, root: Path, label: str):
    """We rebuild every arm argv and refuse one whose digest differs from the argv the base validated at plan time, returning the launch specs by run id or None."""
    from r2p_harness import arms
    specs = {}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            try:
                specs[arm["run_id"]] = arms.launcher_argv(plan, pair, arm["arm"], plan["settings"])
            except REFUSALS as exc:
                print(f"{label} refuses attempt={root}: pair {pair['pair_id']} arm {arm['arm']}: {type(exc).__name__}: {exc}; nothing was written", flush=True)
                return None
    print(f"{label} argv gate passed arms={len(specs)}: every argv_sha256 equals the one the base validated at plan time", flush=True)
    return specs


def load_base_profile(root: Path, plan: dict) -> dict:
    """We read base_profile.json of the attempt and refuse one that does not digest to the plan's profile_digest."""
    path = root / BASE_PROFILE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent; plan writes the base profile beside plan.json, so plan again")
    profile = read_json(path)
    recorded = plan[pairs.BASE_KEY]["profile_digest"]
    detected = base.profile_digest(profile)
    if detected != recorded:
        raise ValueError(f"{path} digests to {detected}, detected against the plan's profile_digest {recorded}; the profile was edited after the plan was built, so plan again")
    return profile


def identity_document(plan: dict, job_id: str, launch_mode: str, base_root, profile: dict, repo: Path, factory_root_requested: str) -> dict:
    """We assemble identity.json for one attempt from the planned base, its profile and the dry-validated config: harness and base code identity, every hashed input at the effective Factory root, the renderer settings and the pin mismatches, so plan, run and an offline rebuild write the same document."""
    from r2p_harness import identity
    settings = plan["settings"]
    block = plan[pairs.BASE_KEY]
    dry = block[pairs.DRY_VALIDATION_KEY]
    effective = dry["factory_root_effective"]
    inputs = identity.input_identity(base_root, profile, settings, effective, factory_root_requested, config=dry["config"])
    renderer = identity.renderer_settings(settings, effective, profile, config=dry["config"], dimensions=block.get(pairs.DIMENSIONS_KEY))
    mismatches = list(identity.pin_check(inputs))
    tree_sha256 = inputs["base_tree"]["sha256"]
    root = base_root.path if isinstance(base_root, base.BaseRoot) else Path(base_root)
    document = {
        "schema_version": schema.SCHEMA_VERSION,
        "contract_version": base.BASE_CONTRACT_VERSION,
        "attempt_id": plan["attempt_id"],
        "recorded_utc": utc_now(),
        "slurm_job_id": job_id,
        "base_root": root.as_posix(),
        "base_root_source": inputs["base_root_source"],
        "base_tree_sha256": tree_sha256,
        "base_tree_matches_plan": tree_sha256 == block["tree_sha256"],
        "base_profile_digest": inputs["profile_digest"],
        "factory_root_effective": inputs["factory_root_effective"],
        "factory_root_requested": inputs["factory_root_requested"],
        "harness_repo": Path(repo).as_posix(),
        "launch_mode": launch_mode,
        "base_identity": inputs["base_git"],
        "harness_identity": identity.harness_identity(repo),
        "inputs": inputs,
        "renderer_settings": renderer,
        "renderer_settings_digest": identity.renderer_settings_digest(renderer),
        "pin_mismatches": mismatches,
    }
    print(f"identity_document attempt_id={plan['attempt_id']} job_id={job_id!r} launch_mode={launch_mode} records={len(inputs.get('records', []))} pin_mismatches={len(mismatches)} base_tree_sha256={tree_sha256[:16]} matches_plan={document['base_tree_matches_plan']} factory_root_effective={effective} requested={factory_root_requested or 'none'} renderer_digest={document['renderer_settings_digest'][:16]}", flush=True)
    return document


def arm_workers_knob() -> int:
    """We read the arm worker count through arms.arm_workers, refusing, for the caller to report in one line, a count below one."""
    from r2p_harness import arms
    return arms.arm_workers()


def divergence_tolerance() -> float:
    """We read the step divergence tolerance collect compares the two arms' telemetry with."""
    return knob_float("R2P_DIVERGENCE_TOLERANCE", 0.0)


def deferred_knobs() -> dict:
    """We read every plan knob whose reader runs only in run, collect or the job script, with that reader's inline default, so plan records the value the later step applies when the environment leaves it unset and refuses a malformed one before anything is written."""
    from r2p_harness import arms
    return {
        "R2P_DIVERGENCE_TOLERANCE": divergence_tolerance(),
        "R2P_REPLAY_SOURCE_ARM": replay_source_arm(),
        # base.close_session reads it when a streamed arm's session closes
        "R2P_SESSION_CLOSE_STALL_S": knob_float("R2P_SESSION_CLOSE_STALL_S", 60.0),
        # records.frame_records reads these when collect builds the frame rows
        "R2P_IMAGE_STATS": knob_bool("R2P_IMAGE_STATS", True),
        "R2P_SATURATION_LEVEL": knob_int("R2P_SATURATION_LEVEL", 250),
        # slurm.start_gpu_sampler reads it inside the job
        "R2P_GPU_SAMPLE_S": knob_float("R2P_GPU_SAMPLE_S", 1.0),
        # sbatch/r2p_pairs.sbatch passes these to jwst-gpu-preflight probe, whose --seconds and --warmup-s take floats
        "R2P_PROBE_SECONDS": knob_float("R2P_PROBE_SECONDS", 300.0),
        "R2P_PROBE_WARMUP_S": knob_float("R2P_PROBE_WARMUP_S", 60.0),
        # cmd_run holds the worker count at this per-arm peak to the grant's budget
        "R2P_ARM_PEAK_MIB": arms.arm_peak_mib(),
        # cmd_run's workers reserve their Kit cache slots under this root, at most this many at once
        "R2P_KIT_CACHE_ROOT": str(base.kit_cache_root()),
        "R2P_KIT_CACHE_SLOTS": base.kit_cache_slots(),
    }


def attempt_from(text: str, label: str):
    """We resolve and load the attempt the --attempt argument names, printing one refusal line for LABEL and returning None when its plan is absent, of another harness version or recorded for another root, else the root and plan."""
    root = Path(os.path.abspath(os.path.expanduser(text)))
    try:
        root = attempt_root_from(text)
        return root, load_attempt(root)
    except ATTEMPT_REFUSALS as exc:
        print(f"{label} refuses attempt={root}: {type(exc).__name__}: {exc}; nothing was written", flush=True)
        return None


def attempt_root_from(text: str) -> Path:
    """We turn the --attempt argument into an absolute path that holds a plan, without resolving symlinks."""
    root = Path(os.path.abspath(os.path.expanduser(text)))
    if not (root / PLAN_FILE).is_file():
        raise FileNotFoundError(f"attempt root {root} has no {PLAN_FILE}; run plan first")
    return root


def load_attempt(root: Path) -> dict:
    """We load the plan under ROOT and refuse one whose recorded attempt root points elsewhere."""
    plan = pairs.load_plan(root / PLAN_FILE)
    if plan["attempt_root"] != root.as_posix():
        raise ValueError(f"attempt root {root} differs from plan attempt_root {plan['attempt_root']}; the arm roots in the plan would point elsewhere, so the plan must be rebuilt for a moved attempt")
    return plan


def harness_repo() -> Path:
    """We name the repository that holds this package, three levels above it, because identity must describe the code that actually ran."""
    return _HARNESS_REPO


def required_json(path: Path, root: Path, label: str, why: str):
    """We read a JSON file a subcommand cannot proceed without, printing one refusal line and returning None when it is absent."""
    if not path.is_file():
        print(f"{label} refuses attempt={root}: {path} is absent; {why}; nothing was written", flush=True)
        return None
    return read_json(path)


def attempt_header(table: str, found: dict, profile: dict):
    """We return the one launcher header the accepted arms of an attempt carry for TABLE, the probed recorder columns when no arm was accepted, or None when two arms carry different headers."""
    digests = {entry.header_sha256 for entry in found.values()}
    expected = list(((profile or {}).get(PROFILE_RECORDER_SECTION) or {}).get(PROFILE_HEADER_KEYS[table]) or [])
    if len(digests) > 1:
        return None
    if digests:
        first = next(iter(found.values()))
        header, launcher = list(first.header), list(first.launcher_header)
        source = f"{len(found)} accepted arm table(s)"
    else:
        from r2p_harness import records
        # the tables carry the launcher header under the harness column names, so the probed recorder columns pass through the same mapping
        header, launcher = records.harness_header(table, expected), expected
        source = f"{BASE_PROFILE_FILE} {PROFILE_RECORDER_SECTION}.{PROFILE_HEADER_KEYS[table]}, because no arm was accepted"
    print(f"collect launcher header table={table} source={source} columns={len(header)} header_sha256={base.header_sha256(header)[:16]} renamed={[c for c in launcher if c not in header]} equals_profile={launcher == expected}", flush=True)
    return header


def provisional_only(validation: dict, gated: bool = False) -> bool:
    """We report whether the only check short of pass is clean_headless_export left not_run, the state of a collect that ran before the job ended, and, for a GATED attempt, truth_firewall not_run waiting for the offline recompute."""
    for check in validation.get("checks", []):
        if check["status"] in ("pass", "not_applicable"):
            continue
        if check["name"] == "clean_headless_export" and check["status"] == "not_run":
            continue
        if gated and check["name"] == "truth_firewall" and check["status"] == "not_run" and str(check.get("details", "")).startswith(perception_gate.AWAITING_RECOMPUTE):
            continue
        return False
    return True


def relative_to_root(path, root: Path) -> str:
    """We render PATH relative to the attempt ROOT when it lies inside it, so exports never name the private tree the attempt ran in."""
    candidate = Path(path)
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return candidate.as_posix()


def parse_max_rss_kib(cell) -> int | None:
    """We turn a sacct MaxRSS cell into KiB, treating a bare number as bytes and a suffix as its unit, and refuse any other shape."""
    text = "" if cell is None else str(cell).strip()
    if not text:
        return None
    match = _MAX_RSS_PATTERN.match(text)
    if match is None:
        raise ValueError(f"sacct {SACCT_MAX_RSS_COLUMN} cell {text!r} is not a number with an optional K, M, G, T or P suffix")
    value, unit = float(match.group(1)), match.group(2)
    if not unit:
        return int(round(value / _BYTES_PER_KIB))
    return int(round(value * _MAX_RSS_KIB_PER_UNIT[unit]))


def max_rss_kib_from_sacct(sacct_rows: list, job_id) -> tuple[int | None, list[str]]:
    """We return the peak MaxRSS in KiB over the step rows of JOB_ID and the step ids that carried a value, because accounting reports RSS per step, never per arm."""
    if job_id in (None, "") or not isinstance(sacct_rows, list):
        return None, []
    prefix = f"{job_id}."
    peak = None
    steps = []
    for row in sacct_rows:
        if not isinstance(row, dict) or not str(row.get(SACCT_JOB_ID_COLUMN, "")).startswith(prefix):
            continue
        kib = parse_max_rss_kib(row.get(SACCT_MAX_RSS_COLUMN))
        if kib is None:
            continue
        steps.append(str(row[SACCT_JOB_ID_COLUMN]))
        peak = kib if peak is None else max(peak, kib)
    return peak, steps


def concurrent_arms_from_receipts(plan: dict, arms, job_id) -> int:
    """We count the most arms whose receipts show overlapping start and end stamps within JOB_ID, the measured worker count."""
    intervals = []
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            receipt = load_receipt_if_present(arms, Path(arm["arm_root"]))
            if receipt is None or str(receipt.get("slurm_job_id", "")) != str(job_id):
                continue
            started, ended = receipt.get("started_utc"), receipt.get("ended_utc")
            if not started or not ended:
                raise ValueError(f"receipt for pair {pair['pair_id']} arm {arm['arm']} lacks started_utc or ended_utc: {started!r} {ended!r}")
            intervals.append((str(started), str(ended)))
    peak = 0
    for started, _ in intervals:
        live = sum(1 for other_start, other_end in intervals if other_start <= started < other_end)
        peak = max(peak, live)
    return peak


def concurrent_captures_from_frames(plan: dict, arms, job_id):
    """We count the most arms of JOB_ID whose capture windows, from the first to the last captured_at of their own frames.jsonl, overlap, the workers that flew at once; an arm that was not accepted and left no stamped frames is left out by name, and the count is None only when an accepted arm's frames carry no stamp or no arm has any."""
    from r2p_harness import records
    windows, skipped = [], []
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            receipt = load_receipt_if_present(arms, Path(arm["arm_root"]))
            if receipt is None or str(receipt.get("slurm_job_id", "")) != str(job_id):
                continue
            accepted = receipt.get("accepted") is True
            frames = None
            try:
                frames = base.output_map(Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR)["frames"]
                stamps = [row.get(records.CAPTURED_AT_KEY) for row in (records.read_jsonl(frames) if frames is not None and Path(frames).is_file() else [])]
                if not stamps or not all(stamps):
                    if not accepted:
                        # a launcher that failed before its first capture says nothing about the other arms' overlap
                        skipped.append(arm["run_id"])
                        continue
                    print(f"concurrent_captures arm={arm['run_id']} frames={frames} stamps={len(stamps)}: an accepted arm without a capture stamp on every frame, so the capture overlap is unknown", flush=True)
                    return None
                moments = sorted(datetime.datetime.fromisoformat(str(stamp)) for stamp in stamps)
            except (OSError, ValueError) as exc:
                if not accepted:
                    skipped.append(arm["run_id"])
                    continue
                # an accepted arm whose frames cannot be read makes the overlap unknown without costing the run summary
                print(f"concurrent_captures arm={arm['run_id']} frames={frames} unreadable: {type(exc).__name__}: {exc}; the capture overlap is unknown", flush=True)
                return None
            windows.append((moments[0], moments[-1], arm["run_id"]))
    if not windows and skipped:
        print(f"concurrent_captures job_id={job_id} no arm has stamped frames; rejected arms without frames {skipped}", flush=True)
        return None
    peak = max((sum(1 for other_start, other_end, _ in windows if other_start <= start <= other_end) for start, _end, _run in windows), default=0)
    print(f"concurrent_captures job_id={job_id} windows={[(run_id, start.isoformat(), end.isoformat()) for start, end, run_id in windows]} rejected_without_frames={skipped} peak={peak}", flush=True)
    return peak


def read_run_summary(root: Path):
    """We read job/run_summary.json written by run, or None when run never finished its loop."""
    return read_json_if_present(root / JOB_DIR / RUN_SUMMARY_FILE)


def flew_accepted_arms(summary: dict) -> bool:
    """We say whether one run summary's job flew at least one arm it accepted, as opposed to skipping accepted arms or rejecting every arm it flew."""
    accepted, skipped = summary.get("arms_accepted"), summary.get("arms_skipped")
    return isinstance(accepted, int) and isinstance(skipped, int) and accepted - skipped > 0


def job_summaries(root: Path) -> list[dict]:
    """We list the run summaries of every cli run of the attempt, the earlier ones moved to previous_jobs/ first, then the latest."""
    found = []
    previous = root / JOB_DIR / PREVIOUS_JOBS_DIR
    if previous.is_dir():
        for folder in sorted(path for path in previous.iterdir() if path.is_dir()):
            doc = read_json_if_present(folder / RUN_SUMMARY_FILE)
            if isinstance(doc, dict):
                found.append(doc)
    latest = read_run_summary(root)
    if isinstance(latest, dict):
        found.append(latest)
    return found


def replay_source_arm() -> str:
    """We read which arm run supplies the replay records and refuse a label that is not an arm."""
    source_arm = knob_str("R2P_REPLAY_SOURCE_ARM", "rasterized")
    if source_arm not in pairs.ARMS:
        raise ValueError(f"R2P_REPLAY_SOURCE_ARM={source_arm!r} is not an arm label; arms are {pairs.ARMS}")
    return source_arm


# the knobs collect builds the exports with and the checks judge them with; plan.json seals each (deferred_knobs), so a collect, receipt or validate in a later job applies the planned value
SEALED_COLLECT_KNOBS = ("R2P_DIVERGENCE_TOLERANCE", "R2P_REPLAY_SOURCE_ARM", "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL")
# their readers' inline defaults (divergence_tolerance, replay_source_arm, records.frame_records; a test holds the two equal), so a planned default needs no environment change and the knob lines print as before
SEALED_COLLECT_DEFAULTS = {"R2P_DIVERGENCE_TOLERANCE": 0.0, "R2P_REPLAY_SOURCE_ARM": "rasterized", "R2P_IMAGE_STATS": True, "R2P_SATURATION_LEVEL": 250}
# off by default: 1 makes run, collect and receipt hold an exclusive flock on the attempt directory, so two of them never work one attempt at once across jobs (README section 3)
ATTEMPT_LOCK_KNOB = "R2P_ATTEMPT_LOCK"
# off by default: 1 makes collect keep each accepted arm's built tables under job/collect_cache/ and reuse them on a rerun, so a requeued collect resumes instead of decoding every image again (README section 3)
COLLECT_CACHE_KNOB = "R2P_COLLECT_CACHE"
COLLECT_CACHE_DIR = "collect_cache"


class AttemptLocked(RuntimeError):
    """Another process holds the attempt lock."""


def collect_knob_values() -> dict:
    """We read the sealed collect-time knobs with their readers' inline defaults."""
    return {"R2P_DIVERGENCE_TOLERANCE": divergence_tolerance(), "R2P_REPLAY_SOURCE_ARM": replay_source_arm(),
            "R2P_IMAGE_STATS": knob_bool("R2P_IMAGE_STATS", True), "R2P_SATURATION_LEVEL": knob_int("R2P_SATURATION_LEVEL", 250)}


@contextlib.contextmanager
def sealed_collect_knobs(plan: dict, label: str):
    """We apply for the block the collect-time knobs plan.json sealed, refusing an environment that sets another value with both named; a planned value equal to its reader's default with the environment unset changes nothing, another one is set and printed; the environment is restored afterwards, and a plan that never sealed a knob leaves it to the environment."""
    snapshot = plan.get("knob_snapshot") if isinstance(plan.get("knob_snapshot"), dict) else {}
    saved = {name: os.environ.get(name) for name in SEALED_COLLECT_KNOBS}
    conflicts, applied = [], {}
    for name in SEALED_COLLECT_KNOBS:
        planned, raw = snapshot.get(name), saved[name]
        if planned is None:
            continue
        if raw not in (None, ""):
            if knobs.cast_value(name, raw, type(planned)) != planned:
                conflicts.append(f"{name}: the environment sets {raw!r} but plan.json sealed {planned!r}")
            continue
        if planned != SEALED_COLLECT_DEFAULTS[name]:
            applied[name] = planned
    if conflicts:
        raise ValueError(f"the collect-time knobs differ from the plan: {'; '.join(conflicts)}; collect builds and the checks judge the exports with the values plan.json sealed, so unset the variable or set it to the planned value")
    try:
        for name, value in applied.items():
            os.environ[name] = str(value)
        if applied:
            print(f"{label} sealed knobs attempt_id={plan.get('attempt_id')} took from plan.json knob_snapshot {({name: {'planned': value, 'default': SEALED_COLLECT_DEFAULTS[name]} for name, value in applied.items()})}", flush=True)
        yield applied
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def lock_holders(root: Path) -> str:
    """We name the processes /proc/locks lists as holding a flock on ROOT, with each one's Slurm job and command line where readable."""
    try:
        st = os.stat(root)
        token = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        with open("/proc/locks", encoding="utf-8") as handle:
            pids = sorted({line.split()[4] for line in handle if " FLOCK " in f" {line} " and token in line.split() and "->" not in line})
    except (OSError, IndexError) as exc:
        return f"holder unknown: {type(exc).__name__}: {exc}"
    found = []
    for pid in pids:
        job, command = "unknown", "unknown"
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            job = next((entry.split(b"=", 1)[1].decode() for entry in environ if entry.startswith(b"SLURM_JOB_ID=")), "unset")
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError as exc:
            job = f"unreadable ({type(exc).__name__})"
        found.append(f"pid={pid} job={job} command={command!r}")
    return "; ".join(found) if found else "holder not listed in /proc/locks"


@contextlib.contextmanager
def attempt_lock(root: Path, label: str):
    """With R2P_ATTEMPT_LOCK=1 we hold an exclusive flock on the attempt directory for the block and refuse at once, naming the holder, when another process holds it; with the default 0 we take nothing."""
    if not knob_bool(ATTEMPT_LOCK_KNOB, False):
        yield None
        return
    import fcntl
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AttemptLocked(f"another process holds the attempt lock on {root} ({lock_holders(root)}); run, collect and receipt of one attempt never overlap, so wait for it to end ({ATTEMPT_LOCK_KNOB}=1)") from None
        print(f"{label} attempt lock held path={root} pid={os.getpid()} job_id={os.environ.get('SLURM_JOB_ID', 'unset')} {ATTEMPT_LOCK_KNOB}=1", flush=True)
        yield root
    finally:
        os.close(fd)


def guarded(root: Path, plan: dict, label: str, body, lock: bool) -> int:
    """We run BODY(root, plan) holding the attempt lock when LOCK asks for it (attempt_lock) and with the collect-time knobs plan.json sealed (sealed_collect_knobs), printing one refusal line and writing nothing when either refuses."""
    with contextlib.ExitStack() as stack:
        try:
            if lock:
                stack.enter_context(attempt_lock(root, label))
            stack.enter_context(sealed_collect_knobs(plan, label))
        except (AttemptLocked, ValueError) as exc:
            print(f"{label} refuses attempt={root}: {exc}; nothing was written", flush=True)
            return EXIT_REFUSED
        return body(root, plan)


def collect_cache(root: Path, plan: dict, settings: dict, source_arm: str, tolerance: float):
    """With R2P_COLLECT_CACHE=1 we return the per-arm cache state of this collect, its key base holding every input that changes an arm's tables (the harness source, the collect-time knobs, the settings, the plan mode and the attempt root); with the default 0 None."""
    if not knob_bool(COLLECT_CACHE_KNOB, False):
        return None
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    base_key = {"harness_source_sha256": digest.hexdigest(), "knobs": {**collect_knob_values(), "R2P_REPLAY_SOURCE_ARM": source_arm, "R2P_DIVERGENCE_TOLERANCE": tolerance},
                "settings": settings, "mode": plan["mode"], "attempt_root": root.as_posix(), "schema_version": schema.SCHEMA_VERSION}
    folder = root / JOB_DIR / COLLECT_CACHE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    print(f"collect cache on {COLLECT_CACHE_KNOB}=1 dir={folder} harness_source_sha256={base_key['harness_source_sha256'][:16]} knobs={base_key['knobs']}", flush=True)
    return {"dir": folder, "base_key": base_key, "hits": 0, "misses": 0, "saved_s": 0.0}


def cached_arm_tables(cache, root: Path, plan: dict, pair: dict, arm: dict, settings: dict, source_arm: str):
    """We return collect_arm_tables for one accepted arm, from the cache when its key (base key plus the arm's receipt sha256 and run id) matches a stored entry, otherwise built and stored atomically; without a cache we build."""
    if cache is None:
        return collect_arm_tables(root, plan, pair, arm, settings, source_arm)
    import hashlib
    import pickle
    receipt_path = Path(arm["arm_root"]) / RECEIPT_FILE
    key_doc = {**cache["base_key"], "pair_id": pair["pair_id"], "arm": arm["arm"], "run_id": arm["run_id"], "arm_root": arm["arm_root"], "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(key_doc, sort_keys=True, default=str).encode()).hexdigest()
    path = cache["dir"] / f"{arm['run_id']}.{key[:16]}.pkl"
    if path.is_file():
        with open(path, "rb") as handle:
            entry = pickle.load(handle)
        if entry.get("key") == key:
            cache["hits"] += 1
            cache["saved_s"] += entry["elapsed_s"]
            print(f"collect cache hit pair_id={pair['pair_id']} arm={arm['arm']} key={key[:16]} path={path} age_s={time.time() - path.stat().st_mtime:.0f} saved_s={entry['elapsed_s']:.1f}", flush=True)
            return entry["built"], entry["run"], entry["launcher"]
    print(f"collect cache miss pair_id={pair['pair_id']} arm={arm['arm']} key={key[:16]} receipt={receipt_path}", flush=True)
    started = time.monotonic()
    built, run, launcher = collect_arm_tables(root, plan, pair, arm, settings, source_arm)
    elapsed = time.monotonic() - started
    fd, tmp = tempfile.mkstemp(dir=cache["dir"], prefix=f".{arm['run_id']}.")
    with os.fdopen(fd, "wb") as handle:
        pickle.dump({"key": key, "key_doc": key_doc, "elapsed_s": elapsed, "built": built, "run": run, "launcher": launcher}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    cache["misses"] += 1
    print(f"collect cache stored pair_id={pair['pair_id']} arm={arm['arm']} key={key[:16]} path={path} bytes={path.stat().st_size} elapsed_s={elapsed:.1f}", flush=True)
    return built, run, launcher


def require_mode_key(table: str) -> list[str]:
    """We refuse to export both modes into TABLE unless the schema keys it by mode, because the replay rows repeat the source arm's keys."""
    keys = schema.keys(table)
    if "mode" not in keys:
        raise ValueError(f"collect: README section 7 keys {table} by mode but the schema file keys it by {keys}; the replay rows relabeled from the source arm would collide with its {pairs.MODES[1]} rows, so schemas/{schema.SCHEMA_PATH.name} must add mode to the key before collect can export both modes")
    return keys


def utc_now() -> str:
    """We stamp UTC to the second."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path):
    """We read a required JSON file and fail loudly when it is absent."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"required file missing: {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_json_if_present(path: Path):
    """We read an optional JSON file, returning None when it is absent and printing that it is."""
    if path is None or not Path(path).is_file():
        print(f"collect: optional file absent {path}", flush=True)
        return None
    return read_json(path)


def load_receipt_if_present(arms, arm_root: Path):
    """We load an arm receipt through arms.load_receipt when its file exists, else return None."""
    if not (arm_root / RECEIPT_FILE).is_file():
        return None
    return arms.load_receipt(arm_root)


def first_present(mapping, keys):
    """We return the first non-empty value among KEYS in MAPPING, or None."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value not in (None, ""):
            return value
    return None


def count_csv_rows(path: Path) -> int:
    """We count the data rows of a CSV written by this module."""
    with open(path, encoding="utf-8") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def identity_inputs(identity_doc: dict) -> dict:
    """We return the inputs block that identity.input_identity wrote into identity.json, refusing a document whose block holds no list of hashed inputs."""
    inputs = identity_doc.get("inputs") if isinstance(identity_doc, dict) else None
    if not isinstance(inputs, dict) or not any(isinstance(inputs.get(key), list) for key in IDENTITY_ROWS_KEYS):
        detected = sorted(inputs) if isinstance(inputs, dict) else type(inputs).__name__
        raise ValueError(f"identity.json carries no inputs block with a list under one of {IDENTITY_ROWS_KEYS} as identity.input_identity writes it; document keys {sorted(identity_doc) if isinstance(identity_doc, dict) else type(identity_doc).__name__} inputs {detected}")
    return inputs


def identity_rows_from(identity_doc: dict) -> list[dict]:
    """We turn the hashed inputs of identity.json into validated identity_records rows, replacing the base root it records, the harness repository, the home directory and the private scratch with their tokens."""
    from r2p_harness import identity
    inputs = identity_inputs(identity_doc)
    if not any(inputs.get(key) for key in IDENTITY_ROWS_KEYS):
        raise ValueError(f"identity.json inputs holds no identity rows under {IDENTITY_ROWS_KEYS}; identity.input_identity always hashes at least the pinned inputs")
    rows = identity.identity_records(inputs)
    # identity.json from run and plan always records its base root; a bare inputs block records none of its roots, so its rows pass through as hashed
    tokens = public_path_tokens(identity_doc) if identity_path_tokens(identity_doc) else []
    rewritten = 0
    for row in rows:
        tokened = tokenize_path(row["path"], tokens)
        rewritten += int(tokened != row["path"])
        row["path"] = tokened
    print(f"collect identity_records rows={len(rows)} pinned={sum(1 for r in rows if r['expected_sha256'])} matching={sum(1 for r in rows if r['matches_expected'] is True)} paths_tokenized={rewritten} tokens={[name for _, name in tokens]}", flush=True)
    return rows


def identity_path_tokens(identity_doc: dict) -> list[tuple[str, str]]:
    """We list the (absolute root, knob name) pairs identity.json names, longest root first, so a nested root is replaced before its parent."""
    tokens = []
    for key, knob_name in IDENTITY_PATH_TOKENS:
        root = identity_doc.get(key) if isinstance(identity_doc, dict) else None
        if isinstance(root, str) and root.startswith("/"):
            tokens.append((Path(root).as_posix(), knob_name))
    return sorted(tokens, key=lambda item: len(item[0]), reverse=True)


def tokenize_path(path: str, tokens: list[tuple[str, str]]) -> str:
    """We replace the longest matching root prefix of PATH with ${KNOB} and leave every other path as it is."""
    for root, knob_name in tokens:
        if path == root:
            return f"${{{knob_name}}}"
        if path.startswith(root + "/"):
            return f"${{{knob_name}}}/{path[len(root) + 1:]}"
    return path


def public_path_tokens(identity_doc: dict) -> list[tuple[str, str]]:
    """We extend the identity root tokens with the harness repository, the home directory and the member's two private scratch areas, longest root first, so a published document names no private tree."""
    tokens = identity_path_tokens(identity_doc)
    repo = identity_doc.get("harness_repo") if isinstance(identity_doc, dict) else None
    tokens.append((Path(repo).as_posix() if isinstance(repo, str) and repo.startswith("/") else harness_repo().as_posix(), HARNESS_REPO_TOKEN))
    tokens.append((Path.home().as_posix(), HOME_TOKEN))
    tokens.append(((SCRATCH_PARENT / getpass.getuser()).as_posix(), SCRATCH_TOKEN))
    tokens.append(((SCRATCH2_PARENT / getpass.getuser()).as_posix(), SCRATCH2_TOKEN))
    return sorted(tokens, key=lambda item: len(item[0]), reverse=True)


def public_value(value, root: Path, tokens: list[tuple[str, str]]):
    """We copy a JSON value with every string made relative to the attempt ROOT and every remaining token root replaced, recursing into dicts and lists, for a document published inside exports/."""
    from r2p_harness import validate
    if isinstance(value, dict):
        return {key: public_value(item, root, tokens) for key, item in value.items()}
    if isinstance(value, list):
        return [public_value(item, root, tokens) for item in value]
    if isinstance(value, str):
        return validate.public_text(value, root, tokens)
    return value


def public_identity(block, tokens: list[tuple[str, str]]):
    """We copy an identity block with every absolute path under a tokenized root replaced by its token, recursing into nested dicts and lists."""
    if isinstance(block, dict):
        return {key: public_identity(value, tokens) for key, value in block.items()}
    if isinstance(block, list):
        return [public_identity(value, tokens) for value in block]
    if isinstance(block, str) and block.startswith("/"):
        return tokenize_path(block, tokens)
    return block


def identity_summary(identity_doc: dict) -> dict:
    """We return the eight identity-derived pair_manifest values from the inputs block, flat or under its summary, refusing one that lacks any of them."""
    inputs = identity_inputs(identity_doc)
    nested = inputs.get(IDENTITY_SUMMARY_KEY) if isinstance(inputs.get(IDENTITY_SUMMARY_KEY), dict) else {}
    values = {}
    for column in IDENTITY_SUMMARY_COLUMNS:
        if column in inputs:
            values[column] = inputs[column]
        elif column in nested:
            values[column] = nested[column]
    missing = [column for column in IDENTITY_SUMMARY_COLUMNS if column not in values]
    if missing:
        raise ValueError(f"identity.json inputs lacks the summary values {missing} both flat and under {IDENTITY_SUMMARY_KEY!r}; keys {sorted(inputs)}")
    return values


def collect_arm_tables(root: Path, plan: dict, pair: dict, arm: dict, settings: dict, source_arm: str) -> tuple[dict, dict, dict]:
    """We build one accepted arm's step, episode and frame rows in the plan mode, add the replay rows and the frame divergence when it is the replay source arm, and return the rows by table, the located run and the launcher tables of the plan mode."""
    from r2p_harness import divergence, records
    pair_id, label, mode = pair["pair_id"], arm["arm"], plan["mode"]
    run = records.find_run_dir(Path(arm["arm_root"]))
    if run["run_id"] != arm["run_id"]:
        print(f"collect notice pair_id={pair_id} arm={label} run_id detected {run['run_id']!r} in the launcher outputs, planned {arm['run_id']!r}; the pair manifest carries the planned id and the receipt's acceptance verdict governs", flush=True)
    built = {"step_records": [], "episode_records": [], "frame_records": [], "frame_divergence": []}
    launcher = {}
    # README section 5: the source arm yields both modes, and records.* select the capture-step subset themselves in replay mode
    modes = (mode, REPLAY_MODE) if label == source_arm else (mode,)
    frame_rows = None
    for table_mode in modes:
        for name, reader in (("step_records", records.step_records), ("episode_records", records.episode_records)):
            table = reader(pair_id, label, table_mode, run)
            # both modes read the one launcher file, so they carry one header
            if name in launcher and launcher[name].header_sha256 != table.header_sha256:
                raise ValueError(f"collect_arm_tables pair {pair_id} arm {label}: {name} header of mode {table_mode} differs from mode {mode} ({table.header_sha256} against {launcher[name].header_sha256})")
            launcher.setdefault(name, table)
            built[name].extend(table.rows)
        # README section 5: frame rows depend on the mode only through its label, so the replay rows relabel the plan-mode rows instead of hashing and decoding every image again
        frame_rows = records.frame_records(pair_id, label, table_mode, run, settings, image_root=root) if frame_rows is None else records.relabel_frame_rows(frame_rows, table_mode)
        built["frame_records"].extend(frame_rows)
        if table_mode == REPLAY_MODE:
            built["frame_divergence"] = divergence.frame_divergence_rows(frame_rows, root=root)
    counts = {name: len(rows) for name, rows in built.items()}
    headers = {name: f"{len(table.header)}:{table.header_sha256[:16]}" for name, table in launcher.items()}
    print(f"collect arm pair_id={pair_id} arm={label} accepted=True modes={list(modes)} run_id={run['run_id']} state={run['state']} rows={counts} launcher_headers={headers} manual_frames={len(run['manual_frames'])}", flush=True)
    return built, run, launcher


def pair_divergence_row(pair_id: str, mode: str, path_a: Path, path_b: Path, tolerance: float) -> dict:
    """We compare the two arms' telemetry of one pair step by step and return its divergence.csv row."""
    from r2p_harness import divergence, records
    arm_a, arm_b = pairs.ARMS
    rows_a, rows_b = records.read_harness_rows("step_records", path_a), records.read_harness_rows("step_records", path_b)
    result = divergence.compare_steps(rows_a, rows_b, tolerance)
    row = divergence.divergence_row(pair_id, mode, arm_a, arm_b, result, tolerance, divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b))
    print(f"collect divergence pair_id={pair_id} mode={mode} steps_compared={row['steps_compared']} detected={row['divergence_detected']} first_step={row['first_divergence_step']!r} sha_equal={row['telemetry_sha256_a'] == row['telemetry_sha256_b']}", flush=True)
    return row


def pair_manifest_row(plan: dict, pair: dict, arm: dict, identity_doc: dict, receipt, status, manifest, job_identity: dict, frame_pairs_seen, header_digests: dict, conditions_sha256: str = "") -> dict:
    """We join plan, base block, identity, receipt, the attempt's launcher header digests and the arm's own manifest and status into one pair_manifest row."""
    settings = plan["settings"]
    seeds = pair["seeds"]
    policy = plan["policy"]
    block = plan[pairs.BASE_KEY]
    base_git = identity_doc.get("base_identity") or {}
    harness = identity_doc.get("harness_identity") or {}
    if "commit" not in harness and isinstance(harness.get(IDENTITY_GIT_KEY), dict):
        harness = harness[IDENTITY_GIT_KEY]
    manifest = manifest or {}
    status = status or {}
    tokens = public_path_tokens(identity_doc)
    receipt_dict = receipt or {}
    attempt_root = Path(plan["attempt_root"])
    reasons = receipt_dict.get("reasons") if receipt is not None else [f"no {RECEIPT_FILE} under {relative_to_root(arm['arm_root'], attempt_root)}"]
    reasons_text = "; ".join(str(reason) for reason in reasons) if isinstance(reasons, (list, tuple)) else ("" if reasons is None else str(reasons))
    # a launcher log tail in the reasons can name the base or the clone, so the exported text names them by token
    reasons_text = public_value(reasons_text, attempt_root, tokens)
    counts = receipt_dict.get("counts") if isinstance(receipt_dict.get("counts"), dict) else {}
    frame_pairs = counts.get("frame_pairs")
    if frame_pairs is None:
        frame_pairs = "" if frame_pairs_seen is None else frame_pairs_seen
    control = receipt_dict.get("control_ownership")
    row = {
        "pair_id": pair["pair_id"],
        "pair_index": pair["pair_index"],
        "mode": plan["mode"],
        "scenario_id": plan["scenario_id"],
        "scenario_digest": plan["scenario_digest"],
        "policy_id": policy["policy_id"],
        "policy_kind": policy["policy_kind"],
        "policy_consumes_images": bool(policy["consumes_images"]),
        "arm": arm["arm"],
        "renderer_arm_label": arm["arm"],
        "renderer_code_name": arm["renderer_code_name"],
        "project_seed": plan["project_seed"],
        "seed_initial_conditions": seeds["initial_conditions"],
        "seed_faults": seeds["faults"],
        "seed_sensing_noise": seeds["sensing_noise"],
        "seed_policy_sampling": seeds["policy_sampling"],
        "seed_derivation_version": plan["derivation_version"],
        "launcher_seed": pair["launcher_seed"],
        "episodes": settings["episodes"],
        "max_steps": settings["max_steps"],
        "capture_every": settings["capture_every"],
        "resolution_w": settings["resolution_w"],
        "resolution_h": settings["resolution_h"],
        "pt_spp": settings["pt_spp"],
        "save_mode": settings["save_mode"],
        "scene_source": settings["scene_source"],
        "group1_scene_mode": settings["group1_scene_mode"],
        "controller": settings["controller"],
        "checkpoint": settings["checkpoint"],
        "launch_mode": identity_doc.get("launch_mode", ""),
        "base_code_commit": base_git.get("commit", ""),
        "base_code_dirty": base_git.get("dirty", ""),
        "harness_commit": harness.get("commit", ""),
        "harness_dirty": harness.get("dirty", ""),
        "renderer_settings_digest": identity_doc.get("renderer_settings_digest", ""),
        "isaac_sim_version": base.manifest_field(manifest, "isaac_sim_version", ""),
        "isaac_lab_version": base.manifest_field(manifest, "isaac_lab_version", ""),
        "telemetry_schema": base.manifest_field(manifest, "telemetry_schema", ""),
        "episode_schema": base.manifest_field(manifest, "episode_schema", ""),
        "observation_version": base.manifest_field(manifest, "observation_version", ""),
        "run_id": arm["run_id"],
        "slurm_job_id": first_present(job_identity, JOB_ID_KEYS) or receipt_dict.get("slurm_job_id", "") or identity_doc.get("slurm_job_id", ""),
        "status_state": base.status_field(status, "state", ""),
        "saved_rows": base.status_field(status, "saved_rows", ""),
        "frame_pairs": frame_pairs,
        "accepted": receipt is not None and receipt_dict.get("accepted") is True,
        "acceptance_reasons": reasons_text,
        "wall_s": receipt_dict.get("wall_s", ""),
        "exit_status": receipt_dict.get("exit_status", ""),
        CONDITIONS_COLUMN: conditions_sha256 or "",
        "lifecycle": receipt_dict.get("lifecycle") or "",
        # arms.run_arm records the base.control_ownership verdict, an arranged receipt may carry its status alone
        "control_ownership": (control.get("status") if isinstance(control, dict) else control) or "",
    }
    row.update({column: block[key] for column, key in BASE_BLOCK_COLUMNS})
    # a team path such as the Factory snapshot stays as written, while a root under the member's home or scratch is named by its token, as in identity_records
    row.update({column: public_value(base.manifest_field(manifest, column, ""), attempt_root, tokens) for column in MANIFEST_COLUMNS})
    row.update(header_digests)
    row.update(identity_summary(identity_doc))
    conditions = block[pairs.CONDITIONS_KEY]
    row[SURVEY_PLANNED_COLUMN] = conditions[base.SURVEY_MODE_FIELD]["value"]
    row.update({key: "" if entry["value"] is None else entry["value"] for key, entry in conditions["flags"].items()})
    # the version 1.3 columns name the run-config dimension values the plan pinned, which verify_arm and inputs_pinned hold to each arm's manifest
    row.update({key: "" if entry["value"] is None else entry["value"] for key, entry in block[pairs.DIMENSIONS_KEY]["items"].items()})
    # a plan built before a dimension existed pinned nothing for it, so its column stays empty
    row.update({key: "" for key in base.DIMENSION_KEYS if key not in block[pairs.DIMENSIONS_KEY]["items"]})
    expected = schema.columns("pair_manifest")
    unknown = sorted(set(row) - set(expected))
    missing = [column for column in expected if column not in row]
    if unknown or missing:
        raise ValueError(f"pair_manifest_row columns disagree with the schema: unknown {unknown} missing {missing}")
    return row


def process_peak_mib(summary, pid):
    """We look up one process peak in the sampler summary by pid, returning None when either side is absent."""
    if not isinstance(summary, dict) or pid in (None, ""):
        return None
    peaks = summary.get(PROCESS_PEAK_KEY)
    if not isinstance(peaks, dict):
        return None
    return peaks.get(str(pid))


def build_run_receipt(root: Path, plan: dict, identity_doc: dict, job_identity: dict, sacct_rows: list, arms, slurm) -> dict:
    """We assemble run_receipt.json from the job identity, accounting rows, arm receipts, the run summary, the sampler summary and the planned base, with every harness path relative to the attempt root and every private root named by its token."""
    sampler_path = root / JOB_DIR / SAMPLER_FILE
    probe_path = root / JOB_DIR / PROBE_FILE
    probe_samples_path = root / JOB_DIR / PROBE_SAMPLES_FILE
    gpu_summary = slurm.summarize_samples(sampler_path) if sampler_path.is_file() else None
    if gpu_summary is not None and "path" in gpu_summary:
        gpu_summary["path"] = relative_to_root(gpu_summary["path"], root)
    run_summary = read_run_summary(root)
    # the receipt ships inside exports/, so every block names its roots by token; identity.json and job/sacct.json in the attempt root keep the resolved paths
    tokens = public_path_tokens(identity_doc)
    entries = []
    rss_sources = {}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            arm_root = Path(arm["arm_root"])
            receipt = load_receipt_if_present(arms, arm_root)
            receipt_dict = receipt or {}
            arm_job_id = receipt_dict.get("slurm_job_id")
            max_rss_kib, rss_steps = max_rss_kib_from_sacct(sacct_rows, arm_job_id)
            if rss_steps:
                rss_sources[str(arm_job_id)] = rss_steps
            control = receipt_dict.get("control_ownership")
            session_close = receipt_dict.get("session_close") if isinstance(receipt_dict.get("session_close"), dict) else {}
            arm_ecc = receipt_dict.get("ecc") if isinstance(receipt_dict.get("ecc"), dict) else None
            entries.append({
                "pair_id": pair["pair_id"],
                "arm": arm["arm"],
                "run_id": arm["run_id"],
                "wall_s": receipt_dict.get("wall_s"),
                "exit_status": receipt_dict.get("exit_status"),
                "lifecycle": receipt_dict.get("lifecycle"),
                "session_close_outcome": session_close.get("outcome"),
                "session_close_exit_status": session_close.get("exit_status"),
                "control_ownership": control.get("status") if isinstance(control, dict) else control,
                "max_rss_kib": max_rss_kib,
                "max_rss_steps": rss_steps,
                "gpu_peak_process_mib": process_peak_mib(gpu_summary, receipt_dict.get("pid")),
                "pid": receipt_dict.get("pid"),
                "slurm_job_id": arm_job_id,
                "worker_index": receipt_dict.get("worker_index"),
                "ecc": None if arm_ecc is None else {"counts": arm_ecc.get("counts"), "problems": arm_ecc.get("problems")},
                "accepted": receipt is not None and receipt_dict.get("accepted") is True,
                "reasons": [public_value(str(reason), root, tokens) for reason in receipt_dict.get("reasons", [])] if receipt is not None else [f"no {RECEIPT_FILE} under {relative_to_root(arm_root, root)}"],
                "receipt_path": relative_to_root(arm_root / RECEIPT_FILE, root) if receipt is not None else None,
            })
    any_ran = any(entry["pid"] is not None or entry["wall_s"] is not None for entry in entries)
    workers_requested = run_summary.get("workers_requested") if isinstance(run_summary, dict) else None
    workers_effective = run_summary.get("workers_effective") if isinstance(run_summary, dict) else (concurrent_arms_from_receipts(plan, arms, first_present(job_identity, JOB_ID_KEYS)) if any_ran else 0)
    # a run summary written before version 1.3 counted capture overlap carries no workers_capturing, so the receipt counts it from the frames as it counts workers_effective without a summary
    workers_capturing = run_summary["workers_capturing"] if isinstance(run_summary, dict) and "workers_capturing" in run_summary else (concurrent_captures_from_frames(plan, arms, first_present(job_identity, JOB_ID_KEYS)) if any_ran else 0)
    summaries = job_summaries(root)
    # an attempt resumed in later jobs keeps every earlier run's summary under previous_jobs/; its concurrency is the most measured by a job that flew an arm still accepted, the latest job counted from its receipts when it wrote no summary
    flying = [summary for summary in summaries if flew_accepted_arms(summary)]
    latest_counts = {"workers_effective": workers_effective, "workers_capturing": workers_capturing} if not isinstance(run_summary, dict) else {}
    for key in ("workers_effective", "workers_capturing"):
        measured = [summary.get(key) for summary in flying if isinstance(summary.get(key), int)]
        if isinstance(latest_counts.get(key), int):
            measured.append(latest_counts[key])
        if measured:
            if key == "workers_effective":
                workers_effective = max(measured)
            else:
                workers_capturing = max(measured)
    newest = summaries[-1] if summaries else None
    from r2p_harness import validate
    job_ecc = {phase: read_json_if_present(root / JOB_DIR / name) for phase, name in (("start", ECC_START_FILE), ("end", ECC_END_FILE))}
    ecc_block = {
        "job": {"start": job_ecc["start"], "end": job_ecc["end"], "counts": slurm.ecc_counts(job_ecc["start"], job_ecc["end"]), "problems": slurm.ecc_problems(job_ecc["start"], job_ecc["end"], "job")},
        "arms_clean": sum(1 for entry in entries if entry["ecc"] is not None and not entry["ecc"]["problems"]),
        "arms_without_snapshots": [entry["run_id"] for entry in entries if entry["ecc"] is None],
        "problems": validate.ecc_attempt_problems(root, plan),
    }
    block = plan[pairs.BASE_KEY]
    base_summary = {key: block[key] for key in RECEIPT_BASE_KEYS}
    base_summary[pairs.DRY_VALIDATION_KEY] = {key: block[pairs.DRY_VALIDATION_KEY][key] for key in RECEIPT_DRY_KEYS}
    document = {
        "attempt_id": plan["attempt_id"],
        "schema_version": schema.SCHEMA_VERSION,
        "written_utc": utc_now(),
        # sacct WorkDir and SubmitLine cells name the clone and the attempt root, so the published copy names them relative or by token
        "job_identity": public_value(job_identity, root, tokens),
        "sacct_rows": public_value(sacct_rows, root, tokens),
        "workers_requested": workers_requested,
        "job_summaries": [{key: summary.get(key) for key in JOB_SUMMARY_KEYS} for summary in summaries],
        "workers_effective": workers_effective,
        "workers_capturing": workers_capturing,
        "workers_code_path": newest.get("workers_code_path", ARM_WORKERS_CODE_PATH) if isinstance(newest, dict) else ARM_WORKERS_CODE_PATH,
        "kit_cache_isolation": newest.get("kit_cache_isolation") if isinstance(newest, dict) else None,
        # the slot folder names only, since the slots live under the member's private home
        "worker_kit_cache_slots": {index: Path(slot).name for index, slot in (newest.get("worker_kit_cache_slots") or {}).items()} if isinstance(newest, dict) else None,
        "ecc": public_value(ecc_block, root, tokens),
        "run_summary_path": relative_to_root(root / JOB_DIR / RUN_SUMMARY_FILE, root) if run_summary is not None else None,
        "arms": entries,
        "max_rss_source": f"sacct {SACCT_MAX_RSS_COLUMN} is reported per step, so each arm carries the peak over the step rows of the job that ran it, an upper bound shared by every arm of that job; steps {rss_sources}" if rss_sources else f"no sacct step row with a {SACCT_MAX_RSS_COLUMN} value for the arms' job ids; receipt fills it after the job ended",
        "gpu_summary": gpu_summary,
        "probe_path": relative_to_root(probe_path, root) if probe_path.is_file() else None,
        "probe_samples_path": relative_to_root(probe_samples_path, root) if probe_samples_path.is_file() else None,
        "sampler_path": relative_to_root(sampler_path, root) if sampler_path.is_file() else None,
        "base": public_identity(base_summary, tokens),
        "harness_identity": public_identity(identity_doc.get("harness_identity"), tokens),
        "base_identity": public_identity(identity_doc.get("base_identity"), tokens),
        "path_tokens": [f"${{{name}}}" for _, name in tokens],
        "path_tokens_source": f"{IDENTITY_FILE} in the attempt root resolves every token to the path the attempt used",
    }
    schema.validate_document("run_receipt", document)
    print(f"run_receipt attempt_id={plan['attempt_id']} arms={len(entries)} accepted={sum(1 for e in entries if e['accepted'])} lifecycles={[e['lifecycle'] for e in entries]} sacct_rows={len(sacct_rows)} max_rss_kib={[e['max_rss_kib'] for e in entries]} workers_requested={workers_requested} workers_effective={workers_effective} ecc_problems={len(ecc_block['problems'])} gpu_summary={'present' if gpu_summary is not None else 'absent'} probe={document['probe_path']} sampler={document['sampler_path']} base_root_source={block['root_source']} base_tree_sha256={block['tree_sha256'][:16]}", flush=True)
    return document


def _add(findings: list, item: str, status: str, detected, expected, evidence: str) -> None:
    """We append one finding in the base.Finding shape."""
    findings.append(base.Finding(item, status, detected, expected, str(evidence)))


def _skip(findings: list, item: str, expected) -> None:
    """We append a not-evaluated warning for a doctor step that did not run, naming the failed items that stopped it."""
    blocking = [finding.item for finding in findings if finding.status == STATUS_FAIL]
    _add(findings, item, STATUS_WARN, NOT_EVALUATED, expected, f"skipped because {blocking} failed")


def _existing_ancestor(path: Path) -> Path:
    """We return PATH itself or its nearest ancestor that exists as a directory, the folder a probe may work in without creating PATH."""
    candidate = Path(path)
    while not candidate.is_dir() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _refuse_failed(label: str, findings: list) -> bool:
    """We print one refusal line per failed finding with detected and expected side by side and say whether any failed."""
    failed = [finding for finding in findings if finding.status == STATUS_FAIL]
    for finding in failed:
        print(f"{label} refuses item={finding.item} detected={_short(finding.detected)} expected={_short(finding.expected)} evidence={finding.evidence}", flush=True)
    if failed:
        print(f"{label} refuses: {len(failed)} of {len(findings)} findings failed {[finding.item for finding in failed]}; nothing was written under the run root", flush=True)
    return bool(failed)


def _requested_factory_root(specs) -> str:
    """We return the Factory root the arm argvs request, the empty string when they leave the base's pinned default in place."""
    if not specs:
        return ""
    requested = {spec["factory_root_requested"] for spec in specs.values()}
    if len(requested) != 1:
        raise ValueError(f"arm argvs request different Factory roots {sorted(requested)}; one plan flies one Factory")
    return next(iter(requested))


def _short(value) -> str:
    """We render a finding value on one line for a print."""
    text = value if isinstance(value, str) else json.dumps(_plain(value), sort_keys=True)
    return text.replace("\n", " ").replace("\t", " ")


def _plain(value):
    """We turn a finding value into plain JSON, paths and other objects as their text."""
    return json.loads(json.dumps(value, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
