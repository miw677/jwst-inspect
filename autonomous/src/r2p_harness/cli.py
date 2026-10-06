"""We drive the paired harness from the command line: plan an attempt, run its arms inside an allocation, collect the exports, append the accounting receipt and rerun the checks."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from pathlib import Path

from r2p_harness import export, knobs, pairs, schema, streams
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

# README section 3: every knob the plan snapshot records, plus the arm worker knob this module reads (README section 3 does not list it yet)
PLAN_KNOBS = (
    "R2P_BASE_ROOT", "R2P_ISAACLAB_ROOT", "R2P_RUN_ROOT", "JWST_PROJECT_SEED",
    "R2P_SCENE_SOURCE", "R2P_GROUP1_SCENE_MODE", "R2P_CONTROLLER", "R2P_CHECKPOINT",
    "R2P_EPISODES", "R2P_MAX_STEPS", "R2P_ABORT_EVERY", "R2P_ABORT_TRIGGER_STEP", "R2P_DISPLAY_SPEED",
    "R2P_CAPTURE_EVERY", "R2P_RESOLUTION", "R2P_PT_SPP", "R2P_SAVE_MODE", "R2P_KEEP_EPISODES",
    "R2P_FACTORY_ROOT", "R2P_LAUNCH_MODE", "R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT",
    "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", "R2P_DEVICE", "KIT_PORTABLE_ROOT",
    "R2P_STALL_WINDOW_S", "R2P_POLL_S", "R2P_DIVERGENCE_TOLERANCE", "R2P_REPLAY_SOURCE_ARM",
    "R2P_IMAGE_STATS", "R2P_SATURATION_LEVEL", "R2P_GPU_SAMPLE_S", "R2P_PROBE_SECONDS", "R2P_PROBE_WARMUP_S",
    "R2P_SKIP_COMPLETED", "R2P_ARM_WORKERS",
)
# README section 7: the pair_manifest columns that identity.input_identity publishes in its summary block
IDENTITY_SUMMARY_COLUMNS = (
    "inspector_profile_sha256", "inspector_spec_sha256", "inspector_asset_sha256", "factory_replicator_sha256",
    "factory_labels_sha256", "scene_entry_sha256", "scene_resolved_version_path", "scene_resolved_manifest_sha256",
)
# identity.input_identity keeps its hashed inputs under one of these list keys and its summary flat or under this key
IDENTITY_ROWS_KEYS = ("items", "records")
IDENTITY_SUMMARY_KEY = "summary"
# identity.harness_identity may nest its git fields under this key
IDENTITY_GIT_KEY = "git"
# README section 5: the replay rows are the source arm's rows relabeled, so these tables must key by mode
MODE_KEYED_TABLES = ("step_records", "episode_records", "frame_records")
REPLAY_MODE = "replay"
JOB_ID_KEYS = ("job_id", "slurm_job_id")
PROCESS_PEAK_KEY = "per_process_peak_mib"
PLAN_FILE = "plan.json"
IDENTITY_FILE = "identity.json"
RECEIPT_FILE = "arm_receipt.json"
MANIFEST_FILE = "manifest.json"
JOB_DIR = "job"
EXPORTS_DIR = "exports"
JOB_IDENTITY_FILE = "job_identity.json"
SACCT_FILE = "sacct.json"
# README section 4 names the job files; the sampler file keeps the probe-script line format slurm.summarize_samples parses
SAMPLER_FILE = "gpu_samples.csv"
PROBE_FILE = "probe.json"
PROBE_SAMPLES_FILE = "probe.json.samples.json"
RUN_SUMMARY_FILE = "run_summary.json"
RUN_RECEIPT_FILE = "run_receipt.json"
VALIDATION_FILE = "validation_report.json"
EXIT_OK = 0
EXIT_ARM_FAILED = 1
EXIT_VALIDATION_FAILED = 1
EXIT_REFUSED = 3
# the arm worker knob and why version one refuses more than one: arms.launcher_argv binds every Kit process to the one R2P_STREAM_SIGNAL_PORT and R2P_STREAM_UDP_PORT pair (agent0.md section 10 names distinct ports as the condition for concurrent arms) and no ladder has measured two arms on the current base code
ARM_WORKERS_KNOB = "R2P_ARM_WORKERS"
ARM_WORKERS_CONSTRAINT = "arms.launcher_argv gives every arm the same livestream signal and UDP ports from R2P_STREAM_SIGNAL_PORT and R2P_STREAM_UDP_PORT, and no measured ladder of concurrent arms exists on the current base code; per-arm ports in arms.launcher_argv plus a ladder inside an allocation are the prerequisites"
# identity.json keys whose absolute paths the exports replace with the knob that set them, so a published package names no private tree
IDENTITY_PATH_TOKENS = (("base_root", "R2P_BASE_ROOT"), ("factory_root", "R2P_FACTORY_ROOT"))
# the two roots that no knob names: the repository holding this package and the account home that the git toplevels sit under
HARNESS_REPO_TOKEN = "HARNESS_REPO"
HOME_TOKEN = "HOME"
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


def main(argv: list[str] | None = None) -> int:
    """We parse the subcommand and dispatch to it, returning the process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"plan": cmd_plan, "run": cmd_run, "collect": cmd_collect, "receipt": cmd_receipt, "validate": cmd_validate}
    return int(handlers[args.command](args))


def build_parser() -> argparse.ArgumentParser:
    """We build the argparse tree of README section 6."""
    parser = argparse.ArgumentParser(prog="python -m r2p_harness.cli", description="G3-08 paired rasterized-versus-path-traced harness")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="write an attempt root and its plan.json")
    plan.add_argument("--scenario", required=True, help="short scenario identifier recorded as scenario_id")
    plan.add_argument("--pairs", type=int, required=True, help="number of pairs to plan")
    plan.add_argument("--policy", default="scripted", choices=sorted(pairs.POLICIES), help="policy identifier; must equal R2P_CONTROLLER")
    plan.add_argument("--run-root", default=None, help="attempt root parent; default is the R2P_RUN_ROOT knob")
    for name, text in (("run", "execute every arm not yet accepted inside a Slurm allocation"), ("collect", "build every export and the validation report from accepted arms"), ("receipt", "append final sacct rows after the job ended"), ("validate", "rerun the acceptance checks")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--attempt", required=True, help="attempt root written by plan")
    return parser


def cmd_plan(args) -> int:
    """We build the plan, create the attempt layout of README section 4 and print the attempt root on the final line."""
    print(f"plan start scenario={args.scenario} pairs={args.pairs} policy={args.policy} run_root={args.run_root or 'knob R2P_RUN_ROOT'}", flush=True)
    # run-time knobs are resolved here through their owning modules so the plan records values, not raw environment strings
    from r2p_harness import arms
    arms.launch_mode()
    arms.supervision_knobs()
    arm_workers_knob()
    snapshot = knobs.snapshot(list(PLAN_KNOBS))
    attempt_root = None
    if args.run_root:
        attempt_root = pairs.check_run_root(Path(args.run_root)) / pairs.new_attempt_id()
    plan = pairs.build_plan(args.scenario, args.pairs, args.policy, attempt_root, snapshot)
    root = Path(plan["attempt_root"])
    if root.exists():
        raise FileExistsError(f"plan refuses {root}: the attempt root already exists; attempt ids are minted fresh so a collision means a stale directory")
    root.mkdir(parents=True, exist_ok=False)
    created = [root]
    for sub in (JOB_DIR, EXPORTS_DIR):
        (root / sub).mkdir()
        created.append(root / sub)
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            arm_root = Path(arm["arm_root"])
            arm_root.mkdir(parents=True, exist_ok=False)
            created.append(arm_root)
    pairs.write_plan(plan, root / PLAN_FILE)
    print(f"plan done attempt_id={plan['attempt_id']} pairs={len(plan['pairs'])} arms={sum(len(p['arms']) for p in plan['pairs'])} directories={len(created)} plan={root / PLAN_FILE}", flush=True)
    print(f"ATTEMPT_ROOT={root}", flush=True)
    return EXIT_OK


def cmd_run(args) -> int:
    """We refuse outside an allocation, record identity and job files, then run every arm not yet accepted in plan order."""
    root = attempt_root_from(args.attempt)
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id:
        print(f"run refuses attempt={root}: SLURM_JOB_ID is unset, so this shell is not inside a Slurm allocation and no GPU is reachable; README section 9 names the srun and sbatch forms", flush=True)
        return EXIT_REFUSED
    plan = load_attempt(root)
    from r2p_harness import arms, identity, slurm
    settings = plan["settings"]
    try:
        launch_mode = arms.launch_mode()
    except ValueError as exc:
        print(f"run refuses attempt={root}: {exc}; nothing was written because the mode is validated before identity.json", flush=True)
        return EXIT_REFUSED
    workers = arm_workers_knob()
    if workers is None:
        return EXIT_REFUSED
    base_root = base_root_knob()
    factory_root = factory_root_knob()
    repo = harness_repo()
    print(f"run identity job_id={job_id} base_root={base_root} factory_root={factory_root} harness_repo={repo} launch_mode={launch_mode} workers={workers}", flush=True)
    document = identity_document(plan, job_id, launch_mode, base_root, factory_root, repo)
    mismatches = document["pin_mismatches"]
    identity.write_identity(root / IDENTITY_FILE, document)
    if mismatches:
        for mismatch in mismatches:
            print(f"run pin mismatch: {mismatch}", flush=True)
        print(f"run stops attempt={root}: {len(mismatches)} pinned input(s) differ from what the base code expects; {root / IDENTITY_FILE} records the detected and expected hashes", flush=True)
        return EXIT_REFUSED
    job = slurm.job_identity()
    export.atomic_write_json(root / JOB_DIR / JOB_IDENTITY_FILE, job)
    skip_completed = knob_bool("R2P_SKIP_COMPLETED", True)
    total = sum(len(pair["arms"]) for pair in plan["pairs"])
    index = accepted = skipped = failed = 0
    started_utc = utc_now()
    print(f"run start attempt={root} arms={total} skip_completed={skip_completed} launch_mode={launch_mode} workers_requested={workers} workers_constraint={ARM_WORKERS_CONSTRAINT!r}", flush=True)
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            index += 1
            arm_root = Path(arm["arm_root"])
            existing = load_receipt_if_present(arms, arm_root)
            if skip_completed and existing is not None and existing.get("accepted") is True:
                skipped += 1
                accepted += 1
                print(f"run arm {index}/{total} pair_id={pair['pair_id']} arm={arm['arm']} skipped: accepted receipt at {arm_root / RECEIPT_FILE} and R2P_SKIP_COMPLETED is on", flush=True)
                continue
            print(f"run arm {index}/{total} start pair_id={pair['pair_id']} arm={arm['arm']} run_id={arm['run_id']} launcher_seed={pair['launcher_seed']} arm_root={arm_root}", flush=True)
            try:
                receipt = arms.run_arm(plan, pair, arm, settings)
            except Exception as exc:
                failed += 1
                print(f"run arm {index}/{total} pair_id={pair['pair_id']} arm={arm['arm']} raised {type(exc).__name__}: {exc}; continuing with the next arm so the receipt records every outcome", flush=True)
                continue
            ok = receipt.get("accepted") is True
            accepted += int(ok)
            failed += int(not ok)
            print(f"run arm {index}/{total} finish pair_id={pair['pair_id']} arm={arm['arm']} accepted={ok} wall_s={receipt.get('wall_s')} exit_status={receipt.get('exit_status')} reasons={receipt.get('reasons')}", flush=True)
    effective = concurrent_arms_from_receipts(plan, arms, job_id)
    summary = {
        "schema_version": schema.SCHEMA_VERSION,
        "attempt_id": plan["attempt_id"],
        "slurm_job_id": job_id,
        "launch_mode": launch_mode,
        "workers_requested": workers,
        "workers_effective": effective,
        "workers_constraint": ARM_WORKERS_CONSTRAINT,
        "arms_total": total,
        "arms_accepted": accepted,
        "arms_skipped": skipped,
        "arms_failed": failed,
        "started_utc": started_utc,
        "ended_utc": utc_now(),
    }
    export.atomic_write_json(root / JOB_DIR / RUN_SUMMARY_FILE, summary)
    print(f"run done attempt={root} arms={total} accepted={accepted} skipped={skipped} failed={failed} workers_requested={workers} workers_effective={effective} summary={root / JOB_DIR / RUN_SUMMARY_FILE}", flush=True)
    return EXIT_OK if failed == 0 else EXIT_ARM_FAILED


def cmd_collect(args) -> int:
    """We build every table from accepted arms, validate each against the schema, write the receipt, run the checks and seal the package."""
    root = attempt_root_from(args.attempt)
    plan = load_attempt(root)
    for table in MODE_KEYED_TABLES:
        require_mode_key(table)
    from r2p_harness import arms, slurm, validate
    exports = root / EXPORTS_DIR
    exports.mkdir(exist_ok=True)
    identity_doc = read_json(root / IDENTITY_FILE)
    job_identity = read_json(root / JOB_DIR / JOB_IDENTITY_FILE)
    sacct_path = root / JOB_DIR / SACCT_FILE
    sacct_rows = read_json(sacct_path) if sacct_path.is_file() else []
    settings = plan["settings"]
    mode = plan["mode"]
    tolerance = knob_float("R2P_DIVERGENCE_TOLERANCE", 0.0)
    source_arm = replay_source_arm()
    print(f"collect start attempt={root} pairs={len(plan['pairs'])} mode={mode} replay_source_arm={source_arm} tolerance={tolerance} sacct_rows={len(sacct_rows)}", flush=True)
    tables = {name: [] for name in schema.tables()}
    tables["identity_records"] = identity_rows_from(identity_doc)
    for pair in plan["pairs"]:
        pair_id = pair["pair_id"]
        tables["seed_records"].extend(streams.seed_records(plan["project_seed"], pair_id, settings["abort_every"], settings["abort_trigger_step"]))
        telemetry: dict[str, Path] = {}
        for arm in pair["arms"]:
            label = arm["arm"]
            arm_root = Path(arm["arm_root"])
            paths = arms.arm_paths(arm_root, arm["run_id"])
            receipt = load_receipt_if_present(arms, arm_root)
            accepted = receipt is not None and receipt.get("accepted") is True
            status = read_json_if_present(paths["status_json"])
            manifest = read_json_if_present(paths["out_dir"] / MANIFEST_FILE)
            frame_pairs_seen = None
            if accepted:
                built, run = collect_arm_tables(root, plan, pair, arm, settings, source_arm)
                for name, rows in built.items():
                    tables[name].extend(rows)
                telemetry[label] = Path(run["telemetry"])
                frame_pairs_seen = len(run["step_dirs"])
            else:
                reason = f"no {RECEIPT_FILE}" if receipt is None else f"receipt reasons={receipt.get('reasons')}"
                print(f"collect arm pair_id={pair_id} arm={label} accepted=False ({reason}); its records are not exported and the pair manifest row says so", flush=True)
            tables["pair_manifest"].append(pair_manifest_row(plan, pair, arm, identity_doc, receipt, status, manifest, job_identity, frame_pairs_seen))
        arm_a, arm_b = pairs.ARMS
        if arm_a in telemetry and arm_b in telemetry:
            tables["divergence"].append(pair_divergence_row(pair_id, mode, telemetry[arm_a], telemetry[arm_b], tolerance))
        else:
            print(f"collect divergence pair_id={pair_id} skipped: accepted telemetry for {arm_a}={arm_a in telemetry} {arm_b}={arm_b in telemetry}", flush=True)
    written = []
    for name in schema.tables():
        rows = tables[name]
        schema.validate_table(name, rows)
        written.append((export.write_csv(exports / f"{name}.csv", rows, schema.columns(name)), f"rows={len(rows)}"))
    receipt_doc = build_run_receipt(root, plan, identity_doc, job_identity, sacct_rows, arms, slurm)
    receipt_path = export.atomic_write_json(exports / RUN_RECEIPT_FILE, receipt_doc)
    written.append((receipt_path, f"arms={len(receipt_doc['arms'])} sacct_rows={len(sacct_rows)}"))
    validation = validate.run_checks(root)
    written.append((exports / VALIDATION_FILE, f"checks={len(validation['checks'])} overall={validation['overall']}"))
    written.append((export.write_package_readme(exports, plan, validation), "readme"))
    manifest_path = export.write_manifest(exports)
    written.append((manifest_path, f"files={count_csv_rows(manifest_path)}"))
    for path, detail in written:
        print(f"collect wrote {path} {detail}", flush=True)
    if not sacct_path.is_file():
        print(f"collect provisional attempt={root}: {sacct_path} is absent, so the clean_headless_export check did not evaluate the scheduler accounting and validation_overall={validation['overall']} is provisional until receipt runs after the job ended and re-evaluates every check", flush=True)
    print(f"collect done attempt={root} validation_overall={validation['overall']} files={len(written)} accounting_evaluated={sacct_path.is_file()}", flush=True)
    if validation["overall"] == "pass":
        return EXIT_OK
    if not sacct_path.is_file() and provisional_only(validation):
        print(f"collect exit 0 provisional attempt={root}: every check except clean_headless_export passed or was not applicable; the accounting verdict belongs to receipt after the job ends", flush=True)
        return EXIT_OK
    return EXIT_VALIDATION_FAILED


def cmd_receipt(args) -> int:
    """We fetch the final sacct rows for the recorded job id, store them, rewrite the run receipt, rerun every check against the accounting and reseal the package."""
    root = attempt_root_from(args.attempt)
    plan = load_attempt(root)
    from r2p_harness import arms, slurm, validate
    job_identity = read_json(root / JOB_DIR / JOB_IDENTITY_FILE)
    job_id = first_present(job_identity, JOB_ID_KEYS)
    if not job_id:
        raise ValueError(f"receipt: {root / JOB_DIR / JOB_IDENTITY_FILE} carries no job id under {JOB_ID_KEYS}; keys {sorted(job_identity)}")
    print(f"receipt start attempt={root} job_id={job_id}", flush=True)
    rows = slurm.sacct_rows(str(job_id))
    if not rows:
        raise ValueError(f"receipt: sacct returned no rows for job {job_id}; refusing to record an empty accounting")
    states = sorted({str(row.get(SACCT_STATE_COLUMN, "")).strip() for row in rows})
    non_final = sorted(state for state in states if state and state.split()[0] in SACCT_NON_FINAL_STATES)
    if non_final:
        print(f"receipt refuses attempt={root} job_id={job_id}: accounting states {states} include non-final {non_final}; the receipt records only a job that has ended, so rerun it after the job leaves {sorted(SACCT_NON_FINAL_STATES)}", flush=True)
        return EXIT_REFUSED
    export.atomic_write_json(root / JOB_DIR / SACCT_FILE, rows)
    identity_doc = read_json(root / IDENTITY_FILE)
    receipt_doc = build_run_receipt(root, plan, identity_doc, job_identity, rows, arms, slurm)
    exports = root / EXPORTS_DIR
    export.atomic_write_json(exports / RUN_RECEIPT_FILE, receipt_doc)
    report = validate.run_checks(root)
    for check in report["checks"]:
        print(f"receipt check name={check['name']} status={check['status']} details={check.get('details')}", flush=True)
    export.write_package_readme(exports, plan, report)
    export.write_manifest(exports)
    print(f"receipt done attempt={root} job_id={job_id} sacct_rows={len(rows)} states={states} validation_overall={report['overall']} checks={len(report['checks'])}", flush=True)
    return EXIT_OK if report["overall"] == "pass" else EXIT_VALIDATION_FAILED


def cmd_validate(args) -> int:
    """We rerun the acceptance checks, print each verdict and refresh the package README and manifest when exports exist."""
    root = attempt_root_from(args.attempt)
    plan = load_attempt(root)
    from r2p_harness import validate
    print(f"validate start attempt={root}", flush=True)
    report = validate.run_checks(root)
    for check in report["checks"]:
        print(f"validate check name={check['name']} status={check['status']} details={check.get('details')}", flush=True)
    exports = root / EXPORTS_DIR
    if exports.is_dir() and any(p.is_file() for p in exports.iterdir()):
        export.write_package_readme(exports, plan, report)
        export.write_manifest(exports)
    print(f"validate done attempt={root} checks={len(report['checks'])} overall={report['overall']}", flush=True)
    return EXIT_OK if report["overall"] == "pass" else EXIT_VALIDATION_FAILED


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


def base_root_knob() -> Path:
    """We resolve the base package directory: R2P_BASE_ROOT, else INSPECTION_ROOT, else the team default clone path."""
    default = os.environ.get("INSPECTION_ROOT") or (Path.home() / "jwst_inspect" / "autonomous" / "src" / "jwst_code").as_posix()
    return Path(knob_str("R2P_BASE_ROOT", default))


def factory_root_knob() -> Path:
    """We resolve the Group 2 Factory root."""
    return Path(knob_str("R2P_FACTORY_ROOT", "/data/groups/benchmark/source/src/generation"))


def harness_repo() -> Path:
    """We name the repository that holds this package, three levels above it, because identity must describe the code that actually ran."""
    return _HARNESS_REPO


def identity_document(plan: dict, job_id: str, launch_mode: str, base_root: Path, factory_root: Path, repo: Path) -> dict:
    """We assemble identity.json for one attempt: harness and base code identity, every hashed input, the renderer settings and the pin mismatches, so run and an offline rebuild write the same document."""
    from r2p_harness import identity
    settings = plan["settings"]
    inputs = identity.input_identity(base_root, factory_root, settings)
    renderer = identity.renderer_settings(settings, factory_root, base_root)
    mismatches = list(identity.pin_check(inputs))
    document = {
        "schema_version": schema.SCHEMA_VERSION,
        "attempt_id": plan["attempt_id"],
        "recorded_utc": utc_now(),
        "slurm_job_id": job_id,
        "base_root": Path(base_root).as_posix(),
        "factory_root": Path(factory_root).as_posix(),
        "harness_repo": Path(repo).as_posix(),
        "launch_mode": launch_mode,
        "base_identity": identity.git_identity(base_root),
        "harness_identity": identity.harness_identity(repo),
        "inputs": inputs,
        "renderer_settings": renderer,
        "renderer_settings_digest": identity.renderer_settings_digest(renderer),
        "pin_mismatches": mismatches,
    }
    print(f"identity_document attempt_id={plan['attempt_id']} job_id={job_id!r} launch_mode={launch_mode} records={len(inputs.get('records', []))} pin_mismatches={len(mismatches)} renderer_digest={document['renderer_settings_digest'][:16]}", flush=True)
    return document


def arm_workers_knob():
    """We read the arm worker count knob and refuse more than one worker in version one with the constraint named, returning None on refusal."""
    workers = knob_int(ARM_WORKERS_KNOB, 1)
    if workers < 1:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers} must be at least 1")
    if workers > 1:
        print(f"run refuses {ARM_WORKERS_KNOB}={workers}: configured {workers} workers, supported 1 in version one; {ARM_WORKERS_CONSTRAINT}", flush=True)
        return None
    return workers


def provisional_only(validation: dict) -> bool:
    """We report whether the only check short of pass is clean_headless_export left not_run, the state of a collect that ran before the job ended."""
    for check in validation.get("checks", []):
        if check["status"] in ("pass", "not_applicable"):
            continue
        if check["name"] == "clean_headless_export" and check["status"] == "not_run":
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


def relativize_text(text: str, root: Path) -> str:
    """We strip the attempt ROOT prefix from every path mentioned in TEXT."""
    prefix = root.as_posix()
    return text.replace(prefix + "/", "").replace(prefix, ".")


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


def read_run_summary(root: Path):
    """We read job/run_summary.json written by run, or None when run never finished its loop."""
    return read_json_if_present(root / JOB_DIR / RUN_SUMMARY_FILE)


def replay_source_arm() -> str:
    """We read which arm run supplies the replay records and refuse a label that is not an arm."""
    source_arm = knob_str("R2P_REPLAY_SOURCE_ARM", "rasterized")
    if source_arm not in pairs.ARMS:
        raise ValueError(f"R2P_REPLAY_SOURCE_ARM={source_arm!r} is not an arm label; arms are {pairs.ARMS}")
    return source_arm


def require_mode_key(table: str) -> list[str]:
    """We refuse to export both modes into TABLE unless the schema keys it by mode, because the replay rows repeat the source arm's keys."""
    keys = schema.keys(table)
    if "mode" not in keys:
        raise ValueError(f"collect: README section 7 keys {table} by mode but the schema file keys it by {keys}; the replay rows relabeled from the source arm would collide with its {pairs.MODES[1]} rows, so schemas/r2p_v1.json must add mode to the key before collect can export both modes")
    return keys


def utc_now() -> str:
    """We stamp UTC to the second."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path):
    """We read a required JSON file and fail loudly when it is absent."""
    if not path.is_file():
        raise FileNotFoundError(f"required file missing: {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_json_if_present(path: Path):
    """We read an optional JSON file, returning None when it is absent and printing that it is."""
    if not path.is_file():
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
    """We turn the hashed inputs of identity.json into validated identity_records rows, replacing each root the document names with the knob token that set it."""
    from r2p_harness import identity
    inputs = identity_inputs(identity_doc)
    if not any(inputs.get(key) for key in IDENTITY_ROWS_KEYS):
        raise ValueError(f"identity.json inputs holds no identity rows under {IDENTITY_ROWS_KEYS}; identity.input_identity always hashes at least the pinned inputs")
    rows = identity.identity_records(inputs)
    tokens = identity_path_tokens(identity_doc)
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
    """We extend the identity root tokens with the harness repository and the home directory, longest root first, so a published document names no private tree."""
    tokens = identity_path_tokens(identity_doc)
    repo = identity_doc.get("harness_repo") if isinstance(identity_doc, dict) else None
    tokens.append((Path(repo).as_posix() if isinstance(repo, str) and repo.startswith("/") else harness_repo().as_posix(), HARNESS_REPO_TOKEN))
    tokens.append((Path.home().as_posix(), HOME_TOKEN))
    return sorted(tokens, key=lambda item: len(item[0]), reverse=True)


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


def collect_arm_tables(root: Path, plan: dict, pair: dict, arm: dict, settings: dict, source_arm: str) -> tuple[dict, dict]:
    """We build one accepted arm's step, episode and frame rows in the plan mode, add the replay rows and the frame divergence when it is the replay source arm, and return the rows by table with the located run."""
    from r2p_harness import divergence, records
    pair_id, label, mode = pair["pair_id"], arm["arm"], plan["mode"]
    run = records.find_run_dir(Path(arm["arm_root"]))
    if run["run_id"] != arm["run_id"]:
        print(f"collect notice pair_id={pair_id} arm={label} run_id detected {run['run_id']!r} in the launcher outputs, planned {arm['run_id']!r}; the pair manifest carries the planned id and the receipt's acceptance verdict governs", flush=True)
    built = {"step_records": [], "episode_records": [], "frame_records": [], "frame_divergence": []}
    # README section 5: the source arm yields both modes, and records.* select the capture-step subset themselves in replay mode
    modes = (mode, REPLAY_MODE) if label == source_arm else (mode,)
    for table_mode in modes:
        built["step_records"].extend(records.step_records(pair_id, label, table_mode, run))
        built["episode_records"].extend(records.episode_records(pair_id, label, table_mode, run))
        frame_rows = records.frame_records(pair_id, label, table_mode, run, settings, image_root=root)
        built["frame_records"].extend(frame_rows)
        if table_mode == REPLAY_MODE:
            built["frame_divergence"] = divergence.frame_divergence_rows(frame_rows, root=root)
    counts = {name: len(rows) for name, rows in built.items()}
    print(f"collect arm pair_id={pair_id} arm={label} accepted=True modes={list(modes)} run_id={run['run_id']} state={run['state']} rows={counts}", flush=True)
    return built, run


def pair_divergence_row(pair_id: str, mode: str, path_a: Path, path_b: Path, tolerance: float) -> dict:
    """We compare the two arms' telemetry of one pair step by step and return its divergence.csv row."""
    from r2p_harness import divergence, records
    arm_a, arm_b = pairs.ARMS
    rows_a, rows_b = records.read_csv_rows(path_a), records.read_csv_rows(path_b)
    result = divergence.compare_steps(rows_a, rows_b, tolerance)
    row = divergence.divergence_row(pair_id, mode, arm_a, arm_b, result, tolerance, divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b))
    print(f"collect divergence pair_id={pair_id} mode={mode} steps_compared={row['steps_compared']} detected={row['divergence_detected']} first_step={row['first_divergence_step']!r} sha_equal={row['telemetry_sha256_a'] == row['telemetry_sha256_b']}", flush=True)
    return row


def pair_manifest_row(plan: dict, pair: dict, arm: dict, identity_doc: dict, receipt, status, manifest, job_identity: dict, frame_pairs_seen) -> dict:
    """We join plan, identity, receipt, launcher manifest and status into one pair_manifest row for one arm."""
    settings = plan["settings"]
    seeds = pair["seeds"]
    policy = plan["policy"]
    base = identity_doc.get("base_identity") or {}
    harness = identity_doc.get("harness_identity") or {}
    if "commit" not in harness and isinstance(harness.get(IDENTITY_GIT_KEY), dict):
        harness = harness[IDENTITY_GIT_KEY]
    manifest = manifest or {}
    runtime = manifest.get("runtime") or {}
    status = status or {}
    receipt_dict = receipt or {}
    attempt_root = Path(plan["attempt_root"])
    reasons = receipt_dict.get("reasons") if receipt is not None else [f"no {RECEIPT_FILE} under {relative_to_root(arm['arm_root'], attempt_root)}"]
    reasons_text = "; ".join(str(reason) for reason in reasons) if isinstance(reasons, (list, tuple)) else ("" if reasons is None else str(reasons))
    reasons_text = relativize_text(reasons_text, attempt_root)
    counts = receipt_dict.get("counts") if isinstance(receipt_dict.get("counts"), dict) else {}
    frame_pairs = counts.get("frame_pairs")
    if frame_pairs is None:
        frame_pairs = "" if frame_pairs_seen is None else frame_pairs_seen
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
        "base_code_commit": base.get("commit", ""),
        "base_code_dirty": base.get("dirty", ""),
        "harness_commit": harness.get("commit", ""),
        "harness_dirty": harness.get("dirty", ""),
        "renderer_settings_digest": identity_doc.get("renderer_settings_digest", ""),
        "isaac_sim_version": runtime.get("isaac_sim_version", ""),
        "isaac_lab_version": runtime.get("isaac_lab_version", ""),
        "telemetry_schema": manifest.get("telemetry_schema", ""),
        "episode_schema": manifest.get("episode_schema", ""),
        "observation_version": manifest.get("observation_version", ""),
        "run_id": arm["run_id"],
        "slurm_job_id": first_present(job_identity, JOB_ID_KEYS) or receipt_dict.get("slurm_job_id", "") or identity_doc.get("slurm_job_id", ""),
        "status_state": status.get("state", ""),
        "saved_rows": status.get("saved_rows", ""),
        "frame_pairs": frame_pairs,
        "accepted": receipt is not None and receipt_dict.get("accepted") is True,
        "acceptance_reasons": reasons_text,
        "wall_s": receipt_dict.get("wall_s", ""),
        "exit_status": receipt_dict.get("exit_status", ""),
    }
    row.update(identity_summary(identity_doc))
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
    """We assemble run_receipt.json from the job identity, accounting rows, arm receipts, the run summary and the sampler summary, with every harness path relative to the attempt root."""
    sampler_path = root / JOB_DIR / SAMPLER_FILE
    probe_path = root / JOB_DIR / PROBE_FILE
    probe_samples_path = root / JOB_DIR / PROBE_SAMPLES_FILE
    gpu_summary = slurm.summarize_samples(sampler_path) if sampler_path.is_file() else None
    if gpu_summary is not None and "path" in gpu_summary:
        gpu_summary["path"] = relative_to_root(gpu_summary["path"], root)
    run_summary = read_run_summary(root)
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
            entries.append({
                "pair_id": pair["pair_id"],
                "arm": arm["arm"],
                "run_id": arm["run_id"],
                "wall_s": receipt_dict.get("wall_s"),
                "exit_status": receipt_dict.get("exit_status"),
                "max_rss_kib": max_rss_kib,
                "max_rss_steps": rss_steps,
                "gpu_peak_process_mib": process_peak_mib(gpu_summary, receipt_dict.get("pid")),
                "pid": receipt_dict.get("pid"),
                "slurm_job_id": arm_job_id,
                "accepted": receipt is not None and receipt_dict.get("accepted") is True,
                "reasons": [relativize_text(str(reason), root) for reason in receipt_dict.get("reasons", [])] if receipt is not None else [f"no {RECEIPT_FILE} under {relative_to_root(arm_root, root)}"],
                "receipt_path": relative_to_root(arm_root / RECEIPT_FILE, root) if receipt is not None else None,
            })
    any_ran = any(entry["pid"] is not None or entry["wall_s"] is not None for entry in entries)
    workers_requested = run_summary.get("workers_requested") if isinstance(run_summary, dict) else None
    workers_effective = run_summary.get("workers_effective") if isinstance(run_summary, dict) else (concurrent_arms_from_receipts(plan, arms, first_present(job_identity, JOB_ID_KEYS)) if any_ran else 0)
    # the receipt ships inside exports/, so the identity blocks name their roots by token; identity.json in the attempt root keeps the resolved paths
    tokens = public_path_tokens(identity_doc)
    document = {
        "attempt_id": plan["attempt_id"],
        "schema_version": schema.SCHEMA_VERSION,
        "written_utc": utc_now(),
        "job_identity": job_identity,
        "sacct_rows": sacct_rows,
        "workers_requested": workers_requested,
        "workers_effective": workers_effective,
        "workers_constraint": ARM_WORKERS_CONSTRAINT,
        "run_summary_path": relative_to_root(root / JOB_DIR / RUN_SUMMARY_FILE, root) if run_summary is not None else None,
        "arms": entries,
        "max_rss_source": f"sacct {SACCT_MAX_RSS_COLUMN} is reported per step, so each arm carries the peak over the step rows of the job that ran it, an upper bound shared by every arm of that job; steps {rss_sources}" if rss_sources else f"no sacct step row with a {SACCT_MAX_RSS_COLUMN} value for the arms' job ids; receipt fills it after the job ended",
        "gpu_summary": gpu_summary,
        "probe_path": relative_to_root(probe_path, root) if probe_path.is_file() else None,
        "probe_samples_path": relative_to_root(probe_samples_path, root) if probe_samples_path.is_file() else None,
        "sampler_path": relative_to_root(sampler_path, root) if sampler_path.is_file() else None,
        "harness_identity": public_identity(identity_doc.get("harness_identity"), tokens),
        "base_identity": public_identity(identity_doc.get("base_identity"), tokens),
        "path_tokens": [f"${{{name}}}" for _, name in tokens],
        "path_tokens_source": f"{IDENTITY_FILE} in the attempt root resolves every token to the path the attempt used",
    }
    schema.validate_document("run_receipt", document)
    print(f"run_receipt attempt_id={plan['attempt_id']} arms={len(entries)} accepted={sum(1 for e in entries if e['accepted'])} sacct_rows={len(sacct_rows)} max_rss_kib={[e['max_rss_kib'] for e in entries]} workers_requested={workers_requested} workers_effective={workers_effective} gpu_summary={'present' if gpu_summary is not None else 'absent'} probe={document['probe_path']} sampler={document['sampler_path']}", flush=True)
    return document


if __name__ == "__main__":
    raise SystemExit(main())
