"""We evaluate the ten acceptance checks of README section 8 against the real outputs under an attempt root and write the validation report."""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import re
from pathlib import Path

from tqdm import tqdm  # progress over the step and frame rows every check reads

from r2p_harness import arms, base, divergence, export, firewall, identity, pairs, perception_gate, records, schema, slurm, streams
from r2p_harness.knobs import knob_str

# README section 8, in order; every report carries all ten names, and clean_memory stands apart from clean_headless_export so a memory fault is never read as job accounting (decision D-jwei-023)
CHECK_NAMES = (
    "matching_start", "modes_distinguishable", "divergence_trace", "null_control", "truth_firewall",
    "clean_headless_export", "clean_memory", "frame_pairing", "schema_valid", "inputs_pinned",
)
STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_NOT_RUN = "not_run"
PASSING_STATUSES = (STATUS_PASS, STATUS_NOT_APPLICABLE)
OVERALL_PASS = "pass"
OVERALL_FAIL = "fail"
# README section 4 layout names
PLAN_FILE = "plan.json"
IDENTITY_FILE = "identity.json"
EXPORTS_DIR = "exports"
JOB_DIR = "job"
SACCT_FILE = "sacct.json"
# cli run writes the granted card's ECC state at its start and end under the job folder, the names cli.ECC_START_FILE and cli.ECC_END_FILE
JOB_ECC_FILES = (("start", "ecc_start.json"), ("end", "ecc_end.json"))
# an earlier cli run's snapshots, moved aside by the next run, the name cli.PREVIOUS_JOBS_DIR
PREVIOUS_JOBS_DIR = "previous_jobs"
RUN_RECEIPT_FILE = "run_receipt.json"
REPORT_FILE = "validation_report.json"
TABLE_SUFFIX = ".csv"
# launcher and accounting field names verified in the fact reports (agent4.md section 5 for sacct, agent0.md section 3.4 for frame.json)
TRUE_STATE_KEY = "true_state"
SACCT_STATE_COLUMN = "State"
SACCT_ID_COLUMN = "JobID"
SACCT_COMPLETED = "COMPLETED"
FREEZE_PASSED = base.FREEZE_CHECK_PASSED
TRUE_TEXT = "true"
FALSE_TEXT = "false"
NULL_MODE = "closed_loop_null"
REPLAY_MODE = "replay"
TRUTH_FIREWALL_NOTE = "declared oracle track: state-only policy"
# cli run writes the identity.input_identity document under this key of identity.json, the key cli.identity_inputs reads
IDENTITY_INPUTS_KEY = "inputs"
# identity.input_identity keys: the main scene entry, the effective Factory root and the scene pointer records of the lock chain or the legacy pointer
SCENE_KEY = "scene"
SCENE_SOURCE_KEY = "scene_source"
SCENE_MAIN_ENTRY_KEY = "main_entry"
SCENE_MAIN_SHA_KEY = "main_entry_sha256"
# identity.input_identity records the base root it hashed under this key, the root the main entry is made base-relative against
IDENTITY_BASE_ROOT_KEY = "base_root"
# the plan-time tree sidecar cli plan writes beside plan.json, whose per-file entries give the content of the base the arms flew by base-relative path
BASE_TREE_FILE = "base_tree.json"
SCENE_POINTERS_KEY = "pointers"
FACTORY_EFFECTIVE_KEY = "factory_root_effective"
SCENE_VERSION_KEY = "scene_resolved_version_path"
POINTER_PATH_KEY = "pointer_path"
POINTER_METHOD_KEY = "resolution_method"
POINTER_CHAIN_KEY = "chain"
POINTER_VERSION_KEY = "version_path"
POINTER_CURRENT_KEY = "current_version_path"
POINTER_IS_CURRENT_KEY = "resolved_is_current"
POINTER_MANIFEST_SHA_KEY = "manifest_sha256"
# identity._scene_identity: the name of the base's published-asset pin that holds the pointer's version, empty when the base pins none
POINTER_BASE_PIN_KEY = "base_published_pin"
# identity._scene_identity: the sha256 of the base's published-asset pin document, empty when the base pins no such version
POINTER_BASE_PINS_SHA_KEY = "base_published_pins_sha256"
# interface/runtime_assets.py published_assets_metadata: the keys an arm's manifest records for its published pins
PUBLISHED_ENTRIES_KEY = "entries"
PUBLISHED_PINS_SHA_KEY = "pins_sha256"
PUBLISHED_VERSION_KEY = "version"
PUBLISHED_MANIFEST_SHA_KEY = "manifest_sha256"
SCENE_REFERENCES_KEY = "references"
REFERENCE_PROVENANCE_KEY = "provenance"
# base.published_version hop keys: the lock document, the copy's digest and the digest of the source it was copied from
HOP_DOCUMENT_KEY = "document"
HOP_SHA_KEY = "sha256"
HOP_SOURCE_SHA_KEY = "source_sha256"
# the pair_manifest column collect fills from effective_conditions, compared within each pair
CONDITIONS_COLUMN = "effective_conditions_sha256"
PAIR_MANIFEST_TABLE = "pair_manifest"
# a key one normalized manifest holds and the other lacks
ABSENT = object()
ABSENT_TEXT = "absent"
# the published report names a root outside the attempt by every token cli.public_path_tokens writes into published documents plus the planned base root; the Factory root is a team path and stays as written, as in identity_records, unless it lies under the home or scratch roots those tokens cover
BASE_ROOT_TOKEN = "R2P_BASE_ROOT"
# base._locate labels a file found inside the arm's own run directory as recorded or by basename; manifest_outside names a file outside it, possibly the other arm's
OWN_RUN_FOUND = ("manifest", "basename")
# base facts: telemetry rows start at this control step and episodes count from this id
FIRST_TELEMETRY_STEP = base.FIRST_TELEMETRY_STEP
FIRST_EPISODE_ID = base.FIRST_EPISODE_ID
# off by default: the job whose cut-short accounting clean_headless_export accepts once cli run had finished every arm before the scheduler ended it, and the file that records why the scheduler did (README section 8); job 27570 was cancelled by the idle reclaim during its collect, after its run (D-jwei-089)
CUT_SHORT_AFTER_RUN_JOB_KNOB = "R2P_CUT_SHORT_AFTER_RUN_JOB"
CUT_SHORT_AFTER_RUN_NOTICE_KNOB = "R2P_CUT_SHORT_AFTER_RUN_NOTICE"
RUN_SUMMARY_FILE = "run_summary.json"
JOB_IDENTITY_FILE = "job_identity.json"
JOB_ID_KEYS = ("job_id", "slurm_job_id")


class AttemptInputs:
    """We locate and lazily read every input the checks consult under one attempt root, returning None for an absent file instead of inventing content."""

    def __init__(self, attempt_root) -> None:
        """We bind the root, load the plan when present, and prepare the table cache."""
        self.root = Path(attempt_root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"run_checks: attempt root {self.root} is not a directory")
        self.exports = self.root / EXPORTS_DIR
        self.plan_path = self.root / PLAN_FILE
        self.plan = pairs.load_plan(self.plan_path) if self.plan_path.is_file() else None
        if self.plan is not None and self.plan.get("attempt_root") not in (None, self.root.as_posix()):
            print(f"run_checks notice: plan attempt_root {self.plan.get('attempt_root')} differs from the root under check {self.root}; arm roots are read from the plan", flush=True)
        self._tables: dict[str, list[dict] | None] = {}
        self._headers: dict[str, list[str] | None] = {}
        self._receipts: dict[tuple[str, str], dict | None] = {}
        self._outputs: dict[tuple[str, str], dict] = {}
        self._identity_doc: dict | None = None
        self._identity: dict | None = None

    def table_path(self, name: str) -> Path:
        """We name the export file of TABLE in the layout of README section 4."""
        return self.exports / f"{name}{TABLE_SUFFIX}"

    def table(self, name: str):
        """We read one export table once, returning None when its file is absent."""
        if name not in self._tables:
            path = self.table_path(name)
            self._tables[name] = records.read_csv_rows(path) if path.is_file() else None
        return self._tables[name]

    def header(self, name: str):
        """We read the written header row of one export table once, returning None when its file is absent and refusing a file without one."""
        if name not in self._headers:
            path = self.table_path(name)
            header = None
            if path.is_file():
                with open(path, newline="", encoding="utf-8") as fh:
                    header = next(csv.reader(fh), None)
                if not header:
                    raise ValueError(f"{path} has no header row")
            self._headers[name] = header
        return self._headers[name]

    def metrics_dir(self, arm: dict) -> Path:
        """We name the launcher metrics directory of one arm in the harness layout pairs/<pair_id>/<arm>/run/<run_id>/metrics."""
        return Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR

    def outputs(self, arm: dict) -> dict:
        """We locate one arm's run files once through base.output_map, which reads the run's own manifest and status."""
        key = (arm["arm_root"], arm["run_id"])
        if key not in self._outputs:
            self._outputs[key] = base.output_map(self.metrics_dir(arm))
        return self._outputs[key]

    def manifest(self, arm: dict):
        """We read the manifest.json the output map located for one arm, or None when it found none."""
        path = self.outputs(arm)["manifest"]
        return None if path is None else _read_json(path)

    def identity_document(self):
        """We read identity.json once and return the whole document, or None without the file, refusing a document that is not an object."""
        if self._identity_doc is None and self.identity_path().is_file():
            doc = _read_json(self.identity_path())
            if not isinstance(doc, dict):
                raise ValueError(f"{self.identity_path()} holds {type(doc).__name__}, expected an object")
            self._identity_doc = doc
        return self._identity_doc

    def identity_inputs(self):
        """We return the input identity block of identity.json, the document itself when it carries no inputs key, or None without the file."""
        doc = self.identity_document()
        if self._identity is None and doc is not None:
            block = doc.get(IDENTITY_INPUTS_KEY, doc)
            if not isinstance(block, dict):
                raise ValueError(f"{self.identity_path()} key {IDENTITY_INPUTS_KEY!r} holds {type(block).__name__}, expected the identity.input_identity object")
            self._identity = block
        return self._identity

    def receipt(self, pair: dict, arm: dict):
        """We load one arm receipt through arms.load_receipt, or None when the arm never wrote one."""
        key = (pair["pair_id"], arm["arm"])
        if key not in self._receipts:
            arm_root = Path(arm["arm_root"])
            self._receipts[key] = arms.load_receipt(arm_root) if (arm_root / arms.RECEIPT_NAME).is_file() else None
        return self._receipts[key]

    def receipt_path(self, arm: dict) -> Path:
        """We name the receipt file of one arm."""
        return Path(arm["arm_root"]) / arms.RECEIPT_NAME

    def telemetry_path(self, arm: dict):
        """We return the launcher telemetry of one arm as base.output_map locates it through the run's manifest, or None when the map finds none."""
        return self.outputs(arm)["telemetry"]

    def sacct_path(self) -> Path:
        """We name the accounting file the receipt step writes."""
        return self.root / JOB_DIR / SACCT_FILE

    def run_receipt_path(self) -> Path:
        """We name the run receipt document."""
        return self.exports / RUN_RECEIPT_FILE

    def identity_path(self) -> Path:
        """We name the identity document the run step writes."""
        return self.root / IDENTITY_FILE

    def resolve_image(self, image_path: str, arm: dict):
        """We resolve a frame record image path against the attempt root, then the arm root, and return the first existing file or None."""
        candidate = Path(image_path)
        if candidate.is_absolute():
            return candidate if candidate.is_file() else None
        for anchor in (self.root, Path(arm["arm_root"])):
            resolved = anchor / candidate
            if resolved.is_file():
                return resolved
        return None

    def arms_of(self, pair: dict) -> dict[str, dict]:
        """We index the arm entries of a plan pair by label."""
        return {entry["arm"]: entry for entry in pair["arms"]}


def run_checks(attempt_root) -> dict:
    """We evaluate every check of README section 8 against ATTEMPT_ROOT, write exports/validation_report.json and return the report."""
    started = datetime.datetime.now(datetime.timezone.utc)
    inputs = AttemptInputs(attempt_root)
    attempt_id = inputs.plan["attempt_id"] if inputs.plan is not None else inputs.root.name
    print(f"run_checks start attempt_root={inputs.root} attempt_id={attempt_id} plan_present={inputs.plan is not None} checks={len(CHECK_NAMES)}", flush=True)
    tokens = public_path_tokens(inputs)
    print(f"run_checks public path tokens={[token for _, token in tokens]} roots={len(tokens)}", flush=True)
    evaluators = {
        "matching_start": check_matching_start,
        "modes_distinguishable": check_modes_distinguishable,
        "divergence_trace": check_divergence_trace,
        "null_control": check_null_control,
        "truth_firewall": check_truth_firewall,
        "clean_headless_export": check_clean_headless_export,
        "clean_memory": check_clean_memory,
        "frame_pairing": check_frame_pairing,
        "schema_valid": check_schema_valid,
        "inputs_pinned": check_inputs_pinned,
    }
    checks = []
    for name in CHECK_NAMES:
        print(f"run_checks check name={name} start", flush=True)
        result = public_result(evaluators[name](inputs), inputs.root, tokens)
        if result["name"] != name:
            raise ValueError(f"run_checks: evaluator for {name} returned a result named {result['name']!r}")
        checks.append(result)
        print(f"run_checks check name={result['name']} status={result['status']} evidence={len(result['evidence'])} details={result['details']}", flush=True)
    counts = {status: sum(1 for c in checks if c["status"] == status) for status in (STATUS_PASS, STATUS_FAIL, STATUS_NOT_APPLICABLE, STATUS_NOT_RUN)}
    overall = OVERALL_PASS if all(c["status"] in PASSING_STATUSES for c in checks) else OVERALL_FAIL
    # the report ships inside exports/, so it names every path relative to the attempt root and never the private tree the attempt ran in
    report = {
        "attempt_id": attempt_id,
        "schema_version": schema.SCHEMA_VERSION,
        "generated_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_present": inputs.plan is not None,
        "checks": checks,
        "counts": counts,
        "overall": overall,
    }
    schema.validate_document("validation_report", report)
    path = export.atomic_write_json(inputs.exports / REPORT_FILE, report)
    elapsed = (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds()
    print(f"run_checks done attempt_id={attempt_id} overall={overall} counts={counts} report={path} elapsed_s={elapsed:.2f}", flush=True)
    return report


def check_matching_start(inputs: AttemptInputs) -> dict:
    """We require both arms of every pair to share the step 0 true_state of their first frame, the first telemetry row, the plan seeds re-derived under the plan's modulus, the abort schedule digest and their normalized manifest.json, and every written pair_manifest conditions digest to equal the one recomputed for its arm."""
    name = "matching_start"
    missing = _missing_inputs(inputs, plan=True, tables=("step_records", "frame_records", "seed_records"), non_empty=("step_records", "frame_records", "seed_records"))
    if missing:
        return _not_run(name, missing, _table_evidence(inputs, "step_records", "frame_records", "seed_records"))
    plan = inputs.plan
    settings = plan["settings"]
    seed_min = pairs.plan_seed_min(plan, f"{name} plan")
    modulus = streams.seed_modulus(int(plan["seed_max"]), int(settings["episodes"]), seed_min)
    step_rows = inputs.table("step_records")
    frame_rows = inputs.table("frame_records")
    seed_rows = {(row["pair_id"], row["stream"]): row for row in inputs.table("seed_records")}
    # the pair_manifest digest of the normalized manifests may stay empty for both arms; once collect writes a cell it must equal the digest recomputed for that arm
    conditions_cells = {(row["pair_id"], row["arm"]): row.get(CONDITIONS_COLUMN, "") for row in (inputs.table("pair_manifest") or [])}
    evidence = _table_evidence(inputs, "step_records", "frame_records", "seed_records", "pair_manifest") + [inputs.plan_path.as_posix()]
    problems: list[str] = []
    arms_compared = 0
    manifests_compared = 0
    manifest_keys_differing = 0
    conditions_cells_verified = 0
    print(f"{name} start pairs={len(plan['pairs'])} mode={plan['mode']} step_rows={len(step_rows)} frame_rows={len(frame_rows)} seed_rows={len(seed_rows)} first_step={FIRST_TELEMETRY_STEP} seed_min={seed_min} seed_max={plan['seed_max']} seed_modulus={modulus} pair_manifest_rows={len(conditions_cells)}", flush=True)
    first_rows: dict[tuple[str, str], dict[int, dict]] = {}
    header_problem = _launcher_header_problem(inputs, "step_records")
    if header_problem:
        problems.append(f"{header_problem}; the first telemetry rows are not compared")
    else:
        # the schema's pass-through block requires the launcher columns episode_id, seed and step under these names
        for row in tqdm(step_rows, desc=f"{name} step rows", unit="row"):
            if row["mode"] == plan["mode"] and int(row["step"]) == FIRST_TELEMETRY_STEP and row["arm"] in pairs.ARMS:
                first_rows.setdefault((row["pair_id"], row["arm"]), {})[int(row["episode_id"])] = row
    print(f"{name} first telemetry rows found for {len(first_rows)} (pair, arm) groups header_readable={header_problem is None}", flush=True)
    for pair in tqdm(plan["pairs"], desc=f"{name} pairs", unit="pair"):
        pid = pair["pair_id"]
        for expected in streams.seed_records(plan["project_seed"], pid, settings["abort_every"], settings["abort_trigger_step"], modulus, seed_min):
            row = seed_rows.get((pid, expected["stream"]))
            if row is None:
                problems.append(f"pair {pid}: seed_records.csv lacks stream {expected['stream']}")
                continue
            differing = [c for c in streams.SEED_RECORD_COLUMNS if str(row[c]) != str(expected[c])]
            if differing:
                problems.append(f"pair {pid} stream {expected['stream']}: seed record differs in {differing}; detected {[row[c] for c in differing]} expected {[str(expected[c]) for c in differing]}")
        by_arm = {arm: first_rows.get((pid, arm), {}) for arm in pairs.ARMS}
        for arm in pairs.ARMS:
            if not by_arm[arm] and header_problem is None:
                problems.append(f"pair {pid} arm {arm}: no {plan['mode']} row at step {FIRST_TELEMETRY_STEP} in step_records.csv")
            for episode_id, row in sorted(by_arm[arm].items()):
                expected_seed = base.episode_seed(pair["launcher_seed"], episode_id)
                if int(row["seed"]) != expected_seed:
                    problems.append(f"pair {pid} arm {arm} episode {episode_id}: telemetry seed detected {row['seed']} expected {expected_seed} (plan launcher_seed {pair['launcher_seed']} plus episode offset)")
        arm_a, arm_b = pairs.ARMS
        if by_arm[arm_a] and by_arm[arm_b]:
            arms_compared += 1
            episodes_a, episodes_b = set(by_arm[arm_a]), set(by_arm[arm_b])
            if episodes_a != episodes_b:
                problems.append(f"pair {pid}: step {FIRST_TELEMETRY_STEP} rows cover episodes {sorted(episodes_a)} in {arm_a} and {sorted(episodes_b)} in {arm_b}")
            for episode_id in sorted(episodes_a & episodes_b):
                row_a, row_b = by_arm[arm_a][episode_id], by_arm[arm_b][episode_id]
                # the arm label and any column the base declares per process rather than per flight state are expected to differ
                differing = [c for c in row_a if c != "arm" and c not in base.VOLATILE_TELEMETRY_COLUMNS and c in row_b and row_a[c] != row_b[c]]
                if differing:
                    problems.append(f"pair {pid} episode {episode_id}: telemetry row {FIRST_TELEMETRY_STEP} differs in columns {differing}")
        problems.extend(_compare_first_frames(inputs, pair, frame_rows, evidence))
        found, differences, verified, conditions_problems = _compare_conditions(inputs, pair, conditions_cells, evidence)
        manifests_compared += int(found == len(pairs.ARMS))
        manifest_keys_differing += differences
        conditions_cells_verified += verified
        problems.extend(conditions_problems)
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"pairs={len(plan['pairs'])} conditions_cells_verified={conditions_cells_verified} arms_compared={arms_compared} manifests_compared={manifests_compared} manifest_keys_differing={manifest_keys_differing} seed_modulus={modulus} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def effective_conditions(arm_root, outputs: dict) -> dict:
    """We normalize one arm's manifest.json with base.normalize_manifest under its arm root, its status.json run id and its capture-stream folder, and return it with the sha256 of its canonical JSON, the value a pair_manifest effective_conditions_sha256 cell carries."""
    manifest_path = outputs.get("manifest")
    if manifest_path is None:
        raise FileNotFoundError(f"effective_conditions: no {base.MANIFEST_FILE} for arm root {arm_root}; output map found {outputs.get('found', {}).get('manifest')} under {outputs.get('metrics')}; notes {outputs.get('notes')}")
    run_id = outputs.get("run_id")
    if not run_id:
        raise ValueError(f"effective_conditions: {base.STATUS_FILE} under {outputs.get('metrics')} names run_id {run_id!r}; the normalization needs the run id the base used")
    manifest = _read_json(Path(manifest_path))
    if not isinstance(manifest, dict):
        raise ValueError(f"effective_conditions: {manifest_path} holds {type(manifest).__name__}, expected an object")
    stream = outputs["capture_stream"].name if outputs.get("capture_stream") is not None else ""
    normalized = base.normalize_manifest(manifest, Path(arm_root), run_id, stream)
    digest = hashlib.sha256(streams.canonical_json(normalized).encode("utf-8")).hexdigest()
    return {"manifest_path": Path(manifest_path), "run_id": run_id, "capture_stream": stream, "normalized": normalized, "sha256": digest}


def manifest_differences(left, right, prefix: str = "") -> list[tuple]:
    """We list every dotted key path at which two normalized manifests differ, with the value each side holds there or ABSENT."""
    if isinstance(left, dict) and isinstance(right, dict):
        out = []
        for key in sorted(set(left) | set(right), key=str):
            out.extend(manifest_differences(left.get(key, ABSENT), right.get(key, ABSENT), f"{prefix}.{key}" if prefix else str(key)))
        return out
    return [] if left == right else [(prefix or "<root>", left, right)]


def check_modes_distinguishable(inputs: AttemptInputs) -> dict:
    """We require plan-mode step rows (closed_loop_null, or closed_loop for a gated treatment) for every step of every arm, steps 1..max_steps or, when the plan stops at the coverage target, 1..N of each episode's flown steps N read from episode_records, and replay step rows at exactly the captured steps its replay frame rows name, with the mode column separating them."""
    name = "modes_distinguishable"
    # a plan that stops at the coverage target needs episode_records for each episode's flown steps; with the stop off the inputs are those of every earlier version
    stop_tables = ("episode_records",) if inputs.plan is not None and base.stop_on_target((inputs.plan.get(pairs.BASE_KEY) or {}).get(pairs.DIMENSIONS_KEY)) else ()
    missing = _missing_inputs(inputs, plan=True, tables=("step_records", "frame_records", *stop_tables), non_empty=("step_records",))
    evidence = _table_evidence(inputs, "step_records", "frame_records", *stop_tables)
    if missing:
        return _not_run(name, missing, evidence)
    plan = inputs.plan
    settings = plan["settings"]
    capture_every = int(settings["capture_every"])
    max_steps = int(settings["max_steps"])
    episodes = int(settings["episodes"])
    # the plan's own mode labels the flown rows: closed_loop_null for every ungated plan, closed_loop for a gated treatment
    plan_mode = plan["mode"]
    header_problem = _launcher_header_problem(inputs, "step_records")
    if header_problem:
        return _result(name, STATUS_FAIL, f"problems=1: {header_problem}; the step rows cannot be grouped by episode and step", evidence)
    step_rows = inputs.table("step_records")
    frame_rows = inputs.table("frame_records")
    allowed_modes = set(schema.enum_values("mode"))
    problems: list[str] = []
    null_groups: dict[tuple, set] = {}
    replay_steps: dict[tuple, set] = {}
    replay_frame_steps: dict[tuple, set] = {}
    modes_seen = set()
    print(f"{name} start step_rows={len(step_rows)} frame_rows={len(frame_rows)} capture_every={capture_every} max_steps={max_steps} episodes={episodes} allowed_modes={sorted(allowed_modes)}", flush=True)
    for row in tqdm(step_rows, desc=f"{name} step rows", unit="row"):
        mode = row["mode"]
        modes_seen.add(mode)
        key = (row["pair_id"], row["arm"], int(row["episode_id"]))
        if mode not in allowed_modes:
            problems.append(f"step_records.csv row pair {key[0]} arm {key[1]} step {row['step']} has mode {mode!r}; allowed {sorted(allowed_modes)}")
        elif mode == plan_mode:
            null_groups.setdefault(key, set()).add(int(row["step"]))
        elif mode == REPLAY_MODE:
            replay_steps.setdefault(key, set()).add(int(row["step"]))
    for row in tqdm(frame_rows, desc=f"{name} frame rows", unit="row"):
        modes_seen.add(row["mode"])
        if row["mode"] not in allowed_modes:
            problems.append(f"frame_records.csv row pair {row['pair_id']} arm {row['arm']} control_step {row['control_step']} has mode {row['mode']!r}; allowed {sorted(allowed_modes)}")
        if int(row["control_step"]) % capture_every != 0:
            problems.append(f"frame_records.csv row pair {row['pair_id']} arm {row['arm']} mode {row['mode']} control_step {row['control_step']} is off the capture cadence {capture_every}")
        if row["mode"] == REPLAY_MODE:
            replay_frame_steps.setdefault((row["pair_id"], row["arm"], int(row["episode_id"])), set()).add(int(row["control_step"]))
    print(f"{name} grouped null_groups={len(null_groups)} replay_step_groups={len(replay_steps)} replay_frame_groups={len(replay_frame_steps)} modes={sorted(modes_seen)}", flush=True)
    expected_groups = len(plan["pairs"]) * len(pairs.ARMS) * episodes
    if len(null_groups) != expected_groups:
        problems.append(f"{plan_mode} step rows cover {len(null_groups)} (pair, arm, episode) groups, expected {expected_groups} ({len(plan['pairs'])} pairs x {len(pairs.ARMS)} arms x {episodes} episodes)")
    flown_by_arm = perception_gate.attempt_flown_steps(inputs) if stop_tables else None
    if flown_by_arm is not None:
        problems.extend(problem for _flown, arm_problems in flown_by_arm.values() for problem in arm_problems)
    for key, steps in sorted(null_groups.items()):
        last = max_steps if flown_by_arm is None else (flown_by_arm.get(key[:2], ({}, []))[0]).get(key[2], max_steps)
        expected_steps = set(range(FIRST_TELEMETRY_STEP, last + 1))
        if steps != expected_steps:
            absent = sorted(expected_steps - steps)
            extra = sorted(steps - expected_steps)
            ending = "" if flown_by_arm is None else f", the episode's flown steps under {base.STOP_DIMENSION_KEY}"
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {plan_mode} steps detected {len(steps)} (min {min(steps)} max {max(steps)}) expected {len(expected_steps)} steps {FIRST_TELEMETRY_STEP}..{last}{ending}; missing {len(absent)} first {absent[0] if absent else None}; extra {len(extra)} first {extra[0] if extra else None}")
    for key, steps in sorted(replay_steps.items()):
        off_cadence = sorted(s for s in steps if s % capture_every != 0)
        if off_cadence:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {len(off_cadence)} {REPLAY_MODE} step rows off the capture cadence {capture_every}, first {off_cadence[0]}")
        outside = sorted(steps - null_groups.get(key, set()))
        if outside:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {len(outside)} {REPLAY_MODE} steps have no {plan_mode} row, first {outside[0]}")
        # README section 5: the replay step rows are the capture-step subset, so they must be exactly the archived steps the replay frame rows name
        if key not in replay_frame_steps:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {len(steps)} {REPLAY_MODE} step rows but no {REPLAY_MODE} frame rows name a captured step for this arm and episode")
            continue
        captured = {s for s in replay_frame_steps[key] if s >= FIRST_TELEMETRY_STEP}
        if steps != captured:
            uncaptured = sorted(steps - captured)
            unlabeled = sorted(captured - steps)
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {REPLAY_MODE} step rows detected {sorted(steps)} but the captured steps at or above {FIRST_TELEMETRY_STEP} are {sorted(captured)}; {len(uncaptured)} rows at uncaptured steps first {uncaptured[0] if uncaptured else None}; {len(unlabeled)} captured steps without a replay row first {unlabeled[0] if unlabeled else None}")
    for key, steps in sorted(replay_frame_steps.items()):
        if key not in replay_steps:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {REPLAY_MODE} frame rows at control steps {sorted(steps)} but step_records.csv holds no {REPLAY_MODE} row for this arm and episode")
    if REPLAY_MODE not in modes_seen:
        problems.append(f"{REPLAY_MODE} rows detected 0 across step_records.csv and frame_records.csv; README section 5 derives the replay subset at capture steps from the source arm")
    if plan_mode not in modes_seen:
        problems.append(f"{plan_mode} rows detected 0 across step_records.csv and frame_records.csv")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"step_rows={len(step_rows)} frame_rows={len(frame_rows)} modes={sorted(modes_seen)} null_groups={len(null_groups)} replay_step_groups={len(replay_steps)} replay_frame_groups={len(replay_frame_steps)} capture_every={capture_every} max_steps={max_steps} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def check_divergence_trace(inputs: AttemptInputs) -> dict:
    """We require one divergence row per plan pair whose explanation names every first differing column and says which field groups differ when a divergence is detected."""
    name = "divergence_trace"
    missing = _missing_inputs(inputs, plan=True, tables=("divergence",))
    evidence = _table_evidence(inputs, "divergence")
    if missing:
        return _not_run(name, missing, evidence)
    rows = inputs.table("divergence")
    plan_pairs = [pair["pair_id"] for pair in inputs.plan["pairs"]]
    by_pair: dict[str, list[dict]] = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], []).append(row)
    problems: list[str] = []
    print(f"{name} start rows={len(rows)} plan_pairs={len(plan_pairs)} pairs_in_table={len(by_pair)}", flush=True)
    for pid in plan_pairs:
        count = len(by_pair.get(pid, []))
        if count != 1:
            problems.append(f"pair {pid}: divergence.csv rows detected {count} expected 1")
    for pid in sorted(set(by_pair) - set(plan_pairs)):
        problems.append(f"divergence.csv names pair {pid} which is not in the plan")
    detected_count = 0
    for row in tqdm(rows, desc=f"{name} rows", unit="row"):
        pid = row["pair_id"]
        explanation = row["explanation"]
        if row["divergence_detected"] == TRUE_TEXT:
            detected_count += 1
            columns = [c for c in row["differing_columns_at_first"].split(divergence.COLUMN_SEPARATOR) if c]
            if not explanation or explanation == divergence.NO_DIVERGENCE_EXPLANATION:
                problems.append(f"pair {pid}: divergence detected at step {row['first_divergence_step']} but the explanation is {explanation!r}")
                continue
            if not columns:
                problems.append(f"pair {pid}: divergence detected but differing_columns_at_first is empty")
            # README section 8: the explanation names the field groups that differ first; the agreeing clause never carries the differing phrase
            phrases = expected_explanation_phrases(columns)
            unsaid = [phrase for phrase in phrases if phrase not in explanation]
            if unsaid:
                problems.append(f"pair {pid}: explanation lacks the differing phrases {unsaid} for first differing columns {columns}: {explanation!r}")
            unnamed = [c for c in columns if (divergence.ROW_PRESENCE_TEXT if c == divergence.ROW_PRESENCE_COLUMN else c) not in explanation]
            if unnamed:
                problems.append(f"pair {pid}: explanation omits first differing columns {unnamed}: {explanation!r}")
            if row["first_divergence_step"] == "":
                problems.append(f"pair {pid}: divergence detected but first_divergence_step is empty")
        elif row["divergence_detected"] == FALSE_TEXT:
            if explanation != divergence.NO_DIVERGENCE_EXPLANATION:
                problems.append(f"pair {pid}: no divergence detected but the explanation is {explanation!r}, expected {divergence.NO_DIVERGENCE_EXPLANATION!r}")
            if row["first_divergence_step"] != "" or row["differing_columns_at_first"] != "":
                problems.append(f"pair {pid}: no divergence detected but first_divergence_step={row['first_divergence_step']!r} differing_columns_at_first={row['differing_columns_at_first']!r}")
        else:
            problems.append(f"pair {pid}: divergence_detected is {row['divergence_detected']!r}, expected {TRUE_TEXT} or {FALSE_TEXT}")
    traces = ""
    if firewall.gated(inputs.plan) and not problems:
        # a gated plan's details carry the causal trace: first decision and override differences, the first divergence and its renderer attribution
        tolerance = divergence.divergence_tolerance()
        traces = "; causal trace: " + "; ".join(firewall.trace_text(firewall.pair_trace(inputs, pair, OWN_RUN_FOUND, tolerance)) for pair in inputs.plan["pairs"])
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"rows={len(rows)} plan_pairs={len(plan_pairs)} detected={detected_count} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "") + traces
    return _result(name, status, evidence=evidence, details=details)


def expected_explanation_phrases(columns: list[str]) -> list[str]:
    """We derive from the first differing columns the phrases their explanation must contain: one differing-group clause per field group, or row presence."""
    groups = []
    for column in columns:
        group = divergence.ROW_PRESENCE_COLUMN if column == divergence.ROW_PRESENCE_COLUMN else divergence.classify_column(column)
        if group not in groups:
            groups.append(group)
    return [divergence.explanation_phrase(group) for group in groups]


def check_null_control(inputs: AttemptInputs) -> dict:
    """We require the own telemetry of the two arms of every closed_loop_null pair, located inside each arm's run directory, to hash to the same data rows and the pair to report no divergence at the configured tolerance; a gated plan in either mode passes only with no unexplained divergence (firewall.explained), and its details give each pair's disagreement counts (captures whose decisions differ, those at one state, control steps whose overrides differ) beside the causal traces."""
    name = "null_control"
    tolerance = divergence.divergence_tolerance()
    missing = _missing_inputs(inputs, plan=True, tables=("divergence",))
    evidence = _table_evidence(inputs, "divergence")
    if missing:
        return _not_run(name, missing, evidence)
    plan = inputs.plan
    gate_plan = firewall.gated(plan)
    if plan["mode"] != NULL_MODE and not gate_plan:
        return _result(name, STATUS_NOT_APPLICABLE, f"plan mode {plan['mode']!r} is not {NULL_MODE!r}; the null control applies to identically configured arms only", evidence)
    arm_a, arm_b = pairs.ARMS
    telemetry: dict[tuple[str, str], Path] = {}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            path = inputs.telemetry_path(arm)
            found = inputs.outputs(arm)["found"].get("telemetry", "missing")
            if path is None or not path.is_file():
                missing.append(f"{inputs.metrics_dir(arm).as_posix()} telemetry (output map found {found})")
            elif found not in OWN_RUN_FOUND:
                # a file outside the arm's own run directory may be the other arm's, and one file hashed twice would satisfy tolerance 0
                missing.append(f"{inputs.metrics_dir(arm).as_posix()} telemetry (output map found {found} at {path.as_posix()}, outside the arm's own run directory {inputs.outputs(arm)['run_dir'].as_posix()}; expected one of {list(OWN_RUN_FOUND)})")
            else:
                telemetry[(pair["pair_id"], arm["arm"])] = path
    if missing:
        return _not_run(name, missing, evidence)
    rows = {(row["pair_id"], row["arm_a"], row["arm_b"]): row for row in inputs.table("divergence")}
    problems: list[str] = []
    traces: list[str] = []
    disagreements: list[str] = []
    print(f"{name} start pairs={len(plan['pairs'])} tolerance={tolerance} ({divergence.TOLERANCE_KNOB}) divergence_rows={len(rows)} telemetry_files={len(telemetry)}", flush=True)
    for pair in tqdm(plan["pairs"], desc=f"{name} pairs", unit="pair"):
        pid = pair["pair_id"]
        path_a, path_b = telemetry[(pid, arm_a)], telemetry[(pid, arm_b)]
        evidence.extend([path_a.as_posix(), path_b.as_posix()])
        sha_a, sha_b = divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b)
        if sha_a != sha_b and not gate_plan:
            problems.append(f"pair {pid}: telemetry data sha256 differ, {arm_a} {sha_a} versus {arm_b} {sha_b}")
        row = rows.get((pid, arm_a, arm_b))
        if row is None:
            problems.append(f"pair {pid}: divergence.csv has no row for arms {arm_a}/{arm_b}; keys present {sorted(rows)}")
            continue
        if row["mode"] != plan["mode"]:
            problems.append(f"pair {pid}: divergence row mode {row['mode']!r} expected {plan['mode']!r}")
        if row["telemetry_sha256_a"] != sha_a or row["telemetry_sha256_b"] != sha_b:
            problems.append(f"pair {pid}: divergence row records sha256 {row['telemetry_sha256_a']}/{row['telemetry_sha256_b']} but the telemetry files hash to {sha_a}/{sha_b}")
        if float(row["tolerance"]) != tolerance:
            problems.append(f"pair {pid}: divergence row tolerance detected {row['tolerance']} configured {divergence.TOLERANCE_KNOB} {tolerance}")
        if gate_plan:
            # section 6 of the gated design: a divergence passes only when an override difference of the gate explains it
            trace = firewall.pair_trace(inputs, pair, OWN_RUN_FOUND, tolerance)
            problems.extend(firewall.explained(trace, sha_a, sha_b, row))
            traces.append(firewall.trace_text(trace))
            disagreements.append(f"pair {pid} {firewall.disagreement_text(trace)}")
        elif row["divergence_detected"] != FALSE_TEXT:
            problems.append(f"pair {pid}: divergence_detected {row['divergence_detected']} at step {row['first_divergence_step']} in columns {row['differing_columns_at_first']!r} (max_abs_diff {row['max_abs_diff_overall']}, tolerance {row['tolerance']})")
    status = STATUS_FAIL if problems else STATUS_PASS
    # the verdict stays no unexplained divergence; the counts show how far the arms disagreed, which a pass alone does not
    rule = "; rule: no unexplained divergence (gated plan)" + (f"; disagreements: {', '.join(disagreements)}" if disagreements else "") + (f"; {'; '.join(traces)}" if traces else "") if gate_plan else ""
    details = f"pairs={len(plan['pairs'])} tolerance={tolerance} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "") + rule
    return _result(name, status, details, evidence)


def check_truth_firewall(inputs: AttemptInputs) -> dict:
    """We mark the truth firewall not applicable for a state-only policy, evaluate F1 to F6 for a gated policy, and mark it not run for any other policy that consumes images."""
    name = "truth_firewall"
    if inputs.plan is None:
        return _not_run(name, [inputs.plan_path.as_posix()], [])
    policy = inputs.plan["policy"]
    evidence = [inputs.plan_path.as_posix()]
    if policy["consumes_images"] is False:
        return _result(name, STATUS_NOT_APPLICABLE, f"{TRUTH_FIREWALL_NOTE} ({policy['policy_id']}, {policy['policy_kind']})", evidence)
    if firewall.gated(inputs.plan):
        missing = _missing_inputs(inputs, plan=True, tables=("frame_records", "step_records"), non_empty=("frame_records", "step_records"))
        evidence += _table_evidence(inputs, "frame_records", "step_records")
        if missing:
            return _not_run(name, missing, evidence)
        status, details, extra = firewall.truth_firewall(inputs, OWN_RUN_FOUND)
        return _result(name, status, details, evidence + extra)
    return _result(name, STATUS_NOT_RUN, f"policy {policy['policy_id']} declares consumes_images={policy['consumes_images']!r}; harness version {pairs.HARNESS_VERSION} has no perception-action firewall check", evidence)


def check_clean_headless_export(inputs: AttemptInputs) -> dict:
    """We require every arm receipt to say accepted and every accounting row of the job and its steps to be COMPLETED; without the accounting file the check is not run, never passed."""
    name = "clean_headless_export"
    if inputs.plan is None:
        return _not_run(name, [inputs.plan_path.as_posix()], [])
    plan = inputs.plan
    receipts = []
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            receipts.append((pair, arm, inputs.receipt(pair, arm)))
    evidence = [inputs.receipt_path(arm).as_posix() for _, arm, receipt in receipts if receipt is not None]
    if not evidence:
        return _not_run(name, [inputs.receipt_path(arm).as_posix() for _, arm, _ in receipts], [])
    problems: list[str] = []
    accepted = 0
    print(f"{name} start arms={len(receipts)} receipts={len(evidence)} sacct={inputs.sacct_path()} present={inputs.sacct_path().is_file()}", flush=True)
    for pair, arm, receipt in receipts:
        if receipt is None:
            problems.append(f"pair {pair['pair_id']} arm {arm['arm']}: no {arms.RECEIPT_NAME} at {inputs.receipt_path(arm)}")
        elif receipt.get("accepted") is True:
            accepted += 1
        else:
            problems.append(f"pair {pair['pair_id']} arm {arm['arm']}: receipt accepted={receipt.get('accepted')!r} exit_status={receipt.get('exit_status')!r} reasons={receipt.get('reasons')}")
    sacct_path = inputs.sacct_path()
    summary = f"arms={len(receipts)} receipts={len([entry for entry in receipts if entry[2] is not None])} accepted={accepted}"
    if not sacct_path.is_file():
        # README section 8: the accounting rows are an input of this check, so without them an accepted set of arms is provisional, not passed
        if problems:
            details = f"{summary} sacct={sacct_path} absent; problems={len(problems)} in the receipts decide the verdict before accounting: " + "; ".join(problems)
            return _result(name, STATUS_FAIL, details, evidence)
        details = f"inputs missing (1): {sacct_path}; {summary}; the job and step states are unknown until the receipt step writes the accounting, so the verdict is provisional"
        return _result(name, STATUS_NOT_RUN, details, evidence)
    rows = _read_json(sacct_path)
    if not isinstance(rows, list):
        raise ValueError(f"{sacct_path} must hold a list of sacct rows, detected {type(rows).__name__}")
    evidence.append(sacct_path.as_posix())
    accounting, note, extra = cut_short_after_run(inputs, rows, sacct_problems(rows), receipt_problems=len(problems))
    problems.extend(accounting)
    evidence.extend(extra)
    states = sorted({str(row.get(SACCT_STATE_COLUMN, "")) for row in rows})
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"{summary} sacct_rows={len(rows)} states={states} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "") + note
    return _result(name, status, details, evidence)


def cut_short_after_run(inputs: AttemptInputs, rows: list, accounting: list[str], receipt_problems: int) -> tuple[list[str], str, list[str]]:
    """We return the accounting problems that stand, a details note and extra evidence: with R2P_CUT_SHORT_AFTER_RUN_JOB unset nothing changes; set, that job's rows are accepted only when it is the attempt's latest job, every row is COMPLETED or cut short, its run_summary.json shows every planned arm accepted with no failure, interruption or ECC problem, cli run ended before the scheduler ended the job, and the notice file names the job."""
    job = knob_str(CUT_SHORT_AFTER_RUN_JOB_KNOB, "").strip()
    if not job or not accounting:
        return accounting, "", []
    notice = Path(knob_str(CUT_SHORT_AFTER_RUN_NOTICE_KNOB, "").strip() or ".")
    reasons: list[str] = []
    identity_path = inputs.root / JOB_DIR / JOB_IDENTITY_FILE
    identity_doc = _read_json(identity_path) if identity_path.is_file() else None
    latest = next((str(identity_doc[key]) for key in JOB_ID_KEYS if isinstance(identity_doc, dict) and identity_doc.get(key)), None)
    if latest != job:
        reasons.append(f"{identity_path} names latest job {latest!r}, not {job!r}")
    if receipt_problems:
        reasons.append(f"{receipt_problems} arm receipt problem(s) stand")
    states = {str(row.get(SACCT_ID_COLUMN, "")): (str(row.get(SACCT_STATE_COLUMN) or "").split() or [""])[0] for row in rows if isinstance(row, dict)}
    foreign = sorted(row_id for row_id in states if row_id != job and not row_id.startswith(f"{job}."))
    if foreign:
        reasons.append(f"accounting holds rows of other jobs {foreign}")
    unexpected = sorted(f"{row_id}={state}" for row_id, state in states.items() if state != SACCT_COMPLETED and state not in JOB_CUT_SHORT_STATES)
    if unexpected:
        reasons.append(f"rows {unexpected} are neither {SACCT_COMPLETED} nor cut short {JOB_CUT_SHORT_STATES}")
    if not any(state in JOB_CUT_SHORT_STATES for state in states.values()):
        reasons.append("no row was cut short")
    job_row = next((row for row in rows if isinstance(row, dict) and str(row.get(SACCT_ID_COLUMN, "")) == job), None)
    ended = None
    try:
        # sacct prints End in this process's local zone without an offset
        ended = datetime.datetime.fromisoformat(str(job_row["End"])).astimezone(datetime.timezone.utc) if job_row is not None else None
    except (KeyError, ValueError) as exc:
        reasons.append(f"job row End {job_row.get('End')!r} is not a time: {exc}")
    if job_row is None:
        reasons.append(f"accounting holds no job row {job!r}")
    summary_path = inputs.root / JOB_DIR / RUN_SUMMARY_FILE
    run_summary = _read_json(summary_path) if summary_path.is_file() else None
    planned = sum(len(pair["arms"]) for pair in inputs.plan["pairs"])
    if not isinstance(run_summary, dict):
        reasons.append(f"{summary_path} is absent, so cli run of job {job} never finished its loop")
    else:
        ecc = run_summary.get("ecc") if isinstance(run_summary.get("ecc"), dict) else {}
        found = {"slurm_job_id": str(run_summary.get("slurm_job_id")), "arms_total": run_summary.get("arms_total"), "arms_accepted": run_summary.get("arms_accepted"), "arms_failed": run_summary.get("arms_failed"), "interrupted": run_summary.get("interrupted"), "ecc_problems": ecc.get("problems")}
        expected = {"slurm_job_id": job, "arms_total": planned, "arms_accepted": planned, "arms_failed": 0, "interrupted": None, "ecc_problems": []}
        reasons.extend(f"{summary_path} {key}={found[key]!r}, expected {value!r}" for key, value in expected.items() if found[key] != value)
        try:
            run_ended = datetime.datetime.fromisoformat(str(run_summary.get("ended_utc")).replace("Z", "+00:00"))
        except ValueError as exc:
            run_ended = None
            reasons.append(f"{summary_path} ended_utc {run_summary.get('ended_utc')!r} is not a time: {exc}")
        if run_ended is not None and ended is not None and not run_ended < ended:
            reasons.append(f"cli run ended {run_ended.isoformat()} at or after the scheduler ended job {job} at {ended.isoformat()}")
    notice_sha = ""
    if not notice.is_file():
        reasons.append(f"{CUT_SHORT_AFTER_RUN_NOTICE_KNOB}={notice.as_posix()!r} is not a file")
    else:
        text = notice.read_bytes()
        notice_sha = hashlib.sha256(text).hexdigest()
        if not re.search(rf"\bjob {re.escape(job)}\b", text.decode("utf-8", errors="replace")):
            reasons.append(f"notice {notice} (sha256 {notice_sha[:16]}) does not name job {job}")
    print(f"cut_short_after_run job={job} latest={latest} states={states} scheduler_end_utc={ended.isoformat() if ended else None} local_zone={datetime.datetime.now().astimezone().tzname()} run_summary={summary_path} notice={notice} notice_sha256={notice_sha[:16]} reasons={len(reasons)}", flush=True)
    if reasons:
        return accounting, f"; {CUT_SHORT_AFTER_RUN_JOB_KNOB}={job} not applied: " + "; ".join(reasons), []
    note = f"; {CUT_SHORT_AFTER_RUN_JOB_KNOB}={job} accepted the cut-short accounting {sorted(f'{row_id}={state}' for row_id, state in states.items())}: cli run ended {run_summary['ended_utc']} with {planned} of {planned} planned arms accepted, no interruption and no ECC problem, before the scheduler ended the job at {ended.isoformat()}; notice {notice} sha256 {notice_sha}; set aside: " + "; ".join(accounting)
    return [], note, [summary_path.as_posix(), notice.as_posix()]


def check_clean_memory(inputs: AttemptInputs) -> dict:
    """We require readable ECC snapshots with ECC enabled, no pending or failed row remap and no rise of the uncorrected count or of the uncorrectable remapped rows around every arm that flew and around the whole run, because a run with no ECC snapshots cannot claim clean memory (standard section 17)."""
    name = "clean_memory"
    if inputs.plan is None:
        return _not_run(name, [inputs.plan_path.as_posix()], [])
    plan = inputs.plan
    arm_entries = [arm for pair in plan["pairs"] for arm in pair["arms"]]
    evidence = [inputs.receipt_path(arm).as_posix() for arm in arm_entries if inputs.receipt_path(arm).is_file()]
    if not evidence:
        return _not_run(name, [inputs.receipt_path(arm).as_posix() for arm in arm_entries], [])
    receipts = len(evidence)
    snapshots = [file_name for _phase, file_name in JOB_ECC_FILES if (inputs.root / JOB_DIR / file_name).is_file()]
    evidence.extend((inputs.root / JOB_DIR / file_name).as_posix() for file_name in snapshots)
    problems = ecc_attempt_problems(inputs.root, plan)
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"receipts={receipts} job_snapshots={snapshots} problems={len(problems)}" + (": " + "; ".join(problems) + "; discard the outputs of the affected window and report the card, the counters and the job id to the administrator" if problems else "")
    return _result(name, status, details, evidence)


def ecc_attempt_problems(attempt_root, plan: dict) -> list[str]:
    """We name every reason an attempt cannot claim clean memory: an accepted arm whose receipt carries no ECC snapshot before launch and after close, any arm whose snapshots show a remap flag or a rise, and absent, unreadable, flagged or rising job-level snapshots of cli run."""
    root = Path(attempt_root)
    problems: list[str] = []
    accepted_jobs: set[str] = set()
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            path = Path(arm["arm_root"]) / arms.RECEIPT_NAME
            receipt = _read_json(path) if path.is_file() else None
            if not isinstance(receipt, dict):
                continue
            label = f"pair {pair['pair_id']} arm {arm['arm']}"
            if receipt.get("accepted") is True and receipt.get("slurm_job_id"):
                accepted_jobs.add(str(receipt["slurm_job_id"]))
            ecc = receipt.get("ecc")
            if not isinstance(ecc, dict):
                # an arm that was not accepted cites nothing, so only an accepted arm owes its snapshots
                if receipt.get("accepted") is True:
                    problems.append(f"{label}: {path} carries no ECC snapshots before launch and after close, so the arm cannot claim clean memory")
                continue
            if receipt.get("accepted") is True:
                problems.extend(slurm.ecc_problems(ecc.get("before"), ecc.get("after"), label))
            else:
                # a rejected arm still names a fault its window shows, so a memory error is never hidden behind its other reasons
                problems.extend(slurm.ecc_faults(ecc.get("before"), ecc.get("after"), label))
    states = _job_states(root / JOB_DIR / SACCT_FILE)
    job = _job_snapshots(root / JOB_DIR)
    problems.extend(_job_window_problems(job, f"job snapshots {JOB_DIR}/{JOB_ECC_FILES[0][1]} and {JOB_DIR}/{JOB_ECC_FILES[1][1]}",
                                         faults_only=_window_faults_only(states, _snapshot_job_id(job), latest=True)))
    previous_root = root / JOB_DIR / PREVIOUS_JOBS_DIR
    previous_checked = []
    for folder in sorted(path for path in previous_root.iterdir() if path.is_dir()) if previous_root.is_dir() else []:
        earlier = _job_snapshots(folder)
        job_id = next((str(doc.get("job_id")) for doc in earlier.values() if isinstance(doc, dict) and doc.get("job_id")), None)
        # an earlier job's window counts only when an arm it flew is still accepted; that arm carries its own before and after snapshots, judged above, so a job ended by its time limit, preemption or scancel without an end snapshot is covered by them, and only a fault the job snapshots do show is named
        if job_id in accepted_jobs:
            previous_checked.append(folder.name)
            problems.extend(_job_window_problems(earlier, f"job snapshots {JOB_DIR}/{PREVIOUS_JOBS_DIR}/{folder.name}",
                                                 faults_only=_window_faults_only(states, job_id, latest=False)))
    print(f"ecc_attempt_problems attempt_root={root} problems={len(problems)} job_start={'present' if job['start'] is not None else 'absent'} job_end={'present' if job['end'] is not None else 'absent'} accepted_jobs={sorted(accepted_jobs)} previous_jobs_checked={previous_checked}", flush=True)
    return problems


# accounting states in which the scheduler, not the run, ended a job: such a job could not write its end snapshot, so its window is judged for faults only, whether it is the latest run or an earlier one
JOB_CUT_SHORT_STATES = ("TIMEOUT", "CANCELLED", "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "DEADLINE", "BOOT_FAIL")


def _job_states(path: Path) -> dict:
    """We read the accounting rows cli receipt wrote into {job id: first word of State} for the job rows (no step suffix); {} without the file, so inside the job every window is judged as before."""
    rows = _read_json(path) if path.is_file() else None
    states: dict = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and SACCT_ID_COLUMN in row and "." not in str(row[SACCT_ID_COLUMN]):
            words = str(row.get(SACCT_STATE_COLUMN) or "").split()
            states[str(row[SACCT_ID_COLUMN])] = words[0] if words else ""
    return states


def _snapshot_job_id(job: dict):
    """We name the job one cli run's snapshots record, from the start snapshot or else the end one."""
    for phase in ("start", "end"):
        if isinstance(job.get(phase), dict) and job[phase].get("job_id"):
            return str(job[phase]["job_id"])
    return None


def _window_faults_only(states: dict, job_id, latest: bool) -> bool:
    """We decide how one cli run's window is judged: both snapshots required when accounting says the job completed, or for the latest run while accounting is not written yet; faults only when the scheduler ended the job (JOB_CUT_SHORT_STATES), or for an earlier run whose state accounting does not name. The same evidence therefore gets the same verdict before and after a later run moves the window to previous_jobs/."""
    state = states.get(str(job_id)) if job_id is not None else None
    if state == SACCT_COMPLETED:
        return False
    if state in JOB_CUT_SHORT_STATES:
        return True
    return not latest


def _job_snapshots(folder: Path) -> dict:
    """We read the start and end ECC snapshots one cli run left in FOLDER, None for an absent file."""
    return {phase: (_read_json(folder / name) if (folder / name).is_file() else None) for phase, name in JOB_ECC_FILES}


def _job_window_problems(job: dict, window: str, faults_only: bool = False) -> list[str]:
    """We name why one cli run's start and end snapshots do not show clean memory, including a pair taken from two jobs or an end read before its start; with FAULTS_ONLY an absent or unreadable snapshot is not named, only a fault the snapshots show."""
    problems = (slurm.ecc_faults if faults_only else slurm.ecc_problems)(job["start"], job["end"], window)
    if isinstance(job["start"], dict) and isinstance(job["end"], dict):
        # one cli run writes both snapshots, so a pair from two jobs, or an end read before its start, is not one window
        if job["start"].get("job_id") != job["end"].get("job_id"):
            problems.append(f"{window}: start names job {job['start'].get('job_id')!r} and end names job {job['end'].get('job_id')!r}; an end snapshot of another job does not close this run's window")
        elif str(job["end"].get("read_utc") or "") < str(job["start"].get("read_utc") or ""):
            problems.append(f"{window}: end read {job['end'].get('read_utc')} precedes start read {job['start'].get('read_utc')}, so the end snapshot belongs to an earlier run")
    return problems


def sacct_problems(rows: list) -> list[str]:
    """We return one line per accounting row whose State is not COMPLETED, and one line when there are no rows at all."""
    if not rows:
        return [f"accounting holds 0 rows; a finished job reports at least its job row as {SACCT_COMPLETED}"]
    problems = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or SACCT_STATE_COLUMN not in row:
            raise ValueError(f"sacct row {index} lacks {SACCT_STATE_COLUMN!r}: {row!r}")
        state = str(row[SACCT_STATE_COLUMN]).strip()
        if state != SACCT_COMPLETED:
            problems.append(f"sacct row {row.get(SACCT_ID_COLUMN, index)}: State detected {state!r} expected {SACCT_COMPLETED!r}")
    return problems


def check_frame_pairing(inputs: AttemptInputs) -> dict:
    """We require both renderer rows at every captured step, a passed freeze check on each, and a true telemetry match from step 1 on."""
    name = "frame_pairing"
    missing = _missing_inputs(inputs, plan=False, tables=("frame_records",), non_empty=("frame_records",))
    evidence = _table_evidence(inputs, "frame_records")
    if missing:
        return _not_run(name, missing, evidence)
    rows = inputs.table("frame_records")
    groups: dict[tuple, dict[str, dict]] = {}
    problems: list[str] = []
    print(f"{name} start frame_rows={len(rows)} expected_labels={sorted(pairs.ARMS)} freeze_expected={FREEZE_PASSED!r} first_step={FIRST_TELEMETRY_STEP}", flush=True)
    for row in tqdm(rows, desc=f"{name} frame rows", unit="row"):
        key = (row["pair_id"], row["arm"], row["mode"], int(row["episode_id"]), int(row["control_step"]))
        label = row["renderer_label"]
        if label in groups.setdefault(key, {}):
            problems.append(f"pair {key[0]} arm {key[1]} mode {key[2]} episode {key[3]} control_step {key[4]}: renderer {label} appears twice")
        groups[key][label] = row
        if row["freeze_check"] != FREEZE_PASSED:
            problems.append(f"pair {key[0]} arm {key[1]} mode {key[2]} control_step {key[4]} {label}: freeze_check {row['freeze_check']!r} expected {FREEZE_PASSED!r}")
        match = row["telemetry_step_match"]
        if key[4] >= FIRST_TELEMETRY_STEP and match != TRUE_TEXT:
            problems.append(f"pair {key[0]} arm {key[1]} mode {key[2]} control_step {key[4]} {label}: telemetry_step_match {match!r} expected {TRUE_TEXT!r}")
        elif key[4] < FIRST_TELEMETRY_STEP and match not in ("", TRUE_TEXT):
            problems.append(f"pair {key[0]} arm {key[1]} mode {key[2]} control_step {key[4]} {label}: telemetry_step_match {match!r} before the first telemetry step {FIRST_TELEMETRY_STEP}")
    expected_labels = set(pairs.ARMS)
    for key, labels in sorted(groups.items()):
        if set(labels) != expected_labels:
            problems.append(f"pair {key[0]} arm {key[1]} mode {key[2]} episode {key[3]} control_step {key[4]}: renderer rows detected {sorted(labels)} expected {sorted(expected_labels)}")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"rows={len(rows)} captured_steps={len(groups)} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def predated_dimension_columns(plan) -> tuple[str, ...]:
    """We name the base.DIMENSION_KEYS pair_manifest columns a plan predates, those its recorded dimensions block lacks, since an attempt planned before a dimension joined the table wrote its export without that column; a plan with no readable block predates none."""
    items = ((plan or {}).get(pairs.BASE_KEY) or {}).get(pairs.DIMENSIONS_KEY) if isinstance(plan, dict) else None
    items = items.get("items") if isinstance(items, dict) else None
    if not isinstance(items, dict):
        return ()
    return tuple(key for key in base.DIMENSION_KEYS if key not in items)


def lift_predated_columns(rows, predated) -> list | None:
    """We read a PREDATED column a pair_manifest row lacks as the empty string, the value collect writes for a dimension the plan never pinned, and keep every present value as written so the schema still checks it; any other missing column stays an error."""
    if not isinstance(rows, list) or not predated:
        return rows
    lifted = [dict(row, **{key: "" for key in predated if key not in row}) if isinstance(row, dict) else row for row in rows]
    absent = sorted({key for row in rows if isinstance(row, dict) for key in predated if key not in row})
    print(f"schema_valid pair_manifest plan_predates={list(predated)} read_as_empty={absent} rows={len(rows)}", flush=True)
    return lifted


def check_schema_valid(inputs: AttemptInputs) -> dict:
    """We run schema.validate_table over every export table, holding each pass-through table to the launcher header written in its own file and that header's sha256 to every row of the table the schema names for it, reading a pair_manifest dimension column the plan predates as empty, and schema.validate_document over the plan and the run receipt."""
    name = "schema_valid"
    tables = schema.tables()
    missing = _missing_inputs(inputs, plan=True, tables=tuple(tables))
    receipt_path = inputs.run_receipt_path()
    if not receipt_path.is_file():
        missing.append(receipt_path.as_posix())
    evidence = _table_evidence(inputs, *tables)
    if missing:
        return _not_run(name, missing, evidence)
    evidence.extend([inputs.plan_path.as_posix(), receipt_path.as_posix()])
    problems: list[str] = []
    validated = 0
    launchers: dict[str, tuple[list[str], str, dict]] = {}
    passthrough_tables = [table for table in tables if schema.passthrough(table) is not None]
    print(f"{name} start tables={len(tables)} passthrough_tables={passthrough_tables} documents=2 plan={inputs.plan_path} run_receipt={receipt_path}", flush=True)
    predated = predated_dimension_columns(inputs.plan)
    for table in tqdm(tables, desc=f"{name} tables", unit="table"):
        block = schema.passthrough(table)
        try:
            if block is None:
                rows = inputs.table(table)
                schema.validate_table(table, lift_predated_columns(rows, predated) if table == PAIR_MANIFEST_TABLE else rows)
            else:
                # README section 7: the written header is the harness prefix followed by the launcher header verbatim, so the file itself names the header its rows carry
                launcher = schema.launcher_header(table, inputs.header(table))
                schema.validate_table(table, inputs.table(table), passthrough=launcher)
                launchers[table] = (launcher, base.header_sha256(launcher), block)
            validated += 1
        except ValueError as exc:
            problems.append(f"table {table}: {exc}")
    header_notes = []
    for table, (launcher, digest, block) in launchers.items():
        table_problems, launcher_schemas = _header_digest_problems(inputs, table, launcher, digest, block)
        problems.extend(table_problems)
        header_notes.append(f"{table} launcher_columns={len(launcher)} header_sha256={digest[:16]} {block['schema_column']}={launcher_schemas}")
    for document, obj in (("plan", inputs.plan), ("run_receipt", _read_json(receipt_path))):
        try:
            schema.validate_document(document, obj)
            validated += 1
        except ValueError as exc:
            problems.append(f"document {document}: {exc}")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"tables={len(tables)} documents=2 validated={validated} " + " ".join(header_notes) + f" problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def _header_digest_problems(inputs: AttemptInputs, table: str, launcher: list[str], digest: str, block: dict) -> tuple[list[str], list[str]]:
    """We require the header sha256 of pass-through TABLE in its digest column on every row of the digest table, and one launcher schema name across those rows."""
    digest_table, column, schema_column = block["header_digest_table"], block["header_digest_column"], block["schema_column"]
    rows = inputs.table(digest_table) or []
    problems = []
    if not rows:
        problems.append(f"table {table}: {digest_table}{TABLE_SUFFIX} holds 0 rows, so no {column} cell names the {len(launcher)}-column launcher header of {table}{TABLE_SUFFIX}")
    for row in rows:
        recorded = row.get(column, "")
        if recorded != digest:
            problems.append(f"table {table}: {digest_table} row pair {row.get('pair_id')} arm {row.get('arm')} (accepted {row.get('accepted')}) {column} detected {recorded or 'empty'} expected {digest}, the sha256 of the {len(launcher)}-column launcher header written in {table}{TABLE_SUFFIX}")
    launcher_schemas = sorted({row.get(schema_column, "") for row in rows if row.get(schema_column, "")})
    if len(launcher_schemas) > 1:
        problems.append(f"table {table}: {digest_table} names {len(launcher_schemas)} launcher schemas {launcher_schemas} in {schema_column}; one attempt carries one launcher header")
    print(f"schema_valid header table={table} launcher_columns={len(launcher)} header_sha256={digest[:16]} {digest_table}_rows={len(rows)} {column}_mismatches={sum(1 for row in rows if row.get(column, '') != digest)} {schema_column}={launcher_schemas}", flush=True)
    return problems, launcher_schemas


def check_inputs_pinned(inputs: AttemptInputs) -> dict:
    """We require every pinned identity record and lock link to match, the scene to have resolved to a published version through the lock chain or the legacy pointer, the plan-time base tree to be present and the plan's, and every arm's manifest to name the identity's main scene entry, to record source files equal to that tree, to name the effective Factory root, to record the planned survey mode, conditions and run-config dimensions and, when the scene reads a version the base pins in place, to record that pin as flown, flagging a retired version or a team snapshot copy without failing it."""
    name = "inputs_pinned"
    missing = _missing_inputs(inputs, plan=True, tables=("identity_records",))
    if not inputs.identity_path().is_file():
        missing.append(inputs.identity_path().as_posix())
    evidence = _table_evidence(inputs, "identity_records")
    if missing:
        return _not_run(name, missing, evidence)
    evidence.append(inputs.identity_path().as_posix())
    rows = inputs.table("identity_records")
    doc = inputs.identity_inputs()
    problems: list[str] = []
    pinned = [row for row in rows if row["expected_sha256"]]
    lock_pinned = [row for row in pinned if identity.LOCK_PIN_SOURCE in row["source"]]
    # a composition read in place from a published version pins its files to the version's manifest, its raw inputs to the lock documents' external entries and the manifest to the base's own pin
    in_place = {tag: [row for row in pinned if tag in row["source"]] for tag in (identity.PUBLICATION_PIN_SOURCE, identity.EXTERNAL_PIN_SOURCE, identity.BASE_PIN_SOURCE)}
    profile_pins = sum(1 for row in pinned if not any(tag in row["source"] for tag in identity.PIN_SOURCES))
    matching = sum(1 for row in pinned if row["matches_expected"] == TRUE_TEXT)
    print(f"{name} start rows={len(rows)} pinned={len(pinned)} profile_pins={profile_pins} lock_pins={len(lock_pinned)} publication_pins={len(in_place[identity.PUBLICATION_PIN_SOURCE])} external_pins={len(in_place[identity.EXTERNAL_PIN_SOURCE])} base_pins={len(in_place[identity.BASE_PIN_SOURCE])} identity={inputs.identity_path()} arms={sum(len(pair['arms']) for pair in inputs.plan['pairs'])}", flush=True)
    if not pinned:
        problems.append("identity_records.csv has 0 rows with an expected_sha256; the base code pins the inspector spec, the Factory source and the Group 2 schema (README section 6)")
    for row in tqdm(rows, desc=f"{name} rows", unit="row"):
        if row["expected_sha256"] and row["matches_expected"] != TRUE_TEXT:
            problems.append(f"{row['name']}: {row['path']} sha256 detected {row['sha256'] or 'missing'} expected {row['expected_sha256']} (matches_expected {row['matches_expected']!r}, source {row['source']})")
        if not row["sha256"]:
            problems.append(f"{row['name']}: no sha256 recorded for {row['path']} (source {row['source']})")
    # the document carries every lock link of every composed file, which the exported rows do not, so its own pin check runs again here
    try:
        pin_lines = identity.pin_check(doc)
    except (KeyError, TypeError, ValueError) as exc:
        pin_lines = [f"the input identity cannot be pin-checked: {type(exc).__name__}: {exc}"]
    problems.extend(f"identity.json pin_check: {line}" for line in pin_lines)
    scene = doc.get(SCENE_KEY) if isinstance(doc.get(SCENE_KEY), dict) else {}
    pointers = [pointer for pointer in (scene.get(SCENE_POINTERS_KEY) or []) if isinstance(pointer, dict)]
    first = pointers[0] if pointers else {}
    version = str(doc.get(SCENE_VERSION_KEY) or first.get(POINTER_VERSION_KEY) or "")
    main_entry = str(scene.get(SCENE_MAIN_ENTRY_KEY) or "")
    entry_sha = str(scene.get(SCENE_MAIN_SHA_KEY) or "")
    identity_root = str(doc.get(IDENTITY_BASE_ROOT_KEY) or (inputs.identity_document() or {}).get(IDENTITY_BASE_ROOT_KEY) or "")
    plan_root = str(inputs.plan["base"].get("root") or "")
    main_relative, _root = base.base_relative(main_entry, [identity_root])
    tree_entries, tree_problem = _plan_tree_entries(inputs)
    if tree_problem:
        problems.append(tree_problem)
    elif main_relative and entry_sha and tree_entries.get(main_relative) != entry_sha:
        problems.append(f"the identity hashes its main entry {main_relative!r} as sha256 {entry_sha}, detected against {tree_entries.get(main_relative) or 'no entry'} in the plan's {BASE_TREE_FILE}; the identity describes another base than the plan validated")
    conditions = inputs.plan["base"].get(pairs.CONDITIONS_KEY)
    if not isinstance(conditions, dict):
        problems.append(f"plan base block carries no {pairs.CONDITIONS_KEY}; the planned survey mode and condition flags cannot be held to the arms' manifests")
    condition_counts: dict[str, int] = {}
    dimensions = inputs.plan["base"].get(pairs.DIMENSIONS_KEY)
    if not isinstance(dimensions, dict):
        problems.append(f"plan base block carries no {pairs.DIMENSIONS_KEY}; the planned run-config dimensions cannot be held to the arms' manifests")
    dimension_counts: dict[str, int] = {}
    factory = str(doc.get(FACTORY_EFFECTIVE_KEY) or "")
    if not version:
        problems.append(f"{SCENE_VERSION_KEY} is empty in {inputs.identity_path()}; the scene target did not resolve to a published version through the lock chain or the legacy pointer")
    elif not Path(version).is_dir():
        problems.append(f"{SCENE_VERSION_KEY} {version} from {inputs.identity_path()} is not a directory on this workstation")
    if not main_entry:
        problems.append(f"{inputs.identity_path()} records no {SCENE_KEY}.{SCENE_MAIN_ENTRY_KEY} for scene_source {scene.get(SCENE_SOURCE_KEY)!r}; the entry cross-check needs the scene file the base composed")
    if not factory:
        problems.append(f"{inputs.identity_path()} records no {FACTORY_EFFECTIVE_KEY}; the Factory cross-check needs the root the base loaded its Factory from")
    arms_checked = 0
    entry_methods: dict[str, int] = {}
    # a scene read in place from a version the base pins: every arm must record that pin as the version it flew
    published_pins = {str(pointer[POINTER_BASE_PIN_KEY]): pointer for pointer in pointers if pointer.get(POINTER_BASE_PIN_KEY)}
    published_compared = 0
    for pair in inputs.plan["pairs"]:
        for arm in pair["arms"]:
            manifest = inputs.manifest(arm)
            where = f"pair {pair['pair_id']} arm {arm['arm']}"
            if not isinstance(manifest, dict):
                problems.append(f"{where}: no readable {base.MANIFEST_FILE} under {inputs.metrics_dir(arm)} (output map found {inputs.outputs(arm)['found'].get('manifest')}), so its composed scene and Factory root are unknown")
                continue
            evidence.append(inputs.outputs(arm)["manifest"].as_posix())
            arms_checked += 1
            source_usd = base.manifest_field(manifest, "scene_source_usd")
            if main_entry:
                arm_roots, root_problems = _arm_base_roots(arm, manifest)
                problems.extend(f"{where}: {line}" for line in root_problems)
                found, method = _scene_entry_problem(where, main_entry, main_relative, [identity_root, plan_root], source_usd, arm_roots, tree_entries, manifest.get(base.MANIFEST_SOURCES_KEY))
                entry_methods[method] = entry_methods.get(method, 0) + 1
                problems.extend(found)
            if isinstance(conditions, dict):
                for key, check in base.condition_checks(manifest, conditions).items():
                    condition_counts[check["status"]] = condition_counts.get(check["status"], 0) + 1
                    if check["status"] in base.CONDITION_FAILING:
                        detected = "absent although the arm passed it" if check["status"] == base.CONDITION_MISSING else f"detected {check['detected']!r}"
                        problems.append(f"{where}: planned condition {key}: manifest {check['field']} {detected} expected the planned {check['planned']!r} (rule {check['rule']}, {check['status']})")
            if isinstance(dimensions, dict):
                for key, check in base.dimension_checks(manifest, dimensions).items():
                    dimension_counts[check["status"]] = dimension_counts.get(check["status"], 0) + 1
                    if check["status"] in base.CONDITION_FAILING:
                        detected = ("absent although the base offers it" if check["status"] == base.CONDITION_MISSING
                                    else f"absent and not offered, so the inherent {check['inherent']!r}" if check["rule"] == base.DIMENSION_RULE_INHERENT
                                    else f"detected {check['detected']!r}")
                        problems.append(f"{where}: planned dimension {key}: manifest {check['field']} {detected} expected the planned {check['planned']!r} ({check['status']})")
            recorded_factory = base.manifest_field(manifest, "factory_root_effective")
            if factory and not _same_path(factory, recorded_factory):
                problems.append(f"{where}: manifest {'.'.join(base.MANIFEST_FIELDS['factory_root_effective'])} detected {recorded_factory!r} expected the identity's effective Factory root {factory}")
            if published_pins:
                published_compared += 1
                problems.extend(f"{where}: {line}" for line in _published_pin_problems(manifest, published_pins))
    flags = _scene_flags(pointers) + _reference_flags(scene.get(SCENE_REFERENCES_KEY) or [], pointers)
    is_current = first.get(POINTER_IS_CURRENT_KEY, "")
    current_text = "unknown" if is_current == "" else (TRUE_TEXT if is_current is True else FALSE_TEXT)
    status = STATUS_FAIL if problems else STATUS_PASS
    details = (
        f"rows={len(rows)} pinned={len(pinned)} profile_pins={profile_pins} lock_pins={len(lock_pinned)} publication_pins={len(in_place[identity.PUBLICATION_PIN_SOURCE])} external_pins={len(in_place[identity.EXTERNAL_PIN_SOURCE])} base_pins={len(in_place[identity.BASE_PIN_SOURCE])} matching={matching} pin_check_mismatches={len(pin_lines)}"
        f" scene_version={version or 'none'} scene_method={first.get(POINTER_METHOD_KEY) or 'none'} scene_hops={len(first.get(POINTER_CHAIN_KEY) or [])} scene_is_current={current_text} current_version={first.get(POINTER_CURRENT_KEY) or 'none'}"
        f" scene_manifest_sha256={first.get(POINTER_MANIFEST_SHA_KEY) or 'none'} scene_base_pin={first.get(POINTER_BASE_PIN_KEY) or 'none'}"
        f" main_entry={main_entry or 'none'} factory_root_effective={factory or 'none'} arms_cross_checked={arms_checked} main_entry_base_relative={main_relative or 'none'} scene_entry_compared={dict(sorted(entry_methods.items()))} base_tree={'missing or foreign' if tree_problem else BASE_TREE_FILE} conditions_compared={dict(sorted(condition_counts.items()))} dimensions_compared={dict(sorted(dimension_counts.items()))} published_pins_compared={published_compared} problems={len(problems)}"
    ) + (": " + "; ".join(problems) if problems else "") + ("; " + "; ".join(flags) if flags else "")
    return _result(name, status, details, evidence)


def _compare_first_frames(inputs: AttemptInputs, pair: dict, frame_rows: list[dict], evidence: list[str]) -> list[str]:
    """We load the first frame.json of each arm of PAIR from the exported frame rows and compare their true_state exactly."""
    pid = pair["pair_id"]
    arm_entries = inputs.arms_of(pair)
    first: dict[str, dict] = {}
    for row in frame_rows:
        if row["pair_id"] != pid or row["arm"] not in arm_entries:
            continue
        step = int(row["control_step"])
        if row["arm"] not in first or step < int(first[row["arm"]]["control_step"]):
            first[row["arm"]] = row
    problems: list[str] = []
    states: dict[str, str] = {}
    for arm in pairs.ARMS:
        row = first.get(arm)
        if row is None:
            problems.append(f"pair {pid} arm {arm}: no frame record in frame_records.csv")
            continue
        if int(row["control_step"]) != 0:
            problems.append(f"pair {pid} arm {arm}: first frame record is control_step {row['control_step']}, expected 0")
        image = inputs.resolve_image(row["image_path"], arm_entries[arm])
        if image is None:
            problems.append(f"pair {pid} arm {arm}: image_path {row['image_path']} resolves to no file under {inputs.root} or {arm_entries[arm]['arm_root']}")
            continue
        frame_path = image.parent / records.FRAME_FILE
        if not frame_path.is_file():
            problems.append(f"pair {pid} arm {arm}: {frame_path} is missing beside {image.name}")
            continue
        frame = _read_json(frame_path)
        if not isinstance(frame, dict) or TRUE_STATE_KEY not in frame:
            problems.append(f"pair {pid} arm {arm}: {frame_path} carries no {TRUE_STATE_KEY}")
            continue
        evidence.append(frame_path.as_posix())
        states[arm] = streams.canonical_json(frame[TRUE_STATE_KEY])
    if len(states) == len(pairs.ARMS):
        arm_a, arm_b = pairs.ARMS
        if states[arm_a] != states[arm_b]:
            problems.append(f"pair {pid}: step 0 {TRUE_STATE_KEY} differs between arms; {arm_a} {states[arm_a]} versus {arm_b} {states[arm_b]}")
    print(f"matching_start pair {pid}: first frames compared={len(states)} problems={len(problems)}", flush=True)
    return problems


def _launcher_header_problem(inputs: AttemptInputs, table: str):
    """We return why the written header of pass-through TABLE cannot be read by its required launcher column names, or None when it can."""
    try:
        schema.launcher_header(table, inputs.header(table))
    except ValueError as exc:
        return f"{table}{TABLE_SUFFIX} header: {exc}"
    return None


def _compare_conditions(inputs: AttemptInputs, pair: dict, conditions_cells: dict, evidence: list[str]) -> tuple[int, int, int, list[str]]:
    """We normalize the manifest.json of each arm of PAIR, name every key at which the two differ with both values, hold each written pair_manifest digest to the one recomputed for its arm and the pair to both cells or neither, and return the arms normalized, the keys differing, the cells verified and the problems."""
    pid = pair["pair_id"]
    found: dict[str, dict] = {}
    problems: list[str] = []
    for arm in pair["arms"]:
        try:
            found[arm["arm"]] = effective_conditions(arm["arm_root"], inputs.outputs(arm))
        except (FileNotFoundError, ValueError) as exc:
            problems.append(f"pair {pid} arm {arm['arm']}: normalized manifest unavailable: {exc}")
            continue
        evidence.append(found[arm["arm"]]["manifest_path"].as_posix())
    arm_a, arm_b = pairs.ARMS
    differences: list[tuple] = []
    if arm_a in found and arm_b in found:
        differences = manifest_differences(found[arm_a]["normalized"], found[arm_b]["normalized"])
        if differences:
            listed = "; ".join(f"{key}: {arm_a} {_shown(value_a)} versus {arm_b} {_shown(value_b)}" for key, value_a, value_b in differences)
            problems.append(f"pair {pid}: normalized {base.MANIFEST_FILE} differs between arms in {len(differences)} keys {[key for key, _, _ in differences]}: {listed}")
    # the cells are the published claim that both arms flew under one set of conditions, so a written cell must equal the digest of its arm's own record
    cells = {arm: conditions_cells.get((pid, arm), "") for arm in pairs.ARMS}
    filled = [arm for arm in pairs.ARMS if cells[arm]]
    if filled and len(filled) != len(pairs.ARMS):
        empty = [arm for arm in pairs.ARMS if not cells[arm]]
        problems.append(f"pair {pid}: pair_manifest {CONDITIONS_COLUMN} is filled for {filled} and empty for {empty}; a pair carries the digest for both arms or for neither")
    if len(filled) == len(pairs.ARMS) and cells[arm_a] != cells[arm_b]:
        problems.append(f"pair {pid}: pair_manifest {CONDITIONS_COLUMN} differs between arms, {arm_a} {cells[arm_a]} versus {arm_b} {cells[arm_b]}")
    verified = 0
    for arm in filled:
        if arm not in found:
            continue
        verified += 1
        if cells[arm] != found[arm]["sha256"]:
            problems.append(f"pair {pid} arm {arm}: pair_manifest {CONDITIONS_COLUMN} detected {cells[arm]} expected {found[arm]['sha256']}, the sha256 recomputed from the arm's own normalized {base.MANIFEST_FILE}")
    digests = {label: entry["sha256"][:16] for label, entry in found.items()}
    recorded = {arm: cell[:16] for arm, cell in cells.items()}
    print(f"matching_start pair {pid}: manifests normalized={len(found)} keys_differing={len(differences)} conditions_sha256={digests} pair_manifest_cells={recorded} cells_verified={verified}", flush=True)
    return len(found), len(differences), verified, problems


def _scene_flags(pointers: list[dict]) -> list[str]:
    """We flag, without failing, a scene target that resolved to a retired version and one composed from a copy outside its published version that a lock chain ties to it."""
    flags = []
    for pointer in pointers:
        target = str(pointer.get(POINTER_PATH_KEY) or "")
        version = str(pointer.get(POINTER_VERSION_KEY) or "")
        method = pointer.get(POINTER_METHOD_KEY)
        chain = [hop for hop in (pointer.get(POINTER_CHAIN_KEY) or []) if isinstance(hop, dict)]
        route = "lock chain" if method == base.METHOD_LOCK_CHAIN else "legacy scene pointer"
        if pointer.get(POINTER_IS_CURRENT_KEY) is False:
            # README section 12: the base composes a target that resolves to a retired version; we flag it without failing a run the base cannot compose otherwise
            flags.append(f"flag: the {route} resolved {target} to {version} while current is {pointer.get(POINTER_CURRENT_KEY) or 'unknown'}; the run composed a retired asset version (README section 12 known limit)")
        if method == base.METHOD_LOCK_CHAIN and chain and version and not _inside(target, version):
            # change plan section 13: the composed file is a team snapshot copy; its published version is reached only through the lock documents
            rewritten = [hop for hop in chain if hop.get(HOP_SOURCE_SHA_KEY) and hop.get(HOP_SHA_KEY) != hop.get(HOP_SOURCE_SHA_KEY)]
            documents = [hop.get(HOP_DOCUMENT_KEY) for hop in chain]
            flags.append(f"flag: the run composed {target}, a team snapshot copy outside the published version {version}, which it reaches through {len(chain)} lock hop(s) {documents}; {len(rewritten)} of them are rewritten copies whose lock entry sha256 differs from their source_sha256 (README section 12 snapshot provenance)")
        if method == base.METHOD_LOCK_CHAIN and not chain and version and POINTER_BASE_PIN_KEY in pointer and not pointer.get(POINTER_BASE_PIN_KEY):
            # a version read in place is held to its own manifest; without the base's pin nothing fixes which manifest that is
            flags.append(f"flag: the run composed {target} in place from the published version {version}, which the base's published-asset pins do not name; its files are held to that version's own manifest {pointer.get(POINTER_MANIFEST_SHA_KEY) or 'unknown'} only (README section 12 scene provenance)")
    return flags


def _published_pin_problems(manifest: dict, pinned: dict) -> list[str]:
    """We name every published version the identity's base pins that an arm's manifest does not record with the identity's version path, manifest digest and pin document."""
    field = ".".join(base.MANIFEST_FIELDS["published_assets"])
    recorded = base.manifest_field(manifest, "published_assets")
    if not isinstance(recorded, dict):
        return [f"manifest {field} absent; the identity composes {sorted(pinned)} in place from a pinned published version, so the version the arm flew is unknown"]
    entries = recorded.get(PUBLISHED_ENTRIES_KEY) if isinstance(recorded.get(PUBLISHED_ENTRIES_KEY), dict) else {}
    problems = []
    for name, pointer in sorted(pinned.items()):
        entry = entries.get(name)
        version, digest = str(pointer.get(POINTER_VERSION_KEY) or ""), str(pointer.get(POINTER_MANIFEST_SHA_KEY) or "")
        if not isinstance(entry, dict):
            problems.append(f"manifest {field}.{PUBLISHED_ENTRIES_KEY} records no {name!r} (recorded {sorted(entries)}); expected the identity's pin {name} at {version}")
            continue
        detected = (entry.get(PUBLISHED_VERSION_KEY), entry.get(PUBLISHED_MANIFEST_SHA_KEY))
        if detected != (version, digest):
            problems.append(f"manifest {field}.{PUBLISHED_ENTRIES_KEY}.{name} detected version {detected[0]!r} manifest_sha256 {detected[1]!r} expected the identity's {version} {digest}")
        pins = str(pointer.get(POINTER_BASE_PINS_SHA_KEY) or "")
        if pins and recorded.get(PUBLISHED_PINS_SHA_KEY) != pins:
            problems.append(f"manifest {field}.{PUBLISHED_PINS_SHA_KEY} detected {recorded.get(PUBLISHED_PINS_SHA_KEY)!r} expected the base's pin document {pins} the identity recorded for {name}")
    return problems


def _reference_flags(references: list, pointers: list[dict]) -> list[str]:
    """We flag, without failing, each published version other than the scene targets' own that a composed reference resolves to while another version of its deliverable is current, once per version."""
    flagged = {str(pointer.get(POINTER_VERSION_KEY) or "") for pointer in pointers}
    flags = []
    for ref in references:
        found = ref.get(REFERENCE_PROVENANCE_KEY) if isinstance(ref, dict) else None
        if not isinstance(found, dict) or found.get(POINTER_IS_CURRENT_KEY) is not False:
            continue
        version = str(found.get(POINTER_VERSION_KEY) or "")
        if not version or version in flagged:
            continue
        flagged.add(version)
        flags.append(f"flag: the run composed {ref.get('path')} (referenced from {ref.get('from')}), which resolves to {version} while the current version is {found.get(POINTER_CURRENT_KEY) or 'unknown'}; a composed reference other than the scene target, whose version is reported above (README section 12)")
    return flags


def _plan_tree_entries(inputs: AttemptInputs) -> tuple[dict, str | None]:
    """We read the per-file entries of the attempt's plan-time base tree sidecar, the content of the base the plan validated keyed by base-relative path, returning a named problem instead when the sidecar is absent, unreadable or not the plan's tree."""
    path = inputs.root / BASE_TREE_FILE
    planned = (inputs.plan or {}).get("base", {}).get("tree_sha256")
    if not path.is_file():
        return {}, f"{BASE_TREE_FILE} is absent from the attempt root; plan writes it beside plan.json with the per-file sha256 of the base it validated, so the code the arms flew cannot be compared with it"
    try:
        tree = _read_json(path)
    except (OSError, ValueError) as exc:
        return {}, f"{path} is unreadable: {type(exc).__name__}: {exc}; the code the arms flew cannot be compared with the planned base"
    entries = tree.get(base.TREE_ENTRIES_KEY) if isinstance(tree, dict) else None
    if not isinstance(entries, dict) or tree.get("sha256") != planned:
        detected = tree.get("sha256") if isinstance(tree, dict) else type(tree).__name__
        return {}, f"{BASE_TREE_FILE} records tree {detected} with {len(entries) if isinstance(entries, dict) else 'no'} entries, detected against the plan's tree_sha256 {planned}; the sidecar does not describe the base the plan validated"
    return entries, None


def _arm_base_roots(arm: dict, manifest: dict) -> tuple[list[tuple[str, str]], list[str]]:
    """We list the base roots one arm recorded for itself, the one its manifest's --scene-usd default names and the one its launcher.argv.json names, each with where it came from, and a named problem for an argv record that cannot be read."""
    roots, problems = [], []
    recorded = base.manifest_base_root(manifest)
    if recorded:
        roots.append((recorded, f"manifest {'.'.join(base.MANIFEST_FIELDS['arguments_scene_usd'])}"))
    argv = Path(arm["arm_root"]) / arms.ARGV_NAME
    if argv.is_file():
        try:
            doc = _read_json(argv)
        except (OSError, ValueError) as exc:
            doc = None
            problems.append(f"{argv} is unreadable: {type(exc).__name__}: {exc}")
        if isinstance(doc, dict):
            # v1.1 records base_root; v1 launched from the base root, so its cwd names it
            for key in ("base_root", "cwd"):
                if isinstance(doc.get(key), str) and doc[key]:
                    roots.append((doc[key], f"{arms.ARGV_NAME} {key}"))
                    break
    return roots, problems


def _scene_entry_problem(where: str, main_entry: str, main_relative, planned_roots: list[str], source_usd, arm_roots: list, tree_entries: dict, sources) -> tuple[list[str], str]:
    """We compare the scene entry an arm's manifest names with the identity's main entry, as the same path, else relative to the base root each side used, else by suffix only when the arm recorded no root at all, and we compare the arm's own per-file source hashes with the plan's base tree, which an arm flown from another root must pass; we return every named problem and the method used."""
    field = ".".join(base.MANIFEST_FIELDS["scene_source_usd"])
    head = f"{where}: manifest {field} detected {source_usd!r} expected the identity's main scene entry {main_entry}"
    planned = [root for root in planned_roots if root]
    shown_planned = planned[0] if planned else "unrecorded"
    if not isinstance(source_usd, str) or not source_usd:
        return [f"{head}; the manifest names no scene entry"], "missing"
    recorded = [root for root, _label in arm_roots]
    arm_relative, arm_root = base.base_relative(source_usd, recorded)
    how = next((label for root, label in arm_roots if root == arm_root), "")
    same_root = arm_root is not None and any(_same_path(arm_root, root) for root in planned)
    if _same_path(main_entry, source_usd):
        method = "same_path"
    elif main_relative is None:
        return [f"{head}; the identity's entry lies outside its base root {shown_planned}, so only the absolute paths compare and they differ"], "absolute"
    elif arm_relative is not None:
        method = "base_relative"
        if arm_relative != main_relative:
            return [f"{head}; base-relative {arm_relative!r} under the arm's base root {arm_root} ({how}) against {main_relative!r} under the identity's base root {shown_planned}"], method
    elif recorded:
        return [f"{head}; the path lies under none of the base roots the arm recorded {[f'{root} ({label})' for root, label in arm_roots]}, so it is not compared by suffix"], "unrooted"
    else:
        method = "suffix"
        if not base.path_suffix_matches(source_usd, main_relative):
            return [f"{head}; the arm recorded no base root and the path does not end in the identity's base-relative {main_relative!r} under {shown_planned}"], method
    flown_from = f"{arm_root} ({how})" if arm_root else "an unrecorded base root"
    if isinstance(sources, dict) and sources:
        if not tree_entries:
            # the absent or foreign tree is named once at the check level
            return [], method
        differing = sorted(relative for relative, sha in sources.items() if tree_entries.get(relative) != sha)
        if differing:
            return [f"{head}; the arm flew from {flown_from} and its manifest {base.MANIFEST_SOURCES_KEY} lists {len(differing)} of {len(sources)} files whose sha256 differs from the plan's {BASE_TREE_FILE} of {shown_planned}: {differing[:8]}"], f"{method}+content"
        return [], f"{method}+content"
    if same_root or (method == "same_path" and arm_root is None):
        return [], method
    return [f"{head}; the arm flew from {flown_from}, not the planned {shown_planned}, and its manifest records no {base.MANIFEST_SOURCES_KEY}, so nothing shows it flew the planned code"], method


def _same_path(expected: str, detected) -> bool:
    """We say whether a path a run recorded names the same file as the expected one, as written or once symlinks are resolved."""
    if not expected or not isinstance(detected, str) or not detected:
        return False
    return expected == detected or os.path.realpath(expected) == os.path.realpath(detected)


def _inside(path: str, root: str) -> bool:
    """We say whether PATH lies at or under ROOT once symlinks are resolved."""
    if not path or not root:
        return False
    resolved, top = Path(os.path.realpath(path)), Path(os.path.realpath(root))
    return resolved == top or top in resolved.parents


def _shown(value) -> str:
    """We render one normalized manifest value for a problem line, naming an absent key as absent."""
    if value is ABSENT:
        return ABSENT_TEXT
    try:
        return json.dumps(value, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _missing_inputs(inputs: AttemptInputs, plan: bool, tables: tuple = (), non_empty: tuple = ()) -> list[str]:
    """We list the input files a check needs that are absent, counting a required table with zero rows as absent."""
    missing = []
    if plan and inputs.plan is None:
        missing.append(inputs.plan_path.as_posix())
    for table in tables:
        rows = inputs.table(table)
        if rows is None:
            missing.append(inputs.table_path(table).as_posix())
        elif table in non_empty and not rows:
            missing.append(f"{inputs.table_path(table).as_posix()} (0 rows)")
    return missing


def _table_evidence(inputs: AttemptInputs, *tables: str) -> list[str]:
    """We list the export tables among TABLES that exist on disk."""
    return [inputs.table_path(table).as_posix() for table in tables if inputs.table_path(table).is_file()]


def _not_run(name: str, missing: list[str], evidence: list[str]) -> dict:
    """We build a not_run result naming every missing input."""
    return _result(name, STATUS_NOT_RUN, f"inputs missing ({len(missing)}): {', '.join(missing)}", evidence)


def public_path_tokens(inputs: AttemptInputs) -> list[tuple[str, str]]:
    """We list the (absolute root, token) pairs the published report replaces, longest first: every root cli.public_path_tokens replaces for identity.json, then the planned base root as written and resolved."""
    # cli imports this module at its call sites, so we import cli at ours and never at module load
    from r2p_harness import cli
    roots = list(cli.public_path_tokens(inputs.identity_document()))
    # a Factory root R2P_FACTORY_ROOT points into the member's home or scratch is covered by the HOME and SCRATCH tokens, and a team Factory root stays as written
    named = [(inputs.plan["base"]["root"] if inputs.plan is not None else None, BASE_ROOT_TOKEN)]
    for root, token in named:
        if isinstance(root, str) and root.startswith("/"):
            roots += [(Path(root).as_posix(), token), (Path(os.path.realpath(root)).as_posix(), token)]
    return sorted(set(roots), key=lambda item: (-len(item[0]), item))


def public_text(text: str, root, tokens=()) -> str:
    """We make every path in TEXT under the attempt ROOT relative to it and replace every remaining token root with ${TOKEN}."""
    prefix = Path(root).as_posix()
    text = str(text).replace(prefix + "/", "").replace(prefix, ".")
    for path, token in tokens:
        text = text.replace(path, f"${{{token}}}")
    return text


def public_result(result: dict, root: Path, tokens=()) -> dict:
    """We render one check result for the published report: every evidence path and every path in details becomes relative to the attempt ROOT, and a path outside it under a token root names that token instead of the private tree."""
    prefix = Path(root).as_posix()
    evidence = []
    for item in result["evidence"]:
        text = str(item)
        evidence.append(text[len(prefix) + 1:] if text.startswith(prefix + "/") else ("." if text == prefix else public_text(text, root, tokens)))
    details = public_text(result["details"], root, tokens)
    return {**result, "details": details, "evidence": sorted(set(evidence))}


def _result(name: str, status: str, details: str, evidence: list[str]) -> dict:
    """We build one check result in the shape README section 7 gives validation_report.json."""
    if name not in CHECK_NAMES:
        raise ValueError(f"unknown check name {name!r}; known {list(CHECK_NAMES)}")
    if status not in (STATUS_PASS, STATUS_FAIL, STATUS_NOT_APPLICABLE, STATUS_NOT_RUN):
        raise ValueError(f"check {name}: status {status!r} is not one of pass, fail, not_applicable, not_run")
    return {"name": name, "status": status, "details": details, "evidence": sorted(set(evidence))}


def _read_json(path: Path):
    """We load one JSON file and refuse unreadable JSON with the path named."""
    with open(path, encoding="utf-8") as fh:
        try:
            return json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
