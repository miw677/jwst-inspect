"""We evaluate the nine acceptance checks of README section 8 against the real outputs under an attempt root and write the validation report."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

from tqdm import tqdm  # progress over the step and frame rows every check reads

from r2p_harness import arms, divergence, export, pairs, records, schema, streams

# README section 8, in order; every report carries all nine names
CHECK_NAMES = (
    "matching_start", "modes_distinguishable", "divergence_trace", "null_control", "truth_firewall",
    "clean_headless_export", "frame_pairing", "schema_valid", "inputs_pinned",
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
RUN_RECEIPT_FILE = "run_receipt.json"
REPORT_FILE = "validation_report.json"
TABLE_SUFFIX = ".csv"
# launcher and accounting field names verified in the fact reports (agent4.md section 5 for sacct, agent0.md section 3.4 for frame.json)
TRUE_STATE_KEY = "true_state"
SACCT_STATE_COLUMN = "State"
SACCT_ID_COLUMN = "JobID"
SACCT_COMPLETED = "COMPLETED"
FREEZE_PASSED = "passed"
TRUE_TEXT = "true"
FALSE_TEXT = "false"
NULL_MODE = "closed_loop_null"
REPLAY_MODE = "replay"
TRUTH_FIREWALL_NOTE = "declared oracle track: state-only policy"
# identity.json keys written by identity.input_identity and identity.resolve_scene_pointer for the legacy scene pointer
SCENE_VERSION_KEY = "scene_resolved_version_path"
SCENE_POINTERS_KEY = "pointers"
POINTER_VERSION_KEY = "version_path"
POINTER_CURRENT_KEY = "current_version_path"
POINTER_IS_CURRENT_KEY = "resolved_is_current"
# agent3.md (determinism) sections 2.1 and 4.2 verified: telemetry rows start at step 1 and episode k runs with launcher seed plus k minus 1
FIRST_TELEMETRY_STEP = 1
FIRST_EPISODE_ID = 1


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
        self._receipts: dict[tuple[str, str], dict | None] = {}

    def table_path(self, name: str) -> Path:
        """We name the export file of TABLE in the layout of README section 4."""
        return self.exports / f"{name}{TABLE_SUFFIX}"

    def table(self, name: str):
        """We read one export table once, returning None when its file is absent."""
        if name not in self._tables:
            path = self.table_path(name)
            self._tables[name] = records.read_csv_rows(path) if path.is_file() else None
        return self._tables[name]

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

    def telemetry_path(self, arm: dict) -> Path:
        """We name the launcher telemetry of one arm in the harness layout pairs/<pair_id>/<arm>/run/<run_id>/metrics."""
        return Path(arm["arm_root"]) / arms.RUN_DIR / arm["run_id"] / arms.METRICS_DIR / records.TELEMETRY_FILE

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
        for base in (self.root, Path(arm["arm_root"])):
            resolved = base / candidate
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
    evaluators = {
        "matching_start": check_matching_start,
        "modes_distinguishable": check_modes_distinguishable,
        "divergence_trace": check_divergence_trace,
        "null_control": check_null_control,
        "truth_firewall": check_truth_firewall,
        "clean_headless_export": check_clean_headless_export,
        "frame_pairing": check_frame_pairing,
        "schema_valid": check_schema_valid,
        "inputs_pinned": check_inputs_pinned,
    }
    checks = []
    for name in CHECK_NAMES:
        print(f"run_checks check name={name} start", flush=True)
        result = public_result(evaluators[name](inputs), inputs.root)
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
    """We require both arms of every pair to share the step 0 true_state of their first frame, the first telemetry row, the plan seeds and the abort schedule digest."""
    name = "matching_start"
    missing = _missing_inputs(inputs, plan=True, tables=("step_records", "frame_records", "seed_records"), non_empty=("step_records", "frame_records", "seed_records"))
    if missing:
        return _not_run(name, missing, _table_evidence(inputs, "step_records", "frame_records", "seed_records"))
    plan = inputs.plan
    settings = plan["settings"]
    step_rows = inputs.table("step_records")
    frame_rows = inputs.table("frame_records")
    seed_rows = {(row["pair_id"], row["stream"]): row for row in inputs.table("seed_records")}
    evidence = _table_evidence(inputs, "step_records", "frame_records", "seed_records") + [inputs.plan_path.as_posix()]
    problems: list[str] = []
    arms_compared = 0
    print(f"{name} start pairs={len(plan['pairs'])} mode={plan['mode']} step_rows={len(step_rows)} frame_rows={len(frame_rows)} seed_rows={len(seed_rows)} first_step={FIRST_TELEMETRY_STEP}", flush=True)
    first_rows: dict[tuple[str, str], dict[int, dict]] = {}
    for row in tqdm(step_rows, desc=f"{name} step rows", unit="row"):
        if row["mode"] == plan["mode"] and int(row["step"]) == FIRST_TELEMETRY_STEP and row["arm"] in pairs.ARMS:
            first_rows.setdefault((row["pair_id"], row["arm"]), {})[int(row["episode_id"])] = row
    print(f"{name} first telemetry rows found for {len(first_rows)} (pair, arm) groups", flush=True)
    for pair in tqdm(plan["pairs"], desc=f"{name} pairs", unit="pair"):
        pid = pair["pair_id"]
        for expected in streams.seed_records(plan["project_seed"], pid, settings["abort_every"], settings["abort_trigger_step"]):
            row = seed_rows.get((pid, expected["stream"]))
            if row is None:
                problems.append(f"pair {pid}: seed_records.csv lacks stream {expected['stream']}")
                continue
            differing = [c for c in streams.SEED_RECORD_COLUMNS if str(row[c]) != str(expected[c])]
            if differing:
                problems.append(f"pair {pid} stream {expected['stream']}: seed record differs in {differing}; detected {[row[c] for c in differing]} expected {[str(expected[c]) for c in differing]}")
        by_arm = {arm: first_rows.get((pid, arm), {}) for arm in pairs.ARMS}
        for arm in pairs.ARMS:
            if not by_arm[arm]:
                problems.append(f"pair {pid} arm {arm}: no {plan['mode']} row at step {FIRST_TELEMETRY_STEP} in step_records.csv")
            for episode_id, row in sorted(by_arm[arm].items()):
                expected_seed = int(pair["launcher_seed"]) + episode_id - FIRST_EPISODE_ID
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
                differing = [c for c in row_a if c != "arm" and c in row_b and row_a[c] != row_b[c]]
                if differing:
                    problems.append(f"pair {pid} episode {episode_id}: telemetry row {FIRST_TELEMETRY_STEP} differs in columns {differing}")
        problems.extend(_compare_first_frames(inputs, pair, frame_rows, evidence))
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"pairs={len(plan['pairs'])} arms_compared={arms_compared} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def check_modes_distinguishable(inputs: AttemptInputs) -> dict:
    """We require closed_loop_null step rows for every step of every arm and replay step rows at exactly the captured steps its replay frame rows name, with the mode column separating them."""
    name = "modes_distinguishable"
    missing = _missing_inputs(inputs, plan=True, tables=("step_records", "frame_records"), non_empty=("step_records",))
    evidence = _table_evidence(inputs, "step_records", "frame_records")
    if missing:
        return _not_run(name, missing, evidence)
    plan = inputs.plan
    settings = plan["settings"]
    capture_every = int(settings["capture_every"])
    max_steps = int(settings["max_steps"])
    episodes = int(settings["episodes"])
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
        elif mode == NULL_MODE:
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
        problems.append(f"{NULL_MODE} step rows cover {len(null_groups)} (pair, arm, episode) groups, expected {expected_groups} ({len(plan['pairs'])} pairs x {len(pairs.ARMS)} arms x {episodes} episodes)")
    expected_steps = set(range(FIRST_TELEMETRY_STEP, max_steps + 1))
    for key, steps in sorted(null_groups.items()):
        if steps != expected_steps:
            absent = sorted(expected_steps - steps)
            extra = sorted(steps - expected_steps)
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {NULL_MODE} steps detected {len(steps)} (min {min(steps)} max {max(steps)}) expected {len(expected_steps)} steps {FIRST_TELEMETRY_STEP}..{max_steps}; missing {len(absent)} first {absent[0] if absent else None}; extra {len(extra)} first {extra[0] if extra else None}")
    for key, steps in sorted(replay_steps.items()):
        off_cadence = sorted(s for s in steps if s % capture_every != 0)
        if off_cadence:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {len(off_cadence)} {REPLAY_MODE} step rows off the capture cadence {capture_every}, first {off_cadence[0]}")
        outside = sorted(steps - null_groups.get(key, set()))
        if outside:
            problems.append(f"pair {key[0]} arm {key[1]} episode {key[2]}: {len(outside)} {REPLAY_MODE} steps have no {NULL_MODE} row, first {outside[0]}")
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
    if NULL_MODE not in modes_seen:
        problems.append(f"{NULL_MODE} rows detected 0 across step_records.csv and frame_records.csv")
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
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"rows={len(rows)} plan_pairs={len(plan_pairs)} detected={detected_count} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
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
    """We require the two arms of every closed_loop_null pair to hash to the same telemetry data rows and to report no divergence at the configured tolerance."""
    name = "null_control"
    tolerance = divergence.divergence_tolerance()
    missing = _missing_inputs(inputs, plan=True, tables=("divergence",))
    evidence = _table_evidence(inputs, "divergence")
    if missing:
        return _not_run(name, missing, evidence)
    plan = inputs.plan
    if plan["mode"] != NULL_MODE:
        return _result(name, STATUS_NOT_APPLICABLE, f"plan mode {plan['mode']!r} is not {NULL_MODE!r}; the null control applies to identically configured arms only", evidence)
    arm_a, arm_b = pairs.ARMS
    telemetry: dict[tuple[str, str], Path] = {}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            path = inputs.telemetry_path(arm)
            if path.is_file():
                telemetry[(pair["pair_id"], arm["arm"])] = path
            else:
                missing.append(path.as_posix())
    if missing:
        return _not_run(name, missing, evidence)
    rows = {(row["pair_id"], row["arm_a"], row["arm_b"]): row for row in inputs.table("divergence")}
    problems: list[str] = []
    print(f"{name} start pairs={len(plan['pairs'])} tolerance={tolerance} ({divergence.TOLERANCE_KNOB}) divergence_rows={len(rows)} telemetry_files={len(telemetry)}", flush=True)
    for pair in tqdm(plan["pairs"], desc=f"{name} pairs", unit="pair"):
        pid = pair["pair_id"]
        path_a, path_b = telemetry[(pid, arm_a)], telemetry[(pid, arm_b)]
        evidence.extend([path_a.as_posix(), path_b.as_posix()])
        sha_a, sha_b = divergence.telemetry_data_sha256(path_a), divergence.telemetry_data_sha256(path_b)
        if sha_a != sha_b:
            problems.append(f"pair {pid}: telemetry data sha256 differ, {arm_a} {sha_a} versus {arm_b} {sha_b}")
        row = rows.get((pid, arm_a, arm_b))
        if row is None:
            problems.append(f"pair {pid}: divergence.csv has no row for arms {arm_a}/{arm_b}; keys present {sorted(rows)}")
            continue
        if row["mode"] != NULL_MODE:
            problems.append(f"pair {pid}: divergence row mode {row['mode']!r} expected {NULL_MODE!r}")
        if row["telemetry_sha256_a"] != sha_a or row["telemetry_sha256_b"] != sha_b:
            problems.append(f"pair {pid}: divergence row records sha256 {row['telemetry_sha256_a']}/{row['telemetry_sha256_b']} but the telemetry files hash to {sha_a}/{sha_b}")
        if float(row["tolerance"]) != tolerance:
            problems.append(f"pair {pid}: divergence row tolerance detected {row['tolerance']} configured {divergence.TOLERANCE_KNOB} {tolerance}")
        if row["divergence_detected"] != FALSE_TEXT:
            problems.append(f"pair {pid}: divergence_detected {row['divergence_detected']} at step {row['first_divergence_step']} in columns {row['differing_columns_at_first']!r} (max_abs_diff {row['max_abs_diff_overall']}, tolerance {row['tolerance']})")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"pairs={len(plan['pairs'])} tolerance={tolerance} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def check_truth_firewall(inputs: AttemptInputs) -> dict:
    """We mark the truth firewall not applicable for a state-only policy and not run for a policy that consumes images."""
    name = "truth_firewall"
    if inputs.plan is None:
        return _not_run(name, [inputs.plan_path.as_posix()], [])
    policy = inputs.plan["policy"]
    evidence = [inputs.plan_path.as_posix()]
    if policy["consumes_images"] is False:
        return _result(name, STATUS_NOT_APPLICABLE, f"{TRUTH_FIREWALL_NOTE} ({policy['policy_id']}, {policy['policy_kind']})", evidence)
    return _result(name, STATUS_NOT_RUN, f"policy {policy['policy_id']} declares consumes_images={policy['consumes_images']!r}; version one has no perception-action firewall check", evidence)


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
    summary = f"arms={len(receipts)} receipts={len(evidence)} accepted={accepted}"
    if not sacct_path.is_file():
        # README section 8: the accounting rows are an input of this check, so without them an accepted set of arms is provisional, not passed
        if problems:
            details = f"{summary} sacct={sacct_path} absent; {len(problems)} receipt problems decide the verdict before accounting: " + "; ".join(problems)
            return _result(name, STATUS_FAIL, details, evidence)
        details = f"inputs missing (1): {sacct_path}; {summary}; the job and step states are unknown until the receipt step writes the accounting, so the verdict is provisional"
        return _result(name, STATUS_NOT_RUN, details, evidence)
    rows = _read_json(sacct_path)
    if not isinstance(rows, list):
        raise ValueError(f"{sacct_path} must hold a list of sacct rows, detected {type(rows).__name__}")
    evidence.append(sacct_path.as_posix())
    problems.extend(sacct_problems(rows))
    states = sorted({str(row.get(SACCT_STATE_COLUMN, "")) for row in rows})
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"{summary} sacct_rows={len(rows)} states={states} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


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


def check_schema_valid(inputs: AttemptInputs) -> dict:
    """We run schema.validate_table over every export table and schema.validate_document over the plan and the run receipt."""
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
    print(f"{name} start tables={len(tables)} documents=2 plan={inputs.plan_path} run_receipt={receipt_path}", flush=True)
    for table in tqdm(tables, desc=f"{name} tables", unit="table"):
        try:
            schema.validate_table(table, inputs.table(table))
            validated += 1
        except ValueError as exc:
            problems.append(f"table {table}: {exc}")
    for document, obj in (("plan", inputs.plan), ("run_receipt", _read_json(receipt_path))):
        try:
            schema.validate_document(document, obj)
            validated += 1
        except ValueError as exc:
            problems.append(f"document {document}: {exc}")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"tables={len(tables)} documents=2 validated={validated} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "")
    return _result(name, status, details, evidence)


def check_inputs_pinned(inputs: AttemptInputs) -> dict:
    """We require every pinned identity record to match its expected hash and the scene pointer to have resolved to a published version path, flagging a version that is not the current one."""
    name = "inputs_pinned"
    missing = _missing_inputs(inputs, plan=False, tables=("identity_records",))
    evidence = _table_evidence(inputs, "identity_records")
    if missing:
        return _not_run(name, missing, evidence)
    rows = inputs.table("identity_records")
    problems: list[str] = []
    pinned = [row for row in rows if row["expected_sha256"]]
    print(f"{name} start rows={len(rows)} pinned={len(pinned)} identity={inputs.identity_path()} present={inputs.identity_path().is_file()}", flush=True)
    if not pinned:
        problems.append("identity_records.csv has 0 rows with an expected_sha256; the base code pins the inspector spec, the Factory source and the Group 2 schema (README section 6)")
    for row in tqdm(rows, desc=f"{name} rows", unit="row"):
        if row["expected_sha256"] and row["matches_expected"] != TRUE_TEXT:
            problems.append(f"{row['name']}: {row['path']} sha256 detected {row['sha256'] or 'missing'} expected {row['expected_sha256']} (matches_expected {row['matches_expected']!r}, source {row['source']})")
        if not row["sha256"]:
            problems.append(f"{row['name']}: no sha256 recorded for {row['path']} (source {row['source']})")
    version, source = _scene_version(inputs)
    if source is None:
        missing = [inputs.identity_path().as_posix(), inputs.table_path("pair_manifest").as_posix()]
        return _not_run(name, missing, evidence)
    evidence.append(source)
    if not version:
        problems.append(f"{SCENE_VERSION_KEY} is empty in {source}; the legacy scene pointer did not resolve to a published version")
    elif not Path(version).is_dir():
        problems.append(f"{SCENE_VERSION_KEY} {version} from {source} is not a directory on this workstation")
    pointer = _scene_pointer(inputs, version)
    is_current = pointer.get(POINTER_IS_CURRENT_KEY, "") if pointer else ""
    current = pointer.get(POINTER_CURRENT_KEY, "") if pointer else ""
    current_text = "unknown" if is_current == "" else (TRUE_TEXT if is_current is True else FALSE_TEXT)
    flags = []
    if is_current is False:
        # README section 12: the base code composes the target through a legacy pointer that resolves to a retired version; we flag it here without failing a run the base code cannot compose otherwise
        flags.append(f"flag: the legacy scene pointer resolved to {version} while current is {current or 'unknown'}; the run composed a retired asset version (README section 12 known limit)")
    status = STATUS_FAIL if problems else STATUS_PASS
    details = f"rows={len(rows)} pinned={len(pinned)} matching={sum(1 for row in pinned if row['matches_expected'] == TRUE_TEXT)} scene_version={version or 'none'} scene_is_current={current_text} current_version={current or 'none'} problems={len(problems)}" + (": " + "; ".join(problems) if problems else "") + ("; " + "; ".join(flags) if flags else "")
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


def _scene_version(inputs: AttemptInputs) -> tuple[str, str | None]:
    """We read the resolved scene version path from identity.json, falling back to the pair manifest, and return the value with its source path or None when neither exists."""
    identity_path = inputs.identity_path()
    if identity_path.is_file():
        found = _find_key(_read_json(identity_path), SCENE_VERSION_KEY)
        return ("" if found is None else str(found)), identity_path.as_posix()
    manifest_rows = inputs.table("pair_manifest")
    if manifest_rows is not None:
        values = sorted({row[SCENE_VERSION_KEY] for row in manifest_rows})
        value = values[0] if len(values) == 1 else ""
        if len(values) > 1:
            print(f"inputs_pinned notice: pair_manifest.csv names {len(values)} distinct {SCENE_VERSION_KEY} values {values}; treating the column as unresolved", flush=True)
        return value, inputs.table_path("pair_manifest").as_posix()
    return "", None


def _scene_pointer(inputs: AttemptInputs, version: str) -> dict:
    """We return the resolve_scene_pointer record of identity.json whose version_path is VERSION, the first pointer when none matches, or an empty dict without identity.json."""
    identity_path = inputs.identity_path()
    if not identity_path.is_file():
        return {}
    pointers = _find_key(_read_json(identity_path), SCENE_POINTERS_KEY)
    if not isinstance(pointers, list):
        print(f"inputs_pinned notice: {identity_path} carries no {SCENE_POINTERS_KEY} list, so the current-version flag is unknown", flush=True)
        return {}
    candidates = [p for p in pointers if isinstance(p, dict)]
    for pointer in candidates:
        if version and str(pointer.get(POINTER_VERSION_KEY, "")) == version:
            return pointer
    return candidates[0] if candidates else {}


def _find_key(obj, key: str):
    """We return the first non-empty value stored under KEY anywhere in a nested JSON object, or None."""
    if isinstance(obj, dict):
        if key in obj and obj[key] not in (None, ""):
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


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


def public_result(result: dict, root: Path) -> dict:
    """We render one check result for the published report: every evidence path and every path in details becomes relative to the attempt ROOT, and paths outside it stay as they are."""
    prefix = Path(root).as_posix()
    evidence = []
    for item in result["evidence"]:
        text = str(item)
        evidence.append(text[len(prefix) + 1:] if text.startswith(prefix + "/") else ("." if text == prefix else text))
    details = str(result["details"]).replace(prefix + "/", "").replace(prefix, ".")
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
