#!/usr/bin/env python3
"""W10: one canonical state graph behind every experiment, acceptance row and report.

Four things move here. The state values that were computed twice, once inside an experiment decision and once
inside a state row, are computed once and read by both, and each state row now carries the value the release
gate requires of it and who decides it, so the required-state list is derived from the rows instead of living
in a second hand-written string that can drift away from them. Every experiment names the states it stands on
and its decision is computed from them, with an assertion that no experiment advances on a state the gate
scores as failing. Retired vocabulary and cross-document disagreement become measured failures through a
linter that reads the documents this run actually wrote. And each step records whether it was measured in this
attempt or restored from a checkpoint, on the artifact rows and figure sidecars as well as in the results
object, so a resumed run cannot present restored work as freshly measured.
"""


# --------------------------------------------------------------------------- 1. measured or restored
PROVENANCE_CELL = '''
# Measured or restored, recorded per step. A resumed run mixes work this attempt performed with work an earlier
# attempt performed under the same parameter hash, and until now nothing on the artifact rows or the figure
# sidecars said which was which: a reader of a resumed run's manifest could not tell a freshly measured frame
# time from one restored out of a pickle, and the elapsed totals silently mixed the two. The attempt counter
# and the per-step origin below are stamped onto every registry row and every figure sidecar from here on, and
# the results object carries the split, so the provenance question has an answer in the artifacts.
RUN_ATTEMPT_PATH = DIR_CKPT / "attempts.json"
_attempt_log = json.loads(RUN_ATTEMPT_PATH.read_text()) if RUN_ATTEMPT_PATH.exists() else []
_attempt_log.append({"attempt": len(_attempt_log) + 1, "started_utc": RUN_STARTED_UTC, "param_hash": STEP_CKPT_HASH, "host": socket.gethostname(), "pid": os.getpid()})
RUN_ATTEMPT = len(_attempt_log)
atomic_write_text(RUN_ATTEMPT_PATH, json.dumps(_attempt_log, indent=2), register=False)

def provenance_split():
    """The measured-versus-restored split over every step that has reported so far, for reports and sidecars."""
    restored = sorted(name for name, origin in STEP_ORIGIN.items() if origin == "restored")
    measured = sorted(name for name, origin in STEP_ORIGIN.items() if origin == "measured")
    measured_s = round(sum(r["elapsed_s"] for r in STEP_TIMES if r.get("origin") == "measured"), 1)
    restored_s = round(sum(r["elapsed_s"] for r in STEP_TIMES if r.get("origin") == "restored"), 1)
    return {"attempt": RUN_ATTEMPT, "attempts": _attempt_log, "measured_steps": measured, "restored_steps": restored,
            "measured_elapsed_s": measured_s, "restored_elapsed_s": restored_s,
            "note": "restored steps contributed no compute to this attempt; their elapsed values are the bookkeeping cost of reading a checkpoint, not the cost of the work"}

print(f"provenance layer ready: this is attempt {RUN_ATTEMPT} on run {RUN_ID}" + (f", earlier attempts started {', '.join(a['started_utc'] for a in _attempt_log[:-1])}" if RUN_ATTEMPT > 1 else " with no earlier attempt") + "; every registry row and figure sidecar from here carries the attempt number and the origin of the step that wrote it")
'''.strip()


def _provenance(nb):
    """Attempt counter, per-step origin, and the provenance stamp on registry rows and figure sidecars."""
    nb.sub(
        '''def record_artifact(path, producer=None, sources=(), note=""):
    """Register one written artifact with provenance (producer step, source hashes, parameter hash, created timestamp) and append it to the registry file."""''',
        '''def record_artifact(path, producer=None, sources=(), note=""):
    """Register one written artifact with provenance (producer step, source hashes, parameter hash, created timestamp, and the attempt and step that wrote it) and append it to the registry file.

    The origin field is always "measured": a row is written when bytes are written, and a step restored from a
    checkpoint writes none. Rows an earlier attempt wrote keep that attempt's number when the registry is
    reloaded on resume, so a resumed run's registry says which files this attempt produced and which it
    inherited, which bare existence and even a matching hash cannot say."""''')
    nb.sub(
        '''        "created_utc": utc_now(), "sources": [{"path": str(s), "sha256": sha256_cached(s)} for s in sources], "note": note,
    }''',
        '''        "created_utc": utc_now(), "sources": [{"path": str(s), "sha256": sha256_cached(s)} for s in sources], "note": note,
        "attempt": globals().get("RUN_ATTEMPT", 1), "step": globals().get("CURRENT_STEP"), "origin": "measured",
    }''')
    nb.sub(
        '''    sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": FIG_DPI, "seed": GLOBAL_SEED, "parameter_hash": STABLE_CONFIG_HASH}''',
        '''    sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": FIG_DPI, "seed": GLOBAL_SEED, "parameter_hash": STABLE_CONFIG_HASH,
               "provenance": {"attempt": globals().get("RUN_ATTEMPT", 1), "step": globals().get("CURRENT_STEP"), "origin": "measured",
                              "restored_steps": sorted(name for name, origin in globals().get("STEP_ORIGIN", {}).items() if origin == "restored")}}''')
    # The keyword is this function's own, because the restore path reports a step by calling step_done with it, and
    # the origin map is initialised beside the progress bar rather than in the resume layer three cells later: the
    # first step reports before that layer exists.
    nb.sub(
        '''    STEP_TIMES.append({"step": name''',
        '''    STEP_ORIGIN[name] = "restored" if metrics.get("resumed_from_checkpoint") else "measured"
    STEP_TIMES.append({"step": name, "origin": STEP_ORIGIN[name]''')
    nb.sub(
        '''STEP_TIMES = []
_LAST_STEP_T = time.time()''',
        '''STEP_TIMES = []
_LAST_STEP_T = time.time()
# Where a step's numbers came from, measured here or restored from a checkpoint, and which step is running. Both are
# stamped onto every registry row and figure sidecar, so they are initialised beside the bar that reports them
# rather than in the resume layer that consumes them; the first step reports before that layer exists.
STEP_ORIGIN = {}
CURRENT_STEP = None''')
    nb.sub(
        '''    exec(compile(cell, f"<step {name}>", "exec"), get_ipython().user_ns)
    if role in ("last", "only"):
        step_ckpt_commit(name)''',
        '''    global CURRENT_STEP
    CURRENT_STEP, _outer_step = name, CURRENT_STEP
    try:
        exec(compile(cell, f"<step {name}>", "exec"), get_ipython().user_ns)
    finally:
        CURRENT_STEP = _outer_step
    if role in ("last", "only"):
        step_ckpt_commit(name)''')
    nb.insert_after('print(f"step checkpoint layer ready at {DIR_CKPT}', [("code", PROVENANCE_CELL)])


# --------------------------------------------------------------------------- 2. one acceptance id per row
def _ids(nb):
    """One id per acceptance row, and one vocabulary for tiers and statuses, both asserted."""
    nb.sub('''{"id": "W2-B", "tier": "evidence_only", "criterion": f"every table, CSV parse''',
           '''{"id": "W2-N", "tier": "evidence_only", "criterion": f"every table, CSV parse''')
    nb.sub('''acceptance_df = dframe("acceptance", acceptance_rows)
acceptance_csv = DIR_REPORTS / "acceptance_week1_2.csv"''',
           '''# The id is the join key between these rows, the checklist, the state graph, and every report, so a collision
# is a silent overwrite in each of them: the backend-dispatch row and the contract-rule row both read W2-B for
# one revision and the checklist rendered two entries under one id without complaint. The tier and status
# vocabularies are closed here too, because a status this cell invents and the checklist does not know is a
# KeyError three cells later at best and a row that quietly scores as neither pass nor fail at worst.
_dupe_ids = sorted({r["id"] for r in acceptance_rows if sum(1 for x in acceptance_rows if x["id"] == r["id"]) > 1})
assert not _dupe_ids, f"acceptance row ids must be unique; duplicated: {_dupe_ids}"
assert all(r["tier"] in ACCEPTANCE_TIERS for r in acceptance_rows), f"unknown acceptance tier(s): {sorted({r['tier'] for r in acceptance_rows} - set(ACCEPTANCE_TIERS))}"
assert all(r["status"] in ACCEPTANCE_STATUSES for r in acceptance_rows), f"unknown acceptance status(es): {sorted({r['status'] for r in acceptance_rows} - set(ACCEPTANCE_STATUSES))}"
assert all(set(r) >= {"id", "tier", "criterion", "plan_ref", "evidence", "measured", "status", "owner"} for r in acceptance_rows), \\
    "every acceptance row needs the full schema: " + "; ".join(f"{r['id']} missing {sorted({'id', 'tier', 'criterion', 'plan_ref', 'evidence', 'measured', 'status', 'owner'} - set(r))}" for r in acceptance_rows if not set(r) >= {"id", "tier", "criterion", "plan_ref", "evidence", "measured", "status", "owner"})
acceptance_df = dframe("acceptance", acceptance_rows)
acceptance_csv = DIR_REPORTS / "acceptance_week1_2.csv"''')
    # The closed vocabularies live with the other governance constants.
    nb.sub(
        '''# The release gate's required states, named once.''',
        '''# Closed vocabularies for the acceptance rows. A tier outside this pair cannot be scored by the release gate, and a status outside this set breaks the checklist renderer, so both are asserted where the rows are built.
ACCEPTANCE_TIERS = ("release", "evidence_only")
ACCEPTANCE_STATUSES = ("pass", "fail", "pending", "deferred", "expected_gap")

# The release gate's required states, named once.''')
    # The checklist renderer must know every status in that vocabulary.
    nb.sub(
        '''mark = {"pass": "x", "fail": " ", "pending": " ", "deferred": " "}''',
        '''# One mark per status in ACCEPTANCE_STATUSES, checked rather than assumed: an expected_gap row (a real gap
# this phase owns and names) used to raise a KeyError here the moment one was added, which is a renderer that
# fails on the honest case.
mark = {"pass": "x", "fail": " ", "pending": " ", "deferred": " ", "expected_gap": "~"}
assert set(mark) == set(ACCEPTANCE_STATUSES), f"the checklist renderer has no mark for {sorted(set(ACCEPTANCE_STATUSES) - set(mark))}"''')


# --------------------------------------------------------------------------- 3. experiments from the states
EXPERIMENT_HEAD = '''
# Assemble the experiment loop record for the four Phase 1 experiments and decide each one from the states it
# stands on. The decision used to be a boolean expression written beside the bar, over the same variables the
# state vector reads two sections later but through a second copy of the logic; the copies agreed only because
# nobody had yet edited one of them. The state values are computed once here, where every measurement that
# feeds them exists, and section 11.3 builds the canonical state graph from this same mapping, so an experiment
# and the release gate cannot read different values for one state.
TEL.set_phase("10 experiment loop")
scene_hard_fails = contract_hard_fails
mean_wall_s = float(baseline_df["wall_s"].mean())
max_wall_s = float(baseline_df["wall_s"].max())
regen_identical = int(compare_df["byte_identical"].sum())

MEASURED_STATE_VALUES = {
    "g1_01_conversion": "g1_01_conversion_pass" if (texture_release_state == "texture_dependencies_pass" and authored_stage_resolves and regen_identical == len(compare_df)) else ("g1_01_conversion_deferred_test_mode" if TEX_LIMIT > 0 else "g1_01_conversion_fail"),
    "conversion_fidelity": "conversion_fidelity_pass" if (convert_required_done == len(convert_required) and pixel_ok == pixel_total and regen_identical == len(compare_df)) else ("conversion_fidelity_deferred_test_mode" if TEX_LIMIT > 0 else "conversion_fidelity_fail"),
    "authored_material_integration": "authored_material_integration_pass" if authored_stage_resolves else "authored_material_integration_fail",
    "contract_rules": contract_rules_state,
    "asset_validator": asset_validator_state,
    "image_quality": "image_quality_pass" if (baseline_gates_ok and material_render_ok and safety_view_ok and (hero_gates is None or hero_gates["gates_ok"])) else "image_quality_fail",
    "class_visibility": class_visibility_state,
}

def experiment_decision(deciding_states, conditions):
    """Decide one experiment: every named state at its required value and every measured condition true, or iterate naming what is off."""
    off = [f"{state} reads {MEASURED_STATE_VALUES[state]} against the required {required}" for state, required in deciding_states.items() if MEASURED_STATE_VALUES[state] != required]
    off += [f"condition failed: {label}" for label, holds in conditions if not holds]
    return ("advance" if not off else "iterate"), ("every deciding state at its required value and every condition met" if not off else "; ".join(off))
'''.strip()

EXPERIMENT_TAIL = '''
# Decide each experiment, then bind it to the bytes it stands on. The evidence field used to be a comma-joined
# sentence of file names, which is a claim a reader cannot check: nothing said the run wrote that file, and a
# renamed sidecar would leave the citation reading plausibly forever. Every cited name is resolved against this
# run's artifact registry and the decision log carries the digest, so a decision cites bytes this run hashed.
_registry_by_name = {Path(row["path"]).name: row for row in ARTIFACT_REGISTRY}
for _exp in experiments:
    _exp["decision"], _exp["decision_basis"] = experiment_decision(_exp["deciding_states"], _exp["conditions"])
    _exp["conditions"] = [label for label, holds in _exp["conditions"] if holds]
    _exp["evidence_states"] = {_s: MEASURED_STATE_VALUES[_s] for _s in _exp["deciding_states"]}
    _cited = [Path(name.strip()).name for name in _exp["run_artifact"].split(",") if name.strip()]
    _missing = [name for name in _cited if name not in _registry_by_name]
    assert not _missing, f"experiment {_exp['id']} cites {_missing} as its evidence and this run's artifact registry has no row for those names; a decision may only stand on a file this run wrote and hashed, so either the stage did not write what the experiment claims or the citation names a file that has been renamed"
    _exp["evidence_rows"] = [{"path": _registry_by_name[name]["path"], "sha256": _registry_by_name[name]["sha256"], "bytes": _registry_by_name[name]["bytes"], "producer": _registry_by_name[name]["producer"]} for name in _cited]
experiments_df = dframe("experiments", [{**e, "deciding_states": ", ".join(f"{s}={v}" for s, v in e["evidence_states"].items()) or "none", "conditions": "; ".join(e["conditions"]) or "none",
                                        "evidence_rows": "; ".join(f"{r['path']} sha256 {r['sha256'][:12]}" for r in e["evidence_rows"])} for e in experiments])

def append_decisions(lines):
    """Append decision lines to this run's staged decision log atomically."""
    current = (RUN_ROOT / "decisions.md").read_text()
    atomic_write_text(RUN_ROOT / "decisions.md", current + "\\n".join(lines) + "\\n")

today = utc_now()[:10]
append_decisions([
    f"- {today} {e['id']} {e['task']}: measured {e['measured']}; bar {e['bar']}; decision {e['decision']} because {e['decision_basis']}; deciding states "
    + (", ".join(f"{s}={v}" for s, v in e["evidence_states"].items()) or "none, the bar is measured directly")
    + "; evidence " + ", ".join(f"{r['path']} sha256 {r['sha256'][:16]} ({r['bytes']:,} bytes from step {r['producer']})" for r in e["evidence_rows"])
    + f" (run {RUN_ID}, notebook section 10)."
    for e in experiments
])
iterating = [e["id"] for e in experiments if e["decision"] != "advance"]
step_done("experiment_loop", advance=len(experiments) - len(iterating), iterate=len(iterating))
print(f"experiment loop closed: {len(experiments) - len(iterating)} of {len(experiments)} experiments advance" + (f"; iterating on {iterating}" if iterating else ""))
for _exp in experiments:
    print(f"  {_exp['id']} {_exp['decision']}: {_exp['decision_basis']}")
display(experiments_df)
'''.strip()


def _experiments(nb):
    """Compute every experiment decision from named states plus the measured conditions no state carries."""
    nb.sub(
        '''# Assemble the experiment loop record for the four Phase 1 experiments from the measured values, decide each one against its bar, and append the decisions to the decision log.
TEL.set_phase("10 experiment loop")
scene_hard_fails = contract_hard_fails
mean_wall_s = float(baseline_df["wall_s"].mean())
max_wall_s = float(baseline_df["wall_s"].max())
regen_identical = int(compare_df["byte_identical"].sum())''',
        EXPERIMENT_HEAD)
    nb.sub(
        '''        "bar": f"zero unresolved dependencies once the authored material library is composed, every required map converted with pixel fidelity within tolerance, and regeneration from the script alone (floor {CONVERSION_SUCCESS_FLOOR})",
        "decision": "advance" if (texture_release_state == "texture_dependencies_pass" and authored_stage_resolves and regen_identical == len(compare_df)) else "iterate",''',
        '''        "bar": f"zero unresolved dependencies once the authored material library is composed, every required map converted with pixel fidelity within tolerance, and regeneration from the script alone (floor {CONVERSION_SUCCESS_FLOOR})",
        "deciding_states": {"g1_01_conversion": "g1_01_conversion_pass", "conversion_fidelity": "conversion_fidelity_pass", "authored_material_integration": "authored_material_integration_pass"},
        "conditions": [(f"script regeneration byte-identical on {regen_identical}/{len(compare_df)} file(s)", regen_identical == len(compare_df))],''')
    nb.sub(
        '''        "bar": "authored scene exit 0 without hard failures; negative control nonzero exit",
        "decision": "advance" if scene_hard_fails == 0 else "iterate",''',
        '''        "bar": "the authored scene clears every contract rule outside the governed allowlist, the Kit-lane validator reports no release failure it does not own, and the release pass without the allowlist discriminates by reporting strictly more of the delivered asset's real gaps",
        "deciding_states": {"contract_rules": "contract_rules_pass", "asset_validator": "asset_validator_pass"},
        "conditions": [(f"the release pass discriminates: {contract_release_fails} rule(s) fail with no allowlist against {scene_hard_fails} in the allowlisted pass", contract_release_fails > scene_hard_fails)],''')
    nb.sub(
        '''        "bar": f"every launch below {RENDER_MAX_WALL_S:.0f}s, renderer cost measured separately from launch latency and reported per stage and per device rather than pooled, and the sidecars plus metrics logged to MLflow (the plan's week 2 render bar)",
        "decision": "advance" if (max_wall_s < RENDER_MAX_WALL_S and MLFLOW_ON) else "iterate",''',
        '''        "bar": f"every launch below {RENDER_MAX_WALL_S:.0f}s, renderer cost measured separately from launch latency and reported per stage and per device rather than pooled, the rendered frames passing their image quality gates, and the sidecars plus metrics logged to MLflow (the plan's week 2 render bar)",
        "deciding_states": {"image_quality": "image_quality_pass"},
        "conditions": [(f"max launch latency {max_wall_s:.1f}s against the {RENDER_MAX_WALL_S:.0f}s ceiling", max_wall_s < RENDER_MAX_WALL_S),
                       (f"MLflow tracking on ({mlflow_reason})", bool(MLFLOW_ON))],''')
    nb.sub(
        '''        "bar": "at least one canonical class with a nonzero labeled pixel fraction in more than one view; this bar proves the bridge operates and nothing more",
        "decision": "advance" if (semantic_classes_seen >= 1 and semantic_pixel_fraction > 0) else "iterate",''',
        '''        "bar": "at least one canonical class with a nonzero labeled pixel fraction in more than one view; this bar proves the bridge operates and nothing more",
        "deciding_states": {},
        "conditions": [(f"{semantic_classes_seen} canonical class(es) seen in the segmentation annotator", semantic_classes_seen >= 1),
                       (f"mean labeled pixel fraction {semantic_pixel_fraction:.4f} over {MOSAIC_VIEWS} views", semantic_pixel_fraction > 0)],''')
    nb.sub(
        '''experiments_df = dframe("experiments", experiments)

def append_decisions(lines):
    """Append decision lines to this run's staged decision log atomically."""
    current = (RUN_ROOT / "decisions.md").read_text()
    atomic_write_text(RUN_ROOT / "decisions.md", current + "\\n".join(lines) + "\\n")

today = utc_now()[:10]
append_decisions([
    f"- {today} {e['id']} {e['task']}: measured {e['measured']}; bar {e['bar']}; decision {e['decision']} (run {RUN_ID}, notebook section 10)."
    for e in experiments
])
iterating = [e["id"] for e in experiments if e["decision"] != "advance"]
step_done("experiment_loop", advance=len(experiments) - len(iterating), iterate=len(iterating))
print(f"experiment loop closed: {len(experiments) - len(iterating)} of {len(experiments)} experiments advance" + (f"; iterating on {iterating}" if iterating else ""))
display(experiments_df)''',
        EXPERIMENT_TAIL)
    nb.sub(
        '''and the record appended to the decision log with the run id.''',
        '''and the record appended to the decision log with the run id. Each experiment names the technical states it stands on and the measured conditions no state carries, and the decision is computed from those rather than written beside them: the state values are built once in this section and section 11.3 assembles the canonical state graph from the same mapping, so an experiment cannot advance on a state the release gate scores as failing.''')


# --------------------------------------------------------------------------- 4. the canonical state graph
GRAPH_BLOCK = '''
# The graph is the authority. Each row above carries the value the release gate requires of it and who decides
# it, so the required-state mapping is derived from the rows rather than kept in a second hand-written string
# beside them; the ratified policy knob is still read, and disagreement between the two is a failure rather
# than a silent divergence in whichever one was edited alone. Registry coverage, MLflow closure, and package
# verification are only knowable after packaging, so they appear as rows whose value is unevaluated and whose
# decider is the packaging script: a notebook that declared a candidate release before its bundle verified
# would be exactly the fail-open the review found.
STATE_VECTOR += [
    {"state": "artifact_registry_coverage", "required": "artifact_registry_coverage_pass", "decided_by": "packaging",
     "value": "not_evaluated_in_notebook", "evidence": f"section 12.2 measures coverage at notebook exit against the floor {REGISTRY_COVERAGE_FLOOR}, but the exports and packaging telemetry do not exist yet, so the count that decides this state is package_run.py's"},
    {"state": "mlflow", "required": "mlflow_closed", "decided_by": "packaging",
     "value": "not_evaluated_in_notebook", "evidence": "the parent run stays open through packaging by design, so a crash leaves incremental evidence rather than no run at all; package_run.py closes it and records the terminal state"},
    {"state": "package", "required": "package_verified", "decided_by": "packaging",
     "value": "not_evaluated_in_notebook", "evidence": "the bundle, its detached hash, and the extract-verify pass are packaging outputs; nothing the notebook can measure proves them"},
]
RELEASE_REQUIRED = {row["state"]: row["required"] for row in STATE_VECTOR if row.get("required")}
PACKAGING_DECIDED = [row["state"] for row in STATE_VECTOR if row.get("required") and row.get("decided_by") == "packaging"]
_ratified_required = dict(pair.split("=") for pair in RELEASE_REQUIRED_STATES.split(";"))
assert RELEASE_REQUIRED == _ratified_required, (
    "the release-required states derived from the state graph disagree with the ratified RELEASE_REQUIRED_STATES policy. "
    f"only in the graph: {sorted(set(RELEASE_REQUIRED) - set(_ratified_required))}; only in the policy: {sorted(set(_ratified_required) - set(RELEASE_REQUIRED))}; "
    f"required value differs: {sorted(s for s in set(RELEASE_REQUIRED) & set(_ratified_required) if RELEASE_REQUIRED[s] != _ratified_required[s])}. "
    "One of the two was edited without the other, which is how a requirement gets dropped without anyone deciding to drop it")
assert PACKAGING_DECIDED == [s.strip() for s in PACKAGING_DECIDED_STATES.split(",") if s.strip()], \\
    f"the packaging-decided states derived from the graph ({PACKAGING_DECIDED}) disagree with the ratified policy ({PACKAGING_DECIDED_STATES})"
_state_names = [row["state"] for row in STATE_VECTOR]
assert len(_state_names) == len(set(_state_names)), f"duplicate state row(s) in the graph: {sorted({s for s in _state_names if _state_names.count(s) > 1})}"
assert all(row.get("evidence") for row in STATE_VECTOR), f"state row(s) with no evidence: {[row['state'] for row in STATE_VECTOR if not row.get('evidence')]}"
_measured_states = {row["state"]: row["value"] for row in STATE_VECTOR}
for _state, _value in MEASURED_STATE_VALUES.items():
    assert _measured_states.get(_state) == _value, f"state {_state} was decided as {_value} in section 10 and appears as {_measured_states.get(_state)} in the graph; the two must read the same value"

# Which acceptance rows evidence which state. A release row that fails while the state it evidences sits at its
# pass value is the fail-open shape the review found in three separate places, so it is asserted against here
# rather than left for a reader to notice; a state with no row is measured directly by its own evidence, and a
# release row that evidences nothing is a bar whose failure could not block anything.
STATE_ROWS = {
    "g1_01_conversion": ["W1-C", "W2-A"], "conversion_fidelity": ["W2-A"], "authored_material_integration": ["W2-A"],
    "image_quality": ["W2-C", "W2-G"], "hierarchy_instance_counts": ["W2-J"], "class_visibility": ["W2-K"],
    "label_metrics": ["W2-L", "W2-L2"], "frame_mapping": ["W2-F"], "frame_attitude": ["W2-F2"],
    "physics_smoke": ["W2-M"], "physics_authoring": ["W2-M"], "physics_dynamics": ["W2-P"],
    "backend_dispatch": ["W2-N"], "contract_rules": ["W2-B"], "sunshield_geometry": ["W2-S"], "scale_anisotropy": ["W2-S2"],
    "week2": ["W1-A", "W2-D"], "m1": ["W1-A", "W2-D", "W2-I"],
}
_row_by_id = {row["id"]: row for row in acceptance_rows}
_graph_problems = []
for _state, _ids in STATE_ROWS.items():
    if _state not in _measured_states:
        _graph_problems.append(f"STATE_ROWS names {_state}, which has no row in the state graph")
        continue
    for _rid in _ids:
        if _rid not in _row_by_id:
            _graph_problems.append(f"state {_state} claims evidence from acceptance row {_rid}, which does not exist")
            continue
        _row, _required = _row_by_id[_rid], RELEASE_REQUIRED.get(_state)
        if _row["tier"] == "release" and _row["status"] == "fail" and _required and _measured_states[_state] == _required:
            _graph_problems.append(f"state {_state} reads {_measured_states[_state]} while the release row {_rid} that evidences it failed")
_evidencing = {rid for ids in STATE_ROWS.values() for rid in ids}
for _row in acceptance_rows:
    if _row["tier"] == "release" and _row["id"] not in _evidencing:
        _graph_problems.append(f"release row {_row['id']} evidences no state in the graph, so nothing it measures could block a release")
assert not _graph_problems, "state graph inconsistent with the acceptance rows:\\n  " + "\\n  ".join(_graph_problems)

# Every experiment decision in section 10 was computed from named states. Here, where the graph exists, those
# names are checked against it: an experiment that advanced on a state name the graph does not carry, or on a
# state the gate scores as failing, fails the run instead of appearing in the report as agreement.
_experiment_problems = []
for _exp in experiments:
    for _state, _required in _exp["deciding_states"].items():
        if _state not in _measured_states:
            _experiment_problems.append(f"{_exp['id']} decides on state {_state}, which the graph does not carry")
        elif _exp["decision"] == "advance" and _measured_states[_state] != _required:
            _experiment_problems.append(f"{_exp['id']} advances while {_state} reads {_measured_states[_state]} against the required {_required}")
assert not _experiment_problems, "experiment decisions disagree with the state graph:\\n  " + "\\n  ".join(_experiment_problems)

notebook_side_open = [s for s, required in RELEASE_REQUIRED.items() if s not in PACKAGING_DECIDED and _measured_states.get(s) != required]
STATE_VECTOR.append({"state": "release", "value": "release_pending_package_verification" if not notebook_side_open else "release_not_approved",
                     "evidence": f"decided by outputs/reports/release_gate.json after packaging; notebook-side states not at a pass value: {', '.join(notebook_side_open) if notebook_side_open else 'none'}"})
state_df = dframe("state", STATE_VECTOR)
phase1_states = {row["state"]: row["value"] for row in STATE_VECTOR}
phase1_verdict = phase1_states["release"]
state_graph_summary = f"{len(STATE_VECTOR)} states, {len(RELEASE_REQUIRED)} release-required of which {len(PACKAGING_DECIDED)} are decided by packaging, {sum(len(v) for v in STATE_ROWS.values())} state-to-row evidence links over {len(_evidencing)} of {len(acceptance_rows)} rows, {len(experiments)} experiment decision(s) consistent with the graph"
'''.strip()

REQUIRED_ROWS = [
    ("plan_baseline", "plan_baseline_verified"),
    ("configuration_policy", "configuration_policy_verified"),
    ("g1_01_conversion", "g1_01_conversion_pass"),
    ("scene_release_gate", "scene_release_gate_pass"),
    ("scale_validation", "scale_validation_pass"),
    ("frame_mapping", "frame_mapping_verified"),
    ("label_metrics", "label_metrics_pass"),
    ("hierarchy_instance_counts", "hierarchy_instance_counts_pass"),
    ("image_quality", "image_quality_pass"),
    ("asset_validator", "asset_validator_pass"),
    ("physics_smoke", "physics_smoke_pass"),
    ("physics_dynamics", "physics_dynamics_pass"),
]

OLD_TAIL = '''# The release decision does not live here. Three of the eleven required states (registry coverage, MLflow closure, package verification) are only knowable after packaging, so this cell records the notebook-side states and the gate cell writes the single authority; a notebook that declared a candidate release before its bundle was verified would be exactly the fail-open the review found.
RELEASE_REQUIRED = dict(pair.split("=") for pair in RELEASE_REQUIRED_STATES.split(";"))
PACKAGING_DECIDED = [s.strip() for s in PACKAGING_DECIDED_STATES.split(",") if s.strip()]
_measured_states = {row["state"]: row["value"] for row in STATE_VECTOR}
for state_name in RELEASE_REQUIRED:
    assert state_name in _measured_states or state_name in PACKAGING_DECIDED, f"required release state {state_name} has no row in the state vector and is not deferred to packaging; the gate cannot be scored"
notebook_side_open = [s for s, required in RELEASE_REQUIRED.items() if s not in PACKAGING_DECIDED and _measured_states.get(s) != required]
STATE_VECTOR.append({"state": "release", "value": "release_pending_package_verification" if not notebook_side_open else "release_not_approved",
                     "evidence": f"decided by outputs/reports/release_gate.json after packaging; notebook-side states not at a pass value: {', '.join(notebook_side_open) if notebook_side_open else 'none'}"})
state_df = dframe("state", STATE_VECTOR)
phase1_states = {row["state"]: row["value"] for row in STATE_VECTOR}
phase1_verdict = phase1_states["release"]'''


def _graph(nb):
    """Turn the state vector into the canonical graph and derive everything that used to be re-typed."""
    for state, required in REQUIRED_ROWS:
        nb.sub(f'{{"state": "{state}", "value": ',
               f'{{"state": "{state}", "required": "{required}", "decided_by": "notebook", "value": ')
    # The four states that were computed twice now read the single mapping section 10 built.
    nb.sub(
        '''"value": {"pass": "g1_01_conversion_pass", "deferred": "g1_01_conversion_deferred_test_mode", "fail": "g1_01_conversion_fail"}[next(r["status"] for r in acceptance_rows if r["id"] == "W2-A")]''',
        '''"value": MEASURED_STATE_VALUES["g1_01_conversion"]''')
    nb.sub(
        '''{"state": "conversion_fidelity", "value": "conversion_fidelity_pass" if (convert_required_done == len(convert_required) and pixel_ok == pixel_total and regen_identical == len(compare_df)) else ("conversion_fidelity_deferred_test_mode" if TEX_LIMIT > 0 else "conversion_fidelity_fail")''',
        '''{"state": "conversion_fidelity", "value": MEASURED_STATE_VALUES["conversion_fidelity"]''')
    nb.sub(
        '''{"state": "authored_material_integration", "value": "authored_material_integration_pass" if authored_stage_resolves else "authored_material_integration_fail"''',
        '''{"state": "authored_material_integration", "value": MEASURED_STATE_VALUES["authored_material_integration"]''')
    nb.sub(
        '''"value": "image_quality_pass" if (baseline_gates_ok and material_render_ok and safety_view_ok and (hero_gates is None or hero_gates["gates_ok"])) else "image_quality_fail"''',
        '''"value": MEASURED_STATE_VALUES["image_quality"]''')
    # The contract-rule smoke verdict had no row of its own, which left experiment E2 with no state to stand on.
    nb.sub(
        '''    {"state": "asset_validator", "required": "asset_validator_pass", "decided_by": "notebook", "value": asset_validator_state,''',
        '''    {"state": "contract_rules", "value": MEASURED_STATE_VALUES["contract_rules"], "evidence": f"{contract_hard_fails} hard failure(s) outside the governed allowlist across {len({r['rule'] for r in contract_rule_rows})} registered rules on engine {contract_engine_version}; the release pass with no allowlist reports {contract_release_fails} failing rule(s) and feeds scene_release_gate instead"},
    {"state": "asset_validator", "required": "asset_validator_pass", "decided_by": "notebook", "value": asset_validator_state,''')
    # The two acceptance rows that recomputed a state value now read it.
    nb.sub(
        '''"status": ("pass" if (texture_release_state == "texture_dependencies_pass" and authored_stage_resolves and regen_identical == len(compare_df)) else ("deferred" if TEX_LIMIT > 0 else "fail")), "owner": "Swapnil"},''',
        '''"status": {"g1_01_conversion_pass": "pass", "g1_01_conversion_deferred_test_mode": "deferred", "g1_01_conversion_fail": "fail"}[MEASURED_STATE_VALUES["g1_01_conversion"]], "owner": "Swapnil"},''')
    nb.sub(
        '''engine {contract_engine_version}", "status": "pass" if contract_hard_fails == 0 else "fail", "owner": "Seema, Sarthak"},''',
        '''engine {contract_engine_version}", "status": "pass" if MEASURED_STATE_VALUES["contract_rules"] == "contract_rules_pass" else "fail", "owner": "Seema, Sarthak"},''')
    nb.sub(OLD_TAIL, GRAPH_BLOCK)
    nb.sub(
        '''                               source_note="state=required_value pairs; the eleven states the review requires plus the revision 4 validator and physics states and the revision 5 label-metrics state, in the review's order.''',
        '''                               source_note="state=required_value pairs, ratified here and asserted in section 11.3 against the same mapping derived from the state rows themselves: the states the review requires plus the revision 4 validator and physics states and the revision 5 label-metrics state, in the review's order.''')
    nb.sub(
        '''# The release gate's required states, named once. The notebook resolves the first eight; registry coverage, MLflow closure, and package verification are only knowable after packaging, so the packaging script fills them and rewrites the gate. A state absent from this list is informational and can never block or unblock a release.''',
        '''# The release gate's required states as ratified policy. Section 11.3 derives the same mapping from the required and decided_by fields on the state rows and asserts the two agree, so neither can drift away from the other; registry coverage, MLflow closure, and package verification are only knowable after packaging, so the packaging script fills them and rewrites the gate. A state absent from this list is informational and can never block or unblock a release.''')
    nb.sub(
        '''There is no approval tier: the output is an explicit state vector (plan baseline, technical preflight, conversion, asset validator, physics, scene release gate, scale validation, frame mapping, hierarchy rebuild, image quality, week 2, M1, release), and one authoritative result object feeds every downstream report.''',
        '''There is no approval tier: the output is one canonical state graph whose rows carry the value the release gate requires of them and who decides it, so the required-state list, the gate, the experiment decisions, the checklist, and every report are derived from the same rows rather than re-typed beside them, and disagreement between any two of them is an assertion rather than a footnote. One authoritative result object feeds every downstream report.''')


# --------------------------------------------------------------------------- 5. terminology and cross-document lint
LINT_HELPERS = '''
# Retired vocabulary and cross-document agreement, checked rather than remembered. Three revisions of this
# notebook retired machinery whose words outlived it: synthetic defect controls, a negative-control render set,
# a peak-signal-to-noise convergence floor, an end-of-run crossover study, a literal pending frame-mapping
# state. Each time, the code changed and sentences describing the old behaviour stayed behind in a report a
# reader would reasonably trust. A term on the retired list may still be discussed historically, which is why
# the rule is not a ban: the block that mentions it must also say that it is history. Blocks are separated by
# blank lines, so a hard-wrapped paragraph is checked as one unit and a dict literal as one unit.
RETIRED_TERM_LIST = [t.strip() for t in RETIRED_TERMS.split(";") if t.strip()]
RETIREMENT_MARKER_LIST = [m.strip() for m in RETIREMENT_MARKERS.split(";") if m.strip()]
RETIREMENT_NEGATOR_LIST = [n.strip() for n in RETIREMENT_NEGATORS.split(";") if n.strip()]

def retired_term_hits(text, source):
    """Every use of a retired term that reads as a current claim, as (source, term, excerpt) rows.

    Two things license a mention. A block that carries a retirement marker is discussing history, and a
    mention its own sentence negates ("no synthetic defect stages", "never used a negative control") states
    what the design does not do, which is the opposite of a stale claim. Everything else is a sentence that
    outlived its machinery, which is what this exists to catch."""
    hits = []
    for block in re.split(r"\\n\\s*\\n", text):
        low = block.lower()
        if any(marker in low for marker in RETIREMENT_MARKER_LIST):
            continue
        for term in RETIRED_TERM_LIST:
            _at = low.find(term)
            while _at >= 0:
                _sentence_start = max(low.rfind(". ", 0, _at), low.rfind("; ", 0, _at), low.rfind("\\n", 0, _at), low.rfind(": ", 0, _at)) + 1
                _lead = low[_sentence_start:_at].replace("-", " ").replace("(", " ").split()
                if not any(word in RETIREMENT_NEGATOR_LIST for word in _lead):
                    hits.append({"source": source, "term": term, "excerpt": " ".join(block[max(0, _at - 90):_at + 110].split())})
                _at = low.find(term, _at + len(term))
    return hits

def document_lint(name, text, requires=(), forbids=()):
    """Lint one generated document: retired terminology, required substrings, and forbidden ones, as problem rows."""
    problems = [f"{name}: retired term {h['term']!r} used as current: ...{h['excerpt']}..." for h in retired_term_hits(text, name)]
    problems += [f"{name}: does not carry {label} ({needle!r})" for label, needle in requires if needle not in text]
    problems += [f"{name}: still carries {label} ({needle!r})" for label, needle in forbids if needle in text]
    return problems
'''.strip()

LINT_CELL = '''
# The documents this run just wrote, checked against each other and against the state graph. Every report here
# renders from RESULTS, so the failure this catches is not a mistyped number: it is a hand-written sentence that
# survived the machinery it described, an acceptance id that exists in one document and not another, or a plan
# revision quoted from memory. The notebook's own source is linted too, because a stale markdown cell ships in
# the HTML export exactly as it ships in a report; its cells are joined as blocks so a hard-wrapped paragraph is
# checked as one unit rather than as a run of JSON-escaped lines.
TEL.set_phase("14 document lint")
_nb_cells = json.loads((P1_ROOT / "phase1_weeks1_2.ipynb").read_text())["cells"]
_documents = {
    "decisions.md": (RUN_ROOT / "decisions.md").read_text(),
    "progress_checklist.md": (RUN_ROOT / "progress_checklist.md").read_text(),
    "execution_report.md": execution_report_md,
    "review_report.md": review_report_md,
    "README.md": (P1_ROOT / "README.md").read_text(),
    "notebook source": "\\n\\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in _nb_cells),
}
_carries_run_id = ("decisions.md", "progress_checklist.md", "execution_report.md", "review_report.md")
lint_problems = []
for _name, _text in _documents.items():
    lint_problems += document_lint(_name, _text, requires=[("this run's id", RUN_ID)] if _name in _carries_run_id else ())

# Cross-document agreement: the ids, the state names, and the values have one source, so a document carrying a
# different set of them was rendered from something else.
_checklist = _documents["progress_checklist.md"]
for _row in acceptance_rows:
    _seen = _checklist.count(f"**{_row['id']}**")
    if _seen != 1:
        lint_problems.append(f"progress_checklist.md carries acceptance id {_row['id']} {_seen} time(s), expected exactly 1")
for _stray in sorted(set(re.findall(r"\\*\\*(W[12]-[A-Z]\\d?)\\*\\*", _checklist)) - {r["id"] for r in acceptance_rows}):
    lint_problems.append(f"progress_checklist.md scores {_stray}, which is not an acceptance row this run built")
for _state, _value in phase1_states.items():
    for _name in ("execution_report.md", "review_report.md"):
        if f"**{_state}:**" not in _documents[_name]:
            lint_problems.append(f"{_name} omits state {_state}; the state matrix must carry every row of the graph")
        elif f"**{_state}:** {_value}" not in _documents[_name]:
            lint_problems.append(f"{_name} reports state {_state} at a value other than the graph's {_value}")
    if f"{_state}={_value}" not in _checklist:
        lint_problems.append(f"progress_checklist.md omits or disagrees on {_state}={_value}")
for _exp in experiments:
    _entry = next((line for line in _documents["decisions.md"].splitlines() if f"{_exp['id']} {_exp['task']}" in line), None)
    if _entry is None:
        lint_problems.append(f"decisions.md carries no entry for experiment {_exp['id']}")
    elif f"decision {_exp['decision']}" not in _entry:
        lint_problems.append(f"decisions.md does not record the {_exp['decision']} decision for {_exp['id']}")
    else:
        for _row in _exp["evidence_rows"]:
            if _row["sha256"][:16] not in _entry:
                lint_problems.append(f"the {_exp['id']} entry in decisions.md does not cite the digest of {_row['path']}, so its evidence is a file name rather than bytes")
        for _state, _value in _exp["evidence_states"].items():
            if f"{_state}={_value}" not in _entry:
                lint_problems.append(f"the {_exp['id']} entry in decisions.md does not name {_state}={_value}, which its decision stands on")

# The plan revision, quoted in the reports and ratified in the change-control record. A report naming a revision
# other than the baseline it was measured against cites a document this run never read; the notebook source is
# out of scope here because it legitimately cites the revision that introduced a given rule.
_revision_claims = {}
for _name in ("execution_report.md", "review_report.md", "README.md"):
    _claims = sorted({int(m) for m in re.findall(r"[Pp]lan revision:?\\**\\s*(\\d+)", _documents[_name])}
                     | {int(m) for m in re.findall(r"digital_twin_plan(?:\\.md)? revision (\\d+)", _documents[_name])})
    _revision_claims[_name] = _claims
    for _claim in _claims:
        if _claim != PLAN_REVISION:
            lint_problems.append(f"{_name} cites plan revision {_claim} but this run is baselined on revision {PLAN_REVISION}")

document_lint_state = "documents_consistent" if not lint_problems else "documents_inconsistent"
_lint_blocks = {name: len(re.split(r"\\n\\s*\\n", text)) for name, text in _documents.items()}
document_lint_report = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "state": document_lint_state,
    "documents": {name: {"bytes": len(text), "blocks": _lint_blocks[name], "plan_revision_claims": _revision_claims.get(name, [])} for name, text in _documents.items()},
    "retired_terms": RETIRED_TERM_LIST, "retirement_markers": RETIREMENT_MARKER_LIST,
    "checks": ["retired terminology per block", "run id present", "acceptance ids exactly once in the checklist",
               "no checklist id outside the acceptance rows", "every state name and value in both reports and the checklist",
               "one decision-log entry per experiment naming the decision the states produced, the states it stands on, and the digest of every artifact it cites",
               "plan revision agrees with the ratified baseline"],
    "problems": lint_problems,
}
atomic_write_text(DIR_REPORTS / "document_lint.json", json.dumps(document_lint_report, indent=2), producer="14 document lint")
RESULTS["document_lint"] = {"state": document_lint_state, "problems": lint_problems, "documents": list(_documents)}
RESULTS["provenance"] = provenance_split()
atomic_write_text(results_json_path, json.dumps(RESULTS, indent=2, default=str))
step_done("document_lint", documents=len(_documents), problems=len(lint_problems), state=document_lint_state)
print(f"document lint over {len(_documents)} document(s), {sum(len(t) for t in _documents.values()):,} bytes in {sum(_lint_blocks.values())} blocks: {len(RETIRED_TERM_LIST)} retired term(s) and {len(document_lint_report['checks'])} cross-document check(s), {len(lint_problems)} problem(s)")
_prov = RESULTS["provenance"]
print(f"provenance recorded on every artifact row and figure sidecar: attempt {_prov['attempt']}, {len(_prov['measured_steps'])} step(s) measured in this attempt ({_prov['measured_elapsed_s']}s) and {len(_prov['restored_steps'])} restored from an earlier one" + (f" ({', '.join(_prov['restored_steps'])})" if _prov["restored_steps"] else ""))
assert not lint_problems or not DOCUMENT_LINT_ENFORCE, "the generated documents disagree with the state graph or use retired vocabulary as current:\\n  " + "\\n  ".join(lint_problems)
if lint_problems:
    display(Markdown("**Document lint problems (enforcement off).**\\n\\n" + "\\n".join(f"- {p}" for p in lint_problems)))
else:
    display(Markdown(f"**Observation.** The {len(_documents)} documents this run wrote agree with each other and with the state graph: every one of the {len(acceptance_rows)} acceptance ids appears exactly once in the checklist and nothing appears there that the rows do not define, both reports carry all {len(phase1_states)} states at the values the graph holds, the decision log has one entry per experiment naming the decision its states produced, the reports cite plan revision {PLAN_REVISION}, and no block in any of them, or in the {len(_nb_cells)} notebook cells the HTML export ships verbatim, uses one of the {len(RETIRED_TERM_LIST)} retired terms without saying it is history."))
'''.strip()

LINT_MD = '''<a id="sec14-2-1"></a>
### 14.2.1 Document Consistency & Retired Terminology

Every document above renders from `RESULTS`, so the failure worth checking for is not an arithmetic slip: it is a sentence that outlived the machinery it described, an acceptance id that exists in one document and not another, or a plan revision quoted from memory. This section lints the documents this run wrote against each other and against the canonical state graph, and it lints the notebook's own source too, because a stale markdown cell ships in the HTML export exactly as it ships in the report. A retired term may still be discussed as history; a block that uses one without saying so fails the run.'''


def _lint(nb):
    """Terminology and cross-document linters over the generated documents and the notebook source."""
    nb.sub(
        '''# Closed vocabularies for the acceptance rows.''',
        '''# Vocabulary this notebook has retired, and the words that license discussing one as history. Each entry names machinery that no longer exists: synthetic-defect and negative-control discrimination (replaced by real stages failing real checks in the release pass, plan revision 4), the peak-signal-to-noise convergence floor (replaced by masked log-luminance error with a bootstrap interval), the end-of-run crossover study (replaced by the calibrated dispatcher in section 4b), the literal pending frame-mapping state (replaced by a rotation measured from the geometry), and the state count that stopped being eleven two revisions ago.
RETIRED_TERMS = knob("RETIRED_TERMS", "negative control;synthetic defect;crossover study;rapids crossover;psnr floor;convergence floor;frame_mapping_pending;eleven states",
                     source_note="semicolon-separated phrases the notebook has retired, matched case-insensitively per blank-line-separated block over every generated document and the notebook source. Extend this list when machinery is removed, in the same edit that removes it")
RETIREMENT_MARKERS = knob("RETIREMENT_MARKERS", "retired;superseded;no longer;before this revision;previous revision;earlier revision;used to;stood here before;replaced by;plan revision 4",
                          source_note="phrases that mark a block as discussing history, which is what makes the retired-term rule a consistency check rather than a ban on ever mentioning what changed")
RETIREMENT_NEGATORS = knob("RETIREMENT_NEGATORS", "no;not;never;without;zero;neither;nor",
                           source_note="words that, immediately before a retired term, make the mention a statement about what the design does not do rather than a stale claim about what it does")
DOCUMENT_LINT_ENFORCE = knob("DOCUMENT_LINT_ENFORCE", True, as_bool, source_note="whether a document lint problem fails the run. On by default: the lint exists because stale prose shipped three times, and a check that only prints is the state those three shipped in")

# Closed vocabularies for the acceptance rows.''')
    nb.sub(
        '''    logger.info(f"figure {out} bytes {out.stat().st_size}")
    return out''',
        '''    logger.info(f"figure {out} bytes {out.stat().st_size}")
    return out

''' + LINT_HELPERS)
    nb.insert_after('''atomic_write_text(DIR_REPORTS / "review_report.md", review_report_md, sources=[results_json_path])''',
                    [("markdown", LINT_MD), ("code", LINT_CELL)])
    nb.sub(
        '''  - [14.2 Execution & Review Reports](#sec14-2)''',
        '''  - [14.2 Execution & Review Reports](#sec14-2)
    - [14.2.1 Document Consistency & Retired Terminology](#sec14-2-1)''')
    nb.sub(
        '''  - [13.2 RAPIDS Crossover Study](#sec13-2)''',
        '''  - [13.2 Backend Dispatch: Calibration And Achieved Choices](#sec13-2)''')


# --------------------------------------------------------------------------- 6. the stale prose the lint finds
def _prose(nb):
    """Fix every live use of retired vocabulary the linter would otherwise fail on, and the two stale citations."""
    nb.sub('''import rmm                                         # RAPIDS device memory resources, reported in the crossover study (NVIDIA RAPIDS)''',
           '''import rmm                                         # RAPIDS device memory resources, reported in the backend dispatch study (NVIDIA RAPIDS)''')
    nb.sub('''material plates, semantic colors, negative controls"),''',
           '''material plates, semantic colors, collider level-of-detail overlays, lighting-versus-material factorial variants"),''')
    nb.sub('''deliberately broken negative controls emit expected diagnostics and those belong in the control report, not in the notebook narrative."""''',
           '''a release pass over the delivered asset raises the diagnostics its real gaps deserve, and those belong in the control report rather than in the notebook narrative."""''')
    nb.sub('''# Closing sweep: control evidence authored by raw writes (negative-control render sets, control manifests, dependency controls) joins the registry''',
           '''# Closing sweep: control evidence authored by raw writes (validation control sets, control manifests, dependency audits) joins the registry''')
    nb.sub('''was missing before: a crossover study that changes no call site is a footnote, so this section reports the''',
           '''was missing before: the crossover study the previous revision ended with changed no call site, which makes it a
footnote rather than a finding, so this section reports the''')
    nb.sub('''## 7. Structural Validation and Negative Controls''',
           '''## 7. Structural Validation and Discrimination Evidence''')
    nb.sub('''On the quality axis, {', '.join(str(s) for s in converged_spp) or 'no sample count below the reference'} reaches the {SWEEP_QUALITY_PSNR_FLOOR:.0f} dB convergence floor against the {reference_spp} spp linear reference, which is where the time and energy curves stop buying visible accuracy."''',
           '''On the quality axis, {', '.join(str(s) for s in converged_spp) or 'no sample count below the reference'} converges against the {reference_spp} spp linear reference, meaning the masked log-luminance error's bootstrap upper bound sits under {SWEEP_QUALITY_LOGLUM_TOL} with the structural and edge bars met; that is where the time and energy curves stop buying visible accuracy. The peak-normalised signal-to-noise ratio rides along in the sidecar for continuity and decides nothing, because on a frame this scene mostly fills with black sky it measures the sky."''')
    # Two reports cited the plan revision from memory rather than from the ratified baseline.
    nb.sub('''the plan (digital_twin_plan.md revision 2, sha256 {PLAN_SHA256_EXPECTED[:16]}) is the immutable baseline and holds no execution data.''',
           '''the plan (digital_twin_plan.md revision {PLAN_REVISION}, sha256 {PLAN_SHA256_EXPECTED[:16]}) is the immutable baseline and holds no execution data.''')
    nb.sub('''- **Plan revision:** digital_twin_plan.md revision 2, sha256 {PLAN_SHA256_EXPECTED[:16]}, verification state {PLAN_HASH_STATE}.''',
           '''- **Plan revision:** {PLAN_REVISION} (digital_twin_plan.md, sha256 {PLAN_SHA256_EXPECTED[:16]}), verification state {PLAN_HASH_STATE}.''')
    # A tuple formatted as a percentage: this line raises TypeError the moment the report renders.
    nb.sub('''leave-one-family-out moves the fit across {scale_leave_one_out_span:.2%}, and the untouched sunshield-width holdout is the check that carries weight.''',
           '''leave-one-family-out moves the fit across {scale_leave_one_out_span[1] - scale_leave_one_out_span[0]:.4f} metersPerUnit ({scale_leave_one_out_span[0]:.4f} to {scale_leave_one_out_span[1]:.4f}) against a bootstrap interval of {mpu_ci_hi - mpu_ci_lo:.4f}, and the untouched sunshield-width holdout is the check that carries weight.''')


# --------------------------------------------------------------------------- 7. escape hygiene
def _hygiene(nb):
    """Escape the regex backslashes inside the one embedded script written through a non-raw f-string.

    The validator script is generated from an f-string, so a raw prefix inside it prefixes nothing: the outer
    literal sees `\\.` and `\\d`, which are not escape sequences Python knows. It keeps them verbatim, so the
    written script has always been correct, but the notebook cell raises an invalid-escape warning on every
    parse and the next Python release turns that class of warning into a syntax error. Doubling the backslashes
    writes the same bytes and parses cleanly.
    """
    nb.sub('''        found = re.search(r"Sdf\\.Path\\('([^']+)'\\)", str(at)) or re.search(r"</?([A-Za-z0-9_/]+)>", str(at))''',
           '''        found = re.search(r"Sdf\\\\.Path\\\\('([^']+)'\\\\)", str(at)) or re.search(r"</?([A-Za-z0-9_/]+)>", str(at))''')
    nb.sub('''    text = re.sub(r"/[A-Za-z0-9_.\\-]+(?:/[A-Za-z0-9_.\\-]+)+", "<path>", text)''',
           '''    text = re.sub(r"/[A-Za-z0-9_.\\\\-]+(?:/[A-Za-z0-9_.\\\\-]+)+", "<path>", text)''')
    nb.sub('''    text = re.sub(r"[-+]?\\d*\\.?\\d+(e[-+]?\\d+)?", "#", text, flags=re.I)''',
           '''    text = re.sub(r"[-+]?\\\\d*\\\\.?\\\\d+(e[-+]?\\\\d+)?", "#", text, flags=re.I)''')
    nb.sub('''    return re.sub(r"\\s+", " ", text).strip()[:160]''',
           '''    return re.sub(r"\\\\s+", " ", text).strip()[:160]''')


# --------------------------------------------------------------------------- 8. terminal Slurm accounting
def _accounting(nb):
    """Name the in-flight sacct rows for what they are and bind the terminal record a dependent job writes.

    Everything the parent can measure about its own allocation is measured while it is still RUNNING: no exit
    code, a partial MaxRSS, and nothing at all when the time limit or the out-of-memory handler ends it. The
    submission script now queues a dependent job at submission time, and the notebook and the promotion gate
    both point at the record that job writes once the parent leaves the queue.
    """
    nb.sub(
        '''if SLURM_PARENT_JOB:
    sacct = subprocess.run(["sacct", "-j", SLURM_PARENT_JOB, "--parsable2", "--format", SACCT_FORMAT], capture_output=True, text=True)
    allocation_record["sacct_exit"] = sacct.returncode
    allocation_record["sacct"] = [dict(zip(sacct.stdout.splitlines()[0].split("|"), line.split("|"))) for line in sacct.stdout.splitlines()[1:]] if sacct.returncode == 0 and sacct.stdout.strip() else []
else:
    allocation_record["sacct_exit"] = None
    allocation_record["sacct"] = []
atomic_write_text(DIR_REPORTS / "gpu_allocation.json", json.dumps(allocation_record, indent=2), producer="3 harness")''',
        '''# The rows below are in-flight by construction and are labelled as such. A job cannot account for itself: read
# from inside the allocation, sacct reports the parent as RUNNING with no exit code and a MaxRSS that is whatever
# the sampler has seen so far, and a parent the time limit or the out-of-memory handler ends writes nothing at
# all, which is the outcome a reviewer most needs the record for. run_full.sbatch queues a one-CPU dependent job
# with --dependency=afterany at submission time; it waits for the accounting database to report a terminal state
# and writes bundles/phase1_<run>.slurm_accounting.json, which promote.sh requires before releasing anything.
if SLURM_PARENT_JOB:
    sacct = subprocess.run(["sacct", "-j", SLURM_PARENT_JOB, "--parsable2", "--format", SACCT_FORMAT], capture_output=True, text=True)
    allocation_record["sacct_exit"] = sacct.returncode
    allocation_record["sacct"] = [dict(zip(sacct.stdout.splitlines()[0].split("|"), line.split("|"))) for line in sacct.stdout.splitlines()[1:]] if sacct.returncode == 0 and sacct.stdout.strip() else []
else:
    allocation_record["sacct_exit"] = None
    allocation_record["sacct"] = []
TERMINAL_ACCOUNTING_JOB = os.environ.get("DT_P1_ACCOUNTING_JOB", "")
TERMINAL_ACCOUNTING_PATH = P1_ROOT / "bundles" / f"phase1_{RUN_ID}.slurm_accounting.json"
allocation_record["sacct_is_terminal"] = False
allocation_record["sacct_snapshot_note"] = "measured from inside the allocation while the parent is RUNNING: the state, the exit code and MaxRSS here are mid-flight values, not the job's accounting"
allocation_record["terminal_accounting"] = {
    "job_id": TERMINAL_ACCOUNTING_JOB, "path": str(TERMINAL_ACCOUNTING_PATH),
    "writer": "assets/slurm_terminal_accounting.py, queued by run_full.sbatch with --dependency=afterany at submission time",
    "state": "queued" if TERMINAL_ACCOUNTING_JOB else ("expected_none_no_scheduler_parent" if not SLURM_PARENT_JOB else "not_queued"),
    "reason": "an interactive run has no batch parent and no terminal accounting to wait for" if not SLURM_PARENT_JOB else ("the dependent job is queued behind this one" if TERMINAL_ACCOUNTING_JOB else "this run has a batch parent but no accounting job was queued, so its terminal exit code, peak RSS and step states will exist only in the scheduler's database and not in the release record"),
    "outside_hash_chain": "the record lands beside the bundle rather than inside the run tree, because the final manifest and SHA256SUMS are built before the parent exits and a file added afterwards would be an unlisted path in a verified bundle; it cites the bundle digest instead, which is the only direction that binds after the fact",
}
atomic_write_text(DIR_REPORTS / "gpu_allocation.json", json.dumps(allocation_record, indent=2), producer="3 harness")''')
    nb.sub(
        '''print(f"allocation provenance: {allocation_record['step_mode']} job {allocation_record['slurm_job_id'] or 'none'} qos {allocation_record['slurm_qos'] or 'none'}, devices " + ", ".join(f"{g['index']}:{g['name']} {g['uuid'][:16]} {g['total_mib']} MiB" for g in _gpus) + f", cgroup {allocation_record['cgroup'][:60] or 'none'}, sacct rows {len(allocation_record['sacct'])}")''',
        '''print(f"allocation provenance: {allocation_record['step_mode']} job {allocation_record['slurm_job_id'] or 'none'} qos {allocation_record['slurm_qos'] or 'none'}, devices " + ", ".join(f"{g['index']}:{g['name']} {g['uuid'][:16]} {g['total_mib']} MiB" for g in _gpus) + f", cgroup {allocation_record['cgroup'][:60] or 'none'}, sacct rows {len(allocation_record['sacct'])} (in-flight, this job cannot account for itself)")
print(f"terminal accounting: {allocation_record['terminal_accounting']['state']} ({allocation_record['terminal_accounting']['reason']})" + (f", job {TERMINAL_ACCOUNTING_JOB} will write {TERMINAL_ACCOUNTING_PATH.name} after this one leaves the queue" if TERMINAL_ACCOUNTING_JOB else ""))''')

    # The gate carries where the terminal record must be and what the promotion demands of it.
    nb.sub(
        '''    "release_ready": False,
    "release_ready_reason": "the notebook never declares a release; packaging decides after the bundle verifies",
}''',
        '''    "terminal_accounting": {
        "required": bool(SLURM_PARENT_JOB),
        "parent_job_id": SLURM_PARENT_JOB, "accounting_job_id": TERMINAL_ACCOUNTING_JOB,
        "path": str(TERMINAL_ACCOUNTING_PATH), "schema": "slurm_terminal_accounting_v1",
        "policy": "a batch run must present a terminal accounting record whose parent job matches this gate, whose state is terminal, and whose exit is clean. Nothing the parent writes can prove it exited: the packaging report is written minutes before the process ends, so a job killed by the time limit after packaging leaves a healthy-looking bundle behind. An interactive run has no batch parent and this requirement does not apply to it",
    },
    "release_ready": False,
    "release_ready_reason": "the notebook never declares a release; packaging decides after the bundle verifies",
}''')
    nb.sub(
        '''bundle = p1_root / "bundles" / f"phase1_{{run_id}}.tar.gz"''',
        '''accounting = gate.get("terminal_accounting", {{}})
if accounting.get("required"):
    acct_path = p1_root / "bundles" / f"phase1_{{run_id}}.slurm_accounting.json"
    if not acct_path.exists():
        problems.append(f"terminal Slurm accounting missing at {{acct_path.name}}: the parent job {{accounting.get('parent_job_id')}} has no terminal record, so nothing shows it exited cleanly rather than being killed after packaging wrote its report")
    else:
        acct = json.load(open(acct_path))
        if acct.get("run_id") != run_id or str(acct.get("parent_job_id")) != str(accounting.get("parent_job_id")):
            problems.append(f"terminal accounting describes run {{acct.get('run_id')}} job {{acct.get('parent_job_id')}}, not this run's job {{accounting.get('parent_job_id')}}")
        if not acct.get("terminal"):
            problems.append(f"terminal accounting reports state {{acct.get('state')}}, which is not terminal: the accounting job gave up waiting before the parent left the queue")
        elif not acct.get("clean_exit"):
            problems.append(f"parent job {{acct.get('parent_job_id')}} ended {{','.join(acct.get('state') or [])}} with exit {{acct.get('exit_code')}} derived {{acct.get('derived_exit_code')}} signal {{acct.get('signal') or 'none'}}; non-clean step(s): {{[s['step'] for s in acct.get('non_clean_steps', [])]}}")
        if acct.get("bundle", {{}}).get("sha256") and acct["bundle"]["sha256"] != chain.get("bundle_sha256"):
            problems.append(f"terminal accounting hashed a different bundle ({{acct['bundle']['sha256'][:16]}}) than the gate names ({{str(chain.get('bundle_sha256'))[:16]}})")
bundle = p1_root / "bundles" / f"phase1_{{run_id}}.tar.gz"''')
    nb.sub(
        '''print(f"promotion path: promote.sh reads only release_gate.json, matches the run id, requires every state and release row, verifies the full hash chain including the bundle's detached hash, and stages before replacing")''',
        '''print(f"promotion path: promote.sh reads only release_gate.json, matches the run id, requires every state and release row, verifies the full hash chain including the bundle's detached hash, and stages before replacing")
print(f"terminal accounting requirement on this run: {'required' if SLURM_PARENT_JOB else 'not applicable, no batch parent'}" + (f"; promotion refuses until {TERMINAL_ACCOUNTING_PATH.name} reports parent job {SLURM_PARENT_JOB} terminal and clean" if SLURM_PARENT_JOB else " (an interactive run cannot be killed by a scheduler after packaging)"))''')

    # The packaging-side snapshot is the same in-flight measurement and says so.
    nb.sub(
        '''    # Slurm accounting snapshot lands in the tree before the manifest; the packaging telemetry itself keeps sampling until after the MLflow close and binds through the release index.
    t0 = time.time()
    sacct_env = os.environ.get("SLURM_JOB_ID", "")
    if sacct_env:
        sacct = subprocess.run(["sacct", "-j", sacct_env, "--format=JobID,MaxRSS,CPUTime,Elapsed,State", "-P"], capture_output=True, text=True)
        (run_root / "outputs/logs" / f"sacct_packaging_{args.run_id}.txt").write_text(sacct.stdout)
    step("sacct_snapshot", t0, captured=bool(sacct_env))''',
        '''    # In-flight Slurm snapshot, inside the tree before the manifest so the bundle carries it. It is a snapshot and
    # not accounting: this process is a step of the job it is asking about, so the state reads RUNNING and the exit
    # code does not exist yet. The terminal record is written after the parent leaves the queue by the dependent job
    # run_full.sbatch queued at submission time, and it lands beside the bundle because this manifest is already
    # closed by then; the header written here says so, so a reader of the bundled file is not misled by it.
    t0 = time.time()
    sacct_env = os.environ.get("SLURM_JOB_ID", "")
    accounting_job = os.environ.get("DT_P1_ACCOUNTING_JOB", "")
    if sacct_env:
        sacct = subprocess.run(["sacct", "-j", sacct_env, "--format=JobID,JobName,State,ExitCode,Elapsed,TotalCPU,CPUTime,MaxRSS,MaxVMSize,AllocTRES", "-P"], capture_output=True, text=True)
        header = f"""# in-flight snapshot taken by src/package_run.py from inside job {sacct_env} at {utc_now()}: the state reads RUNNING and
# the exit code is unset, because this process is a step of the job it is querying. Terminal accounting for this
# job is written by job {accounting_job or 'none queued'} into bundles/phase1_{args.run_id}.slurm_accounting.json once the parent leaves the queue.
"""
        (run_root / "outputs/logs" / f"sacct_packaging_{args.run_id}.txt").write_text(header + sacct.stdout)
    step("sacct_snapshot", t0, captured=bool(sacct_env), terminal=False, accounting_job=accounting_job or None)''')
    nb.sub(
        '''                          (run_root / "outputs/logs" / f"sacct_packaging_{args.run_id}.txt", "Slurm accounting snapshot at packaging")):''',
        '''                          (run_root / "outputs/logs" / f"sacct_packaging_{args.run_id}.txt", "in-flight Slurm snapshot at packaging; terminal accounting is the dependent job's record beside the bundle")):''')
    nb.sub(
        '''        "note": "detached attestation: binds the verified bundle to the exports and the packaging report; anything outside the bundle is covered here",''',
        '''        "terminal_accounting_expected": str(bundles / f"phase1_{args.run_id}.slurm_accounting.json"),
        "terminal_accounting_writer_job": os.environ.get("DT_P1_ACCOUNTING_JOB", ""),
        "note": "detached attestation: binds the verified bundle to the exports and the packaging report; anything outside the bundle is covered here. The terminal Slurm accounting is the one record that cannot be bound from this side, because it describes the exit of the job that is still running this script; it cites this index's digest instead",''')

    # The README names where the terminal record lives and what refuses without it.
    nb.sub(
        '''5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job.''',
        '''5. Batch alternative: `sbatch run_full.sbatch` wraps the same steps (notebook, packaging, verification) in one Slurm job, and queues a second one-CPU job behind it with `--dependency=afterany` to record the terminal accounting.
6. Terminal accounting (batch runs): the parent's exit code, peak RSS, CPU time, GPU allocation and per-step states are written to `bundles/phase1_<RUN_ID>.slurm_accounting.json` by `assets/slurm_terminal_accounting.py` after the job leaves the queue. Nothing measured from inside the allocation can carry them: `sacct` called from within a job reports it `RUNNING` with no exit code, and a job the time limit or the out-of-memory handler ends writes nothing at all, which is the case the record exists for. It lands beside the bundle rather than in the run tree because the manifest and `SHA256SUMS` are closed before the parent exits, and `promote.sh` refuses a batch run whose record is missing, non-terminal, or not a clean exit.''')


# --------------------------------------------------------------------------- 9. the static gate in the record
def _gate_docs(nb):
    """Put the test suite and the static gate in the layout and the README, where a member looks for them."""
    nb.sub(
        '''    ("reviews/, phase1_weeks1_2.ipynb, requirements.txt, run_full.sbatch, share.sh", "review evidence source plus the notebook, pinned environment, Slurm entry point, and sharing gate at the folder root"),''',
        '''    ("tests/", "the static gate: unit tests over the notebook's own functions (material math, frames, hulls, image metrics, dispatch), the state graph and document linter, and the promotion gate's refusals, plus integration checks over a completed run tree"),
    ("reviews/, phase1_weeks1_2.ipynb, requirements.txt, ruff.toml, run_full.sbatch, share.sh", "review evidence source plus the notebook, pinned environment, lint settings, Slurm entry point, and sharing gate at the folder root"),''')
    nb.sub(
        '''6. Terminal accounting (batch runs):''',
        '''6. Static gate before submitting anything: `./assets/run_checks.sh` compiles every notebook cell with warnings promoted to errors, resolves names across cells in execution order, checks the checkpoint contract, lints the maintained sources with ruff, and runs the `tests/` suite. It launches no GPU, no container and no Slurm job, so it costs seconds; a run submitted past a failing stage wastes an allocation on a defect the gate already found.
7. Terminal accounting (batch runs):''')


# --------------------------------------------------------------------------- 10. the static gate's own pins
def _gate_pins(nb):
    """Audit the test-and-lint pins too, since the gate that guards the notebook is part of the environment.

    The audit checks the version of every distribution the notebook imports, which is why a drifted cuDF pin
    fails at cell 7. pytest and ruff are imported by nothing here, so their pins were unchecked text: a run
    whose recorded environment claims one linter version while the gate ran another is a reproducibility gap in
    the tooling rather than in the pipeline, but it is still one the file is supposed to close.
    """
    nb.sub(
        '''for _dist in ("nvidia-nvimgcodec-cu13", "nvidia-nvjpeg2k-cu13", "nvidia-nvtiff-cu13"):
    _req_rows.append({"module": "nvidia.nvimgcodec", "distribution": _dist, "installed": ilmd.version(_dist),
                      "pinned": _req_pins.get(_dist.lower(), ""), "match": _req_pins.get(_dist.lower(), "") == ilmd.version(_dist)})''',
        '''for _dist in ("nvidia-nvimgcodec-cu13", "nvidia-nvjpeg2k-cu13", "nvidia-nvtiff-cu13"):
    _req_rows.append({"module": "nvidia.nvimgcodec", "distribution": _dist, "installed": ilmd.version(_dist),
                      "pinned": _req_pins.get(_dist.lower(), ""), "match": _req_pins.get(_dist.lower(), "") == ilmd.version(_dist)})
# The static gate assets/run_checks.sh runs (tests/ under pytest, ruff over the maintained sources) is part of
# this environment even though nothing in the notebook imports it, and an unchecked pin is a version claim
# nobody verified.
for _dist, _used_by in (("pytest", "tests/ suite"), ("ruff", "lint")):
    _installed = ilmd.version(_dist) if ilmd.version(_dist) else ""
    _req_rows.append({"module": f"static gate: {_used_by}", "distribution": _dist, "installed": _installed,
                      "pinned": _req_pins.get(_dist, ""), "match": _req_pins.get(_dist, "") == _installed})''')


def _regression_names(nb):
    """Name the executable test beside each prose regression condition in the week 3 rebuild queue.

    Every queued repair already states the condition that will prove it. For the three contract rules the
    delivered asset fails, that condition is now also a test that exists and runs in seconds on a stage authored
    inside the test, so the handoff can cite a command instead of asking week 3 to invent the check.
    """
    nb.sub(
        '''    "ContractUvPresenceChecker": "the prim carries one of UV_PRIMVAR_NAMES and the contract UV rule passes on the release pass",
    "ContractHandednessChecker": "the prim's world transform determinant is positive and the handedness rule passes with HANDEDNESS_FLIPS_ALLOWED at zero",
    "ContractLabelCoverageChecker": "scene label coverage reaches LABEL_COVERAGE_FLOOR with the prim under exactly one canonical labeled root",''',
        '''    "ContractUvPresenceChecker": "the prim carries one of UV_PRIMVAR_NAMES and the contract UV rule passes on the release pass (rule proven by tests/test_contract_rules.py::test_the_uv_failure_the_delivered_asset_carries_is_reproduced)",
    "ContractHandednessChecker": "the prim's world transform determinant is positive and the handedness rule passes with HANDEDNESS_FLIPS_ALLOWED at zero (rule proven by tests/test_contract_rules.py::test_the_handedness_failure_the_delivered_asset_carries_is_reproduced)",
    "ContractLabelCoverageChecker": "scene label coverage reaches LABEL_COVERAGE_FLOOR with the prim under exactly one canonical labeled root (rule proven by tests/test_contract_rules.py::test_the_label_coverage_failure_the_delivered_asset_carries_is_reproduced)",''')
    nb.sub(
        '''    "note": "no measurement of its own; every column is carried from the geometry audit, the validator inventory, the semantics layer or the component instance identity, so the handoff and the report cannot disagree",''',
        '''    "note": "no measurement of its own; every column is carried from the geometry audit, the validator inventory, the semantics layer or the component instance identity, so the handoff and the report cannot disagree",
    "rule_regression_suite": "tests/test_contract_rules.py: the three contract rules this queue is scoped from are exercised on stages authored in the test, one conforming and one per defect, through the same usd_validation_nvidia engine this run used, so a week-3 edit that turns a rule green without repairing geometry fails the suite",''')


def apply(nb):
    _provenance(nb)
    _regression_names(nb)
    _ids(nb)
    _experiments(nb)
    _graph(nb)
    _prose(nb)
    _lint(nb)
    _hygiene(nb)
    _accounting(nb)
    _gate_docs(nb)
    _gate_pins(nb)
