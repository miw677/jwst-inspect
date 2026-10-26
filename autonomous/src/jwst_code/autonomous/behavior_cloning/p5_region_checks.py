"""Check a published BC model on the real component planner: fixed launches and in-flight component commands.

region_static launches every component region; region_dynamic flies four command flows that start, pause, retreat
from or switch a component task in flight. Both fly ordinary Live configurations (never a flight experiment) through
the injected native runner's run_live_flights: the teacher first, the model only where its teacher passed. This
module owns the cases, the flow state machine that interface/isaac/region_flow_driver.py steps inside the flight,
and the judgement of the recorded gate, task history and flow receipt; it imports no interface or platform module.
Read in order: constants and flows, RegionFlow, case judgements, the two evaluators, shared helpers.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

from autonomous.environment.definitions import MANEUVER_EVENT_FIELDS
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.p5_validate_flight import (
    REGION_CHECK_PREREQUISITES, REGION_CHECKS, model_command_support, model_lineage, seen_seeds,
)
from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint, raise_if_stopping, scientific_options


# Control steps (1600 s) per check flight. The slowest region (MLI) took the 2026-10-15 Scripted teacher 787 s, a
# tuned teacher inspects up to ~16 % slower than the defaults, and the abort and two-region flows add their legs.
REGION_CHECK_STEPS = 16000
REGION_CHECK_SEEDS = (50, 51)      # shifted together by SEED_SHIFT until none trained or evaluated the model
REGION_COVERAGE_TARGET = .95       # the only component target a BC model is checked (and later commanded) at
SEED_SHIFT = 1000
CHECK_POLICIES = ("teacher", "bc")
REGION_CHECK_SCHEMA = "jwst-bc-region-check-v1"
# region_static_check.json, region_dynamic_check.json: the receipt each check writes into its validate folder
REGION_CHECK_RECEIPTS = {name: f"{name}_check.json" for name in REGION_CHECKS}
REGION_FLOW_SCHEMA = "jwst-region-flow-v1"
REGION_FLOW_RECEIPT_SCHEMA = "jwst-region-flow-receipt-v1"
REGION_FLOW_RECEIPT = "region_flow_receipt.json"   # the driver writes RegionFlow.receipt() beside the flight's gate
# The records of a finished check flight's metrics directory that judge_flight reads (a flow receipt if any).
JUDGED_RECORDS = ("status.json", "gate.json", "inspection_tasks.json", REGION_FLOW_RECEIPT)
# Every flow starts on the quick Mirror (51-78 s for the 2026-10-15 teacher); the switch goes on to the Solar Array.
FLOW_REGION, NEIGHBOUR_REGION = "mirror", "solar_array"
ACKNOWLEDGEMENT_STEPS = 200        # a sent command must be acknowledged by the worker within this many steps
FLOW_COMMANDS = ("hover", "continue_inspection", "abort", "return_to_inspect", "inspection_task")
# Stage conditions, all read at a control boundary: flight state keys, steps in the stage and events since it began.
FLOW_CONDITIONS = ("phase", "inspection_mode", "min_stage_steps", "visit_observed", "visit_coverage_below",
                   "task_completed", "new_task", "event")
FLOW_EVENT_FIELDS = (*MANEUVER_EVENT_FIELDS, "inspection_task_completed_event", "region_visit_completed_event")
RETREAT_PHASES = ("abort", "outer_orbit", "return")      # component coverage is measured only in Inspect and Hover
SNAPSHOT_KEYS = ("phase", "inspection_mode", "inspection_task_id", "inspection_task_status", "region_visit_id",
                 "region_visit_observed_count", "region_visit_coverage", "whole_sample_coverage", "active_region")


def _task(regions):
    """An in-flight component task at the checked coverage target (the client gate refuses others for BC)."""
    return {"command": "inspection_task", "parameters": {
        "mode": "segment_total_nbv", "regions": list(regions), "coverage_target": REGION_COVERAGE_TARGET}}


_PARTIAL = {"phase": "inspect", "visit_observed": True, "visit_coverage_below": REGION_COVERAGE_TARGET}
_COMPLETED = {"name": "done", "when": {"task_completed": True, "event": "hover_completed_event"}}
# Each stage holds when all of its conditions hold; its command (if any) is sent once and acknowledged before the
# next stage begins. A flow passes when its last stage held; tasks are judged afterwards from the recorded gate.
REGION_FLOWS = {
    "total_then_region": {"initial_regions": None, "stages": [
        {"name": "total", "when": {"phase": "inspect", "inspection_mode": "total_nbv", "min_stage_steps": 300},
         "send": _task([FLOW_REGION])},
        _COMPLETED]},
    "region_hover_continue": {"initial_regions": [FLOW_REGION], "stages": [
        {"name": "partial", "when": _PARTIAL, "send": {"command": "hover", "parameters": {}}},
        {"name": "held", "when": {"phase": "hover", "event": "hover_completed_event"},
         "send": {"command": "continue_inspection", "parameters": {}}},
        {"name": "resumed", "when": {"phase": "inspect", "event": "hover_inspect_completed_event"}},
        _COMPLETED]},
    "region_abort_return": {"initial_regions": [FLOW_REGION], "stages": [
        {"name": "partial", "when": _PARTIAL, "send": {"command": "abort", "parameters": {}}},
        {"name": "outer", "when": {"phase": "outer_orbit", "event": "abort_completed_event"},
         "send": {"command": "return_to_inspect", "parameters": {}}},
        {"name": "returned", "when": {"phase": "inspect", "event": "return_completed_event"}},
        _COMPLETED]},
    "completion_to_neighbour": {"initial_regions": [FLOW_REGION], "stages": [
        {"name": "first_done", "when": {"phase": "hover", "task_completed": True, "event": "hover_completed_event"},
         "send": _task([NEIGHBOUR_REGION])},
        {"name": "second", "when": {"new_task": True}},
        _COMPLETED]},
}


def region_flow(name):
    """The flow file one dynamic case hands to its native flight (JWST_REGION_FLOW)."""
    if name not in REGION_FLOWS:
        raise ValueError(f"Unknown region flow: {name}")
    return {"schema": REGION_FLOW_SCHEMA, "name": name, **deepcopy(REGION_FLOWS[name])}


def validate_region_flow(flow):
    """Return an owned flow definition; reject unknown commands, conditions, regions or duplicate stages."""
    if not isinstance(flow, dict) or flow.get("schema") != REGION_FLOW_SCHEMA or set(flow) != {
            "schema", "name", "initial_regions", "stages"} or not isinstance(flow["name"], str):
        raise ValueError(f"Expected a {REGION_FLOW_SCHEMA} flow with name, initial_regions and stages")
    initial = flow["initial_regions"]
    if initial is not None and (not isinstance(initial, list) or not initial
                                or any(region not in SEGMENT_REGIONS for region in initial)):
        raise ValueError("initial_regions must be null (Total) or component region names")
    stages = flow["stages"]
    if not isinstance(stages, list) or not stages:
        raise ValueError("A region flow needs at least one stage")
    for stage in stages:
        if (not isinstance(stage, dict) or set(stage) - {"name", "when", "send"}
                or not isinstance(stage.get("when"), dict) or not stage["when"]
                or set(stage["when"]) - set(FLOW_CONDITIONS)):
            raise ValueError(f"Each flow stage needs a name and conditions from {FLOW_CONDITIONS}")
        send = stage.get("send")
        if send is not None and (not isinstance(send, dict) or set(send) != {"command", "parameters"}
                                 or send["command"] not in FLOW_COMMANDS or not isinstance(send["parameters"], dict)):
            raise ValueError(f"A stage sends one of {FLOW_COMMANDS} with a parameters object")
    names = [stage.get("name") for stage in stages]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Flow stage names must be unique")
    return deepcopy(flow)


class RegionFlow:
    """Step one dynamic check flow from flight state at control boundaries; its caller sends the commands.

    The driver calls, per control step k: observe(row k) from on_step_end, then from on_step_start(k)
    acknowledge(...) once the worker answered the pending command, then next_command(k, flight_state()) and sends a
    returned (command, parameters) with FlightControl.request; fail(reason) when the client gate refuses it, and
    finish(completed) at the episode end. A stage's events must come from rows after the stage began. Pure: no
    files, clocks or flight access; receipt() is the JSON the driver writes as REGION_FLOW_RECEIPT.
    """

    def __init__(self, flow):
        """Start at the first stage of a validated flow definition (region_flow output or its JSON copy)."""
        self.definition = validate_region_flow(flow)
        self.name, self.stages = self.definition["name"], self.definition["stages"]
        self.index, self.stage_started, self.reference_task = 0, 0, None
        self.pending = self.failure = self.completed = None
        self.commands, self.snapshots, self.retreat_visits = [], {}, []
        self.events = set()          # (row step, event name)

    @property
    def active(self):
        """Whether stages remain and nothing failed."""
        return self.failure is None and self.index < len(self.stages)

    @property
    def done(self):
        """Whether the last stage held without a failure."""
        return self.failure is None and self.index == len(self.stages)

    def observe(self, row):
        """Record one completed control step's true events (a recorded telemetry row)."""
        self.events.update((int(row["step"]), name) for name in FLOW_EVENT_FIELDS if row.get(name))

    def next_command(self, step, state):
        """Return (command, parameters) to send at boundary step, or None; command-free stages advance at once.

        state is the boundary's flight_state(); events come from the rows fed through observe.
        """
        if state.get("phase") in RETREAT_PHASES:
            visit = [state.get(key) for key in ("inspection_task_id", "region_visit_id", "region_visit_observed_count")]
            if visit not in self.retreat_visits:
                self.retreat_visits.append(visit)
        if self.pending is not None and step - self.pending["sent_step"] > ACKNOWLEDGEMENT_STEPS:
            self.fail(f"No acknowledgement of {self.pending['command']} within {ACKNOWLEDGEMENT_STEPS} steps")
        while self.active and self.pending is None:
            stage = self.stages[self.index]
            if not self._holds(stage["when"], step, state):
                return None
            snapshot = {"step": int(step), **{key: state.get(key) for key in SNAPSHOT_KEYS}}
            self.snapshots[stage["name"]] = snapshot
            if stage.get("send"):
                self.reference_task = state.get("inspection_task_id")
                self.pending = {"stage": stage["name"], **deepcopy(stage["send"]), "sent_step": int(step),
                                "state": snapshot}
                return stage["send"]["command"], deepcopy(stage["send"]["parameters"])
            self._advance(step)
        return None

    def acknowledge(self, step, accepted, reason=""):
        """Record the worker's answer to the pending command; acceptance starts the next stage at this step."""
        if self.pending is None:
            raise ValueError("No region flow command is waiting for an acknowledgement")
        record = {**self.pending, "acknowledged_step": int(step), "accepted": accepted is True, "reason": reason or ""}
        self.pending = None
        self.commands.append(record)
        if record["accepted"]:
            self._advance(step)
        else:
            self.fail(f"The worker rejected {record['command']}: {reason}")

    def fail(self, reason):
        """End the flow with a reason (client gate refusal, missing acknowledgement); a pending command is kept."""
        if self.pending is not None:
            self.commands.append({**self.pending, "acknowledged_step": None, "accepted": False, "reason": str(reason)})
            self.pending = None
        if self.active:
            self.failure = str(reason)

    def finish(self, completed):
        """Record how the episode ended; a flow still waiting for a stage fails there."""
        self.completed = bool(completed)
        if self.active:
            self.fail(f"The flight ended at flow stage {self.stages[self.index]['name']}")

    def receipt(self):
        """The JSON flow evidence dynamic_case_result judges."""
        return {"schema": REGION_FLOW_RECEIPT_SCHEMA, "flow": self.name, "done": self.done, "failure": self.failure,
                "stage": self.stages[self.index]["name"] if self.index < len(self.stages) else None,
                "flight_completed": self.completed, "commands": deepcopy(self.commands),
                "pending": deepcopy(self.pending), "snapshots": deepcopy(self.snapshots),
                "retreat_visits": deepcopy(self.retreat_visits),
                "events": [{"step": step, "name": name} for step, name in sorted(self.events)]}

    def _holds(self, when, step, state):
        """Whether every condition of a stage holds at this boundary."""
        task = state.get("inspection_task_id")
        coverage = state.get("region_visit_coverage")
        values = {
            "phase": lambda value: state.get("phase") == value,
            "inspection_mode": lambda value: state.get("inspection_mode") == value,
            "min_stage_steps": lambda value: step - self.stage_started >= value,
            "visit_observed": lambda value: ((state.get("region_visit_observed_count") or 0) > 0) is value,
            "visit_coverage_below": lambda value: _finite(coverage) and coverage < value,
            "task_completed": lambda value: (state.get("inspection_task_status") == "completed") is value,
            # A task other than the one active when the previous command was sent (FlightControl replaces it).
            "new_task": lambda value: (type(task) is int and task > 0 and task != self.reference_task) is value,
            "event": lambda value: any(name == value and event_step > self.stage_started
                                       for event_step, name in self.events),
        }
        return all(values[name](value) for name, value in when.items())

    def _advance(self, step):
        """Begin the next stage at this boundary; only later rows' events count for it."""
        self.index += 1
        self.stage_started = int(step)


def static_case_result(status, gate, tasks, region):
    """Judge one component launch from its status.json, gate.json and inspection_tasks.json.

    The flight completed its budget with zero safety events, the common and regional gate sections passed and the
    flight ran exactly one task whose only visit is the requested region (the 2026-10-15 native acceptance rule).
    """
    sections = gate.get("sections") or {}
    common, regional = sections.get("common") or {}, sections.get("regional") or {}
    rows = regional.get("tasks") or []
    visits = [visit for row in rows for visit in row.get("visits") or []]
    checks = {"flight_completed": status.get("state") == "completed", "no_safety_event": _safe(gate),
              "common_passed": common.get("passed") is True, "regional_passed": regional.get("passed") is True,
              "one_task_for_region": len(rows) == 1 and [visit.get("region") for visit in visits] == [region]}
    single = rows[0] if len(rows) == 1 else {}
    return _result(checks, coverage=visits[0].get("coverage") if len(visits) == 1 else None,
                   completion_view_step=_completion_view(tasks, single).get("step"),
                   completion_hover_settled=(single.get("checks") or {}).get("completion_hover_settled"))


def dynamic_case_result(status, gate, tasks, receipt, flow):
    """Judge one command flow: completed flight, zero safety events, every command accepted, the flow done, each
    expected task passed with a settled completion Hover (per task, not the section verdict) and its flow checks."""
    flow = validate_region_flow(flow)
    rows = ((gate.get("sections") or {}).get("regional") or {}).get("tasks") or []
    snapshots, commands = receipt.get("snapshots") or {}, receipt.get("commands") or []
    sends = sum(bool(stage.get("send")) for stage in flow["stages"])
    expected = ([flow["initial_regions"]] if flow["initial_regions"] else []) + [
        stage["send"]["parameters"]["regions"] for stage in flow["stages"]
        if (stage.get("send") or {}).get("command") == "inspection_task"]
    regions = [sorted(visit.get("region") for visit in row.get("visits") or []) for row in rows]
    checks = {"flight_completed": status.get("state") == "completed", "no_safety_event": _safe(gate),
              "flow_completed": receipt.get("flow") == flow["name"] and receipt.get("done") is True,
              "commands_accepted": len(commands) == sends and all(item.get("accepted") is True for item in commands),
              "tasks_passed": regions == [sorted(names) for names in expected] and all(
                  row.get("passed") is True and (row.get("checks") or {}).get("completion_hover_settled") is True
                  for row in rows)}
    partial, done = _visit(snapshots.get("partial")), _visit(snapshots.get("done"))
    if flow["name"] == "total_then_region":
        before = snapshots.get("total") or {}
        checks["total_before_task"] = (before.get("phase") == "inspect" and before.get("inspection_mode") == "total_nbv"
                                       and _finite(before.get("whole_sample_coverage"))
                                       and before["whole_sample_coverage"] > 0)
    elif flow["name"] == "region_hover_continue":
        checks["same_visit_after_hover"] = partial is not None and partial == done and "resumed" in snapshots
    elif flow["name"] == "region_abort_return":
        retreat = receipt.get("retreat_visits") or []
        checks["visit_frozen_in_retreat"] = (len(retreat) == 1 and partial is not None
                                             and tuple(retreat[0][:2]) == partial)
        checks["same_visit_after_return"] = partial is not None and partial == done
    elif flow["name"] == "completion_to_neighbour":
        switch = next((item for item in commands if item.get("stage") == "first_done"), {})
        state = switch.get("state") or {}
        checks["switched_from_completed_hover"] = (state.get("phase") == "hover"
                                                   and state.get("inspection_task_status") == "completed")
    return _result(checks, flow=flow["name"], failure=receipt.get("failure"),
                   task_coverage=[[visit.get("coverage") for visit in row.get("visits") or []] for row in rows],
                   completion_hover_settled=[(row.get("checks") or {}).get("completion_hover_settled") for row in rows])


def judge_flight(case, metrics):
    """Judge one check case's finished flight from the JUDGED_RECORDS in its metrics directory (missing ones are {})."""
    metrics = Path(metrics)
    status, gate, tasks = (read_json(metrics / name, {}) for name in JUDGED_RECORDS[:3])
    if case["flow"] is None:
        return static_case_result(status, gate, tasks, case["regions"][0])
    return dynamic_case_result(status, gate, tasks, read_json(metrics / REGION_FLOW_RECEIPT, {}), case["flow"])


def assess_region_static(reference, teacher_reference, options, folder, *, services):
    """Launch every component region at the check seeds; the model qualifies when every case passes."""
    return _assess_region_check("region_static", reference, teacher_reference, options, folder, services=services)


def assess_region_dynamic(reference, teacher_reference, options, folder, *, services):
    """Fly every command flow at the check seeds; the model qualifies when every case passes."""
    return _assess_region_check("region_dynamic", reference, teacher_reference, options, folder, services=services)


def region_check_plan(purpose, seeds=REGION_CHECK_SEEDS):
    """The fixed cases of one check: every region (static) or every flow (dynamic), each at every seed."""
    if purpose == "region_static":
        return [{"name": f"{region}_{seed}", "seed": seed, "regions": [region], "flow": None}
                for region in SEGMENT_REGIONS for seed in seeds]
    if purpose == "region_dynamic":
        return [{"name": f"{name}_{seed}", "seed": seed, "regions": deepcopy(REGION_FLOWS[name]["initial_regions"]),
                 "flow": region_flow(name)} for name in REGION_FLOWS for seed in seeds]
    raise ValueError(f"Unknown region check: {purpose}")


def region_check_workload(purpose):
    """Flights of one check: every core case, flown by each check policy (the teacher, then the model)."""
    cases = len(region_check_plan(purpose))
    return {"cases": cases, "flights": len(CHECK_POLICIES) * cases, "steps": REGION_CHECK_STEPS}


def component_flight_fields(regions):
    """The Live inspection fields of a component (Segment NBV) flight on the given regions.

    Such a flight records the eight-region history, continues to its completion Hover and uses the checked target.
    """
    return {"inspection_mode": "segment_total_nbv", "region_history_enabled": True, "segment_regions": list(regions),
            "continuous": True, "segment_coverage_target": REGION_COVERAGE_TARGET}


def check_flight(case, policy, model=None, *, teacher=None, steps=REGION_CHECK_STEPS):
    """The ordinary Live flight one check case asks the native runner for, apart from its directory.

    A check names the published model, whose lineage gives either policy; Stage S (region_flow_driver) names an
    exported teacher instead, before any model exists, and may choose its own step budget.
    """
    if (model is None) == (teacher is None):
        raise ValueError("A check flight names one model or one teacher")
    source = {"model": str(model)} if teacher is None else {"teacher": str(teacher)}
    return {**source, "policy": policy, "seed": case["seed"], "steps": steps,
            "region_history": True, "inspection_mode": "segment_total_nbv" if case["regions"] else "total_nbv",
            "segment_regions": deepcopy(case["regions"]), "flow": deepcopy(case["flow"])}


def check_seeds(forbidden, seeds=REGION_CHECK_SEEDS):
    """Shift the check seeds together until none trained, validated or searched the model (as Stage 5 does)."""
    forbidden = set(forbidden)
    while forbidden & set(seeds):
        seeds = tuple(seed + SEED_SHIFT for seed in seeds)
    if max(seeds) > 2147483647:
        raise ValueError("No unused region check seed remains")
    return seeds


def _assess_region_check(purpose, reference, teacher_reference, options, folder, *, services):
    """Fly the teacher on every case, then the model where its teacher passed; commit each flight, then the receipt.

    The receipt also records the model's capability states when the check began and the REGION_CHECK_PREREQUISITES
    that had not passed then; they describe the check's background and never change its judgement.
    """
    model, context, teacher_reference, teacher = model_lineage(reference, teacher_reference, services=services,
                                                               before="a region check")
    seeds = check_seeds(seen_seeds(context, read_json(model / "training_report.json"),
                                   read_json(teacher / "settings.json")))
    cases = region_check_plan(purpose, seeds)
    folder = Path(folder)
    checkpoint = StageCheckpoint(folder, {"stage": purpose, "model": reference, "teacher": teacher_reference,
        "cases": cases, "steps": REGION_CHECK_STEPS, "options": scientific_options(options)},
        resume=options.get("resume", False))
    completed = checkpoint.load("completed")
    if completed is not None:
        return completed
    background = checkpoint.load("background")
    if background is None:
        # Committed once, so a resumed check keeps the states it started from.
        states = model_command_support(model)["capabilities"]
        background = {"capabilities_at_check": states, "prerequisites_not_passed": [
            name for name in REGION_CHECK_PREREQUISITES[purpose] if states[name] != "passed"]}
        checkpoint.commit("background", background)
    runner = services.runner_factory({"flight_backend": "process", "resume": options.get("resume", False),
                                      "timeout_seconds": options.get("wall_minutes", 240) * 60}, runtime_args=())
    results = {}
    for policy in CHECK_POLICIES:
        raise_if_stopping()
        flown = [index for index in range(len(cases)) if policy == "teacher" or results["teacher"][index]["passed"]]
        results[policy] = _fly(policy, cases, flown, model, runner, checkpoint, folder)
    rows = []
    for index, case in enumerate(cases):
        teacher_result, bc_result = results["teacher"][index], results["bc"].get(index)
        rows.append({"name": case["name"], "seed": case["seed"], "regions": case["regions"],
                     "flow": case["flow"]["name"] if case["flow"] else None,
                     "status": ("teacher_failed" if not teacher_result["passed"] else
                                "passed" if bc_result["passed"] else "failed"),
                     "teacher": teacher_result, "bc": bc_result})
    group = "flows_passed" if purpose == "region_dynamic" else "regions_passed"
    names = list(REGION_FLOWS) if purpose == "region_dynamic" else list(SEGMENT_REGIONS)
    passed = {name: all(row["status"] == "passed" for row in rows if (row["flow"] or row["regions"][0]) == name)
              for name in names}
    teacher_failed = sum(row["status"] == "teacher_failed" for row in rows)
    bc_failed = sum(row["status"] == "failed" for row in rows)
    qualified = not teacher_failed and not bc_failed
    reason = "; ".join(
        ([f"Teacher failed {teacher_failed} of {len(rows)} cases, which the model did not fly"]
         if teacher_failed else [])
        + ([f"Model failed {bc_failed} of {len(rows) - teacher_failed} flown cases"] if bc_failed else []))
    config = read_json(model / "bc_run_config.json", {})
    receipt = {"schema": REGION_CHECK_SCHEMA, "purpose": purpose, "flight_backend": "process",
               "model": reference, "teacher": teacher_reference, "scene_mode": config.get("group1_scene_mode"),
               "seeds": list(seeds), "steps": REGION_CHECK_STEPS, "coverage_target": REGION_COVERAGE_TARGET,
               "cases": rows, group: passed, "teacher_passed": len(rows) - teacher_failed,
               "bc_passed": sum(row["status"] == "passed" for row in rows), "qualified": qualified, "reason": reason,
               **background}
    path = folder / REGION_CHECK_RECEIPTS[purpose]
    atomic_json(path, receipt)
    checkpoint.commit("completed", receipt, artifact_paths=[path])
    return receipt


def _fly(policy, cases, indices, model, runner, checkpoint, folder):
    """Fly one policy's uncommitted cases as ordinary Live flights; commit each flight's judgement when it ends."""
    results = {index: checkpoint.load(f"{policy}_{cases[index]['name']}") for index in indices}
    pending = [index for index in indices if results[index] is None]
    flights = []
    for index in pending:
        case = cases[index]
        flights.append({"directory": str(_attempt_directory(folder / policy / case["name"])),
                        **check_flight(case, policy, model)})

    def finished(position):
        """Judge and commit one finished flight (the runner may call this from its worker threads)."""
        index = pending[position]
        if results[index] is None:
            results[index] = _commit_flight(checkpoint, f"{policy}_{cases[index]['name']}",
                                            Path(flights[position]["directory"]), cases[index])

    if flights:
        runner.run_live_flights(flights, on_finished=finished)
        for position in range(len(flights)):
            finished(position)
    return results


def _commit_flight(checkpoint, name, directory, case):
    """Judge one flight from its metrics directory and pin the records the judgement read."""
    records = directory / "metrics"
    result = {**judge_flight(case, records), "directory": str(directory)}
    checkpoint.commit(name, result, artifact_paths=[records / file for file in JUDGED_RECORDS
                                                    if (records / file).is_file()])
    return result


def _attempt_directory(parent):
    """A fresh attempt directory name for an uncommitted flight; earlier attempts stay as evidence."""
    parent.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name[8:]) for path in parent.glob("attempt_*") if path.name[8:].isdigit()]
    return parent / f"attempt_{max(numbers, default=0) + 1:03d}"


def _result(checks, **details):
    """A case verdict: passed only when every check is exactly True, with the names of the checks that were not."""
    return {"passed": all(value is True for value in checks.values()),
            "failed_checks": [name for name, value in checks.items() if value is not True], "checks": checks, **details}


def _safe(gate):
    """Zero recorded safety failures and contact steps."""
    return gate.get("safety_failed") is False and gate.get("collision_steps", 0) == 0


def _visit(snapshot):
    """The (task, visit) identity a snapshot recorded, or None."""
    if not snapshot or snapshot.get("inspection_task_id") in (None, 0):
        return None
    return snapshot.get("inspection_task_id"), snapshot.get("region_visit_id")


def _completion_view(tasks, row):
    """The recorded completion view of a gate task row's first visit (inspection_tasks.json), or {}."""
    for task in tasks.get("tasks") or []:
        if task.get("inspection_task_id") == row.get("inspection_task_id") and task.get("visits"):
            return task["visits"][0].get("completion_view") or {}
    return {}


def _finite(value):
    """A finite real number (not bool)."""
    return type(value) in (int, float) and math.isfinite(value)
