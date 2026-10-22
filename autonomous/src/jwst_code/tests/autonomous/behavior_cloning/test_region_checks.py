"""Region checks on explicit records: the flow state machine, case judgements and both evaluators with a runner
double. No native flight, planner decision or Isaac process is claimed."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from autonomous.behavior_cloning import p5_region_checks as checks
from autonomous.behavior_cloning.p1_automl_search import example_settings
from autonomous.behavior_cloning.p5_region_checks import (
    REGION_CHECK_RECEIPTS, REGION_FLOW_RECEIPT, REGION_FLOWS, RegionFlow, check_seeds, dynamic_case_result,
    region_check_plan, region_flow, static_case_result, validate_region_flow,
)
from autonomous.behavior_cloning.p5_validate_flight import CAPABILITIES
from autonomous.behavior_cloning.workflow import WorkflowServices, artifact_reference
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.learning_requests import validate_learning_settings
from tests.autonomous.behavior_cloning.fixtures import exported_teacher, saved_bc_model


def state(**values):
    """One boundary's flight_state() fields the flows read: a fresh Mirror visit in automatic Inspect."""
    return {"phase": "inspect", "inspection_mode": "segment_total_nbv", "inspection_task_id": 1,
            "inspection_task_status": "active", "region_visit_id": 1, "region_visit_observed_count": 0,
            "region_visit_coverage": 0.0, "whole_sample_coverage": .1, "active_region": "mirror", **values}


def drive(name, timeline, *, accept=True):
    """Step a flow like region_flow_driver: row k feeds observe, boundary k acknowledges then asks for a command.

    timeline[k] = (boundary state, events of row k); the worker acknowledges a command one boundary after it was sent.
    """
    flow = RegionFlow(json.loads(json.dumps(region_flow(name))))      # the flow reaches the flight as a JSON file
    sent = []
    for step, (boundary, events) in enumerate(timeline):
        if step:
            flow.observe({"step": step, **dict.fromkeys(events, True)})
        if flow.pending is not None and step > flow.pending["sent_step"]:
            flow.acknowledge(step, accept, "" if accept else "fixture refusal")
        command = flow.next_command(step, boundary)
        if command:
            sent.append((step, command[0]))
    flow.finish(True)
    return flow, sent


def hover_continue_timeline():
    return [(state(), ()),
            (state(region_visit_observed_count=12, region_visit_coverage=.02), ()),        # partial: Hover
            (state(phase="hover", region_visit_observed_count=14), ()),
            (state(phase="hover", region_visit_observed_count=15), ("hover_completed_event",)),   # held: Continue
            (state(region_visit_observed_count=15), ()),
            (state(region_visit_observed_count=60), ("hover_inspect_completed_event",)),       # resumed
            (state(phase="hover", inspection_task_status="completed", region_visit_observed_count=490),
             ("inspection_task_completed_event",)),
            (state(phase="hover", inspection_task_status="completed", region_visit_observed_count=490),
             ("hover_completed_event",))]                                                    # done


def regional_gate(*regions, safe=True, settled=True, passed=True):
    """gate.json of one flight whose component tasks visited the given region lists, in order."""
    tasks = [{"inspection_task_id": index, "passed": passed, "checks": {"completion_hover_settled": settled},
              "visits": [{"region": region, "coverage": .96} for region in names]}
             for index, names in enumerate(regions, 1)]
    return {"safety_failed": not safe, "collision_steps": 0, "sections": {
        "common": {"passed": safe}, "regional": {"passed": passed, "task_count": len(tasks), "tasks": tasks}}}


COMPLETED = {"state": "completed"}


def test_flow_sends_each_command_once_waits_for_acknowledgement_and_counts_only_later_events():
    flow, sent = drive("region_hover_continue", hover_continue_timeline())
    assert sent == [(1, "hover"), (3, "continue_inspection")]
    receipt = flow.receipt()
    assert receipt["done"] is True and receipt["failure"] is None and receipt["stage"] is None
    assert [(item["stage"], item["sent_step"], item["acknowledged_step"], item["accepted"])
            for item in receipt["commands"]] == [("partial", 1, 2, True), ("held", 3, 4, True)]
    assert receipt["snapshots"]["done"]["step"] == 7 and receipt["schema"] == "jwst-region-flow-receipt-v1"
    assert json.loads(json.dumps(receipt)) == receipt
    assert dynamic_case_result(COMPLETED, regional_gate(["mirror"]), {}, receipt,
                               region_flow("region_hover_continue"))["passed"] is True
    # The manual Hover's completion event (row 3) belongs to an earlier stage: without the completion Hover's own
    # event the flow never reaches done.
    stale = hover_continue_timeline()
    stale[7] = (stale[7][0], ())
    flow, _ = drive("region_hover_continue", stale)
    assert flow.receipt()["stage"] == "done" and "ended at flow stage done" in flow.failure


def test_flow_failures_are_recorded_for_refusals_missing_acknowledgements_and_unfinished_flights():
    flow, sent = drive("region_hover_continue", hover_continue_timeline(), accept=False)
    assert sent == [(1, "hover")] and "rejected hover" in flow.failure
    assert flow.receipt()["commands"][0]["accepted"] is False
    gate_refusal = RegionFlow(region_flow("region_abort_return"))
    assert gate_refusal.next_command(0, state(region_visit_observed_count=3, region_visit_coverage=.01))[0] == "abort"
    gate_refusal.fail("client_gate: abort is not available for this flight")
    assert gate_refusal.receipt()["commands"][0]["reason"].startswith("client_gate")
    assert gate_refusal.next_command(1, state()) is None and not gate_refusal.done
    silent = RegionFlow(region_flow("region_abort_return"))
    silent.next_command(0, state(region_visit_observed_count=3, region_visit_coverage=.01))
    for step in range(1, checks.ACKNOWLEDGEMENT_STEPS + 2):
        silent.next_command(step, state())
    assert "No acknowledgement of abort" in silent.failure
    unfinished = RegionFlow(region_flow("total_then_region"))
    for step in range(299):
        assert unfinished.next_command(step, state(inspection_mode="total_nbv", inspection_task_id=0)) is None
    unfinished.finish(True)
    assert "ended at flow stage total" in unfinished.failure
    with pytest.raises(ValueError, match="waiting"):
        RegionFlow(region_flow("total_then_region")).acknowledge(1, True)


def test_abort_return_flow_records_the_visit_it_left_during_the_retreat():
    """Rows fed through observe carry the retreat's events; the receipt keeps the visit seen while away."""
    timeline = [(state(region_visit_observed_count=5, region_visit_coverage=.01), ()),
                (state(phase="abort", region_visit_observed_count=6), ()),
                (state(phase="outer_orbit", region_visit_observed_count=6), ("abort_completed_event",)),
                (state(phase="return", region_visit_observed_count=6), ()),
                (state(region_visit_observed_count=6), ("return_completed_event",)),
                (state(phase="hover", inspection_task_status="completed"), ()),
                (state(phase="hover", inspection_task_status="completed"), ("hover_completed_event",))]
    flow, sent = drive("region_abort_return", timeline)
    assert sent == [(0, "abort"), (2, "return_to_inspect")] and flow.done
    receipt = flow.receipt()
    assert receipt["retreat_visits"] == [[1, 1, 6]]
    assert dynamic_case_result(COMPLETED, regional_gate(["mirror"]), {}, receipt,
                               region_flow("region_abort_return"))["passed"] is True
    # Coverage that kept growing during the retreat is not a frozen visit.
    receipt["retreat_visits"].append([1, 1, 7])
    result = dynamic_case_result(COMPLETED, regional_gate(["mirror"]), {}, receipt, region_flow("region_abort_return"))
    assert result["failed_checks"] == ["visit_frozen_in_retreat"]


def test_switch_and_total_flows_require_their_own_evidence():
    switch = [(state(), ()),
              (state(phase="hover", inspection_task_status="completed"), ("hover_completed_event",)),   # first_done
              (state(phase="hover", inspection_task_id=2, active_region="solar_array"), ()),           # second
              (state(inspection_task_id=2, active_region="solar_array"), ()),
              (state(phase="hover", inspection_task_id=2, inspection_task_status="completed"),
               ("hover_completed_event",))]
    flow, sent = drive("completion_to_neighbour", switch)
    assert sent == [(1, "inspection_task")] and flow.done
    receipt = flow.receipt()
    assert receipt["commands"][0]["parameters"] == {"mode": "segment_total_nbv", "regions": ["solar_array"],
                                                    "coverage_target": .95}
    neighbour = region_flow("completion_to_neighbour")
    assert dynamic_case_result(COMPLETED, regional_gate(["mirror"], ["solar_array"]), {}, receipt, neighbour)["passed"]
    single = dynamic_case_result(COMPLETED, regional_gate(["mirror"]), {}, receipt, neighbour)
    assert single["failed_checks"] == ["tasks_passed"]
    unsettled = dynamic_case_result(COMPLETED, regional_gate(["mirror"], ["solar_array"], settled=False), {},
                                    receipt, neighbour)
    assert unsettled["failed_checks"] == ["tasks_passed"]
    total = [(state(inspection_mode="total_nbv", inspection_task_id=0, whole_sample_coverage=.2), ())] * 301 + [
        (state(), ()), (state(phase="hover", inspection_task_status="completed"), ("hover_completed_event",))]
    flow, sent = drive("total_then_region", total)
    assert sent == [(300, "inspection_task")] and flow.done
    gate = regional_gate(["mirror"])
    assert dynamic_case_result(COMPLETED, gate, {}, flow.receipt(), region_flow("total_then_region"))["passed"]
    receipt = flow.receipt()
    receipt["snapshots"]["total"]["whole_sample_coverage"] = None
    blind = dynamic_case_result(COMPLETED, gate, {}, receipt, region_flow("total_then_region"))
    assert blind["failed_checks"] == ["total_before_task"]
    unsafe = dynamic_case_result({"state": "stopped"}, regional_gate(["mirror"], safe=False), {}, flow.receipt(),
                                 region_flow("total_then_region"))
    assert unsafe["failed_checks"] == ["flight_completed", "no_safety_event"]


def test_flow_definitions_are_validated_and_cover_the_four_flows():
    assert list(REGION_FLOWS) == ["total_then_region", "region_hover_continue", "region_abort_return",
                                  "completion_to_neighbour"]
    for name in REGION_FLOWS:
        assert validate_region_flow(region_flow(name)) == region_flow(name)
    for mutate, message in ((lambda flow: flow.update(schema="old"), "Expected"),
                            (lambda flow: flow["stages"][0]["when"].update(speed=1), "conditions"),
                            (lambda flow: flow["stages"][0]["send"].update(command="close_up"), "sends one of"),
                            (lambda flow: flow["stages"].append(deepcopy(flow["stages"][0])), "unique"),
                            (lambda flow: flow.update(initial_regions=["hull"]), "initial_regions")):
        flow = region_flow("region_hover_continue")
        mutate(flow)
        with pytest.raises(ValueError, match=message):
            validate_region_flow(flow)
    with pytest.raises(ValueError, match="Unknown region flow"):
        region_flow("hover_only")


def test_static_case_needs_one_completed_task_for_its_region_and_both_gate_sections():
    tasks = {"tasks": [{"inspection_task_id": 1, "visits": [{"completion_view": {"step": 812}}]}]}
    passed = static_case_result(COMPLETED, regional_gate(["antenna"]), tasks, "antenna")
    assert passed["passed"] and passed["coverage"] == .96 and passed["completion_view_step"] == 812
    assert passed["completion_hover_settled"] is True
    for status, gate, reason in (
            ({"state": "stopped"}, regional_gate(["antenna"]), "flight_completed"),
            (COMPLETED, regional_gate(["antenna"], safe=False), "no_safety_event"),
            (COMPLETED, regional_gate(["antenna"], passed=False), "regional_passed"),
            (COMPLETED, regional_gate(["mirror"]), "one_task_for_region"),
            (COMPLETED, regional_gate(["antenna"], ["antenna"]), "one_task_for_region")):
        result = static_case_result(status, gate, tasks, "antenna")
        assert not result["passed"] and reason in result["failed_checks"]
    assert static_case_result({}, {}, {}, "antenna")["failed_checks"][0] == "flight_completed"


def test_cases_and_seeds_come_from_the_core_constants():
    static, dynamic = region_check_plan("region_static"), region_check_plan("region_dynamic")
    assert len(static) == len(SEGMENT_REGIONS) * 2 == 16 and len(dynamic) == 8
    assert static[0] == {"name": "mirror_50", "seed": 50, "regions": ["mirror"], "flow": None}
    assert dynamic[0]["regions"] is None and dynamic[2]["regions"] == ["mirror"]
    assert check_seeds({1, 2}) == (50, 51) and check_seeds({51, 1051}) == (2050, 2051)
    with pytest.raises(ValueError, match="Unknown region check"):
        region_check_plan("cpu_compatibility")


def checked_model(root, *, splits=(1, 2, 3)):
    """A pipeline model with teacher lineage; the region check core never loads weights or validates scenes."""
    settings = example_settings(scene="simple")
    teacher_ref = artifact_reference("teacher", exported_teacher(root / "teacher", settings))
    model = saved_bc_model(root / "model", {"viewpoint": True}, report={"splits": {
        name: {"seeds": [seed]} for name, seed in zip(("train", "validation", "test"), splits)}})
    atomic_json(model / "bc_run_config.json", {**settings["base_config"], "controller": "bc",
                                                "group1_scene_mode": "jwst"})
    atomic_json(model / "learning_context.json", {"teacher": teacher_ref})
    return artifact_reference("model", model), teacher_ref


def passing_records(flight):
    """Metrics a passing native flight of this case would leave (status, gate, task history, flow receipt)."""
    flow = flight["flow"]
    regions = [flight["segment_regions"]] if flight["segment_regions"] else []
    receipt = None
    if flow is not None:
        regions += [stage["send"]["parameters"]["regions"] for stage in flow["stages"]
                    if (stage.get("send") or {}).get("command") == "inspection_task"]
        commands = [{"stage": stage["name"], "accepted": True,
                     "state": {"phase": "hover", "inspection_task_status": "completed"}}
                    for stage in flow["stages"] if stage.get("send")]
        visit = {"inspection_task_id": 1, "region_visit_id": 1}
        receipt = {"flow": flow["name"], "done": True, "commands": commands, "retreat_visits": [[1, 1, 40]],
                   "snapshots": {"total": {"phase": "inspect", "inspection_mode": "total_nbv",
                                           "whole_sample_coverage": .3},
                                 "partial": visit, "resumed": {}, "done": visit}}
    return {"status.json": COMPLETED, "gate.json": regional_gate(*regions), "inspection_tasks.json": {"tasks": []},
            REGION_FLOW_RECEIPT: receipt}


class Runner:
    """Native runner double: run_live_flights writes each flight's records, then reports it finished."""

    calls, failing, crash_after = [], set(), None

    def __init__(self, settings, runtime_args=()):
        assert settings["flight_backend"] == "process" and runtime_args == ()

    def run_live_flights(self, flights, *, on_finished=None):
        for index, flight in enumerate(flights):
            if Runner.crash_after is not None and len(Runner.calls) == Runner.crash_after:
                (Path(flight["directory"]) / "metrics").mkdir(parents=True)
                raise RuntimeError("fixture allocation ended")
            Runner.calls.append(deepcopy(flight))
            records = passing_records(flight)
            case = Path(flight["directory"]).parent.name
            if (flight["policy"], case) in Runner.failing:
                records["gate.json"]["safety_failed"] = True
            for name, value in records.items():
                if value is not None:
                    atomic_json(Path(flight["directory"]) / "metrics" / name, value)
            on_finished(index)


@pytest.fixture
def runner():
    Runner.calls, Runner.failing, Runner.crash_after = [], set(), None
    return Runner


def test_static_check_flies_the_teacher_first_and_the_model_only_where_its_teacher_passed(tmp_path, runner):
    model, teacher = checked_model(tmp_path)
    runner.failing = {("teacher", "mli_51"), ("bc", "antenna_50")}
    options = {"seed": 7, "purpose": "region_static"}
    receipt = checks.assess_region_static(model, None, options, tmp_path / "validate",
                                          services=WorkflowServices(runner_factory=runner))
    policies = [flight["policy"] for flight in runner.calls]
    assert policies == ["teacher"] * 16 + ["bc"] * 15
    first = runner.calls[0]
    assert {key: first[key] for key in ("policy", "seed", "steps", "region_history", "inspection_mode",
                                        "segment_regions", "flow", "model")} == {
        "policy": "teacher", "seed": 50, "steps": checks.REGION_CHECK_STEPS, "region_history": True, "inspection_mode": "segment_total_nbv",
        "segment_regions": ["mirror"], "flow": None, "model": model["path"]}
    assert first["directory"] == str(tmp_path / "validate/teacher/mirror_50/attempt_001")
    assert "mli_51" not in {Path(flight["directory"]).parent.name for flight in runner.calls[16:]}
    saved = read_json(tmp_path / "validate" / REGION_CHECK_RECEIPTS["region_static"])
    assert saved == receipt and receipt["schema"] == "jwst-bc-region-check-v1"
    assert (receipt["purpose"], receipt["flight_backend"], receipt["qualified"]) == ("region_static", "process", False)
    assert receipt["model"] == model and receipt["teacher"] == teacher and receipt["scene_mode"] == "jwst"
    assert (receipt["teacher_passed"], receipt["bc_passed"]) == (15, 14)
    statuses = {row["name"]: row["status"] for row in receipt["cases"]}
    assert statuses["mli_51"] == "teacher_failed" and statuses["antenna_50"] == "failed"
    assert receipt["regions_passed"] == {region: region not in ("mli", "antenna") for region in SEGMENT_REGIONS}
    assert "Teacher failed 1 of 16" in receipt["reason"] and "Model failed 1 of 15" in receipt["reason"]
    # The receipt records the model's capability states when the check began; they judge nothing.
    assert receipt["capabilities_at_check"] == {**dict.fromkeys(CAPABILITIES, "not_checked"), "viewpoint": "passed"}
    assert receipt["prerequisites_not_passed"] == []
    again = checks.assess_region_static(model, None, {**options, "resume": True}, tmp_path / "validate",
                                        services=WorkflowServices(runner_factory=runner))
    assert again == receipt and len(runner.calls) == 31


def test_dynamic_check_flies_every_flow_and_qualifies_when_every_case_passes(tmp_path, runner):
    model, _ = checked_model(tmp_path, splits=(50, 2, 3))
    receipt = checks.assess_region_dynamic(model, None, {"seed": 7}, tmp_path / "validate",
                                           services=WorkflowServices(runner_factory=runner))
    assert receipt["qualified"] is True and receipt["reason"] == "" and receipt["seeds"] == [1050, 1051]
    assert receipt["flows_passed"] == dict.fromkeys(REGION_FLOWS, True)
    # Hover, Abort / Return and region_static never passed: the check still ran and qualified, and says so.
    assert receipt["prerequisites_not_passed"] == ["hover", "abort_return", "region_static"]
    total, *_ = runner.calls
    assert (total["inspection_mode"], total["segment_regions"], total["seed"]) == ("total_nbv", None, 1050)
    assert total["flow"] == region_flow("total_then_region")
    assert [flight["policy"] for flight in runner.calls] == ["teacher"] * 8 + ["bc"] * 8
    assert (tmp_path / "validate" / REGION_CHECK_RECEIPTS["region_dynamic"]).is_file()


def test_an_interrupted_check_resumes_only_uncommitted_flights_in_fresh_attempts(tmp_path, runner):
    model, _ = checked_model(tmp_path)
    runner.crash_after = 3
    services = WorkflowServices(runner_factory=runner)
    with pytest.raises(RuntimeError, match="allocation ended"):
        checks.assess_region_static(model, None, {"seed": 7}, tmp_path / "validate", services=services)
    runner.crash_after = None
    # A record written meanwhile does not change the background the check began with.
    atomic_json(Path(model["path"]) / "model_info.json", {"validations": {"region_static": {"process": {
        "status": "qualified"}}}})
    receipt = checks.assess_region_static(model, None, {"seed": 7, "resume": True}, tmp_path / "validate",
                                          services=services)
    assert receipt["qualified"] is True and len(runner.calls) == 3 + 13 + 16
    assert receipt["capabilities_at_check"]["region_static"] == "not_checked"
    resumed = runner.calls[3]
    assert resumed["directory"] == str(tmp_path / "validate/teacher/structure_51/attempt_002")


def test_workflow_dispatches_region_checks_and_records_their_receipts(tmp_path, runner):
    from autonomous.behavior_cloning import workflow

    model, teacher = checked_model(tmp_path)
    records = []
    services = WorkflowServices(runner_factory=runner, record_model_validation=lambda *args: records.append(args),
                                publish_model=lambda *args, **kwargs: pytest.fail("model checks never publish"))
    options = validate_learning_settings({"flight_backend": "process", "search_batch_size": 1, "scene": "jwst"})
    for purpose in ("region_static", "region_dynamic"):
        task = tmp_path / purpose
        request = {"purpose": purpose, "stages": ["validate"], "settings": options, "inputs": {"model": model}}
        atomic_json(task / "request.json", request)
        workload = workflow.describe_learning_workload(request, stage="validate")
        flights = 32 if purpose == "region_static" else 16
        assert (workload["kind"], workload["independent_units"], workload["max_workers"]) == (
            "simulation", flights, flights)
        assert (workload["full_steps"], workload["unit_factor"], workload["recording"]) == (checks.REGION_CHECK_STEPS, 1, False)
        assert {key: workload["config"][key] for key in ("inspection_mode", "segment_regions", "continuous",
                                                         "segment_coverage_target", "region_history_enabled",
                                                         "episode_length_steps")} == {
            "inspection_mode": "segment_total_nbv", "segment_regions": ["mirror"], "continuous": True,
            "segment_coverage_target": .95, "region_history_enabled": True, "episode_length_steps": checks.REGION_CHECK_STEPS}
        progress = workflow.run_workflow(task / "request.json", validate_settings=validate_learning_settings,
                                         services=services)
        assert progress["state"] == "completed" and progress["artifacts"]["model"] == model
        assert records[-1] == (Path(model["path"]), task / "validate" / REGION_CHECK_RECEIPTS[purpose], True)
        assert read_json(task / "validate" / REGION_CHECK_RECEIPTS[purpose])["teacher"] == teacher
    for request, message in (({"stages": ["collect", "validate"]}, "only assess a frozen model"),
                             ({"settings": validate_learning_settings({})}, "process flight backend")):
        task = tmp_path / ("bad_" + message.split()[0])
        atomic_json(task / "request.json", {"purpose": "region_static", "stages": ["validate"], "settings": options,
                                            "inputs": {"model": model}, **request})
        with pytest.raises(ValueError, match=message):
            workflow.run_workflow(task / "request.json", validate_settings=validate_learning_settings,
                                  services=services)


def test_a_check_flight_names_one_model_or_one_teacher(tmp_path):
    case = checks.region_check_plan("region_static")[0]
    for model, teacher in ((None, None), (tmp_path, tmp_path)):
        with pytest.raises(ValueError, match="one model or one teacher"):
            checks.check_flight(case, "bc", model, teacher=teacher)
    assert checks.check_flight(case, "teacher", teacher=tmp_path)["teacher"] == str(tmp_path)
