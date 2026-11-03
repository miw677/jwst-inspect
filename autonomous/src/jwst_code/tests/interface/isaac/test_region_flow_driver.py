"""Region flow commands reach a CPU flight through the production client gate, triggered by the flight's own state."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from autonomous.behavior_cloning.p5_region_checks import REGION_FLOW_RECEIPT, REGION_FLOW_SCHEMA
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.flight_loop import run_inspection
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.flight_control import FlightControl
from interface.isaac import region_flow_driver as driver_module
from interface.isaac.region_flow_driver import RegionFlowDriver
from tests.helpers import recorder
from tests.integration.test_u2_flight import CpuEngine

HOVER_AND_CONTINUE = [
    {"name": "inspecting", "when": {"phase": "inspect"}, "send": {"command": "hover", "parameters": {}}},
    {"name": "held", "when": {"phase": "hover", "event": "hover_completed_event"},
     "send": {"command": "continue_inspection", "parameters": {}}},
    {"name": "resumed", "when": {"phase": "inspect", "event": "hover_inspect_completed_event"}},
]


def flow_file(path, stages):
    """A Total-start flow definition as the core validates it."""
    atomic_json(path, {"schema": REGION_FLOW_SCHEMA, "name": "fixture", "initial_regions": None, "stages": stages})
    return path


class Engine(CpuEngine):
    """The CPU double plus the native bridge's command and state entry points."""

    def flight_state(self):
        return self.task.flight_state()

    def request_flight_command(self, command, **context):
        return self.task.request_flight_command(command, self.current, **context)


def fly(tmp_path, stages, steps=90):
    """One ordinary automatic Scripted flight with the driver on the adapter's three hooks."""
    cfg = replace(FreeFlyerConfig(), episode_length_steps=steps, approach_start_min_m=25.3, approach_start_max_m=25.6,
                  hold_min_steps=2)
    torch.manual_seed(3)
    root = tmp_path / "metrics"
    records, control, engine = recorder(root, cfg), FlightControl(root), Engine(cfg)
    driver = RegionFlowDriver(flow_file(tmp_path / "flow.json", stages), engine, control, records)
    args = SimpleNamespace(episodes=1, seed=11, abort_every=0, abort_trigger_step=-1, backend="cpu_test")
    try:
        run_inspection(args, engine, ScriptedFlightController(cfg), records, control=control,
                       on_step_start=lambda episode, seed, step: driver.before_step(episode, step),
                       on_step_end=lambda step, action, row: driver.after_step(row),
                       on_episode_end=driver.finish)
    finally:
        control.close()
    return driver, read_json(root / REGION_FLOW_RECEIPT)


def test_commands_follow_the_flight_state_and_are_acknowledged_at_the_next_boundary(tmp_path):
    driver, receipt = fly(tmp_path, HOVER_AND_CONTINUE)
    assert (receipt["flow"], receipt["done"], receipt["failure"], receipt["flight_completed"]) == (
        "fixture", True, None, True)
    hover, resume = receipt["commands"]
    assert (hover["command"], hover["state"]["phase"], resume["command"], resume["state"]["phase"]) == (
        "hover", "inspect", "continue_inspection", "hover")
    for command, request in zip(receipt["commands"], receipt["requests"]):
        # The loop applies a request at the following control boundary; the driver reads it one step later.
        assert command["accepted"] is True and command["acknowledged_step"] == command["sent_step"] + 1
        assert (request["command"], request["sent_step"], request["acknowledged_step"]) == (
            command["command"], command["sent_step"], command["acknowledged_step"])
        assert request["answer"]["id"] == request["request_id"] and request["refused"] is None
    events = {event["name"]: event["step"] for event in receipt["events"]}
    assert events["hover_completed_event"] <= resume["sent_step"] < events["hover_inspect_completed_event"]
    assert driver.closed and driver.pending is None and receipt["flight_error"] is None


def test_a_client_gate_refusal_fails_the_flow_and_sends_nothing_more(tmp_path):
    _, receipt = fly(tmp_path, [
        {"name": "wrong", "when": {"phase": "inspect"}, "send": {"command": "return_to_inspect", "parameters": {}}},
        {"name": "later", "when": {"phase": "inspect"}, "send": {"command": "hover", "parameters": {}}}], steps=20)
    (request,) = receipt["requests"]
    assert request["request_id"] is None and "unavailable in the current flight state" in request["refused"]
    assert receipt["failure"].startswith("The client gate refused return_to_inspect")
    assert [command["accepted"] for command in receipt["commands"]] == [False] and receipt["done"] is False


def doubles(tmp_path, monkeypatch, state):
    """The driver on recorder/environment doubles: each request is only recorded and given an id (no client gate);
    tests write the worker's answer into the returned runtime dict."""
    sent = []
    monkeypatch.setattr(driver_module.FlightControl, "request", staticmethod(
        lambda root, command, **parameters: sent.append(command) or f"request-{len(sent)}"))
    runtime = {}
    records = SimpleNamespace(latest={"step": 1}, metadata={"runtime": runtime}, flush=lambda **kwargs: None)
    environment = SimpleNamespace(flight_state=lambda: state)
    driver = RegionFlowDriver(flow_file(tmp_path / "flow.json", HOVER_AND_CONTINUE[:1]), environment,
                              SimpleNamespace(path=tmp_path / "control.json"), records)
    return driver, sent, runtime


def test_a_worker_rejection_or_a_flight_failure_ends_the_flow_with_its_reason(tmp_path, monkeypatch):
    driver, sent, runtime = doubles(tmp_path, monkeypatch, {"phase": "inspect"})
    driver.before_step(1, 1)
    runtime["last_flight_command"] = {"id": "request-1", "accepted": False, "reason": "phase changed"}
    driver.before_step(1, 2)
    receipt = read_json(tmp_path / REGION_FLOW_RECEIPT)
    assert sent == ["hover"] and receipt["failure"] == "The worker rejected hover: phase changed"
    assert receipt["requests"][0]["answer"] == runtime["last_flight_command"]
    # A request still unanswered when the flight fails is recorded with the flight's error; finish happens once.
    pending, _, _ = doubles(tmp_path, monkeypatch, {"phase": "inspect"})
    pending.before_step(1, 1)
    pending.finish(False, error="native failure")
    pending.finish(True)
    receipt = read_json(tmp_path / REGION_FLOW_RECEIPT)
    assert (receipt["flight_error"], receipt["flight_completed"], receipt["done"]) == ("native failure", False, False)
    assert receipt["commands"][0]["accepted"] is False and receipt["failure"]


def test_numpy_flight_state_values_reach_the_flow_and_receipt_as_plain_numbers(tmp_path, monkeypatch):
    state = {"phase": "inspect", "inspection_task_id": np.int64(2), "region_visit_observed_count": np.int64(7),
             "region_visit_coverage": np.float64(.25)}
    driver, sent, _ = doubles(tmp_path, monkeypatch, state)
    driver.before_step(1, 3)
    snapshot = read_json(tmp_path / REGION_FLOW_RECEIPT)["snapshots"]["inspecting"]
    assert sent == ["hover"] and (snapshot["inspection_task_id"], snapshot["region_visit_coverage"]) == (2, .25)
    assert type(driver.flow.pending["state"]["region_visit_coverage"]) is float


def test_stage_s_flies_the_teacher_through_every_flow_and_seed_and_writes_only_its_summary(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p5_region_checks
    from interface.isaac.native_flight_runner import NativeFlightRunner

    flown, judged = [], []

    def run_live_flights(self, flights, *, on_finished=None):
        flown.extend(flights)
        for flight in flights:
            atomic_json(Path(flight["directory"]) / "metrics" / REGION_FLOW_RECEIPT, {"flow": flight["flow"]["name"]})
        return [{"directory": flight["directory"], "metrics": str(Path(flight["directory"]) / "metrics")}
                for flight in flights]

    def dynamic_case_result(status, gate, tasks, receipt, flow):
        judged.append(receipt["flow"])
        return {"passed": flow["name"] != "region_abort_return", "failed_checks": []}

    monkeypatch.setattr(NativeFlightRunner, "run_live_flights", run_live_flights)
    monkeypatch.setattr(p5_region_checks, "dynamic_case_result", dynamic_case_result)
    output = tmp_path / "stage_s"
    names = ["total_then_region", "region_abort_return"]
    assert driver_module.main(["--teacher", str(tmp_path / "teacher"), "--output", str(output),
                               "--flows", *names, "--seeds", "50", "51"]) == 1
    assert [(flight["flow"]["name"], flight["seed"]) for flight in flown] == [
        (name, seed) for name in names for seed in (50, 51)]
    assert all(flight["policy"] == "teacher" and flight["steps"] == p5_region_checks.REGION_CHECK_STEPS
               and "model" not in flight for flight in flown)
    assert [(flight["inspection_mode"], flight["segment_regions"]) for flight in flown[::2]] == [
        ("total_nbv", None), ("segment_total_nbv", ["mirror"])]
    assert flown[0]["flow"] == p5_region_checks.region_flow("total_then_region") and judged == [
        name for name in names for _ in (50, 51)]
    summary = read_json(output / "stage_s_summary.json")
    assert summary["passed"] is False and [case["passed"] for case in summary["cases"]] == [True, True, False, False]
    assert sorted(path.name for path in output.iterdir()) == sorted(
        ["stage_s_summary.json", *(Path(flight["directory"]).name for flight in flown)])
