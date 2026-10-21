"""Deliver a region check flow's commands inside one ordinary native flight, triggered by its live state.

The flow (RegionFlow in autonomous.behavior_cloning.p5_region_checks, data in REGION_FLOWS) decides from the flight
state and recorded rows which command comes next, matches acknowledgements to stages and owns the receipt content.
This driver only delivers. JWST_REGION_FLOW names the flow file, and the native adapter attaches the driver to its
single ordinary flight episode (never a scheduled assessment). Each command goes through FlightControl.request, the
client gate of the CLI, Dashboard and Isaac panel (BC capability records and region_dynamic check mode included),
at the loop's pre-action boundary. The loop applies it at the next control boundary, so its acknowledgement is read
one step later. The receipt is rewritten atomically whenever it changes, because Kit may exit quickly afterwards.

Stage S (Scripted teacher only, before any model exists; writes no model records):

    python -m interface.isaac.region_flow_driver --teacher TEACHER_DIRECTORY --output NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.flight_control import FlightControl

FLOW_ENV = "JWST_REGION_FLOW"            # path of the flow file; set by NativeFlightRunner.run_live_flights
FLOW_FILE = "flow.json"
STAGE_S_SCHEMA = "jwst-region-flow-stage-s-v1"


class RegionFlowDriver:
    """Send the flow's commands when it asks, hand the worker's acknowledgements back and publish its receipt.

    Per control step k (RegionFlow's protocol): after_step(row k) lets the flow observe the recorded row; then at the
    pre-action boundary of step k the driver acknowledges an answered request, asks next_command(k, flight state)
    and sends what it returns. The receipt is RegionFlow.receipt() plus the driver's request ids and any runtime
    failure of the flight.
    """

    def __init__(self, flow_path, environment, control, recorder):
        from autonomous.behavior_cloning.p5_region_checks import REGION_FLOW_RECEIPT, RegionFlow

        self.flow = RegionFlow(read_json(flow_path))
        self.environment, self.control, self.recorder = environment, control, recorder
        self.receipt_path = control.path.parent / REGION_FLOW_RECEIPT
        self.requests = []            # every send: command, sent_step, request_id or refusal, the worker's answer
        self.pending = None           # the sent request awaiting the worker's acknowledgement
        self.closed, self.error = False, None
        self._published = None
        self._publish()

    def before_step(self, episode, step):
        """Acknowledge an answered request, then send the flow's next command at this pre-action boundary."""
        if self.closed or self.recorder.latest is None:
            return      # the client gate needs a recorded row of this episode
        if self.pending is not None:
            answer = self.recorder.metadata["runtime"].get("last_flight_command") or {}
            if answer.get("id") == self.pending["request_id"]:
                self.pending.update(acknowledged_step=step, answer=_plain(answer))
                if self.flow.pending is not None:     # the flow may already have given up waiting
                    self.flow.acknowledge(step, answer.get("accepted") is True, answer.get("reason", ""))
                self.pending = None
        command = self.flow.next_command(step, _plain(self.environment.flight_state()))
        if command is not None:
            name, parameters = command
            request = {"command": name, "episode_id": episode, "sent_step": step, "request_id": None,
                       "refused": None, "acknowledged_step": None, "answer": None}
            self.requests.append(request)
            # The gate reads status.json; publish this boundary's latest row before asking it.
            self.recorder.flush(state="running")
            try:
                request["request_id"] = FlightControl.request(self.control.path.parent, name, **parameters)
            except ValueError as exc:
                request["refused"] = str(exc)
                self.flow.fail(f"The client gate refused {name}: {exc}")
            else:
                self.pending = request
        self._publish()

    def after_step(self, row):
        """Let the flow observe this completed control step's recorded row."""
        if not self.closed:
            self.flow.observe(row)
            self._publish()

    def finish(self, completed, *, error=None):
        """Close the flow once: at the episode end, or with the runtime error that ended the flight."""
        if self.closed:
            return
        self.error = error
        self.flow.finish(completed and error is None)
        self.closed = True
        self._publish()

    def _publish(self):
        """Rewrite the receipt only when its content changed."""
        receipt = {**self.flow.receipt(), "requests": self.requests, "flight_error": self.error}
        snapshot = json.dumps(receipt, sort_keys=True, default=str)
        if snapshot != self._published:
            atomic_json(self.receipt_path, receipt)
            self._published = snapshot


def _plain(value):
    """JSON-safe Python values (the regional flight state carries NumPy scalars), so the flow judges plain numbers."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.item() if hasattr(value, "item") else value


# ========================================================================================================
# STAGE S DEVELOPER ENTRY
# ========================================================================================================
def main(argv=None):
    """Fly an exported teacher through the region flows and judge each flight; writes no model records."""
    from autonomous.behavior_cloning.p5_region_checks import (
        REGION_CHECK_SEEDS, REGION_CHECK_STEPS, REGION_FLOWS, check_flight, judge_flight, region_check_plan,
    )
    from interface.isaac.native_flight_runner import NativeFlightRunner

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--teacher", required=True, help="exported Stage 1 teacher directory")
    parser.add_argument("--output", required=True, help="new directory for the flights and stage_s_summary.json")
    parser.add_argument("--flows", nargs="+", choices=list(REGION_FLOWS), default=list(REGION_FLOWS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(REGION_CHECK_SEEDS))
    parser.add_argument("--steps", type=int, default=REGION_CHECK_STEPS)
    parser.add_argument("--timeout-minutes", type=float, default=60.,
                        help="per-flight wall time; JWST_GPU_WORKERS sets how many fly in parallel")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = [case for case in region_check_plan("region_dynamic", tuple(args.seeds))
             if case["flow"]["name"] in args.flows]
    flights = [{"directory": str(output / case["name"]),
                **check_flight(case, "teacher", teacher=args.teacher, steps=args.steps)} for case in cases]
    results = NativeFlightRunner({"timeout_seconds": args.timeout_minutes * 60}).run_live_flights(flights)
    judged = [{"name": case["name"], "flow": case["flow"]["name"], "seed": case["seed"],
               "directory": result["directory"], **judge_flight(case, result["metrics"])}
              for case, result in zip(cases, results)]
    passed = bool(judged) and all(case["passed"] is True for case in judged)
    atomic_json(output / "stage_s_summary.json", {
        "schema": STAGE_S_SCHEMA, "teacher": str(Path(args.teacher).resolve()), "flows": args.flows,
        "seeds": args.seeds, "steps": args.steps, "cases": judged, "passed": passed})
    for case in judged:
        print(f"{case['name']}: {'passed' if case['passed'] is True else 'failed ' + str(case.get('failed_checks'))}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
