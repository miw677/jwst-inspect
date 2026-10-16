"""Bounded native Total -> Mirror -> Total -> Mirror -> Total -> multi-region acceptance.

Run through Slurm using normal launcher arguments and initial Total NBV. Mirror uses
--segment-coverage-target (normally .95); Bus/Solar Array use a .1 transition-test threshold.
Only durable FlightControl requests are sent. Physics, coverage, controller actions and limits stay untouched.
The launcher's --max-steps bounds the whole sequence; incomplete coverage is a failed acceptance.
Total initially allocates no regional module; passive history is enabled before Mirror and disabled during its visit.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.environment.segment_nbv_planner import REGION_SAMPLE_COLUMNS
from interface.flight_control import FlightControl


@dataclass(frozen=True)
class AcceptanceOptions:
    """Test timing and multi-region scope, independent of the mission's physical limits."""

    hover_steps: int = 100
    total_steps: int = 20
    multi_target: float = .1
    command_timeout_steps: int = 200


def _array(value):
    """Read CPU/device tensors without changing physical or recorded contents."""
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)


class TaskSwitchAcceptance:
    """Read real state before actions and request the next task through control.json."""

    def __init__(self, args, environment, options):
        self.args, self.environment, self.options = args, environment, options
        target = getattr(args, "segment_coverage_target", None)
        self.mirror_target = float(target if target is not None else environment.mission_cfg.segment_coverage_target)
        self.plan = [(("mirror",), self.mirror_target), (("mirror",), self.mirror_target),
                     (("bus", "solar_array"), options.multi_target)]
        self.stage, self.task_index = "waiting_for_total", 0
        self.events, self.visits = [], {}
        self.episode = None
        self.total_since = self.hover_since = None
        self.hover_target = self.previous_surface = self.previous_directional = None
        self.previous_history, self.previous_history_enabled = None, False
        self.history_since = self.history_disable_visit = self.history_disable_coverage = None
        self.history_disable_pending, self.history_cycle_complete = False, False
        self.request_id, self.expected_task = None, None
        self.request_step = self.last_step = 0
        self.last_flight = {}

    def before_step(self, episode, seed, step):
        """Observe preceding physics; never supply a pose, action or coverage value."""
        self.last_step = step
        flight = self.environment.flight_state()
        self.last_flight = flight
        core = self.environment.task
        if self.episode is None:
            self.episode = episode
            assert flight["inspection_mode"] == "total_nbv", "Acceptance must start in original Total NBV"
            assert flight["region_inspection_available"], "Eight-family regional switching is unavailable"
            assert not flight["region_history_enabled"], "Acceptance must start with passive history off"
            assert core.regional.observer is None and core.segment_planner is None, "Regional module was eagerly built"
            self.events.append({"event": "initial_total", "step": step, "episode_id": episode, "seed": seed})
        assert episode == self.episode, "Acceptance must remain in one episode"
        assert not flight.get("safety_failed"), "A safety event occurred during acceptance"
        self._check_cumulative(core, flight)
        self._check_command_failure()
        if self.history_disable_pending:
            if flight["region_history_enabled"]:
                self._check_request_timeout(step)
            else:
                assert flight["inspection_task_id"] == self.expected_task, "History control replaced the current task"
                assert flight["region_visit_id"] == self.history_disable_visit, "History control reset the current visit"
                assert flight["region_visit_coverage"] >= self.history_disable_coverage
                self.history_disable_pending, self.history_cycle_complete = False, True
                self.events.append({"event": "history_disabled_during_visit", "step": step,
                                    "region_visit_id": self.history_disable_visit,
                                    "historical_observed_count": int(self.previous_history.sum())})
        if self.stage == "waiting_for_total":
            if flight["inspection_mode"] == "total_nbv" and flight["phase"] == "inspect":
                if self.total_since is None:
                    self.total_since = step
                    self.events.append({"event": "total_inspecting", "step": step, "task_index": self.task_index})
                if step - self.total_since >= self.options.total_steps:
                    if self.task_index == 0:
                        self._request_history(True, step)
                        self.stage = "awaiting_history_enable"
                    else:
                        self._request_region(flight, step)
            return
        if self.stage == "awaiting_history_enable":
            if not flight["region_history_enabled"]:
                self._check_request_timeout(step)
                return
            assert core.regional.observer is not None and core.segment_planner is None
            self.history_since, self.stage = step, "history_during_total"
            self.events.append({"event": "history_enabled_without_planner", "step": step})
        if self.stage == "history_during_total":
            assert flight["inspection_mode"] == "total_nbv" and core.segment_planner is None
            if step - self.history_since >= self.options.total_steps:
                self._request_region(flight, step)
            return
        if self.stage == "awaiting_task":
            if flight.get("inspection_task_id") != self.expected_task:
                self._check_request_timeout(step)
                return
            assert flight["inspection_mode"] == "segment_total_nbv"
            task = core.segment_planner.history(0)[-1]
            assert all(v["observed_count"] == 0 for v in task["visits"]), "New task inherited old coverage"
            self.events.append({"event": "task_started_zero", "step": step, "task": task})
            self.stage = "inspecting"
        if self.stage == "inspecting":
            self._observe_visit(flight, step)
            if self.task_index == 0 and flight.get("region_visit_id") and self.history_disable_visit is None:
                self.history_disable_visit = flight["region_visit_id"]
                self.history_disable_coverage = flight["region_visit_coverage"]
                self._request_history(False, step)
                self.history_disable_pending = True
            assert flight.get("inspection_task_status") != "no_valid_view", "No valid regional view remains"
            if flight.get("inspection_task_status") != "completed":
                return
            if self.task_index == 0:
                if self.history_disable_pending:
                    return
                assert self.history_cycle_complete
                assert flight["region_visit_coverage"] > self.history_disable_coverage, "Fresh coverage stopped with history"
            assert flight["phase"] == "hover", "Task completion did not enter physical Hover"
            task = core.segment_planner.history(0)[-1]
            expected_regions = self.plan[self.task_index][0]
            assert {v["region"] for v in task["visits"]} == set(expected_regions)
            for visit in task["visits"]:
                assert visit["status"] == "completed" and visit["observation_start_step"] is not None
                assert visit["coverage"] + 1e-12 >= self.plan[self.task_index][1]
                assert self.visits[visit["region_visit_id"]]["started_zero"]
            self.hover_since = step
            self.hover_target = _array(core._hover_position_m).copy()
            self.events.append({"event": "completion_hover", "step": step, "task": task})
            self.stage = "settling_hover"
        if self.stage == "settling_hover":
            assert flight["phase"] == "hover", "Completed task left Hover without an explicit request"
            np.testing.assert_array_equal(_array(core._hover_position_m), self.hover_target)
            if step - self.hover_since < self.options.hover_steps:
                return
            physical = self.environment.get_true_state()
            error = float(np.linalg.norm(_array(physical.position_m) - self.hover_target))
            assert error < .5, f"Hover did not return to its fixed point: {error:.6f} m"
            self.events.append({"event": "hover_verified", "step": step, "task_index": self.task_index,
                                "position_error_m": error, "target_position_m": self.hover_target.tolist(),
                                "actual_position_m": _array(physical.position_m).tolist()})
            if self.task_index == len(self.plan) - 1:
                FlightControl.request(self.args.out_dir, "stop")
                self.events.append({"event": "stop_requested", "step": step})
                self.stage = "passed"
                return
            self.request_id = FlightControl.request(self.args.out_dir, "inspection_task", mode="total_nbv")
            self.request_step = step
            self.events.append({"event": "total_requested", "step": step, "request_id": self.request_id})
            self.stage = "awaiting_total"
        elif self.stage == "awaiting_total":
            if flight["inspection_mode"] != "total_nbv":
                self._check_request_timeout(step)
                return
            assert flight["phase"] == "inspect", "Restoring Total did not continue inspection"
            self.events.append({"event": "total_restored", "step": step,
                                "last_visit_id": flight["region_visit_id"]})
            self.task_index += 1
            self.total_since = step
            self.stage = "waiting_for_total"

    def _check_cumulative(self, core, flight):
        """Keep original ledgers monotonic and optional history frozen, with null output while disabled."""
        surface, directional = _array(core.surface_survey.covered), _array(core._unique_covered)
        if self.previous_surface is not None:
            assert np.all(surface | ~self.previous_surface), "Historical surface observations were lost"
            assert np.all(directional | ~self.previous_directional), "Total episode coverage was cleared"
        self.previous_surface, self.previous_directional = surface.copy(), directional.copy()
        enabled = flight["region_history_enabled"]
        if self.history_cycle_complete:
            assert not enabled, "History unexpectedly resumed without a request"
        if not enabled:
            assert all(name in flight and flight[name] is None for name in REGION_SAMPLE_COLUMNS), \
                "Disabled history must publish unavailable values, not stale coverage or zeros"
        if core.regional.observer is not None:
            history = _array(core.regional.observer.covered)
            if self.previous_history is not None:
                assert np.all(history | ~self.previous_history), "Optional regional history was cleared"
                if not enabled and not self.previous_history_enabled:
                    np.testing.assert_array_equal(history, self.previous_history,
                                                  err_msg="Disabled history continued to accumulate")
            self.previous_history = history.copy()
        self.previous_history_enabled = enabled

    def _request_history(self, enabled, step):
        """Toggle only the passive recorder through the same command used by CLI and both UIs."""
        self.request_id = FlightControl.request(self.args.out_dir, "region_history", enabled=enabled)
        self.request_step = step
        self.events.append({"event": "history_requested", "enabled": enabled,
                            "step": step, "request_id": self.request_id})

    def _request_region(self, flight, step):
        """Publish one fresh task through the production command-file path."""
        regions, target = self.plan[self.task_index]
        self.expected_task = int(flight.get("inspection_task_id", 0)) + 1
        self.request_id = FlightControl.request(self.args.out_dir, "inspection_task", regions=list(regions),
                                                coverage_target=target)
        self.request_step = step
        self.events.append({"event": "region_requested", "step": step, "request_id": self.request_id,
                            "regions": list(regions), "coverage_target": target,
                            "expected_task_id": self.expected_task,
                            "historical_observed_count": int(self.previous_surface.sum())})
        self.stage = "awaiting_task"

    def _observe_visit(self, flight, step):
        """Require a zero start and monotonic fresh coverage for every actual region visit."""
        visit = int(flight.get("region_visit_id") or 0)
        if not visit:
            return
        coverage = float(flight["region_visit_coverage"])
        if visit not in self.visits:
            assert coverage == 0, f"Visit {visit} did not expose its fresh zero start"
            self.visits[visit] = {"region": flight["active_region"], "started_zero": True, "coverage": 0.}
            self.events.append({"event": "visit_started_zero", "step": step, "region_visit_id": visit,
                                "region": flight["active_region"]})
        assert coverage >= self.visits[visit]["coverage"], "Current visit coverage decreased"
        self.visits[visit]["coverage"] = coverage
        if flight.get("region_visit_completed_event"):
            self.events.append({"event": "visit_completed", "step": step, "region_visit_id": visit,
                                "region": flight["active_region"], "coverage": coverage})

    def _check_command_failure(self):
        """Surface rejected durable requests instead of waiting for the full physical budget."""
        status = read_json(Path(self.args.out_dir) / "operator_status.json", {})
        ack = status.get("last_flight_command", {})
        if self.request_id and ack.get("id") == self.request_id and ack.get("accepted") is False:
            raise AssertionError(f"Command rejected: {ack.get('reason', 'no reason recorded')}")

    def _check_request_timeout(self, step):
        """Bound acknowledgement separately from the launcher's flight budget."""
        assert step - self.request_step <= self.options.command_timeout_steps, "Command was not applied in time"

    def receipt(self, failure=""):
        """Keep scope explicit, including when Mirror's threshold was deliberately lowered."""
        passed = self.stage == "passed" and not failure
        return {"schema": "native-region-reinspection-acceptance-v2", "passed": passed,
                "scope": "runtime transitions and selected-region visits; not whole-target 95-percent qualification",
                "mirror_coverage_target": self.mirror_target, "multi_region_coverage_target": self.options.multi_target,
                "history_enable_disable_verified": self.history_cycle_complete,
                "stage": self.stage, "last_step": self.last_step, "last_flight": self.last_flight,
                "failure_reason": failure or ("" if passed else "Flight ended before the bounded sequence completed"),
                "events": self.events, "visits": self.visits}


def verified_run(original, options):
    """Wrap only the passive step hook; preserve the runtime, controller and every other hook."""
    def run(args, environment, controller, recorder, **hooks):
        acceptance = TaskSwitchAcceptance(args, environment, options)
        before = hooks.get("on_step_start")
        failure = ""

        def on_step_start(episode, seed, step):
            if before:
                before(episode, seed, step)
            acceptance.before_step(episode, seed, step)

        hooks["on_step_start"] = on_step_start
        try:
            assert args.episodes == 1, "Native task-switch acceptance requires exactly one episode"
            result = original(args, environment, controller, recorder, **hooks)
            assert acceptance.stage == "passed", "Native flight exhausted its budget before all visits completed"
            return result
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            atomic_json(Path(args.out_dir) / "segment_acceptance.json", acceptance.receipt(failure))
    return run


def main():
    """Pass native arguments through unchanged and scope the test hook to this process."""
    from interface.isaac import isaac_simulation_adapter as adapter
    from launchers import run_autonomous

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--acceptance-hover-steps", type=int, default=100)
    parser.add_argument("--acceptance-total-steps", type=int, default=20)
    parser.add_argument("--acceptance-multi-target", type=float, default=.1)
    known, remaining = parser.parse_known_args()
    if known.acceptance_hover_steps < 1 or known.acceptance_total_steps < 1 or not 0 < known.acceptance_multi_target <= 1:
        parser.error("Acceptance waits must be positive and its multi-region target must be in (0, 1]")
    options = AcceptanceOptions(known.acceptance_hover_steps, known.acceptance_total_steps,
                                known.acceptance_multi_target)
    original, argv = adapter.run_inspection, sys.argv
    adapter.run_inspection = verified_run(original, options)
    sys.argv = [sys.argv[0], *remaining]
    try:
        return run_autonomous.main()
    finally:
        adapter.run_inspection, sys.argv = original, argv


if __name__ == "__main__":
    raise SystemExit(main())
