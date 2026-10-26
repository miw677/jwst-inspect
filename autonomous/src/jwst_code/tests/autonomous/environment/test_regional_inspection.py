"""Opt-in lifecycle and history semantics, including lazily accepted in-flight regional tasks."""
import numpy as np
import json
import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.regional_inspection import RegionalInspection, normalize_history_command
from tests.autonomous.environment.test_region_mode_switching import ready_environment
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry


def test_default_total_does_not_read_optional_geometry_even_during_inspection():
    calls = []
    def load():
        calls.append(True)
        raise RuntimeError("optional provider should not be called")
    core = InspectionEnvironment(FreeFlyerConfig(), regional_geometry_factory=load)
    core.reset(seed=1)
    _, state = ready_environment(geometry=False)
    core._phase[:] = MissionPhase.INSPECT
    core._hold_steps[:] = core.mission_cfg.hold_min_steps
    core.step(state, torch.tensor([10]), step_id=10)
    assert not calls and core.segment_planner is None and core.regional.observer is None
    status = core.flight_state()
    assert status["region_inspection_available"] and not status["region_history_enabled"]
    assert status["antenna_sample_coverage"] is None
    rejected = core.request_inspection_task({"regions": ["antenna"]}, state)
    assert not rejected["accepted"] and "optional provider" in rejected["reason"]
    assert core.flight_state()["inspection_mode"] == "total_nbv"
    assert core._phase[0] == MissionPhase.INSPECT


def test_history_only_flight_measures_regions_but_never_offers_or_accepts_regional_commands():
    core = InspectionEnvironment(FreeFlyerConfig(region_history_enabled=True), survey_geometry=component_geometry(),
                                 regional_commands=False)
    torch.manual_seed(73)
    core.reset(seed=73)
    core._phase[:] = MissionPhase.INSPECT
    core._hold_steps[:] = core.mission_cfg.hold_min_steps
    _, state = ready_environment(geometry=False)
    core.step(state, torch.tensor([10]), step_id=10)
    status = core.flight_state()
    assert status["region_inspection_available"] and status["region_history_enabled"]
    assert status["antenna_sample_coverage"] is not None
    assert not {"inspection_task", "region_history"} & set(status["available_commands"])
    assert not core.request_inspection_task({"regions": ["antenna"]}, state)["accepted"]
    assert not core.request_flight_command("region_history", state, parameters={"enabled": False})["accepted"]
    assert core.segment_planner is None and core.regional.history_enabled


def test_passive_history_loads_observer_once_without_a_planner_and_freezes_while_disabled():
    calls = []
    geometry = component_geometry()
    def load():
        calls.append(True)
        return geometry
    module = RegionalInspection(FreeFlyerConfig(region_history_enabled=True), 1, load)
    assert len(calls) == 1 and module.planner is None
    module.observe([[0, 0, 25]], np.eye(3)[None], [MissionPhase.INSPECT], [1.])
    before = module.observer.covered.copy()
    assert before.all() and module.telemetry([10])["antenna_sample_coverage"][0] == 1
    module.set_history(False)
    assert module.observe([[0, 0, 25]], np.eye(3)[None], [MissionPhase.INSPECT], [2.]) is None
    assert module.telemetry([20])["antenna_sample_coverage"] == [None]
    module.set_history(True)
    np.testing.assert_array_equal(module.observer.covered, before)
    assert len(calls) == 1 and module.planner is None


def test_history_disabled_fresh_visit_can_complete_then_repeat_from_zero_without_historical_credit():
    core, state = ready_environment()
    assert core.request_inspection_task({"regions": ["mirror"]}, state)["accepted"]
    assert not core.regional.history_enabled and not core.regional.observer.covered.any()
    core.step(state, torch.tensor([10]), step_id=10)
    state.position_m[:] = torch.tensor(core.segment_planner.viewpoints[core.segment_planner.goal[0]])
    core.step(state, torch.tensor([20]), step_id=20)
    assert core.flight_state()["region_visit_coverage"] == 1.
    assert not core.regional.observer.covered.any()
    assert core.flight_state()["mirror_sample_coverage"] is None
    assert core.request_flight_command("region_history", state, parameters={"enabled": True})["accepted"]
    json.dumps(core.flight_state())  # Durable operator/status JSON requires ordinary Python scalars.
    assert core.flight_state()["mirror_sample_coverage"] == 0  # No retrospective image credit.
    assert core.segment_planner.completed[0] and core._phase[0] == MissionPhase.HOVER
    core.step(state, torch.tensor([30]), step_id=30)
    assert core.regional.observer.covered.any()
    history = core.regional.observer.covered.copy()
    assert core.request_inspection_task({"mode": "total_nbv"}, state)["accepted"]
    assert core.request_inspection_task({"regions": ["mirror"]}, state)["accepted"]
    assert not core.segment_planner.visit_covered.any()
    np.testing.assert_array_equal(core.regional.observer.covered, history)
    assert core.request_flight_command("region_history", state, parameters={"enabled": False})["accepted"]
    assert core.segment_planner.active[0] and core.segment_planner.task_id[0] == 2


@pytest.mark.parametrize("parameters", [{}, {"enabled": 1}, {"enabled": "true"}, {"enabled": None},
                                        {"enabled": True, "mode": "total_nbv"}])
def test_history_switch_requires_explicit_boolean(parameters):
    with pytest.raises(ValueError, match="boolean"):
        normalize_history_command(parameters)


def test_delayed_history_toggle_rechecks_safety_at_delivery():
    core, state = ready_environment(command_delay_steps=5)
    request = core.request_flight_command("region_history", state, parameters={"enabled": True})
    assert request["queued"] and core.regional.observer is None
    core._phase[:] = MissionPhase.ABORT
    core._deliver_due_commands(state, request["due_step_id"])
    assert not core.delivered_commands[-1]["accepted"] and core.regional.observer is None
