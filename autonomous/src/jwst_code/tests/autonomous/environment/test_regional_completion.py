"""Regional travel observations cannot finish away from a currently visible component view."""
import numpy as np
import pytest
import torch

from autonomous.environment.definitions import MissionPhase, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.segment_nbv_planner import (
    GOAL_TIMEOUT_S, MAX_ADAPTIVE_PASSES, MAX_ADAPTIVE_VIEWS_PER_PASS, MAX_RETRY_VIEWS,
    SegmentNBVPlanner, SegmentTask,
)
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry, config


def started_visit(*, num_envs=1):
    """Select a fresh mirror visit with all historical observations already present."""
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), num_envs)
    history = np.ones_like(planner.visit_covered)
    positions = np.tile([0., 25., 0.], (num_envs, 1))
    phases = np.full(num_envs, MissionPhase.INSPECT)
    planner.update(positions, phases, history, history, steps=np.full(num_envs, 1))
    assert not planner.visit_covered.any()  # The view that selected the new region belongs to earlier work.
    return planner, history, positions, phases


def test_transit_observations_count_only_for_active_visit_and_do_not_finish_away_from_part():
    planner, history, positions, phases = started_visit()
    goal = planner.goal[0]
    assert np.linalg.norm(positions[0] - planner.viewpoints[goal]) > 1
    planner.update(positions, phases, history, history, steps=[2])
    assert planner.visit_covered[0, planner.masks[0]].all()
    assert not planner.visit_covered[0, ~planner.masks[0]].any()
    assert planner.status[0] == "finishing"
    assert planner.goal[0] == goal and not planner.completed[0]
    assert not planner.visit_completed_event[0]
    assert planner.history(0)[0]["visits"][0]["end_step"] is None
    assert planner.history(0)[0]["visits"][0]["completion_view"] is None


def test_arrival_without_current_view_of_goal_target_cannot_complete():
    planner, history, positions, phases = started_visit()
    planner.update(positions, phases, history, history, steps=[2])
    goal = planner.goal[0]
    target = planner.candidate_samples[goal]
    position = planner.viewpoints[goal][None]
    # Seeing other points on the part is insufficient when the intended final aim is occluded.
    current = np.zeros_like(history)
    current[0] = planner.masks[0]
    current[0, target] = False
    planner.update(position, phases, history, current, steps=[3])
    assert not planner.completed[0] and planner.status[0] == "finishing"
    assert not planner.visit_completed_event[0]
    current[:] = False
    current[0, target] = True
    planner.update(position, phases, history, current, steps=[4])
    assert planner.completed_event[0] and planner.visit_completed_event[0]
    visit = planner.history(0)[0]["visits"][0]
    proof = visit["completion_view"]
    assert proof["candidate_index"] == goal and proof["target_sample_index"] == int(target)
    assert proof["step"] == visit["end_step"] == 4
    assert proof["distance_m"] <= 1 and proof["target_visible"] is True
    assert planner.history(0)[0]["completion_view_rule"] == "reached_visible_target_v1"


def test_finishing_requests_goal_target_again_even_after_its_coverage_was_earned():
    planner, history, positions, phases = started_visit()
    planner.update(positions, phases, history, history, steps=[2])
    target = planner.candidate_samples[planner.goal[0]]
    requested = planner.requested_samples()
    assert planner.visit_covered[0, target] and requested[0, target]
    assert not requested[0, ~planner.masks[0]].any()
    planner.deactivate(0, step=3)
    assert not planner.requested_samples().any()


def test_actual_survey_reaching_threshold_in_transit_waits_for_part_arrival_before_hover():
    environment = InspectionEnvironment(config(segment_regions=("mirror",), region_history_enabled=True),
                                        survey_geometry=component_geometry())
    environment.reset(seed=73)
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = environment.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    environment.step(state, torch.tensor([10]), step_id=10)
    planner = environment.segment_planner
    goal = planner.goal[0]
    # Move away after selection: nearby search can now choose the initial camera position itself.
    state.position_m[:, 0] += 3.
    assert np.linalg.norm(state.position_m[0].numpy() - planner.viewpoints[goal]) > 1
    environment.step(state, torch.tensor([20]), step_id=20)
    assert planner.visit_covered[0, planner.masks[0]].all()
    assert environment._phase[0] == MissionPhase.INSPECT and not planner.completed[0]
    assert planner.status[0] == "finishing" and planner.goal[0] == goal
    # The next actual camera measurement must repeat the already-covered final target point.
    state.position_m[:] = torch.tensor(planner.viewpoints[goal])
    environment.step(state, torch.tensor([30]), step_id=30)
    assert planner.completed_event[0] and environment._phase[0] == MissionPhase.HOVER
    torch.testing.assert_close(environment._hover_position_m, state.position_m)
    assert environment.step_count[0] == 30 and environment.regional.observer.covered.all()
    assert planner.history(0)[0]["visits"][0]["completion_view"]["target_visible"] is True


@pytest.mark.parametrize("anchor_offset,drift_offset", [(1.2, .9), (1.1, .95)])
def test_manual_hover_outside_final_view_cannot_complete_during_drift(anchor_offset, drift_offset):
    environment = InspectionEnvironment(config(segment_regions=("mirror",)), survey_geometry=component_geometry())
    environment.reset(seed=73)
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = environment.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    environment.step(state, torch.tensor([10]), step_id=10)
    planner = environment.segment_planner
    destination = torch.tensor(planner.viewpoints[planner.goal[0]], dtype=state.position_m.dtype)
    state.position_m[:] = destination + torch.tensor([anchor_offset, 0., 0.])
    assert environment.request_flight_command("hover", state)["accepted"]
    anchor = environment._hover_position_m.clone()
    state.position_m[:] = destination + torch.tensor([drift_offset, 0., 0.])
    environment.step(state, torch.tensor([20]), step_id=20)
    assert planner.visit_covered[0, planner.masks[0]].all()  # Valid views still count while braking.
    assert planner.status[0] == "finishing" and not planner.completed[0]
    torch.testing.assert_close(environment._hover_position_m, anchor)
    state.position_m[:] = anchor
    environment.step(state, torch.tensor([30]), step_id=30)
    assert not planner.completed[0] and environment._phase[0] == MissionPhase.HOVER
    assert environment.request_flight_command("continue_inspection", state)["accepted"]
    state.position_m[:] = destination
    environment.step(state, torch.tensor([40]), step_id=40)
    assert planner.completed_event[0] and environment._phase[0] == MissionPhase.HOVER
    torch.testing.assert_close(environment._hover_position_m, state.position_m)


def test_manual_hover_inside_final_view_completes_only_after_settling_at_saved_anchor():
    environment = InspectionEnvironment(config(segment_regions=("mirror",)), survey_geometry=component_geometry())
    environment.reset(seed=73)
    environment._phase[:] = MissionPhase.INSPECT
    environment._hold_steps[:] = environment.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    environment.step(state, torch.tensor([10]), step_id=10)
    planner = environment.segment_planner
    destination = torch.tensor(planner.viewpoints[planner.goal[0]], dtype=state.position_m.dtype)
    state.position_m[:] = destination + torch.tensor([.8, 0., 0.])
    assert environment.request_flight_command("hover", state)["accepted"]
    anchor = environment._hover_position_m.clone()
    state.position_m[:] = destination
    environment.step(state, torch.tensor([20]), step_id=20)
    assert planner.status[0] == "finishing" and not planner.completed[0]
    state.position_m[:] = anchor
    state.linear_velocity_mps[:, 0] = .2
    environment.step(state, torch.tensor([30]), step_id=30)
    assert not planner.completed[0]  # Reaching the anchor with excessive residual speed is not settled.
    state.linear_velocity_mps.zero_()
    environment.step(state, torch.tensor([40]), step_id=40)
    assert planner.completed_event[0] and environment._phase[0] == MissionPhase.HOVER
    torch.testing.assert_close(environment._hover_position_m, anchor)


def test_new_command_does_not_reuse_command_step_observation_or_historical_coverage():
    planner, history, positions, phases = started_visit()
    planner.update(positions, phases, history, history, steps=[2])
    assert planner.visit_covered.any()
    old_visit = planner.visit_id[0, 0]
    planner.replace_task(0, SegmentTask(("mirror",)), step=50)
    assert planner.visit_id[0, 0] > old_visit and not planner.visit_covered.any()
    planner.update(positions, phases, history, history, steps=[50])
    position = planner.viewpoints[planner.goal[0]][None]
    planner.update(position, phases, history, history, steps=[50])
    assert not planner.visit_covered.any() and not planner.completed[0]
    assert planner.visit_observation_start_step[0, 0] == -1
    planner.update(position, phases, history, history, steps=[51])
    assert planner.completed_event[0]
    assert planner.visit_observation_start_step[0, 0] == 51
    assert history.all()  # Starting again does not rewrite the historical ledger.


def test_transit_observations_are_ignored_while_aborting_and_resumed_visit_keeps_progress():
    planner, history, positions, phases = started_visit()
    visible = np.zeros_like(history)
    visible[0, np.flatnonzero(planner.masks[0])[:4]] = True
    planner.update(positions, phases, history, visible, steps=[2])
    visit_id = planner.visit_id[0, 0]
    for step, phase in enumerate((MissionPhase.ABORT, MissionPhase.RETURN), start=3):
        planner.update(positions, [phase], history, history, steps=[step])
        assert planner.visit_covered.sum() == 4 and not planner.completed[0]
    planner.update(positions, phases, history, history, steps=[5])
    assert planner.visit_covered.sum() == 8 and planner.visit_id[0, 0] == visit_id
    assert planner.status[0] == "finishing" and not planner.completed[0]


def test_recovery_adds_valid_views_without_reindexing_samples_or_existing_candidates():
    planner, history, positions, phases = started_visit(num_envs=2)
    candidate_arrays = ("viewpoints", "aim_points", "candidate_regions", "candidate_samples")
    original = {name: getattr(planner, name).copy() for name in candidate_arrays}
    original_points, original_regions = planner.geometry.points.copy(), planner.geometry.region.copy()
    count, revision = len(planner.viewpoints), planner.candidate_revision
    # Existing predictions offer no gain, while real geometry still permits fresh offset views.
    planner.visibility_cache = {i: np.zeros(history.shape[1], bool) for i in range(count)}
    planner.attempted[1, -1] = True
    other_attempts = planner.attempted[1].copy()
    planner.goal_age_s[0] = GOAL_TIMEOUT_S
    planner.update(positions, phases, history, np.zeros_like(history), steps=[2, 2])
    assert count < len(planner.viewpoints) <= count + MAX_ADAPTIVE_VIEWS_PER_PASS
    assert planner.candidate_revision > revision
    for name, before in original.items():
        np.testing.assert_array_equal(getattr(planner, name)[:count], before)
    np.testing.assert_array_equal(planner.geometry.points, original_points)
    np.testing.assert_array_equal(planner.geometry.region, original_regions)
    assert planner.attempted.shape == planner.retried.shape == (2, len(planner.viewpoints))
    np.testing.assert_array_equal(planner.attempted[1, :count], other_attempts)
    assert not planner.attempted[1, count:].any() and not planner.retried[:, count:].any()
    assert planner.goal[0] >= count and not planner.visit_covered.any()
    assert planner._predicted_visibility(planner.goal[0]).any()


def test_impossible_views_stop_after_bounded_search_and_new_command_resets_budget(monkeypatch):
    planner, history, positions, phases = started_visit()
    count = len(planner.viewpoints)
    planner.visibility_cache = {i: np.zeros(history.shape[1], bool) for i in range(count)}
    monkeypatch.setattr(planner.geometry, "visible_samples", lambda *args, **kwargs: np.zeros(history.shape[1], bool))
    planner.goal_age_s[0] = GOAL_TIMEOUT_S
    for step in range(2, 12):
        planner.update(positions, phases, history, np.zeros_like(history), steps=[step])
        if planner.status[0] == "no_valid_view":
            break
        planner.goal_age_s[0] = GOAL_TIMEOUT_S
    assert planner.status[0] == "no_valid_view" and planner.goal[0] == -1
    assert 0 < planner.repair_pass[0, 0] <= MAX_ADAPTIVE_PASSES
    assert len(planner.viewpoints) <= count + MAX_ADAPTIVE_PASSES * MAX_ADAPTIVE_VIEWS_PER_PASS
    assert not planner.visit_covered.any() and not planner.completed[0]
    revision, passes = planner.candidate_revision, planner.repair_pass.copy()
    for step in range(20, 25):
        planner.update(positions, phases, history, np.zeros_like(history), steps=[step])
    assert planner.candidate_revision == revision
    np.testing.assert_array_equal(planner.repair_pass, passes)
    planner.replace_task(0, SegmentTask(("mirror",)), step=30)
    assert not planner.repair_pass.any() and not planner.retried.any() and not planner.retries_used.any()
    assert not planner.visit_covered.any() and not planner.completed[0]


def test_failed_useful_view_is_retried_once_then_reports_unmet_instead_of_looping(monkeypatch):
    planner, history, positions, phases = started_visit()
    original_goal = int(planner.goal[0])
    planner.visibility_cache = {i: np.zeros(history.shape[1], bool) for i in range(len(planner.viewpoints))}
    planner.visibility_cache[original_goal] = planner.masks[0].copy()
    monkeypatch.setattr(planner.geometry, "visible_samples", lambda *args, **kwargs: np.zeros(history.shape[1], bool))
    chosen = [original_goal]
    for step in range(2, 12):
        planner.goal_age_s[0] = GOAL_TIMEOUT_S
        planner.update(positions, phases, history, np.zeros_like(history), steps=[step])
        if planner.goal[0] < 0:
            break
        chosen.append(int(planner.goal[0]))
    assert chosen.count(original_goal) == 2
    assert planner.retried[0, original_goal] and 0 < planner.retries_used[0, 0] <= MAX_RETRY_VIEWS
    assert planner.status[0] == "no_valid_view" and not planner.completed[0]
    assert not planner.visit_covered.any()
