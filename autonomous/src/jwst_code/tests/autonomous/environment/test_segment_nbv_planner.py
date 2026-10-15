"""Component coverage, task lifecycle and isolation from the original directional NBV."""
import numpy as np
import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.segment_nbv_planner import (
    SEGMENT_REGIONS, TASK_SEMANTICS, SegmentNBVPlanner, SegmentTask, normalize_inspection_command,
)
from autonomous.environment.surface_survey import SurveyGeometry, SurfaceSurvey


def component_geometry(samples=8):
    triangles = [[[i - 4, 0, 0], [i - 3.5, 0, 0], [i - 4, .5, 0]] for i in range(8)]
    return SurveyGeometry.from_triangles(
        triangles, np.arange(8), [False] * 8, camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=[1, 1], focal_pixels=[5000, 5000], provenance={}, samples_per_region=samples,
        region_names=SEGMENT_REGIONS)


def config(**kwargs):
    return FreeFlyerConfig(inspection_mode="segment_total_nbv", **kwargs)


def test_samples_have_stable_labels_and_triangle_coordinates():
    g, other = component_geometry(512), component_geometry(512)
    assert len(g.points) == 4096
    np.testing.assert_array_equal(g.points, other.points)
    np.testing.assert_array_equal(np.bincount(g.region), [512] * 8)
    np.testing.assert_allclose(g.barycentric.sum(axis=1), 1)
    np.testing.assert_allclose(g.points, np.einsum("ij,ijk->ik", g.barycentric,
                                                 g.visibility.triangles[g.triangle_ids]))


def test_actual_view_updates_all_regions_once_and_prediction_cannot_add_coverage():
    g, cfg = component_geometry(), config(segment_regions=("mirror",))
    survey, planner = SurfaceSurvey(g, cfg, 1), SegmentNBVPlanner(g, cfg, 1)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], survey.covered)
    assert planner.goal[0] >= 0 and not survey.covered.any()
    survey.observe([[0, 0, 25]], np.eye(3)[None], [MissionPhase.INSPECT], [1])
    np.testing.assert_allclose(planner.fractions(survey.covered), 1)
    before = survey.covered.copy()
    survey.observe([[0, 0, 25]], np.eye(3)[None], [MissionPhase.INSPECT], [2])
    np.testing.assert_array_equal(survey.covered, before)


def test_every_selected_region_is_visited_despite_history_and_incidental_observations():
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror", "bus")), 1)
    covered = np.ones((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, covered, steps=[10])
    first = planner.active_region[0]
    assert first in (0, 3) and not planner.visit_covered.any()
    goal = planner.goal[0]
    planner.update(np.array([[0., 25., 0.]]), [MissionPhase.INSPECT], covered, covered, steps=[11])
    assert planner.goal[0] == goal
    assert not planner.switch_event[0] and not planner.visit_covered.any()
    planner.update(planner.viewpoints[goal][None], [MissionPhase.INSPECT], covered, covered, steps=[12])
    assert planner.visit_completed_event[0] and not planner.completed[0]
    assert planner.visit_covered.sum() == 8  # The other region was in view, but its visit has not begun.
    planner.update(planner.viewpoints[goal][None], [MissionPhase.INSPECT], covered, covered, steps=[13])
    assert planner.active_region[0] != first and planner.switch_event[0]
    assert planner.telemetry(covered, [13])["region_visit_coverage"] == [0.]
    planner.update(planner.viewpoints[planner.goal[0]][None], [MissionPhase.INSPECT], covered, covered, steps=[14])
    assert planner.completed_event[0] and planner.visit_covered.sum() == 16
    assert [v["status"] for v in planner.history(0)[0]["visits"]] == ["completed", "completed"]


def test_fresh_threshold_and_repeat_task_do_not_borrow_historical_coverage():
    g = component_geometry(512)
    planner = SegmentNBVPlanner(g, config(segment_regions=("mirror",)), 1)
    covered = np.ones((1, 4096), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, steps=[1])
    position = planner.viewpoints[planner.goal[0]][None]
    fresh = np.zeros_like(covered)
    fresh[0, :486] = True
    planner.update(position, [MissionPhase.HOVER], covered, fresh, steps=[2])
    assert not planner.completed[0]
    fresh[0, 486] = True
    planner.update(position, [MissionPhase.HOVER], covered, fresh, steps=[3])
    assert planner.completed_event[0]
    record = planner.telemetry(covered, [3])
    assert record["region_visit_coverage"] == [487 / 512]
    assert record["mirror_sample_coverage"] == [1]
    assert record["inspection_task_semantics"] == [TASK_SEMANTICS]
    planner.update(position, [MissionPhase.HOVER], covered, fresh, steps=[4])
    assert not planner.completed_event[0]
    previous_visit = planner.visit_id[0, 0]
    planner.replace_task(0, SegmentTask(("mirror",)), step=5)
    assert planner.task_id[0] == 2 and covered.all() and not planner.completed[0]
    assert planner.visit_id[0, 0] > previous_visit and not planner.visit_covered.any()
    planner.update(position, [MissionPhase.INSPECT], covered, fresh, steps=[6])
    assert not planner.visit_covered.any()  # The new selection cannot consume an older view.
    assert len(planner.history(0)) == 2


def test_total_start_activation_deactivation_and_same_step_history_are_independent():
    planner = SegmentNBVPlanner(component_geometry(), FreeFlyerConfig(), 1)
    covered = np.ones((1, 64), bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, covered, steps=[9])
    assert not planner.active[0] and planner.history(0) == []
    assert planner.telemetry(covered, [9])["inspection_mode"] == ["total_nbv"]
    planner.replace_task(0, SegmentTask(("mirror", "bus")), step=10)
    planner.replace_task(0, SegmentTask(("antenna",)), step=10)
    planner.deactivate(0, step=10)
    history = planner.history(0)
    assert [task["status"] for task in history] == ["superseded", "interrupted"]
    assert [task["inspection_task_id"] for task in history] == [1, 2]
    visits = [visit for task in history for visit in task["visits"]]
    assert len({visit["region_visit_id"] for visit in visits}) == 3
    assert all(visit["coverage"] == 0 and visit["end_step"] == 10 for visit in visits)
    history[0]["visits"][0]["status"] = "tampered"
    assert planner.history(0)[0]["visits"][0]["status"] == "superseded"
    assert not planner.requested_samples().any()
    assert not planner.guidance([MissionPhase.INSPECT])[0].any()
    planner.reset([0])
    assert planner.task_id[0] == 0 and not planner.active[0] and planner.history(0) == []


def test_no_visible_candidate_reports_unmet_and_never_fabricates_completion():
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), 1)
    planner.visibility_cache = {i: np.zeros(64, bool) for i in range(len(planner.viewpoints))}
    covered = np.zeros((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered)
    assert planner.status[0] == "no_valid_view" and planner.goal[0] == -1
    assert not planner.completed[0] and not covered.any()


def test_maneuver_pause_keeps_visit_and_completed_records_are_frozen():
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), 1)
    covered = np.ones((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, steps=[1])
    goal, visit = planner.goal[0], planner.visit_id[0, 0]
    position = planner.viewpoints[goal][None]
    partial = np.zeros_like(covered)
    partial[0, :4] = True
    planner.update(position, [MissionPhase.INSPECT], covered, partial, steps=[2])
    for phase in (MissionPhase.ABORT, MissionPhase.RETURN):
        planner.update(position, [phase], covered, covered, steps=[3])
        assert planner.visit_covered.sum() == 4 and planner.goal[0] == goal
    planner.update(position, [MissionPhase.HOVER], covered, covered, steps=[4])
    assert planner.completed_event[0] and planner.visit_id[0, 0] == visit
    before = planner.history(0)
    planner.deactivate(0, step=5)
    planner.update(position, [MissionPhase.INSPECT], covered, covered, steps=[6])
    assert planner.history(0) == before and before[0]["visits"][0]["end_step"] == 4


@pytest.mark.parametrize("reason", ["interrupted", "timeout", "stopped"])
def test_inactive_telemetry_preserves_last_visit_without_owning_guidance(reason):
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror", "bus")), 1)
    covered = np.ones((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, steps=[1])
    region, goal = planner.active_region[0], planner.goal[0]
    sample_ids = np.flatnonzero(planner.masks[region])
    partial = np.zeros_like(covered)
    partial[0, sample_ids[:4]] = True
    planner.update(planner.viewpoints[goal][None], [MissionPhase.INSPECT], covered, partial, steps=[2])
    before = planner.telemetry(covered, [2])
    planner.deactivate(0, step=3, reason=reason)
    after = planner.telemetry(covered, [3])
    assert after["inspection_mode"] == ["total_nbv"] and after["inspection_task_status"] == [reason]
    assert after["region_visit_status"] == [reason]
    for field in ("region_visit_id", "active_region", "region_visit_start_step", "region_visit_observed_count",
                  "region_visit_sample_count", "region_visit_coverage"):
        assert after[field] == before[field]
    assert after["region_visit_coverage"] == [.5]
    assert not planner.requested_samples().any() and not planner.guidance([MissionPhase.INSPECT])[0].any()
    assert all(visit["end_step"] == 3 for visit in planner.history(0)[0]["visits"])


@pytest.mark.parametrize("reason", ["timeout", "stopped"])
def test_episode_finalization_keeps_completed_visit_and_task_facts(reason):
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), 1)
    covered = np.ones((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered, steps=[1])
    planner.update(planner.viewpoints[planner.goal[0]][None], [MissionPhase.INSPECT], covered, covered, steps=[2])
    record = planner.history(0)
    planner.deactivate(0, step=3, reason=reason)
    assert planner.history(0) == record
    final = planner.telemetry(covered, [3])
    assert final["inspection_mode"] == ["total_nbv"]
    assert final["region_visit_status"] == ["completed"] and final["region_visit_coverage"] == [1.]
    assert not final["region_visit_completed_event"][0] and not planner.active[0]


def test_gain_beats_nearest_zero_gain_candidate():
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), 1)
    planner.visibility_cache = {i: np.zeros(64, bool) for i in range(len(planner.viewpoints))}
    candidates = np.flatnonzero(planner.candidate_regions == 0)
    planner.visibility_cache[candidates[-1]][:8] = True
    planner.update(planner.viewpoints[candidates[0]][None], [MissionPhase.INSPECT], np.zeros((1, 64), bool))
    assert planner.goal[0] == candidates[-1]


def test_segment_controller_brakes_at_view_without_changing_total_cruise():
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
    radial = torch.tensor([[1., 0., 0.]])
    segment = SegmentScriptedFlightController(config())
    original = ScriptedFlightController(FreeFlyerConfig())
    assert segment._inspection_tangent(radial, radial).norm() == 0
    assert original._inspection_tangent(radial, radial).norm() == 1
    near = torch.tensor([[1., .001, 0.]])
    far = torch.tensor([[0., 1., 0.]])
    assert segment._inspection_tangent(radial, near).norm() < segment._inspection_tangent(radial, far).norm()


def test_task_command_obeys_delay_and_rejects_phase_changed_before_delivery():
    env = InspectionEnvironment(config(command_delay_steps=5), survey_geometry=component_geometry())
    env.reset(seed=4)
    env._phase[:] = MissionPhase.INSPECT
    state = TargetRelativeState(torch.tensor([[25., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    result = env.request_inspection_task({"regions": ["bus"]}, state)
    assert result["queued"] and env.segment_planner.task_id[0] == 1
    env._phase[:] = MissionPhase.ABORT
    env._deliver_due_commands(state, result["due_step_id"])
    assert not env.delivered_commands[-1]["accepted"] and env.segment_planner.task_id[0] == 1


def test_segment_completion_enters_hover_without_resetting_episode_or_observation_contract():
    env = InspectionEnvironment(config(segment_regions=("mirror",)), survey_geometry=component_geometry())
    env.reset(seed=4)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = env.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    env.step(state, torch.tensor([10]), step_id=10)
    assert env._phase[0] == MissionPhase.INSPECT and not env.segment_planner.visit_covered.any()
    state.position_m[:] = torch.tensor(env.segment_planner.viewpoints[env.segment_planner.goal[0]])
    env.step(state, torch.tensor([20]), step_id=20)
    assert env._phase[0] == MissionPhase.HOVER
    torch.testing.assert_close(env._hover_position_m, state.position_m)
    assert env.surface_survey.covered.all() and env.step_count[0] == 20
    assert env.build_policy_observation(state).shape == (1, 18)
    assert env.get_last_telemetry()["inspection_task_completed_event"] == [True]
    assert "continue_inspection" not in env.flight_state()["available_commands"]
    # Returning after an abort of an already completed task must settle in Hover again.
    env._phase[:] = MissionPhase.INSPECT
    env.step(state, torch.tensor([21]), step_id=21)
    assert env._phase[0] == MissionPhase.HOVER and not env.segment_planner.completed_event[0]
    assert env.request_inspection_task({"regions": ["bus"]}, state)["accepted"]
    assert env._phase[0] == MissionPhase.INSPECT and env.surface_survey.covered.all()
    assert env.segment_planner.task_id[0] == 2
    env.step(state, torch.tensor([22]), step_id=22)
    assert not env.segment_planner.visit_covered.any()
    state.position_m[:] = torch.tensor(env.segment_planner.viewpoints[env.segment_planner.goal[0]])
    env.step(state, torch.tensor([30]), step_id=30)
    assert env.segment_planner.completed_event[0] and env._phase[0] == MissionPhase.HOVER
    assert env.get_last_telemetry()["unique_coverage_fraction"].item() < env.mission_cfg.coverage_target
    assert env.request_inspection_task({"mode": "total_nbv"}, state)["accepted"]
    env.step(state, torch.tensor([31]), step_id=31)
    telemetry = env.get_last_telemetry()
    assert telemetry["inspection_mode"] == ["total_nbv"]
    assert telemetry["region_visit_status"] == ["completed"]  # Historical fact remains visible.
    assert not telemetry["task_success"].item()  # It cannot qualify the original Total mission.


def test_completion_waits_for_automatic_ownership_but_manual_observations_are_retained():
    env = InspectionEnvironment(config(segment_regions=("mirror",)), survey_geometry=component_geometry())
    env.reset(seed=4)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = env.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    env.set_manual_control(True)
    env.step(state, torch.tensor([10]), step_id=10)
    assert env._phase[0] == MissionPhase.INSPECT and env.surface_survey.covered.all()
    assert not env.segment_planner.completed[0]
    env.set_manual_control(False)
    env.step(state, torch.tensor([20]), step_id=20)
    assert env._phase[0] == MissionPhase.INSPECT and not env.segment_planner.visit_covered.any()
    state.position_m[:] = torch.tensor(env.segment_planner.viewpoints[env.segment_planner.goal[0]])
    env.step(state, torch.tensor([30]), step_id=30)
    assert env._phase[0] == MissionPhase.HOVER and env.segment_planner.completed[0]


def test_total_nbv_keeps_region_planner_dormant_and_original_coverage_cycle():
    env = InspectionEnvironment(FreeFlyerConfig(), survey_geometry=component_geometry())
    env.reset(seed=4)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = env.mission_cfg.hold_min_steps
    env._covered[:] = True
    state = TargetRelativeState(torch.tensor([[25., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    env.step(state, torch.tensor([10]), step_id=10)
    assert not env.segment_planner.active[0] and env._phase[0] == MissionPhase.INSPECT
    assert env._cycle_id[0] == 2 and not env._covered.any()


@pytest.mark.parametrize("kwargs", [{"regions": []}, {"regions": ["mirror", "mirror"]},
                                    {"coverage_target": float("nan")}, {"coverage_target": True},
                                    {"planning_mode": "global"},
                                    {"planning_mode": "global", "completion_rule": "aggregate"},
                                    {"planning_mode": "sequential", "completion_rule": "aggregate"}])
def test_invalid_task_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SegmentTask(**kwargs)


def test_runtime_inspection_command_uses_the_same_strict_task_contract():
    assert normalize_inspection_command({"mode": "total_nbv"}) == {"mode": "total_nbv"}
    task = normalize_inspection_command({"regions": ["bus"], "coverage_target": .8})
    assert task == {"mode": "segment_total_nbv", "regions": ("bus",), "planning_mode": "sequential",
                    "completion_rule": "per_region", "coverage_target": .8}
    for parameters in ({"mode": "total_nbv", "regions": ["bus"]}, {"planning_mode": "global"},
                       {"completion_rule": "aggregate"}, {"mode": "unsupported"}, {"unknown": 1}, None):
        with pytest.raises(ValueError):
            normalize_inspection_command(parameters)
