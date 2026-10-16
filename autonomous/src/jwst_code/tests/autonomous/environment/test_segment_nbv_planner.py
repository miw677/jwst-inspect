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
    assert not planner.switch_event[0] and planner.visit_covered.sum() == 8
    assert not planner.visit_completed_event[0]  # Transit observations count; completion still needs arrival.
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


def test_no_visible_candidate_reports_unmet_and_never_fabricates_completion(monkeypatch):
    planner = SegmentNBVPlanner(component_geometry(), config(segment_regions=("mirror",)), 1)
    planner.visibility_cache = {i: np.zeros(64, bool) for i in range(len(planner.viewpoints))}
    monkeypatch.setattr(planner.geometry, "visible_samples", lambda *args, **kwargs: np.zeros(64, bool))
    covered = np.zeros((1, 64), dtype=bool)
    planner.update(np.array([[0., 0., 25.]]), [MissionPhase.INSPECT], covered)
    assert planner.status[0] == "no_valid_view" and planner.goal[0] == -1
    assert not planner.completed[0] and not covered.any()
    planner.deactivate(0, step=8000, reason="timeout")
    task = planner.history(0)[0]
    assert task['status'] == task['end_reason'] == 'timeout'
    assert task['reason'] == task['visits'][0]['reason'] == 'no_valid_view'
    assert task['candidate_visibility']['mirror']['sample_count'] == 8


def test_oblique_candidates_reach_surface_blocked_along_every_normal_seed():
    triangles = [[[i - 4, 0, 0], [i - 3.5, 0, 0], [i - 4, .5, 0]] for i in range(8)]
    # A small unlabeled overhang blocks antenna's vertical normals; diagonal views see underneath.
    triangles += [[[.9, -.1, .2], [1.6, -.1, .2], [1.6, .6, .2]],
                  [[.9, -.1, .2], [1.6, .6, .2], [.9, .6, .2]]]
    g = SurveyGeometry.from_triangles(
        triangles, [*range(8), -1, -1], [False] * 10, camera_rotation=np.eye(3),
        camera_offset_m=np.zeros(3), tan_half_fov=[1, 1], focal_pixels=[5000, 5000],
        provenance={}, samples_per_region=32, region_names=SEGMENT_REGIONS)
    antenna_ids = np.flatnonzero(g.region == SEGMENT_REGIONS.index('antenna'))
    normal_positions = g.points[antenna_ids] + 25 * g.normals[antenna_ids]
    assert not g.visibility.clear(normal_positions, g.points[antenna_ids]).any()
    planner = SegmentNBVPlanner(g, FreeFlyerConfig(), 1)
    original = [array.copy() for array in (planner.viewpoints, planner.aim_points, planner.candidate_regions,
                                          planner.candidate_samples)]
    assert not planner.candidate_visibility and planner.candidate_revision == 1
    planner.replace_task(0, SegmentTask(('antenna',)))
    assert set(planner.candidate_visibility) == {'antenna'} and planner.candidate_revision == 2
    for before, after in zip(original, (planner.viewpoints, planner.aim_points, planner.candidate_regions,
                                        planner.candidate_samples)):
        np.testing.assert_array_equal(before, after[:len(before)])
    assert len(planner.viewpoints) > len(original[0])
    planner.replace_task(0, SegmentTask(('antenna',)), step=1)
    assert planner.candidate_revision == 2  # Repeat visits reuse candidates, not earlier observations.
    diagnostic = planner.candidate_visibility['antenna']
    assert diagnostic['predicted_reachable_count'] == diagnostic['sample_count'] == 32
    np.testing.assert_allclose(np.linalg.norm(planner.viewpoints, axis=1), planner.cfg.standoff_m)
    assert not planner.visit_covered.any()  # Prediction cannot earn coverage.


def test_runtime_task_does_not_consume_unused_total_segment_configuration():
    cfg = FreeFlyerConfig(inspection_mode='total_nbv', segment_regions=(), segment_coverage_target=-1)
    planner = SegmentNBVPlanner(component_geometry(), cfg, 1)
    assert planner.history(0) == [] and not planner.candidate_visibility
    planner.replace_task(0, SegmentTask(('mirror',)))
    assert planner.tasks[0].regions == ('mirror',)
    planner.reset([0])
    assert planner.history(0) == [] and not planner.active[0]


def test_calibrated_prediction_aims_from_optical_center():
    g = component_geometry()
    g.camera_offset_m = np.array([1.2, -.8, .5])
    planner = SegmentNBVPlanner(g, config(segment_regions=('mirror',)), 1)
    position, target = planner.viewpoints[0], planner.aim_points[0]
    body = planner._view_rotation(position, target)
    origin = position + body @ g.camera_offset_m
    optical_forward = -(body @ g.camera_rotation)[:, 2]
    sightline = target - origin
    sightline /= np.linalg.norm(sightline)
    assert optical_forward @ sightline > 1 - 1e-9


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
    # Isolate scoring of the fixed pool; live selection may now add another useful nearby pose.
    goal, _ = planner._best_goal(0, planner.viewpoints[candidates[0]], np.ones(64, bool), 0)
    assert goal == candidates[-1]


def test_segment_controller_brakes_at_view_without_changing_total_cruise():
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
    radial = torch.tensor([[1., 0., 0.]])
    segment = SegmentScriptedFlightController(config(), region_planner=SegmentNBVPlanner(component_geometry(), config(), 1))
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
    env = InspectionEnvironment(config(segment_regions=("mirror",), region_history_enabled=True),
                                survey_geometry=component_geometry())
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
    assert env.regional.observer.covered.all() and env.step_count[0] == 20
    assert env.build_policy_observation(state).shape == (1, 18)
    assert env.get_last_telemetry()["inspection_task_completed_event"] == [True]
    assert "continue_inspection" not in env.flight_state()["available_commands"]
    # Returning after an abort cannot immediately Hover away from its completed component view.
    env._phase[:] = MissionPhase.INSPECT
    completed_position = state.position_m.clone()
    state.position_m[:] = torch.tensor([[0., 25., 0.]])
    env.step(state, torch.tensor([21]), step_id=21)
    assert env._phase[0] == MissionPhase.INSPECT and not env.segment_planner.completed_event[0]
    state.position_m[:] = completed_position
    env.step(state, torch.tensor([30]), step_id=30)
    assert env._phase[0] == MissionPhase.HOVER and not env.segment_planner.completed_event[0]
    assert env.request_inspection_task({"regions": ["bus"]}, state)["accepted"]
    assert env._phase[0] == MissionPhase.INSPECT and env.regional.observer.covered.all()
    assert env.segment_planner.task_id[0] == 2
    env.step(state, torch.tensor([40]), step_id=40)
    assert not env.segment_planner.visit_covered.any()
    state.position_m[:] = torch.tensor(env.segment_planner.viewpoints[env.segment_planner.goal[0]])
    env.step(state, torch.tensor([50]), step_id=50)
    assert env.segment_planner.completed_event[0] and env._phase[0] == MissionPhase.HOVER
    assert env.get_last_telemetry()["unique_coverage_fraction"].item() < env.mission_cfg.coverage_target
    assert env.request_inspection_task({"mode": "total_nbv"}, state)["accepted"]
    env.step(state, torch.tensor([51]), step_id=51)
    telemetry = env.get_last_telemetry()
    assert telemetry["inspection_mode"] == ["total_nbv"]
    assert telemetry["region_visit_status"] == ["completed"]  # Historical fact remains visible.
    assert not telemetry["task_success"].item()  # It cannot qualify the original Total mission.


def test_completion_waits_for_automatic_ownership_but_manual_observations_are_retained():
    env = InspectionEnvironment(config(segment_regions=("mirror",), region_history_enabled=True),
                                survey_geometry=component_geometry())
    env.reset(seed=4)
    env._phase[:] = MissionPhase.INSPECT
    env._hold_steps[:] = env.mission_cfg.hold_min_steps
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    env.set_manual_control(True)
    env.step(state, torch.tensor([10]), step_id=10)
    assert env._phase[0] == MissionPhase.INSPECT and env.regional.observer.covered.all()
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
    assert env.segment_planner is None and env.regional.observer is None
    assert env._phase[0] == MissionPhase.INSPECT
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


def witness_geometry(samples=8):
    """Attach one genuine calibrated clear view per sampled point to a simple labelled surface fixture."""
    from autonomous.environment.surface_survey import aim_camera_rotation
    geometry = component_geometry(samples)
    geometry.camera_rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    geometry.camera_offset_m = np.array([.4, -.6, .3])
    positions = np.repeat([[0., 0., 25.]], len(geometry.points), axis=0)
    rotations = np.array([aim_camera_rotation(geometry, position, aim)
                          for position, aim in zip(positions, geometry.points)])
    geometry.provenance["inspection_witnesses"] = {
        "positions_m": positions.tolist(), "aim_points_m": geometry.points.tolist(),
        "body_rotations": rotations.tolist(), "sample_view_ids": list(range(len(geometry.points))),
        "standoff_m": 25.,
    }
    return geometry


def test_verified_witnesses_keep_every_clear_sample_view_without_normal_seed_cap():
    geometry = witness_geometry(80)
    planner = SegmentNBVPlanner(geometry, config(segment_regions=("mirror",)), 1)
    assert np.count_nonzero(planner.candidate_regions == 0) == 80
    assert planner.candidate_visibility["mirror"]["predicted_reachable_count"] == 80
    assert not planner.visit_covered.any()
    planner.update([[0., 0., 25.]], [MissionPhase.INSPECT], np.zeros((1, 640), bool), steps=[1])
    selected, rotations = planner.attitude_guidance(planner.viewpoints[planner.goal], [MissionPhase.INSPECT])
    assert selected.tolist() == [True]
    np.testing.assert_allclose(rotations[0], planner._candidate_rotation(planner.goal[0]), atol=1e-10)
    assert not planner.visit_covered.any(), "A verified candidate is not an actual camera observation"


@pytest.mark.parametrize("fault", ["wrong_shell", "blocked_view", "invalid_rotation", "unmapped_sample", "inconsistent_aim"])
def test_invalid_witness_contract_is_rejected_instead_of_claiming_sample_reachability(fault):
    geometry = witness_geometry()
    witness = geometry.provenance["inspection_witnesses"]
    if fault == "wrong_shell":
        witness["standoff_m"] = 24.
    elif fault == "blocked_view":
        witness["body_rotations"][0] = np.eye(3).tolist()  # Mounted optics now face sideways.
    elif fault == "invalid_rotation":
        witness["body_rotations"][0][0][0] = 9.
    elif fault == "inconsistent_aim":
        witness["aim_points_m"][0][0] += 1.
    else:
        witness["sample_view_ids"][0] = -1
    with pytest.raises(ValueError, match="witness"):
        SegmentNBVPlanner(geometry, config(segment_regions=("mirror",)), 1)


def test_regional_controller_executes_predicted_mount_roll_instead_of_transported_roll(monkeypatch):
    from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
    from autonomous.environment.flight_math import rotate_vectors_xyzw
    geometry, cfg = witness_geometry(), config(segment_regions=("mirror",), camera_up_axis_body="z")
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    planner.update([[0., 0., 25.]], [MissionPhase.INSPECT], np.zeros((1, 64), bool), steps=[1])
    controller = SegmentScriptedFlightController(cfg, region_planner=planner)
    captured = []
    def capture_attitude(observation, desired, **kwargs):
        captured.append(desired.clone())
        return torch.zeros((len(observation), 3), dtype=observation.dtype)
    monkeypatch.setattr(controller, "torque_for_attitude", capture_attitude)
    observation = torch.zeros((1, 18), dtype=torch.float64)
    observation[:, :3] = torch.tensor(planner.viewpoints[planner.goal] / cfg.max_range_m)
    for roll in (.2, 2.4):
        observation[0, 3:7] = torch.tensor([np.sin(roll / 2), 0., 0., np.cos(roll / 2)])
        controller.reset()
        controller.act(observation, navigation_goal=torch.tensor([[0., 0., 1.]]),
                       pointing_direction=torch.tensor([[0., 0., -1.]]), inspection_enabled=True,
                       flight_phase=torch.tensor([MissionPhase.INSPECT]))
    expected = planner._candidate_rotation(planner.goal[0])
    for quaternion in captured:
        columns = [rotate_vectors_xyzw(quaternion, torch.tensor(axis, dtype=quaternion.dtype)[None])[0].numpy()
                   for axis in np.eye(3)]
        np.testing.assert_allclose(np.column_stack(columns), expected, atol=1e-8)
    assert controller._pointing_phases is None


def test_region_attitude_keeps_noninspection_maneuvers_and_inactive_total_on_original_law():
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.controllers.segment_scripted_controller import SegmentScriptedFlightController
    geometry, cfg = witness_geometry(), config(segment_regions=("mirror",), camera_up_axis_body="z")
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    planner.update([[0., 0., 25.]], [MissionPhase.INSPECT], np.zeros((1, 64), bool), steps=[1])
    adaptive, original = SegmentScriptedFlightController(cfg, region_planner=planner), ScriptedFlightController(cfg)
    observation = torch.zeros((1, 18), dtype=torch.float64)
    observation[0, 2], observation[0, 6] = 25 / cfg.max_range_m, 1.
    for phase in (MissionPhase.APPROACH, MissionPhase.ABORT, MissionPhase.OUTER_ORBIT, MissionPhase.RETURN):
        adaptive.reset()
        original.reset()
        inputs = dict(pointing_direction=torch.tensor([[1., 0., -.2]]), flight_phase=torch.tensor([phase]),
                      orbit_normal=torch.tensor([[0., 1., 0.]], dtype=observation.dtype))
        torch.testing.assert_close(adaptive.act(observation, **inputs), original.act(observation, **inputs),
                                   rtol=0, atol=0)
    planner.deactivate(0, step=2)
    adaptive.reset()
    original.reset()
    inputs = dict(pointing_direction=torch.tensor([[1., 0., -.2]]), flight_phase=torch.tensor([MissionPhase.INSPECT]))
    torch.testing.assert_close(adaptive.act(observation, **inputs), original.act(observation, **inputs), rtol=0, atol=0)
