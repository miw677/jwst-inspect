"""Regional views use a shared visibility predicate and balance coverage against transfer cost."""
import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.segment_nbv_planner import (
    FAILED_VIEW_POSITION_TOLERANCE_M, GOAL_TIMEOUT_S, MAX_INITIAL_SHELL_VIEWS, SEGMENT_REGIONS,
    SHELL_SEARCH_DIRECTIONS,
    SegmentNBVPlanner, SegmentTask,
)
from autonomous.environment.surface_survey import SurveyGeometry, SurfaceSurvey
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry


def select_at(geometry, region, direction):
    """Ask the public task loop for its first goal at a known safe-shell position."""
    cfg = FreeFlyerConfig(inspection_mode="segment_total_nbv", segment_regions=(region,))
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    position = cfg.standoff_m * np.asarray(direction, dtype=float)
    position /= np.linalg.norm(direction)
    survey = SurfaceSurvey(geometry, cfg, 1)
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, steps=[1])
    return planner, survey, position


def test_current_oblique_view_avoids_unnecessary_trip_to_normal_seed():
    geometry = component_geometry(32)
    before_points, before_normals = geometry.points.copy(), geometry.normals.copy()
    angle = np.deg2rad(40)
    planner, survey, position = select_at(geometry, "mirror", [np.sin(angle), 0, np.cos(angle)])
    goal = int(planner.goal[0])
    assert goal >= 0
    np.testing.assert_allclose(planner.viewpoints[goal], position, atol=1e-10)
    assert not planner.visit_covered.any() and not survey.covered.any()
    rotation = planner._view_rotation(position, planner.aim_points[goal])
    observed = survey.observe(position[None], rotation[None], [MissionPhase.INSPECT], [1.],
                              planner.requested_samples(), track_history=False)
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, observed, steps=[10])
    assert planner.completed[0] and planner.visit_covered[0, geometry.region == 0].sum() == 32
    assert not survey.covered.any()  # Fresh regional coverage does not silently enable cumulative history.
    np.testing.assert_array_equal(geometry.points, before_points)
    np.testing.assert_array_equal(geometry.normals, before_normals)
    np.testing.assert_allclose(np.linalg.norm(planner.viewpoints, axis=1), planner.cfg.standoff_m)


def test_occluded_current_position_cannot_win_through_zero_travel():
    triangles = [[[i - 4, 0, 0], [i - 3.5, 0, 0], [i - 4, .5, 0]] for i in range(8)]
    triangles += [[[.9, -.1, .2], [1.6, -.1, .2], [1.6, .6, .2]],
                  [[.9, -.1, .2], [1.6, .6, .2], [.9, .6, .2]]]
    geometry = SurveyGeometry.from_triangles(
        triangles, [*range(8), -1, -1], [False] * 10, camera_rotation=np.eye(3),
        camera_offset_m=np.zeros(3), tan_half_fov=[1, 1], focal_pixels=[5000, 5000],
        provenance={}, samples_per_region=32, region_names=SEGMENT_REGIONS)
    planner, survey, position = select_at(geometry, "antenna", [0, 0, 1])
    ids = np.flatnonzero(geometry.region == SEGMENT_REGIONS.index("antenna"))
    assert not geometry.visibility.clear(position, geometry.points[ids]).any()
    goal = int(planner.goal[0])
    assert goal >= 0 and np.linalg.norm(planner.viewpoints[goal] - position) > 1
    rotation = planner._view_rotation(planner.viewpoints[goal], planner.aim_points[goal])
    visible = geometry.visible_samples(planner.viewpoints[goal], rotation, ids)
    assert visible[planner.candidate_samples[goal]]
    assert not planner.visit_covered.any() and not survey.covered.any()


def test_nearby_search_does_not_accept_grazing_optical_angle():
    geometry = component_geometry(32)
    angle = np.deg2rad(80)
    planner, _, position = select_at(geometry, "mirror", [np.sin(angle), 0, np.cos(angle)])
    ids = np.flatnonzero(geometry.region == 0)
    rotation = planner._view_rotation(position, geometry.points[ids[0]])
    assert not geometry.visible_samples(position, rotation, ids).any()
    goal = int(planner.goal[0])
    assert goal >= 0 and np.linalg.norm(planner.viewpoints[goal] - position) > 1
    goal_rotation = planner._view_rotation(planner.viewpoints[goal], planner.aim_points[goal])
    assert geometry.visible_samples(planner.viewpoints[goal], goal_rotation, ids).any()


@pytest.mark.parametrize('coverage_target, selected_region, expected_gain', [(.95, 'mirror', 31), (1., 'bus', 32)])
def test_multiple_regions_choose_far_high_gain_over_current_single_point(
    coverage_target, selected_region, expected_gain,
):
    geometry = component_geometry(32)
    mirror_ids = np.flatnonzero(geometry.region == SEGMENT_REGIONS.index("mirror"))
    # One mirror patch faces the current +Z camera; the other mirror patches and all Bus face -Z.
    # At 95%, both far views supply the required 31 points, so the shorter Mirror trip wins.
    # At 100%, Bus's 32nd point is useful and outweighs the slightly longer trip. Both beat one nearby point.
    geometry.normals[mirror_ids[1:]] *= -1
    geometry.normals[geometry.region == SEGMENT_REGIONS.index("bus")] *= -1
    cfg = FreeFlyerConfig(inspection_mode="segment_total_nbv", segment_regions=("mirror", "bus"),
                         segment_coverage_target=coverage_target)
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    position = np.array([[0., 0., cfg.standoff_m]])
    covered = np.zeros_like(planner.visit_covered)
    planner.update(position, [MissionPhase.INSPECT], covered, steps=[1])
    region = SEGMENT_REGIONS.index(selected_region)
    assert planner.active_region[0] == region
    assert planner._predicted_visibility(planner.goal[0])[geometry.region == region].sum() == expected_gain
    assert np.linalg.norm(planner.viewpoints[planner.goal[0]] - position[0]) > cfg.standoff_m
    nearby_rotation = planner._view_rotation(position[0], geometry.points[mirror_ids[0]])
    assert geometry.visible_samples(position[0], nearby_rotation, mirror_ids).sum() == 1
    assert not planner.visit_covered.any() and not covered.any()


def test_two_second_arrival_without_camera_frame_keeps_goal_until_timeout():
    planner, survey, position = select_at(component_geometry(32), "mirror", [0, 0, 1])
    goal = int(planner.goal[0])
    position = planner.viewpoints[goal].copy()
    for step in range(2, 32):
        planner.update(position[None], [MissionPhase.INSPECT], survey.covered, steps=[step])
    assert planner.reached_hold_s[0] >= 2
    assert planner.goal[0] == goal and not planner.attempted[0, goal]
    assert not planner.completed[0] and not planner.visit_covered.any()
    planner.goal_age_s[0] = GOAL_TIMEOUT_S - planner.cfg.dt_s / 2
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, steps=[32])
    assert planner.attempted[0, goal] and planner.goal[0] != goal
    assert not planner.completed[0] and not planner.visit_covered.any()


def test_valid_pending_region_does_not_spend_repair_budget_on_an_inaccessible_region(monkeypatch):
    geometry = component_geometry(32)
    cfg = FreeFlyerConfig(inspection_mode="segment_total_nbv", segment_regions=("mirror", "bus"))
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    mirror = SEGMENT_REGIONS.index("mirror")
    candidate = int(np.flatnonzero(planner.candidate_regions == mirror)[0])
    # Isolate the region-selection decision after geometric search has returned one useful region
    # and one inaccessible region. The latter should get its recovery budget only when needed.
    monkeypatch.setattr(planner, "_nearby_candidates", lambda *args: None)
    monkeypatch.setattr(planner, "_best_goal", lambda index, position, objective, region, **kwargs:
                        (candidate, 1.) if region == mirror else (-1, -np.inf))
    def unexpected_recovery(*args, **kwargs):
        raise AssertionError("Repairing the inaccessible region should wait until useful work is finished")
    monkeypatch.setattr(planner, "_recover_goal", unexpected_recovery)
    planner.update(planner.viewpoints[candidate][None], [MissionPhase.INSPECT],
                   np.zeros_like(planner.visit_covered), steps=[1])
    assert planner.active_region[0] == mirror and planner.goal[0] == candidate
    assert not planner.repair_pass.any() and not planner.visit_covered.any()


def test_whole_shell_finds_exposed_side_views_when_normal_seeds_are_all_occluded():
    triangles = [[[i - 4, 0, 0], [i - 3.5, 0, 0], [i - 4, .5, 0]] for i in range(8)]
    # A separate overhead plate blocks the target's normals; clear oblique views remain below 75 degrees.
    # Exposed side views remain possible; neither the plate nor the target samples may be removed.
    triangles += [[[0, -1, .8], [2.5, -1, .8], [2.5, 1.5, .8]],
                  [[0, -1, .8], [2.5, 1.5, .8], [0, 1.5, .8]]]
    geometry = SurveyGeometry.from_triangles(
        triangles, [*range(8), -1, -1], [False] * 10, camera_rotation=np.eye(3),
        camera_offset_m=np.zeros(3), tan_half_fov=[1, 1], focal_pixels=[5000, 5000],
        provenance={}, samples_per_region=32, region_names=SEGMENT_REGIONS,
        visibility_profile="component_clear_v2")
    cfg = FreeFlyerConfig(inspection_mode="total_nbv")
    planner = SegmentNBVPlanner(geometry, cfg, 1)
    region = SEGMENT_REGIONS.index("antenna")
    assert not np.any(planner.candidate_regions == region)
    original_points = geometry.points.copy()
    before = len(planner.viewpoints)
    planner.replace_task(0, SegmentTask(("antenna",)), step=1)
    assert before < len(planner.viewpoints) <= before + MAX_INITIAL_SHELL_VIEWS
    candidates = np.flatnonzero(planner.candidate_regions == region)
    predicted = np.logical_or.reduce([planner._predicted_visibility(int(c)) for c in candidates])
    assert predicted[geometry.region == region].sum() == 32
    for candidate in candidates:
        sample = planner.candidate_samples[candidate]
        rotation = planner._view_rotation(planner.viewpoints[candidate], planner.aim_points[candidate])
        assert geometry.visible_samples(planner.viewpoints[candidate], rotation, np.array([sample]))[sample]
    np.testing.assert_array_equal(geometry.points, original_points)
    np.testing.assert_allclose(np.linalg.norm(planner.viewpoints, axis=1), cfg.standoff_m)
    assert len(planner.shell_positions[0]) == SHELL_SEARCH_DIRECTIONS + 6
    assert not planner.visit_covered.any()


def test_global_shell_search_is_not_repeated_at_each_control_step_or_same_region_task(monkeypatch):
    planner, survey, position = select_at(component_geometry(32), "mirror", [0, 0, 1])
    def unexpected_search(*args, **kwargs):
        raise AssertionError("The global shell must not be rebuilt while a valid goal remains locked")
    monkeypatch.setattr(planner, "_search_shell_candidates", unexpected_search)
    for step in range(2, 32):
        planner.update(position[None], [MissionPhase.INSPECT], survey.covered, steps=[step])
    planner.replace_task(0, SegmentTask(("mirror",)), step=32)
    assert not planner.visit_covered.any() and not planner.completed[0]


def test_actual_camera_misalignment_rejects_near_repeats_then_new_visit_clears_it():
    triangles = [[[-i, -.2, -.2], [-i, .2, -.2], [-i, 0, .2]] for i in range(8)]
    geometry = SurveyGeometry.from_triangles(
        triangles, range(8), [False] * 8, camera_rotation=np.eye(3), camera_offset_m=[.4, 0, 0],
        tan_half_fov=[1, 1], focal_pixels=[5000, 5000], provenance={}, samples_per_region=32,
        region_names=SEGMENT_REGIONS, visibility_profile="component_clear_v2")
    planner, survey, position = select_at(geometry, "mirror", [.002, 0, 1])
    goal = int(planner.goal[0])
    position = planner.viewpoints[goal].copy()
    predicted = planner._view_rotation(position, planner.aim_points[goal])
    actual = predicted @ np.diag([-1., 1., -1.])
    assert planner._predicted_visibility(goal)[geometry.region == 0].all()
    observed = survey.observe(position[None], actual[None], [MissionPhase.INSPECT], [1.],
                              planner.requested_samples(), track_history=False)
    assert not observed.any()  # The actual camera has not tracked the predicted attitude at this position.
    planner.goal_age_s[0] = GOAL_TIMEOUT_S
    before = len(planner.viewpoints)
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, observed, steps=[10], measured=[True])
    assert len(planner.failed_views[0]) == 1 and not planner.visit_covered.any()
    assert planner.goal[0] >= 0
    assert np.linalg.norm(planner.viewpoints[planner.goal[0]] - position) > FAILED_VIEW_POSITION_TOLERANCE_M
    for candidate in range(before, len(planner.viewpoints)):
        assert not planner._failed_view(0, 0, planner.viewpoints[candidate], planner.aim_points[candidate],
                                        planner._predicted_visibility(candidate), ~planner.visit_covered[0])
    # A new command means a fresh visit, including another chance to observe a previously failed view.
    planner.replace_task(0, SegmentTask(("mirror",)), step=20)
    assert not planner.failed_views[0] and not planner.visit_covered.any()


def test_nonmeasurement_or_replayed_frame_cannot_register_a_failed_view():
    for measured, step in ((False, 10), (True, 1)):
        planner, survey, position = select_at(component_geometry(32), "mirror", [0, 0, 1])
        position = planner.viewpoints[planner.goal[0]].copy()
        planner.goal_age_s[0] = GOAL_TIMEOUT_S
        planner.update(position[None], [MissionPhase.INSPECT], survey.covered, np.zeros_like(survey.covered),
                       steps=[step], measured=[measured])
        assert not planner.failed_views[0] and not planner.visit_covered.any()


def test_reached_view_with_real_gain_is_not_blacklisted_after_later_no_progress_timeout():
    planner, survey, position = select_at(component_geometry(32), "mirror", [0, 0, 1])
    goal = int(planner.goal[0])
    position = planner.viewpoints[goal].copy()
    observed = np.zeros_like(survey.covered)
    sample = next(i for i in np.flatnonzero(planner.masks[0]) if i != planner.candidate_samples[goal])
    observed[0, sample] = True
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, observed, steps=[2], measured=[True])
    assert planner.goal_gained[0] and planner.visit_covered.sum() == 1
    planner.goal_age_s[0] = GOAL_TIMEOUT_S
    planner.update(position[None], [MissionPhase.INSPECT], survey.covered, np.zeros_like(observed),
                   steps=[3], measured=[True])
    assert not planner.failed_views[0]
