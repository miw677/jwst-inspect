"""Regional view selection values only the observations still required by the current visit."""
import numpy as np
import pytest

from autonomous.environment.definitions import MissionPhase
from autonomous.environment.segment_nbv_planner import SegmentNBVPlanner
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry, config


def two_clear_views(*, target=.95, covered_count=486):
    """Reuse real fixture rays with two safe poses: one nearby missing sample versus four farther away.

    As in the existing nearby-view tests, sample normals isolate different optical faces. All 512
    samples remain present, the original triangles still occlude rays, and visibility is never mocked.
    The rest of the planner's candidates are excluded only to isolate this two-option scoring decision.
    """
    geometry = component_geometry(512)
    planner = SegmentNBVPlanner(geometry, config(segment_regions=("mirror",), segment_coverage_target=target), 1)
    region = 0
    ids = np.flatnonzero(planner.masks[region])
    near_sample, far_samples = ids[486], ids[487:491]
    geometry.normals[ids] = [0., 0., -1.]
    geometry.normals[near_sample] = [-np.sin(np.deg2rad(45)), 0., np.cos(np.deg2rad(45))]
    geometry.normals[far_samples] = [np.sin(np.deg2rad(100)), 0., np.cos(np.deg2rad(100))]
    near, far = np.flatnonzero(planner.candidate_regions == region)[:2]
    radius = planner.cfg.standoff_m
    position = np.array([0., 0., radius])
    planner.viewpoints[near] = position
    planner.viewpoints[far] = radius * np.array([np.sin(np.deg2rad(30)), 0., np.cos(np.deg2rad(30))])
    planner.aim_points[[near, far]] = geometry.points[ids].mean(axis=0)
    planner.candidate_samples[near], planner.candidate_samples[far] = near_sample, far_samples[0]
    planner.visibility_cache.clear()
    planner.rotation_cache.clear()
    planner.goal[0] = near
    planner.active_region[0] = region
    planner.visit_covered[0, ids[:covered_count]] = True
    eligible = np.zeros(len(planner.viewpoints), dtype=bool)
    eligible[[near, far]] = True
    assert np.flatnonzero(planner._predicted_visibility(near)).tolist() == [near_sample]
    assert np.flatnonzero(planner._predicted_visibility(far)).tolist() == far_samples.tolist()
    return planner, position, eligible, int(near), int(far)


@pytest.mark.parametrize("covered_count, expected", [(485, "far"), (486, "near")])
def test_target_rounds_up_and_selects_near_single_point_only_when_one_is_needed(covered_count, expected):
    planner, position, eligible, near, far = two_clear_views(covered_count=covered_count)
    # Completed work on other regions must not reduce this region's remaining requirement.
    planner.visit_covered[0, ~planner.masks[0]] = True
    before = planner.visit_covered.copy()
    goal, _ = planner._best_goal(0, position, ~planner.visit_covered[0], 0, eligible=eligible)
    assert goal == {"near": near, "far": far}[expected]
    np.testing.assert_array_equal(planner.visit_covered, before)
    assert not planner.completed.any() and not planner.visit_completed_event.any()


def test_early_visit_still_values_four_real_new_samples_over_near_single_sample():
    planner, position, eligible, near, far = two_clear_views(covered_count=0)
    goal, _ = planner._best_goal(0, position, ~planner.visit_covered[0], 0, eligible=eligible)
    assert goal == far and goal != near
    assert not planner.visit_covered.any()  # Candidate prediction cannot earn an observation.


def test_full_coverage_requires_all_512_actual_samples_and_preserves_remaining_gain():
    planner, position, eligible, near, far = two_clear_views(target=1., covered_count=0)
    region = planner.masks[0]
    missing = planner._predicted_visibility(near) | planner._predicted_visibility(far)
    planner.visit_covered[0] = region & ~missing
    assert planner.visit_covered.sum() == 507
    goal, _ = planner._best_goal(0, position, ~planner.visit_covered[0], 0, eligible=eligible)
    assert goal == far
    history = np.zeros_like(planner.visit_covered)
    for step, candidate, count in ((10, far, 511), (20, near, 512)):
        planner._set_goal(0, 0, candidate)
        site = planner.viewpoints[candidate]
        actual = planner.geometry.visible_samples(site, planner._candidate_rotation(candidate), np.flatnonzero(region))
        planner.update(site[None], [MissionPhase.INSPECT], history, actual[None], steps=[step], measured=[True])
        assert planner.visit_covered[0, region].sum() == count
        assert bool(planner.completed[0]) is (count == 512)
    assert not history.any()  # Fresh completion does not modify an independent cumulative ledger.


def test_finishing_selection_still_requires_the_assigned_target_to_be_visible():
    planner, position, eligible, near, far = two_clear_views()
    planner.visit_covered[0, planner.masks[0]] = True
    # The nearby image contains one regional point, but its assigned target is on the hidden face.
    planner.candidate_samples[near] = np.flatnonzero(planner.masks[0])[491]
    goal, _ = planner._best_goal(0, position, planner.masks[0], 0, require_target=True, eligible=eligible)
    assert goal == far
    assert not planner.completed.any()  # A planning decision cannot complete an already-covered visit.


def test_zero_new_samples_cannot_win_even_at_zero_transfer_distance():
    planner, position, eligible, near, far = two_clear_views()
    planner.visit_covered[0] |= planner._predicted_visibility(near)
    goal, _ = planner._best_goal(0, position, ~planner.visit_covered[0], 0, eligible=eligible)
    assert goal == far and goal != near
    planner.visit_covered[0] |= planner._predicted_visibility(far)
    goal, score = planner._best_goal(0, position, ~planner.visit_covered[0], 0, eligible=eligible)
    assert goal == -1 and score == -np.inf
