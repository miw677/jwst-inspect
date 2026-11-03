"""Tests corresponding to autonomous/environment/test_nbv_planner.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.nbv_planner import select_next_view
from dataclasses import replace
import numpy as np
import torch


def test_nbv_selects_uncovered_3d_goal_deterministically():
    directions = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    covered = np.asarray(((True, False, False),))

    indices, goals = select_next_view(
        current_direction=directions[:1],
        covered=covered,
        candidate_directions=directions,
        surface_normals=directions,
        half_angle_deg=20.0,
        travel_weight=0.05,
    )

    assert indices.tolist() == [1]
    np.testing.assert_allclose(goals, ((0.0, 1.0, 0.0),))


def test_nbv_holds_goal_until_reached_or_exhausted_without_mutating_coverage():
    cfg = replace(FreeFlyerConfig(), nbv_goal_tolerance_deg=2)
    env = InspectionEnvironment(cfg)
    env.reset()
    env.planner.select_and_lock_goal(torch.tensor([0]), torch.tensor([[1., 0, 0]]), env._covered)
    goal = env.planner.goal_direction.clone()
    env.planner.update_locked_goal(-goal, env._covered, torch.tensor([int(MissionPhase.INSPECT)]))
    assert not env.planner.goal_reached_event.any()
    torch.testing.assert_close(env.planner.goal_direction, goal)
    assert not env._covered.any()
    env.planner.update_locked_goal(goal, env._covered, torch.tensor([int(MissionPhase.INSPECT)]))
    assert env.planner.goal_reached_event.all() and not env._covered.any()


def test_completed_single_survey_targets_fresh_direction_instead_of_reversing_at_nearest_point():
    """Crossing a spent nearby waypoint must not flip the desired inspection direction."""
    cfg = replace(FreeFlyerConfig(), continuous_inspection=False, coverage_half_angle_deg=20,
                  nbv_goal_tolerance_deg=2, coverage_patches=2, view_candidates=2)
    env = InspectionEnvironment(cfg)
    env.reset()
    directions = torch.eye(3)[:2]
    env.planner.candidate_directions = directions
    # Use two observable proxy regions so the correct next view is unambiguous.
    env.planner.surface_normals = directions
    covered = torch.ones(1, 2, dtype=torch.bool)
    phase = torch.tensor([int(MissionPhase.INSPECT)])
    ids = torch.tensor([0])
    radians = np.deg2rad(-1)
    before = torch.tensor([[np.cos(radians), np.sin(radians), 0]], dtype=torch.float32)
    env.planner.select_and_lock_goal(ids, before, covered)
    env.planner.update_locked_goal(before, covered, phase)
    torch.testing.assert_close(env.planner.goal_direction, directions[1:2])
    after = before.clone()
    after[:, 1] *= -1
    env.planner.update_locked_goal(after, covered, phase)
    torch.testing.assert_close(env.planner.goal_direction, directions[1:2])
    assert covered.all()


def test_patrol_repeats_navigation_passes_and_resumes_after_maneuvers_without_changing_coverage():
    cfg = replace(FreeFlyerConfig(), continuous_inspection=False, coverage_patches=3, view_candidates=3,
                  coverage_half_angle_deg=20, nbv_goal_tolerance_deg=2)
    env = InspectionEnvironment(cfg, num_envs=2)
    env.reset()
    planner = env.planner
    planner.surface_normals = planner.candidate_directions = torch.eye(3)
    covered = torch.tensor([[True, True, True], [True, False, False]])
    original_coverage = covered.clone()
    inspect = torch.full((2,), int(MissionPhase.INSPECT))
    radial = torch.tensor([[1., 0, 0], [1., 0, 0]])
    planner.select_and_lock_goal(torch.arange(2), radial, covered)
    planner.update_locked_goal(radial, covered, inspect)
    first_goals = planner.goal_index.clone()
    assert first_goals.tolist() == [1, 1]

    # Hover and retreat do not consume unseen directions or change the locked target.
    for phase in (MissionPhase.HOVER, MissionPhase.ABORT, MissionPhase.RETURN):
        planner.update_locked_goal(torch.tensor([[0., 0, 1], [0., 0, 1]]), covered,
                                   torch.full((2,), int(phase)))
        torch.testing.assert_close(planner.goal_index, first_goals)
    # The environment explicitly reselects on return; it must reuse patrol history, not the full survey map.
    planner.select_and_lock_goal(torch.tensor([0]), radial[:1], covered)
    assert planner.goal_index[0] == 1
    visited = []
    for _ in range(9):
        radial[0] = planner.goal_direction[0]
        previous = int(planner.goal_index[0])
        planner.update_locked_goal(radial, covered, inspect)
        visited.append(int(planner.goal_index[0]))
        assert visited[-1] != previous
    assert set(visited) == {0, 1, 2}
    torch.testing.assert_close(covered, original_coverage)
    # The second environment continues to use official incomplete coverage.
    assert planner.goal_index[1] == 1


def test_partial_reset_clears_only_that_episodes_completed_survey_navigation():
    cfg = replace(FreeFlyerConfig(), continuous_inspection=False, coverage_patches=3, view_candidates=3,
                  coverage_half_angle_deg=20)
    env = InspectionEnvironment(cfg, num_envs=2)
    env.reset()
    env.planner.surface_normals = env.planner.candidate_directions = torch.eye(3)
    env._covered[:] = True
    env.planner.update_locked_goal(torch.tensor([[1., 0, 0], [1., 0, 0]]), env._covered,
                                   torch.full((2,), int(MissionPhase.INSPECT)))
    env.reset(torch.tensor([0]))
    # For the new episode, X is unobserved. The neighboring completed survey still avoids spent X.
    env.planner.select_and_lock_goal(torch.arange(2), torch.tensor([[1., 0, 0], [1., 0, 0]]), env._covered)
    assert env.planner.goal_index.tolist() == [0, 1]
    assert not env._covered[0].any() and env._covered[1].all()


def test_excluded_rows_keep_goal_and_patrol_while_other_rows_match_an_unmasked_update():
    cfg = replace(FreeFlyerConfig(), continuous_inspection=False, coverage_patches=3, view_candidates=3,
                  coverage_half_angle_deg=20, nbv_goal_tolerance_deg=2)
    planners = []
    for _ in range(2):
        env = InspectionEnvironment(cfg, num_envs=3)
        env.reset()
        env.planner.surface_normals = env.planner.candidate_directions = torch.eye(3)
        planners.append(env.planner)
    masked, plain = planners
    covered = torch.tensor([[True, True, True], [True, False, False], [True, True, True]])
    radial = torch.tensor([[1., 0, 0], [1., 0, 0], [1., 0, 0]])
    inspect = torch.full((3,), int(MissionPhase.INSPECT))
    exclude = torch.tensor([False, False, True])
    for planner in planners:
        planner.select_and_lock_goal(torch.arange(3), radial, covered)
    locked = (masked.goal_index[2].clone(), masked.goal_direction[2].clone())
    for _ in range(6):
        # Every row sits on its goal, so unmasked rows reach it and reselect; the excluded row must not.
        radial = masked.goal_direction.clone()
        masked.update_locked_goal(radial, covered, inspect, exclude=exclude)
        plain.update_locked_goal(plain.goal_direction.clone(), covered, inspect)
        for name in ("goal_index", "goal_direction", "goal_reached_event", "_patrol_active", "_patrol_covered"):
            torch.testing.assert_close(getattr(masked, name)[:2], getattr(plain, name)[:2], rtol=0, atol=0)
        assert not masked.goal_reached_event[2] and not masked._patrol_active[2] and not masked._patrol_covered[2].any()
        assert int(masked.goal_index[2]) == int(locked[0])
        torch.testing.assert_close(masked.goal_direction[2], locked[1], rtol=0, atol=0)
    assert plain.goal_reached_event[2] or plain._patrol_active[2], "the unmasked twin must advance that row"
    # Without an exclusion the update is the original one.
    masked.update_locked_goal(masked.goal_direction.clone(), covered, inspect, exclude=None)
    assert masked._patrol_active[2]
