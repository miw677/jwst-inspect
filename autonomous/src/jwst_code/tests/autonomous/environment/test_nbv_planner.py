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
