"""Tests corresponding to autonomous/environment/test_task_rules.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import RewardWeights
from autonomous.environment.flight_math import fibonacci_sphere
from autonomous.environment.task_rules import compute_reward
from autonomous.environment.task_rules import cycle_completion_mask
from autonomous.environment.task_rules import evaluate_safety_and_outcome
from autonomous.environment.task_rules import compute_termination_codes
from autonomous.environment.task_rules import update_mission_progress
from dataclasses import replace
from tests.helpers import evaluation
from types import SimpleNamespace
import numpy as np


def test_full_coverage_progress_does_not_terminate_the_episode():
    cfg = FreeFlyerConfig(
        hold_min_steps=1,
        coverage_target=0.95,
        coverage_half_angle_deg=180.0,
        coverage_patches=4,
    )
    progress = update_mission_progress(
        phase=np.asarray((int(MissionPhase.APPROACH),)),
        abort_requested=np.asarray((False,)),
        abort_trigger_step=np.asarray((-1,)),
        step_count=np.asarray((1,)),
        hold_steps=np.asarray((0,)),
        covered=np.zeros((1, cfg.coverage_patches), dtype=bool),
        radial_direction=np.asarray(((1.0, 0.0, 0.0),)),
        surface_normals=np.asarray(fibonacci_sphere(cfg.coverage_patches)),
        range_m=np.asarray((cfg.standoff_m,)),
        speed_mps=np.asarray((0.0,)),
        cfg=cfg,
    )
    evaluation = evaluate_safety_and_outcome(
        phase=progress.phase,
        abort_requested=progress.abort_requested,
        range_m=np.asarray((cfg.standoff_m,)),
        speed_mps=np.asarray((0.0,)),
        corridor_angle_deg=np.asarray((0.0,)),
        radial_velocity_mps=np.asarray((0.0,)),
        cfg=cfg,
    )

    assert progress.coverage_fraction[0] == 1.0
    assert progress.phase[0] == MissionPhase.INSPECT
    assert not evaluation.task_success[0]  # Cumulative history is evaluated by InspectionEnvironment.
    assert not evaluation.terminated[0]

def test_mission_rules_reach_abort_success_after_injected_trigger():
    cfg = FreeFlyerConfig(coverage_patches=4)
    progress = update_mission_progress(
        phase=np.asarray((int(MissionPhase.INSPECT),)),
        abort_requested=np.asarray((False,)),
        abort_trigger_step=np.asarray((1,)),
        step_count=np.asarray((1,)),
        hold_steps=np.asarray((0,)),
        covered=np.zeros((1, cfg.coverage_patches), dtype=bool),
        radial_direction=np.asarray(((1.0, 0.0, 0.0),)),
        surface_normals=np.asarray(fibonacci_sphere(cfg.coverage_patches)),
        range_m=np.asarray((33.0,)),
        speed_mps=np.asarray((0.1,)),
        cfg=cfg,
    )
    evaluation = evaluate_safety_and_outcome(
        phase=progress.phase,
        abort_requested=progress.abort_requested,
        range_m=np.asarray((33.0,)),
        speed_mps=np.asarray((0.1,)),
        corridor_angle_deg=np.asarray((0.0,)),
        radial_velocity_mps=np.asarray((0.1,)),
        cfg=cfg,
    )

    assert progress.trigger_event[0]
    assert evaluation.abort_success[0]
    assert not evaluation.task_success[0]  # Retreat alone does not satisfy coverage.
    assert not evaluation.terminated[0]


def test_cycle_completion_does_not_end_flight_or_disable_safety():
    base=FreeFlyerConfig();cfg=replace(base,continuous_inspection=True,coverage_target=1.)
    progress=SimpleNamespace(coverage_fraction=np.array([1.]),abort_requested=np.array([False]),
                             phase=np.array([int(MissionPhase.INSPECT)]))
    ev=evaluation(cfg)
    assert not ev.task_success[0] and not ev.terminated[0]
    assert cycle_completion_mask(progress,ev,cfg)[0]
    assert compute_termination_codes(np.array([100]),ev,np.array([False]))[0]==0
    assert not evaluation(base).terminated[0]
    assert cycle_completion_mask(progress,evaluation(base),base)[0]
    danger=evaluation(cfg,distance=cfg.keepout_m-.1)
    assert danger.terminated[0] and not cycle_completion_mask(progress,danger,cfg)[0]

def test_five_reward_weights_match_scoring_formula():
    ev=SimpleNamespace(keepout_violation=np.array([True,False]),outside_range=np.array([True,False]),
        corridor_violation=np.array([False,False]),velocity_violation=np.array([True,False]))
    weights=RewardWeights(coverage=7,standoff=2,effort=.1,safety=30,speed=3)
    value=compute_reward(gained_patches=np.array([2.,0.]),standoff_error_m=np.array([.5,1.]),
                         translation_effort_ns=np.array([.2,.4]),evaluation=ev,weights=weights)
    np.testing.assert_allclose(value,[14-1-.02-30-3,-2-.04])

def test_attitude_penalty_scales_independently_and_zero_preserves_legacy_score():
    ev=evaluation(FreeFlyerConfig())
    args=dict(gained_patches=np.array([2.,0.]), standoff_error_m=np.array([.5,1.]),
              translation_effort_ns=np.array([.2,.4]), evaluation=ev)
    effort=np.array([.01,.04])
    original=compute_reward(**args)
    for weight in (0., .5, 2.):
        actual=compute_reward(**args, attitude_effort_nms=effort,
                              weights=RewardWeights(attitude_effort=weight))
        np.testing.assert_allclose(actual, original-weight*effort)
    # At default limits, equal relative use of one translation/rotation axis
    # receives the same effort-only penalty, despite different physical units.
    cfg=FreeFlyerConfig()
    weighted=RewardWeights(coverage=0,standoff=0,safety=0,speed=0)
    equal=compute_reward(gained_patches=0,standoff_error_m=0,evaluation=ev,weights=weighted,
        translation_effort_ns=np.array([cfg.max_thrust_n*cfg.dt_s,0]),
        attitude_effort_nms=np.array([0,cfg.max_torque_nm*cfg.dt_s]))
    np.testing.assert_allclose(equal,[-.0025,-.0025])
