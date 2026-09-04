import numpy as np

from autonomous.mission.definitions import (
    OBS_ABORT_REQUESTED,
    OBS_COVERAGE,
    OBS_POSITION,
    OBS_RANGE,
    OBS_SPEED,
    FreeFlyerConfig,
    MissionPhase,
    build_observation,
)
from autonomous.mission.rules import (
    evaluate_mission,
    fibonacci_sphere,
    select_next_view,
    update_mission_progress,
)


def test_shared_observation_builder_preserves_layout_and_scales():
    cfg = FreeFlyerConfig()
    observation = build_observation(
        position_m=np.asarray(((20.0, 0.0, 0.0),)),
        quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
        linear_velocity_mps=np.asarray(((0.25, 0.0, 0.0),)),
        angular_velocity_radps=np.asarray(((0.0, 0.0, 0.0),)),
        coverage_fraction=np.asarray((0.25,)),
        abort_requested=np.asarray((True,)),
        cfg=cfg,
    )

    assert np.allclose(observation[0, OBS_POSITION], (0.4, 0.0, 0.0))
    assert observation[0, OBS_COVERAGE] == 0.25
    assert observation[0, OBS_SPEED] == 0.25
    assert observation[0, OBS_RANGE] == 0.4
    assert observation[0, OBS_ABORT_REQUESTED] == 1.0


def test_nbv_defaults_use_one_256_point_mode():
    cfg = FreeFlyerConfig()

    assert cfg.coverage_patches == 256
    assert cfg.view_candidates == 256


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


def test_mission_rules_reach_success_at_standoff_with_full_coverage():
    cfg = FreeFlyerConfig(
        hold_min_steps=1,
        coverage_target=1.0,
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
    evaluation = evaluate_mission(
        phase=progress.phase,
        abort_requested=progress.abort_requested,
        range_m=np.asarray((cfg.standoff_m,)),
        speed_mps=np.asarray((0.0,)),
        corridor_angle_deg=np.asarray((0.0,)),
        radial_velocity_mps=np.asarray((0.0,)),
        coverage_fraction=progress.coverage_fraction,
        hold_steps=progress.hold_steps,
        cfg=cfg,
    )

    assert evaluation.mission_success[0]
    assert evaluation.task_success[0]


def test_mission_rules_reach_abort_success_after_injected_trigger():
    cfg = FreeFlyerConfig(coverage_patches=4)
    progress = update_mission_progress(
        phase=np.asarray((int(MissionPhase.APPROACH),)),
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
    evaluation = evaluate_mission(
        phase=progress.phase,
        abort_requested=progress.abort_requested,
        range_m=np.asarray((33.0,)),
        speed_mps=np.asarray((0.1,)),
        corridor_angle_deg=np.asarray((0.0,)),
        radial_velocity_mps=np.asarray((0.1,)),
        coverage_fraction=progress.coverage_fraction,
        hold_steps=progress.hold_steps,
        cfg=cfg,
    )

    assert progress.trigger_event[0]
    assert evaluation.abort_success[0]
    assert evaluation.task_success[0]
