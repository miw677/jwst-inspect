"""Geometric visibility, episode lifetime and regional guidance checks using small independent surfaces."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.surface_survey import SurveyGeometry, SurfaceSurvey, TriangleVisibility
from autonomous.evaluation.metrics import OnlineEpisodeMetrics
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS, EPISODE_CSV_COLUMNS


def geometry(occluded=False):
    # Two equal-area front-facing plates. Optional large unlabeled plate hides only the left region.
    triangles = [[[-2, -1, 0], [0, -1, 0], [-1, 1, 0]],
                 [[0, -1, 0], [2, -1, 0], [1, 1, 0]]]
    labels = [0, 1]
    if occluded:
        triangles += [[[-3, -3, 1], [0, -3, 1], [0, 3, 1]], [[-3, -3, 1], [0, 3, 1], [-3, 3, 1]]]
        labels += [-1, -1]
    return SurveyGeometry.from_triangles(
        triangles, labels, [False] * len(labels), camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=[1, 1], focal_pixels=[5000, 5000], provenance={}, samples_per_region=32)


def test_ray_occlusion_includes_unlabelled_geometry_and_handles_parallel_rays():
    tree = TriangleVisibility([[[-1, -1, 1], [1, -1, 1], [0, 1, 1]]])
    assert tree.clear([0, 0, 3], [[0, 0, 0], [5, 0, 0], [0, 0, 1]]).tolist() == [False, True, True]
    assert tree.clear([1, 0, 3], [[1, 0, 0]]).tolist() == [True]


def test_coverage_requires_front_face_fov_and_clear_line_of_sight():
    survey = SurfaceSurvey(geometry(occluded=True), FreeFlyerConfig(), 1)
    survey.observe([[0, 0, 4]], np.eye(3)[None], [MissionPhase.INSPECT], [1.])
    assert survey.fractions()[0, 0] == 0
    assert survey.fractions()[0, 1] > .8
    survey.reset([0])
    backwards = np.diag([1., -1., -1.])
    survey.observe([[0, 0, -4]], backwards[None], [MissionPhase.INSPECT], [1.])
    assert not survey.covered.any()  # Looking at the back of a one-sided surface is not an observation.
    survey.observe([[0, 0, 4]], backwards[None], [MissionPhase.INSPECT], [2.])
    assert not survey.covered.any()  # Target behind the camera.


def test_region_denominator_includes_hidden_area_and_resets_only_selected_episode():
    g = geometry()
    survey = SurfaceSurvey(g, FreeFlyerConfig(), 2)
    survey.observe([[0, 0, 4]] * 2, np.repeat(np.eye(3)[None], 2, axis=0), [2, 2], [1., 1.])
    np.testing.assert_allclose(survey.fractions(), 1)
    survey.reset([0])
    np.testing.assert_allclose(survey.fractions(), [[0, 0], [1, 1]])
    assert g.provenance['area_m2'] == {'mirror': 2., 'sunshield': 2.}


def test_goals_wait_for_whole_target_floor_and_stay_on_safe_shell():
    cfg = FreeFlyerConfig()
    survey = SurfaceSurvey(geometry(), cfg, 1)
    position = np.array([[0., 0., cfg.standoff_m]])
    survey.plan(position, [MissionPhase.INSPECT], [.9])
    assert survey.goal[0] == -1
    survey.plan(position, [MissionPhase.INSPECT], [1.])
    goal = survey.goal[0]
    assert goal >= 0
    np.testing.assert_allclose(np.linalg.norm(survey.viewpoints, axis=1), cfg.standoff_m)
    survey.plan(position, [MissionPhase.HOVER], [1.])
    assert survey.goal[0] == goal and not survey.guidance([MissionPhase.HOVER])[0][0]
    survey.goal_age_s[0] = 120
    survey.plan(position, [MissionPhase.INSPECT], [1.])
    assert survey.attempted[0, goal] and survey.goal[0] != goal
    assert not survey.covered.any()  # Timing out cannot turn into invented coverage.


def test_shared_environment_uses_regions_only_when_enabled_and_does_not_change_input_size():
    g = geometry()
    cfg = FreeFlyerConfig()
    task = InspectionEnvironment(cfg, survey_geometry=g)
    task.reset(seed=5)
    task._phase[:] = MissionPhase.INSPECT
    task.surface_survey.plan(np.array([[25., 0., 0.]]), [MissionPhase.INSPECT], [1.])
    state = TargetRelativeState(torch.tensor([[25., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    inputs = task.get_controller_inputs(task.build_policy_observation(state), state)
    assert inputs['observation'].shape == (1, 18)
    assert inputs['navigation_goal'].shape == (1, 3)
    assert not torch.allclose(inputs['navigation_goal'], task.planner.goal_direction)
    task.mission_cfg = replace(cfg, survey_mode='directional')
    inputs = task.get_controller_inputs(task.build_policy_observation(state), state)
    torch.testing.assert_close(inputs['navigation_goal'], task.planner.goal_direction)


def test_surface_step_is_cached_and_reset_does_not_leak_coverage():
    task = InspectionEnvironment(FreeFlyerConfig(), survey_geometry=geometry())
    task.reset(seed=7)
    task._phase[:] = MissionPhase.INSPECT
    task._hold_steps[:] = task.mission_cfg.hold_min_steps
    task._covered[:] = True
    task._unique_covered[:] = True
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    task.step(state, torch.tensor([10]), step_id=10)
    first = task.get_last_telemetry()
    assert first['mirror_coverage_fraction'].item() == pytest.approx(1)
    assert first['sunshield_coverage_fraction'].item() == pytest.approx(1)
    task.step(state, torch.tensor([10]), step_id=10)
    torch.testing.assert_close(task.get_last_telemetry()['mirror_coverage_fraction'], first['mirror_coverage_fraction'])
    task.reset(seed=8)
    assert not task.surface_survey.covered.any()


@pytest.mark.parametrize('tensor_survey', [False, True])
def test_surface_measurements_keep_float64_cadence_at_fractional_times(tensor_survey):
    """The 4.1-second measurement must not slip to 4.2 after integer steps become elapsed time."""
    if tensor_survey:
        pytest.importorskip('warp')
    cfg = FreeFlyerConfig(survey_mode='directional', dt_s=.1)
    task = InspectionEnvironment(cfg, survey_geometry=geometry(), tensor_survey=tensor_survey)
    task.reset(seed=7)
    task._phase[:] = MissionPhase.INSPECT
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    measured_steps = []
    for step in range(1, 43):
        previous = float(task.surface_survey.next_measurement_s[0])
        task.step_count.fill_(step)
        task._update_surface_survey(state, torch.ones(1), torch.zeros(1, dtype=torch.bool))
        if float(task.surface_survey.next_measurement_s[0]) != previous:
            measured_steps.append(step)
    assert measured_steps == [1, 11, 21, 31, 41]


def test_old_episode_metrics_keep_regions_unavailable():
    metrics = OnlineEpisodeMetrics(standoff_target_m=25)
    metrics.append({'phase': 'inspect', 'position_m': [25, 0, 0], 'dt_s': .1,
                    'mirror_coverage_fraction': '', 'sunshield_coverage_fraction': ''})
    result = metrics.summary()
    assert result['mirror_coverage_fraction'] is None
    assert result['sunshield_coverage_fraction'] is None


def test_new_csv_columns_follow_whole_target_coverage():
    for columns in (TELEMETRY_CSV_COLUMNS, EPISODE_CSV_COLUMNS):
        i = columns.index('unique_coverage_fraction')
        assert tuple(columns[i + 1:i + 3]) == ('mirror_coverage_fraction', 'sunshield_coverage_fraction')


@pytest.mark.parametrize('target,region', [('mirror', 0), ('sunshield', 1)])
def test_selected_region_guides_immediately_and_revisits_without_resetting_coverage(target, region):
    cfg = FreeFlyerConfig(inspection_target=target)
    survey = SurfaceSurvey(geometry(), cfg, 1)
    position = np.array([[25., 0., 0.]])
    for _ in range(70):  # Exhaust the small sample's attempted goals, including a whole-target cycle boundary.
        survey.plan(position, [MissionPhase.INSPECT], [0.])
        assert survey.guidance([MissionPhase.INSPECT])[0][0]
        assert survey.geometry.region[survey.goal[0]] == region
        assert np.linalg.norm(survey.viewpoints[survey.goal[0]]) == pytest.approx(cfg.standoff_m)
        survey.covered[:] = True
        survey.goal_age_s[:] = 120
    assert survey.covered.all()
    goal = survey.goal.copy()
    for phase in (MissionPhase.HOVER, MissionPhase.ABORT, MissionPhase.RETURN):
        survey.plan(position, [phase], [0.])
        np.testing.assert_array_equal(survey.goal, goal)
        assert not survey.guidance([phase])[0][0]
        assert survey.guidance([phase], pointing=True)[0][0] == (phase == MissionPhase.HOVER)


def test_regional_target_requires_geometry_and_a_reachable_view():
    cfg = FreeFlyerConfig(inspection_target='mirror')
    with pytest.raises(ValueError, match='labelled survey geometry'):
        InspectionEnvironment(cfg)
    with pytest.raises(ValueError, match='No reachable mirror'):
        SurfaceSurvey(geometry(occluded=True), cfg, 1)
    with pytest.raises(ValueError, match='survey_mode=regions'):
        replace(cfg, survey_mode='directional')


def test_selected_target_changes_navigation_and_pointing_but_not_maneuver_navigation():
    state = TargetRelativeState(torch.tensor([[25., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    results = []
    for target in ('mirror', 'sunshield'):
        task = InspectionEnvironment(FreeFlyerConfig(inspection_target=target), survey_geometry=geometry())
        task.reset(seed=7)
        task._phase[:] = MissionPhase.INSPECT
        task.surface_survey.plan(state.position_m.numpy(), [MissionPhase.INSPECT], [0.])
        obs = task.build_policy_observation(state)
        inputs = task.get_controller_inputs(obs, state)
        results.append(inputs)
        task._phase[:] = MissionPhase.HOVER
        torch.testing.assert_close(task.compute_target_direction(state), inputs['pointing_direction'])
        task._phase[:] = MissionPhase.ABORT
        abort_inputs = task.get_controller_inputs(obs, state)
        torch.testing.assert_close(abort_inputs['navigation_goal'], task.planner.goal_direction)
    assert not torch.allclose(results[0]['navigation_goal'], results[1]['navigation_goal'])
    assert not torch.allclose(results[0]['pointing_direction'], results[1]['pointing_direction'])


def test_regional_task_does_not_advertise_success_even_if_directional_coverage_is_full():
    from autonomous.evaluation.recorder import build_telemetry_row
    task = InspectionEnvironment(FreeFlyerConfig(inspection_target='mirror'), survey_geometry=geometry())
    task.reset(seed=7)
    task._phase[:] = MissionPhase.INSPECT
    task._hold_steps[:] = task.mission_cfg.hold_min_steps
    task._covered[:] = True
    task._unique_covered[:] = True
    state = TargetRelativeState(torch.tensor([[0., 0., 25.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    task.step(state, torch.tensor([10]), step_id=10)
    info = task.get_last_telemetry()
    assert not info['task_success'].any()
    row = build_telemetry_row(info, backend='test')
    assert row['inspection_target'] == 'mirror'
    assert row['task_success'] is None and row['coverage_target'] is None


def test_bc_contract_and_assessment_reject_unqualified_regional_missions():
    from autonomous.behavior_cloning.bc_model import mission_contract
    from autonomous.behavior_cloning.flight_evaluation import FlightAssessment
    from autonomous.behavior_cloning.p1_automl_search import example_settings, validate_settings
    cfg = FreeFlyerConfig(inspection_target='mirror')
    with pytest.raises(ValueError, match='whole-target'):
        mission_contract(cfg)
    with pytest.raises(ValueError, match='whole-target'):
        FlightAssessment(mission=cfg)
    study = example_settings()
    study['base_config']['inspection_target'] = 'mirror'
    with pytest.raises(ValueError, match='whole-target'):
        validate_settings(study)
