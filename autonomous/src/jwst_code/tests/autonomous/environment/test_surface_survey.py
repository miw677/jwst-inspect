"""Geometric visibility, episode lifetime and regional guidance checks using small independent surfaces."""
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


def test_requested_repeat_observations_respect_cadence_and_do_not_inflate_episode_coverage(monkeypatch):
    survey = SurfaceSurvey(geometry(), FreeFlyerConfig(), 1)
    pose, rotation, phase = [[0, 0, 4]], np.eye(3)[None], [MissionPhase.INSPECT]
    observed = survey.observe(pose, rotation, phase, [0.])
    assert observed.all() and survey.covered.all()
    measured_counts = []
    original = survey.geometry.visible_samples

    def measure(position, body_rotation, ids=None):
        measured_counts.append(len(ids))
        return original(position, body_rotation, ids)

    monkeypatch.setattr(survey.geometry, "visible_samples", measure)
    assert not survey.observe(pose, rotation, phase, [1.]).any()
    assert measured_counts == [0]  # Default Total does not ray-test known samples again.
    requested = np.zeros_like(survey.covered)
    requested[0, :32] = True
    repeated = survey.observe(pose, rotation, phase, [2.], requested=requested)
    np.testing.assert_array_equal(repeated, requested)
    assert measured_counts == [0, 32] and survey.covered.sum() == 64
    assert not survey.observe(pose, rotation, phase, [2.1], requested=requested).any()
    assert measured_counts == [0, 32]
    assert not survey.observe(pose, np.diag([1., -1., -1.])[None], phase, [3.], requested=requested).any()
    assert survey.covered.all()  # Invalid fresh orientation cannot erase history or claim a repeat.
    with pytest.raises(ValueError, match="shape"):
        survey.observe(pose, rotation, phase, [4.], requested=np.zeros(64, bool))


def test_eight_class_sample_order_preserves_legacy_mirror_and_sunshield_coordinates():
    from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS

    triangles = [[[i - 4, 0, 0], [i - 3.5, 0, 0], [i - 4, .5, 0]] for i in range(8)]
    common = dict(camera_rotation=np.eye(3), camera_offset_m=np.zeros(3), tan_half_fov=[1, 1],
                  focal_pixels=[5000, 5000], provenance={}, samples_per_region=32)
    legacy_labels = [0, -1, 1, -1, -1, -1, -1, -1]
    legacy = SurveyGeometry.from_triangles(triangles, legacy_labels, [False] * 8, **common)
    order = ("mirror", "sunshield", *(name for name in SEGMENT_REGIONS if name not in ("mirror", "sunshield")))
    full = SurveyGeometry.from_triangles(triangles, np.arange(8), [False] * 8, region_names=SEGMENT_REGIONS,
                                        sample_order=order, **common)
    assert full.region_names == SEGMENT_REGIONS and full.provenance["sample_order"] == list(order)
    for legacy_index, name in enumerate(("mirror", "sunshield")):
        old, new = legacy.region == legacy_index, full.region == SEGMENT_REGIONS.index(name)
        for field in ("points", "normals", "weights_m2", "triangle_ids", "barycentric", "double_sided"):
            np.testing.assert_array_equal(getattr(legacy, field)[old], getattr(full, field)[new])
    with pytest.raises(ValueError, match="sampling"):
        SurveyGeometry.from_triangles(triangles, np.arange(8), [False] * 8, region_names=SEGMENT_REGIONS,
                                      sample_order=("mirror",) * 8, **common)


def test_requested_only_measurement_does_not_create_passive_history(monkeypatch):
    survey = SurfaceSurvey(geometry(), FreeFlyerConfig(), 1)
    args = ([[0, 0, 4]], np.eye(3)[None], [MissionPhase.INSPECT])
    requested = np.zeros_like(survey.covered)
    requested[0, :7] = True
    measured = []
    original = survey.geometry.visible_samples

    def observe(position, rotation, ids=None):
        measured.append(np.asarray(ids).copy())
        return original(position, rotation, ids)

    monkeypatch.setattr(survey.geometry, 'visible_samples', observe)
    result = survey.observe(*args, [0.], requested=requested, track_history=False)
    np.testing.assert_array_equal(result, requested)
    np.testing.assert_array_equal(measured[0], np.arange(7))
    assert not survey.covered.any()
    assert not survey.observe(*args, [.5], requested=requested, track_history=False).any()
    assert not survey.observe(*args, [1.], track_history=False).any()
    assert len(measured[-1]) == 0
    survey.observe(*args, [2.])
    assert survey.covered.all()  # Enabling history later measures existing unseen samples normally.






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




def test_component_target_requires_labelled_geometry():
    cfg = FreeFlyerConfig(inspection_mode='segment_total_nbv', segment_regions=('mirror',))
    with pytest.raises(ValueError, match='supported single-vehicle scene'):
        InspectionEnvironment(cfg)






def test_bc_contract_omits_inspection_mode_while_assessment_keeps_whole_target_rules():
    from autonomous.behavior_cloning.bc_model import mission_contract
    from autonomous.behavior_cloning.flight_evaluation import FlightAssessment
    from autonomous.behavior_cloning.p1_automl_search import example_settings, validate_settings
    cfg = FreeFlyerConfig(inspection_mode='segment_total_nbv', segment_regions=('mirror',))
    # Regional guidance reaches BC as controller inputs, so a component task shares the Total contract.
    assert mission_contract(cfg) == mission_contract(FreeFlyerConfig())
    with pytest.raises(ValueError, match='whole-target'):
        mission_contract(FreeFlyerConfig(inspection_target='mirror', survey_mode='regions'))
    with pytest.raises(ValueError, match='whole-target'):
        FlightAssessment(mission=cfg)
    study = example_settings()
    study['base_config'].update(inspection_mode='segment_total_nbv', segment_regions=['mirror'])
    with pytest.raises(ValueError, match='whole-target'):
        validate_settings(study)


def test_retired_two_region_guidance_requires_explicit_migration():
    with pytest.raises(ValueError, match="retired"):
        InspectionEnvironment(FreeFlyerConfig(survey_mode="regions"), survey_geometry=geometry())
