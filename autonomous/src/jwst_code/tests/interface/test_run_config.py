"""Dashboard config defaults, compatibility, validation and launcher conversion tests."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.artifact_io import atomic_json
from interface.run_config import apply_to_args
from interface.run_config import defaults
from interface.run_config import mission_config
from autonomous.environment.flight_math import compute_torque_and_braking
from interface.run_config import validate_config
from interface.group1.group1_inspector import MASS_KG, DEFAULT_THRUST_N, DEFAULT_TORQUE_NM, inspector_mission
from interface.runtime_assets import runtime_asset_path
from types import SimpleNamespace
import math
import pytest


@pytest.mark.parametrize('option,canonical,gt', [('A', 'optionA', False), ('B', 'optionB', True),
    ('both', 'both', True), ('optionA', 'optionA', False), ('optionB', 'optionB', True)])
def test_capture_option_normalization_and_native_selector(option, canonical, gt):
    from interface.run_config import native_form_fields
    from launchers.run_autonomous import build_parser

    config = validate_config({'capture': {'option': option, 'semantic_gt': not gt}})
    assert (config['capture']['option'], config['capture']['semantic_gt']) == (canonical, gt)
    args = build_parser().parse_args(['--group2-option', option])
    assert apply_to_args(args)['capture']['option'] == args.group2_option == canonical
    fields = {field['path']: field for field in native_form_fields(config)}
    assert fields['capture.option']['choices'] == ['optionA', 'optionB', 'both']
    assert 'capture.semantic_gt' not in fields


def test_capture_option_legacy_gt_and_v10_configuration_migration():
    from launchers.run_autonomous import build_parser

    for gt, expected in ((False, 'optionA'), (True, 'both')):
        raw = {'schema': 'jwst-run-config-v10', 'capture': {'semantic_gt': gt}}
        config = validate_config(raw)
        assert config['schema'] == 'jwst-run-config-v11' and config['capture']['option'] == expected
    parser = build_parser()
    assert apply_to_args(parser.parse_args(['--capture-semantic-gt']))['capture']['option'] == 'both'
    assert apply_to_args(parser.parse_args(['--set', 'capture.semantic_gt=true']))['capture']['option'] == 'both'
    explicit = parser.parse_args(['--capture-semantic-gt', '--group2-option', 'A'])
    assert apply_to_args(explicit)['capture']['semantic_gt'] is False
    inherited = parser.parse_args(['--capture-semantic-gt'])
    assert apply_to_args(inherited, raw_config={'capture': {'option': 'A'}})['capture']['option'] == 'optionA'


def test_scene_overrides_are_explicit_and_do_not_reuse_previous_worker_scene_arguments():
    from launchers.run_autonomous import build_parser

    previous_args = build_parser().parse_args(['--group1-scene-mode', 'jwst'])
    next_flight = validate_config({'group1_scene_mode': 'roman', 'capture': {'option': 'A'}})
    assert apply_to_args(previous_args, raw_config=next_flight)['group1_scene_mode'] == 'roman'
    explicit_args = build_parser().parse_args(['--group2-option', 'A'])
    updated = apply_to_args(explicit_args, raw_config={'capture': {'option': 'B'}},
                            scene_overrides={'group1_scene_mode': 'roman'})
    assert updated['group1_scene_mode'] == 'roman' and updated['capture']['option'] == 'optionA'
    with pytest.raises(ValueError, match='Scene overrides'):
        apply_to_args(build_parser().parse_args([]), scene_overrides={'controller': 'bc'})


def test_b_only_rejects_u2_and_unsupported_gt_scenes_without_disabling_bc_numeric_export():
    for controller in ('scripted', 'bc'):
        policy = {'controller': controller, 'checkpoint': 'policy.pt' if controller == 'bc' else ''}
        with pytest.raises(ValueError, match='U2 handoff requires Option A'):
            validate_config({**policy, 'u2_handoff': True, 'capture': {'option': 'B'}})
        for option in ('A', 'both'):
            assert validate_config({**policy, 'u2_handoff': True,
                                    'capture': {'option': option}})['u2_handoff'] is True
    for raw in ({'scene': 'simple'}, {'group1_scene_mode': 'roman'}):
        with pytest.raises(ValueError, match='Semantic GT'):
            validate_config({**raw, 'capture': {'option': 'B'}})
    for invalid in ('none', '', None, False):
        with pytest.raises(ValueError, match='capture.option'):
            validate_config({'capture': {'option': invalid}})


def test_fresh_region_config_has_one_workflow_and_preserves_original_total_default():
    from interface.run_config import native_form_fields

    config = validate_config({})
    assert config["inspection_mode"] == "total_nbv"
    assert config["region_history_enabled"] is False
    assert config["inspection_task_semantics"] == "fresh_region_visit_v1"
    assert mission_config(FreeFlyerConfig(), config).inspection_task_semantics == "fresh_region_visit_v1"
    fields = {field["path"]: field for field in native_form_fields(config)}
    assert fields["inspection_mode"]["choice_labels"] == ["Total NBV", "Segment NBV"]
    assert fields["region_history_enabled"]["kind"] == "bool"
    assert "segment_planning_mode" not in fields and "segment_completion_rule" not in fields


def test_retired_workflows_are_rejected_only_when_regional_inspection_is_requested():
    for target in ("whole", "mirror"):
        for field, value in (("segment_planning_mode", "global"), ("segment_completion_rule", "aggregate")):
            with pytest.raises(ValueError, match="retired"):
                validate_config({"inspection_mode": "segment_total_nbv", "inspection_target": target, field: value})
            with pytest.raises(ValueError, match="retired"):
                FreeFlyerConfig(inspection_mode="segment_total_nbv", **{field: value})
    with pytest.raises(ValueError, match="fresh_region_visit_v1"):
        validate_config({"inspection_mode": "segment_total_nbv", "inspection_task_semantics": "historical_coverage"})


@pytest.mark.parametrize("field,value", [("segment_regions", None), ("segment_regions", "old-region"),
    ("segment_planning_mode", "global"), ("segment_completion_rule", "aggregate"),
    ("segment_coverage_target", -1), ("inspection_task_semantics", "historical_coverage")])
def test_total_config_does_not_validate_or_use_inactive_region_drafts(field, value):
    resolved = validate_config({"inspection_mode": "total_nbv", field: value})
    assert resolved[field] == value
    mission = mission_config(FreeFlyerConfig(), resolved)
    assert mission.inspection_mode == "total_nbv" and not mission.region_history_enabled
    assert getattr(mission, field) == getattr(FreeFlyerConfig(), field)
    assert FreeFlyerConfig(**{field: value}).inspection_mode == "total_nbv"


def test_v9_migration_disables_passive_history_without_changing_motion_or_active_task():
    previous = defaults()
    previous.update(schema="jwst-run-config-v9", inspection_mode="segment_total_nbv", segment_regions=["mirror"])
    previous.pop("region_history_enabled")
    current = validate_config(previous)
    assert current["schema"] == "jwst-run-config-v11"
    assert current["region_history_enabled"] is False
    assert current["inspection_mode"] == "segment_total_nbv" and current["segment_regions"] == ["mirror"]
    assert current["mission"] == previous["mission"] and current["scripted"] == previous["scripted"]


@pytest.mark.parametrize("mode", ["total_nbv", "segment_total_nbv"])
def test_history_is_an_independent_boolean_with_supported_scene_validation(mode):
    for enabled in (False, True):
        current = validate_config({"inspection_mode": mode, "region_history_enabled": enabled})
        assert current["inspection_mode"] == mode
        assert mission_config(FreeFlyerConfig(), current).region_history_enabled is enabled
    for invalid in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="region_history_enabled"):
            validate_config({"region_history_enabled": invalid})
    for scene in ({"scene": "simple"}, {"group1_scene_mode": "roman"}, {"controller": "ppo"}):
        with pytest.raises(ValueError, match="Regional history requires"):
            validate_config({**scene, "region_history_enabled": True})
    # Segment NBV is structural here for Scripted and BC; a BC model's capability is checked at launch.
    bc = {"controller": "bc", "checkpoint": "/model/policy.pt", "region_history_enabled": True}
    assert validate_config(bc)["region_history_enabled"] is True
    assert validate_config({**bc, "inspection_mode": "segment_total_nbv"})["inspection_mode"] == "segment_total_nbv"
    for invalid in ({"controller": "ppo", "checkpoint": "/run/model.pt", "region_history_enabled": False},
                    {**bc, "group1_scene_mode": "roman", "region_history_enabled": False}):
        with pytest.raises(ValueError, match="Segment NBV requires Scripted or BC"):
            validate_config({**invalid, "inspection_mode": "segment_total_nbv"})
    assert validate_config({"continuous": False, "region_history_enabled": True})["continuous"] is False


def test_launcher_reports_retired_region_flags_and_keeps_them_out_of_help():
    from launchers.run_autonomous import build_parser

    parser = build_parser()
    assert "--segment-planning-mode" not in parser.format_help()
    assert "--segment-completion-rule" not in parser.format_help()
    with pytest.raises(ValueError, match="retired"):
        apply_to_args(parser.parse_args(["--inspection-mode", "segment_total_nbv", "--segment-planning-mode", "global"]))


def test_u2_recording_is_independent_of_headless_capture_and_rejects_non_boolean():
    assert defaults()['u2_handoff'] is False
    assert validate_config({'stream': False})['u2_handoff'] is False
    assert validate_config({'stream': False, 'u2_handoff': True})['u2_handoff'] is True
    assert validate_config({'u2_handoff': False})['u2_handoff'] is False
    for invalid in (0, 1, None, 'false'):
        with pytest.raises(ValueError, match='u2_handoff must be boolean'):
            validate_config({'u2_handoff': invalid})


@pytest.mark.parametrize('saved', [None, False, True])
@pytest.mark.parametrize('flag', [None, '--u2-handoff', '--no-u2-handoff'])
def test_native_u2_is_opt_in_and_explicit_flags_override_saved_config(saved, flag):
    from launchers.run_autonomous import build_parser

    args = build_parser().parse_args([flag] if flag else [])
    raw = {} if saved is None else {'u2_handoff': saved}
    config = apply_to_args(args, raw_config=raw)
    expected = (saved is True) if flag is None else flag == '--u2-handoff'
    assert config['u2_handoff'] is expected and args.u2_handoff is expected


def test_group1_ideal_defaults_and_prior_ideal_config_migration():
    """Migrate old actuator choices to the new mass/inertia scales while preserving gains."""
    from dataclasses import asdict
    current = defaults()
    assert current['capture']['resolution'] == [2464, 2056]
    assert current['capture']['factory_root'] == runtime_asset_path('group2_factory').as_posix()
    old = validate_config({'scene':'simple'})
    old.update(schema='jwst-run-config-v3', scene='group1')
    migrated = validate_config(old)
    assert migrated['mission'] == current['mission']
    assert migrated['scripted']['orbit_speed_mps'] <= current['mission']['velocity_limit_mps']
    assert validate_config(migrated) == migrated
    physical = mission_config(FreeFlyerConfig(), migrated)
    assert physical.mass_kg == MASS_KG and physical.camera_up_axis_body == 'z'
    gains = asdict(ScriptedControllerConfig())
    for key in ('radial_gain_per_s', 'velocity_gain_per_s', 'attitude_gain_per_s2', 'angular_velocity_gain_per_s'):
        assert old['scripted'][key] == gains[key]
    assert current['scripted']['attitude_gain_per_s2'] == 1.5
    assert current['scripted']['angular_velocity_gain_per_s'] == .8
    assert old['mission']['max_thrust_n'] == .5
    for invalid in (None, [], "max_thrust_n"):
        with pytest.raises(ValueError, match='mission'):
            validate_config({'schema':'jwst-run-config-v3', 'mission':invalid})
    with pytest.raises(ValueError, match='max_thrust_n'):
        validate_config({'mission':{'max_thrust_n': .5}})
    # Browser range inputs expose endpoints with 15 significant digits.
    boundary = float(format(DEFAULT_THRUST_N + .00001, '.15g'))
    assert validate_config({'schema':'jwst-run-config-v6','mission':{'max_thrust_n':boundary}})['mission']['max_thrust_n'] == pytest.approx(8.0)
    with pytest.raises(ValueError, match='increments'):
        validate_config({'mission':{'max_thrust_n':boundary}})


def test_defaults_and_config_pass_through_preserve_core_units(tmp_path):
    """Verify defaults and config pass through preserve core units."""
    c=defaults();base=FreeFlyerConfig()
    assert c['mission']['angular_velocity_limit_radps']==math.radians(10)
    assert base.angular_velocity_limit_radps==.25  # Original manual baseline is unchanged.
    c.update(scene='group1',episode_length_steps=12001,controller='scripted')
    c['reward']['coverage']=17;c['capture']['cadence_steps']=50;c['capture']['keep_by_cadence']['50']=1
    c['reward']['attitude_effort']=1.25
    c['capture']['factory_root']='/external/factory'
    path=tmp_path/'config.json';atomic_json(path,c)
    args=SimpleNamespace(run_config=str(path),max_steps=None,controller='ppo')
    assert apply_to_args(args)==c
    assert args.max_steps==12001 and args.group2_capture_every==50 and args.group2_keep_episodes==1
    cfg=mission_config(base,c)
    assert cfg.angular_velocity_limit_radps==c['mission']['angular_velocity_limit_radps']
    assert cfg.velocity_limit_mps==c['mission']['velocity_limit_mps']
    assert cfg.coverage_target==.95 and cfg.continuous_inspection
    assert cfg.reward_weights.coverage==17 and cfg.mass_kg==MASS_KG
    assert cfg.reward_weights.attitude_effort==1.25
    assert cfg.episode_length_steps==12001


@pytest.mark.parametrize('old_root', [
    '/data/groups/benchmark/source/src/generation', '/data/groups/benchmark/synthetic_data_factory',
])
def test_saved_factory_defaults_resolve_to_frozen_copy_for_native_launch(tmp_path, old_root):
    """Old saved runs must not retain a mutable Group 2 source pointer when replayed."""
    saved = defaults()
    saved['capture']['factory_root'] = old_root
    path = tmp_path / 'saved.json'
    atomic_json(path, saved)
    args = SimpleNamespace(run_config=str(path))
    resolved = apply_to_args(args)
    assert args.group2_factory_root == runtime_asset_path('group2_factory').as_posix()
    assert resolved['capture']['factory_root'] == args.group2_factory_root
    assert saved['capture']['factory_root'] == old_root


def test_custom_factory_root_and_disabled_capture_are_preserved():
    """Only known defaults migrate; explicit custom sources remain subject to runtime hash checks."""
    custom = '/data/my-reviewed-capture/generation'
    assert validate_config({'capture': {'factory_root': custom}})['capture']['factory_root'] == custom
    assert validate_config({'capture': {'factory_root': '', 'enabled': False}})['capture']['factory_root'] == ''


def test_cold_gas_saved_config_migrates_to_ideal_without_reusing_tiny_speeds():
    cold = defaults()
    cold.update(schema='jwst-run-config-v5', episode_length_steps=240000)
    cold['mission'].update(max_thrust_n=.0125, max_torque_nm=.028167042874533817,
                           velocity_limit_mps=.026058606790324807,
                           angular_velocity_limit_radps=.012847243664419531)
    cold['scripted'].update(approach_speed_mps=.026058606790324807, orbit_speed_mps=.020846885432259846,
                            abort_speed_mps=.026058606790324807, radial_gain_per_s=.7)
    current = validate_config(cold)
    assert current['mission']['max_thrust_n'] == pytest.approx(8.0)
    assert current['mission']['max_torque_nm'] == pytest.approx(6.0)
    assert current['mission']['velocity_limit_mps'] == pytest.approx(.8)
    assert current['mission']['angular_velocity_limit_radps'] == pytest.approx(math.radians(10))
    assert [current['scripted'][key] for key in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps')] == [.6,.5,.8]
    assert current['scripted']['radial_gain_per_s'] == .7
    assert current['episode_length_steps'] == 240000  # Preserve explicitly saved budgets.
    assert current['scripted']['braking_distance_m'] == pytest.approx(MASS_KG * .8**2 / 16.0 + .8*.2 + .1)
    assert mission_config(FreeFlyerConfig(), current).thruster_model is None
    assert validate_config(current) == current

def test_step_configs_accept_exact_counts_and_upgrade_saved_minutes(tmp_path):
    """Verify step configs accept exact counts and upgrade saved minutes."""
    fresh=defaults()
    assert fresh['episode_length_steps']==8000 and 'duration_minutes' not in fresh
    for steps in (1,10,601,6001,864000):
        config=validate_config({'scene':'simple','episode_length_steps':steps})
        path=tmp_path/'steps.json';atomic_json(path,config)
        args=SimpleNamespace(run_config=str(path))
        apply_to_args(args)
        assert args.max_steps==steps
        assert mission_config(FreeFlyerConfig(),config).episode_length_steps==steps
    old=defaults(legacy=True);old['schema']='jwst-run-config-v1'
    del old['episode_length_steps'];old['duration_minutes']=20
    del old['reward']['attitude_effort']
    old.update(display_speed=8,wall_time_minutes=120,parallel=False)
    migrated=validate_config(old)
    assert migrated['schema']=='jwst-run-config-v7' and migrated['episode_length_steps']==12000
    assert 'duration_minutes' not in migrated and 'episode_length_steps' not in old
    assert migrated['reward']['attitude_effort']==0
    assert (migrated['display_speed'],migrated['wall_time_minutes'])==(8,120)
    assert 'parallel' not in migrated
    assert validate_config(migrated)==migrated
    for bad in (0,-1,864001,1.5,True,float('nan'),float('inf'),'6000'):
        with pytest.raises(ValueError,match='episode_length_steps'):
            validate_config({'episode_length_steps':bad})
    with pytest.raises(ValueError,match='Conflicting'):
        validate_config({'duration_minutes':10,'episode_length_steps':6001})

def test_scene_defaults_and_headless_capture_are_normalized(tmp_path):
    """Verify scene defaults and headless capture are normalized."""
    for scene in ('simple','group1'):
        config=validate_config({'scene':scene,'stream':False},check_files=True)
        assert 'parallel' not in config
        assert config['capture']['enabled'] is False
        assert config['display_speed']==4 and config['wall_time_minutes']==60
    with pytest.raises(ValueError,match='Factory'):
        validate_config({'scene':'group1','stream':True,
                         'capture': {'factory_root': str(tmp_path / 'missing-factory')}}, check_files=True)
    with pytest.raises(ValueError,match='Choose one scene'):
        validate_config({'scene':'both'})

@pytest.mark.parametrize('angle,travel,tolerance', [(20,0,2),(40,.05,5),(60,.10,8)])
def test_nbv_settings_survive_saved_config_and_reach_task_environment(tmp_path,angle,travel,tolerance):
    """Verify nbv settings survive saved config and reach task environment."""
    supplied={'mission':{'coverage_half_angle_deg':angle,'nbv_travel_weight':travel,
                         'nbv_goal_tolerance_deg':tolerance}}
    resolved=validate_config(supplied)
    path=tmp_path/'nbv.json';atomic_json(path,resolved)
    args=SimpleNamespace(run_config=str(path))
    apply_to_args(args)
    cfg=mission_config(FreeFlyerConfig(),args.resolved_run_config)
    tracker=InspectionEnvironment(cfg,visual_target_relative_m=(0,0,0))
    assert tracker.mission_cfg.coverage_half_angle_deg==angle
    assert tracker.mission_cfg.nbv_travel_weight==travel
    assert tracker.mission_cfg.nbv_goal_tolerance_deg==tolerance
    assert cfg.coverage_patches==cfg.view_candidates==256
    assert validate_config(resolved)==resolved

def test_saved_configs_without_nbv_settings_keep_original_defaults():
    """Verify saved configs without nbv settings keep original defaults."""
    old=defaults()
    for key in ('coverage_half_angle_deg','nbv_travel_weight','nbv_goal_tolerance_deg'):
        del old['mission'][key]
    restored=validate_config(old)
    assert [restored['mission'][key] for key in
            ('coverage_half_angle_deg','nbv_travel_weight','nbv_goal_tolerance_deg')]==[40,.05,5]
    assert 'coverage_half_angle_deg' not in old['mission']

@pytest.mark.parametrize('key,bad',[
    ('coverage_half_angle_deg',19.9),('coverage_half_angle_deg',60.1),
    ('nbv_travel_weight',-.001),('nbv_travel_weight',.101),
    ('nbv_goal_tolerance_deg',1.9),('nbv_goal_tolerance_deg',8.1),
    ('coverage_half_angle_deg',True),('nbv_travel_weight',float('nan')),
    ('nbv_goal_tolerance_deg',float('inf'))])
def test_nbv_settings_reject_invalid_values(key,bad):
    """Verify nbv settings reject invalid values."""
    with pytest.raises(ValueError,match=key):validate_config({'mission':{key:bad}})

@pytest.mark.parametrize('thrust,speed,torque,distance',[
    (.5,.8,.05,7.78),(1,.8,.1,3.94),(.5,.5,.1,3.1),(1,.5,.05,1.6),(.75,.75,.1,4.6)])
def test_propulsion_values_reach_mission_and_scripted_config(tmp_path,thrust,speed,torque,distance):
    """Verify propulsion values reach mission and scripted config."""
    supplied=validate_config({'scene':'simple','stream':False})
    supplied['mission'].update(max_thrust_n=thrust,max_torque_nm=torque,velocity_limit_mps=speed)
    for name in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps'):
        supplied['scripted'][name] = min(supplied['scripted'][name], speed)
    # Start with stale derived defaults, as a caller editing a saved JSON may do.
    resolved=validate_config(supplied)
    assert resolved['schema']=='jwst-run-config-v11'
    assert resolved['mission']['max_torque_nm']==pytest.approx(torque)
    assert resolved['scripted']['braking_distance_m']==pytest.approx(distance)
    assert validate_config(resolved)==resolved
    path=tmp_path/'motion.json';atomic_json(path,resolved)
    args=SimpleNamespace(run_config=str(path))
    apply_to_args(args)
    physical=mission_config(FreeFlyerConfig(),args.resolved_run_config)
    control=ScriptedControllerConfig(**args.resolved_run_config['scripted'])
    assert physical.max_thrust_n==thrust and physical.max_torque_nm==pytest.approx(torque)
    assert physical.velocity_limit_mps==speed and physical.mass_kg==12
    assert control.braking_distance_m==pytest.approx(distance)
    assert control.safety_speed_fraction==1
    assert control.braking_distance_m - physical.mass_kg*speed**2/(2*thrust)==pytest.approx(.1)

def test_independent_angular_bounds_and_legacy_settings():
    """Verify independent angular bounds and legacy settings."""
    for force in (.5,.75,1):
        for selected in (5,7.37,10):
            omega=math.radians(selected)
            good={'scene':'simple','mission':{'max_thrust_n':force,'angular_velocity_limit_radps':omega}}
            resolved=validate_config(good)
            assert resolved['mission']['angular_velocity_limit_radps']==omega
            physical=mission_config(FreeFlyerConfig(),resolved)
            linked=compute_torque_and_braking(force,.8,omega,torque_nm=.05)
            assert linked['braking_angle_rad']==pytest.approx(physical.angular_braking_angle_rad)
            assert linked['braking_angle_rad']==pytest.approx(.8*omega**2/(2*.05)+math.radians(2))
        with pytest.raises(ValueError):
            validate_config({'mission':{'max_thrust_n':force,'angular_velocity_limit_radps':math.radians(20.1)}})
    # Historical v2 files had neither the new actuator fields nor derived values.
    old=defaults(legacy=True);old['scene']='simple'
    for key in ('max_thrust_n','max_torque_nm'):del old['mission'][key]
    for key in ('braking_distance_m','safety_speed_fraction'):del old['scripted'][key]
    old['mission'].update(velocity_limit_mps=2,angular_velocity_limit_radps=math.radians(30))
    old['scripted']['orbit_speed_mps']=1.8
    resolved=validate_config(old)
    assert resolved['schema']=='jwst-run-config-v2'
    assert resolved['scripted']['braking_distance_m']==5
    assert resolved['scripted']['safety_speed_fraction']==.9
    assert resolved['scripted']['orbit_speed_mps']==1.8
    assert resolved['mission']['max_thrust_n']==.5 and resolved['mission']['max_torque_nm']==.05
    assert resolved['mission']['velocity_limit_mps']==2
    assert validate_config(resolved)==resolved
    assert 'max_thrust_n' not in old['mission']

def test_dashboard_default_limits_fit_all_three_speed_commands():
    """Verify dashboard default limits fit all three speed commands."""
    config=defaults()
    cfg=mission_config(FreeFlyerConfig(),validate_config(config))
    assert cfg.max_thrust_n==pytest.approx(8.0)
    assert cfg.max_torque_nm==pytest.approx(6.0)
    assert cfg.velocity_limit_mps == .8
    assert math.degrees(cfg.angular_velocity_limit_radps) == 10
    speeds = [config['scripted'][name] for name in ('approach_speed_mps','orbit_speed_mps','abort_speed_mps')]
    assert speeds == pytest.approx([.6, .5, .8])
    assert config['scripted']['safety_speed_fraction']==1
    assert config['scripted']['braking_distance_m']==pytest.approx(MASS_KG * .8**2 / 16.0 + .8*.2 + .1)
    assert cfg.braking_delay_s==.2 and cfg.braking_reserve==1
    assert defaults(legacy=True)['mission']['velocity_limit_mps']==1
    assert defaults(legacy=True)['mission']['angular_velocity_limit_radps']==.25

@pytest.mark.parametrize('section,key,bad',[
    ('mission','max_thrust_n',.49),('mission','max_thrust_n',1.01),('mission','max_thrust_n',True),
    ('mission','max_thrust_n',float('nan')),('mission','max_thrust_n',float('inf')),
    ('mission','velocity_limit_mps',.39),('mission','velocity_limit_mps',1.01),
    ('mission','angular_velocity_limit_radps',math.radians(4.9)),
    ('scripted','approach_speed_mps',.04),('scripted','orbit_speed_mps',1.01),
    ('scripted','abort_speed_mps',1.01)])
def test_propulsion_range_errors_rejected(section,key,bad):
    """Verify propulsion range errors rejected."""
    with pytest.raises(ValueError):validate_config({section:{key:bad}})

@pytest.mark.parametrize('change',[{'mission':{'velocity_limit_mps':float('nan')}}, {'episodes':True},
 {'capture':{'cadence_steps':7}}, {'capture':{'keep_by_cadence':{'1':0}}}, {'controller':'bc'},
 {'controller':'ppo','checkpoint':''}, {'seed':-1}, {'unknown':2}, {'mission':{'angular_velocity_limit_radps':14.3}}])
def test_invalid_configuration_rejected(change):
    """Verify invalid configuration rejected."""
    with pytest.raises(ValueError):validate_config(change)


# ---- Input ownership, compatibility and validation order ---------------------------------------

@pytest.mark.parametrize("legacy", [False, True])
def test_default_and_supplied_nested_values_remain_independent(legacy):
    """Changing one result must not mutate the input, another result or future defaults."""
    from copy import deepcopy

    supplied = defaults(legacy=legacy)
    before = deepcopy(supplied)
    resolved = validate_config(supplied)
    resolved["capture"]["resolution"][0] = 64
    resolved["capture"]["keep_by_cadence"]["100"] = 1
    resolved["mission"]["coverage_half_angle_deg"] = 60
    assert supplied == before
    assert defaults(legacy=legacy) == before
    assert validate_config(supplied) == validate_config(before)


@pytest.mark.parametrize("raw,message", [
    ({"capture": {"keep_by_cadence": {"200": 2}}}, "capture.keep_by_cadence.200"),
    ({"mission": []}, "mission. must be an object"),
    ({"parallel": 1}, "parallel must be boolean"),
])
def test_rejected_config_preserves_input_and_reports_nested_field(raw, message):
    """Keep caller-owned dictionaries intact even when normalization or merging rejects them."""
    from copy import deepcopy

    before = deepcopy(raw)
    with pytest.raises(ValueError) as error:
        validate_config(raw)
    assert message in str(error.value)
    assert raw == before


@pytest.mark.parametrize("section,field,value", [
    ("mission", "max_torque_nm", 0.11),
    ("scripted", "braking_distance_m", 101),
    ("scripted", "safety_speed_fraction", 0),
])
def test_invalid_derived_fields_are_rejected_before_linked_outputs_replace_them(section, field, value):
    """Recomputed v3 fields must still pass the established input-range checks."""
    with pytest.raises(ValueError, match=field):
        validate_config({'scene': 'simple', section: {field: value}})


@pytest.mark.parametrize("schema", ["jwst-run-config-v1", "jwst-run-config-v2", "jwst-run-config-v3"])
def test_explicit_partial_reward_section_preserves_five_weight_scoring(schema):
    """Missing attitude_effort in an explicit reward section differs from omitting that section."""
    supplied = {"schema": schema, "reward": {"coverage": 17}}
    resolved = validate_config(supplied)
    assert resolved["reward"]["coverage"] == 17
    assert resolved["reward"]["attitude_effort"] == 0.0
    assert validate_config({"schema": schema})["reward"]["attitude_effort"] == defaults()["reward"]["attitude_effort"]
    assert "attitude_effort" not in supplied["reward"]


# ---- Optional external files and launcher adaptation -------------------------------------------

def test_file_checks_resolve_ppo_and_require_factory_only_for_active_group1_capture(tmp_path):
    """Validate the existing checkpoint bundle contract without loading a model or starting Isaac."""
    from tests.helpers import checkpoint_bundle

    checkpoint = checkpoint_bundle(tmp_path)
    factory = tmp_path / "factory"
    factory.mkdir()
    supplied = {
        "controller": "ppo", "checkpoint": str(checkpoint),
        "capture": {"factory_root": str(factory)},
    }
    resolved = validate_config(supplied, check_files=True)
    assert resolved["checkpoint"] == str(checkpoint.resolve())
    assert resolved["capture"]["factory_root"] == str(factory)

    (checkpoint.parent / "params/agent.yaml").unlink()
    assert validate_config(supplied)["checkpoint"] == str(checkpoint)
    with pytest.raises(FileNotFoundError):
        validate_config(supplied, check_files=True)
    assert validate_config({"scene": "simple"}, check_files=True)["capture"]["enabled"]
    assert not validate_config({"stream": False}, check_files=True)["capture"]["enabled"]
    with pytest.raises(ValueError, match="capture.enabled"):
        validate_config({"stream": False, "capture": {"enabled": "yes"}}, check_files=True)


def test_cli_uses_shared_config_and_invalid_json_never_partially_overwrites_args(tmp_path):
    """Resolve CLI defaults while keeping custom attributes; failed validation never mutates arguments."""
    args = SimpleNamespace(max_steps=23, controller="scripted", custom="preserved")
    config = apply_to_args(args)
    assert config["episode_length_steps"] == 23 and args.custom == "preserved"
    assert args.resolved_run_config is config
    path = tmp_path / "invalid.json"
    atomic_json(path, {"episode_length_steps": 0})
    args.run_config = str(path)
    before = vars(args).copy()
    with pytest.raises(ValueError, match="episode_length_steps"):
        apply_to_args(args)
    assert vars(args) == before


def test_mission_conversion_preserves_unconfigured_base_values_and_stopped_coverage_target():
    """Create a separate core config while retaining base physics and noncontinuous coverage settings."""
    from dataclasses import asdict

    base = FreeFlyerConfig(mass_kg=16, coverage_target=0.73)
    before = asdict(base)
    supplied = validate_config({"scene":"simple", "continuous": False, "mission": {"max_thrust_n": 0.75}})
    converted = mission_config(base, supplied)
    assert converted is not base
    assert converted.mass_kg == 16
    assert converted.coverage_target == 0.95
    assert not converted.continuous_inspection
    assert converted.max_thrust_n == 0.75
    assert asdict(base) == before


def test_linked_motion_uses_final_inputs_once_without_changing_defaults(monkeypatch):
    """Derive each v3 result once from final input while keeping defaults complete and caller data isolated."""
    from copy import deepcopy
    from unittest.mock import Mock
    from interface import run_config

    compute = Mock(wraps=run_config.compute_torque_and_braking)
    monkeypatch.setattr(run_config, "compute_torque_and_braking", compute)
    default_config = run_config.defaults()
    assert compute.call_count == 1
    compute.reset_mock()
    assert run_config.validate_config({}) == default_config
    assert compute.call_count == 1

    supplied = {"scene":"simple", "mission": {"max_thrust_n": 0.75, "velocity_limit_mps": 0.75}}
    original = deepcopy(supplied)
    compute.reset_mock()
    resolved = run_config.validate_config(supplied)
    compute.assert_called_once_with(0.75, 0.75, run_config.DEFAULT_ANGULAR_SPEED_RADPS,
                                    mass_kg=12., inertia_kgm2=.8, torque_nm=pytest.approx(.05), delay_s=0., braking_reserve=1.)
    assert resolved["mission"]["max_torque_nm"] == pytest.approx(0.05)
    assert supplied == original
    compute.reset_mock()
    run_config.validate_config({"schema": run_config.STEP_VERSION, "scene": "simple"})
    compute.assert_not_called()


@pytest.mark.parametrize("mode", ["jwst", "jwst_eval", "solar"])
@pytest.mark.parametrize("stream", [False, True])
def test_scene_selection_survives_config_and_overrides_cli(tmp_path, mode, stream):
    """The saved scene selection must reach either worker regardless of its CLI default."""
    from launchers.run_autonomous import build_parser
    config = validate_config({"scene": "group1", "group1_scene_mode": mode, "stream": stream})
    path = tmp_path / "scene.json"
    atomic_json(path, config)
    args = build_parser().parse_args(["--run-config", str(path), "--group1-scene-mode",
                                     "solar" if mode == "jwst" else "jwst"])
    apply_to_args(args)
    assert args.group1_scene_mode == mode and args.scene_source == "group1"
    assert args.group1_scene_usd == ""
    assert validate_config(config) == config


def test_scene_selection_default_and_validation():
    """New runs default to JWST; unknown choices must not silently load another scene."""
    assert validate_config({"scene": "group1"})["group1_scene_mode"] == "jwst"
    with pytest.raises(ValueError, match="group1_scene_mode"):
        validate_config({"group1_scene_mode": "unknown"})


@pytest.mark.parametrize('limit,expected_max', [(.4, .4), (.45, .4), (.55, .5), (.65, .6), (.8, .8)])
def test_inspector_speed_controls_follow_selected_limit_and_grid(limit, expected_max):
    """Native forms and dashboard descriptors expose only reachable speeds below the chosen ceiling."""
    from autonomous.environment.parameter_settings import control_space
    from interface.run_config import native_form_fields
    from interface.dashboard.dashboard_policy.dashboard_scripted import describe_controls

    config = validate_config({'mission': {'velocity_limit_mps': limit}})
    space = control_space(config)
    fields = {field['path']: field for field in native_form_fields(config)}
    browser = {field['path']: field for section in describe_controls(velocity_limit_mps=limit)['sections']
               for field in section['fields']}
    for name, minimum in [('approach_speed_mps', .1), ('orbit_speed_mps', .4), ('abort_speed_mps', .1)]:
        assert config['scripted'][name] <= expected_max
        item = space[name]
        assert (item['minimum'], item['maximum'], item['step']) == (minimum, expected_max, .1)
        field = fields['scripted.' + name]
        assert (field['minimum'], field['maximum'], field['step']) == (minimum, expected_max, .1)
        field = browser['scripted.' + name]
        assert (field['min'], field['max'], field['step']) == (minimum, expected_max, .1)


@pytest.mark.parametrize('scene', ['simple', 'group1'])
@pytest.mark.parametrize('name', ['approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps'])
def test_explicit_speed_above_selected_ceiling_is_rejected(scene, name):
    from launchers.run_autonomous import build_parser

    raw = {'scene': scene, 'mission': {'velocity_limit_mps': .5}, 'scripted': {name: .6}}
    with pytest.raises(ValueError, match=name + ' must not exceed mission.velocity_limit_mps'):
        validate_config(raw)
    args = build_parser().parse_args(['--scene-source', scene, '--speed-limit', '.5',
                                     '--' + name.replace('_', '-'), '.6'])
    with pytest.raises(ValueError, match=name + ' must not exceed mission.velocity_limit_mps'):
        apply_to_args(args)


def test_saved_v7_speeds_remain_exact_but_new_inspector_commands_use_tenths():
    from copy import deepcopy
    config = defaults()
    config['schema'] = 'jwst-run-config-v7'
    config['scripted'].update(approach_speed_mps=.55, orbit_speed_mps=.45, abort_speed_mps=.75)
    original = deepcopy(config)
    assert validate_config(config) == config == original
    assert validate_config(validate_config(config)) == original
    config['mission']['velocity_limit_mps'] = .6
    assert validate_config(config)['scripted']['abort_speed_mps'] == .75
    for name in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps'):
        with pytest.raises(ValueError, match='increments of 0.1'):
            validate_config({'scripted': {name: .45}})
    assert validate_config({'scene': 'simple', 'scripted': {'orbit_speed_mps': .45}})['scripted']['orbit_speed_mps'] == .45


def test_partial_v7_inspector_keeps_its_baseline_when_new_defaults_change(monkeypatch):
    from autonomous.environment.parameter_settings import INSPECTOR_SCRIPTED_DEFAULTS
    monkeypatch.setitem(INSPECTOR_SCRIPTED_DEFAULTS, 'attitude_gain_per_s2', 2.0)
    config = validate_config({'schema': 'jwst-run-config-v7'})
    assert config['mission']['max_thrust_n'] == 8 and config['mission']['max_torque_nm'] == 6
    assert config['scripted']['orbit_speed_mps'] == .45
    assert config['scripted']['attitude_gain_per_s2'] == 1.5
    assert config['scripted']['angular_velocity_gain_per_s'] == .8
    assert defaults()['scripted']['attitude_gain_per_s2'] == 2.0
    explicit = validate_config({'schema': 'jwst-run-config-v7', 'scripted': {'orbit_speed_mps': .47},
                                'mission': {'max_thrust_n': 7, 'max_torque_nm': 5}})
    assert explicit['scripted']['orbit_speed_mps'] == .47
    assert explicit['mission']['max_thrust_n'] == 7 and explicit['mission']['max_torque_nm'] == 5


@pytest.mark.parametrize('edits', [
    ['--speed-limit', '.5', '--inspection-speed', '.8'],
    ['--set', 'mission.velocity_limit_mps=0.5', '--set', 'scripted.orbit_speed_mps=0.8'],
    ['--inspection-speed', '.45'],
])
def test_new_cli_speed_edits_cannot_bypass_current_rules_using_saved_v7(edits):
    from copy import deepcopy
    from launchers.run_autonomous import build_parser
    old = validate_config({'schema': 'jwst-run-config-v7'})
    before = deepcopy(old)
    with pytest.raises(ValueError, match='increments of 0.1|must not exceed mission.velocity_limit_mps'):
        apply_to_args(build_parser().parse_args(edits), raw_config=old)
    assert old == before


def test_lowering_saved_v7_limit_clamps_inherited_speeds_and_preserves_unedited_point45():
    from launchers.run_autonomous import build_parser
    old = validate_config({'schema': 'jwst-run-config-v7'})
    assert apply_to_args(build_parser().parse_args([]), raw_config=old)['scripted'] == old['scripted']
    edited = apply_to_args(build_parser().parse_args(['--speed-limit', '.55']), raw_config=old)
    assert edited['schema'] == old['schema']
    assert [edited['scripted'][key] for key in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps')] == [.5, .45, .5]
    assert old['scripted']['abort_speed_mps'] == .8


def test_inspector_control_headroom_preserves_safety_and_other_bounds():
    config = validate_config({'mission': {'max_torque_nm': 8}, 'scripted': {'attitude_gain_per_s2': 2.5}})
    mission = mission_config(FreeFlyerConfig(), config)
    baseline = mission_config(FreeFlyerConfig(), defaults())
    for name in ('velocity_limit_mps', 'angular_velocity_limit_radps', 'keepout_m', 'coverage_target'):
        assert getattr(mission, name) == getattr(baseline, name)
    for section, name, value in [('mission', 'max_torque_nm', 8.05), ('mission', 'max_thrust_n', 12.05),
                                 ('scripted', 'attitude_gain_per_s2', 2.55)]:
        with pytest.raises(ValueError, match=name):
            validate_config({section: {name: value}})


def test_shared_configuration_does_not_require_dashboard_forms(monkeypatch):
    """Native/CLI defaults and validation work even when no Dashboard presentation can be loaded."""
    from interface import run_config
    original = run_config.load_policy_module
    def resolve(name, surface):
        assert surface != "dashboard"
        return original(name, surface)
    monkeypatch.setattr(run_config, "load_policy_module", resolve)
    resolved = run_config.validate_config({"capture": {"enabled": False}})
    assert resolved == run_config.validate_config(run_config.defaults() | {"capture": {"enabled": False}})
    assert run_config.native_form_fields(resolved)


def test_capture_pt_wait_and_render_profile_default_to_the_existing_capture_and_validate_edits():
    """The new capture fields default to the frames wait and the legacy profile; --set reaches them and bad values fail."""
    from launchers.run_autonomous import build_parser
    from interface.group2 import render_profiles

    capture = defaults()['capture']
    assert (capture['pt_wait'], capture['pt_wait_stall_s'], capture['render_profile']) == (
        render_profiles.PT_WAIT_FRAMES, render_profiles.PT_WAIT_STALL_S_DEFAULT, render_profiles.LEGACY)
    parser = build_parser()
    edits = ['--set', 'capture.pt_wait="converged"', '--set', 'capture.render_profile="production_v1"',
             '--set', 'capture.pt_wait_stall_s=45']
    capture = apply_to_args(parser.parse_args(edits))['capture']
    assert (capture['pt_wait'], capture['render_profile'], capture['pt_wait_stall_s']) == ('converged', 'production_v1', 45.0)
    for extra, message in ((['--set', 'capture.pt_spp=64'], '128 samples per pixel'),
                           (['--set', 'capture.pt_wait="samples"'], 'capture.pt_wait'),
                           (['--set', 'capture.pt_wait_stall_s=0'], 'capture.pt_wait_stall_s')):
        with pytest.raises(ValueError, match=message):
            apply_to_args(parser.parse_args(edits + extra))
    with pytest.raises(ValueError, match='capture.render_profile'):
        validate_config({'capture': {'render_profile': 'fast'}})


def test_stop_on_coverage_target_is_an_off_by_default_switch_without_a_schema_change():
    from interface.run_config import VERSION, refuse_stop_on_target
    from launchers.run_autonomous import build_parser

    assert VERSION == 'jwst-run-config-v11' and defaults()['stop_on_coverage_target'] is False
    saved = defaults()
    saved.pop('stop_on_coverage_target')   # saved before the switch existed
    for older in (saved, {'schema': 'jwst-run-config-v10'}):
        config = validate_config(older)
        assert config['stop_on_coverage_target'] is False and config['schema'] == VERSION
        assert mission_config(FreeFlyerConfig(), config).stop_on_coverage_target is False
    current = validate_config({'stop_on_coverage_target': True})
    assert mission_config(FreeFlyerConfig(), current).stop_on_coverage_target is True
    for invalid in (0, 1, None, 'true'):
        with pytest.raises(ValueError, match='stop_on_coverage_target must be boolean'):
            validate_config({'stop_on_coverage_target': invalid})
    parser = build_parser()
    assert apply_to_args(parser.parse_args(['--set', 'stop_on_coverage_target=true']))['stop_on_coverage_target'] is True
    assert apply_to_args(parser.parse_args([]))['stop_on_coverage_target'] is False
    for other, message in (({'inspection_mode': 'segment_total_nbv'}, 'requires Total NBV'),
                           ({'inspection_target': 'mirror'}, 'requires Total NBV'),
                           ({'close_up': {'trigger_step': 900}}, 'scheduled close-up')):
        assert validate_config(other)['stop_on_coverage_target'] is False
        with pytest.raises(ValueError, match=message):
            validate_config({**other, 'stop_on_coverage_target': True})
    refuse_stop_on_target(defaults(), 'PPO training')
    with pytest.raises(ValueError, match='is a flight option; PPO training flies the full step budget'):
        refuse_stop_on_target(current, 'PPO training')


def test_render_profile_production_v1_is_refused_off_a_jwst_composition():
    """production_v1 carries JWST v3's exposure, so the Roman, Solar and simple scenes are refused before any flight."""
    production = {'capture': {'render_profile': 'production_v1'}}
    assert validate_config(production)['capture']['render_profile'] == 'production_v1'
    for scene in ({'group1_scene_mode': 'roman'}, {'group1_scene_mode': 'solar'}, {'scene': 'simple'}):
        with pytest.raises(ValueError, match="needs scene 'group1' with group1_scene_mode 'jwst'"):
            validate_config({**production, **scene})
    assert validate_config({'group1_scene_mode': 'roman'})['capture']['render_profile'] == 'legacy'
