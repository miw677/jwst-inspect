"""Dashboard config defaults, compatibility, validation and launcher conversion tests."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.recorder import atomic_json
from interface.dashboard.dashboard_config import apply_to_args
from interface.dashboard.dashboard_config import defaults
from interface.dashboard.dashboard_config import mission_config
from autonomous.environment.flight_math import compute_torque_and_braking
from interface.dashboard.dashboard_config import validate_config
from interface.group1.group1_inspector import MASS_KG, DEFAULT_THRUST_N, DEFAULT_TORQUE_NM, inspector_mission
from types import SimpleNamespace
import math
import pytest


def test_group1_ideal_defaults_and_prior_ideal_config_migration():
    """Migrate old actuator choices to the new mass/inertia scales while preserving gains."""
    from dataclasses import asdict
    current = defaults()
    assert current['capture']['resolution'] == [2464, 2056]
    assert current['capture']['factory_root'] == '/data/groups/benchmark/source/src/generation'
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
        assert current['scripted'][key] == gains[key]
    assert old['mission']['max_thrust_n'] == .5
    for invalid in (None, [], "max_thrust_n"):
        with pytest.raises(ValueError, match='mission'):
            validate_config({'schema':'jwst-run-config-v3', 'mission':invalid})
    with pytest.raises(ValueError, match='max_thrust_n'):
        validate_config({'mission':{'max_thrust_n': .5}})
    # Browser range inputs expose endpoints with 15 significant digits.
    boundary = float(format(DEFAULT_THRUST_N, '.15g'))
    assert validate_config({'schema':'jwst-run-config-v6','mission':{'max_thrust_n':boundary}})['mission']['max_thrust_n'] == pytest.approx(6.0)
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
    args=SimpleNamespace(run_config=str(path),max_steps=2,controller='ppo')
    assert apply_to_args(args)==c
    assert args.max_steps==12001 and args.group2_capture_every==50 and args.group2_keep_episodes==1
    cfg=mission_config(base,c)
    assert cfg.angular_velocity_limit_radps==c['mission']['angular_velocity_limit_radps']
    assert cfg.velocity_limit_mps==c['mission']['velocity_limit_mps']
    assert cfg.coverage_target==.95 and cfg.continuous_inspection
    assert cfg.reward_weights.coverage==17 and cfg.mass_kg==MASS_KG
    assert cfg.reward_weights.attitude_effort==1.25
    assert cfg.episode_length_steps==12001


def test_cold_gas_saved_config_migrates_to_ideal_without_reusing_tiny_speeds():
    cold = defaults()
    cold.update(schema='jwst-run-config-v5', episode_length_steps=240000)
    cold['mission'].update(max_thrust_n=.0125, max_torque_nm=.028167042874533817,
                           velocity_limit_mps=.026058606790324807,
                           angular_velocity_limit_radps=.012847243664419531)
    cold['scripted'].update(approach_speed_mps=.026058606790324807, orbit_speed_mps=.020846885432259846,
                            abort_speed_mps=.026058606790324807, radial_gain_per_s=.7)
    current = validate_config(cold)
    assert current['mission']['max_thrust_n'] == pytest.approx(6.0)
    assert current['mission']['max_torque_nm'] == pytest.approx(3.0)
    assert current['mission']['velocity_limit_mps'] == pytest.approx(.8)
    assert current['mission']['angular_velocity_limit_radps'] == pytest.approx(math.radians(10))
    assert [current['scripted'][key] for key in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps')] == [.6,.5,.8]
    assert current['scripted']['radial_gain_per_s'] == .7
    assert current['episode_length_steps'] == 240000  # Preserve explicitly saved budgets.
    assert current['scripted']['braking_distance_m'] == pytest.approx(MASS_KG * .8**2 / 12 + .8*.2 + .1)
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

def test_scene_defaults_and_headless_capture_are_normalized():
    """Verify scene defaults and headless capture are normalized."""
    for scene in ('simple','group1'):
        config=validate_config({'scene':scene,'stream':False},check_files=True)
        assert 'parallel' not in config
        assert config['capture']['enabled'] is False
        assert config['display_speed']==4 and config['wall_time_minutes']==60
    with pytest.raises(ValueError,match='Factory'):
        validate_config({'scene':'group1','stream':True},check_files=True)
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
    # Start with stale derived defaults, as a caller editing a saved JSON may do.
    resolved=validate_config(supplied)
    assert resolved['schema']=='jwst-run-config-v7'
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
    assert cfg.max_thrust_n==pytest.approx(6.0)
    assert cfg.max_torque_nm==pytest.approx(3.0)
    assert cfg.velocity_limit_mps == .8
    assert math.degrees(cfg.angular_velocity_limit_radps) == 10
    speeds = [config['scripted'][name] for name in ('approach_speed_mps','orbit_speed_mps','abort_speed_mps')]
    assert speeds == pytest.approx([.6, .5, .8])
    assert config['scripted']['safety_speed_fraction']==1
    assert config['scripted']['braking_distance_m']==pytest.approx(MASS_KG * .8**2 / 12 + .8*.2 + .1)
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
    from interface.dashboard import dashboard_config

    compute = Mock(wraps=dashboard_config.compute_torque_and_braking)
    monkeypatch.setattr(dashboard_config, "compute_torque_and_braking", compute)
    default_config = dashboard_config.defaults()
    assert compute.call_count == 1
    compute.reset_mock()
    assert dashboard_config.validate_config({}) == default_config
    assert compute.call_count == 1

    supplied = {"scene":"simple", "mission": {"max_thrust_n": 0.75, "velocity_limit_mps": 0.75}}
    original = deepcopy(supplied)
    compute.reset_mock()
    resolved = dashboard_config.validate_config(supplied)
    compute.assert_called_once_with(0.75, 0.75, dashboard_config.DEFAULT_ANGULAR_SPEED_RADPS,
                                    mass_kg=12., inertia_kgm2=.8, torque_nm=pytest.approx(.05), delay_s=0., braking_reserve=1.)
    assert resolved["mission"]["max_torque_nm"] == pytest.approx(0.05)
    assert supplied == original
    compute.reset_mock()
    dashboard_config.validate_config({"schema": dashboard_config.STEP_VERSION, "scene": "simple"})
    compute.assert_not_called()


@pytest.mark.parametrize("mode", ["jwst", "solar"])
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
