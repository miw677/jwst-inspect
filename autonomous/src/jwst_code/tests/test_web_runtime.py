"""CPU contracts for continuous inspection and durable, bounded recording."""
import ast
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import signal
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from autonomous.evaluation.metrics import compute_episode_metrics
from autonomous.evaluation.recorder import FlightRunRecorder, TELEMETRY_CSV_GROUPS, atomic_json
from autonomous.run_control import RunControl
from autonomous.mission.definitions import FreeFlyerConfig, MissionPhase, RewardWeights, ScriptedControllerConfig
from autonomous.mission.rules import evaluate_mission, compute_reward, cycle_completion_mask, termination_codes
from interface_web.schemas import defaults, validate_config, mission_config, apply_to_args, motion_parameters
from interface_group2.group2_state import DecisionStateTracker
from autonomous.mission.definitions import TargetRelativeState


def row(step, **changes):
    value={field:0 for _, fields in TELEMETRY_CSV_GROUPS for field in fields}
    value.update(episode_id=1,seed=22,step=step,dt_s=.1,phase='inspect',backend='cpu-test',observation_version='test',
                 range_m=15+step*.001,position_x_m=15+step*.001,standoff_error_m=step*.001,
                 camera_pointing_error_deg=step%37,camera_aligned=step%2==0,coverage_fraction=min(1,step/100),
                 reward=(10 if step%5==0 else -1),speed_mps=.3,angular_speed_radps=.04,
                 translation_effort_ns=.01,attitude_effort_nms=.005,termination_reason='')
    value.update(changes)
    return value


def recorder(root, cfg=None):
    args=SimpleNamespace(out_dir=str(root),run_id='cpu-test',backend='test',gate_min_episodes=1,abort_every=0)
    return FlightRunRecorder(args,cfg or FreeFlyerConfig(standoff_m=15,keepout_m=10))


def test_renderer_readiness_is_persisted_before_browser_connects(tmp_path):
    saved=recorder(tmp_path)
    try:
        saved.update_runtime(viewport_ready=False,viewport_state="warming_up")
        assert json.loads((tmp_path/"manifest.json").read_text())["runtime"]["viewport_ready"] is False
        assert saved.rows == 0
        saved.update_runtime(viewport_ready=True,viewport_state="ready")
        assert json.loads((tmp_path/"manifest.json").read_text())["runtime"]["viewport_state"] == "ready"
    finally: saved.finish(state="stopped")


def test_defaults_and_config_pass_through_preserve_core_units(tmp_path):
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
    assert cfg.angular_velocity_limit_radps==math.radians(10) and cfg.velocity_limit_mps==.8
    assert cfg.coverage_target==1 and cfg.continuous_inspection
    assert cfg.reward_weights.coverage==17 and cfg.mass_kg==base.mass_kg
    assert cfg.reward_weights.attitude_effort==1.25
    assert cfg.episode_length_steps==12001


def test_step_configs_accept_exact_counts_and_upgrade_saved_minutes(tmp_path):
    fresh=defaults()
    assert fresh['episode_length_steps']==6000 and 'duration_minutes' not in fresh
    for steps in (1,10,601,6001,864000):
        config=validate_config({'scene':'simple','episode_length_steps':steps})
        path=tmp_path/'steps.json';atomic_json(path,config)
        args=SimpleNamespace(run_config=str(path))
        apply_to_args(args)
        assert args.max_steps==steps
        assert mission_config(FreeFlyerConfig(),config).episode_length_steps==steps
    old=defaults();old['schema']='jwst-run-config-v1'
    del old['episode_length_steps'];old['duration_minutes']=20
    del old['reward']['attitude_effort']
    old.update(display_speed=8,wall_time_minutes=120,parallel=False)
    migrated=validate_config(old)
    assert migrated['schema']=='jwst-run-config-v2' and migrated['episode_length_steps']==12000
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
def test_nbv_settings_survive_saved_config_and_reach_decision_tracker(tmp_path,angle,travel,tolerance):
    supplied={'mission':{'coverage_half_angle_deg':angle,'nbv_travel_weight':travel,
                         'nbv_goal_tolerance_deg':tolerance}}
    resolved=validate_config(supplied)
    path=tmp_path/'nbv.json';atomic_json(path,resolved)
    args=SimpleNamespace(run_config=str(path))
    apply_to_args(args)
    cfg=mission_config(FreeFlyerConfig(),args.resolved_run_config)
    tracker=DecisionStateTracker(cfg,visual_target_relative_m=(0,0,0))
    assert tracker.cfg.coverage_half_angle_deg==angle
    assert tracker.cfg.nbv_travel_weight==travel
    assert tracker.cfg.nbv_goal_tolerance_deg==tolerance
    assert cfg.coverage_patches==cfg.view_candidates==256
    assert validate_config(resolved)==resolved


def test_saved_configs_without_nbv_settings_keep_original_defaults():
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
    with pytest.raises(ValueError,match=key):validate_config({'mission':{key:bad}})


@pytest.mark.parametrize('thrust,speed,torque,distance',[
    (.5,1,.05,12.1),(1,1,.1,6.1),(.5,.5,.05,3.1),(1,.5,.1,1.6),(.75,.75,.075,4.6)])
def test_propulsion_values_reach_mission_and_scripted_config(tmp_path,thrust,speed,torque,distance):
    supplied=defaults()
    supplied.update(scene='simple',stream=False)
    supplied['mission'].update(max_thrust_n=thrust,velocity_limit_mps=speed)
    # Start with stale derived defaults, as a caller editing a saved JSON may do.
    resolved=validate_config(supplied)
    assert resolved['schema']=='jwst-run-config-v3'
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
    for force in (.5,.75,1):
        for selected in (5,15,20):
            omega=math.radians(selected)
            good={'mission':{'max_thrust_n':force,'angular_velocity_limit_radps':omega}}
            resolved=validate_config(good)
            assert resolved['mission']['angular_velocity_limit_radps']==omega
            physical=mission_config(FreeFlyerConfig(),resolved)
            linked=motion_parameters(force,1,omega)
            assert linked['braking_angle_rad']==pytest.approx(physical.angular_braking_angle_rad)
            assert linked['braking_angle_rad']==pytest.approx(.8*omega**2/(2*force*.1)+math.radians(2))
        with pytest.raises(ValueError):
            validate_config({'mission':{'max_thrust_n':force,'angular_velocity_limit_radps':math.radians(20.1)}})
    # Historical v2 files had neither the new actuator fields nor derived values.
    old=defaults(legacy=True)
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


def test_braking_angle_uses_runtime_inertia_torque_and_fixed_allowance():
    cfg=FreeFlyerConfig(inertia_kgm2=1.6,max_torque_nm=.1,
                       angular_velocity_limit_radps=.3,dt_s=.2,latency_steps=2)
    assert cfg.angular_braking_angle_rad==pytest.approx(.72+math.radians(2))
    assert replace(cfg,latency_steps=0).angular_braking_angle_rad==pytest.approx(cfg.angular_braking_angle_rad)


def test_dashboard_default_limits_fit_all_three_speed_commands():
    config=defaults()
    cfg=mission_config(FreeFlyerConfig(),validate_config(config))
    assert cfg.max_thrust_n==.5 and cfg.max_torque_nm==.05
    assert cfg.velocity_limit_mps==.8
    assert math.degrees(cfg.angular_velocity_limit_radps)==pytest.approx(10)
    assert [config['scripted'][name] for name in ('approach_speed_mps','orbit_speed_mps','abort_speed_mps')]==[.6,.5,.8]
    assert config['scripted']['safety_speed_fraction']==1
    assert config['scripted']['braking_distance_m']==pytest.approx(7.78)
    assert math.degrees(cfg.angular_braking_angle_rad)==pytest.approx(15.962634015954638)
    assert math.degrees(cfg.angular_velocity_limit_radps*cfg.latency_steps*cfg.dt_s)==pytest.approx(1)
    assert defaults(legacy=True)['mission']['velocity_limit_mps']==1
    assert defaults(legacy=True)['mission']['angular_velocity_limit_radps']==.25


@pytest.mark.parametrize('section,key,bad',[
    ('mission','max_thrust_n',.49),('mission','max_thrust_n',1.01),('mission','max_thrust_n',True),
    ('mission','max_thrust_n',float('nan')),('mission','max_thrust_n',float('inf')),
    ('mission','velocity_limit_mps',.49),('mission','velocity_limit_mps',1.01),
    ('mission','angular_velocity_limit_radps',math.radians(4.9)),
    ('scripted','approach_speed_mps',.49),('scripted','orbit_speed_mps',1.01),
    ('scripted','abort_speed_mps',1.01)])
def test_propulsion_range_errors_rejected(section,key,bad):
    with pytest.raises(ValueError):validate_config({section:{key:bad}})


@pytest.mark.parametrize('change',[{'mission':{'velocity_limit_mps':float('nan')}}, {'episodes':True},
 {'capture':{'cadence_steps':7}}, {'capture':{'keep_by_cadence':{'1':0}}}, {'controller':'bc'},
 {'controller':'ppo','checkpoint':''}, {'seed':-1}, {'unknown':2}, {'mission':{'angular_velocity_limit_radps':14.3}}])
def test_invalid_configuration_rejected(change):
    with pytest.raises(ValueError):validate_config(change)


def evaluation(cfg, *, abort=False, distance=None):
    return evaluate_mission(phase=np.array([int(MissionPhase.INSPECT)]),abort_requested=np.array([abort]),
        range_m=np.array([cfg.standoff_m if distance is None else distance]),speed_mps=np.array([0.]),
        corridor_angle_deg=np.array([0.]),radial_velocity_mps=np.array([0.]),coverage_fraction=np.array([1.]),
        hold_steps=np.array([cfg.hold_min_steps]),cfg=cfg)


def test_cycle_completion_does_not_end_flight_or_disable_safety():
    base=FreeFlyerConfig();cfg=replace(base,continuous_inspection=True,coverage_target=1.)
    progress=SimpleNamespace(coverage_fraction=np.array([1.]),abort_requested=np.array([False]))
    ev=evaluation(cfg)
    assert not ev.task_success[0] and not ev.terminated[0]
    assert cycle_completion_mask(progress,ev,cfg)[0]
    assert termination_codes(np.array([100]),ev,np.array([False]))[0]==0
    assert evaluation(base).terminated[0]
    assert not cycle_completion_mask(progress,evaluation(base),base)[0]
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


def test_old_config_keeps_five_term_scoring_and_new_config_uses_six(tmp_path):
    fresh=defaults()
    assert fresh['reward']['attitude_effort']==.5
    old=defaults();del old['reward']['attitude_effort']
    restored=validate_config(old)
    assert restored['reward']['attitude_effort']==0
    assert mission_config(FreeFlyerConfig(),restored).reward_weights.attitude_effort==0
    assert validate_config(restored)==restored
    for invalid in (-.01,2.01,float('nan'),float('inf'),True):
        with pytest.raises(ValueError,match='reward.attitude_effort'):
            validate_config({'reward':{'attitude_effort':invalid}})
    fresh['reward']['attitude_effort']=2
    cfg=mission_config(FreeFlyerConfig(),validate_config(fresh))
    rec=recorder(tmp_path,cfg);rec.begin_episode()
    for step,effort in enumerate((.01,.02,.03),1):
        reward=compute_reward(gained_patches=0,standoff_error_m=0,translation_effort_ns=0,
                              attitude_effort_nms=effort,evaluation=evaluation(cfg),weights=cfg.reward_weights)
        rec.append(row(step,attitude_effort_nms=effort,reward=float(reward[0])))
    rec.end_episode(partial=True);rec.finish()
    assert rec.summaries[0]['episode_return']==pytest.approx(-.12)
    saved=json.loads((rec.root/'manifest.json').read_text())
    assert saved['mission']['reward_weights']['attitude_effort']==2


@pytest.mark.parametrize('abort',[False,True])
def test_online_metrics_and_disk_quantiles_match_offline_analysis(tmp_path,abort):
    records=[row(i,abort_requested=abort and i>=100,abort_trigger_event=abort and i==100,
                  abort_success=abort and i==200,phase='approach' if i<20 else 'inspect',
                  task_success=i==200,termination_reason='abort_success' if abort and i==200 else '') for i in range(1,201)]
    expected=compute_episode_metrics(records,standoff_target_m=15,coverage_target=.35)
    rec=recorder(tmp_path);rec.begin_episode()
    for value in records:rec.append(value)
    rec.end_episode();actual=rec.summaries[0]
    for key,value in expected.items():
        if isinstance(value,float) and math.isnan(value):assert math.isnan(actual[key]),key
        elif isinstance(value,(int,float)) and not isinstance(value,bool):assert actual[key]==pytest.approx(value),key
        else:assert actual[key]==value,key
    assert actual['episode_return']==sum(r['reward'] for r in records)
    rec.finish()


def test_partial_logs_flush_before_stop_and_keep_cycle_score(tmp_path):
    rec=recorder(tmp_path,FreeFlyerConfig(continuous_inspection=True));rec.begin_episode()
    for i in range(1,1001):
        rec.append(row(i,cycle_id=1+(i-1)//100,completed_cycles=i//100,cycle_completed=i%100==0,
                       coverage_fraction=((i-1)%100+1)/100,unique_coverage_fraction=1.))
    rec.flush()
    status=json.loads((tmp_path/'status.json').read_text())
    assert status['saved_rows']==1000 and status['latest']['episode_return']==1200
    assert len((tmp_path/'telemetry.jsonl').read_text().splitlines())==1000
    assert not hasattr(rec,'all_rows') and not hasattr(rec.online,'records')
    result=rec.finish(state='stopped')
    assert not result['gate']['applicable']
    with (tmp_path/'episodes.csv').open(newline='') as f:summary=next(csv.DictReader(f))
    assert summary['partial']=='True' and summary['termination_reason']=='manual_stop'
    assert summary['completed_cycles']=='10' and float(summary['episode_return'])==1200
    assert json.loads((tmp_path/'status.json').read_text())['state']=='stopped'


def test_cooperative_pause_resume_and_stop(tmp_path):
    paused=threading.Event()
    class Recording:
        state='running'
        def flush(self,*,state):self.state=state;paused.set()
    control=RunControl(tmp_path);rec=Recording();result=[]
    try:
        atomic_json(tmp_path/'control.json',{'command':'pause'})
        thread=threading.Thread(target=lambda:result.append(control.checkpoint(rec)));thread.start()
        assert paused.wait(2) and thread.is_alive() and rec.state=='paused'
        atomic_json(tmp_path/'control.json',{'command':'resume'});thread.join(2)
        assert result==[True] and rec.state=='running'
        control._stop();assert not control.checkpoint(rec)
    finally:control.close()


def test_history_orders_by_creation_not_poll_file_writes(tmp_path):
    from interface_web.run_manager import RunManager
    manager=RunManager(tmp_path)
    for number in (2,1):
        identity=str(number)*32
        atomic_json(tmp_path/identity/'comparison.json',
                    {'id':identity,'created_at':number,'children':[]})
    assert [r['id'] for r in manager.list()]==['2'*32,'1'*32]


def test_pause_services_display_inside_guard_and_can_stop(tmp_path):
    from contextlib import contextmanager
    events=[]
    control=RunControl(tmp_path)
    class Recording:
        state='running'
        def flush(self, *, state):self.state=state
    @contextmanager
    def pause_context():
        events.append('freeze')
        def render():
            events.append('render')
            control._stop()
        try:yield render
        finally:events.append('restore')
    control.pause_context=pause_context
    try:
        atomic_json(tmp_path/'control.json',{'command':'pause'})
        assert not control.checkpoint(Recording())
        assert events==['freeze','render','restore']
    finally:control.close()


@pytest.mark.parametrize('signal_name', ['SIGINT', 'SIGTERM'])
def test_process_signal_stops_without_web_command_and_keeps_partial_rows(tmp_path, signal_name):
    stop_signal = getattr(signal, signal_name)
    previous_handler = signal.getsignal(stop_signal)
    control = RunControl(tmp_path)
    rec = recorder(tmp_path)
    try:
        rec.begin_episode()
        rec.append(row(1))
        rec.append(row(2))
        assert not (tmp_path / 'control.json').exists()
        signal.raise_signal(stop_signal)
        assert not control.checkpoint(rec)
        rec.finish(state='stopped')
        status = json.loads((tmp_path / 'status.json').read_text())
        assert status['state'] == 'stopped' and status['saved_rows'] == 2
        with (tmp_path / 'episodes.csv').open(newline='') as stream:
            summary = next(csv.DictReader(stream))
        assert summary['partial'] == 'True' and summary['steps'] == '2'
        assert summary['termination_reason'] == 'manual_stop'
        assert len((tmp_path / 'telemetry.jsonl').read_text().splitlines()) == 2
    finally:
        control.close()
        if not rec.closed:
            rec.finish(state='failed')
    assert signal.getsignal(stop_signal) == previous_handler


def test_decision_state_can_restart_survey_without_changing_truth():
    cfg=FreeFlyerConfig(hold_min_steps=1,coverage_half_angle_deg=180,coverage_patches=4,view_candidates=4,continuous_inspection=True)
    state=TargetRelativeState(np.array([[cfg.standoff_m,0.,0.]]),np.array([[0.,0.,0.,1.]]),np.zeros((1,3)),np.zeros((1,3)))
    tracker=DecisionStateTracker(cfg,visual_target_relative_m=[0,0,0]);original=state.position_m.copy()
    for step in range(6):
        result=tracker.update(state,step=step)
        assert not tracker.covered.any()
        assert np.isfinite(result['navigation_goal']).all()
    np.testing.assert_array_equal(state.position_m,original)


def test_actual_environment_refresh_preserves_physics_and_exact_step_limit():
    # Execute the real refresh method with a small NumPy tensor stand-in. This
    # checks state mutation ordering without importing or claiming Isaac physics.
    source=Path(__file__).resolve().parents[1]/'autonomous/simulator/isaac_environment.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='IsaacInspectionEnv')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_refresh_step_state')
    class Tensor(np.ndarray):
        def clone(self):return self.copy()
        def long(self):return self.astype(np.int64)
        def float(self):return self.astype(float)
        def mean(self,dim=None,**kw):return super().mean(axis=dim,**kw)
        def clamp_min(self,value):return np.maximum(self,value)
    def tensor(v):return np.asarray(v).view(Tensor)
    torch=SimpleNamespace(any=np.any,nonzero=lambda x,**kw:np.argwhere(x).view(Tensor),
        linalg=SimpleNamespace(norm=lambda x,dim,keepdim:np.linalg.norm(x,axis=dim,keepdims=keepdim).view(Tensor)))
    scope={'torch':torch,'cycle_completion_mask':cycle_completion_mask}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),scope)
    cfg=FreeFlyerConfig(episode_length_steps=3,continuous_inspection=True)
    position=tensor([[15.,0,0]]);plans=[]
    env=SimpleNamespace(mission_cfg=cfg,common_step_counter=1,_last_refresh_step=-1,episode_length_buf=tensor([1]),
        _unique_covered=tensor([[False]*4]),_covered=tensor([[True]*4]),_cycle_id=tensor([1]),
        _relative_state=lambda:(position,None,None,None),_plan_navigation_goals=lambda ids,radial:plans.append(radial.copy()))
    progress=SimpleNamespace(covered=env._covered,coverage_fraction=tensor([1.]),abort_requested=tensor([False]))
    ev=SimpleNamespace(terminated=tensor([False]))
    env._evaluate_mission_step=lambda *a:(None,None,None,progress,ev)
    env._build_step_telemetry=lambda **kw:{'reward':tensor([40.])}
    refresh=scope['_refresh_step_state'];refresh(env)
    assert env._last_telemetry['cycle_id'][0]==1 and env._cycle_id[0]==2
    assert env._last_telemetry['cycle_completed'][0] and env._last_telemetry['reward'][0]==40
    assert not env._covered.any() and env._unique_covered.all() and len(plans)==1
    np.testing.assert_array_equal(position,[[15,0,0]])
    refresh(env);assert len(plans)==1
    for step in [2,3]:
        env.common_step_counter=step;env.episode_length_buf=tensor([step]);progress.coverage_fraction=tensor([0.]);refresh(env)
        assert bool(env._cached_time_out[0])==(step==3)


def test_environment_initialization_preserves_integer_steps_without_seconds_round_trip():
    source=Path(__file__).resolve().parents[1]/'autonomous/simulator/isaac_environment.py'
    cls=next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(n,ast.ClassDef) and n.name=='IsaacInspectionEnv')
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    assignment=next(n for n in init.body if isinstance(n,ast.Assign) and
                    any(isinstance(t,ast.Attribute) and t.attr=='mission_cfg' for t in n.targets))
    # 43 * .1 / .1 evaluates below 43. The old int(seconds / dt) lost a step.
    for steps in (1,43,81,6001,12001):
        cfg=SimpleNamespace(mission=FreeFlyerConfig(episode_length_steps=steps),episode_length_s=steps*.1)
        env=SimpleNamespace(step_dt=.1)
        exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(source),'exec'),
             {'self':env,'cfg':cfg,'replace':replace})
        assert env.mission_cfg.episode_length_steps==steps
