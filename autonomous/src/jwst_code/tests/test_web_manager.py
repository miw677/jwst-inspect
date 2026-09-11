"""No jobs are submitted: exercise the real manager against a recorded CLI double."""
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import threading
import urllib.request
import urllib.error

import pytest

from autonomous.evaluation.recorder import atomic_json
from interface_web.run_manager import RunManager
from interface_web.api import make_server
from interface_web.schemas import defaults
from interface_group2.group2_storage import Group2Storage


@pytest.fixture
def manager(tmp_path,monkeypatch):
    monkeypatch.setenv('JWST_STREAM_PUBLIC_IP','127.0.0.1')
    calls=[]
    def execute(argv,**kwargs):
        calls.append((argv,kwargs))
        if argv[0]=='sbatch':return SimpleNamespace(stdout=str(700+sum(c[0][0]=='sbatch' for c in calls)))
        if argv[0]=='sacct':return SimpleNamespace(stdout=argv[argv.index('-j')+1]+'|COMPLETED|\n')
        return SimpleNamespace(stdout='')
    m=RunManager(tmp_path,execute=execute)
    monkeypatch.setattr(m,'capabilities',lambda:{'can_launch':True,'stream_client':True})
    m.calls=calls
    return m


def start(manager,**options):
    cfg=defaults();cfg['capture']['enabled']=False;cfg.update(options)
    return manager.start(cfg)


def test_single_scene_uses_existing_launcher_and_managed_storage(manager):
    item=start(manager)
    calls=[c for c in manager.calls if c[0][0]=='sbatch'];assert len(calls)==1
    a=calls[0][1]['env']
    assert a['GROUP2_STORAGE_ROOT']==str(manager.root/item['id']/'group2_capture')
    assert a['GROUP2_RETENTION_ROOT']==str(manager.root)
    assert a['SCENE_SOURCE']=='group1'
    assert json.loads(Path(a['RUN_CONFIG']).read_text())['scene']=='group1'
    with pytest.raises(ValueError,match='current run'):start(manager)
    run_id=item['id'];manager.control(run_id,'pause')
    assert all(json.loads((manager.root/run_id/c['scene']/'control.json').read_text())['command']=='pause' for c in item['children'])
    manager.control(run_id,'stop')
    cancellations=[c[0] for c in manager.calls if c[0][0]=='scancel']
    assert all('--state=PENDING' in c for c in cancellations)
    manager.poll()
    assert all(c['state']=='interrupted' for c in manager.get(run_id)['children'])


def test_nbv_values_are_saved_in_the_worker_run_config(manager):
    values={'coverage_half_angle_deg':55,'nbv_travel_weight':.075,'nbv_goal_tolerance_deg':3.5}
    item=start(manager,mission=values)
    call=next(c for c in manager.calls if c[0][0]=='sbatch')
    saved=json.loads(Path(call[1]['env']['RUN_CONFIG']).read_text())
    assert {key:saved['mission'][key] for key in values}==values
    assert {key:manager.get(item['id'])['config']['mission'][key] for key in values}==values


def test_restart_reads_old_comparison_without_submitting_another_scene(manager):
    item=start(manager,scene='simple')
    saved=manager.root/item['id']/'comparison.json'
    item['config'].update(scene='both',parallel=False)
    item['children'].append({'id':item['id']+'_group1','scene':'group1','state':'waiting','job_id':None})
    atomic_json(saved,item)
    replacement=RunManager(manager.root,execute=manager.execute)
    replacement.capabilities=manager.capabilities
    replacement.poll()
    assert [c['state'] for c in replacement.get(item['id'])['children']]==['interrupted','waiting']
    assert sum(c[0][0]=='sbatch' for c in manager.calls)==1


def test_removed_combined_scene_is_rejected_before_submission(manager):
    with pytest.raises(ValueError,match='Choose one scene'):
        manager.start({'scene':'both','stream':False})
    assert not manager.calls and not manager.list()


@pytest.mark.parametrize('scene',['simple','group1'])
def test_headless_scene_selection_submits_exact_step_configs_without_capture(manager,scene):
    item=manager.start({'scene':scene,'stream':False,'episode_length_steps':17})
    calls=[c for c in manager.calls if c[0][0]=='sbatch']
    assert len(calls)==1
    assert {c['scene'] for c in item['children']}=={scene}
    assert all(c['state']=='queued' for c in item['children'])
    for argv,kwargs in calls:
        assert argv[-1].endswith('run_batch.sbatch') and '--partition=batch' in argv
        assert '--time=60' in argv
        config=json.loads(Path(kwargs['env']['RUN_CONFIG']).read_text())
        assert config['episode_length_steps']==17 and 'duration_minutes' not in config
        assert config['capture']['enabled'] is False and config['display_speed']==4


def test_cpu_api_submits_clean_gpu_environment_and_reads_job_selected_ports(manager, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', 'cpu_api')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'cpu')
    monkeypatch.setenv('SBATCH_GRES', 'none')
    item = start(manager, scene='simple')
    argv, kwargs = next(c for c in manager.calls if c[0][0] == 'sbatch')
    assert argv[-2].endswith('run_dashboard.sh') and argv[-1] == '--stream-worker'
    assert '--partition=interactive' in argv
    assert not any(k.startswith(('SLURM_', 'SBATCH_', 'SRUN_')) for k in kwargs['env'])
    child = item['children'][0]
    record = {'run_id': child['id'], 'job_id': child['job_id'], 'signal_port': 49108, 'media_port': 48006}
    atomic_json(manager.root/item['id']/'simple/stream.json', record)
    resumed = RunManager(manager.root, execute=manager.execute).get(item['id'])['children'][0]
    assert (resumed['signal_port'], resumed['media_port']) == (49108, 48006)
    record['job_id'] = 'another_job'
    atomic_json(manager.root/item['id']/'simple/stream.json', record)
    assert manager.get(item['id'])['children'][0]['signal_port'] == child['signal_port']


def test_stop_running_worker_is_cooperative_even_when_scheduler_cache_is_queued(manager):
    item=start(manager,scene='simple');folder=manager.root/item['id']/'simple'
    atomic_json(folder/'status.json',{'state':'running','saved_rows':4,'latest':None,'summaries':[]})
    manager.control(item['id'],'stop')
    assert not any(c[0][0]=='scancel' for c in manager.calls)
    assert json.loads((folder/'control.json').read_text())['command']=='stop'


def test_submission_timeout_blocks_blind_duplicate_start(manager):
    def failure(*a,**kw):raise subprocess.TimeoutExpired('sbatch',20)
    manager.execute=failure
    with pytest.raises(subprocess.TimeoutExpired):start(manager)
    assert manager.list()[0]['children'][0]['state']=='submission_unknown'
    with pytest.raises(ValueError,match='current run'):start(manager)


def test_scheduler_clamp_warning_and_pending_cancellation_are_preserved(manager):
    def execute(argv, **kwargs):
        if argv[0] == 'sbatch':
            return SimpleNamespace(stdout='801', stderr='slice request clamped to 4 slices')
        if argv[0] == 'sacct':
            return SimpleNamespace(stdout='801|CANCELLED by 1019|\n')
        return SimpleNamespace(stdout='')
    manager.execute = execute
    item = start(manager, scene='simple')
    assert 'clamped' in item['children'][0]['submission_warning']
    manager.control(item['id'], 'stop')
    manager.poll()
    child = manager.get(item['id'])['children'][0]
    assert child['state'] == child['status']['state'] == 'cancelled'
    assert child['status']['saved_rows'] == 0
    assert child['slurm_state'] == 'CANCELLED'


@pytest.mark.parametrize('state', ['DEADLINE', 'REVOKED'])
def test_terminal_scheduler_states_release_the_comparison(manager, state):
    scheduler = manager.execute
    def execute(argv, **kwargs):
        if argv[0] == 'sacct':
            job_id = argv[argv.index('-j') + 1]
            return SimpleNamespace(stdout=f'{job_id}|{state}|\n')
        return scheduler(argv, **kwargs)
    manager.execute = execute
    item = start(manager, scene='simple')
    manager.poll()
    child = manager.get(item['id'])['children'][0]
    assert child['slurm_state'] == state
    assert child['state'] == child['status']['state'] == 'interrupted'
    # The ended worker must no longer block the next comparison.
    assert start(manager, scene='simple')['id'] != item['id']


def test_incremental_reader_waits_for_complete_line_and_rejects_other_scene(manager):
    item=start(manager,scene='simple');p=manager.root/item['id']/'simple/telemetry.jsonl'
    p.write_bytes(b'{"step":1}\n{"step":2')
    first=manager.telemetry(item['id'],'simple');assert first['rows']==[{'step':1}]
    with p.open('ab') as f:f.write(b'}\n')
    assert manager.telemetry(item['id'],'simple',first['cursor'])['rows']==[{'step':2}]
    with pytest.raises(ValueError):manager.telemetry(item['id'],'group1')
    with pytest.raises(ValueError):manager.get('../elsewhere')


def add_pair(storage,step):
    p=storage.prepare_frame();(p/'a.png').write_bytes(b'RT'+bytes([step%255]));(p/'b.png').write_bytes(b'PT'+bytes([step%255]))
    return storage.commit_pair({
        'episode_id':storage.episode['episode_id'],'seed':1,'control_step':step,
        'dt_s':.1,'sim_time_s':step*.1,'state_source':'truth','coordinate_frame':'target',
        'units':'m-rad-s','quaternion_order':'xyzw','freeze_check':'passed',
        'camera_pose_source':'physx_world_pose_with_fixed_camera_extrinsics',
        'true_state':{'position_m':[35,0,0],'quaternion_xyzw':[0,0,0,1],
                      'linear_velocity_mps':[0,0,0],'angular_velocity_radps':[0,0,0]}},
        realtime_rgb=p/'a.png',pathtraced_rgb=p/'b.png')


def test_cadence_retention_and_last_pair_survive_shutdown(manager):
    item=start(manager,scene='group1');identity=item['id'];folder=manager.root/identity/'group1'
    atomic_json(folder/'manifest.json',{'runtime':{'group2_capture':{'output':'F:\\run\\capture_A'}}})
    root=manager.root/'images/group1'
    for cadence,keep,episodes in [(1,1,3),(50,2,4),(100,5,6)]:
        storage=Group2Storage(root,cadence_steps=cadence,keep_episodes=keep)
        try:
            for ep in range(1,episodes+1):
                storage.begin_episode(episode=ep,seed=1,run_id='capture_A')
                add_pair(storage,0);add_pair(storage,cadence);storage.end_episode()
            assert len(list((root/f'cadence_{cadence}').glob('episode_*')))==keep
        finally:storage.close()
    inventory=manager.archives(identity)['episodes'];assert len(inventory)==8
    assert all(e['pairs']==2 for e in inventory)
    pair=manager.latest_pair(identity)
    assert pair['record']['episode_id']==6 and pair['record']['control_step']==100
    assert pair['rgb_bytes']['realtime_rgb']==b'RT'+bytes([100])
    # Capture-only mode preserves existing archives and never creates a new set.
    storage=Group2Storage(root,cadence_steps=10,archive_enabled=False,keep_episodes=1)
    storage.begin_episode(episode=7,seed=1,run_id='capture_A');add_pair(storage,0)
    assert manager.latest_pair(identity)['record']['episode_id']==7
    storage.close();assert not (root/'cadence_10').exists()


def test_http_security_static_assets_downloads_and_pinned_image_pair(manager):
    item=start(manager,scene='group1');identity=item['id'];folder=manager.root/identity/'group1'
    atomic_json(folder/'manifest.json',{'runtime':{'group2_capture':{'output':'capture_HTTP'}}})
    (folder/'telemetry.csv').write_text('step,reward\n1,10\n')
    storage=Group2Storage(manager.root/identity/'group2_capture',retention_root=manager.root,cadence_steps=10)
    storage.begin_episode(episode=1,seed=1,run_id='capture_HTTP');add_pair(storage,0)
    server=make_server(manager,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url='http://127.0.0.1:'+str(server.server_port)
    def get(path):return urllib.request.urlopen(url+path,timeout=3)
    try:
        config=json.load(get('/api/config'));assert config['token']
        page=get('/');assert 'script-src \'self\'' in page.headers['Content-Security-Policy']
        assert b'JWST AUTONOMOUS' in page.read()
        assert 'javascript' in get('/app.js').headers['Content-Type']
        pair=json.load(get(f'/api/runs/{identity}/images'));add_pair(storage,10)
        assert get(pair['rt']).read()==b'RT\x00' and get(pair['pt']).read()==b'PT\x00'
        download=get(f'/api/runs/{identity}/download?scene=group1&file=telemetry.csv');assert b'1,10' in download.read()
        with pytest.raises(urllib.error.HTTPError) as error:get('/../schemas.py')
        assert error.value.code==404
        body=json.dumps({'command':'pause'}).encode();route=url+f'/api/runs/{identity}/control'
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(urllib.request.Request(route,data=body))
        assert error.value.code==403
        request=urllib.request.Request(route,data=body,headers={'X-JWST-Token':config['token'],'Origin':'https://evil.example'})
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==403
        request=urllib.request.Request(route,data=body,headers={'X-JWST-Token':config['token']})
        assert urllib.request.urlopen(request).status==200
    finally:
        server.shutdown();server.server_close();thread.join(2);storage.close()
