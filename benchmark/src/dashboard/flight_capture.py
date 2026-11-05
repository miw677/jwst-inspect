"""Bridge approved dashboard flight settings to the existing Group 3 CLI."""
import getpass,io,json,math,os,re,secrets,subprocess,threading,uuid,zipfile
from .lighting_probe import validate_request
from pathlib import Path
from .config import ROOT,digest
from .setup_catalog import load_setup

LAUNCHER = '''import argparse,getpass,hashlib,json,os,subprocess,sys,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',action='store_true');p.add_argument('--submit',action='store_true');p.add_argument('--status');p.add_argument('--managed',action='store_true');a=p.parse_args()
b=Path(__file__).resolve().parent;d=json.loads((b/'flight.json').read_text())
repo=Path(os.environ.get('G2_REPO',str(Path.home()/'jwst_inspect')))
for relative,expected in d['code_pins'].items():
 if hashlib.sha256((repo/relative).read_bytes()).hexdigest()!=expected:raise SystemExit('Flight source differs from export: '+relative)
root=Path('/data/scratch')/getpass.getuser()/'benchmark/scene_check'/d['experiment']/d['output_name']
runtime=b/'flight-runtime'
if not runtime.exists():
 shutil.copytree(repo/d['package'],runtime,ignore=shutil.ignore_patterns('__pycache__','.git'))
 shutil.copyfile(repo/'benchmark/src/generation/flight/group2_capture.py',runtime/'interface/group2/group2_capture.py')
 shutil.copyfile(repo/'benchmark/src/generation/flight/g2_capture_controls.py',runtime/'interface/group2/g2_capture_controls.py')
 shutil.copyfile(repo/'benchmark/src/generation/factory/frozen_raster.py',runtime/'interface/group2/g2_frozen_raster.py')
 (runtime/'g2_capture_settings.json').write_text(json.dumps(d['controls'],indent=2))
 snapshot={str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 (b/'runtime-pins.json').write_text(json.dumps(snapshot,indent=2))
for relative,expected in json.loads((b/'runtime-pins.json').read_text()).items():
 if hashlib.sha256((runtime/relative).read_bytes()).hexdigest()!=expected:raise SystemExit('Flight snapshot changed: '+relative)
args=[d['python'],'-u','-B','-m','launchers.run_cli','--local','--output',str(root)]
if a.status:args+=['--status',a.status]
else:
 args+=d['argv']
 if d.get('saved_config'):
  (b/'g3-config.json').write_text(json.dumps(d['saved_config'],indent=2));args+=['--config',str(b/'g3-config.json')]
 args+=['--dry-run'] if a.plan else ['--wait'] if a.submit else []
 if not(a.plan or a.submit):raise SystemExit('Use --plan, --submit or --status RUN_ID')
if a.submit:
 lock=b/'submitted.json'
 try:
  with lock.open('x') as f:json.dump({'output':str(root),'state':'submitted_or_unknown'},f)
 except FileExistsError:raise SystemExit('This package was already submitted; inspect its output and task ID before submitting again')
print('Flight output: '+str(root),flush=True)
result=subprocess.run(args,cwd=runtime)
if a.managed:(b/'exit.json').write_text(json.dumps({'returncode':result.returncode,'output':str(root)}))
raise SystemExit(result.returncode)
'''

def prepare(data,config):
    if not isinstance(data,dict):raise ValueError('Expected flight settings')
    if data.get('camera_distance_m') is not None:raise ValueError('Camera distance applies to randomized views only')
    if data.get('camera_framing') not in (None,'template'):raise ValueError('Camera framing applies to randomized views only')
    source=data.get('viewpoint_source')
    if source not in {'new_flight','existing_flight'}:raise ValueError('Choose a CLI flight source')
    if not {'rt','pt'}<=set(data.get('renderers',[])) or set(data['renderers'])-{'rt','pt','raster'}:raise ValueError('Choose matched RT/PT with optional Raster')
    controls=validate_request({'resolution':data.get('resolution'),'lighting':data.get('lighting_condition'),'fills':data.get('directional_fill_multipliers') or {},'exposure_ev':data.get('exposure_offset_ev'),'pose':0},config['dataset_capture'])
    controls.update(renderers=data['renderers'],raster_python=config['dataset_capture']['raster_python'],raster_arm=str(Path('/data/shared/assets/digital_twin/rasterized_arm/current').resolve()))
    resolution=data.get('resolution')
    if not isinstance(resolution,list) or len(resolution)!=2 or any(type(x)is not int or x<1080 for x in resolution) or resolution[0]*resolution[1]>config['dataset_capture']['max_pixels']:raise ValueError('Choose a supported capture resolution')
    cadence=data.get('capture_interval_steps');steps=data.get('episode_steps');seed=data.get('seed')
    if cadence not in (1,10,50,100) or type(cadence)is not int:raise ValueError('Group 3 capture cadence must be 1, 10, 50 or 100 steps')
    if type(steps)is not int or not cadence<=steps<=config['flight_capture']['max_steps']:raise ValueError('Flight duration is outside the configured step limit')
    if type(seed)is not int or not 0<=seed<=4294967295:raise ValueError('Invalid seed')
    setup=load_setup(config);saved=None
    if source=='existing_flight':
        flight=next((f for f in setup['flights'] if f['id']==(data.get('flight_record')or{}).get('id')),None)
        if not flight:raise ValueError('Choose an enrolled saved flight')
        if digest(flight['manifest'])!=data['flight_record'].get('manifest_sha256'):raise ValueError('Flight manifest changed')
        saved=json.loads(Path(flight['manifest']).read_text())['config'];policy=saved['controller']
    else:policy=data.get('policy')
    if policy not in {'scripted','ppo','bc'}:raise ValueError('Choose an available policy')
    argv=['--controller',policy,'--scene','jwst','--mode','webrtc','--episodes','1','--max-steps',str(steps),'--seed',str(seed),'--capture','--capture-archive','--group2-option','B','--no-u2-handoff','--group2-capture-every',str(cadence),'--group2-resolution',*map(str,resolution)]
    if source=='new_flight' and policy!='scripted':
        checkpoint=data.get('policy_checkpoint','')
        if not isinstance(checkpoint,str) or not checkpoint.startswith('/'):raise ValueError('Provide an absolute workstation policy checkpoint path for BC/PPO')
        argv+=['--checkpoint',checkpoint]
    if source=='new_flight':
        playbook=next((p for p in setup['playbooks'] if p['id']==(data.get('playbook')or{}).get('id')),None)
        if not playbook:raise ValueError('Choose an enrolled camera playbook')
        argv+=['--set','inspection_mode='+json.dumps(playbook['inspection_mode'])]
        if playbook['inspection_mode']=='segment_total_nbv':
            regions=data.get('component_regions')
            if not isinstance(regions,list) or not regions or set(regions)-{r['id'] for r in setup['regions']}:raise ValueError('Invalid inspection regions')
            argv+=['--set','segment_regions='+json.dumps(regions)]
    timing=dict(config['flight_capture']['timing']);captures=math.ceil(steps/cadence)
    timing.setdefault('cold_start_seconds',180)
    timing.setdefault('scheduler_reserve_seconds',120)
    minutes=math.ceil(((max(timing['startup_seconds'],timing['cold_start_seconds'])+captures*timing['seconds_per_capture']*max(1,math.prod(resolution)/timing['reference_pixels'])+steps*timing['simulation_dt_s'])*timing['headroom']+timing['scheduler_reserve_seconds'])/60)
    argv+=['--gpu-time-limit',str(minutes)]
    package=ROOT.parent/config['flight_capture']['package']
    pins={str(p.relative_to(ROOT.parent)):digest(p) for p in sorted(package.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts}
    for p in [*(ROOT/'src/generation/flight').glob('*.py'), ROOT/'src/generation/factory/frozen_raster.py']:pins[str(p.relative_to(ROOT.parent))]=digest(p)
    return {'experiment':re.sub('[^a-z0-9]+','-',str(data.get('name')or'flight-capture').lower()).strip('-')[:80]or'flight-capture','output_name':'flight_'+uuid.uuid4().hex,
            'controls':controls,'package':config['flight_capture']['package'],'python':config['flight_capture']['python'],'argv':argv,'saved_config':saved,'code_pins':pins,'source':source,'scope':'A new simulated flight; saved settings do not replay historical poses','requested_captures':captures,'time_limit_minutes':minutes,'timing_basis':timing}

def files(data,config):
    prepared=prepare(data,config)
    return {'flight.json':json.dumps(prepared,indent=2),'settings.json':json.dumps(data,indent=2),'submit.py':LAUNCHER,
      'README.txt':'Run on the workstation from your personal checkout: python3 submit.py --plan, then python3 submit.py --submit. Group 3 CLI owns Slurm sizing, submission, capture and session cleanup. Use python3 submit.py --status RUN_ID with the printed ID. G2_REPO overrides $HOME/jwst_inspect. Keep the console/task log; this export refuses repeat submission. Reusing saved settings starts a new flight, not an exact replay of historical poses. Group 2 owns the capture adapter in a pinned copy of the flight runtime. RT/PT and optional held Raster use the selected lighting. Source exposure is preserved. Raster HDR and completion receipts are linked from each frame record; backend semantic IDs are not family GT. Outputs are under your scratch benchmark/scene_check experiment folder. No split or acceptance is assigned.'}

def export(data,config):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED)as z:
        for name,content in files(data,config).items():z.writestr(name,content)
    return buffer.getvalue()

class FlightCapture:
    def __init__(self,config,enabled=False):
        self.config=config;self.enabled=enabled;self.token=secrets.token_urlsafe(32);self.lock=threading.Lock();self.processes={}
        self.root=Path(config['flight_capture']['tracking_root'].format(username=getpass.getuser()));self.current=None
        if enabled:
            self.root.mkdir(parents=True,exist_ok=True)
            if (self.root/'current.json').exists():self.current=json.loads((self.root/'current.json').read_text())
    def public(self):return {'enabled':self.enabled,'token':self.token if self.enabled else None,'renderers':['rt','pt','raster'],'max_steps':self.config['flight_capture']['max_steps']}
    def submit(self,data):
        if not self.enabled:raise ValueError('Flight submission is not enabled')
        with self.lock:
            if self.current and self.status()['state'] not in {'completed','failed','partial','stopped_early'}:raise ValueError('A flight is already active; inspect its task before another submission')
            content=files(data,self.config);identity=uuid.uuid4().hex;root=self.root/identity;root.mkdir()
            for name,value in content.items():(root/name).write_text(value)
            with (root/'preflight.log').open('w') as log:
                check=subprocess.run([self.config['flight_capture']['python'],'-u',str(root/'submit.py'),'--plan'],stdout=log,stderr=subprocess.STDOUT)
            if check.returncode:raise ValueError('Group 3 preflight refused the flight: '+(root/'preflight.log').read_text(errors='replace')[-1500:])
            with (root/'flight.log').open('w') as log:
                process=subprocess.Popen([self.config['flight_capture']['python'],'-u',str(root/'submit.py'),'--submit','--managed'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.processes[identity]=process
            self.current={'id':identity,'directory':str(root),'pid':process.pid}
            (self.root/'current.json').write_text(json.dumps(self.current));return self.status()
    def status(self):
        if not self.current:return {'state':'idle'}
        root=Path(self.current['directory']);prepared=json.loads((root/'flight.json').read_text())
        output=Path('/data/scratch')/getpass.getuser()/'benchmark/scene_check'/prepared['experiment']/prepared['output_name']
        from .flight_validation import population
        checked=population(output,prepared)
        state='running'
        try:os.kill(self.current['pid'],0)
        except ProcessLookupError:state='unknown'
        if (root/'exit.json').exists():
            exit_record=json.loads((root/'exit.json').read_text())
            if exit_record.get('returncode')!=0:state='failed'
            elif checked['complete']:state='completed'
            elif exit_record.get('termination_reason') in ('user_cancelled','early_stop'):state='stopped_early'
            elif checked['errors']:state='failed'
            else:state='partial'
        return {'kind':'flight','id':self.current['id'],'job_id':'Group 3 CLI','state':state,'output':str(output),
                'progress':{'rendered':checked['valid'],'recorded':checked['records'],'target':checked['target']},
                'validation_errors':checked['errors'],'log_tail':(root/'flight.log').read_text(errors='replace')[-5000:],
                'result':{'frames':checked['valid'],'dataset':str(output/'group2/optionB/auto_capture')}}
