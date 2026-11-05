"""Opt-in, single-view scheduler boundary. Dataset/training execution stays disabled."""
import copy
import getpass
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import subprocess
import threading
import uuid
from .config import ROOT, digest


def command(args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def validate_request(data, config):
    if not isinstance(data,dict):raise ValueError('Expected a JSON settings object')
    if set(data) - {'resolution', 'lighting', 'fills', 'pose', 'experiment', 'exposure_ev'}:
        raise ValueError('Unknown probe setting')
    resolution=data.get('resolution')
    if not isinstance(resolution,list) or len(resolution)!=2 or any(type(v) is not int or v<1080 or v>3840 for v in resolution):
        raise ValueError('Resolution requires two integer dimensions, 1080–3840 pixels')
    if math.prod(resolution)>config['max_pixels']:
        raise ValueError('This resolution exceeds the measured probe envelope; choose inspector-native resolution or smaller')
    if data.get('lighting') not in {'recorded','sun_only_candidate','fixed_fill_candidate'}:
        raise ValueError('Unknown lighting setup')
    if type(data.get('pose')) is not int or data['pose'] not in config['poses']:
        raise ValueError('Select an enrolled reference pose')
    if data.get('exposure_ev') is not None:
        raise ValueError('Lighting probes currently require source exposure; select Keep source exposure')
    fills=data.get('fills') or {}
    if not isinstance(fills,dict):raise ValueError('Fill controls must be a JSON object')
    directions={'positive_x','negative_x','positive_y','negative_y','positive_z','negative_z'}
    if data['lighting']=='fixed_fill_candidate' and set(fills)!=directions:
        raise ValueError('All six directional fill values are required')
    if any(k not in directions or type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=2 for k,v in fills.items()):
        raise ValueError('Fill multipliers must be finite numbers between 0 and 2')
    return {'resolution':resolution,'lighting':data['lighting'],'fills':fills,'pose':data['pose'],
            'experiment':re.sub(r'[^a-z0-9]+','-',str(data.get('experiment') or 'lighting-probe').lower()).strip('-')[:80] or 'new-experiment'}


class LightingProbe:
    def __init__(self, config, enabled=False):
        self.config=config
        self.enabled=enabled
        self.token=secrets.token_urlsafe(32)
        self.lock=threading.Lock()
        self.root=Path(config['output_root'].format(username=getpass.getuser()))
        self.current=None
        if enabled:
            self.root.mkdir(parents=True,exist_ok=True)
            if (self.root/'current.json').is_file():
                self.current=json.loads((self.root/'current.json').read_text())

    def public(self):
        return {'enabled':self.enabled,'token':self.token if self.enabled else None,
                'poses':[{'id':i,'label':'Preview angle '+str(self.config['poses'].index(i)+1)} for i in self.config['poses']],
                'scope':'One fixed reference pose from the held-triplet development run, using the chosen resolution and lighting. No flight, randomization, dataset capture or model evaluation.',
                'max_pixels':self.config['max_pixels']}

    def validate(self,data):
        return validate_request(data,self.config)

    def submit(self,data, dependency=None):
        if not self.enabled:raise PermissionError('Lighting probe execution is not enabled')
        request=self.validate(data)
        if dependency is not None and not str(dependency).isdigit():raise ValueError('Invalid scheduler dependency')
        with self.lock:
            if self.current and self.status()['state'] not in {'completed','failed','cancelled'}:
                raise ValueError('A rendering job is already queued or running')
            for item in self.config['pins']:
                if digest(item['path'])!=item['sha256']:raise ValueError('Probe reference pin changed: '+item['path'])
            identity=uuid.uuid4().hex
            run=self.root.parent/request['experiment']/(self.config.get('run_prefix','lighting_probe')+'_'+identity)
            if not run.resolve().is_relative_to(self.root.parent.resolve()):raise ValueError('Probe output escapes scratch experiment root')
            run.mkdir(parents=True)
            request.update(reference_root=self.config['reference_root'],id=identity,source_pins=self.config['pins'],worker_inputs=self.config.get('worker_inputs',{}))
            (run/'request.json').write_text(json.dumps(request,indent=2))
            plan=copy.deepcopy(self.config['resource_plan'])
            (run/'plan.json').write_text(json.dumps(plan,indent=2))
            # Pin the exact executing source. Queued jobs refuse changed code.
            sources={str(p):digest(p) for p in [ROOT/'src/dashboard/probe_worker.py',ROOT/'src/dashboard/probe_lighting.py',ROOT/'tests/launch_factory_triplets.py',ROOT/'tests/run_factory_triplets.py',ROOT/'tests/inspect_factory_triplets.py',ROOT/'src/generation/generate_dataset.py',ROOT/'src/dashboard/capture_worker.py',ROOT/'src/dashboard/dataset_native.py',*sorted((ROOT/'src/generation').rglob('*.py')),*sorted((ROOT/'src/dashboard').glob('*.py'))]}
            (run/'source_pins.json').write_text(json.dumps(sources,indent=2))
            import shutil
            for source in sources:
                target=run/'source'/Path(source).relative_to(ROOT.parent)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            worker=ROOT/self.config.get('worker','src/dashboard/probe_worker.py')
            script=run/'job.sh'
            import shlex
            script.write_text('#!/bin/bash\nset -euo pipefail\nexport DT_CONTAINER_FATAL_RETRIES=0\nexport TRIPLET_PREVIEW_COUNT=0\nexec '+shlex.join([self.config['host_python'],str(worker),'--run',str(run),'--raster-python',self.config['raster_python']])+'\n')
            comment=command(['jwst-gpu-plan','comment',str(run/'plan.json')])
            dependency_args=['--dependency=afterok:'+str(dependency),'--kill-on-invalid-dep=yes'] if dependency else []
            job=command(['sbatch',*dependency_args,'--parsable','--partition=batch','--gres=shard:user:'+str(plan['gres_shards']),
                '--cpus-per-task='+str(self.config['cpus']),'--mem='+self.config['host_memory'],'--time='+self.config['time_limit'],
                '--job-name='+self.config.get('job_name','g2-lighting-probe'),'--comment='+comment,'--output='+str(run/'job.log'),'--chdir='+str(ROOT.parent),str(script)])
            job=job.split(';')[0]
            if not job.isdigit():raise ValueError('Scheduler did not return a job ID')
            self.current={'id':identity,'job_id':job,'directory':str(run)}
            (run/'job.json').write_text(json.dumps(self.current))
            (self.root/'current.json').write_text(json.dumps(self.current))
            return self.status()

    def status(self):
        if not self.current:return {'state':'idle'}
        result=dict(self.current);run=Path(result.pop('directory'))
        log=(run/'job.log').read_text(errors='replace')[-3500:] if (run/'job.log').is_file() else ''
        if (run/'result.json').is_file():
            result.update(state='completed',result=json.loads((run/'result.json').read_text()))
        else:
            state=command(['squeue','-h','-j',result['job_id'],'-o','%T'])
            if not state:
                state=command(['sacct','-n','-X','-j',result['job_id'],'--format=State','--parsable2']).splitlines()
                state=state[0].strip() if state else 'UNKNOWN'
            result['scheduler_state']=state
            result['state']='running' if state in {'RUNNING','COMPLETING'} else 'queued' if state in {'PENDING','CONFIGURING','SUSPENDED'} else 'cancelled' if state.startswith('CANCELLED') else 'failed' if any(state.startswith(value) for value in ('FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','COMPLETED','DEADLINE')) else 'queued'
        result['log_tail']=log
        result['output']=str(run)
        return result

    def image(self,identity,slot):
        if not self.current or identity!=self.current['id'] or slot not in {'raster','rt','pt'}:
            raise ValueError('Unknown probe image')
        run=Path(self.current['directory'])
        result=json.loads((run/'result.json').read_text())
        path=run/result['images'][slot]['path']
        if not path.resolve().is_relative_to(run.resolve()) or digest(path)!=result['images'][slot]['sha256']:
            raise ValueError('Probe image pin mismatch')
        return path.read_bytes()
