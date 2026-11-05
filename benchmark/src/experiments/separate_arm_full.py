"""Prepare a complete separate arm from qualified measurements and retained phase costs."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

from full_flight_launch import digest, load, write, refusal
from separate_arm_ladder import assess
from separate_arm_capture import build as build_capture, runtime_bindings


def storage_measurement(selected, retained, horizon):
    """Size output storage from real retained byte counts without decoding buffers."""
    points=[]
    for attempt in (selected,retained):
        native=attempt/'run/native'
        arm=load(native/'arm-result.json')
        count=arm['decisions']
        if count<=0:
            raise ValueError('Storage sizing requires retained native decisions')
        sizes={str(path.relative_to(native)):path.stat().st_size for path in native.rglob('*') if path.is_file()}
        points.append({'attempt':str(attempt),'decisions':count,'files':sizes,'bytes':sum(sizes.values()),
                       'receipt':{'path':str(native/'arm-result.json'),'sha256':digest(native/'arm-result.json')}})
    margin=float(os.environ.get('G2_FULL_STORAGE_HEADROOM','0.50'))
    if not math.isfinite(margin) or margin<=0:
        raise ValueError('Full storage headroom must be finite and positive')
    required=math.ceil(max(point['bytes']/point['decisions'] for point in points)*horizon*(1+margin))
    return {'schema':'g2_full_storage_v1','points':points,'horizon':horizon,'headroom_fraction':margin,
            'required_free_bytes':required,'reservation':False}


def check_storage(attempt, requirement):
    """Refuse insufficient current filesystem space without reserving shared capacity."""
    free=shutil.disk_usage(attempt).free
    needed=requirement['required_free_bytes']
    print(f'Full storage check available_bytes={free} required_bytes={needed} passed={free>=needed} reservation={False}',flush=True)
    if free<needed:
        raise ValueError('Full trajectory storage does not fit; retain the horizon and free capacity')
    return {'available_bytes':free,'required_bytes':needed,'passed':True,'reservation':False}


def prepare(attempts, retained, output, *, rejected=(), monitoring_closure=None, compatibility=()):
    """Retain every mission step and size the scheduler limit from the slowest observed phase."""
    repo=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(repo/'benchmark/src/temporal'))
    from native_temporal import enroll
    from pilot_assets import current_assets
    retained, output=Path(retained).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    ladder=assess(attempts,output/'ladder')
    if not ladder['eligible']:
        raise ValueError(f'Separate arm ladder refused full capture: {output}')
    rejected_refs={}
    for failed in map(Path,rejected):
        if load(failed)['qualified'] is not False:
            raise ValueError('Excluded measurements must carry an explicit failed qualification')
        rejected_refs[str(failed)]=digest(failed)
    selected=Path(ladder['selected'])
    prior=load(selected/'submission.json')
    from full_monitoring_binding import verify
    from bind_native_monitoring import measured
    if not monitoring_closure:
        raise ValueError('Full separate-arm preparation requires completed monitoring closure')
    monitoring=verify(monitoring_closure, attempts, selected)
    bound_runtime=runtime_bindings(repo, prior['environment']['G2_OPERATING_REPO'])
    from full_runtime_localization import active_paths, prepare as localize_runtime
    localization=localize_runtime(repo,prior['environment'],load(selected/'probe-identity.json')['files'])
    bound_runtime.update(localization['files'])
    size=load(selected/'configuration/sizing.json')
    frozen=measured(selected, size, prior['environment'])
    if not frozen or frozen['nvml_policy'] != monitoring['policy']:
        raise ValueError('Full preparation differs from the verified monitoring policy')
    compatibility_refs={}
    for path in map(Path,compatibility):
        report=load(path)
        if not report['compatible_source'] or report['new_native_sources'] != {Path(k).name:v for k,v in size['source_tree'].items()}:
            raise ValueError('Full preparation requires compatible scientific source evidence')
        for name,checksum in report['dependencies'].items():
            if digest(name)!=checksum:
                raise ValueError(f'Compatibility evidence changed: {name}')
        compatibility_refs[str(path)] = digest(path)
    if not compatibility_refs:
        raise ValueError('Full preparation requires an explicit source compatibility receipt')
    result=load(selected/'run/native/arm-result.json')
    role=result['role']
    admission=load(selected/'run/native/admission.json')
    old_admission=load(retained/'run/native/admission.json')
    if any(admission[k]!=old_admission[k] for k in ('protocol','settings','scene','runtime','model_sha256')):
        raise ValueError('Retained phase timings belong to another scientific workload')
    assets=current_assets('/data/shared/assets',['jwst_inspect_scene'])
    if Path(assets['assets']['jwst_inspect_scene']['root'])!=Path(prior['environment']['G2_OPERATING_SCENE']).resolve():
        raise ValueError('Published scene changed after measurement')
    horizon=admission['settings']['max_steps']
    phases={}
    timing_refs={}
    for path in (retained/'run/native'/role/'progress').glob('event_*.json'):
        row=load(path)
        phases.setdefault(row['phase'],[]).append((row['finished_ns']-row['start_ns'])/1e9)
        timing_refs[str(path)]=digest(path)
    quantile=float(os.environ.get('G2_FULL_PHASE_QUANTILE','0.95'))
    headroom=float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not phases or not 0<quantile<=1 or not math.isfinite(headroom) or headroom<=0:
        raise ValueError('Full arm needs measured phases and valid wall headroom')
    phase_summary={k:{'count':len(v),'median_s':statistics.median(v),'quantile_s':sorted(v)[math.ceil(quantile*len(v))-1],'max_s':max(v)} for k,v in phases.items()}
    fresh_cost=max(p['elapsed_s']/p['decisions'] for p in ladder['points'])
    cost=max(fresh_cost,max(p['quantile_s'] for p in phase_summary.values()))
    expected=horizon*cost
    qos=subprocess.check_output(['sacctmgr','show','qos','normal','format=Name,MaxWall','-P'],text=True)
    limit=next(line.split('|')[1] for line in qos.splitlines() if line.startswith('normal|'))
    days,clock=limit.split('-') if '-' in limit else ('0',limit)
    hours,minutes,seconds=map(int,clock.split(':'))
    limit_s=int(days)*86400+hours*3600+minutes*60+seconds
    wall_minutes=math.ceil(expected*(1+headroom)/60)
    if wall_minutes*60>limit_s:
        raise ValueError('Measured healthy arm exceeds normal QoS; no shortened horizon is permitted')
    if refusal(selected.parent):
        raise ValueError('Full arm output parent is not an allowed run root')
    storage=storage_measurement(selected,retained,horizon)
    check_storage(selected.parent,storage)
    root=Path(tempfile.mkdtemp(prefix='full_arm_',dir=selected.parent))
    config=root/'configuration'
    config.mkdir()
    for path in (selected/'configuration').glob('*.json'):
        shutil.copy2(path,config/path.name)
    enrollment=load(selected/'enrollment/enrollment.json')
    enroll(enrollment['identity']['profile']['path'],enrollment['identity']['protocol']['path'],root/'run/native',root/'enrollment',repo/'benchmark/configs/split_registry.json',controls=enrollment['controls'])
    measurement={'schema':'g2_separate_full_sizing_v1','horizon':horizon,'role':role,'phase_summary':phase_summary,'phase_quantile':quantile,
                 'phase_inputs':timing_refs,'rejected_measurements':rejected_refs,'fresh_seconds_per_decision':fresh_cost,'selected_seconds_per_decision':cost,'estimated_native_wall_s':expected,
                 'selected_probe':str(selected),'ladder':{'path':str(output/'ladder/receipt.json'),'sha256':digest(output/'ladder/receipt.json')},
                 'native_elapsed_s':result['native_outcome']['elapsed_s'],
                 'qualification':'Slowest retained phase quantile or fresh prefix cost applied to every declared decision; no phase is removed and no live work is cancelled on the estimate.'}
    write(config/'measurement.json',measurement)
    write(config/'runtime-bindings.json',bound_runtime)
    write(config/'runtime-localization.json',localization)
    write(config/'monitoring-binding.json',monitoring)
    write(config/'compatibility.json',compatibility_refs)
    write(config/'storage.json',storage)
    peak=max(p['peak_mib'] for p in ladder['points'])
    size.update(code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),qualification=True,
                purpose='Complete independently captured enrolled arm; paired and mission acceptance remain separate',
                measurement={'path':str(config/'measurement.json'),'sha256':digest(config/'measurement.json')},
                runtime_bindings={'path':str(config/'runtime-bindings.json'),'sha256':digest(config/'runtime-bindings.json')},
                runtime_localization={'path':str(config/'runtime-localization.json'),'sha256':digest(config/'runtime-localization.json')},
                monitoring_binding={'path':str(config/'monitoring-binding.json'),'sha256':digest(config/'monitoring-binding.json')},
                probe_steps={'value':None,'source':'protocol','evidence':str(selected/'run/native/admission.json')},
                expected_peak_vram_mib={'value':peak,'source':'measured','evidence':str(output/'ladder/receipt.json')},
                expected_elapsed_s={'value':expected,'source':'derived','evidence':str(config/'measurement.json')})
    size['parallelism']=dict(size['parallelism'],independent_arms=1,evidence='One remaining causal trajectory; measured native owner footprint and unchanged CUDA image inference; selected task threads read back in each probe.')
    plan=load(config/'plan.json')
    plan.update(job='Complete separate enrolled arm',independent_units=1,workers=1,
                per_worker_vram_mib={'value':peak,'source':str(output/'ladder/receipt.json')},
                single_worker_profile={'unit_wall_s':{'value':expected,'source':str(config/'measurement.json')},'gpu_util_pct':{'value':next(p['sm_median'] for p in ladder['points'] if p['root']==str(selected)),'source':str(output/'ladder/receipt.json')}},
                expected_wall_s={'value':expected,'source':str(config/'measurement.json')},
                ladder=[{'workers':1,'units_per_hour':3600/expected,'source':str(output/'ladder/receipt.json')+'; one native owner fits the member memory ceiling'}],
                bottleneck='vram',bottleneck_evidence=str(output/'ladder/receipt.json'))
    write(config/'plan.json',plan)
    size['plan']={'path':str(config/'plan.json'),'sha256':digest(config/'plan.json')}
    write(config/'sizing.json',size)
    measured=load(selected/'run/arm-measurement/receipt.json')['activity']
    values=sorted(measured['nvml']['values'])
    probe={'n':len(measured['nvml']['readings']),'n_steady':len(values),'sm_available':bool(values),'sm_median':measured['sm_median'],
           'sm_p95':values[math.ceil(quantile*len(values))-1],'mem_peak_gib':peak/1024,'mem_total_gib':size['slice_budget_mib']*int(size['gres'].rsplit(':',1)[-1])/1024,
           'warmup_s':measured['nvml']['phases'][0]['warmup_s'],'source':str(selected/'run/arm-measurement/receipt.json')}
    write(config/'preflight-probe.json',probe)
    shutil.copy2(output/'ladder/ladder.json',config/'ladder.json')
    command=['jwst-gpu-preflight','record','--workload','render','--out',str(config/'gpu-sizing.json'),'--uuid',size['device_uuid'],'--gres',size['gres'],'--identity','code_sha='+size['code_sha'],'--identity','source_tree_sha256='+digest(config/'sizing.json')]
    for name,value,source,evidence in [('workers',1,'measured',str(output/'ladder/receipt.json')),('frames_per_process',horizon,'protocol',str(selected/'run/native/admission.json')),('resolution',size['resolution']['value'],'protocol',size['resolution']['evidence']),('spp',size['samples_per_pixel']['value'],'protocol',size['samples_per_pixel']['evidence'])]:
        command+=['--set',name+'='+json.dumps(value,separators=(',',':'))+':'+source+':'+evidence]
    subprocess.run(command,check=True)
    command=['jwst-gpu-preflight','verdict','--record',str(config/'gpu-sizing.json'),'--probe',str(config/'preflight-probe.json'),'--ladder',str(config/'ladder.json'),'--bottleneck','memory_bound']
    verdict=subprocess.run(command,text=True,capture_output=True)
    write(config/'preflight-result.json',{'command':command,'returncode':verdict.returncode,'stdout':verdict.stdout,'stderr':verdict.stderr})
    if verdict.returncode or set(load(config/'gpu-sizing.json')['verdict']['failed'])-{'sm_median'}:
        raise ValueError('Full separate-arm preflight refused; preserve evidence and resolve the failed gate')
    comment=subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')],text=True).strip()
    env={k:v.replace(str(selected),str(root)) for k,v in prior['environment'].items()}
    env['G2_OPERATING_HARNESS']=prior['environment']['G2_OPERATING_HARNESS']
    env['G2_OPERATING_REPO']=str(repo)
    env.update(localization['environment'])
    env.update(frozen['nvml_sampler_environment'])
    if env['G2_NATIVE_TASK_THREADS'] != str(load(selected/'run/arm-measurement/receipt.json')['threads']):
        raise ValueError('Full capture task threads differ from the selected measurement')
    template=build_capture(root)
    command=['sbatch','--parsable','--no-requeue','--partition=batch','--ntasks=1','--time='+str(wall_minutes),'--gres='+size['gres'],'--cpus-per-task='+str(size['cpus']['value']),'--mem='+str(size['ram_gib']['value'])+'G','--job-name=g2-healthy-full','--output='+str(root/'notebook.log'),'--comment='+comment,str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    write(root/'submission.json',{'command':command,'environment':env,'commit':size['code_sha'],'expected_wall_s':expected,'scheduler_limit_minutes':wall_minutes,'qos_evidence':qos,'capture_only':True})
    write(config/'watch-measurement.json',{'native_elapsed_s':result['native_outcome']['elapsed_s'],'estimated_native_wall_s':expected})
    write(config/'watch-sizing.json',{'measurement':{'path':str(config/'watch-measurement.json'),'sha256':digest(config/'watch-measurement.json')}})
    files=[root/'submission.json',root/'evidence.py',root/'evidence.ipynb',Path(__file__),Path(__file__).with_name('separate_arm_ladder.py'),Path(__file__).with_name('separate_arm_capture.py'),template,repo/'benchmark/sbatch/operating_profile.sbatch']
    files+=list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))+[repo/name for name in size['source_tree']]
    files+=[Path(path) for path in bound_runtime]
    files+=[Path(p) for p in load(selected/'probe-identity.json')['files']]
    files += [Path(__file__).with_name(name) for name in ('full_monitoring_binding.py','bind_native_monitoring.py','full_flight_launch.py','operating_run_watch.py')]
    files += [Path(path) for path in compatibility_refs]
    files += [Path(path) for path in timing_refs]
    files += [retained/'run/native/admission.json',retained/'run/native/arm-result.json']
    files = active_paths(files,localization)
    identity={'files':{str(p):digest(p) for p in files},'repo':str(repo),'commit':size['code_sha'],**frozen,'flatness_fraction':monitoring['flatness_fraction']}
    write(root/'probe-identity.json',identity)
    write(root/'launch-identity.json',{**identity,'runtime_repo':str(repo),'schema':'g2_full_launch_identity_v1'})
    write(output/'receipt.json',{'attempt':str(root),'submitted':False,'role':role,'horizon':horizon,'expected_s':expected,'wall_minutes':wall_minutes,'pair_ready':False})
    print(f'Full arm prepared attempt={root} role={role} horizon={horizon} expected_s={expected} wall_minutes={wall_minutes} submitted={False}',flush=True)
    return root


def check_preflight(attempt, output):
    """Recheck complete policy-bound evidence without launching or repeating captures."""
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'benchmark/src/temporal'))
    from full_monitoring_binding import verify
    from bind_native_monitoring import binding, measured
    from full_runtime_localization import verify as verify_runtime
    from verify_native_warmup import frame_requirement
    attempt, output=map(Path,(attempt,output))
    config=attempt/'configuration'
    size, spec=load(config/'sizing.json'),load(attempt/'submission.json')
    reference=size['runtime_localization']
    if digest(reference['path'])!=reference['sha256']:
        raise ValueError('Full runtime localization binding changed')
    verify_runtime(load(reference['path']),spec['environment'])
    active=frame_requirement(load(attempt/'probe-identity.json'))
    Path(active['path']).relative_to(Path(spec['environment']['G2_OPERATING_RUNTIME']))
    write(output/'active-runtime.json',active)
    check_storage(attempt,load(config/'storage.json'))
    for path,checksum in load(config/'measurement.json')['phase_inputs'].items():
        if digest(path)!=checksum:
            raise ValueError(f'Full trajectory phase timing changed: {path}')
    reference=size['monitoring_binding']
    if digest(reference['path'])!=reference['sha256']:
        raise ValueError('Full monitoring binding changed')
    retained=load(reference['path'])
    closure=load(retained['closure']['path'])
    points=[Path(row['attempt']) for row in closure['normal']]
    selected=Path(retained['selected'])
    current=verify(retained['closure']['path'],points,selected)
    if current != retained:
        raise ValueError('Full monitoring evidence differs from preparation')
    frozen=measured(selected,load(selected/'configuration/sizing.json'),load(selected/'submission.json')['environment'])
    actual=binding(spec['environment'],overrides={})
    if actual['nvml_policy']!=frozen['nvml_policy'] or actual['nvml_sampler_environment']!=frozen['nvml_sampler_environment']:
        raise ValueError('Full launch environment differs from measured monitoring')
    if size['nvml_policy']!=actual['nvml_policy'] or size['nvml_sampler_environment']!=actual['nvml_sampler_environment']:
        raise ValueError('Full sizing differs from measured monitoring')
    for name,checksum in load(config/'compatibility.json').items():
        if digest(name)!=checksum:
            raise ValueError('Full source compatibility changed')
        for path,value in load(name)['dependencies'].items():
            if digest(path)!=value:
                raise ValueError(f'Full source compatibility dependency changed: {path}')
    ladder=assess(points,output/'ladder')
    if not ladder['eligible'] or ladder['selected']!=str(selected):
        raise ValueError('Full launch ladder no longer qualifies the selected point')
    if size['probe_steps']['value'] is not None or not spec['capture_only']:
        raise ValueError('Full launch requires the complete dedicated arm capture')
    command=['jwst-gpu-preflight','verdict','--record',str(output/'gpu-sizing.json'),'--probe',str(config/'preflight-probe.json'),'--ladder',str(config/'ladder.json'),'--bottleneck','memory_bound']
    result=subprocess.run(command,text=True,capture_output=True)
    write(output/'preflight-result.json',{'command':command,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    if result.returncode or set(load(output/'gpu-sizing.json')['verdict']['failed'])-{'sm_median'}:
        raise ValueError('Full separate-arm launch preflight refused')
