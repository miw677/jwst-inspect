"""Admit a full separate arm only from matched accepted native measurements."""
import csv
import math
import os
from pathlib import Path
import subprocess

from full_flight_launch import digest, load, write


def assess(attempts, output):
    """Require unchanged fidelity, fresh activity and a flat measured thread ladder."""
    repo=Path(__file__).resolve().parents[3]
    output=Path(output)
    points, identities, refs=[],[],{}
    for path in attempts:
        root=Path(path).resolve()
        receipt=root/'run/arm-measurement/receipt.json'
        point=load(receipt)
        if not point['qualified'] or not all(point['checks'].values()) or point['implementation_sha256']!=digest(Path(__file__).with_name('separate_arm_measurement.py')):
            raise ValueError(f'Separate arm measurement failed or changed: {root}')
        for name,checksum in point['sources'].items():
            if digest(repo/name)!=checksum:
                raise ValueError('Separate arm native source changed')
        native=root/'run/native'
        if point['native_files']!={str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()}:
            raise ValueError('Separate arm measured native evidence changed')
        job=(root/'job_id.txt').read_text().strip()
        rows=list(csv.DictReader(subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,ExitCode'],text=True).splitlines(),delimiter='|'))
        if not {job,job+'.batch',job+'.0'}<={r['JobID'] for r in rows} or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in rows):
            raise ValueError('Separate arm measurement did not complete successfully')
        cells=[c for c in load(root/'evidence.ipynb')['cells'] if c['cell_type']=='code']
        if not cells or any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in cells):
            raise ValueError('Separate arm measurement lacks executed notebook proof')
        size=load(root/'configuration/sizing.json')
        env=load(root/'submission.json')['environment']
        harness=Path(env['G2_OPERATING_HARNESS'])
        if digest(harness/'harness.json')!=point['harness_sha256']:
            raise ValueError('Separate arm measured harness changed')
        for name,checksum in load(harness/'harness.json')['files'].items():
            if digest(harness/name)!=checksum:
                raise ValueError('Measured harness file changed')
        normalized={k:v.replace(str(root),'{attempt}').replace(str(harness),'{harness}') for k,v in env.items() if k!='G2_NATIVE_TASK_THREADS'}
        identities.append({'sources':point['sources'],'harness':point['harness_sha256'],'role':point['role'],'environment':normalized,
                          'enrollment':load(root/'enrollment/enrollment.json')['identity'],'controls':load(root/'enrollment/enrollment.json')['controls'],
                          'settings':{k:size[k] for k in ('resolution','samples_per_pixel','probe_steps','cpus','ram_gib','gres','device_uuid')}})
        points.append({'root':str(root),'job':job,'value':point['threads'],'throughput':point['throughput'],'elapsed_s':point['elapsed_s'],'decisions':point['decisions'],
                       'peak_mib':point['activity']['peak_process_vram_mib'],'sm_median':point['activity']['sm_median'],'source':str(receipt)})
        refs[str(receipt)]=digest(receipt)
    minimum=int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS','3'))
    tolerance=float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC','0.05'))
    headroom=float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC','0.10'))
    if minimum<3 or not 0<=tolerance<1 or not 0<headroom<1:
        raise ValueError('Invalid separate arm ladder knobs')
    if len(points)<minimum or len({p['value'] for p in points})!=len(points) or len({p['job'] for p in points})!=len(points) or any(i!=identities[0] for i in identities):
        raise ValueError('Separate arm ladder requires distinct measured settings on matching inputs')
    policy_path=Path('/etc/jwst/gpu-shard.env')
    policy=dict(line.split('=',1) for line in policy_path.read_text().splitlines() if line.startswith('GPU_SHARD_') and '=' in line)
    budget=float(policy['GPU_SHARD_BUDGET_MIB'])
    maximum=int(policy['GPU_SHARD_MAX_PER_JOB'])
    if size['slice_budget_mib']!=budget:
        raise ValueError('Measured shard budget changed')
    shards=int(size['gres'].rsplit(':',1)[-1])
    points.sort(key=lambda p:p['value'])
    change=abs(points[-1]['throughput']/points[-2]['throughput']-1)
    best=max(points,key=lambda p:(p['throughput'],-p['value']))
    checks={'flat':change<=tolerance,'memory_headroom':all(p['peak_mib']<=shards*budget*(1-headroom) for p in points),
            'one_native_owner_fits':all(math.floor(maximum*budget*(1-headroom)/p['peak_mib'])==1 for p in points)}
    result={'schema':'g2_separate_arm_ladder_v1','eligible':all(checks.values()),'checks':checks,'points':points,'identity':identities[0],
            'selected':best['root'],'relative_change':change,'flat_tolerance':tolerance,'dependencies':refs,'policy':{'path':str(policy_path),'sha256':digest(policy_path)},
            'bottleneck':'memory_bound','scope':'Measured capacity permits one native scene owner; thread-pool scaling is flat. No claim of memory-bandwidth saturation.',
            'implementation_sha256':digest(__file__)}
    output.mkdir(parents=True,exist_ok=False)
    write(output/'receipt.json',result)
    write(output/'ladder.json',{'points':[{'value':p['value'],'throughput':p['throughput'],'source':p['source']} for p in points]})
    print(f'Separate arm ladder eligible={result["eligible"]} checks={checks} selected={best["root"]} output={output}',flush=True)
    return result
