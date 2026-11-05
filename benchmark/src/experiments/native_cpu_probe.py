"""Prepare cache-disabled native prefixes with measured CPU allocation controls."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import load, write, digest, refusal, matching_case, control_evidence
from bind_native_monitoring import measured as measured_monitoring


ALLOCATION = '''
# %% [markdown]
# #### 1.1.2 CPU Allocation
# Bind the notebook and inherited native process to the requested CPU set before native startup. Retain the effective affinity and leave scientific settings unchanged.

# %%
# Verify the scheduler grant and make the CPU ladder effective for native children.
REQUESTED_CPUS = SIZING['cpus']['value']
AVAILABLE_CPUS = sorted(os.sched_getaffinity(0))
if int(os.environ['SLURM_CPUS_PER_TASK']) != REQUESTED_CPUS or len(AVAILABLE_CPUS) < REQUESTED_CPUS:
    raise ValueError('CPU grant differs from the ladder point')
os.sched_setaffinity(0, AVAILABLE_CPUS[:REQUESTED_CPUS])
EFFECTIVE_CPUS = sorted(os.sched_getaffinity(0))
if len(EFFECTIVE_CPUS) != REQUESTED_CPUS or os.environ.get('G2_SCHEMA_CACHE_ENTRIES') != '0':
    raise ValueError('CPU affinity or disabled-cache contract differs')
install(OUTPUT/'cpu-allocation.json', {'job_id':os.environ['SLURM_JOB_ID'],'requested_cpus':REQUESTED_CPUS,'available_cpus':AVAILABLE_CPUS,'effective_cpus':EFFECTIVE_CPUS,'schema_cache_entries':0,'native_inherits_affinity':True})
print(f'CPU allocation requested={REQUESTED_CPUS} effective={EFFECTIVE_CPUS} cache_entries={0}', flush=True)
'''


def prepare(report_path, cpus):
    report_path = Path(report_path).resolve()
    report = load(report_path)
    ceiling = int(os.environ.get('G2_CPU_PROBE_MAX_CPUS', '8'))
    if not 0 < cpus <= ceiling or not report['sizing_prerequisites_met']:
        raise ValueError('CPU probe requires a confirmed grant and allowed CPU point')
    for ref in report['evidence'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Measurement evidence changed')
    prior = Path(report['evidence']['enrollment/enrollment.json']['path']).parent.parent
    cohort = prior.parent.parent
    matching_case(cohort, report['case'], prior, prior)
    control_evidence(prior, load(prior/'enrollment/enrollment.json')['controls'])
    old = load(prior/'submission.json')
    repo = Path(old['environment']['G2_OPERATING_REPO'])
    if Path(sys.executable).resolve() != Path(old['environment']['G2_OPERATING_NOTEBOOK_PYTHON']).resolve():
        raise ValueError('Use the recorded notebook interpreter')
    inputs = load(prior/'run/native-inputs.json')
    for name, checksum in inputs['source'].items():
        if digest(repo/'benchmark/src/temporal'/name) != checksum:
            raise ValueError('Measured native source changed')
    harness = Path(old['environment']['G2_OPERATING_HARNESS'])
    if digest(harness/'harness.json') != inputs['harness_sha256']:
        raise ValueError('Measured harness changed')
    for name, checksum in load(harness/'harness.json')['files'].items():
        if digest(harness/name) != checksum:
            raise ValueError('Measured harness file changed')
    size = load(old['environment']['G2_OPERATING_SIZING'])
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    monitoring = measured_monitoring(prior, size, old['environment'])
    if 'process_activity_sha256' in load(harness/'harness.json') and monitoring is None:
        current = Path(__file__).resolve().parents[1]/'temporal/native_process_activity.py'
        if digest(repo/'benchmark/src/temporal/native_process_activity.py') == digest(current):
            raise ValueError('Current monitored CPU probe requires a measured policy binding')
    reason = refusal(prior.parent)
    if reason:
        raise ValueError(reason)
    root = Path(tempfile.mkdtemp(prefix='cpu_probe_', dir=prior.parent))
    config = root/'configuration'
    config.mkdir()
    shutil.copy2(report_path, config/'event-report.json')
    from native_temporal import enroll
    from independent_controls import binding, read_plan
    control = read_plan(cohort/'plan.json')
    enroll(control['sources']['profile']['path'], control['sources']['protocol']['path'], root/'run/native', root/'enrollment', repo/'benchmark/configs/split_registry.json', controls=binding(cohort/'plan.json', report['case']))
    native = load(prior/'run/native/result.json')
    expected = report['expected_total_s']*native['probe_steps']/report['probe_steps']
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    if not math.isfinite(headroom) or headroom <= 0 or expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S', '1800')):
        raise ValueError('CPU ladder needs a bounded measured prefix and positive scheduler margin')
    size.update(purpose='Cache-disabled CPU allocation ladder; no scientific acceptance or long-run qualification', qualification=False)
    size['cpus'] = {'value':cpus,'source':'derived','evidence':str(report_path)+'; CPU allocation ladder around the retained grant, explicitly inherited by native children'}
    size['source_tree'] = {'benchmark/src/temporal/'+name:checksum for name,checksum in inputs['source'].items()}
    size['expected_peak_vram_mib'] = {'value':report['peak_process_vram_mib'],'source':'measured','evidence':str(report_path)}
    size['expected_probe_s'] = {'value':expected,'source':'derived','evidence':str(report_path)+' scaled to the identical measured prefix'}
    size['schema_cache_entries'] = {'value':0,'source':'protocol','evidence':'Caching remains disabled throughout the CPU ladder'}
    write(config/'measurement.json', {'native_elapsed_s':native['elapsed_s'],'estimated_native_wall_s':expected})
    size['measurement'] = {'path':str(config/'measurement.json'),'sha256':digest(config/'measurement.json')}
    write(config/'sizing.json', size)
    plan = load(prior/'configuration/plan.json')
    plan.update(job='Bounded cache-disabled native CPU ladder', ladder=[], bottleneck='vram', bottleneck_evidence=str(report_path)+'; only one native owner fits the member ceiling with headroom')
    plan['expected_wall_s'] = {'value':expected,'source':str(config/'sizing.json')}
    plan['per_worker_vram_mib'] = {'value':report['peak_process_vram_mib'],'source':str(report_path)}
    plan['single_worker_profile'] = {'unit_wall_s':{'value':expected/len(native['arms']),'source':str(config/'sizing.json')},'gpu_util_pct':{'value':report['shared_device_util_median'],'source':str(report_path)+'; shared device includes co-tenants'}}
    write(config/'plan.json', plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')], text=True).strip()
    source = (repo/'benchmark/notebooks/g2_operating_profile_evidence.py').read_text()
    marker = '# %% [markdown]\n# ## 1.2 Native Execution'
    if source.count(marker) != 1:
        raise ValueError('Native notebook boundary changed')
    (root/'evidence.py').write_text(source.replace(marker, ALLOCATION+'\n'+marker))
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')], check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')], check=True)
    env = {k:v.replace(str(prior),str(root)) for k,v in old['environment'].items()}
    env.update(G2_OPERATING_SIZING=str(config/'sizing.json'), G2_SCHEMA_CACHE_ENTRIES='0')
    if monitoring is not None:
        env.update(monitoring['nvml_sampler_environment'])
    command = [x for x in old['command'] if not x.startswith(('--time=','--comment=','--output=','--job-name=','--cpus-per-task='))]
    command[1:1] = ['--time='+str(math.ceil(expected*(1+headroom)/60)), '--comment='+comment, '--output='+str(root/'notebook.log'), '--job-name=g2-cpu-probe', '--cpus-per-task='+str(cpus)]
    write(root/'submission.json', {'command':command,'environment':env,'commit':size['code_sha'],'cpus':cpus,'expected_wall_s':expected,'qualification':False})
    paths = [root/'submission.json',root/'evidence.py',root/'evidence.ipynb',Path(__file__).resolve(),Path(__file__).with_name('bind_native_monitoring.py'),repo/'benchmark/sbatch/operating_profile.sbatch',report_path]
    paths += list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))+list((repo/'benchmark/src/temporal').glob('*.py'))
    for key in ('G2_OPERATING_HARNESS','G2_OPERATING_RUNTIME','G2_OPERATING_FACTORY'):
        paths += [p for p in Path(env[key]).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(root/'comparison-identity.json', {'files':{str(p):digest(p) for p in paths},'runtime_repo':str(repo),'commit':size['code_sha']})
    print(f'CPU probe prepared cpus={cpus} attempt={root} expected_s={expected} cache_entries={0}', flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--cpus', type=int, required=True)
    args = parser.parse_args()
    prepare(args.report, args.cpus)
