"""Prepare matched unprofiled native prefixes for exact-content schema caching."""
import argparse
import csv
import json
import math
import statistics
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import load, write, digest, refusal, matching_case, control_evidence


def prepare(prior, repo, entries):
    prior, repo = Path(prior).resolve(), Path(repo).resolve()
    if entries < 0:
        raise ValueError('Schema cache capacity must be nonnegative')
    old = load(prior/'submission.json')
    original = Path(old['environment']['G2_OPERATING_REPO'])
    python = old['environment']['G2_OPERATING_NOTEBOOK_PYTHON']
    if Path(sys.executable).resolve() != Path(python).resolve():
        raise ValueError(f'Use the recorded preparation interpreter: {python}')
    inputs = load(prior/'run/native-inputs.json')
    for name,checksum in inputs['source'].items():
        if digest(original/'benchmark/src/temporal'/name) != checksum:
            raise ValueError('Original native source changed')
        if name != 'dataset.py' and digest(repo/'benchmark/src/temporal'/name) != checksum:
            raise ValueError('Candidate changed a module outside the schema-cache comparison')
    original_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=original,text=True).strip()
    changed = subprocess.check_output(['git','diff','--name-only',original_commit,'HEAD'],cwd=repo,text=True).splitlines()
    status = subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).splitlines()
    if changed != ['benchmark/src/temporal/dataset.py'] or any(line != '?? benchmark/.native-runtime/' for line in status):
        raise ValueError('Candidate must be clean and change only dataset.py from the measured native commit')
    cohort = prior.parent.parent
    case = load(prior/'enrollment/enrollment.json')['controls']['case']
    matching_case(cohort,case,prior,prior)
    control_evidence(prior,load(prior/'enrollment/enrollment.json')['controls'])
    harness = Path(old['environment']['G2_OPERATING_HARNESS'])
    if digest(harness/'harness.json') != inputs['harness_sha256']:
        raise ValueError('Measured harness changed')
    for name,checksum in load(harness/'harness.json')['files'].items():
        if digest(harness/name) != checksum:
            raise ValueError('Measured harness file changed')
    private_runtime = {}
    for key in ('G2_OPERATING_HARNESS','G2_OPERATING_RUNTIME','G2_OPERATING_FACTORY'):
        source = Path(old['environment'][key])
        target = repo/'benchmark/.native-runtime'/source.name
        if not target.exists():
            shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
        source_files = {str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        target_files = {str(p.relative_to(target)):digest(p) for p in target.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        if source_files != target_files:
            raise ValueError('Isolated native runtime differs from measured source')
        private_runtime[key] = str(target)
    reason = refusal(prior.parent)
    if reason:
        raise ValueError(reason)
    root = Path(tempfile.mkdtemp(prefix='schema_cache_',dir=prior.parent))
    config = root/'configuration';config.mkdir()
    sys.path.insert(0,str(repo/'benchmark/src/temporal'))
    from native_temporal import enroll
    from independent_controls import binding,read_plan
    control = read_plan(cohort/'plan.json')
    enroll(control['sources']['profile']['path'],control['sources']['protocol']['path'],root/'run/native',root/'enrollment',repo/'benchmark/configs/split_registry.json',controls=binding(cohort/'plan.json',case))
    size = load(old['environment']['G2_OPERATING_SIZING'])
    size.update(code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),qualification=False,purpose='Matched bounded schema-cache comparison; no accepted long-run operating point')
    size['source_tree'] = {'benchmark/src/temporal/'+name:digest(repo/'benchmark/src/temporal'/name) for name in inputs['source']}
    size['native_harness'] = {'path':str(Path(private_runtime['G2_OPERATING_HARNESS'])/'harness.json'),'sha256':inputs['harness_sha256']}
    size['schema_cache_entries'] = {'value':entries,'source':'protocol','evidence':'Exact-content schema cache comparison; no instance-validation or native fidelity changes'}
    native = load(prior/'run/native/result.json')
    rows = list(csv.DictReader(subprocess.check_output(['sacct','-j',(prior/'job_id.txt').read_text().strip(),'--parsable2','--format=JobID,State%40,ExitCode,ElapsedRaw'],text=True).splitlines(),delimiter='|'))
    if not rows or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError('Reference job must be completed successfully')
    expected = max(float(row['ElapsedRaw']) for row in rows)
    samples = [json.loads(line) for line in (prior/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    peak = max(int(fields[1]) for row in samples for line in row['device_processes'].splitlines() if len(fields := line.split(',')) == 2 and fields[0].strip() == str(row['parent_pid']) and fields[1].strip().isdigit())
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
    utilization = statistics.median(float(row['sample'].split(',')[1]) for row in samples if row['monotonic_ns']-samples[0]['monotonic_ns'] >= warmup*1e9)
    size['expected_peak_vram_mib'] = {'value':peak,'source':'measured','evidence':str(prior/'run/native/gpu_samples.jsonl')}
    size['expected_probe_s'] = {'value':expected,'source':'measured','evidence':str(prior/'job_id.txt')+' successful scheduler elapsed; changed schema setup requires this comparison'}
    write(config/'measurement.json',{'native_elapsed_s':native['elapsed_s'],'estimated_native_wall_s':size['expected_probe_s']['value']})
    size['measurement'] = {'path':str(config/'measurement.json'),'sha256':digest(config/'measurement.json')}
    write(config/'sizing.json',size)
    plan = load(prior/'configuration/plan.json')
    plan['expected_wall_s'] = {'value':expected,'source':str(config/'sizing.json')}
    plan['per_worker_vram_mib'] = {'value':peak,'source':str(prior/'run/native/gpu_samples.jsonl')}
    plan['single_worker_profile'] = {'unit_wall_s':{'value':expected/len(native['arms']),'source':str(config/'sizing.json')},'gpu_util_pct':{'value':utilization,'source':str(prior/'run/native/gpu_samples.jsonl')+'; shared device includes co-tenants'}}
    write(config/'plan.json',plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')],text=True).strip()
    shutil.copy2(repo/'benchmark/notebooks/g2_operating_profile_evidence.py',root/'evidence.py')
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    env = {k:v.replace(str(prior),str(root)) for k,v in old['environment'].items()}
    env.update(private_runtime)
    env.update(G2_OPERATING_REPO=str(repo),G2_OPERATING_SIZING=str(config/'sizing.json'),G2_SCHEMA_CACHE_ENTRIES=str(entries))
    command = [x.replace(str(original/'benchmark/sbatch'),str(repo/'benchmark/sbatch')) for x in old['command'] if not x.startswith(('--comment=','--output=','--job-name='))]
    command[1:1] = ['--comment='+comment,'--output='+str(root/'notebook.log'),'--job-name=g2-schema-cache']
    write(root/'submission.json',{'command':command,'environment':env,'commit':size['code_sha'],'schema_cache_entries':entries,'profiled':False})
    paths = [root/'submission.json',root/'evidence.ipynb',Path(__file__).resolve(),repo/'benchmark/sbatch/operating_profile.sbatch']
    paths += list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))+list((repo/'benchmark/src/temporal').glob('*.py'))
    for key in ('G2_OPERATING_HARNESS','G2_OPERATING_RUNTIME','G2_OPERATING_FACTORY'):
        paths += [p for p in Path(env[key]).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(root/'comparison-identity.json',{'files':{str(p):digest(p) for p in paths},'runtime_repo':str(repo),'commit':size['code_sha']})
    print(f'Schema comparison prepared attempt={root} entries={entries} profiler={False}',flush=True)
    return root


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--entries',type=int,required=True)
    args=parser.parse_args()
    prepare(args.prior,args.repo,args.entries)
