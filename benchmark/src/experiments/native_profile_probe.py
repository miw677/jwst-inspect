"""Prepare a bounded native diagnostic with retained main-thread function timings."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import load, write, digest, refusal, matching_case, control_evidence


PROFILE_MAIN = """def save_profile():
    profile.disable()
    temporary = destination.with_suffix('.tmp')
    profile.dump_stats(str(temporary))
    temporary.replace(destination)
    print(f'Native function profiling retained output={destination}', flush=True)


if __name__ == '__main__':
    import cProfile
    profile = cProfile.Profile()
    destination = Path(os.environ['G2_NATIVE_PROFILE_OUTPUT'])
    if destination.exists():
        raise FileExistsError(destination)
    print(f'Native function profiling started output={destination}', flush=True)
    try:
        profile.enable()
        exit_code = main()
    finally:
        save_profile()
    raise SystemExit(exit_code)
"""


def prepare(report_path):
    report_path = Path(report_path).resolve()
    report = load(report_path)
    if not report['sizing_prerequisites_met']:
        raise ValueError('Diagnostic requires a confirmed same-case memory grant')
    for ref in report['evidence'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Measurement evidence changed')
    prior = Path(report['evidence']['enrollment/enrollment.json']['path']).parent.parent
    cohort = prior.parent.parent
    matching_case(cohort,report['case'],prior,prior)
    control_evidence(prior,load(prior/'enrollment/enrollment.json')['controls'])
    old = load(prior/'submission.json')
    env = old['environment']
    repo = Path(env['G2_OPERATING_REPO'])
    python = env['G2_OPERATING_NOTEBOOK_PYTHON']
    if Path(sys.executable).resolve() != Path(python).resolve():
        os.execv(python,[python,'-B',str(Path(__file__).resolve()),'--report',str(report_path)])
    inputs = load(prior/'run/native-inputs.json')
    for name,checksum in inputs['source'].items():
        if digest(repo/'benchmark/src/temporal'/name) != checksum:
            raise ValueError('Measured native source changed')
    harness = Path(env['G2_OPERATING_HARNESS'])
    if digest(harness/'harness.json') != inputs['harness_sha256']:
        raise ValueError('Measured harness changed')
    receipt = load(harness/'harness.json')
    for name,checksum in receipt['files'].items():
        if digest(harness/name) != checksum:
            raise ValueError('Measured harness file changed')
    reason = refusal(prior.parent)
    if reason:
        raise ValueError(reason)
    root = Path(tempfile.mkdtemp(prefix='profile_',dir=prior.parent))
    config = root/'configuration'
    config.mkdir()
    copied = root/'harness'
    shutil.copytree(harness,copied,ignore=shutil.ignore_patterns('__pycache__'))
    entry = copied/'src/perception/run_group3_pilot.py'
    source = entry.read_text()
    marker = "if __name__ == '__main__':\n    raise SystemExit(main())\n"
    if source.count(marker) != 1:
        raise ValueError('Native entry point changed; review instrumentation')
    source = source.replace(marker,PROFILE_MAIN)
    shutdown = '        stack.push(native_shutdown(application, args.output))'
    if source.count(shutdown) != 1:
        raise ValueError('Native shutdown registration changed')
    source = source.replace(shutdown,shutdown+'\n        stack.callback(save_profile)')
    compile(source,str(entry),'exec')
    entry.write_text(source)
    receipt['files'][str(entry.relative_to(copied))] = digest(entry)
    receipt['profiling'] = {'source_harness_sha256':inputs['harness_sha256'],'adapter_sha256':digest(__file__),'scope':'Main Python thread including native calls; other threads and GPU kernels are not individually profiled'}
    write(copied/'harness.json',receipt)
    sys.path.insert(0,str(repo/'benchmark/src/temporal'))
    from native_temporal import enroll
    from independent_controls import binding, read_plan
    control = read_plan(cohort/'plan.json')
    enroll(control['sources']['profile']['path'],control['sources']['protocol']['path'],root/'run/native',root/'enrollment',repo/'benchmark/configs/split_registry.json',controls=binding(cohort/'plan.json',report['case']))
    size = load(env['G2_OPERATING_SIZING'])
    native = load(prior/'run/native/result.json')
    multiplier = float(os.environ.get('G2_PROFILE_WALL_MULTIPLIER','2'))
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not math.isfinite(multiplier) or multiplier < 1 or not math.isfinite(headroom) or headroom <= 0:
        raise ValueError('Invalid profiling overhead or scheduler margin')
    expected = report['expected_total_s']*native['probe_steps']/report['probe_steps']*multiplier
    size.update(purpose='Bounded function profiling; timings include profiler overhead and are not an operating-point qualification',qualification=False)
    size['native_harness'] = {'path':str(copied/'harness.json'),'sha256':digest(copied/'harness.json')}
    size['source_tree'] = {'benchmark/src/temporal/'+name:checksum for name,checksum in inputs['source'].items()}
    size['expected_peak_vram_mib'] = {'value':report['peak_process_vram_mib'],'source':'measured','evidence':str(report_path)}
    size['expected_probe_s'] = {'value':expected,'source':'derived','evidence':str(report_path)+' scaled back to measured prefix with G2_PROFILE_WALL_MULTIPLIER overhead allowance'}
    write(config/'measurement.json',{'native_elapsed_s':native['elapsed_s'],'estimated_native_wall_s':expected})
    size['measurement'] = {'path':str(config/'measurement.json'),'sha256':digest(config/'measurement.json')}
    write(config/'sizing.json',size)
    plan = load(prior/'configuration/plan.json')
    plan.update(job='Bounded native function profile',ladder=[])
    plan['expected_wall_s'] = {'value':expected,'source':str(config/'sizing.json')}
    plan['per_worker_vram_mib'] = {'value':report['peak_process_vram_mib'],'source':str(report_path)}
    plan['single_worker_profile'] = {'unit_wall_s':{'value':expected/len(native['arms']),'source':str(config/'sizing.json')},'gpu_util_pct':{'value':report['shared_device_util_median'],'source':str(report_path)+'; shared GPU telemetry includes co-tenants'}}
    write(config/'plan.json',plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')],text=True).strip()
    notebook = (repo/'benchmark/notebooks/g2_operating_profile_evidence.py').read_text()
    notebook += "\n# %%\n# Require the diagnostic artifact before treating the notebook as complete.\nPROFILE_ARTIFACT = Path(os.environ['G2_NATIVE_PROFILE_OUTPUT'])\nif not PROFILE_ARTIFACT.is_file() or PROFILE_ARTIFACT.stat().st_size <= 0:\n    raise ValueError('Native function profile was not retained')\nprint(f'Native profile verified path={PROFILE_ARTIFACT} sha256={digest(PROFILE_ARTIFACT)}', flush=True)\n"
    (root/'evidence.py').write_text(notebook)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    environment = {k:v.replace(str(prior),str(root)) for k,v in env.items()}
    environment.update(G2_OPERATING_HARNESS=str(copied),G2_OPERATING_SIZING=str(config/'sizing.json'),G2_NATIVE_PROFILE_OUTPUT=str(root/'native-profile.pstats'))
    command = [x for x in old['command'] if not x.startswith(('--time=','--comment=','--output=','--job-name='))]
    command[1:1] = ['--time='+str(math.ceil(expected*(1+headroom)/60)),'--comment='+comment,'--output='+str(root/'notebook.log'),'--job-name=g2-native-profile']
    write(root/'submission.json',{'command':command,'environment':environment,'commit':size['code_sha'],'profiled':True,'expected_wall_s':expected,'qualification':False})
    paths = [root/'submission.json',root/'evidence.ipynb',Path(__file__).resolve(),repo/'benchmark/sbatch/operating_profile.sbatch',report_path]
    paths += list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))+list((repo/'benchmark/src/temporal').glob('*.py'))
    for key in ('G2_OPERATING_HARNESS','G2_OPERATING_RUNTIME','G2_OPERATING_FACTORY'):
        paths += [p for p in Path(environment[key]).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(root/'profile-identity.json',{'files':{str(p):digest(p) for p in paths},'runtime_repo':str(repo),'commit':size['code_sha']})
    print(f'Native profiling prepared attempt={root} expected_s={expected} steps={native["probe_steps"]} submitted=False',flush=True)
    return root


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    prepare(parser.parse_args().report)
