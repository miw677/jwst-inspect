"""Prepare a bounded factorial measurement using sourced bootstrap resources."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import digest, load, write, refusal


def prepare(args):
    reference, prior, cohort = args.reference.resolve(), args.memory_probe.resolve(), args.cohort.resolve()
    old = load(reference/'submission.json')
    repo = Path(old['environment']['G2_OPERATING_REPO'])
    python = old['environment']['G2_OPERATING_NOTEBOOK_PYTHON']
    if Path(sys.executable).resolve() != Path(python).resolve():
        os.execv(python, [python, '-B', str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from independent_controls import binding, read_plan
    from native_temporal import enroll
    control = read_plan(cohort/'plan.json')
    if args.case not in control['cases'] or Path(args.case).name != args.case:
        raise ValueError('Unknown enrolled factorial condition')
    parent = cohort/args.case
    reason = refusal(parent)
    if reason:
        raise ValueError(reason)
    for path, checksum in old['source_tree'].items():
        if digest(repo/path) != checksum:
            raise ValueError(f'Bootstrap native source changed: {path}')
    measured = load(reference/'configuration/measurement.json')
    native = load(prior/'run/native/result.json')
    if measured['evidence']['native']['sha256'] != digest(prior/'run/native/result.json'):
        raise ValueError('Bootstrap measurement differs from prior native result')
    size = load(prior/'sizing.json')
    if digest(size['native_harness']['path']) != size['native_harness']['sha256']:
        raise ValueError('Bootstrap native harness changed')
    steps = int(os.environ.get('GPU_PREFLIGHT_PROBE_ITEMS', '20'))
    if steps <= 0 or steps > native['probe_steps']:
        raise ValueError('Initial bounded probe must fit the retained measured prefix; extend only after measurement')
    root = Path(tempfile.mkdtemp(prefix='probe_', dir=parent))
    config = root/'configuration'
    config.mkdir()
    enroll(control['sources']['profile']['path'], control['sources']['protocol']['path'], root/'run/native', root/'enrollment', repo/'benchmark/configs/split_registry.json', controls=binding(cohort/'plan.json', args.case))
    expected = native['elapsed_s']*steps/native['probe_steps']
    size.update(code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
                purpose='Bounded measurement of an unqualified factorial condition; no full-flight sizing claim', qualification=False)
    size['probe_steps'] = {'value': steps, 'source': 'protocol', 'evidence': 'GPU_PREFLIGHT_PROBE_ITEMS default 20; full-fidelity bounded measurement, not a reduced full flight'}
    size['expected_probe_s'] = {'value': expected, 'source': 'prior_probe:'+str(prior), 'evidence': 'Prior prefix elapsed scaled by steps; changed factors require this new measurement'}
    write(config/'sizing.json', size)
    watch_measurement = {'native_elapsed_s': native['elapsed_s'], 'estimated_native_wall_s': expected}
    write(config/'watch-measurement.json', watch_measurement)
    write(config/'watch-sizing.json', {'measurement': {'path': str(config/'watch-measurement.json'), 'sha256': digest(config/'watch-measurement.json')}})
    plan = load(reference/'configuration/onset-plan.json')
    evidence = str(reference/'configuration/measurement.json')+'; bootstrap only, changed factors remain unmeasured'
    plan['job'] = 'Bounded factorial measurement with unchanged native capture fidelity'
    plan['expected_wall_s'] = {'value': expected, 'source': evidence}
    plan['single_worker_profile']['unit_wall_s'] = {'value': expected/len(native['arms']), 'source': evidence}
    plan['ladder'] = []
    write(config/'plan.json', plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')],text=True).strip()
    env = {k:v.replace(str(reference),str(root)) for k,v in old['environment'].items()}
    env['G2_OPERATING_SIZING'] = str(config/'sizing.json')
    env['G2_CONTROL_REQUIRE_ONSET'] = '0'
    shutil.copy2(repo/'benchmark/notebooks/g2_operating_profile_evidence.py', root/'evidence.py')
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not math.isfinite(headroom) or headroom <= 0:
        raise ValueError('Wall headroom must be finite and positive')
    command = ['sbatch','--parsable','--no-requeue','--partition=batch','--time='+str(math.ceil(expected*(1+headroom)/60)),
               '--ntasks=1','--gres='+size['gres'],'--cpus-per-task='+str(size['cpus']['value']),
               '--mem='+str(size['ram_gib']['value'])+'G','--job-name=g2-factorial-probe',
               '--output='+str(root/'notebook.log'),'--comment='+comment,str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    write(root/'submission.json', {'command': command, 'environment': env, 'case': args.case, 'expected_wall_s': expected,
                                 'bootstrap_measurement': measured, 'case_measured': False, 'commit': size['code_sha']})
    print(f'Prepared bounded probe case={args.case} attempt={root} expected_s={expected} submitted=False',flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('reference','memory-probe','cohort'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--case',required=True)
    prepare(parser.parse_args())
