"""Prepare an isolated native abort maneuver with normal reset and native navigation inputs."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess

from native_abort_probe import prepare as prepare_abort
from full_flight_launch import load, write, digest


def prepare(report, measurement=None):
    root = prepare_abort(report)
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    entry = harness/'src/perception/run_group3_pilot.py'
    source = entry.read_text()
    marker = "        capture = _create_group2_capture(environment, native, run_config)"
    if source.count(marker) != 1:
        raise ValueError('Native controller construction boundary changed')
    source = source.replace(marker, "        from native_abort_retreat import run as run_retreat\n        result = run_retreat(environment, controller, args.output, monitor)\n        from native_abort_retreat_audit import audit\n        audit(args.output, environment.device)\n        return result\n"+marker)
    compile(source,str(entry),'exec')
    entry.write_text(source)
    module = harness/'src/perception/native_abort_retreat.py'
    shutil.copy2(Path(__file__).with_name(module.name), module)
    audit_module = harness/'src/perception/native_abort_retreat_audit.py'
    shutil.copy2(Path(__file__).with_name(audit_module.name), audit_module)
    receipt = load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (entry,module,audit_module)})
    receipt['diagnostic_purpose'] = 'Normal-reset native scripted abort maneuver; native navigation inputs; no camera-policy acceptance'
    write(harness/'harness.json',receipt)
    sizing = Path(spec['environment']['G2_OPERATING_SIZING'])
    size = load(sizing)
    size['native_harness']['sha256'] = digest(harness/'harness.json')
    size['purpose'] = receipt['diagnostic_purpose']
    write(sizing,size)
    source = (root/'evidence.py').read_text().split('# %% [markdown]\n# ## 1.3 Native Evidence Audit')[0]
    source += (Path(__file__).parents[2]/'notebooks/g2_native_abort_retreat.py').read_text()
    source = '\n'.join(line for line in source.splitlines() if not line.startswith('# - [1.') or any(x in line for x in ('1.1','1.2')))+'\n'
    source = source.replace('# - [1.2 Native Execution](#12-native-execution)', '# - [1.2 Native Execution](#12-native-execution)\n# - [1.3 Abort Retreat Evidence](#13-abort-retreat-evidence)')
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity = load(root/'abort-identity.json')
    identity['files'] = {name:digest(name) for name in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,audit_module,Path(__file__).resolve())})
    prior = Path(load(report)['evidence']['enrollment/enrollment.json']['path']).parent.parent
    prefix = load(prior/'run/native/result.json')['probe_steps']
    spec['environment']['G2_ABORT_PROBE_STEPS'] = str(prefix)
    expected = spec['expected_wall_s']
    evidence = str(root/'configuration/sizing.json')
    if measurement is not None:
        measurement = Path(measurement).resolve()
        measured = load(measurement/'run/native/result.json')
        prior_spec = load(measurement/'submission.json')
        prior_module = Path(prior_spec['environment']['G2_OPERATING_HARNESS'])/'src/perception/native_abort_retreat.py'
        if digest(module) != digest(prior_module) or measured['failure'] is not None or measured['steps'] <= 0:
            raise ValueError('Abort measurement does not match the native controller experiment')
        if measured['trajectory_sha256'] != digest(measurement/'run/native/trajectory.csv'):
            raise ValueError('Abort measurement trajectory changed')
        for name, checksum in load(measurement/'retreat-identity.json')['files'].items():
            if str(Path(prior_spec['environment']['G2_OPERATING_RUNTIME'])) in name and digest(name) != checksum:
                raise ValueError('Measured native runtime changed')
        for key in ('G2_OPERATING_RUNTIME','G2_OPERATING_SCENE','G2_OPERATING_PROTOCOL','G2_OPERATING_CONTAINER'):
            if spec['environment'][key] != prior_spec['environment'][key]:
                raise ValueError(f'Abort measurement identity changed key={key}')
        job = (measurement/'job_id.txt').read_text().strip()
        accounting = subprocess.check_output(['sacct','-j',job,'--format=JobID,State,ExitCode,ElapsedRaw','-P'],text=True)
        rows = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
        if not rows or any(row['State']!='COMPLETED' or row['ExitCode']!='0:0' for row in rows):
            raise ValueError('Abort measurement job did not complete')
        whole = next(row for row in rows if row['JobID']==job)
        mission = load(measurement/'run/native/configuration.json')['mission']
        steps = mission['episode_length_steps']
        expected = float(whole['ElapsedRaw'])-measured['elapsed_s']+measured['elapsed_s']/measured['steps']*steps
        long_run = float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S','1800'))
        if not math.isfinite(expected) or expected <= 0 or expected >= long_run:
            raise ValueError('Abort experiment needs a separate long-run preflight')
        spec['environment']['G2_ABORT_PROBE_STEPS'] = str(steps)
        evidence = str(root/'configuration/retreat-measurement.json')
        write(evidence, {'measurement':str(measurement),'result_sha256':digest(measurement/'run/native/result.json'),
                        'accounting':accounting,'expected_s':expected,'steps':steps,
                        'parallelism':'One causal trajectory and native owner; CUDA controller state and audit reductions'})
    size['expected_probe_s'] = {'value':expected,'source':'derived','evidence':evidence}
    write(sizing,size)
    planpath = root/'configuration/plan.json'
    plan = load(planpath)
    plan.update(job='Native scripted abort retreat',independent_units=1,bottleneck='ordered_dependency',
                bottleneck_evidence=evidence+'; one causal trajectory with dependent physics steps')
    plan['expected_wall_s'] = {'value':expected,'source':evidence}
    plan['single_worker_profile']['unit_wall_s'] = {'value':expected,'source':evidence}
    write(planpath,plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(planpath)],text=True).strip()
    margin = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError('Scheduler headroom must be finite and positive')
    spec['command'] = [('--comment='+comment if item.startswith('--comment=') else
                       '--time='+str(math.ceil(expected*(1+margin)/60)) if item.startswith('--time=') else
                       '--job-name=g2-abort-retreat' if item.startswith('--job-name=') else item) for item in spec['command']]
    spec['expected_wall_s'] = expected
    write(root/'submission.json',spec)
    identity['files'] = {name:digest(name) for name in identity['files']}
    identity['files'][evidence] = digest(evidence)
    write(root/'retreat-identity.json',identity)
    print(f'Native abort retreat prepared attempt={root} submitted={False}',flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--measurement',type=Path)
    args = parser.parse_args()
    prepare(args.report,args.measurement)
