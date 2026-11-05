"""Prepare source-bound per-physics-step geometry evidence for the native abort experiment."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess

from native_abort_retreat_probe import prepare as prepare_retreat
from full_flight_launch import load,write,digest


def prepare(report, measurement=None):
    root = prepare_retreat(report)
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    module = harness/'src/perception/native_collision_trace.py'
    shutil.copy2(Path(__file__).with_name(module.name),module)
    runtime = harness/'src/perception/native_abort_retreat.py'
    source = runtime.read_text()
    before = '    controller.reset()'
    after = "        write(output/'result.json', report)"
    if source.count(before)!=1 or source.count(after)!=1:
        raise ValueError('Native collision instrumentation boundary changed')
    source = source.replace(before,before+"\n    from native_collision_trace import CollisionTrace, audit\n    collision = CollisionTrace(environment, output/'collision')")
    source = source.replace(after,after+"\n        collision.close()\n        audit(output/'collision', environment.device)")
    compile(source,str(runtime),'exec');runtime.write_text(source)
    receipt = load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (runtime,module)})
    receipt['collision_trace'] = {'source_sha256':digest(__file__),'qualification':'Read-only simulator-step observer; conservative linear swept bounds, not continuous safety acceptance'}
    write(harness/'harness.json',receipt)
    sizepath = Path(spec['environment']['G2_OPERATING_SIZING']);size = load(sizepath)
    size['native_harness']['sha256'] = digest(harness/'harness.json');write(sizepath,size)
    source = (root/'evidence.py').read_text()
    source += "\n# %%\n# Bind native collision evidence without promoting continuous-safety acceptance.\nCOLLISION = load_json(NATIVE/'collision/audit.json')\ninstall(OUTPUT/'collision-proof.json', {'audit_sha256':digest(NATIVE/'collision/audit.json'),'physics_sha256':digest(NATIVE/'collision/physics.csv'),'continuous_collision_safety_validated':False})\nprint(f'Native collision evidence={COLLISION}',flush=True)\n"
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity = load(root/'retreat-identity.json')
    identity['files'] = {p:digest(p) for p in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve())})
    if measurement is not None:
        measurement = Path(measurement).resolve()
        previous = load(measurement/'submission.json')
        measured = load(measurement/'run/native/result.json')
        original = Path(previous['environment']['G2_OPERATING_HARNESS'])/'src/perception'
        for path in (runtime,module):
            if digest(path)!=digest(original/path.name):
                raise ValueError('Collision measurement code changed')
        for key in ('G2_OPERATING_RUNTIME','G2_OPERATING_SCENE','G2_OPERATING_PROTOCOL','G2_OPERATING_CONTAINER'):
            if spec['environment'][key]!=previous['environment'][key]:
                raise ValueError('Collision measurement environment changed')
        for path,checksum in load(measurement/'collision-identity.json')['files'].items():
            if str(Path(previous['environment']['G2_OPERATING_RUNTIME'])) in path and digest(path)!=checksum:
                raise ValueError('Collision runtime source changed')
        if measured['failure'] is not None or measured['trajectory_sha256']!=digest(measurement/'run/native/trajectory.csv'):
            raise ValueError('Collision measurement failed or changed')
        job = (measurement/'job_id.txt').read_text().strip()
        accounting = subprocess.check_output(['sacct','-j',job,'--format=JobID,State,ExitCode,ElapsedRaw','-P'],text=True)
        rows = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
        if not rows or any(row['State']!='COMPLETED' or row['ExitCode']!='0:0' for row in rows):
            raise ValueError('Collision measurement did not complete')
        elapsed = float(next(row for row in rows if row['JobID']==job)['ElapsedRaw'])
        steps = load(measurement/'run/native/configuration.json')['mission']['episode_length_steps']
        expected = elapsed-measured['elapsed_s']+measured['elapsed_s']/measured['steps']*steps
        if not 0<expected<float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S','1800')):
            raise ValueError('Collision run needs a separate long-run preflight')
        evidence = root/'configuration/collision-measurement.json'
        write(evidence,{'measurement':str(measurement),'result_sha256':digest(measurement/'run/native/result.json'),'accounting':accounting,'expected_s':expected,'steps':steps})
        spec['environment']['G2_ABORT_PROBE_STEPS']=str(steps)
        spec['expected_wall_s']=expected
        size['expected_probe_s']={'value':expected,'source':'derived','evidence':str(evidence)}
        write(sizepath,size)
        planpath=root/'configuration/plan.json';plan=load(planpath)
        plan['expected_wall_s']={'value':expected,'source':str(evidence)}
        plan['single_worker_profile']['unit_wall_s']={'value':expected,'source':str(evidence)}
        write(planpath,plan)
        comment=subprocess.check_output(['jwst-gpu-plan','comment',str(planpath)],text=True).strip()
        margin=float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
        if not math.isfinite(margin) or margin<=0:
            raise ValueError('Invalid scheduler headroom')
        spec['command']=[('--comment='+comment if item.startswith('--comment=') else '--time='+str(math.ceil(expected*(1+margin)/60)) if item.startswith('--time=') else item) for item in spec['command']]
        write(root/'submission.json',spec)
        identity['files']={p:digest(p) for p in identity['files']}
        identity['files'][str(evidence)]=digest(evidence)
    write(root/'collision-identity.json',identity)
    print(f'Native collision prepared attempt={root} submitted={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--measurement',type=Path)
    args=parser.parse_args();prepare(args.report,args.measurement)
