"""Recover retained prefix validation with an explicitly bound active-source identity."""
from pathlib import Path
import tempfile

from factorial_activity_admission import qualify
from handoff import digest, install, load_json
from validate_live_delivery import audit_arm
from validate_native_guard import audit_arm as guard_arm
from validate_native_controls import run as controls
from reconciled_native_safety import run as safety
from retained_warmup import verify as verify_warmup


def run(attempt, output, *, warmup_identity):
    """Require actual delivery, control, state and activity proof for a sizing point."""
    attempt, output = Path(attempt), Path(output)
    native=attempt/'run/native'
    result=load_json(native/'arm-result.json')
    role=result['role']
    warmup=verify_warmup(attempt,role,warmup_identity)
    size=load_json(attempt/'configuration/sizing.json')
    harness=Path(size['native_harness']['path']).parent
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        delivery, rows, requests=audit_arm(native/role,Path(scratch))
    guards=guard_arm(native/role,harness)
    control=controls(native,output/'controls',role=role)
    state=safety(native,output/'safety',role=role)
    activity=qualify(attempt,output/'activity.json',role=role)
    threading=load_json(native/'threading.json')
    requested=size['task_threads']['value']
    checks={'delivery':len(guards)==len(requests), 'controls':control['exact_count_agreement'],
            'state':state['all_state_checks_passed'] and all(r['sampled_safety_passed'] for r in state['roles'].values()),
            'activity':activity['qualified'], 'threads':threading['requested']==requested and all(v==requested for v in threading['detected'].values()),
            'decisions':result['decisions']==size['probe_steps']['value']}
    if warmup['required']:
        checks['warmup']=warmup['qualified']
    if size.get('timeline'):
        checks['unprofiled_operating_point']=False
    elapsed=result['native_outcome']['elapsed_s']
    if elapsed<=0:
        raise ValueError('Native arm elapsed time must be positive')
    report={'schema':'g2_separate_arm_measurement_v1','checks':checks,'qualified':all(checks.values()),'role':role,
            'threads':requested,'decisions':result['decisions'],'elapsed_s':elapsed,'throughput':result['decisions']/elapsed,
            'activity':activity,'delivery':delivery,'warmup':warmup,'sources':size['source_tree'],'harness_sha256':size['native_harness']['sha256'],
            'native_files':{str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()},
            'implementation_sha256':digest(__file__),'full_mission_accepted':False}
    install(output/'receipt.json',report)
    print(f'Separate arm measurement qualified={report["qualified"]} checks={checks} throughput={report["throughput"]} output={output}',flush=True)
    return report
