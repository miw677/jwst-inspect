"""Validate retained native arms without constructing a synthetic paired result."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import canonical, digest, install, load_json, verify_reference
from group3_frame_timing import journal
from independent_controls import checked
from native_nvml_activity import verify as verify_activity, steady_windows
from native_nvml_policy import recorded


REQUIRED_CHECKS = frozenset(('full_horizon', 'causal_delivery_and_guard', 'controls', 'sampled_state', 'original_activity'))


def run(attempt, role, inventory_root, output, *, gpu=True):
    """Audit one full arm while preserving failed scheduler and sampler outcomes."""
    from validate_live_delivery import audit_arm as audit_delivery
    from validate_native_guard import audit_arm as audit_guard
    from validate_native_controls import run as audit_controls
    from reconciled_native_safety import run as audit_safety
    attempt, inventory_root, output = map(lambda p:Path(p).resolve(),(attempt,inventory_root,output))
    native = attempt/'run/native'
    if output == native or native in output.parents:
        raise ValueError('Arm validation cannot write into retained native evidence')
    output.mkdir(parents=True,exist_ok=False)
    inventory = load_json(inventory_root/'receipt.json')
    if inventory['native']!=str(native) or digest(inventory_root/'inventory.csv')!=inventory['inventory_sha256']:
        raise ValueError('Arm inventory identity differs')
    admission = load_json(native/'admission.json')
    if role not in admission['protocol']['arms']:
        raise ValueError('Unknown enrolled arm')
    env = load_json(attempt/'submission.json')['environment']
    harness = Path(env['G2_OPERATING_HARNESS'])
    harness_receipt = load_json(harness/'harness.json')
    native_inputs = load_json(attempt/'run/native-inputs.json')
    if native_inputs['harness_sha256']!=digest(harness/'harness.json'):
        raise ValueError('Native harness binding changed')
    for path, expected in harness_receipt['files'].items():
        if digest(harness/path)!=expected:
            raise ValueError('Native harness contents changed')
    enrollment_path = checked(load_json(native/'operating-admission.json')['temporal_enrollment'])
    enrollment = load_json(enrollment_path)
    if Path(enrollment['native_root']).resolve()!=native:
        raise ValueError('Enrollment belongs to a different native run')
    registry = load_json(checked(enrollment['registry']))
    families = [row for row in registry['families'] if row['family_id']==enrollment['family_id']]
    if len(families)!=1:
        raise ValueError('Ambiguous family assignment')
    progress = journal(native/role/'progress')
    status = load_json(native/role/'native/status.json')
    horizon = admission['settings']['max_steps']
    checks = {'full_horizon':inventory['roles'][role]['capture_complete'] and len(progress)==horizon and status['saved_rows']==horizon and [r['step'] for r in progress]==list(range(1,horizon+1))}
    failures, details = {}, {}
    arm = native/role
    def check(name, action):
        try:
            details[name] = action()
            checks[name] = True
        except (ValueError, KeyError, FileNotFoundError) as error:
            failures[name] = {'type':type(error).__name__,'message':str(error)}
            checks[name] = False
            print(f'Independent arm check failed role={role} check={name} error={error}',flush=True)
    def delivery():
        with tempfile.TemporaryDirectory(dir=output) as scratch:
            summary, rows, requests = audit_delivery(arm,Path(scratch))
        guarded = audit_guard(arm,harness)
        expected = Counter(canonical({'request':r['request'],'response':r['response']}) for r in requests)
        ledger = [load_json(p) for p in (native/'model-ledger').glob('*.json')]
        actual = Counter(canonical({'request':r['request'],'response':r['response']}) for r in ledger if canonical({'request':r['request'],'response':r['response']}) in expected)
        if expected!=actual or len(guarded)!=len(requests) or any(r['finish_reason']!='completed' for r in ledger if canonical({'request':r['request'],'response':r['response']}) in expected):
            raise ValueError('Arm requests do not match retained model ledger and guard census')
        install(output/'delivery.json',{'summary':summary,'guarded_requests':len(guarded),'request_digests':[hashlib.sha256(key).hexdigest() for key in expected]})
        return summary
    check('causal_delivery_and_guard',delivery)
    def controls():
        report = audit_controls(native,output/'controls',role=role)
        if not report['exact_count_agreement'] or not report['all_onsets_crossed']:
            raise ValueError('Independent control count or onset gate failed')
        return report
    if gpu:
        check('controls',controls)
    else:
        checks['controls'] = None
    def safety():
        report = audit_safety(native,output/'safety',role=role)
        if not report['all_state_checks_passed'] or not all(r['sampled_safety_passed'] for r in report['roles'].values()):
            raise ValueError('Independent sampled-state audit failed')
        return report
    if gpu:
        check('sampled_state',safety)
    else:
        checks['sampled_state'] = None
    def activity():
        receipt = load_json(native/'process-activity/receipt.json')
        spans = [json.loads(line) for line in (arm/'factorial-activity/spans.jsonl').read_text().splitlines()]
        callback = load_json(arm/'factorial-activity/receipt.json')
        if callback['failed'] or callback['trace_sha256']!=digest(arm/'factorial-activity/spans.jsonl') or callback['spans']!=len(spans):
            raise ValueError('Arm callback interval receipt changed or failed')
        result = verify_activity(native/'process-activity',receipt,min(r['start_ns'] for r in spans),max(r['end_ns'] for r in spans),recorded(receipt)['collector_gap_limit_s'],int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES','2')),windows=steady_windows(spans,float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))))
        install(output/'activity.json',{'nvml':result,'sampler_completed':receipt['completed'],'sampler_failure':receipt['failure']})
        if not receipt['completed'] or receipt['failure'] or not result['qualified']:
            raise ValueError('Original sampler cleanup or arm freshness is unqualified')
        return {'qualified':True}
    check('original_activity',activity)
    with (inventory_root/'inventory.csv').open() as stream:
        census = list(csv.DictReader(stream))
    from tqdm import tqdm
    for row in tqdm(census,desc='Verify retained native bytes'):
        path=native/row['path']
        if not path.is_relative_to(native) or path.is_symlink() or path.stat().st_size!=int(row['bytes']) or digest(path)!=row['sha256']:
            raise ValueError('Retained native bytes changed since inventory')
    if {r['path'] for r in census}!={str(p.relative_to(native)) for p in native.rglob('*') if p.is_file()}:
        raise ValueError('Native file census changed')
    identity = {'family':enrollment['family_id'],'family_record':families[0],'enrollment_identity':enrollment['identity'],'controls':enrollment.get('controls'),'protocol':admission['protocol'],'settings':admission['settings'],'scene':admission['scene'],'runtime':admission['runtime'],'model_sha256':admission['model_sha256'],'native_sources':native_inputs['source'],'harness_sha256':native_inputs['harness_sha256']}
    refs=[inventory_root/'receipt.json',inventory_root/'inventory.csv',attempt/'run/native-inputs.json',harness/'harness.json',enrollment_path,Path(enrollment['registry']['path'])]
    refs += [p for p in output.rglob('*') if p.is_file()]
    refs += [harness/name for name in harness_receipt['files']]
    refs += [Path(__file__).resolve().parents[1]/'temporal'/name for name in ('validate_live_delivery.py','validate_native_guard.py','validate_native_controls.py','reconciled_native_safety.py','standoff_roundoff.py','native_nvml_activity.py','native_nvml_retry.py','native_nvml_verdicts.py','native_nvml_policy.py')]
    result={'schema':'g2_independent_arm_validation_v1','validation_stage':'complete' if gpu else 'metadata_only','pending_checks':[k for k,v in checks.items() if v is None],'role':role,'native':str(native),'job':inventory['job'],'scheduler':inventory['scheduler'],'identity':identity,'checks':checks,'failures':failures,'capture_reuse_accepted':all(checks.values()),'mission_success':inventory['roles'][role]['task_success'],'full_mission_accepted':False,'continuous_safety_proven':False,'implementation_sha256':digest(__file__),'dependencies':{str(p):digest(p) for p in refs},'inventory':str(inventory_root/'inventory.csv')}
    install(output/'receipt.json',result)
    print(f'Independent arm role={role} checks={checks} reuse_accepted={result["capture_reuse_accepted"]} output={output}',flush=True)
    return result
