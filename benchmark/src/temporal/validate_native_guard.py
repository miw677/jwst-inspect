"""Bind prospective inference guards to newly executed native decisions and model calls."""
from collections import Counter
import hashlib
from pathlib import Path

from camera_events import read_camera_receipt
from group3_frame_timing import journal
from handoff import canonical, digest, install, load_json, verify_reference
from validate_live_delivery import check_request, epoch, run as audit_delivery


def audit_arm(root, harness):
    """Require every native inference to have its matching earlier guard record."""
    root, harness = Path(root).resolve(), Path(harness).resolve()
    camera = load_json(root / 'camera/identity.json')
    clock = camera['clock']
    identity = load_json(root / 'inference/identity.json')
    if identity['implementation_sha256'] != digest(harness / 'src/perception/live_action.py'):
        raise ValueError('Native inference did not use the guarded session export')
    if identity['producer']['launcher_sha256'] != digest(harness / 'src/perception/run_group3_pilot.py'):
        raise ValueError('Native inference used another pilot launcher')
    guard = root / 'inference/guard'
    expected = {'schema': 'g2_live_inference_guard_v1', 'clock': clock,
                'camera_identity_sha256': digest(root / 'camera/identity.json'),
                'implementation_sha256': digest(Path(__file__).with_name('live_inference_guard.py')),
                'validator_sha256': digest(Path(__file__).with_name('validate_live_delivery.py'))}
    if load_json(guard / 'identity.json') != expected:
        raise ValueError('Guard identity differs from the native camera or checked implementation')
    decisions = [row for row in journal(root / 'delivery/decisions') if row['model_called']]
    rows = journal(guard)
    if not decisions or len(rows) != len(decisions):
        raise ValueError('Native model and guard journal censuses differ or are empty')
    checked = []
    for decision, row in zip(decisions, rows, strict=True):
        if row['status'] != 'accepted' or len(row['requests']) != 1:
            raise ValueError('Native per-decision inference lacks one accepted request')
        request = row['requests'][0]
        image_id = decision['selection']['image_id']
        key = hashlib.sha256(canonical(image_id)).hexdigest()
        belief = load_json(root / 'inference' / f'belief_{key}.json')
        prediction = load_json(verify_reference(belief['prediction'], root))
        receipt = read_camera_receipt(belief['camera_receipt'], root=root, clock=clock)
        selected = epoch(decision['selection_epoch'], root, clock)
        guarded = epoch(row['epoch'], root, clock)
        ready_callback = load_json(verify_reference(load_json(verify_reference(receipt['events'][-1], root))['evidence'], root))
        ready = epoch(ready_callback['epoch'], root, clock)
        if any(not selected[name] <= guarded[name] <= ready[name] for name in ('sequence', 'mission_ns', 'wall_monotonic_ns')):
            raise ValueError('Guard epoch lies outside native selection and model completion')
        checksum = check_request(request, receipt=receipt, arrival_ns=decision['selection']['arrival_ns'],
                                 decision_ns=guarded['mission_ns'], root=root)
        if request != prediction['request'] or row['request_sha256'] != [checksum] or request['observation_id'] != image_id:
            raise ValueError('Guard request differs from the native model prediction')
        checked.append({'image_id': image_id, 'step': decision['step'], 'request_sha256': checksum,
                        'guard_sequence': row['sequence'], 'selection_epoch': selected['sequence'],
                        'guard_epoch': guarded['sequence'], 'ready_epoch': ready['sequence']})
    return checked


def run(native, harness, output):
    """Audit the complete live guard census without upgrading mission acceptance."""
    native, harness, output = (Path(p).resolve() for p in (native, harness, output))
    manifest = load_json(harness / 'harness.json')
    if manifest.get('guard_adapter_sha256') != digest(Path(__file__).with_name('live_inference_guard.py')):
        raise ValueError('Pilot export does not bind the current inference guard')
    for name, checksum in manifest['files'].items():
        if digest(harness / name) != checksum:
            raise ValueError('Guarded pilot export changed after preparation')
    output.mkdir(parents=True, exist_ok=True)
    delivery = audit_delivery(native, output / 'delivery')
    roles = {role: audit_arm(native / role, harness) for role in load_json(native / 'result.json')['arms']}
    expected = Counter(row['request_sha256'] for rows in roles.values() for row in rows)
    calls = [load_json(p) for p in (native / 'model-ledger').glob('*.json')]
    actual = Counter(hashlib.sha256(canonical(row['request'])).hexdigest() for row in calls)
    if actual != expected or any(row['finish_reason'] != 'completed' for row in calls):
        raise ValueError('Actual model ledger differs from the accepted guard census')
    receipt = {'schema': 'g2_native_guard_acceptance_v1', 'passed': True, 'roles': roles,
               'model_calls': len(calls), 'guarded_requests': sum(expected.values()),
               'native_result_sha256': digest(native / 'result.json'), 'harness_sha256': digest(harness / 'harness.json'),
               'implementation_sha256': digest(__file__), 'delivery_sha256': digest(output / 'delivery/summary.json'),
               'new_native_execution': True, 'full_mission_accepted': False, 'sensor_calibrated': False,
               'whole_controller_observation_only': False,
               'source_files': {str(p.relative_to(native)): digest(p) for p in native.rglob('*.json')}}
    install(output / 'receipt.json', receipt)
    print(f'Native guard verified requests={receipt["guarded_requests"]} model_calls={len(calls)} roles={len(roles)} receipt={output/"receipt.json"}', flush=True)
    return receipt
