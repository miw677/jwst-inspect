"""Audit actual native delivery, inference requests and controller receipts together."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import tempfile

from camera_events import read_camera_receipt, reference
from camera_timing import CameraTimingPolicy
from group3_frame_timing import audit_clock, journal
from handoff import canonical, digest, install, integer, keys, load_json, verify_reference
from sensor_delivery import CameraDeliveryQueue


def epoch(row, root, clock):
    path = verify_reference(row['evidence'], root)
    actual = load_json(path)
    sequence = integer(actual['sequence'], 'native epoch sequence')
    if path != (root / f'clock/event_{sequence}.json').resolve():
        raise ValueError('Callback epoch is outside the audited native clock journal')
    if actual['clock'] != clock or row['clock'] != clock or actual['mission_ns'] != row['mission_ns']:
        raise ValueError('Delivery decision changed its native clock')
    return actual


def latency_breakdown(epochs):
    """Keep callback wall durations separate from simulation advancement."""
    phases = ('acquisition', 'arrival', 'selection', 'ready', 'decision')
    keys(epochs, phases, 'latency epochs')
    rows = [epochs[name] for name in phases]
    for row in rows:
        for name in ('sequence', 'mission_ns', 'wall_monotonic_ns'):
            integer(row[name], f'latency {name}')
        if row['clock'] != rows[0]['clock']:
            raise ValueError('Latency endpoints belong to different clock resets')
    for left, right in zip(rows, rows[1:]):
        if any(left[name] > right[name] for name in ('sequence', 'mission_ns', 'wall_monotonic_ns')):
            raise ValueError('Latency callback epochs regressed')
    result = {f'{phase}_epoch_sequence': epochs[phase]['sequence'] for phase in phases}
    for start, end in (*zip(phases, phases[1:]), ('acquisition', 'decision')):
        for domain, field in (('wall', 'wall_monotonic_ns'), ('simulation', 'mission_ns')):
            result[f'{start}_to_{end}_{domain}_ns'] = epochs[end][field]-epochs[start][field]
    return result


def callback_latency(receipt, decision, *, root, clock):
    """Bind measured durations to selected-image callbacks in the audited clock journal."""
    epochs = {}
    capture = None
    for phase, ref in zip(('acquisition', 'arrival', 'ready'), receipt['events'], strict=True):
        event = load_json(verify_reference(ref, root))
        callback = load_json(verify_reference(event['evidence'], root))
        reading = epoch(callback['epoch'], root, clock)
        if callback['phase'] != phase or reading['mission_ns'] != receipt[f'{phase}_ns']:
            raise ValueError('Latency callback differs from the selected receipt phase')
        if phase == 'acquisition':
            capture = callback['capture']
        elif callback['capture'] != capture or callback['image_id'] != receipt['image_id']:
            raise ValueError('Latency callbacks belong to different captures')
        if phase == 'ready' and callback.get('readiness_kind') != 'model_completed':
            raise ValueError('Latency requires actual model completion')
        epochs[phase] = reading
    epochs['selection'] = epoch(decision['selection_epoch'], root, clock)
    epochs['decision'] = epoch(decision['decision_epoch'], root, clock)
    return latency_breakdown(epochs)


def check_selection(decision, expected, consumed):
    """Refuse early selection and duplicate inference using the retained callback state."""
    if expected != decision['selection']:
        raise ValueError('Recorded decision differs from available causal packets')
    image_id = expected['image_id'] if expected['valid'] else None
    expected_call = image_id is not None and image_id not in consumed
    if decision['model_called'] != expected_call:
        raise ValueError('Model ran on an unavailable image or recomputed a completed image')
    return image_id, expected_call


def check_request(request, *, receipt, arrival_ns, decision_ns, root):
    """Bind the complete RGB request envelope to its selected causal capture."""
    keys(request, ('observation_id', 'acquisition_ns', 'arrival_ns', 'image'), 'Model request')
    keys(request['image'], ('path', 'sha256', 'bytes'), 'Model image reference')
    acquisition = integer(request['acquisition_ns'], 'request acquisition_ns')
    arrival = integer(request['arrival_ns'], 'request arrival_ns')
    decision = integer(decision_ns, 'selection decision_ns')
    integer(arrival_ns, 'selected arrival_ns')
    size = integer(request['image']['bytes'], 'image bytes')
    if request['observation_id'] != receipt['image_id']:
        raise ValueError('Model observation identity differs from the selected capture')
    if acquisition != receipt['acquisition_ns'] or arrival != arrival_ns or not acquisition <= arrival <= decision:
        raise ValueError('Model request used future or altered timestamps')
    path = verify_reference(receipt['asset'], root)
    if request['image']['path'] != str(path) or request['image']['sha256'] != receipt['asset']['sha256']:
        raise ValueError('Model request used another image')
    if size <= 0 or size != path.stat().st_size:
        raise ValueError('Model image byte count differs from the selected capture')
    return hashlib.sha256(canonical(request)).hexdigest()


def audit_arm(root, scratch):
    """Replay recorded callbacks without invoking the simulator or model again."""
    clock, _, clock_summary = audit_clock(root)
    producer = load_json(root / 'delivery/decisions/identity.json')
    if producer['implementation_sha256'] != digest(Path(__file__).with_name('live_sensor_delivery.py')):
        raise ValueError('Live adapter changed since native execution')
    spec = load_json(producer['specification'])
    if digest(producer['specification']) != producer['specification_sha256']:
        raise ValueError('Live delivery specification changed')
    policy = CameraTimingPolicy(load_json(root / 'delivery/policy.json'))
    if policy.document['max_age_ns'] != spec['max_age_ns'] or policy.document['alignment_budget_ns'] != spec['alignment_budget_ns']:
        raise ValueError('Native delivery changed the declared timing policy')
    identity = load_json(root / 'delivery/queue/identity.json')
    if identity['mode'] != 'native_callback' or identity['producer'] != producer:
        raise ValueError('Native delivery lacks its execution identity')
    operations = journal(root / 'delivery/queue')
    decisions = journal(root / 'delivery/decisions')
    actions = journal(root / 'actions')
    progress = journal(root / 'progress')
    if not decisions or len(actions) != len(decisions)*2 or len(progress) != len(decisions):
        raise ValueError('Delivery and native action censuses differ')
    sources = {}
    for path in (root / 'source_camera').glob('capture_*.json'):
        receipt = read_camera_receipt(reference(path, root), root=root, clock=clock)
        if receipt['image_id'] in sources:
            raise ValueError('Native source image was repeated')
        callbacks = [load_json(verify_reference(load_json(verify_reference(ref, root))['evidence'], root)) for ref in receipt['events']]
        for callback in callbacks:
            epoch(callback['epoch'], root, clock)
            pair = load_json(verify_reference(callback['capture'], root))
            for image in pair['images'].values():
                verify_reference(image, root)
            frame = load_json(verify_reference(pair['restricted_frame'], root))
            if frame['source_camera_prim'] != policy.document['camera_id'] or receipt['asset'] not in pair['images'].values():
                raise ValueError('Native source capture changed camera or paired image')
        if callbacks[-1].get('inference_completed') is not False or callbacks[-1].get('readiness_kind') != 'source_image_prepared':
            raise ValueError('Source preparation was presented as model completion')
        sources[receipt['image_id']] = receipt
    if len(sources)*3 != len(journal(root / 'source_camera')) or len(sources) != sum(row['captured'] for row in progress):
        raise ValueError('Source captures are missing from their callback census')
    rows, requests, consumed, operation_index = [], [], set(), 0
    with CameraDeliveryQueue(scratch / root.name, source_root=root, schedule_root=root, clock=clock,
                             camera_id=identity['camera_id'], mode='retained_callback_replay', identity=producer) as queue:
        for decision, action in zip(decisions, actions[::2], strict=True):
            select_epoch = epoch(decision['selection_epoch'], root, clock)
            finish_epoch = epoch(decision['decision_epoch'], root, clock)
            if finish_epoch['sequence'] < select_epoch['sequence']:
                raise ValueError('Decision preceded delivery selection')
            while operation_index < len(operations):
                operation = operations[operation_index]
                operation_index += 1
                if operation['operation'] == 'enqueue':
                    queue.enqueue(**operation['payload'])
                elif operation['operation'] == 'advance':
                    queue.advance(operation['payload']['callback'])
                    if operation['payload']['callback'] == decision['selection_epoch']['evidence']:
                        break
                else:
                    raise ValueError('Unknown native delivery operation')
            else:
                raise ValueError('Decision has no preceding delivery callback')
            selected = queue.select(policy, require_alignment=spec['require_alignment'])
            selected['execution_mode'] = 'native_callback'
            image_id, expected_call = check_selection(decision, selected, consumed)
            bound, request_sha256, latency = None, None, None
            if image_id is not None:
                key = hashlib.sha256(canonical(image_id)).hexdigest()
                bound = load_json(root / 'inference' / f'belief_{key}.json')
                receipt = read_camera_receipt(bound['camera_receipt'], root=root, clock=clock)
                original = sources[image_id]
                if receipt['image_id'] != image_id or receipt['asset'] != original['asset'] or receipt['acquisition_ns'] != original['acquisition_ns'] or receipt['arrival_ns'] != selected['arrival_ns']:
                    raise ValueError('Inference changed the acquired image or modeled delivery')
                if expected_call:
                    consumed.add(image_id)
                    prediction = load_json(verify_reference(bound['prediction'], root))
                    request = prediction['request']
                    request_sha256 = check_request(request, receipt=original, arrival_ns=selected['arrival_ns'],
                                                   decision_ns=select_epoch['mission_ns'], root=root)
                    if bound['belief']['observation_id'] != image_id or prediction['response']['observation_id'] != image_id:
                        raise ValueError('Model response or controller belief changed the selected observation identity')
                    requests.append(prediction)
                    ready = load_json(verify_reference(load_json(verify_reference(receipt['events'][-1], root))['evidence'], root))
                    ready_epoch = epoch(ready['epoch'], root, clock)
                    if ready.get('readiness_kind') != 'model_completed' or not select_epoch['sequence'] <= ready_epoch['sequence'] <= finish_epoch['sequence']:
                        raise ValueError('Inference completion lies outside its actual native decision')
                    latency = callback_latency(receipt, decision, root=root, clock=clock)
                if not policy.select(receipt, finish_epoch['mission_ns'], clock=clock, camera_id=identity['camera_id'], require_alignment=spec['require_alignment'])['valid']:
                    bound = None
            expected_id = bound['belief']['observation_id'] if bound else None
            before = action['payload']
            if decision['received_image_id'] != expected_id or before['belief'] != (bound['belief'] if bound else None):
                raise ValueError('Controller received an unavailable or different belief')
            if decision['belief_receipt'] != (bound['camera_receipt'] if bound else None) or (decision['episode'], decision['step']) != (before['episode'], before['step']):
                raise ValueError('Delivery receipt belongs to another decision')
            if epoch(before['epoch'], root, clock)['sequence'] < finish_epoch['sequence']:
                raise ValueError('Controller acted before its delivery decision')
            rows.append({'step': decision['step'], 'status': selected['status'], 'acquisition_ns': sources[image_id]['acquisition_ns'] if image_id else None,
                         'modeled_arrival_ns': selected['arrival_ns'], 'decision_ns': finish_epoch['mission_ns'],
                         'model_called': expected_call, 'received': bound is not None, 'reused': bound is not None and not expected_call,
                         'inference_request_sha256': request_sha256, 'callback_latency': latency})
        outcome = load_json(root / 'delivery/outcomes.json')
        if operation_index != len(operations) or set(queue.state['packets']) != set(sources) or outcome['packets'] != queue.report():
            raise ValueError('Queue outcome omitted or changed recorded source packets')
        if outcome['decisions'] != len(decisions) or outcome['inferences'] != len(consumed) or not outcome['native_callback_execution']:
            raise ValueError('Native delivery completion census differs')
        if len(list((root / 'inference').glob('prediction_*.json'))) != len(consumed):
            raise ValueError('Unselected image reached the model')
        counts = dict(Counter(packet['status'] for packet in queue.report()))
    return {'captures': len(sources), 'decisions': len(rows), 'inferences': len(consumed), 'packet_status': counts,
            'decision_status': dict(Counter(row['status'] for row in rows)), 'reused': sum(row['reused'] for row in rows),
            'delayed_inferences': sum(row['model_called'] and row['modeled_arrival_ns'] > row['acquisition_ns'] for row in rows),
            'clock': clock_summary}, rows, requests


def run(root, output, *, require_inference=True):
    """Verify every native arm and the whole unfiltered model-call ledger."""
    root, output = Path(root).resolve(), Path(output).resolve()
    native = load_json(root / 'result.json')
    review = load_json(root / 'review/report.json')
    if not native['runtime_executed'] or not review['recorded_lineage_verified']:
        raise ValueError('Live delivery requires completed native execution and action lineage review')
    for name, checksum in review['input_files'].items():
        if digest(root / name) != checksum:
            raise ValueError('Reviewed native action evidence changed')
    output.mkdir(parents=True, exist_ok=True)
    reports, predictions, all_rows = {}, [], {}
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        for role in native['arms']:
            reports[role], all_rows[role], calls = audit_arm(root / role, Path(temporary))
            predictions.extend(calls)
    ledger = [load_json(path) for path in (root / 'model-ledger').glob('*.json')]
    expected = Counter(canonical({'request': row['request'], 'response': row['response']}) for row in predictions)
    actual = Counter(canonical({'request': row['request'], 'response': row['response']}) for row in ledger)
    if (require_inference and not ledger) or expected != actual or any(row['finish_reason'] != 'completed' for row in ledger):
        raise ValueError('Native model ledger differs from the selected delivered-image census')
    inputs = {str(path.relative_to(root)): digest(path) for path in root.rglob('*.json')}
    result = {'schema': 'g2_live_delivery_audit_v1', 'roles': reports, 'model_calls': len(ledger), 'input_files': inputs,
              'implementation_sha256': digest(__file__), 'passed': True, 'premature_model_calls': 0,
              'request_boundary': 'g2_rgb_request_boundary_v1',
              'request_boundary_scope': 'Complete recorded RGB request envelopes and selected capture identity; metadata references are not model tensor features; no new inference or whole-controller observation-only claim',
              'forbidden_input_fields': 0, 'sensor_calibrated': False, 'operational_ready': False,
              'pilot_accepted': False, 'dynamics_validated': False}
    timings = [{'role': role, 'step': row['step'], 'inference_request_sha256': row['inference_request_sha256'],
                **row['callback_latency']} for role, rows in all_rows.items() for row in rows if row['model_called']]
    if len(timings) != len(ledger):
        raise ValueError('Callback timing census differs from actual model calls')
    result['callback_timing'] = {'measured_calls': len(timings),
        'paused_simulation_calls': sum(row['selection_to_ready_simulation_ns'] == 0 for row in timings),
        'selection_to_ready_wall_ns': {'min': min((row['selection_to_ready_wall_ns'] for row in timings), default=None),
                                       'max': max((row['selection_to_ready_wall_ns'] for row in timings), default=None)},
        'qualification': 'Host callback intervals include dispatch, inference and persistence overhead; not GPU kernel time, physical transport latency or real-time flight performance'}
    install(output/'callback_timing.json', {'schema': 'g2_callback_latency_v1', 'rows': timings,
                                           'qualification': result['callback_timing']['qualification']})
    tables = {**all_rows, **({'callback_timing': timings} if timings else {})}
    for role, rows in tables.items():
        rows = [{key: value for key, value in row.items() if key != 'callback_latency'} for row in rows]
        with tempfile.NamedTemporaryFile(mode='w', dir=output, delete=False, newline='') as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        target = output / f'{role}.csv'
        if target.exists() and digest(target) != digest(temporary):
            temporary.unlink()
            raise ValueError('Completed native delivery CSV changed')
        temporary.replace(target)
    install(output / 'summary.json', result)
    print(f'Native delivery audit passed={result["passed"]} calls={len(ledger)} roles={reports} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)
