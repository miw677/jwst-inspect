"""Validate modeled delivery against the complete retained native callback census."""
import os
from pathlib import Path
import time

import torch
from tqdm import tqdm

from camera_events import reference
from camera_timing import CameraTimingPolicy
from group3_frame_timing import collect, journal
from group3_sensor_profile import build_profile
from handoff import EventJournal, digest, install, load_json, verify_reference
from retained_quality import distribution, write_csv
from sensor_delivery import CameraDeliveryQueue
from sensor_effects import schedule_delivery


def diagnostic_settings(directory, *, period, horizon, source):
    """Declare arithmetic stress controls without presenting them as operating sensor settings."""
    cadence = int(os.environ.get('G2_DELIVERY_DIAGNOSTIC_GRID_NS', '1'))
    probability = float(os.environ.get('G2_DELIVERY_DIAGNOSTIC_LOSS', '0.5'))
    jitter_periods = int(os.environ.get('G2_DELIVERY_DIAGNOSTIC_JITTER_PERIODS', '2'))
    if cadence <= 0 or not 0 < probability < 1 or jitter_periods <= 0:
        raise ValueError('Delivery diagnostic controls must be positive with interior loss probability')
    base = {'sample_period_ns': cadence, 'sample_phase_ns': 0, 'latency_ns': 0,
            'latency_jitter_ns': 0, 'dropout_probability': 0.0}
    cases = {'identity': base, 'one_period': {**base, 'latency_ns': period},
             'jitter_loss': {**base, 'latency_ns': jitter_periods*period, 'latency_jitter_ns': jitter_periods*period, 'dropout_probability': probability},
             'all_loss': {**base, 'dropout_probability': 1.0},
             'pending': {**base, 'latency_ns': horizon+period},
             'sparse': {**base, 'sample_period_ns': jitter_periods*period, 'sample_phase_ns': 0}}
    protocol = directory/'diagnostic_protocol.json'
    install(protocol, {'schema': 'g2_delivery_diagnostic_protocol_v1', 'scope': 'Arithmetic controls on real captures, not calibrated operating sensor settings',
        'source': source, 'basis': 'Delay scale is the minimum recorded acquisition interval; pending delay exceeds the retained horizon; identity and all-loss are endpoint controls', 'cases': cases})
    paths = {}
    for name, parameters in cases.items():
        path = directory/f'{name}_settings.json'
        install(path, {'schema': 'g2_resolved_settings_v1', 'settings': {key: {'value': value, 'source': 'protocol',
            'evidence': {'path': str(protocol), 'sha256': digest(protocol)}, 'pointer': f'/cases/{name}/{key}',
            'units': 'probability' if key == 'dropout_probability' else 'ns',
            'reason': 'Explicit diagnostic stimulus, not a frozen mission sensor assumption'} for key, value in parameters.items()}})
        paths[name] = path
    return paths


def replay_case(root, output, rows, policy, settings):
    """Compare persistent chronological delivery with an independent batched timestamp oracle."""
    output.mkdir(parents=True, exist_ok=True)
    clock, camera = policy.document['clock'], policy.document['camera_id']
    epochs = torch.tensor([row['acquisition_ns'] for row in rows], device='cuda', dtype=torch.int64)
    model = schedule_delivery(epochs, settings_path=settings, channel_id=camera, reset_id=clock['reset_id'])
    cut = len(epochs)//2
    chunks = [schedule_delivery(epochs[:cut], settings_path=settings, channel_id=camera, reset_id=clock['reset_id']),
              schedule_delivery(epochs[cut:], settings_path=settings, channel_id=camera, reset_id=clock['reset_id'], previous_acquisition_ns=int(epochs[cut-1]))]
    for field in ('scheduled_arrival_ns', 'selected', 'dropped'):
        if not torch.equal(model[field], torch.cat([chunk[field] for chunk in chunks])):
            raise ValueError('Delivery timing changed across acquisition chunks')
    install(output/'model.json', model['provenance'])
    values = {name: model[name].cpu().tolist() for name in ('scheduled_arrival_ns', 'selected', 'dropped')}
    callbacks = journal(root/'clock')
    ready_sequences, receipts, schedules = [], [], []
    for index, row in enumerate(rows):
        receipt_path = root/row['receipt_path']
        receipt = load_json(receipt_path)
        ready_event = load_json(verify_reference(receipt['events'][-1], root))
        callback = load_json(verify_reference(ready_event['evidence'], root))
        ready = load_json(verify_reference(callback['epoch']['evidence'], root))
        ready_sequences.append(ready['sequence'])
        receipts.append(reference(receipt_path, root))
        path = output/f'schedule_{index}.json'
        install(path, {'schema': 'g2_camera_delivery_schedule_v1', 'image_id': row['image_id'],
            'acquisition_ns': row['acquisition_ns'], **{name: data[index] for name, data in values.items()},
            'model': reference(output/'model.json', output)})
        schedules.append(reference(path, output))
    callback_ns = torch.tensor([row['mission_ns'] for row in callbacks], device='cuda', dtype=torch.int64)
    callback_indices = torch.arange(len(callbacks), device='cuda', dtype=torch.int64)
    ready_indices = torch.tensor(ready_sequences, device='cuda', dtype=torch.int64)
    eligible = (callback_ns[None, :] >= model['scheduled_arrival_ns'][:, None]) & (callback_indices[None, :] >= ready_indices[:, None])
    first = torch.where(eligible, callback_indices[None, :], len(callbacks)).amin(dim=1)
    first_list = first.cpu().tolist()
    outcome = ['unsampled' if not values['selected'][i] else 'pending' if first_list[i] == len(callbacks) else 'dropped' if values['dropped'][i] else 'delivered' for i in range(len(rows))]
    expected_delivery = [callbacks[first_list[i]]['mission_ns'] if outcome[i] == 'delivered' else None for i in range(len(rows))]
    delivered = torch.tensor([value == 'delivered' for value in outcome], device='cuda', dtype=torch.bool)
    available = delivered[:, None] & (first[:, None] <= callback_indices[None, :])
    newest = torch.where(available, epochs[:, None], -1).argmax(dim=0).cpu().tolist()
    any_available = available.any(dim=0).cpu().tolist()
    identity = {'settings_sha256': digest(settings), 'model_sha256': digest(output/'model.json'), 'scope': 'Recorded callback replay; original camera receipts remain unchanged'}
    def open_queue():
        return CameraDeliveryQueue(output/'queue', source_root=root, schedule_root=output, clock=clock,
            camera_id=camera, mode='retained_callback_replay', identity=identity)
    decision_rows = []
    queue = open_queue()
    queue.restart_replay()
    try:
        for index, callback in enumerate(callbacks):
            ref = reference(root/f'clock/event_{index}.json', root)
            queue.advance(ref)
            for sample in (sample for sample, sequence in enumerate(ready_sequences) if sequence == index):
                queue.enqueue(receipts[sample], schedules[sample])
            queue.advance(ref)
            selection = queue.select(policy, require_alignment=False)
            expected = None
            if any_available[index]:
                sample = newest[index]
                expected = rows[sample]['image_id']
                age = callback['mission_ns']-rows[sample]['acquisition_ns']
                valid = age <= policy.document['max_age_ns']['value']
            else:
                valid = False
            if selection['image_id'] != expected or selection['valid'] != valid or (selection['asset'] is not None) != valid:
                raise ValueError('Delivery selection differs from independent causal timestamp oracle')
            decision_rows.append({'callback_sequence': index, 'mission_ns': callback['mission_ns'], 'image_id': selection['image_id'],
                'valid': selection['valid'], 'status': selection['status'], 'arrival_ns': selection['arrival_ns']})
            if index == len(callbacks)//2:
                before = queue.report()
                count = queue.count
                queue.close()
                queue = open_queue()
                queue.restart_replay(operations=count)
                if before != queue.report() or selection != queue.select(policy, require_alignment=False):
                    raise ValueError('Delivery restart changed pending packets or selected observation')
        report = queue.report()
        if queue.count != len(list(queue.journal.events())):
            raise ValueError('Delivery journal contains events outside the complete replay')
    finally:
        queue.close()
    with open_queue() as resumed:
        if report != resumed.report():
            raise ValueError('Completed queue replay changed modeled outcomes')
    records = []
    for index, (actual, row) in enumerate(zip(report, rows, strict=True)):
        if actual['status'] != outcome[index] or actual['delivery_ns'] != expected_delivery[index]:
            raise ValueError('Modeled delivery differs from first eligible recorded callback')
        records.append({**{key: value for key, value in actual.items() if key != 'callback'},
            'capture_wall_ns': row['capture_wall_ns'], 'inference_wall_ns': row['inference_wall_ns'],
            'queue_overshoot_ns': None if actual['delivery_ns'] is None else actual['delivery_ns']-max(actual['scheduled_arrival_ns'], actual['source_ready_ns'])})
    write_csv(output/'deliveries.csv', records)
    write_csv(output/'decisions.csv', decision_rows)
    delivered_times = [row['delivery_ns']-row['acquisition_ns'] for row in records if row['delivery_ns'] is not None]
    overshoot = [row['queue_overshoot_ns'] for row in records if row['queue_overshoot_ns'] is not None]
    delivery_order = sorted((index for index, status in enumerate(outcome) if status == 'delivered'), key=lambda index: (first_list[index], index))
    reordered = sum(index < max(delivery_order[:position], default=-1) for position, index in enumerate(delivery_order))
    summary = {'captures': len(rows), 'callbacks': len(callbacks), 'decisions': len(decision_rows),
        'counts': {status: outcome.count(status) for status in ('delivered', 'dropped', 'pending', 'unsampled')},
        'modeled_delay_ns': distribution(torch.tensor(delivered_times, device='cuda', dtype=torch.int64)),
        'queue_overshoot_ns': distribution(torch.tensor(overshoot, device='cuda', dtype=torch.int64)),
        'restart_passed': True, 'chunk_invariance_passed': True, 'oracle_passed': True, 'future_exposures': 0,
        'out_of_order_deliveries': reordered,
        'native_delivery_measured': False, 'sensor_calibrated': False}
    install(output/'summary.json', summary)
    return summary


def run(input_root, source_root, output):
    """Retain all native captures and controls with immutable source and output identities."""
    start = time.monotonic()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or int(os.environ.get('SLURM_NTASKS', '1')) != 1:
        raise ValueError('Delivery validation requires one scheduled GPU task')
    input_root, source_root, output = (Path(path).resolve() for path in (input_root, source_root, output))
    rows, provenance = collect(input_root, source_root)
    profile = build_profile(input_root, rows, provenance)
    identity = {'schema': 'g2_sensor_delivery_validation_v1', 'provenance': provenance,
        'revision': os.environ['G2_DELIVERY_REVISION'], 'seed': int(os.environ.get('G2_SENSOR_SEED', '50')),
        'knobs': {name: os.environ.get(name, default) for name, default in (('G2_DELIVERY_DIAGNOSTIC_GRID_NS', '1'), ('G2_DELIVERY_DIAGNOSTIC_LOSS', '0.5'), ('G2_DELIVERY_DIAGNOSTIC_JITTER_PERIODS', '2'), ('G2_QUALITY_QUANTILE', '0.95'))},
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'code': {path.name: digest(path) for path in Path(__file__).parent.glob('*.py')}}
    with EventJournal(output, identity):
        if (output/'completion.json').exists():
            completion = load_json(output/'completion.json')
            for name, checksum in completion['artifacts'].items():
                if digest(output/name) != checksum:
                    raise ValueError(f'Delivery cache changed: {name}')
            print(f'Cache hit delivery={output} age_s={time.time()-(output/"completion.json").stat().st_mtime} saved_s={completion["summary"]["elapsed_s"]}', flush=True)
            return completion['summary']
        summaries = {}
        for role in tqdm(list(provenance['arms']), desc='Validate complete camera roles'):
            role_rows = [row for row in rows if row['role'] == role]
            role_output = output/role
            role_output.mkdir(parents=True, exist_ok=True)
            epochs = torch.tensor([row['acquisition_ns'] for row in role_rows], device='cuda', dtype=torch.int64)
            period = int(torch.diff(epochs).min())
            settings = diagnostic_settings(role_output, period=period, horizon=provenance['arms'][role]['last_mission_ns'], source=provenance)
            policy = CameraTimingPolicy(profile['profiles'][role]['timing_policy'])
            summaries[role] = {}
            for name, path in tqdm(list(settings.items()), desc=f'Delivery controls {role}'):
                print(f'Delivery case start role={role} case={name} captures={len(role_rows)}', flush=True)
                summaries[role][name] = replay_case(input_root/role, role_output/name, role_rows, policy, path)
                print(f'Delivery case complete role={role} case={name} result={summaries[role][name]}', flush=True)
        install(output/'source_profile.json', profile)
        torch.cuda.synchronize()
        summary = {'schema': identity['schema'], 'passed': True, 'roles': summaries, 'captures': len(rows),
            'job': os.environ['SLURM_JOB_ID'], 'native_source_job': provenance['native_job'], 'elapsed_s': time.monotonic()-start,
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'effective_gpu_processes': 1,
            'effective_batch': 'All role acquisitions against all recorded callbacks; chronological journal writes remain ordered',
            'sensor_calibrated': False, 'native_delivery_measured': False, 'operational_ready': False,
            'qualification': 'Modeled timing replay over real native capture and physics-clock evidence; diagnostic controls do not freeze operating settings or complete mission sequences'}
        install(output/'summary.json', summary)
        artifacts = {str(path.relative_to(output)): digest(path) for path in output.rglob('*') if path.is_file() and path.name != '.writer.lock'}
        install(output/'completion.json', {'summary': summary, 'artifacts': artifacts})
        print(f'Delivery validation complete captures={len(rows)} elapsed_s={summary["elapsed_s"]} output={output}', flush=True)
        return summary
