"""Exercise the guarded live session on retained native captures with real CUDA inference."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

from camera_events import CameraRecorder, reference
from group3_frame_timing import audit_clock, journal
from handoff import canonical, digest, install, load_json
from native_projection_telemetry import NativeTelemetry


def refusals(session, request, ledger):
    """Prove rejected real request mutations never enter the actual model ledger."""
    mutations = {}
    for label, field, value in (
        ('privileged_top_level', 'truth', True), ('future_arrival', 'arrival_ns', request['arrival_ns'] + 1),
        ('boolean_timestamp', 'acquisition_ns', True), ('wrong_identity', 'observation_id', request['observation_id'] + ':wrong')):
        changed = copy.deepcopy(request)
        changed[field] = value
        mutations[label] = [changed]
    for label, field, value in (
        ('privileged_image_field', 'truth', True), ('wrong_image_hash', 'sha256', request['image']['sha256'][::-1]),
        ('boolean_image_size', 'bytes', True), ('wrong_image_size', 'bytes', request['image']['bytes'] + 1)):
        changed = copy.deepcopy(request)
        changed['image'][field] = value
        mutations[label] = [changed]
    mutations['partial_batch'] = [copy.deepcopy(request), mutations['privileged_top_level'][0]]
    mutations['duplicate_batch'] = [copy.deepcopy(request), copy.deepcopy(request)]
    outcomes = []
    for label, requests in mutations.items():
        before = {p.name: digest(p) for p in ledger.glob('*.json')}
        try:
            session.infer_requests(requests)
        except (ValueError, KeyError) as error:
            after = {p.name: digest(p) for p in ledger.glob('*.json')}
            if before != after:
                raise ValueError('A refused request reached the model') from error
            outcomes.append({'case': label, 'error': str(error), 'model_ledger_unchanged': True})
        else:
            raise ValueError(f'Guard accepted forbidden request case={label}')
    return outcomes


def run(native, output, harness, sizing):
    """Measure real model execution without claiming a new simulator flight."""
    import sys
    if (output / 'receipt.json').exists():
        completed = load_json(output / 'receipt.json')
        if completed['source_sha256'] != digest(__file__) or completed['native_root'] != str(native):
            raise ValueError('Completed guard proof has a different source identity')
        for name, checksum in completed['artifacts'].items():
            if digest(output / name) != checksum:
                raise ValueError('Completed guard proof changed')
        if completed['sizing_sha256'] != digest(sizing) or completed['harness_sha256'] != digest(harness / 'harness.json'):
            raise ValueError('Completed guard proof has a different launch identity')
        print(f'Guard proof cache hit path={output} saved_ns={completed["elapsed_ns"]}', flush=True)
        return completed
    sys.path.insert(0, str(harness / 'src/perception'))
    from action_model import ComponentModel
    from live_action import LiveActionSession
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Guard verification requires Slurm')
    started = time.monotonic_ns()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('Guard verification requires exactly one allocated GPU')
    uuid = subprocess.check_output(['nvidia-smi', f'--id={visible}', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    plan = load_json(sizing)
    for name, checksum in plan['source_files'].items():
        if digest(Path(__file__).resolve().parents[3] / name) != checksum:
            raise ValueError(f'Guard proof source changed after sizing: {name}')
    if uuid != plan['gpu_uuid']['value']:
        raise ValueError(f'Allocation identity mismatch detected={uuid} configured={plan["gpu_uuid"]["value"]}')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    budget = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
    if budget < plan['expected_peak_vram_mib']['value']:
        raise ValueError('Allocation cannot fit the measured model peak')
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError('CUDA does not expose exactly the granted GPU')
    torch.cuda.set_per_process_memory_fraction(budget * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(int(os.environ.get('SEED', '50')))
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_json(harness / 'harness.json')
    for name, checksum in manifest['files'].items():
        if digest(harness / name) != checksum:
            raise ValueError('Guarded harness changed before execution')
    if manifest.get('guard_adapter_sha256') != digest(Path(__file__).with_name('live_inference_guard.py')):
        raise ValueError('Harness does not bind the current guard')
    if manifest.get('guard_validator_sha256') != digest(Path(__file__).with_name('validate_live_delivery.py')):
        raise ValueError('Guard validator changed after harness export')
    original = load_json(native / 'review/report.json')
    for name, checksum in original['input_files'].items():
        if digest(native / name) != checksum:
            raise ValueError('Retained native input changed')
    ledger = output / 'model-ledger'
    phase_times, checks, accepted, cached = {}, [], [], []
    install(output / 'allocation.json', {'job_id': os.environ['SLURM_JOB_ID'], 'uuid': uuid, 'budget_mib': budget,
        'device': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'torch': torch.__version__,
        'sizing_sha256': digest(sizing), 'harness_sha256': digest(harness / 'harness.json'),
        'co_tenants': subprocess.check_output(['nvidia-smi', f'--id={uuid}', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader'], text=True)})
    print(f'Guard allocation uuid={uuid} device={torch.cuda.get_device_name()} budget_mib={budget} output={output}', flush=True)
    telemetry_path = output / f'telemetry_{len(list(output.glob("telemetry_*.jsonl")))}.jsonl'
    with NativeTelemetry(uuid, telemetry_path, budget) as telemetry:
        phase = time.monotonic_ns()
        model = ComponentModel(harness / 'configs/g2_23_model.json', ledger)
        phase_times['model_load_ns'] = time.monotonic_ns() - phase
        for role in load_json(native / 'result.json')['arms']:
            phase = time.monotonic_ns()
            root = output / role
            if not root.exists():
                shutil.copytree(native / role, root)
            clock, _, _ = audit_clock(root)
            identity = load_json(root / 'camera/identity.json')
            decisions = [row for row in journal(root / 'delivery/decisions') if row['model_called']]
            current = {}
            with CameraRecorder(root / 'camera', root=root, clock=clock, identity=identity['producer']) as camera:
                with LiveActionSession(root / 'guarded_inference', recorder=camera, model=model,
                                       identity={'mode': 'retained_native_capture_real_model', 'native_review_sha256': digest(native / 'review/report.json')},
                                       read_epoch=lambda: copy.deepcopy(current['epoch'])) as session:
                    for decision in decisions:
                        current['epoch'] = decision['selection_epoch']
                        image_id = decision['selection']['image_id']
                        request = session._request(image_id)
                        checks.extend({'role': role, 'image_id': image_id, **row} for row in refusals(session, request, ledger))
                        early = load_json(root / 'clock/event_0.json')
                        current['epoch'] = {'clock': early['clock'], 'mission_ns': early['mission_ns'], 'evidence': reference(root / 'clock/event_0.json', root)}
                        before_early = {p.name: digest(p) for p in ledger.glob('*.json')}
                        try:
                            session.infer_requests([request])
                        except ValueError as error:
                            if before_early != {p.name: digest(p) for p in ledger.glob('*.json')}:
                                raise ValueError('A future delivery reached the model') from error
                            checks.append({'role': role, 'image_id': image_id, 'case': 'native_epoch_before_delivery', 'error': str(error), 'model_ledger_unchanged': True})
                        else:
                            raise ValueError('Guard consumed a future native delivery')
                        finally:
                            current['epoch'] = decision['selection_epoch']
                        before = len(list(ledger.glob('*.json')))
                        resumed = session._path('prediction', image_id).exists()
                        response = session.infer([image_id])[0]
                        after = len(list(ledger.glob('*.json')))
                        if after != before + (not resumed):
                            raise ValueError('Real verification lost or repeated an inference call')
                        accepted.append({'role': role, 'image_id': image_id, 'request_sha256': hashlib.sha256(canonical(request)).hexdigest(),
                                         'response_sha256': hashlib.sha256(canonical(response)).hexdigest()})
                        if session.infer([image_id])[0] != response or len(list(ledger.glob('*.json'))) != after:
                            raise ValueError('Guarded cache changed the prediction or repeated inference')
                        cached.append({'role': role, 'image_id': image_id, 'no_new_model_call': True})
                        checks.extend({'role': role, 'image_id': image_id, 'after_cache': True, **row} for row in refusals(session, request, ledger))
                        telemetry.check_budget()
                        progress = output / f'progress_{len(accepted)}.json'
                        if not progress.exists():
                            install(progress, {'completed': len(accepted), 'role': role, 'image_id': image_id,
                                'elapsed_ns': time.monotonic_ns() - started, 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
                        print(f'Guard progress completed={len(accepted)} refusals={len(checks)} cached={len(cached)} peak_bytes={torch.cuda.max_memory_reserved()}', flush=True)
            phase_times[role + '_ns'] = time.monotonic_ns() - phase
    calls = [load_json(p) for p in ledger.glob('*.json')]
    if len(calls) != len(accepted) or not calls or any(row['finish_reason'] != 'completed' for row in calls):
        raise ValueError('Real model ledger is incomplete')
    inputs = {str(p.relative_to(native)): digest(p) for p in native.rglob('*.json')}
    result = {'schema': 'g2_live_inference_guard_proof_v1', 'passed': True, 'model_calls': len(calls),
        'refusals': checks, 'accepted': accepted, 'cache_checks': cached, 'phase_times_ns': phase_times,
        'elapsed_ns': time.monotonic_ns() - started, 'native_input_hashes': inputs,
        'telemetry_path': telemetry_path.name, 'sizing_sha256': digest(sizing), 'harness_sha256': digest(harness / 'harness.json'),
        'native_root': str(native), 'source_sha256': digest(__file__), 'sensor_calibrated': False,
        'new_simulator_flight': False, 'operational_ready': False, 'whole_controller_observation_only': False,
        'scope': 'Guarded live-session entry point with retained native camera events and real full-resolution CUDA model inference'}
    result['artifacts'] = {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file() and p.name != '.writer.lock'}
    install(output / 'receipt.json', result)
    print(f'Guard verification passed calls={len(calls)} refusals={len(checks)} cache_checks={len(cached)} receipt={output/"receipt.json"}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'output', 'harness', 'sizing'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.native.resolve(), args.output.resolve(), args.harness.resolve(), args.sizing.resolve())
