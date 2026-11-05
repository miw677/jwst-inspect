"""Measure unchanged CUDA window scoring without fitting a detector threshold."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import radiation_runtime
import radiation_scores
from flight_acceptance import refusal, sha, write
from observability_admission import inspect_export, read_bound


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False)+'\n').encode()


def binding(protocol_path, calibration_export):
    """Bind only the prospectively enrolled complete healthy calibration observations."""
    protocol_path, root = Path(protocol_path).resolve(), Path(calibration_export).resolve()
    spec, checksum = radiation_scores.protocol(protocol_path)
    entry = inspect_export(root, 'radiation')
    if entry['missing_gates'] or not entry['healthy_for_modality'] or entry['condition']['split'] != 'validation':
        raise ValueError('Sizing requires a complete eligible healthy validation export')
    if entry['receipt_sha256'] not in spec['freeze']['inputs']['calibration']:
        raise ValueError('Sizing export is absent from the frozen calibration family')
    receipt = json.loads((root/'receipt.json').read_bytes())
    code = Path(__file__).parent
    sources = {name: sha((code/name).read_bytes()) for name in ('observable_cuda_probe.py', 'observable_execution.py', 'observable_native_entry.py', 'radiation_scores.py', 'radiation_runtime.py', 'observability_admission.py', 'detector_protocol_freeze.py')}
    return spec, receipt, {'protocol_path': str(protocol_path), 'protocol_sha256': checksum, 'calibration_export': str(root),
                           'calibration_receipt_sha256': entry['receipt_sha256'], 'sources': sources,
                           'roles': receipt['roles'], 'expected_peak_vram_gib': None,
                           'bootstrap': 'First bounded measurement; no prior peak or long-run admission claimed'}


def allocation(torch):
    """Check actual UUID and scheduler shard memory without inventing a prior peak."""
    job, expected = os.environ['SLURM_JOB_ID'], os.environ['G2_OBSERVABLE_EXPECTED_UUID']
    if torch.cuda.device_count() != 1:
        raise ValueError(f'Sizing requires one visible CUDA device; detected={torch.cuda.device_count()}')
    gpu = torch.cuda.get_device_properties(0)
    actual = str(gpu.uuid)
    if actual.lower().removeprefix('gpu-') != expected.lower().removeprefix('gpu-'):
        raise ValueError(f'Sizing GPU UUID differs detected={actual} expected={expected}')
    budget = int(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
    if not 0 < budget*1024**2 <= gpu.total_memory:
        raise ValueError(f'Sizing budget differs detected_mib={budget} device_bytes={gpu.total_memory}')
    torch.cuda.set_per_process_memory_fraction(budget*1024**2/gpu.total_memory, 0)
    allocation_path = Path(os.environ['G2_OBSERVABLE_ALLOCATION'])
    scheduler = allocation_path.read_text().strip()
    fields = dict(value.split('=', 1) for value in scheduler.split() if '=' in value)
    if fields.get('JobId') != job or fields.get('JobState') != 'RUNNING' or not fields.get('UserId', '').endswith(f'({os.getuid()})'):
        raise ValueError('Host controller readback differs from the executing job, state or UID')
    gres = os.environ['G2_OBSERVABLE_GRES']
    if gres not in scheduler:
        raise ValueError(f'Configured GRES is absent from the actual allocation: {gres}: {scheduler}')
    return {'uuid': actual, 'expected_uuid': expected, 'name': gpu.name, 'device_bytes': gpu.total_memory,
            'budget_mib': budget, 'expected_peak_mib': None, 'gres': gres, 'job_id': job,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'scheduler': scheduler,
            'scheduler_readback': {'path': str(allocation_path), 'sha256': sha(allocation_path.read_bytes())},
            'bootstrap': True, 'torch': torch.__version__, 'cuda': torch.version.cuda}


def measure(torch, spec, root, receipt, output, batch, runtime):
    """Measure full input loading, CUDA scoring, persistence and byte verification."""
    start, phases, results = time.monotonic(), {}, []
    torch.cuda.reset_peak_memory_stats()
    phase = time.monotonic()
    rows = {role: [json.loads(line) for line in read_bound(root, ref['path'], ref['sha256']).decode().splitlines()]
            for role, ref in receipt['roles'].items()}
    if any(len(rows[role]) != ref['decisions'] for role, ref in receipt['roles'].items()):
        raise ValueError('Sizing did not load every bound healthy decision')
    phases['input_load_s'] = time.monotonic()-phase
    phase = time.monotonic()
    for role, records in sorted(rows.items()):
        for offset in range(0, len(records), batch):
            selected = records[offset:offset+batch]
            runtime.event('cuda_score')
            means, valid, counts = radiation_scores.score_batch(torch, selected, spec)
            torch.cuda.synchronize()
            for index, (record, score, usable, count) in enumerate(zip(selected, means.tolist(), valid.tolist(), counts.tolist(), strict=True)):
                results.append({'role': role, 'decision_index': offset+index, 'decision_ns': record['decision_ns'],
                                'score_cps': score if usable else None, 'valid': usable, 'valid_history': count})
            runtime.event('cuda_score', len(selected))
    phases['scoring_transfer_validation_s'] = time.monotonic()-phase
    phase = time.monotonic()
    payload = encoded(results)
    write(output/'scores.json', payload)
    if sha((output/'scores.json').read_bytes()) != sha(payload):
        raise ValueError('Sizing score persistence checksum failed')
    phases['persistence_verification_s'] = time.monotonic()-phase
    elapsed = time.monotonic()-start
    process_text = subprocess.check_output(['nvidia-smi', f'--id={runtime.grant["expected_uuid"]}', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True)
    own = [float(parts[1]) for line in process_text.splitlines() if len(parts := line.split(',')) == 2 and parts[0].strip() == str(os.getpid()) and parts[1].strip().isdigit()]
    result = {'batch_rows': batch, 'rows': len(results), 'elapsed_s': elapsed, 'valid_output_rows_s': len(results)/elapsed,
              'phases': phases, 'scores_sha256': sha(payload), 'score_valid_rows': sum(row['valid'] for row in results),
              'process_memory_available': bool(own), 'process_memory_mib': max(own) if own else None,
              'device_processes_after_point': process_text,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()}
    write(output/'point.json', encoded(result))
    print(f'Observable sizing point batch={batch} rows={len(results)} elapsed_s={elapsed} output_rows_s={result["valid_output_rows_s"]} peak_cuda_reserved_bytes={result["peak_cuda_reserved_bytes"]}', flush=True)
    return result


def run(protocol_path, calibration_export, output):
    """Run the full healthy-input ladder and retain every measured operating point."""
    import torch
    spec, receipt, identity = binding(protocol_path, calibration_export)
    root, output = Path(calibration_export).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Sizing output must be fresh, authorized and separate from healthy input')
    divisions = [int(value) for value in os.environ.get('G2_OBSERVABLE_BATCH_DIVISORS', '4,2,1').split(',')]
    required = int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS', '3'))
    if required <= 0 or not divisions or any(value <= 0 for value in divisions):
        raise ValueError('Sizing ladder divisors and required point count must be positive')
    batches = sorted({math.ceil(max(ref['decisions'] for ref in receipt['roles'].values())/value) for value in divisions})
    if len(batches) < required:
        raise ValueError(f'Sizing needs distinct measured batch points detected={len(batches)} configured={required}')
    grant = allocation(torch)
    output.mkdir(parents=True)
    write(output/'identity.json', encoded(identity))
    torch.empty((), device='cuda')
    torch.cuda.synchronize()
    warmup = int(os.environ.get('G2_OBSERVABLE_WARMUP_PASSES', '1'))
    if warmup <= 0:
        raise ValueError('Sizing requires at least one full-fidelity warm-up pass')
    runtime_root = output/'runtime'
    runtime_root.mkdir()
    points = []
    with radiation_runtime.termination_guard(), radiation_runtime.Runtime(torch, runtime_root, grant) as runtime:
        for index in range(warmup):
            target = output/f'warmup_{index}'
            target.mkdir()
            measure(torch, spec, root, receipt, target, batches[0], runtime)
        for batch in batches:
            target = output/f'batch_{batch}'
            target.mkdir()
            points.append(measure(torch, spec, root, receipt, target, batch, runtime))
    runtime_receipt = runtime.receipt()
    radiation_runtime.verify_receipt(output, runtime_receipt)
    if len({point['scores_sha256'] for point in points}) != 1:
        raise ValueError('CUDA batch sizes changed the complete persisted score bytes')
    samples = [json.loads(line) for line in (runtime_root/'telemetry.jsonl').read_text().splitlines()]
    available = [row['process_mib'] for row in samples if row['process_memory_available']]
    available.extend(point['process_memory_mib'] for point in points if point['process_memory_available'])
    peak = max(available, default=None)
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    if not math.isfinite(headroom) or not 0 < headroom < 1:
        raise ValueError('Sizing memory headroom must lie between zero and one')
    selected = max(points, key=lambda point: (point['valid_output_rows_s'], point['batch_rows']))
    checks = {'all_rows_scored': all(point['rows'] == sum(ref['decisions'] for ref in receipt['roles'].values()) for point in points),
              'batch_invariant': True, 'process_memory_available': runtime_receipt['process_memory_coverage_complete'] and all(point['process_memory_available'] for point in points),
              'memory_headroom': peak is not None and peak <= grant['budget_mib']*(1-headroom), 'runtime_complete': True}
    result = {'schema': 'g2_observable_cuda_sizing_v1', 'job': grant['job_id'], 'identity': identity, 'allocation': grant,
              'points': points, 'selected_batch_rows': selected['batch_rows'], 'peak_process_mib': peak,
              'runtime': runtime_receipt, 'checks': checks, 'measurement_qualified': all(checks.values()),
              'requested_gpu_processes': 1, 'effective_gpu_processes': 1, 'gpu_pid': os.getpid(),
              'batch_consumption': 'radiation_scores.score_batch on complete disjoint rows per batch; every ladder point repeats the same full input',
              'threshold_fitted': False, 'protocol_changed': False, 'long_run_admitted': False}
    if binding(protocol_path, calibration_export)[2] != identity:
        raise ValueError('Sizing source or input identity changed during measurement')
    write(output/'receipt.json', encoded(result))
    print(f'Observable sizing complete rows={selected["rows"]} selected_batch={selected["batch_rows"]} peak_process_mib={peak} configured_headroom={headroom} checks={checks} receipt={output/"receipt.json"}', flush=True)
    if not all(checks.values()):
        raise ValueError('Sizing telemetry or memory checks failed; preserve the complete receipt')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--calibration-export', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.protocol, args.calibration_export, args.output)
