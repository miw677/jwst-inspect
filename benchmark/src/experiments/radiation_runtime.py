"""Record the allocated device and scorer progress without sharing runtime files."""
import json
import math
import os
from pathlib import Path
import subprocess
import signal
from contextlib import contextmanager
import threading
import time

from flight_acceptance import sha, write


def allocation(torch):
    record_path = Path(os.environ['G2_RAD_SIZING'])
    raw = record_path.read_bytes()
    record = json.loads(raw)
    gpu = torch.cuda.get_device_properties(0)
    actual = str(gpu.uuid)
    expected = record['device']['uuid']
    if actual.lower().removeprefix('gpu-') != expected.lower().removeprefix('gpu-'):
        raise ValueError(f'CUDA UUID differs detected={actual} expected={expected}')
    budget_mib = int(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
    peak = record['params']['expected_peak_vram_gib']
    expected_mib = float(peak['value'])*1024
    if peak['source'] != 'measured' or not peak.get('evidence') or not math.isfinite(expected_mib) or not 0 < expected_mib <= budget_mib:
        raise ValueError(f'Measured peak must fit grant expected_mib={expected_mib} grant_mib={budget_mib}')
    budget_bytes = budget_mib*1024**2
    if not 0 < budget_bytes <= gpu.total_memory:
        raise ValueError(f'Invalid grant budget_bytes={budget_bytes} device_bytes={gpu.total_memory}')
    torch.cuda.set_per_process_memory_fraction(budget_bytes/gpu.total_memory, 0)
    result = {'uuid': actual, 'expected_uuid': expected, 'name': gpu.name, 'device_bytes': gpu.total_memory,
              'budget_mib': budget_mib, 'expected_peak_mib': expected_mib, 'sizing_sha256': sha(raw),
              'gres': record['device']['gres'], 'job_id': os.environ['SLURM_JOB_ID'],
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'shards': os.environ.get('SLURM_SHARDS_ON_NODE')}
    print(f'Radiation allocation uuid={actual} expected_uuid={expected} grant_mib={budget_mib} expected_peak_mib={expected_mib}', flush=True)
    return result


@contextmanager
def termination_guard():
    """Let a catchable termination unwind scoring and preserve partial evidence."""
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise SystemExit(f'Radiation scoring received signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def verify_receipt(output, record):
    """Require a complete successful runtime record bound to its actual files."""
    output = Path(output).resolve()
    root = (output/record['path']).resolve()
    if root == output or not root.is_relative_to(output):
        raise ValueError('Runtime evidence must be inside a separate output directory')
    raw = (root/'runtime_receipt.json').read_bytes()
    if sha(raw) != record['receipt_sha256']:
        raise ValueError('Runtime receipt hash differs')
    sealed = json.loads(raw)
    if sealed != {key: value for key, value in record.items() if key != 'receipt_sha256'}:
        raise ValueError('Runtime receipt contents differ')
    required = {'allocation.json', 'progress.jsonl', 'telemetry.jsonl'}
    if sealed.get('schema') != 'g2_radiation_runtime_v1' or sealed.get('status') != 'completed' or set(sealed['files']) != required:
        raise ValueError('Runtime success requires complete evidence and no failure artifacts')
    for name in required:
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha(path.read_bytes()) != sealed['files'][name]:
            raise ValueError(f'Runtime evidence hash differs: {name}')
    if json.loads((root/'allocation.json').read_bytes()) != sealed['allocation']:
        raise ValueError('Runtime allocation differs from receipt')
    if any((root/name).exists() for name in ('failure.json', 'telemetry_error.json')):
        raise ValueError('Runtime contains failure evidence')
    samples = [json.loads(line) for line in (root/'telemetry.jsonl').read_text().splitlines()]
    for row in samples:
        value = row['process_mib']
        if type(row['process_memory_available']) is not bool or (row['process_memory_available'] and (type(value) not in (int, float) or not math.isfinite(value) or value < 0)) or (not row['process_memory_available'] and value is not None):
            raise ValueError('Runtime process-memory availability is inconsistent')
    available = sum(row['process_memory_available'] is True for row in samples)
    if not samples or len(samples) != sealed['samples'] or available != sealed['process_memory_samples'] or len(samples)-available != sealed['process_memory_unavailable_samples']:
        raise ValueError('Runtime sample census differs')
    if sealed['process_memory_coverage_complete'] != (bool(samples) and available == len(samples)):
        raise ValueError('Runtime memory coverage differs from samples')
    progress = [json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines()]
    if not progress or progress[-1]['phase'] != 'complete' or sealed['sampler_error'] is not None:
        raise ValueError('Runtime progress or sampler did not finish successfully')
    return sealed


class Runtime:
    """Sample device memory continuously and retain phase and progress events."""

    def __init__(self, torch, root, grant):
        self.torch, self.root, self.grant = torch, root, grant
        self.started = time.monotonic()
        self.phase_started = self.started
        self.phase = 'startup'
        self.rows = 0
        self.samples = 0
        self.available = 0
        self.final = None
        self.error = None
        self.stop = threading.Event()
        self.cadence = float(os.environ.get('G2_RAD_SAMPLE_S', '1'))
        if not math.isfinite(self.cadence) or self.cadence <= 0:
            raise ValueError('G2_RAD_SAMPLE_S must be finite and positive')
        write(root/'allocation.json', (json.dumps(grant, sort_keys=True)+'\n').encode())

    def sample(self, stream):
        gpu = subprocess.check_output(['nvidia-smi', f'--id={self.grant["expected_uuid"]}', '--query-gpu=uuid,utilization.gpu,memory.used,power.draw,temperature.gpu', '--format=csv,noheader,nounits'], text=True).strip()
        processes = subprocess.check_output(['nvidia-smi', f'--id={self.grant["expected_uuid"]}', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True).strip()
        own = [float(parts[1]) for line in processes.splitlines() if len(parts := line.split(',')) == 2 and parts[0].strip() == str(os.getpid()) and parts[1].strip().isdigit()]
        row = {'elapsed_s': time.monotonic()-self.started, 'phase': self.phase, 'completed_rows': self.rows,
               'device_sample': gpu, 'device_processes': processes, 'process_mib': max(own) if own else None,
               'process_memory_available': bool(own), 'device_sample_scope': 'shared device; not scorer-only utilization'}
        stream.write(json.dumps(row, sort_keys=True)+'\n')
        stream.flush()
        self.samples += 1
        self.available += bool(own)
        if own and max(own) > self.grant['budget_mib']:
            raise MemoryError(f'Radiation process exceeds grant detected_mib={max(own)} grant_mib={self.grant["budget_mib"]}')

    def worker(self):
        try:
            with (self.root/'telemetry.jsonl').open('x') as stream:
                while True:
                    self.sample(stream)
                    if self.stop.wait(self.cadence):
                        break
        except BaseException as error:
            self.error = error
            write(self.root/'telemetry_error.json', (json.dumps({'error': str(error)})+'\n').encode())

    def __enter__(self):
        self.thread = threading.Thread(target=self.worker, name='radiation-telemetry', daemon=True)
        self.thread.start()
        try:
            self.event('startup')
        except BaseException as error:
            self.finish(error)
            raise
        return self

    def event(self, phase, rows=0):
        if self.error is not None:
            raise RuntimeError('Radiation telemetry failed') from self.error
        now = time.monotonic()
        prior = self.phase
        duration = now-self.phase_started
        if phase != prior:
            self.phase, self.phase_started = phase, now
        self.rows += rows
        reserved = self.torch.cuda.memory_reserved()
        row = {'elapsed_s': now-self.started, 'phase': phase, 'previous_phase': prior, 'previous_phase_elapsed_s': duration,
               'completed_rows': self.rows, 'allocated_bytes': self.torch.cuda.memory_allocated(), 'reserved_bytes': reserved,
               'peak_allocated_bytes': self.torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': self.torch.cuda.max_memory_reserved()}
        with (self.root/'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True)+'\n')
        print(f'Radiation progress phase={phase} rows={self.rows} elapsed_s={row["elapsed_s"]} allocated_bytes={row["allocated_bytes"]} reserved_bytes={reserved}', flush=True)
        if reserved > self.grant['budget_mib']*1024**2:
            raise MemoryError(f'Radiation allocator exceeds grant reserved_bytes={reserved} grant_mib={self.grant["budget_mib"]}')

    def finish(self, error=None):
        self.stop.set()
        self.thread.join()
        closing_error = None
        if error is None:
            try:
                self.event('complete')
            except BaseException as caught:
                closing_error = caught
        failure = error if error is not None else closing_error
        if failure is not None:
            write(self.root/'failure.json', (json.dumps({'error': str(failure), 'type': type(failure).__name__, 'phase': self.phase})+'\n').encode())
        status = 'completed' if failure is None and self.error is None and self.samples > 0 else 'failed'
        names = ('allocation.json', 'progress.jsonl', 'telemetry.jsonl', 'failure.json', 'telemetry_error.json')
        self.final = {'schema': 'g2_radiation_runtime_v1', 'path': self.root.name, 'status': status,
                      'allocation': self.grant, 'samples': self.samples, 'sample_s': self.cadence,
                      'process_memory_samples': self.available, 'process_memory_unavailable_samples': self.samples-self.available,
                      'process_memory_coverage_complete': self.samples > 0 and self.available == self.samples,
                      'sampler_error': str(self.error) if self.error is not None else None,
                      'failure': str(failure) if failure is not None else None, 'elapsed_s': time.monotonic()-self.started,
                      'files': {name: sha((self.root/name).read_bytes()) for name in names if (self.root/name).exists()}}
        write(self.root/'runtime_receipt.json', (json.dumps(self.final, sort_keys=True)+'\n').encode())
        if closing_error is not None:
            raise closing_error
        if error is None and status != 'completed':
            raise RuntimeError('Radiation runtime did not complete; inspect runtime_receipt.json')

    def __exit__(self, kind, value, trace):
        self.finish(value)

    def receipt(self):
        if self.final is None or self.final['status'] != 'completed':
            raise ValueError('No completed runtime receipt is available')
        return {**self.final, 'receipt_sha256': sha((self.root/'runtime_receipt.json').read_bytes())}
