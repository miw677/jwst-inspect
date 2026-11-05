"""Measure preparation concurrency on identical retained full-resolution B1 frames."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from g2_03_batch_gate import audit_frame, load_frame, knob
from g2_03_fixture_gate import atomic_json


def main():
    import cupy as cp
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('A scheduled GPU allocation is required')
    dataset = Path(os.environ['G2_03_PROBE_DATASET'])
    output = Path(os.environ['G2_03_PROBE_OUT'])
    seal = json.loads((dataset.parents[1] / 'manifest.json').read_text())
    seal['by_frame'] = {}
    for name in seal['files']:
        path = Path(name)
        if path.parent == Path('run/dataset'):
            seal['by_frame'].setdefault(path.stem.rsplit('_', 1)[-1], []).append(path.name)
    count = int(knob('PROBE_FRAMES', 16))
    tags = [f'{i:04d}' for i in range(count)]
    width, height = int(knob('WIDTH', 1920)), int(knob('HEIGHT', 1080))
    points = []
    audit_frame(load_frame(dataset, tags[0], seal), width, height)
    for workers in (int(value) for value in knob('WORKER_LADDER', '1,2,4').split(',')):
        started = time.monotonic()
        results = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {}
            iterator = iter(tags)
            for _ in range(min(workers * 2, count)):
                tag = next(iterator)
                pending[tag] = executor.submit(load_frame, dataset, tag, seal)
            for tag in tags:
                results.append(audit_frame(pending.pop(tag).result(), width, height))
                successor = next(iterator, None)
                if successor is not None:
                    pending[successor] = executor.submit(load_frame, dataset, successor, seal)
        cp.cuda.Stream.null.synchronize()
        elapsed = time.monotonic() - started
        digest = hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()
        point = {'workers': workers, 'queue_depth': workers * 2, 'frames': count, 'elapsed_s': elapsed, 'checked_frames_per_s': count / elapsed, 'accepted_frames': sum(row['status'] == 'pass' for row in results), 'result_sha256': digest, 'device_pool_peak_bytes': cp.get_default_memory_pool().total_bytes()}
        points.append(point)
        print(f'probe point={json.dumps(point)}', flush=True)
    if len({point['result_sha256'] for point in points}) != 1:
        raise RuntimeError('Worker settings changed validation results')
    best = max(points, key=lambda point: point['checked_frames_per_s'])
    atomic_json(output, {'points': points, 'selected': best, 'job_id': os.environ['SLURM_JOB_ID'], 'dataset': str(dataset), 'source_sha256': hashlib.sha256((Path(__file__).resolve().parents[1] / 'validation/g2_03_batch_gate.py').read_bytes()).hexdigest(), 'workload': 'PNG host decode overlapped with CUDA pixel reductions; serial schema and hash validation remain CPU I/O', 'meaning': 'Throughput of identical completed validation records, including scientifically rejected frames'})


if __name__ == '__main__':
    main()
