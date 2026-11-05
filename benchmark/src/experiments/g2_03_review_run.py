"""Rerun full pilot audits and execute the reviewed sensor-validation notebook."""
import json
import os
from pathlib import Path
import sys
import time
import threading

CLONE = Path(os.environ['G2_03_CLONE'])
ROOT = Path(os.environ['G2_03_REVISION_ROOT'])
PILOTS = Path(os.environ['G2_03_PILOT_ROOT'])
sys.path.insert(0, str(CLONE / 'benchmark/src/validation'))
sys.path.insert(0, str(CLONE / 'benchmark/src/experiments'))
from g2_03_batch_probe import main as probe
from g2_03_batch_gate import run
from g2_03_fixture_gate import atomic_json
from g2_03_release_gate import evaluate
import cupy as cp
import pynvml
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    """Retain scheduler, full-audit and notebook evidence in a fresh attempt."""
    if not os.environ.get('SLURM_JOB_ID') or cp.cuda.runtime.getDeviceCount() != int(os.environ.get('G2_03_EXPECTED_GPUS', '1')):
        raise RuntimeError('Expected scheduled device is unavailable')
    ROOT.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByPciBusId(cp.cuda.runtime.deviceGetPCIBusId(0))
    uuid = pynvml.nvmlDeviceGetUUID(handle)
    stop = threading.Event()
    def sample():
        with (ROOT / 'gpu_samples.jsonl').open('a') as output:
            while not stop.is_set():
                output.write(json.dumps({'time': time.time(), 'uuid': uuid, 'gpu_pct': pynvml.nvmlDeviceGetUtilizationRates(handle).gpu, 'memory_bytes': pynvml.nvmlDeviceGetMemoryInfo(handle).used, 'scope': 'Shared device including co-tenants'}) + '\n')
                output.flush()
                stop.wait(float(os.environ.get('G2_03_TELEMETRY_S', '1')))
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    print(f'job={os.environ["SLURM_JOB_ID"]} uuid={uuid} output={ROOT}', flush=True)
    try:
        os.environ['G2_03_PROBE_DATASET'] = str(PILOTS / 'pilot_1/run/dataset')
        os.environ['G2_03_PROBE_OUT'] = str(ROOT / 'ladder.json')
        probe()
        point = json.loads((ROOT / 'ladder.json').read_text())['selected']
        os.environ['G2_03_PREP_WORKERS'] = str(point['workers'])
        os.environ['G2_03_QUEUE_DEPTH'] = str(point['queue_depth'])
        atomic_json(ROOT / 'sizing.json', {'device_uuid': uuid, 'prior_runtime_evidence': os.environ['G2_03_PRIOR_ACCOUNTING'], 'workers': {'value': point['workers'], 'source': 'measured', 'evidence': str(ROOT / 'ladder.json')}, 'queue_depth': {'value': point['queue_depth'], 'source': 'measured', 'evidence': str(ROOT / 'ladder.json')}})
        for pilot in sorted(PILOTS.glob('pilot_*')):
            report = run(pilot, ROOT / pilot.name)
            print(f'pilot={pilot.name} frames={len(report["frames"])} status={report["status"]} policy=retained_v1_reject_failures', flush=True)
        proof = ROOT / 'proof'
        proof.mkdir(exist_ok=True)
        os.environ['G2_03_AUDIT'] = str(ROOT)
        os.environ['G2_03_OUTPUT'] = str(proof)
        notebook = nbformat.read(CLONE / 'benchmark/notebooks/g2_03_sensor_validation.ipynb', as_version=4)
        client = NotebookClient(notebook, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(CLONE)}})
        print(f'notebook start proof={proof}', flush=True)
        try:
            client.execute()
        finally:
            nbformat.write(notebook, proof / 'g2_03_sensor_validation.ipynb')
        html, _ = HTMLExporter().from_notebook_node(notebook)
        (proof / 'g2_03_sensor_validation.html').write_text(html)
        result = evaluate(proof)
        atomic_json(ROOT / 'review_receipt.json', result)
        if not result['suite_checks_passed'] or result['release_accepted']:
            raise RuntimeError('Fixture/corruption suite failed or release was unexpectedly accepted')
        print(f'notebook complete result={result} proof={proof}', flush=True)
    finally:
        stop.set()
        thread.join()


if __name__ == '__main__':
    main()
