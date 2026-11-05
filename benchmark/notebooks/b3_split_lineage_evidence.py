# %% [markdown]
# # 1. B3 Split & Lineage Evidence
# Inspect retained real-pilot lineage, GPU duplicate screening, pre-generation assignment and consumer rejection receipts. This producer evidence does not constitute receiving-owner acceptance or a frozen production registry.
#
# ## 1.0 Contents
# - [1.1 Runtime](#11-runtime)
# - [1.2 Historical Catalogue](#12-historical-catalogue)
# - [1.3 Image Screening](#13-image-screening)
# - [1.4 Generation / Consumers](#14-generation--consumers)
# - [1.5 Evidence Integrity](#15-evidence-integrity)
# - [1.6 Remaining Gates](#16-remaining-gates)

# %% [markdown]
# ## 1.1 Runtime
# All evidence paths are parameters. Read completed attempts and verify hashes rather than rerendering accepted outputs.

# %%
# Resolve evidence and the granted device.
import hashlib  # evidence digests
import json  # receipt serialization
import os  # execution parameters
from pathlib import Path  # evidence locations
import time  # elapsed timing
import threading  # telemetry sampling
import subprocess  # device telemetry
import psutil  # host process counters
import torch  # granted device and reproducible seed
import matplotlib.pyplot as plt  # evidence figures
from IPython.display import display  # readable evidence tables
import random  # deterministic Python APIs
import numpy as np  # deterministic NumPy APIs
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('B3_NOTEBOOK_SEED', '50'))
SAMPLE_SECONDS = float(os.environ.get('B3_NOTEBOOK_SAMPLE_SECONDS', '1'))
DISPLAY_LIMIT = None if RUN_MODE == 'full' else 1
if RUN_MODE not in ('full', 'test'):
    raise ValueError('RUN_MODE must be full or test')
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
print(f'Notebook mode={RUN_MODE} seed={SEED}; retained data is not regenerated or resampled')
ROOT = Path(os.environ['B3_EVIDENCE_ROOT']).resolve()
OUT = Path(os.environ['B3_NOTEBOOK_OUTPUT']).resolve()
OUT.mkdir(parents=True, exist_ok=True)
if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
    raise RuntimeError('Execute this evidence notebook in a scheduled GPU allocation')
def read(path):
    print(f'Reading evidence={path}', flush=True)
    return json.loads(Path(path).read_text())
def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()
print(f'Runtime job={os.environ["SLURM_JOB_ID"]} gpu={torch.cuda.get_device_name()} torch={torch.__version__} root={ROOT}')
# %% [markdown]
# #### 1.1.1 Runtime Telemetry
# Record kernel resource usage separately from the retained jobs' measurements.

# %%
# Sample the granted device and process without changing evidence.
SAMPLES, SAMPLE_ERRORS, STOP = [], [], threading.Event()
PROCESS = psutil.Process()
DEVICE_UUID = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid).replace('GPU-', '')
def sample_runtime():
    while not STOP.is_set():
        try:
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True)
            row = next(line.split(',') for line in raw.splitlines() if DEVICE_UUID in line)
            io, net = PROCESS.io_counters(), psutil.net_io_counters()
            SAMPLES.append({'seconds': time.monotonic()-STARTED, 'cpu_percent': PROCESS.cpu_percent(),
                            'ram_mib': PROCESS.memory_info().rss / 2**20, 'gpu_percent': float(row[1]),
                            'gpu_memory_mib': float(row[2]), 'disk_mib': (io.read_bytes+io.write_bytes) / 2**20,
                            'network_host_mib': (net.bytes_sent+net.bytes_recv) / 2**20})
        except Exception as error:
            SAMPLE_ERRORS.append(str(error))
        STOP.wait(SAMPLE_SECONDS)
SAMPLER = threading.Thread(target=sample_runtime, daemon=True)
SAMPLER.start()
print(f'Telemetry interval_seconds={SAMPLE_SECONDS}; GPU and network counters include other workstation work')

# %% [markdown]
# ## 1.2 Historical Catalogue
# Independent regeneration of one seeded realization is correlated evidence. Quarantined historical records remain available to audit, but cannot enter training through the B3 consumer.

# %%
# Inspect the verified sealed-pilot inventory.
inventory = read(ROOT / 'initial/pilot_inventory_verified.json')
records = inventory['records']
display(inventory['audit'])
print(f'Frames={len(records)} images={len(inventory["images"])} distinct_realizations={len({r["realization_id"] for r in records})} roles={sorted({r["role"] for r in records})}')
for family in inventory['registry']['families'][:DISPLAY_LIMIT]:
    print(f'Family={family["family_id"]} role={family["role"]} timing={family["assignment_timing"]} reason={family.get("quarantine_reason")}')

# %% [markdown]
# ## 1.3 Image Screening
# Mean-pooled RGB descriptors and cosine similarity screen for candidates. The proposed threshold is not a calibrated independence guarantee. Preserve candidate pairs and distinguish exact file hashes from similar rendered observations.

# %%
# Verify candidate tables and compare measured batch throughput.
audits = []
for path in sorted((ROOT / 'initial').glob('image-audit-final-*/image_audit.json')):
    report = read(path)
    if sha(path.parent / 'near_duplicate_candidates.csv') != report['candidate_sha256']:
        raise RuntimeError(f'Candidate table changed: {path}')
    if sha(path.parent / 'exact_duplicates.json') != report['exact_sha256']:
        raise RuntimeError(f'Exact hash audit changed: {path}')
    audits.append(report)
    print(f'Batch={report["batch_size"]} workers={report["decode_workers"]} images={report["images"]} seconds={report["elapsed_seconds"]} candidates={report["near_duplicate_pairs"]} repeats_detected={report["known_realizations_detected"]} status={report["status"]}')
if not audits:
    raise RuntimeError('Missing final image-audit evidence')
audits.sort(key=lambda report: report['batch_size'])
display(read(ROOT / 'initial/image-negative-controls/negative_evidence.json'))
cache_controls = read(ROOT / 'initial/cache-controls/cache_evidence.json')
if cache_controls['status'] != 'pass':
    raise RuntimeError('Cache rejection controls failed')
display(cache_controls)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot([r['batch_size'] for r in audits], [r['images'] / r['elapsed_seconds'] for r in audits], marker='o')
axes[0].set(xlabel='Images per GPU batch', ylabel='Verified images / second')
axes[1].plot([r['batch_size'] for r in audits], [r['peak_gpu_bytes'] / 2**20 for r in audits], marker='o')
axes[1].set(xlabel='Images per GPU batch', ylabel='Peak allocated GPU memory (MiB)')
fig.tight_layout()
fig.savefig(OUT / 'audit_throughput.png')
display(fig)
plt.close(fig)
(OUT / 'audit_throughput.sidecar.json').write_text(json.dumps(audits, indent=2))
print(f'Saved throughput figure and sidecar={OUT}')

# %% [markdown]
# ## 1.4 Generation & Consumers
# The generator binds a family before startup, emits matching frame and renderer-pair lineage and hashes the required output set. Show both an allowed development path and refusal of a held-out family without changing its assignment.

# %%
# Display real launch and consumer receipts without rerunning the renderer.
consumer_reports = []
for attempt in sorted(ROOT.glob('generation-*')):
    receipts = list((attempt / 'registered/outputs').glob('experiments/*/runs/*/launch_result.json'))
    for path in receipts:
        launch = read(path)
        if launch['renderer_exit'] != 0 or launch['schema_validator_exit'] != 0:
            raise RuntimeError(f'Generation is incomplete or schema-invalid: {path}')
        print(f'Upstream nominal launch status={launch["status"]}; split validation does not override it')
        run = read(path.parent / 'run_manifest.json')
        print(f'Generation job={launch["job_id"]} run={run["run_id"]} identity={run.get("split_identity")}')
    consumer_path = attempt / 'consumer_evidence.json'
    if consumer_path.exists():
        consumer = read(consumer_path)
        consumer_reports.append(consumer)
        display(dict(list(consumer['checks'].items())[:DISPLAY_LIMIT]))
if not consumer_reports:
    raise RuntimeError('Missing consumer execution evidence')
print(f'Consumer reports={len(consumer_reports)} roles={sorted({r["role"] for r in consumer_reports})}')
collection = read(ROOT / 'initial/generated_collection_verified.json')
generated_audit = read(ROOT / 'initial/generated-image-audit/image_audit.json')
display(collection['audit'])
display(generated_audit)
print(f'Cross-partition screen status={generated_audit["status"]}; reviewer interpretation remains required')

# %% [markdown]
# ## 1.5 Evidence Integrity
# Every cited result retains its scheduler identity and source hash. The notebook is a readable index of those receipts; the saved commands and manifests provide the replay path.

# %%
# Save a content-addressed notebook input index.
inputs = sorted(ROOT.glob('initial/*verified.json')) + sorted(ROOT.glob('initial/image-audit-final-*/image_audit.json')) + sorted(ROOT.glob('generation-*/consumer_evidence.json'))
inputs += [ROOT / 'initial/cache-controls/cache_evidence.json', ROOT / 'initial/image-negative-controls/negative_evidence.json', ROOT / 'initial/generated-image-audit/image_audit.json']
index = [{'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size} for path in inputs]
(OUT / 'notebook_inputs.json').write_text(json.dumps(index, indent=2))
display(index[:DISPLAY_LIMIT])
(OUT / 'notebook_execution.json').write_text(json.dumps({
    'run_mode': RUN_MODE, 'seed': SEED, 'job_id': os.environ['SLURM_JOB_ID'],
    'evidence_root': str(ROOT), 'scope': 'All receipt checks execute; test mode limits displayed rows only.',
    'acceptance': 'not_claimed'}, indent=2))
print(f'Notebook input manifest={OUT / "notebook_inputs.json"}')

# %% [markdown]
# ## 1.6 Remaining Gates
# Owner approval, the wider production scenario catalogue, split coverage and class balance, near-duplicate threshold calibration, final-set access verification, A3b receiving acceptance and consumer handoff remain explicit closure requirements. These runs do not change A1, B1 or B2 acceptance.

# %%
# Report completion without claiming milestone closure.
STOP.set()
SAMPLER.join()
if SAMPLE_ERRORS or not SAMPLES:
    raise RuntimeError(f'Incomplete runtime telemetry: {SAMPLE_ERRORS}')
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
times = [row['seconds'] for row in SAMPLES]
for key in ('cpu_percent', 'gpu_percent'):
    axes[0].plot(times, [row[key] for row in SAMPLES], label=key, marker='o')
for key in ('ram_mib', 'gpu_memory_mib'):
    axes[1].plot(times, [row[key] for row in SAMPLES], label=key, marker='o')
for key in ('disk_mib', 'network_host_mib'):
    axes[2].plot(times, [row[key]-SAMPLES[0][key] for row in SAMPLES], label=key, marker='o')
for axis, label in zip(axes, ('Utilization (%)', 'Memory (MiB)', 'I/O change (MiB)')):
    axis.set(xlabel='Notebook elapsed seconds', ylabel=label)
    axis.legend(fontsize='small')
fig.tight_layout()
fig.savefig(OUT / 'notebook_compute.png')
display(fig)
plt.close(fig)
(OUT / 'notebook_compute.sidecar.json').write_text(json.dumps({'samples': SAMPLES, 'scope': 'CPU/RAM/disk are kernel process; GPU/network are shared host counters'}, indent=2))
print(f'Evidence notebook mode={RUN_MODE} completed elapsed_seconds={time.monotonic()-STARTED:.2f} output={OUT} B3_status=not_accepted')
