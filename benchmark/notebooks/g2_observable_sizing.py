# %% [markdown]
# # 1. Observable Scoring CUDA Sizing
# Measure the unchanged scorer on every prospectively enrolled healthy calibration window. Retain all batch points, actual device and process memory, and byte-identical results without fitting a threshold or changing the frozen detector protocol.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Full-Input Ladder](#3-full-input-ladder)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Allocation
# ### 2.1 Bootstrap Measurement
# Use a bounded scheduled GPU allocation for this first measurement. Expected peak memory remains unknown until measured. Check the actual UUID and shard budget, retain one resident CUDA process, and change only the consumed row-batch size.

# %%
# Load the prepared source and input bindings before starting the pinned CUDA child.
import hashlib  # source and input integrity
import json  # measured receipts
import os  # declared execution parameters
from pathlib import Path  # evidence locations
import subprocess  # native CUDA child
import sys  # verification imports
import time  # measured wall duration

REPO = Path(os.environ['G2_OBSERVABLE_REPO']).resolve()
CONFIG = Path(os.environ['G2_OBSERVABLE_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_OBSERVABLE_OUTPUT']).resolve()
NATIVE_PYTHON = os.environ['G2_OBSERVABLE_NATIVE_PYTHON']
NATIVE_PYTHONPATH = os.environ['G2_OBSERVABLE_NATIVE_PYTHONPATH']
NATIVE_LIBRARY_PATH = os.environ['G2_OBSERVABLE_NATIVE_LIBRARY_PATH']
NATIVE_PLUGIN_PATH = os.environ['G2_OBSERVABLE_NATIVE_PLUGIN_PATH']
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
SETTINGS = json.loads(CONFIG.read_bytes())
if os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Sizing requires all declared healthy calibration windows')
for NAME, CHECKSUM in SETTINGS['sources'].items():
    if hashlib.sha256((REPO/NAME).read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError(f'Sizing source changed: {NAME}')
for REF in SETTINGS['inputs'].values():
    if hashlib.sha256(Path(REF['path']).read_bytes()).hexdigest() != REF['sha256']:
        raise ValueError(f'Sizing input changed: {REF["path"]}')
print(f'Observable sizing inputs job={JOB} configuration={CONFIG} output={OUTPUT} expected_uuid={os.environ["G2_OBSERVABLE_EXPECTED_UUID"]}', flush=True)

# %% [markdown]
# ## 3. Full-Input Ladder
# ### 3.1 Identical Scientific Inputs
# Reuse the unchanged CUDA mean and missing-history computation. Each point includes full JSON loading, validation, transfer, scoring, persistence and checksum verification. Preserve warm-up evidence separately and require exact persisted-score agreement across batch sizes.

# %%
# Run the measured GPU path in the pinned native environment without fitting calibration.
COMMAND = [NATIVE_PYTHON, str(REPO/'benchmark/src/experiments/observable_cuda_probe.py'),
           '--protocol', SETTINGS['inputs']['protocol']['path'], '--calibration-export', SETTINGS['calibration_export'], '--output', str(OUTPUT)]
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from observable_execution import command  # host scheduler and pinned native launch
COMMAND = command(REPO, COMMAND, NATIVE_PYTHONPATH, NATIVE_LIBRARY_PATH, NATIVE_PLUGIN_PATH, CONFIG.parent/'allocation.txt')
print(f'Observable sizing child command={COMMAND}', flush=True)
subprocess.run(COMMAND, check=True)
print(f'Observable sizing child completed elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Measured Operating Point
# Verify the complete runtime telemetry and report the fastest accepted full-input batch. Device-wide utilization includes co-tenants and is not claimed as scorer-only activity. This bounded measurement does not itself admit a long trajectory or establish radiation observability.

# %%
# Verify retained runtime evidence and display every measured point without changing the protocol.
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from radiation_runtime import verify_receipt  # unchanged sampler verification

REPORT = json.loads((OUTPUT/'receipt.json').read_bytes())
verify_receipt(OUTPUT, REPORT['runtime'])
if REPORT['job'] != JOB or not REPORT['measurement_qualified'] or not all(REPORT['checks'].values()):
    raise ValueError('Sizing receipt is not complete for this scheduler execution')
for POINT in REPORT['points']:
    print(f'Observable sizing batch={POINT["batch_rows"]} rows={POINT["rows"]} throughput={POINT["valid_output_rows_s"]} elapsed_s={POINT["elapsed_s"]} phases={POINT["phases"]}', flush=True)
print(f'Observable sizing conclusion selected_batch={REPORT["selected_batch_rows"]} peak_process_mib={REPORT["peak_process_mib"]} checks={REPORT["checks"]} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"receipt.json"}', flush=True)
