# %% [markdown]
# # 1. Camera Delivery Validation
# Validate delayed, lost and pending camera observations against the complete native callback history for G2-16 and G2-18. Keep modeled delivery, original sensor callbacks and execution wall time distinct.
#
# ## Contents
# - [1.1 Runtime](#11-runtime)
# - [1.2 Sources](#12-sources)
# - [1.3 Delivery Replay](#13-delivery-replay)
# - [1.4 Results](#14-results)
# - [1.5 Compute & Remaining Evidence](#15-compute--remaining-evidence)

# %% [markdown]
# ## 1.1 Runtime
# #### 1.1.1 Allocation & Parameters
# Require the granted GPU and preserve the entire sequence in full mode.

# %%
# Configure the source paths and record the allocated runtime.
import os  # environment parameters
import sys  # local package resolution
from pathlib import Path  # evidence paths
import time  # measured wall time
import json  # retained reports
import threading  # telemetry lifetime
import subprocess  # device sampling
import random  # reproducible seed
import psutil  # process telemetry
import torch  # granted GPU
import matplotlib.pyplot as plt  # diagnostic figures
from IPython.display import display  # evidence display
ROOT = Path(os.environ['G2_DELIVERY_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from validate_sensor_delivery import run  # complete native audit
from handoff import digest, install, load_json  # immutable evidence
INPUT = Path(os.environ['G2_DELIVERY_INPUT']).resolve()
SOURCE = Path(os.environ['G2_DELIVERY_SOURCE']).resolve()
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_QUALITY_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
OUT = Path(os.environ['G2_DELIVERY_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_DELIVERY_SIZING'])
if os.environ['G2_DELIVERY_REVISION'] != SIZING['code_commit']:
    raise ValueError('Launch source revision differs from the sizing record')
if RUN_MODE != 'full' or SAMPLE_S <= 0:
    raise ValueError('This proof entry point requires full mode and positive telemetry cadence')
if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise ValueError('A single scheduled GPU is required')
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
OUT.mkdir(parents=True, exist_ok=True)
RUN_OUT = OUT / 'executions' / os.environ['SLURM_JOB_ID']
RUN_OUT.mkdir(parents=True, exist_ok=False)
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
BUDGET_MIB = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
if BUDGET_MIB <= 0:
    raise ValueError('A positive scheduled memory budget is required')
torch.cuda.set_per_process_memory_fraction(BUDGET_MIB*2**20/DEVICE.total_memory)
torch.set_num_threads(int(os.environ.get('G2_DELIVERY_CPU_THREADS', '1')))
DEVICE_UUID = 'GPU-' + str(DEVICE.uuid).removeprefix('GPU-')
if DEVICE_UUID != SIZING['gpu_uuid']['value'] or DEVICE.total_memory != SIZING['vram_bytes']['value']:
    raise ValueError(f'Allocation differs from sizing: detected={DEVICE_UUID}/{DEVICE.total_memory} expected={SIZING["gpu_uuid"]}/{SIZING["vram_bytes"]}')
print(f'Runtime job={os.environ["SLURM_JOB_ID"]} device={DEVICE.name} uuid={DEVICE.uuid} torch={torch.__version__} cuda={torch.version.cuda} mode={RUN_MODE} seed={SEED}', flush=True)

# %% [markdown]
# #### 1.1.2 Telemetry
# Sample CPU, allocated-device activity, memory and host I/O throughout the diagnostic. Device and network counters include other workstation work.

# %%
# Retain resource samples beside the numerical reports.
SAMPLES, ERRORS, STOP = [], [], threading.Event()
PROCESS = psutil.Process()
def sample():
    while not STOP.is_set():
        try:
            raw = subprocess.check_output(['nvidia-smi', '-i', DEVICE_UUID, '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits'], text=True)
            gpu = [float(value.strip()) for value in raw.strip().split(',')]
            io, net = PROCESS.io_counters(), psutil.net_io_counters()
            SAMPLES.append({'seconds': time.monotonic()-STARTED, 'cpu_percent': PROCESS.cpu_percent(), 'gpu_percent': gpu[0], 'gpu_memory_mib': gpu[1], 'power_w': gpu[2], 'ram_mib': PROCESS.memory_info().rss/2**20, 'disk_mib': (io.read_bytes+io.write_bytes)/2**20, 'network_host_mib': (net.bytes_recv+net.bytes_sent)/2**20})
        except Exception as error:
            ERRORS.append(str(error))
        STOP.wait(SAMPLE_S)
SAMPLER = threading.Thread(target=sample, daemon=True)
SAMPLER.start()
print(f'Telemetry started cadence_s={SAMPLE_S} output={OUT}', flush=True)

# %% [markdown]
# ## 1.2 Sources
# #### 1.2.1 Complete Retained Run
# Audit all original camera receipts, paired image hashes, native clock readings and physics pulses. Use a source-derived delay scale and explicitly labeled arithmetic controls. These controls are not physical sensor specifications or a new mission dataset.

# %%
# Show the original native run and preserve its qualification boundaries.
COMPLETION = load_json(INPUT / 'result.json')
print(f'Native input={INPUT} source={SOURCE} retained_probe_steps={COMPLETION["probe_steps"]} full_episode_steps={COMPLETION["full_episode_steps"]}', flush=True)

# %% [markdown]
# ## 1.3 Delivery Replay
# #### 1.3.1 Source-Bound Schedules & Causal Selection
# Batch every acquisition against every clock reading on CUDA. Replay the journal chronologically and compare each decision with the independent timestamp oracle. Restart each queue with pending packets and verify exact completed-cache resume. Preserve unavailable alignment budgets rather than deriving a physical budget from execution time.

# %%
# Run the entire callback census and verify immutable cache reuse.
SUMMARY = run(INPUT, SOURCE, OUT / 'audit')
RESUMED = run(INPUT, SOURCE, OUT / 'audit')
if SUMMARY != RESUMED:
    raise ValueError('Delivery audit resume changed the completed report')
display(SUMMARY)
print(f'Delivery passed={SUMMARY["passed"]} captures={SUMMARY["captures"]} output={OUT / "audit"}', flush=True)

# %% [markdown]
# ## 1.4 Results
# #### 1.4.1 Modeled Outcomes & Timing Residuals
# Plot delivered, dropped, pending and unsampled outcomes. Queue overshoot measures release at the first eligible recorded callback; it does not measure detector latency. Every original capture remains in each diagnostic census.

# %%
# Plot the retained census and measured callback quantization for each control.
RESULTS = {f'{role}/{case}': value for role, cases in SUMMARY['roles'].items() for case, value in cases.items()}
FIGURE, AXES = plt.subplots(2, 1, figsize=(12, 8))
BOTTOM = [0] * len(RESULTS)
for STATUS in ('delivered', 'dropped', 'pending', 'unsampled'):
    COUNTS = [row['counts'][STATUS] for row in RESULTS.values()]
    AXES[0].bar(list(RESULTS), COUNTS, bottom=BOTTOM, label=STATUS)
    BOTTOM = [left+right for left, right in zip(BOTTOM, COUNTS)]
AXES[0].set_ylabel('Captured images')
AXES[0].legend()
AXES[1].bar(list(RESULTS), [row['queue_overshoot_ns']['maximum'] / 1e6 if row['queue_overshoot_ns'] else 0 for row in RESULTS.values()])
AXES[1].set_ylabel('Maximum modeled queue overshoot (ms)')
for AXIS in AXES:
    AXIS.tick_params(axis='x', labelrotation=75)
FIGURE.tight_layout()
FIGURE.savefig(RUN_OUT / 'delivery.png')
install(RUN_OUT / 'delivery.sidecar.json', {'source': str(OUT / 'audit/summary.json'), 'sha256': digest(OUT / 'audit/summary.json')})
display(FIGURE)
plt.close(FIGURE)
print(f'Delivery results={OUT / "audit/summary.json"} chart={RUN_OUT / "delivery.png"} calibrated={SUMMARY["sensor_calibrated"]}', flush=True)

# %% [markdown]
# ## 1.5 Compute & Remaining Evidence
# #### 1.5.1 Runtime & Gates
# Retain the executed notebook and its exports with these sidecars. Keep operating sensor parameters, frozen alignment budgets, live delayed delivery and complete timed episodes unresolved.

# %%
# Seal telemetry and show resource use across this execution.
STOP.set()
SAMPLER.join()
install(RUN_OUT / 'compute.json', {'samples': SAMPLES, 'errors': ERRORS, 'job': os.environ['SLURM_JOB_ID'], 'uuid': DEVICE_UUID})
FIGURE, AXES = plt.subplots(3, 1, sharex=True)
for axis, names in zip(AXES, (('cpu_percent', 'gpu_percent'), ('ram_mib', 'gpu_memory_mib'), ('disk_mib', 'network_host_mib'))):
    for name in names:
        axis.plot([row['seconds'] for row in SAMPLES], [row[name] for row in SAMPLES], label=name)
    axis.legend()
AXES[-1].set_xlabel('Elapsed seconds')
FIGURE.tight_layout()
FIGURE.savefig(RUN_OUT / 'compute.png')
install(RUN_OUT / 'compute.sidecar.json', {'source': 'compute.json', 'sha256': digest(RUN_OUT / 'compute.json')})
display(FIGURE)
plt.close(FIGURE)
print(f'Complete elapsed_s={time.monotonic()-STARTED} checkpoint={OUT / "audit/summary.json"} compute={RUN_OUT} delivery_pass={SUMMARY["passed"]} latency_calibrated={SUMMARY["sensor_calibrated"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['passed'] or torch.cuda.max_memory_reserved() > BUDGET_MIB*2**20:
    raise ValueError('Numerical diagnostic or telemetry failed; inspect the retained evidence')
