# %% [markdown]
# # 1. Native Camera & Clock Audit
# Audit every retained native camera record and physics-clock pulse for G2-16 and G2-18. Preserve the boundary between transform consistency, causal timestamps and physical sensor calibration.
#
# ## Contents
# - [1.1 Runtime](#11-runtime)
# - [1.2 Sources](#12-sources)
# - [1.3 Numerical Audit](#13-numerical-audit)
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
ROOT = Path(os.environ['G2_NATIVE_CAMERA_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from validate_group3_frame_timing import run  # complete native audit
from handoff import digest, install, load_json  # immutable evidence
INPUT = Path(os.environ['G2_NATIVE_CAMERA_INPUT']).resolve()
SOURCE = Path(os.environ['G2_NATIVE_CAMERA_SOURCE']).resolve()
SETTINGS = os.environ.get('G2_NATIVE_CAMERA_SETTINGS')  # optional source-bound timing declarations
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_QUALITY_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
OUT = Path(os.environ['G2_NATIVE_CAMERA_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_NATIVE_CAMERA_SIZING'])
if os.environ['G2_NATIVE_CAMERA_REVISION'] != SIZING['code_commit']:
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
# #### 1.2.1 Retained Native Run
# Read the completed diagnostic and hash-bound source snapshot. The audit covers all retained acquisitions, both renderer assets and every physics pulse; it does not extend the diagnostic into a full episode.

# %%
# Show the input completion record before checking its evidence.
COMPLETION = load_json(INPUT / 'result.json')
print(f'Native source={SOURCE} input={INPUT} probe_steps={COMPLETION["probe_steps"]} full_episode_steps={COMPLETION["full_episode_steps"]}', flush=True)

# %% [markdown]
# ## 1.3 Numerical Audit
# #### 1.3.1 Complete Camera & Clock Reconciliation
# Reconstruct camera world transforms from recorded PhysX poses and fixed mounts. Rebuild mission epochs from post-step durations, verify every callback and retain nominal-clock differences separately from synchronous wall time.

# %%
# Validate every retained camera and verify exact cache resume.
SUMMARY = run(INPUT, SOURCE, OUT / 'audit', SETTINGS)
RESUMED = run(INPUT, SOURCE, OUT / 'audit', SETTINGS)
if SUMMARY != RESUMED:
    raise ValueError('Native camera resume changed the completed report')
display(SUMMARY)
print(f'Captures={SUMMARY["captures"]} passed={SUMMARY["passed"]} output={OUT / "audit"}', flush=True)

# %% [markdown]
# #### 1.3.2 Native Sensor Profile & Timing Policy
# Inspect the source-bound camera declarations and readiness-epoch selection report. The stale and future boundaries deliberately vary decision epochs against real retained receipts; they do not simulate a sensor or measure new physical latency. Strict selection refuses an unresolved alignment budget.

# %%
# Display retained policy results and unresolved native sensor settings.
PROFILE = load_json(OUT / 'audit/sensor_profile.json')
display({role: {'camera_id': item['camera']['source_camera_prim'], 'resolution_pixels': item['resolution_pixels'], 'sample_period_ns': item['sample_period_ns'], 'timing_policy': item['timing_policy']} for role,item in PROFILE['profiles'].items()})
display(SUMMARY['timing'])
print(f'Sensor profile={OUT / "audit/sensor_profile.json"} timing={OUT / "audit/camera_timing.csv"} calibrated={PROFILE["sensor_calibrated"]}', flush=True)

# %% [markdown]
# ## 1.4 Results
# #### 1.4.1 Transform & Clock Residuals
# Plot the retained maximum transform residuals and nominal-end minus physics-clock differences. A numerical pass does not freeze an alignment budget or measure physical sensor latency.

# %%
# Plot the retained arithmetic residuals beside the distinct clock diagnostic.
FIGURE, AXES = plt.subplots(2, 1)
MAXIMA = SUMMARY['maxima']
AXES[0].barh(list(MAXIMA), list(MAXIMA.values()))
AXES[0].set_xlabel('Maximum absolute residual in named units')
ARMS = SUMMARY['arms']
AXES[1].bar(list(ARMS), [arm['nominal_end_minus_physics_ns'] for arm in ARMS.values()])
AXES[1].set_ylabel('Nominal End Minus Physics (ns)')
FIGURE.tight_layout()
FIGURE.savefig(OUT / 'residuals.png')
install(OUT / 'residuals.sidecar.json', {'source': 'audit/summary.json', 'sha256': digest(OUT / 'audit/summary.json'), 'maxima': MAXIMA, 'arms': ARMS})
display(FIGURE)
plt.close(FIGURE)
print(f'Figure={OUT / "residuals.png"} passed={SUMMARY["passed"]}', flush=True)

# %% [markdown]
# ## 1.5 Compute & Remaining Evidence
# #### 1.5.1 Runtime & Gates
# Retain the executed notebook and its exports with these sidecars. Keep physical camera calibration, sensor timing budgets, sensor imperfections and complete timed episodes unresolved.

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
print(f'Complete elapsed_s={time.monotonic()-STARTED} checkpoint={OUT / "audit/summary.json"} compute={RUN_OUT} frame_pass={SUMMARY["passed"]} latency_calibrated={SUMMARY["sensor_latency_calibrated"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['passed']:
    raise ValueError('Numerical diagnostic or telemetry failed; inspect the retained evidence')
