# %% [markdown]
# # 1. Native State & Force Reconciliation
# Reconcile every retained native truth packet and the complete sealed reference gravity collection for G2-16, G2-18 and G2-23. Preserve the boundary between arithmetic consistency, physical model differences and live flight acceptance.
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
ROOT = Path(os.environ['G2_RECONCILIATION_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from validate_native_reconciliation import run  # complete native reconciliation
from validate_receiving_frames import sources  # sealed reference admission
from dynamics_reference import DEFAULT_CONFIG  # pinned reference configuration
from handoff import digest, install, load_json  # immutable evidence
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_QUALITY_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
OUT = Path(os.environ['G2_RECONCILIATION_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_RECONCILIATION_SIZING'])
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
# #### 1.2.1 Sealed Collection
# Verify the complete reference interface, manifest and frozen frame parameters before numerical processing.

# %%
# Verify source identity and show the declared fixture scope.
REFERENCE, PATHS, INPUTS, KNOBS = sources(DEFAULT_CONFIG)
print(f'Reference cases={REFERENCE["cases"]} windows={REFERENCE["windows"]} contract={REFERENCE["reference"]} inputs={INPUTS}', flush=True)

# %% [markdown]
# ## 1.3 Numerical Audit
# #### 1.3.1 Complete Native Reconciliation
# Convert recorded centre-of-mass state to the body origin with rotation and mass-rate terms, retain heliocentric origin conversion, and compare the two point-mass expressions on identical reference states. Check the native expression against the independently sealed force inventory. Archive snapshots do not establish native midpoint force timing or current vehicle calibration.

# %%
# Validate every trajectory row and verify exact cache resume.
SUMMARY = run(OUT / 'reconciliation')
RESUMED = run(OUT / 'reconciliation')
if SUMMARY != RESUMED:
    raise ValueError('Receiving resume changed the completed report')
display(SUMMARY)
print(f'Native frames={SUMMARY["native_states"]["frames"]} gravity_samples={SUMMARY["gravity"]["samples"]} passed={SUMMARY["passed"]} output={OUT / "reconciliation"}', flush=True)

# %% [markdown]
# ## 1.4 Results
# #### 1.4.1 Conversion Residuals
# Display the maxima retained in the report. The omission diagnostics show the COM offset and velocity terms. Gravity residuals compare the native expression with the independently retained inventory, with identical source centres and constants.

# %%
# Plot the retained omission effects and gravity residuals without conflating their units.
FIGURE, AXES = plt.subplots(2, 1)
EFFECTS = SUMMARY['native_states']['effects']
NAMES = [name for name in EFFECTS if name.startswith('omitted_')]
AXES[0].barh(NAMES, [EFFECTS[name]['maximum'] for name in NAMES])
AXES[0].set_xscale('log')
AXES[0].set_xlabel('Maximum omitted term in the named units')
AXES[0].set_title('Recorded COM & Body Origin')
WINDOWS = SUMMARY['gravity']['windows']
AXES[1].bar([str(row['window']) for row in WINDOWS], [row['max_inventory_relative_error'] for row in WINDOWS])
AXES[1].set_yscale('log')
AXES[1].set_xlabel('Sealed reference window')
AXES[1].set_ylabel('Relative gravity error')
FIGURE.tight_layout()
FIGURE.savefig(OUT / 'reconciliation.png')
install(OUT / 'reconciliation.sidecar.json', {'source': 'reconciliation/summary.json', 'sha256': digest(OUT / 'reconciliation/summary.json'), 'effects': EFFECTS, 'gravity_windows': WINDOWS})
display(FIGURE)
plt.close(FIGURE)
print(f'Figure={OUT / "reconciliation.png"} passed={SUMMARY["passed"]}', flush=True)

# %% [markdown]
# ## 1.5 Compute & Remaining Evidence
# #### 1.5.1 Runtime & Gates
# Retain the executed notebook and its exports with these sidecars. Keep dynamics convergence, canonical target-origin calibration, sensor imperfections and the new paired flight unresolved.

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
print(f'Complete elapsed_s={time.monotonic()-STARTED} checkpoint={OUT / "reconciliation/summary.json"} compute={RUN_OUT} frame_pass={SUMMARY["passed"]} native_executed={SUMMARY["native_executed"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['passed']:
    raise ValueError('Numerical diagnostic or telemetry failed; inspect the retained evidence')
