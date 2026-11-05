# %% [markdown]
# # 1. Receiving Frame Validation
# Validate the complete sealed dynamics reference trajectory collection through the Benchmark receiving conversions for G2-16 and G2-18. Keep fixture conversion evidence separate from native force propagation and measured sensors.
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
ROOT = Path(os.environ['G2_RECEIVING_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from validate_receiving_frames import run, sources  # complete receiving audit
from dynamics_reference import DEFAULT_CONFIG  # pinned reference configuration
from handoff import digest, install, load_json  # immutable evidence
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_QUALITY_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
OUT = Path(os.environ['G2_RECEIVING_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_RECEIVING_SIZING'])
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
# #### 1.3.1 Complete Receiving Conversion
# Carry every reference state into the rotating and target-body frames with its frame-rate velocity term. Reconstruct the frames from the sealed ephemeris and frozen attitude settings, then compare against the independently retained reference outputs.

# %%
# Validate every trajectory row and verify exact cache resume.
SUMMARY = run(OUT / 'receiving')
RESUMED = run(OUT / 'receiving')
if SUMMARY != RESUMED:
    raise ValueError('Receiving resume changed the completed report')
display(SUMMARY)
print(f'Receiving samples={SUMMARY["samples"]} cases={SUMMARY["cases"]} passed={SUMMARY["passed"]} csv={OUT / "receiving/case_residuals.csv"}', flush=True)

# %% [markdown]
# ## 1.4 Results
# #### 1.4.1 Conversion Residuals
# Display the maxima retained in the report. The no-frame-rate control measures the error from omitting a required term; it does not alter the accepted conversion.

# %%
# Plot source-backed residual maxima and retain their numerical sidecar.
FIGURE, AX = plt.subplots()
NAMES = list(SUMMARY['maxima'])
AX.barh(NAMES, [SUMMARY['maxima'][name] for name in NAMES])
AX.set_xscale('log')
AX.set_xlabel('Maximum residual in the named quantity units, logarithmic scale')
AX.set_title('Reference Receiving Conversion')
FIGURE.tight_layout()
FIGURE.savefig(OUT / 'receiving_residuals.png')
install(OUT / 'receiving_residuals.sidecar.json', {'source': 'receiving/summary.json', 'sha256': digest(OUT / 'receiving/summary.json'), 'maxima': SUMMARY['maxima']})
display(FIGURE)
plt.close(FIGURE)
print(f'Figure={OUT / "receiving_residuals.png"} passed={SUMMARY["passed"]}', flush=True)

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
print(f'Complete elapsed_s={time.monotonic()-STARTED} checkpoint={OUT / "receiving/summary.json"} compute={RUN_OUT} frame_pass={SUMMARY["passed"]} native_executed={SUMMARY["native_executed"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['passed']:
    raise ValueError('Numerical diagnostic or telemetry failed; inspect the retained evidence')
