# %% [markdown]
# # 1. Native Frame & Temporal Evidence
# Audit the complete retained mounted-camera sequence for G2-16 and G2-18. Keep native truth separate from learned observations and current-flight acceptance.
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
ROOT = Path(os.environ['G2_QUALITY_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from retained_quality import run  # complete GPU audit
from audit_group1 import audit  # source inventory
from handoff import digest, install, load_json  # immutable evidence
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_QUALITY_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
OUT = Path(os.environ['G2_QUALITY_OUTPUT']).resolve()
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
# #### 1.2.1 Complete Sequence
# Reuse verified source inventory on resume. Hash every capture and state declaration without decoding or resizing images.

# %%
# Verify the publication-backed inventory at full sequence length.
SOURCE = ROOT / 'benchmark/configs/g2_h05_source.json'
SOURCE_AUDIT = audit(load_json(SOURCE), OUT / 'source')
print(f'Source frames={SOURCE_AUDIT["summary"]["frames"]} scope={SOURCE_AUDIT["capture_scope"]}', flush=True)

# %% [markdown]
# ## 1.3 Numerical Audit
# #### 1.3.1 Camera & Target Transforms
# Batch the entire sequence on the granted device. Compare body and mount composition with recorded camera poses, then check optical-frame quaternion and position round trips. The native target frame is not silently substituted for the canonical JWST model origin.

# %%
# Execute or resume the complete source-bound frame and timing diagnostic.
SUMMARY = run(OUT / 'source/source_audit.json', OUT / 'quality')
RESUMED = run(OUT / 'source/source_audit.json', OUT / 'quality')
if RESUMED != SUMMARY:
    raise ValueError('Verified resume changed the completed numerical report')
QUALITY = load_json(OUT / 'quality/temporal_quality.json')
COMPATIBILITY = load_json(OUT / 'quality/compatibility.json')
display(SUMMARY)
print(f'Numerical audit frames={SUMMARY["frames"]} consistency={SUMMARY["recorded_frame_consistency_pass"]} canonical_frame={SUMMARY["canonical_target_frame_validated"]}', flush=True)

# %% [markdown]
# ## 1.4 Results
# #### 1.4.1 Residuals & Missing Evidence
# Read the numerical values from retained sidecars. Missing delivery or lineage evidence remains unavailable; it does not pass a gate.

# %%
# Display the measured diagnostics and source compatibility classifications.
display(QUALITY)
display(COMPATIBILITY['rows'])
FIGURE, AX = plt.subplots()
NAMES = list(SUMMARY['residuals'])
AX.barh(NAMES, [SUMMARY['residuals'][name]['maximum'] for name in NAMES])
AX.set_xlabel('Maximum residual in the named quantity units')
AX.set_title('Retained Native Frame Consistency')
FIGURE.tight_layout()
FIGURE.savefig(OUT / 'frame_residuals.png')
install(OUT / 'frame_residuals.sidecar.json', {'source': 'quality/summary.json', 'sha256': digest(OUT / 'quality/summary.json'), 'residuals': SUMMARY['residuals']})
display(FIGURE)
plt.close(FIGURE)
print(f'Residual figure={OUT / "frame_residuals.png"} timing_report={OUT / "quality/temporal_quality.json"}', flush=True)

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
print(f'Complete elapsed_s={time.monotonic()-STARTED} checkpoint={OUT / "quality/summary.json"} compute={RUN_OUT} frame_pass={SUMMARY["recorded_frame_consistency_pass"]} dynamics_validated={SUMMARY["receiver_dynamics_validated"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['recorded_frame_consistency_pass']:
    raise ValueError('Numerical diagnostic or telemetry failed; inspect the retained evidence')
