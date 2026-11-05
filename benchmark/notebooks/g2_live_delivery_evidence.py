# %% [markdown]
# # 1. Live Camera Delivery
# Audit the complete retained native delivery probe for G2-16 and G2-18. Verify source preparation, modeled availability, actual inference completion and controller consumption against the original physics clock. Preserve this executed notebook beside the native attempt, complete model ledger and exports.
#
# ## Contents
# - [1.1 Runtime & Inputs](#11-runtime--inputs)
# - [1.2 Native Evidence](#12-native-evidence)
# - [1.3 Delivery Audit](#13-delivery-audit)
# - [1.4 Findings](#14-findings)
# - [1.5 Compute & Qualification](#15-compute--qualification)

# %% [markdown]
# ## 1.1 Runtime & Inputs
# #### 1.1.1 Allocation & Identity
# Use the existing frame-quality environment and pinned requirements. Full mode audits every source capture, queue operation, decision and model call in the retained probe; it does not reinterpret a bounded prefix as a complete flight.

# %%
# Resolve the evidence and inspect the scheduled device.
import os  # explicit launch parameters
import sys  # local source imports
from pathlib import Path  # retained paths
import time  # measured elapsed time
import json  # native telemetry
import threading  # bounded telemetry lifetime
import subprocess  # device and scheduler evidence
import random  # project seed
import psutil  # host telemetry
import torch  # granted device reductions
import matplotlib.pyplot as plt  # evidence figures
from IPython.display import display  # notebook results
ROOT = Path(os.environ['G2_LIVE_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from validate_live_delivery import run  # whole native census
from handoff import digest, install, load_json  # immutable receipts
INPUT = Path(os.environ['G2_LIVE_INPUT']).resolve()
OUTPUT = Path(os.environ['G2_LIVE_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_LIVE_SIZING'])
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_SENSOR_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
STARTED = time.monotonic()
if RUN_MODE != 'full' or SAMPLE_S <= 0 or not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise ValueError('Full live-delivery audit requires one scheduled GPU and positive telemetry cadence')
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
UUID = 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-')
BUDGET_MIB = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
if UUID != SIZING['gpu_uuid']['value'] or DEVICE.total_memory != SIZING['vram_bytes']['value'] or BUDGET_MIB <= 0:
    raise ValueError('Detected allocation differs from the sourced sizing record')
torch.cuda.set_per_process_memory_fraction(BUDGET_MIB*2**20/DEVICE.total_memory)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
OUTPUT.mkdir(parents=True, exist_ok=True)
EXECUTION = OUTPUT / 'executions' / os.environ['SLURM_JOB_ID']
EXECUTION.mkdir(parents=True, exist_ok=False)
print(f'Live delivery proof job={os.environ["SLURM_JOB_ID"]} device={DEVICE.name} uuid={UUID} budget_mib={BUDGET_MIB} torch={torch.__version__} cuda={torch.version.cuda} mode={RUN_MODE} input={INPUT}', flush=True)

# %% [markdown]
# #### 1.1.2 Resource Sampling
# Retain audit CPU, memory and I/O alongside device counters. Device and network totals can include co-tenants; native execution has its own original sampler.

# %%
# Start bounded telemetry and keep every sample.
SAMPLES, ERRORS, STOP = [], [], threading.Event()
PROCESS = psutil.Process()
def sample():
    while not STOP.is_set():
        try:
            raw = subprocess.check_output(['nvidia-smi', '-i', UUID, '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True)
            gpu = [float(value) for value in raw.strip().split(',')]
            io, net = PROCESS.io_counters(), psutil.net_io_counters()
            SAMPLES.append({'seconds': time.monotonic()-STARTED, 'cpu_percent': PROCESS.cpu_percent(), 'gpu_percent': gpu[0], 'gpu_memory_mib': gpu[1], 'ram_mib': PROCESS.memory_info().rss/2**20, 'disk_mib': (io.read_bytes+io.write_bytes)/2**20, 'network_host_mib': (net.bytes_recv+net.bytes_sent)/2**20})
        except Exception as error:
            ERRORS.append(str(error))
        STOP.wait(SAMPLE_S)
SAMPLER = threading.Thread(target=sample, daemon=True)
SAMPLER.start()
print(f'Audit telemetry started cadence_s={SAMPLE_S} output={EXECUTION}', flush=True)

# %% [markdown]
# ## 1.2 Native Evidence
# #### 1.2.1 Original Runtime & Completion
# Inspect the actual native job, original render fidelity and action review before replaying metadata. Missing alignment budgets and incomplete flight acceptance remain explicit. Native source images and model-ledger responses are retained verbatim outside this notebook.

# %%
# Show the source execution and its unresolved scientific gates.
NATIVE = load_json(INPUT / 'result.json')
START = load_json(INPUT / 'started.json')
REVIEW = load_json(INPUT / 'review/report.json')
display({'native_job': START['job_id'], 'elapsed_s': NATIVE['elapsed_s'], 'probe_steps': NATIVE['probe_steps'], 'full_episode_steps': NATIVE['full_episode_steps'], 'pending': REVIEW['pending']})
print(f'Native result={INPUT / "result.json"} ledger={INPUT / "model-ledger"} telemetry={INPUT / "gpu_samples.jsonl"} full_flight={NATIVE["probe_steps"] is None}', flush=True)

# %% [markdown]
# ## 1.3 Delivery Audit
# #### 1.3.1 Complete Causal Census
# Rebuild every queue transition from its original source receipt and callback. Check every selected image against the actual inference request and response, then match the completed belief with the native controller intent. Verify the complete audit repeats without changing its report.

# %%
# Audit every retained arm and verify exact report reuse.
SUMMARY = run(INPUT, OUTPUT / 'audit')
RESUMED = run(INPUT, OUTPUT / 'audit')
if SUMMARY != RESUMED:
    raise ValueError('Completed delivery audit changed on resume')
display(SUMMARY['roles'])
print(f'Delivery audit passed={SUMMARY["passed"]} model_calls={SUMMARY["model_calls"]} premature_calls={SUMMARY["premature_model_calls"]} forbidden_fields={SUMMARY["forbidden_input_fields"]}', flush=True)

# %% [markdown]
# ## 1.4 Findings
# #### 1.4.1 Availability & Actual Inference
# Plot every decision status and compare captures with actual model calls. Count only completed, selected-image inference. Modeled delays exercise software causality and do not measure physical sensor latency.

# %%
# Reduce the complete census on the device and retain its plotted source.
ROLES = list(SUMMARY['roles'])
COUNTS = torch.tensor([[SUMMARY['roles'][role][name] for name in ('captures', 'decisions', 'inferences', 'delayed_inferences')] for role in ROLES], device='cuda', dtype=torch.int64)
TOTALS = COUNTS.sum(dim=0).cpu().tolist()
FIGURE, AXES = plt.subplots(2, 1)
for INDEX, NAME in enumerate(('captures', 'decisions', 'inferences', 'delayed_inferences')):
    AXES[0].plot(ROLES, COUNTS[:, INDEX].cpu().tolist(), marker='o', label=NAME)
STATUSES = sorted({status for role in ROLES for status in SUMMARY['roles'][role]['decision_status']})
for ROLE in ROLES:
    AXES[1].plot(STATUSES, [SUMMARY['roles'][ROLE]['decision_status'].get(status, 0) for status in STATUSES], marker='o', label=ROLE)
for AXIS in AXES:
    AXIS.legend()
    AXIS.set_ylabel('Count')
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'delivery.png')
install(EXECUTION / 'delivery.sidecar.json', {'source': str(OUTPUT / 'audit/summary.json'), 'sha256': digest(OUTPUT / 'audit/summary.json'), 'totals': TOTALS})
display(FIGURE)
plt.close(FIGURE)
print(f'Native totals captures_decisions_inferences_delayed={TOTALS} chart={EXECUTION / "delivery.png"}', flush=True)

# %% [markdown]
# ## 1.5 Compute & Qualification
# #### 1.5.1 Timing Evidence & Remaining Gates
# Preserve both native and audit resource records. Sensor operating parameters, a frozen alignment budget, remaining imperfections and full temporal sequences still require evidence. Retain this executed notebook, HTML, standard PDF and manifest together for delivery.

# %%
# Seal telemetry and plot each measured resource family.
STOP.set()
SAMPLER.join()
install(EXECUTION / 'compute.json', {'samples': SAMPLES, 'errors': ERRORS, 'job_id': os.environ['SLURM_JOB_ID'], 'native_telemetry': str(INPUT / 'gpu_samples.jsonl'), 'native_telemetry_sha256': digest(INPUT / 'gpu_samples.jsonl')})
FIGURE, AXES = plt.subplots(3, 1, sharex=True)
for AXIS, NAMES in zip(AXES, (('cpu_percent', 'gpu_percent'), ('ram_mib', 'gpu_memory_mib'), ('disk_mib', 'network_host_mib'))):
    for NAME in NAMES:
        AXIS.plot([row['seconds'] for row in SAMPLES], [row[NAME] for row in SAMPLES], label=NAME)
    AXIS.legend()
AXES[-1].set_xlabel('Audit elapsed seconds')
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'compute.png')
install(EXECUTION / 'compute.sidecar.json', {'source': 'compute.json', 'sha256': digest(EXECUTION / 'compute.json')})
display(FIGURE)
plt.close(FIGURE)
install(EXECUTION / 'proof.json', {'job_id': os.environ['SLURM_JOB_ID'], 'native_job_id': START['job_id'], 'summary_sha256': digest(OUTPUT / 'audit/summary.json'), 'sizing': SIZING, 'elapsed_s': time.monotonic()-STARTED, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'passed': SUMMARY['passed'], 'sensor_calibrated': False, 'pilot_accepted': False})
print(f'Proof finished elapsed_s={time.monotonic()-STARTED} summary={OUTPUT / "audit/summary.json"} sensor_calibrated={SUMMARY["sensor_calibrated"]} pilot_accepted={SUMMARY["pilot_accepted"]} telemetry_errors={ERRORS}', flush=True)
if ERRORS or not SUMMARY['passed'] or torch.cuda.max_memory_reserved() > BUDGET_MIB*2**20:
    raise ValueError('Live-delivery audit or resource evidence failed')
