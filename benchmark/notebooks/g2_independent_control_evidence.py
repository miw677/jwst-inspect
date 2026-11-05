# %% [markdown]
# # 1. Independent Control Evidence
# Verify factorial control generation on the actual published scene. Keep component proof separate from native flight, image observability and scientific dataset acceptance.
#
# ## Contents
# - [1.1 Inputs & Allocation](#11-inputs--allocation)
# - [1.2 Source Component Run](#12-source-component-run)
# - [1.3 Independent Factors](#13-independent-factors)
# - [1.4 Compute & Qualification](#14-compute--qualification)

# %% [markdown]
# ## 1.1 Inputs & Allocation
# #### 1.1.1 Source Identity
# Use the isolated personal worktree, pinned native interpreter and prospectively enrolled control plan. Generate complete source-horizon count streams and the published visual fault representation inside Slurm.

# %%
# Resolve explicit inputs before starting the native child process.
import csv  # retained count table
import json  # source and result receipts
import os  # run parameters
from pathlib import Path  # attempt paths
import subprocess  # pinned native execution
import sys  # component imports
import time  # elapsed wall time
import matplotlib.pyplot as plt  # proof figures
import torch  # CUDA comparisons
from IPython.display import display  # readable evidence
ROOT = Path(os.environ['G2_CONTROL_REPO']).resolve()
PLAN = Path(os.environ['G2_CONTROL_PLAN']).resolve()
OUTPUT = Path(os.environ['G2_CONTROL_OUTPUT']).resolve()
NATIVE_PYTHON = os.environ['G2_CONTROL_NATIVE_PYTHON']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))
from handoff import install, load_json  # immutable proof artifacts
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Control proof requires full mode and a scheduled allocation')
print(f'Control notebook start plan={PLAN} output={OUTPUT} job={os.environ["SLURM_JOB_ID"]}', flush=True)

# %% [markdown]
# ## 1.2 Source Component Run
# #### 1.2.1 Geometry & Counts
# Apply each condition to the real USD stage in an isolated session layer, restore it after each check, and verify that damage never changes the radiation stream. Reuse the completed realization and independently regenerate its count table for exact comparison.

# %%
# Execute the actual CUDA/USD component path and retain all child output.
COMMAND = [NATIVE_PYTHON, '-B', str(ROOT/'benchmark/src/experiments/control_component_probe.py'), '--plan', str(PLAN), '--output', str(OUTPUT/'components')]
print(f'Control component launch command={COMMAND}', flush=True)
with (OUTPUT/'components.log').open('x') as STREAM:
    PROCESS = subprocess.Popen(COMMAND, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
    for LINE in PROCESS.stdout:
        STREAM.write(LINE)
        STREAM.flush()
        print(LINE.rstrip(), flush=True)
    CODE = PROCESS.wait()
if CODE:
    raise RuntimeError(f'Control component process failed status={CODE}; retain {OUTPUT/"components.log"}')
REPORT = load_json(OUTPUT/'components/summary.json')
display(REPORT)

# %% [markdown]
# ## 1.3 Independent Factors
# #### 1.3.1 Complete Count History
# Plot the complete source-horizon proxy counts. Use the same background realization for all controls and a separately seeded excess component for the radiation factor. A visible plot difference does not establish detector calibration or native event observability.

# %%
# Reduce the retained complete count table on the granted device.
with Path(REPORT['realization']['files']['radiation.csv']['path']).open() as STREAM:
    ROWS = list(csv.DictReader(STREAM))
VALUES = torch.tensor([[float(row[key]) for key in ('integration_end_ns', 'background_count', 'elevated_count')] for row in ROWS], device='cuda', dtype=torch.float64)
FIGURE, AXIS = plt.subplots(figsize=(10, 4))
AXIS.plot((VALUES[:, 0]/1e9).cpu().tolist(), VALUES[:, 1].cpu().tolist(), label='Background proxy')
AXIS.plot((VALUES[:, 0]/1e9).cpu().tolist(), VALUES[:, 2].cpu().tolist(), label='Independent radiation proxy', alpha=0.7)
AXIS.set(xlabel='Integration End (s)', ylabel='Counts Per Interval')
AXIS.legend()
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'counts.png')
install(OUTPUT/'counts.sidecar.json', {'source': REPORT['realization']['files']['radiation.csv'], 'cases': REPORT['cases'], 'qualification': 'Synthetic count proxy, not flight evidence'})
display(FIGURE)
plt.close(FIGURE)
print(f'Control counts verified rows={len(ROWS)} source_unchanged={REPORT["source_scene_unchanged"]} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.4 Compute & Qualification
# #### 1.4.1 Retained Run Boundary
# Retain process and shared-device telemetry beside the component proof. Native callbacks, paired render observability and complete controlled trajectories require their own real runs; this proof does not clear them.

# %%
# Show the actual sampled resource history and explicit remaining qualification.
SAMPLES = [json.loads(line) for line in (OUTPUT/'components/gpu_samples.jsonl').read_text().splitlines()]
FIGURE, AXES = plt.subplots(3, 1, figsize=(10, 8))
if SAMPLES:
    SECONDS = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
    AXES[0].plot(SECONDS, [float(row['sample'].split(',')[1]) for row in SAMPLES], label='Shared GPU Activity (%)')
    AXES[0].plot(SECONDS, [row.get('cpu_percent') for row in SAMPLES], label='Process CPU (%)')
    AXES[1].plot(SECONDS, [float(row['sample'].split(',')[2]) for row in SAMPLES], label='Shared GPU Memory (MiB)')
    AXES[1].plot(SECONDS, [float(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES], label='Process RAM (MiB)')
    AXES[2].plot(SECONDS, [row['disk_bytes']/2**20 for row in SAMPLES], label='Process Disk Bytes (MiB)')
    AXES[2].plot(SECONDS, [row['network_host_bytes']/2**20 for row in SAMPLES], label='Host Network Bytes (MiB)')
    for AXIS in AXES:
        AXIS.legend()
        AXIS.set_xlabel('Elapsed (s)')
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'compute.png')
install(OUTPUT/'compute.sidecar.json', {'samples': SAMPLES, 'qualification': 'Device activity and network include co-tenants; no throughput attribution'})
display(FIGURE)
plt.close(FIGURE)
print(f'Control proof finished component_passed={REPORT["component_checks_passed"]} native_callbacks_executed={REPORT["native_callbacks_executed"]} scientific_acceptance={REPORT["scientific_acceptance"]} elapsed_s={time.monotonic()-STARTED} report={OUTPUT/"components/summary.json"}', flush=True)
