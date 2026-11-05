# %% [markdown]
# # 1. Temporal Observable-Time Measurements
# Fit the frozen radiation reference using its independent healthy family, score every declared development pilot window, and inspect removed-face geometry at every valid delivered damaged view. Keep measured detector-conditioned times separate from physical detectability, deployment latency and whole-mission acceptance.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Measured Native Stages](#3-measured-native-stages)
# - [4. Findings & Compute](#4-findings--compute)

# %% [markdown]
# ## 2. Inputs & Allocation
# #### 2.1 Frozen Protocols & Measured Sizing
# Require the completed CUDA sizing evidence and exact prepared sources. Preserve historical failed receipts and perform no new native trajectory capture.

# %%
# Bind the prepared full-mode invocation and display its measured operating point.
import json  # retained source and result identities
import os  # declared notebook configuration
import subprocess  # pinned native child process
import sys  # local verification helpers
import time  # notebook wall time
from pathlib import Path  # source and evidence locations
import matplotlib.pyplot as plt  # retained scalar compute plots
from IPython.display import display  # evidence summaries
REPO = Path(os.environ['G2_OBSERVABLE_REPO']).resolve()
MANIFEST = Path(os.environ['G2_OBSERVABLE_MANIFEST']).resolve()
OUTPUT = Path(os.environ['G2_OBSERVABLE_OUTPUT']).resolve()
MANIFEST_SHA256 = os.environ['G2_OBSERVABLE_MANIFEST_SHA256']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from observable_measurements import digest, load, reference, verify_plan, verify_result, write  # strict retained evidence checks
if RUN_MODE != 'full' or not JOB.isdecimal() or digest(MANIFEST) != MANIFEST_SHA256:
    raise ValueError('Observable evidence requires full scheduled execution and its unchanged prepared manifest')
PLAN, SIZING = verify_plan(MANIFEST)
print(f'Observable notebook start job={JOB} batch_rows={PLAN["selected_batch_rows"]} geometry_frames={PLAN["geometry_frames"]} measured_peak_mib={PLAN["expected_peak_mib"]["value"]} output={OUTPUT}', flush=True)
display({'sizing_job': SIZING['job'], 'selected_batch_rows': PLAN['selected_batch_rows'], 'geometry_batch': PLAN['geometry_batch'], 'scope': PLAN['scope']})

# %% [markdown]
# ## 3. Measured Native Stages
# #### 3.1 Radiation Calibration & Separate Damage Geometry
# Execute array work in the pinned native Python under the actual shard grant. Persist the healthy threshold before evaluation, retain all abstentions, and keep geometric clipping separate from occlusion and rendered contrast. The runtime records sampler failures and unavailable process-memory readings explicitly.

# %%
# Execute the source-bound CUDA child and retain any failed stage evidence.
COMMAND = [PLAN['native_python'], '-B', str(REPO/'benchmark/src/experiments/observable_measurements.py'), 'run', '--manifest', str(MANIFEST), '--output', str(OUTPUT)]
from observable_execution import command  # host scheduler and pinned native launch
COMMAND = command(REPO, COMMAND, PLAN['native_pythonpath'], PLAN['native_library_path'], PLAN['native_plugin_path'], OUTPUT.parent/'allocation.txt')
CHILD_ENVIRONMENT = {**os.environ, 'G2_OBSERVABLE_EXPECTED_UUID': PLAN['device']['uuid'], 'G2_OBSERVABLE_GRES': PLAN['device']['gres']}
print(f'Observable native command={COMMAND}', flush=True)
subprocess.run(COMMAND, cwd=REPO, env=CHILD_ENVIRONMENT, check=True)
RESULT, RADIATION, GEOMETRY = verify_result(OUTPUT)
if RESULT['job_id'] != JOB:
    raise ValueError('Native measurement belongs to another scheduler job')
print(f'Observable native complete radiation_decisions={RADIATION["evaluation_decisions"]} geometry_views={GEOMETRY["frames"]} elapsed_s={RESULT["elapsed_s"]}', flush=True)
display({'radiation_events': RADIATION['event_measurements'], 'geometry_status': GEOMETRY['status_counts'], 'runtime_process_memory_unavailable_samples': RESULT['runtime']['process_memory_unavailable_samples']})

# %% [markdown]
# ## 4. Findings & Compute
# #### 4.1 Measured Results & Explicit Limits
# Report detector-conditioned development observations from the frozen threshold. A geometric candidate requires a separate surface-visibility measurement; it is not a visible-positive label. The original complete-trajectory admission, physical calibration and deployment alert timing remain unchanged.

# %%
# Plot retained runtime samples and bind the numerical sidecar to this proof.
RUNTIME = OUTPUT/RESULT['runtime']['path']
PROGRESS = [json.loads(line) for line in (RUNTIME/'progress.jsonl').read_text().splitlines()]
SAMPLES = [json.loads(line) for line in (RUNTIME/'telemetry.jsonl').read_text().splitlines()]
ELAPSED = [row['elapsed_s'] for row in PROGRESS]
FIGURE, AXES = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
AXES[0].plot(ELAPSED, [row['allocated_bytes']/1024**2 for row in PROGRESS], label='CUDA allocated MiB')
AXES[0].plot(ELAPSED, [row['reserved_bytes']/1024**2 for row in PROGRESS], label='CUDA reserved MiB')
AVAILABLE = [row for row in SAMPLES if row['process_memory_available']]
AXES[0].plot([row['elapsed_s'] for row in AVAILABLE], [row['process_mib'] for row in AVAILABLE], marker='.', label='Process GPU MiB')
AXES[0].set_ylabel('Memory MiB')
AXES[0].legend()
AXES[1].plot(ELAPSED, [row['completed_rows'] for row in PROGRESS], label='Completed rows or views')
AXES[1].set_ylabel('Progress')
AXES[1].set_xlabel('Elapsed seconds')
AXES[1].legend()
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'compute.png')
plt.show()
write(OUTPUT/'compute.sidecar.json', {'schema': 'g2_observable_compute_v1', 'progress': reference(RUNTIME/'progress.jsonl'), 'telemetry': reference(RUNTIME/'telemetry.jsonl'), 'process_memory_unavailable_samples': RESULT['runtime']['process_memory_unavailable_samples'], 'sample_s': RESULT['runtime']['sample_s'], 'progress_units': 'Radiation rows followed by geometry views; phases remain distinct in the source', 'figure': reference(OUTPUT/'compute.png')})
print(f'Observable compute retained samples={len(SAMPLES)} process_memory_unavailable={RESULT["runtime"]["process_memory_unavailable_samples"]} figure={OUTPUT/"compute.png"}', flush=True)

# %% [markdown]
# #### 4.2 Verified Proof & Remaining Acceptance
# Retain both stage receipts with the executed notebook. Preserve source hashes and leave incomplete scientific or delivery claims explicit.

# %%
# Verify the final artifacts and print the task-scoped result.
FINAL, RADIATION, GEOMETRY = verify_result(OUTPUT)
PROOF = {'schema': 'g2_observable_notebook_proof_v1', 'job_id': JOB, 'manifest': reference(MANIFEST), 'measurement': reference(OUTPUT/'receipt.json'), 'radiation': reference(OUTPUT/'radiation/receipt.json'), 'geometry': reference(OUTPUT/'geometry/receipt.json'), 'compute': reference(OUTPUT/'compute.sidecar.json'), 'all_declared_inputs_processed': FINAL['all_pilot_windows_scored'] and FINAL['all_delivered_damage_views_measured'], 'radiation_operational_observability_measured': FINAL['radiation_operational_observability_measured'], 'rendered_damage_observability_measured': False, 'full_trajectory_acceptance': False, 'scientific_acceptance': False, 'elapsed_s': time.monotonic()-STARTED}
write(OUTPUT/'notebook-proof.json', PROOF)
display(PROOF)
print(f'Observable proof complete radiation_operational_observability={PROOF["radiation_operational_observability_measured"]} rendered_damage_observability={PROOF["rendered_damage_observability_measured"]} proof={OUTPUT/"notebook-proof.json"} elapsed_s={PROOF["elapsed_s"]}', flush=True)
