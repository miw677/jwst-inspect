# %% [markdown]
# # 1. G2-16 Live Inference Guard
# Execute the actual checkpoint on full-resolution retained native images through the guarded session. Retain rejected requests, complete model ledgers, allocation and telemetry. This verifies the inference entry point without claiming a new simulator flight or an observation-only controller.
#
# ## Contents
# - [2. Inputs & Identity](#2-inputs--identity)
# - [3. Real Model Verification](#3-real-model-verification)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Identity
# ### 2.1 Scheduled GPU Execution
# Use the pinned container and a sourced sizing record. Keep the original native attempt and its runtime export unchanged.

# %%
# Resolve explicit inputs and verify the container before starting model work.
import json  # retained receipts
import os  # execution parameters
from pathlib import Path  # evidence paths
import subprocess  # real container Python
import sys  # proof helpers
import time  # elapsed time
import matplotlib.pyplot as plt  # telemetry display

REPO = Path(os.environ['G2_GUARD_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_GUARD_ATTEMPT']).resolve()
NATIVE = Path(os.environ['G2_GUARD_NATIVE']).resolve()
HARNESS = Path(os.environ['G2_GUARD_HARNESS']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
JOB = os.environ['SLURM_JOB_ID']
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # verified evidence
PIN = load_json(REPO/'benchmark/configs/g2_native_projection_environment.json')
if RUN_MODE != 'full' or digest(PIN['container']) != PIN['container_sha256']:
    raise ValueError('Real guard proof requires full mode and the pinned container')
print(f'Guard proof job={JOB} native={NATIVE} harness={HARNESS} attempt={ATTEMPT} mode={RUN_MODE}', flush=True)

# %% [markdown]
# ## 3. Real Model Verification
# ### 3.1 Refuse Before Inference
# Execute forbidden-field, timestamp, identity and partial-batch refusals around each real model call. Repeat valid requests to verify guarded cache access. Preserve partial notebook output if execution fails.

# %%
# Stream actual model progress and require a successful exit.
COMMAND = [PIN['python'], '-B', str(REPO/'benchmark/src/temporal/inference_guard_entry.py'),
           '--native', str(NATIVE), '--output', str(ATTEMPT/'result'), '--harness', str(HARNESS), '--sizing', str(ATTEMPT/'sizing.json')]
with (ATTEMPT/'model.log').open('a') as STREAM:
    PROCESS = subprocess.Popen(COMMAND, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for LINE in PROCESS.stdout:
        STREAM.write(LINE)
        STREAM.flush()
        print(LINE.rstrip(), flush=True)
    EXIT_CODE = PROCESS.wait()
install(ATTEMPT/'model_exit.json', {'returncode': EXIT_CODE, 'command': COMMAND})
if EXIT_CODE:
    raise RuntimeError(f'Real guard proof failed status={EXIT_CODE}; preserve {ATTEMPT/"model.log"}')
RESULT = load_json(ATTEMPT/'result/receipt.json')
print(f'Guard proof passed calls={RESULT["model_calls"]} refusals={len(RESULT["refusals"])} cache_checks={len(RESULT["cache_checks"])}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Compute & Scope
# Plot allocation telemetry and report actual inference outcomes. Physical sensor calibration, target-frame validation, whole-controller privilege and mission acceptance remain separate gates.

# %%
# Show retained compute samples and the source-bound result paths.
SAMPLES = [json.loads(line) for line in (ATTEMPT/'result'/RESULT['telemetry_path']).read_text().splitlines()]
if not SAMPLES:
    raise ValueError('Model proof has no telemetry')
ELAPSED = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
SERIES = {
    'GPU Activity (%)': [float(row['sample'].split(',')[1]) for row in SAMPLES],
    'Device Memory (MiB)': [float(row['sample'].split(',')[2]) for row in SAMPLES],
    'CPU (%)': [row['cpu_percent'] for row in SAMPLES],
    'Host Memory (MiB)': [float(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES],
    'Disk Bytes': [row['disk_bytes'] for row in SAMPLES],
    'Host Network Bytes': [row['network_host_bytes'] for row in SAMPLES]}
FIGURE, AXES = plt.subplots(len(SERIES), 1, sharex=True, figsize=(10, 12))
for AXIS, (LABEL, VALUES) in zip(AXES, SERIES.items(), strict=True):
    AXIS.plot(ELAPSED, VALUES)
    AXIS.set_ylabel(LABEL)
AXES[-1].set_xlabel('Elapsed Seconds')
FIGURE.tight_layout()
plt.show()
print(f'Guard conclusion passed={RESULT["passed"]} model_calls={RESULT["model_calls"]} rejected_before_model={len(RESULT["refusals"])} elapsed_s={time.monotonic()-STARTED} receipt={ATTEMPT/"result/receipt.json"} new_flight={RESULT["new_simulator_flight"]} calibrated={RESULT["sensor_calibrated"]}', flush=True)
