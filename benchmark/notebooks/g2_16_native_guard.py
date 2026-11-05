# %% [markdown]
# # 1. G2-16 Native Guard Verification
# Execute a bounded native prefix with new full-resolution captures, the actual model and a live inference guard. Bind each guard epoch to native selection and model completion. Preserve the full mission declaration and keep complete mission, physical calibration and controller privilege acceptance separate.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Native Execution](#3-native-execution)
# - [4. Guard Acceptance](#4-guard-acceptance)
# - [5. Findings & Compute](#5-findings--compute)

# %% [markdown]
# ## 2. Inputs & Allocation
# ### 2.1 Measured Prefix
# Verify source identities and the allocation before starting the simulator. Keep the original renderer, image dimensions, samples and protocol settings.

# %%
# Resolve the sourced prefix and verify the granted GPU.
import json  # retained telemetry
import os  # execution configuration
from pathlib import Path  # source and evidence paths
import subprocess  # actual native process
import sys  # personal source imports
import time  # measured duration
import matplotlib.pyplot as plt  # resource evidence

REPO = Path(os.environ['G2_OPERATING_REPO']).resolve()
OUTPUT = Path(os.environ['G2_OPERATING_OUTPUT']).resolve()
NATIVE = Path(os.environ['G2_OPERATING_NATIVE']).resolve()
HARNESS = Path(os.environ['G2_OPERATING_HARNESS']).resolve()
SIZING_PATH = Path(os.environ['G2_OPERATING_SIZING']).resolve()
PROFILE_PATH = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
JOB = os.environ['SLURM_JOB_ID']
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable records
from sensor_operating_profile import read_operating_profile  # verified native profile
from validate_native_guard import run  # complete native guard audit
SIZING = load_json(SIZING_PATH)
PIN = load_json(REPO/'benchmark/configs/g2_native_projection_environment.json')
PROFILE = read_operating_profile(PROFILE_PATH)
for NAME, CHECKSUM in SIZING['source_tree'].items():
    if digest(REPO/NAME) != CHECKSUM:
        raise ValueError(f'Native guard source changed: {NAME}')
if RUN_MODE != 'full' or SIZING['probe_steps']['value'] is None or digest(HARNESS/'harness.json') != SIZING['native_harness']['sha256']:
    raise ValueError('Native guard proof requires the measured prefix and pinned guarded harness')
CACHED_NATIVE = (NATIVE/'result.json').exists()
if CACHED_NATIVE:
    ALLOCATION = load_json(NATIVE/'started.json')
    UUID, BUDGET = ALLOCATION['gpu_uuid'], ALLOCATION['grant_mib']
    if load_json(NATIVE.parent/'native-exit.json')['returncode'] != 0:
        raise ValueError('Retained native process did not finish successfully')
else:
    UUID = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    BUDGET = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
if UUID != SIZING['device_uuid'] or BUDGET <= SIZING['expected_peak_vram_mib']['value']:
    raise ValueError('Native guard allocation differs from the measured device or memory requirement')
OUTPUT.mkdir(parents=True, exist_ok=True)
print(f'Native guard start job={JOB} cached_native={CACHED_NATIVE} uuid={UUID} budget_mib={BUDGET} steps_per_arm={SIZING["probe_steps"]["value"]} native={NATIVE}', flush=True)

# %% [markdown]
# ## 3. Native Execution
# ### 3.1 New Camera Callbacks
# Reuse a completed matching native result only after identity verification. Preserve partial output after failure; an interrupted simulator cannot resume physical state and needs reconciliation before a fresh attempt.

# %%
# Execute and stream real simulator progress without rerendering a completed result.
COMMAND = [PIN['python'], '-B', str(HARNESS/'src/perception/group3_container.py'), '--entry', 'pilot',
           '--runtime', os.environ['G2_OPERATING_RUNTIME'], '--factory', os.environ['G2_OPERATING_FACTORY'],
           '--scene', os.environ['G2_OPERATING_SCENE'], '--model', str(HARNESS/'configs/g2_23_model.json'),
           '--protocol', os.environ['G2_OPERATING_PROTOCOL'], '--output', str(NATIVE), '--execute',
           '--torch-budget-mib', str(SIZING['torch_budget_mib']['value']), '--probe-steps', str(SIZING['probe_steps']['value'])]
install(OUTPUT/'native-inputs.json', {'command': COMMAND, 'harness_sha256': digest(HARNESS/'harness.json'),
        'sizing_sha256': digest(SIZING_PATH), 'source': SIZING['source_tree']})
if not (NATIVE/'result.json').exists():
    ENVIRONMENT = dict(os.environ, G2_SENSOR_PROXY_PROFILE=PROFILE['proxy_profile']['path'], PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=':'.join(map(str, (HARNESS/'src/perception', REPO/'benchmark/src/temporal', REPO/'benchmark/src/generation'))))
    with (OUTPUT/'native.log').open('x') as STREAM:
        PROCESS = subprocess.Popen(COMMAND, cwd=REPO, env=ENVIRONMENT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for LINE in PROCESS.stdout:
            STREAM.write(LINE)
            STREAM.flush()
            if any(MARKER in LINE for MARKER in ('Pilot progress', 'Inference guard', 'Native telemetry', 'Operating native', 'Traceback', 'Error:')):
                print(LINE.rstrip(), flush=True)
        EXIT_CODE = PROCESS.wait()
    install(OUTPUT/'native-exit.json', {'returncode': EXIT_CODE, 'command': COMMAND})
    if EXIT_CODE:
        raise RuntimeError(f'Native guard process failed status={EXIT_CODE}; inspect {OUTPUT/"native.log"}')
else:
    RETAINED_INPUTS = load_json(NATIVE.parent/'native-inputs.json')
    if RETAINED_INPUTS != load_json(OUTPUT/'native-inputs.json'):
        raise ValueError('Completed native execution has a different source or launch identity')
    print(f'Native guard cache hit path={NATIVE} age_s={time.time()-(NATIVE/"result.json").stat().st_mtime}', flush=True)
print(f'Native execution retained result={NATIVE/"result.json"}', flush=True)

# %% [markdown]
# ## 4. Guard Acceptance
# ### 4.1 Source & Epoch Census
# Audit every native decision, complete model ledger and guard record. Require the accepted guard to lie after selection and before model completion, with exactly the request actually passed to inference.

# %%
# Bind live guard records to source-bound predictions and the complete native ledger.
RECEIPT = run(NATIVE, HARNESS, OUTPUT/'guard-audit')
print(f'Native guard acceptance passed={RECEIPT["passed"]} calls={RECEIPT["model_calls"]} guarded={RECEIPT["guarded_requests"]} full_mission={RECEIPT["full_mission_accepted"]}', flush=True)

# %% [markdown]
# ## 5. Findings & Compute
# ### 5.1 Sampled Resources
# Display device-wide GPU activity and memory with process host counters. Shared-device activity includes co-tenants and does not establish attributable throughput or a long-run admission verdict.

# %%
# Retain a readable compute figure and its numerical source reference.
SAMPLES = [json.loads(line) for line in (NATIVE/'gpu_samples.jsonl').read_text().splitlines()]
if not SAMPLES:
    raise ValueError('Native guard proof has no compute samples')
TIMES = [(ROW['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for ROW in SAMPLES]
SERIES = {
    'Shared GPU (%)': [float(ROW['sample'].split(',')[1]) for ROW in SAMPLES],
    'Shared VRAM (MiB)': [float(ROW['sample'].split(',')[2]) for ROW in SAMPLES],
    'Process CPU (%)': [ROW.get('cpu_percent') for ROW in SAMPLES],
    'Process RAM (MiB)': [float(ROW['parent_status']['VmRSS'].split()[0])/1024 if 'VmRSS' in ROW['parent_status'] else None for ROW in SAMPLES],
    'Process Disk Bytes': [ROW.get('disk_bytes') for ROW in SAMPLES],
    'Host Network Bytes': [ROW.get('network_host_bytes') for ROW in SAMPLES]}
FIGURE, AXES = plt.subplots(len(SERIES), 1, sharex=True, figsize=(10, 12))
for AXIS, (LABEL, VALUES) in zip(AXES, SERIES.items(), strict=True):
    if any(VALUE is not None for VALUE in VALUES):
        AXIS.plot(TIMES, VALUES, marker='.')
    else:
        AXIS.text(0.5, 0.5, 'Unavailable in the pinned native sampler', ha='center', transform=AXIS.transAxes)
        print(f'Native telemetry unavailable counter={LABEL} source={NATIVE/"gpu_samples.jsonl"}', flush=True)
    AXIS.set_ylabel(LABEL)
AXES[-1].set_xlabel('Elapsed Seconds')
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'compute.png')
install(OUTPUT/'compute.sidecar.json', {'telemetry_sha256': digest(NATIVE/'gpu_samples.jsonl'), 'receipt_sha256': digest(OUTPUT/'guard-audit/receipt.json'),
        'unavailable_samples': {LABEL: sum(VALUE is None for VALUE in VALUES) for LABEL, VALUES in SERIES.items()}})
plt.show()
print(f'Native guard conclusion calls={RECEIPT["model_calls"]} guarded={RECEIPT["guarded_requests"]} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"guard-audit/receipt.json"} physical_calibration={RECEIPT["sensor_calibrated"]}', flush=True)
