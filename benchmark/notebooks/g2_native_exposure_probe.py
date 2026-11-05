# %% [markdown]
# # 1. G2-18 Native Exposure Probe
# Bind each newly rendered paired acquisition to actual native target transforms, calibration and camera identity. Verify the complete target-readback census and guarded model input boundary. Preserve full image fidelity and the declared mission horizon; the measured prefix does not claim a completed flight or physical calibration.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Native Execution](#3-native-execution)
# - [4. Guard Acceptance](#4-guard-acceptance)
# - [5. Findings & Compute](#5-findings--compute)
# - [6. Target Readback](#6-target-readback)
# - [7. Exposure & Seed](#7-exposure--seed)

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
TARGET_CONFIG = Path(os.environ['G2_TARGET_BINDING_CONFIG']).resolve()
PROFILE_PATH = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
JOB = os.environ['SLURM_JOB_ID']
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable records
from sensor_operating_profile import read_operating_profile  # verified native profile
from validate_native_guard import run  # complete native guard audit
from validate_target_readback import run as audit_targets  # restricted target census
from native_exposure import verify as verify_exposure  # registered exposure identity
from sensor_operating_profile import absolute_reference  # immutable enrollment reference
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
REQUESTED_CPUS = SIZING['cpus']['value']
AVAILABLE_CPUS = sorted(os.sched_getaffinity(0))
if int(os.environ['SLURM_CPUS_PER_TASK']) != REQUESTED_CPUS or len(AVAILABLE_CPUS) < REQUESTED_CPUS:
    raise ValueError('Native exposure CPU grant differs from sizing')
os.sched_setaffinity(0, AVAILABLE_CPUS[:REQUESTED_CPUS])
install(OUTPUT/'cpu-allocation.json', {'requested':REQUESTED_CPUS, 'effective':sorted(os.sched_getaffinity(0)), 'native_inherits_affinity':True})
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

# %% [markdown]
# ## 6. Target Readback
# #### 6.1 Acquisitions & Restricted Truth
# Audit both target readbacks and the complete retained camera census. Recompute the calibrated conversion in a CUDA batch and refuse changed capture identities, target motion within acquisition, future epochs and truth promoted to an observation. The guard audit above independently verifies the actual model requests.

# %%
# Validate native per-acquisition bindings and retain the combined proof receipt.
TARGETS = audit_targets(NATIVE, TARGET_CONFIG, HARNESS, OUTPUT/'target-audit')
READBACKS = [load_json(NATIVE/NAME) for NAME in TARGETS['sources'] if '/target-readback/' in NAME]
FIGURE, AXES = plt.subplots(2, 1, sharex=True)
AXES[0].plot([ROW['comparison']['maxima']['position_m'] for ROW in READBACKS])
AXES[0].set_ylabel('Position Residual (m)')
AXES[1].plot([ROW['comparison']['maxima']['orientation_matrix'] for ROW in READBACKS])
AXES[1].set_ylabel('Rotation Residual')
AXES[1].set_xlabel('Native Acquisition Index')
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'target_residuals.png')
install(OUTPUT/'target_residuals.sidecar.json', {'receipt_sha256': digest(OUTPUT/'target-audit/receipt.json'), 'sources': TARGETS['sources']})
plt.show()
install(OUTPUT/'target-verification.json', {'task': 'G2-16', 'job': JOB, 'passed': True, 'captures': TARGETS['captures'],
        'target_receipt_sha256': digest(OUTPUT/'target-audit/receipt.json'), 'guard_receipt_sha256': digest(OUTPUT/'guard-audit/receipt.json'),
        'source_tree': SIZING['source_tree'], 'per_acquisition_readback': True, 'restricted_truth_only': True,
        'full_mission_accepted': False, 'physical_sensor_calibrated': False, 'elapsed_s': time.monotonic()-STARTED})
print(f'Target readback complete captures={TARGETS["captures"]} refused={len(TARGETS["refusals"])} guarded_calls={RECEIPT["model_calls"]} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"target-verification.json"}', flush=True)

# %% [markdown]
# ## 7. Exposure & Seed
# #### 7.1 Actual Native Readback
# Compare both retained native condition records with the prospectively registered exposure mapping. Check the native recorder and every acquired frame for the assigned split seed. Preserve this bounded probe separately from full healthy telemetry and calibration acceptance.

# %%
# Verify actual native settings, frames and guarded calls against the enrollment.
ENROLLMENT_PATH = Path(os.environ['G2_TEMPORAL_ENROLLMENT']).resolve()
ENROLLMENT = load_json(ENROLLMENT_PATH)
FAMILY, SPEC = verify_exposure(ENROLLMENT)
ADMISSION = load_json(NATIVE/'admission.json')
if ADMISSION['settings']['seed'] != FAMILY['split_seed'] or ADMISSION['protocol'] != SPEC['protocol_template']:
    raise ValueError('Native admission changed the registered seed or protocol')
ROLES = {}
for ROLE, PRESET in SPEC['protocol_template']['arms'].items():
    CONDITION = load_json(NATIVE/ROLE/'condition.json')
    EXPECTED_EXPOSURE = SPEC['exposure_override']['by_preset'][PRESET]
    if (CONDITION['lighting'] != PRESET or CONDITION['registered_family'] != FAMILY['family_id']
            or CONDITION['exposure_enrollment'] != absolute_reference(ENROLLMENT_PATH)
            or CONDITION['renderer_settings']['/rtx/post/tonemap/exposureTime'] != EXPECTED_EXPOSURE
            or CONDITION['renderer_defaults']['/rtx-defaults/post/tonemap/exposureTime'] != EXPECTED_EXPOSURE):
        raise ValueError('Native condition readback differs from the enrolled exposure')
    MANIFEST = load_json(NATIVE/ROLE/'native/manifest.json')
    FRAMES = list((NATIVE/ROLE/'group3_captures').glob('*/frame.json'))
    if not FRAMES or MANIFEST['arguments']['seed'] != FAMILY['split_seed']:
        raise ValueError('Native flight recorder changed the registered seed')
    if any(load_json(FRAME)['seed'] != FAMILY['split_seed'] for FRAME in FRAMES):
        raise ValueError('Captured native frame changed its registered seed')
    ROLES[ROLE] = {'lighting': PRESET, 'exposure_time_s': EXPECTED_EXPOSURE, 'frames': len(FRAMES),
                   'condition_sha256': digest(NATIVE/ROLE/'condition.json'), 'manifest_sha256': digest(NATIVE/ROLE/'native/manifest.json')}
    print(f'Native exposure role={ROLE} preset={PRESET} seconds={EXPECTED_EXPOSURE} seed={FAMILY["split_seed"]} frames={len(FRAMES)}', flush=True)
install(OUTPUT/'verification.json', {'schema':'g2_native_exposure_probe_v1', 'job':JOB, 'passed':True,
    'family_id':FAMILY['family_id'], 'split':FAMILY['role'], 'seed':FAMILY['split_seed'], 'roles':ROLES,
    'native_result_sha256':digest(NATIVE/'result.json'), 'enrollment':absolute_reference(ENROLLMENT_PATH),
    'guard_receipt_sha256':digest(OUTPUT/'guard-audit/receipt.json'), 'target_receipt_sha256':digest(OUTPUT/'target-audit/receipt.json'),
    'native_exposure_readback_verified':True, 'native_seed_verified':True, 'model_calls':RECEIPT['model_calls'],
    'full_mission_accepted':False, 'healthy_telemetry_realized':False, 'calibration_admitted':False,
    'source_tree':SIZING['source_tree'], 'elapsed_s':time.monotonic()-STARTED})
print(f'Exposure probe complete roles={len(ROLES)} calls={RECEIPT["model_calls"]} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"verification.json"} calibration_admitted={False}', flush=True)
