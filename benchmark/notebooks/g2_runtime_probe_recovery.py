# %% [markdown]
# # 1. Runtime Proof Recovery
# Validate retained native captures through a separately bound active-source projection. Preserve the original failed job, notebook and capture inventory. Recompute verification only; do not repeat rendering or grant full-trajectory acceptance.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Retained Verification](#3-retained-verification)
# - [4. Integrity & Findings](#4-integrity--findings)

# %% [markdown]
# ## 2. Inputs & Allocation
# #### 2.1 Retained Source & Monitoring
# Resolve the original attempt, preserve its monitoring policy and require a scheduled device for the retained control and state reductions.

# %%
# Bind the recovery to the original capture and its measured policy.
import os  # declared recovery paths
import sys  # explicit source imports
import time  # elapsed verification time
import json  # retained telemetry records
import csv  # native artifact inventory
import subprocess  # scheduler and phase audit
from pathlib import Path  # proof paths
import torch  # scheduled state and control reductions
import matplotlib.pyplot as plt  # measured verification compute
from IPython.display import display  # visible audit results
REPO = Path(os.environ['G2_RUNTIME_RECOVERY_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_RUNTIME_RECOVERY_ATTEMPT']).resolve()
OUTPUT = Path(os.environ['G2_RUNTIME_RECOVERY_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
START = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from handoff import digest, install, load_json  # immutable evidence records
from bind_native_monitoring import measured  # original prospective policy
from retained_arm_audit import run as inventory  # retained native inventory
from retained_warmup import prepare_identity  # explicit source projection
from retained_arm_measurement import run as measure  # original checks with explicit recovery identity
from native_projection_telemetry import NativeTelemetry  # actual validation compute
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
    raise ValueError('Runtime recovery requires full scheduled GPU verification')
if OUTPUT == ATTEMPT or ATTEMPT in OUTPUT.parents or OUTPUT in ATTEMPT.parents:
    raise ValueError('Recovery output must be separate from the retained attempt')
OUTPUT.mkdir(parents=True, exist_ok=False)
SPEC = load_json(ATTEMPT/'submission.json')
SIZE = load_json(ATTEMPT/'configuration/sizing.json')
FROZEN = measured(ATTEMPT, SIZE, SPEC['environment'])
if not FROZEN:
    raise ValueError('Retained capture omitted its prospectively bound monitoring policy')
os.environ.update(FROZEN['nvml_sampler_environment'])
os.environ['GPU_PREFLIGHT_LADDER_FLAT_FRAC'] = SPEC['environment']['GPU_PREFLIGHT_LADDER_FLAT_FRAC']
UUID = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
BUDGET = int(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
if UUID != SIZE['device_uuid'] or BUDGET <= SIZE['expected_peak_vram_mib']['value']:
    raise ValueError('Recovery allocation differs from the measured device or memory grant')
ORIGINAL_JOB = (ATTEMPT/'job_id.txt').read_text().strip()
ACCOUNTING_PATH = Path(os.environ['G2_RUNTIME_RECOVERY_ACCOUNTING']).resolve()
ACCOUNTING_REFERENCE = load_json(ACCOUNTING_PATH)
SOURCE_FILES = {str(p): digest(p) for p in ATTEMPT.rglob('*') if p.is_file() and not p.is_relative_to(ATTEMPT/'run/native')}
BEFORE = inventory(ATTEMPT/'run/native', OUTPUT/'inventory-before', accounting_reference=ACCOUNTING_REFERENCE)
PROJECTION = OUTPUT/'active-identity.json'
prepare_identity(ATTEMPT, PROJECTION)
print(f'Runtime recovery start original_job={ORIGINAL_JOB} recovery_job={os.environ["SLURM_JOB_ID"]} device={torch.cuda.get_device_name()} uuid={UUID} budget_mib={BUDGET} output={OUTPUT}', flush=True)
display({'original_scheduler': BEFORE['scheduler'], 'monitoring_policy': FROZEN['nvml_policy'], 'repeated_captures': False})

# %% [markdown]
# ## 3. Retained Verification
# #### 3.1 Original Scientific & Activity Checks
# Verify every retained decision, delivered observation, control sample and sampled state. Audit capture phases through the original frozen source and record the recovery separately from the failed capture job.

# %%
# Recompute verification from the original captures and retain all real outcomes.
with NativeTelemetry(UUID, OUTPUT/'gpu-samples.jsonl', BUDGET):
    MEASUREMENT = measure(ATTEMPT, OUTPUT/'arm-measurement', warmup_identity=PROJECTION)
    ORIGINAL_REPO = Path(SPEC['environment']['G2_OPERATING_REPO'])
    PHASE_COMMAND = [sys.executable, '-B', str(ORIGINAL_REPO/'benchmark/src/experiments/factorial_stage_audit.py'), '--attempt', str(ATTEMPT), '--output', str(OUTPUT/'phase-audit')]
    PHASE_RESULT = subprocess.run(PHASE_COMMAND, text=True, capture_output=True)
    install(OUTPUT/'phase-execution.json', {'command': PHASE_COMMAND, 'returncode': PHASE_RESULT.returncode, 'stdout': PHASE_RESULT.stdout, 'stderr': PHASE_RESULT.stderr})
    print(f'Retained phase audit returncode={PHASE_RESULT.returncode} receipt={OUTPUT/"phase-execution.json"}', flush=True)
    if PHASE_RESULT.returncode:
        raise RuntimeError(f'Retained phase audit failed; inspect {OUTPUT/"phase-execution.json"}')
PHASES = load_json(OUTPUT/'phase-audit/receipt.json')
display({'measurement': MEASUREMENT['checks'], 'activity_qualified': PHASES['activity_qualified'], 'decisions': MEASUREMENT['decisions']})
print(f'Retained verification finished qualified={MEASUREMENT["qualified"]} decisions={MEASUREMENT["decisions"]} elapsed_s={time.monotonic()-START}', flush=True)

# %% [markdown]
# ## 4. Integrity & Findings
# #### 4.1 Original Failure & Recovered Verification
# Confirm that the recovery changed no retained capture or original proof file. Keep monitoring, capture fidelity and scientific acceptance distinct, and retain the actual compute samples beside the verification receipt.

# %%
# Bind source-preserving recovery and display its measured compute history.
AFTER = inventory(ATTEMPT/'run/native', OUTPUT/'inventory-after', accounting_reference=ACCOUNTING_REFERENCE)
UNCHANGED = SOURCE_FILES == {str(p): digest(p) for p in ATTEMPT.rglob('*') if p.is_file() and not p.is_relative_to(ATTEMPT/'run/native')}
CHECKS = {'measurement': MEASUREMENT['qualified'] and all(MEASUREMENT['checks'].values()),
          'phase_audit': PHASES['metadata_verified'] and PHASES['activity_qualified'],
          'native_bytes_unchanged': BEFORE['inventory_sha256'] == AFTER['inventory_sha256'],
          'original_proof_unchanged': UNCHANGED,
          'original_job_preserved': BEFORE['scheduler'] == AFTER['scheduler'],
          'full_prefix': MEASUREMENT['decisions'] == SIZE['probe_steps']['value'],
          'monitoring_policy': FROZEN['nvml_policy'] == SIZE['nvml_policy']}
SAMPLES = [json.loads(line) for line in (OUTPUT/'gpu-samples.jsonl').read_text().splitlines()]
if not SAMPLES:
    raise ValueError('Recovery compute sampler retained no readings')
TIMES = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
FIGURE, AXES = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
AXES[0].plot(TIMES, [float(row['sample'].split(',')[1]) for row in SAMPLES], label='Shared Device Activity (%)')
AXES[0].plot(TIMES, [row['cpu_percent'] for row in SAMPLES], label='Recovery CPU (%)')
AXES[0].legend()
AXES[1].plot(TIMES, [float(row['sample'].split(',')[2]) for row in SAMPLES], label='Shared Device Memory (MiB)')
AXES[1].plot(TIMES, [int(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES], label='Recovery RAM (MiB)')
AXES[1].set_xlabel('Recovery Sampling Elapsed (s)')
AXES[1].legend()
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'compute.png')
display(FIGURE)
plt.close(FIGURE)
install(OUTPUT/'compute.sidecar.json', {'source': {'path': str(OUTPUT/'gpu-samples.jsonl'), 'sha256': digest(OUTPUT/'gpu-samples.jsonl')}, 'samples': len(SAMPLES), 'device_scope': 'Shared device activity and memory include co-tenants; CPU and RAM describe the recovery process.'})
DEPENDENCIES = [PROJECTION, OUTPUT/'arm-measurement/receipt.json', OUTPUT/'phase-audit/receipt.json', OUTPUT/'inventory-before/receipt.json', OUTPUT/'inventory-after/receipt.json', OUTPUT/'gpu-samples.jsonl', OUTPUT/'compute.sidecar.json']
DEPENDENCIES += [REPO/'benchmark/src/experiments'/name for name in ('retained_warmup.py', 'full_runtime_localization.py', 'retained_arm_measurement.py')]
DEPENDENCIES += [ACCOUNTING_PATH, Path(ACCOUNTING_REFERENCE['path']), REPO/'benchmark/src/experiments/retained_arm_audit.py']
RECEIPT = {'schema': 'g2_runtime_probe_recovery_v1', 'attempt': str(ATTEMPT), 'original_job': ORIGINAL_JOB,
           'original_scheduler': BEFORE['scheduler'], 'recovery_job': os.environ['SLURM_JOB_ID'], 'checks': CHECKS,
           'qualified': all(CHECKS.values()), 'monitoring_policy': FROZEN['nvml_policy'], 'decisions': MEASUREMENT['decisions'],
           'repeated_captures': False, 'original_job_success': BEFORE['scheduler']['State'] == 'COMPLETED',
           'full_mission_accepted': False, 'replacement_ladder_point': False,
           'dependencies': {str(path): digest(path) for path in DEPENDENCIES}, 'elapsed_s': time.monotonic()-START}
install(OUTPUT/'receipt.json', RECEIPT)
print(f'Runtime recovery qualified={RECEIPT["qualified"]} original_job={ORIGINAL_JOB} original_state={BEFORE["scheduler"]["State"]} recovery_job={RECEIPT["recovery_job"]} decisions={MEASUREMENT["decisions"]} elapsed_s={RECEIPT["elapsed_s"]} receipt={OUTPUT/"receipt.json"}', flush=True)
assert RECEIPT['qualified'], f'Retained runtime verification failed checks={CHECKS}'
