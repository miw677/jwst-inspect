# %% [markdown]
# # 1. Full Separate Arm Capture
# Capture the complete enrolled G2-18 trajectory using its qualified operating point. Retain native images, telemetry and monitoring evidence; require independent terminal-job validation before scientific reuse or pairing. Use the pinned environment and requirements from the operating-profile notebook.
#
# ## Contents
# - [2. Sources & Allocation](#2-sources--allocation)
# - [3. Native Execution](#3-native-execution)
# - [4. Capture Receipt](#4-capture-receipt)

# %% [markdown]
# ## 2. Sources & Allocation
# #### 2.1 Measured Identity
# Require unchanged measured sources, the pinned harness and the declared full horizon before native startup.

# %%
# Resolve the measured source identity and scheduler allocation before rendering.
import os  # declared launch parameters
import sys  # personal source imports
import time  # run elapsed time
import subprocess  # scheduler and native execution
from pathlib import Path  # retained evidence
ROOT = Path(os.environ['G2_OPERATING_REPO']).resolve()
sys.path[:0] = [str(ROOT/'benchmark/src/experiments'), str(ROOT/'benchmark/src/temporal')]
from handoff import digest, install, load_json  # immutable native evidence
from sensor_operating_profile import read_operating_profile  # bound sensor profile
from separate_arm_capture import finalize  # capture completion gate
PROFILE_PATH = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
NATIVE = Path(os.environ['G2_OPERATING_NATIVE']).resolve()
OUTPUT = Path(os.environ['G2_OPERATING_OUTPUT']).resolve()
HARNESS = Path(os.environ['G2_OPERATING_HARNESS']).resolve()
SIZING = load_json(os.environ['G2_OPERATING_SIZING'])
NATIVE_ENVIRONMENT = load_json(ROOT/'benchmark/configs/g2_native_projection_environment.json')
ROLE = os.environ['G2_NATIVE_ARM']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full capture requires a scheduled full-mode run; use the probe launcher for bounded checks')
if SIZING['probe_steps']['value'] is not None or SIZING['separate_arm']['value'] != ROLE or not SIZING['qualification']:
    raise ValueError('Full capture requires a qualified complete-arm sizing record')
if digest(SIZING['runtime_bindings']['path']) != SIZING['runtime_bindings']['sha256']:
    raise ValueError('Measured runtime dependency binding changed')
for NAME, CHECKSUM in load_json(SIZING['runtime_bindings']['path']).items():
    if digest(NAME) != CHECKSUM:
        raise ValueError(f'Measured full-capture runtime dependency changed: {NAME}')
for NAME, CHECKSUM in SIZING['source_tree'].items():
    if digest(ROOT/NAME) != CHECKSUM:
        raise ValueError(f'Measured full-run source changed: {NAME}')
if digest(HARNESS/'harness.json') != SIZING['native_harness']['sha256']:
    raise ValueError('Measured full run requires its pinned native harness')
for NAME, CHECKSUM in load_json(HARNESS/'harness.json')['files'].items():
    if digest(HARNESS/NAME) != CHECKSUM:
        raise ValueError(f'Measured harness member changed: {NAME}')
UUID = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
BUDGET = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
if UUID != SIZING['device_uuid'] or BUDGET <= SIZING['expected_peak_vram_mib']['value']:
    raise ValueError(f'Allocation mismatch uuid={UUID} expected_uuid={SIZING["device_uuid"]} budget_mib={BUDGET} expected_peak_mib={SIZING["expected_peak_vram_mib"]["value"]}')
EXECUTION = OUTPUT/'executions'/os.environ['SLURM_JOB_ID']
EXECUTION.mkdir(parents=True, exist_ok=False)
PROFILE = read_operating_profile(PROFILE_PATH)
print(f'Full capture start role={ROLE} profile={PROFILE_PATH} native={NATIVE} uuid={UUID} budget_mib={BUDGET} timing_budgets={ {role: row["budget"] for role, row in PROFILE["roles"].items()} }', flush=True)

# %% [markdown]
# #### 2.2 Effective CPU Allocation
# Retain the measured affinity and disabled-cache contract for the native child.

# %%
# Bind the selected CPU allocation before spawning the native owner.
REQUESTED_CPUS = SIZING['cpus']['value']
AVAILABLE_CPUS = sorted(os.sched_getaffinity(0))
if int(os.environ['SLURM_CPUS_PER_TASK']) != REQUESTED_CPUS or len(AVAILABLE_CPUS) < REQUESTED_CPUS:
    raise ValueError('CPU grant differs from the measured operating point')
os.sched_setaffinity(0, AVAILABLE_CPUS[:REQUESTED_CPUS])
EFFECTIVE_CPUS = sorted(os.sched_getaffinity(0))
if len(EFFECTIVE_CPUS) != REQUESTED_CPUS or os.environ.get('G2_SCHEMA_CACHE_ENTRIES') != '0':
    raise ValueError('CPU affinity or disabled-cache contract differs')
install(EXECUTION/'cpu-allocation.json', {'job_id': os.environ['SLURM_JOB_ID'], 'requested_cpus': REQUESTED_CPUS, 'available_cpus': AVAILABLE_CPUS, 'effective_cpus': EFFECTIVE_CPUS, 'schema_cache_entries': 0, 'native_inherits_affinity': True})
print(f'CPU allocation requested={REQUESTED_CPUS} effective={EFFECTIVE_CPUS} cache_entries={0}', flush=True)

# %% [markdown]
# ## 3. Native Execution
# #### 3.1 Complete Enrolled Horizon
# Run the full native trajectory without a probe-step override. Preserve original launch identity and partial captures; an interrupted simulator needs recovery before a new attempt. Native monitoring retains progress, memory, phase timings and collector failures throughout execution.

# %%
# Launch the real native owner once and preserve its output before checking completion.
COMMAND = [NATIVE_ENVIRONMENT['python'], '-B', str(HARNESS/'src/perception/group3_container.py'), '--entry', 'pilot',
           '--runtime', os.environ['G2_OPERATING_RUNTIME'], '--factory', os.environ['G2_OPERATING_FACTORY'],
           '--scene', os.environ['G2_OPERATING_SCENE'], '--model', str(HARNESS/'configs/g2_23_model.json'),
           '--protocol', os.environ['G2_OPERATING_PROTOCOL'], '--output', str(NATIVE), '--execute',
           '--torch-budget-mib', str(SIZING['torch_budget_mib']['value'])]
IDENTITY = {'command': COMMAND, 'profile_sha256': digest(PROFILE_PATH), 'harness_sha256': digest(HARNESS/'harness.json'), 'selected_arm': ROLE,
            'source': {p.name: digest(p) for p in (ROOT/'benchmark/src/temporal').glob('*.py')}}
if NATIVE.exists():
    raise ValueError('Retained native captures require independent recovery or terminal validation; do not rerun this attempt')
install(OUTPUT/'native-inputs.json', IDENTITY)
ENVIRONMENT = dict(os.environ, G2_SENSOR_PROXY_PROFILE=PROFILE['proxy_profile']['path'], PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=':'.join(map(str, (HARNESS/'src/perception', ROOT/'benchmark/src/temporal', ROOT/'benchmark/src/generation'))))
print(f'Full-arm native launch role={ROLE} command={COMMAND} log={EXECUTION/"native.log"}', flush=True)
with (EXECUTION/'native.log').open('x') as STREAM:
    PROCESS = subprocess.Popen(COMMAND, cwd=ROOT, env=ENVIRONMENT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for LINE in PROCESS.stdout:
        STREAM.write(LINE)
        STREAM.flush()
        if any(marker in LINE for marker in ('Operating native', 'Pilot progress', 'Traceback', 'Error:', 'Native telemetry', 'Native pmon liveness', 'Native sampler failure')):
            print(LINE.rstrip(), flush=True)
    CODE = PROCESS.wait()
install(EXECUTION/'native-exit.json', {'returncode': CODE, 'log': str(EXECUTION/'native.log')})
if CODE:
    raise RuntimeError(f'Native full-arm capture exited status={CODE}; preserve {NATIVE} and inspect {EXECUTION/"native.log"}')
print(f'Full-arm native execution retained path={NATIVE} elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 4. Capture Receipt
# #### 4.1 Completion & Remaining Validation
# Require full-horizon capture and clean sampler termination. Keep sampler freshness, causal observations, controls, state consistency, inventory verification and pairing in the independent terminal-job validation notebook. Capture completion alone grants none of those acceptances.

# %%
# Retain the capture gate separately from independent scientific acceptance.
CAPTURE = finalize(NATIVE, ROLE, EXECUTION/'arm-capture.json')
install(OUTPUT/'arm-capture.json', CAPTURE)
print(f'Full capture complete role={ROLE} decisions={CAPTURE["arm"]["decisions"]} elapsed_s={time.monotonic()-STARTED} receipt={EXECUTION/"arm-capture.json"} native_telemetry={NATIVE/"process-activity"} terminal_validation_required={CAPTURE["terminal_validation_required"]} paired_acceptance={CAPTURE["paired_acceptance"]}', flush=True)
