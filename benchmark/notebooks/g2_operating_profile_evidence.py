# %% [markdown]
# # 1. Sensor Operating Profile Evidence
# Validate the G2-16/G2-18 conditional benchmark timing budget against a separate retained native run. Keep truth-derived pose residuals in the evaluator, preserve every original observation and distinguish a retrospective policy check from a new native execution.
#
# ## Contents
# - [1.1 Sources & Allocation](#11-sources--allocation)
# - [1.2 Native Execution](#12-native-execution)
# - [1.3 Native Evidence Audit](#13-native-evidence-audit)
# - [1.4 Temporal Sequences](#14-temporal-sequences)
# - [1.5 Trajectory Safety](#15-trajectory-safety)
# - [1.6 Timing & Motion](#16-timing--motion)
# - [1.7 Compute & Qualification](#17-compute--qualification)

# %% [markdown]
# ## 1.1 Sources & Allocation
# #### 1.1.1 Frozen Inputs
# Load the source-derived profile before the audit. Use the existing pinned notebook requirements and native container. Retain full camera images, all callbacks and every declared arm; do not interpolate absent poses or invent detector parameters.

# %%
# Resolve the complete retained workload and check the measured minimum allocation.
import os  # environment settings
import sys  # personal source imports
import json  # telemetry records
import time  # elapsed time
import subprocess  # scheduler device identity
from pathlib import Path  # evidence paths
import torch  # CUDA residual reductions
import csv  # small retained audit tables
import matplotlib.pyplot as plt  # evidence plots
from IPython.display import display  # notebook outputs
ROOT = Path(os.environ['G2_OPERATING_REPO']).resolve()
sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable artifacts
from sensor_operating_profile import read_operating_profile  # source validation
from validate_operating_profile import run  # complete audit
from native_projection_telemetry import NativeTelemetry  # lifetime compute samples
from native_temporal import export  # receipt-bound temporal sequences
from native_safety_audit import run as audit_safety  # independent recorded-state checks
from validate_native_controls import run as audit_controls  # independent radiation acquisition checks
PROFILE_PATH = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
NATIVE = Path(os.environ['G2_OPERATING_NATIVE']).resolve()
OUTPUT = Path(os.environ['G2_OPERATING_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_OPERATING_SIZING'])
HARNESS = Path(os.environ['G2_OPERATING_HARNESS']).resolve() if os.environ.get('G2_OPERATING_HARNESS') else None
NATIVE_ENVIRONMENT = load_json(ROOT/'benchmark/configs/g2_native_projection_environment.json')
RUN_MODE = os.environ.get('RUN_MODE', 'full')
REQUIRE_CONTROL_ONSET = os.environ.get('G2_CONTROL_REQUIRE_ONSET', '0') == '1'
STARTED = time.monotonic()
AUDIT = OUTPUT/'audit'
SOURCE_SHA = digest(ROOT/'benchmark/src/temporal/validate_operating_profile.py')
if 'measurement' in SIZING:
    for NAME, CHECKSUM in SIZING['source_tree'].items():
        if digest(ROOT/NAME) != CHECKSUM:
            raise ValueError(f'Measured full-run source changed: {NAME}')
    if HARNESS is None or digest(HARNESS/'harness.json') != SIZING['native_harness']['sha256']:
        raise ValueError('Measured full run requires its pinned native harness')
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full operating proof requires one scheduled CUDA device')
UUID = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
BUDGET = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
if UUID != SIZING['device_uuid'] or BUDGET <= SIZING['expected_peak_vram_mib']['value']:
    raise ValueError('Detected allocation differs from its sourced sizing record')
EXECUTION = OUTPUT/'executions'/os.environ['SLURM_JOB_ID']
EXECUTION.mkdir(parents=True, exist_ok=False)
PROFILE = read_operating_profile(PROFILE_PATH)
print(f'Operating proof start profile={PROFILE_PATH} native={NATIVE} uuid={UUID} budget_mib={BUDGET} torch={torch.__version__} cuda={torch.version.cuda}', flush=True)
display({role: row['budget'] for role, row in PROFILE['roles'].items()})

# %% [markdown]
# ## 1.2 Native Execution
# #### 1.2.1 Prospective Strict Policy
# Execute the pinned native runtime when an explicit operating harness is supplied. Bind the profile before application startup and reuse a completed native result only when its launch identity matches. Preserve the full episode setting when no sizing prefix is declared. An interrupted simulator requires a new attempt.

# %%
# Start the real native process before creating the notebook's CUDA context.
if HARNESS is not None:
    COMMAND = [NATIVE_ENVIRONMENT['python'], '-B', str(HARNESS/'src/perception/group3_container.py'), '--entry', 'pilot',
               '--runtime', os.environ['G2_OPERATING_RUNTIME'], '--factory', os.environ['G2_OPERATING_FACTORY'],
               '--scene', os.environ['G2_OPERATING_SCENE'], '--model', str(HARNESS/'configs/g2_23_model.json'),
               '--protocol', os.environ['G2_OPERATING_PROTOCOL'], '--output', str(NATIVE), '--execute',
               '--torch-budget-mib', str(SIZING['torch_budget_mib']['value'])]
    if SIZING['probe_steps']['value'] is not None:
        COMMAND += ['--probe-steps', str(SIZING['probe_steps']['value'])]
    IDENTITY = {'command': COMMAND, 'profile_sha256': digest(PROFILE_PATH), 'harness_sha256': digest(HARNESS/'harness.json'),
                'source': {p.name: digest(p) for p in (ROOT/'benchmark/src/temporal').glob('*.py')}}
    install(OUTPUT/'native-inputs.json', IDENTITY)
    if not (NATIVE/'result.json').exists():
        ENVIRONMENT = dict(os.environ, G2_SENSOR_PROXY_PROFILE=PROFILE['proxy_profile']['path'],
                           PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=':'.join(map(str, (HARNESS/'src/perception', ROOT/'benchmark/src/temporal', ROOT/'benchmark/src/generation'))))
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
            COMPLETED = load_json(NATIVE/'result.json') if (NATIVE/'result.json').exists() else None
            REVIEW = load_json(NATIVE/'review/report.json') if (NATIVE/'review/report.json').exists() else None
            if CODE != 2 or SIZING['probe_steps']['value'] is not None or not COMPLETED or not COMPLETED['runtime_executed'] or not REVIEW or not REVIEW['recorded_lineage_verified'] or REVIEW['trajectory_candidate']:
                raise RuntimeError(f'Native operating run exited status={CODE}; inspect {EXECUTION/"native.log"}')
            print(f'Native trajectory completed with pending policy acceptance={REVIEW["pending"]}; audit the retained data and keep the failed policy gate explicit', flush=True)
    else:
        print(f'Native operating cache hit path={NATIVE/"result.json"} age_s={time.time()-(NATIVE/"result.json").stat().st_mtime}', flush=True)
    if not (NATIVE/'operating-admission.json').exists():
        raise ValueError('Prospective native run omitted operating admission')
print(f'Native operating evidence ready path={NATIVE} prospective={HARNESS is not None}', flush=True)

# %% [markdown]
# ## 1.3 Native Evidence Audit
# #### 1.3.1 Complete Callbacks & Independent Poses
# Recompute all original pixel reductions and proxy residuals. Audit causal delivery, restricted motion residuals, sampled speed envelopes and declared age limits. Reuse an identical completed audit only after input and output hashes verify. Clock time does not measure host inference cost.

# %%
# Measure the real full-input audit and verify immutable cache reuse.
if torch.cuda.device_count() != 1:
    raise ValueError('Operating audit requires one granted CUDA device')
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
if 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-') != UUID:
    raise ValueError('Operating audit received another GPU')
torch.cuda.set_per_process_memory_fraction(BUDGET*2**20/DEVICE.total_memory)
if digest(ROOT/'benchmark/src/temporal/validate_operating_profile.py') != SOURCE_SHA:
    raise ValueError('Audit source changed after notebook import')
with NativeTelemetry(UUID, EXECUTION/'gpu_samples.jsonl', BUDGET):
    SUMMARY = run(PROFILE_PATH, NATIVE, AUDIT)
    RESUMED = run(PROFILE_PATH, NATIVE, AUDIT)
if SUMMARY != RESUMED:
    raise ValueError('Completed operating audit changed on reuse')
if HARNESS is not None and not SUMMARY['native_policy_executed']:
    raise ValueError('Fresh native run did not prove strict policy execution')
print(f'Operating audit retrospective_passed={SUMMARY["retrospective_policy_passed"]} native_policy_executed={SUMMARY["native_policy_executed"]} report={AUDIT/"summary.json"}', flush=True)
display(SUMMARY['roles'])

# %% [markdown]
# ## 1.4 Temporal Sequences
# #### 1.4.1 Receipt-Equivalent Windows
# Export only missions whose family was enrolled before native startup. Compare every returned camera and telemetry mask with the original callback decisions. Keep source truth and causal lineage outside the observation windows. A diagnostic run without prospective enrollment cannot be promoted into this dataset.

# %%
# Validate real receiving windows when the native admission carries prospective lineage.
TEMPORAL = None
if (NATIVE/'operating-admission.json').exists() and load_json(NATIVE/'operating-admission.json').get('temporal_enrollment'):
    TEMPORAL = export(NATIVE, OUTPUT/'temporal')
    display(TEMPORAL)
print(f'Temporal export present={TEMPORAL is not None} receipt={OUTPUT/"temporal/receipt.json" if TEMPORAL else None}', flush=True)
CONTROLS = None
if any(NATIVE.glob('*/controls/result.json')):
    CONTROLS = audit_controls(NATIVE, OUTPUT/'controls-audit')
    display(CONTROLS)
if REQUIRE_CONTROL_ONSET and (CONTROLS is None or not CONTROLS['all_onsets_crossed']):
    raise ValueError('Required native radiation onset was not exercised in every arm')

# %% [markdown]
# ## 1.5 Trajectory Safety
# #### 1.5.1 Recorded States & Unexercised Gates
# Recompute position, velocity, angular velocity, corridor and standoff metrics from the native state vectors on CUDA. Distinguish a complete declared horizon from a sizing prefix or early termination. Report absent abort exercises and retain the difference between sampled safety and continuous force-model validation.

# %%
# Audit every retained action outcome without using it as a learned observation.
SAFETY = audit_safety(NATIVE, OUTPUT/'safety')
display(SAFETY)
print(f'Trajectory audit consistent={SAFETY["all_state_checks_passed"]} full_horizons={SAFETY["all_full_horizons_recorded"]} evidence={OUTPUT/"safety/summary.json"}', flush=True)
if not SAFETY['all_state_checks_passed']:
    raise ValueError('Independent state reconstruction differs from native telemetry')

# %% [markdown]
# ## 1.6 Timing & Motion
# #### 1.6.1 Measured Residuals & Missingness
# Compare valid observation ages with the fixed scenario budget. Show measured camera translation and rotation separately from detector calibration. Keep dropped and pending samples in the delivery census and report callback rounding independently from the modeled transport delay.

# %%
# Display the small audit tables and retain figures with numerical sidecars.
with (AUDIT/'decisions.csv').open() as STREAM:
    DECISIONS = list(csv.DictReader(STREAM))
with (AUDIT/'delivery.csv').open() as STREAM:
    DELIVERIES = list(csv.DictReader(STREAM))
FIGURE, AXES = plt.subplots(3, 1, figsize=(10, 10))
for ROLE, REPORT in SUMMARY['roles'].items():
    ROWS = [row for row in DECISIONS if row['role']==ROLE]
    for CHANNEL in sorted({row['channel'] for row in ROWS}):
        VALUES = [row for row in ROWS if row['channel']==CHANNEL]
        LABEL = f'{ROLE}/{CHANNEL}'
        TIMES = [int(row['decision_ns'])/1e9 for row in VALUES]
        AXES[0].plot(TIMES, [int(row['age_ns'])/1e6 for row in VALUES], '.', label=LABEL)
        AXES[1].plot(TIMES, [float(row['translation_staleness_m']) for row in VALUES], '.', label=LABEL)
        AXES[2].plot(TIMES, [float(row['rotation_staleness_rad']) for row in VALUES], '.', label=LABEL)
    AXES[0].axhline(REPORT['budget']['alignment_budget_ns']/1e6, linestyle='--', label=f'{ROLE} age ceiling')
for AXIS, LABEL in zip(AXES, ('Observation age (ms)', 'Camera displacement (m)', 'Camera rotation (rad)'), strict=True):
    AXIS.set_ylabel(LABEL)
    AXIS.set_xlabel('Native mission seconds')
    AXIS.legend(fontsize='small')
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION/'residuals.png')
install(EXECUTION/'residuals.sidecar.json', {'decisions_sha256': digest(AUDIT/'decisions.csv'), 'summary_sha256': digest(AUDIT/'summary.json'), 'profile_sha256': digest(PROFILE_PATH)})
display(FIGURE)
plt.close(FIGURE)
display({role: {name: channel['census'] for name, channel in row['channels'].items()} for role, row in SUMMARY['roles'].items()})
print(f'Operating findings decisions={len(DECISIONS)} deliveries={len(DELIVERIES)} csv={AUDIT} figure={EXECUTION/"residuals.png"}', flush=True)

# %% [markdown]
# ## 1.7 Compute & Qualification
# #### 1.7.1 Evidence Boundary
# Retain the audit allocation and resource samples. GPU activity and memory are device totals on the shared card; process CPU, RAM and disk are separate. Network counters cover the host. A passing retained-prefix check does not prove continuous motion bounds, full-flight safety or calibrated detector behavior.

# %%
# Plot resource evidence and retain qualification flags without upgrading the original run.
SAMPLES = [json.loads(line) for line in (EXECUTION/'gpu_samples.jsonl').read_text().splitlines()]
if not SAMPLES:
    raise ValueError('Operating audit has no compute samples')
TIMES = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
GPU = [[float(value.strip()) for value in row['sample'].split(',')[1:]] for row in SAMPLES]
FIGURE, AXES = plt.subplots(3, 1, figsize=(10, 8))
AXES[0].plot(TIMES, [row['cpu_percent'] for row in SAMPLES], label='process CPU %')
AXES[0].plot(TIMES, [row[0] for row in GPU], label='shared GPU %')
AXES[1].plot(TIMES, [row[1] for row in GPU], label='shared GPU MiB')
AXES[1].plot(TIMES, [int(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES], label='process RAM MiB')
AXES[2].plot(TIMES, [(row['disk_bytes']-SAMPLES[0]['disk_bytes'])/2**20 for row in SAMPLES], label='process disk MiB')
AXES[2].plot(TIMES, [(row['network_host_bytes']-SAMPLES[0]['network_host_bytes'])/2**20 for row in SAMPLES], label='host network MiB')
for AXIS in AXES:
    AXIS.set_xlabel('Audit elapsed seconds')
    AXIS.legend()
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION/'compute.png')
install(EXECUTION/'compute.sidecar.json', {'source_sha256': digest(EXECUTION/'gpu_samples.jsonl'), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
display(FIGURE)
plt.close(FIGURE)
install(EXECUTION/'proof.json', {'job_id': os.environ['SLURM_JOB_ID'], 'summary_sha256': digest(AUDIT/'summary.json'), 'sizing': SIZING,
                               'elapsed_s': time.monotonic()-STARTED, 'retrospective_policy_passed': SUMMARY['retrospective_policy_passed'],
                               'temporal_receipt_sha256': digest(OUTPUT/'temporal/receipt.json') if TEMPORAL else None,
                               'safety_summary_sha256': digest(OUTPUT/'safety/summary.json'),
                               'control_summary_sha256': digest(OUTPUT/'controls-audit/summary.json') if CONTROLS else None,
                               'native_policy_executed': SUMMARY['native_policy_executed'], 'sensor_calibrated': False, 'full_flight_qualified': False})
print(f'Operating proof completed elapsed_s={time.monotonic()-STARTED} retrospective_passed={SUMMARY["retrospective_policy_passed"]} checkpoint={AUDIT/"complete.json"} exports={EXECUTION}', flush=True)
if not SUMMARY['retrospective_policy_passed']:
    raise ValueError('Retained observations exceeded the declared conditional motion-age envelope')
