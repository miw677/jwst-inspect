# %% [markdown]
# # 1. G2-18 Healthy Calibration Trajectories
# Bind each newly rendered paired acquisition to actual native target transforms, calibration and camera identity. Verify the complete target-readback census and guarded model input boundary. Preserve full image fidelity and the declared mission horizon; the measured prefix does not claim a completed flight or physical calibration.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [2.2 Healthy Realization](#22-healthy-realization)
# - [3. Native Execution](#3-native-execution)
# - [4. Guard Acceptance](#4-guard-acceptance)
# - [5. Findings & Compute](#5-findings--compute)
# - [6. Target Readback](#6-target-readback)
# - [7. Exposure & Seed](#7-exposure--seed)
# - [8. Healthy Temporal Evidence](#8-healthy-temporal-evidence)
# - [9. Capture Stage Timings](#9-capture-stage-timings)
# - [10. Scene Edit Validation](#10-scene-edit-validation)
# - [11. Native Process Activity](#11-native-process-activity)
# - [12. Capture Timeline](#12-capture-timeline)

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
import torch  # CUDA audits
from healthy_realization import inputs as healthy_inputs  # family-bound realization
from native_healthy import audit as audit_healthy  # actual acquisition census
from validate_operating_profile import run as audit_operating  # source-bound camera and proxy values
from native_temporal import export as export_temporal  # receipt-equivalent observation sequence
from native_safety_audit import run as audit_safety  # recorded state consistency
from native_projection_telemetry import NativeTelemetry  # audit resource samples
from native_stage_timing import audit as audit_stages  # host timing partition
from native_scene_edit_proof import audit as audit_scene_edits  # real USD edit evidence
from native_process_activity import audit as audit_activity  # native-PID activity and stage association
from native_timeline import command as timeline_command, audit as audit_timeline  # native profiler binding
SIZING = load_json(SIZING_PATH)
if SIZING['render_pacing']['value'] != os.environ.get('G2_NATIVE_RENDER_PACING', 'default'):
    raise ValueError('Native render pacing differs from the prepared measurement')
if SIZING['task_threads']['value'] != int(os.environ.get('G2_NATIVE_TASK_THREADS', '0')):
    raise ValueError('Native task threads differ from the prepared measurement')
if SIZING['png_completion']['value'] != os.environ.get('G2_NATIVE_PNG_COMPLETION', 'updates'):
    raise ValueError('PNG completion mode differs from the measured preparation')
TIMELINE = SIZING.get('timeline')
if bool(TIMELINE) != (os.environ.get('G2_NATIVE_TIMELINE', '0') == '1'):
    raise ValueError('Timeline enablement differs from the prepared run')
PIN = load_json(REPO/'benchmark/configs/g2_native_projection_environment.json')
PROFILE = read_operating_profile(PROFILE_PATH)
if bool(SIZING.get('scene_edit_proof', {}).get('value', False)) != (os.environ.get('G2_TARGET_SCENE_EDIT_PROOF', '0') == '1'):
    raise ValueError('Scene edit proof differs from the prepared run identity')
if SIZING['static_scene_validation']['value'] != os.environ.get('G2_STATIC_SCENE_VALIDATION', 'changes'):
    raise ValueError('Scene validation mode differs from the prepared run identity')
for NAME, CHECKSUM in SIZING['source_tree'].items():
    if digest(REPO/NAME) != CHECKSUM:
        raise ValueError(f'Native guard source changed: {NAME}')
if RUN_MODE != 'full' or digest(HARNESS/'harness.json') != SIZING['native_harness']['sha256']:
    raise ValueError('Native proof requires full mode and the pinned guarded harness')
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
# ### 2.2 Healthy Realization
# Generate the full background-count lattice on CUDA using the assigned family seed before native acquisition. Reuse only a verified matching realization. This proxy does not calibrate a physical detector.

# %%
# Generate healthy counts in a separate CUDA process before the resident simulator starts.
REALIZE = [PIN['python'], '-B', str(REPO/'benchmark/src/temporal/healthy_realization.py'), '--enrollment', os.environ['G2_TEMPORAL_ENROLLMENT']]
print(f'Healthy realization command={REALIZE}', flush=True)
subprocess.run(REALIZE, check=True, cwd=REPO, env=dict(os.environ, PYTHONPATH=PIN['isaaclab_site_packages']))
print(f'Healthy realization ready enrollment={os.environ["G2_TEMPORAL_ENROLLMENT"]}', flush=True)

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
           '--torch-budget-mib', str(SIZING['torch_budget_mib']['value'])]
if SIZING['probe_steps']['value'] is not None:
    COMMAND += ['--probe-steps', str(SIZING['probe_steps']['value'])]
if TIMELINE:
    COMMAND = timeline_command(COMMAND, TIMELINE, OUTPUT)
NATIVE_INPUTS = {'command': COMMAND, 'harness_sha256': digest(HARNESS/'harness.json'),
                 'sizing_sha256': digest(SIZING_PATH), 'source': SIZING['source_tree']}
if (OUTPUT/'native-inputs.json').exists() and load_json(OUTPUT/'native-inputs.json') != NATIVE_INPUTS:
    raise ValueError('Retained native inputs changed before resume')
install(OUTPUT/'native-inputs.json', NATIVE_INPUTS)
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
        REVIEW = load_json(NATIVE/'review/report.json') if (NATIVE/'review/report.json').exists() else None
        if EXIT_CODE == 2 and SIZING['probe_steps']['value'] is None and (NATIVE/'result.json').exists() and REVIEW and REVIEW['recorded_lineage_verified'] and not REVIEW['trajectory_candidate']:
            print(f'Native full horizon retained with pending policy acceptance={REVIEW["pending"]}', flush=True)
        else:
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
install(OUTPUT/'exposure-verification.json', {'schema':'g2_native_exposure_probe_v1', 'job':JOB, 'passed':True,
    'family_id':FAMILY['family_id'], 'split':FAMILY['role'], 'seed':FAMILY['split_seed'], 'roles':ROLES,
    'native_result_sha256':digest(NATIVE/'result.json'), 'enrollment':absolute_reference(ENROLLMENT_PATH),
    'guard_receipt_sha256':digest(OUTPUT/'guard-audit/receipt.json'), 'target_receipt_sha256':digest(OUTPUT/'target-audit/receipt.json'),
    'native_exposure_readback_verified':True, 'native_seed_verified':True, 'model_calls':RECEIPT['model_calls'],
    'full_mission_accepted':False, 'healthy_telemetry_realized':True, 'calibration_admitted':False,
    'source_tree':SIZING['source_tree'], 'elapsed_s':time.monotonic()-STARTED})
print(f'Exposure probe complete roles={len(ROLES)} calls={RECEIPT["model_calls"]} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"verification.json"} calibration_admitted={False}', flush=True)

# %% [markdown]
# ## 8. Healthy Temporal Evidence
# #### 8.1 Causal Export & Recorded States
# Audit every native count and selected observation against the fresh realization. Export the complete recorded temporal sequence with empty intervention labels, then independently audit native states. Retain incomplete horizons and policy failures explicitly; threshold fitting requires a separate calibration admission.

# %%
# Verify healthy counts, operating selections, temporal masks and actual horizon completion.
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
if torch.cuda.device_count() != 1 or 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-') != UUID:
    raise ValueError('Healthy evidence audit received another GPU')
torch.cuda.set_per_process_memory_fraction(BUDGET*2**20/DEVICE.total_memory)
with NativeTelemetry(UUID, OUTPUT/'audit_gpu_samples.jsonl', BUDGET):
    HEALTHY = audit_healthy(NATIVE, OUTPUT/'healthy-audit')
    OPERATING = audit_operating(PROFILE_PATH, NATIVE, OUTPUT/'audit')
    TEMPORAL = export_temporal(NATIVE, OUTPUT/'temporal')
    SAFETY = audit_safety(NATIVE, OUTPUT/'safety')
PLAN, REALIZATION, REALIZATION_PATH = healthy_inputs(ENROLLMENT)
FINAL = load_json(OUTPUT/'exposure-verification.json')
FINAL.update(schema='g2_healthy_calibration_evidence_v1', healthy_receipt=absolute_reference(OUTPUT/'healthy-audit/receipt.json'),
             temporal_receipt=absolute_reference(OUTPUT/'temporal/receipt.json'), safety_receipt=absolute_reference(OUTPUT/'safety/summary.json'),
             full_horizons_recorded=SAFETY['all_full_horizons_recorded'], calibration_admitted=False)
install(OUTPUT/'verification.json', FINAL)
print(f'Healthy temporal proof decisions={TEMPORAL["decisions"]} count_samples={REALIZATION["samples"]} exact_counts={HEALTHY["exact_count_agreement"]} full_horizons={SAFETY["all_full_horizons_recorded"]} calibration_admitted={False} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"verification.json"}', flush=True)

# %% [markdown]
# ## 9. Capture Stage Timings
# #### 9.1 Wall & CPU Attribution
# Measure native renderer waits, PNG readback/write/decode, pair persistence, target readback and validation, observation preparation and model calls separately. Separate application updates from frame-wait polling and complete scene animation scans from uncached mount transforms. Generator intervals include the application's updates between yields. Exclusive wall times partition each before-step callback; inclusive nested intervals overlap and must not be added. These host measurements do not measure CUDA kernel duration or physical sensor latency.

# %%
# Validate the optional timing census and plot its nonoverlapping wall-time partition.
TIMED = 'stage_timing_adapter_sha256' in load_json(HARNESS/'harness.json')
if TIMED:
    TIMINGS = audit_stages(NATIVE, OUTPUT/'stage-audit')
    STAGE_NAMES = sorted({ROW['stage'] for ROW in TIMINGS['summary']})
    TOTALS = {NAME: sum(ROW['exclusive_s'] for ROW in TIMINGS['summary'] if ROW['stage'] == NAME) for NAME in STAGE_NAMES}
    FIGURE, AXIS = plt.subplots(figsize=(10, 7))
    ORDERED = sorted(TOTALS, key=TOTALS.get)
    AXIS.barh(ORDERED, [TOTALS[NAME] for NAME in ORDERED])
    AXIS.set_xlabel('Exclusive Wall Time (Seconds)')
    FIGURE.tight_layout()
    FIGURE.savefig(OUTPUT/'capture_stages.png')
    install(OUTPUT/'capture_stages.sidecar.json', {'timing_receipt_sha256': digest(OUTPUT/'stage-audit/receipt.json'), 'exclusive_seconds': TOTALS})
    plt.show()
    install(OUTPUT/'stage-verification.json', {'passed':True, 'native_verification':absolute_reference(OUTPUT/'verification.json'),
            'timing_receipt':absolute_reference(OUTPUT/'stage-audit/receipt.json'), 'job':JOB, 'source_tree':SIZING['source_tree'],
            'elapsed_s':time.monotonic()-STARTED, 'long_run_preflight_passed':False})
    for NAME in ORDERED:
        print(f'Native measured stage={NAME} exclusive_s={TOTALS[NAME]}', flush=True)
    for RENDERER in sorted({ROW['renderer'] for ROW in TIMINGS['readiness']}):
        WAITS = [ROW for ROW in TIMINGS['readiness'] if ROW['renderer'] == RENDERER]
        print(f'Native readiness renderer={RENDERER} waits={len(WAITS)} driver_updates={sum(ROW["driver_updates"] for ROW in WAITS)} wait_s={sum(ROW["wall_s"] for ROW in WAITS)} update_s={sum(ROW["app_update_s"] for ROW in WAITS)} poll_and_trace_s={sum(ROW["poll_and_trace_s"] for ROW in WAITS)}', flush=True)
    SCANS = TIMINGS['target_scans']
    for PHASE in TIMINGS['capture_phases']:
        print(f'Native capture phases record={PHASE}', flush=True)
    print(f'Native target scans={len(SCANS)} prim_visits={sum(ROW["prims"] for ROW in SCANS)} attribute_checks={sum(ROW["attributes"] for ROW in SCANS)} wall_s={sum(ROW["wall_s"] for ROW in SCANS)} thread_cpu_s={sum(ROW["thread_cpu_s"] for ROW in SCANS)}', flush=True)
print(f'Native stage timing enabled={TIMED} evidence={OUTPUT/"stage-verification.json" if TIMED else None} elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 10. Scene Edit Validation
# #### 10.1 Native Notice Invalidation
# Verify real USD property, time-sample, prim, layer, units and mount edits on isolated compositions of the native scene. Compare every case against a full scene scan and verify that both original flight layers remain unchanged. Bind the matched unchanged-scene timing comparison and live mount-motion refusal to the executed native proof.

# %%
# Retain the complete edit-proof census and its link to native acquisition checks.
EDIT_PROOF = bool(SIZING.get('scene_edit_proof', {}).get('value', False))
if EDIT_PROOF:
    EDITS = audit_scene_edits(NATIVE, OUTPUT/'scene-edit-audit')
    install(OUTPUT/'scene-validation-verification.json', {'passed': True, 'job': JOB,
            'scene_edits': absolute_reference(OUTPUT/'scene-edit-audit/receipt.json'),
            'native_timing': absolute_reference(OUTPUT/'stage-verification.json'),
            'source_tree': SIZING['source_tree'], 'full_mission_accepted': False, 'long_run_preflight_passed': False})
    for ROLE, ROW in EDITS['roles'].items():
        print(f'Native scene edit proof role={ROLE} cases={ROW["cases"]} refused={ROW["refused_cases"]} comparison_reads={ROW["comparison_reads"]} full_scan_s={ROW["full_comparison_s"]} change_aware_s={ROW["changes_comparison_s"]}', flush=True)
print(f'Native scene edit proof enabled={EDIT_PROOF} elapsed_s={time.monotonic()-STARTED} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 11. Native Process Activity
# #### 11.1 Startup, Steady State & Cleanup
# Bind process-specific activity to the native PID, GPU UUID and sampler lifecycle. Verify coverage of every timed callback, retain unavailable counters and compare post-warmup activity with the configured floor. Associate sampling intervals with host stages without claiming isolated kernel timing or adding overlapping stage totals.

# %%
# Audit the complete native sampler and display process activity with explicit gaps.
if TIMED:
    ACTIVITY = audit_activity(NATIVE, TIMINGS, OUTPUT/'activity-audit')
    ACTIVITY_ROWS = [json.loads(LINE) for LINE in (NATIVE/'process-activity/samples.jsonl').read_text().splitlines()]
    ACTIVITY_START = load_json(NATIVE/'process-activity/identity.json')['start_ns']
    ACTIVITY_TIMES = [(ROW['end_ns']-ACTIVITY_START)/1e9 for ROW in ACTIVITY_ROWS]
    FIGURE, AXES = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
    AXES[0].plot(ACTIVITY_TIMES, [float('nan') if ROW['sm_percent'] is None else ROW['sm_percent'] for ROW in ACTIVITY_ROWS], marker='.', label='pmon Diagnostic')
    NVML_ROWS = ACTIVITY['nvml_measurement']['readings']
    AXES[0].plot([(ROW['query_ns']-ACTIVITY_START)/1e9 for ROW in NVML_ROWS],
        [ROW['sm_percent'] if ROW['status'] == 'available' else float('nan') for ROW in NVML_ROWS], marker='.', label='Timestamp-Checked NVML')
    AXES[0].axhline(ACTIVITY['configured_sm_floor'], linestyle=':', label='Configured Floor')
    AXES[0].legend()
    AXES[0].set_ylabel('Native Process SM (%)')
    AXES[1].plot(ACTIVITY_TIMES, [ROW['host_cpu_percent'] for ROW in ACTIVITY_ROWS])
    AXES[1].set_ylabel('Process CPU (%)')
    AXES[2].plot(ACTIVITY_TIMES, [float('nan') if ROW['fb_mib'] is None else ROW['fb_mib'] for ROW in ACTIVITY_ROWS])
    AXES[2].set_ylabel('Process VRAM (MiB)')
    AXES[2].set_xlabel('Elapsed Seconds')
    for PHASE in ACTIVITY['nvml_measurement']['phases']:
        for AXIS in AXES:
            AXIS.axvspan((PHASE['first_callback_ns']-ACTIVITY_START)/1e9, (PHASE['begin_ns']-ACTIVITY_START)/1e9, alpha=0.1)
            AXIS.axvline((PHASE['begin_ns']-ACTIVITY_START)/1e9, linestyle=':')
    FIGURE.tight_layout()
    FIGURE.savefig(OUTPUT/'process_activity.png')
    install(OUTPUT/'process_activity.sidecar.json', {'activity_receipt':absolute_reference(OUTPUT/'activity-audit/receipt.json')})
    plt.show()
    install(OUTPUT/'activity-verification.json', {'passed':True, 'job':JOB, 'native_timing':absolute_reference(OUTPUT/'stage-verification.json'),
        'activity_receipt':absolute_reference(OUTPUT/'activity-audit/receipt.json'), 'source_tree':SIZING['source_tree'],
        'full_mission_accepted':False, 'long_run_preflight_passed':False})
    print(f'Native NVML activity qualified={ACTIVITY["nvml_measurement"]["qualified"]} active_queries={len(ACTIVITY["nvml_measurement"]["active"])} max_gap_s={ACTIVITY["nvml_measurement"]["max_gap_s"]} age_limit_s={ACTIVITY["nvml_measurement"]["age_limit_s"]}', flush=True)
    for PHASE in ACTIVITY['stages']:
        print(f'Native phase activity stage={PHASE["stage"]} wall_s={PHASE["wall_s"]} thread_cpu_s={PHASE["thread_cpu_s"]} process_cpu_s={PHASE["process_cpu_s"]} associated_sm={PHASE["overlap_weighted_sm"]} unavailable_overlap_s={PHASE["unavailable_overlap_s"]}', flush=True)
print(f'Native process activity enabled={TIMED} output={OUTPUT} elapsed_s={time.monotonic()-STARTED} long_run_preflight_passed={False}', flush=True)

# %% [markdown]
# ## 12. Capture Timeline
# #### 12.1 Native Range Census
# Bind selected capture-stage markers to the exported Nsight Systems reports and their SQLite tables. Keep the entire scientific prefix and original correctness checks, and distinguish API trace coverage from GPU occupancy or full-mission acceptance.

# %%
# Verify selected native spans against the actual profiler output.
if TIMELINE:
    TIMELINE_RECEIPT = audit_timeline(NATIVE, OUTPUT, TIMELINE)
    install(OUTPUT/'timeline-verification.json', {'passed': True, 'job': JOB,
            'timeline': absolute_reference(OUTPUT/'timeline/receipt.json'),
            'native_activity': absolute_reference(OUTPUT/'activity-verification.json'),
            'source_tree': SIZING['source_tree'], 'full_mission_accepted': False, 'long_run_preflight_passed': False})
    for DATABASE, TABLES in TIMELINE_RECEIPT['inventory'].items():
        print(f'Native timeline database={DATABASE} tables={TABLES}', flush=True)
    for TAG, SUMMARY in TIMELINE_RECEIPT['stage_summaries'].items():
        POLL = SUMMARY['apis']['OSRT_API'].get('poll', {'total_ns': 0, 'calls': 0})
        print(f'Capture internal stage={TAG} wall_s={SUMMARY["wall_ns"]/1e9} poll_s={POLL["total_ns"]/1e9} poll_calls={POLL["calls"]} gpu_queue_span_union_ns={SUMMARY["gpu_queue_span_union_ns"]}', flush=True)
    for DATABASE, DIAGNOSTICS in TIMELINE_RECEIPT['diagnostics'].items():
        for DIAGNOSTIC in DIAGNOSTICS:
            print(f'Profiler diagnostic database={DATABASE} detail={DIAGNOSTIC}', flush=True)
    print(f'Capture timeline timestamp_loss_reported={TIMELINE_RECEIPT["gpu_timestamp_loss_reported"]} qualification={TIMELINE_RECEIPT["qualification"]}', flush=True)
print(f'Native timeline enabled={bool(TIMELINE)} elapsed_s={time.monotonic()-STARTED} output={OUTPUT}', flush=True)
