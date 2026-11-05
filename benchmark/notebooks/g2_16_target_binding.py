# %% [markdown]
# # 1. Native Target Frame Binding
# Validate the published JWST asset/body calibration against a native mounted scene and the complete retained camera census for G2-16. Keep derived poses in restricted evaluation evidence and preserve the distinction between static scene replay and per-acquisition target readback.
#
# ## Contents
# - [1.1 Sources & Allocation](#11-sources--allocation)
# - [1.2 Native Binding](#12-native-binding)
# - [1.3 Evidence & Limits](#13-evidence--limits)
# - [1.4 Compute & Completion](#14-compute--completion)

# %% [markdown]
# ## 1.1 Sources & Allocation
# #### 1.1.1 Pinned Inputs
# Reuse the sealed capture census and verify the selected current-publication members before loading the real native scene. The acquisition images and inference remain unchanged.

# %%
# Resolve explicit inputs and retain the source and allocation identity.
import json  # source records
import copy  # explicit metadata refusal cases
import os  # runtime knobs
import subprocess  # native interpreter
import sys  # source imports
import time  # elapsed evidence
from pathlib import Path  # evidence paths
import matplotlib.pyplot as plt  # retained diagnostic plots
from IPython.display import display  # notebook output
ROOT = Path(os.environ['G2_TARGET_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_TARGET_ATTEMPT']).resolve()
CONFIG = ATTEMPT/'configuration.json'
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('SEED', '50'))
STARTED = time.monotonic()
sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # evidence hashing
from native_target_binding import inputs  # source admission
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('The target-binding proof requires full mode inside Slurm')
ROWS, CALIBRATION, DEFINITIONS = inputs(load_json(CONFIG))
REFUSALS = []
for FIELD, VALUE in [('record_receipt_sha256', '0'*64), ('calibration', load_json(CONFIG)['frame_graph']), ('native_relative', 'unavailable')]:
    CHANGED = copy.deepcopy(load_json(CONFIG))
    CHANGED[FIELD] = VALUE
    try:
        inputs(CHANGED)
    except ValueError as ERROR:
        REFUSALS.append({'field': FIELD, 'refused': True, 'error': str(ERROR)})
        print(f'Source refusal field={FIELD} error={ERROR}', flush=True)
    else:
        raise ValueError(f'Malformed source selection was accepted: {FIELD}')
install(ATTEMPT/'source_refusals.json', REFUSALS)
ENVIRONMENT = load_json(ROOT/'benchmark/configs/g2_native_projection_environment.json')
SOURCES = {str(path.relative_to(ROOT)): digest(path) for path in (ROOT/'benchmark/src/temporal/native_target_binding.py', ROOT/'benchmark/src/temporal/native_target_binding_entry.py', ROOT/'benchmark/notebooks/g2_16_target_binding.py')}
install(ATTEMPT/'source_identity.json', SOURCES)
print(f'Target proof job={os.environ["SLURM_JOB_ID"]} mode={RUN_MODE} seed={SEED} captures={len(ROWS)} source={CONFIG}', flush=True)

# %% [markdown]
# ## 1.2 Native Binding
# #### 1.2.1 Native USD & CUDA Comparison
# Mount the complete published scene using the pinned Group 3 adapter. Compare the matrix-defined body frame with the quaternion-defined native transform, then convert every retained camera pose on CUDA and compare against native Gf point transforms. Keep the original full-resolution captures; no rerender or inference is needed for this coordinate calculation.

# %%
# Execute the real native runtime and preserve its complete log.
COMMAND = [ENVIRONMENT['python'], '-B', str(ROOT/'benchmark/src/temporal/native_target_binding_entry.py'), '--config', str(CONFIG), '--output', str(ATTEMPT/'native')]
print(f'Native target command={COMMAND}', flush=True)
with (ATTEMPT/'native.log').open('x') as STREAM:
    PROCESS = subprocess.Popen(COMMAND, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for LINE in PROCESS.stdout:
        STREAM.write(LINE)
        STREAM.flush()
        if 'Target binding' in LINE or 'Native telemetry' in LINE or 'Traceback' in LINE or 'Error:' in LINE:
            print(LINE.rstrip(), flush=True)
    STATUS = PROCESS.wait()
if STATUS:
    raise RuntimeError(f'Native target diagnostic exited={STATUS}; inspect {ATTEMPT / "native.log"}')
if not (ATTEMPT/'native/completion.json').is_file():
    raise RuntimeError(f'Native process exited without completion evidence; inspect {ATTEMPT / "native.log"}')
RESULT = load_json(ATTEMPT/'native/result.json')
COMPLETION = load_json(ATTEMPT/'native/completion.json')
for NAME, EXPECTED in COMPLETION['artifacts'].items():
    if digest(ATTEMPT/'native'/NAME) != EXPECTED:
        raise ValueError(f'Native artifact changed: {NAME}')
CACHE_LOG = subprocess.check_output(COMMAND, cwd=ROOT, text=True, stderr=subprocess.STDOUT)
(ATTEMPT/'cache.log').write_text(CACHE_LOG)
if 'Target binding cache hit' not in CACHE_LOG or load_json(ATTEMPT/'native/result.json') != RESULT:
    raise ValueError('Completed native binding did not reuse identical evidence')
print(CACHE_LOG, flush=True)
display(RESULT)
print(f'Target static_mount_validated={RESULT["native_static_mount_validated"]} captures={RESULT["captures"]}', flush=True)

# %% [markdown]
# ## 1.3 Evidence & Limits
# #### 1.3.1 Pose Conversion & Alias Error
# Display the residual for the actual native camera centres and the error introduced by treating asset coordinates as body coordinates. The plotted difference diagnoses a frame substitution, not model pose accuracy or physical calibration.

# %%
# Retain the comparison plot and its source sidecar.
POSES = load_json(ATTEMPT/'native/capture_poses.json')['rows']
FIGURE, AXES = plt.subplots(2, 1, sharex=True)
AXES[0].plot([row['position_m'] for row in POSES], label='CUDA against native Gf')
AXES[0].plot([row['roundtrip_m'] for row in POSES], label='world position round trip')
AXES[0].set_ylabel('Residual (m)')
AXES[1].plot([row['asset_as_body_position_error_m'] for row in POSES], label='asset coordinates treated as body')
AXES[1].set_ylabel('Frame substitution error (m)')
AXES[1].set_xlabel('Retained capture index')
for AXIS in AXES:
    AXIS.legend()
FIGURE.tight_layout()
FIGURE.savefig(ATTEMPT/'frame_residuals.png')
install(ATTEMPT/'frame_residuals.sidecar.json', {'source': 'native/capture_poses.json', 'sha256': digest(ATTEMPT/'native/capture_poses.json')})
display(FIGURE)
plt.close(FIGURE)
print(f'Native target source={CALIBRATION["scene_package"]} physical_sensor_calibrated={RESULT["physical_sensor_calibrated"]} per_acquisition_readback={RESULT["per_acquisition_target_readback"]}', flush=True)

# %% [markdown]
# ## 1.4 Compute & Completion
# #### 1.4.1 Resource Evidence
# Preserve device-wide GPU counters separately from the process allocator and host-wide network counters. Missing readings remain unavailable. The static binding result does not qualify new mission execution, learned pose accuracy or observation-only controller behavior.

# %%
# Plot the measured counters and bind the completed notebook's primary outputs.
TELEMETRY = [json.loads(line) for line in (ATTEMPT/'native/telemetry.jsonl').read_text().splitlines()]
if not TELEMETRY:
    raise ValueError('Native target telemetry is empty')
SECONDS = [(row['monotonic_ns']-TELEMETRY[0]['monotonic_ns'])/1e9 for row in TELEMETRY]
FIGURE, AXES = plt.subplots(3, 1, sharex=True)
AXES[0].plot(SECONDS, [float(row['sample'].split(',')[1]) for row in TELEMETRY], label='device GPU percent')
AXES[0].plot(SECONDS, [row['cpu_percent'] for row in TELEMETRY], label='process CPU percent')
AXES[1].plot(SECONDS, [float(row['sample'].split(',')[2]) for row in TELEMETRY], label='device VRAM MiB')
AXES[1].plot(SECONDS, [float(row['parent_status']['VmRSS'].split()[0])/1024 if 'VmRSS' in row['parent_status'] else float('nan') for row in TELEMETRY], label='process RAM MiB')
AXES[2].plot(SECONDS, [(row['disk_bytes']-TELEMETRY[0]['disk_bytes'])/2**20 for row in TELEMETRY], label='process disk MiB')
AXES[2].plot(SECONDS, [(row['network_host_bytes']-TELEMETRY[0]['network_host_bytes'])/2**20 for row in TELEMETRY], label='host network MiB')
for AXIS in AXES:
    AXIS.legend()
AXES[-1].set_xlabel('Elapsed seconds')
FIGURE.tight_layout()
FIGURE.savefig(ATTEMPT/'compute.png')
install(ATTEMPT/'compute.sidecar.json', {'source': 'native/telemetry.jsonl', 'sha256': digest(ATTEMPT/'native/telemetry.jsonl'), 'peak_torch_reserved_bytes': RESULT['peak_torch_reserved_bytes']})
display(FIGURE)
plt.close(FIGURE)
install(ATTEMPT/'verification.json', {'task': 'G2-16', 'passed': RESULT['passed'], 'job': os.environ['SLURM_JOB_ID'], 'captures': len(ROWS), 'elapsed_s': time.monotonic()-STARTED, 'sources': SOURCES, 'native_completion_sha256': digest(ATTEMPT/'native/completion.json'), 'per_acquisition_target_readback': False, 'physical_sensor_calibrated': False, 'full_mission_accepted': False})
print(f'Target proof complete passed={RESULT["passed"]} elapsed_s={time.monotonic()-STARTED} receipt={ATTEMPT / "verification.json"} native_cache={ATTEMPT / "native/completion.json"}', flush=True)
