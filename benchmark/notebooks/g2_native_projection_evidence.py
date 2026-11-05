# %% [markdown]
# # 1. Native Camera Projection
# Replay every retained native camera pose against the current released JWST scene for G2-16 and G2-18. Keep original paired RGB settings and add a point-sampled world-position diagnostic. Preserve this executed notebook with its export and source-bound sensor profile.
#
# ## Contents
# - [1.1 Runtime & Sources](#11-runtime--sources)
# - [1.2 Native Capture](#12-native-capture)
# - [1.3 Pixel Residuals](#13-pixel-residuals)
# - [1.4 Profile & Evidence](#14-profile--evidence)
# - [1.5 Compute](#15-compute)

# %% [markdown]
# ## 1.1 Runtime & Sources
# #### 1.1.1 Allocation & Configuration
# Use the pinned notebook requirements and native container environment. Full mode processes the complete retained camera census; a bounded probe does not replace that proof.

# %%
# Resolve the launch inputs and report the scheduled device.
import os  # runtime settings
import sys  # project modules
import json  # evidence documents
import time  # wall-clock evidence
import subprocess  # isolated native application
from pathlib import Path  # retained artifacts
import torch  # GPU pixel reductions
import matplotlib.pyplot as plt  # evidence plots
from IPython.display import display  # notebook findings
ROOT = Path(os.environ['G2_NATIVE_PROJECTION_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from native_projection import run as audit  # renderer projection measurements
from group3_sensor_profile import run as profile_run  # source-bound sensor profile
from handoff import digest, install, load_json  # evidence identities
INPUT = Path(os.environ['G2_NATIVE_PROJECTION_INPUT']).resolve()
SOURCE = Path(os.environ['G2_NATIVE_PROJECTION_SOURCE']).resolve()
FACTORY = Path(os.environ['G2_NATIVE_PROJECTION_FACTORY']).resolve()
ASSETS = Path(os.environ['G2_NATIVE_PROJECTION_ASSETS']).resolve()
OUTPUT = Path(os.environ['G2_NATIVE_PROJECTION_OUTPUT']).resolve()
SIZING = load_json(os.environ['G2_NATIVE_PROJECTION_SIZING'])
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
NATIVE = load_json(ROOT / 'benchmark/configs/g2_native_projection_environment.json')
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise ValueError('Full projection proof requires one scheduled GPU')
OUTPUT.mkdir(parents=True, exist_ok=True)
EXECUTION = OUTPUT / 'executions' / os.environ['SLURM_JOB_ID']
EXECUTION.mkdir(parents=True)
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
if 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-') != SIZING['device_uuid']:
    raise ValueError('Projection proof received another device')
print(f'Projection proof job={os.environ["SLURM_JOB_ID"]} device={DEVICE.name} uuid={DEVICE.uuid} vram_bytes={DEVICE.total_memory} torch={torch.__version__} cuda={torch.version.cuda} input={INPUT} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.2 Native Capture
# #### 1.2.1 Persistent Viewport
# Start the pinned native interpreter in this allocation. Retain its complete log and each completed camera checkpoint; resume completed views by their verified receipts. Native antialiasing remains in the paired RGB and filtered position buffer. The additional zero-radius pass isolates point correspondence from silhouette/background averaging.

# %%
# Execute the real renderer and stream its progress while retaining all native output.
COMMAND = [NATIVE['python'], '-B', str(ROOT / 'benchmark/src/temporal/native_projection_entry.py'), '--input-root', str(INPUT), '--source-root', str(SOURCE), '--factory', str(FACTORY), '--assets', str(ASSETS), '--output', str(OUTPUT / 'capture')]
NATIVE_ENV = dict(os.environ, PYTHONPATH=str(ROOT / 'benchmark/src/temporal'), PYTHONDONTWRITEBYTECODE='1')
print(f'Native capture command={COMMAND} sizing={SIZING}', flush=True)
with (OUTPUT / f'native-{os.environ["SLURM_JOB_ID"]}.log').open('x') as stream:
    PROCESS = subprocess.Popen(COMMAND, cwd=ROOT, env=NATIVE_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for LINE in PROCESS.stdout:
        stream.write(LINE)
        stream.flush()
        if 'Projection ' in LINE or 'Traceback' in LINE or 'Error:' in LINE or 'Native telemetry' in LINE:
            print(LINE.rstrip(), flush=True)
    CODE = PROCESS.wait()
if CODE:
    raise RuntimeError(f'Native projection capture exited status={CODE}; inspect the retained log')
CAPTURE = load_json(OUTPUT / 'capture/result.json')
if not CAPTURE['complete_input']:
    raise ValueError('A bounded probe cannot replace the full capture census')
print(f'Native capture complete views={len(CAPTURE["frames"])} elapsed_s={CAPTURE["elapsed_s"]}', flush=True)

# %% [markdown]
# ## 1.3 Pixel Residuals
# #### 1.3.1 Independent Surface Correspondences
# Project the renderer's world-position hits using its effective render-product matrix and direct foreground coverage. Retain composited HDR alpha as a paired diagnostic. Keep every finite in-range hit, count every rejection and retain the complete residual census. Acceptance uses raw residuals against the unchanged pixel budget; storage-rounding estimates do not increase that budget.

# %%
# Reduce full-resolution buffers on CUDA and verify the completed audit cache.
SUMMARY = audit(OUTPUT / 'capture', OUTPUT / 'audit')
RESUMED = audit(OUTPUT / 'capture', OUTPUT / 'audit')
if SUMMARY != RESUMED:
    raise ValueError('Projection resume changed the completed summary')
display(SUMMARY)
print(f'Projection audit passed={SUMMARY["passed"]} views={len(SUMMARY["frames"])} csv={OUTPUT / "audit/pixel_residuals.csv"}', flush=True)

# %% [markdown]
# ## 1.4 Profile & Evidence
# #### 1.4.1 Restricted Calibration Findings
# Attach the replay result to the native sensor profile. Keep world positions and calibration provenance outside model inputs; physical latency, imperfections, timing-budget freeze and full flight acceptance remain separate.

# %%
# Save the source-bound profile and display projection residuals for every view.
PROFILE = profile_run(INPUT, SOURCE, OUTPUT / 'profile', projection_capture=OUTPUT / 'capture', projection_audit=OUTPUT / 'audit')
FIGURE, AXES = plt.subplots(2, 1, sharex=True)
for NAME in ('effective', 'authored', 'viewport_ui'):
    AXES[0].plot([row['residuals'][NAME]['median_axis_px'] for row in SUMMARY['frames']], label=NAME)
AXES[0].set_ylabel('Median pixel residual')
AXES[0].legend()
AXES[1].plot([row['residuals']['effective']['max_axis_px'] for row in SUMMARY['frames']], label='direct foreground mask')
AXES[1].plot([row['coverage_comparison']['hdr_projection_max_axis_px'] for row in SUMMARY['frames']], label='composited HDR alpha')
AXES[1].axhline(SUMMARY['pixel_tolerance'], color='black', linestyle=':', label='declared pixel budget')
AXES[1].set_ylabel('Maximum pixel residual')
AXES[1].set_xlabel('Retained camera index')
AXES[1].legend()
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'projection.png')
install(EXECUTION / 'projection.sidecar.json', {'source': str(OUTPUT / 'audit/summary.json'), 'sha256': digest(OUTPUT / 'audit/summary.json')})
display(FIGURE)
plt.close(FIGURE)
print(f'Profile={OUTPUT / "profile/sensor_profile.json"} calibrated={PROFILE["sensor_calibrated"]} ready={PROFILE["operational_ready"]}', flush=True)

# %% [markdown]
# ## 1.5 Compute
# #### 1.5.1 Runtime & Remaining Gates
# Report native device telemetry separately from the GPU audit's allocator peak. The device counters include co-tenants. A projection finding does not qualify timing or dynamics, and this replay does not complete the retained flight.

# %%
# Preserve resource measurements and report the actual projection outcome.
TELEMETRY_PATH = OUTPUT / 'capture' / f'gpu-{CAPTURE["job_id"]}.jsonl'
SAMPLES = [json.loads(line) for line in TELEMETRY_PATH.read_text().splitlines()]
FIGURE, AXES = plt.subplots(3, 1, sharex=True)
SECONDS = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
AXES[0].plot(SECONDS, [float(row['sample'].split(',')[1]) for row in SAMPLES], label='device GPU percent')
AXES[0].plot(SECONDS, [row['cpu_percent'] for row in SAMPLES], label='native CPU percent')
AXES[1].plot(SECONDS, [float(row['sample'].split(',')[2]) for row in SAMPLES], label='device VRAM MiB')
AXES[1].plot(SECONDS, [float(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES], label='native RAM MiB')
AXES[2].plot(SECONDS, [(row['disk_bytes']-SAMPLES[0]['disk_bytes'])/2**20 for row in SAMPLES], label='native disk delta MiB')
AXES[2].plot(SECONDS, [(row['network_host_bytes']-SAMPLES[0]['network_host_bytes'])/2**20 for row in SAMPLES], label='host network delta MiB')
for AXIS in AXES:
    AXIS.legend()
AXES[-1].set_xlabel('Elapsed seconds')
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'compute.png')
install(EXECUTION / 'compute.sidecar.json', {'source': str(TELEMETRY_PATH), 'sha256': digest(TELEMETRY_PATH), 'audit_peak_reserved_bytes': torch.cuda.max_memory_reserved()})
display(FIGURE)
plt.close(FIGURE)
install(EXECUTION / 'proof.json', {'job': os.environ['SLURM_JOB_ID'], 'capture_job': CAPTURE['job_id'], 'elapsed_s': time.monotonic()-STARTED, 'projection_passed': SUMMARY['passed'], 'sensor_calibrated': False, 'operational_ready': False, 'sizing': SIZING})
print(f'Proof complete elapsed_s={time.monotonic()-STARTED} projection_passed={SUMMARY["passed"]} profile={OUTPUT / "profile/sensor_profile.json"} sizing={os.environ["G2_NATIVE_PROJECTION_SIZING"]}', flush=True)
