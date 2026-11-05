# %% [markdown]
# # 1. Native Sensor Proxy Validation
# Execute camera-derived RGB proxy channels for G2-16 and G2-18 using actual full-resolution native captures. Validate bias/drift residuals, streamed versus batched effects and causal telemetry selections. Retain unmodified camera model inputs and complete proxy receipts; no physical detector calibration or controller use of the auxiliary channel is claimed.
#
# ## Contents
# - [1.1 Runtime & Sources](#11-runtime--sources)
# - [1.2 Native Integration](#12-native-integration)
# - [1.3 Residual Audit](#13-residual-audit)
# - [1.4 Findings](#14-findings)
# - [1.5 Compute & Qualification](#15-compute--qualification)

# %% [markdown]
# ## 1.1 Runtime & Sources
# #### 1.1.1 Allocation & Sourced Controls
# Use the pinned native container and host-mounted notebook requirements. Keep the preceding full-fidelity prefix length for both lighting arms. Derive the control and affected proxy parameters from the retained encoding and explicit benchmark assumptions. Full mode audits every captured frame; a prefix remains a development probe.

# %%
# Resolve explicit inputs without creating a competing CUDA context during native execution.
import os  # launch parameters
import sys  # local source imports
from pathlib import Path  # retained paths
import time  # elapsed time
import json  # retained telemetry
import subprocess  # native application and device inspection
import threading  # host sampler lifetime
import psutil  # process resource evidence
import torch  # post-native CUDA reductions
import matplotlib.pyplot as plt  # evidence figures
from IPython.display import display  # notebook findings
ROOT = Path(os.environ['G2_PROXY_REPO']).resolve()
sys.path.insert(0, str(ROOT / 'benchmark/src/temporal'))
from handoff import digest, install, load_json  # immutable evidence
from native_sensor_proxy import read_profile  # source-bound proxy configuration
from validate_sensor_proxy import run  # complete proxy audit
OUTPUT = Path(os.environ['G2_PROXY_OUTPUT']).resolve()
AUDIT_NAME = os.environ.get('G2_PROXY_AUDIT_NAME', 'audit')
if not AUDIT_NAME.isidentifier():
    raise ValueError('Proxy audit directory needs a simple identifier')
AUDIT = OUTPUT / AUDIT_NAME
AUDIT_SOURCE = ROOT / 'benchmark/src/temporal/validate_sensor_proxy.py'
AUDIT_SHA = digest(AUDIT_SOURCE)
PLAN = Path(os.environ['G2_PROXY_PROFILE']).resolve()
HARNESS = Path(os.environ['G2_PROXY_HARNESS']).resolve()
RUNTIME = Path(os.environ['G2_PROXY_RUNTIME']).resolve()
FACTORY = Path(os.environ['G2_PROXY_FACTORY']).resolve()
SCENE = Path(os.environ['G2_PROXY_SCENE']).resolve()
PROTOCOL = Path(os.environ['G2_PROXY_PROTOCOL']).resolve()
SIZING = load_json(os.environ['G2_PROXY_SIZING'])
NATIVE_ENVIRONMENT = load_json(ROOT / 'benchmark/configs/g2_native_projection_environment.json')
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full proxy proof requires a scheduled allocation')
UUID = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
BUDGET = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True).strip())
REQUIRED_MIB = SIZING['audit_budget_mib']['value'] if (OUTPUT / 'native/result.json').exists() else SIZING['torch_budget_mib']['value']
if UUID != SIZING['device_uuid'] or BUDGET <= REQUIRED_MIB:
    raise ValueError('Native proxy allocation differs from its sourced sizing record')
OUTPUT.mkdir(parents=True, exist_ok=True)
NATIVE = OUTPUT / 'native'
EXECUTION = OUTPUT / 'executions' / os.environ['SLURM_JOB_ID']
EXECUTION.mkdir(parents=True, exist_ok=False)
PROFILE, ASSUMPTIONS, SETTINGS = read_profile(PLAN)
SAMPLE_S = float(os.environ.get('G2_QUALITY_SAMPLE_S', '1'))
if SAMPLE_S <= 0:
    raise ValueError('Telemetry cadence must be positive')
HOST_SAMPLES, HOST_ERRORS, HOST_EXCLUDED, STOP = [], [], {}, threading.Event()
KERNEL, TRACKED, IO_BYTES = psutil.Process(), {}, {}
def sample_host():
    while not STOP.is_set():
        try:
            cpu, ram = 0.0, 0
            for current in [KERNEL, *KERNEL.children(recursive=True)]:
                process = TRACKED.setdefault(current.pid, current)
                try:
                    cpu += process.cpu_percent()
                    ram += process.memory_info().rss
                    io = process.io_counters()
                    IO_BYTES[process.pid] = io.read_bytes+io.write_bytes
                except psutil.NoSuchProcess:
                    continue
                except psutil.AccessDenied as error:
                    if process.pid == KERNEL.pid:
                        raise
                    key = str(process.pid)
                    if key not in HOST_EXCLUDED:
                        print(f'Host child counters unavailable pid={process.pid} reason={type(error).__name__}; retain accessible process counters', flush=True)
                    HOST_EXCLUDED[key] = {'type': type(error).__name__, 'error': str(error)}
            net = psutil.net_io_counters()
            HOST_SAMPLES.append({'seconds': time.monotonic()-STARTED, 'cpu_percent': cpu, 'ram_mib': ram/2**20, 'disk_mib': sum(IO_BYTES.values())/2**20, 'network_host_mib': (net.bytes_recv+net.bytes_sent)/2**20})
        except Exception as error:
            HOST_ERRORS.append({'type': type(error).__name__, 'error': str(error)})
        STOP.wait(SAMPLE_S)
SAMPLER = threading.Thread(target=sample_host, daemon=True)
SAMPLER.start()
print(f'Proxy proof job={os.environ["SLURM_JOB_ID"]} uuid={UUID} grant_mib={BUDGET} channels={list(PROFILE["channels"])} mode={RUN_MODE} sizing={SIZING}', flush=True)

# %% [markdown]
# ## 1.2 Native Integration
# #### 1.2.1 Persistent Scene & Model
# Execute the source-bound proxy in the pinned native pilot and retain the complete output log. Reuse a completed suite only when its launch identity matches; an interrupted native state requires a new attempt.

# %%
# Run the actual native application and stream progress while preserving every output line.
COMMAND = [NATIVE_ENVIRONMENT['python'], '-B', str(HARNESS / 'src/perception/group3_container.py'), '--entry', 'pilot', '--runtime', str(RUNTIME), '--factory', str(FACTORY), '--scene', str(SCENE), '--model', str(HARNESS / 'configs/g2_23_model.json'), '--protocol', str(PROTOCOL), '--output', str(NATIVE), '--execute', '--probe-steps', str(SIZING['probe_steps']['value']), '--torch-budget-mib', str(SIZING['torch_budget_mib']['value'])]
NATIVE_MODULES = ('native_sensor_proxy.py', 'telemetry_events.py', 'mission_events.py', 'dataset.py', 'native_timing_suite.py', 'live_sensor_delivery.py', 'group3_capture.py', 'sensor_delivery.py', 'sensor_effects.py', 'camera_events.py', 'camera_timing.py', 'sensor_configuration.py', 'handoff.py')
IDENTITY = {'command': COMMAND, 'plan_sha256': digest(PLAN), 'harness_sha256': digest(HARNESS / 'harness.json'), 'native_modules': {name: digest(ROOT / 'benchmark/src/temporal' / name) for name in NATIVE_MODULES}}
install(OUTPUT / 'native-inputs.json', IDENTITY)
if not (NATIVE / 'result.json').exists():
    ENVIRONMENT = dict(os.environ, G2_SENSOR_PROXY_PROFILE=str(PLAN), PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=':'.join(map(str, (HARNESS / 'src/perception', ROOT / 'benchmark/src/temporal', ROOT / 'benchmark/src/generation'))))
    with (EXECUTION / 'native.log').open('x') as STREAM:
        PROCESS = subprocess.Popen(COMMAND, cwd=ROOT, env=ENVIRONMENT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for LINE in PROCESS.stdout:
            STREAM.write(LINE)
            STREAM.flush()
            if any(marker in LINE for marker in ('Native proxy', 'Pilot progress', 'Live delivery', 'Traceback', 'Error:', 'Native telemetry')):
                print(LINE.rstrip(), flush=True)
        CODE = PROCESS.wait()
    if CODE:
        raise RuntimeError(f'Native proxy probe exited status={CODE}; inspect {EXECUTION / "native.log"}')
else:
    print(f'Native cache hit path={NATIVE / "result.json"} age_s={time.time()-(NATIVE / "result.json").stat().st_mtime}', flush=True)
COMPLETED = load_json(NATIVE / 'result.json')
if not COMPLETED['runtime_executed']:
    raise ValueError('Native proxy has no executed runtime')
print(f'Native proxy completed arms={list(COMPLETED["arms"])} elapsed_s={COMPLETED["elapsed_s"]}', flush=True)

# %% [markdown]
# ## 1.3 Residual Audit
# #### 1.3.1 Causal Consumption & Matched Inputs
# Recompute each full-frame RGB mean on CUDA, compare streaming effects with the complete batch, and independently measure constant bias and linear drift residuals. Verify telemetry phase receipts, native acquisition/delivery order, source masking and permitted decision fields. Exercise rounded native timestamps across chunk boundaries.

# %%
# Perform the complete CUDA comparison after native shutdown and verify exact audit reuse.
if torch.cuda.device_count() != 1:
    raise ValueError('Proxy audit requires one granted device')
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
if 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-') != UUID:
    raise ValueError('Audit received another device')
torch.cuda.set_per_process_memory_fraction(BUDGET*2**20/DEVICE.total_memory)
if digest(AUDIT_SOURCE) != AUDIT_SHA:
    raise ValueError('Proxy audit source changed after notebook import; reuse native data in a fresh proof')
SUMMARY = run(NATIVE, AUDIT)
RESUMED = run(NATIVE, AUDIT)
if SUMMARY != RESUMED:
    raise ValueError('Proxy suite changed on completed audit reuse')
display(SUMMARY['roles'])
print(f'Proxy audit passed={SUMMARY["passed"]} device={DEVICE.name} torch={torch.__version__} cuda={torch.version.cuda} report={AUDIT / "summary.json"}', flush=True)

# %% [markdown]
# ## 1.4 Findings
# #### 1.4.1 Residuals & Availability
# Compare measured proxy offsets and actual decision availability across both arms. The proxy represents the mean encoded RGB value, not radiance or a calibrated detector. Existing trained-model inputs remain the original RGB images.

# %%
# Plot measured software behavior and retain the complete numerical source.
RESULTS = {f'{role}/{channel}': row for role, report in SUMMARY['roles'].items() for channel, row in report['channels'].items()}
FIGURE, AXES = plt.subplots(2, 1, figsize=(10, 7))
for NAME in ('residual_min', 'residual_max'):
    AXES[0].plot(list(RESULTS), [row[NAME] for row in RESULTS.values()], marker='o', label=NAME)
AXES[0].set_ylabel('RGB-mean offset')
AXES[0].legend()
for NAME in sorted({key for row in RESULTS.values() for key in row['decisions']}):
    AXES[1].plot(list(RESULTS), [row['decisions'].get(NAME, 0) for row in RESULTS.values()], marker='o', label=NAME)
AXES[1].set_ylabel('Actual decision count')
AXES[1].legend()
for AXIS in AXES:
    AXIS.tick_params(axis='x', labelrotation=30)
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'residuals.png')
install(EXECUTION / 'residuals.sidecar.json', {'source': str(AUDIT / 'summary.json'), 'sha256': digest(AUDIT / 'summary.json')})
display(FIGURE)
plt.close(FIGURE)
display(RESULTS)
print(f'Proxy residuals csv={AUDIT / "samples.csv"} image={EXECUTION / "residuals.png"}', flush=True)

# %% [markdown]
# ## 1.5 Compute & Qualification
# #### 1.5.1 Retained Runtime & Open Gates
# Display the actual native sampler throughout startup and both arms, separately from the current notebook execution counters. Device counters include co-tenants. A cached native run retains its original host-counter coverage and gaps. Keep sensor calibration, operating alignment budgets, remaining imperfections and complete flight acceptance unresolved.

# %%
# Preserve native telemetry and display its measured resource families.
TELEMETRY = NATIVE / 'gpu_samples.jsonl'
STOP.set()
SAMPLER.join()
install(EXECUTION / 'host-compute.json', {'samples': HOST_SAMPLES, 'errors': HOST_ERRORS, 'excluded_children': HOST_EXCLUDED})
NATIVE_JOB = load_json(NATIVE / 'started.json')['job_id']
NATIVE_HOST = OUTPUT / 'executions' / str(NATIVE_JOB) / 'host-compute.json'
NATIVE_HOST_REPORT = load_json(NATIVE_HOST)
NATIVE_HOST_COMPLETE = not NATIVE_HOST_REPORT['errors'] and not NATIVE_HOST_REPORT.get('excluded_children')
print(f'Native host coverage job={NATIVE_JOB} complete={NATIVE_HOST_COMPLETE} samples={len(NATIVE_HOST_REPORT["samples"])} errors={len(NATIVE_HOST_REPORT["errors"])} source={NATIVE_HOST}; current audit counters remain separate', flush=True)
SAMPLES = [json.loads(line) for line in TELEMETRY.read_text().splitlines()]
SECONDS = [(row['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for row in SAMPLES]
FIGURE, AXES = plt.subplots(4, 1, figsize=(9, 10))
AXES[0].plot(SECONDS, [float(row['sample'].split(',')[1]) for row in SAMPLES], label='device GPU percent')
AXES[1].plot(SECONDS, [float(row['sample'].split(',')[2]) for row in SAMPLES], label='device VRAM MiB')
AXES[1].plot(SECONDS, [float(row['parent_status']['VmRSS'].split()[0])/1024 for row in SAMPLES], label='native RAM MiB')
AXES[2].plot([row['seconds'] for row in HOST_SAMPLES], [row['cpu_percent'] for row in HOST_SAMPLES], label='accessible execution CPU percent')
AXES[2].plot([row['seconds'] for row in HOST_SAMPLES], [row['ram_mib'] for row in HOST_SAMPLES], label='accessible execution RAM MiB')
for NAME in ('disk_mib', 'network_host_mib'):
    AXES[3].plot([row['seconds'] for row in HOST_SAMPLES], [row[NAME]-HOST_SAMPLES[0][NAME] for row in HOST_SAMPLES], label=NAME)
for INDEX, AXIS in enumerate(AXES):
    AXIS.legend()
    AXIS.set_xlabel('Native elapsed seconds' if INDEX < 2 else 'Current notebook elapsed seconds')
FIGURE.tight_layout()
FIGURE.savefig(EXECUTION / 'compute.png')
install(EXECUTION / 'compute.sidecar.json', {'source': str(TELEMETRY), 'sha256': digest(TELEMETRY), 'host_source': str(EXECUTION / 'host-compute.json'), 'host_sha256': digest(EXECUTION / 'host-compute.json'), 'native_host_source': str(NATIVE_HOST), 'native_host_sha256': digest(NATIVE_HOST), 'native_host_complete': NATIVE_HOST_COMPLETE, 'audit_peak_reserved_bytes': torch.cuda.max_memory_reserved()})
display(FIGURE)
plt.close(FIGURE)
install(EXECUTION / 'proof.json', {'job_id': os.environ['SLURM_JOB_ID'], 'native_job_id': NATIVE_JOB, 'native_host_complete': NATIVE_HOST_COMPLETE, 'summary_sha256': digest(AUDIT / 'summary.json'), 'sizing': SIZING, 'elapsed_s': time.monotonic()-STARTED, 'passed': SUMMARY['passed'], 'sensor_calibrated': False, 'alignment_budget_frozen': False})
print(f'Proof complete elapsed_s={time.monotonic()-STARTED} proxy_passed={SUMMARY["passed"]} calibration={SUMMARY["sensor_calibrated"]} alignment_frozen={SUMMARY["alignment_budget_frozen"]} checkpoint={NATIVE / "result.json"}', flush=True)
if not SUMMARY['passed'] or HOST_ERRORS:
    raise ValueError('Proxy suite or resource evidence failed')
