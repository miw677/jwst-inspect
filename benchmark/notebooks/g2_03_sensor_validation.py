# %% [markdown]
# # 1. Sensor Validation
# Validate real analytic renders and the retained B1 pilots for G2-03. Preserve negative results and refuse release when any required gate fails. Reuse completed full-batch audits without regenerating images.
#
# ## Contents
# - [Setup](#2-setup)
# - [Rendered Fixtures](#3-rendered-fixtures)
# - [Corruption Rejection](#4-corruption-rejection)
# - [Pilot Integrity & Radiometric Audit](#5-pilot-integrity--radiometric-audit)
# - [Release Verdict](#6-release-verdict)

# %% [markdown]
# ## 2. Setup
# ### 2.1 Inputs & Parameters
# #### 2.1.1 Allocation & Evidence
# Read the fixture and audit roots from the environment and record the actual allocated device. Use the measured preparation ladder for batch audits; test mode checks the same retained reports but never certifies release.

# %%
# Initialize the scheduled validation environment and evidence paths.
import os  # runtime parameters
import sys  # project imports
import json  # retained reports
import hashlib  # evidence identities
import time  # elapsed measurements
import threading  # telemetry sampling
from pathlib import Path  # artifact paths
from collections import Counter  # failure counts
import importlib.metadata  # dependency versions
import cupy as cp  # device reductions
import pandas as pd  # small report tables
import matplotlib.pyplot as plt  # evidence plots
import psutil  # host telemetry
import pynvml  # allocated device telemetry
from IPython.display import display  # notebook tables

CLONE = Path(os.environ.get('G2_03_CLONE', str(Path.home() / 'jwst_inspect')))
FIXTURES = Path(os.environ['G2_03_FIXTURES'])
AUDIT = Path(os.environ['G2_03_AUDIT'])
PILOT_ROOT = Path(os.environ['G2_03_PILOT_ROOT'])
OUTPUT = Path(os.environ['G2_03_OUTPUT'])
RUN_MODE = os.environ.get('G2_03_RUN_MODE', 'full')
SEED = int(os.environ.get('G2_03_SEED', '50'))
SAMPLE_S = float(os.environ.get('G2_03_TELEMETRY_S', '1'))
EXPECTED_GPUS = int(os.environ.get('G2_03_EXPECTED_GPUS', '1'))
START = time.monotonic()
sys.path.insert(0, str(CLONE / 'benchmark/src/validation'))
from g2_03_fixture_gate import validate, atomic_json  # rendered checks
from g2_03_corruption_gate import run as corrupt  # rejection checks
from g2_03_release_gate import check  # blocking release gate
from image_quality_limits import POLICY_STATUS  # retained-policy receipt status
from g2_03_identity import identity, require_identity  # cache provenance
from g2_03_evidence import collect  # portable report collection
assert RUN_MODE in ('full', 'test') and os.environ.get('SLURM_JOB_ID')
assert cp.cuda.runtime.getDeviceCount() == EXPECTED_GPUS
OUTPUT.mkdir(parents=True, exist_ok=True)
cp.random.seed(SEED)
pynvml.nvmlInit()
device = cp.cuda.runtime.getDeviceProperties(0)
pci = cp.cuda.runtime.deviceGetPCIBusId(0)
handle = pynvml.nvmlDeviceGetHandleByPciBusId(pci)
uuid = pynvml.nvmlDeviceGetUUID(handle)
rows, stop = [], threading.Event()
phase = 'setup'
def sample():
    while not stop.is_set():
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        disk, network = psutil.disk_io_counters(), psutil.net_io_counters()
        rows.append({'elapsed_s': time.monotonic() - START, 'phase': phase, 'cpu_pct': psutil.cpu_percent(), 'gpu_pct': utilization.gpu, 'gpu_memory_gib': memory.used / 2**30, 'ram_gib': psutil.virtual_memory().used / 2**30, 'disk_gib': (disk.read_bytes + disk.write_bytes) / 2**30, 'network_gib': (network.bytes_recv + network.bytes_sent) / 2**30})
        stop.wait(SAMPLE_S)
thread = threading.Thread(target=sample, daemon=True)
thread.start()
versions = {name: importlib.metadata.version(name) for name in ('cupy-cuda13x', 'numpy', 'Pillow', 'PyYAML', 'jsonschema', 'pandas', 'matplotlib')}
atomic_json(OUTPUT / 'environment.json', {'job_id': os.environ['SLURM_JOB_ID'], 'device_uuid': uuid, 'device_name': device['name'].decode(), 'vram_bytes': device['totalGlobalMem'], 'cuda_runtime': cp.cuda.runtime.runtimeGetVersion(), 'versions': versions, 'mode': RUN_MODE, 'telemetry_scope': 'Shared physical GPU and host counters include co-tenants'})
print(f'job={os.environ["SLURM_JOB_ID"]} device={device["name"]} uuid={uuid} mode={RUN_MODE} fixtures={FIXTURES} audit={AUDIT} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 3. Rendered Fixtures
# ### 3.1 Geometry & Sensor Response
# #### 3.1.1 Physical Checks
# Compare radial and axial depth against analytic intersections, observed checkerboard corners against projected positions, masks against tight boxes, and camera transforms against authored translations. Check exposure response, near clipping and configured synthetic noise independently.

# %%
# Run real rendered fixtures and retain all numerical outcomes.
phase = 'fixtures'
print(f'fixture validation start source={FIXTURES}', flush=True)
fixtures = validate(FIXTURES)
atomic_json(OUTPUT / 'fixtures.json', fixtures)
display(pd.DataFrame(fixtures['metrics']))
display(pd.DataFrame([fixtures['noise']]).drop(columns=['preset', 'bounds']))
print(f'fixture validation complete status={fixtures["status"]} output={OUTPUT / "fixtures.json"}', flush=True)

# %% [markdown]
# ## 4. Corruption Rejection
# ### 4.1 Real Buffer Mutations
# #### 4.1.1 Independent Numerical Rejection
# Mutate copies of real rendered outputs. Reseal numerical corruptions so the validator must detect the numerical defect rather than only a changed hash. Keep missing-file and checksum cases separate.

# %%
# Exercise rejection paths and retain the corrupted inputs beside each receipt.
phase = 'corruptions'
print(f'corruption validation start source={FIXTURES}', flush=True)
corruptions = corrupt(FIXTURES, OUTPUT / 'corruptions')
display(pd.DataFrame(corruptions['cases']))
print(f'corruption validation complete status={corruptions["status"]}', flush=True)

# %% [markdown]
# ## 5. Pilot Integrity & Radiometric Audit
# ### 5.1 Retained Batch Audit
# #### 5.1.1 Every Sample & Frozen Radiometric Strata
# Load completed full-batch CUDA audits. These check each retained artifact against the sealed manifest and each sample against the nominal schema. The distance-stratified radiometric selection was frozen before pixel inspection. Refer to each report's job identity for the actual audit run; this notebook does not claim that cached work ran again.

# %%
# Reuse full audits and display the measured failure census without changing thresholds.
phase = 'batch_reports'
pilots, census, evidence, identities = {}, [], {}, {}
for directory in sorted(AUDIT.glob('pilot_*')):
    path = directory / 'batch_report.json'
    report = json.loads(path.read_text())
    identities[directory.name] = identity(PILOT_ROOT / directory.name)
    require_identity(report, identities[directory.name])
    assert len(report['frames']) == report['expected_frames']
    pilots[directory.name] = report
    print(f'quality policy={report.get("quality_policy_version", "historical_unversioned")} limits={report.get("quality_limits", "see historical policy record")}', flush=True)
    counts = Counter(failure for frame in report['frames'] for failure in frame['failures'])
    census.extend({'pilot': directory.name, 'failure': name, 'frames': count} for name, count in counts.items())
    evidence.update({directory.name + '.' + kind: directory / name for kind, name in [('batch', 'batch_report.json'), ('schema', 'schema_report.json'), ('metrics', 'metrics.csv'), ('audit', 'radiometric_audit.json')]})
    print(f'cache hit path={path} age_s={time.time()-path.stat().st_mtime:.3f} wall_s_saved={report["elapsed_s"]:.3f} job={report["job_id"]} frames={len(report["frames"])} schema={report["schema_status"]} status={report["status"]}', flush=True)
assert set(pilots) == {'pilot_1', 'pilot_2'}
display(pd.DataFrame(census))
print(f'full batch evidence loaded pilots={len(pilots)} mode={RUN_MODE}', flush=True)

# %% [markdown]
# ## 6. Release Verdict
# ### 6.1 Acceptance & Resources
# #### 6.1.1 Blocking Result
# Report a failed gate as a failed gate. Apply the retained pre-v6 V1 criteria without relaxing them. Reject any capture failing an applicable required test; missing or unrun evidence cannot establish acceptance. Defer inspector-lighting correction to the V2 handoff. A correctly rejected V1 pilot does not fail execution of the validation workflow and does not pass dataset acceptance. Nominal B1 schema coverage does not establish unavailable instance segmentation, normals, motion vectors, three-dimensional boxes or operational sensor histories. The Gaussian range model is an engineering proxy, not calibrated instrument evidence. Keep G2-16 receiver acceptance and G2-18 temporal validation separate.

# %%
# Save hashed evidence and a resource plot, then evaluate the release command's verdict.
phase = 'summary'
stop.set()
thread.join()
telemetry = pd.DataFrame(rows)
telemetry.to_csv(OUTPUT / 'telemetry.csv.tmp', index=False)
(OUTPUT / 'telemetry.csv.tmp').replace(OUTPUT / 'telemetry.csv')
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for axis, columns in zip(axes, [('cpu_pct', 'gpu_pct'), ('gpu_memory_gib', 'ram_gib'), ('disk_gib', 'network_gib')]):
    for column in columns:
        values = telemetry[column] - telemetry[column].iloc[0] if column in ('disk_gib', 'network_gib') else telemetry[column]
        axis.plot(telemetry.elapsed_s, values, label=column)
    axis.legend()
axes[-1].set_xlabel('Elapsed seconds; shared-device and host telemetry include co-tenants')
fig.tight_layout()
fig.savefig(OUTPUT / 'compute.png')
plt.show()
atomic_json(OUTPUT / 'compute.sidecar.json', {'source': 'telemetry.csv', 'sha256': hashlib.sha256((OUTPUT / 'telemetry.csv').read_bytes()).hexdigest(), 'columns': list(telemetry.columns)})
evidence.update({'fixtures': OUTPUT / 'fixtures.json', 'corruptions': OUTPUT / 'corruptions/report.json', 'telemetry': OUTPUT / 'telemetry.csv', 'fixture_manifest': FIXTURES / 'manifest.json', 'fixture_preset': FIXTURES / 'preset.json'})
gates = {'fixtures': fixtures['status'], 'corruptions': corruptions['status'], **{name: report['status'] for name, report in pilots.items()}}
summary = {'gates': gates, 'run_mode': RUN_MODE, 'validation_passed': RUN_MODE == 'full' and all(value == 'pass' for value in gates.values()), 'release_accepted': False, 'policy_status': POLICY_STATUS, 'suite_checks_passed': RUN_MODE == 'full' and fixtures['status'] == 'pass' and corruptions['status'] == 'pass', 'pilot_identities': identities, 'job_id': os.environ['SLURM_JOB_ID'], 'elapsed_s': time.monotonic()-START, 'failure_census': census, 'evidence': collect(OUTPUT, evidence)}
atomic_json(OUTPUT / 'summary.json', summary)
accepted = check(OUTPUT)
print(f'release_accepted={accepted} review_status=pending report={OUTPUT / "summary.json"} elapsed_s={time.monotonic()-START:.3f}', flush=True)
