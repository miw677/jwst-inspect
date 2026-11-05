# %% [markdown]
# # 1. Observability Admission Evidence
# Verify calibration eligibility against actual retained observation exports before any threshold is fitted. This CPU-only stage reads JSON metadata and file hashes; it performs no image, tensor or detector computation.
#
# ## Contents
# - [1.1 Inputs & Assessment](#11-inputs--assessment)
# - [1.2 Refusal Evidence](#12-refusal-evidence)

# %% [markdown]
# ## 1.1 Inputs & Assessment
# #### 1.1.1 Completed Export
# Use the real combined-condition onset export. Its intervention and incomplete horizon must prevent it from being accepted as healthy calibration data.

# %%
# Resolve scheduled receipt-only proof inputs.
import json  # retained reports
import os  # supplied paths
import subprocess  # independent lock contender
import sys  # independent source imports
import time  # elapsed time
from pathlib import Path  # artifact paths
REPO = Path(os.environ['G2_OBSERVABILITY_REPO'])
OUTPUT = Path(os.environ['G2_OBSERVABILITY_OUTPUT'])
EXPORT = Path(os.environ['G2_OBSERVABILITY_EXPORT'])
CHANNEL = os.environ['G2_OBSERVABILITY_CHANNEL']
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Full scheduled metadata proof is required')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from observability_admission import assess, inspect_export, sha, write, read_bound  # exact eligibility implementation
from radiation_scores import checked_admission, output_lock, validate_window  # pre-CUDA refusal
print(f'Observability admission proof job={os.environ["SLURM_JOB_ID"]} source={EXPORT} output={OUTPUT}', flush=True)

# %%
# Exercise real intervention and shared-family refusals for both modalities.
REPORTS = {}
for MODALITY in ('radiation', 'damage'):
    INPUT = inspect_export(EXPORT, MODALITY)
    if INPUT['healthy_for_modality']:
        raise ValueError('The combined native intervention cannot be a healthy calibration input')
    REPORTS[MODALITY] = assess([EXPORT], [EXPORT], MODALITY, OUTPUT/MODALITY)
    REPORTS[MODALITY+'_missing'] = assess([], [EXPORT], MODALITY, OUTPUT/(MODALITY+'_missing'))
print(f'Admission reports retained count={len(REPORTS)} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.2 Refusal Evidence
# #### 1.2.1 No Invented Threshold
# Confirm duplicate exports, shared ancestry, positive calibration and incomplete horizons remain explicit refusals. A missing healthy export never creates a threshold or observable-time label.

# %%
# Verify retained reasons without inventing a successful calibration dataset.
for NAME, REPORT in REPORTS.items():
    if REPORT['integrity_errors'] or REPORT['input_admitted'] or REPORT['threshold_frozen'] or REPORT['observability_measured'] or REPORT['observable_ns'] is not None:
        raise ValueError('Actual export must remain intact but ineligible for calibration')
    if NAME.endswith('_missing'):
        if 'Completed healthy calibration observations are absent' not in REPORT['reasons']:
            raise ValueError('Missing calibration was not reported')
    else:
        for REASON in ('Calibration contains the intervention being detected', 'Calibration and evaluation share a causal family or cohort', 'Calibration and evaluation share causal ancestry', 'calibration: full_flight_verified'):
            if REASON not in REPORT['reasons']:
                raise ValueError(f'Missing required refusal: {REASON}')
for NAME in ('radiation', 'radiation_missing'):
    try:
        checked_admission(OUTPUT/NAME/'report.json')
    except ValueError as ERROR:
        if 'ineligible' not in str(ERROR):
            raise
    else:
        raise ValueError('Radiation scorer admitted ineligible real input')
LOCK_OUTPUT = OUTPUT/'writer_check'
LOCK_COMMAND = [sys.executable, '-B', '-c', "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from radiation_scores import output_lock; exec('with output_lock(Path(sys.argv[2])): pass')", str(REPO/'benchmark/src/experiments'), str(LOCK_OUTPUT)]
with output_lock(LOCK_OUTPUT):
    CONTENDER = subprocess.run(LOCK_COMMAND, text=True, capture_output=True)
    if CONTENDER.returncode == 0 or 'already has an active writer' not in CONTENDER.stderr:
        raise ValueError('Concurrent scorer writer was not refused')
RELEASED = subprocess.run(LOCK_COMMAND, text=True, capture_output=True)
if RELEASED.returncode:
    raise ValueError(f'Scorer lock was not released: {RELEASED.stderr}')
print(f'Scorer writer contention refused={CONTENDER.returncode != 0} released={RELEASED.returncode == 0}', flush=True)
RECEIPT = json.loads((EXPORT/'receipt.json').read_bytes())
WINDOW_COUNTS = {}
for ROLE, REF in RECEIPT['roles'].items():
    WINDOWS = [json.loads(line) for line in read_bound(EXPORT, REF['path'], REF['sha256']).decode().splitlines()]
    for WINDOW in WINDOWS:
        validate_window(WINDOW, CHANNEL)
    WINDOW_COUNTS[ROLE] = len(WINDOWS)
print(f'Radiation metadata validated channel={CHANNEL} windows={WINDOW_COUNTS}', flush=True)
SIGNAL_PATH = OUTPUT/'termination.json'
SIGNAL_CODE = "import json, os, signal, sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\nfrom radiation_runtime import termination_guard\nwith termination_guard():\n    try:\n        os.kill(os.getpid(), signal.SIGTERM)\n    finally:\n        Path(sys.argv[2]).write_text(json.dumps({'cleanup_reached': True, 'signal': int(signal.SIGTERM)}))\n"
TERMINATED = subprocess.run([sys.executable, '-B', '-c', SIGNAL_CODE, str(REPO/'benchmark/src/experiments'), str(SIGNAL_PATH)], text=True, capture_output=True)
if TERMINATED.returncode == 0 or not json.loads(SIGNAL_PATH.read_bytes())['cleanup_reached'] or 'received signal' not in TERMINATED.stderr:
    raise ValueError('Real termination signal did not unwind through cleanup')
print(f'Termination guard cleanup reached exit_status={TERMINATED.returncode} evidence={SIGNAL_PATH}', flush=True)
PROOF = {'termination_cleanup_verified': True, 'gpu_cleanup_verified': False, 'termination_sha256': sha(SIGNAL_PATH.read_bytes()), 'runtime_sha256': sha((REPO/'benchmark/src/experiments/radiation_runtime.py').read_bytes()), 'validated_window_counts': WINDOW_COUNTS, 'channel': CHANNEL, 'checkpoint_recovery_verified': False, 'concurrent_writer_refused': CONTENDER.returncode != 0, 'writer_lock_released': RELEASED.returncode == 0, 'scorer_sha256': sha((REPO/'benchmark/src/experiments/radiation_scores.py').read_bytes()), 'gpu_scoring_verified': False, 'schema': 'g2_observability_admission_proof_v1', 'job_id': os.environ['SLURM_JOB_ID'], 'implementation_sha256': sha((REPO/'benchmark/src/experiments/observability_admission.py').read_bytes()), 'source_receipt_sha256': sha((EXPORT/'receipt.json').read_bytes()), 'reports': {name: sha((OUTPUT/name/'report.json').read_bytes()) for name in REPORTS}, 'elapsed_s': time.monotonic()-STARTED, 'positive_admission_validated': False, 'threshold_frozen': False, 'observability_measured': False}
write(OUTPUT/'proof.json', (json.dumps(PROOF, sort_keys=True)+'\n').encode())
print(f'Observability refusal proof complete reports={len(REPORTS)} elapsed_s={PROOF["elapsed_s"]} proof={OUTPUT/"proof.json"}', flush=True)
