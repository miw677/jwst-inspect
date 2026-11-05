# %% [markdown]
# # 1. Radiation Scoring
# Fit a declared empirical threshold on admitted healthy validation windows, then score independent evaluation observations. Execute only after the identical CUDA path has a measured sizing record. Alert scores do not establish observable-time labels.
#
# ## Contents
# - [1.1 Inputs & Scoring](#11-inputs--scoring)
# - [1.2 Retained Results](#12-retained-results)

# %% [markdown]
# ## 1.1 Inputs & Scoring
# #### 1.1.1 Measured Allocation
# Use the pinned native Python inside the scheduled container. Preserve protocol, inputs and implementation hashes across checkpoint reuse.

# %%
# Resolve the supplied full-mode configuration.
import hashlib  # artifact integrity
import json  # retained score receipts
import os  # declared job configuration
import subprocess  # pinned CUDA child
import sys  # local evidence helpers
import tempfile  # separate verification attempts
import time  # measured wall time
from pathlib import Path  # source and evidence paths
REPO = Path(os.environ['G2_RAD_REPO'])
OUTPUT = Path(os.environ['G2_RAD_OUTPUT']).resolve()
ADMISSION = Path(os.environ['G2_RAD_ADMISSION'])
PROTOCOL = Path(os.environ['G2_RAD_PROTOCOL'])
NATIVE_PYTHON = os.environ['G2_RAD_NATIVE_PYTHON']
VERIFICATION_ROOT = Path(os.environ['G2_RAD_VERIFICATION_ROOT']).resolve()
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Full scheduled GPU execution is required')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from flight_acceptance import refusal, write  # allowed output roots and atomic writes
from radiation_runtime import verify_receipt  # complete runtime evidence validation
REASON = refusal(VERIFICATION_ROOT)
if REASON or VERIFICATION_ROOT.is_relative_to(OUTPUT) or OUTPUT.is_relative_to(VERIFICATION_ROOT):
    raise ValueError(REASON or 'Verification artifacts must be separate from scoring output')
VERIFICATION_ROOT.mkdir(parents=True, exist_ok=True)
VERIFICATION = Path(tempfile.mkdtemp(prefix='resume_', dir=VERIFICATION_ROOT))
print(f'Radiation scoring start job={os.environ["SLURM_JOB_ID"]} admission={ADMISSION} protocol={PROTOCOL} output={OUTPUT}', flush=True)

# %%
# Fit calibration first and retain the frozen threshold before evaluation.
COMMAND = [NATIVE_PYTHON, str(REPO/'benchmark/src/experiments/radiation_scores.py'), '--admission', str(ADMISSION), '--protocol', str(PROTOCOL), '--output', str(OUTPUT)]
print(f'Radiation scoring command={COMMAND}', flush=True)
subprocess.run(COMMAND, check=True)
print(f'Radiation scoring child completed elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 1.2 Retained Results
# #### 1.2.1 Resume Comparison
# Preserve the first completed receipt and artifact hashes, then rerun the identical command. Verify unchanged score bytes and checkpoint files, with no recomputed chunks. The first pass may resume an interrupted run; record that distinction instead of claiming a fresh computation.

# %%
# Snapshot completed artifacts before the explicit resume pass.
def snapshot():
    paths = [OUTPUT/'identity.json', OUTPUT/'threshold.json', OUTPUT/'calibration.csv', OUTPUT/'evaluation.csv']
    chunks = sorted((OUTPUT/'chunks').glob('*.json'))
    if not chunks:
        raise ValueError('Resume verification requires retained score chunks')
    return {str(path.relative_to(OUTPUT)): {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns} for path in paths+chunks}
FIRST = json.loads((OUTPUT/'receipt.json').read_bytes())
BEFORE = snapshot()
write(VERIFICATION/'first_receipt.json', (json.dumps(FIRST, sort_keys=True)+'\n').encode())
write(VERIFICATION/'before.json', (json.dumps(BEFORE, sort_keys=True)+'\n').encode())
print(f'Radiation resume start counts={FIRST["checkpoint_counts"]} evidence={VERIFICATION}', flush=True)
subprocess.run(COMMAND, check=True)
print(f'Radiation resume child completed elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# #### 1.2.2 Qualification
# Compare retained bytes and actual cache counters. This establishes completed-checkpoint reuse only after a real GPU execution. It does not establish interruption recovery, mathematical score correctness or event observability.

# %%
# Retain both receipts and fail if resume rewrites checkpoints or recomputes chunks.
SECOND = json.loads((OUTPUT/'receipt.json').read_bytes())
AFTER = snapshot()
write(VERIFICATION/'resumed_receipt.json', (json.dumps(SECOND, sort_keys=True)+'\n').encode())
write(VERIFICATION/'after.json', (json.dumps(AFTER, sort_keys=True)+'\n').encode())
if FIRST['identity'] != SECOND['identity'] or BEFORE.keys() != AFTER.keys():
    raise ValueError('Resume input identity or artifact census changed')
for NAME, META in BEFORE.items():
    if META['sha256'] != AFTER[NAME]['sha256'] or META['bytes'] != AFTER[NAME]['bytes']:
        raise ValueError(f'Resume changed artifact bytes: {NAME}')
    if (NAME.startswith('chunks/') or NAME == 'threshold.json') and META['mtime_ns'] != AFTER[NAME]['mtime_ns']:
        raise ValueError(f'Resume rewrote a frozen artifact: {NAME}')
COUNTS = SECOND['checkpoint_counts']
CHUNKS = sum(name.startswith('chunks/') for name in BEFORE)
if COUNTS['computed_chunks'] != 0 or COUNTS['cache_hits'] != CHUNKS:
    raise ValueError(f'Resume did not reuse all chunks: counts={COUNTS} expected={CHUNKS}')
for RECEIPT in (FIRST, SECOND):
    if RECEIPT['observability_measured'] or RECEIPT['observable_ns'] is not None:
        raise ValueError('Scoring must not invent an observable-time label')
RUNTIME_RECORDS = []
for RECEIPT in (FIRST, SECOND):
    RUNTIME = RECEIPT['runtime']
    verify_receipt(OUTPUT, RUNTIME)
    RUNTIME_RECORDS.append(RUNTIME)
PROOF = {'schema': 'g2_radiation_resume_proof_v1', 'runtime_records': RUNTIME_RECORDS, 'job_id': os.environ['SLURM_JOB_ID'], 'identity': SECOND['identity'], 'first_pass_fresh': FIRST['checkpoint_counts']['cache_hits'] == 0, 'first_counts': FIRST['checkpoint_counts'], 'resumed_counts': COUNTS, 'unchanged_chunks': CHUNKS, 'completed_checkpoint_reuse_verified': True, 'interruption_recovery_verified': False, 'numerical_correctness_verified': False, 'observability_measured': False, 'elapsed_s': time.monotonic()-STARTED}
write(VERIFICATION/'proof.json', (json.dumps(PROOF, sort_keys=True)+'\n').encode())
print(f'Radiation resume proof={json.dumps(PROOF, sort_keys=True)} evidence={VERIFICATION}', flush=True)
