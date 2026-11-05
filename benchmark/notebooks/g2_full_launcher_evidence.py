# %% [markdown]
# # 1. Full Flight Launcher Evidence
# Verify preparation from retained native runs without submitting another flight. This CPU-only stage parses receipts, hashes files and polls scheduler metadata; it performs no image or tensor computation.
#
# ## Contents
# - [1.1 Inputs & Preparation](#11-inputs--preparation)
# - [1.2 Refusal & Proof](#12-refusal--proof)

# %% [markdown]
# ## 1.1 Inputs & Preparation
# #### 1.1.1 Runtime Binding
# Read the measured onset and memory evidence. Start the CLI with the system Python to exercise its switch to the interpreter recorded by the successful notebook.

# %%
# Resolve actual retained inputs and scheduled proof paths.
import json  # receipt serialization
import os  # supplied inputs
import subprocess  # real CLI and scheduler
import sys  # launcher import
import time  # measured elapsed time
from pathlib import Path  # artifact paths
REPO = Path(os.environ['G2_LAUNCH_PROOF_REPO'])
ROOT = Path(os.environ['G2_LAUNCH_PROOF_ROOT'])
COHORT = Path(os.environ['G2_LAUNCH_PROOF_COHORT'])
ONSET = Path(os.environ['G2_LAUNCH_PROOF_ONSET'])
MEMORY = Path(os.environ['G2_LAUNCH_PROOF_MEMORY'])
ACTIVE = Path(os.environ['G2_LAUNCH_PROOF_ACTIVE'])
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Full scheduled receipt proof is required')
LAUNCHER = REPO/'benchmark/src/experiments/full_flight_launch.py'
sys.path.insert(0, str(LAUNCHER.parent))
from full_flight_launch import check_submission, digest, load, write, matching_case  # exact implementation
print(f'Launcher proof job={os.environ["SLURM_JOB_ID"]} inputs={COHORT} output={ROOT} stage=CPU_metadata_only', flush=True)

# %%
# Prepare a fresh flight through the actual CLI without submitting it.
COMMAND = ['/usr/bin/python3', '-B', str(LAUNCHER), 'prepare', '--onset', str(ONSET), '--memory-probe', str(MEMORY), '--prior-sizing', str(MEMORY/'sizing.json'), '--cohort', str(COHORT), '--output-parent', str(COHORT/load(ONSET/'enrollment/enrollment.json')['controls']['case'])]
print(f'Preparation start command={COMMAND}', flush=True)
RESULT = subprocess.run(COMMAND, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(ROOT/'prepare.log').write_text(RESULT.stdout)
print(f'{RESULT.stdout}', flush=True)
if RESULT.returncode:
    raise RuntimeError(f'Preparation failed: {ROOT/"prepare.log"}')
ATTEMPTS = [Path(line.split('attempt=', 1)[1].split(' submitted=', 1)[0]) for line in RESULT.stdout.splitlines() if line.startswith('Prepared full-flight attempt=')]
if len(ATTEMPTS) != 1:
    raise ValueError('Expected exactly one independently prepared attempt')
ATTEMPT = ATTEMPTS[0]
SPEC = check_submission(ATTEMPT)
REPEATED = check_submission(ATTEMPT)
if SPEC != REPEATED:
    raise ValueError('Repeated validation changed the prepared submission')
if (ATTEMPT/'job_id.txt').exists() or (ATTEMPT/'run/native').exists():
    raise ValueError('Preparation must not execute the simulator')
print(f'Prepared submission verified attempt={ATTEMPT} submitted=False', flush=True)

# %% [markdown]
# ## 1.2 Refusal & Proof
# #### 1.2.1 Existing Job Protection
# Use the actual submitted flight to verify duplicate refusal. Keep submission and first-progress monitoring unvalidated until a later authorized flight uses this launcher.

# %%
# Check the real active attempt is refused and retain the source-bound result.
try:
    check_submission(ACTIVE)
except ValueError as ERROR:
    if 'Submission already recorded' not in str(ERROR):
        raise
    REFUSAL = str(ERROR)
else:
    raise ValueError('Existing submitted flight was not refused')
ACCOUNTING = subprocess.check_output(['sacct', '-j', (ACTIVE/'job_id.txt').read_text().strip(), '--parsable2', '--format=JobID,State%40,ExitCode,Elapsed'], text=True)
(ROOT/'native-accounting.txt').write_text(ACCOUNTING)
CASE_ADMISSIONS = {}
CROSS_CASE_REFUSALS = {}
for CASE in load(COHORT/'plan.json')['cases']:
    CASE_ADMISSIONS[CASE] = matching_case(COHORT, CASE, COHORT/CASE, COHORT/CASE)['factors']
    if CASE != load(ONSET/'enrollment/enrollment.json')['controls']['case']:
        try:
            matching_case(COHORT, CASE, ONSET, MEMORY)
        except ValueError as ERROR:
            if 'another factorial case' not in str(ERROR):
                raise
            CROSS_CASE_REFUSALS[CASE] = str(ERROR)
        else:
            raise ValueError('Combined measurements were accepted for another case')
print(f'Enrollment case support={CASE_ADMISSIONS} wrong_case_refusals={CROSS_CASE_REFUSALS}', flush=True)
PROOF = {'case_enrollment_admissions': CASE_ADMISSIONS, 'cross_case_measurement_refusals': CROSS_CASE_REFUSALS, 'schema': 'g2_full_launcher_proof_v1', 'job_id': os.environ['SLURM_JOB_ID'], 'implementation_sha256': digest(LAUNCHER), 'prepared_attempt': str(ATTEMPT), 'command': COMMAND, 'prepare_log_sha256': digest(ROOT/'prepare.log'), 'interpreter_switch_observed': 'Relaunch preparation interpreter=' in RESULT.stdout, 'duplicate_refusal': REFUSAL, 'native_submitted': False, 'submit_path_validated': False, 'scientific_acceptance': False, 'elapsed_s': time.monotonic()-STARTED}
if not PROOF['interpreter_switch_observed']:
    raise ValueError('Interpreter correction was not exercised')
write(ROOT/'proof.json', PROOF)
print(f'Launcher proof complete proof={ROOT/"proof.json"} elapsed_s={PROOF["elapsed_s"]} duplicate_refusal={REFUSAL}', flush=True)
