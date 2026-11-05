# %% [markdown]
# # 1. Watcher Error Evidence
# Verify bounded observation failure against a retired scheduler job and normal observation against this scheduled audit. This CPU metadata task reads scheduler records and writes monitoring receipts without running native capture.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Scheduler Verification](#3-scheduler-verification)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Retained Sizing & Real Jobs
# Bind the source and retained timing measurement. Keep all new watcher records separate from prior captures.

# %%
# Resolve declared inputs and record the actual scheduled audit identity.
import hashlib  # source binding
import json  # receipt parsing
import os  # declared inputs
from pathlib import Path  # output locations
import subprocess  # real retired-job accounting
import sys  # implementation loading
import time  # elapsed evidence
REPO = Path(os.environ['G2_WATCH_PROOF_REPO'])
ROOT = Path(os.environ['G2_WATCH_PROOF_ROOT'])
SIZING = Path(os.environ['G2_WATCH_PROOF_SIZING'])
RETIRED = os.environ['G2_WATCH_PROOF_RETIRED_JOB']
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
if RUN_MODE != 'full' or ROOT.joinpath('result').exists():
    raise ValueError('Require scheduled full mode and fresh result directory')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from operating_run_watch import watch, read, write  # production observation loop
OUTPUT = ROOT/'result'
OUTPUT.mkdir()
ACCOUNTING = subprocess.check_output(['sacct','-j',RETIRED,'--parsable2','--format=JobID,State,ExitCode'],text=True)
if not any(line.split('|')[0] == RETIRED for line in ACCOUNTING.splitlines()):
    raise ValueError('Retired job must have real retained accounting')
(OUTPUT/'retired-accounting.csv').write_text(ACCOUNTING)
print(f'Watcher proof job={JOB} retired_job={RETIRED} sizing={SIZING} output={OUTPUT} stage=CPU_metadata_only', flush=True)

# %% [markdown]
# ## 3. Scheduler Verification
# #### 3.1 Normal Observation & Nonretryable Failure
# Observe this live audit once, then query the retired job through the real scheduler. Retain the exact refusal and require the watcher to exit without declaring workload completion. Transient controller outages are not injected or claimed as exercised.

# %%
# Exercise real scheduler paths without cancelling or submitting any workload.
NORMAL = OUTPUT/'normal'
NORMAL.mkdir()
NORMAL_CODE = watch(NORMAL, JOB, SIZING, True)
NORMAL_ROW = read(NORMAL/'watch/status.json')
if NORMAL_CODE or NORMAL_ROW['consecutive_errors'] or NORMAL_ROW['watcher_stopped']:
    raise ValueError('Normal live-job observation failed')
FAILED = OUTPUT/'retired'
FAILED.mkdir()
FAILED_CODE = watch(FAILED, RETIRED, SIZING, False)
FAILED_ROW = read(FAILED/'watch/watcher-stopped.json')
if FAILED_CODE != 1 or FAILED_ROW['terminal'] or FAILED_ROW['execution_verified'] or FAILED_ROW['automatic_termination'] or FAILED_ROW['next_poll_s'] is not None:
    raise ValueError('Stopped watcher incorrectly claimed job completion or continued polling')
if FAILED_ROW['consecutive_errors'] != 1 or FAILED_ROW['watcher_stop_reason'] != 'nonretryable_observation_error' or 'Invalid job id' not in FAILED_ROW['stderr']:
    raise ValueError('Expected the actual retired-job refusal without retries')
SOURCE = REPO/'benchmark/src/experiments/operating_run_watch.py'
RECEIPT = {'schema':'g2_watcher_error_proof_v1','job':JOB,'retired_job':RETIRED,'normal_returncode':NORMAL_CODE,'retired_returncode':FAILED_CODE,'normal_observation_passed':True,'retired_refusal_passed':True,'transient_outage_exercised':False,'automatic_submission':False,'automatic_cancellation':False,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'elapsed_s':time.monotonic()-STARTED}
write(OUTPUT/'receipt.json', RECEIPT)
print(f'Watcher proof completed receipt={OUTPUT/"receipt.json"} findings={RECEIPT}', flush=True)
