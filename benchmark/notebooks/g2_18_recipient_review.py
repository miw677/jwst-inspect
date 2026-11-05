# %% [markdown]
# # 1. G2-18 Account-Bound Recipient Review
# Replay the complete portable temporal collection through its unchanged consumer and bind execution to the kernel account and scheduler owner. Preserve all scientific qualifications and require separate successful terminal verification before qualifying independent execution.
#
# ## Contents
# - [2. Inputs & Identity](#2-inputs--identity)
# - [3. Complete Recipient Replay](#3-complete-recipient-replay)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Identity
# ### 2.1 Metadata-Only Allocation
# Stream hashes and serialized temporal windows under a CPU allocation. Decode no image or tensor buffers. Read the actual account from the kernel and require it to match scheduler ownership.

# %%
# Load the prepared immutable configuration and current receiving implementation.
import os  # declared run parameters
from pathlib import Path  # evidence locations
import sys  # source imports
import time  # measured elapsed duration

REPO = Path(os.environ['G2_RECIPIENT_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_RECIPIENT_ATTEMPT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
from g2_18_recipient_review import account, checked_config, reference, replay, write  # unchanged consumer wrapper

if RUN_MODE != 'full':
    raise ValueError('Recipient proof requires the complete full-mode collection')
CONFIG = checked_config(ATTEMPT/'configuration.json')
OWNER = account()
print(f'Recipient inputs job={JOB} account={OWNER["account"]} uid={OWNER["uid"]} attempt={ATTEMPT} classification={CONFIG["classification"]}', flush=True)

# %% [markdown]
# ## 3. Complete Recipient Replay
# ### 3.1 Full Windows & Producer Isolation
# Verify every bundle member and every original window fingerprint in a fresh process. Deny reads under the original producer directories and retain the command, log and recipient receipt. A producer self-check stays explicitly distinct from execution by another account.

# %%
# Run the complete metadata consumer without modifying the frozen bundle or its implementation.
RESULT = replay(ATTEMPT)
print(f'Recipient findings streams={RESULT["streams"]} windows={RESULT["windows"]} different_account={RESULT["different_account"]} elapsed_s={RESULT["elapsed_s"]} peak_rss_kib={RESULT["peak_rss_kib"]}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Execution & Acceptance Boundaries
# Preserve successful replay separately from scientific acceptance, final custody and human review. Run the finalizer after scheduler completion so a failed notebook cannot qualify an independent account.

# %%
# Bind the result while leaving terminal qualification to the completed scheduler check.
SUMMARY = {'job': JOB, 'receiver': OWNER, 'execution': reference(ATTEMPT/'result/execution.json'),
           'streams': RESULT['streams'], 'windows': RESULT['windows'], 'elapsed_s': time.monotonic()-STARTED,
           'terminal_verification_required': True, 'independent_account_qualified': False,
           'task_accepted': False, 'sealed_custody': False}
write(ATTEMPT/'summary.json', SUMMARY)
print(f'Recipient conclusion job={JOB} receiver={OWNER["account"]} windows={SUMMARY["windows"]} elapsed_s={SUMMARY["elapsed_s"]} terminal_verification_required={True} summary={ATTEMPT/"summary.json"}', flush=True)
