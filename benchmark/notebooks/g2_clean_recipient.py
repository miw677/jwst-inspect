# %% [markdown]
# # 1. G2-18 Clean Recipient Compatibility
# Verify the complete portable collection from a committed consumer export in isolated Python. Apply D-112 to permit the delivery owner to perform objective compatibility checks while preserving separate review, scientific and custody claims.
#
# ## Contents
# - [2. Prepared Inputs](#2-prepared-inputs)
# - [3. Isolated Consumer](#3-isolated-consumer)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Prepared Inputs
# ### 2.1 Source & Environment
# Bind committed consumer files, pinned package versions, original window fingerprints and actual scheduler ownership. Classify this run as CPU metadata, file hashes and serialized-window verification without image decoding or array computation.

# %%
# Read the immutable preparation and verify the recorded source and dependency versions.
import os  # scheduled parameters
from pathlib import Path  # retained paths
import sys  # parent proof imports
import time  # elapsed duration

REPO = Path(os.environ['G2_CLEAN_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_CLEAN_ATTEMPT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
from g2_clean_recipient import configuration, reference, replay, write  # complete compatibility proof

if RUN_MODE != 'full':
    raise ValueError('Clean recipient compatibility requires the full retained collection')
CONFIG = configuration(ATTEMPT)
print(f'Clean inputs job={JOB} commit={CONFIG["commit"]} account={CONFIG["prepared_by"]["account"]} source_export={CONFIG["source_export"]} classification={CONFIG["classification"]}', flush=True)

# %% [markdown]
# ## 3. Isolated Consumer
# ### 3.1 Complete Window Replay
# Start isolated Python from an empty working directory, exclude inherited Python search paths and user-site packages, and deny original producer data and source reads. Compare every serialized window with its frozen fingerprint and record actual imported module locations.

# %%
# Execute the unchanged consumer from its clean Git source export.
RESULT = replay(ATTEMPT)
print(f'Clean replay windows={RESULT["windows"]} streams={RESULT["streams"]} elapsed_s={RESULT["elapsed_s"]} different_account={RESULT["different_account"]}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Technical Qualification
# Preserve actual account identity without requiring another person under D-112. Finalize after successful scheduler completion to qualify the executed notebook and its isolated consumer record. Keep scientific acceptance and sealed delivery separate.

# %%
# Bind the completed replay while leaving terminal verification to a separate receipt.
SUMMARY = {'schema': 'g2_clean_recipient_notebook_v1', 'job': JOB,
           'execution': reference(ATTEMPT/'result/execution.json'), 'windows': RESULT['windows'],
           'streams': RESULT['streams'], 'elapsed_s': time.monotonic()-STARTED,
           'terminal_verification_required': True, 'task_accepted': False, 'sealed_custody': False}
write(ATTEMPT/'summary.json', SUMMARY)
print(f'Clean conclusion job={JOB} windows={SUMMARY["windows"]} elapsed_s={SUMMARY["elapsed_s"]} terminal_verification_required={True} summary={ATTEMPT/"summary.json"}', flush=True)
