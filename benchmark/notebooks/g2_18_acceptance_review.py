# %% [markdown]
# # 1. G2-16 & G2-18 Acceptance Evidence
# Recheck retained specification and temporal-pilot evidence against the task cards. Preserve historical producer identities, unmeasured observable times and incomplete delivery separately from a fresh recipient replay.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Evidence & Recipient Replay](#3-evidence--recipient-replay)
# - [4. Findings & Conclusion](#4-findings--conclusion)

# %% [markdown]
# ## 2. Inputs & Allocation
# ### 2.1 Source-Bound Metadata Audit
# Use a CPU Slurm allocation for streamed hashes, JSON metadata and serialized-window comparisons. Decode no images, run no model and recompute no numerical sensor or dynamics residuals.

# %%
# Resolve the prepared task evidence and require scheduled full-mode execution.
import json  # prepared metadata
import os  # scheduled execution parameters
from pathlib import Path  # input and output paths
import sys  # source imports
import time  # measured proof duration

REPO = Path(os.environ['G2_ACCEPTANCE_REPO']).resolve()
CONFIG = Path(os.environ['G2_ACCEPTANCE_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_ACCEPTANCE_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
from g2_18_acceptance_review import audit, digest, write  # actual retained evidence checks

if RUN_MODE != 'full':
    raise ValueError('Acceptance evidence requires the complete retained window census')
print(f'Task evidence job={JOB} repo={REPO} config={CONFIG} output={OUTPUT} mode={RUN_MODE}', flush=True)

# %% [markdown]
# ## 3. Evidence & Recipient Replay
# ### 3.1 Sealed Specification & Conditional Temporal Pilot
# Verify custody manifests and notebook proof before replaying the unchanged current consumer in a new process. Deny original producer reads and compare every returned window with the retained fingerprints. Preserve producer source changes as historical provenance rather than claiming a new native run.

# %%
# Verify every selected artifact and execute the actual portable recipient.
RESULT = audit(CONFIG, OUTPUT)
print((OUTPUT/'acceptance.csv').read_text(), flush=True)
print(f'Recipient verified={RESULT["checks"]["g2_18_current_consumer_replay"]} episodes={RESULT["episodes"]} windows={RESULT["windows"]} receipt={OUTPUT/"receipt.json"}', flush=True)

# %% [markdown]
# ## 4. Findings & Conclusion
# ### 4.1 Verified Criteria & Explicit Gaps
# Read the receipt and acceptance CSV together. Unknown observable times remain unmeasured, not negative detections. This producing account's new process is not an independent person's execution. Existing G2-16 custody does not seal the G2-18 proof or confer merge approval. Full mission, physical calibration and controller safety remain separate claims.

# %%
# Retain runtime findings without upgrading the source receipts or task acceptance.
SUMMARY = {'schema': 'g2_task_acceptance_notebook_v1', 'job': JOB, 'run_mode': RUN_MODE,
           'config_sha256': digest(CONFIG), 'receipt_sha256': digest(OUTPUT/'receipt.json'),
           'checks': RESULT['checks'], 'pending': RESULT['pending'], 'task_accepted': False,
           'elapsed_s': time.monotonic()-STARTED, 'phases': RESULT['phases']}
write(OUTPUT.parent/'summary.json', SUMMARY)
print(f'Acceptance evidence elapsed_s={SUMMARY["elapsed_s"]} phases={SUMMARY["phases"]} checks={SUMMARY["checks"]} pending={SUMMARY["pending"]} summary={OUTPUT.parent/"summary.json"}', flush=True)
