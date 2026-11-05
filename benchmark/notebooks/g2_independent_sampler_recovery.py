# %% [markdown]
# # 1. Independent Sampler Recovery
# Recover final metadata verification after an equivalent numeric environment spelling caused a notebook refusal. Preserve the failed original notebook, all retained captures and the original scientific verdict. Do not repeat rendering or claim trajectory acceptance.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Retained Verification](#3-retained-verification)
# - [4. Findings & Integrity](#4-findings--integrity)

# %% [markdown]
# ## 2. Inputs & Allocation
# #### 2.1 Separate Recovery Identity
# Require a scheduled CPU allocation for file hashing and scalar JSON contract checks. Read no image buffers, tensors, meshes or scientific arrays; bind the already completed scientific reductions through their retained hashes.

# %%
# Resolve the retained capture and the separate scheduled recovery.
import os  # explicit recovery parameters
import sys  # frozen module paths
import time  # recovery elapsed time
import resource  # process CPU and memory accounting
from pathlib import Path  # retained evidence locations
from IPython.display import display  # scalar verification results
REPO = Path(os.environ['G2_INDEPENDENT_RECOVERY_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_INDEPENDENT_RECOVERY_ATTEMPT']).resolve()
OUTPUT = Path(os.environ['G2_INDEPENDENT_RECOVERY_OUTPUT']).resolve()
RECOVERY_ROOT = Path(os.environ['G2_INDEPENDENT_RECOVERY_ROOT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
START = time.monotonic()
USAGE_START = resource.getrusage(resource.RUSAGE_SELF)
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from recover_independent_sampler import run  # source-preserving metadata recovery
from handoff import install, digest  # bound compute accounting
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Independent sampler recovery requires a scheduled full notebook run')
print(f'Independent sampler recovery start job={os.environ["SLURM_JOB_ID"]} original_attempt={ATTEMPT} output={OUTPUT} stage=metadata_and_file_hashing allocation={os.environ.get("SLURM_JOB_PARTITION")} repeated_captures={False}', flush=True)

# %% [markdown]
# ## 3. Retained Verification
# #### 3.1 Numeric Equivalence & Native Evidence
# Verify the original terminal failure, executed notebook prefix and equivalent declared controls. Recheck real process suspension, independent queries, raw monitoring records and the complete accepted measurement inventory.

# %%
# Recover the final scalar contract checks using retained native evidence.
RECEIPT = run(ATTEMPT, OUTPUT, RECOVERY_ROOT)
display({'checks': RECEIPT['checks'], 'numeric_formatting': RECEIPT['numeric_formatting'], 'original_job': RECEIPT['original_job'], 'recovery_job': RECEIPT['recovery_job']})
print(f'Independent sampler recovery verified passed={RECEIPT["passed"]} receipt={OUTPUT/"receipt.json"} verification={OUTPUT/"verification.json"}', flush=True)

# %% [markdown]
# ## 4. Findings & Integrity
# #### 4.1 Retained Failure & Recovery Scope
# Keep the original failed notebook unchanged. Treat the recovered metadata checks as separate evidence and leave the fault test, fresh sizing and full trajectory acceptance to their own scheduled verification.

# %%
# Retain measured recovery resource use and name the unchanged original outcome.
USAGE_END = resource.getrusage(resource.RUSAGE_SELF)
COMPUTE = {'schema': 'g2_metadata_recovery_compute_v1', 'job': os.environ['SLURM_JOB_ID'], 'elapsed_s': time.monotonic()-START,
           'user_cpu_s': USAGE_END.ru_utime-USAGE_START.ru_utime, 'system_cpu_s': USAGE_END.ru_stime-USAGE_START.ru_stime,
           'peak_rss_kib': USAGE_END.ru_maxrss, 'input_blocks': USAGE_END.ru_inblock-USAGE_START.ru_inblock,
           'output_blocks': USAGE_END.ru_oublock-USAGE_START.ru_oublock, 'receipt_sha256': digest(OUTPUT/'receipt.json'),
           'scope': 'File hashes and scalar metadata only; no image decoding, scientific reductions or GPU computation.'}
install(OUTPUT/'compute.json', COMPUTE)
display(COMPUTE)
assert RECEIPT['passed'] and not RECEIPT['original_job_success'] and not RECEIPT['repeated_captures']
print(f'Independent sampler recovery complete original_job={RECEIPT["original_job"]} original_state=FAILED recovery_job={RECEIPT["recovery_job"]} elapsed_s={COMPUTE["elapsed_s"]} checkpoint={OUTPUT/"receipt.json"} full_mission_accepted={RECEIPT["full_mission_accepted"]}', flush=True)
