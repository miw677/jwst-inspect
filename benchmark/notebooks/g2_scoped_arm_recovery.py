# %% [markdown]
# # 1. Scoped Arm Recovery
# Assess completed-arm reuse using retained scientific checks and actual monitoring records. Preserve the original scheduler timeout and sampler interruption. This CPU notebook reads metadata and hashes only.
#
# ## Contents
# - [2. Recovery Assessment](#2-recovery-assessment)

# %% [markdown]
# ## 2. Recovery Assessment
# #### 2.1 Complete Arm Before Interruption
# Reverify retained sources and distinguish scope-limited capture reuse from whole-job success.

# %%
# Assess both real arms so incomplete evidence remains refused.
import os  # declared paths
import sys  # personal source imports
from pathlib import Path  # proof destinations
REPO=Path(os.environ['G2_RECOVERY_REPO'])
VALIDATION=Path(os.environ['G2_RECOVERY_VALIDATION'])
OUTPUT=Path(os.environ['G2_RECOVERY_OUTPUT'])
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from scoped_arm_recovery import run  # scoped recovery gate
from handoff import load_json, install  # atomic proof records
if not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Recovery assessment requires scheduled execution')
RECEIPTS=load_json(VALIDATION/'pair/receipt.json')['receipts']
RESULTS={}
for RECEIPT in RECEIPTS:
    ROLE=load_json(RECEIPT)['role']
    RESULTS[ROLE]=run(RECEIPT,OUTPUT/ROLE)
install(OUTPUT/'summary.json',{'job':os.environ['SLURM_JOB_ID'],'accepted':{role:r['scoped_capture_reuse_accepted'] for role,r in RESULTS.items()},'pair_ready':False})
print(f'Recovery assessment complete accepted={ {role:r["scoped_capture_reuse_accepted"] for role,r in RESULTS.items()} } output={OUTPUT}',flush=True)
