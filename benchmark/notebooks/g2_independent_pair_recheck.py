# %% [markdown]
# # 1. Independent Pair Recheck
# Recheck retained validation receipts without repeating captures or CUDA reductions. This scheduled CPU stage reads only metadata and hashes.
#
# ## Contents
# - [2. Inputs & Source](#2-inputs--source)
# - [3. Protection & Pairing](#3-protection--pairing)

# %% [markdown]
# ## 2. Inputs & Source
# #### 2.1 Retained Validation
# Bind the pairing implementation and independently produced arm receipts before verification.

# %%
# Resolve real validation receipts and verify the queued pairing implementation.
import os  # declared parameters
import sys  # source imports
import json  # retained records
import hashlib  # source identity
from pathlib import Path  # evidence paths
REPO=Path(os.environ['G2_PAIR_REPO'])
VALIDATION=Path(os.environ['G2_PAIR_VALIDATION'])
OUTPUT=Path(os.environ['G2_PAIR_OUTPUT'])
SOURCE_SHA=os.environ['G2_PAIR_SOURCE_SHA']
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
import independent_arm_pair  # production pairing gate
if not os.environ.get('SLURM_JOB_ID') or hashlib.sha256(Path(independent_arm_pair.__file__).read_bytes()).hexdigest()!=SOURCE_SHA:
    raise ValueError('Pair recheck requires scheduled execution with unchanged source')
RECEIPTS=[Path(p) for p in json.loads((VALIDATION/'pair/receipt.json').read_text())['receipts']]
NATIVE=Path(json.loads(RECEIPTS[0].read_text())['native'])
FORBIDDEN=NATIVE/OUTPUT.name
if FORBIDDEN.exists():
    raise ValueError('Protection probe requires an absent destination')
OUTPUT.mkdir(parents=True,exist_ok=False)
print(f'Pair recheck job={os.environ["SLURM_JOB_ID"]} receipts={RECEIPTS} source_sha={SOURCE_SHA} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Protection & Pairing
# #### 3.1 Retained Output Protection
# Exercise the output refusal against the actual retained run, then revalidate the pair in a separate output directory.

# %%
# Prove refusal leaves retained bytes untouched and preserve scientific failures.
try:
    independent_arm_pair.run(RECEIPTS,FORBIDDEN)
except ValueError as ERROR:
    REFUSAL=str(ERROR)
    if REFUSAL!='Pairing cannot modify retained native evidence':
        raise
else:
    raise RuntimeError('Retained output protection did not refuse')
if FORBIDDEN.exists():
    raise RuntimeError('Refused pairing created a retained directory')
RESULT=independent_arm_pair.run(RECEIPTS,OUTPUT/'pair')
independent_arm_pair.install(OUTPUT/'protection.json',{'refusal':REFUSAL,'retained_destination_absent':not FORBIDDEN.exists(),'source_sha256':SOURCE_SHA,'job':os.environ['SLURM_JOB_ID']})
print(f'Pair recheck finished protection={REFUSAL} pair_ready={RESULT["pair_ready"]} checks={RESULT["checks"]}',flush=True)
