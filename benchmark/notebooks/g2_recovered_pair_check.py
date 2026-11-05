# %% [markdown]
# # 1. Recovered Pair Check
# Exercise explicit recovery pairing against retained complete and incomplete arms. This CPU stage reads hashes and metadata without decoding images or calculating tensors.
#
# ## Contents
# - [2. Pair Assessment](#2-pair-assessment)

# %% [markdown]
# ## 2. Pair Assessment
# #### 2.1 Retained Scientific Failures
# Preserve rejection when a recovered complete arm has an incomplete counterpart.

# %%
# Revalidate real receipts and record the actual pairing verdict.
import os  # declared evidence paths
import sys  # personal source imports
from pathlib import Path  # retained receipts
REPO=Path(os.environ['G2_PAIR_REPO'])
RECOVERED=Path(os.environ['G2_PAIR_RECOVERED'])
COUNTERPART=Path(os.environ['G2_PAIR_COUNTERPART'])
OUTPUT=Path(os.environ['G2_PAIR_OUTPUT'])
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from recovered_arm_pair import run  # explicit recovery pairing
if not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Pair assessment requires scheduled metadata execution')
RESULT=run(RECOVERED,COUNTERPART,OUTPUT)
print(f'Recovered pair assessment ready={RESULT["pair_ready"]} checks={RESULT["checks"]} output={OUTPUT}',flush=True)
