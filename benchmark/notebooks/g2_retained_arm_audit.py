# %% [markdown]
# # 1. Retained Arm Reuse Audit
# Inventory the surviving native files without changing captures or historical scheduler outcomes. This CPU stage only hashes files and reads small receipts; it does not decode images or compute tensor metrics.
#
# ## Contents
# - [2. Inventory & Completion](#2-inventory--completion)

# %% [markdown]
# ## 2. Inventory & Completion
# #### 2.1 Preserve Interrupted Evidence
# Keep capture completion distinct from mission success and scientific reuse acceptance.

# %%
# Bind the full retained tree and inspect each arm's completion records.
import os  # explicit audit inputs
import sys  # personal source imports
from pathlib import Path  # retained artifacts
REPO = Path(os.environ['G2_ARM_AUDIT_REPO'])
NATIVE = Path(os.environ['G2_ARM_AUDIT_NATIVE'])
OUTPUT = Path(os.environ['G2_ARM_AUDIT_OUTPUT'])
if not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Retained inventory requires scheduled execution')
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from retained_arm_audit import run  # read-only native inventory
REPORT = run(NATIVE,OUTPUT)
print(f'Retained inventory complete receipt={OUTPUT/"receipt.json"} paired_acceptance={REPORT["paired_acceptance"]}',flush=True)
