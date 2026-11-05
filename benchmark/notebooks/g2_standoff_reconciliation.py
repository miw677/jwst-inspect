# %% [markdown]
# # 1. G2-18 Standoff Reconciliation
# Recompute every retained native safety predicate with an operand-propagated standoff bound. Preserve the original receipt and all unrelated safety checks.
#
# ## Contents
# - [2. Identity](#2-identity)
# - [3. Recomputed Safety](#3-recomputed-safety)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Identity
# #### 2.1 Source & Device
# Use a scheduled CUDA allocation and the original numerical multiplier.

# %%
# Verify the retained source and allocation before replay.
import json  # receipts
import os  # input parameters
from pathlib import Path  # evidence locations
import subprocess  # allocated budget
import sys  # personal source
import time  # elapsed measurement
import torch  # CUDA arithmetic
REPO = Path(os.environ['G2_STATE_REPO'])
ATTEMPT = Path(os.environ['G2_STATE_ATTEMPT'])
OUTPUT = Path(os.environ['G2_STATE_OUTPUT'])
STARTED = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # source identity
from reconciled_native_safety import run  # corrected full audit
assert not OUTPUT.exists() and os.environ['SLURM_JOB_ID'] and torch.cuda.device_count()==1
ORIGINAL = load_json(ATTEMPT/'run/safety/summary.json')
VERIFIED = load_json(ATTEMPT/'run/verification.json')
for NAME,SHA in VERIFIED['source_tree'].items():
    assert digest(REPO/NAME)==SHA,NAME
os.environ['G2_NATIVE_SAFETY_ROUNDOFF_ULPS']=str(ORIGINAL['roundoff_ulps'])
BUDGET = float(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True))
DEVICE = torch.cuda.get_device_properties(0)
print(f'Standoff review job={os.environ["SLURM_JOB_ID"]} device={DEVICE.name} uuid={DEVICE.uuid} budget_mib={BUDGET} original_ulps={ORIGINAL["roundoff_ulps"]}',flush=True)

# %% [markdown]
# ## 3. Recomputed Safety
# #### 3.1 Propagate Operand Errors
# Bound the standoff discrepancy by the verified range discrepancy, conversion of the mission scalar to single precision, and subtraction rounding. Absolute value cannot increase an input discrepancy. Keep the original independent range tolerance; preserve every remaining metric and safety flag.

# %%
# Recompute all native states and compare unchanged result fields.
CORRECTED = run(ATTEMPT/'run/native',OUTPUT/'audit')
assert CORRECTED['native_result_sha256']==ORIGINAL['native_result_sha256']
assert CORRECTED['roundoff_ulps']==ORIGINAL['roundoff_ulps']
assert CORRECTED['all_state_checks_passed'] is True
assert set(CORRECTED['roles'])==set(ORIGINAL['roles'])
for ROLE,ROW in CORRECTED['roles'].items():
    assert {K:V for K,V in ROW.items() if K!='state_consistency_passed'}=={K:V for K,V in ORIGINAL['roles'][ROLE].items() if K!='state_consistency_passed'}
    print(f'Standoff review role={ROLE} steps={ROW["steps"]} original_consistency={ORIGINAL["roles"][ROLE]["state_consistency_passed"]} corrected_consistency={ROW["state_consistency_passed"]} other_fields_unchanged={True}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Numerical Consistency Only
# Preserve full dynamics, continuous safety and calibration as separate unaccepted claims. The corrected report supplements the original failure rather than overwriting it.

# %%
# Bind the correction to its original receipt and measured implementation.
assert torch.cuda.max_memory_reserved()/2**20<BUDGET
assert digest(ATTEMPT/'run/safety/summary.json')==VERIFIED['safety_receipt']['sha256']
RECEIPT = {'schema':'g2_standoff_reconciliation_v1','job':os.environ['SLURM_JOB_ID'],'original_safety_sha256':digest(ATTEMPT/'run/safety/summary.json'),'native_sha256':digest(ATTEMPT/'run/native/result.json'),'corrected_sha256':digest(OUTPUT/'audit/summary.json'),'notebook_source_sha256':digest(REPO/'benchmark/notebooks/g2_standoff_reconciliation.py'),'implementation_sha256':digest(REPO/'benchmark/src/temporal/reconciled_native_safety.py'),'roundoff_sha256':digest(REPO/'benchmark/src/temporal/standoff_roundoff.py'),'all_other_fields_unchanged':True,'decisions':sum(R['steps'] for R in CORRECTED['roles'].values()),'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'budget_mib':BUDGET,'device':DEVICE.name,'uuid':'GPU-'+str(DEVICE.uuid).removeprefix('GPU-'),'torch':torch.__version__,'cuda':torch.version.cuda,'elapsed_s':time.monotonic()-STARTED,'scientific_acceptance':False}
install(OUTPUT/'receipt.json',RECEIPT)
print(f'Standoff reconciliation complete receipt={RECEIPT}',flush=True)
