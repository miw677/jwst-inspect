# %% [markdown]
# # 1. Independent Arm Metadata
# Verify original hashes, causal journal replay, inference guard and driver records while CUDA validation waits for a grant. This CPU stage does not decode images or compute arrays; controls and sampled-state checks remain explicitly pending.
#
# ## Contents
# - [2. Metadata & Pairing](#2-metadata--pairing)

# %% [markdown]
# ## 2. Metadata & Pairing
# #### 2.1 Retain Failures & Pending Checks
# Reject incomplete or incompatible pairs without changing original capture evidence.

# %%
# Execute the metadata subset and require explicit pending GPU gates.
import os  # declared input paths
import sys  # source imports
from pathlib import Path  # retained artifacts
REPO=Path(os.environ['G2_ARM_VALIDATION_REPO'])
ATTEMPT=Path(os.environ['G2_ARM_VALIDATION_ATTEMPT'])
INVENTORY=Path(os.environ['G2_ARM_VALIDATION_INVENTORY'])
OUTPUT=Path(os.environ['G2_ARM_VALIDATION_OUTPUT'])
import hashlib  # immutable queued source
SOURCE_MANIFEST=Path(os.environ['G2_ARM_VALIDATION_SOURCE_MANIFEST'])
import json  # queued source identity
for SOURCE_PATH,CHECKSUM in json.loads(SOURCE_MANIFEST.read_text()).items():
    if hashlib.sha256(Path(SOURCE_PATH).read_bytes()).hexdigest()!=CHECKSUM:
        raise ValueError(f'Queued validation source changed: {SOURCE_PATH}')
if not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Metadata verification requires scheduled execution')
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from independent_arm_validation import run as validate_arm  # metadata validation subset
from independent_arm_pair import run as pair_arms  # fail-closed pairing
from handoff import load_json  # original protocol
OUTPUT.mkdir(parents=True,exist_ok=False)
ROLES=list(load_json(ATTEMPT/'run/native/admission.json')['protocol']['arms'])
for ROLE in ROLES:
    RESULT=validate_arm(ATTEMPT,ROLE,INVENTORY,OUTPUT/ROLE,gpu=False)
    print(f'Metadata role={ROLE} checks={RESULT["checks"]} pending={RESULT["pending_checks"]}',flush=True)
PAIR=pair_arms([OUTPUT/role/'receipt.json' for role in ROLES],OUTPUT/'pair')
if PAIR['pair_ready']:
    raise ValueError('Metadata-only validation cannot grant pair acceptance')
print(f'Metadata verification complete pair_ready={PAIR["pair_ready"]} output={OUTPUT}',flush=True)
