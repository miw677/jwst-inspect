# %% [markdown]
# # 1. Complete Arm Validation
# Validate a completed separate capture under a GPU grant and assess pairing with explicitly recovered evidence. Preserve original interruption and mission failures.
#
# ## Contents
# - [2. Inputs & Inventory](#2-inputs--inventory)
# - [3. Scientific Validation & Pairing](#3-scientific-validation--pairing)

# %% [markdown]
# ## 2. Inputs & Inventory
# #### 2.1 Terminal Capture & Allocation
# Inventory only a terminal native run and require the measured device identity before CUDA work.

# %%
# Bind the terminal native bytes and record the allocated verification device.
import os  # declared paths
import sys  # personal imports
import subprocess  # allocation identity
from pathlib import Path  # evidence paths
import torch  # native state reductions
REPO=Path(os.environ['G2_COMPLETE_REPO'])
ATTEMPT=Path(os.environ['G2_COMPLETE_ATTEMPT'])
RECOVERED=Path(os.environ['G2_COMPLETE_RECOVERED'])
OUTPUT=Path(os.environ['G2_COMPLETE_OUTPUT'])
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from retained_arm_audit import run as inventory  # immutable surviving bytes
from independent_arm_validation import run as validate  # CUDA science and original activity
from recovered_arm_pair import run as pair  # explicit recovery pairing
from handoff import load_json, install  # atomic records
from native_projection_telemetry import NativeTelemetry  # verification telemetry
if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
    raise ValueError('Complete arm verification requires scheduled CUDA execution')
UUID=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
BUDGET=int(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True).strip())
if UUID!=load_json(ATTEMPT/'run/native/started.json')['gpu_uuid']:
    raise ValueError('Verification GPU identity differs from capture')
OUTPUT.mkdir(parents=True,exist_ok=False)
install(OUTPUT/'allocation.json',{'job':os.environ['SLURM_JOB_ID'],'uuid':UUID,'budget_mib':BUDGET,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda})
INVENTORY=inventory(ATTEMPT/'run/native',OUTPUT/'inventory')
ROLE=load_json(ATTEMPT/'run/native/arm-result.json')['role']
print(f'Complete arm inventory ready role={ROLE} files={INVENTORY["files"]} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Scientific Validation & Pairing
# #### 3.1 Independent Gates
# Require complete science and sampler cleanup for the new arm. Reverify scoped recovery and exact source compatibility without overwriting either original capture.

# %%
# Retain all verification failures and the explicit paired-data verdict.
with NativeTelemetry(UUID,OUTPUT/'gpu-samples.jsonl',BUDGET) as MONITOR:
    VALIDATED=validate(ATTEMPT,ROLE,OUTPUT/'inventory',OUTPUT/ROLE)
    PAIRED=pair(RECOVERED,OUTPUT/ROLE/'receipt.json',OUTPUT/'pair')
    MONITOR.check_budget()
install(OUTPUT/'summary.json',{'job':os.environ['SLURM_JOB_ID'],'checks':VALIDATED['checks'],'pair_ready':PAIRED['pair_ready'],'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(),'full_mission_accepted':False})
print(f'Complete arm verification finished checks={VALIDATED["checks"]} pair_ready={PAIRED["pair_ready"]} output={OUTPUT}',flush=True)
