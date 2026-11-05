# %% [markdown]
# # 1. Independent Arm Validation
# Reuse retained captures to audit causal delivery, controls and sampled native states, then evaluate whether complete arms can be paired. Preserve original timeout, partial-horizon and telemetry failures.
#
# ## Contents
# - [2. Inputs & Allocation](#2-inputs--allocation)
# - [3. Arm Audits & Pairing](#3-arm-audits--pairing)
# - [4. Evidence Summary](#4-evidence-summary)

# %% [markdown]
# ## 2. Inputs & Allocation
# #### 2.1 Retained Source & Device
# Run CUDA reductions inside a scheduler grant and retain allocation and library identity. No renderer or model is restarted.

# %%
# Resolve audit inputs and verify the allocated device against the original record.
import os  # declared paths
import sys  # personal imports
import json  # evidence records
import subprocess  # allocated device metadata
import time  # phase timing
from pathlib import Path  # retained paths
import torch  # batched state and control reductions
REPO=Path(os.environ['G2_ARM_VALIDATION_REPO'])
ATTEMPT=Path(os.environ['G2_ARM_VALIDATION_ATTEMPT'])
INVENTORY=Path(os.environ['G2_ARM_VALIDATION_INVENTORY'])
OUTPUT=Path(os.environ['G2_ARM_VALIDATION_OUTPUT'])
import hashlib  # immutable queued source
SOURCE_MANIFEST=Path(os.environ['G2_ARM_VALIDATION_SOURCE_MANIFEST'])
for SOURCE_PATH,CHECKSUM in json.loads(SOURCE_MANIFEST.read_text()).items():
    if hashlib.sha256(Path(SOURCE_PATH).read_bytes()).hexdigest()!=CHECKSUM:
        raise ValueError(f'Queued validation source changed: {SOURCE_PATH}')
RUN_MODE=os.environ.get('RUN_MODE','full')
ROLE_REQUEST=os.environ.get('G2_ARM_VALIDATION_ROLES')
STARTED=time.monotonic()
sys.path[:0]=[str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from independent_arm_validation import run as validate_arm  # actual retained-arm audit
from independent_arm_pair import run as pair_arms  # fail-closed pairing
from native_projection_telemetry import NativeTelemetry  # device sampling
from handoff import digest, install, load_json  # atomic metadata
ENROLLED_ROLES=list(load_json(ATTEMPT/'run/native/admission.json')['protocol']['arms'])
ROLES=ENROLLED_ROLES if ROLE_REQUEST is None else json.loads(ROLE_REQUEST)
if not isinstance(ROLES,list) or not ROLES or any(type(role) is not str for role in ROLES) or len(set(ROLES))!=len(ROLES) or not set(ROLES)<=set(ENROLLED_ROLES):
    raise ValueError('G2_ARM_VALIDATION_ROLES must be a nonempty JSON list of unique enrolled roles')
ROLE_SELECTION={'environment':'G2_ARM_VALIDATION_ROLES','requested':ROLE_REQUEST,'explicit':ROLE_REQUEST is not None,'selected_roles':ROLES,'enrolled_roles':ENROLLED_ROLES,'admission_sha256':digest(ATTEMPT/'run/native/admission.json')}
if RUN_MODE!='full' or not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
    raise ValueError('Arm validation requires scheduled full-mode CUDA execution')
UUID=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
BUDGET=int(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True).strip())
if UUID!=load_json(ATTEMPT/'run/native/started.json')['gpu_uuid']:
    raise ValueError('Allocated GPU differs from retained native device class/UUID')
OUTPUT.mkdir(parents=True,exist_ok=False)
DEVICE=torch.cuda.get_device_properties(torch.cuda.current_device())
install(OUTPUT/'allocation.json',{'job':os.environ['SLURM_JOB_ID'],'uuid':UUID,'device':DEVICE.name,'device_memory':DEVICE.total_memory,'grant_mib':BUDGET,'torch':torch.__version__,'cuda':torch.version.cuda,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()})
install(OUTPUT/'role-selection.json',ROLE_SELECTION)
print(f'Arm validation start roles={ROLES} device={DEVICE.name} uuid={UUID} budget_mib={BUDGET} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Arm Audits & Pairing
# #### 3.1 Independent Results
# Verify the explicitly selected enrolled roles, defaulting to all roles, and retain each failed check without converting partial evidence into acceptance. A selected subset cannot satisfy the full pair requirement. File reads and journal replay are host stages; state and radiation reductions use CUDA batches.

# %%
# Audit real native records and require matching complete arms for pairing.
RESULTS={}
TIMINGS={}
with NativeTelemetry(UUID,OUTPUT/'gpu-samples.jsonl',BUDGET) as MONITOR:
    for ROLE in ROLES:
        PHASE=time.monotonic()
        RESULTS[ROLE]=validate_arm(ATTEMPT,ROLE,INVENTORY,OUTPUT/ROLE)
        TIMINGS[ROLE]=time.monotonic()-PHASE
        MONITOR.check_budget()
        print(f'Arm validation role={ROLE} elapsed_s={TIMINGS[ROLE]} checks={RESULTS[ROLE]["checks"]}',flush=True)
    PAIR=pair_arms([OUTPUT/role/'receipt.json' for role in ROLES],OUTPUT/'pair')
    MONITOR.check_budget()
print(f'Pair evaluation complete ready={PAIR["pair_ready"]} checks={PAIR["checks"]}',flush=True)

# %% [markdown]
# ## 4. Evidence Summary
# #### 4.1 Qualified Scope
# Distinguish successful execution of the validator from acceptance of its inputs. A rejected pair remains rejected, with original records unchanged.

# %%
# Retain measured phase costs and the explicit acceptance result.
install(OUTPUT/'summary.json',{'job':os.environ['SLURM_JOB_ID'],'elapsed_s':time.monotonic()-STARTED,'phase_seconds':TIMINGS,'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(),'pair_ready':PAIR['pair_ready'],'arm_checks':{role:r['checks'] for role,r in RESULTS.items()},'selected_roles':ROLES,'role_selection':ROLE_SELECTION,'role_selection_sha256':digest(OUTPUT/'role-selection.json'),'full_mission_accepted':False})
print(f'Independent verification finished elapsed_s={time.monotonic()-STARTED} pair_ready={PAIR["pair_ready"]} receipt={OUTPUT/"summary.json"}',flush=True)
