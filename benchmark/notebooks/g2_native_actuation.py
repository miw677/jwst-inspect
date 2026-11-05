# %% [markdown]
# # 1. Native Actuation Evidence
# Audit every retained control step against declared actuation latency and translational dynamics. Keep full dynamics and continuous safety unqualified until native parameters and convergence are independently verified.
#
# ## Contents
# - [1.1 Allocation & Inputs](#11-allocation--inputs)
# - [1.2 Full Flight Audit](#12-full-flight-audit)
# - [1.3 Evidence & Limits](#13-evidence--limits)

# %% [markdown]
# ## 1.1 Allocation & Inputs
# #### 1.1.1 Scheduled CUDA Device
# Verify the measured device and grant before loading the complete retained flight.

# %%
# Bind the audit to the real scheduler allocation and immutable native input.
import os  # environment controls
import sys  # personal modules
import subprocess  # allocation budget
import time  # elapsed measurement
from pathlib import Path  # evidence paths
import torch  # CUDA reductions
ROOT = Path(os.environ['G2_ACTUATION_REPO'])
sys.path.insert(0,str(ROOT/'benchmark/src/experiments'))
sys.path.insert(0,str(ROOT/'benchmark/src/temporal'))
from native_actuation_audit import audit  # retained dynamics audit
from full_flight_launch import load,write,digest  # atomic evidence
from native_projection_telemetry import NativeTelemetry,sample  # live resource measurements
ATTEMPT = Path(os.environ['G2_ACTUATION_ATTEMPT'])
OUTPUT = Path(os.environ['G2_ACTUATION_OUTPUT'])
SIZE = load(os.environ['G2_ACTUATION_SIZING'])
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full')!='full' or torch.cuda.device_count()!=1:
    raise ValueError('Full audit requires one scheduled GPU')
DEVICE = torch.cuda.get_device_properties(torch.cuda.current_device())
UUID = 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-')
BUDGET = int(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True).strip())
if UUID!=SIZE['device_uuid'] or BUDGET<SIZE['expected_peak_vram_mib']:
    raise ValueError('Detected allocation differs from sourced sizing')
torch.cuda.set_per_process_memory_fraction(BUDGET*2**20/DEVICE.total_memory)
ALLOCATION = sample(UUID,os.getpid())
print(f'Actuation audit device={DEVICE.name} uuid={UUID} budget_mib={BUDGET} native={ATTEMPT} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 1.2 Full Flight Audit
# #### 1.2.1 Applied Actions & Motion Increments
# Reconstruct the declared command queue and compare applied actions before reducing translational/angular increments and quaternion-angle diagnostics on CUDA. Keep the unrecorded initial transition explicit.

# %%
# Audit the entire retained mission without rerendering completed observations.
with NativeTelemetry(UUID,OUTPUT.parent/'gpu_samples.jsonl',BUDGET):
    REPORT = audit(ATTEMPT,OUTPUT)
print(f'Actuator checks passed={REPORT["actuator_checks_passed"]} roles={REPORT["roles"]}',flush=True)

# %% [markdown]
# ## 1.3 Evidence & Limits
# #### 1.3.1 Measured Residuals
# Preserve the complete transition CSV and resource readings. Declared-model residuals do not establish native mass or inertia, angular dynamics, abort response or continuous safety. Quaternion comparisons retain the norm error and use shortest-angle magnitudes.

# %%
# Retain measured allocation and complete proof without promoting untested dynamics.
FINAL_SAMPLE = sample(UUID,os.getpid())
write(OUTPUT.parent/'proof.json',{'job_id':os.environ['SLURM_JOB_ID'],'source_sha256':digest(ROOT/'benchmark/src/experiments/native_actuation_audit.py'),'summary_sha256':digest(OUTPUT/'summary.json'),'allocation_before':ALLOCATION,'allocation_after':FINAL_SAMPLE,'sizing':SIZE,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'elapsed_s':time.monotonic()-STARTED,'full_dynamics_validated':False})
print(f'Actuation proof completed elapsed_s={time.monotonic()-STARTED} csv={OUTPUT/"transitions.csv"} full_dynamics_validated={False}',flush=True)
if not REPORT['actuator_checks_passed']:
    raise ValueError('Retained actuator timing or limits differ from their declared contract')
