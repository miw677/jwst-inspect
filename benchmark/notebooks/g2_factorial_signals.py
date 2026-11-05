# %% [markdown]
# # 1. Factorial Signal Evidence
# Measure every available factorial radiation phase without fitting a threshold or claiming calibrated observability.
#
# ## Contents
# - [1.1 Allocation & Inputs](#11-allocation--inputs)
# - [1.2 Retained Phase Audit](#12-retained-phase-audit)
# - [1.3 Evidence & Limits](#13-evidence--limits)

# %% [markdown]
# ## 1.1 Allocation & Inputs
# #### 1.1.1 Scheduled CUDA Device
# Verify the measured device and grant before loading the selected retained conditions.

# %%
# Bind the audit to the real scheduler allocation and immutable native input.
import os  # environment controls
import sys  # personal modules
import subprocess  # allocation budget
import time  # elapsed measurement
from pathlib import Path  # evidence paths
import torch  # CUDA reductions
ROOT = Path(os.environ['G2_SIGNAL_REPO'])
sys.path.insert(0,str(ROOT/'benchmark/src/experiments'))
sys.path.insert(0,str(ROOT/'benchmark/src/temporal'))
from factorial_signal_audit import audit  # retained signal audit
from full_flight_launch import load,write,digest  # atomic evidence
from native_projection_telemetry import NativeTelemetry,sample  # live resource measurements
ATTEMPT = Path(os.environ['G2_SIGNAL_ATTEMPT'])
OUTPUT = Path(os.environ['G2_SIGNAL_OUTPUT'])
SIZE = load(os.environ['G2_SIGNAL_SIZING'])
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
print(f'Factorial signal audit device={DEVICE.name} uuid={UUID} budget_mib={BUDGET} native={ATTEMPT} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 1.2 Retained Phase Audit
# #### 1.2.1 Radiation Phase Measurements
# Reduce the source-verified radiation observations by evaluator-only intervention phase on CUDA. Keep missing phases explicit for incomplete conditions.

# %%
# Audit the entire retained mission without rerendering completed observations.
with NativeTelemetry(UUID,OUTPUT.parent/'gpu_samples.jsonl',BUDGET):
    REPORT = audit(load(os.environ['G2_FACTORIAL_ATTEMPTS']),OUTPUT)
print(f'Factorial phase statistics={REPORT["phase_rows"]}',flush=True)

# %% [markdown]
# ## 1.3 Evidence & Limits
# #### 1.3.1 Phase Evidence
# Preserve the complete phase CSV and resource readings. Phase summaries do not establish detector calibration, false-alert rates, rendered damage visibility or observable-time labels.

# %%
# Retain measured allocation and complete proof without promoting unmeasured observability.
FINAL_SAMPLE = sample(UUID,os.getpid())
write(OUTPUT.parent/'proof.json',{'job_id':os.environ['SLURM_JOB_ID'],'source_sha256':digest(ROOT/'benchmark/src/experiments/factorial_signal_audit.py'),'summary_sha256':digest(OUTPUT/'summary.json'),'allocation_before':ALLOCATION,'allocation_after':FINAL_SAMPLE,'sizing':SIZE,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'elapsed_s':time.monotonic()-STARTED,'observability_measured':False})
print(f'Factorial signal proof completed elapsed_s={time.monotonic()-STARTED} csv={OUTPUT/"phases.csv"} observability_measured={False}',flush=True)

