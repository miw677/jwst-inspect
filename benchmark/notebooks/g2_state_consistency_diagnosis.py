# %% [markdown]
# # 1. G2-18 State Consistency Diagnosis
# Replay retained numerical metrics on CUDA without rerunning captures or changing the original safety audit. Compare double-precision reconstruction, recorded range subtraction and the runtime's single-precision norm.
#
# ## Contents
# - [2. Evidence & Device](#2-evidence--device)
# - [3. Metric Diagnosis](#3-metric-diagnosis)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Evidence & Device
# #### 2.1 Retained Native Identity
# Bind the audit to the original source, native result and recorded roundoff multiplier.

# %%
# Verify source identity and the scheduled CUDA allocation.
import csv  # per-step diagnostic evidence
import json  # retained receipts
import os  # configured inputs
from pathlib import Path  # evidence locations
import subprocess  # allocation identity
import sys  # personal modules
import time  # elapsed measurement
import torch  # batched CUDA reconstruction
from tqdm import tqdm  # retained record progress
REPO = Path(os.environ['G2_STATE_REPO'])
ATTEMPT = Path(os.environ['G2_STATE_ATTEMPT'])
OUTPUT = Path(os.environ['G2_STATE_OUTPUT'])
STARTED = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json, verify_reference  # source binding
from group3_frame_timing import journal  # complete native outcomes
from run_roots import refusal  # authorized output
assert not OUTPUT.exists() and not refusal(OUTPUT)
assert torch.cuda.device_count()==1 and os.environ['SLURM_JOB_ID']
BUDGET = float(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True))
DEVICE = torch.cuda.get_device_properties(0)
UUID = 'GPU-'+str(DEVICE.uuid).removeprefix('GPU-')
VERIFIED = load_json(ATTEMPT/'run/verification.json')
SAFETY = load_json(ATTEMPT/'run/safety/summary.json')
NATIVE = load_json(ATTEMPT/'run/native/result.json')
assert digest(ATTEMPT/'run/native/result.json')==VERIFIED['native_result_sha256']==SAFETY['native_result_sha256']
assert digest(REPO/'benchmark/src/temporal/native_safety_audit.py')==SAFETY['implementation_sha256']
for NAME,SHA in VERIFIED['source_tree'].items():
    assert digest(REPO/NAME)==SHA, NAME
ULPS = SAFETY['roundoff_ulps']
OUTPUT.mkdir(parents=True)
print(f'State diagnosis job={os.environ["SLURM_JOB_ID"]} device={DEVICE.name} uuid={UUID} budget_mib={BUDGET} roundoff_ulps={ULPS} effective_cuda_processes={1}',flush=True)

# %% [markdown]
# ## 3. Metric Diagnosis
# #### 3.1 Original Failure Predicate
# Reproduce every numerical metric predicate over all recorded steps. Keep the original tolerance unchanged and retain each failing row. Range subtraction comparisons diagnose cancellation but do not replace the acceptance criterion.

# %%
# Batch all metric reconstruction on the granted device.
REPORTS, FAILURES = {}, []
for ROLE, ARM in NATIVE['arms'].items():
    ROOT = ATTEMPT/'run/native'/ROLE
    OUTCOMES = [R['payload'] for R in journal(ROOT/'actions') if R['kind']=='outcome']
    for OUTCOME in tqdm(OUTCOMES,desc=f'Bind {ROLE}'):
        for KEY in ('intent','command'):
            verify_reference(OUTCOME[KEY],ROOT)
        verify_reference(OUTCOME['epoch']['evidence'],ROOT)
    ROWS = [R['restricted_next_telemetry'] for R in OUTCOMES]
    assert len(ROWS)==SAFETY['roles'][ROLE]['steps']
    SCALAR = lambda key: torch.tensor([R[key] for R in ROWS],dtype=torch.float64,device='cuda')
    VECTOR = lambda name,unit: torch.stack([SCALAR(f'{name}_{A}_{unit}') for A in 'xyz'],-1)
    POSITION = VECTOR('position','m')
    RADIUS = torch.linalg.vector_norm(POSITION,dim=-1)
    AXIS = POSITION.new_tensor(ARM['mission']['approach_axis_xyz']); AXIS /= torch.linalg.vector_norm(AXIS)
    DERIVED = {'range_m':RADIUS,'speed_mps':torch.linalg.vector_norm(VECTOR('linear_velocity','mps'),dim=-1),'angular_speed_radps':torch.linalg.vector_norm(VECTOR('angular_velocity','radps'),dim=-1),'standoff_error_m':(RADIUS-ARM['mission']['standoff_m']).abs(),'corridor_angle_deg':torch.rad2deg(torch.acos(((POSITION@AXIS)/RADIUS).clamp(-1,1)))}
    METRICS = {}
    for NAME,VALUE in DERIVED.items():
        REPORTED = SCALAR(NAME)
        RESIDUAL = (VALUE-REPORTED).abs()
        COMPARE = RESIDUAL
        TOLERANCE = torch.finfo(torch.float32).eps*ULPS*torch.maximum(VALUE.abs(),torch.ones_like(VALUE))
        if NAME=='corridor_angle_deg':
            COMPARE = (torch.cos(torch.deg2rad(VALUE))-torch.cos(torch.deg2rad(REPORTED))).abs()
            TOLERANCE = torch.full_like(VALUE,torch.finfo(torch.float32).eps*ULPS)
        BAD = ~torch.isfinite(VALUE) | ~torch.isfinite(REPORTED) | (COMPARE>TOLERANCE)
        METRICS[NAME] = {'failures':int(BAD.sum()),'maximum_residual':float(RESIDUAL.max()),'maximum_tolerance_ratio':float((COMPARE/TOLERANCE).max())}
        for INDEX in torch.nonzero(BAD).flatten().tolist():
            FAILURES.append({'role':ROLE,'step':ROWS[INDEX]['step'],'metric':NAME,'reported':float(REPORTED[INDEX]),'derived':float(VALUE[INDEX]),'residual':float(COMPARE[INDEX]),'tolerance':float(TOLERANCE[INDEX]),'range_reported':ROWS[INDEX]['range_m'],'range_derived':float(RADIUS[INDEX])})
    REPORTED_STANDOFF = SCALAR('standoff_error_m')
    FROM_REPORTED_RANGE = (SCALAR('range_m')-ARM['mission']['standoff_m']).abs()
    FLOAT32_STANDOFF = (torch.linalg.vector_norm(POSITION.float(),dim=-1)-ARM['mission']['standoff_m']).abs().double()
    REPORTS[ROLE] = {'steps':len(ROWS),'metrics':METRICS,'recorded_range_subtraction_max_residual':float((FROM_REPORTED_RANGE-REPORTED_STANDOFF).abs().max()),'float32_norm_standoff_max_residual':float((FLOAT32_STANDOFF-REPORTED_STANDOFF).abs().max()),'original_state_consistency':SAFETY['roles'][ROLE]['state_consistency_passed']}
    print(f'State diagnosis role={ROLE} report={REPORTS[ROLE]}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Preserve The Original Gate
# Distinguish floating-point arithmetic consistency from physical dynamics and sensor calibration. Preserve all failing predicates for review; this notebook does not waive them.

# %%
# Persist every failing row and the source-bound diagnostic summary.
with (OUTPUT/'failures.csv').open('x') as STREAM:
    WRITER = csv.DictWriter(STREAM,fieldnames=['role','step','metric','reported','derived','residual','tolerance','range_reported','range_derived'])
    WRITER.writeheader(); WRITER.writerows(FAILURES)
assert torch.cuda.max_memory_reserved()/2**20 < BUDGET
install(OUTPUT/'report.json',{'schema':'g2_state_consistency_diagnosis_v1','job':os.environ['SLURM_JOB_ID'],'device':DEVICE.name,'uuid':UUID,'budget_mib':BUDGET,'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'torch':torch.__version__,'cuda':torch.version.cuda,'roles':REPORTS,'failed_rows':len(FAILURES),'failures_sha256':digest(OUTPUT/'failures.csv'),'native_sha256':digest(ATTEMPT/'run/native/result.json'),'safety_sha256':digest(ATTEMPT/'run/safety/summary.json'),'implementation_sha256':digest(REPO/'benchmark/notebooks/g2_state_consistency_diagnosis.py'),'elapsed_s':time.monotonic()-STARTED,'acceptance_changed':False})
print(f'Diagnosis complete failures={len(FAILURES)} elapsed_s={time.monotonic()-STARTED} report={OUTPUT/"report.json"}',flush=True)
