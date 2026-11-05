# %% [markdown]
# # 1. Native Angular Intrinsic Diagnostic
# Measure CUDA trigonometric arithmetic on retained native angles without replacing simulator integration.
# ## Contents
# - [2. Inputs & Provenance](#2-inputs--provenance)
# - [3. Device Arithmetic](#3-device-arithmetic)
# - [4. Findings & Evidence](#4-findings--evidence)

# %%
# Require explicit full-mode inputs and the allocated device before processing arrays.
import csv  # numeric evidence
import hashlib  # source bindings
import json  # run receipts
import os  # parameters
from pathlib import Path  # evidence paths
import subprocess  # allocation inspection
import sys  # project helpers
import time  # phase timings
from uuid import UUID  # canonical device identity
import torch  # CUDA arrays
from torch.cuda.jiterator import _create_multi_output_jit_fn  # installed NVRTC interface
import matplotlib.pyplot as plt  # diagnostic figures
from tqdm.auto import tqdm  # per-run progress

REPO = Path(os.environ['G2_INTRINSIC_REPO']).resolve()
MATRIX = Path(os.environ['G2_INTRINSIC_MATRIX']).resolve()
UPSTREAM = Path(os.environ['G2_INTRINSIC_UPSTREAM']).resolve()
OUTPUT = Path(os.environ['G2_INTRINSIC_OUTPUT']).resolve()
SOURCE = Path(os.environ['G2_INTRINSIC_SOURCE']).resolve()
RUN_MODE = os.environ.get('RUN_MODE','full')
SEED = int(os.environ.get('G2_SEED','50'))
START = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/temporal'))
sys.path.insert(0,str(REPO/'benchmark/src/generation'))
from native_projection_telemetry import NativeTelemetry, sample  # retained sampler
from run_roots import refusal  # writable run boundary

if RUN_MODE!='full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full-mode Slurm allocation required')
if refusal(OUTPUT) or OUTPUT.exists():
    raise ValueError(refusal(OUTPUT) or 'Diagnostic output already exists')
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise ValueError(f'CUDA devices detected={torch.cuda.device_count()} expected=1')
DEVICE = torch.device('cuda')
PROPERTIES = torch.cuda.get_device_properties(DEVICE)
EXPECTED_UUID = os.environ['G2_INTRINSIC_UUID']
if UUID(str(PROPERTIES.uuid).removeprefix('GPU-'))!=UUID(EXPECTED_UUID.removeprefix('GPU-')):
    raise ValueError(f'GPU UUID detected={PROPERTIES.uuid} expected={EXPECTED_UUID}')
BUDGET = float(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True))
if BUDGET<=0:
    raise ValueError(f'Invalid GPU grant MiB={BUDGET}')
OUTPUT.mkdir(parents=True)
torch.manual_seed(SEED)
print(f'Intrinsic diagnostic job={os.environ["SLURM_JOB_ID"]} device={PROPERTIES.name} uuid={PROPERTIES.uuid} memory_bytes={PROPERTIES.total_memory} grant_mib={BUDGET} matrix={MATRIX}',flush=True)

# %% [markdown]
# ## 2. Inputs & Provenance
# Verify the complete native matrix and its traces. The upstream source is an explicitly pinned hypothesis reference; its identity with the installed PhysX binary is not established.
# #### Source & Trace Binding

# %%
# Verify source manifests and prepare host metadata without computing over host arrays.
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


MATRIX_DATA = load(MATRIX)
if not MATRIX_DATA['matched_rows_and_columns']:
    raise ValueError('Native matrix is not matched')
for name,checksum in MATRIX_DATA['comparisons'].items():
    if digest(MATRIX.parent/name)!=checksum:
        raise ValueError(f'Matrix comparison changed: {name}')
UPSTREAM_DATA = load(UPSTREAM/'manifest.json')
for name,row in UPSTREAM_DATA['files'].items():
    if digest(UPSTREAM/name)!=row['sha256']:
        raise ValueError(f'Upstream reference changed: {name}')
INPUTS = []
for row in MATRIX_DATA['runs']:
    root=Path(row['attempt'])
    verification=load(root/'verification.json')
    trace=root/'run/native/collision/angular-readback.jsonl'
    if digest(root/'verification.json')!=row['verification_sha256'] or digest(trace)!=verification['spin']['readback_sha256']:
        raise ValueError(f'Native verification or trace changed: {root}')
    api=load(root/'run/native/collision/angular-api.json')
    if digest(root/'run/native/collision/angular-api.json')!=verification['files']['run/native/collision/angular-api.json']:
        raise ValueError('Native solver metadata changed')
    if api['position_iteration_override']!=row['position_iterations'] or api['solver_type_requested']!=1:
        raise ValueError('Intrinsic comparison requires the recorded explicit TGS clamp')
    native=[json.loads(line) for line in trace.read_text().splitlines()]
    if len(native)!=verification['spin']['samples']:
        raise ValueError('Native trace length changed')
    INPUTS.append((row,native))
print(f'Inputs verified cases={len(INPUTS)} upstream_commit={UPSTREAM_DATA["commit"]} installed_binary_source_match={False}',flush=True)

# %% [markdown]
# ## 3. Device Arithmetic
# Compare the actual fast intrinsic with standard CUDA trigonometry and a float64 reference. Use measured endpoint and midpoint rates with the recorded timestep divided by the authored iteration clamp. Internal solver rates and executed iteration counts remain unobserved.
# #### Batched Intrinsic Measurement

# %%
# Evaluate every retained interval on CUDA and preserve native measurements separately.
KERNEL = 'template <typename T> void measure_trig(T x, T& fs, T& fc, T& ss, T& sc) { float a, b; __sincosf((float)x, &a, &b); fs = a; fc = b; sincosf((float)x, &a, &b); ss = a; sc = b; }'
(OUTPUT/'intrinsic.cu').write_text(KERNEL+'\n')
TRIG = _create_multi_output_jit_fn(KERNEL,num_outputs=4)
SUMMARIES, DETAILS, PHASES = [], [], []
BOUNDARIES = [sample(EXPECTED_UUID,os.getpid())]
with NativeTelemetry(EXPECTED_UUID,OUTPUT/'gpu_samples.jsonl',BUDGET) as telemetry:
    for row,native in tqdm(INPUTS,desc='Measure retained angular inputs'):
        started=time.monotonic()
        pose=torch.tensor([r['warp_pose'][3:] for r in native],device=DEVICE,dtype=torch.float64)
        velocity=torch.tensor([r['warp_velocity'][3:] for r in native],device=DEVICE,dtype=torch.float32)
        q=torch.nn.functional.normalize(pose,dim=1)
        a,b=q[:-1],q[1:]
        vector=a[:,3:]*b[:,:3]-b[:,3:]*a[:,:3]+torch.linalg.cross(a[:,:3],b[:,:3])
        observed=2*torch.atan2(torch.linalg.vector_norm(vector,dim=1),(a*b).sum(dim=1).abs())
        observed=torch.where((pose[1:]==pose[:-1]).all(dim=1),torch.zeros_like(observed),observed)
        dt,count=row['physics_dt_s'],row['position_iterations']
        modes={'before':velocity[:-1],'midpoint':(velocity[:-1]+velocity[1:])/2,'after':velocity[1:]}
        for mode,omega in modes.items():
            speed=torch.linalg.vector_norm(omega,dim=1)
            half=speed*0.5*(dt/count)
            fs,fc,ss,sc=TRIG(half)
            fast=2*torch.atan2(fs.double(),fc.double())*count
            standard=2*torch.atan2(ss.double(),sc.double())*count
            reference=2*half.double()*count
            if not all(bool(torch.isfinite(t).all()) for t in (observed,fast,standard,reference)):
                raise ValueError('Nonfinite intrinsic measurement')
            record={'case':row['case'],'position_iterations':count,'rate_mode':mode,'intervals':len(observed),
                    'native_path_rad':float(observed.sum()),'reference_path_rad':float(reference.sum()),
                    'fast_path_rad':float(fast.sum()),'standard_path_rad':float(standard.sum()),
                    'native_to_reference_ratio':float(observed.sum()/reference.sum()),
                    'fast_to_reference_ratio':float(fast.sum()/reference.sum()),
                    'standard_to_reference_ratio':float(standard.sum()/reference.sum()),
                    'native_fast_absolute_residual_sum_rad':float((observed-fast).abs().sum()),
                    'native_fast_absolute_residual_max_rad':float((observed-fast).abs().max()),
                    'native_standard_absolute_residual_sum_rad':float((observed-standard).abs().sum()),
                    'native_zero_intervals':int((observed==0).sum()),'fast_zero_intervals':int((fast==0).sum()),
                    'zero_classification_matches':int(((observed==0)==(fast==0)).sum())}
            SUMMARIES.append(record)
            values=torch.stack((half.double(),observed,fast,standard,reference),dim=1).cpu().tolist()
            DETAILS.extend([row['case'],count,mode,index,*v] for index,v in enumerate(values))
            print(f'Intrinsic measurement={record}',flush=True)
        torch.cuda.synchronize()
        telemetry.check_budget()
        PHASES.append({'case':row['case'],'position_iterations':count,'elapsed_s':time.monotonic()-started})
BOUNDARIES.append(sample(EXPECTED_UUID,os.getpid()))
save(OUTPUT/'boundary-samples.json',BOUNDARIES)
PERIODIC = [json.loads(line) for line in (OUTPUT/'gpu_samples.jsonl').read_text().splitlines()]
SAMPLES = sorted([*BOUNDARIES,*PERIODIC],key=lambda r:r['monotonic_ns'])
for index,row in enumerate(SAMPLES):
    previous=SAMPLES[index-1] if index else None
    row['cpu_percent']=None if previous is None else (row['cpu_seconds']-previous['cpu_seconds'])/(row['monotonic_ns']-previous['monotonic_ns'])*1e11
    process_values=[float(line.split(',')[1]) for line in row['device_processes'].splitlines() if line.split(',')[0].strip()==str(os.getpid()) and line.split(',')[1].strip().isdigit()]
    row['process_gpu_mib']=max(process_values) if process_values else None
    if process_values and max(process_values)>BUDGET:
        raise MemoryError(f'Process GPU memory MiB={max(process_values)} exceeds grant={BUDGET}')
save(OUTPUT/'compute-samples.json',SAMPLES)
print(f'Device arithmetic complete comparisons={len(SUMMARIES)} elapsed_s={time.monotonic()-START}',flush=True)

# %% [markdown]
# ## 4. Findings & Evidence
# Retain arithmetic measurements and their native counterparts. Agreement can support an intrinsic-arithmetic explanation but cannot prove which instructions the installed simulator executed or qualify a production correction.
# #### Artifacts & Compute

# %%
# Export bound scalar results and figures with their supporting sidecars.
with (OUTPUT/'increments.csv.partial').open('x',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['case','position_iterations','rate_mode','interval_index','half_angle_float32','native_increment_rad','fast_increment_rad','standard_increment_rad','reference_increment_rad'])
    writer.writerows(DETAILS)
(OUTPUT/'increments.csv.partial').replace(OUTPUT/'increments.csv')
REPORT={'schema':'g2_native_spin_intrinsics_v1','matrix':str(MATRIX),'matrix_sha256':digest(MATRIX),
        'upstream_manifest_sha256':digest(UPSTREAM/'manifest.json'),'upstream':UPSTREAM_DATA,
        'source_sha256':digest(SOURCE),'kernel_sha256':digest(OUTPUT/'intrinsic.cu'),
        'job_id':os.environ['SLURM_JOB_ID'],'device':PROPERTIES.name,'uuid':EXPECTED_UUID,
        'torch':torch.__version__,'cuda':torch.version.cuda,'grant_mib':BUDGET,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'summaries':SUMMARIES,'phases':PHASES,
        'increments_sha256':digest(OUTPUT/'increments.csv'),'telemetry_sha256':digest(OUTPUT/'gpu_samples.jsonl'),
        'boundary_samples_sha256':digest(OUTPUT/'boundary-samples.json'),'compute_samples_sha256':digest(OUTPUT/'compute-samples.json'),
        'periodic_samples':len(PERIODIC),'boundary_samples':len(BOUNDARIES),
        'process_memory_unavailable_samples':sum(r['process_gpu_mib'] is None for r in SAMPLES),
        'elapsed_s':time.monotonic()-START,'root_cause_confirmed':False,'convergence_validated':False,
        'qualification':'Actual CUDA intrinsic measurements on retained native inputs; authored iteration counts and endpoint rates are diagnostic assumptions, not internal solver traces. Upstream source identity with installed binary is unverified. No simulator replacement or production correction.'}
save(OUTPUT/'report.json',REPORT)
POINTS=[r for r in SUMMARIES if r['rate_mode']=='midpoint']
fig,ax=plt.subplots()
for key in ('native_to_reference_ratio','fast_to_reference_ratio','standard_to_reference_ratio'):
    ax.plot(range(len(POINTS)),[r[key] for r in POINTS],marker='o',label=key)
ax.set_xticks(range(len(POINTS)),[f'{r["case"]}/{r["position_iterations"]}' for r in POINTS],rotation=30)
ax.set(xlabel='Retained Rate / Position Clamp',ylabel='Rotation / Measured-Rate Reference')
ax.legend();fig.tight_layout();fig.savefig(OUTPUT/'intrinsic-response.png')
save(OUTPUT/'intrinsic-response.sidecar.json',{'report_sha256':digest(OUTPUT/'report.json'),'series':POINTS})
plt.show()
fig,axes=plt.subplots(3,2,figsize=(10,8))
times=[(r['monotonic_ns']-SAMPLES[0]['monotonic_ns'])/1e9 for r in SAMPLES]
series={'CPU (%)':[r['cpu_percent'] for r in SAMPLES],'GPU (%)':[float(r['sample'].split(',')[1]) for r in SAMPLES],
        'GPU Device Memory (MiB)':[float(r['sample'].split(',')[2]) for r in SAMPLES],
        'Process RAM (KiB)':[float(r['parent_status']['VmRSS'].split()[0]) for r in SAMPLES],
        'Process Disk (Bytes)':[r['disk_bytes'] for r in SAMPLES],'Host Network (Bytes)':[r['network_host_bytes'] for r in SAMPLES]}
for ax,(name,values) in zip(axes.flat,series.items()):
    ax.plot(times,values,marker='o');ax.set(xlabel='Elapsed (s)',ylabel=name)
fig.tight_layout();fig.savefig(OUTPUT/'compute.png')
save(OUTPUT/'compute.sidecar.json',{'compute_samples_sha256':REPORT['compute_samples_sha256'],'elapsed_s':times,'series':series,'scope':'GPU totals and host network include co-tenants; CPU, RAM and disk describe the kernel process. Boundary samples cover computations shorter than the periodic cadence.'})
plt.show()
print(f'Intrinsic evidence complete report={OUTPUT/"report.json"} elapsed_s={time.monotonic()-START} peak_allocated_bytes={REPORT["peak_allocated_bytes"]} resume_source={MATRIX}',flush=True)
