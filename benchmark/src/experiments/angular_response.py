# %% [markdown]
# # 1. Angular Response Investigation
# Inspect retained native trajectories to localize integration sensitivity without granting convergence acceptance.
# ## Contents
# - [2. Inputs & Device](#2-inputs--device)
# - [3. Physics & Control Epochs](#3-physics--control-epochs)
# - [4. Evidence & Findings](#4-evidence--findings)

# %%
# Load explicit run inputs and require a scheduled CUDA device.
import csv  # retained trajectories
import hashlib  # input identity
import json  # receipts
import os  # run parameters
from pathlib import Path  # artifact paths
import subprocess  # allocation inspection
import time  # elapsed timing
import torch  # device reductions
import matplotlib.pyplot as plt  # evidence figures
from tqdm.auto import tqdm  # input progress

START = time.monotonic()
ROOTS = [Path(p).resolve() for p in json.loads(os.environ['G2_ANGULAR_INPUTS'])]
OUTPUT = Path(os.environ['G2_ANGULAR_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('G2_SEED', '50'))
if RUN_MODE != 'full' or not ROOTS or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Full-mode retained inputs and a Slurm allocation are required')
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise ValueError(f'Detected CUDA devices={torch.cuda.device_count()} expected=1')
OUTPUT.mkdir(parents=True, exist_ok=False)
torch.manual_seed(SEED)
DEVICE = torch.device('cuda')
PROPERTIES = torch.cuda.get_device_properties(DEVICE)
BUDGET = subprocess.check_output(['jwst-gpu-budget'], text=True)
print(f'Angular analysis job={os.environ["SLURM_JOB_ID"]} device={PROPERTIES.name} uuid={PROPERTIES.uuid} memory={PROPERTIES.total_memory} budget={BUDGET.strip()} inputs={ROOTS}', flush=True)

# %% [markdown]
# ## 2. Inputs & Device
# Verify recorded hashes and compare matching control epochs. Retain exact unchanged-pose counts as a diagnostic, not as a physical error tolerance.

# %%
# Verify provenance before loading arrays onto the allocated device.
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def tensor(rows, keys):
    return torch.tensor([[float(row[k]) for k in keys] for row in rows], dtype=torch.float64, device=DEVICE)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


INPUTS = []
for root in tqdm(ROOTS, desc='Verify native inputs'):
    result = json.loads((root/'result.json').read_text())
    trace = json.loads((root/'collision/trace.json').read_text())
    for relative, expected in [('trajectory.csv', result['trajectory_sha256']), ('collision/physics.csv', trace['physics_sha256'])]:
        if digest(root/relative) != expected:
            raise ValueError(f'Input changed: {root/relative}')
    control, physics = read_csv(root/'trajectory.csv'), read_csv(root/'collision/physics.csv')
    if result['failure'] is not None or len(control) != result['steps'] or len(physics) != trace['samples']:
        raise ValueError(f'Incomplete native input: {root}')
    if len(physics) != len(control)*trace['decimation']+1:
        raise ValueError(f'Physics/control epoch mismatch: {root}')
    if any(int(row['step']) != i+1 for i,row in enumerate(control)):
        raise ValueError('Nonconsecutive control epochs')
    first = int(physics[0]['physics_step'])
    if any(int(row['physics_step']) != first+i for i,row in enumerate(physics)):
        raise ValueError('Nonconsecutive physics epochs')
    INPUTS.append((root,result,trace,control,physics))
    print(f'Input verified root={root} control_steps={len(control)} physics_samples={len(physics)}', flush=True)

# %% [markdown]
# ## 3. Physics & Control Epochs
# Compare raw physics poses with control-boundary poses, and localize the first nonzero applied torque. Compare adjacent resolutions within each shared mission phase.

# %%
# Batch pose increments and adjacent-resolution metrics on CUDA.
SUMMARIES, ARRAYS, DETAIL = [], [], []
for root,result,trace,control,physics in tqdm(INPUTS, desc='Analyze angular response'):
    q = tensor(physics, ['qx','qy','qz','qw'])
    qc = tensor(control, ['quaternion_x','quaternion_y','quaternion_z','quaternion_w'])
    omega = tensor(control, [f'angular_velocity_{axis}_radps' for axis in 'xyz'])
    torque = tensor(control, [f'applied_torque_{axis}_normalized' for axis in 'xyz'])
    if not all(bool(torch.isfinite(v).all()) for v in (q,qc,omega,torque)):
        raise ValueError('Nonfinite angular evidence')
    decimation = trace['decimation']
    boundary = q[decimation::decimation]
    boundary_error = torch.minimum(torch.linalg.vector_norm(boundary-qc,dim=1),torch.linalg.vector_norm(boundary+qc,dim=1))
    unchanged = ((q[1:]-q[:-1]) == 0).all(dim=1).reshape(-1,decimation)
    active = torch.linalg.vector_norm(torque,dim=1)>0
    first_active = int(torch.nonzero(active)[0])
    a,b = q[:-1],q[1:]
    relative_vector = a[:,3:]*b[:,:3]-b[:,3:]*a[:,:3]+torch.linalg.cross(a[:,:3],b[:,:3],dim=1)
    relative_scalar = (a*b).sum(dim=1)
    angles = 2*torch.atan2(torch.linalg.vector_norm(relative_vector,dim=1),relative_scalar.abs())
    first_angles = angles.reshape(-1,decimation)[first_active]
    summary = {'root':str(root),'physics_dt_s':trace['physics_dt_s'],'trajectory_sha256':result['trajectory_sha256'],
               'physics_sha256':trace['physics_sha256'],'control_boundary_quaternion_max_difference':float(boundary_error.max()),
               'first_torque_step':first_active+1,'first_applied_torque_normalized':torque[first_active].tolist(),
               'first_torque_end_angular_velocity_radps':omega[first_active].tolist(),
               'first_torque_unchanged_orientation_substeps':int(unchanged[first_active].sum()),
               'first_torque_total_substeps':decimation,'first_torque_substep_angles_rad':first_angles.tolist(),
               'active_torque_unchanged_orientation_substeps':int(unchanged[active].sum()),
               'active_torque_total_substeps':int(active.sum())*decimation}
    SUMMARIES.append(summary)
    ARRAYS.append((omega,torque,control))
    for index,row in enumerate(control):
        DETAIL.append([str(root),index+1,row['phase'],int(unchanged[index].sum()),float(angles.reshape(-1,decimation)[index].sum())])
    print(f'Angular evidence={summary}', flush=True)
PAIRS = []
for left,right in zip(ARRAYS,ARRAYS[1:]):
    n=min(len(left[2]),len(right[2]))
    dw=torch.linalg.vector_norm(left[0][:n]-right[0][:n],dim=1)
    du=torch.linalg.vector_norm(left[1][:n]-right[1][:n],dim=1)
    phases=sorted(set(r['phase'] for r in left[2][:n]))
    groups={}
    for phase in phases:
        mask=torch.tensor([a['phase']==b['phase']==phase for a,b in zip(left[2][:n],right[2][:n])],device=DEVICE)
        if bool(mask.any()):
            groups[phase]={'matched_steps':int(mask.sum()),'angular_rms_radps':float(dw[mask].square().mean().sqrt()),'applied_torque_rms_normalized':float(du[mask].square().mean().sqrt())}
    PAIRS.append({'phases':groups,'phase_mismatch_steps':sum(a['phase']!=b['phase'] for a,b in zip(left[2][:n],right[2][:n]))})
print(f'Phase comparisons={PAIRS}', flush=True)

# %% [markdown]
# ## 4. Evidence & Findings
# Retain raw-input identities, per-epoch diagnostics and first-torque orientation increments. Unchanged poses can localize the discrepancy but cannot distinguish solver behavior from transform readback without a separate native experiment.

# %%
# Write the diagnostic receipt and a figure sourced entirely from retained measurements.
REPORT={'schema':'g2_angular_response_v1','inputs':SUMMARIES,'adjacent_pairs':PAIRS,
        'job':os.environ['SLURM_JOB_ID'],'device':PROPERTIES.name,'uuid':str(PROPERTIES.uuid),
        'torch':torch.__version__,'source_sha256':digest(Path(os.environ['G2_ANGULAR_SOURCE'])),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'elapsed_s':time.monotonic()-START,
        'root_cause_confirmed':False,'convergence_validated':False,
        'qualification':'Retained native evidence only. Frozen orientation under applied torque precedes controller divergence; solver integration versus transform-readback behavior remains unresolved.'}
with (OUTPUT/'control-diagnostics.csv.partial').open('x',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['root','control_step','phase','unchanged_orientation_substeps','orientation_travel_rad']);writer.writerows(DETAIL)
(OUTPUT/'control-diagnostics.csv.partial').replace(OUTPUT/'control-diagnostics.csv')
REPORT['diagnostics_sha256']=digest(OUTPUT/'control-diagnostics.csv')
save_json(OUTPUT/'report.json',REPORT)
fig,ax=plt.subplots()
for row in SUMMARIES:
    dt=row['physics_dt_s'];values=row['first_torque_substep_angles_rad']
    ax.step([(i+1)*dt for i in range(len(values))],values,where='post',label=f'Physics dt={dt} s')
ax.set(xlabel='Time Within First Applied-Torque Interval (s)',ylabel='Recorded Orientation Increment (rad)')
ax.legend();fig.tight_layout();fig.savefig(OUTPUT/'first-torque.png')
save_json(OUTPUT/'first-torque.sidecar.json',{'report_sha256':digest(OUTPUT/'report.json'),'series':SUMMARIES})
plt.show()
print(f'Angular investigation complete elapsed_s={time.monotonic()-START} report={OUTPUT/"report.json"} convergence_validated={False}',flush=True)
