"""Measure native unforced rotation initialized from a retained angular trace."""
import csv
import hashlib
import inspect
import json
from pathlib import Path

from native_abort_observer import write


def pose_roundtrip(environment, output):
    import torch

    body = environment._inspector
    device = environment.device
    original = torch.tensor(body.root_view.get_transforms().numpy(),device=device)
    velocity = torch.tensor(body.root_view.get_velocities().numpy(),device=device)
    ids = torch.arange(environment.num_envs,device=device)
    before = int(environment.sim.get_physics_step_count())
    omega = velocity[:,3:].to(torch.float64)
    speed = torch.linalg.vector_norm(omega,dim=1,keepdim=True)
    if not bool((speed>0).all()):
        raise ValueError('Pose roundtrip requires nonzero measured angular velocity')
    half_angle = speed*environment.physics_dt/2
    delta_xyz = omega*(torch.sin(half_angle)/speed)
    delta_w = torch.cos(half_angle)
    q = original[:,3:].to(torch.float64)
    requested = original.clone()
    requested[:,3:6] = (delta_w*q[:,:3]+q[:,3:]*delta_xyz+torch.linalg.cross(delta_xyz,q[:,:3])).to(original.dtype)
    requested[:,6:] = (delta_w*q[:,3:]-(delta_xyz*q[:,:3]).sum(dim=1,keepdim=True)).to(original.dtype)
    report = {'schema':'g2_native_pose_roundtrip_v1','physics_dt_s':environment.physics_dt,'physics_step_before':before,
              'original_pose':original.tolist(),'velocity_world':velocity.tolist(),'requested_pose':requested.tolist(),
              'requested_rotation_rad':(speed*environment.physics_dt).flatten().tolist(),'setter_source':inspect.getsource(body.write_root_pose_to_sim_index),
              'qualification':'Native pose transfer test using a rotation derived from measured velocity; no physics advance, no replacement integration or solver correction.'}
    write(Path(output)/'pose-roundtrip.json',report)
    try:
        body.write_root_pose_to_sim_index(root_pose=requested,env_ids=ids)
        readback = torch.tensor(body.root_view.get_transforms().numpy(),device=device)
        report.update(readback_pose=readback.tolist(),exact_requested_pose_readback=bool((readback==requested).all()),
                      quaternion_component_max_error=float((readback[:,3:]-requested[:,3:]).abs().max()),
                      rotation_survived_readback=bool((readback[:,3:]!=original[:,3:]).any()),
                      finite_readback=bool(torch.isfinite(readback).all()))
    finally:
        body.write_root_pose_to_sim_index(root_pose=original,env_ids=ids)
        body.write_root_velocity_to_sim_index(root_velocity=velocity,env_ids=ids)
        restored_pose = torch.tensor(body.root_view.get_transforms().numpy(),device=device)
        restored_velocity = torch.tensor(body.root_view.get_velocities().numpy(),device=device)
        report['restoration_checks'] = {'pose_exact':bool((restored_pose==original).all()),'velocity_exact':bool((restored_velocity==velocity).all()),
                                        'physics_step_unchanged':before==int(environment.sim.get_physics_step_count())}
        write(Path(output)/'pose-roundtrip.json',report)
        if not all(report['restoration_checks'].values()):
            raise ValueError('Pose roundtrip failed to restore measured native state')
    if not report['finite_readback']:
        raise ValueError('Pose roundtrip produced nonfinite native readback')
    print(f'Native pose roundtrip={report}',flush=True)


def initialize(environment, output):
    import torch

    config = json.loads(Path(__file__).with_name('spin-config.json').read_text())
    source = Path(__file__).with_name('spin-source.jsonl')
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['sha256']:
        raise ValueError('Spin source changed')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != config['samples'] or (environment.physics_dt != config['source_physics_dt_s'] and not config.get('vary_physics_dt',False)):
        raise ValueError('Spin source count or physics interval changed')
    device = environment.device
    pose = torch.tensor([r['warp_pose'] for r in rows],dtype=torch.float64,device=device)
    velocity = torch.tensor([r['warp_velocity'] for r in rows],dtype=torch.float64,device=device)
    if not bool(torch.isfinite(pose).all() and torch.isfinite(velocity).all()):
        raise ValueError('Nonfinite spin selection source')
    speed = torch.linalg.vector_norm(velocity[1:,3:],dim=1)
    unchanged = (pose[1:,3:] == pose[:-1,3:]).all(dim=1)
    eligible = (unchanged if config['case']=='plateau' else ~unchanged) & (speed>0)
    ids = eligible.nonzero().flatten()
    if not ids.numel():
        raise ValueError('Spin selection has no eligible native samples')
    index = int(ids[speed[ids].argmax() if config['case']=='plateau' else speed[ids].argmin()])+1
    body = environment._inspector
    initial = torch.tensor(body.root_view.get_velocities().numpy(),device=device)
    initial[:,3:] = velocity[index,3:].to(initial.dtype)
    before = int(environment.sim.get_physics_step_count())
    body.write_root_velocity_to_sim_index(root_velocity=initial,env_ids=torch.arange(environment.num_envs,device=device))
    readback = torch.tensor(body.root_view.get_velocities().numpy(),device=device)
    if before != int(environment.sim.get_physics_step_count()) or not bool((readback==initial).all()):
        raise ValueError('Native spin initialization readback mismatch')
    action = torch.zeros_like(initial)
    report = {'schema':'g2_native_spin_initialization_v1','selection':config,'source_physics_step':rows[index]['physics_step'],
              'selection_rule':'Maximum nonzero angular speed with unchanged orientation' if config['case']=='plateau' else 'Minimum nonzero angular speed with changed orientation',
              'requested_velocity_world':initial.tolist(),'readback_velocity_world':readback.tolist(),'zero_action':action.tolist(),
              'physics_step':before,'physics_dt_s':environment.physics_dt,'setter_source':inspect.getsource(body.write_root_velocity_to_sim_index),
              'qualification':'Initial angular velocity only; normal reset pose, linear velocity, inertia and damping preserved; controller and abort requests disabled.'}
    write(Path(output)/'spin-initialization.json',report)
    if config.get('pose_roundtrip',False):
        pose_roundtrip(environment,output)
    print(f'Native spin initialized case={config["case"]} source_step={rows[index]["physics_step"]} velocity={readback.tolist()} device={device}',flush=True)
    return action


def storage_precision(output, pose, velocity, dt):
    """Compare native increments with final float32 storage rounding on CUDA."""
    import torch

    def distance(a,b):
        a = torch.nn.functional.normalize(a,dim=1)
        b = torch.nn.functional.normalize(b,dim=1)
        xyz = a[:,3:]*b[:,:3]-b[:,3:]*a[:,:3]+torch.linalg.cross(a[:,:3],b[:,:3])
        return 2*torch.atan2(torch.linalg.vector_norm(xyz,dim=1),(a*b).sum(dim=1).abs())

    if not bool((pose==pose.to(torch.float32).to(torch.float64)).all()):
        raise ValueError('Native pose values are not exactly representable as float32')
    q = torch.nn.functional.normalize(pose[:-1,3:],dim=1)
    observed = pose[1:,3:]
    native_angle = distance(q,observed)
    modes = {'before':velocity[:-1,3:],'midpoint':(velocity[:-1,3:]+velocity[1:,3:])/2,'after':velocity[1:,3:]}
    summaries,columns = {},[native_angle]
    names = ['native_increment_rad']
    for mode,omega in modes.items():
        speed = torch.linalg.vector_norm(omega,dim=1,keepdim=True)
        if not bool((speed>0).all()):
            raise ValueError('Storage precision diagnostic requires nonzero angular speed')
        half = speed*dt/2
        xyz = omega*(torch.sin(half)/speed)
        scalar = torch.cos(half)
        reference = torch.cat((scalar*q[:,:3]+q[:,3:]*xyz+torch.linalg.cross(xyz,q[:,:3]),scalar*q[:,3:]-(xyz*q[:,:3]).sum(dim=1,keepdim=True)),dim=1)
        rounded = reference.to(torch.float32).to(torch.float64)
        rounding = distance(reference,rounded)
        residual = distance(observed,reference)
        rounded_residual = distance(observed,rounded)
        if not all(bool(torch.isfinite(v).all()) for v in (reference,rounding,residual,rounded_residual)):
            raise ValueError('Nonfinite storage precision diagnostic')
        summaries[mode] = {'reference_path_rad':float((speed*dt).sum()),
                           'storage_rounding_sum_rad':float(rounding.sum()),'storage_rounding_max_rad':float(rounding.max()),
                           'native_reference_residual_sum_rad':float(residual.sum()),'native_reference_residual_max_rad':float(residual.max()),
                           'native_rounded_reference_residual_sum_rad':float(rounded_residual.sum()),
                           'native_residual_exceeds_storage_rounding_intervals':int((residual>rounding).sum()),
                           'rounded_reference_unchanged_intervals':int((rounded==pose[:-1,3:]).all(dim=1).sum())}
        columns.extend((speed.flatten()*dt,rounding,residual,rounded_residual))
        names.extend(f'{mode}_{name}_rad' for name in ('reference_increment','storage_rounding','native_reference_residual','native_rounded_reference_residual'))
    path = Path(output)/'spin-storage-precision.csv'
    temporary = path.with_suffix('.csv.partial')
    with temporary.open('x',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['interval_index',*names])
        writer.writerows([index,*row] for index,row in enumerate(torch.stack(columns,dim=1).cpu().tolist()))
    temporary.replace(path)
    report = {'schema':'g2_spin_storage_precision_v1','intervals':len(pose)-1,'physics_dt_s':dt,
              'reference_dtype':'float64','storage_dtype':'float32','modes':summaries,
              'increments_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'root_cause_confirmed':False,'convergence_validated':False,
              'qualification':'One-step kinematic references reset to each measured native pose and use measured endpoint or midpoint angular velocity. Only the final float32 conversion is isolated; internal solver arithmetic, substep rates and physics accuracy are not established. No reference state is written to the simulator.'}
    write(Path(output)/'spin-storage-precision.json',report)
    print(f'Native storage precision evidence={report}',flush=True)
    return report


def audit(output, device):
    import torch

    output = Path(output)
    initial = json.loads((output/'spin-initialization.json').read_text())
    roundtrip_path = output/'pose-roundtrip.json'
    if initial['selection'].get('pose_roundtrip',False):
        roundtrip = json.loads(roundtrip_path.read_text())
        if not all(roundtrip['restoration_checks'].values()) or not roundtrip['finite_readback']:
            raise ValueError('Native pose roundtrip did not restore state')
    trace_path = output/'collision/angular-readback.jsonl'
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
    trace = json.loads((output/'collision/angular-trace.json').read_text())
    if hashlib.sha256(trace_path.read_bytes()).hexdigest()!=trace['readback_sha256'] or len(rows)!=trace['samples'] or len(rows)<2:
        raise ValueError('Spin trace binding or length mismatch')
    pose = torch.tensor([r['warp_pose'] for r in rows],dtype=torch.float64,device=device)
    velocity = torch.tensor([r['warp_velocity'] for r in rows],dtype=torch.float64,device=device)
    force = torch.tensor([r['prepared_force_world_n'] for r in rows],dtype=torch.float64,device=device)
    torque = torch.tensor([r['prepared_torque_world_nm'] for r in rows],dtype=torch.float64,device=device)
    with (output/'trajectory.csv').open() as stream:
        controls = list(csv.DictReader(stream))
    keys = [f'commanded_{kind}_{axis}_normalized' for kind in ('force','torque') for axis in 'xyz']
    commands = torch.tensor([[float(r[k]) for k in keys] for r in controls],dtype=torch.float64,device=device)
    checks = {'zero_commands':bool((commands==0).all()),'zero_prepared_force':bool((force==0).all()),
              'zero_prepared_torque':bool((torque==0).all()),'initial_velocity_matches':rows[0]['warp_velocity']==initial['readback_velocity_world'][0],
              'initial_physics_step_matches':rows[0]['physics_step']==initial['physics_step'],
              'finite_readback':bool(torch.isfinite(pose).all() and torch.isfinite(velocity).all()),
              'no_abort_request':json.loads((output/'result.json').read_text())['request'] is None}
    if not all(checks.values()):
        write(output/'spin-audit.json',{'checks':checks,'validated':False})
        raise ValueError(f'Native zero-torque experiment failed checks={checks}')
    q = torch.nn.functional.normalize(pose[:,3:],dim=1)
    a,b = q[:-1],q[1:]
    relative_xyz = a[:,3:]*b[:,:3]-b[:,3:]*a[:,:3]+torch.linalg.cross(a[:,:3],b[:,:3])
    relative_w = (a*b).sum(dim=1)
    angle = 2*torch.atan2(torch.linalg.vector_norm(relative_xyz,dim=1),relative_w.abs())
    speed = torch.linalg.vector_norm(velocity[:,3:],dim=1)
    unchanged = (pose[1:,3:]==pose[:-1,3:]).all(dim=1)
    angle = torch.where(unchanged,torch.zeros_like(angle),angle)
    predicted = (speed[:-1]+speed[1:])*trace['physics_dt_s']/2
    data = torch.stack((speed[:-1],speed[1:],angle,predicted,unchanged.to(torch.float64)),dim=1).cpu().tolist()
    temporary = output/'spin-increments.csv.partial'
    with temporary.open('x',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['physics_step','omega_before_radps','omega_after_radps','orientation_increment_rad','trapezoid_rate_increment_rad','orientation_unchanged'])
        writer.writerows([row['physics_step'],*values] for row,values in zip(rows[1:],data))
    temporary.replace(output/'spin-increments.csv')
    storage_precision(output,pose,velocity,trace['physics_dt_s'])
    report = {'schema':'g2_native_spin_audit_v1','checks':checks,'samples':len(rows),'case':initial['selection']['case'],
              'initial_speed_radps':float(speed[0]),'final_speed_radps':float(speed[-1]),
              'unchanged_orientation_intervals':int(unchanged.sum()),'nonzero_speed_intervals':int((speed[1:]>0).sum()),
              'orientation_increment_min_rad':float(angle.min()),'orientation_increment_max_rad':float(angle.max()),
              'orientation_path_rad':float(angle.sum()),'trapezoid_rate_path_rad':float(predicted.sum()),
              'physics_dt_s':trace['physics_dt_s'],'simulated_duration_s':(len(rows)-1)*trace['physics_dt_s'],
              'orientation_to_rate_path_ratio':float(angle.sum()/predicted.sum()) if bool(predicted.sum()>0) else None,
              'rate_increment_min_rad':float(predicted.min()),'rate_increment_max_rad':float(predicted.max()),
              'changed_orientation_increment_min_rad':float(angle[~unchanged].min()) if bool((~unchanged).any()) else None,
              'unchanged_orientation_speed_max_radps':float(speed[1:][unchanged].max()) if bool(unchanged.any()) else None,
              'changed_orientation_speed_min_radps':float(speed[1:][~unchanged].min()) if bool((~unchanged).any()) else None,
              'readback_sha256':trace['readback_sha256'],'increments_sha256':hashlib.sha256((output/'spin-increments.csv').read_bytes()).hexdigest(),
              'initialization_sha256':hashlib.sha256((output/'spin-initialization.json').read_bytes()).hexdigest(),
              'pose_roundtrip_sha256':hashlib.sha256(roundtrip_path.read_bytes()).hexdigest() if initial['selection'].get('pose_roundtrip',False) else None,
              'storage_precision_sha256':hashlib.sha256((output/'spin-storage-precision.json').read_bytes()).hexdigest(),
              'convergence_validated':False,'root_cause_confirmed':False,
              'qualification':'Zero prepared wrench diagnostic; damping configuration is unchanged. Integrated speed is a path-length diagnostic, not an independent dynamics solution or accepted error tolerance.'}
    write(output/'spin-audit.json',report)
    print(f'Native zero-torque audit={report}',flush=True)
    return report
