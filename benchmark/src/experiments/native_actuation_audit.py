"""Measure actuator timing and declared translational dynamics on retained native flights."""
import csv
import math
import os
from pathlib import Path
import time

from full_flight_launch import digest,load,write


def audit(attempt,output):
    import torch
    from tqdm.auto import tqdm

    attempt,output=Path(attempt).resolve(),Path(output).resolve()
    native=attempt/'run/native'
    if output.exists():
        raise ValueError('Actuation audit output must be fresh')
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
        raise ValueError('Actuation audit requires one scheduled CUDA device')
    source_files=load(attempt/'run/audit/identity.json')['source_files']
    if digest(native/'result.json')!=source_files['result.json']:
        raise ValueError('Native result differs from audited inventory')
    native_result=load(native/'result.json')
    output.mkdir(parents=True)
    records,reports,sources=[],{},{}
    started=time.monotonic()
    for role,arm in tqdm(native_result['arms'].items(),desc='Native actuation arms'):
        path=Path(arm['telemetry_path']).resolve()
        if not path.is_relative_to(native):
            raise ValueError('Telemetry escapes retained native root')
        with path.open() as stream:
            rows=list(csv.DictReader(stream))
        status=load(path.parent/'status.json')
        if len(rows)!=status['saved_rows'] or [int(r['step']) for r in rows]!=list(range(1,len(rows)+1)):
            raise ValueError('Actuation audit omitted or reordered states')
        mission=arm['mission']
        delay=mission['latency_steps']
        if type(delay)!=int or delay<0 or len(rows)<=delay or mission['mass_kg']<=0:
            raise ValueError('Invalid declared latency, mass or retained horizon')
        relative=str(path.relative_to(native))
        if digest(path)!=source_files[relative]:
            raise ValueError('Native telemetry differs from audited inventory')
        vector=lambda prefix,suffix:torch.tensor([[float(r[f'{prefix}_{axis}_{suffix}']) for axis in 'xyz'] for r in rows],device='cuda',dtype=torch.float64)
        commanded=torch.cat((vector('commanded_force','normalized'),vector('commanded_torque','normalized')),dim=1)
        applied=torch.cat((vector('applied_force','normalized'),vector('applied_torque','normalized')),dim=1)
        if not torch.isfinite(commanded).all() or not torch.isfinite(applied).all():
            raise ValueError('Nonfinite actuator data')
        expected=torch.zeros_like(commanded)
        expected[delay:]=commanded[:len(rows)-delay].clamp(-1,1)
        latency_error=(expected-applied).abs().amax(dim=1)
        limit_error=(applied.abs()-1).clamp_min(0).amax(dim=1)
        velocity=vector('linear_velocity','mps')
        position=vector('position','m')
        dt=torch.tensor([float(r['dt_s']) for r in rows],device='cuda',dtype=torch.float64)
        if not torch.isfinite(velocity).all() or not torch.isfinite(position).all() or not torch.isfinite(dt).all() or not (dt>0).all():
            raise ValueError('Invalid native kinematics')
        inertia=float(mission['inertia_kgm2'])
        torque_limit=float(mission['max_torque_nm'])
        if not math.isfinite(inertia) or inertia<=0 or not math.isfinite(torque_limit) or torque_limit<0:
            raise ValueError('Invalid declared inertia or torque limit')
        angular=vector('angular_velocity','radps')
        quaternion=torch.tensor([[float(r[f'quaternion_{axis}']) for axis in 'xyzw'] for r in rows],device='cuda',dtype=torch.float64)
        norm=torch.linalg.vector_norm(quaternion,dim=1)
        if not torch.isfinite(angular).all() or not torch.isfinite(quaternion).all() or not (norm>0).all():
            raise ValueError('Invalid angular velocity or quaternion')
        torque=applied[:,3:]*torque_limit
        measured_dw=angular[1:]-angular[:-1]
        declared_dw=torque[1:]*dt[1:,None]/inertia
        angular_residual=torch.linalg.vector_norm(measured_dw-declared_dw,dim=1)
        unit=quaternion/norm[:,None]
        previous,current=unit[:-1],unit[1:]
        relative_vector=previous[:,3,None]*current[:,:3]-current[:,3,None]*previous[:,:3]-torch.linalg.cross(current[:,:3],previous[:,:3])
        relative_scalar=(current*previous).sum(dim=1)
        rotation_angle=2*torch.atan2(torch.linalg.vector_norm(relative_vector,dim=1),relative_scalar.abs())
        integrated_angle=torch.linalg.vector_norm((angular[1:]+angular[:-1])*dt[1:,None]/2,dim=1)
        rotation_residual=(rotation_angle-integrated_angle).abs()
        force=applied[:,:3]*mission['max_thrust_n']
        measured_dv=velocity[1:]-velocity[:-1]
        declared_dv=force[1:]*dt[1:,None]/mission['mass_kg']
        residual=measured_dv-declared_dv
        residual_norm=torch.linalg.vector_norm(residual,dim=1)
        displacement=position[1:]-position[:-1]
        trapezoid=(velocity[1:]+velocity[:-1])*dt[1:,None]/2
        position_residual=torch.linalg.vector_norm(displacement-trapezoid,dim=1)
        observed_impulse=measured_dv*mission['mass_kg']
        impulse_residual=torch.linalg.vector_norm(observed_impulse-force[1:]*dt[1:,None],dim=1)
        arrays=[x.cpu().tolist() for x in (latency_error,limit_error,residual_norm,position_residual,impulse_residual,angular_residual,rotation_residual)]
        for index,row in enumerate(rows):
            records.append({'role':role,'step':int(row['step']),'phase':row['phase'],'latency_error_normalized':arrays[0][index],'limit_excess_normalized':arrays[1][index],'velocity_increment_residual_mps':arrays[2][index-1] if index else None,'trapezoidal_position_residual_m':arrays[3][index-1] if index else None,'impulse_residual_ns':arrays[4][index-1] if index else None,'angular_velocity_increment_residual_radps':arrays[5][index-1] if index else None,'rotation_angle_quadrature_residual_rad':arrays[6][index-1] if index else None,'initial_state_available':index>0})
        reports[role]={'steps':len(rows),'transitions':len(rows)-1,'initial_transition_unmeasured':True,'latency_steps':delay,'latency_mismatches':int((latency_error!=0).sum()),'limit_violations':int((limit_error!=0).sum()),'maximum_velocity_increment_residual_mps':float(residual_norm.max()),'rms_velocity_increment_residual_mps':float(residual_norm.square().mean().sqrt()),'maximum_position_quadrature_residual_m':float(position_residual.max()),'declared_mass_kg':mission['mass_kg'],'full_horizon':native_result['probe_steps'] is None and len(rows)==mission['episode_length_steps']}
        reports[role].update(declared_isotropic_inertia_kgm2=inertia,nonzero_torque_steps=int((torque!=0).any(dim=1).sum()),maximum_angular_velocity_increment_residual_radps=float(angular_residual.max()),rms_angular_velocity_increment_residual_radps=float(angular_residual.square().mean().sqrt()),maximum_rotation_angle_quadrature_residual_rad=float(rotation_residual.max()),maximum_quaternion_norm_residual=float((norm-1).abs().max()),native_inertia_verified=False,angular_dynamics_validated=False)
        sources[role]={'telemetry':str(path),'sha256':digest(path),'mission':mission}
        print(f'Actuation role={role} result={reports[role]} elapsed_s={time.monotonic()-started}',flush=True)
    temporary=output/'transitions.csv.tmp'
    with temporary.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(output/'transitions.csv')
    result={'schema':'g2_native_actuation_audit_v2','sources':sources,'roles':reports,'native_sha256':digest(native/'result.json'),'source_sha256':digest(__file__),'csv_sha256':digest(output/'transitions.csv'),'actuator_checks_passed':all(r['latency_mismatches']==0 and r['limit_violations']==0 for r in reports.values()),'full_dynamics_validated':False,'continuous_safety_proven':False,'qualification':'Measured declared zero-gravity translation and isotropic-inertia world-torque residuals. Native mass/inertia, external forces, angular dynamics and convergence remain unverified. First transition lacks a retained pre-step state. Quaternion shortest-angle and trapezoidal angular-speed comparisons are magnitude diagnostics, not attitude-axis or integrator acceptance tests; quaternion norm residuals remain explicit.'}
    write(output/'summary.json',result)
    return result
