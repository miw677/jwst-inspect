"""Measure zero-input native velocity decay as a separate physical diagnostic."""
import os
from pathlib import Path

from native_abort_observer import parameters, write


def run(environment, output):
    import torch

    output=Path(output)
    steps=int(os.environ.get('G2_DECAY_STEPS','20'))
    linear_fraction=float(os.environ.get('G2_DECAY_LINEAR_FRACTION','0.1'))
    angular_fraction=float(os.environ.get('G2_DECAY_ANGULAR_FRACTION','0.5'))
    seed=int(os.environ.get('G2_DECAY_SEED','50'))
    if steps<=0 or not 0<linear_fraction<1 or not 0<angular_fraction<1:
        raise ValueError('Decay diagnostic requires positive steps and sub-limit initial velocities')
    environment.reset(seed=seed)
    parameters(environment,output)
    velocity=torch.zeros((environment.num_envs,6),device=environment.device)
    velocity[:,0]=environment.mission_cfg.velocity_limit_mps*linear_fraction
    velocity[:,5]=environment.mission_cfg.angular_velocity_limit_radps*angular_fraction
    ids=torch.arange(environment.num_envs,device=environment.device,dtype=torch.long)
    environment._inspector.write_root_velocity_to_sim_index(root_velocity=velocity,env_ids=ids)
    action=torch.zeros_like(velocity)
    records=[]
    for step in range(steps+1):
        actual=environment._inspector.root_view.get_velocities().numpy().tolist()
        records.append({'step':step,'elapsed_s':step*environment.step_dt,'world_velocities':actual})
        write(output/'progress.json',{'step':step,'target_steps':steps})
        print(f'Native decay step={step} target={steps} velocity={actual}',flush=True)
        if step<steps:
            _,_,terminated,truncated,_=environment.step(action)
            if bool(terminated.any()) or bool(truncated.any()):
                raise ValueError('Native decay left its valid diagnostic horizon')
    values=torch.tensor([r['world_velocities'] for r in records],device=environment.device,dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite native decay velocity')
    linear=torch.linalg.vector_norm(values[:,:,:3],dim=-1)
    angular=torch.linalg.vector_norm(values[:,:,3:],dim=-1)
    elapsed=steps*environment.step_dt
    result={'schema':'g2_native_free_decay_v1','seed':seed,'steps':steps,'control_dt_s':environment.step_dt,'initial_velocity':velocity.cpu().tolist(),'action':action.cpu().tolist(),'records':records,'linear_speed_ratio':(linear[-1]/linear[0]).cpu().tolist(),'angular_speed_ratio':(angular[-1]/angular[0]).cpu().tolist(),'linear_effective_decay_rate_per_s':(-torch.log(linear[-1]/linear[0])/elapsed).cpu().tolist(),'angular_effective_decay_rate_per_s':(-torch.log(angular[-1]/angular[0])/elapsed).cpu().tolist(),'qualification':'Measured finite-interval zero-input decay, not an engine damping-parameter readback or convergence proof. Initial velocities are explicit experimental inputs after a fresh reset. This is separate from the flight dataset and abort experiment.'}
    write(output/'result.json',result)
    return result
