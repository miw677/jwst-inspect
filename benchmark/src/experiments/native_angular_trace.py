"""Compare uncached native tensor and direct PhysX readback at every physics step."""
import csv
import hashlib
import json
import inspect
import os
from pathlib import Path

from native_abort_observer import write
from native_contact_trace import ContactTrace


class AngularTrace(ContactTrace):
    def __init__(self, environment, output):
        import omni.usd
        import omni.physics.tensors as tensors
        from omni.physx import get_physx_interface

        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        self.angular_file = (output/'angular-readback.jsonl.partial').open('x')
        self.angular_count = 0
        mode = os.environ.get('G2_ANGULAR_SYNCHRONIZE','0')
        if mode not in ('0','1'):
            raise ValueError('G2_ANGULAR_SYNCHRONIZE must be zero or one')
        self.synchronize = mode == '1'
        self.forward = environment.sim.physics_manager.forward if self.synchronize else None
        self.angular_sim = tensors.create_simulation_view('torch')
        self.angular_path = str(environment._inspector.root_view.prim_paths[0])
        self.angular_view = self.angular_sim.create_rigid_body_view(self.angular_path)
        if list(self.angular_view.prim_paths) != [self.angular_path]:
            raise ValueError('Independent tensor view selected a different body')
        self.direct_interface = get_physx_interface()
        physics_prim = omni.usd.get_context().get_stage().GetPrimAtPath(environment.cfg.sim.physics_prim_path)
        solver = {name:physics_prim.GetAttribute(name).Get() for name in ('physxScene:solverType','physxScene:enableExternalForcesEveryIteration')}
        solver_type = environment.cfg.sim.physics.solver_type
        if solver['physxScene:solverType'] != ('TGS' if solver_type == 1 else 'PGS'):
            raise ValueError('Authored native solver does not match the requested configuration')
        iterations = {}
        for kind in ('position','velocity'):
            settings = {}
            for bound in ('min','max'):
                requested = getattr(environment.cfg.sim.physics,f'{bound}_{kind}_iteration_count')
                authored = physics_prim.GetAttribute(f'physxScene:{bound}{kind.title()}IterationCount').Get()
                if requested != authored:
                    raise ValueError(f'Native {kind} iteration {bound} differs: requested={requested} authored={authored}')
                settings[bound] = {'requested':requested,'authored':authored}
            iterations[kind] = settings
        override = os.environ.get('G2_ANGULAR_POSITION_ITERATIONS','default')
        if override != 'default' and any(v['authored']!=int(override) for v in iterations['position'].values()):
            raise ValueError('Native position iteration clamp differs from submission')
        write(output/'angular-api.json', {'body':self.angular_path,'solver_attributes':solver,
              'iteration_settings':iterations,'position_iteration_override':None if override=='default' else int(override),
              'solver_type_requested':solver_type,
              'external_forces_requested':environment.cfg.sim.physics.enable_external_forces_every_iteration,
              'held_first_action':os.environ.get('G2_ANGULAR_HOLD_FIRST_ACTION','0') == '1','frame':'world','quaternion_order':'xyzw',
              'synchronize':self.synchronize,'forward_source':inspect.getsource(self.forward) if self.forward else None,
              'tensor_api_file':tensors.__file__,'direct_pose_doc':self.direct_interface.get_rigidbody_transformation.__doc__,
              'qualification':'Separate Warp and Torch views share the tensor backend; direct PhysX pose is a separate API, not an independent physics solver.'})
        try:
            super().__init__(environment, output)
        except BaseException:
            self.angular_file.close()
            raise

    def capture(self):
        super().capture()
        env = self.environment
        before = int(env.sim.get_physics_step_count())
        warp_pose = env._inspector.root_view.get_transforms().numpy().tolist()
        warp_velocity = env._inspector.root_view.get_velocities().numpy().tolist()
        torch_pose = self.angular_view.get_transforms().tolist()
        torch_velocity = self.angular_view.get_velocities().tolist()
        direct = self.direct_interface.get_rigidbody_transformation(self.angular_path)
        direct_before_available = bool(direct['ret_val'])
        direct_before_pose = [*direct['position'],*direct['rotation']] if direct_before_available else None
        if self.synchronize:
            self.forward()
            pose_after = env._inspector.root_view.get_transforms().numpy().tolist()
            velocity_after = env._inspector.root_view.get_velocities().numpy().tolist()
            torch_pose_after = self.angular_view.get_transforms().tolist()
            torch_velocity_after = self.angular_view.get_velocities().tolist()
            if (warp_pose,warp_velocity,torch_pose,torch_velocity) != (pose_after,velocity_after,torch_pose_after,torch_velocity_after):
                self.angular_file.write(json.dumps({'physics_step':before,'failure':'Synchronization changed tensor state',
                    'warp_pose_before':warp_pose,'warp_pose_after':pose_after,'warp_velocity_before':warp_velocity,
                    'warp_velocity_after':velocity_after},allow_nan=False)+'\n')
                self.angular_file.flush()
                raise ValueError('Synchronization changed native tensor state')
            direct = self.direct_interface.get_rigidbody_transformation(self.angular_path)
        available = bool(direct['ret_val'])
        direct_pose = [*direct['position'],*direct['rotation']] if available else None
        after = int(env.sim.get_physics_step_count())
        if before != after:
            raise ValueError('Physics advanced during readback comparison')
        row = {'physics_step':after,'warp_pose':warp_pose[0],'warp_velocity':warp_velocity[0],
               'torch_pose':torch_pose[0],'torch_velocity':torch_velocity[0],
               'direct_pose_available':available,'direct_pose':direct_pose,
               'synchronization_requested':self.synchronize,'direct_pose_before_available':direct_before_available,
               'direct_pose_before':direct_before_pose,
               'prepared_torque_world_nm':env._torques_world_nm.tolist(),
               'prepared_force_world_n':env._forces_world_n.tolist()}
        self.angular_file.write(json.dumps(row,allow_nan=False)+'\n')
        self.angular_file.flush()
        self.angular_count += 1

    def close(self):
        if self.closed:
            return
        try:
            super().close()
        finally:
            self.angular_file.close()
            path = self.output/'angular-readback.jsonl'
            (self.output/'angular-readback.jsonl.partial').replace(path)
            write(self.output/'angular-trace.json', {'samples':self.angular_count,'readback_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'physics_dt_s':self.environment.physics_dt})


def audit(output, device):
    import torch

    output = Path(output)
    path = output/'angular-readback.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    trace = json.loads((output/'angular-trace.json').read_text())
    physics = json.loads((output/'trace.json').read_text())
    if len(rows) != trace['samples'] or len(rows) != physics['samples'] or trace['readback_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Angular trace count or hash mismatch')
    if any(b['physics_step'] != a['physics_step']+1 for a,b in zip(rows,rows[1:])):
        raise ValueError('Nonconsecutive angular trace')
    values = {name:torch.tensor([r[name] for r in rows],dtype=torch.float64,device=device)
              for name in ('warp_pose','warp_velocity','torch_pose','torch_velocity')}
    if not all(bool(torch.isfinite(v).all()) for v in values.values()):
        raise ValueError('Nonfinite native readback')
    q = values['warp_pose'][:,3:]
    unchanged = (q[1:]==q[:-1]).all(dim=1)
    moving = torch.linalg.vector_norm(values['warp_velocity'][1:,3:],dim=1)>0
    torque = torch.tensor([r['prepared_torque_world_nm'][0][0] for r in rows],dtype=torch.float64,device=device)
    active = torch.linalg.vector_norm(torque[1:],dim=1)>0
    direct_mask = torch.tensor([r['direct_pose_available'] for r in rows],device=device)
    def pose_difference(a,b):
        return {'position_max_m':float(torch.linalg.vector_norm(a[:,:3]-b[:,:3],dim=1).max()),
                'quaternion_max':float(torch.minimum(torch.linalg.vector_norm(a[:,3:]-b[:,3:],dim=1),torch.linalg.vector_norm(a[:,3:]+b[:,3:],dim=1)).max())}
    direct = None
    if bool(direct_mask.any()):
        direct_values = torch.tensor([r['direct_pose'] for r in rows if r['direct_pose_available']],dtype=torch.float64,device=device)
        if not bool(torch.isfinite(direct_values).all()):
            raise ValueError('Nonfinite direct PhysX pose')
        direct = pose_difference(values['warp_pose'][direct_mask],direct_values)
    held = None
    held_path = output.parent/'held-action.json'
    if held_path.exists():
        held_action = json.loads(held_path.read_text())['action'][0]
        with (output.parent/'trajectory.csv').open() as stream:
            controls = list(csv.DictReader(stream))
        keys = [f'commanded_{kind}_{axis}_normalized' for kind in ('force','torque') for axis in 'xyz']
        commands = torch.tensor([[float(r[k]) for k in keys] for r in controls],dtype=torch.float64,device=device)
        fixed = torch.tensor(held_action,dtype=torch.float64,device=device)
        constant = bool((commands==fixed).all())
        applied_constant = bool(active.any()) and bool((torque[1:][active]==torque[1:][active][0]).all())
        held = {'command_constant':constant,'active_torque_constant':applied_constant,'sha256':hashlib.sha256(held_path.read_bytes()).hexdigest()}
        if not constant or not applied_constant:
            raise ValueError('Held-command experiment did not keep command and active torque fixed')
    modes = {r['synchronization_requested'] for r in rows}
    if len(modes)!=1:
        raise ValueError('Mixed synchronization modes')
    before_mask = torch.tensor([r['direct_pose_before_available'] for r in rows],device=device)
    before_difference = None
    if bool(before_mask.any()):
        before_values = torch.tensor([r['direct_pose_before'] for r in rows if r['direct_pose_before_available']],dtype=torch.float64,device=device)
        if not bool(torch.isfinite(before_values).all()):
            raise ValueError('Nonfinite pre-synchronization pose')
        before_difference = pose_difference(values['warp_pose'][before_mask],before_values)
    report = {'held_command':held,'synchronization_requested':modes.pop(),'direct_pose_before_available_samples':int(before_mask.sum()),
              'direct_pose_before_difference':before_difference,'schema':'g2_native_angular_readback_v1','samples':len(rows),'readback_sha256':trace['readback_sha256'],
              'tensor_pose_difference':pose_difference(values['warp_pose'],values['torch_pose']),
              'tensor_angular_velocity_max_radps':float(torch.linalg.vector_norm(values['warp_velocity'][:,3:]-values['torch_velocity'][:,3:],dim=1).max()),
              'direct_pose_available_samples':int(direct_mask.sum()),'direct_pose_difference':direct,
              'unchanged_orientation_with_nonzero_angular_velocity_intervals':int((unchanged & moving).sum()),
              'unchanged_orientation_with_nonzero_torque_intervals':int((unchanged & active).sum()),
              'maximum_angular_velocity_during_unchanged_orientation_radps':float(torch.linalg.vector_norm(values['warp_velocity'][1:,3:],dim=1)[unchanged].max()) if bool(unchanged.any()) else None,
              'convergence_validated':False,'root_cause_confirmed':False,
              'qualification':'Readback comparison only. Separate tensor views share a backend; direct PhysX pose availability and differences are explicit. No integration correction or safety acceptance.'}
    write(output/'angular-audit.json',report)
    print(f'Native angular readback audit={report}',flush=True)
    return report
