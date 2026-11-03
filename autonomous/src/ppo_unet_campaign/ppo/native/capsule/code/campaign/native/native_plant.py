"""Dedicated-host native PhysX plant, without shared-server scheduler assumptions.

Initialize SimulationApp before importing this module. Native state is read at
every substep. Only reset() initializes pose; subsequent travel uses forces.
"""
from pathlib import Path
import json
import time
import numpy as np
import torch
import carb
from pxr import UsdPhysics
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
import native_scene
from native_physics import configure
from cuda_geometry import CudaTargetGeometry, EXCLUDED
from contact_tensor import NativeTensorContacts
from control import pointing, rotation, wrench


class NativePlant:
    def __init__(self, app, output, scene, spec_path, initial_position, initial_aim,
                 dt=.1, minimum_clearance=2., cruise=.1, acceleration=.01):
        import yaml
        self.app = app; self.dt = dt; self.time = 0.
        self.output = Path(output); self.start_wall = time.monotonic()
        def progress(stage):
            value = {'stage': stage, 'wall_s': time.monotonic()-self.start_wall}
            (self.output/'native-startup.json').write_text(json.dumps(value))
            print(json.dumps(value), flush=True)
        self.cruise = cruise; self.acceleration = acceleration
        self.minimum_clearance = minimum_clearance
        native_scene.SCENE = Path(scene).resolve(); native_scene.SPEC = Path(spec_path).resolve()
        spec = yaml.safe_load(native_scene.SPEC.read_text())
        self.mount = next(m for m in spec['camera']['mounts'] if m['name'] == 'PortNavigation')
        self.camera_to_body = np.asarray(self.mount['camera_to_body_rotation'])
        quaternion = pointing(np.asarray(initial_position), initial_aim, self.camera_to_body)
        self.initial_pose_declaration = {'requested_position_m': list(initial_position),
            'aim_m': list(initial_aim), 'body_quaternion_wxyz': quaternion.tolist(),
            'attitude_method': 'Look at declared initial aim using the physical camera mount; approximate reset may have no measured attitude'}
        progress('compose_begin')
        stage, spec, _, _, collider = native_scene.compose(
            app, Path(output), list(initial_position), quaternion.tolist(), physical=True)
        progress('compose_complete')
        self.stage = stage; self.spec = spec; self.collider = collider
        self.mass = float(spec['mass']['initial_wet_kg'])
        self.inertia = np.asarray(spec['mass']['inertia_wet_com_body_kg_m2'])
        self.com = np.asarray(spec['mass']['center_of_mass_wet_body_m'])
        self.body_radius = float(np.linalg.norm(np.asarray(collider['size_m'])/2)
                                 + np.linalg.norm(collider['center_m']))
        progress('geometry_begin')
        self.geometry = CudaTargetGeometry(stage)
        progress('geometry_complete')
        verts = self.geometry.vertices
        center = (verts.amin(0)+verts.amax(0))/2
        self.center = center.cpu().numpy().astype(float)
        self.target_radius = float(torch.linalg.vector_norm(verts-center, dim=1).max())
        self.safe_radius = self.target_radius+self.body_radius+minimum_clearance
        targets = sorted(str(p.GetPath()) for p in stage.Traverse()
                         if p.HasAPI(UsdPhysics.CollisionAPI)
                         and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                         and str(p.GetPath()).removeprefix('/World/').split('/')[0] not in EXCLUDED)
        if not targets: raise RuntimeError('No telescope colliders')
        self.world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.,
                           backend='torch', device='cuda:0')
        self.physics = configure(self.world, stage, 'TGS')
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
        self.rigid = RigidPrim(['/World/Inspector'], name='full_jwst_probe',
                               reset_xform_properties=False, track_contact_forces=True,
                               contact_filter_prim_paths_expr=[targets], max_contact_count=4096)
        self.world.scene.add(self.rigid)
        progress('world_reset_begin')
        self.world.reset()
        progress('world_reset_complete')
        self.contacts = NativeTensorContacts(self.rigid, targets, 4096)
        self.contacts.sample_substep()
        progress('native_contacts_available')
        self.total_impulse = 0.; self.failure = None
        initial_state = self.state()
        if initial_state['clearance_lower_bound_m'] < self.minimum_clearance:
            raise RuntimeError('Initial spawn violates conservative telescope clearance')
        if int(self.contacts.last_counts.sum()): raise RuntimeError('Initial native target contact')
        self.initial_pose_declaration['actual_initial_state'] = initial_state

    def state(self):
        transform = self.rigid._physics_view.get_transforms()[0].detach().cpu().numpy().copy()
        velocity = self.rigid.get_velocities()[0].detach().cpu().numpy().copy()
        p, q = transform[:3].astype(float), transform[[6, 3, 4, 5]].astype(float)
        omega = velocity[3:].astype(float)
        root_v = velocity[:3]-np.cross(omega, rotation(q) @ self.com)
        if not all(np.isfinite(v).all() for v in (p, q, root_v, omega)):
            raise RuntimeError('Nonfinite native rigid state')
        clearance = float(np.linalg.norm(p-self.center)-self.target_radius-self.body_radius)
        # This is a conservative geometric lower bound, never measured mesh distance.
        return {'t_s': self.time, 'actual_position_m': p.tolist(),
                'actual_quaternion_wxyz': q.tolist(), 'velocity_m_s': root_v.tolist(),
                'omega_world_rad_s': omega.tolist(), 'clearance_lower_bound_m': clearance}

    def step(self, goal, aim):
        before = self.state()
        if before['clearance_lower_bound_m'] < self.minimum_clearance:
            raise RuntimeError('Conservative telescope clearance breached before integration')
        p = np.asarray(before['actual_position_m']); q = before['actual_quaternion_wxyz']
        v = np.asarray(before['velocity_m_s']); omega = np.asarray(before['omega_world_rad_s'])
        force, torque, angle = wrench(p, v, q, omega, goal, aim, self.camera_to_body,
                                     self.mass, self.inertia, self.cruise, self.acceleration)
        self.rigid.apply_forces_and_torques_at_pos(
            forces=torch.as_tensor(force[None], dtype=torch.float32, device='cuda'),
            torques=torch.as_tensor(torque[None], dtype=torch.float32, device='cuda'), is_global=True)
        self.world.step(render=False); self.time += self.dt
        self.contacts.sample_substep()
        after = self.state()
        desired = rotation(pointing(np.asarray(after['actual_position_m']), aim, self.camera_to_body))
        current = rotation(after['actual_quaternion_wxyz'])
        angle = float(np.arccos(np.clip((np.trace(desired @ current.T)-1)/2, -1, 1)))
        events = []
        if int(self.contacts.last_counts.sum()): events.append('native_target_contact')
        if after['clearance_lower_bound_m'] < self.minimum_clearance: events.append('clearance')
        if np.linalg.norm(after['velocity_m_s']) > self.cruise*1.25: events.append('speed')
        self.total_impulse += float(np.linalg.norm(force)*self.dt)
        after.update(force_world_n=force.tolist(), torque_world_nm=torque.tolist(),
                     pointing_error_rad=angle, hard_events=events)
        if events: self.failure = ','.join(events)
        return after

    def camera_pose(self):
        row = self.state(); p = np.asarray(row['actual_position_m'])
        body = rotation(row['actual_quaternion_wxyz'])
        position = p+body @ np.asarray(self.mount['position_body_m'])
        camera = body @ self.camera_to_body
        return position, camera @ np.array([0., 0., -1.]), camera @ np.array([0., 1., 0.])

    def metadata(self):
        return {'dynamics_kind': 'native_PhysX_GPU', 'physics': self.physics,
                'dt_s': self.dt, 'state_source': 'ideal_simulator_pose_and_velocity',
                'actuation': 'bounded ideal force and torque; no valve/fuel/plume fidelity claim',
                'cruise_m_s': self.cruise, 'max_acceleration_m_s2': self.acceleration,
                'clearance_method': 'lower bound from all target triangles enclosing sphere minus probe enclosing radius',
                'target_center_m': self.center.tolist(), 'target_radius_m': self.target_radius,
                'probe_radius_m': self.body_radius, 'minimum_clearance_m': self.minimum_clearance,
                'initial_pose_declaration': self.initial_pose_declaration,
                'integrated_impulse_n_s': self.total_impulse, 'contacts': self.contacts.metadata()}
