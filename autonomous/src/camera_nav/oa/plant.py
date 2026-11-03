"""Numpy rigid-body plant replacing the Isaac/PhysX NativePlant for the lean runner.

State convention matches NativePlant.state(): root (prim origin) position, scalar-first
quaternion body->world, ROOT linear velocity, world angular velocity. Dynamics are
integrated at the centre of mass (force applied at COM, as PhysX
apply_forces_and_torques_at_pos without positions), semi-implicit Euler, dt=0.1 s,
zero gravity, gyroscopic term on. Replay of truth1462 PhysX steps (tools/plant_fit.py) matches best with
NO angular damping: 1-step velocity err ~2e-9 m/s, omega ~4e-9 rad/s; 300 s open-loop: pos <1 mm, att 4 mrad.
"""
import math
from pathlib import Path
import numpy as np

SPEC = "flights/source-capsules/navigation-n10-original009-bounded-ppo-classic-dev000-001-D114-v1/assets/inspector_spec.yaml"
TARGET_CENTER = np.array([-3.976836681365967, 5.245208740234375e-06, 5.2436418533325195])
TARGET_RADIUS = 14.444008827209473
PROBE_RADIUS = 1.7382200551027986


def rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def load_spec(o2):
    import yaml
    spec = yaml.safe_load((Path(o2)/SPEC).read_text())
    m = spec["mass"]
    return float(m["initial_wet_kg"]), np.asarray(m["inertia_wet_com_body_kg_m2"], float), np.asarray(m["center_of_mass_wet_body_m"], float)


class RigidPlant:
    def __init__(self, o2, position, quaternion_wxyz, dt=.1, minimum_clearance=2., cruise=.1, acceleration=.01,
                 angular_damping=0.0, linear_damping=0.0, gyroscopic=True):
        self.mass, self.inertia, self.com = load_spec(o2)
        self.dt = dt; self.minimum_clearance = minimum_clearance; self.cruise = cruise; self.acceleration = acceleration
        self.angular_damping = angular_damping; self.linear_damping = linear_damping; self.gyroscopic = gyroscopic
        self.center = TARGET_CENTER; self.target_radius = TARGET_RADIUS; self.body_radius = PROBE_RADIUS
        self.safe_radius = TARGET_RADIUS + PROBE_RADIUS + minimum_clearance
        self.q = np.asarray(quaternion_wxyz, float); self.q /= np.linalg.norm(self.q)
        R = rotation(self.q)
        self.x_com = np.asarray(position, float) + R @ self.com
        self.v_com = np.zeros(3); self.omega = np.zeros(3)
        self.time = 0.; self.total_impulse = 0.; self.failure = None

    def state(self):
        R = rotation(self.q)
        p = self.x_com - R @ self.com
        v = self.v_com - np.cross(self.omega, R @ self.com)
        clearance = float(np.linalg.norm(p-self.center)-self.target_radius-self.body_radius)
        return {"t_s": self.time, "actual_position_m": p.tolist(), "actual_quaternion_wxyz": self.q.tolist(),
                "velocity_m_s": v.tolist(), "omega_world_rad_s": self.omega.tolist(), "clearance_lower_bound_m": clearance}

    def step(self, force_world, torque_world):
        F = np.asarray(force_world, float); T = np.asarray(torque_world, float); dt = self.dt
        R = rotation(self.q); Iw = R @ self.inertia @ R.T
        self.v_com = self.v_com + F/self.mass*dt
        if self.linear_damping: self.v_com /= (1 + dt*self.linear_damping)
        gyro = np.cross(self.omega, Iw @ self.omega) if self.gyroscopic else 0.
        self.omega = self.omega + np.linalg.solve(Iw, T - gyro)*dt
        if self.angular_damping: self.omega /= (1 + dt*self.angular_damping)
        self.x_com = self.x_com + self.v_com*dt
        angle = np.linalg.norm(self.omega)*dt
        if angle > 0:
            axis = self.omega/np.linalg.norm(self.omega)
            self.q = qmul(np.r_[math.cos(angle/2), axis*math.sin(angle/2)], self.q)
            self.q /= np.linalg.norm(self.q)
        self.time = round(self.time + dt, 10)
        return self.state()


def integrate_wrench(plant, command, *, external_acceleration_J_mps2=None):
    """Same checks/accounting as navigation.native_boundary.integrate_wrench, numpy plant."""
    force = np.asarray(command['force_world_n'], float); torque = np.asarray(command['torque_world_nm'], float)
    if force.shape != (3,) or torque.shape != (3,) or not np.isfinite(force).all() or not np.isfinite(torque).all():
        raise ValueError('invalid_wrench')
    if command['mode'] not in ('control', 'abort'): raise ValueError('unknown_command_mode')
    if command['mode'] == 'abort' and (np.any(force) or np.any(torque)): raise ValueError('abort_must_be_zero_wrench')
    if np.linalg.norm(force) > plant.mass*plant.acceleration+1e-5: raise ValueError('force_exceeds_declared_bound')
    external = np.zeros(3) if external_acceleration_J_mps2 is None else np.asarray(external_acceleration_J_mps2, float)
    if external.shape != (3,) or np.max(np.abs(external)) > 1.000001e-5: raise ValueError('external_acceleration_exceeds_registered_bound')
    applied = force + plant.mass*external
    after = plant.step(applied, torque)
    events = []
    if after['clearance_lower_bound_m'] < plant.minimum_clearance: events.append('clearance')
    if np.linalg.norm(after['velocity_m_s']) > plant.cruise*1.25: events.append('speed')
    plant.total_impulse += float(np.linalg.norm(force)*plant.dt)
    after.update(force_world_n=force.tolist(), torque_world_nm=torque.tolist(), hard_events=events,
                 applied_force_world_n=applied.tolist(), external_acceleration_world_mps2=external.tolist(),
                 command_sequence=command['sequence'], command_mode=command['mode'])
    if events: plant.failure = ','.join(events)
    return after
