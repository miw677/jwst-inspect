"""Shared observation boundary, estimated navigation and constrained flight.

No simulator import, scoring labels, perfect pose or hidden anomaly is accepted
by these classes. Sensor simulation and independent scoring live elsewhere.
All vector calculations stay on the caller's CUDA device.
"""
from dataclasses import dataclass
import math

import torch


def rotation(q):
    """Scalar-first quaternion to a column-vector body-to-world rotation."""
    q = q / torch.linalg.vector_norm(q).clamp_min(1e-12)
    w, x, y, z = q.unbind()
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))).reshape(3,3)


def advance_quaternion(q, omega_body, dt_s):
    """Propagate a measured attitude with gyro rates; also supports short retrodiction."""
    vector = omega_body*dt_s*.5
    angle = torch.linalg.vector_norm(vector)
    imaginary = vector*torch.sinc(angle/torch.pi)
    real = torch.cos(angle)
    w, xyz = q[0], q[1:]
    result = torch.cat(((w*real-torch.dot(xyz,imaginary))[None],
                        w*imaginary+real*xyz+torch.cross(xyz,imaginary,dim=0)))
    return result/torch.linalg.vector_norm(result).clamp_min(1e-12)


@dataclass(frozen=True)
class InertialPacket:
    sample_t_s: float
    ready_t_s: float
    acceleration_world_mps2: torch.Tensor
    angular_rate_body_radps: torch.Tensor
    star_tracker_quaternion_wxyz: torch.Tensor


@dataclass(frozen=True)
class RangePacket:
    sample_t_s: float
    ready_t_s: float
    range_m: float | None
    beam_uv: tuple[float, float]
    image_sha256: str


@dataclass(frozen=True)
class ImageBelief:
    sample_t_s: float
    ready_t_s: float
    image_sha256: str
    component_fraction: float
    component_centroid_uv: tuple[float, float] | None
    component_mean_softmax: float | None
    dark_fraction: float
    saturated_fraction: float
    preprocessing_sha256: str
    model_sha256: str
    confidence_calibrated: bool = False


class EstimatedNavigator:
    def __init__(self, position_prior, velocity_prior, quaternion_prior, settings):
        if position_prior.device.type != "cuda":
            raise ValueError("Navigation requires CUDA")
        self.position = position_prior.clone()
        self.velocity = velocity_prior.clone()
        self.quaternion = quaternion_prior.clone()
        self.omega_body = torch.zeros(3, device=position_prior.device)
        self.acceleration = torch.zeros_like(self.omega_body)
        self.covariance = torch.eye(3,device=position_prior.device)*settings["position_prior_sigma_m"]**2
        self.settings = settings
        self.t_s = 0.
        self.last_inertial_sample = -math.inf
        self.last_range_sample = -math.inf
        self.range_updates = 0
        self.rejections = []

    def propagate(self, now_s):
        if now_s < self.t_s:
            raise ValueError("Navigation clock moved backwards")
        dt = now_s - self.t_s
        self.position += self.velocity*dt + .5*self.acceleration*dt*dt
        self.velocity += self.acceleration*dt
        self.covariance += torch.eye(3,device=self.position.device)*self.settings["position_process_variance_m2_per_s"]*dt
        self.quaternion = advance_quaternion(self.quaternion,self.omega_body,dt)
        self.t_s = now_s

    def inertial(self, packet: InertialPacket, now_s):
        if type(packet) is not InertialPacket:
            raise TypeError("Only registered inertial measurements enter navigation")
        if packet.sample_t_s > packet.ready_t_s or packet.ready_t_s > now_s or packet.sample_t_s <= self.last_inertial_sample:
            raise ValueError("Future, noncausal or replayed inertial observation")
        for tensor in (packet.acceleration_world_mps2, packet.angular_rate_body_radps, packet.star_tracker_quaternion_wxyz):
            if tensor.device != self.position.device or not torch.isfinite(tensor).all():
                raise ValueError("Invalid inertial measurement")
        self.propagate(now_s)
        self.acceleration = packet.acceleration_world_mps2.clone()
        self.omega_body = packet.angular_rate_body_radps.clone()
        q = packet.star_tracker_quaternion_wxyz
        if not .99 <= float(torch.linalg.vector_norm(q)) <= 1.01:
            raise ValueError("Star-tracker quaternion is not normalized")
        self.quaternion = advance_quaternion(q,self.omega_body,now_s-packet.sample_t_s)
        self.last_inertial_sample = packet.sample_t_s

    def range_update(self, packet: RangePacket, now_s, predict_range):
        """predict_range uses declared CAD and this estimate, never current truth.

        Return predicted range, world surface normal and world beam direction.
        Unknown correspondence, occlusion and large innovations reject updates.
        """
        if type(packet) is not RangePacket:
            raise TypeError("Only registered range measurements enter navigation")
        if packet.sample_t_s > packet.ready_t_s or packet.ready_t_s > now_s or packet.sample_t_s <= self.last_range_sample:
            raise ValueError("Future, noncausal or replayed range observation")
        self.propagate(now_s)
        self.last_range_sample = packet.sample_t_s
        if packet.range_m is None:
            self.rejections.append({"t_s": now_s, "reason": "missing range"})
            return False
        lag = now_s-packet.sample_t_s
        delayed_position = self.position - self.velocity*lag + .5*self.acceleration*lag*lag
        delayed_quaternion = advance_quaternion(self.quaternion,self.omega_body,-lag)
        if not math.isfinite(packet.range_m) or packet.range_m<=0 or not all(math.isfinite(x) and 0<=x<=1 for x in packet.beam_uv):
            raise ValueError("Invalid measured range or beam coordinate")
        prediction = predict_range(delayed_position, delayed_quaternion, packet.beam_uv, self.covariance)
        if not isinstance(prediction,dict) or prediction.get('qualified') is not True:
            self.rejections.append({"t_s": now_s, "sample_t_s":packet.sample_t_s,
                "reason": "unqualified estimated CAD association", "diagnostic":prediction.get('diagnostic') if isinstance(prediction,dict) else None})
            return False
        expected, normal, beam = (prediction[key] for key in ('expected_m','normal_world','beam_world'))
        if not torch.isfinite(torch.cat((expected.reshape(1),normal,beam))).all():
            raise ValueError("Nonfinite qualified CAD association")
        cosine = torch.dot(normal, beam)
        innovation = packet.range_m - expected
        if abs(float(cosine)) < self.settings["minimum_range_incidence_cos"] or abs(float(innovation)) > self.settings["maximum_range_innovation_m"]:
            self.rejections.append({"t_s": now_s, "reason": "range correspondence/innovation rejected", "innovation_m": float(innovation)})
            return False
        h = -normal/cosine
        measurement_variance = prediction['measurement_variance_m2']
        if not math.isfinite(measurement_variance) or measurement_variance<self.settings['range_sigma_m']**2:
            raise ValueError('CAD provider reduced registered measurement noise')
        denominator = torch.dot(h,self.covariance@h)+measurement_variance
        if abs(float(innovation))>self.settings['range_innovation_sigma_multiplier']*math.sqrt(float(denominator)):
            self.rejections.append({'t_s':now_s,'reason':'range statistical innovation rejected','innovation_m':float(innovation)})
            return False
        gain = self.covariance@h/denominator
        self.position += gain*innovation
        identity = torch.eye(3,device=self.position.device)
        correction = identity-gain[:,None]*h[None,:]
        self.covariance = correction@self.covariance@correction.T+gain[:,None]*gain[None,:]*measurement_variance
        self.range_updates += 1
        return True

    def estimate(self):
        return {"position_m": self.position.clone(), "velocity_world_mps": self.velocity.clone(),
                "quaternion_wxyz": self.quaternion.clone(), "omega_body_radps": self.omega_body.clone(),
                "position_sigma_m": self.covariance.diagonal().clamp_min(0).sqrt(), "position_covariance_m2":self.covariance.clone(), "t_s": self.t_s,
                "provenance": "inertial/star-tracker measurements, declared initial prior and CAD/range updates"}


class CertifiedValves:
    """Published certified G3-frame allocations, applied in source +Y body frame."""
    def __init__(self, model, dt_s, device):
        if torch.device(device).type != "cuda" or model["schema"] != "jwst-thruster-allocation-v1":
            raise ValueError("Certified CUDA valve model required")
        self.model, self.dt_s = model, dt_s
        self.matrix_g3 = torch.tensor(model["wrench_body_per_valve"], dtype=torch.float64, device=device)
        self.basis = torch.tensor(model["axis_duty_cycles"], dtype=torch.float64, device=device)
        self.limits = torch.tensor(model["axis_limits"], dtype=torch.float64, device=device)
        self.thrust = torch.tensor(model["thrust_per_valve_n"], dtype=torch.float64, device=device)
        self.source_to_g3 = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]], dtype=torch.float64, device=device)
        axes = torch.eye(6, dtype=torch.float64, device=device).repeat_interleave(2, dim=0)
        axes[1::2] *= -1
        if not torch.allclose(self.basis @ self.matrix_g3.T, axes*self.limits[:,None], atol=1e-9, rtol=1e-7):
            raise ValueError("Published valve certificate residual")
        if not torch.isfinite(self.matrix_g3).all() or self.basis.min() < -1e-9 or self.basis.max() > 1+1e-9:
            raise ValueError("Nonfinite or infeasible valve model")
        self.matrix_source = torch.cat((self.source_to_g3.T@self.matrix_g3[:3], self.source_to_g3.T@self.matrix_g3[3:]))
        self.force_limit = float(self.limits[:6].min()*model["translation_share"]/math.sqrt(3))
        self.torque_limit = float(self.limits[6:].min()*(1-model["translation_share"])/math.sqrt(3))
        self.pulse_s = torch.maximum(torch.full_like(self.thrust, model["minimum_on_time_s"]), model["minimum_impulse_ns"]/self.thrust)
        if dt_s < float(self.pulse_s.max()):
            raise ValueError("Control interval shorter than a minimum pulse")
        delay = model["command_delay_s"]/dt_s
        self.delay_whole, self.delay_fraction = math.floor(delay), delay-math.floor(delay)
        self.queue = torch.zeros(self.delay_whole+2, len(model["names"]), device=device, dtype=torch.float64)
        self.residual = torch.zeros_like(self.thrust)
        self.fuel_kg = float(model["propellant_kg"])
        self.exhausted = False
        self.pending_fuel_kg = None
        self.pending_fraction = 0.

    def advance(self, wrench_source):
        request = wrench_source.to(dtype=torch.float64)
        request_g3 = torch.cat((self.source_to_g3@request[:3], self.source_to_g3@request[3:]))
        pairs = torch.stack((request_g3.clamp_min(0), (-request_g3).clamp_min(0)),dim=1).flatten()
        weights = pairs/self.limits
        weights /= weights.sum().clamp_min(1.)
        duty = (weights@self.basis).clamp(0.,1.)
        return self.advance_duty(duty)

    def advance_duty(self, duty, allowed=None, defer_fuel=False):
        """Apply finite delayed pulses; recheck the plume mask at actuation time."""
        if self.pending_fuel_kg is not None and self.pending_fraction<1.-1e-9:
            raise RuntimeError('Prior scheduled interval not fully integrated')
        self.pending_fuel_kg=None
        duty = duty.to(dtype=torch.float64).clamp(0.,1.)
        if allowed is not None:
            duty = duty*allowed
        self.queue[:-1] = self.queue[1:].clone()
        self.queue[-1] = duty
        delayed = (1-self.delay_fraction)*self.queue[-1-self.delay_whole]+self.delay_fraction*self.queue[-2-self.delay_whole]
        if allowed is not None:
            delayed = delayed*allowed
        requested = delayed*self.dt_s + torch.where(delayed > 0, self.residual, 0.)
        ticks = torch.minimum(torch.floor((requested+1e-8)/self.pulse_s), torch.floor((self.dt_s+1e-8)/self.pulse_s))
        on_time = ticks*self.pulse_s
        fuel = float((on_time*self.thrust).sum()/(self.model["specific_impulse_s"]*9.80665))
        if fuel > self.fuel_kg:
            self.exhausted = True
        if self.exhausted:
            on_time.zero_(); fuel = 0.
        if defer_fuel:
            self.pending_fuel_kg=fuel;self.pending_fraction=0.
        else:self.fuel_kg -= fuel
        self.residual = (requested-on_time).clamp_min(0.)
        if self.exhausted:
            self.residual.zero_()
        physical = self.matrix_source@(on_time/self.dt_s)
        return physical.to(dtype=torch.float32), {"proposed_duty": duty, "delayed_duty": delayed,
                                                 "on_time_s": on_time, "scheduled_fuel_kg":fuel,
                                                 "fuel_used_kg":0. if defer_fuel else fuel, "fuel_remaining_kg": self.fuel_kg}

    def commit_integrated_fraction(self,fraction):
        """Charge only the portion of the mean-wrench interval actually stepped."""
        if self.pending_fuel_kg is None or fraction<=0 or self.pending_fraction+fraction>1.+1e-9:
            raise ValueError('Invalid scheduled actuation fuel commit')
        self.fuel_kg-=self.pending_fuel_kg*fraction
        self.pending_fraction=min(1.,self.pending_fraction+fraction)


class ConstrainedFlightController:
    def __init__(self, settings, mass_kg, inertia_source, observation_kind="estimated"):
        self.settings, self.mass, self.inertia = settings, mass_kg, inertia_source
        if observation_kind not in ("estimated", "simulator_ground_truth_reference"):
            raise ValueError("Declare estimated or simulator-ground-truth controller input")
        self.observation_kind = observation_kind

    def command(self, estimate, goal_position, look_at, valves):
        p, v, q, omega = (estimate[k] for k in ("position_m","velocity_world_mps","quaternion_wxyz","omega_body_radps"))
        if estimate["provenance"].startswith("ground truth") and self.observation_kind != "simulator_ground_truth_reference":
            raise ValueError("Estimated-flight controller received a truth estimate")
        r = rotation(q)
        error = goal_position-p
        velocity_goal = error*self.settings["position_gain_per_s"]
        velocity_goal *= min(1.,self.settings["cruise_speed_mps"]/max(1e-12,float(torch.linalg.vector_norm(velocity_goal))))
        force_world = self.mass*self.settings["velocity_gain_per_s"]*(velocity_goal-v)
        force_source = r.T@force_world
        force_source *= min(1.,valves.force_limit/max(1e-12,float(torch.linalg.vector_norm(force_source))))
        desired_forward = look_at-p
        desired_forward /= torch.linalg.vector_norm(desired_forward).clamp_min(1e-9)
        forward = r[:,1]
        axis_world = torch.cross(forward,desired_forward,dim=0)
        # Fix the otherwise unobserved roll using projected world +Z.
        up_goal = torch.tensor(self.settings.get("roll_reference_world",[0.,0.,1.]),device=p.device)
        up_goal -= torch.dot(up_goal,desired_forward)*desired_forward
        up_goal /= torch.linalg.vector_norm(up_goal).clamp_min(1e-9)
        roll_world = torch.dot(torch.cross(r[:,2],up_goal,dim=0),forward)*forward
        attitude_error = r.T@(axis_world+roll_world)
        torque = self.inertia@(self.settings["attitude_gain_per_s2"]*attitude_error-self.settings["angular_damping_per_s"]*omega)
        torque *= min(1.,valves.torque_limit/max(1e-12,float(torch.linalg.vector_norm(torque))))
        intervention = None
        uncertainty = float(torch.linalg.vector_norm(estimate["position_sigma_m"]))
        lower_radius = float(torch.linalg.vector_norm(p))-self.settings["uncertainty_multiplier"]*uncertainty
        if lower_radius < self.settings["controller_keepout_radius_m"]:
            outward = p/torch.linalg.vector_norm(p).clamp_min(1e-9)
            force_source = r.T@(outward*valves.force_limit)
            intervention = "uncertainty-aware keepout retreat"
        return torch.cat((force_source,torque)), {"intervention":intervention,
                 "goal_error_m":float(torch.linalg.vector_norm(error)), "estimated_lower_radius_m":lower_radius,
                 "pointing_error_rad":float(torch.acos(torch.dot(forward,desired_forward).clamp(-1.,1.)))}
