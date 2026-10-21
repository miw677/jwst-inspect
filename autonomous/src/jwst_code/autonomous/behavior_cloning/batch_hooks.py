"""Device-side BC feature, teacher-label and recovery lifecycles for the shared batch flight loop.

The existing encoder, guided Scripted teacher, recovery constants and demonstration writer remain the owners of
their contracts. This module batches independent recovery counters; it does not implement flight or safety rules.
Only random burst events and bounded, physically completed sample blocks cross to the CPU.
"""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import torch

from autonomous.behavior_cloning.bc_model import FeatureEncoder, mission_contract
from autonomous.behavior_cloning.p2_collect_demonstrations import RECOVERY_POLICY, goal_finishing
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.flight_math import compute_camera_pointing
from autonomous.environment.parameter_settings import BatchedFlightConfig, CONTROLLER_NAMES


class BatchRecoveryPerturbation:
    """Vectorize the existing recovery policy while preserving each case's Python RNG event sequence."""

    def __init__(self, missions, scenarios, device):
        self.missions, self.device = missions, torch.device(device)
        plans = [case.get("recovery_perturbation", {}) for case in scenarios]
        self.seeds = [int(plan.get("seed", case.get("seed", 0))) for plan, case in zip(plans, scenarios)]
        self.random = [random.Random(seed) for seed in self.seeds]
        self.enabled = torch.tensor([bool(plan.get("enabled", False)) for plan in plans], device=device)
        self.any_enabled = any(plan.get("enabled", False) for plan in plans)
        self.spacing = math.ceil(RECOVERY_POLICY["burst_steps"] / RECOVERY_POLICY["inspection_fraction"])
        self.next_inspection_step = torch.tensor(
            [self.spacing + rng.randint(0, 100) for rng in self.random], device=device)
        for name in ("inspection_steps", "perturbed_steps", "stable_steps", "clean_steps", "remaining", "burst_steps"):
            setattr(self, name, torch.zeros(len(missions), dtype=torch.long, device=device))
        self.direction = torch.zeros((len(missions), 3), device=device)
        self.bursts = [[] for _ in missions]
        self.pending = None

    @torch.inference_mode()
    def apply(self, inputs, action, active, steps):
        """Return perturbed commands; teacher targets remain unchanged and no counter commits before physics."""
        if self.pending is not None:
            raise RuntimeError("Commit batch recovery after each successful physics step")
        mission = self.missions[0]
        inspection = active & (inputs["flight_phase"].reshape(-1) == int(MissionPhase.INSPECT))
        if not self.any_enabled:
            self.pending = (inspection, torch.zeros_like(active), active.clone())
            return action.detach().clone().clamp_(-1, 1)
        observation = inputs["observation"]
        distance = observation[:, :3].norm(dim=1) * mission.max_range_m
        speed = observation[:, 7:10].norm(dim=1) * mission.velocity_limit_mps
        angular = observation[:, 10:13].norm(dim=1) * mission.angular_velocity_limit_radps
        _, _, aligned = compute_camera_pointing(observation[:, 3:7], inputs["pointing_direction"],
                                                mission.camera_alignment_tolerance_deg)
        # Rows dwelling at a viewpoint goal are never pushed: a burst there would only spoil the arrival.
        inspection_window = inspection & ~goal_finishing(inputs, mission)
        stable = (self.enabled & inspection_window & (self.remaining == 0)
                  & (self.inspection_steps >= self.next_inspection_step)
                  & ((distance - mission.standoff_m).abs() <= mission.standoff_tolerance_m)
                  & (speed <= mission.velocity_limit_mps) & aligned
                  & (angular <= mission.angular_velocity_limit_radps))
        self.stable_steps = torch.where(active, torch.where(stable, self.stable_steps + 1, 0), self.stable_steps)
        self.remaining = torch.where(active & ~inspection, 0, self.remaining)
        earned = torch.floor((self.inspection_steps + inspection.long())
                             * RECOVERY_POLICY["inspection_fraction"])
        start = (active & stable & (self.remaining == 0)
                 & (self.stable_steps >= RECOVERY_POLICY["stable_steps"])
                 & (self.clean_steps >= RECOVERY_POLICY["minimum_clean_steps"])
                 & (earned - self.perturbed_steps >= RECOVERY_POLICY["burst_steps"]))
        # Preserve random.gauss's cached draw and randint ordering exactly; no per-row state copy is needed.
        starts = start.nonzero().flatten().cpu().tolist()
        if starts:
            previous_lengths = self.burst_steps[starts].cpu().tolist()
            for index, length in zip(starts, previous_lengths):
                if self.bursts[index]:
                    self.bursts[index][-1]["steps"] = length
            self.burst_steps[starts] = 0
            vectors = torch.tensor([[self.random[index].gauss(0, 1) for _ in range(3)] for index in starts],
                                   device=action.device, dtype=action.dtype)
            vectors = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.direction = self.direction.to(action)
            self.direction[starts] = vectors
            self.remaining[starts] = RECOVERY_POLICY["burst_steps"]
            event_steps = steps[starts].cpu().tolist()
            directions = vectors.cpu().tolist()
            for index, step, direction in zip(starts, event_steps, directions):
                self.bursts[index].append({"start_step": step, "steps": 0, "direction_world": direction,
                    "requested_force_n": self.missions[index].max_thrust_n * RECOVERY_POLICY["force_fraction"]})
        perturb = active & inspection_window & self.enabled & (self.remaining > 0)
        executed = action.detach().clone()
        executed[:, :3] += self.direction.to(action) * perturb[:, None] * RECOVERY_POLICY["force_fraction"]
        executed.clamp_(-1, 1)
        self.pending = (inspection, perturb, active.clone())
        return executed

    @torch.inference_mode()
    def after_step(self):
        """Commit device counters after physics; advance CPU RNG only for successfully completed bursts."""
        if self.pending is None:
            raise RuntimeError("Batch recovery has no pending physical step")
        inspection, perturb, active = self.pending
        self.inspection_steps += inspection.long()
        self.perturbed_steps += perturb.long()
        self.burst_steps += perturb.long()
        self.remaining -= perturb.long()
        self.clean_steps = torch.where(active, torch.where(perturb, 0, self.clean_steps + 1), self.clean_steps)
        self.stable_steps = torch.where(perturb, 0, self.stable_steps)
        completed = ((perturb & (self.remaining == 0)).nonzero().flatten().cpu().tolist()
                     if self.any_enabled else [])
        if completed:
            offsets = torch.tensor([self.spacing + self.random[index].randint(0, 100) for index in completed],
                                   device=self.device)
            self.next_inspection_step[completed] = self.inspection_steps[completed] + offsets
        self.pending = None

    def summary(self, index):
        """Produce the scalar writer's unchanged recovery report, including partial completed bursts."""
        inspection = int(self.inspection_steps[index])
        perturbed = int(self.perturbed_steps[index])
        events = [dict(event) for event in self.bursts[index]]
        if events:
            events[-1]["steps"] = int(self.burst_steps[index])
        bursts = [event for event in events if event["steps"]]
        return {"enabled": bool(self.enabled[index]), "seed": self.seeds[index], "policy": dict(RECOVERY_POLICY),
                "inspection_steps": inspection, "perturbed_steps": perturbed, "burst_count": len(bursts),
                "bursts": bursts}


class BatchLearningHooks:
    """Encode and label whole device batches, transferring only completed bounded sample blocks."""

    def __init__(self, hooks, missions, policies, device):
        self.hooks = hooks
        self.recording = any(hook.demonstrations is not None for hook in hooks)
        self.encoder = self.teacher = self.recovery = None
        self.pending, self.buffer = None, []
        if not self.recording:
            return
        if not all(hook.demonstrations is not None for hook in hooks):
            raise ValueError("A recording batch requires the same data contract for every row")
        if any(mission_contract(mission) != mission_contract(missions[0]) for mission in missions[1:]):
            raise ValueError("BC recorded batch missions have different physical/feature contracts")
        self.encoder = FeatureEncoder(missions[0], validate_on_device=True)
        dagger = [hook.dagger_teacher is not None for hook in hooks]
        if any(dagger) and not all(dagger):
            raise ValueError("Teacher collection and DAgger cannot share a recording batch")
        if all(dagger):
            teacher_policies = [hook.dagger_teacher.policy_cfg for hook in hooks]
            teacher_cfg = BatchedFlightConfig(teacher_policies,
                (*CONTROLLER_NAMES, "braking_distance_m", "safety_speed_fraction"), device)
            self.teacher = GuidedScriptedFlightController(missions[0], teacher_cfg)
        else:
            self.recovery = BatchRecoveryPerturbation(missions,
                [hook.plan["scenarios"][0] for hook in hooks], device)
            for index, hook in enumerate(hooks):
                hook.recovery = SimpleNamespace(summary=lambda index=index: self.recovery.summary(index))

    @torch.inference_mode()
    def before_action(self, inputs, action, active, steps, *, polar_cap=None):
        """Capture the pre-action policy inputs and labels; the perturbed command reaches physics unchanged.

        polar_cap is the environment's (N,) attitude_polar_cap of this step; None records no pole-cap rows.
        """
        if not self.recording:
            return action
        if self.pending is not None:
            raise RuntimeError("Batch demonstration sample has no successful physical step")
        packed = self.encoder.pack(inputs)
        if self.teacher is not None:
            self.teacher.reset()    # DAgger labels are memoryless, as in isaac_learning.record_action
        label = self.teacher.act(**inputs) if self.teacher is not None else action
        executed = self.recovery.apply(inputs, action, active, steps) if self.recovery is not None else action
        polar_cap = torch.zeros_like(active) if polar_cap is None else polar_cap.to(active.device, torch.bool)
        self.pending = (packed, label.detach().clone(), inputs["flight_phase"].clone(), steps.clone(), active.clone(),
                        polar_cap.clone())
        return executed

    def after_physics(self):
        """Commit only physical successes; exceptions leave the final pending pair unrecorded."""
        if not self.recording:
            return
        if self.pending is None:
            raise RuntimeError("Batch physical step has no pre-action sample")
        self.buffer.append(self.pending)
        self.pending = None
        if self.recovery is not None:
            self.recovery.after_step()

    def flush(self):
        """Copy a whole completed block and let the existing writer enforce shard/schema invariants."""
        if not self.buffer:
            return
        arrays = [torch.stack([item[column] for item in self.buffer]).cpu().numpy() for column in range(6)]
        inputs, actions, phases, steps, masks, polar_cap = arrays
        for index, hook in enumerate(self.hooks):
            selected = masks[:, index]
            if selected.any():
                hook.demonstrations.append_encoded_block(inputs=inputs[selected, index],
                    actions=actions[selected, index], phases=phases[selected, index], steps=steps[selected, index],
                    polar_cap=polar_cap[selected, index])
        self.buffer.clear()
