"""Shared BC tensor flight loop and bounded telemetry buffering, independent of Isaac scene assembly.

The task/controller/scheduler evaluate a complete batch on device. Only lifecycle decisions, native contact
callbacks and bounded recording batches cross to the host. Scalar writers and acceptance formulas are reused.
The default controller is the learning teacher (GuidedScriptedFlightController): Scripted on Total rows, following
the environment's viewpoint guidance on rows flying an exported viewpoint goal.
"""
from types import SimpleNamespace
import time

import torch

from autonomous.behavior_cloning.flight_cases import (
    BatchScenarioScheduler, BUDGET_FAILURES, CYCLE_NAMES, maneuver_budget_status,
)
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.behavior_cloning.workflow_checkpoint import raise_if_stopping
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.parameter_settings import BatchedFlightConfig, CONTROLLER_NAMES
from autonomous.evaluation.recorder import build_telemetry_row


def run_batch_flights(task, initial, missions, policies, plans, limits, writers, hooks, controls, physics_step,
                      *, controller=None, learning=None, retire_rows=None, viewpoint_table=None):
    """Execute one independently seeded episode per row; never reset a finished physical body.

    physics_step receives GPU force/torque arrays and returns a GPU TargetRelativeState plus real contact flags.
    retire_rows freezes completed native bodies after their final state has been recorded.
    viewpoint_table is the scene's loaded table when plans fly viewpoint goals (the task then needs viewpoint_camera).
    Writers/hooks are owned by the caller, which closes partial output on any failure.
    """
    count, device = task.num_envs, task.device
    policy = BatchedFlightConfig(policies, (*CONTROLLER_NAMES, "braking_distance_m", "safety_speed_fraction"), device)
    controller = controller or GuidedScriptedFlightController(task.mission_cfg, policy)
    scheduler = BatchScenarioScheduler(plans, AcceptanceLimits(**limits), device, task.step_dt,
                                       viewpoint_table=viewpoint_table)
    active = torch.ones(count, dtype=torch.bool, device=device)
    state = initial
    buffer = []
    finished = set()
    last_poll = 0.
    step = 0
    # Stage 1 search cases end once the whole task is complete. The host assessment decides from recorded rows, so
    # rows are flushed every step while such a case is in the batch; the end step never depends on batch neighbours.
    end_on_completion = [bool(plan["scenarios"][0].get("end_on_completion")) for plan in plans]
    flush_rows = 1 if any(end_on_completion) else 32

    def flush():
        """Bulk transfer numeric fields, then feed unchanged CPU recorders and assessment accumulators."""
        if not buffer:
            return
        items = list(buffer)
        buffer.clear()
        if learning is not None:
            learning.flush()
        tensors = {name: torch.stack([item[0][name] for item in items]).cpu().numpy()
                   for name, value in items[0][0].items() if torch.is_tensor(value)}
        masks = torch.stack([item[1] for item in items]).cpu().numpy()
        for tick, (telemetry, _) in enumerate(items):
            values = {name: tensors[name][tick] if name in tensors else value for name, value in telemetry.items()}
            for index in masks[tick].nonzero()[0]:
                row = build_telemetry_row(values, backend="isaac_physx", index=int(index))
                row.update(episode_id=1, seed=plans[index]["scenarios"][0]["seed"],
                           control_mode="automatic", manual_assisted=False)
                if learning is not None:
                    hooks[index].after_step(row["step"], row, batch_recorded=learning.recording)
                else:
                    hooks[index].after_step(row["step"], row)
                reference = scheduler.reference[index]
                budget = maneuver_budget_status(reference.base_steps, row["step"],
                    int(values["batch_maneuver_steps"][index]), reference.hard_cap,
                    CYCLE_NAMES[int(values["batch_cycle"][index])], BUDGET_FAILURES[int(values["batch_failure"][index])])
                writers[index].append(row, flight_budget=budget)
        buffer.clear()

    try:
        while len(finished) < count:
            if time.monotonic() - last_poll >= .2:
                raise_if_stopping()
                if any(control.stop_requested for control in controls):
                    raise InterruptedError("BC batch interrupted; partial flights are not scored")
                for index, control in enumerate(controls):
                    if index not in finished and not control.checkpoint(writers[index]):
                        raise InterruptedError("BC batch stopped; partial flights are not scored")
                last_poll = time.monotonic()
            task.set_episode_step_limit(scheduler.before_step(task, state, active), active_mask=active)
            observation = task.build_policy_observation(state)
            inputs = task.get_controller_inputs(observation, state)
            action = controller.act(**inputs)
            if learning is not None:
                action = learning.before_action(inputs, action, active, scheduler.total_steps,
                                                polar_cap=task.attitude_polar_cap)
            action = torch.where(active[:, None], action, 0.)
            forces, torques = task.prepare_action(action, state=state)
            forces, torques = forces * active[:, None], torques * active[:, None]
            next_state, contact = physics_step(forces, torques)
            # Completed rows retain their final observed state; other rows never inherit their resets or clocks.
            state = TargetRelativeState(*[torch.where(active[:, None], new, old) for new, old in zip(
                (next_state.position_m, next_state.quaternion_xyzw,
                 next_state.linear_velocity_mps, next_state.angular_velocity_radps),
                (state.position_m, state.quaternion_xyzw, state.linear_velocity_mps, state.angular_velocity_radps))])
            task.update_collision_observation(contact & active, True)
            step += 1
            _, terminated, truncated = task.step(
                state, scheduler.total_steps + active.long(), step_id=step, active_mask=active if finished else None)
            if learning is not None:
                learning.after_physics()
            telemetry = task.get_last_telemetry()
            scheduler.after_step(telemetry, active)
            telemetry.update(batch_maneuver_steps=scheduler.maneuver_steps.clone(), batch_cycle=scheduler.cycle.clone(),
                             batch_failure=scheduler.failure.clone())
            buffer.append((telemetry, active.clone()))
            done = active & (terminated | truncated | (scheduler.failure != 0))
            # One small lifecycle transfer; kinematics/control/coverage never take this route.
            status = torch.stack((done, scheduler.invalid_command), dim=1).cpu().numpy()
            if status[:, 1].any():
                raise RuntimeError("Scheduled batch command rejected or overlapped an unfinished maneuver")
            if len(buffer) >= flush_rows or status[:, 0].any():
                flush()
            ended = [int(index) for index in status[:, 0].nonzero()[0]]
            completed = [index for index in range(count) if end_on_completion[index] and index not in finished
                         and index not in ended and hooks[index].assessment.task_complete]
            for index in ended + completed:
                scheduler.finish(index, True, task_complete=index in completed)
                hooks[index].scenario_scheduler = scheduler.reference[index]
                hooks[index].end_episode(True)
                writers[index].flight_budgets["1"] = scheduler.reference[index].budget_status()
                writers[index].end_episode(reason=scheduler.reference[index].end_reason)
                result = writers[index].finish(state="completed")
                recorded_controller = (SimpleNamespace(policy_cfg=policies[index])
                                       if hasattr(controller, "policy_cfg") else controller)
                hooks[index].write_assessment(result, recorded_controller, missions[index])
                if hasattr(hooks[index], "close"):
                    hooks[index].close("completed")
                finished.add(index)
            if ended + completed:
                rows = torch.as_tensor(ended + completed, device=device, dtype=torch.long)
                if retire_rows is not None:
                    retire_rows(rows, state)
                done[rows] = True
            active &= ~done
    finally:
        # Retain valid buffered steps even when native physics, stop, or assessment fails.
        flush()
