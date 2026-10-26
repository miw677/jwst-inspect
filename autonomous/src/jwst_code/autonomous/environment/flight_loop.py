"""Drive the shared flight lifecycle without owning physics or task-state calculations.

All entrypoints use this order: input boundary, capture, policy/action collection, physical step,
terminal snapshot and durable recording. Platform services are supplied by the native adapter.
"""
from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from autonomous.evaluation.recorder import build_telemetry_row


def run_inspection(
    args: Any, environment: Any, controller: Any, recorder: Any, *, control: Any,
    on_episode_start: Callable[..., Any] | None = None, on_step_start: Callable[..., Any] | None = None,
    on_step_end: Callable[..., Any] | None = None, on_episode_end: Callable[..., Any] | None = None,
    on_action: Callable[..., Any] | None = None, scenario_scheduler: Any = None,
    action_transform: Callable[..., Any] | None = None,
    manual_controller=None, lighting=None, on_transition_start: Callable[..., Any] | None = None,
    on_episode_recorded: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Drive an engine-backed environment through episodes with optional platform callbacks.

    The supplied environment accepts actions and advances physics; its adapter delegates task evaluation to
    InspectionEnvironment. All callbacks complete synchronously: pre-action capture finishes before policy
    input and physics, and post-action recording links that image to its resulting state. Callbacks never
    replace policy observations or navigation history. on_transition_start is a passive record of the actual
    input and final command, including manual control; on_action remains the automated learning callback.
    on_episode_recorded runs only after the normal episode recorder flush, before the next physical reset.
    """
    if manual_controller is not None and any(
        callback is not None for callback in (scenario_scheduler, action_transform, on_action)
    ):
        raise ValueError("Manual controls cannot be combined with automated assessment or training collection")
    stopped = False
    for episode in range(1, args.episodes + 1):
        # Check stop/pause before beginning another episode.
        can_continue = control.command() != "stop"
        if can_continue and episode > 1:
            can_continue = control.checkpoint(recorder)
        if not can_continue:
            stopped = True
            break

        # Initialize the engine, platform hooks, abort schedule, policy and recorder in that order.
        seed = (scenario_scheduler.plan["scenarios"][episode - 1]["seed"]
                if scenario_scheduler is not None else args.seed + episode - 1)
        observation, _ = environment.reset(seed=seed)
        if on_episode_start is not None:
            ready = on_episode_start(episode, seed)
            if ready is False:
                stopped = True
                break
        abort_step = -1
        if args.abort_every > 0 and episode % args.abort_every == 0:
            abort_step = args.abort_trigger_step
        environment.set_abort_trigger_step(abort_step)
        controller.reset()
        if manual_controller is not None:
            manual_controller.reset()
        recorder.begin_episode()
        if scenario_scheduler is not None:
            scenario_scheduler.begin_episode(episode)

        step = 0
        while True:
            # A control checkpoint is a boundary where pause/stop can take effect before the next action.
            can_continue = control.checkpoint(recorder)
            if not can_continue:
                stopped = True
                break
            _consume_flight_command(control, environment, recorder, episode=episode,
                                    scenario_scheduler=scenario_scheduler, manual_controller=manual_controller)
            if scenario_scheduler is not None:
                scenario_scheduler.before_step(environment, step)
            if on_step_start is not None:
                on_step_start(episode, seed, step)

            inputs = environment.get_controller_inputs(observation)
            if manual_controller is not None:
                inputs, requests, held_input = _process_operator_input(
                    control, environment, controller, manual_controller, lighting,
                    episode=episode, observation=observation, inputs=inputs,
                )
            manual_active = manual_controller is not None and manual_controller.active
            if manual_active:
                environment.compensate_manual_step()
            recovery_active = (manual_controller is not None and
                               environment.flight_state().get("recovery_state") in ("retreat", "return"))
            if manual_active:
                action = manual_controller.manual_action(inputs, held_input, episode=episode)
            elif recovery_active:
                action = manual_controller.recovery_action(inputs)
            else:
                action = controller.act(**inputs)
            # Learning hooks receive the policy's own command: the clean teacher command under a collection
            # perturbation, the learner's command under DAgger (relabelled by the hook). The executed command
            # lives only in telemetry.
            policy_action = action
            if action_transform is not None:
                action = action_transform(episode, seed, step, inputs, policy_action)
            if on_action is not None:
                on_action(episode, seed, step, inputs, policy_action)
            if on_transition_start is not None:
                on_transition_start(episode, seed, step, inputs, action,
                                    control_mode="manual" if manual_active else
                                    "recovery" if recovery_active else "automatic")
            observation, _, terminated, truncated, _ = environment.step(action)
            step += 1
            episode_ended = bool(terminated[0].item()) or bool(truncated[0].item())
            # Isaac may already have reset the body here. Consume its preserved terminal snapshot exactly once
            # and use the same evidence for UI state and CSV, rather than publishing the newly reset task state.
            telemetry = environment.get_last_telemetry()
            row = build_telemetry_row(telemetry, backend=args.backend)
            if manual_controller is not None:
                if episode_ended:
                    flight = {key: row[key] for key in (
                        "phase", "step", "dt_s", "abort_id", "recovery_state", "recovery_id", "recovery_event",
                        "recovery_failure", "collision_detected", "collision_monitor_available", "safety_failed",
                    ) if key in row}
                    flight.update(available_commands=[],
                                  manual_steps=int(telemetry["manual_steps"][0]),
                                  automatic_steps=int(telemetry["automatic_steps"][0]))
                else:
                    flight = environment.flight_state()
                if recovery_active and flight.get("recovery_state") == "completed":
                    controller.reset()
                control.publish_operator({**control.operator_status, **manual_controller.status(), **flight,
                                          "enabled": not episode_ended,
                                          "active": manual_controller.active and not episode_ended,
                                          "state": "completed" if episode_ended else "running", "episode_id": episode,
                                          "lighting": lighting.status() if lighting is not None else {}},
                                         force=episode_ended or bool(requests) or flight.get("recovery_event") != "")

            row.update(episode_id=episode, seed=seed)
            row.update(control_mode="manual" if manual_active else "automatic",
                       manual_assisted=bool(manual_controller is not None and manual_controller.assisted))
            if row["manual_assisted"]:
                row["task_success"] = None
            if scenario_scheduler is not None:
                scenario_scheduler.after_step(row)
            if on_step_end is not None:
                on_step_end(step, action, row)
            record_inspection_artifacts(environment, recorder, episode)
            budget = scenario_scheduler.budget_status() if scenario_scheduler is not None else None
            if budget is None:
                recorder.append(row)
            else:
                recorder.append(row, flight_budget=budget)

            # Finish this episode before reaching the next control boundary.
            if episode_ended or budget is not None and budget["failure_reason"]:
                break

        # Preserve partial results on manual stop, otherwise finalize the completed episode.
        if scenario_scheduler is not None:
            scenario_scheduler.end_episode(not stopped)
        if on_episode_end is not None:
            on_episode_end(not stopped)
        failure = scenario_scheduler.failure_reason if scenario_scheduler is not None else None
        core = getattr(environment, "task", environment)
        if hasattr(core, "finish_inspection_tasks"):
            core.finish_inspection_tasks("stopped" if stopped else (failure or "terminated"))
        record_inspection_artifacts(environment, recorder, episode)
        recorder.end_episode(partial=stopped, reason="manual_stop" if stopped else failure)
        if on_episode_recorded is not None:
            on_episode_recorded(episode, not stopped)
        if stopped:
            break
    return recorder.finish(state="stopped" if stopped else "completed")


def _consume_flight_command(control, environment, recorder, *, episode, scenario_scheduler, manual_controller):
    """Apply one legal maneuver before scheduling or capture; retain the authoritative acknowledgement."""
    pending = getattr(control, "pending_flight_ack", None)
    if pending is not None:
        delivered = environment.flight_state().get("last_delivered_command")
        if (delivered and delivered.get("command") == pending["command"]
                and delivered.get("due_step_id") == pending["due_step_id"]):
            result = {**pending, **delivered, "queued": False}
            recorder.update_runtime(last_flight_command=result)
            control.publish_operator({**control.operator_status, "last_flight_command": result}, force=True)
            control.pending_flight_ack = None
    request = control.consume_flight_request()
    if request is not None:
        # Public episode IDs belong to this loop; native engines may perform extra automatic resets.
        if scenario_scheduler is not None:
            result = {"accepted": False, "command": request["command"],
                      "reason": "An automated scenario owns maneuvers; Pause/Stop remain available"}
        elif int(request["episode_id"]) != episode:
            result = {"accepted": False, "command": request["command"], "reason": "Episode changed"}
        else:
            parameters = ({"parameters": request["parameters"]}
                          if request["command"] in {"inspection_task", "region_history"} else {})
            result = environment.request_flight_command(request["command"], abort_id=request["abort_id"], **parameters)
        recorder.update_runtime(last_flight_command={"id": request["id"], **result})
        if request["command"] in {"inspection_task", "region_history"}:
            record_inspection_artifacts(environment, recorder, episode, flush=True)
            ack = {"id": request["id"], **result}
            control.pending_flight_ack = ack if result.get("queued") else None
            control.publish_operator({**control.operator_status, **environment.flight_state(),
                                      "last_flight_command": ack}, force=True)
        if result.get("accepted") and manual_controller is not None:
            manual_controller.release()
            environment.set_manual_control(False)


def record_inspection_artifacts(environment, recorder, episode=None, *, flush=False):
    """Persist lazy geometry and task identities, including two commands before a measured control row."""
    core = getattr(environment, "task", environment)
    planner = getattr(core, "segment_planner", None)
    regional = getattr(core, "regional", None)
    observer = getattr(regional, "observer", None)
    if observer is not None and hasattr(recorder, "record_surface_samples"):
        revision = (id(observer.geometry), id(planner), getattr(planner, "candidate_revision", 0))
        if getattr(recorder, "_regional_geometry_revision", None) != revision:
            recorder.record_surface_samples(observer.geometry, planner)
            recorder._regional_geometry_revision = revision
    if episode is not None and planner is not None and hasattr(recorder, "record_inspection_tasks"):
        recorder.record_inspection_tasks(episode, core.get_inspection_history(), flush=flush)


def _process_operator_input(control, environment, controller, manual_controller, lighting, *,
                            episode, observation, inputs):
    """Apply reset, mode and lighting requests before selecting this step's manual or automatic action."""
    if control.motion_reset:
        if manual_controller.active:
            manual_controller.handle("brake", {}, inputs)
        control.motion_reset = False
    if manual_controller.active and not manual_controller.can_take_over(inputs):
        manual_controller.release()
        environment.set_manual_control(False)
        controller.reset()
    requests, held_input = control.operator_requests()
    for operator_request in requests:
        accepted, reason = False, ""
        try:
            if (operator_request.get("episode_id") != episode
                    or time.time() - operator_request.get("at", 0) > 10):
                raise ValueError("Operator request expired or episode changed")
            command = operator_request["command"]
            parameters = operator_request["parameters"]
            if command in {"lighting", "reset_lighting"}:
                if lighting is None:
                    raise ValueError("Lighting controls are unavailable")
                lighting.apply(command, parameters)
            else:
                if command == "automatic":
                    result = environment.request_manual_recovery()
                    if not result.get("accepted"):
                        raise ValueError(result.get("reason", "Recovery is unavailable"))
                if manual_controller.handle(command, parameters, inputs):
                    controller.reset()
                environment.set_manual_control(manual_controller.active)
                inputs = environment.get_controller_inputs(observation)
            accepted = True
        except (ValueError, KeyError) as exc:
            reason = str(exc)
        control.acknowledge_operator(operator_request, accepted=accepted, reason=reason)
    return inputs, requests, held_input
