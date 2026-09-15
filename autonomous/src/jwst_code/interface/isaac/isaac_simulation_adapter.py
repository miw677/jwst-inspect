"""Connect task, policy, recording and capture to an already running Isaac application.

The standalone launcher owns application startup/shutdown; a seat supplies an existing Kit app.
Both use run_inspection() for episode/step order and the core environment for all flight decisions.
The shared adapter yields None for an update checkpoint or (capture, options) for a pre-action image.
Its drivers send capture results back, or throw errors back so the same cleanup path handles them.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

from autonomous.environment.inspection_environment import run_inspection
from autonomous.evaluation.recorder import FlightRunRecorder
from interface.policy_registry import load_policy_module
from interface.dashboard.dashboard_flights import FlightControl
from interface.isaac.isaac_camera_display import (
    capture_viewport_frame, select_overview_camera, warmup_overview_steps,
)


# ========================================================================================================
# INPUT VALIDATION AND OUTPUT LOCATIONS
# ========================================================================================================
_UNRESOLVED_CONFIG = object()  # None means preparation completed without a JSON configuration file.


def prepare_run_arguments(args: argparse.Namespace) -> dict | None:
    """Apply JSON overrides and validate the selected policy once; return the resolved config or None.

    The standalone launcher prepares inputs before starting Isaac and passes this result to the runtime.
    Direct adapter callers and seat requests use the same preparation at their execution entry point.
    Each integration delegates model-file checks to its core controller.
    """
    from interface.dashboard.dashboard_config import apply_to_args

    run_config = apply_to_args(args)
    policy = load_policy_module(args.controller, "isaac")
    args.checkpoint = policy.resolve_checkpoint(args.checkpoint)
    return run_config


def _configure_output_paths(args: argparse.Namespace) -> None:
    """Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths."""
    if not getattr(args, "run_id", ""):
        from datetime import datetime, timezone
        import uuid

        args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        args.out_dir = str(Path(args.out_dir) / args.run_id / "metrics")
    output_dir = Path(args.out_dir).expanduser().resolve()
    if not args.group2_storage_root:
        run_dir = output_dir.parent if output_dir.name == "metrics" else output_dir
        args.group2_storage_root = str(run_dir / "group2_capture")
        args.group2_retention_root = args.group2_retention_root or str(run_dir.parent)


# ========================================================================================================
# ENVIRONMENT CONFIGURATION AND OPTIONAL COMPONENTS
# ========================================================================================================
def _build_environment_config(args: argparse.Namespace, run_config):
    """Build one Isaac environment configuration from resolved options without creating the environment.

    Core configuration defines task timing/rules; display_speed changes only the render interval.
    Import native configuration only after the caller has started Isaac or entered the resident app.
    """
    from interface.dashboard.dashboard_config import mission_config
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnvCfg

    cfg = IsaacInspectionEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.render_interval = cfg.decimation * args.display_speed
    cfg.seed = args.seed
    cfg.scene_source = args.scene_source
    cfg.mission = replace(cfg.mission, episode_length_steps=args.max_steps)
    if run_config:
        cfg.mission = mission_config(cfg.mission, run_config)
    cfg.episode_length_s = args.max_steps * cfg.mission.dt_s
    cfg.scene_usd_path = str(Path(args.scene_usd).expanduser().resolve())
    cfg.group1_scene_usd_path = str(Path(args.group1_scene_usd).expanduser().resolve())
    cfg.target_usd_path = str(Path(args.target_usd).expanduser().resolve()) if args.target_usd else ""
    if cfg.scene_source == "group1" and cfg.target_usd_path:
        raise ValueError("--target-usd is only valid with --scene-source=simple")
    return cfg


def _create_group2_capture(environment, args: argparse.Namespace, run_config, *, cooperative: bool):
    """Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None.

    Group2Capture owns the camera, Factory and image storage. Close it if metadata setup fails before
    returning ownership to the shared run's cleanup block. No observation or flight decision is changed here.
    """
    if not args.group2_factory_root:
        return None
    from interface.group2.group2_capture import Group2Capture

    storage_options = {}
    if run_config:
        storage_options = {
            "cadence_steps": args.group2_capture_every, "archive_enabled": run_config["capture"]["archive"],
        }
    capture = Group2Capture(
        factory_root=args.group2_factory_root, out_dir=args.out_dir,
        scene_metadata=args.scene_metadata, snapshot=environment.get_capture_snapshot,
        resolution=args.group2_resolution, pt_spp=args.group2_pt_spp,
        storage_root=args.group2_storage_root, save_mode=args.group2_save_mode,
        retention_root=args.group2_retention_root, keep_episodes=args.group2_keep_episodes,
        cooperative=cooperative, **storage_options,
    )
    try:
        args.runtime_metadata["group2_capture"] = {
            "output": str(capture.output), "every_steps": args.group2_capture_every,
            "resolution": list(args.group2_resolution), "pt_spp_requested": args.group2_pt_spp,
            "state_source": "truth", "model_inference": False,
            "backend": "independent_viewport_capture",
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "flight_guides_in_rgb": False,
            "image_storage_root": str(capture.storage.root),
            "image_retention_root": args.group2_retention_root or None,
            "save_mode": args.group2_save_mode, "keep_episodes_per_mode": args.group2_keep_episodes,
        }
    except BaseException:
        capture.close()
        raise
    return capture


# ========================================================================================================
# OVERVIEW WARM-UP AND RECORDED READINESS
# ========================================================================================================
def _warmup_overview_steps(viewport, environment, recorder, control):
    """Yield display updates until the overview is ready; record readiness/error and return False on stop."""
    if viewport is None:
        return True
    recorder.update_runtime(viewport_ready=False, viewport_state="warming_up")
    try:
        ready = yield from warmup_overview_steps(
            viewport, environment.get_capture_snapshot, keep_waiting=lambda: control.command() != "stop",
        )
        if not ready:
            recorder.update_runtime(viewport_ready=False, viewport_state="stopped")
            return False
        recorder.update_runtime(viewport_ready=True, viewport_state="ready")
        print(f"VIEWPORT READY camera={viewport.camera_path} rendered_frames=2", flush=True)
        return True
    except Exception as exc:
        recorder.update_runtime(viewport_ready=False, viewport_state="error", viewport_error=str(exc))
        raise


def _warmup_overview(viewport, environment, recorder, control):
    """Drive overview warm-up synchronously using Kit updates, returning the shared readiness result."""
    import omni.kit.app
    from interface.isaac.isaac_camera_display import drive_updates

    warmup_steps = _warmup_overview_steps(viewport, environment, recorder, control)
    return drive_updates(warmup_steps, omni.kit.app.get_app().update)


# ========================================================================================================
# SHARED RUN: ASSEMBLY, EPISODE CALLBACKS AND RESOURCE CLEANUP
# ========================================================================================================
def _run_simulation_steps(args: argparse.Namespace, run_config):
    """Bind platform callbacks to the core loop and return the recorder's final result through the generator.

    Inputs are already prepared by the execution entry point; this generator does not read configuration files.
    Yield None for update checkpoints or (capture, options) for a pre-action image; receive the captured
    frame through send(). Failures/cancellation thrown by either driver finalize records and release resources.
    """
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnv

    cooperative = str(getattr(args, "backend", "")).endswith("_seat")
    cfg = _build_environment_config(args, run_config)
    control = group2_capture = recorder = None
    environment = IsaacInspectionEnv(cfg=cfg)
    try:
        # Protect all setup after native environment creation, including metadata and output directories.
        if cooperative:
            # Kit owns app updates in a seat; the environment must only advance the requested physics step.
            environment.render_enabled = False
        args.scene_metadata = environment.get_scene_metadata()
        args.runtime_metadata = {
            "controller": args.controller, "observation_source": args.observation_source,
            "display_speed": args.display_speed, "render_interval_physics_steps": cfg.sim.render_interval,
            "coverage_patches": environment.mission_cfg.coverage_patches,
            "view_candidates": environment.mission_cfg.view_candidates,
            "camera_pointing_target": "visual_target_center_m",
            "camera_alignment_tolerance_deg": environment.mission_cfg.camera_alignment_tolerance_deg,
        }
        _configure_output_paths(args)
        control = FlightControl(args.out_dir)
        policy = load_policy_module(args.controller, "isaac")
        controller, policy_metadata = policy.create_controller(environment, args)
        args.runtime_metadata.update(policy_metadata)

        # Display owns camera/frame synchronization; this adapter publishes readiness and pause hooks.
        viewport = select_overview_camera(args.scene_metadata)
        if viewport is not None:
            from interface.isaac.isaac_camera_display import live_pause

            control.pause_context = lambda: live_pause(
                viewport, environment.get_capture_snapshot, cooperative=cooperative,
            )
        args.runtime_metadata.update(
            viewport_ready=False, viewport_state="warming_up" if viewport is not None else "unavailable",
        )
        group2_capture = _create_group2_capture(environment, args, run_config, cooperative=cooperative)
        recorder = FlightRunRecorder(args, environment.mission_cfg)
        from interface.isaac.isaac_camera_display import render_only_update

        # Callbacks share only the current capture and one-shot diagnostic flag, not policy/task state.
        captured_frame = None
        diagnostic_saved = False

        def on_episode_start(episode, seed):
            """Warm up the first episode's overview, then start its image archive; return False on warm-up stop."""
            if episode == 1 and viewport is not None:
                if cooperative:
                    ready = yield from _warmup_overview_steps(viewport, environment, recorder, control)
                else:
                    ready = _warmup_overview(viewport, environment, recorder, control)
                if not ready:
                    return False
            if group2_capture is not None:
                group2_capture.begin_episode(episode=episode, seed=seed)
            print(f"ISAAC reset episode={episode}/{args.episodes} seed={seed}", flush=True)
            return True

        def on_step_start(episode, seed, step):
            """Request a pre-action truth-state image at the configured cadence and retain its returned frame."""
            nonlocal captured_frame
            captured_frame = None
            if group2_capture is not None and step % args.group2_capture_every == 0:
                captured_frame = yield group2_capture, {
                    "episode": episode, "seed": seed, "step": step,
                    "dt_s": environment.step_dt, "true_state": environment.get_true_state(),
                    "phase": environment.flight_state()["phase"],
                }

        def on_step_end(step, action, row):
            """Optionally request one overview PNG and link the pre-action image to its action and resulting step."""
            nonlocal diagnostic_saved
            if args.capture_frame and not diagnostic_saved and step >= 10:
                capture_viewport_frame(viewport, args.capture_frame)
                diagnostic_saved = True
            if captured_frame is not None:
                action_values = action.detach().cpu().tolist()
                group2_capture.record_transition(captured_frame, action=action_values, telemetry=row)

        def on_episode_end(completed):
            """Finalize the current image archive, marking whether the episode completed or was stopped."""
            if group2_capture is not None:
                group2_capture.end_episode(completed=completed)

        # Core code retains reset, policy, physics, telemetry and stop ordering for both entry points.
        return (yield from run_inspection(
            args, environment, controller, recorder, control=control,
            on_episode_start=on_episode_start, on_step_start=on_step_start,
            on_step_end=on_step_end, on_episode_end=on_episode_end,
            step_context=lambda: render_only_update(environment.sim), cooperative=cooperative,
        ))
    except BaseException as exc:
        if recorder is not None and not recorder.closed:
            recorder.finish(state="failed", error=str(exc))
        raise
    finally:
        # Preserve control -> capture -> environment order; a failed close must not skip later resources.
        try:
            if control is not None:
                control.close()
        finally:
            try:
                if group2_capture is not None:
                    group2_capture.close()
            finally:
                environment.close()


# ========================================================================================================
# PUBLIC EXECUTION: STANDALONE SYNCHRONOUS AND RESIDENT ASYNCHRONOUS
# ========================================================================================================
def run_isaac_simulation(args: argparse.Namespace, *, run_config=_UNRESOLVED_CONFIG) -> dict[str, Any]:
    """Run the shared flow synchronously in an initialized app; return its recorded result.

    Omit run_config to prepare args here. A launcher passes prepare_run_arguments()'s result explicitly,
    including None for a run without JSON, so startup never rereads the file or reapplies overrides.
    Normal rendering/warm-up already services the standalone app. Handle capture requests here and
    send results or failures back to the shared generator without adding another physics step.
    """
    if run_config is _UNRESOLVED_CONFIG:
        run_config = prepare_run_arguments(args)
    simulation_steps = _run_simulation_steps(args, run_config)
    request_result = None
    pending_exception = None
    while True:
        try:
            if pending_exception is not None:
                request = simulation_steps.throw(pending_exception)
            else:
                request = simulation_steps.send(request_result)
        except StopIteration as complete:
            return complete.value
        try:
            if request is None:
                request_result = None
            else:
                capture, options = request
                request_result = capture.capture(**options)
            pending_exception = None
        except BaseException as exc:
            request_result = None
            pending_exception = exc


async def run_isaac_simulation_async(args: argparse.Namespace) -> dict[str, Any]:
    """Run the same flow inside a resident Kit seat, awaiting app updates and capture requests.

    Yield control to Kit at update checkpoints. Pass failures and cancellation into the shared generator
    so its active display guards and recording/resource cleanup execute before this coroutine exits.
    """
    import omni.kit.app

    app = omni.kit.app.get_app()
    run_config = prepare_run_arguments(args)
    simulation_steps = _run_simulation_steps(args, run_config)
    request_result = None
    pending_exception = None
    while True:
        try:
            if pending_exception is not None:
                request = simulation_steps.throw(pending_exception)
            else:
                request = simulation_steps.send(request_result)
        except StopIteration as complete:
            return complete.value
        try:
            if request is None:
                await app.next_update_async()
                request_result = None
            else:
                capture, options = request
                request_result = await capture.capture_async(**options)
            pending_exception = None
        except BaseException as exc:
            request_result = None
            pending_exception = exc
