"""Run autonomous inspection in the selected Isaac/PhysX scene.

The command-line entry starts Isaac Lab, loads the local scene or Group 1's
published scene, calls the selected controller, applies force and torque
through PhysX, and writes the shared telemetry and gate artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

from autonomous.evaluation.recorder import (
    telemetry_row,
    FlightRunRecorder,
)
from autonomous.run_control import RunControl
from autonomous.simulator.isaac_scene_loader import (
    DEFAULT_GROUP1_SCENE_USD,
    DEFAULT_SIMPLE_SCENE_USD,
    OVERVIEW_CAMERA_PRIM,
    SCENE_SOURCES,
)
from autonomous.simulator.isaac_visualization import configure_overview_camera


# =============================================================================
# PROJECT PATHS AND SUPPORTED RUNTIME CHOICES
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_USD = DEFAULT_SIMPLE_SCENE_USD
DEFAULT_OUT_DIR = PROJECT_ROOT / "out"
CONTROLLERS = ("scripted", "ppo")
OBSERVATION_SOURCES = ("truth",)


# =============================================================================
# COMMAND-LINE CONFIGURATION
# =============================================================================
def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build project arguments; AppLauncher adds Isaac arguments in ``main``."""

    parser = argparse.ArgumentParser(
        description="Run autonomous inspection with Isaac/PhysX."
    )
    parser.add_argument("--episodes", type=_positive_int, default=1)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument(
        "--abort-every",
        type=_nonnegative_int,
        default=0,
        help="Inject an abort in every Nth episode; zero disables injection.",
    )
    parser.add_argument("--abort-trigger-step", type=_positive_int, default=600)
    parser.add_argument("--max-steps", type=_positive_int, default=2400)
    parser.add_argument(
        "--display-speed",
        type=_positive_int,
        default=1,
        help=(
            "Render every N control steps to accelerate interactive viewing; "
            "physics, control timing, and telemetry are unchanged."
        ),
    )
    parser.add_argument("--gate-min-episodes", type=_positive_int, default=1)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--run-config", default="", help="Validated dashboard JSON; overrides overlapping CLI options.")
    parser.add_argument("--run-id", default="", help="Manager-assigned identity; use a fresh output directory.")
    parser.add_argument(
        "--controller",
        choices=CONTROLLERS,
        default="scripted",
        help="Scripted baseline or a canonical PPO checkpoint.",
    )
    parser.add_argument("--checkpoint", default="",
                        help="PPO checkpoint with sibling params/agent.yaml; requires --controller=ppo.")
    parser.add_argument(
        "--observation-source",
        choices=OBSERVATION_SOURCES,
        default="truth",
        help=(
            "Policy state source. Group 2 RT/PT requires a compatible "
            "state model and is not runnable yet."
        ),
    )
    parser.add_argument(
        "--scene-source",
        choices=SCENE_SOURCES,
        default="simple",
        help="Use the local simple scene or Group 1's published full scene.",
    )
    parser.add_argument(
        "--scene-usd",
        default=str(DEFAULT_SCENE_USD),
        help=(
            "Local scene; it also supplies Group 3's inspector and camera "
            "when --scene-source=group1."
        ),
    )
    parser.add_argument(
        "--group1-scene-usd",
        default=str(DEFAULT_GROUP1_SCENE_USD),
        help="Group 1 stable full-scene USD used by --scene-source=group1.",
    )
    parser.add_argument(
        "--target-usd",
        default="",
        help="Optional target-only USD replacement for the simple scene.",
    )
    parser.add_argument(
        "--require-green",
        action="store_true",
        help="Return exit code 2 when the completed gate is red.",
    )
    parser.add_argument(
        "--capture-frame",
        default="",
        help=(
            "Optional PNG path for one rendered overview frame. This is a "
            "display diagnostic and does not affect physics or evaluation."
        ),
    )
    parser.add_argument("--group2-factory-root", default="",
                        help="Opt in to live RT/PT RGB capture using this external Factory root.")
    parser.add_argument("--group2-capture-every", type=_positive_int, default=1,
                        help="Capture pre-action state every N control steps; default: every step.")
    parser.add_argument("--group2-resolution", type=_positive_int, nargs=2,
                        default=(1920, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--group2-pt-spp", type=_positive_int, default=128)
    parser.add_argument("--group2-save-mode", type=int, choices=(0, 1, 2, 3), default=0,
                        help="Archive no RGB / every step / every 10 / every 100 control steps.")
    parser.add_argument("--group2-keep-episodes", type=int, choices=(1, 2, 3, 4, 5), default=3,
                        help="Episodes retained independently per save mode, including the active one.")
    parser.add_argument("--group2-storage-root", default="",
                        help="Image directory; default: group2_capture inside this run's output directory.")
    parser.add_argument("--group2-retention-root", default="",
                        help="Parent of run directories for independent cross-run image retention. "
                             "An explicit storage root without this option keeps the legacy layout.")
    return parser


def _configure_output_paths(args):
    if not getattr(args, "run_id", ""):
        from datetime import datetime, timezone
        import uuid
        args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
        args.out_dir = str(Path(args.out_dir)/"runs"/args.run_id)
    if not args.group2_storage_root:
        output = Path(args.out_dir).expanduser().resolve()
        args.group2_storage_root = str(output / "group2_capture")
        args.group2_retention_root = args.group2_retention_root or str(output.parent)


def _validate_controller_args(args) -> None:
    if args.controller == "ppo":
        from autonomous.controllers.ppo_controller import checkpoint_files
        args.checkpoint = str(checkpoint_files(args.checkpoint)[0])
    elif args.checkpoint:
        raise ValueError("--checkpoint requires --controller=ppo")


def _create_controller(environment, args):
    if args.controller == "ppo":
        from autonomous.controllers.ppo_controller import PPOFlightController
        return PPOFlightController(environment, args.checkpoint)
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.mission.definitions import ScriptedControllerConfig
    config = getattr(args, "resolved_run_config", None)
    if config:
        return ScriptedFlightController(environment.mission_cfg, ScriptedControllerConfig(**config["scripted"]))
    return ScriptedFlightController(environment.mission_cfg)


# =============================================================================
# EPISODE AND VIEWPORT HELPERS
# =============================================================================
def _episode_abort_step(args: argparse.Namespace, episode_number: int) -> int:
    if args.abort_every > 0 and episode_number % args.abort_every == 0:
        return args.abort_trigger_step
    return -1


def _select_overview_camera(scene_metadata: dict[str, Any]) -> Any | None:
    """Frame and select the external overview camera, if a viewport exists."""

    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            camera_prim = str(
                scene_metadata.get("overview_camera_prim", OVERVIEW_CAMERA_PRIM)
            )
            eye, target = configure_overview_camera(
                camera_prim,
                target_center_world_m=scene_metadata["visual_target_center_m"],
                outer_range_m=float(scene_metadata["outer_range_m"]),
            )
            viewport.set_active_camera(camera_prim)
            print(
                f"VIEWPORT SELECTED camera={camera_prim} eye={eye} target={target}",
                flush=True,
            )
            return viewport
        print("Viewport camera selection skipped: no active viewport", flush=True)
    except Exception as exc:  # Viewport setup must not invalidate physics runs.
        print(f"Viewport camera selection skipped: {exc}", flush=True)
    return None


def _warmup_overview(viewport, environment, recorder, control):
    """Publish readiness only after real frames arrive, with PhysX frozen."""
    if viewport is None:
        return True
    import carb
    import omni.kit.app
    import omni.timeline
    from autonomous.simulator.render_session import frozen_capture, wait_for_viewport_frames

    recorder.update_runtime(viewport_ready=False, viewport_state="warming_up")
    app = omni.kit.app.get_app()
    try:
        with frozen_capture(timeline=omni.timeline.get_timeline_interface(),
                            viewport=viewport, settings=carb.settings.get_settings(),
                            snapshot=environment.get_capture_snapshot, render_update=app.update,
                            hold_overview=False):
            ready = wait_for_viewport_frames(viewport, app.update,
                                             keep_waiting=lambda: control.command() != "stop")
        if not ready:
            recorder.update_runtime(viewport_ready=False, viewport_state="stopped")
            return False
        recorder.update_runtime(viewport_ready=True, viewport_state="ready")
        print(f"VIEWPORT READY camera={viewport.camera_path} rendered_frames=2", flush=True)
        return True
    except Exception as exc:
        recorder.update_runtime(viewport_ready=False, viewport_state="error", viewport_error=str(exc))
        raise


def _capture_viewport_frame(viewport: Any, output_path: str) -> None:
    """Request one diagnostic PNG from the already configured viewport."""
    if viewport is None or not output_path:
        return
    from omni.kit.viewport.utility import capture_viewport_to_file

    frame_path = Path(output_path).expanduser().resolve()
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    capture_viewport_to_file(viewport, str(frame_path))
    print(f"Viewport frame requested: {frame_path}", flush=True)


# =============================================================================
# ISAAC MISSION EXECUTION
# =============================================================================
def _run_isaac(args: argparse.Namespace) -> dict[str, Any]:
    """Execute episodes after AppLauncher has initialized Isaac Sim."""

    from interface_web.schemas import apply_to_args, mission_config
    web_config = apply_to_args(args)
    _validate_controller_args(args)
    from autonomous.simulator.isaac_environment import (
        IsaacInspectionEnv,
        IsaacInspectionEnvCfg,
    )

    cfg = IsaacInspectionEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.render_interval = cfg.decimation * args.display_speed
    cfg.seed = args.seed
    cfg.scene_source = args.scene_source
    cfg.mission = replace(
        cfg.mission,
        episode_length_steps=args.max_steps,
    )
    if web_config:
        cfg.mission = mission_config(cfg.mission, web_config)
    cfg.episode_length_s = args.max_steps * cfg.mission.dt_s
    cfg.scene_usd_path = str(Path(args.scene_usd).expanduser().resolve())
    cfg.group1_scene_usd_path = str(
        Path(args.group1_scene_usd).expanduser().resolve()
    )
    cfg.target_usd_path = (
        str(Path(args.target_usd).expanduser().resolve())
        if args.target_usd
        else ""
    )
    if cfg.scene_source == "group1" and cfg.target_usd_path:
        raise ValueError(
            "--target-usd is only valid with --scene-source=simple"
        )

    environment = IsaacInspectionEnv(cfg=cfg)
    args.scene_metadata = environment.get_scene_metadata()
    args.runtime_metadata = {
        "controller": args.controller,
        "observation_source": args.observation_source,
        "display_speed": args.display_speed,
        "render_interval_physics_steps": cfg.sim.render_interval,
        "coverage_patches": environment.mission_cfg.coverage_patches,
        "view_candidates": environment.mission_cfg.view_candidates,
        "view_planner": "fibonacci_sphere_nbv",
        "attitude_controller": "target_center_minimum_roll",
        "camera_pointing_target": "visual_target_center_m",
        "camera_alignment_tolerance_deg": (
            environment.mission_cfg.camera_alignment_tolerance_deg
        ),
    }
    _configure_output_paths(args)
    group2_capture = None
    recorder = None
    control = RunControl(args.out_dir)
    stopped = False
    try:
        # Initialization failures (including incompatible weights) still close PhysX.
        controller = _create_controller(environment, args)
        if args.controller == "ppo":
            args.runtime_metadata.update(controller.metadata)
        viewport = _select_overview_camera(args.scene_metadata)
        if viewport is not None:
            from autonomous.simulator.render_session import live_pause
            control.pause_context = lambda: live_pause(viewport, environment.get_capture_snapshot)
        args.runtime_metadata.update(viewport_ready=False,
                                     viewport_state="warming_up" if viewport is not None else "unavailable")
        frame_capture_requested = False
        if args.group2_factory_root:
            from interface_group2.group2_capture import Group2Capture
            from interface_group2.group2_state import DecisionStateTracker

            storage_options = {}
            if web_config:
                storage_options = {"cadence_steps": args.group2_capture_every,
                                   "archive_enabled": web_config["capture"]["archive"]}
            group2_capture = Group2Capture(
                factory_root=args.group2_factory_root, out_dir=args.out_dir,
                scene_metadata=args.scene_metadata,
                snapshot=environment.get_capture_snapshot,
                resolution=args.group2_resolution, pt_spp=args.group2_pt_spp,
                storage_root=args.group2_storage_root, save_mode=args.group2_save_mode,
                retention_root=args.group2_retention_root,
                keep_episodes=args.group2_keep_episodes,
                **storage_options,
            )
            args.runtime_metadata["group2_capture"] = {
                "output": str(group2_capture.output), "every_steps": args.group2_capture_every,
                "resolution": list(args.group2_resolution), "pt_spp_requested": args.group2_pt_spp,
                "state_source": "truth", "model_inference": False,
                "backend": "independent_viewport_capture",
                "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
                "flight_guides_in_rgb": False,
                "image_storage_root": str(group2_capture.storage.root),
                "image_retention_root": args.group2_retention_root or None,
                "save_mode": args.group2_save_mode,
                "keep_episodes_per_mode": args.group2_keep_episodes,
            }
        recorder = FlightRunRecorder(args, environment.mission_cfg)
        for episode_number in range(1, args.episodes + 1):
            # Complete the first renderer warm-up before honoring an early
            # pause, so the browser can connect to a stationary live scene.
            if control.command() == "stop" or (episode_number > 1 and not control.checkpoint(recorder)):
                stopped = True
                break
            episode_seed = args.seed + episode_number - 1
            observation, _ = environment.reset(seed=episode_seed)
            if episode_number == 1 and not _warmup_overview(viewport, environment, recorder, control):
                stopped = True
                break
            abort_step = _episode_abort_step(args, episode_number)
            environment.set_abort_trigger_step(abort_step)
            controller.reset()
            if group2_capture is not None:
                group2_capture.begin_episode(episode=episode_number, seed=episode_seed)
                decision_tracker = DecisionStateTracker(
                    environment.mission_cfg,
                    visual_target_relative_m=[v - o for v, o in zip(
                        args.scene_metadata["visual_target_center_m"],
                        args.scene_metadata["mission_origin_m"])],
                )
            recorder.begin_episode()
            print(
                f"ISAAC reset episode={episode_number}/{args.episodes} "
                f"seed={episode_seed} abort_step={abort_step}",
                flush=True,
            )
            episode_control_step = 0

            while True:
                if not control.checkpoint(recorder):
                    stopped = True
                    break
                decision_inputs = None
                frame = None
                if group2_capture is not None:
                    # Truth placeholder today. A future perception/filter
                    # adapter replaces this state, never the PhysX body pose.
                    decision_state = environment.get_true_state()
                    if episode_control_step % args.group2_capture_every == 0:
                        frame = group2_capture.capture(
                            episode=episode_number, seed=episode_seed,
                            step=episode_control_step, dt_s=environment.step_dt,
                            true_state=decision_state,
                        )
                    decision_inputs = decision_tracker.update(
                        decision_state, step=episode_control_step, abort_step=abort_step)
                inputs = environment.get_controller_inputs(observation, decision_inputs=decision_inputs)
                action = controller.act(**inputs)
                observation, _, terminated, truncated, _ = environment.step(action)
                episode_control_step += 1
                if (
                    args.capture_frame
                    and not frame_capture_requested
                    and episode_control_step >= 10
                ):
                    _capture_viewport_frame(viewport, args.capture_frame)
                    frame_capture_requested = True
                row = telemetry_row(
                    environment.get_last_telemetry(),
                    backend=args.backend,
                )
                # DirectRLEnv auto-resets a finished environment internally;
                # keep public artifact IDs aligned with this outer run loop.
                row["episode_id"] = episode_number
                row["seed"] = episode_seed
                if frame is not None:
                    group2_capture.record_transition(
                        frame, action=action.detach().cpu().tolist(), telemetry=row)
                recorder.append(row)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    break

            if group2_capture is not None:
                if stopped:
                    group2_capture.end_episode(completed=False)
                else:
                    group2_capture.end_episode()
            recorder.end_episode(partial=stopped, reason="manual_stop" if stopped else None)
            if stopped:
                break
            summary = recorder.summaries[-1]
            print(
                f"ISAAC episode {episode_number}/{args.episodes} finished "
                f"after {summary['duration_s']:.1f}s "
                f"reason={summary['termination_reason']}",
                flush=True,
            )

        # Isaac shutdown may terminate Python quickly, so persist first.
        result = recorder.finish(state="stopped" if stopped else "completed")
        import json
        print(json.dumps(result, default=str), flush=True)
        return result
    except BaseException as exc:
        if recorder is not None and not recorder.closed:
            recorder.finish(state="failed", error=str(exc))
        raise
    finally:
        control.close()
        try:
            if group2_capture is not None:
                group2_capture.close()
        finally:
            environment.close()


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================
def main() -> int:
    """Launch Isaac, run the requested episodes, then close the application."""

    parser = build_parser()
    # Isaac Lab requires AppLauncher to start before importing the environment.
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    try:
        from interface_web.schemas import apply_to_args
        apply_to_args(args)
        _validate_controller_args(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.backend = "isaac_physx"
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    exit_code = 0
    try:
        result = _run_isaac(args)
        if args.require_green and not result["gate"]["gate_green"]:
            exit_code = 2
    finally:
        simulation_app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
