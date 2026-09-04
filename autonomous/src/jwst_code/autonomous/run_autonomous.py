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

from autonomous.evaluation.metrics import compute_episode_metrics
from autonomous.evaluation.recorder import (
    finalize_flight_run,
    telemetry_row,
)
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
CONTROLLERS = ("scripted",)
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
    parser.add_argument(
        "--controller",
        choices=CONTROLLERS,
        default="scripted",
        help="Policy controller. Only the scripted baseline is implemented.",
    )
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
    return parser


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
                f"VIEWPORT READY camera={camera_prim} eye={eye} target={target}",
                flush=True,
            )
            return viewport
        print("Viewport camera selection skipped: no active viewport", flush=True)
    except Exception as exc:  # Viewport setup must not invalidate physics runs.
        print(f"Viewport camera selection skipped: {exc}", flush=True)
    return None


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

    from autonomous.controllers.scripted_controller import ScriptedFlightController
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
    controller = ScriptedFlightController(environment.mission_cfg)
    viewport = _select_overview_camera(args.scene_metadata)
    frame_capture_requested = False

    all_rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    try:
        for episode_number in range(1, args.episodes + 1):
            episode_seed = args.seed + episode_number - 1
            observation, _ = environment.reset(seed=episode_seed)
            abort_step = _episode_abort_step(args, episode_number)
            environment.set_abort_trigger_step(abort_step)
            controller.reset()
            episode_rows: list[dict[str, Any]] = []
            print(
                f"ISAAC reset episode={episode_number}/{args.episodes} "
                f"seed={episode_seed} abort_step={abort_step}",
                flush=True,
            )
            episode_control_step = 0

            while True:
                action = controller.act(
                    observation["policy"],
                    navigation_goal=environment.get_navigation_goal(),
                    pointing_direction=(
                        environment.get_camera_pointing_direction()
                    ),
                    inspection_enabled=environment.get_inspection_enabled(),
                )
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
                all_rows.append(row)
                episode_rows.append(row)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    break

            summary = compute_episode_metrics(
                episode_rows,
                standoff_target_m=environment.mission_cfg.standoff_m,
                coverage_target=environment.mission_cfg.coverage_target,
            )
            episode_summaries.append(summary)
            print(
                f"ISAAC episode {episode_number}/{args.episodes} finished "
                f"after {summary['duration_s']:.1f}s "
                f"reason={summary['termination_reason']}",
                flush=True,
            )

        # Isaac shutdown may terminate Python quickly, so persist first.
        return finalize_flight_run(
            args,
            all_rows,
            episode_summaries,
            environment.mission_cfg,
        )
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
