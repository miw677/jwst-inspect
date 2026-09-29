"""Start Isaac and execute one autonomous inspection run.

Use this module from a terminal, VS Code, or a Slurm worker. Platform-specific
runtime wiring lives in interface.isaac; the shared loop lives in autonomous.
"""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys

# Support both python -m launchers.run_autonomous and VS Code Run Python File.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from interface.policy_registry import DEFAULT_POLICY, available_policy_names
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES

from interface.isaac.isaac_scene_loader import (
    DEFAULT_GROUP1_SCENE_USD, DEFAULT_SIMPLE_SCENE_USD, SCENE_SOURCES,
)
from interface.isaac.isaac_simulation_adapter import prepare_run_arguments, run_isaac_simulation

DEFAULT_SCENE_USD = DEFAULT_SIMPLE_SCENE_USD
DEFAULT_OUT_DIR = PROJECT_ROOT / "output"
CONTROLLERS = available_policy_names()
OBSERVATION_SOURCES = ("truth",)


# APPLICATION LIFECYCLE
def main() -> int:
    """Control an existing flight, or launch Isaac and run episodes before closing the application."""

    parser = build_parser()
    # Control an existing flight without starting Isaac, allocating a GPU or creating another run.
    if any(argument == "--command" or argument.startswith("--command=") for argument in sys.argv[1:]):
        from interface.dashboard.dashboard_flights import FlightControl

        args = parser.parse_args()
        if not args.control_dir:
            parser.error("--command requires --control-dir pointing to the running flight's metrics directory")
        try:
            FlightControl.request(Path(args.control_dir).expanduser().resolve(strict=True), args.command)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"Requested {args.command}; applied at the next control-step boundary.")
        return 0
    # Import the launcher once; basic project help remains available without Isaac installed.
    try:
        from isaaclab.app import AppLauncher
    except ImportError:
        if any(flag in sys.argv[1:] for flag in ("--help", "-h")):
            parser.epilog = "Isaac also provides --device, --viz kit and --livestream 2 when installed."
            parser.parse_args()
        raise

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    # Resolve dashboard overrides and validate the selected policy before creating the application.
    try:
        run_config = prepare_run_arguments(args)
        _prepare_isaac_runtime(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    args.backend = "isaac_physx"
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        result = run_isaac_simulation(args, run_config=run_config)
        if args.require_green and not result["gate"]["gate_green"]:
            return 2
        return 0
    finally:
        simulation_app.close()


# ISAAC RUNTIME CONTRACT
def _prepare_isaac_runtime(args: argparse.Namespace) -> None:
    """Record the selected Isaac versions and configure one versioned Kit cache before app startup.

    All flight entry points reach this function. Scheduler/UI code forwards the environment without
    constructing another cache path. Help and control-only commands never create runtime directories.
    """
    try:
        sim_version, lab_version = version("isaacsim"), version("isaaclab")
    except PackageNotFoundError as exc:
        raise ValueError("Select a Python environment containing Isaac Sim and compatible Isaac Lab") from exc

    kit_args = getattr(args, "kit_args", "") or ""
    if any(value == "--portable-root" or value.startswith("--portable-root=") for value in kit_args.split()):
        raise ValueError("Set KIT_PORTABLE_ROOT for the cache base instead of passing --portable-root in --kit_args")
    cache_base = Path(os.environ.get("KIT_PORTABLE_ROOT") or Path.home() / ".cache" / "jwst_inspect")
    cache = cache_base.expanduser().resolve() / f"isaac-sim-{sim_version}" / args.scene_source
    # AppLauncher splits Kit arguments on whitespace; reject rather than silently truncate a path.
    if any(character.isspace() for character in str(cache)):
        raise ValueError("KIT_PORTABLE_ROOT must resolve to a path without whitespace")
    cache.mkdir(parents=True, exist_ok=True)
    args.kit_args = f"{kit_args} --portable-root {cache}".strip()
    args.runtime_metadata = {
        "isaac_sim_version": sim_version, "isaac_lab_version": lab_version,
        "kit_portable_root": str(cache),
    }
    print(f"Isaac runtime: Sim {sim_version}; Lab {lab_version}; cache {cache}", flush=True)


# SHARED PROJECT ARGUMENTS
def build_parser() -> argparse.ArgumentParser:
    """Build shared project arguments; main adds Isaac options after importing AppLauncher."""
    parser = argparse.ArgumentParser(description="Run autonomous inspection with Isaac/PhysX.")
    parser.add_argument("--command", choices=(*FLIGHT_COMMAND_PHASES, "pause", "resume", "stop"))
    parser.add_argument("--control-dir", default="", help="Existing metrics directory for --command; no Isaac launch.")

    # Episode execution and display cadence.
    parser.add_argument("--episodes", type=_positive_int, default=1)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument(
        "--abort-every", type=_nonnegative_int, default=0,
        help="Inject an abort in every Nth episode; zero disables injection.",
    )
    parser.add_argument("--abort-trigger-step", type=_positive_int, default=600)
    parser.add_argument("--max-steps", type=_positive_int, default=2400)
    parser.add_argument(
        "--display-speed", type=_positive_int, default=1,
        help=(
            "Render every N control steps to accelerate interactive viewing; physics, control timing, and "
            "telemetry are unchanged."
        ),
    )
    parser.add_argument("--gate-min-episodes", type=_positive_int, default=1)
    parser.add_argument(
        "--continuous", type=int, choices=(0, 1), default=1,
        help="1 repeats coverage cycles until --max-steps (gate not applicable); 0 runs bounded episodes.",
    )
    parser.add_argument(
        "--latency-steps", type=_nonnegative_int, default=1,
        help="Control steps between a commanded and an applied wrench; 0 applies each command immediately.",
    )

    # Output identity and dashboard overrides.
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--run-config", default="", help="Validated dashboard JSON; overrides overlapping CLI options.",
    )
    parser.add_argument("--run-id", default="", help="Manager-assigned identity; use a fresh output directory.")

    # Policy selection and state input.
    parser.add_argument(
        "--controller", choices=CONTROLLERS, default=DEFAULT_POLICY,
        help="Select an implemented autonomous controller.",
    )
    parser.add_argument(
        "--checkpoint", default="",
        help="Saved model path; requirements are validated by the selected policy integration.",
    )
    parser.add_argument(
        "--observation-source", choices=OBSERVATION_SOURCES, default="truth",
        help="Policy state source. Group 2 RT/PT requires a compatible state model and is not runnable yet.",
    )

    # Scene and target assets.
    parser.add_argument(
        "--scene-source", choices=SCENE_SOURCES, default="simple",
        help="Use the local simple scene or Group 1's published full scene.",
    )
    parser.add_argument(
        "--scene-usd", default=str(DEFAULT_SCENE_USD),
        help="Local scene; it also supplies Group 3's inspector and camera when --scene-source=group1.",
    )
    parser.add_argument(
        "--group1-scene-usd", default=str(DEFAULT_GROUP1_SCENE_USD),
        help="Group 1 stable full-scene USD used by --scene-source=group1.",
    )
    parser.add_argument("--target-usd", default="", help="Optional target-only USD replacement for the simple scene.")

    # Gate exit status and optional overview diagnostic.
    parser.add_argument(
        "--require-green", action="store_true", help="Return exit code 2 when the completed gate is red.",
    )
    parser.add_argument(
        "--capture-frame", default="",
        help=(
            "Optional PNG path for one rendered overview frame. This is a display diagnostic and does not affect"
            " physics or evaluation."
        ),
    )

    # Optional Group 2 capture and retention.
    parser.add_argument(
        "--group2-factory-root", default="",
        help="Opt in to live RT/PT RGB capture using this external Factory root.",
    )
    parser.add_argument(
        "--group2-capture-every", type=_positive_int, default=1,
        help="Capture pre-action state every N control steps; default: every step.",
    )
    parser.add_argument(
        "--group2-resolution", type=_positive_int, nargs=2, default=(1920, 1080), metavar=('WIDTH', 'HEIGHT'),
    )
    parser.add_argument("--group2-pt-spp", type=_positive_int, default=128)
    parser.add_argument(
        "--group2-save-mode", type=int, choices=(0, 1, 2, 3), default=0,
        help="Archive no RGB / every step / every 10 / every 100 control steps.",
    )
    parser.add_argument(
        "--group2-keep-episodes", type=int, choices=(1, 2, 3, 4, 5), default=3,
        help="Episodes retained independently per save mode, including the active one.",
    )
    parser.add_argument(
        "--group2-storage-root", default="",
        help="Image directory; default: group2_capture beside this run's metrics directory.",
    )
    parser.add_argument(
        "--group2-retention-root", default="",
        help=(
            "Parent of run directories for independent cross-run image retention. An explicit storage root "
            "without this option keeps the legacy layout."
        ),
    )
    return parser


# ARGUMENT TYPE VALIDATORS
def _positive_int(value: str) -> int:
    """Parse a strictly positive integer for counts and capture/display intervals."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    """Parse a nonnegative integer; zero means disabled abort injection or immediate actuation."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
