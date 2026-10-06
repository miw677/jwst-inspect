"""Start Isaac and execute one autonomous inspection run.

Use this module from a terminal, VS Code, or a Slurm worker. Platform-specific
runtime wiring lives in interface.isaac; the shared loop lives in autonomous.
"""
from __future__ import annotations

import argparse
import faulthandler
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys
import subprocess
from queue import Queue
from threading import Event, Lock

# Support both python -m launchers.run_autonomous and VS Code Run Python File.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from interface.policy_registry import DEFAULT_POLICY, available_policy_names
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from interface.dashboard.dashboard_config import defaults, REWARD_RANGES

from interface.isaac.isaac_scene_loader import (
    DEFAULT_SIMPLE_SCENE_USD, SCENE_SOURCES,
)
from interface.isaac.isaac_simulation_adapter import prepare_run_arguments, run_isaac_simulation

DEFAULT_SCENE_USD = DEFAULT_SIMPLE_SCENE_USD
DEFAULT_OUT_DIR = PROJECT_ROOT / "output"
CONTROLLERS = available_policy_names()
OBSERVATION_SOURCES = ("truth",)


# APPLICATION LIFECYCLE
def run_headless_episodes(config, output, *, workers=1, run_id=None):
    """Execute a managed headless batch with real bounded concurrency and unchanged per-episode physics."""
    from autonomous.evaluation.recorder import atomic_json, read_json, merge_episode_recordings

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_id = run_id or output.parent.name
    workers = min(workers, config['episodes'])
    if workers < 1 or config.get('stream'):
        raise ValueError('Parallel episode execution requires a positive headless worker count')
    processes, paths = {}, []
    stopping, process_lock = Event(), Lock()
    slots = Queue()
    for index in range(workers):
        slots.put(index)
    configs = []
    if workers == 1:
        configs.append(deepcopy(config))
        paths.append(output)
    else:
        for index in range(config['episodes']):
            child = {**deepcopy(config), 'episodes': 1, 'seed': config['seed'] + index}
            configs.append(child)
            path = output / 'parallel' / f'episode_{index + 1:05d}'
            path.mkdir(parents=True)
            paths.append(path)

    def execute_episode(index):
        """Start the existing native launcher with this episode's seed and its own Kit cache."""
        path = paths[index]
        atomic_json(path / 'gpu_flight_config.json', configs[index])
        command = [sys.executable, '-u', '-B', '-m', 'launchers.run_autonomous',
                   '--run-config', str(path / 'gpu_flight_config.json'), '--out-dir', str(path),
                   '--run-id', run_id if workers == 1 else f'{run_id}_episode_{index + 1:05d}',
                   '--livestream', '0', '--viz', 'none', '--device', 'cuda:0']
        slot = slots.get()
        try:
            with (path / 'worker.log').open('w', encoding='utf-8') as log:
                environment = {**os.environ, 'JWST_GPU_WORKERS': '1',
                               'KIT_PORTABLE_ROOT': str(output.parent / 'gpu/kit_cache' / f'worker_{slot}')}
                with process_lock:
                    if stopping.is_set():
                        return
                    process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, stdout=log,
                                               stderr=subprocess.STDOUT)
                    processes[index] = process
                code = process.wait()
        finally:
            slots.put(slot)
        if code:
            raise subprocess.CalledProcessError(code, command, stderr=f'See {path / "worker.log"}')

    last_command = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute_episode, index) for index in range(len(paths))]
        pending = set(futures)
        try:
            while pending:
                command = read_json(output / 'control.json')
                if command and command.get('command') == 'stop':
                    with process_lock:
                        stopping.set()
                if workers > 1 and command and command != last_command:
                    for path in paths:
                        atomic_json(path / 'control.json', command)
                    last_command = command
                done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        except BaseException:
            with process_lock:
                stopping.set()
                active = list(processes.values())
            for future in futures:
                future.cancel()
            for process in active:
                if process.poll() is None:
                    process.terminate()
            for process in active:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    if workers > 1:
        finished = [path for path in paths if (path / 'status.json').is_file()]
        if finished:
            merge_episode_recordings(finished, output, run_id=run_id)
            if stopping.is_set():
                atomic_json(output / 'status.json', {**read_json(output / 'status.json'), 'state': 'stopped'})
        elif stopping.is_set():
            atomic_json(output / 'status.json', {'state': 'stopped', 'saved_rows': 0, 'summaries': []})
    status = read_json(output / 'status.json', {})
    if status.get('state') not in ('completed', 'stopped'):
        raise RuntimeError('Headless worker did not publish a completed/stopped recording')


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
    # A native initialization stall otherwise produces no clue until the whole Slurm job expires.
    faulthandler.dump_traceback_later(60, repeat=True)
    try:
        app_launcher = AppLauncher(args)
    finally:
        faulthandler.cancel_dump_traceback_later()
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
    settings = defaults()
    parser = argparse.ArgumentParser(description="Run autonomous inspection with Isaac/PhysX.")
    parser.add_argument("--command", choices=(*FLIGHT_COMMAND_PHASES, "pause", "resume", "stop"))
    parser.add_argument("--control-dir", default="", help="Existing metrics directory for --command; no Isaac launch.")

    # Episode execution and display cadence.
    parser.add_argument("--episodes", type=_positive_int, default=settings["episodes"])
    parser.add_argument("--seed", type=int, default=settings["seed"])
    parser.add_argument(
        "--abort-every", type=_nonnegative_int, default=0,
        help="Inject an abort in every Nth episode; zero disables injection.",
    )
    parser.add_argument("--abort-trigger-step", type=_positive_int, default=600)
    parser.add_argument("--max-steps", type=_positive_int, default=settings["episode_length_steps"])
    parser.add_argument(
        "--display-speed", type=_positive_int, default=settings["display_speed"],
        help=(
            "Render every N control steps to accelerate interactive viewing; physics, control timing, and "
            "telemetry are unchanged."
        ),
    )
    parser.add_argument("--gate-min-episodes", type=_positive_int, default=1)
    parser.add_argument(
        "--observation-delay-steps", type=_nonnegative_int, default=0,
        help="Comms delay: the policy sees observations this many control steps late (separate from actuation).",
    )
    parser.add_argument(
        "--command-delay-steps", type=_nonnegative_int, default=0,
        help="Comms delay: Hover/Abort/Return/Continue take effect this many control steps after being sent.",
    )
    parser.add_argument(
        "--relative-motion", choices=("none", "cw"), default="none",
        help="E.1: 'cw' adds Hill/Clohessy-Wiltshire relative-motion forces; 'none' keeps free-space dynamics.",
    )
    orbit_rate = parser.add_mutually_exclusive_group()
    orbit_rate.add_argument("--cw-mean-motion-radps", type=float, default=None, metavar="RAD_PER_S",
                            help="Target mean motion n for --relative-motion cw.")
    orbit_rate.add_argument("--cw-orbit-period-s", type=float, default=None, metavar="SECONDS",
                            help="Alternative to --cw-mean-motion-radps: n = 2 pi / period.")
    parser.add_argument("--hill-radial-axis", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="World-axis unit vector of the Hill radial direction (default +X).")
    parser.add_argument("--hill-along-track-axis", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="World-axis unit vector of the Hill along-track direction (default +Y).")
    parser.add_argument(
        "--published-thrusters", action=argparse.BooleanOptionalAction, default=False,
        help="Group 1 only: fly the published cold-gas valves (minimum impulse, saturation, valve delay, "
             "finite propellant) instead of ideal force/torque.",
    )

    # Output identity and dashboard overrides.
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--run-config", default="", help="Dashboard JSON overrides legacy run flags; explicit controls/--set override JSON.",
    )
    parser.add_argument("--run-id", default="", help="Manager-assigned identity; use a fresh output directory.")
    parser.add_argument("--flight-experiment", default="",
                        help="JSON scenario plan and optional flight-parameter overrides.")
    parser.add_argument("--acceptance-limits", default="", help="Fixed JSON quality limits for experiment assessment.")
    parser.add_argument("--bc-dataset-dir", default="",
                        help="New directory for dense Scripted demonstrations; no images needed.")
    parser.add_argument("--bc-history-steps", type=_positive_int, default=4,
                        help="Causal input history for BC collection.")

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
        "--scene-source", choices=SCENE_SOURCES, default=settings["scene"],
        help="Use the Simple test scene or the independent Group 1 inspection composition.",
    )
    parser.add_argument(
        "--scene-usd", default=str(DEFAULT_SCENE_USD),
        help="Simple test scene, used only with --scene-source=simple.",
    )
    parser.add_argument(
        "--group1-scene-mode", choices=GROUP1_SCENE_MODES, default=settings["group1_scene_mode"],
        help="Group 1 composition: jwst shows JWST plus stolen_satellite; solar adds the solar system.",
    )
    parser.add_argument(
        "--group1-scene-usd", default="",
        help="Optional Group 1 USD override; normally the scene mode chooses its own composition.",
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

    # Flight parameters reuse the Dashboard registry and validation, in both launch modes.
    aliases = {
        "radial_gain_per_s": "distance-recovery", "velocity_gain_per_s": "speed-response",
        "attitude_gain_per_s2": "camera-alignment", "angular_velocity_gain_per_s": "turn-braking",
        "approach_speed_mps": "approach-speed", "orbit_speed_mps": "inspection-speed",
        "abort_speed_mps": "abort-speed", "velocity_limit_mps": "speed-limit",
        "coverage_half_angle_deg": "coverage-angle", "nbv_travel_weight": "travel-penalty",
        "nbv_goal_tolerance_deg": "waypoint-tolerance", "max_thrust_n": "available-thrust",
        "max_torque_nm": "available-torque",
    }
    for name, entry in CONTROL_PARAMETERS.items():
        flags = ["--" + name.replace("_", "-")]
        if name in aliases:
            flags.append("--" + aliases[name])
        unit = entry[2].replace("s⁻¹", "1/s").replace("s⁻²", "1/s^2").replace("·", "*")
        parser.add_argument(*flags, dest=name, type=float, default=None,
                            help=f"{entry[1]} ({unit}); inherits the selected scene/JSON default.")
    parser.add_argument("--angular-speed-limit", type=float, default=None, metavar="DEG_PER_S",
                        help="Angular speed limit in deg/s, matching the Dashboard (5..10, step 0.01).")
    for name in REWARD_RANGES:
        parser.add_argument("--reward-" + name.replace("_", "-"), type=float, default=None,
                            help=f"Dashboard scoring weight: {name}.")
    parser.add_argument("--set", dest="config_edits", action="append", default=[], metavar="FIELD=JSON_VALUE",
                        help="Repeat to edit validated settings, e.g. --set capture.keep_by_cadence.100=5.")

    # Group 2 capture and retention follow Dashboard defaults when a viewport is active.
    parser.add_argument("--capture", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable RT/PT capture; headless does not capture viewport images.")
    parser.add_argument("--capture-archive", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable saving each capture, matching the Dashboard switch.")
    parser.add_argument(
        "--group2-factory-root", default=None,
        help="External Factory root; inherits the Dashboard default in a visualized run.",
    )
    parser.add_argument(
        "--group2-capture-every", type=_positive_int, default=settings["capture"]["cadence_steps"],
        help="Capture pre-action state every N control steps (1, 10, 50, 100); default: 100.",
    )
    parser.add_argument(
        "--group2-resolution", type=_positive_int, nargs=2,
        default=settings["capture"]["resolution"], metavar=('WIDTH', 'HEIGHT'),
    )
    parser.add_argument("--group2-pt-spp", type=_positive_int, default=settings["capture"]["pt_spp"])
    parser.add_argument(
        "--group2-save-mode", type=int, choices=(0, 1, 2, 3), default=None,
        help="Legacy archive mode: no RGB / every step / every 10 / every 100; prefer --capture-archive.",
    )
    parser.add_argument(
        "--group2-keep-episodes", type=int, choices=(1, 2, 3, 4, 5), default=None,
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
    """Parse a nonnegative integer, retaining zero as the disabled-abort value."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
