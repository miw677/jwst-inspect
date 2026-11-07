"""Start Isaac and execute one autonomous inspection run.

Use this module from a terminal, VS Code, or a Slurm worker. Platform-specific
runtime wiring lives in interface.isaac; the shared loop lives in autonomous.
"""
from __future__ import annotations

import argparse
import faulthandler
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import sys
import subprocess
import traceback
from queue import Queue
from threading import Event, Lock

# Support both python -m launchers.run_autonomous and VS Code Run Python File.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from interface.policy_registry import DEFAULT_POLICY, available_policy_names
from interface.flight_control import CONTROL_COMMANDS, parse_command_parameters
from interface.group1.group1_adapter import GROUP1_SCENE_MODES
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from interface.run_config import defaults, REWARD_RANGES, capture_option
from interface.task_storage import default_output_root, group2_run_paths

from interface.isaac.isaac_scene_loader import (
    DEFAULT_SIMPLE_SCENE_USD, SCENE_SOURCES,
)
from interface.isaac.isaac_simulation_adapter import prepare_run_arguments, run_isaac_simulation
from interface.isaac.runtime_bootstrap import prepare_isaac_runtime as _prepare_isaac_runtime

DEFAULT_SCENE_USD = DEFAULT_SIMPLE_SCENE_USD
CONTROLLERS = available_policy_names()
OBSERVATION_SOURCES = ("truth",)


# APPLICATION LIFECYCLE
def run_headless_episodes(config, output, *, workers=1, run_id=None, u2_handoff_root=None):
    """Execute a managed headless batch with real bounded concurrency and unchanged per-episode physics."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from autonomous.evaluation.recorder import merge_episode_recordings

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
                   '--livestream', '0', '--viz', 'none']
        if handoff_paths[index] is not None:
            command += ['--u2-handoff', '--u2-handoff-root', str(handoff_paths[index])]
        else:
            command += ['--no-u2-handoff']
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
    with _headless_handoff_collection(config, output, paths, run_id, u2_handoff_root) as handoff_paths, \
            ThreadPoolExecutor(max_workers=workers) as pool:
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


@contextmanager
def _headless_handoff_collection(config, output, paths, run_id, supplied_root):
    """Give concurrent workers independent U2 packages and retain an honest index after failure/Stop."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json

    enabled = config.get('u2_handoff', False) and config.get('controller') in {'scripted', 'bc'}
    if not enabled:
        yield [None] * len(paths)
        return
    default_root = os.environ.get('JWST_OUTPUT_ROOT') or (output.parent if output.name == 'metrics' else output)
    root = (Path(supplied_root).expanduser() if supplied_root else
            group2_run_paths(default_root, run_id, config['controller'])['u2_handoff'])
    if len(paths) == 1:
        yield [root]
        return
    names = [f'episode_{index + 1:05d}' for index in range(len(paths))]
    index = {'schema': 'group3-u2-collection-v1', 'run_id': run_id, 'status': 'running',
             'error': '', 'members': [], 'missing': names, 'failed': [], 'finalized': False}
    try:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f'U2 collection output already contains files: {root}')
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(root / 'manifest.json', index)
    except (OSError, ValueError) as exc:
        print(f'U2 export disabled for this flight: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        # Workers must not fall back to another export directory. Flight errors still propagate from this yield.
        yield [None] * len(paths)
        return
    error = ''
    try:
        yield [root / name for name in names]
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        try:
            packages = {name: read_json(root / name / 'manifest.json') for name in names}
            members = [name for name, manifest in packages.items() if manifest is not None]
            missing = [name for name in names if name not in members]
            failed = [name for name in members if not isinstance(packages[name], dict)
                      or not packages[name].get('finalized')
                      or packages[name].get('status') not in {'completed', 'stopped'}]
            stopped = any(read_json(path / 'status.json', {}).get('state') == 'stopped' for path in paths)
            status = 'failed' if error or failed or (missing and not stopped) else 'stopped' if stopped else 'completed'
            atomic_json(root / 'manifest.json', {**index, 'status': status, 'error': error,
                        'members': members, 'missing': missing, 'failed': failed, 'finalized': True})
        except (OSError, ValueError, AttributeError) as exc:
            print(f'U2 collection index could not be finalized at {root}: {type(exc).__name__}: {exc}',
                  file=sys.stderr, flush=True)


def _resolve_flight_device(args) -> None:
    """Use CPU for single-environment Scripted/BC/viewpoint-chooser flights unless a native device was selected.

    Resolve after the saved configuration selects its controller. PPO playback retains Isaac's CUDA default;
    learning trainers have separate entry points and keep their explicitly configured GPU devices.
    """
    if not getattr(args, "device_explicit", False) and args.controller in {"scripted", "bc", "ppo_nbv", "vp_policy"}:
        args.device, args.device_explicit = "cpu", True


def main() -> int:
    """Control an existing flight, or launch Isaac and run episodes before closing the application."""

    parser = build_parser()
    # Control an existing flight without starting Isaac, allocating a GPU or creating another run.
    if any(argument == "--command" or argument.startswith("--command=") for argument in sys.argv[1:]):
        from interface.flight_control import FlightControl

        args = parser.parse_args()
        if not args.control_dir:
            parser.error("--command requires --control-dir pointing to the running flight's metrics directory")
        try:
            parameters = parse_command_parameters(vars(args))
            FlightControl.request(Path(args.control_dir).expanduser().resolve(strict=True), args.command, **parameters)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        status_file = "capture_status.json" if args.command == "take_photo" else "operator_status.json"
        print(f"Requested {args.command}; check {status_file} for the worker's response.")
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
    if args.group2_source_export and not args.exit_after_flight:
        parser.error("--group2-source-export requires --exit-after-flight")
    # Resolve dashboard overrides and validate the selected policy before creating the application.
    try:
        run_config = prepare_run_arguments(args)
        _resolve_flight_device(args)
        if args.group2_source_export:
            # Segmentation collection refuses in seconds what the exporter would refuse only after Kit started.
            from G2_benchmark.capture.flight_export import require_export_settings

            require_export_settings(args, run_config)
        if hasattr(args, "perception_gate") or hasattr(args, "perception_stream"):
            # The perception gate refuses in seconds what it would otherwise refuse only after Kit started.
            from interface.group2.group2_storage import SAVE_INTERVALS
            from interface.group2.perception_gate import require_gate_settings

            require_gate_settings(args, run_config, SAVE_INTERVALS)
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
    exit_code, failure = 0, None
    try:
        interactive = bool(run_config and run_config["stream"] and not args.require_green and not args.experiment_plan
                           and not args.bc_dataset_dir and not args.exit_after_flight)
        if interactive:
            from interface.isaac.isaac_simulation_adapter import run_interactive_session
            from interface.isaac.isaac_simulation_adapter import _configure_output_paths
            _configure_output_paths(args)
            result = run_interactive_session(args, run_config, simulation_app, run_isaac_simulation)
        else:
            result = run_isaac_simulation(args, run_config=run_config)
        if args.require_green and (result is None or not result["gate"]["gate_green"]):
            exit_code = 2
        return exit_code
    except BaseException as exc:
        failure = exc
        exit_code = (exc.code if isinstance(exc.code, int) else 1) if isinstance(exc, SystemExit) else 1
        # Kit fast shutdown can terminate Python before an unhandled traceback is printed.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        try:
            # The workstation runtime preserves this code through its native fast-shutdown path.
            simulation_app.close(exit_code=exit_code)
        except BaseException:
            if failure is not None:
                raise failure.with_traceback(failure.__traceback__)
            raise


# SHARED PROJECT ARGUMENTS
def build_parser() -> argparse.ArgumentParser:
    """Build shared project arguments; main adds Isaac options after importing AppLauncher."""
    settings = defaults()
    parser = argparse.ArgumentParser(description="Run autonomous inspection with Isaac/PhysX.")
    parser.add_argument("--command", choices=sorted(CONTROL_COMMANDS))
    parser.add_argument("--command-params", default="{}", help="Live command parameters as a JSON object.")
    parser.add_argument("--command-arg", action="append", metavar="KEY=VALUE",
                        help="Repeat for live values, e.g. move=1,0,0 or duration_s=0.5; PowerShell-safe.")
    parser.add_argument("--control-dir", default="", help="Existing metrics directory for --command; no Isaac launch.")

    # Episode execution and display cadence.
    parser.add_argument("--episodes", type=_positive_int, default=None,
                        help="Flight count; inherits saved JSON or the shared default (1).")
    parser.add_argument("--seed", type=int, default=None,
                        help="First episode seed; inherits saved JSON or the shared default.")
    parser.add_argument("--continuous", nargs="?", const=True, type=_boolean, default=None,
                        help="Repeat coverage cycles; accepts 1/0 or true/false. Inherits JSON/default when omitted.")
    parser.add_argument("--no-continuous", dest="continuous", action="store_false", default=None)
    parser.add_argument(
        "--abort-every", type=_nonnegative_int, default=0,
        help="Inject an abort in every Nth episode; zero disables injection.",
    )
    parser.add_argument("--abort-trigger-step", type=_positive_int, default=600)
    parser.add_argument("--max-steps", type=_positive_int, default=None,
                        help="Episode step budget; inherits saved JSON or the shared default (8000).")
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
    parser.add_argument("--close-up-at-step", type=int, default=None, metavar="STEP",
                        help="C.4: start a close-up inspection at the first INSPECT step at or after STEP.")
    parser.add_argument("--close-up-radius-m", type=float, default=None, metavar="METRES",
                        help="Close-up radius (default midway between keep-out and standoff).")
    parser.add_argument("--close-up-direction", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Target-relative direction of the designated surface point (default: line of sight).")
    parser.add_argument("--close-up-hold-steps", type=int, default=None, metavar="STEPS",
                        help="Settled steps to hold at the close-up point before retreating (default 50).")
    parser.add_argument(
        "--published-thrusters", action=argparse.BooleanOptionalAction, default=False,
        help="Group 1 only: fly the published cold-gas valves (minimum impulse, saturation, valve delay, "
             "finite propellant) instead of ideal force/torque.",
    )

    # Output identity and dashboard overrides.
    parser.add_argument("--out-dir", default=default_output_root(PROJECT_ROOT))
    parser.add_argument(
        "--run-config", default="",
        help="Saved JSON; explicit episodes/seed/max-steps/continuous, controls and --set override its values.",
    )
    parser.add_argument("--run-id", default="", help="Manager-assigned identity; use a fresh output directory.")
    parser.add_argument("--u2-handoff", action=argparse.BooleanOptionalAction, default=None,
                        help="Save passive U2 records for Scripted/BC flights (default off); no controller changes.")
    parser.add_argument("--stop-on-coverage-target", action=argparse.BooleanOptionalAction, default=None,
                        help="End the flight at the step the whole-target mission succeeds (coverage above the "
                             "target, no violation, every abort completed) instead of flying the full step budget "
                             "(default off).")
    parser.add_argument("--u2-handoff-root", default="",
                        help="Native U2 output override; managers assign the shared Group 2 run directory.")
    parser.add_argument("--u2-context", default="", help=argparse.SUPPRESS)
    parser.add_argument("--flight-experiment", default="",
                        help="JSON scenario plan and optional flight-parameter overrides.")
    parser.add_argument("--acceptance-limits", default="", help="Fixed JSON quality limits for experiment assessment.")
    parser.add_argument("--bc-dataset-dir", default="",
                        help="New directory for dense Scripted demonstrations; no images needed.")
    parser.add_argument("--bc-dagger-teacher-config", default="",
                        help="Verified Scripted teacher configuration for labels during a BC rollout.")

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
        help="Group 1 target: jwst or roman; solar shows JWST with the solar-system background.",
    )
    parser.add_argument(
        "--group1-scene-usd", default="",
        help="Optional Group 1 USD override; normally the scene mode chooses its own composition.",
    )
    parser.add_argument("--target-usd", default="", help="Optional target-only USD replacement for the simple scene.")
    parser.add_argument(
        "--inspection-target", choices=("whole", "mirror", "sunshield"), default=None,
        help="Historical two-region selector; use --inspection-mode and --segment-regions for new tasks.",
    )
    parser.add_argument("--inspection-mode", choices=("total_nbv", "segment_total_nbv"), default=None,
                        help="Total NBV or fresh component-based Segment NBV (Scripted).")
    parser.add_argument("--region-history", dest="region_history_enabled", action=argparse.BooleanOptionalAction,
                        default=None, help="Record cumulative eight-region surface coverage independently of the planner.")
    parser.add_argument("--segment-regions", nargs="+", default=None,
                        help="Component names: mirror structure sunshield bus solar_array antenna sensor mli.")
    # Read legacy flags only to report an explicit migration error; new runs have one regional workflow.
    parser.add_argument("--segment-planning-mode", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--segment-completion-rule", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--segment-coverage-target", type=float, default=None,
                        help="Inclusive coverage fraction; 0.95 or 1.0 are typical thresholds.")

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
    parser.add_argument('--group2-option', type=capture_option, default=None, metavar='A|B|both',
                        help='Image delivery selection: A (RGB + pose), B (RGB + GT), or both; default A.')
    parser.add_argument("--capture", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable RT/PT capture; headless does not capture viewport images.")
    parser.add_argument("--capture-semantic-gt", action=argparse.BooleanOptionalAction, default=None,
                        help="Compatibility alias: select both when no delivery option is explicit; prefer --group2-option.")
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
        help="Automatic image directory; default: group2/<selected-option>/auto_capture/<run-id> under the output root.",
    )
    parser.add_argument(
        "--group2-retention-root", default="",
        help=(
            "Parent of run directories for independent cross-run image retention. An explicit storage root "
            "without this option keeps the legacy layout."
        ),
    )
    # Segmentation collection jobs (G2_benchmark/capture/collect_flight.py); off by default, no run-config field.
    parser.add_argument("--exit-after-flight", action="store_true",
                        help="Run the configured episodes once and close Isaac, also in a visualized run "
                             "(no reusable session, no manual controls).")
    parser.add_argument("--group2-source-export", default="", metavar="DIR",
                        help="Write the scene, lights and per-frame rows of automatic Option B frames to "
                             "DIR/<capture run>; requires --exit-after-flight.")
    # Perception-gated dwell pilot (G3-08/G3-09); off by default, launcher-only, absent from vars(args) unless given.
    # The stream names are interface/group2/perception_gate.py STREAMS, kept literal so a default flight never imports it.
    parser.add_argument("--perception-gate", default=argparse.SUPPRESS, metavar="SPEC_JSON",
                        help="Let the frozen Group 2 model's reading of this flight's own capture image gate one "
                             "Scripted dwell decision (spec written by the R2P harness); navigation stays truth.")
    parser.add_argument("--perception-stream", choices=("realtime", "pathtraced"), default=argparse.SUPPRESS,
                        help="The capture image the perception gate acts on; required with --perception-gate.")
    return parser


# ARGUMENT TYPE VALIDATORS
def _positive_int(value: str) -> int:
    """Parse a strictly positive integer for counts and capture/display intervals."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _boolean(value: str) -> bool:
    """Parse numeric/JSON booleans for both native and managed flight entry points."""
    if value.lower() not in ("0", "1", "true", "false"):
        raise argparse.ArgumentTypeError("Use 1/0 or true/false")
    return value.lower() in ("1", "true")


def _nonnegative_int(value: str) -> int:
    """Parse a nonnegative integer, retaining zero as the disabled-abort value."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
