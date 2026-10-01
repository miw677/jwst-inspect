"""Tests corresponding to launchers/run_autonomous.py."""

from autonomous.controllers import ppo_controller as ppo
from autonomous.environment.definitions import FreeFlyerConfig
from interface.group1.group1_adapter import DEFAULT_GROUP1_SCENE_USD
from interface.isaac import isaac_simulation_adapter as runner
from launchers import run_autonomous as launcher
from launchers.run_autonomous import DEFAULT_SCENE_USD
from launchers.run_autonomous import OBSERVATION_SOURCES
from launchers.run_autonomous import build_parser
from pathlib import Path
from tests.helpers import checkpoint_bundle
from types import SimpleNamespace
import pytest
import subprocess
import sys
from unittest.mock import Mock


@pytest.mark.parametrize("command,phase", [
    ("abort", "inspect"), ("return_to_inspect", "outer_orbit"),
    ("hover", "inspect"), ("continue_inspection", "hover"),
])
def test_terminal_maneuver_uses_shared_control_without_starting_isaac(tmp_path, monkeypatch, command, phase):
    """The standalone WebRTC terminal controls its existing flight rather than launching another simulator."""
    import json
    from autonomous.evaluation.recorder import atomic_json
    atomic_json(tmp_path / "status.json", {
        "state": "running", "latest": {"phase": phase, "episode_id": 2, "abort_id": 1},
    })
    monkeypatch.setitem(sys.modules, "isaaclab.app", None)
    monkeypatch.setattr(sys, "argv", ["run_autonomous", "--control-dir", str(tmp_path), "--command", command])
    assert launcher.main() == 0
    request = json.loads((tmp_path / "control.json").read_text())["flight_request"]
    assert request["command"] == command and request["episode_id"] == 2


def test_headless_capture_is_disabled_and_model_is_not_faked():
    """Headless uses the shared cadence without creating a viewport or pretending to have perception."""
    args = build_parser().parse_args([])
    runner.prepare_run_arguments(args)
    assert args.group2_factory_root == ""
    assert args.observation_source == "truth"
    assert args.group2_capture_every == 100
    assert args.group2_save_mode == 0 and args.group2_keep_episodes == 5
    assert build_parser().parse_args(["--out-dir", "some_new_run"]).group2_storage_root == args.group2_storage_root
    for option, value in (("--group2-save-mode", "4"), ("--group2-keep-episodes", "0")):
        with pytest.raises(SystemExit):
            build_parser().parse_args([option, value])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--group2-capture-every", "0"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--observation-source", "group2_rt"])


def test_checkpoint_preflight_and_explicit_controller_selection(tmp_path):
    """Checkpoint preflight and explicit controller selection."""
    args = launcher.build_parser().parse_args([])
    assert args.controller == "scripted" and args.checkpoint == ""
    runner.prepare_run_arguments(args)
    args.controller = "ppo"
    with pytest.raises(ValueError, match="requires a checkpoint"):
        runner.prepare_run_arguments(args)
    path = checkpoint_bundle(tmp_path)
    args.checkpoint = str(path)
    runner.prepare_run_arguments(args)
    assert Path(args.checkpoint).is_absolute()
    args.controller = "scripted"
    with pytest.raises(ValueError, match="does not use a checkpoint"):
        runner.prepare_run_arguments(args)
    (path.parent / "params/agent.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="agent.yaml"):
        ppo.checkpoint_files(path)
    with pytest.raises(FileNotFoundError):
        ppo.checkpoint_files(path.parent / "missing.pt")


@pytest.mark.parametrize("visualized", [False, True])
def test_terminal_defaults_match_dashboard_before_native_start(visualized):
    """Both native modes share control/scoring defaults; headless alone disables viewport capture."""
    from interface.dashboard.dashboard_config import validate_config, defaults
    args = build_parser().parse_args([])
    args.livestream = 2 if visualized else -1  # Use the real AppLauncher sentinel, not boolean truthiness.
    args.visualizer = ["kit"] if visualized else []
    resolved = runner.prepare_run_arguments(args)
    expected = defaults()
    expected["stream"] = visualized
    assert resolved == validate_config(expected)
    assert (args.scene_source, args.group1_scene_mode, args.max_steps, args.episodes) == ("group1", "jwst", 8000, 1)
    assert bool(args.group2_factory_root) == visualized


def test_terminal_flight_settings_reach_mission_and_scripted_controller():
    """All editable flight controls and scoring weights reach core consumers, not just parser storage."""
    import math
    from interface.dashboard.dashboard_config import mission_config, REWARD_RANGES
    from interface.isaac.isaac_policy.isaac_scripted import create_controller
    options = [
        "--distance-recovery", ".4", "--speed-response", ".9", "--camera-alignment", "1",
        "--turn-braking", "1.5", "--approach-speed", ".55", "--inspection-speed", ".45",
        "--abort-speed", ".7", "--speed-limit", ".75", "--angular-speed-limit", "7.25",
        "--coverage-angle", "41", "--travel-penalty", ".055", "--waypoint-tolerance", "5.5",
        "--available-thrust", "8.05", "--available-torque", "4.05",
    ]
    for name, bounds in REWARD_RANGES.items():
        options += ["--reward-" + name.replace("_", "-"), str(sum(bounds) / 2)]
    args = build_parser().parse_args(options)
    config = runner.prepare_run_arguments(args)
    mission = mission_config(FreeFlyerConfig(), config)
    assert (mission.max_thrust_n, mission.max_torque_nm, mission.velocity_limit_mps) == (8.05, 4.05, .75)
    assert mission.angular_velocity_limit_radps == math.radians(7.25)
    assert (mission.coverage_half_angle_deg, mission.nbv_travel_weight, mission.nbv_goal_tolerance_deg) == (41, .055, 5.5)
    controller, _ = create_controller(SimpleNamespace(mission_cfg=mission), args)
    cfg = controller.policy_cfg
    assert (cfg.radial_gain_per_s, cfg.velocity_gain_per_s, cfg.attitude_gain_per_s2, cfg.angular_velocity_gain_per_s) == (.4, .9, 1, 1.5)
    assert (cfg.approach_speed_mps, cfg.orbit_speed_mps, cfg.abort_speed_mps) == (.55, .45, .7)
    assert cfg.braking_distance_m > 0
    for name, bounds in REWARD_RANGES.items():
        assert getattr(mission.reward_weights, name) == sum(bounds) / 2


def test_saved_json_then_explicit_controls_and_capture_edits(tmp_path):
    """Shell defaults cannot erase a saved mission; deliberate numeric/typed edits can change it."""
    import json
    path = tmp_path / "dashboard.json"
    path.write_text(json.dumps({"episode_length_steps": 13001, "mission": {"max_thrust_n": 9}}))
    args = build_parser().parse_args([
        "--run-config", str(path), "--max-steps", "20", "--available-thrust", "8.05",
        "--set", "episode_length_steps=8001", "--set", "capture.keep_by_cadence.50=2",
        "--set", "capture.cadence_steps=50", "--no-capture-archive",
    ])
    args.livestream = 2
    resolved = runner.prepare_run_arguments(args)
    assert (args.max_steps, resolved["mission"]["max_thrust_n"]) == (8001, 8.05)
    assert args.group2_keep_episodes == 2 and args.group2_capture_every == 50
    assert not resolved["capture"]["archive"]
    assert json.loads(path.read_text())["episode_length_steps"] == 13001


@pytest.mark.parametrize("options,problem", [
    (["--available-thrust", "12.05"], "max_thrust_n"),
    (["--available-torque", "3.001"], "increments"),
    (["--speed-limit", "nan"], "finite"),
    (["--coverage-angle", "40.5"], "increments"),
    (["--angular-speed-limit", "7", "--angular-velocity-limit-radps", ".1"], "either"),
    (["--set", "mission.mass_kg=100"], "Unknown"),
    (["--set", "gpu_slices=8"], "outer launcher"),
])
def test_invalid_terminal_values_fail_before_application(options, problem):
    """CLI values obey the same bounds and grids as the UI; scheduler flags cannot silently do nothing."""
    args = build_parser().parse_args(options)
    before = vars(args).copy()
    with pytest.raises(ValueError, match=problem):
        runner.prepare_run_arguments(args)
    assert vars(args) == before


def test_missing_checkpoint_fails_before_simulation_app_starts(monkeypatch):
    """Missing checkpoint fails before simulation app starts."""
    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            """Leave project arguments unchanged for this startup-order test."""
            pass
        def __init__(self, args):
            """Fail if an invalid checkpoint request attempts to start the application."""
            pytest.fail("SimulationApp must not start for missing checkpoint")
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    monkeypatch.setattr(sys, "argv", ["run_autonomous", "--controller", "ppo"])
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2


ROOT = Path(__file__).resolve().parents[2]

def test_only_truth_observation_is_runnable_today():
    """Only truth observation is runnable today."""
    assert OBSERVATION_SOURCES == ("truth",)

def test_primary_runner_exposes_simple_target_selection():
    """Primary runner exposes simple target selection."""
    args = build_parser().parse_args(
        [
            "--scene-usd",
            str(DEFAULT_SCENE_USD),
            "--target-usd",
            "group1.usd",
        ]
    )
    assert Path(args.scene_usd) == DEFAULT_SCENE_USD
    assert args.target_usd == "group1.usd"
    assert args.controller == "scripted"
    assert args.observation_source == "truth"
    assert args.display_speed == 4

    environment_source = (
        ROOT / "interface" / "isaac" / "isaac_physx_bridge.py"
    ).read_text(encoding="utf-8")
    assert "RigidObjectCfg" in environment_source
    assert "spawn=None" in environment_source
    assert "set_forces_and_torques_index" in environment_source
    assert "IsaacFlightVisualization" in environment_source
    assert "_update_visualization" in environment_source
    assert "UsdGeom.BasisCurves" not in environment_source
    core_source = (ROOT / "autonomous/environment/inspection_environment.py").read_text(encoding="utf-8")
    assert "camera_pointing_error_deg" in core_source
    assert "angular_velocity_violation" in core_source
    assert "self.task.prepare_action(actions, quaternion)" in environment_source
    assert "self.task.step(" in environment_source
    assert "select_next_view(" not in environment_source
    assert "quaternion_xyzw = self._inspector.data.root_quat_w.torch" in environment_source
    assert "quaternion_wxyz" not in environment_source
    runner_source = (ROOT / "interface/isaac/isaac_simulation_adapter.py").read_text(encoding="utf-8")
    assert "environment.get_controller_inputs(observation)" in core_source
    assert "DecisionStateTracker" not in runner_source
    assert "VIEWPORT READY camera=" in runner_source
    assert "capture_viewport_frame" in runner_source
    display_source = (ROOT / "interface/isaac/isaac_camera_display.py").read_text(encoding="utf-8")
    assert "capture_viewport_to_file" in display_source

    loader_source = (
        ROOT / "interface" / "isaac" / "isaac_scene_loader.py"
    ).read_text(encoding="utf-8")
    assert 'Sdf.Path("/Scene")' in loader_source
    assert "scene_spawn.func(MOUNT_PRIM" not in loader_source
    assert 'MOUNT_PRIM = "/World/envs/env_0"' in loader_source
    assert "UsdGeom.Xform.Define(stage, MOUNT_PRIM).GetPrim()" in loader_source

    visualization_source = (
        ROOT / "interface" / "isaac" / "isaac_camera_display.py"
    ).read_text(encoding="utf-8")
    assert (
        'VISUALIZATION_SCOPE = "/World/FlightVisuals"'
        in visualization_source
    )
    assert "InspectorTrail" in visualization_source
    assert "CameraRay" in visualization_source
    assert "class IsaacFlightVisualization" in visualization_source

    group1_source = (
        ROOT / "interface/group1" / "group1_adapter.py"
    ).read_text(encoding="utf-8")
    assert "_define_ring" not in group1_source
    assert "KeepOutRing" not in group1_source
    assert "StandoffRing" not in group1_source

def test_display_speed_changes_only_render_stride():
    """Display speed changes only render stride."""
    args = build_parser().parse_args(["--display-speed", "4"])
    assert args.display_speed == 4

    runner_source = (
        ROOT / "interface" / "isaac" / "isaac_simulation_adapter.py"
    ).read_text(encoding="utf-8")
    assert (
        "cfg.sim.render_interval = cfg.decimation * args.display_speed"
        in runner_source
    )
    assert "cfg.sim.dt =" not in runner_source

def test_primary_runner_exposes_group1_full_scene_selection():
    """Primary runner exposes group1 full scene selection."""
    args = build_parser().parse_args(
        [
            "--scene-source",
            "group1",
            "--group1-scene-usd",
            str(DEFAULT_GROUP1_SCENE_USD),
        ]
    )

    assert args.scene_source == "group1"
    assert Path(args.group1_scene_usd) == DEFAULT_GROUP1_SCENE_USD

    loader_source = (
        ROOT / "interface" / "isaac" / "isaac_scene_loader.py"
    ).read_text(encoding="utf-8")
    environment_source = (
        ROOT / "interface" / "isaac" / "isaac_physx_bridge.py"
    ).read_text(encoding="utf-8")
    assert "mount_group1_scene" in loader_source
    assert "mission_config_from_group1" in loader_source
    assert "load_scene(" in environment_source
    assert "mount_group1_scene" not in environment_source


@pytest.mark.parametrize('entry', ['run_autonomous.py'])
def test_direct_file_help_works_outside_the_package(entry, tmp_path):
    """Direct file help works outside the package."""
    result = subprocess.run([sys.executable, '-B', str(ROOT/'launchers'/entry), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--out-dir' in result.stdout
    assert not list(tmp_path.iterdir())  # Help does not start an API or simulation.


@pytest.fixture(autouse=True)
def native_runtime_packages(tmp_path, monkeypatch):
    """Provide package metadata and an isolated cache without importing native Isaac."""
    monkeypatch.setattr(launcher, "version", lambda name: {"isaacsim": "6.0.1.0", "isaaclab": "6.1.11"}[name])
    cache_base = tmp_path / "runtime-cache"
    monkeypatch.setenv("KIT_PORTABLE_ROOT", str(cache_base))
    return cache_base


@pytest.fixture
def application_lifecycle(monkeypatch):
    """Observe argument resolution and app ownership without importing or starting Isaac."""
    from interface.dashboard import dashboard_config

    events = []
    application = SimpleNamespace(close=Mock(side_effect=lambda: events.append("close")))

    class AppLauncher:
        """Stand in for the native launcher while keeping the shared parser active."""
        @staticmethod
        def add_app_launcher_args(parser):
            """Add a representative native option and record when native parsing becomes available."""
            events.append("native-options")
            parser.add_argument("--device", default="cpu")
            parser.add_argument("--headless", action="store_true")
            parser.add_argument("--livestream", type=int, default=0)

        def __init__(self, args):
            """Record the final configuration before exposing the owned application."""
            events.append(("start", args.backend, args.max_steps, args.device))
            self.app = application

    def apply_overrides(args):
        """Model a dashboard override before policy validation and application startup."""
        events.append("overrides")
        args.max_steps = 17

    validate = Mock(side_effect=lambda checkpoint: events.append("validate") or checkpoint)
    simulate = Mock(side_effect=lambda args, **kwargs: events.append("simulate") or {"gate": {"gate_green": True}})
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    monkeypatch.setattr(dashboard_config, "apply_to_args", apply_overrides)
    monkeypatch.setattr(runner, "load_policy_module", lambda *args: SimpleNamespace(resolve_checkpoint=validate))
    monkeypatch.setattr(launcher, "run_isaac_simulation", simulate)
    return SimpleNamespace(events=events, application=application, validate=validate, simulate=simulate)


@pytest.mark.parametrize("require_green,gate_green,expected", [(False, False, 0), (True, True, 0), (True, False, 2)])
def test_launcher_preserves_preflight_order_and_gate_exit(application_lifecycle, monkeypatch, require_green, gate_green, expected):
    """Keep overrides and validation before startup and close the app before returning the gate exit code."""
    runtime = application_lifecycle
    runtime.simulate.side_effect = None
    runtime.simulate.return_value = {"gate": {"gate_green": gate_green}}
    monkeypatch.setattr(sys, "argv", ["run_autonomous", *(["--require-green"] if require_green else [])])
    assert launcher.main() == expected
    assert runtime.events == ["native-options", "overrides", "validate", ("start", "isaac_physx", 17, "cpu"), "close"]
    runtime.simulate.assert_called_once()
    runtime.application.close.assert_called_once_with()


def test_launcher_closes_owned_app_when_simulation_fails(application_lifecycle, monkeypatch):
    """Propagate a simulation error after closing the application exactly once."""
    runtime = application_lifecycle
    error = RuntimeError("simulation failed")
    runtime.simulate.side_effect = error
    monkeypatch.setattr(sys, "argv", ["run_autonomous"])
    with pytest.raises(RuntimeError) as captured:
        launcher.main()
    assert captured.value is error
    runtime.application.close.assert_called_once_with()
    assert runtime.events[-1] == "close"


def test_launcher_invalid_config_never_starts_app(application_lifecycle, monkeypatch):
    """Turn invalid policy configuration into an argparse error without acquiring an application."""
    runtime = application_lifecycle
    runtime.validate.side_effect = ValueError("bad policy")
    monkeypatch.setattr(sys, "argv", ["run_autonomous"])
    with pytest.raises(SystemExit) as captured:
        launcher.main()
    assert captured.value.code == 2
    assert runtime.events == ["native-options", "overrides"]
    runtime.simulate.assert_not_called()
    runtime.application.close.assert_not_called()


def test_native_help_does_not_create_application(application_lifecycle, monkeypatch, capsys):
    """Show project and native arguments without resolving a run or constructing Isaac."""
    monkeypatch.setattr(sys, "argv", ["run_autonomous", "--help"])
    with pytest.raises(SystemExit) as captured:
        launcher.main()
    assert captured.value.code == 0 and "--device" in capsys.readouterr().out
    assert application_lifecycle.events == ["native-options"]


@pytest.mark.parametrize("use_config", [False, True])
def test_launcher_passes_prepared_inputs_without_rereading_after_app_start(tmp_path, monkeypatch, use_config):
    """Keep the preflight snapshot even if its source disappears during app startup, including CLI-only runs."""
    from interface.dashboard import dashboard_config

    path = tmp_path / "run.json"
    path.write_text('{"episode_length_steps": 100, "stream": false}', encoding="utf-8")
    prepare = Mock(wraps=runner.prepare_run_arguments)
    load = Mock(wraps=dashboard_config.load_config)
    application = SimpleNamespace(close=Mock())

    class AppLauncher:
        """Remove the source after preflight to expose any accidental second file read."""

        @staticmethod
        def add_app_launcher_args(parser):
            """Keep only project options for this configuration handoff test."""
            pass

        def __init__(self, args):
            """Verify preparation completed before acquiring the application."""
            assert prepare.call_count == 1
            path.unlink()
            self.app = application

    def flight(args, run_config):
        """Check the exact prepared configuration received by the shared execution flow."""
        assert args.max_steps == (100 if use_config else 8000)
        assert run_config is args.resolved_run_config
        assert run_config["episode_length_steps"] == args.max_steps
        return {"gate": {"gate_green": True}}

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=AppLauncher))
    monkeypatch.setattr(launcher, "prepare_run_arguments", prepare)
    monkeypatch.setattr(runner, "prepare_run_arguments", prepare)
    monkeypatch.setattr(launcher, "run_isaac_simulation", flight)
    monkeypatch.setattr(dashboard_config, "load_config", load)
    monkeypatch.setattr(sys, "argv", ["run_autonomous", *(["--run-config", str(path)] if use_config else [])])
    assert launcher.main() == 0
    assert prepare.call_count == 1
    assert load.call_count == int(use_config)
    application.close.assert_called_once_with()


@pytest.mark.parametrize("scene", ["simple", "group1"])
@pytest.mark.parametrize("sim_version", ["6.0.1.0", "6.1.0.0"])
def test_runtime_cache_and_versions_follow_resolved_scene(native_runtime_packages, monkeypatch, scene, sim_version):
    """Cache keys use the installed Sim version independently of the Lab version and resolved scene."""
    monkeypatch.setattr(launcher, "version", lambda name: sim_version if name == "isaacsim" else "6.1.11")
    args = build_parser().parse_args(["--scene-source", scene])
    args.kit_args = "--/app/livestream/port=49100"
    launcher._prepare_isaac_runtime(args)
    cache = native_runtime_packages / f"isaac-sim-{sim_version}" / scene
    assert cache.is_dir()
    assert args.kit_args == f"--/app/livestream/port=49100 --portable-root {cache}"
    assert args.runtime_metadata == {
        "isaac_sim_version": sim_version, "isaac_lab_version": "6.1.11", "kit_portable_root": str(cache),
    }


@pytest.mark.parametrize("worker_flags", [["--headless"], ["--livestream", "2"]])
def test_current_workstation_runtime_reaches_simulation(application_lifecycle, monkeypatch, worker_flags):
    """The installed Sim 6.0.1 / Lab 6.1.11 pair must reach the shared flight entry in either mode."""
    monkeypatch.setattr(sys, "argv", ["run_autonomous", *worker_flags])
    assert launcher.main() == 0
    application_lifecycle.simulate.assert_called_once()
    args = application_lifecycle.simulate.call_args.args[0]
    assert args.runtime_metadata["isaac_sim_version"] == "6.0.1.0"
    assert args.runtime_metadata["isaac_lab_version"] == "6.1.11"
    assert args.headless == (worker_flags == ["--headless"])
    assert args.livestream == (0 if args.headless else 2)
    application_lifecycle.application.close.assert_called_once_with()


def test_missing_runtime_metadata_is_an_actionable_preflight_error(monkeypatch, native_runtime_packages):
    """Do not infer the simulator version from the Lab version or container installation."""
    monkeypatch.setattr(launcher, "version", Mock(side_effect=launcher.PackageNotFoundError("isaacsim")))
    with pytest.raises(ValueError, match="Select a Python environment"):
        launcher._prepare_isaac_runtime(build_parser().parse_args([]))
    assert not native_runtime_packages.exists()


@pytest.mark.parametrize("kit_args", ["--portable-root /tmp/cache", "--portable-root=/tmp/cache"])
def test_conflicting_kit_cache_option_is_rejected(kit_args, native_runtime_packages):
    """One environment setting owns the cache; conflicting Kit options do not depend on argument order."""
    args = build_parser().parse_args([])
    args.kit_args = kit_args
    with pytest.raises(ValueError, match="Set KIT_PORTABLE_ROOT"):
        launcher._prepare_isaac_runtime(args)
    assert not native_runtime_packages.exists()


def test_default_cache_is_personal_and_whitespace_override_is_rejected(monkeypatch, tmp_path):
    """Avoid the old shared version cache and reject paths AppLauncher would split into arguments."""
    monkeypatch.delenv("KIT_PORTABLE_ROOT")
    monkeypatch.setattr(launcher.Path, "home", lambda: tmp_path)
    args = build_parser().parse_args([])
    launcher._prepare_isaac_runtime(args)
    assert args.runtime_metadata["kit_portable_root"] == str(tmp_path / ".cache/jwst_inspect/isaac-sim-6.0.1.0/group1")
    monkeypatch.setenv("KIT_PORTABLE_ROOT", str(tmp_path / "space in path"))
    with pytest.raises(ValueError, match="without whitespace"):
        launcher._prepare_isaac_runtime(build_parser().parse_args([]))
    assert not (tmp_path / "space in path").exists()
