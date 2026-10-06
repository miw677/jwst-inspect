"""Milestone E: L2 and CW relative motion in the flight loop (E.1) and the PhysX-vs-RK4 drift check (E.3)."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.relative_dynamics import SUN_EARTH_L2_C2
from autonomous.environment.relative_dynamics import SUN_EARTH_L2_MEAN_MOTION_RADPS
from autonomous.environment.relative_dynamics import cw_acceleration
from autonomous.environment.relative_dynamics import mean_motion_from_period
from autonomous.environment.relative_dynamics import rk4_trajectory
from autonomous.evaluation.drift_check import drift_check
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import build_telemetry_row
from dataclasses import replace
from launchers import run_drift_check
from launchers.run_autonomous import build_parser
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import math
import numpy as np
import pytest
import sys
import torch

LEO_N = mean_motion_from_period(5554.0)
TILTED = dict(hill_radial_axis_xyz=(0.0, 0.6, 0.8), hill_along_track_axis_xyz=(0.0, 0.8, -0.6))


def state(position, velocity=(0.0, 0.0, 0.0)):
    return TargetRelativeState(torch.tensor(np.array([position]), dtype=torch.float32),
                               torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                               torch.tensor(np.array([velocity]), dtype=torch.float32), torch.zeros(1, 3))


# --- E.1 item 2/3: configurable, recorded, toggleable -----------------------------------------------------------
def test_config_validates_the_model_rate_and_hill_axes():
    cfg = FreeFlyerConfig()
    assert cfg.relative_motion_model == "none" and cfg.cw_mean_motion_radps == 0.0
    for bad in ({"relative_motion_model": "j2"}, {"relative_motion_model": "cw"},
                {"relative_motion_model": "cw", "cw_mean_motion_radps": -1.0},
                {"hill_radial_axis_xyz": (1.0, 1.0, 0.0)},
                {"hill_radial_axis_xyz": (1.0, 0.0, 0.0), "hill_along_track_axis_xyz": (1.0, 0.0, 0.0)},
                {"relative_motion_model": "l2"}, {"l2_c2": 1.0}, {"l2_c2": float("nan")}):
        with pytest.raises(ValueError):
            replace(cfg, **bad)
    assert replace(cfg, relative_motion_model="cw", cw_mean_motion_radps=LEO_N, **TILTED).relative_motion_c2 == 1.0
    l2 = replace(cfg, relative_motion_model="l2", cw_mean_motion_radps=SUN_EARTH_L2_MEAN_MOTION_RADPS)
    assert cfg.l2_c2 == SUN_EARTH_L2_C2 and l2.relative_motion_c2 == SUN_EARTH_L2_C2


def test_cw_toggle_and_rate_are_recorded_in_the_run_manifest(tmp_path):
    cfg = replace(FreeFlyerConfig(), relative_motion_model="cw", cw_mean_motion_radps=LEO_N, **TILTED)
    args = SimpleNamespace(out_dir=str(tmp_path), run_id="r", backend="test", gate_min_episodes=1, abort_every=0)
    FlightRunRecorder(args, cfg).finish(state="stopped")
    mission = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["mission"]
    assert mission["relative_motion_model"] == "cw"
    assert mission["cw_mean_motion_radps"] == pytest.approx(LEO_N)
    assert mission["hill_radial_axis_xyz"] == [0.0, 0.6, 0.8]


def test_l2_model_and_coefficient_are_recorded_in_the_run_manifest(tmp_path):
    cfg = replace(FreeFlyerConfig(), relative_motion_model="l2",
                  cw_mean_motion_radps=SUN_EARTH_L2_MEAN_MOTION_RADPS, l2_c2=3.5)
    args = SimpleNamespace(out_dir=str(tmp_path), run_id="r", backend="test", gate_min_episodes=1, abort_every=0)
    FlightRunRecorder(args, cfg).finish(state="stopped")
    mission = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["mission"]
    assert mission["relative_motion_model"] == "l2" and mission["l2_c2"] == 3.5
    assert mission["cw_mean_motion_radps"] == pytest.approx(SUN_EARTH_L2_MEAN_MOTION_RADPS)


@pytest.mark.parametrize("axes", [{}, TILTED])
def test_environment_l2_acceleration_equals_the_hill_frame_equations(axes):
    """An exaggerated rate makes every L2 term, including the along-track stiffness CW lacks, measurable."""
    cfg = replace(FreeFlyerConfig(), relative_motion_model="l2", cw_mean_motion_radps=LEO_N, **axes)
    env = InspectionEnvironment(cfg)
    rotation = env.hill_rotation().numpy()
    position, velocity = np.array([24.0, -3.0, 5.0]), np.array([0.05, 0.2, -0.1])
    hill_state = np.concatenate((rotation @ position, rotation @ velocity))
    expected_hill = cw_acceleration(hill_state, LEO_N, SUN_EARTH_L2_C2)
    actual = env.relative_motion_acceleration(state(position, velocity))[0].double().numpy()
    np.testing.assert_allclose(actual, rotation.T @ expected_hill, rtol=1e-6, atol=1e-12)
    assert not np.allclose(expected_hill, cw_acceleration(hill_state, LEO_N), rtol=1e-3)  # differs from CW


# --- E.1 item 1/4: flight-loop CW terms equal the analytic terms --------------------------------------------------
@pytest.mark.parametrize("axes", [{}, TILTED])
def test_environment_acceleration_equals_the_hill_frame_equations(axes):
    cfg = replace(FreeFlyerConfig(), relative_motion_model="cw", cw_mean_motion_radps=LEO_N, **axes)
    env = InspectionEnvironment(cfg)
    rotation = env.hill_rotation().numpy()
    position, velocity = np.array([24.0, -3.0, 5.0]), np.array([0.05, 0.2, -0.1])
    expected_hill = cw_acceleration(np.concatenate((rotation @ position, rotation @ velocity)), LEO_N)
    actual = env.relative_motion_acceleration(state(position, velocity))[0].double().numpy()
    np.testing.assert_allclose(actual, rotation.T @ expected_hill, rtol=1e-6, atol=1e-12)
    force = env.relative_motion_force(state(position, velocity))[0].double().numpy()
    np.testing.assert_allclose(force, cfg.mass_kg * actual, rtol=1e-6)


def test_disabled_model_applies_no_force():
    env = InspectionEnvironment(FreeFlyerConfig())
    assert env.relative_motion_force(state((30.0, 2.0, 1.0), (0.1, 0.1, 0.1))).abs().max() == 0


def _bridge_functions():
    source = Path(__file__).resolve().parents[3] / "interface/isaac/isaac_physx_bridge.py"
    cls = next(n for n in ast.parse(source.read_text(encoding="utf-8")).body
               if isinstance(n, ast.ClassDef) and n.name == "IsaacInspectionEnv")
    namespace = {}
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_pre_physics_step", "_apply_action")]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("model", ["none", "cw"])
def test_bridge_adds_the_cw_force_per_substep_without_touching_thrust_records(model):
    cfg = replace(FreeFlyerConfig(), relative_motion_model=model, cw_mean_motion_radps=LEO_N if model == "cw" else 0.0)
    task = InspectionEnvironment(cfg)
    supplied = state((25.0, 0.0, 0.0), (0.0, 0.1, 0.0))
    sent = []
    native = SimpleNamespace(
        task=task, _read_inspector_state=lambda: supplied, _forces_world_n=torch.zeros(1, 1, 3),
        _torques_world_nm=torch.zeros(1, 1, 3), _body_ids=[0], external_dynamics=None,
        _inspector=SimpleNamespace(permanent_wrench_composer=SimpleNamespace(
            set_forces_and_torques_index=lambda **kw: sent.append({k: v.clone() if hasattr(v, "clone") else v
                                                                  for k, v in kw.items()}))))
    bridge = _bridge_functions()
    for _ in range(2):
        bridge["_pre_physics_step"](native, torch.tensor([[0.4, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    thrust = native._forces_world_n.clone()
    bridge["_apply_action"](native)
    bridge["_apply_action"](native)
    environment = task.relative_motion_force(supplied)[:, None, :]
    for record in sent:
        torch.testing.assert_close(record["forces"], thrust + environment)
    torch.testing.assert_close(native._forces_world_n, thrust)  # stored thrust is unchanged
    torch.testing.assert_close(task._applied_actions[:, 0], torch.tensor([0.4]))  # recorded action excludes CW


def test_launcher_flags_reach_the_mission(monkeypatch):
    from interface.run_config import apply_to_args
    from tests.helpers import native_environment_config_builder

    builder = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig()))

    def build(args, run_config):
        resolved = apply_to_args(args)  # the parser leaves defaults unset; the config layer fills them
        return builder(args, resolved if run_config is None else run_config)  # as the flight adapter passes it
    args = build_parser().parse_args(["--scene-source", "simple", "--relative-motion", "cw",
                                      "--cw-orbit-period-s", "5554", "--hill-radial-axis", "0", "0.6", "0.8",
                                      "--hill-along-track-axis", "0", "0.8", "-0.6"])
    args.device = "cpu"
    mission = build(args, None).mission
    assert mission.relative_motion_model == "cw" and mission.cw_mean_motion_radps == pytest.approx(LEO_N)
    assert mission.hill_radial_axis_xyz == (0.0, 0.6, 0.8)
    off = build_parser().parse_args(["--scene-source", "simple"])
    off.device = "cpu"
    assert build(off, None).mission.relative_motion_model == "none"
    for bad in (["--cw-mean-motion-radps", "0.001"], ["--relative-motion", "cw"]):
        args = build_parser().parse_args(["--scene-source", "simple", *bad])
        args.device = "cpu"
        with pytest.raises(ValueError):
            build(args, None)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--cw-mean-motion-radps", "1", "--cw-orbit-period-s", "2"])
    l2 = build_parser().parse_args(["--scene-source", "simple", "--relative-motion", "l2"])
    l2.device = "cpu"
    mission = build(l2, None).mission
    assert mission.relative_motion_model == "l2" and mission.l2_c2 == SUN_EARTH_L2_C2
    assert mission.cw_mean_motion_radps == pytest.approx(SUN_EARTH_L2_MEAN_MOTION_RADPS)  # one sidereal year
    custom = build_parser().parse_args(["--scene-source", "simple", "--relative-motion", "l2", "--l2-c2", "3.19",
                                        "--cw-orbit-period-s", "5554"])
    custom.device = "cpu"
    mission = build(custom, None).mission
    assert mission.l2_c2 == 3.19 and mission.cw_mean_motion_radps == pytest.approx(LEO_N)
    for bad in (["--l2-c2", "3.9"], ["--relative-motion", "cw", "--cw-orbit-period-s", "5554", "--l2-c2", "3.9"]):
        args = build_parser().parse_args(["--scene-source", "simple", *bad])
        args.device = "cpu"
        with pytest.raises(ValueError, match="--l2-c2 needs"):
            build(args, None)


# --- E.3: drift comparison on recorded flights -------------------------------------------------------------------
def _fly(root, cfg, *, steps=1500, substeps=4, recorded_cfg=None):
    """Fly a deterministic thrust pattern through the environment and recorder, integrating like PhysX does
    (semi-implicit Euler substeps with the bridge's thrust + CW force), and return the run directory."""
    env = InspectionEnvironment(replace(cfg, episode_length_steps=steps + 10))
    env.reset(seed=3)
    env._episode_id[:] = 1
    args = SimpleNamespace(out_dir=str(root / "metrics"), run_id=root.name, backend="test", gate_min_episodes=1,
                           abort_every=0)
    recorder = FlightRunRecorder(args, recorded_cfg or env.mission_cfg)
    recorder.begin_episode()
    position, velocity = np.array([38.0, 4.0, -2.0]), np.array([-0.2, 0.05, 0.0])
    h = cfg.dt_s / substeps
    for k in range(1, steps + 1):
        command = [0.9 * math.sin(k / 400), 0.9 * math.cos(k / 300), 0.5 * math.sin(k / 250), 0, 0, 0]
        force, _ = env.prepare_action(torch.tensor([command], dtype=torch.float32))
        for _ in range(substeps):
            current = state(position, velocity)
            total = force[0].double().numpy() + env.relative_motion_force(current)[0].double().numpy()
            velocity = velocity + h * total / cfg.mass_kg
            position = position + h * velocity
        env.step(state(position, velocity), torch.tensor([k]), step_id=k)
        recorder.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
    recorder.end_episode()
    recorder.finish(state="stopped")
    return root


@pytest.mark.parametrize("model", ["none", "cw", "l2"])
def test_physics_like_flight_matches_the_rk4_replay(tmp_path, model):
    cfg = replace(FreeFlyerConfig(), relative_motion_model=model,
                  cw_mean_motion_radps=LEO_N if model != "none" else 0.0, **TILTED)
    result = drift_check(_fly(tmp_path / model, cfg))
    assert result["reference_path_length_m"] > 50
    assert result["final_drift_m"] < 0.05 and result["target_class_met"]
    assert result["relative_motion_model"] == model and result["steps"] == 1500
    assert result["relative_motion_c2"] == (SUN_EARTH_L2_C2 if model == "l2" else 1.0)


def test_wrong_rate_in_the_manifest_is_detected_as_drift(tmp_path):
    cfg = replace(FreeFlyerConfig(), relative_motion_model="cw", cw_mean_motion_radps=4 * LEO_N)
    flown = _fly(tmp_path / "run", cfg, recorded_cfg=replace(cfg, cw_mean_motion_radps=LEO_N))
    assert drift_check(flown)["final_drift_m"] > 1.0


def test_wrong_l2_coefficient_or_model_in_the_manifest_is_detected_as_drift(tmp_path):
    cfg = replace(FreeFlyerConfig(), relative_motion_model="l2", cw_mean_motion_radps=2 * LEO_N)
    as_cw = _fly(tmp_path / "cw", cfg, recorded_cfg=replace(cfg, relative_motion_model="cw"))
    assert drift_check(as_cw)["final_drift_m"] > 1.0
    low_c2 = _fly(tmp_path / "c2", cfg, recorded_cfg=replace(cfg, l2_c2=2.0))
    assert drift_check(low_c2)["final_drift_m"] > 1.0


def test_replay_is_exact_on_rk4_generated_data(tmp_path):
    """Write telemetry produced by the RK4 reference itself; the replay must reproduce it to rounding."""
    cfg = replace(FreeFlyerConfig(), relative_motion_model="cw", cw_mean_motion_radps=LEO_N)
    run = _fly(tmp_path / "run", cfg, steps=50)
    import csv
    path = run / "metrics" / "telemetry.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    s = np.array([float(rows[0][f"position_{a}_m"]) for a in "xyz"] + [float(rows[0][f"linear_velocity_{a}_mps"]) for a in "xyz"])
    for row in rows[1:]:
        a = np.array([float(row[f"applied_force_{c}_normalized"]) for c in "xyz"]) * cfg.max_thrust_n / cfg.mass_kg
        s = rk4_trajectory(s, n=LEO_N, dt_s=float(row["dt_s"]), steps=1, control=lambda t, x, a=a: a)[-1]
        row.update({f"position_{c}_m": repr(float(v)) for c, v in zip("xyz", s[:3])})
        row.update({f"linear_velocity_{c}_mps": repr(float(v)) for c, v in zip("xyz", s[3:])})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert drift_check(run, min_path_m=0)["final_drift_m"] < 1e-9


def test_drift_cli_exit_codes(tmp_path, capsys):
    run = _fly(tmp_path / "run", FreeFlyerConfig(), steps=60)
    out = tmp_path / "drift.json"
    assert run_drift_check.main(["--run", str(run), "--out", str(out), "--min-path-m", "0"]) == 0
    assert json.loads(out.read_text())["target_class_met"]
    assert run_drift_check.main(["--run", str(run)]) == 1  # 60 steps is far shorter than the 50 m class
    with pytest.raises(SystemExit) as stop:
        run_drift_check.main(["--run", str(tmp_path / "missing")])
    assert stop.value.code == 2


# --- Relative motion in the run-config schema; L2/CW and Solar orbital dynamics are mutually exclusive ---------
def _solar(model, **section):
    from interface.run_config import defaults

    config = defaults()
    config.update(scene="group1", group1_scene_mode="solar", solar_dynamics=True)
    config["relative_motion"].update(model=model, **section)
    return config


@pytest.mark.parametrize("model,section", [("cw", {"mean_motion_radps": LEO_N}), ("l2", {})])
def test_relative_motion_and_solar_dynamics_cannot_both_be_enabled(model, section):
    from interface.run_config import validate_config

    with pytest.raises(ValueError, match=f"relative motion '{model}' cannot be combined with Solar orbital dynamics"):
        validate_config(_solar(model, **section))
    assert validate_config(_solar("none"))["solar_dynamics"] is True  # Solar alone still works
    alone = validate_config({**_solar(model, **section), "solar_dynamics": False})
    assert alone["relative_motion"]["model"] == model  # each model alone still works


def test_relative_motion_section_defaults_validation_and_mission_fields():
    from interface.run_config import defaults, mission_config, relative_motion_settings, validate_config

    config = defaults()
    assert config["relative_motion"] == {"model": "none", "mean_motion_radps": None, "l2_c2": SUN_EARTH_L2_C2,
                                         "hill_radial_axis_xyz": [1.0, 0.0, 0.0],
                                         "hill_along_track_axis_xyz": [0.0, 1.0, 0.0]}
    assert relative_motion_settings(config)["relative_motion_model"] == "none"
    l2 = validate_config({**config, "relative_motion": {**config["relative_motion"], "model": "l2"}})
    mission = mission_config(FreeFlyerConfig(), l2)
    assert mission.relative_motion_model == "l2" and mission.l2_c2 == SUN_EARTH_L2_C2
    assert mission.cw_mean_motion_radps == pytest.approx(SUN_EARTH_L2_MEAN_MOTION_RADPS)  # null = sidereal year
    for bad in ({"model": "j2"}, {"model": "cw"}, {"model": "none", "mean_motion_radps": 0.001},
                {"model": "l2", "mean_motion_radps": -1.0}, {"model": "l2", "l2_c2": 1.0},
                {"model": "l2", "l2_c2": True}, {"hill_radial_axis_xyz": [1.0, 1.0, 0.0]},
                {"hill_along_track_axis_xyz": [1.0, 0.0, 0.0]}, {"hill_radial_axis_xyz": [1.0, 0.0]}):
        with pytest.raises(ValueError, match="relative_motion|mean motion"):
            validate_config({**config, "relative_motion": {**config["relative_motion"], **bad}})
    with pytest.raises(ValueError, match="Unknown|unknown"):
        validate_config({**config, "relative_motion": {**config["relative_motion"], "j2": True}})


def test_saved_config_and_set_edits_carry_relative_motion(tmp_path):
    """A saved JSON keeps its model unless a flag overrides it; --set reaches the section like any field."""
    from interface.run_config import apply_to_args, defaults

    saved = defaults()
    saved["relative_motion"].update(model="cw", mean_motion_radps=LEO_N)
    path = tmp_path / "flight.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    args = build_parser().parse_args(["--run-config", str(path)])
    assert apply_to_args(args)["relative_motion"]["model"] == "cw"  # no parser default overrides the file
    args = build_parser().parse_args(["--run-config", str(path), "--relative-motion", "l2",
                                      "--set", "relative_motion.mean_motion_radps=null", "--l2-c2", "3.19"])
    resolved = apply_to_args(args)["relative_motion"]
    assert resolved["model"] == "l2" and resolved["mean_motion_radps"] is None and resolved["l2_c2"] == 3.19
    solar = ["--scene-source", "group1", "--group1-scene-mode", "solar", "--set", "solar_dynamics=true"]
    with pytest.raises(ValueError, match="Solar orbital dynamics"):
        apply_to_args(build_parser().parse_args([*solar, "--set", 'relative_motion.model="l2"']))


def test_launcher_refuses_cw_with_solar_dynamics_before_isaac_starts():
    from interface.run_config import apply_to_args

    solar = ["--scene-source", "group1", "--group1-scene-mode", "solar", "--set", "solar_dynamics=true"]
    args = build_parser().parse_args([*solar, "--relative-motion", "cw", "--cw-orbit-period-s", "5554"])
    with pytest.raises(ValueError, match="Solar orbital dynamics"):
        apply_to_args(args)
    assert apply_to_args(build_parser().parse_args(solar))["solar_dynamics"] is True  # Solar alone still works
    cw_only = build_parser().parse_args(["--scene-source", "group1", "--relative-motion", "cw",
                                         "--cw-orbit-period-s", "5554"])
    assert apply_to_args(cw_only)["solar_dynamics"] is False  # CW alone still works


def test_config_builder_applies_the_section_and_refuses_an_unvalidated_solar_pair():
    from interface.run_config import apply_to_args, validate_config
    from tests.helpers import native_environment_config_builder

    build = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig()))
    args = build_parser().parse_args(["--scene-source", "simple", "--relative-motion", "cw",
                                      "--cw-orbit-period-s", "5554"])
    args.device = "cpu"
    resolved = apply_to_args(args)
    assert build(args, resolved).mission.relative_motion_model == "cw"
    with pytest.raises(ValueError, match="Solar orbital dynamics"):
        validate_config({**resolved, "scene": "group1", "group1_scene_mode": "solar", "solar_dynamics": True})
