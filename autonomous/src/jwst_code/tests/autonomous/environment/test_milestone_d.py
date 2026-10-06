"""Milestone D: valve deadband (D.1), actuation latency (D.2), propellant/delta-v ledger (D.4) and its
rocket-equation check (D.5), exercised through the real environment, valve model and FlightRunRecorder."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.propellant_ledger import LEDGER_FILE
from autonomous.evaluation.propellant_ledger import STANDARD_GRAVITY_MPS2
from autonomous.evaluation.propellant_ledger import constant_burn_reference
from autonomous.evaluation.propellant_ledger import read_ledger
from autonomous.evaluation.propellant_ledger import tsiolkovsky_delta_v
from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS
from autonomous.evaluation.recorder import build_telemetry_row
from autonomous.evaluation.recorder import merge_episode_recordings
from copy import deepcopy
from dataclasses import replace
from interface.group1.group1_inspector import PROFILE
from interface.group1.group1_inspector import inspector_mission
from types import SimpleNamespace
import csv
import json
import math
import pytest
import torch

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
VALVES = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
IDEAL = inspector_mission(FreeFlyerConfig())


def state(x=35.0):
    return TargetRelativeState(torch.tensor([[x, 0.0, 0.0]]), IDENTITY.clone(), torch.zeros(1, 3), torch.zeros(1, 3))


def fly(mission, commands, *, root=None, episodes=1, substeps=2):
    """Run the bridge's control-step order without PhysX: prepare_action, valve substeps, step, record.

    Returns the environment and the recorded rows; with root, rows also go through FlightRunRecorder.
    """
    env = InspectionEnvironment(replace(mission, episode_length_steps=10_000))
    recorder = None
    if root is not None:
        args = SimpleNamespace(out_dir=str(root), run_id=root.name, backend="test", gate_min_episodes=1,
                               abort_every=0, controller="scripted")
        recorder = FlightRunRecorder(args, env.mission_cfg)
    rows = []
    step_id = 0
    for episode in range(1, episodes + 1):
        env.reset(seed=episode)
        env._episode_id[:] = episode
        if recorder:
            recorder.begin_episode()
        for k, command in enumerate(commands, 1):
            step_id += 1
            env.prepare_action(torch.tensor([command], dtype=torch.float32), IDENTITY)
            if env.thrusters is not None:
                for _ in range(substeps):
                    env.physical_wrench(IDENTITY)
            env.step(state(), torch.tensor([k]), step_id=step_id)
            row = build_telemetry_row(env.get_last_telemetry(), backend="test")
            rows.append(recorder.append(row) if recorder else row)
        if recorder:
            recorder.end_episode()
    if recorder:
        recorder.finish(state="stopped")
    return env, rows


# --- D.1: minimum-impulse deadband is visible in recorded telemetry ------------------------------------------
def test_sub_pulse_commands_are_recorded_as_commanded_but_not_applied(tmp_path):
    command = [0.05, 0, 0, 0, 0, 0]
    _, rows = fly(VALVES, [command] * 60, root=tmp_path / "run")
    with (tmp_path / "run" / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        recorded = list(csv.DictReader(stream))
    commanded = [float(r["commanded_force_x_normalized"]) for r in recorded]
    applied = [float(r["applied_force_x_normalized"]) for r in recorded]
    assert all(c == pytest.approx(0.05) for c in commanded)
    suppressed = [k for k, a in enumerate(applied) if a == 0.0]
    fired = [k for k, a in enumerate(applied) if a > 0.0]
    # Every step below one minimum pulse is suppressed; accumulated residual later fires a full pulse.
    assert len(suppressed) > 40 and fired and min(fired) > 10
    assert all(applied[k] * VALVES.max_thrust_n * VALVES.dt_s >= 0.9 * VALVES.thruster_model["minimum_impulse_ns"]
               for k in fired)


def test_ideal_actuation_has_no_deadband():
    _, rows = fly(IDEAL, [[0.05, 0, 0, 0, 0, 0]] * 5)
    assert [r["applied_force_x_normalized"] for r in rows[1:]] == pytest.approx([0.05] * 4)


# --- D.2: applied action at step k equals the command issued at step k - N ------------------------------------
@pytest.mark.parametrize("latency", [0, 1, 3])
def test_applied_action_lags_the_command_by_exactly_latency_steps(latency):
    commands = [[0.1 * k, 0, 0, 0, -0.05 * k, 0] for k in range(1, 9)]
    _, rows = fly(replace(IDEAL, latency_steps=latency), commands)
    for k, row in enumerate(rows):
        expected = commands[k - latency] if k >= latency else [0.0] * 6
        assert row["commanded_force_x_normalized"] == pytest.approx(commands[k][0])
        assert row["applied_force_x_normalized"] == pytest.approx(expected[0])
        assert row["applied_torque_y_normalized"] == pytest.approx(expected[4])


# --- D.4: per-step propellant and delta-v ledger ---------------------------------------------------------------
def test_valve_ledger_matches_the_actuation_models_own_fuel_balance():
    env, rows = fly(VALVES, [[1.0, 0, 0, 0, 0, 0]] * 40)
    initial = VALVES.thruster_model["propellant_kg"]
    used = rows[-1]["propellant_used_kg"]
    assert used > 0
    assert used == pytest.approx(initial - float(env.thrusters.fuel_kg[0]), rel=1e-12)
    assert rows[-1]["propellant_remaining_kg"] == pytest.approx(float(env.thrusters.fuel_kg[0]), rel=1e-12)
    assert used == pytest.approx(rows[-1]["thruster_impulse_ns"] / (60.0 * STANDARD_GRAVITY_MPS2), rel=1e-12)
    cumulative = [r["propellant_used_kg"] for r in rows]
    assert cumulative == sorted(cumulative) and not rows[-1]["propellant_exhausted"]


def test_ideal_ledger_counts_impulse_and_delta_v_without_inventing_propellant():
    _, rows = fly(IDEAL, [[0.2, 0, 0, 0, 0, 0]] * 10)
    force = 0.2 * IDEAL.max_thrust_n
    applied_steps = 9  # latency_steps=1: the first step applies nothing
    assert rows[-1]["thruster_impulse_ns"] == pytest.approx(force * IDEAL.dt_s * applied_steps)
    assert rows[-1]["delta_v_used_mps"] == pytest.approx(force * IDEAL.dt_s * applied_steps / IDEAL.mass_kg)
    assert math.isnan(rows[-1]["propellant_used_kg"]) and math.isnan(rows[-1]["propellant_remaining_kg"])


def test_ledger_resets_each_episode_and_counts_each_control_step_once():
    env, rows = fly(VALVES, [[1.0, 0, 0, 0, 0, 0]] * 20, episodes=2)
    first, second = rows[19], rows[39]
    assert first["propellant_used_kg"] == pytest.approx(second["propellant_used_kg"], rel=1e-12)
    before = env._delta_v_used_mps.clone()
    env.step(state(), torch.tensor([21]), step_id=10_000)  # evaluation without a new prepare_action
    torch.testing.assert_close(env._delta_v_used_mps, before)


def test_exhaustion_stops_thrust_and_is_flagged_in_the_ledger(tmp_path):
    model = deepcopy(PROFILE["thruster_model"])
    model["propellant_kg"] = 1.2e-5  # under three full-thrust control steps
    mission = replace(VALVES, thruster_model=model)
    env, rows = fly(mission, [[1.0, 0, 0, 0, 0, 0]] * 30, root=tmp_path / "run")
    assert rows[-1]["propellant_exhausted"] and rows[-1]["applied_force_x_normalized"] == 0.0
    assert 0 <= rows[-1]["propellant_remaining_kg"] < 0.005 * model["propellant_kg"] + 4.3e-6
    ledger = read_ledger(tmp_path / "run" / LEDGER_FILE)
    assert ledger[0]["propellant_exhausted"] == "True" and ledger[0]["propellant_model"] == "valves"


def test_recorder_writes_ledger_and_manifest_without_changing_published_csv_headers(tmp_path):
    fly(VALVES, [[1.0, 0, 0, 0, 0, 0]] * 15, root=tmp_path / "run", episodes=2)
    run = tmp_path / "run"
    with (run / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        assert tuple(next(csv.reader(stream))) == TELEMETRY_CSV_COLUMNS and len(TELEMETRY_CSV_COLUMNS) == 72
    with (run / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        assert tuple(next(csv.reader(stream))) == EPISODE_CSV_COLUMNS and len(EPISODE_CSV_COLUMNS) == 45
    ledger = read_ledger(run / LEDGER_FILE)
    assert [row["episode_id"] for row in ledger] == ["1", "2"] and all(row["partial"] == "False" for row in ledger)
    last = json.loads((run / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert float(ledger[1]["delta_v_used_mps"]) == pytest.approx(last["delta_v_used_mps"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["propellant_ledger"]
    assert manifest["file"] == LEDGER_FILE and manifest["propellant_model"] == "valves"
    assert manifest["specific_impulse_s"] == 60.0 and manifest["propellant_initial_kg"] == 2.0
    assert "m/s" in manifest["units"]["delta_v_used_mps"] and "kg" in manifest["units"]["propellant_used_kg"]


def test_parallel_merge_renumbers_ledger_rows_with_their_episodes(tmp_path):
    for name in ("a", "b"):
        fly(VALVES, [[1.0, 0, 0, 0, 0, 0]] * 5, root=tmp_path / name / "metrics", episodes=2)
    for name in ("a", "b"):  # the merge requires completed workers
        status = json.loads((tmp_path / name / "metrics/status.json").read_text())
        status["state"] = "completed"
        (tmp_path / name / "metrics/status.json").write_text(json.dumps(status))
    merge_episode_recordings([tmp_path / "a/metrics", tmp_path / "b/metrics"], tmp_path / "out/metrics")
    merged = read_ledger(tmp_path / "out/metrics" / LEDGER_FILE)
    assert [row["episode_id"] for row in merged] == ["1", "2", "3", "4"]


# --- D.5: ledger against the closed-form rocket equation -------------------------------------------------------
def test_closed_form_reference_matches_hand_calculation():
    reference = constant_burn_reference(0.0125, 100.0, specific_impulse_s=60.0, wet_mass_kg=162.0)
    assert reference["propellant_used_kg"] == pytest.approx(1.25 / (60 * 9.80665))
    assert reference["delta_v_mps"] == pytest.approx(60 * 9.80665 * math.log(162.0 / (162.0 - 1.25 / 588.399)))
    with pytest.raises(ValueError):
        tsiolkovsky_delta_v(60.0, 1.0, 1.0)


LEDGER_TOLERANCE = 1e-6  # relative; discretisation error is ~ step propellant / (2 * mass), about 1e-8 here


@pytest.mark.parametrize("steps", [50, 400])
def test_straight_line_burn_ledger_agrees_with_tsiolkovsky(steps):
    """Constant full +x command: propellant from the valve on-times and the ledger's delta-v versus Isp g0 ln(m0/m1)."""
    env, rows = fly(VALVES, [[1.0, 0, 0, 0, 0, 0]] * steps)
    used, ledger_dv = rows[-1]["propellant_used_kg"], rows[-1]["delta_v_used_mps"]
    analytic = tsiolkovsky_delta_v(60.0, VALVES.mass_kg, used)
    assert abs(ledger_dv - analytic) <= LEDGER_TOLERANCE * analytic
    # PhysX keeps the wet mass, so its velocity change is impulse / m0, slightly below the rocket equation.
    physx_dv = rows[-1]["thruster_impulse_ns"] / VALVES.mass_kg
    assert 0 <= analytic - physx_dv <= analytic * used / VALVES.mass_kg
    print(f"D.5 evidence steps={steps}: propellant {used:.6e} kg, ledger dv {ledger_dv:.9e} m/s, "
          f"Tsiolkovsky {analytic:.9e} m/s, relative error {abs(ledger_dv - analytic) / analytic:.2e}, "
          f"constant-mass dv {physx_dv:.9e} m/s")


def test_ledger_check_fails_when_the_ledger_is_wrong():
    """The D.5 check is not vacuous: a ledger that ignored mass loss or used the wrong Isp would fail it."""
    used = 0.5
    analytic = tsiolkovsky_delta_v(60.0, VALVES.mass_kg, used)
    wrong_isp = tsiolkovsky_delta_v(70.0, VALVES.mass_kg, used)
    assert abs(wrong_isp - analytic) > LEDGER_TOLERANCE * analytic
    constant_mass = 60.0 * STANDARD_GRAVITY_MPS2 * used / VALVES.mass_kg
    assert abs(constant_mass - analytic) > LEDGER_TOLERANCE * analytic


# --- Running D.6: the valve model must be selectable from the launcher ----------------------------------------
def _native_config(monkeypatch, argv, *, run_config=True):
    import sys
    from interface.dashboard.dashboard_config import validate_config
    from interface.isaac import isaac_simulation_adapter as runner
    from launchers.run_autonomous import build_parser

    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnvCfg=lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                                      mission=FreeFlyerConfig())))
    args = build_parser().parse_args(argv)
    args.device = "cpu"
    scene = "group1" if args.scene_source == "group1" else "simple"
    return runner._build_environment_config(args, validate_config({"scene": scene}) if run_config else None).mission


def test_published_thrusters_flag_keeps_valve_authority_through_the_dashboard_config(monkeypatch):
    from interface.dashboard.dashboard_config import validate_config

    mission = _native_config(monkeypatch, ["--scene-source", "group1", "--published-thrusters",
                                           "--observation-delay-steps", "2", "--command-delay-steps", "5"])
    assert mission.thruster_model == PROFILE["thruster_model"]
    assert mission.max_thrust_n == pytest.approx(VALVES.max_thrust_n)
    assert mission.max_torque_nm == pytest.approx(VALVES.max_torque_nm)
    assert mission.velocity_limit_mps <= VALVES.velocity_limit_mps + 1e-12
    assert (mission.observation_delay_steps, mission.command_delay_steps) == (2, 5)
    # Without the flag the Dashboard config still sets ideal authority exactly as before.
    ideal = _native_config(monkeypatch, ["--scene-source", "group1"])
    ui = validate_config({"scene": "group1"})["mission"]
    assert ideal.thruster_model is None
    for name in ("max_thrust_n", "max_torque_nm", "velocity_limit_mps", "angular_velocity_limit_radps"):
        assert getattr(ideal, name) == pytest.approx(ui[name]), name


def test_published_thrusters_flag_requires_the_group1_vehicle(monkeypatch):
    with pytest.raises(ValueError, match="group1"):
        _native_config(monkeypatch, ["--scene-source", "simple", "--published-thrusters"], run_config=False)
