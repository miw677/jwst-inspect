"""C.4 close-up inspection: a reduced-standoff hold on a designated surface direction, then a safe retreat."""

from autonomous.environment.definitions import CLOSE_UP_STEP_FIELDS
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS
from autonomous.evaluation.recorder import build_telemetry_row
from dataclasses import replace
from launchers.run_autonomous import build_parser
from types import SimpleNamespace
import csv
import json
import math
import pytest
import torch

BASE = replace(FreeFlyerConfig(), episode_length_steps=6000, hold_min_steps=5, close_up_hold_steps=30)


def state(position=(25.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0)):
    return TargetRelativeState(torch.tensor([position]), torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                               torch.tensor([velocity]), torch.zeros(1, 3))


def inspecting(cfg=BASE):
    env = InspectionEnvironment(cfg)
    env.reset(seed=7)
    env._phase[:] = MissionPhase.INSPECT
    return env


def fly(env, supplied, *, steps=3000, before_step=None, recorder=None, stop_at_orbit=True):
    """Fly the real scripted controller with integrated translation (the abort/return test's harness)."""
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    cfg = env.mission_cfg
    controller = ScriptedFlightController(cfg)
    rows, phases, min_range = [], [], math.inf
    for k in range(1, steps + 1):
        if before_step:
            before_step(k, env, supplied)
        force, _ = env.prepare_action(controller.act(**env.get_controller_inputs(
            env.build_policy_observation(supplied), supplied)))
        supplied.linear_velocity_mps.add_(force * (cfg.dt_s / cfg.mass_kg))
        supplied.position_m.add_(supplied.linear_velocity_mps * cfg.dt_s)
        _, terminated, _ = env.step(supplied, torch.tensor([k]), step_id=k)
        row = build_telemetry_row(env.get_last_telemetry(), backend="test")
        rows.append(recorder.append(row) if recorder else row)
        min_range = min(min_range, float(supplied.position_m.norm()))
        if not phases or phases[-1] != row["phase"]:
            phases.append(row["phase"])
        assert not terminated.any()
        if stop_at_orbit and row["phase"] == "outer_orbit":
            break
    return rows, phases, min_range


# --- configuration -----------------------------------------------------------------------------------------------
def test_radius_defaults_midway_and_is_validated_against_keepout_and_standoff():
    cfg = FreeFlyerConfig()
    assert cfg.close_up_trigger_step == -1 and cfg.close_up_target_radius_m == pytest.approx(22.5)
    assert replace(cfg, close_up_radius_m=23.0).close_up_target_radius_m == 23.0
    for bad in ({"close_up_radius_m": -1.0}, {"close_up_hold_steps": 0},
                {"close_up_direction_xyz": (0.0, 0.0, 0.0)}, {"close_up_trigger_step": -5}):
        with pytest.raises(ValueError):
            replace(cfg, **bad)
    # The zone check waits for the final zones: 25 m is illegal on the default 20 / 25 m zones but legal on the
    # JWST scene's 19.69 / 27.395 m, which the launcher only applies after building its first mission.
    for bad in (20.5, 24.5, 25.0):
        with pytest.raises(ValueError, match="close_up_radius_m"):
            replace(cfg, close_up_radius_m=bad).validate_close_up_radius()
    replace(cfg, keepout_m=19.69, standoff_m=27.395, close_up_radius_m=25.0).validate_close_up_radius()
    with pytest.raises(ValueError, match="close_up_radius_m"):
        InspectionEnvironment(replace(cfg, close_up_radius_m=24.5))


def test_launcher_flags_reach_the_mission():
    from interface.run_config import apply_to_args
    from tests.helpers import native_environment_config_builder

    build = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig()))
    args = build_parser().parse_args(["--scene-source", "simple", "--close-up-at-step", "900",
                                      "--close-up-radius-m", "23", "--close-up-direction", "1", "0.2", "0",
                                      "--close-up-hold-steps", "80"])
    args.device = "cpu"
    mission = build(args, apply_to_args(args)).mission
    assert (mission.close_up_trigger_step, mission.close_up_radius_m, mission.close_up_hold_steps) == (900, 23.0, 80)
    assert mission.close_up_direction_xyz == (1.0, 0.2, 0.0)
    off = build_parser().parse_args(["--scene-source", "simple"])
    off.device = "cpu"
    assert build(off, apply_to_args(off)).mission.close_up_trigger_step == -1


# --- command rules and path safety ------------------------------------------------------------------------------
def test_close_up_is_only_accepted_during_inspection_and_targets_the_close_radius():
    env = InspectionEnvironment(BASE)
    env.reset(seed=7)
    env._phase[:] = MissionPhase.APPROACH
    assert not env.request_flight_command("close_up", state())["accepted"]
    env._phase[:] = MissionPhase.INSPECT
    assert env.request_flight_command("close_up", state((25.0, 0.0, 0.0)))["accepted"]
    assert int(env._phase[0]) == MissionPhase.HOVER and bool(env._close_up_active[0])
    torch.testing.assert_close(env._hover_position_m[0], torch.tensor([22.5, 0.0, 0.0]))


def test_designated_direction_sets_the_point_and_an_unsafe_path_is_refused():
    env = inspecting(replace(BASE, close_up_direction_xyz=(1.0, 0.3, 0.0)))
    assert env.request_flight_command("close_up", state((25.0, 0.0, 0.0)))["accepted"]
    point = env._hover_position_m[0]
    assert float(point.norm()) == pytest.approx(22.5, rel=1e-5) and float(point[1]) > 0
    # The far side of the target: the straight path would cut through the keep-out sphere.
    behind = inspecting(replace(BASE, close_up_direction_xyz=(-1.0, 0.0, 0.0)))
    result = behind.request_flight_command("close_up", state((25.0, 0.0, 0.0)))
    assert not result["accepted"] and "keep-out" in result["reason"]
    assert int(behind._phase[0]) == MissionPhase.INSPECT and not behind._close_up_active.any()
    clearance = behind.close_up_path_clearance_m(torch.tensor([[25.0, 0.0, 0.0]]), torch.tensor([[-22.5, 0.0, 0.0]]))
    assert float(clearance[0]) == pytest.approx(0.0, abs=1e-6)


# --- the flown maneuver --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("direction", [None, (1.0, 0.3, 0.0)])
def test_scripted_flight_enters_holds_and_retreats_to_the_outer_orbit(direction):
    cfg = replace(BASE, close_up_direction_xyz=direction)
    env = inspecting(cfg)
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    point = env._hover_position_m[0].clone()
    rows, phases, min_range = fly(env, supplied)
    assert phases[:3] == ["hover", "abort", "outer_orbit"]
    hold = [r for r in rows if r["close_up_active"]]
    settled = next(i for i, r in enumerate(rows) if r["hover_completed_event"])
    finished = next(i for i, r in enumerate(rows) if r["close_up_completed_event"])
    assert finished > settled and rows[finished]["close_up_hold_steps"] == cfg.close_up_hold_steps
    assert rows[finished]["abort_trigger_event"]  # the retreat is the existing abort maneuver
    assert hold and all(r["phase"] == "hover" for r in hold)
    assert min_range >= cfg.close_up_target_radius_m - 0.2 and min_range > cfg.keepout_m + cfg.standoff_tolerance_m
    reached = torch.tensor([[rows[finished][f"position_{a}_m"] for a in "xyz"]])
    assert float(torch.linalg.norm(reached[0] - point)) < 0.2
    assert not any(r["keepout_violation"] or r["velocity_violation"] or r["corridor_violation"] for r in rows)
    assert abs(math.dist([0, 0, 0], [rows[-1][f"position_{a}_m"] for a in "xyz"])
               - cfg.abort_orbit_radius_m) <= cfg.standoff_tolerance_m


def test_a_safety_flag_during_the_close_up_starts_the_retreat_at_once():
    env = inspecting()
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]

    def overspeed(k, env, s):
        if k == 40:  # well before the hold completes
            s.linear_velocity_mps[0] = torch.tensor([0.0, 3 * env.mission_cfg.velocity_limit_mps, 0.0])

    rows, phases, _ = fly(env, supplied, before_step=overspeed, steps=60, stop_at_orbit=False)
    aborted = [i for i, r in enumerate(rows) if r["close_up_aborted_event"]]
    assert aborted and rows[aborted[0]]["velocity_violation"] and rows[aborted[0]]["abort_trigger_event"]
    assert not rows[aborted[0]]["close_up_completed_event"] and "abort" in phases


def test_an_abort_command_during_the_close_up_records_the_aborted_event():
    # An Abort command (or the propellant reserve, or recovery) ends the close-up through the phase change;
    # telemetry must say so rather than let the active flag drop silently.
    env = inspecting()
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]

    def abort_at_20(k, env, s):
        if k == 20:
            assert env.request_flight_command("abort", s)["accepted"]

    rows, phases, _ = fly(env, supplied, before_step=abort_at_20, steps=40, stop_at_orbit=False)
    aborted = [i + 1 for i, r in enumerate(rows) if r["close_up_aborted_event"]]
    assert aborted and aborted[0] >= 20 and "abort" in phases
    assert not any(r["close_up_active"] for r in rows[aborted[0]:]) and not any(r["close_up_completed_event"] for r in rows)


def test_scheduled_trigger_waits_for_inspection():
    env = InspectionEnvironment(replace(BASE, close_up_trigger_step=10))
    env.reset(seed=7)
    env._phase[:] = MissionPhase.APPROACH
    supplied = state()

    def inspect_from_15(k, env, s):
        # At standoff the task would reach INSPECT by itself within a few steps; hold APPROACH until step 15.
        if not env._close_up_active.any():
            env._phase[:] = MissionPhase.INSPECT if k >= 15 else MissionPhase.APPROACH

    rows, _, _ = fly(env, supplied, before_step=inspect_from_15, steps=20, stop_at_orbit=False)
    started = [i + 1 for i, r in enumerate(rows) if r["close_up_started_event"]]
    assert started == [15] and int(env._close_up_trigger_step[0]) == -1


def test_a_due_scheduled_abort_goes_before_a_scheduled_close_up():
    # Both wait for the first INSPECT step; the close-up must not hold the injected abort back (2026-10-15 valve
    # flight: the abort fired 23,800 steps late and did not complete).
    env = InspectionEnvironment(replace(BASE, close_up_trigger_step=1, abort_trigger_step=1))
    env.reset(seed=7)
    rows, phases, _ = fly(env, state(), steps=3000)   # until the abort reaches the holding orbit
    triggered = [i for i, r in enumerate(rows) if r["abort_trigger_event"]]
    assert triggered and not any(r["close_up_started_event"] for r in rows[:triggered[0] + 1])
    assert "outer_orbit" in phases and not any(r["close_up_started_event"] for r in rows)


def test_continue_inspection_ends_the_close_up():
    env = inspecting()
    supplied = state()
    env.request_flight_command("close_up", supplied)
    fly(env, supplied, steps=20, stop_at_orbit=False)
    assert env.request_flight_command("continue_inspection", supplied)["accepted"]
    rows, _, _ = fly(env, supplied, steps=5, stop_at_orbit=False)
    assert not any(r["close_up_active"] for r in rows) and not env._close_up_active.any()


def test_close_up_markers_reach_jsonl_while_the_csv_header_is_unchanged(tmp_path):
    args = SimpleNamespace(out_dir=str(tmp_path), run_id="c4", backend="test", gate_min_episodes=1, abort_every=0)
    env = inspecting()
    supplied = state()
    recorder = FlightRunRecorder(args, env.mission_cfg)
    recorder.begin_episode()
    env.request_flight_command("close_up", supplied)
    fly(env, supplied, recorder=recorder, steps=400)
    recorder.end_episode()
    recorder.finish(state="stopped")
    with (tmp_path / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        assert tuple(next(csv.reader(stream))) == TELEMETRY_CSV_COLUMNS
    lines = [json.loads(line) for line in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(field in lines[0] for field in CLOSE_UP_STEP_FIELDS)
    assert any(line["close_up_completed_event"] for line in lines)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["mission"]
    assert manifest["close_up_hold_steps"] == 30


def test_close_up_command_respects_the_comms_delay():
    env = inspecting(replace(BASE, command_delay_steps=3))
    supplied = state()
    queued = env.request_flight_command("close_up", supplied)
    assert queued["queued"] and int(env._phase[0]) == MissionPhase.INSPECT

    def hold_inspect(k, env, s):  # keep the synthetic state in INSPECT until the uplink arrives
        if not env._close_up_active.any():
            env._phase[:] = MissionPhase.INSPECT

    rows, _, _ = fly(env, supplied, before_step=hold_inspect, steps=8, stop_at_orbit=False)
    assert env.delivered_commands[-1]["command"] == "close_up" and env.delivered_commands[-1]["accepted"]
    assert any(r["close_up_started_event"] for r in rows)


def test_close_up_section_defaults_validation_set_and_saved_config(tmp_path):
    """The close-up options live in the run-config schema: defaults, validation, --set and saved JSON."""
    import json
    from interface.run_config import apply_to_args, close_up_settings, defaults, mission_config, validate_config

    config = defaults()
    assert config["close_up"] == {"trigger_step": -1, "radius_m": 0.0, "direction_xyz": None, "hold_steps": 50,
                                  "fuel_margin": 2.0, "min_speed_mps": 0.01, "timeout_steps": 0, "timeout_factor": 10.0, "return": True}
    assert close_up_settings(config)["close_up_trigger_step"] == -1
    for bad in ({"trigger_step": -2}, {"trigger_step": 1.5}, {"hold_steps": 0}, {"radius_m": -1.0},
                {"radius_m": True}, {"direction_xyz": [0, 0, 0]}, {"direction_xyz": [1, 0]},
                {"fuel_margin": 0.5}, {"min_speed_mps": 0}, {"fuel_margin": True}, {"timeout_steps": -1},
                {"timeout_steps": 2.5}, {"timeout_factor": 0.5}, {"timeout_factor": True}, {"return": 1}):
        with pytest.raises(ValueError, match="close_up"):
            validate_config({**config, "close_up": {**config["close_up"], **bad}})
    with pytest.raises(ValueError, match="Unknown|unknown"):
        validate_config({**config, "close_up": {**config["close_up"], "speed": 1}})
    scheduled = validate_config({**config,
                                 "close_up": {**config["close_up"], "trigger_step": 900, "direction_xyz": [1, 0, 0]}})
    mission = mission_config(FreeFlyerConfig(), scheduled)
    assert mission.close_up_trigger_step == 900 and mission.close_up_direction_xyz == (1.0, 0.0, 0.0)
    saved = {**scheduled, "close_up": {**scheduled["close_up"], "hold_steps": 70}}
    path = tmp_path / "flight.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    resolved = apply_to_args(build_parser().parse_args(["--run-config", str(path)]))
    assert resolved["close_up"]["hold_steps"] == 70 and resolved["close_up"]["trigger_step"] == 900
    edited = apply_to_args(build_parser().parse_args(["--run-config", str(path), "--close-up-hold-steps", "90",
                                                      "--set", "close_up.trigger_step=1200"]))
    assert edited["close_up"]["hold_steps"] == 90 and edited["close_up"]["trigger_step"] == 1200



# --- propellant: a close-up only starts if the tank stays above the reserve afterwards ---------------------------
def _valve_env_at_standoff(**mission):
    from interface.group1.group1_inspector import inspector_mission
    cfg = replace(inspector_mission(FreeFlyerConfig(), use_published_thrusters=True), episode_length_steps=6000,
                  close_up_hold_steps=30, **mission)
    env = inspecting(cfg)
    env.step_count[:] = 1000                      # 100 s flown
    env._propellant_used_kg[:] = 0.01             # measured burn rate 1e-4 kg/s
    return env, cfg, state((cfg.standoff_m, 0.0, 0.0))


def _needed_kg(cfg, supplied):
    distance = cfg.standoff_m - cfg.close_up_target_radius_m
    duration = cfg.close_up_hold_steps * cfg.dt_s + 2 * distance / cfg.close_up_min_speed_mps
    return cfg.close_up_fuel_margin * (0.01 / (1000 * cfg.dt_s)) * duration


def test_close_up_starts_when_the_tank_stays_above_the_reserve():
    env, cfg, supplied = _valve_env_at_standoff()
    reserve = cfg.propellant_reserve_fraction * cfg.thruster_model["propellant_kg"]
    env.thrusters.fuel_kg[:] = reserve + _needed_kg(cfg, supplied) + 1e-3
    assert env.request_flight_command("close_up", supplied)["accepted"]
    assert bool(env._close_up_active[0]) and not bool(env._close_up_fuel_refused_event[0])
    assert float(env._close_up_fuel_needed_kg[0]) == pytest.approx(_needed_kg(cfg, supplied), rel=1e-6)


def test_close_up_is_refused_when_it_would_dip_into_the_reserve():
    env, cfg, supplied = _valve_env_at_standoff()
    reserve = cfg.propellant_reserve_fraction * cfg.thruster_model["propellant_kg"]
    env.thrusters.fuel_kg[:] = reserve + _needed_kg(cfg, supplied) - 1e-3
    result = env.request_flight_command("close_up", supplied)
    assert not result["accepted"] and "propellant" in result["reason"]
    assert int(env._phase[0]) == MissionPhase.INSPECT and not env._close_up_active.any()
    assert bool(env._close_up_fuel_refused_event[0]) and bool(env._close_up_refused_event[0])


def test_close_up_is_refused_once_the_reserve_rule_has_fired():
    env, cfg, supplied = _valve_env_at_standoff()
    env._propellant_reserve[:] = True
    result = env.request_flight_command("close_up", supplied)
    assert not result["accepted"] and "reserve" in result["reason"].lower()


def test_scheduled_close_up_without_enough_propellant_is_skipped_and_not_retried():
    env, cfg, supplied = _valve_env_at_standoff(close_up_trigger_step=10)
    env.thrusters.fuel_kg[:] = cfg.propellant_reserve_fraction * cfg.thruster_model["propellant_kg"] + 1e-6
    env._start_scheduled_close_up(supplied)
    assert not env._close_up_active.any() and bool(env._close_up_fuel_refused_event[0])
    assert int(env._close_up_trigger_step[0]) == -1


def test_a_vehicle_without_a_propellant_model_has_no_fuel_check():
    env = inspecting()
    assert env.thrusters is None
    assert env.request_flight_command("close_up", state((25.0, 0.0, 0.0)))["accepted"]
    assert not env._close_up_fuel_refused_event.any()


@pytest.mark.parametrize("field,value", [("close_up_fuel_margin", 0.5), ("close_up_min_speed_mps", 0.0),
                                         ("close_up_fuel_margin", float("nan"))])
def test_fuel_knobs_are_validated(field, value):
    with pytest.raises(ValueError, match=field):
        replace(BASE, **{field: value})


# --- hold timeout ------------------------------------------------------------------------------------------------
def _jitter(k, env, s):
    """A disturbance that keeps the hover from ever settling: a 2 cm/s kick every step, alternating in sign."""
    if env._close_up_active.any():
        kick = 2 * env.mission_cfg.settled_speed_tolerance_mps
        s.linear_velocity_mps[0, 1] = kick if k % 2 else -kick


@pytest.mark.parametrize("direction", [None, (1.0, 0.3, 0.0), (0.8, -0.2, 0.5)])
def test_a_hover_that_never_settles_retreats_at_the_deadline(direction):
    cfg = replace(BASE, close_up_direction_xyz=direction)
    env = inspecting(cfg)
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    deadline = int(env._close_up_deadline[0])
    rows, phases, _ = fly(env, supplied, before_step=_jitter, steps=deadline + 2000)
    timed_out = [i for i, r in enumerate(rows) if r["close_up_timeout_event"]]
    assert len(timed_out) == 1 and rows[timed_out[0]]["step"] == deadline
    assert rows[timed_out[0]]["abort_trigger_event"] and not rows[timed_out[0]]["close_up_completed_event"]
    assert not any(r["hover_completed_event"] for r in rows)       # it never settled, which is the case under test
    assert phases[:3] == ["hover", "abort", "outer_orbit"]          # the retreat still reaches the holding orbit
    assert not any(r["keepout_violation"] or r["corridor_violation"] for r in rows)


@pytest.mark.parametrize("direction", [None, (1.0, 0.3, 0.0), (0.8, -0.2, 0.5)])
def test_a_close_up_that_settles_finishes_before_its_derived_deadline(direction):
    cfg = replace(BASE, close_up_direction_xyz=direction)
    env = inspecting(cfg)
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    deadline = int(env._close_up_deadline[0])
    rows, phases, _ = fly(env, supplied)
    finished = next(r["step"] for r in rows if r["close_up_completed_event"])
    assert finished < deadline and not any(r["close_up_timeout_event"] for r in rows)
    assert phases[:3] == ["hover", "abort", "outer_orbit"]


def test_the_deadline_is_derived_from_the_travel_time_or_set_explicitly():
    env = inspecting()
    supplied = state()
    points = env.close_up_points(supplied.position_m)
    distance = float(torch.linalg.norm(points - supplied.position_m))
    cfg = env.mission_cfg
    expected = cfg.close_up_hold_steps + math.ceil(cfg.close_up_timeout_factor * distance
                                                   / (cfg.maneuver_cruise_speed_mps * cfg.dt_s))
    assert int(env.close_up_timeout_steps(supplied, points)[0]) == expected
    explicit = inspecting(replace(BASE, close_up_timeout_steps=400))
    assert int(explicit.close_up_timeout_steps(supplied, points)[0]) == 400
    for bad in ({"close_up_timeout_steps": -1}, {"close_up_timeout_steps": BASE.close_up_hold_steps},
                {"close_up_timeout_factor": 0.5}, {"close_up_timeout_factor": float("nan")}):
        with pytest.raises(ValueError, match="close_up_timeout"):
            replace(BASE, **bad)


def test_timeout_knobs_reach_the_mission_through_the_run_config():
    from interface.run_config import apply_to_args, close_up_settings

    config = apply_to_args(build_parser().parse_args(["--set", "close_up.timeout_steps=900",
                                                      "--set", "close_up.timeout_factor=4"]))
    settings = close_up_settings(config)
    assert settings["close_up_timeout_steps"] == 900 and settings["close_up_timeout_factor"] == 4.0


# --- back to inspection after the close-up -------------------------------------------------------------------------
@pytest.mark.parametrize("direction", [None, (1.0, 0.3, 0.0), (0.8, -0.2, 0.5)])
def test_a_completed_close_up_returns_to_inspection_after_its_retreat(direction):
    env = inspecting(replace(BASE, close_up_direction_xyz=direction))
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    rows, phases, _ = fly(env, supplied, steps=5000, stop_at_orbit=False)
    assert phases[:4] == ["hover", "abort", "outer_orbit", "return"] and phases[-1] == "inspect", phases
    assert sum(r["close_up_completed_event"] for r in rows) == 1
    assert sum(r["abort_completed_event"] for r in rows) == 1 and any(r["return_completed_event"] for r in rows)
    assert not any(r["keepout_violation"] or r["corridor_violation"] or r["velocity_violation"] for r in rows)


def test_a_timed_out_close_up_also_returns_but_a_safety_retreat_stays_out():
    env = inspecting()
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    deadline = int(env._close_up_deadline[0])
    _, phases, _ = fly(env, supplied, before_step=_jitter, steps=deadline + 5000, stop_at_orbit=False)
    assert "return" in phases and phases[-1] == "inspect"

    env = inspecting()
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]

    def overspeed(k, env, s):
        # 10 % over the speed limit: a real safety flag the 0.5 N test vehicle can still recover from (three times the
        # limit, as the 60-step safety test uses, carries it out of the 50 m range before the long flight here ends).
        if k == 40:
            s.linear_velocity_mps[0] = torch.tensor([0.0, 1.1 * env.mission_cfg.velocity_limit_mps, 0.0])

    rows, phases, _ = fly(env, supplied, before_step=overspeed, steps=4000, stop_at_orbit=False)
    assert any(r["close_up_aborted_event"] for r in rows)              # the safety flag ended the close-up
    assert "outer_orbit" in phases and "return" not in phases       # the operator decides after a safety retreat


def _recorded_episode(tmp_path, before_step=None, steps=5000):
    """Fly a close-up through the real recorder and return its episodes.csv row and telemetry rows."""
    args = SimpleNamespace(out_dir=str(tmp_path), run_id="c4", backend="test", gate_min_episodes=1, abort_every=0)
    env = inspecting()
    supplied = state()
    recorder = FlightRunRecorder(args, env.mission_cfg)
    recorder.begin_episode()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    rows, phases, _ = fly(env, supplied, before_step=before_step, recorder=recorder, steps=steps, stop_at_orbit=False)
    recorder.end_episode()
    recorder.finish(state="stopped")
    with (tmp_path / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))[-1], rows, phases


def test_a_completed_close_up_is_a_nominal_episode_and_its_hold_counts_toward_standoff(tmp_path):
    # The gate splits nominal from injected-abort episodes; the close-up's planned retreat must not make a nominal
    # flight an abort episode (on 2026-10-16 every nominal close-up flight failed the gate with no nominal episode).
    # The close-up gets no exemption: its hold counts toward standoff error like every other inspection step.
    episode, rows, phases = _recorded_episode(tmp_path)
    assert phases[-1] == "inspect"
    assert episode["abort_injected"] == "False" and episode["abort_success"] == "True"
    assert episode["abort_count"] == "1" and episode["abort_completed_count"] == "1"
    nominal = [r for r in rows if r["phase"] in ("hold", "inspect", "hover", "complete") and not r["abort_requested"]]
    assert any(r["close_up_active"] for r in nominal)                  # the hold is among the standoff steps
    expected = sum(float(r["standoff_error_m"]) for r in nominal) / len(nominal)
    assert float(episode["standoff_mae_m"]) == pytest.approx(expected, rel=1e-6)
    assert float(episode["min_range_m"]) > BASE.keepout_m and episode["keepout_violation_count"] == "0"


def test_a_safety_retreat_from_a_close_up_is_still_an_abort_episode(tmp_path):
    def overspeed(k, env, s):
        if k == 40:
            s.linear_velocity_mps[0] = torch.tensor([0.0, 1.1 * env.mission_cfg.velocity_limit_mps, 0.0])

    episode, rows, _ = _recorded_episode(tmp_path, before_step=overspeed, steps=4000)
    assert any(r["close_up_aborted_event"] for r in rows)
    assert episode["abort_injected"] == "True"


def test_close_up_return_can_be_switched_off():
    env = inspecting(replace(BASE, close_up_return=False))
    supplied = state()
    assert env.request_flight_command("close_up", supplied)["accepted"]
    _, phases, _ = fly(env, supplied, steps=5000, stop_at_orbit=False)
    assert phases[-1] == "outer_orbit" and "return" not in phases
    with pytest.raises(ValueError, match="close_up_return"):
        replace(BASE, close_up_return=1)
