"""D.6 follow-up: the propellant-reserve retreat and the propellant-saving deadbands of the Scripted controller."""

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import Maneuver
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import RESERVE_STEP_FIELDS
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.definitions import build_observation
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS
from autonomous.evaluation.recorder import build_telemetry_row
from copy import deepcopy
from dataclasses import replace
from interface.group1.group1_inspector import PROFILE
from interface.group1.group1_inspector import inspector_mission
import math
import pytest
import torch

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
VALVES = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
FULL_THRUST = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def state(x=35.0):
    return TargetRelativeState(torch.tensor([[x, 0.0, 0.0]]), IDENTITY.clone(), torch.zeros(1, 3), torch.zeros(1, 3))


def small_tank(propellant_kg=1.2e-4, **mission):
    """A valve vehicle whose tank lasts a few dozen full-thrust control steps."""
    model = deepcopy(PROFILE["thruster_model"])
    model["propellant_kg"] = propellant_kg
    return replace(VALVES, thruster_model=model, episode_length_steps=10_000, **mission)


def fly(mission, steps, *, x=35.0):
    """The bridge's control-step order without PhysX at a fixed position; returns the environment and rows."""
    env = InspectionEnvironment(mission)
    env.reset(seed=1)
    env._episode_id[:] = 1
    rows = []
    for k in range(1, steps + 1):
        env.prepare_action(torch.tensor([FULL_THRUST]), IDENTITY)
        if env.thrusters is not None:
            for _ in range(2):
                env.physical_wrench(IDENTITY)
        env.step(state(x), torch.tensor([k]), step_id=k)
        rows.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
    return env, rows


# --- propellant reserve ---------------------------------------------------------------------------------------
def test_reserve_starts_the_retreat_once_when_the_tank_reaches_the_reserve():
    mission = small_tank()
    env, rows = fly(mission, 60)
    reserve_kg = mission.propellant_reserve_fraction * mission.thruster_model["propellant_kg"]
    events = [i for i, row in enumerate(rows) if row["propellant_reserve_event"]]
    assert len(events) == 1, events
    first = events[0]
    assert rows[first]["propellant_remaining_kg"] <= reserve_kg < rows[first - 1]["propellant_remaining_kg"]
    assert rows[first]["phase"] == "abort" and rows[first]["abort_id"] == 1
    assert not any(row["propellant_reserve_active"] for row in rows[:first])
    assert all(row["propellant_reserve_active"] for row in rows[first:])
    assert int(env._abort_id[0]) == 1   # latched: never re-triggered while the tank keeps draining


def test_reserve_is_off_at_zero_and_never_applies_to_ideal_actuation():
    _, off = fly(small_tank(propellant_reserve_fraction=0.0), 60)
    assert not any(row["propellant_reserve_event"] or row["propellant_reserve_active"] for row in off)
    assert off[-1]["propellant_exhausted"]   # the old behaviour: the tank runs dry
    _, ideal = fly(replace(inspector_mission(FreeFlyerConfig()), episode_length_steps=10_000), 60)
    assert not any(row["propellant_reserve_active"] for row in ideal)


def test_reserve_blocks_return_and_inspection_commands_but_not_abort():
    env, _ = fly(small_tank(), 60)
    env._phase[:] = int(MissionPhase.OUTER_ORBIT)
    refused = env.request_flight_command("return_to_inspect", state())
    assert not refused["accepted"] and "Propellant reserve" in refused["reason"]
    env._phase[:] = int(MissionPhase.INSPECT)
    assert not env.request_flight_command("hover", state())["accepted"]
    assert env.request_flight_command("abort", state())["accepted"]


def test_reaching_the_holding_orbit_on_reserve_ends_the_run_after_the_retreat_settles():
    # The reserve retreat is an abort maneuver. Ending the run while it is still pending would record the
    # intended retreat as a failed abort (abort_injected with abort_success False), so the stop waits for it.
    mission = small_tank()
    env, rows = fly(mission, 60)
    assert int(env._pending_maneuver[0]) == int(Maneuver.ABORT)
    env._phase[:] = int(MissionPhase.OUTER_ORBIT)
    # Arrived at the holding orbit but not yet cruising (no tangential speed): no stop, abort still pending.
    _, terminated, _ = env.step(state(mission.abort_orbit_radius_m), torch.tensor([61]), step_id=61)
    row = build_telemetry_row(env.get_last_telemetry(), backend="test")
    assert not bool(terminated[0]) and not row["abort_failed_event"] and not row["abort_completed_event"]
    # Cruising at the abort orbit: the abort completes this step; the stop follows on the next one.
    cruising = TargetRelativeState(
        torch.tensor([[mission.abort_orbit_radius_m, 0.0, 0.0]]), IDENTITY.clone(),
        torch.tensor([[0.0, mission.maneuver_cruise_speed_mps, 0.0]]), torch.zeros(1, 3),
    )
    _, terminated, _ = env.step(cruising, torch.tensor([62]), step_id=62)
    row = build_telemetry_row(env.get_last_telemetry(), backend="test")
    assert row["abort_completed_event"] and not row["abort_failed_event"] and not bool(terminated[0])
    _, terminated, _ = env.step(cruising, torch.tensor([63]), step_id=63)
    row = build_telemetry_row(env.get_last_telemetry(), backend="test")
    assert bool(terminated[0]) and row["termination_reason"] == "propellant_reserve"
    assert row["abort_success"] and not row["abort_failed_event"] and int(env._abort_completed_count[0]) == 1
    # A real safety event keeps its own, higher-priority reason.
    env2, _ = fly(mission, 60)
    env2._phase[:] = int(MissionPhase.OUTER_ORBIT)
    env2.step(state(x=mission.max_range_m + 1), torch.tensor([61]), step_id=61)
    assert build_telemetry_row(env2.get_last_telemetry(), backend="test")["termination_reason"] == "outside_max_range"


def test_reserve_markers_reach_jsonl_while_the_csv_header_is_unchanged():
    _, rows = fly(small_tank(), 3)
    assert all(field in rows[-1] for field in RESERVE_STEP_FIELDS)
    assert not set(RESERVE_STEP_FIELDS) & set(TELEMETRY_CSV_COLUMNS)


def test_reserve_fraction_is_validated_and_settable_from_the_run_config():
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    for bad in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="propellant_reserve_fraction"):
            replace(FreeFlyerConfig(), propellant_reserve_fraction=bad)
    config = apply_to_args(build_parser().parse_args(["--set", "mission.propellant_reserve_fraction=0.4"]))
    assert config["mission"]["propellant_reserve_fraction"] == 0.4
    with pytest.raises(ValueError, match="propellant_reserve_fraction"):
        apply_to_args(build_parser().parse_args(["--set", "mission.propellant_reserve_fraction=0.95"]))


# --- propellant-saving deadbands ----------------------------------------------------------------------------
def _observation(*, velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0), cfg=None):
    return build_observation(
        position_m=torch.tensor(((26.0, 0.0, 0.0),), dtype=torch.float64),
        quaternion_xyzw=torch.tensor(((0.0, 0.0, 0.0, 1.0),), dtype=torch.float64),
        linear_velocity_mps=torch.tensor((velocity,), dtype=torch.float64),
        angular_velocity_radps=torch.tensor((angular_velocity,), dtype=torch.float64),
        coverage_fraction=torch.zeros(1, dtype=torch.float64),
        abort_requested=torch.zeros(1, dtype=torch.bool), cfg=cfg or FreeFlyerConfig(),
    )


def _force(policy, desired, monkeypatch):
    """Force during inspection, where the propellant-saving deadbands apply (maneuvers keep full authority)."""
    controller = ScriptedFlightController(FreeFlyerConfig(), policy)
    monkeypatch.setattr(controller, "_compute_target_velocity",
                        lambda *a, **k: torch.tensor([desired], dtype=torch.float64))
    return controller.act(_observation(), inspection_enabled=True)[0, :3]


def test_velocity_deadband_coasts_on_small_errors_and_is_inert_outside_it(monkeypatch):
    saver = ScriptedControllerConfig(velocity_deadband_mps=0.01)
    assert torch.count_nonzero(_force(saver, (0.006, 0.0, 0.006), monkeypatch)) == 0   # |error| 0.0085 < 0.01
    assert torch.count_nonzero(_force(ScriptedControllerConfig(), (0.006, 0.0, 0.006), monkeypatch)) > 0
    torch.testing.assert_close(_force(saver, (0.05, 0.0, 0.0), monkeypatch),
                               _force(ScriptedControllerConfig(), (0.05, 0.0, 0.0), monkeypatch))


def test_velocity_deadband_acts_only_during_inspection_so_maneuvers_can_settle(monkeypatch):
    # abort / return / hover must settle within settled_speed_tolerance_mps (1.2 mm/s for the valve Inspector),
    # below any useful deadband; with inspection off the controller keeps correcting small errors.
    saver = ScriptedControllerConfig(velocity_deadband_mps=0.01)
    controller = ScriptedFlightController(FreeFlyerConfig(), saver)
    monkeypatch.setattr(controller, "_compute_target_velocity",
                        lambda *a, **k: torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64))
    small_drift = _observation(velocity=(0.006, 0.0, 0.006))      # |error| 0.0085 < 0.01
    assert torch.count_nonzero(controller.act(small_drift, inspection_enabled=True)[0, :3]) == 0
    assert torch.count_nonzero(controller.act(small_drift, inspection_enabled=False)[0, :3]) > 0


def _torque(policy, angle_deg, rate_radps):
    controller = ScriptedFlightController(FreeFlyerConfig(), policy)
    half = math.radians(angle_deg) / 2
    desired = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]], dtype=torch.float64)
    return controller.torque_for_attitude(_observation(angular_velocity=(0.0, 0.0, rate_radps)), desired)[0]


def test_attitude_deadband_coasts_only_when_pointing_and_rate_are_both_quiet():
    # The flight settings (1 degree, 0.002 rad/s): the PD request at 0.5 degrees is ~0.006 rad/s, so a rule that
    # compared the request with the rate deadband would never coast; the rule compares the actual turn rate.
    saver = ScriptedControllerConfig(attitude_deadband_deg=1.0, angular_rate_deadband_radps=0.002)
    assert torch.count_nonzero(_torque(saver, 0.5, 0.0)) == 0
    assert torch.count_nonzero(_torque(saver, 0.9, 0.001)) == 0
    assert torch.count_nonzero(_torque(ScriptedControllerConfig(), 0.5, 0.0)) > 0
    assert torch.count_nonzero(_torque(saver, 0.5, 0.05)) > 0     # spinning: damp it even when pointed
    assert torch.count_nonzero(_torque(saver, 5.0, 0.0)) > 0      # outside the deadband: correct it


def test_saver_saturates_force_as_a_vector_keeping_its_direction(monkeypatch):
    # Per-axis clipping turns a saturated (1.0, 0.2, 0) request into a diagonal (1, 1, 0) thrust.
    default = _force(ScriptedControllerConfig(), (1.0, 0.2, 0.0), monkeypatch)
    saver = _force(ScriptedControllerConfig(velocity_deadband_mps=0.002), (1.0, 0.2, 0.0), monkeypatch)
    torch.testing.assert_close(default, torch.tensor([1.0, 1.0, 0.0], dtype=default.dtype))
    torch.testing.assert_close(saver, torch.tensor([1.0, 0.2, 0.0], dtype=saver.dtype))
    request = torch.tensor([[10.0, 2.0, 0.0]], dtype=torch.float64)   # a turn far beyond the torque budget
    clipped = ScriptedFlightController(FreeFlyerConfig()).torque_for_angular_velocity(_observation(), request)[0]
    scaled = ScriptedFlightController(FreeFlyerConfig(), ScriptedControllerConfig(
        attitude_deadband_deg=1.0, angular_rate_deadband_radps=0.002)).torque_for_angular_velocity(_observation(), request)[0]
    torch.testing.assert_close(clipped, torch.tensor([1.0, 1.0, 0.0], dtype=clipped.dtype))
    torch.testing.assert_close(scaled, torch.tensor([1.0, 0.2, 0.0], dtype=scaled.dtype))


def test_deadband_settings_are_validated_and_reach_the_run_config():
    from interface.run_config import apply_to_args, validate_config
    from launchers.run_autonomous import build_parser

    for bad in ({"velocity_deadband_mps": -0.1}, {"attitude_deadband_deg": 1.0},
                {"angular_rate_deadband_radps": 0.01}, {"velocity_deadband_mps": float("nan")}):
        with pytest.raises(ValueError):
            ScriptedControllerConfig(**bad)
    assert ScriptedControllerConfig() == ScriptedControllerConfig(velocity_deadband_mps=0.0)   # off by default
    config = apply_to_args(build_parser().parse_args([
        "--set", "scripted.velocity_deadband_mps=0.002", "--set", "scripted.attitude_deadband_deg=1.0",
        "--set", "scripted.angular_rate_deadband_radps=0.002",
    ]))
    policy = ScriptedControllerConfig(**config["scripted"])
    assert (policy.velocity_deadband_mps, policy.attitude_deadband_deg, policy.angular_rate_deadband_radps) == (
        0.002, 1.0, 0.002)
    with pytest.raises(ValueError, match="set together"):
        validate_config({**config, "scripted": {**config["scripted"], "angular_rate_deadband_radps": 0.0}})


def test_valve_vehicle_saturates_as_a_vector_without_any_deadband(monkeypatch):
    # The published valves saturate on almost every step; per-axis clipping then points the thrust along a sign
    # pattern and the inspector drifts radially out of the standoff band (the 2026-10-15 valve flights).
    controller = ScriptedFlightController(VALVES, ScriptedControllerConfig())
    monkeypatch.setattr(controller, "_compute_target_velocity",
                        lambda *a, **k: torch.tensor([[0.02, 0.004, 0.0]], dtype=torch.float64))
    force = controller.act(_observation(cfg=VALVES), inspection_enabled=True)[0, :3]
    assert float(force.abs().max()) == pytest.approx(1.0)
    torch.testing.assert_close(force, torch.tensor([1.0, 0.2, 0.0], dtype=force.dtype))
    ideal = ScriptedFlightController(inspector_mission(FreeFlyerConfig()), ScriptedControllerConfig())
    monkeypatch.setattr(ideal, "_compute_target_velocity",
                        lambda *a, **k: torch.tensor([[10.0, 2.0, 0.0]], dtype=torch.float64))
    clipped = ideal.act(_observation(cfg=ideal.mission_cfg), inspection_enabled=True)[0, :3]
    torch.testing.assert_close(clipped, torch.tensor([1.0, 1.0, 0.0], dtype=clipped.dtype))   # ideal path unchanged


def test_attitude_deadband_must_stay_below_the_camera_alignment_tolerance():
    saver = dict(angular_rate_deadband_radps=0.002)
    mission = FreeFlyerConfig()
    ScriptedFlightController(mission, ScriptedControllerConfig(attitude_deadband_deg=1.9, **saver))
    with pytest.raises(ValueError, match="camera_alignment_tolerance_deg"):
        ScriptedFlightController(mission, ScriptedControllerConfig(
            attitude_deadband_deg=mission.camera_alignment_tolerance_deg, **saver))
    # The bound is the flown mission's tolerance, not a fixed number.
    ScriptedFlightController(replace(mission, camera_alignment_tolerance_deg=5.0),
                             ScriptedControllerConfig(attitude_deadband_deg=4.0, **saver))


# --- the reserve during a Dashboard recovery ------------------------------------------------------------------
def recovering(mission):
    env = InspectionEnvironment(mission)
    env.reset(seed=1)
    env._episode_id[:] = 1
    env.enable_interactive_recovery(True)
    env.set_manual_control(True)
    assert env.request_manual_recovery(state(30.0))["accepted"]
    return env


def drive(env, steps, position_m, *, start=1, thrust=True):
    """Control steps with the vehicle held still at position_m (no PhysX); returns rows and recovery states."""
    rows, recovery, terminated = [], [], None
    for k in range(start, start + steps):
        if thrust:
            env.prepare_action(torch.tensor([FULL_THRUST]), IDENTITY)
            for _ in range(2):
                env.physical_wrench(IDENTITY)
        _, terminated, _ = env.step(state(position_m), torch.tensor([k]), step_id=k)
        rows.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
        recovery.append(env.recovery_status()["recovery_state"])
        if bool(terminated[0]):
            break
    return rows, recovery, terminated


def test_a_recovery_with_the_reserve_latched_ends_at_the_holding_orbit_instead_of_returning():
    mission = small_tank()
    env, _ = fly(mission, 60)                                   # tank drained to the reserve: rule latched
    assert bool(env._propellant_reserve[0])
    env.set_manual_control(False)
    env.enable_interactive_recovery(True)
    env.set_manual_control(True)
    assert env.request_manual_recovery(state(30.0))["accepted"]
    rows, recovery, terminated = drive(env, mission.hold_min_steps + 1, mission.abort_orbit_radius_m,
                                       start=61, thrust=False)
    assert "return" not in recovery and recovery[-1] == "completed" and not bool(terminated[0])
    assert rows[-1]["phase"] == "outer_orbit" and int(env._pending_maneuver[0]) == int(Maneuver.ABORT)
    # The reserve's retreat is handed back to the Abort maneuver: cruising the holding orbit completes it, and the
    # stop follows on the next step, so the episode records a completed abort, not a failed one.
    cruising = TargetRelativeState(
        torch.tensor([[mission.abort_orbit_radius_m, 0.0, 0.0]]), IDENTITY.clone(),
        torch.tensor([[0.0, mission.maneuver_cruise_speed_mps, 0.0]]), torch.zeros(1, 3),
    )
    step = 61 + len(rows)
    _, terminated, _ = env.step(cruising, torch.tensor([step]), step_id=step)
    row = build_telemetry_row(env.get_last_telemetry(), backend="test")
    assert row["abort_completed_event"] and not bool(terminated[0])
    _, terminated, _ = env.step(cruising, torch.tensor([step + 1]), step_id=step + 1)
    row = build_telemetry_row(env.get_last_telemetry(), backend="test")
    assert bool(terminated[0]) and row["termination_reason"] == "propellant_reserve"
    assert row["abort_success"] and not row["abort_failed_event"]


def test_a_reserve_reached_while_a_recovery_returns_turns_it_back_to_the_holding_orbit():
    # Big enough that the tank reaches the reserve only after the retreat has settled and the return began.
    mission = small_tank(propellant_kg=6e-4)
    env = recovering(mission)
    rows, recovery, _ = drive(env, mission.hold_min_steps + 5, mission.abort_orbit_radius_m)
    assert recovery[-1] == "return" and not any(r["propellant_reserve_event"] for r in rows)
    more, recovery_more, terminated = drive(env, 400, mission.abort_orbit_radius_m, start=len(rows) + 1)
    rows, recovery = rows + more, recovery + recovery_more
    triggered = next(i for i, r in enumerate(rows) if r["propellant_reserve_event"])
    assert recovery[triggered - 1] == "return" and recovery[triggered] == "retreat"
    assert rows[triggered]["phase"] == "abort"
    assert recovery[-1] == "completed" and bool(terminated[0])
    assert rows[-1]["termination_reason"] == "propellant_reserve" and rows[-1]["phase"] == "outer_orbit"


def test_valve_inspection_requests_only_the_radial_speed_it_can_brake():
    # Ideal vehicle: the proportional range request (0.35/s x error). Valve vehicle: the maneuvers' braking rule, so
    # a 0.5 m range error asks for a few mm/s instead of the 0.175 m/s that overshot the band on the valves.
    def radial_request(mission, error_m):
        controller = ScriptedFlightController(mission, ScriptedControllerConfig())
        position = torch.tensor([[mission.standoff_m + error_m, 0.0, 0.0]], dtype=torch.float64)
        radial = position / position.norm(dim=1, keepdim=True)
        rng = position.norm(dim=1)
        desired = controller._compute_target_velocity(
            radial, rng, rng - mission.standoff_m, torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
            torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64))
        return float(desired[0, 0]), float(desired[0, 1])

    ideal = inspector_mission(FreeFlyerConfig())
    ideal_radial, _ = radial_request(ideal, 0.5)
    assert ideal_radial < 0                                    # inward, toward the standoff
    braking = ScriptedFlightController(VALVES, ScriptedControllerConfig())._maneuver_radial_speed(
        torch.tensor([-0.5], dtype=torch.float64), 0.9 * VALVES.velocity_limit_mps)
    valve_radial, valve_tangent = radial_request(VALVES, 0.5)
    proportional = -ScriptedControllerConfig().radial_gain_per_s * 0.5
    assert abs(valve_radial) < abs(proportional) / 10       # far below the proportional request
    assert valve_tangent > abs(valve_radial)                  # the thrust budget goes to the orbit
    # The radial term is the braking rule's; the later speed caps scale both terms alike, so their ratio shows it.
    assert valve_radial / valve_tangent == pytest.approx(float(braking[0]) / ScriptedControllerConfig().orbit_speed_mps,
                                                         rel=1e-6)


def test_attitude_deadband_judges_the_error_the_delay_has_carried_forward():
    # 0.9 degrees off and turning at 0.0015 rad/s (under the 0.002 rate deadband): without a delay the body coasts.
    # With a 2-step (0.2 s) observation delay the turn has carried it about 0.017 degrees further than the 0.9 read,
    # still inside 1 degree; at 0.99 degrees the carried error (1.007) passes the deadband, so the controller corrects now.
    saver = ScriptedControllerConfig(attitude_deadband_deg=1.0, angular_rate_deadband_radps=0.002)

    def torque(mission, angle_deg):
        controller = ScriptedFlightController(mission, saver)
        half = math.radians(angle_deg) / 2
        desired = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]], dtype=torch.float64)
        return controller.torque_for_attitude(_observation(angular_velocity=(0.0, 0.0, 0.0015), cfg=mission), desired)[0]

    plain, delayed = FreeFlyerConfig(), replace(FreeFlyerConfig(), observation_delay_steps=2)
    assert torch.count_nonzero(torque(plain, 0.9)) == 0 and torch.count_nonzero(torque(delayed, 0.9)) == 0
    assert torch.count_nonzero(torque(plain, 0.99)) == 0           # no delay: the old rule, unchanged
    assert torch.count_nonzero(torque(delayed, 0.99)) > 0          # delay: the carried-forward error is outside
