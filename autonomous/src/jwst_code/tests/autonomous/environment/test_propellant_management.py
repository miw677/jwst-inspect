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


def test_reserve_blocks_only_addressed_rows_and_keeps_batch_acceptance_shape():
    """The batch scheduler receives one acceptance bit per row, even when every request is blocked."""
    env = InspectionEnvironment(FreeFlyerConfig(), num_envs=4)
    initial = env.reset(seed=1)
    env._phase[:] = int(MissionPhase.OUTER_ORBIT)
    env._propellant_reserve[:] = torch.tensor([True, False, True, False])
    addressed = torch.tensor([True, False, True, True])
    result = env.request_flight_command("return_to_inspect", initial, env_mask=addressed)
    assert result["accepted"].tolist() == [False, False, False, True]
    assert env._phase.tolist() == [int(MissionPhase.OUTER_ORBIT)] * 3 + [int(MissionPhase.RETURN)]
    blocked = env.request_flight_command("return_to_inspect", initial,
                                         env_mask=torch.tensor([True, False, True, False]))
    assert blocked["accepted"].tolist() == [False] * 4


def test_retired_batch_rows_preserve_propellant_reserve_history():
    """Finishing other cases must not clear the completed row's reserve event or recompute its stop flag."""
    mission = FreeFlyerConfig()
    env = InspectionEnvironment(mission, num_envs=2)
    initial = env.reset(seed=1)
    initial.position_m[:] = torch.tensor([mission.abort_orbit_radius_m, 0.0, 0.0])
    initial.linear_velocity_mps.zero_()
    env._phase[0] = int(MissionPhase.OUTER_ORBIT)
    env._propellant_reserve[0] = True
    env._propellant_reserve_event[0] = True
    env._propellant_reserve_stop[0] = False
    env.step(initial, torch.ones(2, dtype=torch.long), step_id=1, active_mask=torch.tensor([False, True]))
    assert env._propellant_reserve.tolist() == [True, False]
    assert env._propellant_reserve_event.tolist() == [True, False]
    assert env._propellant_reserve_stop.tolist() == [False, False]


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
