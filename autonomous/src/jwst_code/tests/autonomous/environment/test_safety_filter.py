"""Runtime-assurance safety filter: closed-loop flights against deliberately unsafe commands (ideal thrusters and the
valve vehicle), the exactness of the projection, nominal pass-through, configuration, recording and launcher wiring.
The plant integrates the environment's own actuator output (latency queue included) in physics-like substeps, so the
filter is judged on the state it does not predict exactly."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import SAFETY_FILTER_STEP_FIELDS
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.safety_filter import RuntimeAssuranceFilter
from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS
from autonomous.evaluation.recorder import build_telemetry_row
from autonomous.evaluation.recorder import merge_episode_recordings
from autonomous.evaluation.safety_interventions import INTERVENTIONS_FILE
from autonomous.evaluation.safety_interventions import read_interventions
from dataclasses import replace
from interface.group1.group1_inspector import inspector_mission
from types import SimpleNamespace
import csv
import json
import math
import numpy as np
import pytest
import torch

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
LEO_N = 0.00113  # rad/s, a low-orbit mean motion, far stronger than JWST's
# The inspector vehicle (162 kg, 8 N, 6 N m, body inertia tensor) inside the JWST zones the gate flies.
JWST = replace(inspector_mission(FreeFlyerConfig()), keepout_m=19.690356658139162, standoff_m=27.39527882871536,
               max_range_m=41.092918243073036, abort_clearance_m=32.0, velocity_limit_mps=0.8,
               angular_velocity_limit_radps=math.radians(10), episode_length_steps=20_000)
FILTERED = replace(JWST, safety_filter="cbf")
# The valve vehicle in the same zones: 0.0125 N on 162 kg, its force limited to a ball, its speed and spin limits
# derived from that authority.
VALVES = replace(inspector_mission(FreeFlyerConfig(), use_published_thrusters=True), keepout_m=JWST.keepout_m,
                 standoff_m=JWST.standoff_m, max_range_m=JWST.max_range_m, abort_clearance_m=JWST.abort_clearance_m,
                 episode_length_steps=20_000)
VALVES_FILTERED = replace(VALVES, safety_filter="cbf")


def _state(position, velocity, spin=(0.0, 0.0, 0.0)):
    return TargetRelativeState(torch.tensor([position], dtype=torch.float32), IDENTITY.clone(),
                               torch.tensor([velocity], dtype=torch.float32), torch.tensor([spin], dtype=torch.float32))


def _box(direction):
    """Full actuator authority along a direction: scale so the largest axis is 1."""
    direction = torch.as_tensor(direction, dtype=torch.float32)
    return (direction / direction.abs().max().clamp_min(1e-9)).tolist()


def _fly(cfg, policy, position, velocity, *, spin=(0.0, 0.0, 0.0), steps=900, substeps=4):
    """Fly a policy's commands through prepare_action on a semi-implicit-Euler plant; return the trace extremes."""
    env = InspectionEnvironment(cfg)
    env.reset(seed=1)
    p = torch.tensor(position, dtype=torch.float64)
    v = torch.tensor(velocity, dtype=torch.float64)
    w = torch.tensor(spin, dtype=torch.float64)
    inertia = torch.tensor(cfg.inertia_tensor_body_kgm2, dtype=torch.float64) if cfg.inertia_tensor_body_kgm2 \
        else torch.eye(3, dtype=torch.float64) * cfg.inertia_kgm2
    h = cfg.dt_s / substeps
    trace = {"min_range": math.inf, "max_range": 0.0, "max_speed": 0.0, "max_spin": 0.0, "interventions": 0}
    for k in range(1, steps + 1):
        current = _state(p.tolist(), v.tolist(), w.tolist())
        command = torch.tensor([policy(p, v, w)], dtype=torch.float32)
        force, torque = env.prepare_action(command, current.quaternion_xyzw, state=current)  # valves need attitude
        if env.safety_filter is not None:
            trace["interventions"] += int(env.safety_filter.last["safety_filter_active"][0])
        for _ in range(substeps):
            acceleration = force[0].double() / cfg.mass_kg
            if cfg.relative_motion_model != "none":
                acceleration = acceleration + env.relative_motion_acceleration(
                    SimpleNamespace(position_m=p[None].float(), linear_velocity_mps=v[None].float()))[0].double()
            v = v + h * acceleration
            p = p + h * v
            w = w + h * torch.linalg.solve(inertia, torque[0].double() - torch.linalg.cross(w, inertia @ w))
            trace["min_range"] = min(trace["min_range"], float(p.norm()))
            trace["max_range"] = max(trace["max_range"], float(p.norm()))
            trace["max_speed"] = max(trace["max_speed"], float(v.norm()))
            trace["max_spin"] = max(trace["max_spin"], float(w.norm()))
    return trace


def ram(p, v, w):
    return _box(-p / p.norm()) + [0.0, 0.0, 0.0]


def flee(p, v, w):
    return _box(p / p.norm()) + [0.0, 0.0, 0.0]


def speed_up(p, v, w):
    direction = v if v.norm() > 1e-6 else torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    return _box(direction) + [0.0, 0.0, 0.0]


def spin_up(p, v, w):
    direction = w if w.norm() > 1e-6 else torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    return [0.0, 0.0, 0.0] + _box(direction)


def _braking_reachable(cfg, distance, speed):
    """Inside the filter's safe set: the barrier's braking budget covers the approach speed."""
    braking = cfg.safety_filter_braking_fraction * cfg.max_thrust_n / cfg.mass_kg
    return math.sqrt(2 * braking * max(distance, 0.0)) >= speed


# --- the guarantee: unsafe commands never take the inspector across a limit ------------------------------------
@pytest.mark.parametrize("start_range", [23.0, 27.4, 33.0, 40.0])
@pytest.mark.parametrize("inward_speed", [0.0, 0.3, 0.6, 0.75])
def test_a_policy_ramming_the_telescope_never_enters_keepout(start_range, inward_speed):
    clearance = start_range - JWST.keepout_m - FILTERED.safety_filter_margin_m
    if not _braking_reachable(FILTERED, clearance, inward_speed):
        pytest.skip("starts outside the safe set: no actuator could stop in time")
    trace = _fly(FILTERED, ram, (start_range, 0.0, 0.0), (-inward_speed, 0.1, 0.0))
    assert trace["min_range"] > JWST.keepout_m, trace
    assert trace["min_range"] > JWST.keepout_m + 0.5 * FILTERED.safety_filter_margin_m, trace
    assert trace["interventions"] > 0


def test_without_the_filter_the_same_policy_does_enter_keepout():
    trace = _fly(JWST, ram, (33.0, 0.0, 0.0), (-0.3, 0.1, 0.0))
    assert trace["min_range"] < JWST.keepout_m and trace["interventions"] == 0


@pytest.mark.parametrize("start_range", [28.0, 35.0, 39.5])
def test_a_policy_fleeing_outward_never_leaves_the_allowed_range(start_range):
    room = JWST.max_range_m - FILTERED.safety_filter_margin_m - start_range
    if not _braking_reachable(FILTERED, room, 0.2):
        pytest.skip("starts outside the safe set")
    trace = _fly(FILTERED, flee, (start_range, 0.0, 0.0), (0.2, 0.0, 0.0))
    assert trace["max_range"] < JWST.max_range_m, trace
    assert _fly(JWST, flee, (start_range, 0.0, 0.0), (0.2, 0.0, 0.0))["max_range"] > JWST.max_range_m


@pytest.mark.parametrize("speed", [0.0, 0.4, 0.75])
def test_a_policy_accelerating_along_its_motion_never_exceeds_the_speed_limit(speed):
    trace = _fly(FILTERED, speed_up, (30.0, 0.0, 0.0), (0.0, speed, 0.0), steps=600)
    assert trace["max_speed"] <= JWST.velocity_limit_mps, trace
    assert _fly(JWST, speed_up, (30.0, 0.0, 0.0), (0.0, speed, 0.0), steps=600)["max_speed"] \
        > JWST.velocity_limit_mps


@pytest.mark.parametrize("cfg", [FILTERED, replace(FreeFlyerConfig(), safety_filter="cbf")],
                         ids=["inspector_tensor", "scalar_inertia"])
def test_a_policy_spinning_up_never_exceeds_the_spin_limit(cfg):
    trace = _fly(cfg, spin_up, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0), spin=(0.0, 0.02, 0.05), steps=600)
    assert trace["max_spin"] <= cfg.angular_velocity_limit_radps, trace
    # Unfiltered, the spin passes the limit within seconds; stop there, before the runaway spin outgrows the
    # explicit-Euler plant.
    unfiltered = replace(cfg, safety_filter="off")
    assert _fly(unfiltered, spin_up, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0), spin=(0.0, 0.02, 0.05),
                steps=60)["max_spin"] > cfg.angular_velocity_limit_radps


def test_the_guarantee_holds_with_clohessy_wiltshire_forces():
    cw = replace(FILTERED, relative_motion_model="cw", cw_mean_motion_radps=LEO_N)
    trace = _fly(cw, ram, (30.0, 5.0, 0.0), (-0.4, 0.2, 0.0), steps=1500)
    assert trace["min_range"] > cw.keepout_m, trace


@pytest.mark.parametrize("latency", [0, 1, 3])
def test_the_guarantee_holds_across_actuation_latency(latency):
    cfg = replace(FILTERED, latency_steps=latency)
    trace = _fly(cfg, ram, (30.0, 0.0, 0.0), (-0.5, 0.0, 0.0))
    assert trace["min_range"] > cfg.keepout_m, trace


# --- the same guarantee on the valve vehicle: the force limit is a ball and the authority is tiny ------------------
@pytest.mark.parametrize("start_range, inward_speed", [(20.6, 0.004), (21.0, 0.0), (21.0, 0.008), (23.0, 0.012)])
def test_the_valve_vehicle_ramming_the_telescope_never_enters_keepout(start_range, inward_speed):
    clearance = start_range - VALVES.keepout_m - VALVES_FILTERED.safety_filter_margin_m
    assert _braking_reachable(VALVES_FILTERED, clearance, inward_speed)  # every start is inside the safe set
    trace = _fly(VALVES_FILTERED, ram, (start_range, 0.0, 0.0), (-inward_speed, 0.001, 0.0), steps=2500)
    assert trace["min_range"] > VALVES.keepout_m, trace
    assert trace["interventions"] > 0


def test_the_unfiltered_valve_vehicle_does_enter_keepout():
    trace = _fly(VALVES, ram, (21.0, 0.0, 0.0), (-0.008, 0.001, 0.0), steps=2500)
    assert trace["min_range"] < VALVES.keepout_m and trace["interventions"] == 0


def test_the_valve_vehicle_fleeing_outward_never_leaves_the_allowed_range():
    start, speed = VALVES.max_range_m - 1.1, 0.006
    assert _braking_reachable(VALVES_FILTERED, VALVES.max_range_m - VALVES_FILTERED.safety_filter_margin_m - start,
                              speed)
    assert _fly(VALVES_FILTERED, flee, (start, 0.0, 0.0), (speed, 0.0, 0.0), steps=2500)["max_range"] \
        < VALVES.max_range_m
    assert _fly(VALVES, flee, (start, 0.0, 0.0), (speed, 0.0, 0.0), steps=2500)["max_range"] > VALVES.max_range_m


def test_the_valve_vehicle_accelerating_never_exceeds_the_speed_limit():
    limit = VALVES.velocity_limit_mps
    start = (30.0, 0.0, 0.0), (0.0, 0.9 * limit, 0.0)
    assert _fly(VALVES_FILTERED, speed_up, *start, steps=1500)["max_speed"] <= limit
    assert _fly(VALVES, speed_up, *start, steps=1500)["max_speed"] > limit


def test_the_valve_vehicle_spinning_up_never_exceeds_the_spin_limit():
    limit = VALVES.angular_velocity_limit_radps
    spin = (0.0, 0.0, 0.9 * limit)
    assert _fly(VALVES_FILTERED, spin_up, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0), spin=spin, steps=600)["max_spin"] <= limit
    assert _fly(VALVES, spin_up, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0), spin=spin, steps=600)["max_spin"] > limit


# --- nominal flight: the filter leaves safe commands exactly as they are ---------------------------------------
def test_safe_commands_pass_unchanged_and_record_no_intervention():
    filter_ = RuntimeAssuranceFilter(FILTERED)
    command = torch.tensor([[0.13, -0.42, 0.05, 0.2, -0.1, 0.0]])
    result = filter_.filter(command, _state((27.4, 0.0, 0.0), (0.0, 0.5, 0.0)), torch.zeros(1, 1, 6))
    assert result is command or torch.equal(result, command)
    assert not bool(filter_.last["safety_filter_active"][0]) and int(filter_.last["safety_filter_constraints"][0]) == 0


def _scripted_flight(cfg, steps):
    """Fly the real scripted controller from an approach start; return every command and position."""
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    # reset() draws the start direction and first goal from the global generator, which a real flight seeds once per
    # process; seed it here too, so the two flights of this test start alike.
    torch.manual_seed(11)
    env = InspectionEnvironment(cfg)
    env.reset(seed=11)
    supplied = _state((38.0, 3.0, -1.0), (0.0, 0.0, 0.0))
    controller = ScriptedFlightController(cfg)
    commands, positions = [], []
    env.interventions = 0
    for k in range(1, steps + 1):
        action = controller.act(**env.get_controller_inputs(env.build_policy_observation(supplied), supplied))
        force, torque = env.prepare_action(action, state=supplied)
        if env.safety_filter is not None:
            env.interventions += int(env.safety_filter.last["safety_filter_active"][0])
        commands.append(env._commanded_actions.clone())
        supplied.linear_velocity_mps.add_(force * (cfg.dt_s / cfg.mass_kg))
        supplied.position_m.add_(supplied.linear_velocity_mps * cfg.dt_s)
        env.step(supplied, torch.tensor([k]), step_id=k)
        positions.append(supplied.position_m.clone())
    return env, commands, positions


def test_a_scripted_flight_is_bit_identical_with_the_filter_on():
    _, commands_off, positions_off = _scripted_flight(JWST, 1500)
    env, commands_on, positions_on = _scripted_flight(FILTERED, 1500)
    assert env.interventions == 0
    assert all(torch.equal(a, b) for a, b in zip(commands_off, commands_on))
    assert all(torch.equal(a, b) for a, b in zip(positions_off, positions_on))
    assert int(env._phase[0]) in (int(MissionPhase.HOLD), int(MissionPhase.INSPECT))  # the flight reached its job


# --- off by default, configuration and wiring -----------------------------------------------------------------
def test_off_by_default_builds_nothing_and_records_nothing():
    env = InspectionEnvironment(JWST)
    assert JWST.safety_filter == "off" and env.safety_filter is None
    env.reset(seed=1)
    env.prepare_action(torch.ones(1, 6))  # no state needed while off
    env.step(_state((30.0, 0.0, 0.0), (0.0, 0.0, 0.0)), torch.tensor([1]), step_id=1)
    assert not set(SAFETY_FILTER_STEP_FIELDS) & set(env.get_last_telemetry())


def test_the_filter_refuses_to_run_without_the_state():
    env = InspectionEnvironment(FILTERED)
    env.reset(seed=1)
    with pytest.raises(ValueError, match="state"):
        env.prepare_action(torch.zeros(1, 6))


@pytest.mark.parametrize("bad", [{"safety_filter": "on"}, {"safety_filter_margin_m": -0.1},
                                 {"safety_filter_margin_m": 6.0}, {"safety_filter_speed_fraction": 0.0},
                                 {"safety_filter_spin_fraction": 1.2}, {"safety_filter_gain_per_s": 0.0},
                                 {"safety_filter_braking_fraction": 1.5}, {"safety_filter_gain_per_s": math.nan}])
def test_mission_settings_are_validated(bad):
    with pytest.raises(ValueError):
        replace(JWST, **bad)


def test_an_unrecoverable_state_gets_full_braking_and_is_flagged():
    filter_ = RuntimeAssuranceFilter(FILTERED)
    command = torch.tensor([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # full thrust at the telescope
    result = filter_.filter(command, _state((20.3, 0.0, 0.0), (-0.6, 0.0, 0.0)), torch.zeros(1, 1, 6))
    assert result[0, 0] == 1.0  # full outward thrust
    mask = int(filter_.last["safety_filter_constraints"][0])
    assert mask & 1 and mask & 16  # keep-out, and the backup because no admissible command existed


def test_the_projection_is_the_closest_admissible_command():
    torch.manual_seed(0)
    filter_ = RuntimeAssuranceFilter(FILTERED)
    # 0.81 m outside keep-out + margin, closing at 0.24 m/s: full thrust at the telescope breaks the braking barrier.
    state = _state((21.0, 0.0, 0.0), (-0.24, 0.3, 0.0))
    command = torch.tensor([[-1.0, 1.0, 0.4, 0.0, 0.0, 0.0]])
    result = filter_.filter(command, state, torch.zeros(1, 1, 6))
    assert bool(filter_.last["safety_filter_active"][0]) and int(filter_.last["safety_filter_constraints"][0]) == 1
    assert result[0, 1:].tolist() == pytest.approx([1.0, 0.4, 0.0, 0.0, 0.0])  # only the radial part changes
    # Every admissible candidate found by sampling is at least as far from the request as the projection.
    candidates = torch.rand(20_000, 6) * 2 - 1
    candidates[:, 3:] = 0
    batch = _state((21.0, 0.0, 0.0), (-0.24, 0.3, 0.0))
    states = TargetRelativeState(batch.position_m.expand(20_000, 3), batch.quaternion_xyzw.expand(20_000, 4),
                                 batch.linear_velocity_mps.expand(20_000, 3), batch.angular_velocity_radps.expand(20_000, 3))
    checker = RuntimeAssuranceFilter(FILTERED)
    admissible = ~checker.filter(candidates, states, torch.zeros(1, 20_000, 6)).ne(candidates).any(dim=1)
    distances = (candidates[admissible] - command).norm(dim=1)
    assert admissible.any() and (result - command).norm() <= distances.min() + 1e-4


def _admissible(optimize, normals, bounds, ball, shift):
    """Whether a command meets every half-space moved outward by `shift` (inward if negative) inside the actuator
    limit grown by `shift`, from scipy's LP and QP solvers; None where a solver cannot tell."""
    lengths = np.linalg.norm(normals, axis=1)
    limit = 1.0 + shift
    if not ball:
        found = optimize.linprog(np.zeros(3), A_ub=normals, b_ub=bounds + shift * lengths,
                                 bounds=[(-limit, limit)] * 3, method="highs")
        return {0: True, 2: False}.get(found.status)
    polyhedron = optimize.linprog(np.zeros(3), A_ub=normals, b_ub=bounds + shift * lengths,
                                  bounds=[(None, None)] * 3, method="highs")
    if polyhedron.status != 0:
        return {2: False}.get(polyhedron.status)
    nearest = optimize.minimize(lambda u: u @ u, polyhedron.x, jac=lambda u: 2 * u, method="SLSQP",
                                constraints=[{"type": "ineq", "fun": lambda u: bounds + shift * lengths - normals @ u,
                                              "jac": lambda u: -normals}], options={"ftol": 1e-14, "maxiter": 500})
    return bool(np.linalg.norm(nearest.x) <= limit) if nearest.success else None


def _optimal(optimize, request, result, normals, bounds, ball):
    """Independent optimality certificate: the result meets every constraint, and request - result is a nonnegative
    combination of the normals of the constraints that hold at the result (KKT; nonnegative least squares)."""
    lengths = np.linalg.norm(normals, axis=1)
    slack = (normals @ result - bounds) / lengths
    magnitude = np.linalg.norm(result) if ball else np.abs(result).max()
    if slack.max() > 1e-5 or magnitude > 1.0 + 1e-5:
        return False
    holding = [normals[i] / lengths[i] for i in np.flatnonzero(slack > -1e-5)]
    if ball and magnitude > 1.0 - 1e-5:
        holding.append(result / magnitude)
    if not ball:
        holding += [np.sign(result[axis]) * np.eye(3)[axis] for axis in range(3) if abs(result[axis]) > 1.0 - 1e-5]
    gap = request - result
    if not holding:
        return bool(np.linalg.norm(gap) <= 1e-5)
    _, residual = optimize.nnls(np.stack(holding, axis=1), gap)
    return bool(residual <= 1e-5 * (1.0 + np.linalg.norm(gap)))


@pytest.mark.parametrize("ball", [False, True], ids=["box_ideal_thrusters", "ball_valves"])
def test_the_projection_is_the_exact_closest_command_or_the_backup(ball):
    """Random half-spaces with the actuator limit, judged independently of the filter's method: every returned
    command is admissible and the closest (KKT certificate), every request that already meets the half-spaces comes
    back unchanged, and the backup brake appears where no command is admissible and never where one clearly is."""
    optimize = pytest.importorskip("scipy.optimize")
    torch.manual_seed(3)
    n = 200
    command = torch.rand(n, 3) * 2 - 1
    normals = torch.randn(n, 3, 3)
    bounds = (normals * (torch.rand(n, 3, 3) * 2.4 - 1.2)).sum(dim=2)  # planes through points near the limit
    names = ("keepout", "keepin", "speed")
    constraints = tuple((name, normals[:, i], bounds[:, i]) for i, name in enumerate(names))
    filter_ = RuntimeAssuranceFilter(VALVES_FILTERED if ball else FILTERED)
    result, violated, backup = filter_._project(command, constraints, torch.randn(n, 3), torch.randn(n, 3))
    clearly_admissible = clearly_empty = 0
    for row in range(n):
        g, b, c = normals[row].double().numpy(), bounds[row].double().numpy(), command[row].double().numpy()
        if int(violated[row]) == 0:
            assert torch.equal(result[row], command[row]), row
            continue
        inner = _admissible(optimize, g, b, ball, -1e-3)
        outer = _admissible(optimize, g, b, ball, 1e-3)
        clearly_admissible += inner is True
        clearly_empty += outer is False
        if bool(backup[row]):
            assert inner is not True, row
        else:
            assert outer is not False and _optimal(optimize, c, result[row].double().numpy(), g, b, ball), row
    assert clearly_admissible > n // 4 and clearly_empty > 0, (clearly_admissible, clearly_empty)


def test_launcher_flag_and_run_config_reach_the_mission():
    from interface.run_config import apply_to_args, defaults, validate_config
    from launchers.run_autonomous import build_parser
    from tests.helpers import native_environment_config_builder

    builder = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig()))

    def mission(argv):
        args = build_parser().parse_args(["--scene-source", "simple", *argv])
        args.device = "cpu"
        config = apply_to_args(args)
        return builder(args, config).mission

    assert mission([]).safety_filter == "off"
    assert mission(["--safety-filter", "cbf"]).safety_filter == "cbf"
    assert mission(["--set", 'safety_filter={"mode": "cbf", "margin_m": 1.0, "speed_fraction": 0.9, '
                            '"spin_fraction": 0.9, "gain_per_s": 2.0, "braking_fraction": 0.7}'
                    ]).safety_filter_margin_m == 1.0
    assert defaults()["safety_filter"]["mode"] == "off"
    for bad in ({"mode": "cbf", "margin_m": 9.0}, {"mode": "always"}, {"extra": 1}):
        with pytest.raises(ValueError):
            validate_config({**defaults(), "safety_filter": {**defaults()["safety_filter"], **bad}})
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--safety-filter", "maybe"])


# --- recording: per-step fields in telemetry.jsonl, a per-episode sidecar, published CSVs unchanged -----------
def _recorded_flight(root, cfg, *, episodes=2, steps=120):
    env = InspectionEnvironment(cfg)
    args = SimpleNamespace(out_dir=str(root), run_id=root.name, backend="test", gate_min_episodes=1,
                           abort_every=0, controller="scripted")
    recorder = FlightRunRecorder(args, env.mission_cfg)
    step_id = 0
    for episode in range(1, episodes + 1):
        env.reset(seed=episode)
        env._episode_id[:] = episode
        recorder.begin_episode()
        p, v = torch.tensor([24.0, 0.0, 0.0]), torch.tensor([-0.3, 0.0, 0.0])
        for k in range(1, steps + 1):
            step_id += 1
            current = TargetRelativeState(p[None].clone(), IDENTITY.clone(), v[None].clone(), torch.zeros(1, 3))
            force, _ = env.prepare_action(torch.tensor([ram(p, v, None)]), state=current)
            v = v + force[0] * (cfg.dt_s / cfg.mass_kg)
            p = p + v * cfg.dt_s
            env.step(TargetRelativeState(p[None].clone(), IDENTITY.clone(), v[None].clone(), torch.zeros(1, 3)),
                     torch.tensor([k]), step_id=step_id)
            recorder.append(build_telemetry_row(env.get_last_telemetry(), backend="test"))
        recorder.end_episode()
    recorder.finish(state="completed")
    return root


def test_the_recorder_writes_interventions_beside_unchanged_published_csvs(tmp_path):
    run = _recorded_flight(tmp_path / "run", FILTERED)
    with (run / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        assert tuple(next(csv.reader(stream))) == TELEMETRY_CSV_COLUMNS
    with (run / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == EPISODE_CSV_COLUMNS
        assert all(int(row["keepout_violation_count"]) == 0 for row in reader)
    rows = read_interventions(run / INTERVENTIONS_FILE)
    assert [row["episode_id"] for row in rows] == ["1", "2"]
    assert all(int(row["intervention_steps"]) > 0 and int(row["keepout_steps"]) > 0 for row in rows)
    assert all(int(row["intervention_steps"]) >= int(row["interventions"]) >= 1 for row in rows)
    last = json.loads((run / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert set(SAFETY_FILTER_STEP_FIELDS) <= set(last)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["safety_filter"]["file"] == INTERVENTIONS_FILE and manifest["safety_filter"]["mode"] == "cbf"
    merge_dirs = []
    for name in ("a", "b"):
        merge_dirs.append(_recorded_flight(tmp_path / name / "metrics", FILTERED, episodes=1, steps=20))
    merge_episode_recordings(merge_dirs, tmp_path / "merged" / "metrics")
    merged = read_interventions(tmp_path / "merged" / "metrics" / INTERVENTIONS_FILE)
    assert [row["episode_id"] for row in merged] == ["1", "2"]


def test_the_run_report_counts_interventions_and_their_gap(tmp_path):
    from autonomous.evaluation.run_report import ReportSettings, RunSpec, load_run, summarize_run, write_report

    filtered = _recorded_flight(tmp_path / "on", FILTERED)
    unfiltered = _recorded_flight(tmp_path / "off", JWST)
    on = summarize_run(load_run(RunSpec("scripted", "path_traced", filtered)), ReportSettings())
    off = summarize_run(load_run(RunSpec("scripted", "rasterized", unfiltered)), ReportSettings())
    steps = sum(int(row["intervention_steps"]) for row in read_interventions(filtered / INTERVENTIONS_FILE))
    assert on.summary["safety_filter"] == "on" and on.summary["safety_filter_intervention_steps"] == steps > 0
    assert on.summary["safety_filter_episodes"] == 2 and off.summary["safety_filter"] == "off"
    assert all(math.isnan(row["safety_filter_intervention_steps"]) for row in off.episodes)
    text = write_report([RunSpec("scripted", "path_traced", filtered)], tmp_path / "report",
                        ReportSettings())["report"].read_text(encoding="utf-8")
    assert f"on: {steps} intervention step(s) in 2 episode(s)" in text


def test_with_the_filter_off_no_sidecar_or_manifest_section_appears(tmp_path):
    run = _recorded_flight(tmp_path / "run", JWST, episodes=1, steps=10)
    assert not (run / INTERVENTIONS_FILE).exists()
    assert "safety_filter" not in json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    last = json.loads((run / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert not set(SAFETY_FILTER_STEP_FIELDS) & set(last)
