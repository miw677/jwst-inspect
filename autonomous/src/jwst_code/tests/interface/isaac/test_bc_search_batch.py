"""Batch isolation and entrypoint contracts; numerical fixtures do not claim native physics performance."""
import pytest
import torch
from dataclasses import replace

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig, TargetRelativeState, MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.parameter_settings import BatchedFlightConfig, MISSION_PARAMETER_NAMES, CONTROLLER_NAMES

TABLE_SHA = "ef" * 32
# A small synthetic viewpoint table: six shell directions with aim points and optical ups (no scene geometry).
TABLE = {"table_sha256": TABLE_SHA, "standoff_m": 25.0, "candidates": {
    "direction": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.8, .6, 0.], [0., .6, .8], [-1., 0., 0.]],
    "aim_point_m": [[.1 * i, 0., 0.] for i in range(6)],
    "optical_up": [[0., 0., 1.], [0., 0., 1.], [1., 0., 0.], [0., 0., 1.], [1., 0., 0.], [0., 0., 1.]]}}


def batch_configs(device="cpu"):
    missions = [replace(FreeFlyerConfig(), max_thrust_n=.5 + .1*i, max_torque_nm=.05 + .01*i,
                       velocity_limit_mps=.4 + .1*i, angular_velocity_limit_radps=.09 + .01*i,
                       coverage_half_angle_deg=25.+i*5, nbv_travel_weight=i*.02, nbv_goal_tolerance_deg=3.+i)
                for i in range(4)]
    policies = [replace(ScriptedControllerConfig(), radial_gain_per_s=.2+.1*i, velocity_gain_per_s=.5+.2*i,
                        approach_speed_mps=.2+.03*i, orbit_speed_mps=.3+.02*i, abort_speed_mps=.2+.04*i,
                        attitude_gain_per_s2=.6+.2*i, angular_velocity_gain_per_s=.8+.1*i,
                        braking_distance_m=1.+i*.2) for i in range(4)]
    mission = BatchedFlightConfig(missions, (*MISSION_PARAMETER_NAMES, "angular_braking_angle_rad",
                                           "maneuver_cruise_speed_mps", "episode_length_steps"), device)
    policy = BatchedFlightConfig(policies, (*CONTROLLER_NAMES, "braking_distance_m", "safety_speed_fraction"), device)
    return missions, policies, mission, policy


@pytest.mark.parametrize("phase", list(MissionPhase))
def test_heterogeneous_actions_match_individual_controllers(phase):
    missions, policies, batch_mission, batch_policy = batch_configs()
    task = InspectionEnvironment(missions[0], 4, runtime_config=batch_mission)
    state = task.reset()
    state.position_m[:] = torch.tensor([[3., .1, 0.], [4., 0., .1], [5., .2, 0.], [6., 0., .3]])
    state.linear_velocity_mps[:] = torch.tensor([.03, .01, -.02])
    task._phase[:] = int(phase)
    task._abort_requested[:] = phase == MissionPhase.ABORT
    task._orbit_normal[:, 2] = 1
    task._hover_position_m = state.position_m + .05
    inputs = task.get_controller_inputs(task.build_policy_observation(state), state)
    actual = ScriptedFlightController(batch_mission, batch_policy).act(**inputs)
    expected = torch.cat([ScriptedFlightController(mission, policy).act(**{
        name: value[i:i+1] for name, value in inputs.items()})
        for i, (mission, policy) in enumerate(zip(missions, policies))])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_contacts_and_commands_only_affect_addressed_rows():
    mission = FreeFlyerConfig()
    task = InspectionEnvironment(mission, 4)
    state = task.reset()
    state.position_m[:] = torch.tensor([mission.standoff_m, 0., 0.])
    state.linear_velocity_mps.zero_()
    task._phase[:] = int(MissionPhase.INSPECT)
    task._hold_steps[:] = mission.hold_min_steps
    result = task.request_flight_command("hover", state, env_mask=torch.tensor([False, True, False, False]))
    assert result["accepted"].tolist() == [False, True, False, False]
    assert task._phase.tolist() == [int(MissionPhase.INSPECT), int(MissionPhase.HOVER),
                                    int(MissionPhase.INSPECT), int(MissionPhase.INSPECT)]
    task.update_collision_observation(torch.tensor([True, False, False, False]), True)
    _, terminated, _ = task.step(state, torch.ones(4, dtype=torch.long), step_id=1)
    assert terminated.tolist() == [True, False, False, False]
    assert task._had_violation.tolist() == [True, False, False, False]


def test_batch_core_matches_scalar_limits_and_freezes_completed_history():
    missions, _, runtime, _ = batch_configs()
    batch = InspectionEnvironment(missions[0], 4, runtime_config=runtime)
    cores = [InspectionEnvironment(cfg) for cfg in missions]
    states = []
    for index, core in enumerate(cores):
        torch.manual_seed(43+index)
        expected = core.reset(seed=43+index)
        torch.manual_seed(43+index)
        actual = batch.reset(torch.tensor([index]), seed=43+index, sampling_device="cpu")
        for field in ("position_m", "quaternion_xyzw", "linear_velocity_mps", "angular_velocity_radps"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=1e-7)
        states.append(expected)
    state = TargetRelativeState(*[torch.cat([getattr(item, field) for item in states]) for field in (
        "position_m", "quaternion_xyzw", "linear_velocity_mps", "angular_velocity_radps")])
    for step in range(1, 4):
        batch.prepare_action(torch.full((4, 6), .1))
        batch.step(state, torch.full((4,), step), step_id=step)
        actual = batch.get_last_telemetry()
        for i, core in enumerate(cores):
            core.prepare_action(torch.full((1, 6), .1))
            core.step(states[i], torch.tensor([step]), step_id=step)
            expected = core.get_last_telemetry()
            for field in ("phase_id", "coverage_fraction", "navigation_goal_index", "reward",
                          "translation_effort_ns", "attitude_effort_nms", "safety_failed"):
                torch.testing.assert_close(actual[field][i:i+1], expected[field], rtol=2e-6, atol=1e-6)
    final_ledger = batch._thruster_impulse_ns.clone()
    batch.prepare_action(torch.ones(4, 6))
    batch.step(state, torch.full((4,), 4), step_id=4, active_mask=torch.tensor([False, True, True, True]))
    assert batch.step_count.tolist() == [3, 4, 4, 4]
    assert batch._thruster_impulse_ns[0] == final_ledger[0]
    assert torch.all(batch._thruster_impulse_ns[1:] > final_ledger[1:])


class ScheduledTask:
    """Task double over per-row CycleFixtures: phases, flight commands and viewpoint goals (as the environment)."""

    def __init__(self, envs):
        from autonomous.environment.definitions import PHASE_NAMES

        self.envs, self.goals = envs, []
        self.phase_ids = {name: int(code) for code, name in PHASE_NAMES.items()}

    @property
    def _phase(self):
        return torch.tensor([self.phase_ids[env.phase] for env in self.envs])

    def request_flight_command(self, command, state, env_mask):
        for i in env_mask.nonzero().flatten().tolist():
            self.envs[i].request_flight_command(command)
        return {"accepted": env_mask}

    def request_viewpoint_goal(self, state, direction, aim_point_m, optical_up=None, *, final, viewpoint_id,
                               env_mask):
        for i in env_mask.nonzero().flatten().tolist():
            self.goals.append({"row": i, "direction": direction[i].tolist(), "aim": aim_point_m[i].tolist(),
                               "up": optical_up[i].tolist(), "id": int(viewpoint_id[i]), "final": bool(final[i])})
            self.envs[i].request_viewpoint_goal(int(viewpoint_id[i]), bool(final[i]))
        return {"accepted": env_mask}

    def clear_viewpoint_goal(self, state, *, env_mask):
        for i in env_mask.nonzero().flatten().tolist():
            self.envs[i].release_goal()
        return {"accepted": env_mask}

    def telemetry(self, rows):
        """The batch fields the scheduler reads, from one recorded row per flight."""
        from autonomous.behavior_cloning.flight_cases import SCHEDULE_EVENT_FIELDS, STABILITY_VIOLATIONS

        telemetry = {key: torch.tensor([bool(row.get(key, False)) for row in rows])
                     for key in (*SCHEDULE_EVENT_FIELDS, *STABILITY_VIOLATIONS)}
        for key in ("hover_position_error_m", "speed_mps", "dt_s"):
            telemetry[key] = torch.tensor([row[key] for row in rows])
        telemetry["phase_id"] = torch.tensor([self.phase_ids[row["phase"]] for row in rows])
        return telemetry


@pytest.mark.parametrize("collection", [False, True])
def test_batch_scheduler_matches_individual_schedules_and_actual_budgets(collection):
    from autonomous.behavior_cloning.flight_cases import (
        BatchScenarioScheduler, ScenarioScheduler, scenario_suite, EXPERIMENT_SCHEMA,
    )
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from tests.autonomous.behavior_cloning.test_maneuver_budget import CycleFixture

    # Every planned maneuver special: early Continue and interrupting Abort supersede the slow-settling Hovers.
    cases = scenario_suite(episode_steps=1000, repetitions=4, families=["nominal", "maneuvers"])
    if collection:
        from autonomous.behavior_cloning.p2_collect_demonstrations import demonstration_scenarios
        cases = (demonstration_scenarios(13, "nominal", 4, base_steps=1000)
                 + demonstration_scenarios(13, "maneuvers", 4, base_steps=1000))
    plans = [{"schema": EXPERIMENT_SCHEMA, "scenarios": [case]} for case in cases]
    limits = AcceptanceLimits()
    scalar = [ScenarioScheduler(plan, limits) for plan in plans]
    count = len(cases)
    shapes = [dict(hover=120 + 20 * i, abort=20 + 10 * i, settle=20 + 5 * i) for i in range(count)]
    envs = [CycleFixture(1000, **shape) for shape in shapes]
    task = ScheduledTask([CycleFixture(1000, **shape) for shape in shapes])
    for scheduler in scalar:
        scheduler.begin_episode(1)
    batch = BatchScenarioScheduler(plans, limits, "cpu", .1)
    active = torch.ones(count, dtype=torch.bool)
    results = {}
    for step in range(3000):
        deadlines = batch.before_step(task, None, active)
        for i in active.nonzero().flatten().tolist():
            scalar[i].before_step(envs[i], step)
            assert deadlines[i] == envs[i].limit
        batch.after_step(task.telemetry([env.advance(step + 1) for env in task.envs]), active)
        assert not batch.invalid_command.any()
        for i in active.nonzero().flatten().tolist():
            scalar[i].after_step(envs[i].advance(step+1))
            if step+1 >= envs[i].limit or scalar[i].failure_reason:
                results[i] = batch.finish(i, True)
                assert results[i] == scalar[i].end_episode(True)
                active[i] = False
        if not active.any():
            break
    assert len(results) == count and all(result["schedule_complete"] for result in results.values())
    assert any(result["budget"]["maneuver_steps"] for result in results.values())


def test_batch_viewpoint_goals_resolve_on_device_and_sequence_by_their_events():
    """Bands, neighbour cones and table entries resolve from each flight's current shell position at issue time."""
    import math
    import numpy as np
    from types import SimpleNamespace
    from autonomous.behavior_cloning.flight_cases import BatchScenarioScheduler, EXPERIMENT_SCHEMA
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from autonomous.environment.segment_nbv_planner import SegmentNBVPlanner
    from tests.autonomous.behavior_cloning.test_maneuver_budget import CycleFixture

    def goal(parameters, **command):
        return {"command": "viewpoint", "phase": "inspect", "delay_steps": 0, "parameters": parameters, **command}

    after = {"after_event": "viewpoint_completed_event"}
    band = {"kind": "band", "min_arc_m": 2.0, "max_arc_m": 40.0, "draw": .5, "final": False}
    neighbour = {"kind": "neighbour", "neighbour_deg": 25, "azimuth_deg": 120.0, "final": True}
    commands = [
        [goal(band), goal(neighbour, **after),
         {"command": "hover", "phase": "inspect", "delay_steps": 0, **after},
         {"command": "resume_total", "phase": "hover", "delay_steps": 0, "after_event": "hover_completed_event",
          "stable_hover": True}],
        [goal({"kind": "table", "target": 4, "final": False}),
         goal({"kind": "band", "min_arc_m": 0.0, "max_arc_m": 1.0, "draw": .99, "final": False},
              after_event="viewpoint_reached_event", delay_steps=3),
         {"command": "resume_total", "phase": "inspect", "delay_steps": 0, **after}],
        [goal({"kind": "table", "target": 2, "final": False})],
        [],
    ]
    cases = [{"name": f"viewpoint_{i + 1}", "seed": i, "commands": items, "base_steps": 1500,
              "coverage_required": False, "viewpoint_table": TABLE_SHA} for i, items in enumerate(commands[:3])]
    cases.append({"name": "nominal_1", "seed": 3, "commands": [], "base_steps": 1500})
    plans = [{"schema": EXPERIMENT_SCHEMA, "scenarios": [case]} for case in cases]
    with pytest.raises(ValueError, match="viewpoint table"):
        BatchScenarioScheduler(plans, AcceptanceLimits(), "cpu", .1)
    with pytest.raises(ValueError, match="viewpoint table"):
        BatchScenarioScheduler(plans, AcceptanceLimits(), "cpu", .1,
                               viewpoint_table={**TABLE, "table_sha256": "0" * 64})
    batch = BatchScenarioScheduler(plans, AcceptanceLimits(), "cpu", .1, viewpoint_table=TABLE)
    # Row 2's goal never completes, so it times out after 120 s of Inspect and ends its case.
    task = ScheduledTask([CycleFixture(1500, viewpoint=100000 if i == 2 else 30) for i in range(4)])
    position = torch.tensor([[25., 0., 0.], [0., 15., 20.], [0., 0., 25.], [0., 25., 0.]])
    state = SimpleNamespace(position_m=position)
    active, results = torch.ones(4, dtype=torch.bool), {}
    for step in range(2000):
        deadlines = batch.before_step(task, state, active)
        rows = [env.advance(step + 1) for env in task.envs]
        batch.after_step(task.telemetry(rows), active)
        assert not batch.invalid_command.any()
        done = (batch.total_steps >= deadlines) | (batch.failure != 0)
        for i in (active & done).nonzero().flatten().tolist():
            results[i] = batch.finish(i, True)
            active[i] = False
        if not active.any():
            break
    directions = np.asarray(TABLE["candidates"]["direction"], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    issued = {row: [item for item in task.goals if item["row"] == row] for row in range(4)}
    # Row 0, band [2, 40] m from +X: entries 1, 2, 3 and 4 qualify (table order); draw .5 picks the third, 3.
    arcs = 25.0 * np.arccos(np.clip(directions @ np.array([1., 0., 0.]), -1, 1))
    inside = [index for index in range(6) if 2.0 <= arcs[index] <= 40.0]
    assert issued[0][0]["id"] == inside[math.floor(.5 * len(inside))] == 3
    # The neighbour cone uses the planner's basis and azimuths and borrows the nearest entry's aim and up.
    cone = SegmentNBVPlanner._oblique_directions(np.array([1., 0., 0.]), False, angles=(25,), azimuth_count=6,
                                                 include_normal=False)[2]
    np.testing.assert_allclose(issued[0][1]["direction"], cone, atol=1e-12)
    nearest = int(np.argmax(directions @ cone))
    assert issued[0][1]["id"] == nearest and issued[0][1]["final"]
    assert issued[0][1]["aim"] == TABLE["candidates"]["aim_point_m"][nearest]
    assert issued[0][1]["up"] == TABLE["candidates"]["optical_up"][nearest]
    assert [item["command"] for item in results[0]["executed"]] == ["viewpoint", "viewpoint", "hover", "resume_total"]
    assert [item.get("target") for item in results[0]["executed"]] == [3, nearest, None, None]
    assert results[0]["schedule_complete"] and results[0]["budget"]["maneuver_steps"] == 80
    # Row 1: a table entry, then an empty band (the entry nearest it, the previous goal excluded), switched early.
    np.testing.assert_allclose(issued[1][0]["direction"], directions[4], atol=1e-12)
    arcs = 25.0 * np.arccos(np.clip(directions @ (position[1].numpy() / 25.0), -1, 1))
    gaps = np.maximum(0., 0. - arcs) + np.maximum(0., arcs - 1.0)
    gaps[4] = math.inf
    assert issued[1][1]["id"] == int(np.argmin(gaps)) == 2
    assert results[1]["schedule_complete"]
    # Row 2 timed out; the nominal row never touched the viewpoint interface.
    assert results[2]["budget"]["failure_reason"] == "viewpoint_timeout" and not results[2]["schedule_complete"]
    assert results[2]["budget"]["actual_steps"] == 1200 and not issued[3]
    assert results[3]["schedule_complete"]


@pytest.mark.parametrize("fail_physics", [False, True])
def test_batch_loop_retains_partial_rows_and_finishes_flights_independently(fail_physics):
    from types import SimpleNamespace
    from dataclasses import asdict
    from autonomous.behavior_cloning.batch_flight import run_batch_flights
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits

    missions, policies, runtime, _ = batch_configs()
    task = InspectionEnvironment(missions[0], 4, runtime_config=runtime)
    initial = task.reset()
    plans = [{"schema": EXPERIMENT_SCHEMA, "scenarios": [
        {"name": "nominal", "seed": 7+i, "commands": [], "base_steps": 4}]} for i in range(4)]
    rows = [[] for _ in range(4)]
    writers = [SimpleNamespace(flight_budgets={}, append=lambda row, flight_budget, i=i: rows[i].append(row),
               end_episode=lambda **kw: None, finish=lambda **kw: {}) for i in range(4)]
    hooks = [SimpleNamespace(after_step=lambda *args: None, end_episode=lambda *args: None,
                            write_assessment=lambda *args: None) for _ in range(4)]
    controls = [SimpleNamespace(stop_requested=False, checkpoint=lambda writer: True) for _ in range(4)]
    calls = 0
    retired = []

    def retire(indices, terminal_state):
        retired.append((indices.tolist(), terminal_state.linear_velocity_mps.clone()))

    def physics(forces, torques):
        nonlocal calls
        calls += 1
        if fail_physics and calls == 3:
            raise RuntimeError("injected physical failure")
        return initial, torch.tensor([not fail_physics and calls == 1, False, False, False])

    arguments = (task, initial, missions, policies, plans, asdict(AcceptanceLimits()), writers, hooks, controls, physics)
    if fail_physics:
        with pytest.raises(RuntimeError, match="injected physical failure"):
            run_batch_flights(*arguments, retire_rows=retire)
        assert [[r["step"] for r in episode] for episode in rows] == [[1, 2]] * 4
    else:
        run_batch_flights(*arguments, retire_rows=retire)
        assert [len(episode) for episode in rows] == [1, 4, 4, 4]
        assert rows[0][0]["termination_reason"] == "collision"
        assert task.step_count.tolist() == [1, 4, 4, 4]
        assert [indices for indices, _ in retired] == [[0], [1, 2, 3]]
        torch.testing.assert_close(retired[0][1][0], initial.linear_velocity_mps[0])


def test_search_cases_end_on_the_step_their_task_completes():
    """end_on_completion rows stop on the first step their assessment completes; other rows fly their budget."""
    import math
    from types import SimpleNamespace
    from dataclasses import asdict
    from autonomous.behavior_cloning.batch_flight import run_batch_flights
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits

    missions, policies, runtime, _ = batch_configs()
    task = InspectionEnvironment(missions[0], 4, runtime_config=runtime)
    initial = task.reset()
    plans = [{"schema": EXPERIMENT_SCHEMA, "scenarios": [{"name": "nominal", "seed": 7 + i, "commands": [],
              "base_steps": 6, **({"end_on_completion": True} if i % 2 else {})}]} for i in range(4)]
    complete_after = {1: 2, 2: 3, 3: 4}  # row 2 completes too, but it was not asked to end early
    rows, reasons, receipts = [[] for _ in range(4)], {}, {}

    class Hook:
        def __init__(self, index):
            self.index, self.steps = index, 0
            self.assessment = SimpleNamespace(task_complete=False)

        def after_step(self, step, row):
            self.steps += 1
            self.assessment.task_complete = self.steps >= complete_after.get(self.index, math.inf)

        def end_episode(self, completed):
            receipts[self.index] = self.scenario_scheduler.results[-1]

        def write_assessment(self, *args):
            pass

    writers = [SimpleNamespace(flight_budgets={}, append=lambda row, flight_budget, i=i: rows[i].append(row),
                               end_episode=lambda i=i, **kw: reasons.__setitem__(i, kw["reason"]),
                               finish=lambda **kw: {}) for i in range(4)]
    controls = [SimpleNamespace(stop_requested=False, checkpoint=lambda writer: True) for _ in range(4)]
    retired = []
    run_batch_flights(task, initial, missions, policies, plans, asdict(AcceptanceLimits()), writers,
                      [Hook(i) for i in range(4)], controls, lambda forces, torques: (initial, torch.zeros(4, dtype=bool)),
                      retire_rows=lambda indices, state: retired.append(indices.tolist()))
    assert [len(episode) for episode in rows] == [6, 2, 6, 4]
    assert reasons == {0: None, 1: "task_complete", 2: None, 3: "task_complete"}
    assert retired == [[1], [3], [0, 2]]
    assert receipts[1]["ended_on_completion"] and receipts[1]["schedule_complete"]
    assert "ended_on_completion" not in receipts[0] and receipts[0]["schedule_complete"]


def test_batch_loop_flies_viewpoint_goals_with_the_guided_teacher_and_records_their_fields():
    """A real environment with an optical mount receives the resolved goal; other rows stay Total."""
    from types import SimpleNamespace
    from dataclasses import asdict
    from autonomous.behavior_cloning.batch_flight import run_batch_flights
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from tests.autonomous.environment.test_viewpoint_goals import CAMERA

    mission, policy = FreeFlyerConfig(), ScriptedControllerConfig()
    task = InspectionEnvironment(mission, 2, viewpoint_camera=CAMERA)
    task.reset(seed=5)
    task._phase[:] = int(MissionPhase.INSPECT)
    task._hold_steps[:] = mission.hold_min_steps
    initial = TargetRelativeState(torch.tensor([[25., 0., 0.], [0., 25., 0.]]), torch.tensor([[0., 0., 0., 1.]] * 2),
                                  torch.zeros(2, 3), torch.zeros(2, 3))
    goal = {"command": "viewpoint", "phase": "inspect", "delay_steps": 0,
            "parameters": {"kind": "table", "target": 1, "final": False}}
    plans = [{"schema": EXPERIMENT_SCHEMA, "scenarios": [
        {"name": "viewpoint_1", "seed": 7, "commands": [goal], "base_steps": 5, "coverage_required": False,
         "viewpoint_table": TABLE_SHA}]},
        {"schema": EXPERIMENT_SCHEMA, "scenarios": [{"name": "nominal_1", "seed": 8, "commands": [], "base_steps": 5}]}]
    rows, receipts = [[], []], {}

    class Hook:
        def __init__(self, index):
            self.index = index
            self.assessment = SimpleNamespace(task_complete=False)

        def after_step(self, step, row):
            pass

        def end_episode(self, completed):
            receipts[self.index] = self.scenario_scheduler.results[-1]

        def write_assessment(self, *args):
            pass

    writers = [SimpleNamespace(flight_budgets={}, append=lambda row, flight_budget, i=i: rows[i].append(row),
                               end_episode=lambda **kw: None, finish=lambda **kw: {}) for i in range(2)]
    controls = [SimpleNamespace(stop_requested=False, checkpoint=lambda writer: True) for _ in range(2)]
    run_batch_flights(task, initial, [mission] * 2, [policy] * 2, plans, asdict(AcceptanceLimits()), writers,
                      [Hook(0), Hook(1)], controls, lambda forces, torques: (initial, torch.zeros(2, dtype=bool)),
                      viewpoint_table=TABLE)
    assert receipts[0]["executed"] == [{"command": "viewpoint", "step": 0, "target": 1}]
    assert receipts[0]["schedule_complete"] and receipts[1]["schedule_complete"]
    assert [row["viewpoint_id"] for row in rows[0]] == [1] * 5 and all(row["viewpoint_active"] for row in rows[0])
    assert not any(row["viewpoint_active"] for row in rows[1]) and {row["viewpoint_id"] for row in rows[1]} == {-1}
    assert rows[0][0]["viewpoint_request_id"] == 1 and rows[1][0]["viewpoint_request_id"] == 0


def test_only_explicit_gpu_backend_selects_batch_runner():
    from launchers.run_bc_workflow import create_flight_runner
    from interface.isaac.bc_search_runner import BatchSearchRunner
    from interface.isaac.native_flight_runner import NativeFlightRunner

    assert type(create_flight_runner({'timeout_seconds': 60})) is NativeFlightRunner
    assert type(create_flight_runner({'search_batch_size': 1})) is NativeFlightRunner
    with pytest.raises(ValueError, match='GPU batch'):
        create_flight_runner({'search_batch_size': 2})
    assert type(create_flight_runner({'flight_backend': 'gpu_batch', 'search_batch_size': 2})) is BatchSearchRunner


def test_gpu_workload_measures_scene_capacity_in_one_process():
    from autonomous.behavior_cloning.workflow import describe_learning_workload
    from interface.learning_requests import validate_learning_settings
    options = validate_learning_settings({"flight_backend": "gpu_batch", "search_batch_size": 3, "trials": 8,
                                          "validation_episodes": 24})
    workload = describe_learning_workload({"settings": options, "inputs": {}}, stage="optimize")
    assert workload["max_workers"] == workload["independent_units"] == 1
    # The 24 validation cases exceed three proposals x three families, so they size the batch.
    assert workload["batch_environments"] == 24
    # Baseline + three proposal batches + held-out batches for the baseline and the top five candidates.
    assert workload["unit_factor"] == 10
    assert "cpu_assessment" not in workload
    ordinary = describe_learning_workload({"settings": validate_learning_settings({'flight_backend': 'process'}),
                                           "inputs": {}}, stage="optimize")
    assert "bc_search_settings" not in ordinary
    assert ordinary["max_workers"] == 3     # one search case per family


def test_search_profile_measures_validation_capacity_when_it_exceeds_search_capacity():
    from autonomous.behavior_cloning.workflow import describe_learning_workload
    from interface.learning_requests import validate_learning_settings

    options = validate_learning_settings({'flight_backend': 'gpu_batch', 'search_batch_size': 1,
                                          'validation_episodes': 30, 'batch_environments': 32})
    workload = describe_learning_workload({'settings': options, 'inputs': {}}, stage='optimize')
    assert workload['batch_environments'] == 30


@pytest.mark.parametrize("steps", [12000, 1000])
def test_search_profile_flies_shortened_plans_and_scales_to_the_full_budget(tmp_path, monkeypatch, steps):
    import json
    from autonomous.behavior_cloning.workflow import describe_learning_workload
    from interface.learning_requests import validate_learning_settings
    from interface.isaac import bc_search_runner

    # A longer profile than the shortest valid study (1000 steps) exercises both the shortened and the complete plan.
    monkeypatch.setattr(bc_search_runner, "PROFILE_BASE_STEPS", 2000)
    options = validate_learning_settings({"flight_backend": "gpu_batch", "search_batch_size": 2, "trials": 5,
                                          "steps": steps, "batch_environments": 8, "validation_episodes": 9})
    workload = describe_learning_workload({"settings": options, "inputs": {}}, stage="optimize")
    flown = []
    extra = 150  # Maneuver steps are physical durations; they are not scaled with the base budget.

    def run_batch(self, trials, scenarios):
        flown.extend(scenarios)
        for index, scenario in enumerate(scenarios):
            metrics = trials[0][0] / "workers" / f"case_{index}" / "attempt_0001" / "metrics"
            metrics.mkdir(parents=True)
            rows = scenario["base_steps"] + (extra if scenario["commands"] else 0)
            (metrics / "status.json").write_text(json.dumps({"state": "completed", "saved_rows": rows}))

    monkeypatch.setattr(bc_search_runner.BatchSearchRunner, "run_batch", run_batch)
    scale, samples = bc_search_runner.measure_search_batch(workload, tmp_path)
    profile = min(bc_search_runner.PROFILE_BASE_STEPS, steps)
    full_plans = workload["bc_search_settings"]["scenarios"]
    assert len(flown) == len(samples) == workload["batch_environments"] == 8
    assert {scenario["base_steps"] for scenario in flown} == {profile}
    shortened = steps > bc_search_runner.PROFILE_BASE_STEPS
    for index, scenario in enumerate(flown):
        original = full_plans[index % len(full_plans)]  # Profiles cycle through the real scenario plans.
        # Shortened profiles drop maneuvers, whose physical duration does not shrink with the base budget.
        assert scenario["commands"] == ([] if shortened else original["commands"])
    assert all(sample["requested_steps"] == profile and sample["full_steps"] == steps for sample in samples)
    if shortened:
        assert scale == pytest.approx(workload["unit_factor"] * steps / profile)
    else:
        assert scale == pytest.approx(workload["unit_factor"])  # Short studies keep the complete-plan profile.


def test_flight_profile_flies_shortened_plans_and_scales_to_the_full_budget(tmp_path, monkeypatch):
    """Stage 2, 4 and 5 profiles keep every scenario family but fly short plans without maneuvers."""
    import json
    from autonomous.behavior_cloning.flight_cases import scenario_suite
    from autonomous.behavior_cloning.p1_automl_search import example_settings
    from interface.isaac import bc_search_runner

    settings = example_settings(scene="simple")
    workload = {"config": settings["base_config"], "limits": settings["limits"], "parameters": {},
                "scenarios": scenario_suite(20260904, repetitions=2, episode_steps=12000, viewpoint_table=TABLE_SHA),
                "batch_environments": 4, "full_steps": 12000, "unit_factor": 3, "recording": False}
    flown = []

    def run(self, directory, parameters, scenarios):
        flown.extend(scenarios)
        for index, scenario in enumerate(scenarios):
            metrics = directory / "workers" / f"case_{index}" / "attempt_0001" / "metrics"
            metrics.mkdir(parents=True)
            (metrics / "status.json").write_text(json.dumps({"state": "completed",
                                                             "saved_rows": scenario["base_steps"]}))

    monkeypatch.setattr(bc_search_runner.BatchSearchRunner, "run", run)
    scale, samples = bc_search_runner.measure_flight_batch(workload, tmp_path)
    profile = bc_search_runner.PROFILE_BASE_STEPS
    assert len(flown) == len(samples) == 4
    assert all(scenario["base_steps"] == profile and scenario["commands"] == [] for scenario in flown)
    assert {scenario["name"].rsplit("_", 1)[0] for scenario in flown} == {"nominal", "maneuvers", "viewpoint"}
    assert all(sample["requested_steps"] == profile and sample["full_steps"] == 12000 for sample in samples)
    assert scale == pytest.approx(3 * 12000 / profile)


def test_cli_batch_size_reaches_only_learning_settings():
    from interface.cli_runtime import build_parser, learning_body, flight_config
    from interface.learning_requests import validate_learning_settings
    args = vars(build_parser().parse_args([
        "--stage", "optimize", "--flight-backend", "gpu_batch", "--search-batch-size", "3"]))
    assert validate_learning_settings(learning_body(args, {})["settings"])["search_batch_size"] == 3
    with pytest.raises(ValueError, match="require --stage"):
        flight_config({"search_batch_size": 3}, {})
    with pytest.raises(ValueError, match="search_batch_size"):
        validate_learning_settings({"search_batch_size": 0})


@pytest.mark.parametrize("recording", [False, True])
def test_gpu_runner_resumes_only_missing_cases_and_keeps_dataset_order(tmp_path, monkeypatch, recording):
    from dataclasses import asdict
    from pathlib import Path
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, validate_experiment
    from autonomous.behavior_cloning.p1_automl_search import example_settings
    from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from interface.isaac.bc_search_runner import BatchSearchRunner
    from tests.autonomous.behavior_cloning.fixtures import good_row, policy_inputs
    from tests.helpers import recorder

    settings = example_settings(scene="simple")
    settings.update(batch_environments=2)
    scenarios = [{"name": f"nominal_{seed}", "seed": seed, "commands": [], "base_steps": 1000}
                 for seed in (12, 13, 14)]
    ran = []
    fail = True

    def execute(command, **kwargs):
        nonlocal fail
        request = read_json(command[command.index("--request") + 1])
        for case in request["cases"]:
            directory = Path(case["directory"])
            scenario = case["scenario"]
            ran.append(scenario["seed"])
            flight = recorder(directory / "metrics", replace(FreeFlyerConfig(), episode_length_steps=1000))
            flight.begin_episode()
            flight.append(good_row(1, seed=scenario["seed"]))
            flight.end_episode()
            flight.finish(state="completed")
            atomic_json(directory / "metrics/flight_assessment.json", {
                "schema": "jwst-flight-assessment-v1", "limits": settings["limits"],
                "plan": validate_experiment({"schema": EXPERIMENT_SCHEMA, "parameters": {},
                                             "scenarios": [scenario]}),
                "mission": asdict(FreeFlyerConfig()), "controller_parameters": asdict(ScriptedControllerConfig()),
                "episodes": [{"objective": 1., "constraints": {"safety": 0.}, "seed": scenario["seed"]}],
                "scenarios": [scenario]})
            if recording:
                writer = DemonstrationWriter(directory / "dataset", FreeFlyerConfig(), ScriptedControllerConfig())
                writer.begin_episode(1, scenario["seed"])
                writer.before_action(1, scenario["seed"], 0, policy_inputs(), torch.zeros((1, 6)))
                writer.after_step(1)
                writer.end_episode(completed=True, assessment={"feasible": True})
                writer.close(status="completed")
            if fail:
                fail = False
                raise RuntimeError("native failure after one committed case")

    target = tmp_path / "dataset"
    arguments = ("--bc-dataset-dir", str(target)) if recording else ()
    output = tmp_path / "flights"
    with pytest.raises(RuntimeError, match="native failure"):
        BatchSearchRunner(settings, execute=execute, runtime_args=arguments).run(output, {}, scenarios)
    assert ran == [12]
    resumed = {**settings, "resume": True, "batch_environments": 1}
    result = BatchSearchRunner(resumed, execute=execute, runtime_args=arguments).run(output, {}, scenarios)
    assert ran == [12, 13, 14]
    assert [episode["seed"] for episode in result["episodes"]] == [12, 13, 14]
    again = BatchSearchRunner(resumed, execute=execute, runtime_args=arguments).run(output, {}, scenarios)
    assert again == result and ran == [12, 13, 14]
    # Model the publication gap: the native attempt is complete but the parent's receipt was never written.
    next((output / "workers/checkpoints/cases").glob("case_*.json")).unlink()
    recovered = BatchSearchRunner(resumed, execute=execute, runtime_args=arguments).run(output, {}, scenarios)
    assert recovered == result and ran == [12, 13, 14]
    if recording:
        assert [episode["seed"] for episode in read_json(target / "manifest.json")["episodes"]] == [12, 13, 14]
    with pytest.raises(ValueError, match="configuration changed"):
        BatchSearchRunner(resumed, execute=execute, runtime_args=arguments).run(output, {}, scenarios[::-1])


@pytest.mark.parametrize("changes", [
    {"stream": True}, {"capture": {"enabled": True}}, {"solar_dynamics": True},
    {"controller": "bc", "u2_handoff": True}, {"controller": "ppo"}, {"controller": "bc", "region_history_enabled": True},
])
def test_gpu_batch_capability_failures_are_explicit(changes):
    from interface.isaac.bc_search_runner import validate_batch_capabilities
    with pytest.raises(ValueError):
        validate_batch_capabilities({"controller": "scripted", **changes})
