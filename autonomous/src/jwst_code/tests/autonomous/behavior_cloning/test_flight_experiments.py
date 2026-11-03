"""Scenario timing, frozen requirements and sustained-hover assessment without native physics."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.behavior_cloning.flight_evaluation import (
    AcceptanceLimits, FlightAssessment, aggregate_assessments,
)
from autonomous.behavior_cloning.flight_evaluation import (
    candidate_rank, compare_flight_times, compare_teacher_cost, scenario_family,
)
from autonomous.behavior_cloning.p5_validate_flight import maneuver_outcomes
from autonomous.behavior_cloning.flight_cases import (
    EXPERIMENT_SCHEMA,
    SCENARIO_FAMILIES,
    ScenarioScheduler,
    scenario_suite,
    selected_scenarios,
    validate_episode_count,
    validate_experiment,
)
from autonomous.environment.parameter_settings import build_scripted_config, experiment_mission
from tests.autonomous.behavior_cloning.fixtures import good_row, measured_times

TABLE = "ab" * 32   # a viewpoint table identity; plans only carry it, these tests never resolve goals


def plan(commands=None):
    return {"schema": EXPERIMENT_SCHEMA, "parameters": {}, "scenarios": [
        {"name": "fixture", "seed": 42, "commands": commands or []},
    ]}


def suite(seed=20260904, **options):
    """The assessment suite of all three families on a 12000-step base budget unless overridden."""
    return scenario_suite(seed, **{"episode_steps": 12000, "viewpoint_table": TABLE, **options})


# Saved four-family records keep their old commands; their display path reads them without an outcomes record.
OLD_COMBINED = {"name": "combined_1", "seed": 1, "commands": [
    {"command": "hover", "phase": "inspect", "delay_steps": 0},
    {"command": "continue_inspection", "phase": "hover", "delay_steps": 0},
    {"command": "abort", "phase": "inspect", "delay_steps": 0},
    {"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": 0}]}


@pytest.mark.parametrize("names,count", [(list(SCENARIO_FAMILIES), 6), (["viewpoint", "nominal"], 5),
                                         (["maneuvers"], 8)])
def test_shared_selected_cases_preserve_suite_order_seeds_and_commands(names, count):
    from math import ceil

    expected = [case for case in suite(123, repetitions=ceil(count / len(names)))
                if scenario_family(case["name"]) in names][:count]
    assert selected_scenarios(123, names, count, episode_steps=12000, viewpoint_table=TABLE) == expected
    # A family's cases never depend on which other families were selected.
    alone = selected_scenarios(123, names[:1], count, episode_steps=12000, viewpoint_table=TABLE)
    assert [case for case in expected if scenario_family(case["name"]) == names[0]] == alone[:len(
        [case for case in expected if scenario_family(case["name"]) == names[0]])]


def test_suite_families_carry_their_contract_and_reject_a_missing_table():
    cases = suite(9, repetitions=8)
    validate_experiment({"schema": EXPERIMENT_SCHEMA, "scenarios": cases})
    assert [case["name"] for case in cases[:3]] == ["nominal_1", "maneuvers_1", "viewpoint_1"]
    viewpoint = [case for case in cases if scenario_family(case["name"]) == "viewpoint"]
    assert all(case["viewpoint_table"] == TABLE for case in viewpoint)
    # Every fourth viewpoint case keeps Total coverage (mixed); the others are pure goal sequences.
    assert [case.get("coverage_required", True) for case in viewpoint] == [False, False, False, True] * 2
    for case in viewpoint:
        names = [command["command"] for command in case["commands"]]
        assert names[-1] == "resume_total" and "viewpoint" in names
        if case.get("coverage_required", True):
            assert all("trigger_step" in command for command in case["commands"] if command["command"] == "viewpoint")
    maneuvers = [case for case in cases if scenario_family(case["name"]) == "maneuvers"]
    assert all("viewpoint_table" not in case and "coverage_required" not in case for case in maneuvers + cases[::3])
    # The four planned specials appear in turn: early Continue, interrupted or settled Abort from Hover, a stay.
    interrupts = [[command for command in case["commands"] if command.get("interrupt")] for case in maneuvers]
    assert [item[0]["command"] if item else None for item in interrupts[:4]] == [
        "continue_inspection", "abort", None, None]
    assert any(command["command"] == "abort" and command["phase"] == "hover" and command.get("stable_hover")
               for command in maneuvers[2]["commands"])
    assert any(command["command"] == "return_to_inspect" and command["delay_steps"] >= 100
               for command in maneuvers[3]["commands"])
    with pytest.raises(ValueError, match="viewpoint table"):
        scenario_suite(9, episode_steps=12000)
    assert len(scenario_suite(9, episode_steps=12000, families=["nominal", "maneuvers"])) == 2
    with pytest.raises(ValueError, match="Episode steps"):
        scenario_suite(9, viewpoint_table=TABLE, episode_steps=3)


def test_search_cases_fly_one_shape_per_family():
    nominal, maneuvers, viewpoint = suite(4, search=True)
    assert not nominal["commands"]
    assert [command["command"] for command in maneuvers["commands"]] == [
        "hover", "continue_inspection", "hover", "abort", "return_to_inspect"]
    assert maneuvers["commands"][1]["interrupt"] and maneuvers["commands"][3]["stable_hover"]
    assert 100 <= maneuvers["commands"][4]["delay_steps"] <= 300
    goals = [command for command in viewpoint["commands"] if command["command"] == "viewpoint"]
    assert 3 <= len(goals) <= 4 and goals[-1]["parameters"]["final"] and viewpoint["coverage_required"] is False
    assert sum(goal["parameters"].get("min_arc_m") == 15.0 for goal in goals) <= 1
    assert [command["command"] for command in viewpoint["commands"][-2:]] == ["hover", "resume_total"]
    assert viewpoint["commands"][-1]["stable_hover"] and viewpoint["commands"][-1]["phase"] == "hover"


def test_maneuver_pair_status_distinguishes_missing_return_and_unstable_hover():
    from copy import deepcopy

    scenario = OLD_COMBINED
    pairs = ("hover_continue", "abort_return")
    summary = {"hover_completed_count": 1, "hover_inspect_completed_count": 1, "hover_failed_count": 0,
               "hover_inspect_failed_count": 0, "abort_completed_count": 1, "return_to_inspect_count": 1,
               "abort_failed_count": 0, "return_failed_count": 0}
    assessment = {"summary": summary, "constraints": {"abort_time": -1},
                  "hover_segments": [{"settle_s": 10, "stable_s": 5}]}
    saved = deepcopy(assessment)
    statuses = maneuver_outcomes(assessment, scenario, AcceptanceLimits())
    assert {name: statuses[name]["status"] for name in pairs} == {"hover_continue": "pass", "abort_return": "pass"}
    assert assessment == saved
    summary["return_to_inspect_count"] = 0
    assert maneuver_outcomes(assessment, scenario, AcceptanceLimits())["abort_return"]["status"] == "fail"
    summary["return_to_inspect_count"] = 1
    assessment["constraints"]["abort_time"] = .1
    assert maneuver_outcomes(assessment, scenario, AcceptanceLimits())["abort_return"]["status"] == "fail"
    assessment["hover_segments"][0]["stable_s"] = 4.99
    assert maneuver_outcomes(assessment, scenario, AcceptanceLimits())["hover_continue"]["status"] == "fail"


def test_unrequested_is_na_but_missing_record_or_unexecuted_requested_cycle_is_not_a_pass():
    limits = AcceptanceLimits()
    nominal, hover = suite()[0], {"name": "hover_1", "seed": 2, "commands": OLD_COMBINED["commands"][:2]}
    assert all(item["status"] == "not_applicable" for item in maneuver_outcomes({}, nominal, limits).values())
    assert all(item["status"] == "unknown" for item in maneuver_outcomes({}, None, limits).values())
    assert maneuver_outcomes({}, hover, limits)["hover_continue"]["status"] == "unknown"
    counts = {field: 0 for field in ("hover_completed_count", "hover_inspect_completed_count",
                                    "hover_failed_count", "hover_inspect_failed_count")}
    outcomes = maneuver_outcomes({"summary": counts, "hover_segments": []}, hover, limits)
    assert outcomes["hover_continue"]["status"] == "fail"
    assert outcomes["abort_return"]["status"] == "not_applicable"


def test_recorded_outcomes_pass_planned_interrupts_and_add_a_viewpoint_group():
    """New records carry outcomes: an Abort that replaced an unsettled Hover passes as user-interrupted."""
    limits = AcceptanceLimits()
    scenario = {"name": "maneuvers_1", "seed": 3, "commands": [
        {"command": "hover", "phase": "inspect", "delay_steps": 0},
        {"command": "abort", "phase": "hover", "delay_steps": 5, "interrupt": True},
        {"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": 0}]}
    assessment = FlightAssessment(limits, scenario=scenario)
    phases = ["inspect"] + ["hover"] * 3 + ["abort"] * 3 + ["outer_orbit"] * 2 + ["return"] * 2 + ["inspect"]
    for step, phase in enumerate(phases, 1):
        assessment.append(good_row(step, phase=phase,
                                   hover_position_error_m=.5, hover_superseded_event=step == 5,
                                   abort_trigger_event=step == 5, abort_requested=5 <= step <= 7,
                                   abort_completed_event=step == 7, return_completed_event=step == 12))
    result = assessment.finish(completed=True, scenario=scenario)
    assert result["outcomes"]["hover"] == {"requested": 1, "completed": 0, "interrupted": 1, "failed": 0}
    assert result["constraints"]["maneuvers"] == 0 and result["hover_segments"][0]["interrupted"]
    statuses = maneuver_outcomes(result, scenario, limits)
    assert statuses["hover_continue"]["status"] == "pass_interrupted" and statuses["hover_continue"]["interrupted"] == 1
    assert statuses["abort_return"]["status"] == "pass"
    assert statuses["viewpoint"]["status"] == "not_applicable"


def test_resultant_impulse_is_separate_from_historical_axis_effort_and_gates():
    assessment = FlightAssessment(mission=replace(FreeFlyerConfig(), max_thrust_n=10))
    for step in (1, 2):
        assessment.append(good_row(step, dt_s=.5, applied_force_x_normalized=.3,
                                   applied_force_y_normalized=.4, applied_force_z_normalized=0,
                                   translation_effort_ns=3.5))
    result = assessment.finish(completed=True)
    assert result["translation_impulse_ns"] == pytest.approx(5)
    assert result["summary"]["translation_effort_ns"] == 7
    missing_force = good_row(3)
    missing_force.pop("applied_force_x_normalized")
    assessment.append(missing_force)
    assert assessment.finish(completed=True)["translation_impulse_ns"] is None
    assert FlightAssessment().finish(completed=False)["translation_impulse_ns"] is None


def test_task_completion_waits_for_coverage_and_every_scheduled_cycle_and_freezes_impulse():
    """The consumption cut-off is the later of coverage and the last maneuver; later steps do not move it."""
    mission = replace(FreeFlyerConfig(), max_thrust_n=10, max_torque_nm=2)
    scenario = {"name": "maneuvers_1", "seed": 1, "commands": [
        {"command": "hover", "phase": "inspect", "delay_steps": 0},
        {"command": "continue_inspection", "phase": "hover", "delay_steps": 0}]}
    assessment = FlightAssessment(mission=mission, scenario=scenario)
    actuation = dict(dt_s=.5, applied_force_x_normalized=.3, applied_force_y_normalized=.4,
                     applied_force_z_normalized=0, applied_torque_x_normalized=0,
                     applied_torque_y_normalized=0, applied_torque_z_normalized=.5)
    assessment.append(good_row(1, **actuation))  # coverage is reached here, the hover cycle is still pending
    assert assessment.coverage_seconds is not None and not assessment.task_complete
    assessment.append(good_row(2, phase="hover", hover_position_error_m=.01, **actuation))
    assessment.append(good_row(3, hover_inspect_completed_event=True, **actuation))
    assert assessment.task_complete
    assessment.append(good_row(4, **actuation))
    result = assessment.finish(completed=True, scenario=scenario)
    assert result["task_completion"] == {"seconds": pytest.approx(1.5), "translation_impulse_ns": pytest.approx(7.5),
                                         "attitude_impulse_nms": pytest.approx(1.5)}
    assert result["translation_impulse_ns"] == pytest.approx(10)
    nominal = FlightAssessment(mission=mission, scenario={"name": "nominal_1", "seed": 2, "commands": []})
    nominal.append(good_row(1, **actuation))
    assert nominal.task_completion["seconds"] == pytest.approx(.5)
    # Without a scenario only coverage is required; an unrecorded torque axis leaves attitude impulse unknown.
    unrecorded = good_row(1, dt_s=.5)
    unrecorded.pop("applied_torque_z_normalized")
    untracked = FlightAssessment(mission=mission)
    untracked.append(unrecorded)
    assert untracked.task_completion == {"seconds": pytest.approx(.5), "translation_impulse_ns": 0,
                                         "attitude_impulse_nms": None}


def test_viewpoint_completion_waives_coverage_and_counts_replaced_goals():
    """A pure viewpoint case completes once every goal completed or was replaced and every cycle finished."""
    commands = [{"command": "viewpoint", "phase": "inspect", "delay_steps": 0,
                 "parameters": {"kind": "table", "target": index, "final": False}} for index in range(3)]
    scenario = {"name": "viewpoint_1", "seed": 4, "commands": commands, "coverage_required": False,
                "viewpoint_table": TABLE}
    assessment = FlightAssessment(scenario=scenario)
    request = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 3}
    for step in range(1, 10):
        assessment.append(good_row(step, unique_coverage_fraction=.2, viewpoint_active=True,
                                   viewpoint_request_id=request[step], viewpoint_completed_event=step in (3, 8),
                                   viewpoint_superseded_event=step == 6))
        assert assessment.task_complete == (step >= 8)
    result = assessment.finish(completed=True, scenario=scenario)
    assert result["coverage_required"] is False and result["constraints"]["coverage"] == -1.0
    assert result["outcomes"]["viewpoint"] == {"requested": 3, "completed": 2, "interrupted": 1, "failed": 0}
    assert result["constraints"]["maneuvers"] == 0
    # Goal one took 0.3 s from its request; the replaced goal is not timed; goal three took 0.3 s.
    assert result["timings"]["viewpoint_seconds"] == pytest.approx(.6)
    assert result["task_completion"]["seconds"] == pytest.approx(.8)
    # A mixed case (coverage kept) is not complete before coverage; a timeout is a failed goal.
    mixed = FlightAssessment(scenario={**scenario, "coverage_required": True})
    for step in range(1, 10):
        mixed.append(good_row(step, unique_coverage_fraction=.2, viewpoint_active=True,
                              viewpoint_request_id=request[step], viewpoint_completed_event=step in (3, 8),
                              viewpoint_superseded_event=step == 6, viewpoint_timeout_event=step == 9))
    assert not mixed.task_complete
    late = mixed.finish(completed=True, scenario=scenario)
    assert late["constraints"]["coverage"] > 0 and late["outcomes"]["viewpoint"]["failed"] == 1
    assert late["constraints"]["maneuvers"] == 1


def test_abort_from_hover_converts_the_cycle_and_outer_orbit_stay_is_not_retreat_time():
    scenario = {"name": "maneuvers_1", "seed": 5, "commands": [
        {"command": "hover", "phase": "inspect", "delay_steps": 0},
        {"command": "abort", "phase": "hover", "delay_steps": 0, "stable_hover": True},
        {"command": "return_to_inspect", "phase": "outer_orbit", "delay_steps": 5}]}
    phases = ["inspect"] + ["hover"] * 60 + ["abort"] * 3 + ["outer_orbit"] * 5 + ["return"] * 2 + ["inspect"]
    assessment = FlightAssessment(scenario=scenario)
    for step, phase in enumerate(phases, 1):
        assessment.append(good_row(step, phase=phase, hover_position_error_m=.01, hover_completed_event=step == 2,
                                   abort_trigger_event=step == 62, abort_requested=62 <= step <= 64,
                                   abort_completed_event=step == 64, return_completed_event=step == len(phases)))
    assert assessment.hover_converted == 1 and assessment.task_complete
    result = assessment.finish(completed=True, scenario=scenario)
    # Abort 0.3 s plus Return 0.3 s; the 0.5 s outer-orbit stay is excluded.
    assert result["timings"]["abort_return_seconds"] == pytest.approx(.6)
    assert not result["hover_segments"][0]["interrupted"] and result["constraints"]["maneuvers"] == 0
    assert result["outcomes"]["continue_inspection"]["requested"] == 0


def test_teacher_cost_averages_time_and_impulse_per_family_and_bounds_every_family():
    cases = suite(42)  # one case per family
    baseline = measured_times(cases)
    assert compare_teacher_cost(baseline, baseline, attitude_lever_arm_m=.5)["evaluation_value"] == pytest.approx(1)
    candidate = measured_times(cases, scale=.8, impulse_scale=.9)
    result = compare_teacher_cost(candidate, baseline, attitude_lever_arm_m=.5)
    assert result["family_scores"]["nominal"] == {"time_ratio": pytest.approx(.8), "impulse_ratio": pytest.approx(.9),
                                                  "score": pytest.approx(.85)}
    assert result["evaluation_value"] == pytest.approx(.85) and result["feasible"]
    assert result["impulse_comparison"][0]["baseline_impulse_ns"] == pytest.approx(400 + 2 / .5)
    # Attitude impulse uses the lever arm: only rotation changes, so only I moves.
    turned = measured_times(cases)
    for episode in turned["episodes"]:
        episode["task_completion"]["attitude_impulse_nms"] = 6
    assert compare_teacher_cost(turned, baseline, attitude_lever_arm_m=.5)["family_scores"]["maneuvers"][
        "impulse_ratio"] == pytest.approx(412 / 404)
    assert set(result["family_scores"]) == set(SCENARIO_FAMILIES)
    # Only the mean ranks: one family may be worse than the default when the others gain more.
    mixed = measured_times(cases, scale=.6)
    mixed["episodes"][1]["timings"]["hover_seconds"] = 50 * 3
    mixed["episodes"][1]["task_completion"]["translation_impulse_ns"] = 400 * 1.2
    scored = compare_teacher_cost(mixed, baseline, attitude_lever_arm_m=.5)
    assert scored["family_scores"]["maneuvers"]["score"] > 1 and scored["evaluation_value"] < 1 and scored["feasible"]
    assert "family_cost" not in scored["constraints"]
    # A teacher whose measured peak nears its own limit is rejected however good its score; missing peaks fail.
    assert scored["constraints"]["speed_headroom"] == pytest.approx(.7 - .95)
    crowded = measured_times(cases, scale=.8)
    crowded["episodes"][2]["peak_limit_fractions"] = {"speed": .97, "angular_rate": .3}
    near = compare_teacher_cost(crowded, baseline, attitude_lever_arm_m=.5)
    assert near["constraints"]["speed_headroom"] == pytest.approx(.02) and not near["feasible"]
    crowded["episodes"][2]["peak_limit_fractions"] = None
    assert compare_teacher_cost(crowded, baseline, attitude_lever_arm_m=.5)["constraints"]["angular_rate_headroom"] == 1
    # Missing impulse evidence is never replaced by a fabricated ratio.
    baseline["episodes"][0]["task_completion"] = None
    missing = compare_teacher_cost(candidate, baseline, attitude_lever_arm_m=.5)
    assert missing["evaluation_value"] is None and missing["constraints"]["reference"] > 0 and not missing["feasible"]
    with pytest.raises(ValueError, match="lever arm"):
        compare_teacher_cost(candidate, candidate, attitude_lever_arm_m=0)


def test_peak_speed_and_angular_rate_are_reported_against_the_flight_limits():
    mission = replace(FreeFlyerConfig(), velocity_limit_mps=.5, angular_velocity_limit_radps=.2)
    assessment = FlightAssessment(mission=mission)
    for step, (speed, rate) in enumerate([(.2, .02), (.45, .05), (.3, .01)], start=1):
        assessment.append(good_row(step, speed_mps=speed, angular_speed_radps=rate))
    assert assessment.finish(completed=True)["peak_limit_fractions"] == {
        "speed": pytest.approx(.9), "angular_rate": pytest.approx(.25)}
    assert FlightAssessment().finish(completed=False)["peak_limit_fractions"] is None


def test_pointing_limit_is_two_and_a_half_degrees_for_every_bc_stage():
    """Stage 1 freezes this limit into its settings and acceptance_limits.json, which later BC stages read."""
    from autonomous.behavior_cloning.p1_automl_search import example_settings

    assert AcceptanceLimits().maximum_pointing_p95_deg == 2.5
    assert AcceptanceLimits.for_mission(FreeFlyerConfig()).maximum_pointing_p95_deg == 2.5
    assert example_settings(scene="group1")["limits"]["maximum_pointing_p95_deg"] == 2.5
    margins = {}
    for error in (2.3, 2.6):
        assessment = FlightAssessment()
        for step in range(1, 21):
            assessment.append(good_row(step, camera_pointing_error_deg=error))
        margins[error] = assessment.finish(completed=True)["constraints"]["pointing"]
    assert margins[2.3] == pytest.approx(-.2) and margins[2.6] == pytest.approx(.1)


def test_only_base_budget_assessment_cases_may_end_on_completion():
    for case in suite(5, episode_steps=100, search=True):
        case = {**case, "end_on_completion": True}
        assert validate_experiment({"schema": EXPERIMENT_SCHEMA, "scenarios": [case]})["scenarios"][0] == case
        for invalid in ({**case, "end_on_completion": False},
                        {key: value for key, value in case.items() if key != "base_steps"}):
            with pytest.raises(ValueError, match="end_on_completion"):
                validate_experiment({"schema": EXPERIMENT_SCHEMA, "scenarios": [invalid]})


def test_searched_coverage_angle_does_not_relax_fixed_coverage_assessment():
    """Same physical viewpoints receive the same qualification even when reported planning coverage differs."""
    from autonomous.environment.flight_math import fibonacci_sphere

    mission = FreeFlyerConfig()
    limits = AcceptanceLimits.for_mission(mission)
    narrow = FlightAssessment(limits, mission=replace(mission, coverage_half_angle_deg=25))
    wide = FlightAssessment(limits, mission=replace(mission, coverage_half_angle_deg=60))
    for step, direction in enumerate(fibonacci_sphere(mission.coverage_patches), start=1):
        position = {f'position_{axis}_m': value * mission.standoff_m for axis, value in zip('xyz', direction)}
        common = good_row(step, phase='inspect', **position)
        narrow.append({**common, 'unique_coverage_fraction': .5})
        wide.append({**common, 'unique_coverage_fraction': 1.0})
        if step == 1:
            assert wide.finish(completed=True)['constraints']['coverage'] > 0
            assert wide.coverage_seconds is None
    results = [assessment.finish(completed=True) for assessment in (narrow, wide)]
    assert results[0]['summary']['unique_coverage_fraction'] == .5
    assert results[1]['summary']['unique_coverage_fraction'] == 1
    assert all(result['qualification_coverage'] == 1 for result in results)
    assert results[0]['timings']['coverage_seconds'] == results[1]['timings']['coverage_seconds']
    assert all(result['coverage_reference_half_angle_deg'] == 40 for result in results)


def test_fixed_coverage_excludes_ineligible_phase_and_distance_and_requires_geometry():
    limits = AcceptanceLimits.for_mission(FreeFlyerConfig())
    with pytest.raises(ValueError, match='mission geometry'):
        FlightAssessment(limits)
    assessment = FlightAssessment(limits, mission=FreeFlyerConfig())
    for step, (phase, distance) in enumerate([('approach', 15), ('abort', 15), ('inspect', 40)], start=1):
        assessment.append(good_row(step, phase=phase, position_x_m=distance, position_y_m=0, position_z_m=0))
        assert assessment.qualification_coverage == 0
    assessment.append(good_row(4, phase='inspect', position_x_m=FreeFlyerConfig().standoff_m,
                               position_y_m=0, position_z_m=0))
    assert 0 < assessment.qualification_coverage < .2




def test_scheduler_waits_for_phase_and_completion_then_dwell():
    commands = [{"command": "hover", "phase": "inspect", "delay_steps": 1},
                {"command": "continue_inspection", "phase": "hover", "delay_steps": 2,
                 "after_event": "hover_completed_event"}]
    scheduler = ScenarioScheduler(plan(commands))
    phase, calls = ["approach"], []
    def request(command):
        calls.append(command)
        phase[0] = "hover" if command == "hover" else "inspect"
        return {"accepted": True}
    environment = SimpleNamespace(flight_state=lambda: {"phase": phase[0]}, request_flight_command=request)
    scheduler.begin_episode(1)
    scheduler.before_step(environment, 0)
    phase[0] = "inspect"
    scheduler.before_step(environment, 1)
    assert not calls
    scheduler.before_step(environment, 2)
    assert calls == ["hover"]
    for step in range(3, 8):
        scheduler.before_step(environment, step)
    assert calls == ["hover"]
    scheduler.after_step({"hover_completed_event": True})
    for step in range(8, 11):
        scheduler.before_step(environment, step)
    assert calls == ["hover", "continue_inspection"]
    assert scheduler.end_episode(True)["schedule_complete"]
    scheduler.begin_episode(1)
    assert not scheduler.end_episode(True)["schedule_complete"]


def test_scheduled_interrupt_replaces_an_unsettled_hover_or_waits_for_the_stable_hold():
    commands = [{"command": "hover", "phase": "inspect", "delay_steps": 0},
                {"command": "continue_inspection", "phase": "hover", "delay_steps": 1, "interrupt": True}]
    phase, calls = ["inspect"], []

    def request(command):
        calls.append(command)
        phase[0] = "hover" if command == "hover" else "inspect"
        return {"accepted": True}

    environment = SimpleNamespace(flight_state=lambda: {"phase": phase[0]}, request_flight_command=request)
    for settled in (False, True):
        scheduler = ScenarioScheduler(plan(commands))
        scheduler.begin_episode(1)
        calls.clear()
        scheduler.before_step(environment, 0)
        if settled:   # the Hover settled first: the interrupt now needs the 5 s stable hold
            scheduler.after_step(good_row(1, phase="hover", hover_position_error_m=.01, hover_completed_event=True))
            for step in range(1, 49):
                scheduler.before_step(environment, step)
                scheduler.after_step(good_row(step + 1, phase="hover", hover_position_error_m=.01))
            assert calls == ["hover"]
            for step in range(49, 52):
                scheduler.before_step(environment, step)
                scheduler.after_step(good_row(step + 1, phase="hover", hover_position_error_m=.01))
        else:
            scheduler.before_step(environment, 1)
            scheduler.before_step(environment, 2)
        assert calls == ["hover", "continue_inspection"]


def test_process_scheduler_rejects_batch_only_viewpoint_goals():
    goal = {"command": "viewpoint", "phase": "inspect", "delay_steps": 0,
            "parameters": {"kind": "band", "min_arc_m": 2., "max_arc_m": 12., "draw": .5, "final": False}}
    value = plan([goal])
    value["scenarios"][0]["viewpoint_table"] = TABLE
    scheduler = ScenarioScheduler(value)
    scheduler.begin_episode(1)
    environment = SimpleNamespace(flight_state=lambda: {"phase": "inspect"},
                                  request_flight_command=lambda command: {"accepted": True})
    with pytest.raises(ValueError, match="GPU BC batches"):
        scheduler.before_step(environment, 0)


def test_experiment_overrides_preserve_mass_and_update_actual_braking():
    original = FreeFlyerConfig()
    experiment = plan()
    experiment["parameters"] = {"max_thrust_n": 1.0, "max_torque_nm": .07, "velocity_gain_per_s": 1.1}
    updated = experiment_mission(original, validate_experiment(experiment))
    controller = build_scripted_config(updated, ScriptedControllerConfig(), experiment)
    assert updated.mass_kg == original.mass_kg and updated.max_torque_nm == .07
    assert controller.velocity_gain_per_s == 1.1
    assert controller.braking_distance_m < build_scripted_config(original, ScriptedControllerConfig(), plan()).braking_distance_m
    assert controller.orbit_speed_mps == ScriptedControllerConfig().orbit_speed_mps


def test_searched_speed_limits_recompute_cruise_and_braking_without_changing_coverage():
    original = FreeFlyerConfig(maneuver_cruise_speed_mps=.5)
    experiment = plan()
    experiment["parameters"] = {"velocity_limit_mps": .3, "angular_velocity_limit_radps": .1,
                                "orbit_speed_mps": .5, "safety_speed_fraction": .8}
    updated = experiment_mission(original, validate_experiment(experiment))
    assert updated.maneuver_cruise_speed_mps == pytest.approx(.24)
    assert updated.angular_velocity_limit_radps == .1
    assert updated.coverage_half_angle_deg == original.coverage_half_angle_deg
    controller = build_scripted_config(updated, ScriptedControllerConfig(), experiment)
    baseline = build_scripted_config(original, ScriptedControllerConfig(), plan())
    assert controller.braking_distance_m < baseline.braking_distance_m
    # A limit-only override must also keep outer-orbit cruise attainable.
    assert experiment_mission(original, {"parameters": {"velocity_limit_mps": .2}}).maneuver_cruise_speed_mps <= .2


@pytest.mark.parametrize("name", ["velocity_limit_mps", "angular_velocity_limit_radps"])
def test_experiment_cannot_relax_its_baseline_speed_ceiling(name):
    mission = FreeFlyerConfig()
    with pytest.raises(ValueError, match="baseline safety ceiling"):
        experiment_mission(mission, {"parameters": {name: getattr(mission, name) * 1.1}})


def test_new_teacher_cruise_uses_the_fixed_full_speed_fraction():
    """Removing the searched margin must not silently leave a 0.9 cap on the environment context."""
    mission = FreeFlyerConfig(velocity_limit_mps=.8, maneuver_cruise_speed_mps=.5)
    updated = experiment_mission(mission, {'parameters': {'velocity_limit_mps': .4, 'orbit_speed_mps': .5}})
    assert updated.maneuver_cruise_speed_mps == .4
    assert build_scripted_config(updated, ScriptedControllerConfig(safety_speed_fraction=1),
                                 {'parameters': {'orbit_speed_mps': .5}}).safety_speed_fraction == 1


def goal_plan(parameters=None):
    """A one-goal viewpoint plan; the default goal is a valid near band."""
    goal = parameters or {"kind": "band", "min_arc_m": 2.0, "max_arc_m": 12.0, "draw": .25, "final": False}
    value = plan([{"command": "viewpoint", "phase": "inspect", "delay_steps": 0, "parameters": goal}])
    value["scenarios"][0]["viewpoint_table"] = TABLE
    return value


def test_viewpoint_goal_kinds_validate():
    for parameters in (None, {"kind": "table", "target": 3, "final": False},
                       {"kind": "neighbour", "neighbour_deg": 25, "azimuth_deg": 120.0, "final": True}):
        validate_experiment(goal_plan(parameters))
    hover = goal_plan()
    hover["scenarios"][0]["commands"][0]["phase"] = "hover"
    validate_experiment(hover)


@pytest.mark.parametrize("mutation", [
    lambda value: value["parameters"].update(mass_kg=3),
    lambda value: value["parameters"].update(max_thrust_n=float("nan")),
    lambda value: value["scenarios"][0].update(seed=True),
    lambda value: value["scenarios"][0].update(commands=[{"command": "hover", "phase": "abort", "delay_steps": 0}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "close_up", "phase": "inspect", "delay_steps": 0}]),
    lambda value: value["scenarios"][0].update(commands=[{"command": "inspection_task", "phase": "inspect",
                                                          "delay_steps": 0}]),
    lambda value: value["scenarios"][0].update(coverage_required=True),
    lambda value: value["scenarios"][0].update(viewpoint_table=TABLE.upper()),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "continue_inspection", "phase": "hover", "delay_steps": 0, "interrupt": False}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "hover", "phase": "inspect", "delay_steps": 0, "interrupt": True}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "abort", "phase": "hover", "delay_steps": 0, "interrupt": True, "stable_hover": True}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "abort", "phase": "inspect", "delay_steps": 0, "stable_hover": True}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "hover", "phase": "inspect", "delay_steps": 0, "parameters": {}}]),
    lambda value: value["scenarios"][0].update(commands=[
        {"command": "hover", "phase": "inspect", "delay_steps": 0, "after_event": "viewpoint_goal_event"}]),
])
def test_invalid_experiment_rejected(mutation):
    value = plan()
    mutation(value)
    with pytest.raises(ValueError):
        validate_experiment(value)


@pytest.mark.parametrize("mutation", [
    lambda value: value["scenarios"][0].pop("viewpoint_table"),
    lambda value: value["scenarios"][0].update(viewpoint_table="ABC"),
    lambda value: value["scenarios"][0]["commands"][0].pop("parameters"),
    lambda value: value["scenarios"][0]["commands"][0].update(phase="outer_orbit"),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(kind="shell"),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(final=1),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(draw=1.0),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(min_arc_m=12.0),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(max_arc_m=float("inf")),
    lambda value: value["scenarios"][0]["commands"][0]["parameters"].update(target=1),
    lambda value: value["scenarios"][0]["commands"][0].update(parameters={
        "kind": "table", "target": -1, "final": False}),
    lambda value: value["scenarios"][0]["commands"][0].update(parameters={
        "kind": "table", "target": True, "final": False}),
    lambda value: value["scenarios"][0]["commands"][0].update(parameters={
        "kind": "neighbour", "neighbour_deg": 30, "azimuth_deg": 0., "final": False}),
    lambda value: value["scenarios"][0]["commands"][0].update(parameters={
        "kind": "neighbour", "neighbour_deg": 10, "azimuth_deg": float("nan"), "final": False}),
])
def test_invalid_viewpoint_goals_rejected(mutation):
    value = goal_plan()
    mutation(value)
    with pytest.raises(ValueError):
        validate_experiment(value)


def test_hover_one_step_success_is_not_sustained_quality():
    short = FlightAssessment()
    short.append(good_row(1, phase="hover", hover_position_error_m=.01, hover_completed_event=True))
    short_result = short.finish(completed=True)
    assert not short_result["feasible"] and short_result["constraints"]["maneuvers"] > 0
    sustained = FlightAssessment()
    for step in range(1, 62):
        sustained.append(good_row(step, phase="hover", hover_position_error_m=.01, hover_completed_event=step == 1))
    assert sustained.finish(completed=True)["feasible"]
    sustained.append(good_row(62, phase="hover", hover_position_error_m=.8))
    assert not sustained.finish(completed=True)["feasible"]


def test_violations_missing_commands_and_empty_flights_remain_infeasible():
    assessment = FlightAssessment()
    assessment.append(good_row(1, velocity_violation=True))
    assessment.append(good_row(2))
    result = assessment.finish(completed=True, scenario=plan([
        {"command": "abort", "phase": "inspect", "delay_steps": 0},
    ])["scenarios"][0])
    assert result["constraints"]["safety"] == 1
    assert result["constraints"]["maneuvers"] > 0
    assert not aggregate_assessments([result])["feasible"]
    assert not FlightAssessment().finish(completed=False)["feasible"]


@pytest.mark.parametrize("failure,expected_safety", [
    ({}, 0),
    ({"collision_detected": True, "collision_monitor_available": True}, 1),
    ({"safety_failed": True}, 1),
    ({"velocity_violation": True, "collision_detected": True, "safety_failed": True}, 2),
])
@pytest.mark.parametrize("failure_step", [1, 2])
def test_completed_assessment_rejects_collision_and_latched_safety(failure, expected_safety, failure_step):
    """A completed schedule cannot hide a last-step collision or an earlier latched safety failure."""
    assessment = FlightAssessment()
    for step in (1, 2):
        assessment.append(good_row(step, **(failure if step == failure_step else {})))
    result = assessment.finish(completed=True, schedule={"schedule_complete": True})
    assert result["constraints"]["safety"] == expected_safety
    assert all(value <= 0 for name, value in result["constraints"].items() if name != "safety")
    assert result["summary"]["safety_failed"] == bool(expected_safety)
    assert result["feasible"] == (expected_safety == 0)
    assert aggregate_assessments([result])["feasible"] == (expected_safety == 0)


@pytest.mark.parametrize("completed,step_reason,reason,status,safety,schedule_complete", [
    (True, "", None, "completed", False, True),
    (True, "timeout", None, "completed", False, True),
    (True, "outside_max_range", None, "completed", True, False),
    (False, "running", "manual_stop", "stopped", False, False),
    (True, "running", "maneuver_timeout", "completed", False, False),
    (False, "running", "error", "failed", True, False),
])
def test_assessment_terminal_summary_matches_final_recorder(
        tmp_path, completed, step_reason, reason, status, safety, schedule_complete):
    """The assessment finishes before the recorder, but both retain the same outcome and measurements."""
    from tests.helpers import recorder

    saved = recorder(tmp_path)
    saved.begin_episode()
    assessment = FlightAssessment()
    row = good_row(1, episode_status="running", termination_reason=step_reason, velocity_violation=safety)
    assessment.append(row)
    saved.append(row)
    result = assessment.finish(completed=completed, reason=reason,
                               schedule={"schedule_complete": schedule_complete})
    saved.end_episode(partial=not completed, reason=reason)
    saved.finish(state=status)
    summary = result["summary"]
    assert summary["episode_status"] == status
    assert summary["partial"] == (not completed)
    assert summary["termination_reason"] == (reason or step_reason or "completed")
    for key in ("episode_status", "partial", "termination_reason", "steps", "safety_failed",
                "task_success", "episode_return", "unique_coverage_fraction", "velocity_violation_count",
                "standoff_mae_m", "p95_pointing_error_deg"):
        assert summary[key] == saved.summaries[-1][key]
    assert result["constraints"]["safety"] == int(safety)
    assert result["feasible"] == (completed and schedule_complete and not safety)


def test_scene_suite_uses_independent_seeds_and_rejects_telemetry_gaps():
    cases = suite(100, repetitions=2)
    assert len(cases) == len({case["seed"] for case in cases}) == 6
    validate_experiment({"schema": EXPERIMENT_SCHEMA, "scenarios": cases})
    with pytest.raises(ValueError, match="contiguous"):
        FlightAssessment().append(good_row(2))


def test_fixed_cases_use_absolute_fractional_steps_and_delay_only_for_legal_phase():
    case = suite(20, episode_steps=10000, families=['maneuvers'])[0]
    starts = [command for command in case['commands'] if command['phase'] == 'inspect']
    triggers = [command['trigger_step'] for command in starts]
    assert triggers == sorted(set(triggers)) and all(0 < trigger < 10000 for trigger in triggers)
    assert all('trigger_step' not in command for command in case['commands'] if command['phase'] != 'inspect')
    first = starts[0]
    case.pop('base_steps')  # Isolate legacy trigger semantics; clock integration has its own tests.
    scheduler = ScenarioScheduler({'schema': EXPERIMENT_SCHEMA, 'scenarios': [case]})
    phase, calls = ['approach'], []
    environment = SimpleNamespace(flight_state=lambda: {'phase': phase[0]},
                                  request_flight_command=lambda command: calls.append(command) or {'accepted': True})
    scheduler.begin_episode(1)
    scheduler.before_step(environment, first['trigger_step'] - 1)
    assert not calls
    phase[0] = 'inspect'
    scheduler.before_step(environment, first['trigger_step'] + 19)
    assert calls == [first['command']]
    assert scheduler.executed[0] == {'command': first['command'], 'step': first['trigger_step'] + 19,
                                     'planned_step': first['trigger_step'], 'actual_step': first['trigger_step'] + 20}
    assert not scheduler.end_episode(True)['schedule_complete']


def test_fixed_continue_requires_continuous_stability_not_an_early_success_event():
    case = {'name': 'maneuvers_1', 'seed': 42, 'commands': [
        {'command': 'hover', 'phase': 'inspect', 'delay_steps': 0, 'trigger_step': 5},
        {'command': 'continue_inspection', 'phase': 'hover', 'delay_steps': 0,
         'after_event': 'hover_completed_event', 'stable_hover': True}]}
    scheduler = ScenarioScheduler({'schema': EXPERIMENT_SCHEMA, 'scenarios': [case]})
    calls, phase = [], ['inspect']
    def request(command):
        calls.append(command)
        phase[0] = 'hover' if command == 'hover' else 'inspect'
        return {'accepted': True}
    environment = SimpleNamespace(flight_state=lambda: {'phase': phase[0]}, request_flight_command=request)
    scheduler.begin_episode(1)
    scheduler.before_step(environment, 3)
    assert not calls
    scheduler.before_step(environment, 4)
    for step in range(1, 50):
        scheduler.after_step(good_row(step, phase='hover', hover_position_error_m=.01, hover_completed_event=step == 1))
    scheduler.after_step(good_row(50, phase='hover', hover_position_error_m=.5))
    scheduler.before_step(environment, 54)
    assert calls == ['hover']
    for step in range(51, 101):
        scheduler.after_step(good_row(step, phase='hover', hover_position_error_m=.01))
    scheduler.before_step(environment, 104)
    assert calls == ['hover', 'continue_inspection']


def test_time_ratios_match_the_explained_example_and_ignore_policy_reward():
    cases = suite(42)
    baseline = measured_times(cases)
    a, b = measured_times(cases, reward=1e9), measured_times(cases, reward=-1e9)
    for result, ratios in ((a, [.8, 1.4, .7]), (b, [.9, 1.1, .9])):
        for episode, ratio in zip(result['episodes'], ratios):
            episode['timings'] = {key: None if value is None else value * ratio
                                  for key, value in episode['timings'].items()}
    compared_a, compared_b = compare_flight_times(a, baseline), compare_flight_times(b, baseline)
    assert compared_a['evaluation_value'] == pytest.approx(1.183333333)
    assert compared_b['evaluation_value'] == pytest.approx(1.033333333)
    assert candidate_rank(compared_b) > candidate_rank(compared_a)
    assert compared_a['policy_reward'] > compared_b['policy_reward']
    # Unsafe time improvements never qualify, and missing baseline times cannot be fabricated.
    assert not compare_flight_times(measured_times(cases, scale=.1, qualified=False), baseline)['feasible']
    baseline['episodes'][0]['timings']['coverage_seconds'] = None
    missing = compare_flight_times(b, baseline)
    assert missing['evaluation_value'] is None and not missing['feasible']
    with pytest.raises(ValueError, match='identical'):
        compare_flight_times(measured_times(suite(99)), b)


def test_maneuver_and_repeated_cases_receive_equal_category_weight():
    cases = suite(42, repetitions=2)
    baseline, candidate = measured_times(cases), measured_times(cases)
    for episode in candidate['episodes']:
        if episode['scenario'].startswith('maneuvers'):
            episode['timings'].update(coverage_seconds=400, hover_seconds=70, abort_return_seconds=140)
    result = compare_flight_times(candidate, baseline)
    assert result['category_ratios']['maneuvers'] == pytest.approx((.8 + 1.4 + .7) / 3)
    assert result['evaluation_value'] == pytest.approx(.5 + .5 * (2 + (.8 + 1.4 + .7) / 3) / 3)


def test_mixed_viewpoint_cases_time_coverage_and_interrupted_kinds_are_not_timed():
    cases = suite(42, repetitions=4, families=['maneuvers', 'viewpoint'])
    baseline, candidate = measured_times(cases), measured_times(cases, scale=.5)
    rows = compare_flight_times(candidate, baseline)['time_comparison']
    mixed = [row['metric'] for row in rows if row['scenario'] == 'viewpoint_4']
    assert mixed == ['coverage_seconds', 'viewpoint_seconds']
    assert [row['metric'] for row in rows if row['scenario'] == 'viewpoint_1'] == ['viewpoint_seconds']
    # Every Hover of one policy was replaced by a planned interrupt: that kind is not timed for this case.
    episode = next(item for item in candidate['episodes'] if item['scenario'] == 'maneuvers_1')
    episode['timings']['hover_seconds'] = None
    episode['outcomes'] = {'hover': {'requested': 1, 'completed': 0, 'interrupted': 1, 'failed': 0},
                           'abort': {'requested': 1, 'completed': 1, 'interrupted': 0, 'failed': 0}}
    result = compare_flight_times(candidate, baseline)
    skipped = [row for row in result['time_comparison'] if row['skipped']]
    assert [(row['scenario'], row['metric'], row['skipped'], row['ratio']) for row in skipped] == [
        ('maneuvers_1', 'hover_seconds', 'interrupted', None)]
    assert result['feasible'] and result['category_ratios']['maneuvers'] == pytest.approx(.5)
    assert compare_teacher_cost(candidate, baseline, attitude_lever_arm_m=.5)['feasible']
    # Without the interrupt record the missing time is a failure, never a fabricated ratio.
    del episode['outcomes']
    assert not compare_flight_times(candidate, baseline)['feasible']


def test_first_completion_times_do_not_converge_when_safe_flight_is_extended():
    assessment = FlightAssessment()
    assessment.append(good_row(1))
    for step in range(2, 62):
        assessment.append(good_row(step, phase='hover', hover_position_error_m=.01, hover_completed_event=step == 2))
    for step in range(62, 71):
        assessment.append(good_row(step, phase='abort' if step < 69 else 'inspect',
                                   abort_trigger_event=step == 62, abort_requested=step < 69,
                                   abort_completed_event=step == 68, return_completed_event=step == 70))
    scenario = {'name': 'maneuvers_1', 'seed': 42, 'commands': []}
    first = assessment.finish(completed=True, scenario=scenario)
    assert {key: value for key, value in first['timings'].items()
            if key not in ('hover_cycle_seconds', 'viewpoint_seconds')} == pytest.approx(
        {'coverage_seconds': .1, 'hover_seconds': 5, 'abort_return_seconds': .9})
    assert first['timings']['hover_cycle_seconds'] is None  # No Continue completion was recorded in this fixture.
    assert first['timings']['viewpoint_seconds'] is None
    for step in range(71, 151):
        assessment.append(good_row(step))
    extended = assessment.finish(completed=True, scenario=scenario)
    assert first['timings'] == extended['timings']
    assert first['objective'] != extended['objective']


@pytest.mark.parametrize("families,stage,count,phrases", [
    (["nominal", "maneuvers", "viewpoint"], "collect", 130,
     ("3 families", "in steps of 4", "the family weight sum; each viewpoint case counts as 2", "received 130")),
    (["nominal", "maneuvers"], "dagger", 5, ("2 families", "in steps of 2 (one case of each family", "received 5")),
    (["nominal"], "validate", 0, ("for 1 family (nominal)", "from 1 to 256", "received 0")),
])
def test_episode_count_errors_explain_the_step_and_count_families_correctly(families, stage, count, phrases):
    with pytest.raises(ValueError) as error:
        validate_episode_count(count, families, stage)
    assert all(phrase in str(error.value) for phrase in phrases) and "1 families" not in str(error.value)
    assert validate_episode_count(4 if stage == "collect" else len(families), families, stage)
