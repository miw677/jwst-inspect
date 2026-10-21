"""Stage 5 outcome groups and per-family capability verdicts on explicit assessment records (no flight)."""
from copy import deepcopy

import pytest

from autonomous.behavior_cloning.flight_cases import scenario_suite
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, aggregate_assessments, scenario_family
from autonomous.behavior_cloning.p5_validate_flight import OUTCOME_GROUPS, maneuver_outcomes, model_capabilities
from tests.autonomous.behavior_cloning.fixtures import measured_times


KINDS = ("hover", "continue_inspection", "abort", "return_to_inspect", "viewpoint")
SETTLED = {"settle_s": 10.0, "stable_s": 5.0, "interrupted": False}
TABLE = "ab" * 32


def recorded(*, segments=(), abort_time=-1.0, **counts):
    """A new-style assessment: per-kind (requested, completed, interrupted, failed) and its hover segments."""
    outcomes = {kind: dict(zip(("requested", "completed", "interrupted", "failed"), counts.get(kind, (0, 0, 0, 0))))
                for kind in KINDS}
    return {"outcomes": outcomes, "hover_segments": list(segments), "constraints": {"abort_time": abort_time}}


def statuses(assessment, scenario=None):
    return {name: item["status"] for name, item in
            maneuver_outcomes(assessment, scenario or {"commands": []}, AcceptanceLimits()).items()}


def test_recorded_outcomes_count_planned_interrupts_and_judge_only_uninterrupted_hovers():
    interrupted = recorded(hover=(1, 0, 1, 0), continue_inspection=(1, 1, 0, 0),
                           segments=[{"settle_s": None, "stable_s": 0.0, "interrupted": True}])
    outcome = maneuver_outcomes(interrupted, {"commands": []}, AcceptanceLimits())
    assert set(outcome) == set(OUTCOME_GROUPS)
    assert outcome["hover_continue"] == {"status": "pass_interrupted", "requested": {
        "hover": 1, "continue_inspection": 1}, "missing": 0, "failures": 0, "interrupted": 1}
    assert outcome["abort_return"]["status"] == outcome["viewpoint"]["status"] == "not_applicable"
    assert statuses(recorded(hover=(1, 1, 0, 0), continue_inspection=(1, 1, 0, 0), segments=[SETTLED])) == {
        "hover_continue": "pass", "abort_return": "not_applicable", "viewpoint": "not_applicable"}
    # An uninterrupted Hover keeps the settle/hold rule; a missing or failed request fails its group.
    unstable = recorded(hover=(1, 1, 0, 0), continue_inspection=(1, 1, 0, 0), segments=[{**SETTLED, "stable_s": 4.9}])
    assert statuses(unstable)["hover_continue"] == "fail"
    assert statuses(recorded(hover=(1, 1, 0, 0), continue_inspection=(1, 1, 0, 0)))["hover_continue"] == "fail"
    missing = maneuver_outcomes(recorded(hover=(2, 1, 0, 0), segments=[SETTLED]), {"commands": []}, AcceptanceLimits())
    assert missing["hover_continue"]["status"] == "fail" and missing["hover_continue"]["missing"] == 1
    # A settled Hover left by Abort has no Continue; the Abort keeps its time limit.
    settled_abort = dict(hover=(1, 1, 0, 0), abort=(1, 1, 0, 0), return_to_inspect=(1, 1, 0, 0), segments=[SETTLED])
    assert statuses(recorded(**settled_abort)) == {"hover_continue": "pass", "abort_return": "pass",
                                                  "viewpoint": "not_applicable"}
    assert statuses(recorded(**settled_abort, abort_time=.5))["abort_return"] == "fail"
    assert statuses(recorded(viewpoint=(3, 2, 1, 0)))["viewpoint"] == "pass_interrupted"
    assert statuses(recorded(viewpoint=(3, 2, 0, 1)))["viewpoint"] == "fail"
    broken = recorded(viewpoint=(1, 1, 0, 0))
    broken["outcomes"]["viewpoint"]["completed"] = None
    assert statuses(broken)["viewpoint"] == "unknown"


def test_records_without_outcomes_keep_the_historical_rules_and_hold_no_viewpoint_evidence():
    limits = AcceptanceLimits()
    old = {"name": "hover_1", "seed": 2, "commands": [
        {"command": "hover", "phase": "inspect", "delay_steps": 0},
        {"command": "continue_inspection", "phase": "hover", "delay_steps": 0}]}
    summary = {"hover_completed_count": 1, "hover_inspect_completed_count": 1, "hover_failed_count": 0,
               "hover_inspect_failed_count": 0}
    outcome = maneuver_outcomes({"summary": summary, "hover_segments": [SETTLED]}, old, limits)
    assert outcome["hover_continue"] == {"status": "pass", "requested": {"hover": 1, "continue_inspection": 1},
                                         "missing": 0, "failures": 0}
    assert outcome["viewpoint"] == {"status": "not_applicable", "requested": {"viewpoint": 0}}
    goals = {"commands": [{"command": "viewpoint", "phase": "inspect", "delay_steps": 0}]}
    assert maneuver_outcomes({}, goals, limits)["viewpoint"]["status"] == "unknown"


def passing_comparison():
    """Paired Teacher/BC records of one case per family, every requested kind completed."""
    scenarios = scenario_suite(7, episode_steps=4000, viewpoint_table=TABLE)
    policies = {}
    for policy in ("teacher", "bc"):
        episodes = measured_times(scenarios)["episodes"]
        for episode, case in zip(episodes, scenarios):
            counts = {kind: sum(command["command"] == kind for command in case["commands"]) for kind in KINDS}
            episode.update(outcomes={kind: {"requested": n, "completed": n, "interrupted": 0, "failed": 0}
                                     for kind, n in counts.items()}, hover_segments=[SETTLED] * counts["hover"])
            episode["constraints"]["abort_time"] = -1.0
        policies[policy] = episodes
    return {"limits": {}, "scenarios": scenarios,
            "aggregate": {policy: {**aggregate_assessments(episodes), "episodes": episodes}
                          for policy, episodes in policies.items()}}


def bc_episode(comparison, family):
    return next(episode for episode in comparison["aggregate"]["bc"]["episodes"]
                if scenario_family(episode["scenario"]) == family)


def test_capabilities_judge_each_family_on_its_own_cases_and_skip_unflown_families():
    comparison = passing_comparison()
    assert model_capabilities(comparison) == dict.fromkeys(("nominal", "hover", "abort_return", "viewpoint"), True)
    failed_goal = deepcopy(comparison)
    bc_episode(failed_goal, "viewpoint")["outcomes"]["viewpoint"]["failed"] = 1
    assert model_capabilities(failed_goal) == {"nominal": True, "hover": True, "abort_return": True,
                                               "viewpoint": False}
    slow_abort = deepcopy(comparison)
    bc_episode(slow_abort, "maneuvers")["constraints"]["abort_time"] = .5
    verdicts = model_capabilities(slow_abort)
    # A failed constraint makes the whole maneuvers comparison infeasible, so Hover is not shown passed either.
    assert verdicts["abort_return"] is False and verdicts["hover"] is False and verdicts["nominal"] is True
    unsafe = deepcopy(comparison)
    bc_episode(unsafe, "nominal")["constraints"]["safety"] = 1.0
    assert model_capabilities(unsafe)["nominal"] is False and model_capabilities(unsafe)["viewpoint"] is True
    total_only = deepcopy(comparison)
    for policy in ("bc", "teacher"):
        total_only["aggregate"][policy]["episodes"] = [
            episode for episode in total_only["aggregate"][policy]["episodes"]
            if scenario_family(episode["scenario"]) == "nominal"]
    assert model_capabilities(total_only) == {"nominal": True, "hover": None, "abort_return": None,
                                              "viewpoint": None}


def test_capabilities_need_a_passed_request_and_keep_interrupts_passing():
    comparison = passing_comparison()
    interrupted = deepcopy(comparison)
    hover = bc_episode(interrupted, "maneuvers")
    hover["outcomes"]["hover"].update(completed=hover["outcomes"]["hover"]["requested"] - 1, interrupted=1)
    hover["hover_segments"] = hover["hover_segments"][1:] + [{"settle_s": None, "stable_s": 0.0, "interrupted": True}]
    assert model_capabilities(interrupted)["hover"] is True
    unknown = deepcopy(comparison)
    del bc_episode(unknown, "maneuvers")["outcomes"]["abort"]
    assert model_capabilities(unknown)["abort_return"] is False
    with pytest.raises(ValueError, match="identical scenario names"):
        broken = deepcopy(comparison)
        bc_episode(broken, "nominal")["seed"] += 1
        model_capabilities(broken)
