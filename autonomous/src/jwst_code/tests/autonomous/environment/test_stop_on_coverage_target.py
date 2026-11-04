"""The optional stop on the coverage target (FreeFlyerConfig.stop_on_coverage_target), driven on the environment core."""

from dataclasses import replace
import math

import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState, TerminationCode
from autonomous.environment.inspection_environment import InspectionEnvironment
from tests.autonomous.environment.test_segment_nbv_planner import component_geometry

SUCCESS, TIMEOUT = int(TerminationCode.MISSION_SUCCESS), int(TerminationCode.TIMEOUT)
SEED = 50   # the project seed; flights compared across environments start from the same draw


def state(position=(25., 0., 0.)):
    return TargetRelativeState(torch.tensor([position]), torch.tensor([[0., 0., 0., 1.]]),
                               torch.zeros(1, 3), torch.zeros(1, 3))


def plain(value):
    """A telemetry value as comparable Python data, NaN equal to NaN."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [plain(item) for item in value]
    return "nan" if isinstance(value, float) and math.isnan(value) else value


def mission(steps, **changes):
    """Station keeping at the standoff: INSPECT from the first step, no motion."""
    return replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=steps, **changes)


def fly(cfg, *, covered_from, before=None, env=None):
    """Hold station until the flight ends; the whole surface counts as seen from step ``covered_from`` on.

    ``before(env, step, state)`` runs at each control boundary, as commands and operator actions do.
    Returns the environment, one telemetry snapshot per step and the (terminated, time-out) pair of each step.
    """
    if env is None:
        env = InspectionEnvironment(cfg)
        torch.manual_seed(SEED)   # reset() samples the first goal; the caller owns the random generator.
        env.reset()
    supplied, rows, ends = state(), [], []
    for step in range(1, cfg.episode_length_steps + 1):
        if step >= covered_from:
            env._unique_covered[:] = True
        if before is not None:
            before(env, step, supplied)
        _, terminated, time_out = env.step(supplied, torch.tensor([step]), step_id=step)
        rows.append({key: plain(value) for key, value in env.get_last_telemetry().items()})
        ends.append((bool(terminated[0]), bool(time_out[0])))
        if any(ends[-1]):
            break
    return env, rows, ends


def test_off_flies_the_full_budget_after_success():
    env, rows, ends = fly(mission(6), covered_from=2)
    assert env._coverage_target_stop(None, None, None) is None   # no tensor work at all with the option off
    assert [row["task_success"] for row in rows] == [[False]] + [[True]] * 5
    assert ends == [(False, False)] * 5 + [(False, True)]
    assert [row["termination_code"] for row in rows] == [[0]] * 5 + [[TIMEOUT]]


def test_on_ends_at_the_first_success_row_which_equals_the_unstopped_row():
    _, off, _ = fly(mission(8), covered_from=3)
    _, on, ends = fly(mission(8, stop_on_coverage_target=True), covered_from=3)
    first = next(index for index, row in enumerate(off) if row["task_success"] == [True])
    assert first == 2 and len(on) == first + 1
    assert ends == [(False, False)] * first + [(True, False)]
    assert on[:first] == off[:first]
    assert on[first] == {**off[first], "termination_code": [SUCCESS]}
    assert on[first]["time_out"] == [False] and on[first]["phase_id"] == [int(MissionPhase.INSPECT)]


def test_no_stop_while_a_request_is_pending():
    def commands(env, step, supplied):
        if step == 2:
            assert env.request_flight_command("hover", supplied)["accepted"]
        if step == 4:
            assert env.request_flight_command("continue_inspection", supplied)["accepted"]

    _, rows, ends = fly(mission(9, stop_on_coverage_target=True), covered_from=3, before=commands)
    # Hover is off station; after Continue the vehicle is back in INSPECT, but never cruising, so the request stays open.
    assert [row["phase_id"][0] for row in rows[3:]] == [int(MissionPhase.INSPECT)] * 6
    assert rows[-1]["hover_inspect_failed_event"] == [True]   # the Continue request was still open at the budget's end
    assert all(row["task_success"] == [True] for row in rows[2:])
    assert ends[-1] == (False, True) and SUCCESS not in {row["termination_code"][0] for row in rows}


def test_no_stop_before_a_scheduled_abort():
    cfg = mission(8, stop_on_coverage_target=True)
    env = InspectionEnvironment(cfg)
    torch.manual_seed(SEED)
    env.reset()
    env.set_abort_trigger_step(5)
    _, rows, ends = fly(cfg, covered_from=2, env=env)
    assert [row["task_success"][0] for row in rows[1:4]] == [True] * 3   # success before the abort comes due
    assert rows[4]["abort_trigger_event"] == [True] and not rows[4]["task_success"][0]
    assert ends[-1] == (False, True) and SUCCESS not in {row["termination_code"][0] for row in rows}


def test_no_stop_while_a_component_task_is_active_and_a_stop_once_total_resumes():
    cfg = mission(9, stop_on_coverage_target=True)

    def flown(resume_at):
        def tasks(env, step, supplied):
            if step == 2:
                assert env.request_inspection_task({"regions": ["mirror"]}, supplied)["accepted"]
            if step == resume_at:
                assert env.request_inspection_task({"mode": "total_nbv"}, supplied)["accepted"]

        env = InspectionEnvironment(cfg, survey_geometry=component_geometry())
        torch.manual_seed(SEED)
        env.reset()
        return fly(cfg, covered_from=3, before=tasks, env=env)

    env, rows, ends = flown(resume_at=None)
    # Whole-target success from step 3 on, but the operator's component task is never finished or replaced.
    assert all(row["inspection_mode"] == ["segment_total_nbv"] for row in rows[1:])
    assert env.segment_planner.history(0)[-1]["status"] == "timeout"
    assert ends[-1] == (False, True) and SUCCESS not in {row["termination_code"][0] for row in rows}
    _, rows, ends = flown(resume_at=6)
    assert len(rows) == 6 and ends[-1] == (True, False) and rows[-1]["termination_code"] == [SUCCESS]
    assert rows[-1]["inspection_mode"] == ["total_nbv"] and rows[-1]["task_success"] == [True]


def test_success_on_the_last_budget_step_ends_as_timeout():
    _, rows, ends = fly(mission(3, stop_on_coverage_target=True), covered_from=3)
    assert rows[-1]["task_success"] == [True] and ends == [(False, False), (False, False), (False, True)]
    assert rows[-1]["termination_code"] == [TIMEOUT]


@pytest.mark.parametrize("owner", ["manual", "assisted", "recovery"])
def test_no_stop_under_manual_control_recovery_or_an_assisted_episode(owner):
    def operator(env, step, supplied):
        if step != 2:
            return
        if owner == "manual":
            env.set_manual_control(True)
        elif owner == "assisted":
            env.compensate_manual_step()   # one manual step: the episode's success is unscored
        else:
            env.enable_interactive_recovery()
            env.set_manual_control(True)
            assert env.request_manual_recovery(supplied)["accepted"]

    _, rows, ends = fly(mission(6, stop_on_coverage_target=True), covered_from=3, before=operator)
    # Steps 3 to 5 succeed (a recovery still open when the budget expires fails on the last step).
    assert all(row["task_success"] == [True] for row in rows[2:5])
    assert not any(terminated for terminated, _ in ends)
    assert SUCCESS not in {row["termination_code"][0] for row in rows}


def test_config_refuses_what_never_succeeds_as_a_whole_target():
    with pytest.raises(ValueError, match="must be a boolean"):
        replace(FreeFlyerConfig(), stop_on_coverage_target=1)
    with pytest.raises(ValueError, match="inspection_mode=total_nbv"):
        replace(FreeFlyerConfig(), inspection_mode="segment_total_nbv", stop_on_coverage_target=True)
    with pytest.raises(ValueError, match="inspection_target=whole"):
        replace(FreeFlyerConfig(), inspection_target="mirror", survey_mode="regions", stop_on_coverage_target=True)
    with pytest.raises(ValueError, match="scheduled close-up"):
        replace(FreeFlyerConfig(), close_up_trigger_step=900, stop_on_coverage_target=True)
    assert FreeFlyerConfig().stop_on_coverage_target is False
    assert replace(FreeFlyerConfig(), close_up_trigger_step=900).stop_on_coverage_target is False
