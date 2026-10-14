"""Actual maneuver compensation tested with explicit phase/event fixtures, not native flight claims."""
from dataclasses import replace

import pytest
import torch

from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, ScenarioScheduler, scenario_suite
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from tests.autonomous.behavior_cloning.fixtures import good_row
from tests.autonomous.environment.test_inspection_environment import state


class CycleFixture:
    """Complete commanded cycles at known times, including recovery after Continue/Return commands."""

    step_dt = .1

    def __init__(self, base, hover=80, abort=20):
        self.phase = 'inspect'
        self.limit = base
        self.cycle = None
        self.elapsed = 0
        self.durations = {'hover': hover, 'abort': abort}

    def flight_state(self):
        return {'phase': self.phase}

    def set_episode_step_limit(self, steps):
        self.limit = steps

    def request_flight_command(self, command):
        if command in ('hover', 'abort'):
            self.cycle, self.elapsed, self.phase = command, 0, command
        else:
            self.phase = 'hold' if command == 'continue_inspection' else 'return'
        return {'accepted': True}

    def advance(self, step):
        events = {}
        if self.cycle:
            self.elapsed += 1
            if self.cycle == 'hover' and self.elapsed == 1:
                events['hover_completed_event'] = True
            if self.cycle == 'abort' and self.elapsed == 5:
                self.phase = 'outer_orbit'
                events['abort_completed_event'] = True
            if self.elapsed == self.durations[self.cycle]:
                events['hover_inspect_completed_event' if self.cycle == 'hover' else 'return_completed_event'] = True
                self.phase, self.cycle = 'inspect', None
        return good_row(step, phase=self.phase, speed_mps=0, hover_position_error_m=0, **events)


def test_tensor_deadlines_update_only_active_rows_and_reject_invalid_limits():
    core = InspectionEnvironment(FreeFlyerConfig(), 3)
    core.reset()
    core.step_count[:] = torch.tensor([4, 2, 1])
    core.set_episode_step_limit(torch.tensor([5, 6, 7]))
    core.set_episode_step_limit(torch.tensor([4, 8, 9]), active_mask=torch.tensor([False, True, True]))
    assert core._episode_step_limit.tolist() == [5, 8, 9]
    with pytest.raises(RuntimeError, match="after the current step"):
        core.set_episode_step_limit(torch.tensor([5, 2, 9]))
    with pytest.raises(RuntimeError, match="bounded"):
        core.set_episode_step_limit(torch.tensor([5, 864001, 9]))
    with pytest.raises(ValueError, match="integer tensor"):
        core.set_episode_step_limit(torch.tensor([5., 8., 9.]))
    with pytest.raises(ValueError, match="shape"):
        core.set_episode_step_limit(torch.tensor([5, 8]))
    with pytest.raises(ValueError, match="boolean tensor"):
        core.set_episode_step_limit(torch.tensor([5, 8, 9]), active_mask=torch.ones(3))


def test_case_cap_and_receipt_share_scalar_and_tensor_policy():
    from autonomous.behavior_cloning.flight_cases import max_case_steps, maneuver_budget_status

    bases = [100, 300000, 864000]
    expected = [300, 864000, 864000]
    assert [max_case_steps(base) for base in bases] == expected
    assert max_case_steps(torch.tensor(bases)).tolist() == expected
    receipt = maneuver_budget_status(100, 130, 30, max_case_steps(100), None, None)
    assert receipt['base_steps_used'] == 100 and receipt['hard_cap_steps'] == 300


def fly(case, *, limits=None, hover=80, abort=20, stop=None):
    env = CycleFixture(case['base_steps'], hover, abort)
    scheduler = ScenarioScheduler({'schema': EXPERIMENT_SCHEMA, 'scenarios': [case]}, limits)
    scheduler.begin_episode(1)
    for step in range(864000):
        scheduler.before_step(env, step)
        scheduler.after_step(env.advance(step + 1))
        if step + 1 >= env.limit or scheduler.failure_reason or step + 1 == stop:
            return scheduler, scheduler.end_episode(step + 1 != stop)
    raise AssertionError('Unbounded flight')


@pytest.mark.parametrize('index,extra', [(0, 0), (1, 80), (2, 20), (3, 100)])
def test_exact_total_and_equal_base_time_across_all_families(index, extra):
    scheduler, result = fly(scenario_suite(episode_steps=1000)[index])
    assert result['schedule_complete']
    assert result['budget']['base_steps_used'] == 1000
    assert result['budget']['actual_steps'] == 1000 + extra
    assert result['budget']['maneuver_steps'] == extra
    if index == 3:
        assert [c['actual_step'] for c in result['executed'] if 'actual_step' in c] == [300, 780]
        assert [c['base_step'] for c in result['executed'] if 'base_step' in c] == [300, 700]


def test_slow_and_fast_policies_get_same_base_budget_and_distinct_actual_lengths():
    case = scenario_suite(episode_steps=1000)[3]
    budgets = [fly(case, hover=h, abort=a)[1]['budget'] for h, a in [(80, 20), (140, 80)]]
    assert [b['base_steps_used'] for b in budgets] == [1000, 1000]
    assert [b['actual_steps'] for b in budgets] == [1100, 1220]


def test_repeated_cycles_are_credited_and_clocks_reset_each_episode():
    from autonomous.behavior_cloning.p2_collect_demonstrations import demonstration_scenarios
    case = next(c for c in demonstration_scenarios(13, 'combined', 20, base_steps=1000)
                if len(c['commands']) == 8)
    scheduler, result = fly(case)
    assert result['schedule_complete'] and result['budget']['actual_steps'] == 1200
    scheduler.begin_episode(1)
    assert scheduler.budget_status()['actual_steps'] == scheduler.budget_status()['maneuver_steps'] == 0
    assert scheduler.active_cycle is None and scheduler.failure_reason is None


@pytest.mark.parametrize('timeout', [True, False])
def test_unfinished_maneuver_hits_cycle_timeout_or_total_cap(timeout):
    case = scenario_suite(episode_steps=100)[1]
    limits = replace(AcceptanceLimits(), maximum_hover_settle_seconds=1, hover_hold_seconds=.1) if timeout else None
    _, result = fly(case, limits=limits, hover=100000)
    assert not result['schedule_complete']
    assert result['budget']['failure_reason'] == ('maneuver_timeout' if timeout else 'episode_hard_cap')
    assert result['budget']['actual_steps'] <= 300


def test_stop_during_maneuver_retains_partial_clock_without_claiming_completion():
    _, result = fly(scenario_suite(episode_steps=1000)[1], stop=520)
    assert not result['schedule_complete']
    assert result['budget']['active_cycle'] == 'hover'
    assert result['budget']['actual_steps'] == 520
    assert result['budget']['base_steps_used'] == 499


def test_core_deadline_extends_native_done_without_mutating_config_and_resets():
    cfg = replace(FreeFlyerConfig(), episode_length_steps=2)
    core = InspectionEnvironment(cfg)
    core.reset()
    core.set_episode_step_limit(4)
    for step in range(1, 5):
        _, _, truncated = core.step(state(), torch.tensor([step]), step_id=step)
        assert bool(truncated[0]) == (step == 4)
    assert cfg.episode_length_steps == 2
    core.reset(preserve_terminal=True)
    assert core.get_last_telemetry()['step'].item() == 4
    assert core._episode_step_limit.item() == 2


def test_parallel_recordings_preserve_clocks_with_renumbered_episode_ids(tmp_path):
    from autonomous.evaluation.artifact_io import read_json
    from autonomous.evaluation.recorder import merge_episode_recordings
    from tests.helpers import recorder, row

    sources, clocks = [], {}
    for number, length in enumerate((2, 3), 1):
        source = tmp_path / f'case_{number}'
        rec = recorder(source)
        rec.begin_episode()
        for step in range(1, length + 1):
            clock = {'mode': 'actual_maneuver_time', 'base_steps': 1, 'base_steps_used': 1,
                     'actual_steps': step, 'maneuver_steps': step - 1}
            rec.append(row(step=step, episode_id=1), flight_budget=clock)
        rec.end_episode()
        rec.finish()
        sources.append(source)
        clocks[str(number)] = clock
    merge_episode_recordings(sources, tmp_path / 'merged')
    status = read_json(tmp_path / 'merged/status.json')
    assert status['flight_budgets'] == clocks
    assert [s['steps'] for s in status['summaries']] == [2, 3]

