"""Actual maneuver compensation tested with explicit phase/event fixtures, not native flight claims."""
from dataclasses import replace

import pytest
import torch

from autonomous.behavior_cloning.flight_cases import (
    EXPERIMENT_SCHEMA, MANEUVER_SPECIALS, ScenarioScheduler, scenario_suite,
)
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, FlightAssessment
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from tests.autonomous.behavior_cloning.fixtures import good_row
from tests.autonomous.environment.test_inspection_environment import state


class CycleFixture:
    """Complete commanded cycles at known times, including recovery after Continue/Return commands.

    A Hover settles `settle` steps after its request and ends `hover` steps after it; a Continue or Abort issued
    before it settled supersedes it, as the environment reports. An Abort reaches the outer orbit after 5 steps and
    waits there for Return, which reaches Inspect `abort - 5` steps later. A viewpoint goal (batch only) advances
    in Inspect: it is reached 20 steps before it completes after `viewpoint` steps, or times out after 120 s.
    """

    step_dt = .1

    def __init__(self, base, hover=80, abort=20, *, settle=1, viewpoint=30):
        self.phase = 'inspect'
        self.limit = base
        self.cycle = None
        self.elapsed = 0
        self.durations = {'hover': hover, 'abort': abort, 'settle': settle, 'viewpoint': viewpoint}
        self.settled, self.return_left, self.goal, self.pending = False, 0, None, {}

    def flight_state(self):
        return {'phase': self.phase}

    def set_episode_step_limit(self, steps):
        self.limit = steps

    def request_flight_command(self, command):
        if command in ('continue_inspection', 'abort') and self.cycle == 'hover' and not self.settled:
            self.pending.update(hover_superseded_event=True,
                                hover_superseded_command=1 if command == 'continue_inspection' else 2)
        if command in ('hover', 'abort'):
            self.cycle, self.elapsed, self.phase, self.settled = command, 0, command, False
        elif command == 'continue_inspection':
            self.phase = 'hold'
        else:
            self.phase, self.return_left = 'return', self.durations['abort'] - 5
        return {'accepted': True}

    def request_viewpoint_goal(self, target, final):
        """Start a goal (the environment's request_viewpoint_goal); an unfinished one is superseded."""
        self.release_goal()
        self.goal = {'target': target, 'final': final, 'age': 0, 'completed': False}

    def release_goal(self):
        """Release any goal (clear_viewpoint_goal); Hover rows continue, as in the environment."""
        if self.goal and not self.goal['completed']:
            self.pending['viewpoint_superseded_event'] = True
        self.goal = None
        if self.phase == 'hover':
            self.request_flight_command('continue_inspection')

    def advance(self, step):
        events, self.pending = self.pending, {}
        if self.cycle == 'hover':
            self.elapsed += 1
            if self.elapsed == self.durations['settle']:
                events['hover_completed_event'], self.settled = True, True
            if self.elapsed == self.durations['hover']:
                events['hover_inspect_completed_event'] = True
                self.phase, self.cycle = 'inspect', None
        elif self.cycle == 'abort':
            self.elapsed += 1
            if self.elapsed == 5:
                self.phase = 'outer_orbit'
                events['abort_completed_event'] = True
            elif self.phase == 'return':
                self.return_left -= 1
                if not self.return_left:
                    events['return_completed_event'] = True
                    self.phase, self.cycle = 'inspect', None
        goal = self.goal
        if goal and self.phase == 'inspect' and not goal['completed']:
            goal['age'] += 1
            events['viewpoint_reached_event'] = goal['age'] == self.durations['viewpoint'] - 20
            goal['completed'] = events['viewpoint_completed_event'] = goal['age'] == self.durations['viewpoint']
            events['viewpoint_timeout_event'] = goal['age'] == 1200
        return good_row(step, phase=self.phase, speed_mps=0, hover_position_error_m=0, **events)


def cycle_case(base, *cycles, stay=0, name='maneuvers_1'):
    """Plain cycles at fixed base-clock triggers: ('hover' | 'abort', trigger_step), each after the previous ends."""
    commands, prior = [], None
    for kind, trigger in cycles:
        start = {'command': kind, 'phase': 'inspect', 'delay_steps': 0, 'trigger_step': trigger,
                 **({'after_event': prior} if prior else {})}
        end = ({'command': 'continue_inspection', 'phase': 'hover', 'delay_steps': 0,
                'after_event': 'hover_completed_event', 'stable_hover': True} if kind == 'hover'
               else {'command': 'return_to_inspect', 'phase': 'outer_orbit', 'delay_steps': stay,
                     'after_event': 'abort_completed_event'})
        commands += [start, end]
        prior = 'hover_inspect_completed_event' if kind == 'hover' else 'return_completed_event'
    return {'name': name, 'seed': 3, 'commands': commands, 'base_steps': base}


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


def fly(case, *, limits=None, hover=80, abort=20, stop=None, settle=1):
    env = CycleFixture(case['base_steps'], hover, abort, settle=settle)
    scheduler = ScenarioScheduler({'schema': EXPERIMENT_SCHEMA, 'scenarios': [case]}, limits)
    scheduler.begin_episode(1)
    for step in range(864000):
        scheduler.before_step(env, step)
        scheduler.after_step(env.advance(step + 1))
        if step + 1 >= env.limit or scheduler.failure_reason or step + 1 == stop:
            return scheduler, scheduler.end_episode(step + 1 != stop)
    raise AssertionError('Unbounded flight')


@pytest.mark.parametrize('cycles,extra', [((), 0), ((('hover', 500),), 80), ((('abort', 500),), 20),
                                          ((('hover', 300), ('abort', 700)), 100)])
def test_exact_total_and_equal_base_time_across_all_families(cycles, extra):
    scheduler, result = fly(cycle_case(1000, *cycles))
    assert result['schedule_complete']
    assert result['budget']['base_steps_used'] == 1000
    assert result['budget']['actual_steps'] == 1000 + extra
    assert result['budget']['maneuver_steps'] == extra
    if len(cycles) == 2:
        assert [c['actual_step'] for c in result['executed'] if 'actual_step' in c] == [300, 780]
        assert [c['base_step'] for c in result['executed'] if 'base_step' in c] == [300, 700]


@pytest.mark.parametrize('repeat', range(len(MANEUVER_SPECIALS)))
def test_every_planned_maneuver_special_completes_on_the_compensated_clock(repeat):
    """Each suite special (early Continue, interrupted / settled Abort from Hover, outer stay) fully completes."""
    case = scenario_suite(31, repetitions=4, episode_steps=2000, families=['maneuvers'])[repeat]
    scheduler, result = fly(case, hover=120, settle=40)
    budget = result['budget']
    assert result['schedule_complete'] and budget['base_steps_used'] == 2000
    assert budget['actual_steps'] == 2000 + budget['maneuver_steps'] and budget['maneuver_steps'] > 0
    assert len(result['executed']) == len(case['commands'])


def test_slow_and_fast_policies_get_same_base_budget_and_distinct_actual_lengths():
    case = cycle_case(1000, ('hover', 300), ('abort', 700))
    budgets = [fly(case, hover=h, abort=a)[1]['budget'] for h, a in [(80, 20), (140, 80)]]
    assert [b['base_steps_used'] for b in budgets] == [1000, 1000]
    assert [b['actual_steps'] for b in budgets] == [1100, 1220]


def test_repeated_cycles_are_credited_and_clocks_reset_each_episode():
    from autonomous.behavior_cloning.p2_collect_demonstrations import demonstration_scenarios
    case = next(c for c in demonstration_scenarios(13, 'maneuvers', 20, base_steps=1000)
                if sum(command['command'] == 'hover' for command in c['commands']) == 2)
    scheduler, result = fly(case, hover=120, settle=40)
    budget = result['budget']
    assert result['schedule_complete'] and budget['actual_steps'] == 1000 + budget['maneuver_steps']
    scheduler.begin_episode(1)
    assert scheduler.budget_status()['actual_steps'] == scheduler.budget_status()['maneuver_steps'] == 0
    assert scheduler.active_cycle is None and scheduler.failure_reason is None


@pytest.mark.parametrize('timeout', [True, False])
def test_unfinished_maneuver_hits_cycle_timeout_or_total_cap(timeout):
    case = cycle_case(100, ('hover', 50))
    limits = replace(AcceptanceLimits(), maximum_hover_settle_seconds=1, hover_hold_seconds=.1) if timeout else None
    _, result = fly(case, limits=limits, hover=100000)
    assert not result['schedule_complete']
    assert result['budget']['failure_reason'] == ('maneuver_timeout' if timeout else 'episode_hard_cap')
    assert result['budget']['actual_steps'] <= 300


def test_stop_during_maneuver_retains_partial_clock_without_claiming_completion():
    _, result = fly(cycle_case(1000, ('hover', 500)), stop=520)
    assert not result['schedule_complete']
    assert result['budget']['active_cycle'] == 'hover'
    assert result['budget']['actual_steps'] == 520
    assert result['budget']['base_steps_used'] == 499


def test_abort_replacing_a_hover_becomes_an_abort_return_cycle_with_its_own_limit():
    """An interrupting Abort from Hover is not an overlap; the converted cycle takes the retreat limit."""
    case = cycle_case(1000, ('hover', 300))
    case['commands'][1:] = [{'command': 'abort', 'phase': 'hover', 'delay_steps': 5, 'interrupt': True},
                            {'command': 'return_to_inspect', 'phase': 'outer_orbit', 'delay_steps': 0,
                             'after_event': 'abort_completed_event'}]
    # The hover limit (52 steps) would time out this 100-step retreat; the retreat limit (3600 steps) does not.
    limits = replace(AcceptanceLimits(), maximum_hover_settle_seconds=.1)
    scheduler, result = fly(case, limits=limits, abort=100, settle=40)
    assert result['schedule_complete'] and result['budget']['failure_reason'] is None
    assert [item['command'] for item in result['executed']] == ['hover', 'abort', 'return_to_inspect']
    assert result['budget']['maneuver_steps'] == 6 + 100


@pytest.mark.parametrize('stay', [0, 150])
def test_planned_outer_orbit_stay_extends_the_retreat_cycle_limit(stay):
    limits = replace(AcceptanceLimits(), maximum_abort_seconds=5)   # 100-step retreat limit
    _, result = fly(cycle_case(1000, ('abort', 300), stay=stay), limits=limits, abort=40)
    assert result['schedule_complete'] and result['budget']['failure_reason'] is None
    assert result['budget']['maneuver_steps'] == 40 + stay


def test_abort_return_time_excludes_only_the_planned_stay_after_the_abort_completes():
    """Settling into the outer-orbit cruise is Abort flight time; only the wait for Return is excluded."""
    scenario = {'name': 'maneuvers_1', 'seed': 5, 'commands': [
        {'command': 'abort', 'phase': 'inspect', 'delay_steps': 0},
        {'command': 'return_to_inspect', 'phase': 'outer_orbit', 'delay_steps': 5,
         'after_event': 'abort_completed_event'},
        {'command': 'abort', 'phase': 'inspect', 'delay_steps': 0, 'after_event': 'return_completed_event'},
        {'command': 'return_to_inspect', 'phase': 'outer_orbit', 'delay_steps': 0,
         'after_event': 'abort_completed_event'}]}
    # Cycle 1: Abort at step 2, orbit reached at 5, cruising (Abort completed) at 8, a 5-step stay, Return at 14.
    # Cycle 2: Abort at step 17, orbit reached at 19, Abort completed at 21, Return at once on step 22.
    phases = (['inspect'] + ['abort'] * 3 + ['outer_orbit'] * 9 + ['return'] * 2 + ['inspect']
              + ['abort'] * 2 + ['outer_orbit'] * 3 + ['return'] * 2 + ['inspect'])
    assessment = FlightAssessment(scenario=scenario)
    for step, phase in enumerate(phases, 1):
        assessment.append(good_row(step, phase=phase, abort_trigger_event=step in (2, 17),
                                   abort_requested=2 <= step <= 8 or 17 <= step <= 21,
                                   abort_completed_event=step in (8, 21), return_trigger_event=step in (14, 22),
                                   return_completed_event=step in (16, 24)))
    # 1.5 s from the request to the Return arrival less the 0.5 s stay (steps 9-13); then 0.8 s with no stay.
    assert assessment.abort_return_seconds == [pytest.approx(1.0), pytest.approx(.8)]
    assert assessment.task_complete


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

