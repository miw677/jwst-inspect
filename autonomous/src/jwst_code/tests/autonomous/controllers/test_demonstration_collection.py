"""Collection diversity, actual budgets and admission boundaries; all flight states are explicit fixtures."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations, write_json
from autonomous.behavior_cloning.p2_collect_demonstrations import demonstration_scenarios
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, FlightAssessment
from autonomous.behavior_cloning.p2_collect_demonstrations import assess_demonstration
from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, ScenarioScheduler, validate_experiment
from tests.autonomous.controllers.test_bc_controller import policy_inputs
from tests.autonomous.evaluation.test_flight_experiments import good_row


def test_collection_varies_counts_order_and_triggers_with_reproducible_seeds():
    for family in ('nominal', 'hover', 'abort_return', 'combined'):
        cases = demonstration_scenarios(501, family, 40, base_steps=12000)
        assert cases == demonstration_scenarios(501, family, 40, base_steps=12000)
        validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': {}, 'scenarios': cases})
        for case in cases:
            starts = [c for c in case['commands'] if c['command'] in ('hover', 'abort')]
            hover = sum(c['command'] == 'hover' for c in starts)
            abort = sum(c['command'] == 'abort' for c in starts)
            assert (1 <= hover <= 3 if family == 'hover' else 1 <= hover <= 2
                    if family == 'combined' else hover == 0)
            assert (1 <= abort <= 2 if family in ('abort_return', 'combined') else abort == 0)
            triggers = [c['trigger_step'] for c in starts]
            assert triggers == sorted(set(triggers)) and all(0 < t < 12000 for t in triggers)
            assert case['base_steps'] == 12000 and 'episode_steps' not in case
        if family == 'combined':
            assert {case['commands'][0]['command'] for case in cases} == {'hover', 'abort'}
        if family == 'nominal':
            assert all(not c['commands'] for c in cases)


def test_collection_needs_no_historical_timing_and_rejects_invalid_budget():
    assert demonstration_scenarios(1, 'hover', 1, base_steps=6000)
    for base in (0, -1, 99, 864001, True):
        with pytest.raises(ValueError, match='base budget'):
            demonstration_scenarios(1, 'combined', 1, base_steps=base)


@pytest.mark.parametrize('violation', [None, 'keepout_violation', 'velocity_violation', 'angular_velocity_violation'])
def test_low_coverage_is_retained_but_safety_failures_are_excluded(violation):
    limits = AcceptanceLimits()
    flight = FlightAssessment(limits)
    for step in range(1, 101):
        flight.append(good_row(step, phase='inspect', unique_coverage_fraction=.2,
                               **({violation: step == 20} if violation else {})))
    case = {'name': 'nominal_1', 'commands': []}
    result = flight.finish(completed=True, scenario=case,
                           schedule={'schedule_complete': True, 'executed': []})
    assert not result['feasible'] and result['constraints']['coverage'] > 0
    admission = assess_demonstration(result, case, limits)
    assert admission['accepted'] == (violation is None)


def test_budget_cancel_requires_at_least_one_completed_requested_cycle():
    limits = AcceptanceLimits()
    flight = FlightAssessment(limits)
    for step in range(1, 71):
        flight.append(good_row(step, phase='hover' if step <= 60 else 'inspect', hover_position_error_m=.01,
                               hover_completed_event=step == 1, hover_inspect_completed_event=step == 61))
    case = {'name': 'hover_1', 'commands': [{'command': n} for n in
             ('hover', 'continue_inspection', 'hover', 'continue_inspection')]}
    schedule = {'schedule_complete': True, 'executed': [{'command': n} for n in
                ('hover', 'continue_inspection')], 'skipped': ['remaining_budget']}
    result = flight.finish(completed=True, scenario=case, schedule=schedule)
    assert result['constraints']['maneuvers'] > 0
    assert result['timings']['hover_cycle_seconds'] == pytest.approx(6.1)
    assert assess_demonstration(result, case, limits)['accepted']
    result['schedule']['executed'] = []
    assert 'missing_scenario_maneuver' in assess_demonstration(result, case, limits)['reasons']
    result['schedule']['executed'] = [{'command': 'hover'}]
    assert 'unfinished_cycle' in assess_demonstration(result, case, limits)['reasons']


@pytest.mark.parametrize('failure', ['episode_hard_cap', 'maneuver_timeout', None])
def test_actual_budget_collection_rejects_incomplete_schedule_even_after_one_good_cycle(failure):
    limits = AcceptanceLimits()
    flight = FlightAssessment(limits)
    for step in range(1, 71):
        flight.append(good_row(step, phase='hover' if step <= 60 else 'inspect', hover_position_error_m=.01,
                               hover_completed_event=step == 1, hover_inspect_completed_event=step == 61))
    case = {'name': 'hover_1', 'base_steps': 100, 'commands': [{'command': n} for n in
            ('hover', 'continue_inspection', 'hover', 'continue_inspection')]}
    schedule = {'schedule_complete': False, 'executed': [{'command': n} for n in
                ('hover', 'continue_inspection')], 'budget': {'failure_reason': failure}}
    result = flight.finish(completed=True, scenario=case, schedule=schedule)
    admission = assess_demonstration(result, case, limits)
    assert not admission['accepted']
    assert (failure or 'incomplete_budget_or_schedule') in admission['reasons']


def test_variable_length_low_coverage_shards_and_legacy_schema_load(tmp_path):
    writer = DemonstrationWriter(tmp_path / 'dataset', FreeFlyerConfig(), ScriptedControllerConfig(),
                                 admission_policy='safe_demonstrations')
    for episode, length in ((1, 2), (2, 5), (3, 3)):
        writer.begin_episode(episode, episode + 40)
        for step in range(length):
            writer.before_action(episode, episode + 40, step, policy_inputs(), torch.zeros(1, 6))
            writer.after_step(step + 1)
        writer.end_episode(completed=True, assessment={'feasible': False, 'demonstration': {
            'accepted': True, 'reasons': []}})
    writer.close(status='completed')
    manifest, episodes = load_demonstrations(tmp_path / 'dataset')
    assert [e['samples'] for e in episodes] == [2, 5, 3]
    invalid = deepcopy(manifest)
    invalid['admission_policy'] = 'anything_goes'
    write_json(tmp_path / 'dataset/manifest.json', invalid)
    with pytest.raises(ValueError, match='admission policy'):
        load_demonstrations(tmp_path / 'dataset')
    manifest['schema'] = 'jwst-bc-demonstrations-v1'
    manifest.pop('admission_policy')
    write_json(tmp_path / 'dataset/manifest.json', manifest)
    assert len(load_demonstrations(tmp_path / 'dataset')[1]) == 3


def test_nonfinite_teacher_action_stops_recording(tmp_path):
    writer = DemonstrationWriter(tmp_path / 'dataset', FreeFlyerConfig(), ScriptedControllerConfig())
    writer.begin_episode(1, 42)
    with pytest.raises(ValueError, match='finite normalized'):
        writer.before_action(1, 42, 0, policy_inputs(), torch.full((1, 6), float('nan')))
    writer.close(status='failed')
