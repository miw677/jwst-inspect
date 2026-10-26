"""Collection diversity, actual budgets and admission boundaries; all flight states are explicit fixtures."""
from copy import deepcopy

import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.evaluation.artifact_io import atomic_json
from autonomous.behavior_cloning.p2_collect_demonstrations import (
    collection_quotas, collection_round, demonstration_scenarios,
)
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, FlightAssessment
from autonomous.behavior_cloning.p2_collect_demonstrations import assess_demonstration
from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, SCENARIO_FAMILIES, validate_experiment
from tests.autonomous.behavior_cloning.fixtures import good_row, policy_inputs

TABLE = "cd" * 32   # a viewpoint table identity; collection plans only carry it


def test_collection_varies_counts_order_and_triggers_with_reproducible_seeds():
    for family in SCENARIO_FAMILIES:
        cases = demonstration_scenarios(501, family, 40, base_steps=12000, viewpoint_table=TABLE,
                                        mixed=10 if family == 'viewpoint' else 0)
        assert cases == demonstration_scenarios(501, family, 40, base_steps=12000, viewpoint_table=TABLE,
                                                mixed=10 if family == 'viewpoint' else 0)
        validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': {}, 'scenarios': cases})
        for index, case in enumerate(cases):
            names = [c['command'] for c in case['commands']]
            starts = [c for c in case['commands'] if c['command'] in ('hover', 'abort') and c['phase'] == 'inspect']
            hover = sum(c['command'] == 'hover' for c in starts)
            abort = sum(c['command'] == 'abort' for c in starts)
            assert (1 <= hover <= 2 and 1 <= abort <= 2) if family == 'maneuvers' else not starts or (
                family == 'viewpoint' and names[-2:] == ['hover', 'resume_total'])
            triggers = [c['trigger_step'] for c in case['commands'] if 'trigger_step' in c]
            assert triggers == sorted(set(triggers)) and all(0 < t < 12000 for t in triggers)
            assert case['base_steps'] == 12000 and 'episode_steps' not in case
            if family == 'viewpoint':
                goals = names.count('viewpoint')
                assert case['viewpoint_table'] == TABLE and names[-1] == 'resume_total'
                # The first ten cases are mixed into Total cruise (1-2 goals); the rest are pure (3-6 goals).
                assert (1 <= goals <= 2 and 'coverage_required' not in case if index < 10
                        else 3 <= goals <= 6 and case['coverage_required'] is False)
            else:
                assert 'viewpoint_table' not in case and 'coverage_required' not in case
        if family == 'maneuvers':
            assert {case['commands'][0]['command'] for case in cases} == {'hover', 'abort'}
            # One planned special per case, in turn: an early Continue first.
            assert any(c.get('interrupt') and c['command'] == 'continue_inspection' for c in cases[0]['commands'])
            assert any(c.get('interrupt') and c['command'] == 'abort' for c in cases[1]['commands'])
            assert any(c['command'] == 'return_to_inspect' and c['delay_steps'] >= 100 for c in cases[3]['commands'])
        if family == 'nominal':
            assert all(not c['commands'] for c in cases)


def test_collection_needs_no_historical_timing_and_rejects_invalid_budget():
    assert demonstration_scenarios(1, 'maneuvers', 1, base_steps=6000)
    for base in (0, -1, 99, 864001, True):
        with pytest.raises(ValueError, match='base budget'):
            demonstration_scenarios(1, 'maneuvers', 1, base_steps=base)
    with pytest.raises(ValueError, match='viewpoint table'):
        demonstration_scenarios(1, 'viewpoint', 1, base_steps=6000)
    with pytest.raises(ValueError, match='mixed'):
        demonstration_scenarios(1, 'maneuvers', 2, base_steps=6000, mixed=1)
    with pytest.raises(ValueError, match='collection family'):
        demonstration_scenarios(1, 'combined', 1, base_steps=6000)


def test_collection_quotas_weight_viewpoint_twice_and_plan_mixed_cases_first():
    quotas, mixed, recovery = collection_quotas(list(SCENARIO_FAMILIES), 128)
    assert quotas == {'nominal': 32, 'maneuvers': 32, 'viewpoint': 64} and mixed == 16
    assert all(sum(recovery[name].values()) == quotas[name] for name in quotas)
    with pytest.raises(ValueError, match='in steps of 4'):
        collection_quotas(list(SCENARIO_FAMILIES), 126)
    quotas, mixed, recovery = collection_quotas(['nominal', 'viewpoint'], 9)
    assert quotas == {'nominal': 3, 'viewpoint': 6} and mixed == 1
    missing = {name: dict(recovery[name]) for name in quotas}
    cases = collection_round(700, ['nominal', 'viewpoint'], missing, mixed, base_steps=6000, viewpoint_table=TABLE)
    assert [case['name'] for case in cases] == ['nominal_1', 'nominal_2', 'nominal_3'] + [
        f'viewpoint_{index}' for index in range(1, 7)]
    assert [case.get('coverage_required', True) for case in cases[3:]] == [True] + [False] * 5
    assert [case['recovery_perturbation']['enabled'] for case in cases] == [
        False, False, True, False, False, False, True, True, True]
    assert {case['recovery_perturbation']['seed'] - case['seed'] for case in cases} == {700000}
    # A later round plans only what is still missing.
    missing = {'nominal': {'clean': 0, 'perturbed': 1}, 'viewpoint': {'clean': 0, 'perturbed': 0}}
    later = collection_round(710, ['nominal', 'viewpoint'], missing, 0, base_steps=6000, viewpoint_table=TABLE)
    assert [(case['name'], case['recovery_perturbation']['enabled']) for case in later] == [('nominal_1', True)]


def test_mixed_and_pure_viewpoint_cases_each_get_about_half_of_the_perturbed_cases():
    names = list(SCENARIO_FAMILIES)
    quotas, mixed, recovery = collection_quotas(names, 128)
    cases = collection_round(700, names, {name: dict(recovery[name]) for name in names}, mixed, base_steps=6000,
                             viewpoint_table=TABLE)
    perturbed = {name: [case['recovery_perturbation']['enabled'] for case in cases
                        if case['name'].startswith(f'{name}_')] for name in names}
    # Family totals stay those of the quota split; the other families keep their clean-first order.
    assert {name: (len(modes), sum(modes)) for name, modes in perturbed.items()} == {
        name: (quotas[name], recovery[name]['perturbed']) for name in names}
    assert all(modes == sorted(modes) for name, modes in perturbed.items() if name != 'viewpoint')
    viewpoint = [case for case in cases if case['name'].startswith('viewpoint_')]
    assert mixed == 16 and [case.get('coverage_required', True) for case in viewpoint] == [True] * 16 + [False] * 48
    assert sum(perturbed['viewpoint'][:16]) == 8 and sum(perturbed['viewpoint'][16:]) == 24
    # A retry round splits what is missing the same way, rounding the mixed share down.
    missing = {name: {'clean': 0, 'perturbed': 0} for name in names}
    missing['viewpoint'] = {'clean': 1, 'perturbed': 3}
    retry = collection_round(710, names, missing, 2, base_steps=6000, viewpoint_table=TABLE)
    assert [(case.get('coverage_required', True), case['recovery_perturbation']['enabled']) for case in retry] == [
        (True, False), (True, True), (False, True), (False, True)]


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
    case = {'name': 'maneuvers_1', 'commands': [{'command': n} for n in
             ('hover', 'continue_inspection', 'hover', 'continue_inspection', 'abort', 'return_to_inspect')]}
    schedule = {'schedule_complete': True, 'executed': [{'command': n} for n in
                ('hover', 'continue_inspection', 'abort')], 'skipped': ['remaining_budget']}
    abort = {'abort_trigger_event': True, 'abort_requested': True, 'abort_completed_event': True}
    flight.append(good_row(71, phase='outer_orbit', **abort))
    result = flight.finish(completed=True, scenario=case, schedule=schedule)
    assert result['constraints']['maneuvers'] > 0
    assert result['timings']['hover_cycle_seconds'] == pytest.approx(6.1)
    assert assess_demonstration(result, case, limits)['accepted']
    assert assess_demonstration(result, case, limits)['completed_cycles'] == {
        'hover': 1, 'abort_return': 0, 'viewpoint': 0}
    result['schedule']['executed'] = [{'command': 'hover'}]
    assert 'missing_scenario_maneuver' in assess_demonstration(result, case, limits)['reasons']
    result['schedule']['executed'] = [{'command': n} for n in ('hover', 'hover', 'abort')]
    assert 'unfinished_maneuver' in assess_demonstration(result, case, limits)['reasons']


def test_planned_interrupts_are_admitted_but_safety_failures_are_not():
    """An early Continue or an Abort during an unsettled Hover is user-interrupted, not unfinished or unstable."""
    limits = AcceptanceLimits()
    case = {'name': 'maneuvers_1', 'base_steps': 12, 'commands': [
        {'command': 'hover'}, {'command': 'abort', 'interrupt': True}, {'command': 'return_to_inspect'}]}
    phases = ['inspect'] + ['hover'] * 3 + ['abort'] * 3 + ['outer_orbit'] * 2 + ['return'] * 2 + ['inspect']
    schedule = {'schedule_complete': True, 'executed': [{'command': n} for n in
                ('hover', 'abort', 'return_to_inspect')]}
    for violation in (None, 'keepout_violation'):
        flight = FlightAssessment(limits, scenario=case)
        for step, phase in enumerate(phases, 1):
            flight.append(good_row(step, phase=phase, hover_position_error_m=.5, hover_superseded_event=step == 5,
                                   abort_trigger_event=step == 5, abort_requested=5 <= step <= 7,
                                   abort_completed_event=step == 7, return_completed_event=step == 12,
                                   **({violation: step == 9} if violation else {})))
        result = flight.finish(completed=True, scenario=case, schedule=schedule)
        admission = assess_demonstration(result, case, limits)
        assert admission['accepted'] == (violation is None), admission['reasons']
        assert result['outcomes']['hover']['interrupted'] == 1
    # The same Hover without the planned interrupt record never settled: unfinished and unstable.
    flight = FlightAssessment(limits, scenario=case)
    for step, phase in enumerate(phases, 1):
        flight.append(good_row(step, phase=phase, hover_position_error_m=.5, abort_trigger_event=step == 5,
                               abort_requested=5 <= step <= 7, abort_completed_event=step == 7,
                               return_completed_event=step == 12))
    reasons = assess_demonstration(flight.finish(completed=True, scenario=case, schedule=schedule), case,
                                   limits)['reasons']
    assert {'unfinished_maneuver', 'unstable_hover'} <= set(reasons)


def test_viewpoint_collection_requires_an_issued_goal_and_rejects_a_timeout():
    limits = AcceptanceLimits()
    case = {'name': 'viewpoint_1', 'base_steps': 4, 'coverage_required': False, 'viewpoint_table': TABLE,
            'commands': [{'command': 'viewpoint'}, {'command': 'resume_total'}]}
    for timeout in (False, True):
        flight = FlightAssessment(limits, scenario=case)
        for step in range(1, 5):
            flight.append(good_row(step, unique_coverage_fraction=.1, viewpoint_active=step < 4,
                                   viewpoint_request_id=1, viewpoint_completed_event=step == 3 and not timeout,
                                   viewpoint_timeout_event=step == 3 and timeout))
        schedule = {'schedule_complete': not timeout,
                    'executed': [{'command': 'viewpoint', 'target': 4}, {'command': 'resume_total'}],
                    'budget': {'failure_reason': 'viewpoint_timeout' if timeout else None}}
        admission = assess_demonstration(flight.finish(completed=True, scenario=case, schedule=schedule), case,
                                         limits)
        assert admission['accepted'] != timeout
        assert admission['completed_cycles']['viewpoint'] == int(not timeout)
        if timeout:
            assert {'viewpoint_timeout', 'failed_maneuver'} <= set(admission['reasons'])
    schedule['executed'] = []
    assert 'missing_scenario_maneuver' in assess_demonstration(
        flight.finish(completed=True, scenario=case, schedule=schedule), case, limits)['reasons']


@pytest.mark.parametrize('failure', ['episode_hard_cap', 'maneuver_timeout', None])
def test_actual_budget_collection_rejects_incomplete_schedule_even_after_one_good_cycle(failure):
    limits = AcceptanceLimits()
    flight = FlightAssessment(limits)
    for step in range(1, 71):
        flight.append(good_row(step, phase='hover' if step <= 60 else 'inspect', hover_position_error_m=.01,
                               hover_completed_event=step == 1, hover_inspect_completed_event=step == 61))
    case = {'name': 'maneuvers_1', 'base_steps': 100, 'commands': [{'command': n} for n in
            ('hover', 'continue_inspection', 'hover', 'continue_inspection')]}
    schedule = {'schedule_complete': False, 'executed': [{'command': n} for n in
                ('hover', 'continue_inspection')], 'budget': {'failure_reason': failure}}
    result = flight.finish(completed=True, scenario=case, schedule=schedule)
    admission = assess_demonstration(result, case, limits)
    assert not admission['accepted']
    assert (failure or 'incomplete_budget_or_schedule') in admission['reasons']


def test_variable_length_low_coverage_shards_and_unknown_schema_rejection(tmp_path):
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
    atomic_json(tmp_path / 'dataset/manifest.json', invalid, nonfinite="error")
    with pytest.raises(ValueError, match='admission policy'):
        load_demonstrations(tmp_path / 'dataset')
    manifest['schema'] = 'jwst-bc-demonstrations-v0'
    atomic_json(tmp_path / 'dataset/manifest.json', manifest, nonfinite="error")
    with pytest.raises(ValueError, match='Unsupported demonstration schema'):
        load_demonstrations(tmp_path / 'dataset')


def test_nonfinite_teacher_action_stops_recording(tmp_path):
    writer = DemonstrationWriter(tmp_path / 'dataset', FreeFlyerConfig(), ScriptedControllerConfig())
    writer.begin_episode(1, 42)
    with pytest.raises(ValueError, match='finite normalized'):
        writer.before_action(1, 42, 0, policy_inputs(), torch.full((1, 6), float('nan')))
    writer.close(status='failed')
