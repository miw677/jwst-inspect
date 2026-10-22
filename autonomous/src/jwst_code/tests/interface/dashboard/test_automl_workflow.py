"""Search profiles, quota collection and final-test isolation with explicit native-flight doubles."""
from pathlib import Path

import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.behavior_cloning.p3_automl_search import candidate_hashes
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.environment.parameter_settings import build_scripted_config, experiment_mission
from autonomous.evaluation.artifact_io import atomic_json
from autonomous.environment.parameter_settings import control_space
from autonomous.behavior_cloning.automl_settings import training_space
from autonomous.behavior_cloning.workflow import artifact_reference
from interface.learning_results import training_summary
from interface.learning_requests import validate_learning_settings
from autonomous.evaluation.artifact_io import read_json
from autonomous.behavior_cloning import workflow as worker
from interface.isaac import native_flight_runner
from autonomous.behavior_cloning import p1_automl_search as p1, p2_collect_demonstrations as p2
from autonomous.behavior_cloning import p3_train as p3, p5_validate_flight as p4
from autonomous.behavior_cloning.flight_cases import selected_scenarios
from autonomous.behavior_cloning.p1_automl_search import example_settings
from tests.autonomous.behavior_cloning.fixtures import policy_inputs



def services():
    """Bind the current native/reference doubles to the same explicit workflow service interface."""
    return worker.WorkflowServices(runner_factory=native_flight_runner.NativeFlightRunner,
                                   artifact_reference=worker.artifact_reference, verify_reference=worker.verify_reference)


def test_speed_search_bounds_follow_custom_study_ceilings():
    from autonomous.behavior_cloning.p1_automl_search import validate_settings

    settings = example_settings(scene='simple')
    settings['base_config']['mission'].update(velocity_limit_mps=.6, angular_velocity_limit_radps=687 * torch.pi / 18000)
    settings['base_config']['scripted']['abort_speed_mps'] = .6
    space = p1.teacher_control_space(settings['base_config'])
    assert space['velocity_limit_mps']['high'] == space['velocity_limit_mps']['maximum'] == .6
    assert space['angular_velocity_limit_radps']['high'] == space['angular_velocity_limit_radps']['maximum'] <= .12
    assert space['angular_velocity_limit_radps']['high'] / space['angular_velocity_limit_radps']['step'] == pytest.approx(687)
    assert space['coverage_half_angle_deg']['step'] == 1
    settings['bounds'] = {name: [item['low'], item['high']] for name, item in space.items()}
    validate_settings(settings)
    settings['bounds']['velocity_limit_mps'][1] = .7
    with pytest.raises(ValueError, match='Invalid bounds for velocity_limit_mps'):
        validate_settings(settings)


def teacher_fixture(folder, scene='simple'):
    """Export a deliberately qualified metadata fixture; no actual flight is claimed.

    Simple flies nominal and maneuvers; the JWST scene (group1) also flies viewpoint goals from its table.
    """
    folder.mkdir()
    settings = example_settings(scene=scene)
    files = {'settings.json': settings, 'teacher_run_config.json': settings['base_config'],
             'teacher_experiment.json': {'parameters': {}}, 'acceptance_limits.json': settings['limits'],
             'result.json': {'teacher_exported': True, 'validation': {
                 'parameters': {}, 'candidate': {'feasible': True, 'episodes': [
                     {'feasible': True, 'timings': {'hover_cycle_seconds': 50, 'abort_return_seconds': 200}},
                 ]}}}}
    for name, value in files.items():
        atomic_json(folder / name, value)
    return artifact_reference('teacher', folder)


def test_search_starting_values_reach_controller_and_cruise_contract():
    raw = {'scene': 'simple', 'gpu_slices': 16, 'parameter_space': {
        'orbit_speed_mps': {'value': .25, 'low': .1, 'high': .4},
        'max_thrust_n': {'value': .75, 'low': .5, 'high': 1},
        'nbv_travel_weight': {'value': 0, 'low': 0, 'high': .1},
        'coverage_half_angle_deg': {'value': 37, 'low': 25, 'high': 55},
    }}
    options = validate_learning_settings(raw)
    raw['parameter_space']['orbit_speed_mps']['value'] = .7
    settings = p1.optimization_settings(options)
    plan = {'parameters': settings['initial_parameters']}
    mission = experiment_mission(FreeFlyerConfig(), plan)
    controller = build_scripted_config(mission, ScriptedControllerConfig(), plan)
    assert mission.max_thrust_n == .75 and mission.nbv_travel_weight == 0
    assert mission.coverage_half_angle_deg == 37
    assert settings['bounds']['coverage_half_angle_deg'] == [25, 55]
    assert settings['limits']['coverage_reference_half_angle_deg'] == 40
    assert controller.orbit_speed_mps == mission.maneuver_cruise_speed_mps == .25
    assert set(settings['bounds']) == set(settings['initial_parameters'])
    with pytest.raises(ValueError):
        control_space(settings['base_config'], {'mass_kg': {'low': 1, 'high': 100}})
    with pytest.raises(ValueError):
        training_space({'hidden_layers': {'choices': []}})
    with pytest.raises(ValueError):
        training_space({'hidden_layers': {'choices': [2]}})


@pytest.mark.parametrize('workers', [1, 2])
def test_collection_retries_only_missing_qualified_scenario_quota(tmp_path, monkeypatch, workers):
    monkeypatch.setenv('JWST_GPU_WORKERS', str(workers))
    teacher = teacher_fixture(tmp_path / 'teacher', scene='group1')
    calls = []
    rejected = []

    class Runner:
        def __init__(self, settings, runtime_args):
            self.settings = settings
            assert not any(value.startswith('--device') for value in runtime_args)
            self.dataset = runtime_args[runtime_args.index('--bc-dataset-dir') + 1]

        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            calls.append(scenarios)
            assert max(s['base_steps'] for s in scenarios) == self.settings['base_config']['episode_length_steps']
            if workers == 1:
                assert len({s['base_steps'] for s in scenarios}) == 1
            writer = DemonstrationWriter(self.dataset, FreeFlyerConfig(), ScriptedControllerConfig(),
                                         provenance={'run_config': self.settings['base_config']},
                                         admission_policy='safe_demonstrations')
            for index, scenario in enumerate(scenarios, 1):
                writer.begin_episode(index, scenario['seed'])
                writer.before_action(index, scenario['seed'], 0, policy_inputs(), torch.zeros(1, 6))
                writer.after_step(1)
                accepted = not scenario['name'].startswith('viewpoint') or bool(rejected)
                if not accepted:
                    rejected.append(scenario)
                writer.end_episode(completed=True, assessment={'feasible': False, 'demonstration': {
                    'accepted': accepted, 'reasons': [] if accepted else ['failed_maneuver']}})
            writer.close(status='completed')

    monkeypatch.setattr(native_flight_runner, 'NativeFlightRunner', Runner)
    ref = p2.collect_demonstrations(teacher, validate_learning_settings({'episodes': 4}), tmp_path / 'collect', services=services())
    manifest, qualified = load_demonstrations(ref['path'])
    assert calls[-1][0]['name'].startswith('viewpoint') and len(calls[-1]) == 1
    assert {call[0]['base_steps'] for call in calls} == {12000}
    assert len(manifest['episodes']) == 5 and len(qualified) == 4
    assert len({e['seed'] for e in manifest['episodes']}) == 5
    assert all(entry['episode_steps'] == entry['samples'] and entry['base_steps'] == 12000
               for entry in manifest['episodes'])
    if workers > 1:
        assert len(calls[0]) == 4 and len(calls) == 2
    assert {e['scenario_family'] for e in qualified} == {'nominal', 'maneuvers', 'viewpoint'}
    progress = read_json(tmp_path / 'collect/collection_progress.json')
    # Four flights follow the 1:1:2 collection weights; viewpoint needed one replacement.
    assert progress['state'] == 'completed' and progress['qualified'] == {'nominal': 1, 'maneuvers': 1, 'viewpoint': 2}


def test_collection_without_historical_timings_does_not_launch_calibration(tmp_path, monkeypatch):
    teacher = teacher_fixture(tmp_path / 'teacher')
    atomic_json(Path(teacher['path']) / 'result.json', {'teacher_exported': True})
    teacher = artifact_reference('teacher', teacher['path'])
    calls = []

    class Runner:
        def __init__(self, settings, runtime_args):
            assert '--bc-dataset-dir' in runtime_args  # The first run is already real collection.
            self.args = runtime_args

        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            calls.append(scenarios)
            target = self.args[self.args.index('--bc-dataset-dir') + 1]
            writer = DemonstrationWriter(target, FreeFlyerConfig(), ScriptedControllerConfig(),
                                         admission_policy='safe_demonstrations')
            for index, case in enumerate(scenarios, 1):
                writer.begin_episode(index, case['seed'])
                writer.before_action(index, case['seed'], 0, policy_inputs(), torch.zeros(1, 6))
                writer.after_step(1)
                writer.end_episode(completed=True, assessment={'feasible': False, 'demonstration': {
                    'accepted': True, 'reasons': []}})
            writer.close(status='completed')

    monkeypatch.setattr(native_flight_runner, 'NativeFlightRunner', Runner)
    ref = p2.collect_demonstrations(teacher, validate_learning_settings({'episodes': 4}), tmp_path / 'collect', services=services())
    assert len(calls) == 1 and len(load_demonstrations(ref['path'])[1]) == 4
    assert not (tmp_path / 'collect/calibration').exists()
    assert read_json(tmp_path / 'collect/collection_budget.json')['mode'] == 'actual_maneuver_time'


def test_recording_fault_stops_without_scenario_retry(tmp_path, monkeypatch):
    teacher = teacher_fixture(tmp_path / 'teacher')
    calls = []
    class Runner:
        def __init__(self, settings, runtime_args):
            pass

        def run(self, directory, parameters, scenarios):
            calls.append(scenarios)
            raise RuntimeError('fixture missing telemetry')
    monkeypatch.setattr(native_flight_runner, 'NativeFlightRunner', Runner)
    with pytest.raises(RuntimeError, match='missing telemetry'):
        p2.collect_demonstrations(teacher, validate_learning_settings({'episodes': 4}), tmp_path / 'collect', services=services())
    assert len(calls) == 1


def shortlisted_model(tmp_path, candidates):
    """A trained model with a completed search shortlist of ``candidates`` models whose policy.pt holds its index.

    Returns (teacher reference, model directory); no weights are loaded and no flight is claimed.
    """
    teacher = teacher_fixture(tmp_path / 'teacher')
    dataset = tmp_path / 'data'
    dataset.mkdir()
    atomic_json(dataset / 'manifest.json', {'schema': 'jwst-bc-demonstrations-v1', 'status': 'completed',
                                           'episodes': [{'qualified': True, 'completed': True}] * 3})
    root = tmp_path / 'models'
    root.mkdir()

    def model_files(directory, index):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'policy.pt').write_bytes(str(index).encode())
        atomic_json(directory / 'bc_run_config.json', {'controller': 'bc'})
        atomic_json(directory / 'training_report.json', {'test': None, 'hidden_sizes': [32 * (index + 1)] * 2,
                    'learning_rate': .0003, 'batch_size': 256,
                    'weight_decay': .0001, 'best_validation_mse': .1 + index * .1, 'best_epoch': 5})

    model_files(root, 0)
    entries = []
    for index in range(candidates):
        directory = root / 'candidates' / str(index)
        model_files(directory, index)
        entries.append({'index': index, 'directory': str(directory), 'validation_mse': .1 + index * .1,
                        'parameters': {name: item['value'] for name, item in training_space().items()}
                                      | {'hidden_width': 32 * (index + 1)}, 'best_epoch': 5,
                        'artifact_sha256': candidate_hashes(directory)})
    atomic_json(root / 'automl_search.json', {'state': 'completed', 'shortlist': entries,
                                           'settings': {'space': training_space()}})
    atomic_json(root / 'learning_context.json', {'teacher': teacher,
                                                'dataset': artifact_reference('dataset', dataset)})
    return teacher, root


@pytest.mark.parametrize('interrupt_final_test', [False, True])
@pytest.mark.parametrize('flight_backend', ['process', 'gpu_batch'])
def test_candidate_selection_never_reads_final_tests_until_winner_fixed(
        tmp_path, monkeypatch, interrupt_final_test, flight_backend):
    teacher, root = shortlisted_model(tmp_path, 2)
    original_hashes = candidate_hashes(root)
    calls = []

    def assess(reference, teacher_ref, options, folder, *, services, seed_offset=500000):
        assert options['flight_backend'] == flight_backend
        index = int((Path(reference['path']) / 'policy.pt').read_text())
        calls.append((index, seed_offset))
        return {'qualified': True, 'flight_backend': flight_backend, 'aggregate': {'bc': {'objective': 1000 - index}},
                'flight_comparison': {'evaluation_value': 1 - index * .1, 'objective': -1 + index * .1,
                                      'quality_tiebreak': 0, 'effort_tiebreak': 0},
                'scenarios': [{'seed': seed_offset}], 'reports': {}, 'curves': {},
                'capabilities': {'nominal': True, 'hover': None, 'abort_return': None, 'viewpoint': None}}

    interrupted = False
    def final_test(data, checkpoint, **kwargs):
        nonlocal interrupted
        selected = read_json(tmp_path / 'validate/candidate_selection.json')
        assert selected['state'] == 'selected' and selected['selected'] == 1
        assert calls == [(0, 400000), (1, 400000)]
        if interrupt_final_test and not interrupted:
            interrupted = True
            raise InterruptedError('fixture failure after winner frozen')
        return {'mse': .9}

    monkeypatch.setattr(p4, 'assess_model', assess)
    monkeypatch.setattr('autonomous.behavior_cloning.p3_train.evaluate_final_test', final_test)
    # Parameter batches need the GPU batch backend; a process check searches one set at a time.
    options = validate_learning_settings({'flight_backend': flight_backend,
                                          'search_batch_size': 1 if flight_backend == 'process' else 8})
    if interrupt_final_test:
        with pytest.raises(InterruptedError, match='winner frozen'):
            p4.validate_model(artifact_reference('model', root), teacher,
                              options, tmp_path / 'validate', services=services())
        options['resume'] = True
        selected_policy = tmp_path / 'validate/candidate_0001/policy.pt'
        original_policy = selected_policy.read_bytes()
        selected_policy.write_bytes(b'changed after selection')
        with pytest.raises(ValueError, match='Committed BC artifact changed'):
            p4.validate_model(artifact_reference('model', root), teacher,
                              options, tmp_path / 'validate', services=services())
        selected_policy.write_bytes(original_policy)
    comparison = p4.validate_model(artifact_reference('model', root), teacher,
                                       options, tmp_path / 'validate', services=services())
    assert comparison['qualified'] and calls[-1] == (1, 500000)
    assert candidate_hashes(root) == original_hashes
    assert comparison['candidate_selection']['selected'] == 1
    assert read_json(tmp_path / 'validate/model/training_report.json')['test']['mse'] == .9
    saved = training_summary(tmp_path / 'validate/model')
    assert saved['trial'] == 1 and saved['status'] == 'flight_validated'
    assert {row['name']: row for row in saved['rows']}['hidden_width']['selected'] == 64
    assert {row['name']: row for row in saved['rows']}['weight_decay']['choices'] == [0, .0001, .001]


def test_selection_needs_total_inspection_and_prefers_the_most_verified_candidate(tmp_path, monkeypatch):
    """Development selection publishes on Total inspection alone; more passed capabilities outrank the flight score."""
    teacher, root = shortlisted_model(tmp_path, 4)
    # Candidate 0 scores best but failed Total inspection; 2 and 3 passed the most, and 2 scores better than 3.
    verdicts = [{'nominal': False, 'hover': True, 'abort_return': True, 'viewpoint': True},
                {'nominal': True, 'hover': True, 'abort_return': False, 'viewpoint': False},
                {'nominal': True, 'hover': True, 'abort_return': True, 'viewpoint': False},
                {'nominal': True, 'hover': True, 'abort_return': True, 'viewpoint': False}]

    def assess(reference, teacher_ref, options, folder, *, services, seed_offset=500000):
        index = int((Path(reference['path']) / 'policy.pt').read_text())
        return {'qualified': verdicts[index]['nominal'], 'flight_backend': 'gpu_batch',
                'capabilities': dict(verdicts[index]),
                'flight_comparison': {'evaluation_value': 1 + index * .1, 'objective': -1 - index * .1,
                                      'quality_tiebreak': 0, 'effort_tiebreak': 0, 'feasible': False},
                'scenarios': [{'seed': seed_offset + index}], 'reports': {}, 'curves': {}}

    monkeypatch.setattr(p4, 'assess_model', assess)
    monkeypatch.setattr('autonomous.behavior_cloning.p3_train.evaluate_final_test', lambda *args, **kwargs: {'mse': .5})
    options = validate_learning_settings({})
    comparison = p4.validate_model(artifact_reference('model', root), teacher, options, tmp_path / 'validate',
                                   services=services())
    selection = comparison['candidate_selection']
    assert selection['selected'] == 2
    assert [item['qualified'] for item in selection['candidates']] == [False, True, True, True]
    assert selection['candidates'][1]['capabilities']['viewpoint'] is False     # recorded as a label, still eligible
    report = read_json(tmp_path / 'validate/model/training_report.json')
    assert report['training_final_qualified'] is True and report['capabilities'] == verdicts[2]
    for verdict in verdicts:
        verdict['nominal'] = False
    with pytest.raises(ValueError, match='No BC candidate passed the development Total inspection check'):
        p4.validate_model(artifact_reference('model', root), teacher, options, tmp_path / 'rejected',
                          services=services())
    assert read_json(tmp_path / 'rejected/candidate_selection.json')['state'] == 'rejected'


def test_extended_demonstrations_train_and_validate_with_paired_teacher_budget(tmp_path):
    """Exercise real collection/training/assessment orchestration; measured flights are explicit doubles."""
    from interface.run_config import mission_config
    from tests.autonomous.behavior_cloning.fixtures import measured_times

    teacher_ref = teacher_fixture(tmp_path / 'teacher')
    teacher = Path(teacher_ref['path'])
    settings = read_json(teacher / 'settings.json')
    for key in ('scenarios', 'validation_scenarios'):
        settings[key] = [case for case in settings[key] if case['name'].startswith('maneuvers_')]
    atomic_json(teacher / 'settings.json', settings)
    teacher_ref = artifact_reference('teacher', teacher)
    config = settings['base_config']
    mission = mission_config(FreeFlyerConfig(), config)
    assessed = []

    class Runner:
        def __init__(self, run_settings, runtime_args):
            self.settings = run_settings
            self.dataset = (runtime_args[runtime_args.index('--bc-dataset-dir') + 1]
                            if '--bc-dataset-dir' in runtime_args else None)

        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            if self.dataset is None:
                assessed.append((self.settings['base_config'], scenarios))
                result = measured_times(scenarios)
                metrics = directory / 'metrics'
                metrics.mkdir()
                atomic_json(metrics / 'flight_assessment.json', {'episodes': result['episodes']})
                (metrics / 'telemetry.csv').write_text(
                    'episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n1,1,.1,.1,.5\n',
                    encoding='utf-8')
                return result
            writer = DemonstrationWriter(self.dataset, mission, ScriptedControllerConfig(**config['scripted']),
                                         provenance={'run_config': self.settings['base_config']},
                                         admission_policy='safe_demonstrations')
            for index, case in enumerate(scenarios, 1):
                writer.begin_episode(index, case['seed'])
                writer.before_action(index, case['seed'], 0, policy_inputs(), torch.zeros(1, 6))
                writer.after_step(1)
                writer.end_episode(completed=True, assessment={'feasible': False, 'demonstration': {
                    'accepted': True, 'reasons': []}})
            writer.close(status='completed')

    options = validate_learning_settings({'episodes': 4})
    bound_services = worker.WorkflowServices(runner_factory=Runner)
    dataset = p2.collect_demonstrations(teacher_ref, options, tmp_path / 'collect', services=bound_services)
    model = tmp_path / 'model'
    p3.train_candidate(dataset['path'], model, epochs=1, device='cpu', hidden_sizes=(32,))
    atomic_json(model / 'learning_context.json', read_json(Path(dataset['path']) / 'learning_context.json'))
    playback = read_json(model / 'bc_run_config.json')
    assert playback['episode_length_steps'] == config['episode_length_steps']
    # Previously collected models may have saved a larger total limit; assessment still pairs base budgets.
    playback['episode_length_steps'] += 2000
    atomic_json(model / 'bc_run_config.json', playback)
    comparison = p4.assess_model(artifact_reference('model', model), teacher_ref, options,
                                 tmp_path / 'assessment', services=bound_services)
    assert comparison['flight_comparison']['feasible'] and comparison['flight_comparison']['evaluation_value'] == 1
    # Publication rests on Total inspection; a teacher that never flew the nominal family cannot pass it.
    assert comparison['capabilities']['nominal'] is None and comparison['qualified'] is False
    assert [entry[0]['episode_length_steps'] for entry in assessed] == [12000, 12000]
    assert assessed[0][1] == assessed[1][1]
    assert all(case['base_steps'] == 12000 for case in assessed[0][1])
    assert comparison['episode_budget']['mode'] == 'actual_maneuver_time'
    assert comparison['episode_budget']['model_saved_steps'] == playback['episode_length_steps']
    # Only duration is reconciled: physical mismatches must still fail before a runner starts.
    playback['mission']['max_thrust_n'] += .05
    atomic_json(model / 'bc_run_config.json', playback)
    with pytest.raises(ValueError, match='playback differ in mission'):
        p4.assess_model(artifact_reference('model', model), teacher_ref, options,
                        tmp_path / 'rejected', services=bound_services)
    assert len(assessed) == 2


def test_legacy_teacher_remains_readable_and_collects_without_rewriting_saved_speed(tmp_path):
    from interface.learning_results import optimization_summary
    from interface.learning_requests import prepare_learning_request

    folder = tmp_path / "old_teacher"
    teacher_fixture(folder)
    config = read_json(folder / "teacher_run_config.json")
    config["schema"] = "jwst-run-config-v7"
    config["scripted"]["orbit_speed_mps"] = .45
    settings = read_json(folder / "settings.json")
    settings.update(schema="jwst-scripted-tuning-v7", base_config=config)
    atomic_json(folder / "teacher_run_config.json", config)
    atomic_json(folder / "settings.json", settings)
    reference = artifact_reference("teacher", folder)
    before = {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}
    rows = {row["name"]: row for row in optimization_summary(folder, teacher=True)["rows"]}
    assert rows["orbit_speed_mps"]["selected"] == .45
    destination = tmp_path / "new_collection"
    prepare_learning_request({"stage": "collect", "inputs": {"teacher": str(folder)}})
    calls = []

    class Runner:
        def __init__(self, run_settings, runtime_args):
            self.config = run_settings["base_config"]
            assert self.config["schema"] == "jwst-run-config-v7"
            assert self.config["scripted"]["orbit_speed_mps"] == .45
            self.dataset = runtime_args[runtime_args.index("--bc-dataset-dir") + 1]

        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            calls.append(scenarios)
            assert parameters.get("orbit_speed_mps", self.config["scripted"]["orbit_speed_mps"]) == .45
            writer = DemonstrationWriter(self.dataset, FreeFlyerConfig(), ScriptedControllerConfig(orbit_speed_mps=.45),
                                         provenance={"run_config": self.config}, admission_policy="safe_demonstrations")
            for index, scenario in enumerate(scenarios, 1):
                writer.begin_episode(index, scenario["seed"])
                writer.before_action(index, scenario["seed"], 0, policy_inputs(), torch.zeros(1, 6))
                writer.after_step(1)
                writer.end_episode(completed=True, assessment={"feasible": False, "demonstration": {
                    "accepted": True, "reasons": []}})
            writer.close(status="completed")

    result = p2.collect_demonstrations(reference, validate_learning_settings({"episodes": 4}), destination,
                                       services=worker.WorkflowServices(runner_factory=Runner))
    assert calls and len(load_demonstrations(result["path"])[1]) == 4
    assert before == {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}
