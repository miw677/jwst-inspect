"""DAgger data isolation and real tiny numerical training; native flight calls are explicit test doubles."""
from pathlib import Path

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning import p4_dagger as dagger
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.behavior_cloning.p3_train import PreparedTrainingData, train_candidate, evaluate_final_test
from autonomous.behavior_cloning.workflow import WorkflowServices, artifact_reference, verify_reference
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.learning_requests import prepare_learning_request, validate_learning_settings
from autonomous.behavior_cloning.bc_model import INPUT_SIZE
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset, policy_inputs


def make_dagger_samples(path, seed=900):
    """Write failed BC rollouts with teacher targets; the learner's own commands never enter the dataset."""
    writer = DemonstrationWriter(path, FreeFlyerConfig(), ScriptedControllerConfig(), admission_policy='dagger_samples')
    writer.begin_episode(1, seed)
    for step in range(3):
        writer.before_action(1, seed, step, policy_inputs(), torch.full((1, 6), .2))
        writer.after_step(step + 1)
    writer.end_episode(completed=True, assessment={'feasible': False, 'reason': 'safety_termination'})
    writer.close(status='completed')


def test_failed_rollout_keeps_expert_targets_on_the_visited_inputs(tmp_path):
    make_dagger_samples(tmp_path / 'new')
    manifest, episodes = load_demonstrations(tmp_path / 'new')
    assert manifest['episodes'][0]['qualified'] is False
    assert manifest['episodes'][0]['teacher_intervention_steps'] == 0
    assert len(episodes) == 1
    np.testing.assert_allclose(episodes[0]['actions'], .2)
    assert episodes[0]['inputs'].shape == (3, INPUT_SIZE)


def test_aggregation_preserves_exact_heldout_rows_across_rounds(tmp_path):
    original = tmp_path / 'original'
    fixture_dataset(original, episodes=8)
    frozen = PreparedTrainingData(original, 17)
    heldout = {key: frozen.tensors(include_test=True)[key][0].clone() for key in ('validation', 'test')}
    source = original
    report = frozen.split_report
    for number in (1, 2):
        additions, aggregate = tmp_path / f'new_{number}', tmp_path / f'aggregate_{number}'
        make_dagger_samples(additions, seed=900 + number)
        dagger.aggregate_training_data(source, additions, aggregate, report)
        combined = PreparedTrainingData(aggregate, 17)
        for key in heldout:
            assert torch.equal(combined.tensors(include_test=True)[key][0], heldout[key])
            assert combined.split_report[key]['seeds'] == frozen.split_report[key]['seeds']
        assert 900 + number in combined.split_report['train']['seeds']
        source, report = aggregate, combined.split_report
    trained = train_candidate(source, tmp_path / 'model', epochs=1, patience=2, hidden_sizes=(8,),
                              device='cpu', seed=17, evaluate_test=False)
    assert trained['test'] is None and trained['training_source'] == 'dagger_aggregated_demonstrations'
    assert evaluate_final_test(source, tmp_path / 'model/policy.pt')['mse'] >= 0


def test_dagger_rejects_seeds_from_any_frozen_partition(tmp_path):
    fixture_dataset(tmp_path / 'original')
    frozen = PreparedTrainingData(tmp_path / 'original', 2)
    make_dagger_samples(tmp_path / 'new', seed=frozen.split_report['test']['seeds'][0])
    with pytest.raises(ValueError, match='overlap'):
        dagger.aggregate_training_data(tmp_path / 'original', tmp_path / 'new', tmp_path / 'bad', frozen.split_report)
    assert not (tmp_path / 'bad').exists()


def test_pipeline_defaults_and_explicit_dagger_request(tmp_path, monkeypatch):
    from interface import learning_requests
    monkeypatch.setattr(learning_requests, 'artifact_reference', lambda kind, path: {'kind': kind, 'path': path})
    monkeypatch.setattr(learning_requests, 'estimate_learning_time', lambda *args, **kwargs: {})
    default = prepare_learning_request({'stage': 'optimize', 'run_all': True})
    assert default['settings']['training_automl'] is True
    assert default['settings']['dagger_enabled'] is False
    assert default['stages'] == ['optimize', 'collect', 'train', 'validate']
    enabled = prepare_learning_request({'stage': 'optimize', 'run_all': True,
                                        'settings': {'dagger_enabled': True, 'training_automl': False}})
    assert enabled['stages'] == ['optimize', 'collect', 'train', 'dagger', 'validate']
    monkeypatch.setattr(learning_requests, 'plan_learning_episodes', lambda *args: {})
    monkeypatch.setattr(learning_requests, 'verify_reference', lambda reference: tmp_path)
    atomic_json(tmp_path / 'bc_run_config.json', learning_requests.learning_base_config('simple'))
    explicit = prepare_learning_request({'stage': 'dagger', 'inputs': {'model': 'fixture'}})
    assert explicit['stages'] == ['dagger']
    for name in ('training_automl', 'dagger_enabled'):
        with pytest.raises(ValueError, match='boolean'):
            validate_learning_settings({name: 1})


@pytest.mark.parametrize('interrupt_once, gate_failed', [(False, False), (True, False), (False, True)])
def test_two_dagger_rounds_use_one_model_keep_original_and_train_only_new_seeds(tmp_path, monkeypatch, interrupt_once,
                                                                                gate_failed):
    from autonomous.behavior_cloning.p1_automl_search import example_settings
    original, teacher, first_model = tmp_path / 'original', tmp_path / 'teacher', tmp_path / 'first_model'
    fixture_dataset(original, episodes=8)
    settings = example_settings(scene='simple')
    config = settings['base_config']
    manifest = read_json(original / 'manifest.json')
    manifest['provenance']['run_config'] = config
    atomic_json(original / 'manifest.json', manifest)
    teacher.mkdir()
    for name, value in {'settings.json': settings, 'teacher_run_config.json': config,
                        'teacher_experiment.json': {'parameters': {}}, 'acceptance_limits.json': settings['limits'],
                        'result.json': {'teacher_exported': True}}.items():
        atomic_json(teacher / name, value)
    teacher_ref, dataset_ref = artifact_reference('teacher', teacher), artifact_reference('dataset', original)
    original_report = train_candidate(original, first_model, epochs=1, hidden_sizes=(8,), seed=7,
                                      device='cpu', evaluate_test=False)
    atomic_json(first_model / 'learning_context.json', {'dataset': dataset_ref, 'teacher': teacher_ref})
    model_ref = artifact_reference('model', first_model)
    original_weights = (first_model / 'policy.pt').read_bytes()
    calls = []

    class Runner:
        def __init__(self, options, runtime_args):
            assert not any(value.startswith('--device') for value in runtime_args)
            self.args, self.options = list(runtime_args), options

        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            assert self.options['base_config']['controller'] == 'bc'
            assert '--bc-dagger-teacher-config' in self.args
            calls.append({'checkpoint': self.options['base_config']['checkpoint'], 'scenarios': scenarios})
            target = Path(self.args[self.args.index('--bc-dataset-dir') + 1])
            make_dagger_samples(target, seed=scenarios[0]['seed'])
            return {'feasible': False, 'episodes': [{'feasible': False}]}

    original_train = dagger.train_candidate
    interrupted = False
    def cpu_train(*args, **kwargs):
        nonlocal interrupted
        assert kwargs['epochs'] == 2
        assert kwargs['device'] == 'cuda:0'  # Only flights inherit CPU; actual correction training stays on GPU.
        if interrupt_once and not interrupted:
            interrupted = True
            raise InterruptedError('fixture interruption after committed aggregation')
        kwargs['device'] = 'cpu'
        report = original_train(*args, **kwargs)
        if gate_failed:
            report['feedback_sensitivity'] = {'status': 'failed', 'failures': ['attitude_axis1_0.3deg torque: fixture']}
        return report
    monkeypatch.setattr(dagger, 'train_candidate', cpu_train)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    options = validate_learning_settings({'scene': 'simple', 'epochs': 1,
        'dagger_rounds': 2, 'dagger_episodes': 4, 'dagger_epochs': 2})
    if gate_failed:
        # The round model is retrained, then refused: no result, and the next round never flies.
        with pytest.raises(RuntimeError, match='feedback-sensitivity gate'):
            dagger.run_dagger(model_ref, options, tmp_path / 'dagger', services=WorkflowServices(runner_factory=Runner))
        assert len(calls) == 1 and not (tmp_path / 'dagger/result.json').exists()
        return
    if interrupt_once:
        with pytest.raises(InterruptedError, match='committed aggregation'):
            dagger.run_dagger(model_ref, options, tmp_path / 'dagger', services=WorkflowServices(runner_factory=Runner))
        assert len(calls) == 1
        options['resume'] = True
    result = dagger.run_dagger(model_ref, options, tmp_path / 'dagger',
        services=WorkflowServices(runner_factory=Runner))
    final = verify_reference(result)
    assert final.name == 'round_model' and final.parent.name == 'round_02'
    assert len(calls) == 2 and 'round_01' in calls[1]['checkpoint']
    assert (first_model / 'policy.pt').read_bytes() == original_weights
    trained = read_json(final / 'training_report.json')
    for split in ('validation', 'test'):
        assert trained['splits'][split]['seeds'] == original_report['splits'][split]['seeds']
    assert trained['test'] is None
    context = read_json(final / 'learning_context.json')
    verify_reference(context['dataset'])
    assert read_json(tmp_path / 'dagger/result.json')['validation_status'] == 'not_run'
    assert read_json(tmp_path / 'dagger/dagger_progress.json')['state'] == 'completed'


def test_ordinary_training_uses_one_fixed_configuration_without_optuna(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_automl_search as training
    from autonomous.behavior_cloning.workflow import describe_learning_workload
    fixture_dataset(tmp_path / 'data')
    reference = artifact_reference('dataset', tmp_path / 'data')
    options = validate_learning_settings({'training_automl': False, 'training_space': {
        'hidden_width': {'value': 64}}, 'epochs': 1})
    task = {'settings': options, 'inputs': {'dataset': reference}}
    workload = describe_learning_workload(task, stage='train')
    assert workload['max_workers'] == workload['independent_units'] == 1
    assert workload['space']['hidden_width']['choices'] == [64]
    called = []
    def train(source, folder, **kwargs):
        called.append(kwargs)
        Path(folder).mkdir()
        return {}
    monkeypatch.setattr(training, 'train_candidate', train)
    monkeypatch.setattr(training, 'require_optuna', lambda: pytest.fail('ordinary training imported Optuna'))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    services = WorkflowServices(runner_factory=lambda *a, **k: pytest.fail('Native runner unused'),
                                artifact_reference=lambda kind, path: {'kind': kind, 'path': str(path)})
    result = training.run_training_search(reference, options, tmp_path / 'model', services=services)
    assert result['kind'] == 'model' and len(called) == 1
    assert called[0]['hidden_sizes'] == (64, 64) and 'history_steps' not in called[0]
    assert called[0]['evaluate_test'] is False
    assert not (tmp_path / 'model/automl_search.json').exists()


def test_ordinary_training_refuses_a_failed_feedback_gate(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_automl_search as training
    fixture_dataset(tmp_path / 'data')
    reference = artifact_reference('dataset', tmp_path / 'data')
    options = validate_learning_settings({'training_automl': False, 'epochs': 1})

    def train(source, folder, **kwargs):
        Path(folder).mkdir()
        return {'feedback_sensitivity': {'status': 'failed', 'failures': ['velocity_x_+0.01mps force: fixture']}}
    monkeypatch.setattr(training, 'train_candidate', train)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    services = WorkflowServices(runner_factory=lambda *a, **k: pytest.fail('Native runner unused'),
                                artifact_reference=lambda kind, path: pytest.fail('published a gated model'))
    with pytest.raises(RuntimeError, match='feedback-sensitivity gate'):
        training.run_training_search(reference, options, tmp_path / 'model', services=services)
    assert not (tmp_path / 'model/learning_context.json').exists()


def test_native_adapter_queries_selected_teacher_without_changing_executed_bc_action(tmp_path, monkeypatch):
    """Invoke the real adapter callbacks with an Isaac environment double, not a physical-flight claim."""
    import sys
    from dataclasses import asdict
    from types import SimpleNamespace
    from interface.isaac import isaac_learning
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.parameter_settings import build_scripted_config
    from interface.isaac import isaac_simulation_adapter as adapter
    from interface.isaac.isaac_policy import isaac_bc
    from launchers import run_autonomous
    from autonomous.behavior_cloning.p1_automl_search import example_settings

    config = example_settings(scene='simple')['base_config']
    teacher_config = tmp_path / 'teacher_run_config.json'
    atomic_json(teacher_config, config)
    plan = {'schema': 'jwst-flight-experiment-v1', 'parameters': {'orbit_speed_mps': .2},
            'scenarios': [{'name': 'nominal_1', 'seed': 20, 'commands': []}]}
    atomic_json(tmp_path / 'teacher_experiment.json', plan)
    mission = FreeFlyerConfig()
    expected_teacher = ScriptedFlightController(mission,
        build_scripted_config(mission, ScriptedControllerConfig(**config['scripted']), plan))
    expected = expected_teacher.act(**policy_inputs())
    args = run_autonomous.build_parser().parse_args(['--controller', 'bc', '--checkpoint', 'fixture',
        '--bc-dataset-dir', str(tmp_path / 'data'), '--bc-dagger-teacher-config', str(teacher_config)])
    args.run_id, args.out_dir, args.backend = 'fixture', str(tmp_path / 'metrics'), 'test'
    args.experiment_plan = None
    cfg = SimpleNamespace(mission=mission, sim=SimpleNamespace(render_interval=5))
    environment = SimpleNamespace(mission_cfg=mission, step_dt=.1, device='cpu',
                                  get_scene_metadata=lambda: {}, close=lambda: None)
    monkeypatch.setitem(sys.modules, 'interface.isaac.isaac_physx_bridge',
                        SimpleNamespace(IsaacInspectionEnv=lambda **kwargs: environment,
                                        build_environment_config=lambda *args: cfg))
    monkeypatch.setattr(adapter, 'select_overview_camera', lambda *args: None)
    monkeypatch.setattr(adapter, '_create_solar_scene', lambda *args: None)
    monkeypatch.setattr(adapter, '_create_group2_capture', lambda *args: None)
    monkeypatch.setattr(isaac_bc, 'create_controller', lambda *args: (object(), {}))
    class Assessment:
        def __init__(self, *args, **kwargs): pass
        def append(self, row): pass
        def finish(self, **kwargs): return {'feasible': False}
    monkeypatch.setattr(isaac_learning, 'FlightAssessment', Assessment)
    monkeypatch.setattr(isaac_learning, 'aggregate_assessments', lambda values: {'feasible': False})
    def fly(args, environment, controller, recorder, **hooks):
        assert hooks['action_transform'] is None and hooks['manual_controller'] is None
        assert hooks['on_episode_start'](1, 20)
        for step in range(2):
            action = torch.full((1, 6), -.4)
            hooks['on_action'](1, 20, step, policy_inputs(), action)
            assert torch.equal(action, torch.full((1, 6), -.4))
            hooks['on_step_end'](step + 1, action, {})
        hooks['on_episode_end'](True)
        return recorder.finish(state='completed')
    monkeypatch.setattr(adapter, 'run_inspection', fly)
    adapter.run_isaac_simulation(args, run_config={**config, 'controller': 'bc'})
    manifest, episodes = load_demonstrations(tmp_path / 'data')
    assert manifest['teacher']['parameters'] == asdict(expected_teacher.policy_cfg)
    np.testing.assert_allclose(episodes[0]['actions'][0], expected[0].numpy())
    assert episodes[0]['inputs'].shape == (2, INPUT_SIZE)


def test_dagger_validation_compares_original_and_corrected_models_and_preserves_seed_ledger(tmp_path):
    """Test paired evaluation wiring using explicit flight doubles; no physical pass is inferred."""
    from copy import deepcopy
    from autonomous.behavior_cloning.p1_automl_search import example_settings
    from autonomous.behavior_cloning.p5_validate_flight import validate_model
    from tests.autonomous.behavior_cloning.fixtures import measured_times

    settings = example_settings(scene='simple')
    teacher = tmp_path / 'teacher'
    teacher.mkdir()
    for name, value in {'settings.json': settings, 'teacher_run_config.json': settings['base_config'],
                        'teacher_experiment.json': {'parameters': {}}, 'acceptance_limits.json': settings['limits'],
                        'result.json': {'teacher_exported': True}}.items():
        atomic_json(teacher / name, value)
    teacher_ref = artifact_reference('teacher', teacher)
    original, corrected = tmp_path / 'original', tmp_path / 'corrected'
    for model in (original, corrected):
        model.mkdir()
        config = deepcopy(settings['base_config'])
        config.update(controller='bc', checkpoint=str(model / 'policy.pt'))
        report = {'teacher': {'parameters': config['scripted']}, 'mission_contract': config['mission'],
                  'splits': {'train': {'seeds': [100]}, 'validation': {'seeds': [101]}, 'test': {'seeds': [102]}}}
        atomic_json(model / 'bc_run_config.json', config)
        atomic_json(model / 'training_report.json', report)
        (model / 'policy.pt').write_bytes(b'fixture: the explicit flight double does not load weights')
    original_ref = artifact_reference('model', original)
    atomic_json(corrected / 'learning_context.json', {'teacher': teacher_ref,
                'dagger': {'original_model': original_ref}})
    calls = []

    class Runner:
        def __init__(self, settings, **kwargs):
            assert not any(value.startswith('--device') for value in kwargs.get('runtime_args', ()))
            self.config = settings['base_config']

        def run(self, directory, overrides, scenarios):
            calls.append((self.config['controller'], self.config.get('checkpoint'), deepcopy(scenarios)))
            metrics = directory / 'metrics'
            metrics.mkdir(parents=True)
            atomic_json(metrics / 'flight_assessment.json', {'episodes': [{'feasible': True}] * len(scenarios)})
            (metrics / 'telemetry.csv').write_text(
                'episode_id,step,speed_mps,standoff_error_m,camera_pointing_error_deg\n1,1,0.5,0.1,1.2\n')
            return measured_times(scenarios)

    services = WorkflowServices(runner_factory=Runner)
    options = validate_learning_settings({'scene': 'simple'})
    result = validate_model(artifact_reference('model', corrected), teacher_ref, options,
                            tmp_path / 'validation', services=services)
    assert [call[0] for call in calls] == ['scripted', 'bc', 'bc']
    assert calls[0][2] == calls[1][2] == calls[2][2]
    assert calls[2][1] == str(original / 'policy.pt')
    assert result['dagger_comparison']['before']['feasible'] is True
    assert result['dagger_comparison']['after'] == result['flight_comparison']
    assert set(result['curves']) == {'teacher', 'bc', 'original_bc'}
    used = {case['seed'] for case in result['scenarios']}
    context = read_json(verify_reference(result['model']) / 'learning_context.json')
    assert used <= set(context['excluded_seeds'])
    assert 'excluded_seeds' not in read_json(corrected / 'learning_context.json')
    repeated = validate_model(result['model'], teacher_ref, options, tmp_path / 'revalidation', services=services)
    repeated_seeds = {case['seed'] for case in repeated['scenarios']}
    assert not used & repeated_seeds
    assert used | repeated_seeds <= set(read_json(verify_reference(repeated['model']) /
                                               'learning_context.json')['excluded_seeds'])
