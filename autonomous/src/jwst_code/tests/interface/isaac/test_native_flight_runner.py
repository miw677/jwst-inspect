"""BC flight handoffs share managed paths without changing teacher execution or sampling plans."""
from pathlib import Path

import pytest

from autonomous.behavior_cloning.p1_automl_search import example_settings
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.isaac.native_flight_runner import NativeFlightRunner
from interface.task_storage import TaskStorage
from tests.autonomous.behavior_cloning.fixtures import exported_teacher, full_budget_cases, saved_bc_model


def test_native_runtime_probe_uses_selected_interpreter_once_without_gpu():
    from types import SimpleNamespace
    import json

    calls = []
    identity = {'executable': '/selected/native/python', 'runtime': {'python': '3.12', 'packages': {'torch': '2.7'}}}

    def execute(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=json.dumps(identity))

    runner = NativeFlightRunner({}, python='/selected/native/python', execute=execute)
    assert runner.native_runtime_identity() == identity
    assert runner.native_runtime_identity() == identity
    assert len(calls) == 1
    command, options = calls[0]
    assert command[:3] == ['/selected/native/python', '-B', '-c']
    assert 'import torch' not in command[3] and 'import isaac' not in command[3]
    assert options['timeout'] == 30 and options['capture_output']


def test_learning_pre_action_observes_workflow_stop_without_affecting_ordinary_flights(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.isaac.isaac_learning import FlightLearningHooks

    stop = tmp_path / 'stop.json'
    atomic_json(stop, {'stop_requested': True})
    monkeypatch.setenv('JWST_BC_STOP_FILE', str(stop))
    hooks = FlightLearningHooks(SimpleNamespace(runtime_metadata={}), FreeFlyerConfig())
    hooks.before_action()
    hooks.enabled = True
    with pytest.raises(InterruptedError, match='stop requested'):
        hooks.before_action()


@pytest.mark.parametrize('policy,stage,dagger,enabled,expected_context', [
    ('scripted', 'collect/flights', False, True, None),
    ('bc', 'validate/final/bc', False, True, 'bc_validation'),
    ('bc', 'validate/candidate_0001/flight/bc', False, True, 'bc_model_selection'),
    ('bc', 'dagger/round_01/flights', True, True, 'dagger_sampling'),
    ('bc', 'validate/final/bc', False, False, None),
    ('bc', 'validate/final/bc', False, None, None),
    ('bc', 'dagger/round_01/flights', True, False, None),
    ('bc', 'dagger/round_01/flights', True, None, None),
])
def test_learning_flights_route_only_bc_to_managed_handoff(tmp_path, policy, stage, dagger, enabled,
                                                          expected_context):
    store = TaskStorage(tmp_path)
    task_id, task = store.create('learning', 'bc_pipeline')
    root = store.handoff_root(task_id)
    settings = example_settings(scene='simple')
    settings['base_config'].update(controller=policy, u2_handoff=enabled)
    if enabled is None:
        settings['base_config'].pop('u2_handoff')
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        config = read_json(command[command.index('--run-config') + 1])
        assert config['u2_handoff'] is (policy == 'bc' and enabled is True)
        plan = read_json(command[command.index('--flight-experiment') + 1])
        metrics = Path(command[command.index('--out-dir') + 1])
        atomic_json(metrics / 'flight_assessment.json', {
            'schema': 'jwst-flight-assessment-v1', 'plan': plan, 'limits': settings['limits'],
            'episodes': [{'objective': 1., 'constraints': {'safety': 0.}} for _ in plan['scenarios']],
        })

    arguments = ('--bc-dagger-teacher-config', 'teacher.json') if dagger else ()
    runner = NativeFlightRunner(settings, execute=execute, runtime_args=arguments,
                               handoff_root=root, task_directory=task)
    runner._run_serial(task / stage, {}, settings['scenarios'])
    command = commands[0]
    assert not any(value == '--device' or value.startswith('--device=') for value in command)
    if expected_context is None:
        assert '--u2-handoff-root' not in command and '--u2-context' not in command
        assert '--no-u2-handoff' in command
    else:
        assert '--u2-handoff' in command
        assert Path(command[command.index('--u2-handoff-root') + 1]) == root / stage
        assert command[command.index('--u2-context') + 1] == expected_context
    assert not root.exists()  # Only the actual native recorder creates deliverables.


def test_managed_handoff_requires_complete_location_context(tmp_path):
    with pytest.raises(ValueError, match='both its root and learning task directory'):
        NativeFlightRunner({}, handoff_root=tmp_path)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('dagger', [False, True])
def test_current_workflow_u2_choice_overrides_model_history(tmp_path, enabled, dagger):
    settings = example_settings(scene='simple')
    settings['base_config'].update(controller='bc', u2_handoff=not enabled)

    def execute(command, **kwargs):
        config = read_json(command[command.index('--run-config') + 1])
        assert config['u2_handoff'] is enabled
        assert ('--u2-handoff' in command) is enabled
        assert ('--no-u2-handoff' in command) is not enabled
        plan = read_json(command[command.index('--flight-experiment') + 1])
        metrics = Path(command[command.index('--out-dir') + 1])
        atomic_json(metrics / 'flight_assessment.json', {
            'schema': 'jwst-flight-assessment-v1', 'plan': plan, 'limits': settings['limits'],
            'episodes': [{'objective': 1., 'constraints': {'safety': 0.}} for _ in plan['scenarios']],
        })

    arguments = ('--bc-dagger-teacher-config', 'teacher.json') if dagger else ()
    NativeFlightRunner(settings, execute=execute, runtime_args=arguments, u2_handoff=enabled).run(
        tmp_path / 'flight', {}, full_budget_cases(settings['scenarios']))


@pytest.mark.parametrize('option', ['optionB', 'both'])
@pytest.mark.parametrize('enabled', [False, True])
def test_numeric_worker_resolves_current_u2_without_inheriting_model_image_delivery(tmp_path, option, enabled):
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    settings = example_settings(scene='group1')
    settings['base_config'].update(controller='bc', u2_handoff=False, checkpoint=str(tmp_path / 'model/policy.pt'))
    settings['base_config']['capture'].update(option=option, semantic_gt=True)
    model_config = tmp_path / 'model/bc_run_config.json'
    atomic_json(model_config, settings['base_config'])
    original = model_config.read_bytes()
    runner = NativeFlightRunner(settings, u2_handoff=enabled)

    command, _ = runner._prepare_serial_command(tmp_path / 'flight', {}, settings['scenarios'][:1])

    assert not runner.runtime_args  # The numerical workflow requests no viewport/livestream overrides.
    arguments = build_parser().parse_args(command[3:])
    resolved = apply_to_args(arguments)
    assert resolved['stream'] is False
    assert resolved['capture']['option'] == 'optionA'
    assert resolved['capture']['semantic_gt'] is False
    assert resolved['capture']['enabled'] is False
    assert arguments.u2_handoff is enabled
    assert resolved['u2_handoff'] is enabled
    assert ('--u2-handoff' in command) is enabled
    assert settings['base_config'] == read_json(model_config)
    assert model_config.read_bytes() == original
    for field in ('mission', 'scripted', 'reward'):
        assert resolved[field] == settings['base_config'][field]


@pytest.mark.parametrize('workers,variable_budget', [(1, False), (2, False), (1, True)])
def test_case_checkpoints_keep_original_native_process_grouping(tmp_path, monkeypatch, workers, variable_budget):
    """Receipts change persistence, while the normal launcher retains serial-reset/per-case grouping."""
    from dataclasses import replace
    from types import SimpleNamespace
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.isaac.isaac_bc_cases import ProcessCasePublisher
    from tests.helpers import recorder, row

    settings = example_settings(scene='simple')
    settings['case_checkpoints'] = True
    cases = full_budget_cases(settings['scenarios'][:3])
    if variable_budget:
        cases = [{**case, 'base_steps': case['base_steps'] + 100 * index} for index, case in enumerate(cases)]
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        assert command[1:3] == ['-m', 'launchers.run_autonomous']
        plan = read_json(command[command.index('--flight-experiment') + 1])
        config = read_json(command[command.index('--run-config') + 1])
        metrics = Path(command[command.index('--out-dir') + 1])
        mission = replace(FreeFlyerConfig(), episode_length_steps=config['episode_length_steps'])
        rec = recorder(metrics, mission)
        publisher = ProcessCasePublisher(kwargs['env']['JWST_BC_CASE_REQUEST'], plan)
        episodes = []

        def assessment_report(controller, mission, *, episode=None):
            selected = slice(None) if episode is None else slice(episode - 1, episode)
            return {'schema': 'jwst-flight-assessment-v1', 'plan': {**plan, 'scenarios': plan['scenarios'][selected]},
                    'limits': settings['limits'], 'episodes': episodes[selected], 'scenarios': []}

        learning = SimpleNamespace(demonstrations=None, assessment_report=assessment_report)
        for number, case in enumerate(plan['scenarios'], 1):
            rec.begin_episode()
            rec.append(row(1, episode_id=number, seed=case['seed']))
            rec.end_episode()
            episodes.append({'seed': case['seed'], 'objective': 1., 'constraints': {'safety': 0.}})
            publisher.publish(number, recorder=rec, learning=learning, controller=None, mission=mission)
            assert not rec.closed
        rec.finish()
        atomic_json(metrics / 'flight_assessment.json', assessment_report(None, mission))

    monkeypatch.setenv('JWST_GPU_WORKERS', str(workers))
    result = NativeFlightRunner(settings, execute=execute).run(tmp_path / 'flights', {}, cases)
    expected_groups = 1 if workers == 1 and not variable_budget else len(cases)
    assert len(commands) == expected_groups
    assert [episode['seed'] for episode in result['episodes']] == [case['seed'] for case in cases]
    manifests = list((tmp_path / 'flights').glob('case_*/attempt_*/flight/metrics/manifest.json'))
    assert len(manifests) == len(cases)
    NativeFlightRunner({**settings, 'resume': True}, execute=execute).run(tmp_path / 'flights', {}, cases)
    assert len(commands) == expected_groups  # Completed cases are immutable and are never replayed.


def test_case_snapshot_does_not_change_ongoing_recorder_or_aggregate_rows(tmp_path):
    """Completed episode copies survive later appends and preserve authoritative CSV values and summaries."""
    import csv
    from autonomous.behavior_cloning.workflow_checkpoint import artifact_hashes
    from autonomous.evaluation.recorder import merge_episode_recordings
    from tests.helpers import recorder, row

    original = tmp_path / 'original'
    rec = recorder(original)
    snapshots, first_hashes = [], None
    for episode in (1, 2):
        rec.begin_episode()
        with pytest.raises(ValueError, match='completed episode'):
            rec.export_episode(episode, tmp_path / 'invalid')
        for step in range(1, 4):
            rec.append(row(step, episode_id=episode, seed=episode + 40))
        rec.end_episode()
        snapshot = tmp_path / f'case_{episode}'
        rec.export_episode(episode, snapshot)
        snapshots.append(snapshot)
        if episode == 1:
            first_hashes = artifact_hashes([snapshot])
    rec.finish()
    assert artifact_hashes([snapshots[0]]) == first_hashes
    merged = tmp_path / 'merged'
    merge_episode_recordings(snapshots, merged, run_id=rec.run_id)
    for filename in ('telemetry.csv', 'episodes.csv'):
        with (original / filename).open(newline='') as source, (merged / filename).open(newline='') as combined:
            assert list(csv.DictReader(source)) == list(csv.DictReader(combined))


def test_process_case_publisher_freezes_only_finished_dataset_shard(tmp_path):
    """A completed first case remains loadable while the grouped dataset is still recording later cases."""
    from types import SimpleNamespace
    from autonomous.behavior_cloning.workflow_checkpoint import artifact_hashes
    from interface.isaac.isaac_bc_cases import ProcessCasePublisher
    from tests.autonomous.behavior_cloning.fixtures import fixture_dataset
    from tests.helpers import recorder, row

    dataset = tmp_path / 'group_dataset'
    fixture_dataset(dataset, episodes=2)
    manifest = read_json(dataset / 'manifest.json')
    manifest['status'] = 'recording'
    atomic_json(dataset / 'manifest.json', manifest)
    settings = example_settings(scene='simple')
    plan = {'scenarios': settings['scenarios'][:2]}
    attempt = tmp_path / 'attempt'
    identity = {'fingerprint': 'fixture', 'index': 3}
    atomic_json(attempt / 'case_identity.json', identity)
    request = tmp_path / 'request.json'
    atomic_json(request, {'schema': 'jwst-bc-process-cases-v2', 'plan': plan, 'fingerprint': 'fixture',
                         'native_runtime': NativeFlightRunner({}).native_runtime_identity(),
                         'cases': [{'index': 3, 'attempt': str(attempt)}, {'index': 4, 'attempt': 'unused'}]})
    rec = recorder(tmp_path / 'metrics')
    rec.begin_episode()
    rec.append(row(1))
    rec.end_episode()
    learning = SimpleNamespace(demonstrations=SimpleNamespace(directory=dataset, manifest=manifest),
                               assessment_report=lambda *args, **kwargs: {'episode': 1})
    publisher = ProcessCasePublisher(request, plan)
    publisher.publish(1, recorder=rec, learning=learning, controller=None, mission=rec.cfg)
    hashes = artifact_hashes([attempt])
    received = read_json(attempt / 'dataset/manifest.json')
    assert received['status'] == 'completed' and len(received['episodes']) == 1
    assert read_json(attempt / 'case_completed.json') == identity
    assert manifest['status'] == 'recording' and not rec.closed
    manifest['episodes'][1]['assessment'] = {'changed': True}
    atomic_json(dataset / 'manifest.json', manifest)
    rec.finish()
    assert artifact_hashes([attempt]) == hashes


def check_teacher(directory, parameters=None):
    """An exported Group 1 teacher artifact (Stage 1 result files), without running Stage 1."""
    from interface.group1.group1_inspector import PHYSICS_PROFILE
    from interface.run_config import defaults

    return exported_teacher(directory, {"physical_profile": PHYSICS_PROFILE}, parameters,
                            run_config={**defaults(), "controller": "scripted"}, limits={}).resolve()


def check_model(directory, teacher):
    """A published BC model with its teacher lineage; its weights are never loaded by the runner."""
    from autonomous.behavior_cloning.workflow import artifact_reference
    from interface.run_config import defaults

    saved_bc_model(directory)
    atomic_json(directory / "bc_run_config.json", {**defaults(), "controller": "bc", "u2_handoff": True})
    atomic_json(directory / "learning_context.json", {"teacher": artifact_reference("teacher", teacher)})
    return directory.resolve()


@pytest.mark.parametrize('workers', [1, 2])
def test_live_check_flights_fly_ordinary_live_configs_with_their_flow_and_check_mode(tmp_path, monkeypatch, workers):
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    model = check_model(tmp_path / 'model', check_teacher(tmp_path / 'teacher'))
    for name, stale in (('JWST_BC_REGION_DYNAMIC_CHECK', '/stale/model'), ('JWST_REGION_FLOW', '/stale/flow.json'),
                        ('JWST_BC_CASE_REQUEST', '/stale/request.json')):
        monkeypatch.setenv(name, stale)
    monkeypatch.setenv('JWST_GPU_WORKERS', str(workers))
    monkeypatch.setenv('KIT_PORTABLE_ROOT', str(tmp_path / 'kit'))
    launched = {}

    def execute(command, **kwargs):
        launched[command[command.index('--run-id') + 1]] = (command, kwargs['env'])

    flights = [
        {'directory': str(tmp_path / 'static_teacher'), 'model': str(model), 'policy': 'teacher', 'seed': 50,
         'steps': 8000, 'inspection_mode': 'segment_total_nbv', 'segment_regions': ['mirror'], 'flow': None},
        {'directory': str(tmp_path / 'flow_bc'), 'model': str(model), 'policy': 'bc', 'seed': 51, 'steps': 8000,
         'region_history': True, 'inspection_mode': 'total_nbv', 'segment_regions': None,
         'flow': {'name': 'total_then_region'}},
    ]
    finished = []
    results = NativeFlightRunner({'timeout_seconds': 60}, execute=execute).run_live_flights(
        flights, on_finished=finished.append)
    assert sorted(finished) == [0, 1]
    assert results == [{'directory': str(Path(flight['directory']).resolve()),
                        'metrics': str(Path(flight['directory']).resolve() / 'metrics')} for flight in flights]
    expected = {'static_teacher': ('scripted', 'segment_total_nbv', ['mirror']), 'flow_bc': ('bc', 'total_nbv', None)}
    for run_id, (controller, mode, regions) in expected.items():
        command, env = launched[run_id]
        assert command[1:3] == ['-m', 'launchers.run_autonomous'] and '--no-u2-handoff' in command
        assert '--flight-experiment' not in command and '--acceptance-limits' not in command
        config = read_json(command[command.index('--run-config') + 1])
        assert (config['controller'], config['inspection_mode'], config['region_history_enabled']) == (
            controller, mode, True)
        assert (config['episodes'], config['episode_length_steps'], config['stream'], config['u2_handoff']) == (
            1, 8000, False, False)
        assert config['capture']['enabled'] is False and config['close_up']['trigger_step'] == -1
        if regions:
            assert (config['segment_regions'], config['continuous'], config['segment_coverage_target']) == (
                regions, True, .95)
        resolved = apply_to_args(build_parser().parse_args(command[3:]))
        assert (resolved['inspection_mode'], resolved['controller']) == (mode, controller)
        assert 'JWST_BC_CASE_REQUEST' not in env and env['JWST_GPU_WORKERS'] == '1'
        assert (env.get('KIT_PORTABLE_ROOT') == str(tmp_path / 'kit')) is (workers == 1)
    static, flow = launched['static_teacher'][1], launched['flow_bc'][1]
    assert 'JWST_REGION_FLOW' not in static and 'JWST_BC_REGION_DYNAMIC_CHECK' not in static
    assert flow['JWST_REGION_FLOW'] == str(tmp_path.resolve() / 'flow_bc' / 'flow.json')
    assert read_json(flow['JWST_REGION_FLOW']) == {'name': 'total_then_region'}
    assert flow['JWST_BC_REGION_DYNAMIC_CHECK'] == str(model), 'check mode opens for exactly the model under check'
    assert read_json(launched['flow_bc'][0][launched['flow_bc'][0].index('--run-config') + 1])['seed'] == 51


def test_stage_s_teacher_flights_fold_the_exported_parameters_without_a_model(tmp_path):
    teacher = check_teacher(tmp_path / 'teacher', {'orbit_speed_mps': .6, 'radial_gain_per_s': .45})
    configs = []
    runner = NativeFlightRunner({'timeout_seconds': 60}, execute=lambda command, **kwargs: configs.append(
        read_json(command[command.index('--run-config') + 1])))
    runner.run_live_flights([{'directory': str(tmp_path / 'flight'), 'teacher': str(teacher), 'policy': 'teacher',
                              'seed': 52, 'steps': 4000, 'inspection_mode': 'segment_total_nbv',
                              'segment_regions': ['solar_array', 'mirror'], 'flow': {'name': 'fixture'}}])
    (config,) = configs
    assert config['controller'] == 'scripted' and not config['checkpoint']
    assert (config['scripted']['orbit_speed_mps'], config['scripted']['radial_gain_per_s']) == (.6, .45)
    assert (config['seed'], config['episode_length_steps'], config['continuous'], config['segment_coverage_target'],
            config['region_history_enabled']) == (52, 4000, True, .95, True)
    assert sorted(config['segment_regions']) == ['mirror', 'solar_array']


@pytest.mark.parametrize('change', [{'extra': 1}, {'teacher': 'both'}, {'model': None}, {'flow': 'name'},
                                    {'model': None, 'teacher': 'x', 'policy': 'bc'},
                                    {'inspection_mode': 'segment_total_nbv'},
                                    {'model': None, 'teacher': 'x', 'policy': 'teacher', 'region_history': False,
                                     'inspection_mode': 'segment_total_nbv', 'segment_regions': ['mirror']}])
def test_every_live_check_flight_is_refused_before_any_process_starts(tmp_path, change):
    model = check_model(tmp_path / 'model', check_teacher(tmp_path / 'teacher'))
    good = {'directory': str(tmp_path / 'good'), 'model': str(model), 'policy': 'bc', 'seed': 1, 'steps': 100,
            'inspection_mode': 'total_nbv', 'segment_regions': None, 'flow': None}
    bad = {**good, 'directory': str(tmp_path / 'bad'), **change}
    if bad.get('teacher') == 'x':
        bad['teacher'] = str(tmp_path / 'teacher')
    launched = []
    with pytest.raises(ValueError):
        NativeFlightRunner({'timeout_seconds': 60}, execute=lambda *a, **k: launched.append(a)).run_live_flights(
            [good, bad])
    assert not launched and not (tmp_path / 'good').exists()


def test_a_failed_live_flight_raises_after_earlier_flights_were_reported(tmp_path, monkeypatch):
    import subprocess

    model = check_model(tmp_path / 'model', check_teacher(tmp_path / 'teacher'))
    monkeypatch.setenv('JWST_GPU_WORKERS', '1')

    def execute(command, **kwargs):
        if command[command.index('--run-id') + 1] == 'second':
            raise subprocess.CalledProcessError(1, command)

    flights = [{'directory': str(tmp_path / name), 'model': str(model), 'policy': 'bc', 'seed': 1, 'steps': 100,
                'inspection_mode': 'total_nbv', 'segment_regions': None, 'flow': None} for name in ('first', 'second')]
    finished = []
    with pytest.raises(subprocess.CalledProcessError):
        NativeFlightRunner({'timeout_seconds': 60}, execute=execute).run_live_flights(flights,
                                                                                   on_finished=finished.append)
    assert finished == [0]


def test_process_runner_refuses_viewpoint_goal_cases():
    case = {'name': 'viewpoint_1', 'seed': 3, 'commands': [], 'base_steps': 100, 'viewpoint_table': 'ab' * 32}
    with pytest.raises(ValueError, match='only in GPU BC batches'):
        NativeFlightRunner({}, execute=lambda *a, **k: pytest.fail('started')).run(Path('unused'), {}, [case])
