"""BC flight handoffs share managed paths without changing teacher execution or sampling plans."""
from pathlib import Path

import pytest

from autonomous.behavior_cloning.p1_automl_search import example_settings
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.isaac.native_flight_runner import NativeFlightRunner
from interface.task_storage import TaskStorage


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
        tmp_path / 'flight', {}, settings['scenarios'])
