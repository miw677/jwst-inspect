"""Exercise shared native-adapter U2 wiring and failure isolation without pretending to run Isaac."""
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig
from interface.isaac import isaac_simulation_adapter as adapter
from interface.isaac.isaac_policy import isaac_bc, isaac_scripted
from launchers.run_autonomous import build_parser
from tests.helpers import state


@pytest.mark.parametrize('policy', ['scripted', 'bc'])
@pytest.mark.parametrize('enabled', [None, False])
def test_omitted_or_disabled_u2_never_starts_recorder(policy, enabled):
    args = SimpleNamespace(controller=policy)
    if enabled is not None:
        args.u2_handoff = enabled
    flight = adapter._IsaacFlightRun(args, {}, None, None)
    flight.learning = SimpleNamespace(enabled=False, capture_labels=False)
    flight.controller = SimpleNamespace(capture_inference=False)
    # No recorder, environment or output path exists: attempting export would fail the test.
    flight._start_handoff()
    assert flight.handoff is None
    assert flight.learning.capture_labels is False and flight.controller.capture_inference is False


@pytest.mark.parametrize('policy,failure,solar', [
    (policy, failure, False) for policy in ('scripted', 'bc')
    for failure in (None, 'record_action', 'attach_artifacts')
] + [('scripted', None, True)])
def test_shared_runtime_u2_is_passive_and_export_failure_preserves_flight(
        tmp_path, monkeypatch, policy, failure, solar):
    from interface.group2 import u2_recording

    checkpoint = tmp_path / 'policy.pt'
    checkpoint.write_bytes(b'controller is explicitly doubled; this is not a learned model')
    options = ['--controller', policy, '--u2-handoff']
    if policy == 'bc':
        options += ['--checkpoint', str(checkpoint)]
    args = build_parser().parse_args(options)
    args.backend, args.run_id, args.out_dir = 'cpu_test', 'u2-test', str(tmp_path / 'metrics')
    config = adapter.prepare_run_arguments(args)
    cfg = SimpleNamespace(mission=FreeFlyerConfig(), sim=SimpleNamespace(render_interval=5))
    closed, calls, metadata = [], [], []
    environment = SimpleNamespace(mission_cfg=cfg.mission, step_dt=.1, device='cpu', get_scene_metadata=lambda: {},
                                  get_true_state=state, flight_state=lambda: {'phase': 'approach'},
                                  close=lambda: closed.append('environment'))
    monkeypatch.setitem(sys.modules, 'interface.isaac.isaac_physx_bridge', SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment, build_environment_config=lambda *args: cfg))
    monkeypatch.setattr(adapter, 'select_overview_camera', lambda *args: None)
    monkeypatch.setattr(adapter, '_create_group2_capture', lambda *args, **kwargs: None)
    monkeypatch.setattr(adapter, '_create_solar_scene', lambda *args: None)
    if solar:
        # Exercise a final physical sample before the normal every-ten-steps CSV flush.
        assert not (tmp_path / 'metrics').exists()  # A native standalone --out-dir may not exist yet.
        config['solar_dynamics'] = True
        environment.task = SimpleNamespace()
        environment.get_scene_metadata = lambda: {'inspector_prim': '/Inspector'}
        environment.external_wrench = {'simulation_seconds': .1, 'force_n': [1., 2., 3.], 'torque_nm': [0.] * 3}
        scene = SimpleNamespace(epoch_et=10., metadata=lambda: {}, update=lambda *args: None)
        monkeypatch.setattr(adapter, '_create_solar_scene', lambda *args: scene)
        from interface.group1 import group1_solar_dynamics
        monkeypatch.setattr(group1_solar_dynamics, 'SolarDynamics',
                            lambda *args: SimpleNamespace(metadata=lambda: {'source': 'cpu_test'}))
        bounds = SimpleNamespace(GetMin=lambda: [-1.] * 3, GetMax=lambda: [1.] * 3)
        bbox = SimpleNamespace(ComputeRelativeBound=lambda *args: SimpleNamespace(ComputeAlignedRange=lambda: bounds))
        monkeypatch.setitem(sys.modules, 'pxr', SimpleNamespace(
            Usd=SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: 0)),
            UsdGeom=SimpleNamespace(BBoxCache=lambda *args: bbox, Tokens=SimpleNamespace(default_='', render=''))))
        body = SimpleNamespace(GetChild=lambda *args: None)
        stage = SimpleNamespace(GetPrimAtPath=lambda *args: body)
        usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
        monkeypatch.setitem(sys.modules, 'omni', SimpleNamespace(usd=usd))
        monkeypatch.setitem(sys.modules, 'omni.usd', usd)
    monkeypatch.setattr(adapter, '_create_manual_controls', lambda *args, **kwargs: (None, None, None))
    controller = SimpleNamespace(last_inference={'encoded_features': [1., 2.]}) if policy == 'bc' else object()
    monkeypatch.setattr(isaac_bc if policy == 'bc' else isaac_scripted, 'create_controller',
                        lambda *args: (controller, {'policy_type': policy}))

    class Export:
        def __init__(self, root, **kwargs):
            metadata.append(kwargs['source_metadata'])
        def begin_episode(self, *args):
            calls.append('begin_episode')
        def record_action(self, episode, seed, step, inputs, action, **kwargs):
            calls.append('record_action')
            if policy == 'bc':
                assert inputs['bc_inference'] == controller.last_inference
            if failure == 'record_action':
                raise OSError('export disk unavailable')
        def after_step(self, *args):
            calls.append('after_step')
        def end_episode(self, *args):
            calls.append('end_episode')
        def attach_artifacts(self, root, **kwargs):
            calls.append('attach_artifacts')
            if solar:
                from pathlib import Path
                rows = (Path(root) / 'solar_dynamics.csv').read_text().splitlines()
                assert len(rows) == 2 and rows[-1].startswith('1,1,10.1,1.0,2.0,3.0,')
            if failure == 'attach_artifacts':
                raise OSError('export copy unavailable')
        def close(self, **kwargs):
            calls.append(('close', kwargs['status']))

    monkeypatch.setattr(u2_recording, 'U2FlightRecorder', Export)
    def flight(args, env, policy, recorder, **hooks):
        assert hooks['on_action'] is None and hooks['action_transform'] is None
        assert hooks['on_episode_start'](1, 1)
        action = torch.zeros(1, 6)
        hooks['on_transition_start'](1, 1, 0, {'observation': torch.zeros(1, 18)}, action,
                                     control_mode='automatic')
        hooks['on_step_end'](1, action, {'episode_id': 1})
        assert torch.equal(action, torch.zeros(1, 6))
        hooks['on_episode_end'](True)
        return recorder.finish(state='completed')
    monkeypatch.setattr(adapter, 'run_inspection', flight)
    result = adapter.run_isaac_simulation(args, run_config=config)
    assert result['runtime']['u2_handoff']['status'] == ('failed' if failure else 'completed')
    assert metadata[0]['controller'] == policy and metadata[0]['purpose'] == f'{policy}_flight'
    assert metadata[0]['runtime']['simulation_device'] == metadata[0]['runtime']['policy_device'] == 'cpu'
    assert closed == ['environment']
    assert ('close', 'failed' if failure else 'completed') in calls
    assert calls.count('record_action') == 1
    if failure == 'record_action':
        assert 'after_step' not in calls and 'attach_artifacts' not in calls


def test_dagger_label_capture_uses_existing_teacher_query_once():
    from interface.isaac.isaac_learning import FlightLearningHooks

    args = SimpleNamespace(experiment_plan=None, bc_dataset_dir='dataset', runtime_metadata={})
    hooks = FlightLearningHooks(args, FreeFlyerConfig())
    labels, queries = [], []
    teacher_action = torch.ones(1, 6) * .2
    def teacher(**inputs):
        queries.append(inputs)
        return teacher_action
    hooks.dagger_teacher = SimpleNamespace(act=teacher, reset=lambda: None)   # memoryless: reset before each query
    hooks.demonstrations = SimpleNamespace(before_action=lambda *args, **kwargs: labels.append((args, kwargs)))
    hooks.capture_labels = True
    bc_action = torch.ones(1, 6) * -.4
    hooks.record_action(1, 3, 0, {'observation': torch.zeros(1, 18)}, bc_action)
    assert len(queries) == 1
    assert torch.equal(hooks.handoff_teacher_action, teacher_action)
    teacher_action.zero_()
    assert torch.all(hooks.handoff_teacher_action == .2)  # Detached snapshot, never the mutable teacher output.
    assert torch.all(bc_action == -.4)
    # The dataset receives the teacher label only; the executed BC command stays in telemetry.
    assert labels[0][0][-1] is teacher_action and labels[0][1] == {}


@pytest.mark.parametrize('outcome', ['stopped', 'flight_failure', 'capture_close_failure'])
def test_u2_copies_final_control_and_capture_files_before_environment_close(tmp_path, monkeypatch, outcome):
    """Use the real control/recorders to catch post-export status writes, including error cleanup."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from interface.group2.u2_recording import U2FlightRecorder
    from interface.group2.u2_validation import sha256_file

    args = build_parser().parse_args(['--controller', 'scripted', '--u2-handoff'])
    args.backend, args.run_id, args.out_dir = 'cpu_test', 'u2-final-status', str(tmp_path / 'metrics')
    config = adapter.prepare_run_arguments(args)
    cfg = SimpleNamespace(mission=FreeFlyerConfig(), sim=SimpleNamespace(render_interval=5))
    events, telemetry_before_close = [], []

    def close_environment():
        events.append('environment_close')
        assert read_json(Path(args.u2_handoff_root) / 'manifest.json')['finalized'] is True

    environment = SimpleNamespace(mission_cfg=cfg.mission, device='cpu', get_scene_metadata=lambda: {},
                                  note_runtime_failure=lambda reason: {}, close=close_environment)
    monkeypatch.setitem(sys.modules, 'interface.isaac.isaac_physx_bridge', SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment, build_environment_config=lambda *args: cfg))
    monkeypatch.setattr(adapter, 'select_overview_camera', lambda *args: None)
    monkeypatch.setattr(adapter, '_create_solar_scene', lambda *args: None)
    monkeypatch.setattr(adapter, '_create_manual_controls', lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(isaac_scripted, 'create_controller', lambda *args: (object(), {'policy_type': 'scripted'}))

    def close_capture():
        events.append('capture_close')
        atomic_json(Path(args.out_dir) / 'capture_cleanup.json', {'closed': True})
        if outcome == 'capture_close_failure':
            raise RuntimeError('capture close failed')

    monkeypatch.setattr(adapter, '_create_group2_capture',
                        lambda *args, **kwargs: SimpleNamespace(close=close_capture))
    attach_artifacts = U2FlightRecorder.attach_artifacts

    def attach_final(self, root, **kwargs):
        events.append('attach_artifacts')
        assert read_json(Path(root) / 'capture_status.json')['state'] == 'closed'
        assert read_json(Path(root) / 'operator_status.json')['state'] == 'closed'
        assert read_json(Path(root) / 'capture_cleanup.json') == {'closed': True}
        assert not (Path(root) / 'photo_request.json').exists()
        return attach_artifacts(self, root, **kwargs)

    monkeypatch.setattr(U2FlightRecorder, 'attach_artifacts', attach_final)

    def flight(args, env, controller, recorder, **hooks):
        control = hooks['control']
        control.publish_capture(force=True, state='running', available=True, episode_id=1)
        control.publish_operator({'state': 'running', 'enabled': True, 'active': True}, force=True)
        atomic_json(Path(args.out_dir) / 'photo_request.json', {'id': 'pending-at-stop'})
        if outcome == 'flight_failure':
            raise RuntimeError('native flight failed')
        result = recorder.finish(state='stopped')
        telemetry_before_close.append((Path(args.out_dir) / 'telemetry.csv').read_bytes())
        return result

    monkeypatch.setattr(adapter, 'run_inspection', flight)
    if outcome == 'stopped':
        adapter.run_isaac_simulation(args, run_config=config)
    else:
        with pytest.raises(RuntimeError, match='native flight failed' if outcome == 'flight_failure'
                           else 'capture close failed'):
            adapter.run_isaac_simulation(args, run_config=config)

    package_root = Path(args.u2_handoff_root)
    package = read_json(package_root / 'manifest.json')
    assert events == ['capture_close', 'attach_artifacts', 'environment_close']
    assert package['status'] == ('stopped' if outcome == 'stopped' else 'failed')
    assert ('native flight failed' in package['error']) == (outcome == 'flight_failure')
    assert ('Cleanup failed: capture close failed' in package['error']) == (outcome == 'capture_close_failure')
    records = {Path(item['source']).name: item for item in package['flight_records']}
    assert {'operator_status.json', 'capture_status.json', 'capture_cleanup.json', 'telemetry.csv'} <= records.keys()
    for item in records.values():
        assert item['source_sha256'] == sha256_file(Path(args.out_dir) / item['source'])
        assert item['sha256'] == sha256_file(package_root / item['path'])
        assert item['portable'] or item['sha256'] == item['source_sha256']
    if telemetry_before_close:
        assert telemetry_before_close[0] == (Path(args.out_dir) / 'telemetry.csv').read_bytes()
