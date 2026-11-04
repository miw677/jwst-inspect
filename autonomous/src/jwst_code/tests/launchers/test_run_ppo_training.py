"""CLI/resource integration checks; scheduler responses are fixtures, never GPU evidence."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json
from launchers import run_ppo_training as cli
from launchers import run_gpu_task as gpu


def test_dry_run_validates_overrides_and_writes_nothing(tmp_path, capsys):
    saved = tmp_path / 'settings.json'
    saved.write_text(json.dumps({'iterations': 9, 'num_envs': 2}))
    output = tmp_path / 'not-created'
    assert cli.main(['--config', str(saved), '--iterations', '3', '--scene', 'roman',
                     '--output', str(output), '--dry-run']) == 0
    request = json.loads(capsys.readouterr().out)
    assert request['training']['iterations'] == 3
    assert request['training']['num_envs'] == 2
    assert request['training']['run_config']['group1_scene_mode'] == 'roman'
    assert not output.exists()


def test_explicit_missing_config_is_not_silently_defaulted(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(['--config', str(tmp_path / 'missing.json'), '--dry-run'])
    assert error.value.code == 2


def test_saved_recovery_mode_and_effective_gpu_slices_are_preserved(tmp_path):
    saved = tmp_path / 'request.json'
    saved.write_text(json.dumps({'mode': 'recovery', 'training': {}, 'recovery': {'resume_iterations': 2}}))
    args = cli.build_parser().parse_args(['--config', str(saved), '--gpu-slices', '2'])
    request = cli.prepare_request(args)
    assert request['mode'] == 'recovery'
    assert request['training']['run_config']['gpu_slices'] == 2
    assert request['recovery']['resume_iterations'] == 2


def test_relative_checkpoint_is_resolved_before_worker_changes_cwd(tmp_path, monkeypatch):
    (tmp_path / 'params').mkdir()
    (tmp_path / 'params/agent.yaml').write_text('class_name: OnPolicyRunner\n')
    (tmp_path / 'model_4.pt').write_bytes(b'fixture')
    monkeypatch.chdir(tmp_path)
    args = cli.build_parser().parse_args(['--checkpoint', 'model_4.pt'])
    assert cli.prepare_request(args)['training']['checkpoint'] == str(tmp_path / 'model_4.pt')


def test_unique_directories_preserve_old_result(tmp_path):
    first = cli.create_run_directory(tmp_path, 'train')
    (first / 'model.pt').write_bytes(b'previous')
    second = cli.create_run_directory(tmp_path, 'train')
    recovery = cli.create_run_directory(tmp_path, 'recovery')
    assert first != second and second.parent == tmp_path / 'ppo/training'
    assert recovery.parent == tmp_path / 'ppo/recovery_tests'
    with pytest.raises(ValueError, match='not empty'):
        cli.create_run_directory(tmp_path, 'train', first)
    assert (first / 'model.pt').read_bytes() == b'previous'


def test_worker_cannot_start_on_login_or_cpu_job(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.SlurmJobs, 'enable_existing_allocation', lambda self: None)
    with pytest.raises(ValueError, match='verified running Slurm'):
        cli.run_worker({'mode': 'train', 'training': {}}, tmp_path)


@pytest.mark.parametrize('preparing', [False, True])
def test_submit_routes_to_shared_gpu_manager(tmp_path, monkeypatch, preparing):
    calls = []
    from autonomous.ppo import training_config
    monkeypatch.setattr(training_config, 'check_dependencies', lambda: {'fixture': 'CPU-only'})

    class Jobs(cli.SlurmJobs):
        def capabilities(self):
            return {'slurm': True}

        def enable_existing_allocation(self):
            return None

        def needs_plan(self):
            return preparing

        def validate_request(self, *args):
            calls.append(('validate', args))

        def job_command(self, *args, **kwargs):
            calls.append(('command', kwargs))
            return ['sbatch', 'fixture']

        def submit_gpu(self, command, **kwargs):
            calls.append(('submit', kwargs))
            return SimpleNamespace(stdout='12345')

    monkeypatch.setattr(cli, 'SlurmJobs', Jobs)
    args = cli.build_parser().parse_args(['--output', str(tmp_path), '--gpu-time-limit', '25'])
    result = cli.submit(cli.prepare_request(args), args)
    assert result['job_id'] == '12345' and result['state'] == 'queued'
    command = next(value for name, value in calls if name == 'command')
    assert command['minutes'] == (1 if preparing else 25)
    submission = next(value for name, value in calls if name == 'submit')
    assert submission['minutes'] == 25 and submission['preparation']['kind'] == 'ppo'
    assert submission['preparation']['workers'] == 1
    assert read_json(Path(result['output']) / 'request.json')['training']['run_config']['stream'] is False


def test_ppo_resource_plan_keeps_one_learner_and_hashes_resume_bundle(tmp_path):
    checkpoint = tmp_path / 'model_4.pt'
    checkpoint.write_bytes(b'fixture checkpoint')
    (tmp_path / 'params').mkdir()
    (tmp_path / 'params/agent.yaml').write_text('class_name: OnPolicyRunner\n')
    args = cli.build_parser().parse_args(['--checkpoint', str(checkpoint), '--iterations', '12'])
    path = tmp_path / 'request.json'
    atomic_json(path, cli.prepare_request(args))
    workload = gpu.describe_workload({'kind': 'ppo', 'request_path': str(path)})
    assert workload['independent_units'] == workload['max_workers'] == 1
    assert workload['full_updates'] == 12
    assert 'checkpoint_sha256' in workload['identity'] and 'agent_sha256' in workload['identity']


def test_stop_on_target_is_refused_by_dry_run_submission_and_the_gpu_plan_before_any_job(tmp_path, monkeypatch, capsys):
    from interface.run_config import defaults

    flight = tmp_path / 'run_config.json'
    flight.write_text(json.dumps({**defaults(), 'stop_on_coverage_target': True}))
    monkeypatch.setattr(cli, 'submit', lambda *args: pytest.fail('a GPU job was submitted'))
    for extra in (['--dry-run'], []):
        with pytest.raises(SystemExit) as error:
            cli.main(['--run-config', str(flight), '--output', str(tmp_path / 'out'), *extra])
        assert error.value.code == 2
        assert 'stop_on_coverage_target is a flight option; PPO training' in capsys.readouterr().err
    path = tmp_path / 'request.json'
    atomic_json(path, {'mode': 'train', 'training': {'run_config': json.loads(flight.read_text())}})
    with pytest.raises(ValueError, match='stop_on_coverage_target is a flight option'):
        gpu.describe_workload({'kind': 'ppo', 'request_path': str(path)})
    assert not (tmp_path / 'out').exists()


def _ppo_worker_payload(tmp_path, monkeypatch, *, mode='train'):
    """Prepare the shared worker boundary without a real allocation or Isaac imports."""
    native = tmp_path / 'request.json'
    atomic_json(native, {'mode': mode, 'training': {'iterations': 2}})
    payload = tmp_path / 'worker_request.json'
    atomic_json(payload, {'kind': 'ppo', 'root': str(tmp_path), 'project': str(cli.PROJECT_ROOT),
        'request_path': str(native), 'output': str(tmp_path), 'slices': 4, 'workers': 1})
    monkeypatch.setattr(gpu.SlurmJobs, 'enable_existing_allocation',
                        lambda self: setattr(self, 'allocation', {'slices': 4, 'job_id': '123'}))
    monkeypatch.setattr(gpu.SlurmJobs, 'validate_allocation', lambda *args: None)
    monkeypatch.setattr(gpu.signal, 'signal', lambda *args: None)
    return payload


def test_ppo_gpu_worker_receipt_is_failure_if_training_fails(tmp_path, monkeypatch):
    payload = _ppo_worker_payload(tmp_path, monkeypatch)

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(3, command)

    monkeypatch.setattr(gpu.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        gpu.execute_worker(payload)
    assert read_json(tmp_path / 'worker_receipt.json')['state'] == 'failed'


@pytest.mark.parametrize('mode', ['train', 'recovery'])
def test_gpu_worker_records_receipt_after_native_interpreter_exits(tmp_path, monkeypatch, mode):
    """A real child hard-exit must not bypass the outer allocation worker's receipt."""
    payload = _ppo_worker_payload(tmp_path, monkeypatch, mode=mode)
    native_path = tmp_path / ('recovery_evidence.json' if mode == 'recovery' else 'training_manifest.json')
    evidence = ({'state': 'complete', 'engineering_gate_green': True} if mode == 'recovery'
                else {'state': 'completed', 'completed_iterations': 2, 'transitions': 32})
    execute = subprocess.run
    calls = []

    def native_child(command, **kwargs):
        calls.append(command)
        assert command == [gpu.sys.executable, '-u', '-B', '-m', 'launchers.run_ppo_training',
                           '--worker', str(tmp_path / 'request.json'), '--output', str(tmp_path)]
        assert kwargs == {'check': True, 'cwd': str(cli.PROJECT_ROOT)}
        script = ('import os, pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); os._exit(0)')
        return execute([gpu.sys.executable, '-B', '-c', script, str(native_path), json.dumps(evidence)],
                       check=True)

    def reject_in_process(*args):
        raise AssertionError('Kit must not share the receipt writer interpreter')

    monkeypatch.setattr(cli, 'run_worker', reject_in_process)
    monkeypatch.setattr(gpu.subprocess, 'run', native_child)
    gpu.execute_worker(payload)
    receipt = read_json(tmp_path / 'worker_receipt.json')
    assert len(calls) == 1 and receipt['state'] == 'completed' and receipt['elapsed_seconds'] >= 0


@pytest.mark.parametrize('mode,evidence', [
    ('train', None),
    ('train', {'state': 'failed', 'completed_iterations': 2, 'transitions': 32}),
    ('train', {'state': 'completed', 'completed_iterations': 1, 'transitions': 16}),
    ('train', {'state': 'completed', 'completed_iterations': 2, 'transitions': 0}),
    ('recovery', {'state': 'complete', 'engineering_gate_green': False}),
])
def test_native_zero_exit_without_success_evidence_is_not_completed(tmp_path, monkeypatch, mode, evidence):
    payload = _ppo_worker_payload(tmp_path, monkeypatch, mode=mode)
    if evidence is not None:
        filename = 'recovery_evidence.json' if mode == 'recovery' else 'training_manifest.json'
        atomic_json(tmp_path / filename, evidence)
    monkeypatch.setattr(gpu.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0))
    with pytest.raises(RuntimeError, match='did not publish successful'):
        gpu.execute_worker(payload)
    assert read_json(tmp_path / 'worker_receipt.json')['state'] == 'failed'


def test_ppo_coordinator_profiles_one_learner_and_dispatches_production(tmp_path, monkeypatch):
    from autonomous.ppo import training_config
    request = tmp_path / 'request.json'
    atomic_json(request, cli.prepare_request(cli.build_parser().parse_args([])))
    folder = tmp_path / 'gpu'
    folder.mkdir()
    coordination = folder / 'request.json'
    atomic_json(coordination, {'kind': 'ppo', 'root': str(tmp_path), 'project': str(cli.PROJECT_ROOT),
        'request_path': str(request), 'output': str(tmp_path), 'slices': 4, 'minutes': 30,
        'wall_time_override': True})
    calls = []

    class Jobs:
        def __init__(self, root, project):
            self.project = Path(project)

        def job_command(self, name, **kwargs):
            calls.append((name, kwargs))
            return ['fixture']

        def submit_recorded(self, command, env, path):
            atomic_json(Path(path).parent / 'worker_receipt.json', {'state': 'completed', 'elapsed_seconds': 3})
            return '123'

        def query_job(self, job_id):
            return 'COMPLETED'

    def prepare(workload, request, stage_folder, jobs, **kwargs):
        assert workload['kind'] == 'ppo_training'
        assert workload['max_workers'] == workload['independent_units'] == 1
        return {'expected_seconds': 45, 'workers': 1, 'comment': 'gpu_plan:v1 fixture', 'path': 'fixture-plan'}

    monkeypatch.setattr(gpu, 'SlurmJobs', Jobs)
    monkeypatch.setattr(gpu, 'prepare_plan', prepare)
    monkeypatch.setattr(gpu.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(training_config, 'check_dependencies', lambda: {'fixture': True})
    gpu.coordinate(coordination)
    assert read_json(folder / 'status.json')['state'] == 'completed'
    payload = read_json(folder / 'ppo/worker_request.json')
    assert payload['output'] == str(tmp_path) and payload['kind'] == 'ppo'
    assert calls[0][1]['minutes'] == 30 and calls[0][1]['comment'] == 'gpu_plan:v1 fixture'
