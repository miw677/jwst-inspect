"""Dependency failures stop before resource measurements; personal add-ons preserve platform imports."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autonomous.behavior_cloning import runtime_dependencies as dependencies
from autonomous.evaluation.recorder import atomic_json, read_json


def test_personal_directory_is_appended_without_executing_pth(tmp_path, monkeypatch):
    (tmp_path / 'unused.pth').write_text('import definitely_not_a_real_dependency\n')
    monkeypatch.setenv('JWST_LEARNING_PACKAGES', str(tmp_path))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    previous = list(sys.path)
    assert dependencies.enable_learning_packages() == tmp_path.resolve()
    dependencies.enable_learning_packages()
    assert sys.path == [*previous, str(tmp_path.resolve())]


def test_api_import_does_not_import_training_dependencies():
    code = ('import sys,json; import interface.dashboard.dashboard_learning; '
            'print(json.dumps({n:n in sys.modules for n in ["torch","optuna"]}))')
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout.splitlines()[-1]) == {'torch': False, 'optuna': False}


def test_missing_search_dependency_names_the_interpreter_and_fix(tmp_path, monkeypatch):
    monkeypatch.setenv('JWST_LEARNING_PACKAGES', str(tmp_path / 'missing'))
    monkeypatch.setattr(dependencies.importlib, 'import_module',
                        lambda name: SimpleNamespace(__version__='fixture', __file__=name))
    def missing(name):
        raise dependencies.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(dependencies.metadata, 'distribution', missing)
    with pytest.raises(RuntimeError, match='requirements-learning.txt') as caught:
        dependencies.check_learning_dependencies(['optimize'])
    assert sys.executable in str(caught.value)
    assert str(tmp_path / 'missing') in str(caught.value)


def test_collect_and_validate_do_not_require_search_packages(monkeypatch):
    calls = []
    def load(name):
        calls.append(name)
        return SimpleNamespace(__version__='fixture', __file__=name)
    monkeypatch.setattr(dependencies.importlib, 'import_module', load)
    result = dependencies.check_learning_dependencies(['collect', 'validate'])
    assert calls == ['numpy', 'torch']
    assert set(result['versions']) == {'numpy', 'torch'}


@pytest.mark.parametrize('fault', [None, 'wrong_optuna', 'old_mako', 'missing_mako'])
def test_direct_pin_and_dependency_metadata_allow_compatible_platform_updates(tmp_path, monkeypatch, fault):
    """Compatible transitive upgrades pass; actual version conflicts still stop submission."""
    requirements = tmp_path / 'requirements.txt'
    requirements.write_text('optuna==4.5.0\n')
    monkeypatch.setattr(dependencies, 'REQUIREMENTS', requirements)
    monkeypatch.setattr(dependencies.importlib, 'import_module',
                        lambda name: SimpleNamespace(__version__='fixture', __file__=name))
    packages = {
        'optuna': ('4.4.0' if fault == 'wrong_optuna' else '4.5.0', ['alembic>=1.5.0', 'sqlalchemy>=1.4.2']),
        'alembic': ('1.20.0', ['Mako>=1.1.0']),
        'mako': ('1.0.0' if fault == 'old_mako' else '1.4.3', []),
        'sqlalchemy': ('2.1.1', ['greenlet>=3; extra == "asyncio"']),
    }
    def distribution(name):
        if name not in packages or (name == 'mako' and fault == 'missing_mako'):
            raise dependencies.metadata.PackageNotFoundError(name)
        version, requires = packages[name]
        return SimpleNamespace(version=version, requires=requires, locate_file=lambda _: '/shared/' + name)
    monkeypatch.setattr(dependencies.metadata, 'distribution', distribution)
    if fault:
        with pytest.raises(RuntimeError, match='BC dependency preflight failed'):
            dependencies.check_learning_dependencies(['optimize', 'train'])
    else:
        result = dependencies.check_learning_dependencies(['optimize', 'train'])
        assert result['versions']['mako'] == '1.4.3'
        assert result['versions']['optuna'] == '4.5.0'
        assert result['locations']['sqlalchemy'] == '/shared/sqlalchemy'
        assert 'greenlet' not in result['versions']


def test_dependency_failure_is_durable_before_any_gpu_measurement(tmp_path, monkeypatch):
    from launchers import run_gpu_task as launcher
    gpu = tmp_path / 'gpu'
    gpu.mkdir()
    atomic_json(tmp_path / 'request.json', {'stages': ['optimize'], 'inputs': {}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
                                      'request_path': str(tmp_path / 'request.json'), 'minutes': 100})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    def fail(stages):
        raise RuntimeError('missing Optuna fixture')
    monkeypatch.setattr(launcher, 'check_learning_dependencies', fail)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs: pytest.fail('GPU sample submitted'))
    with pytest.raises(RuntimeError, match='missing Optuna'):
        launcher.coordinate(gpu / 'request.json')
    assert read_json(gpu / 'status.json')['state'] == 'failed'
    assert read_json(tmp_path / 'progress.json')['completed_stages'] == []
    assert 'missing Optuna' in read_json(tmp_path / 'progress.json')['error']
    assert not (gpu / 'optimize').exists()


def test_direct_workflow_checks_dependencies_before_algorithm(tmp_path, monkeypatch):
    from launchers import run_bc_workflow as launcher
    monkeypatch.setenv('SLURM_JOB_ID', 'fixture')
    atomic_json(tmp_path / 'request.json', {'stages': ['train']})
    def fail(stages):
        raise RuntimeError('missing dependency fixture')
    monkeypatch.setattr(launcher, 'check_learning_dependencies', fail)
    monkeypatch.setattr(launcher, 'run_workflow', lambda *a, **k: pytest.fail('Algorithm started'))
    with pytest.raises(RuntimeError, match='missing dependency'):
        launcher.main(['--request', str(tmp_path / 'request.json')])
