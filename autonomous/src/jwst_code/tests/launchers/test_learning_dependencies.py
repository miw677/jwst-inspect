"""Dependency failures stop before resource measurements; personal add-ons preserve platform imports."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autonomous.behavior_cloning import runtime_dependencies as dependencies
from autonomous.evaluation.artifact_io import atomic_json, read_json


def test_personal_directory_is_appended_without_executing_pth(tmp_path, monkeypatch):
    (tmp_path / 'unused.pth').write_text('import definitely_not_a_real_dependency\n')
    monkeypatch.setenv('JWST_LEARNING_PACKAGES', str(tmp_path))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    previous = list(sys.path)
    assert dependencies.enable_learning_packages() == tmp_path.resolve()
    dependencies.enable_learning_packages()
    assert sys.path == [*previous, str(tmp_path.resolve())]


def test_api_import_does_not_import_training_dependencies():
    code = ('import sys,json; import interface.learning_tasks; '
            'print(json.dumps({n:n in sys.modules for n in ["torch","optuna"]}))')
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[2], timeout=20)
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


def test_fixed_training_and_dagger_do_not_require_optuna(monkeypatch):
    calls = []
    def load(name):
        calls.append(name)
        return SimpleNamespace(__version__='fixture', __file__=name)
    monkeypatch.setattr(dependencies.importlib, 'import_module', load)
    dependencies.check_learning_dependencies(['train', 'dagger', 'validate'], training_automl=False)
    assert calls == ['numpy', 'torch']


@pytest.mark.parametrize('fault', [None, 'wrong_optuna', 'old_mako', 'missing_mako',
                                  'wrong_sklearn', 'missing_scipy', 'broken_sklearn'])
def test_direct_pin_and_dependency_metadata_allow_compatible_platform_updates(tmp_path, monkeypatch, fault):
    """Compatible transitive upgrades pass; version and actual import failures stop submission."""
    requirements = tmp_path / 'requirements.txt'
    requirements.write_text('optuna==4.5.0\nscikit-learn==1.9.1\n')
    monkeypatch.setattr(dependencies, 'REQUIREMENTS', requirements)
    imported = []
    def load(name):
        imported.append(name)
        if name == 'sklearn' and fault == 'broken_sklearn':
            raise OSError('scikit-learn native module cannot load')
        return SimpleNamespace(__version__='fixture', __file__=name)
    monkeypatch.setattr(dependencies.importlib, 'import_module', load)
    packages = {
        'optuna': ('4.4.0' if fault == 'wrong_optuna' else '4.5.0', ['alembic>=1.5.0', 'sqlalchemy>=1.4.2']),
        'scikit-learn': ('1.8.0' if fault == 'wrong_sklearn' else '1.9.1', ['scipy>=1.10.0', 'joblib>=1.3.0']),
        'scipy': ('1.17.0', []),
        'joblib': ('1.5.3', []),
        'alembic': ('1.20.0', ['Mako>=1.1.0']),
        'mako': ('1.0.0' if fault == 'old_mako' else '1.4.3', []),
        'sqlalchemy': ('2.1.1', ['greenlet>=3; extra == "asyncio"']),
    }
    def distribution(name):
        if name not in packages or (name == 'mako' and fault == 'missing_mako') or (
                name == 'scipy' and fault == 'missing_scipy'):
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
        assert result['versions']['scikit-learn'] == '1.9.1'
        assert result['versions']['scipy'] == '1.17.0'
        assert set(imported) == {'numpy', 'torch', 'optuna', 'sklearn'}
        assert result['locations']['sqlalchemy'] == '/shared/sqlalchemy'
        assert 'greenlet' not in result['versions']


@pytest.mark.parametrize('fault', ['missing_metadata', 'missing_import', 'broken_native', 'wrong_abi'])
def test_dependency_failure_is_durable_before_any_gpu_measurement(tmp_path, monkeypatch, fault):
    """Exercise the real preflight: installed metadata alone never qualifies an analysis dependency."""
    from launchers import run_gpu_task as launcher
    gpu = tmp_path / 'gpu'
    gpu.mkdir()
    atomic_json(tmp_path / 'request.json', {'stages': ['optimize'], 'inputs': {},
                                           'settings': {'training_automl': True}})
    atomic_json(gpu / 'request.json', {'kind': 'learning', 'root': str(tmp_path), 'project': str(tmp_path),
                                      'request_path': str(tmp_path / 'request.json'), 'minutes': 100})
    monkeypatch.setattr(launcher.signal, 'signal', lambda *args: None)
    requirements = tmp_path / 'requirements.txt'
    requirements.write_text('optuna==4.5.0\nscikit-learn==1.9.1\n')
    monkeypatch.setattr(dependencies, 'REQUIREMENTS', requirements)
    def distribution(name):
        if name == 'scikit-learn' and fault == 'missing_metadata':
            raise dependencies.metadata.PackageNotFoundError(name)
        return SimpleNamespace(version={'optuna': '4.5.0', 'scikit-learn': '1.9.1'}[name],
                               requires=[], locate_file=lambda _: '/test-only/' + name)
    def load(name):
        if name == 'sklearn':
            error = {'missing_import': ImportError, 'broken_native': OSError, 'wrong_abi': ValueError}[fault]
            raise error('scikit-learn import failed')
        return SimpleNamespace(__version__='fixture', __file__=name)
    monkeypatch.setattr(dependencies.metadata, 'distribution', distribution)
    monkeypatch.setattr(dependencies.importlib, 'import_module', load)
    monkeypatch.setattr(launcher, 'prepare_plan', lambda *args, **kwargs: pytest.fail('GPU sample submitted'))
    with pytest.raises(RuntimeError, match='scikit-learn'):
        launcher.coordinate(gpu / 'request.json')
    assert read_json(gpu / 'status.json')['state'] == 'failed'
    assert read_json(tmp_path / 'progress.json')['completed_stages'] == []
    assert 'scikit-learn' in read_json(tmp_path / 'progress.json')['error']
    assert not (gpu / 'optimize').exists()


def test_direct_workflow_checks_dependencies_before_algorithm(tmp_path, monkeypatch):
    from launchers import run_bc_workflow as launcher
    monkeypatch.setenv('SLURM_JOB_ID', 'fixture')
    atomic_json(tmp_path / 'request.json', {'stages': ['train']})
    def fail(stages, **kwargs):
        raise RuntimeError('missing dependency fixture')
    monkeypatch.setattr(launcher, 'check_learning_dependencies', fail)
    monkeypatch.setattr(launcher, 'run_workflow', lambda *a, **k: pytest.fail('Algorithm started'))
    with pytest.raises(RuntimeError, match='missing dependency'):
        launcher.main(['--request', str(tmp_path / 'request.json')])


@pytest.mark.parametrize('enabled', [None, False, True])
def test_managed_workflow_binds_bc_handoff_root_without_creating_outputs(tmp_path, monkeypatch, enabled):
    from launchers import run_bc_workflow as launcher
    from interface.task_storage import TaskStorage

    monkeypatch.setenv('SLURM_JOB_ID', 'fixture')
    store = TaskStorage(tmp_path)
    task_id, directory = store.create('learning', 'bc_pipeline')
    path = directory / 'request.json'
    atomic_json(path, {'id': task_id, 'stages': ['validate'], 'storage_root': str(tmp_path), 'entrypoint': 'cli',
                      'settings': {} if enabled is None else {'u2_handoff': enabled}})
    monkeypatch.setattr(launcher, 'check_learning_dependencies', lambda *args, **kwargs: {'ready': True})
    runners = []
    monkeypatch.setattr(launcher, 'run_workflow',
                        lambda *args, services, **kwargs: runners.append(services.runner_factory({})))
    assert launcher.main(['--request', str(path)]) == 0
    assert runners[0].handoff_root == tmp_path / 'group2/optionA/u2_handoff/bc' / task_id
    assert runners[0].task_directory == directory
    assert runners[0].u2_handoff is (enabled is True)
    assert not (tmp_path / 'group2').exists()
