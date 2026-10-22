"""Managed task IDs, classified outputs and legacy lookup without native GPU work."""
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.evaluation.artifact_io import atomic_json
from interface import cli_runtime as cli, task_storage
from interface.flight_tasks import FlightTasks
from interface.learning_tasks import LearningTasks, learning_records, learning_storages
from interface.task_storage import TaskStorage


@pytest.mark.parametrize('schema', ['group3-u2-native-package-v1', 'group3-u2-native-package-v2'])
def test_handoff_catalog_reads_only_existing_delivery_manifests(tmp_path, schema):
    store = TaskStorage(tmp_path)
    task_id = '20261003_1200_bc_pipeline_1234'
    assert store.handoff_packages(task_id) == [] and not tmp_path.joinpath('group2').exists()
    root = store.handoff_root(task_id)
    package = root / 'dagger/round_01/flights/workers/case_00000'
    atomic_json(package / 'manifest.json', {'package_schema': schema,
                'status': 'completed', 'finalized': True})
    atomic_json(package / 'flight_records/manifest.json', {'status': 'not a delivery package'})
    (root / 'validate').mkdir()
    (root / 'validate/manifest.json').write_text('{broken', encoding='utf-8')
    records = store.handoff_packages(task_id)
    assert len(records) == 2
    assert records[0] == {'path': str(package), 'relative_path': 'dagger/round_01/flights/workers/case_00000',
                          'option': 'optionA', 'layout': 'current',
                          'stage': 'dagger', 'status': 'completed', 'finalized': True, 'error': ''}
    assert records[1]['stage'] == 'validate' and records[1]['status'] == 'unavailable'
    assert records[1]['error']
    assert store.handoff_packages('a' * 32) == []


@pytest.mark.parametrize('schema', ['group3-u2-native-package-v1', 'group3-u2-native-package-v2'])
def test_flight_api_exposes_existing_parallel_delivery_index(manager, schema):
    task_id, directory = manager.storage.create('flight', 'scripted_headless')
    atomic_json(directory / 'comparison.json', {'id': task_id, 'children': []})
    assert manager.get(task_id)['handoff_packages'] == []
    root = manager.storage.handoff_root(task_id)
    atomic_json(root / 'manifest.json', {'schema': 'group3-u2-collection-v1',
                'status': 'failed', 'finalized': True, 'error': 'A worker failed'})
    atomic_json(root / 'episode_00001/manifest.json', {'package_schema': schema,
                'status': 'completed', 'finalized': True})
    records = manager.get(task_id)['handoff_packages']
    assert len(records) == 2 and records[0]['error'] == 'A worker failed'
    assert records[1]['path'] == str(root / 'episode_00001')


def test_minute_ids_retry_collisions_without_overwriting(tmp_path, monkeypatch):
    """Two starts in the same minute remain distinct even when their first random suffix collides."""
    monkeypatch.setattr(task_storage, "datetime", SimpleNamespace(
        now=lambda timezone: datetime(2026, 10, 1, 21, 30, 59, tzinfo=timezone)))
    suffixes = iter([4827, 4827, 6193])
    monkeypatch.setattr(task_storage.secrets, "randbelow", lambda _: next(suffixes))
    store = TaskStorage(tmp_path / "cli", layout="cli")
    assert not store.root.exists()
    first, folder = store.create("learning", "bc_train")
    (folder / "marker.txt").write_text("keep")
    second, other = store.create("learning", "bc_train")
    assert first == "20261001_2130_bc_train_4827"
    assert second == "20261001_2130_bc_train_6193"
    assert folder.parent == other.parent == store.root / 'bc/learning'
    assert (folder / "marker.txt").read_text() == "keep"


@pytest.mark.parametrize("policy", ["scripted", "bc", "ppo"])
@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_classified_and_flat_layouts_share_id_lookup(tmp_path, policy, mode):
    """A reader of the same root can locate either launch layout by ID without knowing the mode."""
    cli_store = TaskStorage(tmp_path, layout="cli")
    dashboard = TaskStorage(tmp_path)
    task_id, folder = cli_store.create("flight", f"{policy}_{mode}")
    atomic_json(folder / "comparison.json", {"id": task_id})
    prefix = tmp_path / policy if policy == 'scripted' else tmp_path / policy / 'flights'
    assert folder == prefix / 'cli' / mode / task_id
    assert dashboard.directory(task_id, "flight") == folder
    assert list(dashboard.records("flight")) == [folder / "comparison.json"]
    flat_id, flat = dashboard.create("flight", f"{policy}_{mode}")
    assert flat == prefix / 'dashboard' / mode / flat_id
    assert cli_store.directory(flat_id, "flight") == flat


def test_legacy_records_and_artifact_registries_remain_readable(tmp_path):
    """Old IDs, absolute artifact paths and both registry locations survive the new layout."""
    store = TaskStorage(tmp_path, layout="cli")
    flight_id, learning_id = "a" * 32, "b" * 32
    atomic_json(tmp_path / flight_id / "comparison.json", {"id": flight_id})
    atomic_json(tmp_path / "learning" / learning_id / "request.json", {"id": learning_id, "created_at": 5})
    new_id, folder = store.create("learning", "bc_pipeline")
    atomic_json(folder / "request.json", {"id": new_id, "created_at": 2})
    assert store.directory(flight_id, "flight") == tmp_path / flight_id
    assert store.directory(learning_id, "learning") == tmp_path / "learning" / learning_id
    assert len(list(store.records("learning"))) == 2
    storages = learning_storages(tmp_path, layout="cli", history_roots=[])
    assert [item["id"] for item in learning_records(storages)] == [learning_id, new_id]
    assert store.artifact_registries() == [tmp_path / 'bc/learning/artifacts.json',
                                         tmp_path / 'learning/artifacts.json', tmp_path / 'headless/bc/artifacts.json']


@pytest.mark.parametrize("value", ["../outside", "/absolute", "a" * 31, "20261001_2130_bc_train_4827/other", None])
def test_invalid_ids_cannot_escape_task_root(tmp_path, value):
    with pytest.raises(ValueError):
        TaskStorage(tmp_path).directory(value, "learning")


def test_duplicate_copies_are_not_arbitrarily_controlled(tmp_path):
    store = TaskStorage(tmp_path, layout="cli")
    task_id, folder = store.create("flight", "scripted_headless")
    (tmp_path / task_id).mkdir()
    with pytest.raises(ValueError, match="Ambiguous"):
        store.directory(task_id, "flight")


def test_classified_path_rejects_symlink_parent(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "cli"
    root.mkdir()
    try:
        (root / 'scripted').symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symbolic links is unavailable")
    with pytest.raises(ValueError, match="link"):
        TaskStorage(root, layout="cli").create("flight", "scripted_headless")
    assert not list(outside.iterdir())


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_cli_submission_control_and_outputs_follow_classified_layout(manager, tmp_path, monkeypatch, capsys, mode):
    """Exercise real CLI managers and their scheduler arguments, with only Slurm transport replaced."""
    root = tmp_path / "cli"
    created = []

    def factory(path, **kwargs):
        instance = FlightTasks(path, execute=manager.execute, **kwargs)
        monkeypatch.setattr(instance.backend, "capabilities", lambda: {"slurm": True})
        monkeypatch.setattr(instance.backend, "enable_existing_allocation", lambda: None)
        monkeypatch.setattr(instance.backend, "query_job", lambda _: "PENDING")
        created.append(instance)
        return instance

    monkeypatch.setattr(cli, "FlightTasks", factory)
    assert cli.execute_cli(["--mode", mode, "--output", str(root), "--group2-factory-root", str(tmp_path)]) == 0
    capsys.readouterr()
    task = created[0].list()[0]
    folder = root / 'scripted/cli' / mode / task['id']
    assert Path(task["directory"]) == folder and (folder / "comparison.json").is_file()
    assert not (root / "learning").exists() and not (root / "headless/bc").exists()
    command, options = next(call for call in manager.calls if call[0][0] == "sbatch")
    assert Path(options["env"]["OUT_DIR"]) == folder / "metrics"
    assert Path(options['env']['GROUP2_STORAGE_ROOT']) == root / 'group2/optionA/auto_capture' / task['id']
    assert Path(options['env']['GROUP2_RETENTION_ROOT']) == root / 'group2/optionA/auto_capture'
    assert Path(options['env']['GROUP2_MANUAL_STORAGE_ROOT']) == root / 'group2/optionA/manual_capture' / task['id']
    assert "--partition=" + ("interactive" if mode == "webrtc" else "batch") in command
    assert cli.execute_cli(["--output", str(root), "--status", task["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(folder)
    assert cli.execute_cli(["--output", str(root), "--command", "stop", "--run-id", task["id"]]) == 0
    assert len([call for call in manager.calls if call[0][0] == "sbatch"]) == 1


@pytest.mark.parametrize("pipeline", [False, True])
def test_learning_submit_and_registry_use_shared_bc_learning(manager, monkeypatch, capsys, pipeline):
    manager.storage = TaskStorage(manager.root, layout="cli")
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    learning = LearningTasks(manager)
    item = learning.start({"stage": "optimize", "run_all": pipeline,
                           "settings": {"wall_time_override": True, "wall_minutes": 60}})
    folder = manager.root / 'bc/learning' / item['id']
    assert ("_bc_pipeline_" if pipeline else "_bc_optimize_") in item["id"]
    assert item["directory"] == str(folder)
    assert (folder / "request.json").is_file() and not (manager.root / "learning").exists()
    assert not any((folder / stage).exists() for stage in ("collect", "train", "validate"))
    assert learning.overview()["tasks"][0]["id"] == item["id"]
    # The CLI reads the same timing history as the manager that submitted the task.
    assert learning_records(learning_storages(manager.root, layout="cli"))[0]["id"] == item["id"]
    assert learning_records(learning.storages)[0]["id"] == item["id"]
    argv, options = next(call for call in manager.calls if call[0][0] == "sbatch")
    assert Path(options["env"]["BC_WORKFLOW_REQUEST"]) == folder / "request.json"
    monkeypatch.setattr(cli, "FlightTasks", lambda _, **kwargs: manager)
    assert cli.execute_cli(["--output", str(manager.root), "--status", item["id"], "--task-type", "learning"]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(folder)


def test_active_flight_blocks_other_cli_categories(manager, monkeypatch):
    """Directory classification must not bypass the common root's active-task protection."""
    manager.storage = TaskStorage(manager.root, layout="cli")
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    manager.start({"stream": False, "capture": {"enabled": False}})
    with pytest.raises(ValueError, match="Finish the current run"):
        manager.start({"stream": True, "capture": {"enabled": False}})
    with pytest.raises(ValueError, match="Stop the active flight"):
        LearningTasks(manager).start({"stage": "optimize"})
    assert len([call for call in manager.calls if call[0][0] == "sbatch"]) == 1


def test_default_roots_and_old_dashboard_status_fallback(tmp_path, monkeypatch, capsys):
    """Old default-root task commands still work, without creating the new default CLI directory."""
    root = tmp_path / "cli"
    old_root = tmp_path / "jwst_dashboard"
    monkeypatch.setenv("JWST_CLI_ROOT", str(root))
    monkeypatch.setenv("JWST_DASHBOARD_ROOT", str(old_root))
    assert cli.default_cli_output_root() == str(old_root)
    legacy_id = "c" * 32
    atomic_json(old_root / legacy_id / "comparison.json", {"id": legacy_id, "created_at": 1, "children": []})
    assert cli.execute_cli(["--status", legacy_id]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(old_root / legacy_id)
    assert not root.exists()
    monkeypatch.delenv("JWST_CLI_ROOT")
    monkeypatch.delenv('JWST_DASHBOARD_ROOT')
    monkeypatch.setattr(task_storage, 'SCRATCH_ROOT', tmp_path)
    if cli.sys.platform == "linux":
        assert cli.default_cli_output_root() == str(tmp_path / task_storage.current_user() / 'jwst_output')
    else:
        assert Path(cli.default_cli_output_root()) == Path(cli.__file__).resolve().parents[1] / 'output'


@pytest.mark.parametrize('scratch_present', [True, False])
def test_linux_default_uses_workstation_scratch_only_when_it_exists(tmp_path, monkeypatch, scratch_present):
    """A Linux PC without /data/scratch keeps results in the project's output folder; overrides still win."""
    scratch, project = tmp_path / 'scratch', tmp_path / 'project'
    if scratch_present:
        scratch.mkdir()
    monkeypatch.setattr(task_storage, 'SCRATCH_ROOT', scratch)
    monkeypatch.setattr(task_storage, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(task_storage, 'current_user', lambda: 'member' if scratch_present
                        else pytest.fail('The project fallback must not need an account name'))
    expected = scratch / 'member/jwst_output' if scratch_present else project / 'output'
    assert task_storage.default_output_root(project, environ={}) == str(expected)
    for name in ('JWST_OUTPUT_ROOT', 'JWST_DASHBOARD_ROOT', 'JWST_CLI_ROOT'):
        assert task_storage.default_output_root(project, environ={name: '/chosen/root'}) == '/chosen/root'
    assert not (scratch / 'member').exists() and not project.exists()


def test_model_publication_preserves_bundle_lineage_and_status_separation(tmp_path):
    """Publishing retains the source/candidates and makes validation metadata independent of model identity."""
    from autonomous.behavior_cloning.workflow import artifact_reference, verify_reference

    store = TaskStorage(tmp_path)
    task_id, task = store.create('learning', 'bc_train')
    source = task / 'train'
    source.mkdir()
    (source / 'policy.pt').write_bytes(b'fixture-weights')
    atomic_json(source / 'training_report.json', {'history': [1, 0.5]})
    atomic_json(source / 'bc_run_config.json', {'controller': 'bc', 'checkpoint': str(source / 'policy.pt')})
    atomic_json(source / 'automl_search.json', {'state': 'completed', 'shortlist': []})
    published = store.publish_model(source, stage='train', task_id=task_id)
    assert list(store.models()) == [published]
    assert published.parent == tmp_path / 'bc/model'
    assert json.loads((published / 'bc_run_config.json').read_text())['checkpoint'] == str(published / 'policy.pt')
    assert json.loads((published / 'automl_search.json').read_text())['candidate_root'] == str(source / 'candidates')
    assert (source / 'policy.pt').read_bytes() == b'fixture-weights'
    assert store.publish_model(source, stage='train', task_id=task_id) == published
    reference = artifact_reference('model', published)
    comparison = task / 'validate/comparison.json'
    atomic_json(comparison, {'qualified': False})
    store.record_model_validation(published, comparison, False)
    assert verify_reference(reference) == published
    assert json.loads((published / 'model_info.json').read_text())['validation_status'] == 'failed'
    compatibility = task / 'cpu_compatibility/comparison.json'
    atomic_json(compatibility, {'purpose': 'cpu_compatibility', 'flight_backend': 'process', 'qualified': True})
    before = (published / 'training_report.json').read_bytes()
    store.record_model_validation(published, compatibility, True)
    info = json.loads((published / 'model_info.json').read_text())
    assert info['validation_status'] == 'failed' and info['validation_comparison'] == str(comparison)
    assert info['validations']['cpu_compatibility']['process']['status'] == 'qualified'
    assert (published / 'training_report.json').read_bytes() == before
    # Region checks record their own purpose slots that the verification status reads; qualification stays unchanged.
    for purpose, qualified in (('region_static', True), ('region_dynamic', False)):
        receipt = task / f'validate/{purpose}_check.json'
        atomic_json(receipt, {'purpose': purpose, 'flight_backend': 'process', 'qualified': qualified})
        store.record_model_validation(published, receipt, qualified)
        store.record_model_validation(source, receipt, qualified)          # an imported model stays immutable
    info = json.loads((published / 'model_info.json').read_text())
    assert info['validations']['region_static']['process']['status'] == 'qualified'
    assert info['validations']['region_dynamic']['process'] == {
        'status': 'failed', 'comparison': str(task / 'validate/region_dynamic_check.json'),
        'validated_at': info['validations']['region_dynamic']['process']['validated_at']}
    assert info['validation_status'] == 'failed' and info['validation_comparison'] == str(comparison)
    assert (published / 'training_report.json').read_bytes() == before
    unknown = task / 'validate/other_check.json'
    atomic_json(unknown, {'purpose': 'region_other', 'flight_backend': 'process'})
    with pytest.raises(ValueError, match='unsupported purpose'):
        store.record_model_validation(published, unknown, True)
    store.record_model_validation(source, compatibility, True)
    assert not (source / 'model_info.json').exists()
    (source / 'policy.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='already owns'):
        store.publish_model(source, stage='train', task_id=task_id)


def test_capture_and_model_paths_reject_escape_and_non_scripted_captures(tmp_path):
    store = TaskStorage(tmp_path)
    run_id, _ = store.create('flight', 'scripted_headless')
    assert store.capture_root(run_id) == tmp_path / 'group2/optionA/auto_capture' / run_id
    assert store.capture_root(run_id, 'manual_capture') == tmp_path / 'group2/optionA/manual_capture' / run_id
    assert store.handoff_root(run_id) == tmp_path / 'group2/optionA/u2_handoff/scripted' / run_id
    bc_id = run_id.replace('scripted', 'bc')
    assert store.handoff_root(bc_id) == tmp_path / 'group2/optionA/u2_handoff/bc' / bc_id
    learning_id, _ = store.create('learning', 'bc_dagger')
    assert store.handoff_root(learning_id) == tmp_path / 'group2/optionA/u2_handoff/bc' / learning_id
    for bad in ('../escape', run_id.replace('scripted', 'bc'), run_id + '_group1'):
        with pytest.raises(ValueError):
            store.capture_root(bad)
    for bad in ('../escape', run_id.replace('scripted', 'ppo'), run_id + '_group1'):
        with pytest.raises(ValueError):
            store.handoff_root(bad)
    assert not (tmp_path / 'group2').exists()


def test_history_across_old_roots_remains_readable_while_new_tasks_use_shared_root(tmp_path, monkeypatch):
    """Old Dashboard/CLI records stay in place and are not rewritten or selected as new destinations."""
    current, dashboard, cli_root = (tmp_path / name for name in ('jwst_output', 'jwst_dashboard', 'cli'))
    monkeypatch.setattr(TaskStorage, 'history_roots', property(lambda self: [current, dashboard, cli_root]))
    store = TaskStorage(current, layout='cli')
    old_dashboard = 'a' * 32
    old_cli = '20261001_2130_scripted_headless_1234'
    paths = [dashboard / old_dashboard / 'comparison.json',
             cli_root / 'headless/scripted' / old_cli / 'comparison.json']
    for task_id, path in zip((old_dashboard, old_cli), paths, strict=True):
        atomic_json(path, {'id': task_id})
    before = {path: path.read_bytes() for path in paths}
    assert set(store.records('flight')) == set(paths)
    assert store.directory(old_cli, 'flight') == paths[1].parent
    assert store.history_boundary(paths[0]) == dashboard
    new_id, folder = store.create('flight', 'scripted_headless')
    assert folder == current / 'scripted/cli/headless' / new_id
    assert {path: path.read_bytes() for path in paths} == before
def test_handoff_catalog_preserves_central_and_run_local_history(tmp_path):
    """New defaults do not relocate existing U2 data or hide older task identities."""
    store = TaskStorage(tmp_path)
    run_id, directory = store.create('flight', 'scripted_headless')
    roots = [store.handoff_root(run_id), tmp_path / 'group2/u2_handoff/scripted' / run_id,
             directory / 'u2_handoff']
    for root in roots:
        atomic_json(root / 'manifest.json', {'package_schema': 'group3-u2-native-package-v2',
                                          'status': 'completed', 'finalized': True})
    records = store.handoff_packages(run_id)
    assert {item['path'] for item in records} == {str(root) for root in roots}
    assert [item['option'] for item in records] == ['optionA', None, None]
    assert not (tmp_path / 'group2/optionB').exists()
    legacy_id = 'a' * 32
    atomic_json(tmp_path / legacy_id / 'u2_handoff/manifest.json',
                {'package_schema': 'group3-u2-native-package-v1', 'finalized': True})
    assert store.handoff_packages(legacy_id)[0]['layout'] == 'legacy'


def test_group2_default_path_helper_is_read_only_and_rejects_escape(tmp_path):
    paths = task_storage.group2_run_paths(tmp_path, 'standalone-flight', 'bc')
    assert paths['u2_handoff'] == tmp_path / 'group2/optionA/u2_handoff/bc/standalone-flight'
    assert not list(tmp_path.iterdir())
    for run_id in ('../other', 'a/b', 'a\\b', '..', ''):
        with pytest.raises(ValueError):
            task_storage.group2_run_paths(tmp_path, run_id)
    with pytest.raises(ValueError):
        task_storage.group2_run_paths(tmp_path, 'run', option='../other')


