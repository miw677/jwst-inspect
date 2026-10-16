"""Tests corresponding to integration/test_output_layout.py."""

from autonomous.evaluation.artifact_io import atomic_json
from interface.flight_tasks import FlightTasks
from interface.group2.group2_storage import Group2Storage
from interface.group2.group2_storage import run_archives
from interface.isaac.isaac_simulation_adapter import _configure_output_paths
from launchers.run_autonomous import build_parser
from pathlib import Path
from tests.helpers import start
from tests.helpers import store_pair as store_legacy_pair
import csv
import json
import os
import pytest
import subprocess


def store_pair(storage, step):
    """Keep legacy fixture coverage and provide recorded camera/GT evidence for the new delivery layout."""
    if not storage.delivery_option:
        return store_legacy_pair(storage, step)
    import numpy as np
    from PIL import Image
    from interface.group2.component_gt import write_component_gt
    from tests.interface.group2.test_option_storage import capture_record

    pending = storage.prepare_frame()
    record = capture_record(frame=step, step=step, episode=storage.episode['episode_id'])
    record.update(seed=storage.episode['seed'], capture_run_id=storage.episode['run_id'], run_id=storage.episode['run_id'],
                  source_flight_id=storage.root.name)
    for name in ('rt', 'pt'):
        Image.new('RGB', (4, 3), (step % 256, 40, 50)).save(pending / f'{name}.png')
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    gt = write_component_gt(pending, pixels, {'(0, 0, 0, 255)': {'class': 'BACKGROUND'}},
                            frame_id=step, resolution=(4, 3))
    record.update({key: value for key, value in gt.items() if key != 'files'})
    return storage.commit_pair(record, realtime_rgb=pending / 'rt.png', pathtraced_rgb=pending / 'pt.png',
                               **gt['files'])


def test_new_run_separates_metrics_logs_and_images(manager):
    item = start(manager, scene='simple')
    child = item['children'][0]
    root = manager.storage.directory(item['id'], 'flight')
    assert child['result_layout'] == 'metrics'
    assert manager.backend.output_folder(root, child) == root/'metrics'
    assert not (root/'simple').exists()
    argv, options = next(c for c in manager.calls if c[0][0] == 'sbatch')
    assert options['env']['OUT_DIR'] == str(root/'metrics')
    assert options['env']['GROUP2_STORAGE_ROOT'] == str(manager.root/'group2/optionA/auto_capture'/item['id'])
    assert '--output='+str(root/'worker.log') in argv
    (root/'worker.log').write_text('worker ready')
    assert manager.artifact_path(item['id'], 'simple', 'worker.log') == root/'worker.log'

def test_old_scene_directory_remains_readable_without_migration(tmp_path):
    run_id = 'c'*32
    folder = tmp_path/run_id/'group1'
    folder.mkdir(parents=True)
    (folder/'telemetry.csv').write_text('step,reward\n1,10\n')
    atomic_json(folder/'status.json', {'state':'completed', 'saved_rows':1})
    atomic_json(folder.parent/'comparison.json', {
        'id':run_id, 'created_at':1, 'children':[
            {'scene':'group1', 'id':run_id+'_group1', 'state':'completed', 'job_id':'123'}]})
    manager = FlightTasks(tmp_path)
    assert manager.get(run_id)['children'][0]['status']['saved_rows'] == 1
    assert manager.artifact_path(run_id, 'group1', 'telemetry.csv') == folder/'telemetry.csv'
    assert not (folder.parent/'metrics').exists()


@pytest.mark.parametrize('layout', ['cli', 'dashboard'])
def test_result_views_and_downloads_share_gate_and_regional_artifacts(tmp_path, layout):
    """CLI and Dashboard expose the same saved verdict, visit ledger and geometry evidence."""
    run_id = 'd' * 32
    folder = tmp_path / run_id / 'group1'
    folder.mkdir(parents=True)
    atomic_json(folder.parent / 'comparison.json', {
        'id': run_id, 'created_at': 1, 'children': [
            {'scene': 'group1', 'id': run_id + '_group1', 'state': 'completed', 'job_id': '123'}]})
    gate = {'schema': 'jwst-gate-v2', 'run_id': run_id, 'sections': {'regional': {'status': 'passed'}}}
    tasks = {'schema': 'jwst-inspection-tasks-v2', 'run_id': run_id,
             'tasks': [{'episode_id': 1, 'inspection_task_id': 1}]}
    atomic_json(folder / 'manifest.json', {'run_id': run_id})
    atomic_json(folder / 'gate.json', gate)
    atomic_json(folder / 'inspection_tasks.json', tasks)
    payloads = {'telemetry.jsonl': b'{"step":1}\n', 'propellant_ledger.csv': b'step,fuel\n1,0.1\n',
                'surface_samples.json': b'{"sample_count":4096}', 'surface_samples.npz': b'geometry'}
    for name, data in payloads.items():
        (folder / name).write_bytes(data)
    manager = FlightTasks(tmp_path, layout=layout)
    child = manager.get(run_id)['children'][0]
    assert child['gate'] == gate and child['inspection_tasks'] == tasks
    assert set(child['available_artifacts']) == set(payloads) | {'gate.json', 'inspection_tasks.json', 'manifest.json'}
    for name, data in payloads.items():
        assert manager.artifact_path(run_id, 'group1', name).read_bytes() == data
    with pytest.raises(FileNotFoundError, match='not yet available'):
        manager.artifact_path(run_id, 'group1', 'episodes.csv')
    with pytest.raises(ValueError, match='Invalid artifact'):
        manager.artifact_path(run_id, 'group1', '../control.json')
    atomic_json(folder / 'inspection_tasks.json', {**tasks, 'run_id': 'another-flight'})
    with pytest.raises(ValueError, match='history run_id differs'):
        manager.get(run_id)
    atomic_json(folder / 'inspection_tasks.json', tasks)
    atomic_json(folder / 'gate.json', {**gate, 'run_id': 'another-flight'})
    with pytest.raises(ValueError, match='Gate run_id differs'):
        manager.get(run_id)


def capture(scope, run, *, cadence=10, keep=3, episode=1, archive=True, central=False):
    image_root = scope/run if central else scope/run/'group2_capture'
    storage = Group2Storage(image_root, retention_root=scope,
                            cadence_steps=cadence, keep_episodes=keep, archive_enabled=archive)
    storage.begin_episode(episode=episode, seed=1, run_id=run)
    store_pair(storage, 0)
    return storage

def test_flat_episodes_keep_each_cadence_across_runs_without_removing_results(tmp_path):
    scope = tmp_path/'jwst_dashboard'
    for cadence, keep in [(1, 1), (10, 3), (50, 4), (100, 5)]:
        for index in range(6):
            run = f'run_{cadence}_{index}'
            results = scope/run/'group1'
            results.mkdir(parents=True)
            (results/'telemetry.csv').write_text('numerical results\n')
            storage = capture(scope, run, cadence=cadence, keep=keep)
            try:
                archive = storage.archive
                assert archive.parent == scope/run/'group2_capture'
                assert (archive/'episode.json').is_file()
                with (archive/'flight_data.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                assert len(rows) == 1
                assert (archive/rows[0]['rt_path']).is_file()
                assert (archive/rows[0]['pt_path']).is_file()
                assert len([v for _, v in run_archives(scope) if v['cadence_steps']==cadence]) == min(index+1, keep)
            finally:
                storage.close()
        assert (scope/f'run_{cadence}_0/group1/telemetry.csv').read_text() == 'numerical results\n'
    entries = run_archives(scope)
    assert len(entries) == 13
    assert not list(scope.glob('*/group2_capture/cadence_*'))
    assert len(list(scope.glob('*/group1/telemetry.csv'))) == 24

def test_same_run_episodes_and_capture_only_preserve_archive_counts(tmp_path):
    scope = tmp_path/'jwst_webrtc'
    storage = capture(scope, 'first', cadence=1, keep=1)
    first = storage.archive
    storage.end_episode()
    storage.begin_episode(episode=2, seed=1, run_id='first')
    assert not first.exists()  # The active episode counts even before its first image.
    store_pair(storage, 0)
    storage.close()
    second = storage.archive
    live = capture(scope, 'live_only', cadence=1, keep=1, archive=False)
    assert live.archive is None and second.is_dir()
    assert not list((scope/'live_only').rglob('flight_data.csv'))
    live.close()
    assert second.is_dir()

def test_launch_scopes_and_active_writers_are_isolated(tmp_path):
    batch = tmp_path/'jwst_batch'
    first = capture(batch, 'first', keep=1)
    archive = first.archive
    try:
        with pytest.raises(RuntimeError, match='writer'):
            capture(batch, 'second', keep=1)
        assert archive.is_dir()
        for name in ['jwst_dashboard', 'jwst_webrtc']:
            other = capture(tmp_path/name, 'first', keep=1)
            other.close()
            assert archive.is_dir()
    finally:
        first.close()
    second = capture(batch, 'second', keep=1)
    second.close()
    assert not archive.exists()
    assert all(len(run_archives(tmp_path/name))==1 for name in ['jwst_batch','jwst_dashboard','jwst_webrtc'])

def test_retention_does_not_adopt_existing_unregistered_or_legacy_images(tmp_path):
    scope = tmp_path/'jwst_dashboard'
    foreign = scope/'external/group2_capture/episode_external'
    foreign.mkdir(parents=True)
    (foreign/'episode.json').write_text('{}')
    legacy = Group2Storage(scope/'images/group1', cadence_steps=10, keep_episodes=1)
    legacy.begin_episode(episode=1, seed=1, run_id='old')
    store_pair(legacy, 0)
    legacy.close()
    for run in ['new1','new2']:
        storage = capture(scope, run, keep=1)
        storage.close()
    assert foreign.is_dir() and legacy.archive.is_dir()
    with pytest.raises(ValueError, match='empty image cache'):
        Group2Storage(foreign.parent, retention_root=scope)
    with pytest.raises(ValueError, match='Run image root'):
        Group2Storage(scope/'group1', retention_root=scope)

def test_invalid_registered_manifest_prevents_eviction(tmp_path):
    scope = tmp_path/'jwst_dashboard'
    first = capture(scope, 'first', keep=1)
    first.close()
    metadata = first.archive/'episode.json'
    value = json.loads(metadata.read_text())
    value['episode_key'] = '../group1'
    atomic_json(metadata, value)
    storage = Group2Storage(scope/'second/group2_capture', retention_root=scope, cadence_steps=10, keep_episodes=1)
    try:
        with pytest.raises(ValueError, match='Unrecognized episode'):
            storage.begin_episode(episode=1, seed=1, run_id='second')
        assert first.archive.is_dir()
    finally:
        storage.close()

def test_cross_run_eviction_rejects_linked_subtree(tmp_path):
    scope = tmp_path/'jwst_dashboard'
    first = capture(scope, 'first', keep=1)
    first.close()
    outside = tmp_path/'protected'
    outside.mkdir()
    (outside/'telemetry.csv').write_text('keep me')
    link = first.archive/'linked'
    if os.name == 'nt':
        result = subprocess.run(['powershell','-NoProfile','-Command',
                                 'New-Item -ItemType Junction -Path $env:TEST_ARCHIVE_LINK -Target $env:TEST_ARCHIVE_TARGET | Out-Null'],
                                env=dict(os.environ, TEST_ARCHIVE_LINK=str(link), TEST_ARCHIVE_TARGET=str(outside)),
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
    else:
        link.symlink_to(outside, target_is_directory=True)
    storage = Group2Storage(scope/'second/group2_capture', retention_root=scope, cadence_steps=10, keep_episodes=1)
    try:
        with pytest.raises(ValueError, match='links'):
            storage.begin_episode(episode=1, seed=1, run_id='second')
        assert (outside/'telemetry.csv').read_text() == 'keep me'
        assert (first.archive/'flight_data.csv').is_file()
    finally:
        if os.name == 'nt':
            os.rmdir(link)
        else:
            link.unlink()
        storage.close()

def test_dashboard_reads_per_run_pairs_before_and_after_cross_run_eviction(manager):
    first = start(manager, scene='group1')
    first_id = first['id']
    child = manager.storage.directory(first_id, 'flight')/'metrics'
    (child/'telemetry.csv').write_text('step,reward\n1,10\n')
    atomic_json(child/'manifest.json', {'runtime':{'group2_capture':{'output':first_id}}})
    scope = manager.root/'group2/optionA/auto_capture'
    storage = capture(scope, first_id, keep=1, central=True)
    assert manager.latest_pair(first_id)['record']['run_id'] == first_id
    storage.close()
    assert manager.latest_pair(first_id)['record']['run_id'] == first_id
    manager.poll()
    second = start(manager, scene='group1')
    second_id = second['id']
    second_folder = manager.storage.directory(second_id, 'flight')
    atomic_json(second_folder/'metrics/manifest.json', {'runtime':{'group2_capture':{'output':second_id}}})
    storage = capture(scope, second_id, keep=1, central=True)
    try:
        assert manager.latest_pair(first_id) is None
        assert manager.latest_pair(second_id)['record']['run_id'] == second_id
        assert (child/'telemetry.csv').is_file()
        assert manager.archives(second_id)['episodes'][0]['belongs_to_run']
        assert not manager.archives(first_id)['episodes'][0]['belongs_to_run']
        # A status file must not direct the image endpoint into another run.
        atomic_json(child/'status.json', {'state':'interrupted', 'image_root':str(storage.root)})
        assert manager.latest_pair(first_id) is None
    finally:
        storage.close()

def test_runner_defaults_and_explicit_legacy_root(tmp_path):
    args = build_parser().parse_args(['--out-dir',str(tmp_path/'out')])
    _configure_output_paths(args)
    assert Path(args.out_dir).name == 'metrics'
    assert Path(args.out_dir).parent.parent == tmp_path/'out'
    assert not (Path(args.out_dir).parent/'logs').exists()
    assert Path(args.group2_storage_root) == tmp_path / 'out/group2/optionA/auto_capture' / args.run_id
    assert Path(args.group2_retention_root) == tmp_path / 'out/group2/optionA/auto_capture'
    assert Path(args.group2_manual_storage_root) == tmp_path / 'out/group2/optionA/manual_capture' / args.run_id
    assert Path(args.u2_handoff_root) == tmp_path / 'out/group2/optionA/u2_handoff/scripted' / args.run_id
    args = build_parser().parse_args(['--out-dir',str(tmp_path/'custom'), '--run-id','custom',
                                     '--group2-storage-root',str(tmp_path/'legacy')])
    _configure_output_paths(args)
    assert Path(args.out_dir) == tmp_path/'custom'
    assert Path(args.group2_storage_root) == tmp_path/'legacy'
    assert not args.group2_retention_root


def test_runner_keeps_explicit_capture_handoff_and_manual_roots(tmp_path, monkeypatch):
    monkeypatch.setenv('JWST_OUTPUT_ROOT', str(tmp_path / 'common'))
    monkeypatch.setenv('GROUP2_MANUAL_STORAGE_ROOT', str(tmp_path / 'manual-explicit'))
    args = build_parser().parse_args(['--out-dir', str(tmp_path / 'metrics'), '--run-id', 'custom',
                                     '--group2-storage-root', str(tmp_path / 'automatic-explicit'),
                                     '--group2-retention-root', str(tmp_path / 'retention-explicit'),
                                     '--u2-handoff-root', str(tmp_path / 'handoff-explicit')])
    _configure_output_paths(args)
    assert Path(args.group2_storage_root) == tmp_path / 'automatic-explicit'
    assert Path(args.group2_retention_root) == tmp_path / 'retention-explicit'
    assert Path(args.u2_handoff_root) == tmp_path / 'handoff-explicit'
    assert not list(tmp_path.iterdir())


def test_new_delivery_discovery_downloads_and_cli_share_one_flight(manager, monkeypatch, capsys):
    """Both options and old tables remain addressable, with no duplicate episode accounting."""
    from interface import cli_runtime

    item = start(manager, scene='group1')
    run_id = item['id']
    directory = manager.storage.directory(run_id, 'flight')
    roots = [(manager.storage.capture_root(run_id), 'optionA', 'auto_capture', 'frames.csv'),
             (manager.storage.capture_root(run_id, option='optionB'), 'optionB', 'auto_capture', 'pairs.csv'),
             (manager.storage.capture_root(run_id, 'manual_capture'), 'optionA', 'manual_capture', 'labels.csv'),
             (manager.root / 'group2/auto_capture' / run_id, None, 'auto_capture', 'flight_data.csv')]
    for index, (root, option, kind, name) in enumerate(roots):
        folder = root / f'capture_{index}'
        atomic_json(folder / 'manifest.json', {'option': option})
        (folder / name).write_text('capture_id\nshared-capture\n')
        (folder / 'calibration.json').write_text('{}')
    result = manager.archives(run_id)
    packages = result['capture_packages']
    assert result['episodes'] == []
    assert {(p['option'], p['kind']) for p in packages} == {(r[1], r[2]) for r in roots}
    assert manager.get(run_id)['capture_packages'] == packages
    assert len(manager.list()) == 1
    for package in packages:
        assert len(package['deliveries']) == 1
        for file in package['deliveries'][0]['available_files']:
            assert manager.artifact_path(run_id, 'group1', file['artifact']) == Path(file['path'])
    selected = next(file for file in packages[0]['deliveries'][0]['available_files'] if file['name'] == 'frames.csv')
    monkeypatch.setattr(cli_runtime, 'FlightTasks', lambda *args, **kwargs: manager)
    assert cli_runtime.execute_cli(['--output', str(manager.root), '--archives', run_id]) == 0
    assert json.loads(capsys.readouterr().out)['capture_packages'] == packages
    assert cli_runtime.execute_cli(['--output', str(manager.root), '--artifact', run_id,
                                    '--result-file', selected['artifact']]) == 0
    assert json.loads(capsys.readouterr().out)['path'] == selected['path']
    for invalid in ('../manifest.json', 'group2/optionA/auto_capture/other/frames.csv',
                    str(directory / 'comparison.json')):
        with pytest.raises(ValueError, match='Invalid artifact'):
            manager.artifact_path(run_id, 'group1', invalid)


def test_backend_uses_old_central_capture_without_moving_it(manager):
    item = start(manager, scene='group1')
    directory = manager.storage.directory(item['id'], 'flight')
    legacy = manager.root / 'group2/auto_capture' / item['id']
    legacy.mkdir(parents=True)
    assert manager.backend.image_paths(directory, item['children'][0]) == (legacy.parent, legacy)
    assert manager.backend.manual_image_path(directory, item['children'][0]) == (
        manager.root / 'group2', manager.root / 'group2/manual_capture' / item['id'])
    assert not manager.storage.capture_root(item['id']).exists()


@pytest.mark.parametrize('legacy_layout', ['central', 'run_local'])
def test_legacy_manual_only_run_keeps_its_original_preview_root(manager, legacy_layout):
    item = start(manager, scene='group1')
    directory = manager.storage.directory(item['id'], 'flight')
    manual = (manager.root / 'group2/manual_capture' / item['id'] if legacy_layout == 'central' else
              directory / 'manual_capture')
    manual.mkdir(parents=True)
    _, selected = manager.backend.manual_image_path(directory, item['children'][0])
    assert selected == manual
    assert manager.get(item['id'])['capture_packages'][0]['layout'] == 'legacy'
    assert not manager.storage.capture_root(item['id']).exists()


@pytest.mark.parametrize('launcher', ['run_batch.sbatch', 'run_webrtc.sh'])
@pytest.mark.parametrize('explicit', [False, True])
def test_shell_default_capture_paths_match_managed_layout(launch, tmp_path, monkeypatch, launcher, explicit):
    selected = tmp_path / 'selected'
    overrides = {'OUT_DIR': '', 'RUN_OUTPUT_ROOT': selected.as_posix(), 'U2_HANDOFF_ROOT': ''}
    if explicit:
        overrides.update(GROUP2_STORAGE_ROOT=(tmp_path / 'explicit-capture').as_posix(),
                         GROUP2_RETENTION_ROOT=(tmp_path / 'explicit-retention').as_posix(),
                         U2_HANDOFF_ROOT=(tmp_path / 'explicit-handoff').as_posix())
    result, _, _, worker = launch(launcher, allocated='shard:user:4', **overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    from tests.sbatch.test_run_webrtc import _resolve_worker_run
    args, _ = _resolve_worker_run(worker)
    monkeypatch.setenv('JWST_OUTPUT_ROOT', str(selected))
    _configure_output_paths(args)
    for flag, expected in (
        ('--group2-storage-root', tmp_path / 'explicit-capture' if explicit else
         selected / 'group2/optionA/auto_capture/local-shell-test'),
        ('--group2-retention-root', tmp_path / 'explicit-retention' if explicit else
         selected / 'group2/optionA/auto_capture'),
        ('--u2-handoff-root', tmp_path / 'explicit-handoff' if explicit else
         selected / 'group2/optionA/u2_handoff/scripted/local-shell-test'),
    ):
        assert Path(getattr(args, flag[2:].replace('-', '_'))) == expected


@pytest.mark.parametrize('explicit', [False, True])
def test_headless_handoff_uses_same_default_and_honors_explicit_root(tmp_path, monkeypatch, explicit):
    from launchers.run_autonomous import _headless_handoff_collection

    monkeypatch.setenv('JWST_OUTPUT_ROOT', str(tmp_path / 'common'))
    supplied = tmp_path / 'custom' if explicit else None
    output = tmp_path / 'flight/metrics'
    with _headless_handoff_collection({'u2_handoff': True, 'controller': 'bc'}, output,
                                     [output], 'bc-flight', supplied) as paths:
        assert paths == [supplied if explicit else tmp_path / 'common/group2/optionA/u2_handoff/bc/bc-flight']
    assert not list(tmp_path.iterdir())

def test_streamed_retention_spans_runs_and_api_restart_without_crossing_owner_or_cadence(manager, monkeypatch):
    monkeypatch.setenv('USER', 'member-a')

    def start_capture():
        item = start(manager, scene='group1', stream=True)
        child = item['children'][0]
        env = [call[1]['env'] for call in manager.calls if call[0][0] == 'sbatch'][-1]
        args = build_parser().parse_args([
            '--run-id', child['id'], '--out-dir', env['OUT_DIR'],
            '--group2-storage-root', env['GROUP2_STORAGE_ROOT'],
            '--group2-retention-root', env['GROUP2_RETENTION_ROOT'],
        ])
        _configure_output_paths(args)
        folder = Path(env['OUT_DIR'])
        (folder/'telemetry.csv').write_text('step,reward\n1,10\n')
        atomic_json(folder/'manifest.json', {'runtime': {'group2_capture': {'output': child['id']}}})
        storage = Group2Storage(args.group2_storage_root, retention_root=args.group2_retention_root,
                                cadence_steps=100, keep_episodes=1)
        storage.begin_episode(episode=1, seed=1, run_id=child['id'])
        store_pair(storage, 0)
        return item, storage, folder

    first, storage, folder = start_capture()
    first_archive = storage.archive
    scope = storage.retention_root
    first_image_root = storage.root
    try:
        assert manager.latest_pair(first['id'])['record']['run_id'] == first['children'][0]['id']
    finally:
        storage.close()
    assert manager.latest_pair(first['id']) is not None  # Stopped run reads retained archive.
    other_cadence = capture(scope, 'other-cadence', cadence=50, keep=1)
    other_cadence.close()
    other_owner = capture(scope.parent/'member-b', 'foreign', cadence=100, keep=1)
    other_owner.close()
    atomic_json(folder/'status.json', {'state': 'completed'})
    manager._last_poll = 0
    manager.poll()

    second, storage, second_folder = start_capture()
    try:
        assert storage.retention_root == scope
        assert storage.root != first_image_root
        assert not first_archive.exists()
        assert other_cadence.archive.is_dir() and other_owner.archive.is_dir()
        assert len(run_archives(scope)) == 2
        assert (folder/'telemetry.csv').read_text() == 'step,reward\n1,10\n'
        assert manager.latest_pair(first['id']) is None
        assert manager.latest_pair(second['id'])['record']['run_id'] == second['children'][0]['id']
    finally:
        storage.close()
    restored = FlightTasks(manager.root, project=manager.project)
    assert restored.latest_pair(second['id']) is not None
    assert restored.latest_pair(first['id']) is None
    entries = restored.archives(second['id'])['episodes']
    assert sum(e['belongs_to_run'] for e in entries) == 1
    assert next(e for e in entries if e['belongs_to_run'])['cadence_steps'] == 100
    # Worker status cannot redirect image serving into another member's cache.
    atomic_json(second_folder/'status.json', {'state': 'completed', 'image_root': str(other_owner.root)})
    assert restored.latest_pair(second['id']) is None

def test_historical_seat_images_remain_readable_in_original_scene_folder(manager, monkeypatch):
    item = start(manager, scene='group1', stream=True)
    child = item['children'][0]
    archive = manager.root / 'old-seat-results'
    monkeypatch.setenv('JWST_SEAT_RUN_ROOT', str(archive))
    folder = archive / 'auto/member/run/group1'
    folder.mkdir(parents=True)
    child.update(backend='seat', output_dir=str(folder))
    atomic_json(manager.storage.directory(item['id'], 'flight')/'comparison.json', item)
    atomic_json(folder/'manifest.json', {'runtime': {'group2_capture': {'output': child['id']}}})
    storage = Group2Storage(folder/'group2_capture', retention_root=folder.parent,
                            cadence_steps=100, keep_episodes=1)
    try:
        storage.begin_episode(episode=1, seed=1, run_id=child['id'])
        store_pair(storage, 0)
        assert manager.latest_pair(item['id']) is not None
    finally:
        storage.close()
    restored = FlightTasks(manager.root, project=manager.project)
    assert restored.latest_pair(item['id'])['record']['run_id'] == child['id']
    assert restored.archives(item['id'])['episodes'][0]['belongs_to_run']


@pytest.mark.parametrize("layout", ["dashboard", "cli"])
def test_stream_submission_capture_root_matches_layout(manager, monkeypatch, layout):
    """Submitted capture paths must open real storage in the task's mode/policy scope."""
    from interface.task_storage import TaskStorage

    manager.storage = TaskStorage(manager.root, layout=layout)
    item = start(manager, scene="group1", stream=True)
    env = [options["env"] for argv, options in manager.calls if argv[0] == "sbatch"][-1]
    image_root = Path(env["GROUP2_STORAGE_ROOT"])
    expected_scope = manager.root / "group2/optionA/auto_capture"
    storage = Group2Storage(image_root, retention_root=env["GROUP2_RETENTION_ROOT"], cadence_steps=100)
    try:
        assert storage.retention_root == expected_scope
        assert image_root == expected_scope / item["id"]
    finally:
        storage.close()
