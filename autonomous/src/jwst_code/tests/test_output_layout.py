"""Per-run images, cross-run retention and existing-result compatibility."""

import csv
import json
import os
from pathlib import Path
import subprocess

import pytest

from autonomous.run_autonomous import build_parser, _configure_output_paths
from autonomous.evaluation.recorder import atomic_json
from interface_group2.group2_storage import Group2Storage, run_archives
from test_group2_live import store_pair
from test_web_manager import manager, start


def capture(scope, run, *, cadence=10, keep=3, episode=1, archive=True):
    storage = Group2Storage(scope/run/'group2_capture', retention_root=scope,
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
    child = manager.root/first_id/'group1'
    (child/'telemetry.csv').write_text('step,reward\n1,10\n')
    atomic_json(child/'manifest.json', {'runtime':{'group2_capture':{'output':first_id}}})
    storage = capture(manager.root, first_id, keep=1)
    assert manager.latest_pair(first_id)['record']['run_id'] == first_id
    storage.close()
    assert manager.latest_pair(first_id)['record']['run_id'] == first_id
    manager.poll()
    second = start(manager, scene='group1')
    second_id = second['id']
    atomic_json(manager.root/second_id/'group1/manifest.json', {'runtime':{'group2_capture':{'output':second_id}}})
    storage = capture(manager.root, second_id, keep=1)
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
    assert Path(args.out_dir).parent == tmp_path/'out/runs'
    assert Path(args.group2_storage_root) == Path(args.out_dir)/'group2_capture'
    assert Path(args.group2_retention_root) == tmp_path/'out/runs'
    args = build_parser().parse_args(['--out-dir',str(tmp_path/'custom'), '--run-id','custom',
                                     '--group2-storage-root',str(tmp_path/'legacy')])
    _configure_output_paths(args)
    assert Path(args.out_dir) == tmp_path/'custom'
    assert Path(args.group2_storage_root) == tmp_path/'legacy'
    assert not args.group2_retention_root
