"""Adaptive regional viewpoints can differ between flights without changing surface sample identities."""
from copy import deepcopy
import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.evaluation.metrics import compute_gate_summary, recompute_episode_metrics
from autonomous.evaluation.recorder import _remap_regional_candidates, merge_episode_recordings
from tests.autonomous.evaluation.test_optional_regional_output import regional_geometry
from tests.autonomous.evaluation.test_three_part_gate import rows, task
from tests.helpers import recorder, row


def source_flight(root, indices, *, asset='same-asset'):
    """Record two regional rows then Total, with one final-view reference and unchanged sample geometry."""
    geometry = regional_geometry()
    geometry.provenance['target_asset_sha256'] = asset
    indices = np.asarray(indices)
    planner = SimpleNamespace(viewpoints=geometry.points[indices] + 20,
        candidate_regions=geometry.region[indices], candidate_samples=indices, aim_points=geometry.points[indices])
    saved = recorder(root)
    saved.record_surface_samples(geometry, planner)
    request = task()
    request['completion_view_rule'] = 'reached_visible_target_v1'
    request['visits'][0]['completion_view'] = dict(step=2, candidate_index=1,
        target_sample_index=int(indices[1]), distance_m=.5, target_visible=True)
    saved.begin_episode()
    for record in rows(navigation_goal_index=1):
        saved.append(record)
    saved.append(row(3, inspection_mode='total_nbv', navigation_goal_index=1,
                     coverage_fraction=.97, unique_coverage_fraction=.97))
    saved.record_inspection_tasks(1, [request])
    saved.end_episode()
    saved.finish()
    return saved.root, geometry, planner


def payload_hashes(root):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir() if path.is_file()}


def test_adaptive_union_remaps_regional_rows_history_and_gate_but_preserves_total(tmp_path):
    from qualify.runs import read_run

    first, geometry, first_planner = source_flight(tmp_path / 'first', [0, 1])
    second, _, second_planner = source_flight(tmp_path / 'second', [1, 2, 0])
    original = {source: payload_hashes(source) for source in (first, second)}
    output = tmp_path / 'merged'
    merge_episode_recordings([first, second], output)
    with np.load(output / 'surface_samples.npz', allow_pickle=False) as samples:
        np.testing.assert_array_equal(samples['position_m'], geometry.points)
        np.testing.assert_array_equal(samples['candidate_id'], np.arange(3))
        np.testing.assert_array_equal(samples['candidate_position_m'][:2], first_planner.viewpoints)
        np.testing.assert_array_equal(samples['candidate_position_m'][2], second_planner.viewpoints[1])
        np.testing.assert_array_equal(samples['candidate_sample_id'], [0, 1, 2])
    with (output / 'telemetry.csv').open(newline='', encoding='utf-8') as stream:
        csv_rows = list(csv.DictReader(stream))
    json_rows = [json.loads(line) for line in (output / 'telemetry.jsonl').read_text().splitlines()]
    assert [int(record['navigation_goal_index']) for record in csv_rows] == [1, 1, 1, 2, 2, 1]
    assert [record['navigation_goal_index'] for record in json_rows] == [1, 1, 1, 2, 2, 1]
    assert [record['episode_id'] for record in json_rows] == [1, 1, 1, 2, 2, 2]
    history = json.loads((output / 'inspection_tasks.json').read_text())['tasks']
    assert [item['visits'][0]['completion_view']['candidate_index'] for item in history] == [1, 2]
    assert [item['visits'][0]['completion_view']['target_sample_index'] for item in history] == [1, 2]
    status = json.loads((output / 'status.json').read_text())
    assert status['summaries'][1]['inspection_tasks'][0]['visits'][0]['completion_view']['candidate_index'] == 2
    assert status['latest']['navigation_goal_index'] == 1
    manifest = json.loads((output / 'manifest.json').read_text())
    assert [item['candidate_ids'] for item in manifest['regional_candidate_id_maps']] == [[0, 1], [1, 2, 0]]
    assert manifest['runtime']['surface_samples']['candidate_count'] == 3
    gate = json.loads((output / 'gate.json').read_text())
    assert gate['sections']['regional']['passed']
    rebuilt = recompute_episode_metrics(output / 'telemetry.csv')
    assert rebuilt[1]['inspection_tasks'][0]['visits'][0]['completion_view']['candidate_index'] == 2
    offline = compute_gate_summary(rebuilt, standoff_target_m=15, min_episodes=1,
                                   coverage_target=.95, require_abort_episode=False)
    assert offline['sections']['regional'] == gate['sections']['regional']
    qualification = read_run(output)
    assert qualification.artifact_errors == []
    assert qualification.surface_sample_count == 4096
    assert qualification.inspection_tasks[1]['visits'][0]['completion_view']['candidate_index'] == 2
    assert {source: payload_hashes(source) for source in (first, second)} == original

    # A subsequent merge may receive an already-unioned recording without losing its prior IDs.
    repeated = tmp_path / 'merged-again'
    merge_episode_recordings([output, second], repeated)
    repeated_tasks = json.loads((repeated / 'inspection_tasks.json').read_text())['tasks']
    assert [item['visits'][0]['completion_view']['candidate_index'] for item in repeated_tasks] == [1, 2, 2]
    with np.load(repeated / 'surface_samples.npz', allow_pickle=False) as samples:
        assert len(samples['candidate_id']) == 3
    copied = tmp_path / 'copied-merged'
    merge_episode_recordings([output], copied)
    assert 'regional_candidate_id_maps' not in json.loads((copied / 'manifest.json').read_text())
    copied_tasks = json.loads((copied / 'inspection_tasks.json').read_text())['tasks']
    assert [item['visits'][0]['completion_view']['candidate_index'] for item in copied_tasks] == [1, 2]


def test_different_asset_contract_is_still_rejected(tmp_path):
    first, _, _ = source_flight(tmp_path / 'first', [0, 1])
    second, _, _ = source_flight(tmp_path / 'second', [1, 2, 0], asset='other-asset')
    with pytest.raises(ValueError, match='identical surface sample geometry'):
        merge_episode_recordings([first, second], tmp_path / 'merged')


def test_regional_remap_preserves_sentinel_types_and_does_not_mutate_input():
    values = [dict(inspection_mode='segment_total_nbv', navigation_goal_index='1',
                   visits=[dict(completion_view=dict(candidate_index=0, target_sample_index=17))]),
              dict(inspection_mode='total_nbv', navigation_goal_index=1),
              dict(inspection_mode='segment_total_nbv', navigation_goal_index=-1)]
    before = deepcopy(values)
    merged = _remap_regional_candidates(values, [3, 4])
    assert merged[0]['navigation_goal_index'] == '4'
    assert merged[0]['visits'][0]['completion_view'] == dict(candidate_index=3, target_sample_index=17)
    assert merged[1]['navigation_goal_index'] == 1 and merged[2]['navigation_goal_index'] == -1
    assert values == before


@pytest.mark.parametrize('reference', [2, 1.5, 'broken', True])
def test_remap_rejects_unknown_regional_candidate_reference(reference):
    with pytest.raises(ValueError, match='outside its source geometry'):
        _remap_regional_candidates(dict(inspection_mode='segment_total_nbv', navigation_goal_index=reference), [3, 4])
