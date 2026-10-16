"""Optional observations and late regional tasks keep legacy outputs and fresh-visit evidence separate."""
import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.segment_nbv_planner import (
    REGION_SAMPLE_COLUMNS, SEGMENT_CLASSES, SEGMENT_REGIONS, SEGMENT_TELEMETRY_DEFAULTS,
)
from autonomous.environment.flight_loop import record_inspection_artifacts
from autonomous.evaluation.artifact_io import json_safe
from autonomous.evaluation.metrics import compute_episode_metrics, compute_gate_summary, recompute_episode_metrics
from autonomous.evaluation.recorder import merge_episode_recordings
from tests.autonomous.evaluation.test_three_part_gate import rows, task
from tests.helpers import recorder, row


def regional_geometry():
    """Stable labelled samples with enough metadata to check delayed candidate export and immutable IDs."""
    points = np.arange(4096 * 3, dtype=float).reshape(4096, 3)
    return SimpleNamespace(
        points=points, normals=np.tile([1., 0., 0.], (4096, 1)), region=np.repeat(np.arange(8), 512),
        weights_m2=np.ones(4096), triangle_ids=np.arange(4096),
        barycentric=np.tile([1., 0., 0.], (4096, 1)), double_sided=np.zeros(4096, bool),
        provenance={"schema": "jwst-surface-survey-v2", "samples_per_region": 512,
                    "region_names": list(SEGMENT_REGIONS)},
    )


def candidate_planner(geometry):
    """Two candidate IDs reference the same stable geometry used by optional cumulative observation."""
    indices = np.array([0, 512])
    return SimpleNamespace(viewpoints=geometry.points[indices] + 20,
                           candidate_regions=geometry.region[indices], candidate_samples=indices,
                           aim_points=geometry.points[indices])


def test_prepare_exports_geometry_without_creating_episode_zero_task_history(tmp_path):
    saved, geometry = recorder(tmp_path), regional_geometry()
    history_reads = []

    def inspection_history():
        history_reads.append(True)
        return [task()]

    core = SimpleNamespace(regional=SimpleNamespace(observer=SimpleNamespace(geometry=geometry)),
                           segment_planner=candidate_planner(geometry), get_inspection_history=inspection_history)
    environment = SimpleNamespace(task=core)
    try:
        record_inspection_artifacts(environment, saved, flush=True)
        record_inspection_artifacts(environment, saved, episode=None, flush=True)
        assert (tmp_path / "surface_samples.json").is_file()
        assert (tmp_path / "surface_samples.npz").is_file()
        assert not (tmp_path / "inspection_tasks.json").exists()
        assert saved.inspection_histories == {} and history_reads == []

        saved.begin_episode()
        record_inspection_artifacts(environment, saved, episode=1, flush=True)
        payload = json.loads((tmp_path / "inspection_tasks.json").read_text())
        assert payload["run_id"] == saved.run_id
        assert [entry["episode_id"] for entry in payload["tasks"]] == [1]
        assert set(saved.inspection_histories) == {1} and len(history_reads) == 1
        for record in rows():
            saved.append(record)
        saved.end_episode()
        saved.finish()
        payload = json.loads((tmp_path / "inspection_tasks.json").read_text())
        assert [entry["episode_id"] for entry in payload["tasks"]] == [1]
    finally:
        if not saved.closed:
            saved.finish(state="failed")


@pytest.mark.parametrize("observe", [False, True])
def test_total_without_an_accepted_task_has_no_regional_gate_or_history(tmp_path, observe):
    saved = recorder(tmp_path)
    values = dict.fromkeys(REGION_SAMPLE_COLUMNS, .3 if observe else None)
    saved.begin_episode()
    saved.append(row(1, coverage_fraction=.97, unique_coverage_fraction=.97,
                     region_inspection_available=observe, **values))
    saved.end_episode()
    saved.finish()
    assert not (tmp_path / "inspection_tasks.json").exists()
    assert not (tmp_path / "surface_samples.npz").exists(), "The recorder never constructs optional geometry"
    summary = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    assert all(summary[key] == (.3 if observe else None) for key in REGION_SAMPLE_COLUMNS)
    assert summary["inspection_task_count"] == 0
    result = compute_gate_summary([summary], standoff_target_m=15, min_episodes=1,
                                  coverage_target=.95, require_abort_episode=False)
    assert result["sections"]["regional"]["status"] == "not_applicable"
    assert result["sections"]["total"]["passed"] is True


def test_fresh_visit_gate_does_not_require_cumulative_observer_columns(tmp_path):
    saved = recorder(tmp_path)
    empty_history = dict.fromkeys((*REGION_SAMPLE_COLUMNS, "selected_sample_coverage", "whole_sample_coverage",
                                  "observed_sample_count", "total_sample_count", "coverage_as_of_step"))
    saved.begin_episode()
    for record in rows(**empty_history):
        saved.append(record)
    saved.record_inspection_tasks(1, [task()])
    saved.end_episode()
    saved.finish()
    with (tmp_path / "telemetry.csv").open(newline="", encoding="utf-8") as stream:
        measured = list(csv.DictReader(stream))
    assert all(record[key] == "" for record in measured for key in empty_history)
    assert [float(record["region_visit_coverage"]) for record in measured] == [0., 487 / 512]
    offline = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    assert offline["inspection_evidence"] == saved.summaries[0]["inspection_evidence"]
    result = compute_gate_summary([offline], standoff_target_m=15, min_episodes=1,
                                  coverage_target=.95, require_abort_episode=False)
    assert result["sections"]["regional"]["passed"] is True
    assert result["sections"]["total"]["status"] == "not_applicable"


def test_late_geometry_export_can_add_candidates_and_preserve_samples_on_episode_export(tmp_path):
    saved = recorder(tmp_path / "run")
    saved.begin_episode()
    saved.append(row(1))
    assert not (saved.root / "surface_samples.npz").exists()
    geometry = regional_geometry()
    saved.record_surface_samples(geometry)
    metadata = json.loads((saved.root / "surface_samples.json").read_text())
    assert metadata["candidate_count"] == 0
    with np.load(saved.root / "surface_samples.npz") as samples:
        original = {name: samples[name] for name in samples.files if not name.startswith("candidate_")}
        assert samples["candidate_position_m"].shape == (0, 3)
    planner = candidate_planner(geometry)
    saved.record_surface_samples(geometry, planner)
    with np.load(saved.root / "surface_samples.npz") as samples:
        for name, values in original.items():
            np.testing.assert_array_equal(samples[name], values)
        np.testing.assert_array_equal(samples["candidate_aim_point_m"], samples["position_m"][[0, 512]])
    metadata = json.loads((saved.root / "surface_samples.json").read_text())
    binary = (saved.root / "surface_samples.npz").read_bytes()
    assert metadata["candidate_count"] == 2
    assert metadata["samples_sha256"] == hashlib.sha256(binary).hexdigest()
    saved.record_surface_samples(geometry)
    saved.record_surface_samples(geometry, planner)
    assert (saved.root / "surface_samples.npz").read_bytes() == binary
    saved.end_episode()
    exported = tmp_path / "exported"
    saved.export_episode(1, exported)
    saved.finish()
    assert (exported / "surface_samples.npz").read_bytes() == binary
    assert json.loads((exported / "surface_samples.json").read_text()) == metadata


@pytest.mark.parametrize('declared_metric', [None, 'eligible_sample_count_fraction'])
def test_surface_metric_survives_late_candidate_export_without_changing_legacy_default(tmp_path, declared_metric):
    saved, geometry = recorder(tmp_path), regional_geometry()
    expected = declared_metric or 'distinct samples per family; selected and whole means weight families equally'
    if declared_metric:
        geometry.provenance.update(coverage_metric=declared_metric, eligible_area_m2=None,
                                   weight_basis='original_labelled_area_per_sample_normalization_only')
    try:
        saved.record_surface_samples(geometry)
        initial = json.loads((tmp_path / 'surface_samples.json').read_text())
        assert initial['coverage_metric'] == expected and initial['candidate_count'] == 0
        saved.record_surface_samples(geometry, candidate_planner(geometry))
        grown = json.loads((tmp_path / 'surface_samples.json').read_text())
        assert grown['coverage_metric'] == expected and grown['candidate_count'] == 2
        assert saved.metadata['runtime']['surface_samples'] == grown
        if declared_metric:
            assert grown['eligible_area_m2'] is None
            assert grown['weight_basis'] == geometry.provenance['weight_basis']
        before = {name: (tmp_path / name).read_bytes() for name in ('surface_samples.json', 'surface_samples.npz')}
        saved.record_surface_samples(geometry)
        saved.record_surface_samples(geometry, candidate_planner(geometry))
        assert {name: (tmp_path / name).read_bytes() for name in before} == before
    finally:
        saved.finish()


def test_lazy_candidate_export_compares_nested_tuple_taxonomy_in_persisted_json_form(tmp_path):
    saved, geometry = recorder(tmp_path), regional_geometry()
    geometry.provenance.update(region_classes=dict(SEGMENT_CLASSES), nested={
        "taxonomy": [{"labels": (SEGMENT_CLASSES["mirror"], SEGMENT_CLASSES["antenna"])}],
    })
    try:
        saved.record_surface_samples(geometry)
        planner = candidate_planner(geometry)
        saved.record_surface_samples(geometry, planner)
        recorded = json.loads((tmp_path / "surface_samples.json").read_text())
        assert recorded["candidate_count"] == 2
        assert recorded["region_classes"] == {name: list(labels) for name, labels in SEGMENT_CLASSES.items()}
        assert recorded["nested"]["taxonomy"][0]["labels"] == [
            list(SEGMENT_CLASSES["mirror"]), list(SEGMENT_CLASSES["antenna"]),
        ]
        assert saved.metadata["runtime"]["surface_samples"] == recorded
        before = {name: (tmp_path / name).read_bytes() for name in ("surface_samples.json", "surface_samples.npz")}
        saved.record_surface_samples(geometry, planner)
        geometry.provenance["nested"]["taxonomy"][0]["labels"] = (
            SEGMENT_CLASSES["mirror"], ("changed_antenna_label",),
        )
        with pytest.raises(ValueError, match="Regional sample geometry cannot change"):
            saved.record_surface_samples(geometry, planner)
        assert {name: (tmp_path / name).read_bytes() for name in before} == before
    finally:
        saved.finish()


@pytest.mark.parametrize("changed", ["geometry", "candidate"])
def test_late_export_rejects_changing_existing_geometry_or_candidate_ids(tmp_path, changed):
    saved, geometry = recorder(tmp_path), regional_geometry()
    planner = candidate_planner(geometry)
    saved.record_surface_samples(geometry, planner)
    before = (tmp_path / "surface_samples.npz").read_bytes()
    if changed == "geometry":
        geometry.points[0, 0] += 1
    else:
        planner.viewpoints[0, 0] += 1
    with pytest.raises(ValueError, match="cannot change within a recording"):
        saved.record_surface_samples(geometry, planner)
    assert (tmp_path / "surface_samples.npz").read_bytes() == before
    saved.finish()


def test_terminal_timeout_keeps_no_valid_view_diagnosis_and_prediction_separate(tmp_path):
    history = task(observed=399, status="timeout")
    history.update(reason="no_valid_view", end_reason="timeout", candidate_visibility={
        "mirror": {"candidate_count": 64, "predicted_reachable_count": 512, "sample_count": 512},
    })
    history["visits"][0]["reason"] = "no_valid_view"
    saved = recorder(tmp_path)
    saved.begin_episode()
    for record in rows(observed=399, status="timeout"):
        saved.append(record)
    saved.record_inspection_tasks(1, [history])
    saved.end_episode(reason="timeout")
    saved.finish()
    offline = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
    options = dict(standoff_target_m=15, min_episodes=1, coverage_target=.95, require_abort_episode=False)
    result = compute_gate_summary([offline], **options)
    assert json_safe(result) == json_safe(compute_gate_summary(saved.summaries, **options))
    regional = result["sections"]["regional"]
    assert regional["status"] == "failed"
    recorded = regional["tasks"][0]
    assert recorded["reason"] == recorded["visits"][0]["reason"] == "no_valid_view"
    assert recorded["end_reason"] == "timeout"
    assert recorded["candidate_visibility"] == history["candidate_visibility"]
    assert recorded["visits"][0]["observed_count"] == 399
    assert not recorded["visits"][0]["coverage_passed"], "Predicted visibility must never replace measurements"


def test_mode_label_without_an_accepted_task_cannot_create_regional_qualification():
    summary = compute_episode_metrics([row(1, inspection_mode="segment_total_nbv")])
    result = compute_gate_summary([summary], standoff_target_m=15, min_episodes=1,
                                  coverage_target=.95, require_abort_episode=False)
    assert result["sections"]["regional"]["status"] == "not_applicable"


@pytest.mark.parametrize("lost_evidence", [None, "zero_history", "task"])
def test_merge_allows_geometry_free_total_but_rejects_missing_regional_evidence(tmp_path, lost_evidence):
    total = recorder(tmp_path / "total")
    total.begin_episode()
    values = dict(SEGMENT_TELEMETRY_DEFAULTS)
    if lost_evidence == "zero_history":
        values.update(region_inspection_available=True, **dict.fromkeys(REGION_SAMPLE_COLUMNS, 0.))
    elif lost_evidence == "task":
        values.update(rows()[0])
    measured = row(1)
    measured.update(values)
    total.append(measured)
    total.end_episode()
    total.finish()
    region = recorder(tmp_path / "region")
    region.record_surface_samples(regional_geometry())
    region.begin_episode()
    for record in rows():
        region.append(record)
    region.record_inspection_tasks(1, [task()])
    region.end_episode()
    region.finish()
    output = tmp_path / "merged"
    if lost_evidence:
        with pytest.raises(ValueError, match="require surface sample geometry"):
            merge_episode_recordings([total.root, region.root], output)
        return
    merge_episode_recordings([total.root, region.root], output)
    assert (output / "surface_samples.npz").read_bytes() == (region.root / "surface_samples.npz").read_bytes()
    rebuilt = recompute_episode_metrics(output / "telemetry.csv")
    assert len(rebuilt) == 2 and rebuilt[0]["inspection_task_count"] == 0
    assert rebuilt[1]["inspection_task_count"] == 1


def test_new_region_candidates_append_without_changing_prior_ids_and_merge_keeps_fullest_set(tmp_path):
    geometry = regional_geometry()
    planner = candidate_planner(geometry)
    sources = []
    for count in (1, 2):
        saved = recorder(tmp_path / f"source{count}")
        one = SimpleNamespace(**{key: value[:1] for key, value in vars(planner).items()})
        saved.record_surface_samples(geometry, one)
        if count == 2:
            saved.record_surface_samples(geometry, planner)
        saved.begin_episode()
        saved.append(row(1))
        saved.end_episode()
        saved.finish()
        sources.append(saved.root)
    for order in (sources, list(reversed(sources))):
        output = tmp_path / f"merged-{order[0].name}"
        merge_episode_recordings(order, output)
        assert (output / "surface_samples.npz").read_bytes() == (sources[1] / "surface_samples.npz").read_bytes()
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["runtime"]["surface_samples"]["candidate_count"] == 2
        with np.load(output / "surface_samples.npz") as samples:
            np.testing.assert_array_equal(samples["candidate_position_m"], planner.viewpoints)
