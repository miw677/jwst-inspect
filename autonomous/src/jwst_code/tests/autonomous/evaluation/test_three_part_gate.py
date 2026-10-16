"""Common qualification, original Total progress and independently commanded fresh visits share one gate."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.metrics import compute_episode_metrics, compute_gate_summary, recompute_episode_metrics
from autonomous.evaluation.recorder import merge_episode_recordings
from tests.autonomous.evaluation.test_region_visit_metrics import visit_row
from tests.helpers import recorder, row


def task(*, observed=487, status="completed", target=.95, identity=1):
    return {"inspection_task_id": identity, "inspection_task_semantics": "fresh_region_visit_v1",
            "selected_regions": ["mirror"], "segment_planning_mode": "sequential",
            "segment_completion_rule": "per_region", "segment_coverage_target": target,
            "status": status, "start_step": 1, "end_step": 2,
            "visits": [{"region": "mirror", "region_visit_id": identity, "status": status,
                        "start_step": 1, "end_step": 2, "observation_start_step": 2,
                        "observed_count": observed, "sample_count": 512, "coverage": observed / 512}]}


def rows(*, observed=487, status="completed", hover=True, **changes):
    return [visit_row(1, **changes), visit_row(2, inspection_task_status=status, region_visit_status=status,
             region_visit_observed_count=observed, region_visit_coverage=observed / 512,
             phase="hover" if hover else "inspect", hover_completed_event=hover, **changes)]


def gate(records=None, tasks=None, **options):
    summary = compute_episode_metrics(rows() if records is None else records,
                                      inspection_tasks=[task()] if tasks is None else tasks)
    return compute_gate_summary([summary], standoff_target_m=15, min_episodes=options.pop("min_episodes", 1),
                                require_abort_episode=options.pop("require_abort_episode", False),
                                coverage_target=.95, **options)


def test_pure_region_can_pass_at_20_percent_total_with_487_of_512_fresh_samples():
    result = gate()
    assert result["schema"] == "jwst-gate-v2"
    assert result["gate_green"] is True
    assert result["sections"]["total"]["status"] == "not_applicable"
    assert result["sections"]["regional"]["passed"] is True
    visit = result["sections"]["regional"]["tasks"][0]["visits"][0]
    assert visit["observed_count"] == 487 and visit["coverage_passed"]


@pytest.mark.parametrize("observed,target,passed", [(486, .95, False), (487, .95, True), (511, 1., False), (512, 1., True)])
def test_requested_threshold_uses_counts_not_historical_coverage(observed, target, passed):
    result = gate(rows(observed=observed, segment_coverage_target=target), [task(observed=observed, target=target)])
    assert result["sections"]["regional"]["passed"] is passed
    assert result["gate_green"] is passed


def test_task_completion_does_not_relax_campaign_sample_or_abort_requirements():
    result = gate(min_episodes=100, require_abort_episode=True)
    assert result["sections"]["regional"]["passed"]
    common = result["sections"]["common"]
    assert common["safety_passed"] and common["status"] == "incomplete"
    assert not common["qualification_sample_checks"]["episode_count"]
    assert not common["qualification_sample_checks"]["has_abort_episode"]
    assert result["gate_green"] is not True


def test_safety_failure_is_red_even_when_visit_is_interrupted():
    result = gate(rows(observed=100, status="interrupted", velocity_violation=True),
                  [task(observed=100, status="interrupted")])
    assert result["gate_green"] is False
    assert result["sections"]["common"]["safety_passed"] is False
    assert result["sections"]["regional"]["status"] == "incomplete"


def test_mixed_run_keeps_an_interrupted_visit_after_later_total_success():
    records = rows(observed=100, status="interrupted")
    records.append(row(3, inspection_mode="total_nbv", coverage_fraction=.97, unique_coverage_fraction=.97))
    result = gate(records, [task(observed=100, status="interrupted")])
    assert result["sections"]["total"]["passed"] is True
    assert result["sections"]["regional"]["status"] == "incomplete"
    assert result["gate_green"] is not True


def test_region_gain_cannot_retroactively_complete_an_interrupted_total_attempt():
    records = [row(0, inspection_mode="total_nbv", coverage_fraction=.2, unique_coverage_fraction=.2)]
    records += rows(coverage_fraction=.97, unique_coverage_fraction=.97)
    result = gate(records)
    assert result["sections"]["regional"]["passed"]
    assert result["sections"]["total"]["min_nominal_coverage"] == .2
    assert result["sections"]["total"]["passed"] is False


@pytest.mark.parametrize("mutate", ["no_history", "wrong_ratio", "duplicate_visit", "nonzero_start", "no_hover"])
def test_missing_or_inconsistent_evidence_cannot_pass(mutate):
    records, tasks = rows(), [task()]
    if mutate == "no_history":
        tasks = []
    elif mutate == "wrong_ratio":
        tasks[0]["visits"][0]["coverage"] = 1.
    elif mutate == "duplicate_visit":
        tasks[0]["visits"].append(deepcopy(tasks[0]["visits"][0]))
    elif mutate == "nonzero_start":
        records[0]["region_visit_coverage"] = .5
    else:
        records = rows(hover=False)
    result = gate(records, tasks)
    assert result["sections"]["regional"]["passed"] is not True
    assert result["gate_green"] is not True


def test_completed_task_remains_passed_for_continuous_run_without_claiming_formal_qualification(tmp_path):
    saved = recorder(tmp_path, FreeFlyerConfig(continuous_inspection=True))
    saved.begin_episode()
    for record in rows():
        saved.append(record)
    saved.record_inspection_tasks(1, [task()])
    saved.end_episode()
    result = saved.finish()["gate"]
    assert result["sections"]["regional"]["passed"]
    assert not result["qualification_eligible"] and not result["applicable"]
    assert result["gate_green"] is None


@pytest.mark.parametrize("change", ["coverage", "denominator", "region", "task_id", "region_list", "visit_id", "threshold"])
def test_sidecar_cannot_override_telemetry_measurements_or_hide_malformed_identities(change):
    records, tasks = rows(), [task()]
    if change == "coverage":
        records = rows(observed=100)
    elif change == "denominator":
        tasks[0]["visits"][0].update(sample_count=1024, observed_count=974)
    elif change == "region":
        tasks[0]["selected_regions"] = ["bus"]
        tasks[0]["visits"][0]["region"] = "bus"
    elif change == "task_id":
        tasks[0]["inspection_task_id"] = [1]
    elif change == "region_list":
        tasks[0]["selected_regions"] = [["mirror"]]
    elif change == "visit_id":
        tasks[0]["visits"][0]["region_visit_id"] = [1]
    else:
        tasks[0]["segment_coverage_target"] = .1
    # Corrupt imported summaries are checked as artifacts, after the recorder's own identity checks.
    summary = compute_episode_metrics(records, inspection_tasks=[task()])
    summary["inspection_tasks"] = tasks
    result = compute_gate_summary([summary], standoff_target_m=15, min_episodes=1,
                                  coverage_target=.95, require_abort_episode=False)
    assert result["gate_green"] is not True
    assert result["sections"]["regional"]["passed"] is not True


def test_entering_hover_without_physically_settling_remains_incomplete():
    records = rows()
    records[-1]["hover_completed_event"] = False
    result = gate(records)
    assert result["sections"]["regional"]["status"] == "incomplete"
    assert result["sections"]["regional"]["tasks"][0]["checks"]["completion_hover_observed"]
    assert not result["sections"]["regional"]["tasks"][0]["checks"]["completion_hover_settled"]


@pytest.mark.parametrize("interruption", [None, "inspect", "total", "other_task", "failed"])
def test_completion_can_use_only_the_same_uninterrupted_settled_manual_hover(interruption):
    records = [visit_row(1), visit_row(2, phase="hover", hover_completed_event=True,
               inspection_task_status="finishing", region_visit_status="finishing",
               region_visit_observed_count=100, region_visit_coverage=100 / 512)]
    middle = visit_row(3, phase="hover", inspection_task_status="finishing", region_visit_status="finishing",
                       region_visit_observed_count=200, region_visit_coverage=200 / 512)
    if interruption == "inspect":
        middle["phase"] = "inspect"
    elif interruption == "total":
        middle["inspection_mode"] = "total_nbv"
    elif interruption == "other_task":
        middle["inspection_task_id"] = 2
    elif interruption == "failed":
        middle["hover_failed_event"] = True
    records.extend([middle, visit_row(4, phase="hover", hover_completed_event=False,
                    inspection_task_status="completed", region_visit_status="completed",
                    region_visit_observed_count=487, region_visit_coverage=487 / 512)])
    request = task()
    request.update(end_step=4, completion_view_rule="reached_visible_target_v1")
    request["visits"][0].update(end_step=4, completion_view={
        "step": 4, "candidate_index": 3, "target_sample_index": 4, "distance_m": .7, "target_visible": True,
    })
    result = gate(records, [request])["sections"]["regional"]
    assert result["tasks"][0]["checks"]["completion_hover_settled"] is (interruption is None)
    assert (result["passed"] is True) is (interruption is None)


def test_legacy_completion_does_not_borrow_an_earlier_hover_event():
    records = rows()
    records[0].update(phase="hover", hover_completed_event=True)
    records[1]["hover_completed_event"] = False
    result = gate(records)["sections"]["regional"]
    assert result["status"] == "incomplete"
    assert not result["tasks"][0]["checks"]["completion_hover_settled"]


@pytest.mark.parametrize("change", [None, "missing", "far", "blind", "stale", "candidate", "sample"])
def test_new_completion_contract_requires_arrival_and_current_target_visibility(change):
    request = task()
    request["completion_view_rule"] = "reached_visible_target_v1"
    view = dict(step=2, candidate_index=3, target_sample_index=4, distance_m=.7, target_visible=True)
    request["visits"][0]["completion_view"] = view
    if change == "missing":
        request["visits"][0].pop("completion_view")
    elif change == "far":
        view["distance_m"] = 1.01
    elif change == "blind":
        view["target_visible"] = False
    elif change == "stale":
        view["step"] = 1
    elif change == "candidate":
        view["candidate_index"] = -1
    elif change == "sample":
        view["target_sample_index"] = 4096
    result = gate(tasks=[request])["sections"]["regional"]
    assert result["passed"] is (change is None)
    assert result["tasks"][0]["checks"]["all_completion_views_verified"] is (change is None)


def test_threshold_met_while_still_finishing_is_incomplete_even_with_hover_rows():
    request = task(status="finishing")
    request["completion_view_rule"] = "reached_visible_target_v1"
    request["visits"][0]["completion_view"] = None
    result = gate(rows(status="finishing"), [request])["sections"]["regional"]
    assert result["status"] == "incomplete"
    assert result["tasks"][0]["checks"]["all_visits_coverage_met"]
    assert not result["tasks"][0]["checks"]["task_completed"]


@pytest.mark.parametrize("geometry_conflict", [False, True])
def test_export_merge_and_offline_recompute_keep_authoritative_visits_and_gate_results(tmp_path, geometry_conflict):
    sources = []
    for number in (1, 2):
        source, exported = tmp_path / f"source{number}", tmp_path / f"export{number}"
        saved = recorder(source)
        geometry = source / "surface_samples.npz"
        np.savez_compressed(geometry, sample_id=np.arange(4096), region_id=np.repeat(np.arange(8), 512),
                            position_m=np.full((4096, 3), number if geometry_conflict else 0.), candidate_id=np.arange(4),
                            candidate_position_m=np.full((4, 3), number if geometry_conflict else 1))
        (source / "surface_samples.json").write_text(json.dumps({
            "samples_file": geometry.name, "samples_per_region": 512,
            "samples_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        saved.begin_episode()
        for record in rows():
            saved.append(record)
        saved.record_inspection_tasks(1, [task()])
        saved.end_episode()
        saved.export_episode(1, exported)
        assert (exported / geometry.name).read_bytes() == geometry.read_bytes()
        assert (exported / "surface_samples.json").read_bytes() == (source / "surface_samples.json").read_bytes()
        saved.finish()
        rebuilt = recompute_episode_metrics(exported / "telemetry.csv")[0]
        assert rebuilt["inspection_evidence"] == saved.summaries[0]["inspection_evidence"]
        sources.append(exported)
    merged = tmp_path / "merged"
    if geometry_conflict:
        with pytest.raises(ValueError, match="identical surface sample"):
            merge_episode_recordings(sources, merged, run_id="combined-regional")
        return
    merge_episode_recordings(sources, merged, run_id="combined-regional")
    assert (merged / "surface_samples.npz").read_bytes() == (sources[0] / "surface_samples.npz").read_bytes()
    with np.load(merged / "surface_samples.npz") as geometry:
        np.testing.assert_array_equal(geometry["candidate_position_m"][3], [1, 1, 1])
        assert geometry["sample_id"][2048] == 2048
    history = json.loads((merged / "inspection_tasks.json").read_text())
    assert history["run_id"] == "combined-regional"
    assert [entry["episode_id"] for entry in history["tasks"]] == [1, 2]
    rebuilt = recompute_episode_metrics(merged / "telemetry.csv")
    result = compute_gate_summary(rebuilt, standoff_target_m=15, min_episodes=2,
                                  coverage_target=.95, require_abort_episode=False)
    assert result["sections"]["regional"]["passed"]
    assert result["sections"]["regional"]["task_count"] == 2
    assert result["sections"]["regional"]["visit_count"] == 2
    assert json.loads((merged / "gate.json").read_text())["sections"]["regional"]["passed"]
