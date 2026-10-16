"""Qualification reads the same task, geometry and section evidence that published flights expose."""
import json
import subprocess

import numpy as np
import pytest

from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from qualify import recipe, report, runs
from qualify.baseline import sha256_of
from tests.qualify.test_qualify import _patch_episode, fly, STEPS


def regional_output(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe, "MAX_STEPS", STEPS)
    directory = fly(tmp_path / "smoke-segment", seed=50)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["mission"]["inspection_mode"] = "segment_total_nbv"
    manifest_path.write_text(json.dumps(manifest))
    _patch_episode(directory / "episodes.csv", total_sample_count="4096", path_length_m="123.5",
                   inspection_mode="segment_total_nbv", inspection_task_count="1", region_visit_count="1")
    task = {"episode_id": 1, "inspection_task_id": 1, "selected_regions": ["mirror"],
            "segment_coverage_target": .95, "status": "timeout", "visits": [
                {"region_visit_id": 1, "region": "mirror", "coverage": .5, "observed_count": 256,
                 "sample_count": 512, "status": "timeout"}]}
    (directory / "inspection_tasks.json").write_text(json.dumps({
        "schema": "jwst-inspection-tasks-v2", "run_id": manifest["run_id"], "tasks": [task],
    }))
    np.savez_compressed(directory / "surface_samples.npz", sample_id=np.arange(4096),
                        region_id=np.repeat(np.arange(8), 512), position_m=np.zeros((4096, 3)),
                        normal=np.tile([1., 0., 0.], (4096, 1)))
    (directory / "surface_samples.json").write_text(json.dumps({
        "region_names": SEGMENT_REGIONS, "samples_file": "surface_samples.npz",
        "samples_sha256": sha256_of(directory / "surface_samples.npz"),
    }))
    sections = {
        "common": {"applicable": True, "status": "passed", "passed": True, "safety_passed": True, "checks": {}},
        "total": {"applicable": False, "status": "not_applicable", "passed": None, "checks": {}},
        "regional": {"applicable": True, "status": "incomplete", "passed": False,
                     "checks": {"authoritative_history_complete": True, "valid_visit_evidence": True}},
    }
    (directory / "gate.json").write_text(json.dumps({
        "schema": "jwst-gate-v2", "applicable": True, "gate_green": False, "sections": sections,
    }))
    return directory


@pytest.mark.parametrize("history_enabled", [False, True])
def test_regional_smoke_reads_actual_fields_and_does_not_claim_completion(tmp_path, monkeypatch, history_enabled):
    directory = regional_output(tmp_path, monkeypatch)
    if not history_enabled:
        _patch_episode(directory / "episodes.csv", total_sample_count="")
    reading = runs.read_run(directory)
    assert reading.mission["inspection_mode"] == "segment_total_nbv"
    assert reading.episode["total_sample_count"] == ("4096" if history_enabled else "")
    assert reading.surface_sample_count == 4096
    assert runs.campaign_metrics(reading)["path_length_m"] == 123.5
    assert reading.inspection_tasks[0]["visits"][0]["coverage"] == .5
    assert runs.judge_smoke(reading, recipe.SMOKES[3])["green"]
    # A smoke can verify integration with unfinished visits. The completion judgement remains red.
    result = runs.judge_flight(reading, recipe.SMOKES[3], None)
    assert result["green"] is False and result["gate_sections"]["regional"]["status"] == "incomplete"
    summary = runs.summary_row(reading)
    assert summary["inspection_tasks"] and summary["gate_sections"] == reading.gate_sections


@pytest.mark.parametrize("broken", ["missing_tasks", "wrong_run", "unknown_tasks_schema", "missing_geometry",
                                    "wrong_geometry_hash", "wrong_family_population", "uneven_family_population",
                                    "wrong_episode_population", "failed_common", "failed_common_standoff", "missing_section"])
def test_regional_smoke_refuses_missing_or_mismatched_evidence(tmp_path, monkeypatch, broken):
    directory = regional_output(tmp_path, monkeypatch)
    if broken == "missing_tasks":
        (directory / "inspection_tasks.json").unlink()
    elif broken in {"wrong_run", "unknown_tasks_schema"}:
        path = directory / "inspection_tasks.json"
        payload = json.loads(path.read_text())
        payload["run_id" if broken == "wrong_run" else "schema"] = "other"
        path.write_text(json.dumps(payload))
    elif broken == "missing_geometry":
        (directory / "surface_samples.npz").unlink()
    elif broken == "wrong_geometry_hash":
        with (directory / "surface_samples.npz").open("ab") as handle:
            handle.write(b"tampered")
    elif broken in {"wrong_family_population", "uneven_family_population"}:
        size = 10 if broken == "wrong_family_population" else 4096
        families = np.zeros(size) if size == 10 else np.repeat(np.arange(8), 512)
        families[0] = 1
        np.savez_compressed(directory / "surface_samples.npz", sample_id=np.arange(size), region_id=families,
                            position_m=np.zeros((size, 3)), normal=np.zeros((size, 3)))
        path = directory / "surface_samples.json"
        payload = json.loads(path.read_text())
        payload["samples_sha256"] = sha256_of(directory / "surface_samples.npz")
        path.write_text(json.dumps(payload))
    elif broken == "wrong_episode_population":
        _patch_episode(directory / "episodes.csv", total_sample_count="2048")
    else:
        path = directory / "gate.json"
        payload = json.loads(path.read_text())
        if broken == "failed_common":
            payload["sections"]["common"].update(passed=False, status="failed", safety_passed=False)
        elif broken == "failed_common_standoff":
            payload["sections"]["common"].update(passed=False, status="failed", safety_passed=True)
        else:
            del payload["sections"]["regional"]
        path.write_text(json.dumps(payload))
    result = runs.judge_smoke(runs.read_run(directory), recipe.SMOKES[3])
    assert result["green"] is False and result["reasons"]


def test_published_regional_artifacts_are_complete_and_readable_without_telemetry(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    directory = regional_output(root, monkeypatch)
    target = report.publish(root, tmp_path / "published", execute=lambda argv, **_: subprocess.CompletedProcess(argv, 0))
    assert all((target / directory.name / name).is_file() for name in (
        "inspection_tasks.json", "surface_samples.json", "surface_samples.npz", "gate.json", "manifest.json"))
    assert not (target / directory.name / "telemetry.csv").exists()
    reading = runs.read_run(target / directory.name)
    assert runs.judge_smoke(reading, recipe.SMOKES[3])["green"]
    block = {"runs": {directory.name: {"summary": runs.summary_row(reading), "judgement": {}}}}
    text = "\n".join(report._flights_table(block, compared=False))
    assert "passed / not_applicable / incomplete" in text
    assert "| mirror | 0.500 | 0.950 | timeout |" in text


def test_legacy_task_file_is_read_without_falsely_claiming_new_gate_sections(tmp_path, monkeypatch):
    directory = regional_output(tmp_path, monkeypatch)
    path = directory / "inspection_tasks.json"
    payload = json.loads(path.read_text())
    payload["schema"] = "jwst-inspection-tasks-v1"
    payload.pop("run_id")
    path.write_text(json.dumps(payload))
    (directory / "gate.json").write_text(json.dumps({"applicable": False, "gate_green": None}))
    reading = runs.read_run(directory)
    assert reading.inspection_tasks and not reading.artifact_errors and not reading.gate_sections
    assert runs.judge_smoke(reading, recipe.SMOKES[3])["green"] is False
