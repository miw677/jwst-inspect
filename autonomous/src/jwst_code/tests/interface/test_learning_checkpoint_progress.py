"""Read checkpoint-era case progress and cached teacher routes without mixing attempts or tasks."""
from pathlib import Path

import pytest

from autonomous.behavior_cloning.workflow_checkpoint import CaseCheckpoint
from autonomous.evaluation.artifact_io import atomic_json
from interface.learning_results import flight_batch_progress, learning_flight_activity


@pytest.mark.parametrize("gpu_layout", [False, True])
def test_progress_reads_committed_and_active_case_attempts(tmp_path, gpu_layout):
    cases = [{"name": "nominal_1", "seed": 1, "base_steps": 100},
             {"name": "hover_1", "seed": 2, "base_steps": 200}]
    atomic_json(tmp_path / "experiment.json", {"scenarios": cases})
    root = tmp_path / "workers" if gpu_layout else tmp_path
    store = CaseCheckpoint(root, {"cases": [{"scenario": case} for case in cases] if gpu_layout else cases})
    first = store.attempt_directory(0)
    metrics = first / ("metrics" if gpu_layout else "flight/metrics")
    atomic_json(metrics / "status.json", {"state": "completed", "summaries": [{"episode_id": 1,
        "episode_status": "completed", "partial": False, "steps": 100}]})
    saved = {"directory": str(first)} if gpu_layout else {"metrics": str(metrics), "dataset": None}
    store.commit(0, saved, artifact_paths=[metrics])
    orphan = store.attempt_directory(1)
    atomic_json(orphan / "metrics/status.json", {"state": "running", "latest": {"episode_id": 1, "step": 19}})
    second = store.attempt_directory(1)
    active_metrics = second / ("metrics" if gpu_layout else "flight/metrics")
    atomic_json(active_metrics / "status.json", {"state": "running", "latest": {
        "episode_id": 1, "step": 7, "phase": "hover"}})
    progress = flight_batch_progress(tmp_path)
    assert progress["completed"] == 1 and progress["total"] == 2
    assert [row["steps"] for row in progress["cases"]] == [100, 200]
    assert progress["cases"][1]["step"] == 7  # Never display the previous interrupted attempt's step.


def test_progress_rejects_receipt_pointing_outside_its_owned_case(tmp_path):
    batch = tmp_path / "batch"
    cases = [{"name": "nominal_1", "seed": 1}]
    atomic_json(batch / "experiment.json", {"scenarios": cases})
    store = CaseCheckpoint(batch, {"cases": cases})
    store.commit(0, {"metrics": str(tmp_path / "unrelated/metrics"), "dataset": None})
    with pytest.raises(ValueError, match="escapes its owned case"):
        flight_batch_progress(batch)


def test_validation_progress_follows_owned_cached_teacher_and_rejects_external_route(tmp_path):
    assessment = tmp_path / "validate/final"
    teacher = tmp_path / "validate/teacher_cache/key/teacher"
    bc = assessment / "bc"
    case = {"name": "nominal_1", "seed": 1, "base_steps": 100}
    for folder in (teacher, bc):
        atomic_json(folder / "experiment.json", {"scenarios": [case]})
        atomic_json(folder / "metrics/status.json", {"state": "completed", "summaries": [{"episode_id": 1,
            "episode_status": "completed", "partial": False, "steps": 100}]})
    progress = assessment / "flight_progress.json"
    atomic_json(progress, {"flight_directories": {"teacher": str(teacher), "bc": str(bc)}})
    result = learning_flight_activity(tmp_path, {"stage": "validate"}, tmp_path / "optimize")
    assert result["completed"] == 1 and {row["policy"] for row in result["cases"]} == {"teacher", "bc"}
    atomic_json(progress, {"flight_directories": {"teacher": str(tmp_path / "another_task"), "bc": str(bc)}})
    with pytest.raises(ValueError, match="escapes its task"):
        learning_flight_activity(tmp_path, {"stage": "validate"}, tmp_path / "optimize")
