"""Stage 5 per-seed traces: teacher and BC only, sampled once per file state, shared by the Dashboard and the CLI."""
import json
import math
import os

import pytest

from autonomous.evaluation.artifact_io import atomic_json
from interface import learning_results
from interface.cli_runtime import execute_cli
from interface.learning_results import validation_traces
from interface.learning_tasks import LearningTasks
from tests.helpers import recorder, row

TASK_ID = "20261019_1056_bc_validate_7794"
SEEDS = (20760904, 20760908)


def record(directory, *, steps, standoff, missing_step=None, marked=False, seeds=SEEDS):
    """Write one policy's merged telemetry with the recorder's own writer: one episode per seed, `steps` rows each.

    ``marked`` adds the jsonl-only fields of a viewpoint case (episode 1) and a maneuvers case (episode 2).
    """
    saved = recorder(directory / "metrics")
    for episode, seed in enumerate(seeds, start=1):
        saved.begin_episode()
        for step in range(1, steps + 1):
            extra = {}
            if marked and episode == 1:
                active = step <= 40
                extra = {"viewpoint_active": active, "viewpoint_completed_event": step == 40,
                         "viewpoint_arc_m": 4 - step * .1 if active else math.nan,
                         "viewpoint_attitude_error_deg": 30 - step * .5 if active else math.nan}
            elif marked:
                extra = {"hover_superseded_event": step == 9, "hover_completed_event": step == 17}
            saved.append(row(step, episode_id=episode, seed=seed, unique_coverage_fraction=min(1.0, step / steps),
                             standoff_error_m=math.nan if step == missing_step else standoff + step * 1e-4,
                             translation_effort_ns=0.5, **extra))
        saved.end_episode(reason="timeout")
    saved.finish()


def task(folder, *, steps=62, bc_steps=None, original=True, families=("nominal", "nominal")):
    """A finished stage 5 task: teacher in its cache, BC and original_bc in final/, absolute flight directories."""
    validate = folder / "validate"
    teacher, bc = validate / "teacher_cache/key/teacher", validate / "final/bc"
    marked = families != ("nominal", "nominal")
    record(teacher, steps=steps, standoff=0.1, marked=marked)
    record(bc, steps=bc_steps or steps, standoff=0.1005, missing_step=7, marked=marked)
    directories = {"teacher": str(teacher.resolve()), "bc": str(bc.resolve())}
    if original:
        unreadable = validate / "final/original_bc/metrics/telemetry.csv"
        unreadable.parent.mkdir(parents=True)
        unreadable.write_bytes(b"\xff\xfe not telemetry")    # opening it would fail the test
        directories["original_bc"] = str(unreadable.parent.parent.resolve())
    comparison = {"scenarios": [{"name": f"{family}_{i + 1}", "seed": seed, "commands": []}
                                for i, (family, seed) in enumerate(zip(families, SEEDS))],
                  "episode_budget": {"steps": 801}, "reports": {}, "flight_directories": directories}
    atomic_json(validate / "comparison.json", comparison)
    atomic_json(folder / "request.json", {"id": folder.name, "state": "completed", "created_at": 1,
                                          "stages": ["validate"], "inputs": {}})
    return comparison


@pytest.fixture(autouse=True)
def fresh_cache():
    learning_results._telemetry_samples.cache_clear()
    learning_results._jsonl_samples.cache_clear()
    yield
    learning_results._telemetry_samples.cache_clear()
    learning_results._jsonl_samples.cache_clear()


def test_every_paired_seed_is_sampled_on_one_grid_for_teacher_and_bc_only(tmp_path):
    task(tmp_path / TASK_ID)
    result = validation_traces(tmp_path / TASK_ID)
    assert result["available"] and result["schema"] == "jwst-bc-validation-traces-v2"
    assert result["seeds"] == list(SEEDS) and set(result["policies"]) == {"teacher", "bc"}
    stride = result["stride_steps"]
    assert stride == math.ceil(801 / 400)                     # the case budget bounds the points per episode
    for policy in ("teacher", "bc"):
        episodes = result["policies"][policy]["episodes"]
        assert [episode["seed"] for episode in episodes] == list(SEEDS)
        assert [episode["scenario"] for episode in episodes] == ["nominal_1", "nominal_2"]
        for episode in episodes:
            assert episode["step"][0] == 1 and episode["step"][-1] == 62          # the last row is always kept
            assert all((step - 1) % stride == 0 for step in episode["step"][:-1])
            assert episode["cumulative_translation_effort_ns"][-1] == pytest.approx(62 * 0.5)
    assert result["policies"]["bc"]["episodes"][0]["step"] == result["policies"]["teacher"]["episodes"][0]["step"]
    assert result["policies"]["bc"]["episodes"][0]["standoff_error_m"][2] is None        # step 7 recorded NaN
    difference = result["bc_minus_teacher"][0]
    assert difference["seed"] == SEEDS[0] and difference["standoff_error_m"][2] is None
    assert difference["standoff_error_m"][0] == pytest.approx(0.0005, abs=1e-6)
    json.dumps(result, allow_nan=False)                       # the HTTP and CLI payload is strict JSON
    # Nominal cases keep the CSV-only content of the first trace version and never open telemetry.jsonl.
    assert all(set(episode) == {"scenario", "seed", "step", *learning_results.TRACE_COLUMNS,
                                "cumulative_translation_effort_ns"}
               for policy in result["policies"].values() for episode in policy["episodes"])
    assert learning_results._jsonl_samples.cache_info().misses == 0


def test_viewpoint_and_maneuver_cases_add_jsonl_curves_and_events_on_the_csv_grid(tmp_path):
    task(tmp_path / TASK_ID, families=("viewpoint", "maneuvers"), original=False)
    result = validation_traces(tmp_path / TASK_ID)
    assert result["available"] and result["stride_steps"] == 3
    for policy in ("teacher", "bc"):
        viewpoint, maneuvers = result["policies"][policy]["episodes"]
        assert viewpoint["scenario"] == "viewpoint_1" and maneuvers["scenario"] == "maneuvers_2"
        assert len(viewpoint["viewpoint_arc_m"]) == len(viewpoint["viewpoint_attitude_error_deg"]) == \
            len(viewpoint["step"])
        for step, arc, error in zip(viewpoint["step"], viewpoint["viewpoint_arc_m"],
                                    viewpoint["viewpoint_attitude_error_deg"]):
            if step <= 40:
                assert arc == pytest.approx(4 - step * .1, abs=1e-6) and error == pytest.approx(30 - step * .5)
            else:
                assert arc is None and error is None                   # no active goal: recorded NaN
        assert viewpoint["step"][-1] == 62 and viewpoint["events"] == [
            {"step": 40, "name": "viewpoint_completed_event"}]
        assert "viewpoint_arc_m" not in maneuvers
        assert maneuvers["events"] == [{"step": 9, "name": "hover_superseded_event"},
                                       {"step": 17, "name": "hover_completed_event"}]
    json.dumps(result, allow_nan=False)
    assert learning_results._jsonl_samples.cache_info().misses == 4
    validation_traces(tmp_path / TASK_ID)
    assert learning_results._jsonl_samples.cache_info().misses == 4      # read once per file state


def test_marked_cases_without_jsonl_evidence_are_reported_without_failing(tmp_path):
    folder = tmp_path / TASK_ID
    task(folder, families=("viewpoint", "maneuvers"), original=False)
    status = folder / "validate/final/bc/metrics/status.json"
    saved = json.loads(status.read_text())
    atomic_json(status, {**saved, "episode_offsets": {"1": 0}})
    assert validation_traces(folder)["reason"] == "Recorded bc jsonl telemetry has no offset for episode 2"
    (folder / "validate/final/bc/metrics/telemetry.jsonl").unlink()
    assert validation_traces(folder)["reason"] == "Recorded bc jsonl telemetry is missing"


def test_differences_cover_only_steps_both_flights_recorded(tmp_path):
    task(tmp_path / TASK_ID, steps=62, bc_steps=40)
    result = validation_traces(tmp_path / TASK_ID)
    difference = result["bc_minus_teacher"][1]
    assert difference["step"] == [step for step in result["policies"]["teacher"]["episodes"][1]["step"] if step <= 40]


def test_older_or_incomplete_evidence_is_reported_without_failing(tmp_path):
    comparison = task(tmp_path / TASK_ID, original=False)
    folder = tmp_path / TASK_ID
    atomic_json(folder / "validate/comparison.json", {**comparison, "flight_directories": {}})
    assert validation_traces(folder) == {"schema": learning_results.TRACE_SCHEMA, "batch": "final", "available": False,
                                         "reason": "This comparison predates recorded flight directories"}
    atomic_json(folder / "validate/comparison.json", comparison)
    telemetry = folder / "validate/final/bc/metrics/telemetry.csv"
    header, *rows = telemetry.read_text(encoding="utf-8").splitlines(keepends=True)
    telemetry.write_text(header.replace("unique_coverage_fraction", "legacy_coverage") + "".join(rows),
                         encoding="utf-8")
    assert "unique_coverage_fraction" in validation_traces(folder)["reason"]
    telemetry.unlink()
    assert validation_traces(folder)["reason"] == "Recorded bc telemetry is missing"


def test_paths_batches_and_seeds_must_match_the_recorded_task(tmp_path):
    comparison = task(tmp_path / TASK_ID, original=False)
    folder = tmp_path / TASK_ID
    for batch in ("../0", "-1", "1.5", "", "final/../x"):
        with pytest.raises(ValueError):
            validation_traces(folder, batch)
    with pytest.raises(FileNotFoundError):
        validation_traces(folder, "3")
    outside = tmp_path / "other_task"
    record(outside, steps=5, standoff=0.1)
    atomic_json(folder / "validate/comparison.json",
                {**comparison, "flight_directories": {**comparison["flight_directories"], "teacher": str(outside)}})
    with pytest.raises(ValueError, match="escapes"):
        validation_traces(folder)
    atomic_json(folder / "validate/comparison.json",
                {**comparison, "scenarios": [{**comparison["scenarios"][0], "seed": 5}, comparison["scenarios"][1]]})
    with pytest.raises(ValueError, match="seeds differ"):
        validation_traces(folder)


def test_candidate_batches_read_their_own_comparison(tmp_path):
    comparison = task(tmp_path / TASK_ID, original=False)
    folder = tmp_path / TASK_ID
    atomic_json(folder / "validate/candidate_0002/flight/comparison.json", comparison)
    assert validation_traces(folder, "2")["batch"] == 2 and validation_traces(folder, "2")["available"]


def test_each_file_is_parsed_once_per_state_and_nothing_is_written(tmp_path):
    task(tmp_path / TASK_ID, original=False)
    folder = tmp_path / TASK_ID
    before = {path: path.stat().st_mtime_ns for path in folder.rglob("*")}
    validation_traces(folder)
    validation_traces(folder)
    info = learning_results._telemetry_samples.cache_info()
    assert (info.misses, info.hits) == (2, 2)
    bc = folder / "validate/final/bc/metrics/telemetry.csv"
    os.utime(bc, ns=(bc.stat().st_atime_ns, bc.stat().st_mtime_ns + 10_000_000))
    validation_traces(folder)
    assert learning_results._telemetry_samples.cache_info().misses == 3
    assert {path for path in folder.rglob("*")} == set(before)


def test_status_polling_never_reads_traces(manager, monkeypatch):
    folder = manager.storage.learning_root / TASK_ID
    task(folder, original=False)
    monkeypatch.setattr(learning_results, "_telemetry_samples", lambda *args: pytest.fail("polling read telemetry"))
    learning = LearningTasks(manager)
    learning.overview()
    learning.get(TASK_ID)


def test_dashboard_service_and_cli_return_the_same_traces(manager, capsys):
    folder = manager.storage.learning_root / TASK_ID
    task(folder, original=False)
    expected = json.loads(json.dumps(LearningTasks(manager).validation_traces(TASK_ID)))
    assert expected["available"]
    with pytest.raises(FileNotFoundError):
        LearningTasks(manager).validation_traces("20261019_1056_bc_validate_7795")
    capsys.readouterr()
    assert execute_cli(["--validation-traces", TASK_ID, "--task-type", "learning", "--output", str(manager.root)]) == 0
    assert json.loads(capsys.readouterr().out) == expected


def test_stride_follows_the_longest_recorded_episode_and_bounds_many_seeds(tmp_path):
    comparison = task(tmp_path / TASK_ID, original=False)
    folder = tmp_path / TASK_ID
    longer = {policy: {"episodes": [{"steps": 1600}]} for policy in ("teacher", "bc")}
    atomic_json(folder / "validate/comparison.json", {**comparison, "reports": longer})
    assert validation_traces(folder)["stride_steps"] == math.ceil(1600 / 400)   # maneuver time ran past the budget
    many = tuple(range(70))
    directories = {policy: folder / "validate/many" / policy for policy in ("teacher", "bc")}
    for directory in directories.values():
        record(directory, steps=3, standoff=0.1, seeds=many)
    atomic_json(folder / "validate/comparison.json", {
        **comparison, "scenarios": [{"name": f"nominal_{seed}", "seed": seed, "commands": []} for seed in many],
        "episode_budget": {"steps": 12000},
        "flight_directories": {policy: str(path.resolve()) for policy, path in directories.items()}})
    result = validation_traces(folder)
    # 6400 // 70 = 91 points per episode is raised to the floor of 100, so a 12000-step budget samples every 120.
    assert result["available"] and result["stride_steps"] == math.ceil(12000 / 100)
    assert all(episode["step"] == [1, 3] for episode in result["policies"]["bc"]["episodes"])


def edit_cell(row, header, column, value):
    cells = row.rstrip("\r\n").split(",")
    cells[header.rstrip("\r\n").split(",").index(column)] = value
    return ",".join(cells) + "\n"


@pytest.mark.parametrize("damage,message", [
    (lambda header, rows: rows[:3] + rows[70:73] + rows[3:6], "not contiguous"),
    (lambda header, rows: [rows[0], edit_cell(rows[1], header, "seed", "5"), *rows[2:]], "changes seed"),
    (lambda header, rows: [rows[0], edit_cell(rows[1], header, "speed_mps", "abc"), *rows[2:]], "not numeric"),
])
def test_malformed_telemetry_is_an_error_not_a_curve(tmp_path, damage, message):
    task(tmp_path / TASK_ID, original=False)
    telemetry = tmp_path / TASK_ID / "validate/teacher_cache/key/teacher/metrics/telemetry.csv"
    header, *rows = telemetry.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = damage(header, rows)
    assert changed != rows
    telemetry.write_text(header + "".join(changed), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        validation_traces(tmp_path / TASK_ID)

