"""An additive output schema can prove old-field equality, never byte identity or a new baseline."""
import csv
import json

import pytest

from autonomous.evaluation.recorder import EPISODE_CSV_GROUPS, TELEMETRY_CSV_GROUPS
from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS
from qualify import baseline, recipe, runs
from tests.qualify.test_qualify import fly, STEPS


def reference_and_current(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe, "MAX_STEPS", STEPS)
    current = fly(tmp_path / "current" / "jwst-050", seed=50)
    reference = tmp_path / "reference" / current.name
    reference.mkdir(parents=True)
    for name, groups in (("telemetry.csv", TELEMETRY_CSV_GROUPS), ("episodes.csv", EPISODE_CSV_GROUPS)):
        columns = [column for title, fields in groups if title != "Component inspection" for column in fields]
        with (current / name).open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            current_columns = reader.fieldnames
        # The legacy fixture helper sets every unspecified column to 0, including new string columns.
        for row in rows:
            row.update(SEGMENT_TELEMETRY_DEFAULTS)
        with (current / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=current_columns)
            writer.writeheader()
            writer.writerows(rows)
        with (reference / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    pointer = baseline.build_pointer(reference.parent, tag="t", main="m", evidence=str(reference.parent))
    return current, reference, pointer


def rewrite_csv(path, mutate):
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    mutate(rows)
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows(rows)


def test_additive_schema_passes_explicit_original_fields_comparison(tmp_path, monkeypatch):
    current, reference, pointer = reference_and_current(tmp_path, monkeypatch)
    judgement = runs.judge_flight(runs.read_run(current), recipe.Flight("jwst-050", "jwst", 50), pointer)
    assert judgement["green"] and judgement["legacy_fields_identical"]
    assert judgement["byte_identical"] is False and judgement["comparison"] == "legacy_projection_hash"
    assert judgement["projected_hashes"] == baseline.expected_hashes(pointer, "jwst-050")


@pytest.mark.parametrize("mutation, expected", [
    (lambda rows: rows[1].__setitem__(0, "99"), "projection differs"),
    (lambda rows: rows.pop(), "projection differs"),
    (lambda rows: rows.append(rows[-1]), "projection differs"),
    (lambda rows: rows.__setitem__(slice(1, 3), rows[1:3][::-1]), "projection differs"),
    (lambda rows: rows[0].reverse(), "current header"),
    (lambda rows: rows[1].append("extra"), "invalid row width"),
    (lambda rows: rows[1].__setitem__(rows[0].index("mirror_sample_coverage"), "1.1"), "invalid additive field"),
    # The appended string fields must hold their defaults: a gate flight has no regional task, so a region name,
    # a task status or a non-empty semantics tag means the flight was not the plain gate flight.
    (lambda rows: rows[1].__setitem__(rows[0].index("active_region"), "mirror"), "invalid additive field active_region"),
    (lambda rows: rows[1].__setitem__(rows[0].index("inspection_task_status"), "running"), "invalid additive field inspection_task_status"),
    (lambda rows: rows[1].__setitem__(rows[0].index("inspection_task_semantics"), "fresh_region_visit_v1"), "invalid additive field inspection_task_semantics"),
    (lambda rows: rows[1].__setitem__(rows[0].index("inspection_mode"), "segment_total_nbv"), "invalid additive field inspection_mode"),
])
def test_changed_original_rows_or_invalid_schema_fail(tmp_path, monkeypatch, mutation, expected):
    current, _, pointer = reference_and_current(tmp_path, monkeypatch)
    rewrite_csv(current / "telemetry.csv", mutation)
    result = baseline.compare_additive_schema(current, pointer, "jwst-050")
    assert result["legacy_fields_identical"] is False
    assert expected in " ".join(result["reasons"])


@pytest.mark.parametrize("problem", ["missing_hash", "wrong_episode_hash", "unknown_schema"])
def test_additive_comparison_requires_both_canonical_hashes_and_known_schema(tmp_path, monkeypatch, problem):
    current, _, pointer = reference_and_current(tmp_path, monkeypatch)
    if problem == "missing_hash":
        pointer["runs"]["jwst-050"]["telemetry_csv_sha256"] = ""
    elif problem == "wrong_episode_hash":
        pointer["runs"]["jwst-050"]["episodes_csv_sha256"] = "0" * 64
    else:
        manifest_path = current / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["telemetry_schema"] = "unknown-v99"
        manifest_path.write_text(json.dumps(manifest))
    result = baseline.compare_additive_schema(current, pointer, "jwst-050")
    assert result["legacy_fields_identical"] is False and result["reasons"]


@pytest.mark.parametrize("problem", ["missing", "unreadable"])
def test_projection_does_not_read_private_reference_files(tmp_path, monkeypatch, problem):
    current, reference, pointer = reference_and_current(tmp_path, monkeypatch)
    if problem == "missing":
        for name in baseline.HASHED_FILES:
            (reference / name).unlink()
    else:
        from pathlib import Path
        original_open = Path.open
        def deny_private(path, *args, **kwargs):
            if path.parent == reference:
                raise PermissionError("private original")
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(Path, "open", deny_private)
    result = baseline.compare_additive_schema(current, pointer, "jwst-050")
    assert result["legacy_fields_identical"] and result["comparison"] == "legacy_projection_hash"


def test_projection_preserves_original_csv_quoting_and_crlf_bytes(tmp_path, monkeypatch):
    current, reference, pointer = reference_and_current(tmp_path, monkeypatch)
    for name in baseline.HASHED_FILES:
        for directory in (current, reference):
            rewrite_csv(directory / name, lambda rows: rows[1].__setitem__(0, 'quoted,"text"\nsecond line'))
    pointer = baseline.build_pointer(reference.parent, tag="t", main="m", evidence=str(reference.parent))
    result = baseline.compare_additive_schema(current, pointer, "jwst-050")
    assert result["legacy_fields_identical"] and result["projected_hashes"] == baseline.expected_hashes(pointer, "jwst-050")
