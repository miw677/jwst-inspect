"""The rows the packaging process appends are readable by everything that reads the notebook's own rows.

Ten rows in the last run's registry had no attempt, no step and no origin, because packaging is a separate
process that appends to the same file and predates the stamps.
"""
from __future__ import annotations

import json

import nbsource


def packaging_register_source():
    _index, cell = nbsource.cell_containing("report_written_before_manifest")
    start = cell.index("def register(path, note):")
    return cell[start:cell.index("for produced, why in", start)]


def test_a_packaged_row_says_which_attempt_wrote_it():
    source = packaging_register_source()
    assert '"attempt": packaging_attempt' in source, "the row does not name the attempt that wrote it"
    assert '"origin": "measured"' in source, "packaging writes the bytes it registers, and the row must say so"
    assert '"step": "packaging"' in source, "the row belongs to no step, so a per-step reading of the registry drops it"


def test_the_attempt_comes_from_the_run_rather_than_from_a_guess():
    _index, cell = nbsource.cell_containing("report_written_before_manifest")
    assert 'packaging_attempt = max((int(r.get("attempt", 1) or 1) for r in registry_rows), default=1)' in cell, \
        "the attempt is no longer read off the rows the notebook left in this run"


def test_the_row_still_has_everything_it_had():
    source = packaging_register_source()
    for field in ("path", "run_id", "producer", "sha256", "bytes", "parameter_hash", "created_utc", "sources", "note"):
        assert f'"{field}"' in source, f"the packaging row lost its {field}"


def test_the_shape_matches_what_the_notebook_writes():
    """Both writers append to one file, so a reader of that file sees one shape."""
    _index, cell = nbsource.cell_containing("def record_artifact(")
    notebook_fields = {field for field in ("attempt", "step", "origin") if f'"{field}"' in cell}
    assert notebook_fields == {"attempt", "step", "origin"}, \
        f"the notebook's own rows no longer carry {sorted({'attempt', 'step', 'origin'} - notebook_fields)}"
    source = packaging_register_source()
    assert all(f'"{field}"' in source for field in notebook_fields), "the two writers disagree about the row shape"


def test_the_rows_this_was_written_for_are_the_ten_packaging_writes(latest_run):
    registry = latest_run / "outputs" / "reports" / "artifact_registry.jsonl"
    if not registry.exists():
        import pytest
        pytest.skip("no registry in this run tree")
    rows = [json.loads(line) for line in registry.read_text().splitlines() if line.strip()]
    unstamped = [row for row in rows if row.get("origin") is None]
    assert all(row.get("producer") == "13 package_run" for row in unstamped), (
        "a row with no origin came from somewhere other than packaging, so this is a different defect: "
        + ", ".join(sorted({row.get("producer", "?") for row in unstamped}))[:200])
