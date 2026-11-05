from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_tool():
    spec = importlib.util.spec_from_file_location("compare_temporal_runs", ROOT / "tools" / "compare_temporal_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_field_differences_name_every_changed_field_with_list_positions_folded():
    tool = load_tool()
    reference = {"registry_sha256": "a", "seed": 50, "events": [{"registry_sha256": "a", "t": 1.0}, {"registry_sha256": "a", "t": 2.0}]}
    candidate = {"registry_sha256": "b", "seed": 50, "events": [{"registry_sha256": "b", "t": 1.0}, {"registry_sha256": "b", "t": 2.5}], "extra": 1}
    assert tool.field_differences(reference, candidate) == {".registry_sha256", ".events[].registry_sha256", ".events[].t", ".extra"}


def test_a_stream_that_differs_or_a_file_on_one_side_fails_reproduction(tmp_path):
    tool = load_tool()
    reference, candidate = tmp_path / "ref", tmp_path / "cand"
    for tree in (reference, candidate):
        (tree / "episodes/jwst/truth").mkdir(parents=True)
    (reference / "episodes/jwst/truth/a.inertial.parquet").write_bytes(b"one")
    (candidate / "episodes/jwst/truth/a.inertial.parquet").write_bytes(b"two")
    (reference / "episodes/jwst/truth/b.json").write_text(json.dumps({"elapsed_s": 1.0, "status": "ok"}))
    assert tool.compare_one("stream", "episodes/jwst/truth/a.inertial.parquet", reference, candidate)["status"] == "differs"
    assert tool.compare_one("truth", "episodes/jwst/truth/b.json", reference, candidate)["status"] == "missing_candidate"
    (candidate / "episodes/jwst/truth/b.json").write_text(json.dumps({"elapsed_s": 2.0, "status": "ok"}))
    row = tool.compare_one("truth", "episodes/jwst/truth/b.json", reference, candidate)
    assert (row["status"], row["differing_fields"]) == ("fields_differ", ".elapsed_s")
