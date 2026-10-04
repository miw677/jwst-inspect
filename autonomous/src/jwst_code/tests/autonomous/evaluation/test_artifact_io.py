"""Metadata publication preserves strict training numbers and complete concurrent reads."""
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from autonomous.evaluation.artifact_io import atomic_json, read_json


def test_strict_training_metadata_keeps_previous_file_on_invalid_number(tmp_path):
    path = tmp_path / "training_report.json"
    atomic_json(path, {"loss": 0.5}, nonfinite="error")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        atomic_json(path, {"loss": float("nan")}, nonfinite="error")
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []
    atomic_json(path, {"loss": float("nan")})
    assert read_json(path) == {"loss": None}


def test_concurrent_writers_publish_complete_values_and_remove_owned_temporaries(tmp_path):
    path = tmp_path / "status.json"
    records = [{"writer": i, "values": [i] * 100} for i in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda value: atomic_json(path, value), records))
    assert read_json(path) in records
    assert list(tmp_path.glob("*.tmp")) == []


def test_missing_file_default_does_not_hide_corrupt_evidence(tmp_path):
    path = tmp_path / "report.json"
    assert read_json(path, {"missing": True}) == {"missing": True}
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_json(path, {})
