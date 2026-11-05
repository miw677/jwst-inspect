"""The pinned-file fetcher accepts bytes only when they reproduce the pin, read here from the published weights themselves."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_pinned_file", ROOT / "tools" / "fetch_pinned_file.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

WEIGHTS = Path("/data/shared/assets/digital_twin/resnet50_imagenet1k_weights/versions/v2")
needs_weights = pytest.mark.skipif(not (WEIGHTS / "provenance.json").is_file(), reason=f"published weights {WEIGHTS} are not readable here")


@needs_weights
def test_the_published_bytes_reproduce_their_pin(tmp_path):
    pin = json.loads((WEIGHTS / "provenance.json").read_text(encoding="utf-8"))
    record = tool.fetch((WEIGHTS / pin["file"]).as_uri(), pin["sha256"], tmp_path)
    assert record["sha256"] == pin["sha256"] and record["bytes"] == pin["bytes"]
    assert (tmp_path / pin["file"]).is_file() and (tmp_path / f"{pin['file']}.provenance.json").is_file()


@needs_weights
def test_a_digest_that_disagrees_writes_nothing(tmp_path):
    pin = json.loads((WEIGHTS / "provenance.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="refused"):
        tool.fetch((WEIGHTS / pin["file"]).as_uri(), "0" * 64, tmp_path)
    assert list(tmp_path.iterdir()) == []
