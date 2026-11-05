"""The fixture camera is read through the inspector specification: a sheet's own camera block, or the block a later specification adopts and pins."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dtlib import lanefixtures

V3_SPEC = Path("/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_spec_v1_2.yaml")


def test_v3_specification_adopts_its_pinned_camera_block() -> None:
    if not V3_SPEC.is_file():
        pytest.skip(f"inspector v3 specification absent: {V3_SPEC}")
    camera, source = lanefixtures.published_camera(V3_SPEC)
    pinned = yaml.safe_load(V3_SPEC.read_text())["extends"]
    assert source["camera_source"] == pinned["path"] and source["camera_source_sha256"] == pinned["sha256"]
    assert camera == yaml.safe_load(Path(pinned["path"]).read_text())["camera"]


def test_a_stale_pin_is_refused(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.yaml"
    sheet.write_text(yaml.safe_dump({"camera": {"resolution_pixels": [4, 3]}}))
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"extends": {"path": str(sheet), "sha256": "0" * 64}, "sensors": {"camera": {"geometry": {"source": f"{sheet} camera block"}}}}))
    with pytest.raises(ValueError, match="differs from"):
        lanefixtures.published_camera(spec)
