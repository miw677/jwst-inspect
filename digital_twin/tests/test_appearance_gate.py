"""Appearance integrity dimension of the release gate: both published releases carry the reconstruction defects and are refused, and the gate reads its settings from the file the release gate writes."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dtlib import appearance_audit as aa
from programs import acceptance_report

ROOT = Path(__file__).resolve().parents[1]
RELEASES = {
    "jwst": Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda"),
    "roman": Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v0_2/roman_inspect_scene_v0_2.usda"),
}


def knobs(target: str) -> dict:
    layers = [ROOT / "config/experiments/appearance_audit_v1.yaml", ROOT / f"config/targets/{target}/target.yaml"]
    values: dict = {}
    for layer in layers:
        values.update({k: (v["value"] if isinstance(v, dict) else v) for k, v in yaml.safe_load(layer.read_text(encoding="utf-8"))["knobs"].items()})
    return values


def gate_config(target: str, path: Path) -> Path:
    k = knobs(target)
    split = lambda text: {part for part in str(text).split(",") if part}  # noqa: E731
    thresholds = aa.Thresholds(
        grayscale_spread_max=k["AUDIT_GRAYSCALE_SPREAD_MAX"], below_surface_fraction_max=k["AUDIT_BELOW_SURFACE_MAX"], uv_abs_max=k["AUDIT_UV_ABS_MAX"],
        coincident_tolerance_m=k["AUDIT_COINCIDENT_TOLERANCE_M"], footprint_iou_min=k["AUDIT_FOOTPRINT_IOU_MIN"], tint_hue_low_deg=k["AUDIT_TINT_HUE_LOW_DEG"],
        tint_hue_high_deg=k["AUDIT_TINT_HUE_HIGH_DEG"], tint_saturation_min=k["AUDIT_TINT_SATURATION_MIN"], faceted_fraction_max=k["AUDIT_FACETED_FRACTION_MAX"],
        faceted_angle_deg=k["AUDIT_FACETED_ANGLE_DEG"], faceted_crease_deg=k["AUDIT_FACETED_CREASE_DEG"],
    )
    return aa.write_gate_config(
        path, spec=ROOT / k["APPEARANCE_SPEC"], thresholds=thresholds, optical_classes=split(k["APPEARANCE_OPTICAL_CLASSES"]),
        faceting_classes=split(k["APPEARANCE_FACETING_CLASSES"]), coated_families=split(k["AUDIT_COATED_FAMILIES"]),
        shading_network=Path(k["SHADING_NETWORK_JSON"]), label_attribute="semantic:class",
        measured_root="/World/Looks/MeasuredMaterials", library_root="/World/Looks/MaterialLibrary",
    )


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_published_releases_are_refused(target: str, tmp_path: Path) -> None:
    release = RELEASES[target]
    if not release.is_file():
        pytest.skip(f"published package absent: {release}")
    dimension = acceptance_report.check_appearance(release, gate_config(target, tmp_path / "appearance_gate.json"))
    assert dimension.name == acceptance_report.APPEARANCE_DIMENSION
    assert not dimension.passed
    assert dimension.detail, "a refused release names every finding"
