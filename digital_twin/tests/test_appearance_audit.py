"""Appearance audit: on the published JWST v1.1 package it finds the defects the reconstruction carries (coincident segment faces and bodies, height maps decoded as normals, placeholder bindings), its normal-map rule separates a height map from a true normal map, and its coincidence rule separates a shared plane from a recessed one."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dtlib import appearance_audit as aa
from dtlib import appearance_spec as asp

ROOT = Path(__file__).resolve().parents[1]
V11 = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda")
RAW = Path("/data/shared/raw/jwst_geometry/model_a")
THRESHOLDS = aa.Thresholds(
    grayscale_spread_max=0.02,
    below_surface_fraction_max=0.01,
    uv_abs_max=100.0,
    coincident_tolerance_m=0.001,
    footprint_iou_min=0.8,
    tint_hue_low_deg=250.0,
    tint_hue_high_deg=355.0,
    tint_saturation_min=0.05,
    faceted_fraction_max=0.1,
    faceted_angle_deg=1.0,
    faceted_crease_deg=30.0,
)


@pytest.fixture(scope="module")
def v11_result() -> aa.AuditResult:
    if not V11.is_file():
        pytest.skip(f"published package absent: {V11}")
    spec = asp.load(ROOT / "config/targets/jwst/appearance_spec.yaml")
    classes = {row["class"] for row in spec["bindings"]}
    return aa.audit(
        V11,
        evaluable_classes=classes,
        optical_classes={"primary_mirror_segment", "secondary_mirror", "sunshield_membrane"},
        label_attribute="semantic:class",
        measured_root="/World/Looks/MeasuredMaterials",
        library_root="/World/Looks/MaterialLibrary",
        thresholds=THRESHOLDS,
        shading_network=RAW / "shading_network_model_a.json",
        spec_bindings=asp.bindings(spec),
        faceting_classes={"primary_mirror_segment", "secondary_mirror"},
    )


def test_v11_segment_faces_share_planes_with_their_bodies(v11_result: aa.AuditResult) -> None:
    segment_pairs = v11_result.pairs[(v11_result.pairs["class_a"] == "primary_mirror_segment") & (v11_result.pairs["class_b"] == "mirror_backplane_support")]
    assert segment_pairs["a"].nunique() == 18
    assert float(segment_pairs["plane_gap_m"].max()) < THRESHOLDS.coincident_tolerance_m


def test_v11_height_maps_decoded_as_normals_are_found(v11_result: aa.AuditResult) -> None:
    checks = v11_result.summary["normal_map_checks"]
    gold = [c for c in checks if Path(c["map"]).name == "09_jwst_a_refl_gold01.png"]
    assert gold and not gold[0]["valid"] and gold[0]["below_surface_fraction"] > 0.5
    assert v11_result.summary["findings_by_kind"]["invalid_normal_map"] > 0


def test_v11_placeholder_and_spec_mismatch_bindings_are_found(v11_result: aa.AuditResult) -> None:
    kinds = v11_result.summary["findings_by_kind"]
    assert kinds["placeholder_material"] > 0
    assert kinds["spec_mismatch"] > 0
    pink = v11_result.prims[v11_result.prims["shading_group"].str.contains("pinkmli|pmli", regex=True)]
    assert not pink.empty and (pink["family"] != pink["expected_family"]).all()


def test_normal_map_rule_separates_height_maps_from_normal_maps(tmp_path: Path) -> None:
    height = (np.random.default_rng(50).random((64, 64)) * 255).astype(np.uint8)
    Image.fromarray(np.stack([height] * 3, axis=2)).save(tmp_path / "height.png")
    flat = np.zeros((64, 64, 3), dtype=np.uint8)
    flat[..., 0], flat[..., 1], flat[..., 2] = 128, 128, 255
    Image.fromarray(flat).save(tmp_path / "normal.png")
    assert not aa.normal_map_check(str(tmp_path / "height.png"), thresholds=THRESHOLDS)["valid"]
    assert aa.normal_map_check(str(tmp_path / "normal.png"), thresholds=THRESHOLDS)["valid"]


def test_coincidence_rule_separates_shared_and_recessed_planes() -> None:
    face = {"prim": "/A", "class": "primary_mirror_segment", "x0": 0.855, "y0": 0.0, "z0": 0.0, "x1": 1.040, "y1": 1.5, "z1": 1.3}
    shared = {"prim": "/B", "class": "mirror_backplane_support", "x0": 0.926, "y0": 0.0, "z0": 0.0, "x1": 1.040, "y1": 1.5, "z1": 1.3}
    recessed = dict(shared, prim="/C", x0=0.920, x1=1.034)
    assert len(aa.coincident_pairs(pd.DataFrame([face, shared]), optical_classes={"primary_mirror_segment"}, thresholds=THRESHOLDS)) == 1
    assert aa.coincident_pairs(pd.DataFrame([face, recessed]), optical_classes={"primary_mirror_segment"}, thresholds=THRESHOLDS).empty


def test_authored_part_resolves_its_group_from_the_prim_it_binds() -> None:
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    whole = UsdGeom.Mesh.Define(stage, "/Panel").GetPrim()
    whole.CreateAttribute("appearance:group", Sdf.ValueTypeNames.String).Set("panel_back")
    split = UsdGeom.Mesh.Define(stage, "/Radiator").GetPrim()
    subset = UsdGeom.Subset.Define(stage, "/Radiator/wfi_radiator").GetPrim()
    plain = UsdGeom.Mesh.Define(stage, "/Ring").GetPrim()
    sources = aa._SourceStages()
    assert aa.source_groups(sources, whole, "", {}) == ("", "panel_back")
    assert aa.source_groups(sources, split, subset.GetName(), {}) == ("", "wfi_radiator")
    assert aa.source_groups(sources, plain, "", {}) == ("", "")
