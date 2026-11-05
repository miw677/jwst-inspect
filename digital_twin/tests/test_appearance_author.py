"""Schema-2 family authoring: tokens expand recovered groups to stage leaves without collisions, detail maps are real normal maps at physical scale, and composition reads the authored tokens."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

from dtlib import appearance_author as aa
from dtlib import appearance_spec
from programs import scene_compose, subtree_assemble

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = {
    "jwst": Path("/data/shared/raw/jwst_geometry/model_a/shading_network_model_a.json"),
    "roman": Path("/data/shared/raw/roman_geometry/shading_network_roman.json"),
}


def defaults(name: str, default: object, *_: object, **__: object) -> object:
    return default


@pytest.mark.parametrize("target", sorted(NETWORKS))
def test_tokens_never_claim_one_leaf_twice(target: str) -> None:
    if not NETWORKS[target].is_file():
        pytest.skip(f"network absent: {NETWORKS[target]}")
    spec = appearance_spec.load(ROOT / f"config/targets/{target}/appearance_spec.yaml")
    leaves = aa.invert_groups(subtree_assemble.load_group_lookup(NETWORKS[target]))
    tokens = [token for family in spec["families"] for token in aa.applies_to(spec, family, leaves)]
    repeated = [token for token, count in Counter(tokens).items() if count > 1]
    assert not repeated, f"tokens bound by two families: {repeated}"


def test_group_expands_to_leaves_and_unmapped_names_stay() -> None:
    spec = {"bindings": [{"class": "bus", "groups": ["goldSG", "lambert1", "*"], "family": "f"}]}
    assert aa.applies_to(spec, "f", {"goldSG": ["gold_a", "gold_b"]}) == ["bus|*", "bus|gold_a", "bus|gold_b", "bus|lambert1"]


def test_crinkle_detail_is_upward_and_at_scale(tmp_path: Path) -> None:
    family = appearance_spec.ResolvedFamily("mli", "l", "declared_grey", {"reflectance": 0.05}, 0.0, 0.35, False, {"kind": "crinkle", "crinkle_correlation_m": 0.02, "crinkle_rms_height_m": 0.0006, "stitch_period_m": 0.3, "stitch_width_m": 0.004, "stitch_depth_m": 0.0008}, [])
    detail = aa.detail_map(family, height_dir=tmp_path, out_dir=tmp_path, size=256, metres_per_texture_unit=1.0, seed=50)
    assert detail is not None and detail.path.is_file()
    rgb = np.asarray(Image.open(detail.path).convert("RGB"))
    assert rgb.shape[:2] == (256, 256)
    assert (rgb[..., 2] >= 128).all(), "every encoded normal faces out of the surface"
    assert detail.parameters["crinkle_px"] == pytest.approx(0.02 * 256)


def test_authored_tokens_compose(tmp_path: Path) -> None:
    spec = appearance_spec.load(ROOT / "config/targets/jwst/appearance_spec.yaml")
    families = {f.name: f for f in appearance_spec.resolve(spec, defaults)}
    layer = tmp_path / "layer.usda"
    stage = Usd.Stage.CreateNew(str(layer))
    UsdGeom.Xform.Define(stage, "/World")
    tokens = ["mirror_backplane_support|mirror_blinn", "secondary_mirror|*"]
    aa.author_family(stage, "/World/Looks/MeasuredMaterials", families["beryllium_substrate"], spec, {"rgb_linear": (0.5, 0.5, 0.5), "luminous_reflectance": 0.5, "outside_fraction": 0.0}, tokens=tokens)
    stage.GetRootLayer().Save()
    lookup = scene_compose.class_materials([layer])
    assert lookup[("mirror_backplane_support", "mirror_blinn")].endswith("/beryllium_substrate")
    assert ("secondary_mirror", "*") in lookup


def test_tokens_supersede_the_class_wide_attribute(tmp_path: Path) -> None:
    spec = appearance_spec.load(ROOT / "config/targets/jwst/appearance_spec.yaml")
    families = {f.name: f for f in appearance_spec.resolve(spec, defaults)}
    layer = tmp_path / "layer.usda"
    stage = Usd.Stage.CreateNew(str(layer))
    UsdGeom.Xform.Define(stage, "/World")
    colour = {"rgb_linear": (0.5, 0.5, 0.5), "luminous_reflectance": 0.5, "outside_fraction": 0.0}
    aa.author_family(stage, "/World/Looks/MeasuredMaterials", families["si_coated_kapton_membrane"], spec, colour, tokens=["sunshield_membrane|shld_pink1"])
    aa.author_family(stage, "/World/Looks/MeasuredMaterials", families["aluminised_kapton_membrane"], spec, colour, tokens=["sunshield_membrane|*"])
    stage.GetRootLayer().Save()
    lookup = scene_compose.class_materials([layer])
    assert lookup[("sunshield_membrane", "shld_pink1")].endswith("/si_coated_kapton_membrane")
    assert lookup[("sunshield_membrane", "*")].endswith("/aluminised_kapton_membrane")


@pytest.mark.parametrize("thin_walled", [False, True])
def test_detail_normal_maps_are_tagged_raw(tmp_path: Path, thin_walled: bool) -> None:
    family = appearance_spec.ResolvedFamily("mli", "l", "declared_grey", {"reflectance": 0.05}, 0.0, 0.35, thin_walled, {}, [])
    stage = Usd.Stage.CreateNew(str(tmp_path / "layer.usda"))
    UsdGeom.Xform.Define(stage, "/World")
    colour = {"rgb_linear": (0.5, 0.5, 0.5), "luminous_reflectance": 0.5, "outside_fraction": 0.0}
    material = aa.author_family(stage, "/World/Looks", family, {"families": {"mli": {}}}, colour, tokens=["bus|*"], normal_asset="./textures/mli_detail_normal.png", colour_asset="./textures/mli_colour.png")
    shader = UsdShade.Shader(stage.GetPrimAtPath(f"{material.GetPath()}/MdlSurface"))
    normal, colour_input = ("geometry_normal_image", "diffuse_reflection_color_image") if thin_walled else ("normalmap_texture", "diffuse_texture")
    assert shader.GetInput(normal).GetAttr().GetColorSpace() == "raw", "RTX decodes an untagged 8-bit normal map as sRGB"
    assert shader.GetInput(colour_input).GetAttr().GetColorSpace() == "", "a colour map keeps the renderer's sRGB default"
