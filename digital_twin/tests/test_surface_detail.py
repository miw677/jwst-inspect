"""Tests for surface detail at physical scale: metres per texture unit on a known quad, seam and crinkle fields, normal encoding and blending, roughness maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from dtlib import surface_detail as sd


def quad_stage(tmp_path: Path, side_m: float, uv_span: float) -> tuple[Usd.Stage, str]:
    stage = Usd.Stage.CreateNew(str(tmp_path / "quad.usda"))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Quad")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(side_m, 0, 0), Gf.Vec3f(side_m, side_m, 0), Gf.Vec3f(0, side_m, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (uv_span, 0), (uv_span, uv_span), (0, uv_span)])
    material = UsdShade.Material.Define(stage, "/World/Looks/Foil")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return stage, "/World/Looks/Foil"


def test_metres_per_uv_on_a_known_quad(tmp_path: Path) -> None:
    stage, path = quad_stage(tmp_path, side_m=2.0, uv_span=0.5)
    scale = sd.metres_per_uv(stage, path)
    assert scale["meshes_measured"] == 1 and scale["median_m"] == pytest.approx(4.0)


def test_metres_per_uv_refuses_an_unbound_material(tmp_path: Path) -> None:
    stage, _ = quad_stage(tmp_path, side_m=1.0, uv_span=1.0)
    with pytest.raises(ValueError, match="no mesh bound"):
        sd.metres_per_uv(stage, "/World/Looks/Absent")


def test_seam_grid_is_tileable_and_troughs_reach_depth_one() -> None:
    height = sd.seam_height(64, period_px=16.0, width_px=4.0)
    assert height.min() == pytest.approx(-1.0) and height.max() == 0.0
    assert np.array_equal(height, np.roll(height, 16, axis=0)) and np.array_equal(height, np.roll(height, 16, axis=1))


def test_crinkle_is_unit_variance_and_seeded() -> None:
    a = sd.crinkle_height(128, correlation_px=3.0, seed=50)
    b = sd.crinkle_height(128, correlation_px=3.0, seed=50)
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(0.0, abs=1e-12) and a.std() == pytest.approx(1.0)


def test_flat_height_encodes_the_straight_up_normal() -> None:
    rgb = sd.height_to_normal(np.zeros((8, 8)), strength=5.0)
    assert np.all(rgb[..., 0] == 128) and np.all(rgb[..., 1] == 128) and np.all(rgb[..., 2] == 255)


def test_blending_with_a_flat_map_returns_the_base() -> None:
    base = sd.height_to_normal(sd.seam_height(32, 8.0, 3.0), strength=2.0)
    flat = sd.height_to_normal(np.zeros((32, 32)), strength=1.0)
    assert np.abs(sd.blend_normals(base, flat).astype(int) - base.astype(int)).max() <= 1


def test_roughness_map_keeps_the_configured_mean() -> None:
    field = sd.roughness_field(256, mean=0.35, log_sigma=0.25, correlation_px=4.0, seed=50)
    assert field.dtype == np.uint8
    assert field.mean() / 255.0 == pytest.approx(0.35, abs=0.01)


def test_period_in_pixels_and_png_roundtrip(tmp_path: Path) -> None:
    assert sd.period_px(1.83, 3.66, 2048) == pytest.approx(1024.0)
    path = sd.write_png(tmp_path / "n.png", sd.height_to_normal(np.zeros((4, 4)), 1.0))
    assert np.array_equal(np.asarray(Image.open(path)), sd.height_to_normal(np.zeros((4, 4)), 1.0))


def test_tile_period_snaps_to_whole_periods_and_flags_scale_limits() -> None:
    fits = sd.tile_period(1.83, 8.89, 2048)
    assert fits["periods_per_tile"] == 5 and not fits["scale_limited"]
    assert fits["effective_m"] == pytest.approx(8.89 / 5) and fits["period_px"] == pytest.approx(2048 / 5)
    limited = sd.tile_period(0.30, 0.083, 2048)
    assert limited["periods_per_tile"] == 1 and limited["scale_limited"] and limited["effective_m"] == pytest.approx(0.083)
