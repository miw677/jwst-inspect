"""OI-16: a grayscale bump map wired into a normal input is refused; a tangent-space map passes; an unresolved file is a defect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdShade

from dtlib import normal_maps


def _stage(texture: str) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    material = UsdShade.Material.Define(stage, "/World/Looks/M")
    surface = UsdShade.Shader.Define(stage, "/World/Looks/M/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    tex = UsdShade.Shader.Define(stage, "/World/Looks/M/Normal")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    return stage


def _png(path: Path, rgb: tuple[int, int, int]) -> str:
    Image.fromarray(np.full((16, 16, 3), rgb, dtype=np.uint8)).save(path)
    return str(path)


def test_grayscale_bump_map_is_refused(tmp_path: Path) -> None:
    rows = normal_maps.audit(_stage(_png(tmp_path / "bump.png", (128, 128, 128))))
    assert [r.verdict for r in rows] == ["not_tangent_space"]
    assert normal_maps.defects(rows)


def test_tangent_space_map_passes(tmp_path: Path) -> None:
    rows = normal_maps.audit(_stage(_png(tmp_path / "normal.png", (128, 128, 255))))
    assert [r.verdict for r in rows] == ["tangent_space"]
    assert normal_maps.defects(rows) == []


def test_map_pointing_into_the_surface_is_refused(tmp_path: Path) -> None:
    rows = normal_maps.audit(_stage(_png(tmp_path / "inward.png", (200, 60, 20))))
    assert [r.verdict for r in rows] == ["not_tangent_space"]


def test_missing_texture_is_a_defect_not_a_guess(tmp_path: Path) -> None:
    rows = normal_maps.audit(_stage(str(tmp_path / "absent.png")))
    assert [r.verdict for r in rows] == ["unresolved"]
    assert normal_maps.defects(rows)
