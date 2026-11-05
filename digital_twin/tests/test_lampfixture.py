"""The lamp photometry fixture's analytic expectations and its stage authoring, which the GPU run reads against."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdLux

from dtlib import lampfixture as lf


def test_hard_cone_intensity_spreads_flux_over_the_cone_solid_angle():
    assert lf.hard_cone_intensity(2 * math.pi, 90.0) == pytest.approx(1.0)
    assert lf.hard_cone_intensity(21987.8477, 22.0) == pytest.approx(21987.8477 / (2 * math.pi * (1 - math.cos(math.radians(22.0)))))


def test_exposure_for_level_inverts_the_camera_law():
    radiance = lf.lambert_radiance(0.5, 132100.0)
    t = lf.exposure_for_level(0.18, radiance, film_iso=100.0, f_number=5.0, responsivity=1.0, gain_ratio=3.135)
    assert lf.camera_level(radiance, exposure_time_s=t, film_iso=100.0, f_number=5.0, responsivity=1.0, gain_ratio=3.135) == pytest.approx(0.18)


def test_backproject_recovers_a_plane_point():
    # a camera 10 m above the origin looking down -Z with +Y up in the USD row-vector convention
    width, height, fx = 64, 48, 50.0
    matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 10, 1]], dtype=float)
    intrinsics = {"fx": fx, "fy": fx, "cx": width / 2, "cy": height / 2}
    v, u = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
    ray = np.stack([(u - width / 2) / fx, -(v - height / 2) / fx, -np.ones_like(u)], axis=-1)
    distance = 10.0 * np.linalg.norm(ray, axis=-1)
    world = lf.backproject(distance, matrix, intrinsics)
    assert np.allclose(world[..., 2], 0.0, atol=1e-9)
    assert np.allclose(world[..., 0], (u - width / 2) / fx * 10.0)


def test_author_composes_one_light_per_variant(tmp_path: Path):
    source_layer = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source_layer))
    light = UsdLux.SphereLight.Define(stage, "/World/Lamp")
    light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI", "ShapingAPI"]))
    light.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(1000.0)
    light.CreateTreatAsPointAttr(True)
    UsdGeom.Xformable(light).AddTranslateOp().Set((5.0, 5.0, 5.0))
    stage.GetRootLayer().Save()
    source = lf.light_source(source_layer, "/World/Lamp")
    cases = [
        {"name": "lamp", "source": source, "light_position": (0.0, 0.0, 10.0), "emit_toward": (0.0, 0.0, -1.0)},
        {"name": "lamp_double", "source": source, "overrides": {"photometric:power": 2000.0}, "light_position": (0.0, 0.0, 5.0), "emit_toward": (0.0, 0.0, -1.0)},
        {"name": "dark", "source": None},
    ]
    record = lf.author(tmp_path / "fixture.usda", cases, panel_albedo=0.5, panel_half_m=10.0, mirror_centre=(100.0, 0.0, 0.0), mirror_half_m=5.0, mirror_colour=(0.9, 0.7, 0.3), mirror_roughness=0.08)
    rows = {row["case"]: row for row in record["cases"]}
    assert rows["lamp"]["photometric:power"] == pytest.approx(1000.0)
    assert rows["lamp_double"]["photometric:power"] == pytest.approx(2000.0)
    assert rows["lamp"]["emits"] == [0.0, 0.0, -1.0]
    assert rows["lamp"]["position"] == [0.0, 0.0, 10.0]
    assert "PhotometricAreaLightAPI" in rows["lamp"]["api_schemas"]
    assert rows["dark"]["lights"] == 0
    assert record["meters_per_unit"] == 1.0
