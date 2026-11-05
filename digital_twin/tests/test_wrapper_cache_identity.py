"""A wrapper stage authored per run names its sibling layers relatively, so two runs of one scene share a capture cache key."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom

from dtlib import cache, renderstage
from programs import validation_sun


def _upstream(tmp_path: Path) -> Path:
    path = tmp_path / "upstream" / "scene.usda"
    path.parent.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Environment")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().Save()
    return path


def _run(run_dir: Path, upstream: Path) -> Path:
    usd = run_dir / "usd"
    usd.mkdir(parents=True)
    views = [{"name": "face_on", "position": [10.0, 0.0, 0.0], "look_at": [0.0, 0.0, 0.0]}]
    sun = usd / "validation_sun_v1.usda"
    validation_sun.author(sun, views, up_axis="Z", meters_per_unit=1.0, azimuth_offset_deg=0.0, elevation_offset_deg=0.0, elevation_limit_deg=60.0, default_selection="face_on")
    (usd / "rebuild").mkdir()
    nested = usd / "rebuild" / "stage.usda"
    validation_sun.wrap(nested, [upstream], up_axis="Z", meters_per_unit=1.0)
    return validation_sun.wrap(usd / "scene_validation.usda", [sun, nested, upstream], up_axis="Z", meters_per_unit=1.0)


def test_sibling_layers_are_relative_and_upstream_layers_absolute(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    wrapper = _run(tmp_path / "runs" / "run_a", upstream)
    assert list(Usd.Stage.Open(str(wrapper)).GetRootLayer().subLayerPaths) == ["./validation_sun_v1.usda", "./rebuild/stage.usda", str(upstream)]


def test_two_runs_compose_the_same_stage_and_share_the_cache_key(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    first = _run(tmp_path / "runs" / "run_a", upstream)
    second = _run(tmp_path / "runs" / "run_b", upstream)
    assert first.read_bytes() == second.read_bytes()
    for wrapper in (first, second):
        stage = Usd.Stage.Open(str(wrapper))
        assert stage.GetPrimAtPath("/World/Environment/Sun").IsValid()
        assert {Path(layer.realPath).resolve() for layer in stage.GetUsedLayers() if not layer.anonymous} >= {wrapper.parent.resolve() / "validation_sun_v1.usda", upstream.resolve()}
    assert cache.cache_key(inputs=renderstage.stage_inputs(first)) == cache.cache_key(inputs=renderstage.stage_inputs(second))


def _absolute_run(run_dir: Path, upstream: Path, intensity: float) -> Path:
    stages = run_dir / "stages"
    stages.mkdir(parents=True)
    lighting = Usd.Stage.CreateNew(str(stages / "lighting_g00.usda"))
    light = lighting.OverridePrim("/World/Environment")
    light.CreateAttribute("intensity", Sdf.ValueTypeNames.Float).Set(intensity)
    lighting.GetRootLayer().Save()
    layer = Sdf.Layer.CreateNew(str(stages / "stage_g00.usda"))
    layer.subLayerPaths = [str(stages / "lighting_g00.usda"), str(upstream)]
    layer.Save()
    return stages / "stage_g00.usda"


def test_absolute_per_run_sublayers_share_the_stage_identity(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    first = _absolute_run(tmp_path / "runs" / "run_a", upstream, 1.0)
    second = _absolute_run(tmp_path / "runs" / "run_b", upstream, 1.0)
    assert first.read_bytes() != second.read_bytes()
    assert renderstage.stage_identity(first) == renderstage.stage_identity(second)


def test_a_changed_sibling_layer_changes_the_stage_identity(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    first = _absolute_run(tmp_path / "runs" / "run_a", upstream, 1.0)
    second = _absolute_run(tmp_path / "runs" / "run_b", upstream, 2.0)
    assert renderstage.stage_identity(first) != renderstage.stage_identity(second)


def test_a_changed_upstream_changes_the_stage_identity(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    wrapper = _absolute_run(tmp_path / "runs" / "run_a", upstream, 1.0)
    before = renderstage.stage_identity(wrapper)
    stage = Usd.Stage.Open(str(upstream))
    UsdGeom.Xform.Define(stage, "/World/Added")
    stage.GetRootLayer().Save()
    assert renderstage.stage_identity(wrapper) != before


def test_a_dependency_missing_from_disk_is_refused(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path)
    layer = Sdf.Layer.CreateNew(str(tmp_path / "wrapper.usda"))
    layer.subLayerPaths = [str(upstream), str(tmp_path / "absent.usda")]
    layer.Save()
    with pytest.raises(RuntimeError, match="not on disk"):
        renderstage.stage_identity(tmp_path / "wrapper.usda")
