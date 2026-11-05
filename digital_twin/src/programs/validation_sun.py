"""Author a per-view validationSun variant set: one orientation-only sun variant per rig view.

The epoch environment carries one distant sun with no authored orientation, so any single direction leaves
the cameras on the anti-sun side staring at unlit geometry that no exposure can recover; the chain measured
exactly that on the week 4 validation set and again on the week 5 filmstrip. This module authors a separate
layer holding a validationSun variant set on /World/Environment, one variant per view, each swinging the same
calibrated light toward that camera by a configured azimuth and elevation offset from the camera direction.
The variants carry orientation only; intensity, colour and angular diameter compose unchanged from the
published environment layer, and the candidate stages stay untouched because the layer composes over them
through a wrapper stage built by wrap().
"""

from __future__ import annotations

from collections.abc import Callable  # view payloads and progress callbacks
from pathlib import Path  # layer paths
from typing import Any

import numpy as np  # camera direction math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # variant and light authoring

VARIANT_SET = "validationSun"
SUN_PATH = "/World/Environment/Sun"
ENVIRONMENT_PATH = "/World/Environment"


def author(
    path: Path,
    views: list[dict[str, Any]],
    *,
    up_axis: str,
    meters_per_unit: float,
    azimuth_offset_deg: float,
    elevation_offset_deg: float,
    elevation_limit_deg: float,
    default_selection: str,
    step: Callable[..., None] | None = None,
) -> dict[str, list[float]]:
    """Author the validationSun variant set at path, one orientation-only sun variant per view, and return the directions."""
    names = [view["name"] for view in views]
    if default_selection not in names:
        raise ValueError(f"default selection {default_selection!r} is not a view; views are {names}")
    sun_stage = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    sun_stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(sun_stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(sun_stage, meters_per_unit)
    sun_world = UsdGeom.Xform.Define(sun_stage, "/World")
    sun_stage.SetDefaultPrim(sun_world.GetPrim())
    environment_prim = UsdGeom.Xform.Define(sun_stage, ENVIRONMENT_PATH).GetPrim()
    variants = environment_prim.GetVariantSets().AddVariantSet(VARIANT_SET)
    limit = np.radians(elevation_limit_deg)
    directions: dict[str, list[float]] = {}
    for view in views:
        camera_dir = np.asarray(view["position"], dtype=float) - np.asarray(view["look_at"], dtype=float)
        camera_dir = camera_dir / np.linalg.norm(camera_dir)
        azimuth = float(np.arctan2(camera_dir[1], camera_dir[0]) + np.radians(azimuth_offset_deg))
        elevation = float(np.clip(np.arcsin(np.clip(camera_dir[2], -1.0, 1.0)) + np.radians(elevation_offset_deg), -limit, limit))
        direction = Gf.Vec3d(float(np.cos(elevation) * np.cos(azimuth)), float(np.cos(elevation) * np.sin(azimuth)), float(np.sin(elevation)))
        variants.AddVariant(view["name"])
        variants.SetVariantSelection(view["name"])
        with variants.GetVariantEditContext():
            sun = UsdLux.DistantLight.Define(sun_stage, SUN_PATH)
            sun_xform = UsdGeom.Xformable(sun.GetPrim())
            sun_xform.ClearXformOpOrder()
            sun_xform.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), direction).GetQuat()))
            environment_prim.CreateAttribute("lighting:validationView", Sdf.ValueTypeNames.String).Set(view["name"])
            environment_prim.CreateAttribute("lighting:sunDirection", Sdf.ValueTypeNames.Double3).Set(direction)
        directions[view["name"]] = [float(direction[0]), float(direction[1]), float(direction[2])]
        print(f"[VALIDATION SUN] view={view['name']} azimuth_deg={np.degrees(azimuth):.1f} elevation_deg={np.degrees(elevation):.1f} layer={path.name}", flush=True)
        if step is not None:
            step(view=view["name"], sun_azimuth_deg=float(np.degrees(azimuth)), sun_elevation_deg=float(np.degrees(elevation)))
    variants.SetVariantSelection(default_selection)
    sun_stage.GetRootLayer().Save()
    return directions


def sublayer_path(layer: Path | str, stage_path: Path) -> str:
    """Return how a stage at stage_path names a sublayer: relative when the layer sits under the stage's directory, absolute otherwise."""
    # a run writes its wrapper beside its own layers, and the capture cache hashes the wrapper's bytes, so a run-directory path in them would miss every later run's cache
    resolved, anchor = Path(layer).resolve(), stage_path.parent.resolve()
    return f"./{resolved.relative_to(anchor).as_posix()}" if resolved.is_relative_to(anchor) else str(layer)


def wrap(path: Path, sublayers: list[Path], *, up_axis: str, meters_per_unit: float) -> Path:
    """Compose the given layers, strongest first, into a wrapper stage at path with /World as the default prim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    wrapper.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(wrapper, up_axis)
    UsdGeom.SetStageMetersPerUnit(wrapper, meters_per_unit)
    wrapper.GetRootLayer().subLayerPaths = [sublayer_path(layer, path) for layer in sublayers]
    world = wrapper.GetPrimAtPath("/World")
    if not world:
        raise RuntimeError(f"no /World composes from {[Path(p).name for p in sublayers]}; the wrapper at {path} would be empty")
    wrapper.SetDefaultPrim(world)
    wrapper.GetRootLayer().Save()
    return path
