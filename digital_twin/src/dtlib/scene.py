"""Author the root layer a stage composes: the delivered geometry under one prim plus the authored sublayers in strength order."""

from __future__ import annotations

from pathlib import Path

from pxr import Sdf, Usd, UsdGeom


def compose_root(path: Path, *, source: Path, sublayers: list[Path], up_axis: str, meters_per_unit: float, target_prim: str = "/World/Target", relative_to: Path | None = None) -> Path:
    """Write (or rewrite in place) a root layer referencing the source under target_prim and sublayering the given layers, strongest first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.Find(str(path)) or Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None
    if layer is None:
        layer = Sdf.Layer.CreateNew(str(path))
    else:
        layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, float(meters_per_unit))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.DefinePrim(target_prim, "Xform").GetReferences().AddReference(str(source))
    if relative_to is not None:
        layer.subLayerPaths = [f"./{Path(p).relative_to(relative_to).as_posix()}" for p in sublayers]
    else:
        layer.subLayerPaths = [str(p) for p in sublayers]
    layer.Save()
    return path


NON_GEOMETRY_SCOPES = ("Zones", "Environment", "Looks", "SemanticClasses", "MassByClass")


def target_bound(stage: Usd.Stage, *, world_prim: str = "/World", exclude: tuple[str, ...] = NON_GEOMETRY_SCOPES) -> tuple[list[float], list[float]]:
    """World-space AABB (min, max) of every geometry subtree under the world prim, skipping the non-geometry scopes; raises when nothing has extent."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    low = [float("inf")] * 3
    high = [float("-inf")] * 3
    counted = 0
    for child in stage.GetPrimAtPath(world_prim).GetChildren():
        if child.GetName() in exclude:
            continue
        box = cache.ComputeWorldBound(child).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        counted += 1
        low = [min(low[i], box.GetMin()[i]) for i in range(3)]
        high = [max(high[i], box.GetMax()[i]) for i in range(3)]
    if counted == 0:
        raise ValueError(f"no geometry subtree under {world_prim} has an extent; children={[c.GetName() for c in stage.GetPrimAtPath(world_prim).GetChildren()]}")
    return low, high


def envelope(stage: Usd.Stage, **kwargs: object) -> dict[str, object]:
    """The target envelope a stage measures: centre, extent and the bounding-sphere radius of the geometry subtrees."""
    low, high = target_bound(stage, **kwargs)
    extent = [high[i] - low[i] for i in range(3)]
    centre = [(high[i] + low[i]) / 2 for i in range(3)]
    radius = float(sum((e / 2) ** 2 for e in extent) ** 0.5)
    return {"min": low, "max": high, "centre": centre, "extent": extent, "radius_m": radius}
