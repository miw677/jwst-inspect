"""Photometric calibration fixture for scene lights: one light per variant over a Lambertian panel and a gold mirror panel, cloned from the published prims, with the analytic expectations it is read against.

Every light is cloned from its published source prim (the mission scene's Sun, the inspector's floodlight, Group 3's
fill and Sun override), keeping its applied schemas and every authored input, and is re-posed so it lights a panel at
normal incidence. The panel is a UsdPreviewSurface Lambert surface of known albedo, so its radiance is albedo times
illuminance over pi; the mirror panel carries the release's gold-mirror reflectance and roughness, so a lamp beside
the camera shows the specular glint a Lambert expectation does not predict.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

FIXTURE_ROOT = "/World/Fixture"
LIGHT_PATH = f"{FIXTURE_ROOT}/Light"
VARIANT_SET = "light_case"
PANEL_CLASS = "fixture_panel"
MIRROR_CLASS = "fixture_mirror"
LUMA = np.array([0.2126, 0.7152, 0.0722])
SKIPPED_ATTRIBUTES = ("xformOp", "xformOpOrder", "extent", "visibility", "proxyPrim", "purpose")


def hard_cone_intensity(flux_lm: float, half_angle_deg: float) -> float:
    """Intensity of a flux spread uniformly over a cone of the given half-angle."""
    return float(flux_lm) / (2.0 * math.pi * (1.0 - math.cos(math.radians(float(half_angle_deg)))))


def lambert_radiance(albedo: float, illuminance: float) -> float:
    """Radiance of a Lambertian surface of the given albedo under the given illuminance."""
    return float(albedo) * float(illuminance) / math.pi


def camera_level(radiance: float, *, exposure_time_s: float, film_iso: float, f_number: float, responsivity: float, gain_ratio: float) -> float:
    """Linear output level RTX's camera gives a radiance: the measured gain ratio times time, ISO over 100 and responsivity over the f-number squared."""
    return float(gain_ratio) * float(exposure_time_s) * float(film_iso) / 100.0 * float(responsivity) / float(f_number) ** 2 * float(radiance)


def exposure_for_level(level: float, radiance: float, *, film_iso: float, f_number: float, responsivity: float, gain_ratio: float) -> float:
    """The exposure time that puts a radiance at the given linear level."""
    return float(level) / camera_level(radiance, exposure_time_s=1.0, film_iso=film_iso, f_number=f_number, responsivity=responsivity, gain_ratio=gain_ratio)


def stops(ratio: float) -> float:
    """A ratio in photographic stops."""
    return float(math.log2(ratio))


def _lambert_material(stage: Usd.Stage, path: str, albedo: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(albedo, albedo, albedo))
    # the specular workflow with a black specular colour is UsdPreviewSurface's pure Lambert surface
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mirror_material(stage: Usd.Stage, path: str, colour: tuple[float, float, float], roughness: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _panel(stage: Usd.Stage, path: str, centre: tuple[float, float, float], half: float, label: str, material: UsdShade.Material) -> None:
    """A square quad facing +Z, labelled for the capture's semantic guard."""
    cx, cy, cz = (float(v) for v in centre)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(cx - half, cy - half, cz), Gf.Vec3f(cx + half, cy - half, cz), Gf.Vec3f(cx + half, cy + half, cz), Gf.Vec3f(cx - half, cy + half, cz)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    prim = mesh.GetPrim()
    prim.AddAppliedSchema("SemanticsLabelsAPI:class")
    prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([label])
    prim.CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(label)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def light_source(stage_path: Path, prim_path: str) -> dict[str, Any]:
    """The applied schemas and every authored light input of a published light prim, read through composition."""
    stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadNone)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.HasAPI(UsdLux.LightAPI):
        raise ValueError(f"{prim_path} in {stage_path} is not a light")
    schemas = prim.GetMetadata("apiSchemas")
    items = list(schemas.GetAddedOrExplicitItems()) if schemas else []
    attributes = {}
    for attribute in prim.GetAttributes():
        name = attribute.GetName()
        if name.startswith(SKIPPED_ATTRIBUTES) or not attribute.HasAuthoredValue():
            continue
        attributes[name] = {"value": attribute.Get(), "type": str(attribute.GetTypeName())}
    return {"stage": str(stage_path), "prim": prim_path, "type": prim.GetTypeName(), "api_schemas": items, "attributes": attributes}


def layer_light_spec(layer_path: Path, prim_path: str) -> dict[str, Any]:
    """The authored opinions of one prim spec read straight from a layer, for sources whose stage does not compose outside its own package."""
    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    if layer is None:
        raise FileNotFoundError(layer_path)
    spec = layer.GetPrimAtPath(prim_path)
    if spec is None:
        raise ValueError(f"{prim_path} absent from {layer_path}")
    attributes = {}
    for name, prop in spec.attributes.items():
        if name.startswith(SKIPPED_ATTRIBUTES) or not prop.HasDefaultValue():
            continue
        attributes[name] = {"value": prop.default, "type": str(prop.typeName)}
    return {"stage": str(layer_path), "prim": prim_path, "type": spec.typeName, "specifier": str(spec.specifier), "api_schemas": [], "attributes": attributes}


def clone_light(stage: Usd.Stage, source: dict[str, Any], overrides: dict[str, Any], position: tuple[float, float, float], emit_toward: tuple[float, float, float], path: str = LIGHT_PATH) -> Usd.Prim:
    """Define the cloned light at a path (the fixture light path by default), re-posed to emit along the given direction."""
    prim = stage.DefinePrim(path, source["type"])
    if source["api_schemas"]:
        prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=list(source["api_schemas"])))
    for name, entry in {**source["attributes"], **{k: {"value": v, "type": source["attributes"].get(k, {}).get("type")} for k, v in overrides.items()}}.items():
        type_name = entry["type"] or _guess_type(entry["value"])
        attribute = prim.GetAttribute(name) or prim.CreateAttribute(name, Sdf.ValueTypeNames.Find(type_name) or _value_type(entry["value"]))
        attribute.Set(entry["value"])
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*position))
    # a UsdLux light emits along its local -Z
    toward = Gf.Vec3d(*emit_toward).GetNormalized()
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), toward).GetQuat())
    return prim


def _guess_type(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, float | int):
        return "float"
    return "string"


def _value_type(value: Any) -> Any:
    return Sdf.ValueTypeNames.Find(_guess_type(value))


def author(out_usda: Path, cases: list[dict[str, Any]], *, panel_albedo: float, panel_half_m: float, mirror_centre: tuple[float, float, float], mirror_half_m: float, mirror_colour: tuple[float, float, float], mirror_roughness: float) -> dict[str, Any]:
    """Write the fixture stage: both panels and one variant per light case, each holding exactly one light at the fixture light path."""
    out_usda.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, 1.0)
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, "Z")
    stage = Usd.Stage.Open(layer)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    fixture = UsdGeom.Xform.Define(stage, FIXTURE_ROOT).GetPrim()
    _panel(stage, f"{FIXTURE_ROOT}/LambertPanel", (0.0, 0.0, 0.0), panel_half_m, PANEL_CLASS, _lambert_material(stage, f"{FIXTURE_ROOT}/Looks/Lambert", panel_albedo))
    _panel(stage, f"{FIXTURE_ROOT}/MirrorPanel", mirror_centre, mirror_half_m, MIRROR_CLASS, _mirror_material(stage, f"{FIXTURE_ROOT}/Looks/GoldMirror", mirror_colour, mirror_roughness))
    variant_set = fixture.GetVariantSets().AddVariantSet(VARIANT_SET)
    for case in cases:
        variant_set.AddVariant(case["name"])
        variant_set.SetVariantSelection(case["name"])
        with variant_set.GetVariantEditContext():
            if case.get("source") is not None:
                clone_light(stage, case["source"], case.get("overrides", {}), tuple(case["light_position"]), tuple(case["emit_toward"]))
    variant_set.SetVariantSelection(cases[0]["name"])
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(out_usda))
    rows = []
    for case in cases:
        check.GetPrimAtPath(FIXTURE_ROOT).GetVariantSets().GetVariantSet(VARIANT_SET).SetVariantSelection(case["name"])
        lights = [p for p in Usd.PrimRange(check.GetPrimAtPath(FIXTURE_ROOT)) if p.HasAPI(UsdLux.LightAPI)]
        expected = 0 if case.get("source") is None else 1
        if len(lights) != expected:
            raise RuntimeError(f"variant {case['name']} composes {len(lights)} lights, expected {expected}")
        row = {"case": case["name"], "lights": len(lights)}
        if lights:
            prim = lights[0]
            emitted = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)).GetNormalized()
            row.update({"type": prim.GetTypeName(), "emits": [round(float(v), 9) for v in emitted], "position": list(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()), "api_schemas": str(prim.GetMetadata("apiSchemas"))})
            for name in ("inputs:intensity", "inputs:normalize", "inputs:angle", "photometric:power", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness", "inputs:specular", "inputs:diffuse"):
                attribute = prim.GetAttribute(name)
                row[name] = attribute.Get() if attribute and attribute.HasAuthoredValue() else None
        rows.append(row)
    return {"path": str(out_usda), "cases": rows, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(check), "up_axis": str(UsdGeom.GetStageUpAxis(check))}


def backproject(distance: Any, camera_to_world: Any, intrinsics: dict[str, float], xp: Any = np) -> Any:
    """World points of every pixel from its distance along the ray, the sidecar's camera-to-world matrix (row-vector convention) and pinhole intrinsics."""
    height, width = distance.shape[:2]
    v, u = xp.meshgrid(xp.arange(height, dtype=xp.float64) + 0.5, xp.arange(width, dtype=xp.float64) + 0.5, indexing="ij")
    direction = xp.stack([(u - intrinsics["cx"]) / intrinsics["fx"], -(v - intrinsics["cy"]) / intrinsics["fy"], -xp.ones_like(u)], axis=-1)
    direction /= xp.linalg.norm(direction, axis=-1, keepdims=True)
    matrix = xp.asarray(camera_to_world, dtype=xp.float64)
    world_dir = direction @ matrix[:3, :3]
    return matrix[3, :3] + world_dir * xp.asarray(distance, dtype=xp.float64)[..., None]
