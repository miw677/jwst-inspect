#!/usr/bin/env python3
"""Measure how the path tracer renders the Earth atmosphere: the scattering shell and the atmosphere-lit land, cloud and ocean materials on the kilometre stage, the planet, limb and terminator seen through the shell, and the ocean glint against the tabulated direct-beam transmittance."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, kernel_directory, knob, sha256  # noqa: E402

SCHEMA = "observatory-atmosphere-probe-v1"
REC709_LUMA = np.array((0.2126, 0.7152, 0.0722))
BOLTZMANN_J_K = 1.380649e-23  # exact by the 2019 SI definition
VARIANT_SET = "atmosphere"


def standard_air_rayleigh_per_m(wavelength_nm, conventions, temperature_k, pressure_pa):
    """Rayleigh volume scattering coefficient of standard air without the King correction: the probe's test magnitude, from the retained Edlen refractive index."""
    air = conventions["standard_air"]
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    inverse_squared = (air["nanometres_per_micrometre"] / wavelength_nm) ** 2
    index = 1 + air["scale"] * (air["constant"] + sum(n / (d - inverse_squared) for n, d in air["terms"]))
    number = pressure_pa / (BOLTZMANN_J_K * temperature_k)
    wavelength_m = wavelength_nm * 1e-9
    cross_section = 24 * math.pi**3 * (index**2 - 1) ** 2 / (wavelength_m**4 * number**2 * (index**2 + 2) ** 2)
    return cross_section * number


def mesh_box(stage, path, lo, hi):
    """A closed axis-aligned box with outward faces."""
    from pxr import UsdGeom

    (x0, y0, z0), (x1, y1, z1) = lo, hi
    points = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([lo, hi])
    return mesh


def mdl_shader(stage, material_path, module, subidentifier, inputs):
    """An MDL material from a module path, or from a bare name the renderer resolves on its own search path."""
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Medium")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(str(module)), "mdl")
    shader.SetSourceAssetSubIdentifier(subidentifier, "mdl")
    for name, value in inputs.items():
        if isinstance(value, bool):
            shader.CreateInput(name, Sdf.ValueTypeNames.Bool).Set(value)
        elif isinstance(value, (list, tuple)) and len(value) == 3 and name == "radii_m":
            shader.CreateInput(name, Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*map(float, value)))
        elif isinstance(value, (list, tuple)):
            shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, value)))
        else:
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    material.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material


def calibration_ladder(absorptions: list[float], slab_m: float, thin_fraction: float) -> list[dict]:
    """Absorbing slabs across the plate: the shipped procedural noise volume at constant density for every absorption and again thinner, a zero slab so a boundary loss shows as its own term, and the Earth medium module under the recognised name at the largest."""
    largest = max(absorptions)
    rows = [{"name": f"nvidia_{value:g}", "medium": "nvidia", "is_volume": True, "absorption_per_m": value, "thickness_m": slab_m} for value in [0.0, *absorptions]]
    rows.append({"name": f"nvidia_{largest:g}_thin", "medium": "nvidia", "is_volume": True, "absorption_per_m": largest, "thickness_m": slab_m * thin_fraction})
    rows.append({"name": f"earth_module_{largest:g}", "medium": "earth_module", "is_volume": True, "absorption_per_m": largest, "thickness_m": slab_m})
    # a purely scattering slab: brighter than its neighbours only if the renderer scatters inside the medium
    rows.append({"name": f"nvidia_scatter_{largest:g}", "medium": "nvidia", "is_volume": True, "absorption_per_m": largest, "thickness_m": slab_m, "albedo": 1.0})
    return rows


def author_calibration(path: Path, *, meters_per_unit: float, slabs: list[dict], plate_half_m: float, camera_m: float, plate_nits: float) -> dict:
    """An emissive plate seen through a row of absorbing slabs on the renderer's volume path, with a clear strip at the end."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from observatory.atmosphere import mdl_path

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    u = 1.0 / meters_per_unit
    h = plate_half_m * u
    plate = UsdGeom.Mesh.Define(stage, "/World/Plate")
    plate.CreatePointsAttr([(-h, -h / 2, 0.0), (h, -h / 2, 0.0), (h, h / 2, 0.0), (-h, h / 2, 0.0)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    plate.CreateExtentAttr([(-h, -h / 2, 0.0), (h, h / 2, 0.0)])
    look = UsdShade.Material.Define(stage, "/World/Looks/Plate")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Plate/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(plate_nits)] * 3)))
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(look)
    width = 2 * h / (len(slabs) + 1)
    gap = width * float(knob("OBS_ATMOSPHERE_PROBE_SLAB_GAP_FRACTION", 0.04))
    unbounded = float(knob("OBS_ATMOSPHERE_PROBE_UNBOUNDED_M", 1e15))
    regions = {}
    for index, row in enumerate(slabs):
        x0, x1 = -h + index * width + gap, -h + (index + 1) * width - gap
        # the first slab extends past the plate edge so its outer face never sits over the plate
        box = mesh_box(stage, f"/World/Slab_{index}", (x0 if index else -h * 1.2, -h, gap), (x1, h, gap + row["thickness_m"] * u))
        if row["medium"] == "earth_module":
            inputs = {
                "use_profile": False,
                "radii_m": [1.0, 1.0, 1.0],
                "meters_per_unit": meters_per_unit,
                "top_altitude_m": unbounded,
                "coefficient_scale": 1.0,
                "rayleigh_scattering": [0.0, 0.0, 0.0],
                "rayleigh_scale_height_m": unbounded,
                "aerosol_scattering": [0.0, 0.0, 0.0],
                "aerosol_absorption": [row["absorption_per_m"]] * 3,
                "aerosol_scale_height_m": unbounded,
                "ozone_absorption": [0.0, 0.0, 0.0],
                "anisotropy": 0.0,
                "volume_density_scale": row["absorption_per_m"],
            }
            look = mdl_shader(stage, f"/World/Looks/Slab_{index}", mdl_path("volume"), "OmniVolumePerlinNoise", inputs)
        else:
            # albedo zero turns the shipped noise volume into pure absorption; equal blend colours make its density the constant scale
            albedo = float(row.get("albedo", 0.0))
            inputs = {"volume_albedo": [albedo] * 3, "volume_density_scale": row["absorption_per_m"], "color1": [1.0, 1.0, 1.0], "color2": [1.0, 1.0, 1.0], "directional_bias": 0.0}
            look = mdl_shader(stage, f"/World/Looks/Slab_{index}", "OmniVolumeNoise.mdl", "OmniVolumePerlinNoise", inputs)
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(look)
        if row["is_volume"]:
            UsdGeom.PrimvarsAPI(box.GetPrim()).CreatePrimvar("isVolume", Sdf.ValueTypeNames.Bool).Set(True)
        regions[row["name"]] = [x0, x1]
    regions["clear"] = [-h + len(slabs) * width + gap, h]
    camera = UsdGeom.Camera.Define(stage, "/World/CaptureCamera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(camera_m * u * 1e-3, camera_m * u * 1e2))
    stage.GetRootLayer().Save()
    return {"path": str(path), "sha256": sha256(path), "meters_per_unit": meters_per_unit, "slabs": slabs, "regions_x_units": regions, "plate_half_units": h, "camera_units": camera_m * u, "gap_units": gap}


def solar_light(stage, attempt: Path, sun_radius_m: float, units: float) -> dict:
    """The scene's solar radiance light as build_stage authors it, on the +X axis at one astronomical unit."""
    from pxr import Gf, Sdf, UsdLux

    config = json.loads((attempt / "outputs/config.json").read_text())
    au_m = float(config["physical_constants"]["au_m"])
    index = json.loads((attempt / "outputs/solar/photometry/latest.json").read_text())
    if sha256(index["path"]) != index["sha256"]:
        raise ValueError("solar photometry identity changed")
    photometry = json.loads(Path(index["path"]).read_text())
    if photometry["status"] != "passed":
        raise ValueError("solar spectral integration has not passed its numerical checks")
    light = UsdLux.SphereLight.Define(stage, "/World/Sun")
    light.AddTranslateOp().Set(Gf.Vec3d(au_m / units, 0.0, 0.0))
    light.CreateRadiusAttr(float(sun_radius_m / units))
    light.CreateTreatAsPointAttr(False)
    light.CreateColorAttr(Gf.Vec3f(*photometry["luminance_normalized_rec709"]))
    light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
    light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
    light.GetPrim().CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(float(photometry["xyz_lux"][1]))
    light.GetPrim().CreateAttribute("photometric:illuminance:distance", Sdf.ValueTypeNames.Float).Set(au_m)
    return {"au_m": au_m, "illuminance_lux": float(photometry["xyz_lux"][1]), "photometry": index}


def author_earth(path: Path, attempt: Path, *, radii_m, sun_radius_m: float, units: float, medium: dict, variants: list[str]) -> dict:
    """The Blue Marble globe and cloud shell of the scene under its solar light, with the atmosphere shell as a variant."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from observatory import atmosphere
    from observatory.build import cloud_shell, cloud_surface, ellipsoid, material

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, units)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Earth")
    radii_units = np.asarray(radii_m, dtype=float) / units
    surface = ellipsoid(stage, "/World/Earth/Surface", radii_units, knob("OBS_GLOBE_LAT_SEGMENTS", 128), knob("OBS_GLOBE_LON_SEGMENTS", 256))
    texture = attempt / "outputs/textures/Earth.png"
    if not texture.is_file():
        raise FileNotFoundError(texture)
    look = material(stage, "/World/Looks/Earth", (0.1, 0.4, 1.0), texture)
    # the lit land material reads its local vertical from this primvar; on the globe it is the ellipsoid normal
    atmosphere.author_vertical(surface, np.asarray(surface.GetNormalsAttr().Get(), dtype=float))
    roughness = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/Earth/Surface")).GetInput("roughness").Get()
    clouds = bool(knob("OBS_ATMOSPHERE_PROBE_CLOUDS", 1))
    cloud_double_sided = bool(knob("OBS_ATMOSPHERE_PROBE_CLOUD_DOUBLE_SIDED", 0))
    cloud_prim = None
    if clouds:
        shell = cloud_shell(stage, "/World/Earth", radii_m, units, attempt / "outputs")
        cloud_prim = shell.GetPrim()
        cloud_look = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/EarthClouds"))
        cloud_texture = Path(cloud_prim.GetAttribute("observatory:cloudTexture").Get())
        # bindings go into each variant: a binding authored on the prim itself outranks every variant's opinion
        cloud_prim.RemoveProperty("material:binding")
        if cloud_double_sided:
            shell.GetDoubleSidedAttr().Set(True)
    light = solar_light(stage, attempt, sun_radius_m, units)
    vset = world.GetPrim().GetVariantSets().AddVariantSet(VARIANT_SET)
    records = {}
    materials = {"shell": "EarthAtmosphereShell", "shell_pass": "EarthAtmosphereShellPassThrough", "shell_shadow": "EarthAtmosphereShell", "shell_pass_shadow": "EarthAtmosphereShellPassThrough", "shell_lit": "EarthAtmosphereShell"}
    # "shell_lit" lights the globe and clouds through the atmosphere under its shell; "lit" does so without the shell, so its ratio to "none" is the surface illumination alone; "lit_land" and "lit_clouds" light one layer each
    lit = {"shell_lit", "lit", "lit_land", "lit_clouds"}
    toward_sun = atmosphere.sun_direction_world(stage, body="/World/Earth", sun="/World/Sun")
    for selection in variants:
        vset.AddVariant(selection)
        vset.SetVariantSelection(selection)
        with vset.GetVariantEditContext():
            if selection in lit:
                if selection != "lit_clouds":
                    atmosphere.bind_surface(stage, surface.GetPrim(), "/World/Looks/EarthLit", medium["shell_record"], "EarthLand", toward_sun, textures=[("albedo", texture, "sRGB")], values=[("roughness", Sdf.ValueTypeNames.Float, roughness)])
                else:
                    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(look)
                if cloud_prim is not None and selection != "lit_land":
                    cloud_surface(stage, cloud_prim, "/World/Looks/EarthCloudsLit", medium["shell_record"], cloud_texture, toward_sun)
                elif cloud_prim is not None:
                    UsdShade.MaterialBindingAPI.Apply(cloud_prim).Bind(cloud_look)
            elif selection.startswith(("surface_", "clouds_")):
                # surface_<Material> binds the test material to the globe with its albedo; clouds_<Material> binds it to the cloud shell with the coverage composite
                test = medium["surface_test"]
                on_clouds = selection.startswith("clouds_")
                name = selection.split("_", 1)[1]
                if name not in test["materials"]:
                    raise ValueError(f"surface module exports {test['materials']}, not {name}")
                if on_clouds and cloud_prim is None:
                    raise ValueError(f"{selection} needs the cloud shell; OBS_ATMOSPHERE_PROBE_CLOUDS is off")
                look_path = f"/World/Looks/Test{'Clouds' if on_clouds else ''}{name}"
                test_look = UsdShade.Material.Define(stage, look_path)
                shader = UsdShade.Shader.Define(stage, look_path + "/Surface")
                shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
                shader.SetSourceAsset(Sdf.AssetPath(test["path"]), "mdl")
                shader.SetSourceAssetSubIdentifier(name, "mdl")
                source = shader.CreateInput("coverage" if on_clouds else "albedo", Sdf.ValueTypeNames.Asset)
                source.Set(Sdf.AssetPath(str(cloud_texture if on_clouds else texture)))
                source.GetAttr().SetColorSpace("raw" if on_clouds else "sRGB")
                if bool(knob("OBS_ATMOSPHERE_PROBE_AUTHOR_SUN", 0)):
                    # author the Sun direction as the real bindings do, instead of leaving the module default
                    shader.CreateInput("sun_direction", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*[float(v) for v in toward_sun]))
                test_look.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(cloud_prim if on_clouds else surface.GetPrim()).Bind(test_look)
                records[selection] = {"surface_module": test["path"], "material": name, "prim": str(cloud_prim.GetPath() if on_clouds else surface.GetPath())}
                if on_clouds:
                    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(look)
                elif cloud_prim is not None and bool(knob("OBS_ATMOSPHERE_PROBE_LIT_CLOUDS", 0)):
                    # the test land sits under the atmosphere-lit clouds, to see it through their transmission
                    cloud_surface(stage, cloud_prim, "/World/Looks/EarthCloudsLit", medium["shell_record"], cloud_texture, toward_sun)
                elif cloud_prim is not None:
                    UsdShade.MaterialBindingAPI.Apply(cloud_prim).Bind(cloud_look)
            else:
                UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(look)
                if cloud_prim is not None:
                    UsdShade.MaterialBindingAPI.Apply(cloud_prim).Bind(cloud_look)
            if selection in ("none", "lit", "lit_land", "lit_clouds") or selection.startswith(("surface_", "clouds_")):
                continue
            if selection in materials:
                altitude = medium["shell_altitude_m"]
                shell = ellipsoid(
                    stage, "/World/Earth/Atmosphere", (np.asarray(radii_m, dtype=float) + altitude) / units, knob("OBS_ATMOSPHERE_LAT_SEGMENTS", 256), knob("OBS_ATMOSPHERE_LON_SEGMENTS", 512)
                )
                _, records[selection] = atmosphere.bind_shell(stage, shell, "/World/Looks/Atmosphere", medium["shell_record"], materials[selection])
                if selection.endswith("_shadow"):
                    # the shadow variants let the Sun's shadow rays meet the shell, to measure whether RTX passes them through its transmission weight
                    UsdGeom.PrimvarsAPI(shell.GetPrim()).GetPrimvar("doNotCastShadows").Set(False)
                    records[selection] = {**records[selection], "casts_shadows": True}
                continue
            if selection.startswith("module_"):
                altitude = medium["shell_altitude_m"]
                shell = ellipsoid(
                    stage, "/World/Earth/Atmosphere", (np.asarray(radii_m, dtype=float) + altitude) / units, knob("OBS_ATMOSPHERE_LAT_SEGMENTS", 256), knob("OBS_ATMOSPHERE_LON_SEGMENTS", 512)
                )
                _, records[selection] = atmosphere.bind_shell(stage, shell, "/World/Looks/Atmosphere", medium["test_record"], selection[len("module_") :])
                continue
            top = float(medium["top_altitude_m"])
            shell = ellipsoid(
                stage, "/World/Earth/Atmosphere", (np.asarray(radii_m, dtype=float) + top) / units, knob("OBS_ATMOSPHERE_LAT_SEGMENTS", 128), knob("OBS_ATMOSPHERE_LON_SEGMENTS", 256)
            )
            _, records[selection] = atmosphere.bind(stage, shell, "/World/Looks/Atmosphere", medium, radii_m, units, path="volume", cast_shadows=not selection.endswith("noshadow"))
    vset.SetVariantSelection(variants[0])
    camera = UsdGeom.Camera.Define(stage, "/World/CaptureCamera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(float(knob("OBS_ATMOSPHERE_PROBE_NEAR_M", 100.0)) / units, float(knob("OBS_ATMOSPHERE_PROBE_FAR_M", 1e13)) / units))
    stage.GetRootLayer().Save()
    return {"path": str(path), "sha256": sha256(path), "meters_per_unit": units, "texture": {"path": str(texture), "sha256": sha256(texture)}, "clouds": clouds, "cloud_double_sided": cloud_double_sided, "light": light, "variants": variants, "medium_records": records}


def earth_views(radii_m, units: float, variants: list[str]) -> list[dict]:
    """Phase-angle views around the globe with the Sun on +X, a close limb, a view from inside the medium and one at the L2 distance."""
    radius = float(np.max(radii_m)) / units
    body = knob("OBS_BODY_CAMERA_RADII", 3.5)
    limb = knob("OBS_LIMB_CAMERA_RADII", 1.35)
    far_m = knob("OBS_ATMOSPHERE_PROBE_FAR_DISTANCE_M", 1.5e9)
    low_m = knob("OBS_SURFACE_ALTITUDE_M", 100000.0)
    wide = {"focal_length_mm": 24.0, "horizontal_aperture_mm": 36.0}

    def around(phase_deg, distance):
        a = math.radians(phase_deg)
        return [distance * math.cos(a), distance * math.sin(a), 0.0]

    far_distance = far_m / units
    far_fov = 2 * math.atan(radius / far_distance) * knob("OBS_ATMOSPHERE_PROBE_FAR_FRAME", 1.6)
    geometry = [
        {"name": "disc_phase20", "position": around(20, radius * body), "look_at": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], **wide},
        {"name": "quarter_phase90", "position": around(90, radius * body), "look_at": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], **wide},
        {"name": "crescent_phase150", "position": around(150, radius * body), "look_at": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], **wide},
        {"name": "limb_phase60", "position": around(60, radius * limb), "look_at": [0.0, 0.0, radius * knob("OBS_LIMB_TARGET_RADII", 0.75)], "up": [0.0, 0.0, 1.0], **wide},
        # the surface flyover altitude, looking north along the horizon from a point whose Sun zenith is thirty degrees
        {"name": "flyover_horizon", "position": around(30, radius + low_m / units), "look_at": [x + y for x, y in zip(around(30, radius + low_m / units), [0.0, 0.0, radius], strict=True)], "up": around(30, 1.0), **wide},
        {"name": "far_phase20", "position": around(20, far_distance), "look_at": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "focal_length_mm": 36.0 / (2 * math.tan(far_fov / 2)), "horizontal_aperture_mm": 36.0},
    ]
    return [{**view, "name": f"{view['name']}__{selection}", "variant": {"set": VARIANT_SET, "selection": selection}} for view in geometry for selection in variants]


def region_mean(hdr, columns):
    rows = hdr.shape[0]
    luma = hdr[..., :3] @ REC709_LUMA
    band = luma[rows // 4 : 3 * rows // 4, columns[0] : columns[1]]
    return {"mean": float(band.mean()), "std": float(band.std()), "pixels": int(band.size)}


def calibration_measure(case_dir: Path, stage_record: dict, focal_mm: float, aperture_mm: float, margin: float) -> dict:
    hdr = np.load(case_dir / "plate__HdrColor.npy").astype(np.float64)
    width = hdr.shape[1]
    camera = stage_record["camera_units"]
    top = max(row["thickness_m"] for row in stage_record["slabs"]) / stage_record["meters_per_unit"] + stage_record["gap_units"]
    # plate coordinate of each column centre, and where that ray crosses the slab top on its way down
    plate_x = ((np.arange(width) + 0.5) / width * 2 - 1) * camera * aperture_mm / (2 * focal_mm)
    top_x = plate_x * (camera - top) / camera

    def columns(span):
        # a column counts only where its ray stays inside the region from the slab top to the plate, so parallax never mixes neighbours
        lo, hi = span
        inset = (hi - lo) * margin
        inside = (np.minimum(plate_x, top_x) >= lo + inset) & (np.maximum(plate_x, top_x) <= hi - inset)
        index = np.flatnonzero(inside)
        if len(index) < 1:
            raise RuntimeError(f"{case_dir}: region {span} has no parallax-free columns")
        return (int(index[0]), int(index[-1]) + 1)

    means = {name: region_mean(hdr, columns(span)) for name, span in stage_record["regions_x_units"].items()}
    clear = means["clear"]["mean"]
    if clear <= 0:
        raise RuntimeError(f"{case_dir}: clear plate region reads {clear}")
    return {"regions": means, "transmittance": {name: row["mean"] / clear for name, row in means.items() if name != "clear"}}


def calibration_fit(slabs: list[dict], transmittance: dict) -> dict:
    """Measured against declared optical depth on the procedural path: the slope is the renderer's coefficient scale and the intercept a loss at the boundary."""
    declared, measured = [], []
    for row in slabs:
        if row["is_volume"] and row.get("albedo", 0.0) == 0.0:
            declared.append(row["absorption_per_m"] * row["thickness_m"])
            measured.append(-math.log(max(transmittance[row["name"]], 1e-30)))
    slope, intercept = np.polyfit(declared, measured, 1)
    residual = np.asarray(measured) - (slope * np.asarray(declared) + intercept)
    return {
        "declared_optical_depth": declared,
        "measured_optical_depth": measured,
        "slope": float(slope),
        "intercept": float(intercept),
        "max_abs_residual": float(np.abs(residual).max()),
        "coefficient_scale": float(1.0 / slope),
        "subsurface_optical_depth": {row["name"]: -math.log(max(transmittance[row["name"]], 1e-30)) for row in slabs if not row["is_volume"]},
    }


def mdl_errors(log_path: Path) -> list[str]:
    """Material compilation or translation errors the renderer logged for the atmosphere module, and every error-severity renderer shader diagnostic."""
    if not log_path.is_file():
        return [f"render log absent: {log_path}"]
    pattern = re.compile(r"(error|failed)", re.IGNORECASE)
    markers = ("EarthAtmosphere", "UniformMedium", ".mdl", "MBSDF", "mbsdf", "loadModuleFromSource")
    return [line.strip() for line in log_path.read_text(errors="replace").splitlines() if any(marker in line for marker in markers) and pattern.search(line)][:50]


def shader_diagnostics_by_variant(log_path: Path) -> dict[str, dict]:
    """Error-severity renderer shader diagnostics attributed to the variant switch that compiled them; capture_suite prints a switch line when the switch completes, so entries before it belong to it."""
    if not log_path.is_file():
        return {}
    switch = re.compile(r"\[CAPTURE variant\] .*selection=(\S+)")
    result, pending = {}, []
    for line in log_path.read_text(errors="replace").splitlines():
        if "[Error]" in line and "loadModuleFromSource failed" in line:
            pending.append(line.strip())
        match = switch.search(line)
        if match:
            row = result.setdefault(match.group(1), {"entries": 0, "first": None})
            row["entries"] += len(pending)
            row["first"] = row["first"] or (pending[0] if pending else None)
            pending = []
    if pending:
        result["after_last_switch"] = {"entries": len(pending), "first": pending[0]}
    return result


def preview(hdr, scale):
    """Linear radiance to an sRGB-encoded 8-bit preview at a fixed scale shared by every image it is compared with."""
    x = np.clip(hdr[..., :3] * scale, 0.0, 1.0)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (encoded * 255 + 0.5).astype(np.uint8)


def ratio_map(rgb, base_rgb, valid, span_stops):
    """Per-pixel luma ratio of a variant to the baseline on a diverging colour scale spanning the given stops either side of one, black off the valid pixels."""
    from matplotlib import colormaps

    ratio = np.ones(valid.shape)
    ratio[valid] = (rgb[valid] @ REC709_LUMA) / (base_rgb[valid] @ REC709_LUMA)
    position = np.clip(np.log2(np.maximum(ratio, 1e-30)) / (2 * span_stops) + 0.5, 0.0, 1.0)
    image = (colormaps["RdBu_r"](position)[..., :3] * 255 + 0.5).astype(np.uint8)
    image[~valid] = 0
    return image


def earth_measure(out_dir: Path, views: list[dict], variants: list[str], percentile: float) -> dict:
    """Per-view disc and sky statistics, per-pixel ratios to the first variant, and one contact sheet and one ratio sheet per geometry at one exposure scale."""
    from PIL import Image

    span_stops = float(knob("OBS_ATMOSPHERE_PROBE_RATIO_SPAN_STOPS", 1.0))
    ratio_floor = float(knob("OBS_ATMOSPHERE_PROBE_RATIO_LUMA_FRACTION", 1e-2))
    geometries = sorted({view["name"].split("__")[0] for view in views})
    reference = np.load(out_dir / f"disc_phase20__{variants[0]}__HdrColor.npy").astype(np.float64)
    scale = 1.0 / max(np.percentile(reference[..., :3] @ REC709_LUMA, percentile), 1e-30)
    result = {"preview_scale": scale, "preview_rule": f"linear scale mapping the {percentile}th percentile luma of disc_phase20 without the medium to one", "views": {}}
    # the planet mask comes from the first variant, which carries no shell, so the transmissive boundary never counts as surface
    far_cut_m = float(knob("OBS_ATMOSPHERE_PROBE_FAR_M", 1e13)) * float(knob("OBS_ATMOSPHERE_PROBE_SURFACE_FAR_FRACTION", 0.9))
    for geometry in geometries:
        tiles, ratio_tiles = [], []
        base_depth = np.load(out_dir / f"{geometry}__{variants[0]}__distance_to_camera.npy").astype(np.float64)
        surface = np.isfinite(base_depth) & (base_depth > 0) & (base_depth < far_cut_m)
        base_rgb = np.load(out_dir / f"{geometry}__{variants[0]}__HdrColor.npy").astype(np.float64)[..., :3]
        # ratios only where the baseline surface is lit well above the preview floor, so terminator noise does not dominate
        valid = surface & ((base_rgb @ REC709_LUMA) > ratio_floor / scale)
        for selection in variants:
            name = f"{geometry}__{selection}"
            hdr = np.load(out_dir / f"{name}__HdrColor.npy").astype(np.float64)
            rgb = hdr[..., :3]
            luma = rgb @ REC709_LUMA
            sky = ~surface
            row = {
                "surface_fraction": float(surface.mean()),
                "surface_mean_rgb": rgb[surface].mean(axis=0).tolist() if surface.any() else None,
                "surface_mean_luma": float(luma[surface].mean()) if surface.any() else None,
                "sky_mean_rgb": rgb[sky].mean(axis=0).tolist() if sky.any() else None,
                "sky_lit_fraction": float((luma[sky] > float(knob("OBS_ATMOSPHERE_PROBE_SKY_LIT_LUMA_FRACTION", 1e-3)) / scale).mean()) if sky.any() else None,
                "hdr_max": float(rgb.max()),
                "finite": bool(np.isfinite(rgb).all()),
            }
            if selection != variants[0] and valid.any():
                per_channel = rgb[valid] / np.maximum(base_rgb[valid], 1e-30)
                row["ratio_to_baseline"] = {
                    "pixels": int(valid.sum()),
                    "median_rgb": np.median(per_channel, axis=0).tolist(),
                    "p05_rgb": np.percentile(per_channel, 5, axis=0).tolist(),
                    "p95_rgb": np.percentile(per_channel, 95, axis=0).tolist(),
                    "mean_ratio_rgb": (rgb[valid].mean(axis=0) / base_rgb[valid].mean(axis=0)).tolist(),
                }
                ratio_tiles.append(ratio_map(rgb, base_rgb, valid, span_stops))
            result["views"][name] = row
            tiles.append(preview(hdr, scale))
        sheet = np.concatenate(tiles, axis=1)
        path = out_dir / f"sheet_{geometry}.png"
        Image.fromarray(sheet).save(path)
        result.setdefault("sheets", {})[geometry] = {"path": str(path), "sha256": sha256(path), "columns": variants}
        if ratio_tiles:
            path = out_dir / f"ratio_{geometry}.png"
            Image.fromarray(np.concatenate(ratio_tiles, axis=1)).save(path)
            result.setdefault("ratio_sheets", {})[geometry] = {
                "path": str(path),
                "sha256": sha256(path),
                "columns": variants[1:],
                "scale": f"log2 luma ratio to {variants[0]} on RdBu_r, blue {span_stops:g} stop darker, red {span_stops:g} stop brighter, black where the baseline surface is below {ratio_floor:g} of the preview white",
            }
    return result


OCEAN_VARIANTS = ("ocean_generic", "ocean_lit", "ocean_shell_lit")


def water_classes(attempt: Path):
    """The terrain water-class grid and its manifest, identity-checked as the tile factory reads them."""
    latest = json.loads((attempt / "outputs/terrain/water/latest.json").read_text())
    path = Path(latest["directory"]) / "manifest.json"
    if sha256(path) != latest["sha256"]:
        raise ValueError("water definition identity changed")
    manifest = json.loads(path.read_text())
    ocean = int(next(key for key, name in manifest["classes"].items() if name == "ocean"))
    return np.load(manifest["array"], mmap_mode="r"), manifest, ocean, str(path)


def sample_classes(classes, manifest, lon_deg, lat_deg):
    """Water class at geographic coordinates on the grid's north-up transform."""
    a, _, c, _, e, f = manifest["transform"][:6]
    x = np.clip(np.floor((np.asarray(lon_deg) - c) / a).astype(np.int64), 0, classes.shape[1] - 1)
    y = np.clip(np.floor((np.asarray(lat_deg) - f) / e).astype(np.int64), 0, classes.shape[0] - 1)
    return classes[y, x]


def glint_points(attempt: Path, sun_zeniths_deg: list[float]) -> dict:
    """For each Sun zenith angle, the point on the circle that far from the subsolar point whose surroundings are most nearly all ocean, with the Sun on +X over an unrotated Earth."""
    classes, manifest, ocean, manifest_path = water_classes(attempt)
    step = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_AZIMUTH_STEP_DEG", 1.0))
    radius = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_CLEAR_RADIUS_DEG", 5.0))
    grid = int(knob("OBS_ATMOSPHERE_PROBE_GLINT_CLEAR_SAMPLES", 41))
    sun, east, north = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    azimuths = np.radians(np.arange(0.0, 360.0, step))
    offsets = np.linspace(-radius, radius, grid)
    d_lat, d_lon = np.meshgrid(offsets, offsets, indexing="ij")
    points = []
    for zenith in sun_zeniths_deg:
        t = np.radians(zenith)
        normal = np.cos(t) * sun[None] + np.sin(t) * (np.cos(azimuths)[:, None] * east + np.sin(azimuths)[:, None] * north)
        lat = np.degrees(np.arcsin(np.clip(normal[:, 2], -1.0, 1.0)))
        lon = np.degrees(np.arctan2(normal[:, 1], normal[:, 0]))
        # the neighbourhood spans the same angular half-width in latitude and in ground distance along the parallel
        s_lat = np.clip(lat[:, None, None] + d_lat[None], -90.0, 90.0)
        s_lon = (lon[:, None, None] + d_lon[None] / np.maximum(np.cos(np.radians(lat))[:, None, None], 1e-3) + 180.0) % 360.0 - 180.0
        fraction = (sample_classes(classes, manifest, s_lon, s_lat) == ocean).mean(axis=(1, 2))
        best = int(np.argmax(fraction))
        points.append({"sun_zenith_deg": float(zenith), "lon_deg": float(lon[best]), "lat_deg": float(lat[best]), "azimuth_deg": float(np.degrees(azimuths[best])), "ocean_fraction": float(fraction[best]), "normal": normal[best].tolist()})
        print(f"glint point sun_zenith_deg={zenith:g} lon_deg={lon[best]:.2f} lat_deg={lat[best]:.2f} ocean_fraction={fraction[best]:.3f}", flush=True)
    rule = f"on the circle at each Sun zenith angle from the subsolar point, sampled every {step:g} degrees of azimuth, the point whose {grid} by {grid} neighbourhood of {radius:g} degree half-width holds the largest ocean fraction"
    return {"points": points, "water_manifest": manifest_path, "rule": rule}


def glint_name(point: dict) -> str:
    return f"glint_z{int(round(point['sun_zenith_deg']))}"


def glint_views(points: list[dict], radii_m, units: float) -> list[dict]:
    """Views on the mirror direction of each glint point, so the specular point of a flat sea sits at the image centre."""
    distance = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_DISTANCE_M", 8.0e6)) / units
    sun, north = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    a, c = float(radii_m[0]) / units, float(radii_m[2]) / units
    geometry = []
    for point in points:
        n = np.asarray(point["normal"])
        surface = n / np.sqrt((n[0] / a) ** 2 + (n[1] / a) ** 2 + (n[2] / c) ** 2)
        mirror = 2.0 * float(np.dot(n, sun)) * n - sun
        eye = surface + distance * mirror
        forward = (surface - eye) / np.linalg.norm(surface - eye)
        up = north - np.dot(north, forward) * forward
        if np.linalg.norm(up) < 1e-6:
            up = n - np.dot(n, forward) * forward
        geometry.append(
            {
                "name": glint_name(point),
                "position": eye.tolist(),
                "look_at": surface.tolist(),
                "up": (up / np.linalg.norm(up)).tolist(),
                "focal_length_mm": float(knob("OBS_ATMOSPHERE_PROBE_GLINT_FOCAL_MM", 24.0)),
                "horizontal_aperture_mm": 36.0,
            }
        )
    # each variant renders every glint view before the next is selected: switching the tile variants back to an earlier one lost the device (probe 20260924T032400Z)
    return [{**view, "name": f"{view['name']}__{selection}", "variant": {"set": VARIANT_SET, "selection": selection}} for selection in OCEAN_VARIANTS for view in geometry]


def author_ocean_stage(path: Path, attempt: Path, *, radii_m, sun_radius_m: float, units: float) -> dict:
    """Retained Earth terrain tiles of one level with their water, authored in each ocean variant as the terrain runtime authors them: preview land with the generic ocean, the atmosphere-lit land and ocean, and those under the shell."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from observatory import atmosphere
    from observatory.build import ellipsoid
    from observatory.ocean_material import OceanMaterial
    from observatory.ocean_material import author as author_ocean
    from observatory.ocean_selection import selection_path, validate_selection
    from observatory.terrain_runtime import author_tile
    from observatory.terrain_tiles import TileFactory

    level = int(knob("OBS_ATMOSPHERE_PROBE_OCEAN_TILE_LEVEL", 1))
    record = atmosphere.shell_manifest(attempt)
    surface_lighting = atmosphere.surface_lighting(record)
    selection = validate_selection(json.loads(selection_path(attempt).read_text()))
    if selection["reference_utc"] is None:
        raise ValueError("the ocean probe needs the saved explicit reference epoch; the probe has no scene clock to stand in for a simulation epoch")
    service = OceanMaterial(attempt, color_manifest=selection["color_manifest"]["path"], wind_manifest=selection["wind_manifest"]["path"])
    prepared = service.prepare(selection["reference_utc"], reference_utc=selection["reference_utc"])
    factory = TileFactory(attempt)
    tiles = []
    keys = [(level, x, y) for y in range(2 * 2**level) for x in range(4 * 2**level)]
    for index, key in enumerate(keys):
        manifest = factory.build("Earth", key)
        with np.load(Path(manifest["directory"]) / "geometry.npz") as archive:
            data = {name: archive[name] for name in archive.files}
        bound = service.prepare_tile(manifest) if "ocean_points_m" in data else None
        tiles.append((key, manifest, data, bound))
        print(f"ocean probe tile {index + 1}/{len(keys)} key={key} water={bound is not None}", flush=True)
    service.close()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, units)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Earth")
    light = solar_light(stage, attempt, sun_radius_m, units)
    toward_sun = atmosphere.sun_direction_world(stage, body="/World/Earth", sun="/World/Sun")
    vset = world.GetPrim().GetVariantSets().AddVariantSet(VARIANT_SET)
    for selection_name in OCEAN_VARIANTS:
        lit = selection_name != "ocean_generic"
        vset.AddVariant(selection_name)
        vset.SetVariantSelection(selection_name)
        with vset.GetVariantEditContext():
            UsdGeom.Xform.Define(stage, "/World/Earth/Terrain")
            for key, manifest, data, bound in tiles:
                base = f"/World/Earth/Terrain/T_{key[0]}_{key[1]}_{key[2]}"
                author_tile(stage, base, Path(manifest["directory"]), data, units, manifest, record if lit else None, toward_sun if lit else None)
                if bound is None:
                    continue
                # the terrain runtime's apply_ocean: the wind-surface material replaces the tile's preview water
                material, ocean_record = author_ocean(stage, base + "/Looks/Ocean", bound, prepared, mdl_path=surface_lighting["ocean_module"]["path"] if lit else None)
                water = stage.GetPrimAtPath(base + "/Ocean")
                UsdShade.MaterialBindingAPI.Apply(water).Bind(material)
                water.CreateAttribute("observatory:oceanWindUtc", Sdf.ValueTypeNames.String).Set(ocean_record["wind_utc"])
                water.CreateAttribute("observatory:oceanWindEpochMode", Sdf.ValueTypeNames.String).Set(ocean_record["epoch_mode"])
                if lit:
                    atmosphere.light_shader(water, UsdShade.Shader(stage.GetPrimAtPath(base + "/Looks/Ocean/WindSurface")), record, "OceanSurface", surface_lighting["ocean_module"], toward_sun)
            if selection_name == "ocean_shell_lit":
                altitude = float(record["identity"]["parameters"]["shell_altitude_m"])
                shell = ellipsoid(stage, "/World/Earth/Atmosphere", (np.asarray(radii_m, dtype=float) + altitude) / units, knob("OBS_ATMOSPHERE_LAT_SEGMENTS", 256), knob("OBS_ATMOSPHERE_LON_SEGMENTS", 512))
                atmosphere.bind_shell(stage, shell, "/World/Looks/Atmosphere", record)
    vset.SetVariantSelection(OCEAN_VARIANTS[0])
    camera = UsdGeom.Camera.Define(stage, "/World/CaptureCamera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(float(knob("OBS_ATMOSPHERE_PROBE_NEAR_M", 100.0)) / units, float(knob("OBS_ATMOSPHERE_PROBE_FAR_M", 1e13)) / units))
    stage.GetRootLayer().Save()
    return {
        "path": str(path),
        "sha256": sha256(path),
        "meters_per_unit": units,
        "tile_level": level,
        "tiles": len(tiles),
        "water_tiles": sum(bound is not None for *_, bound in tiles),
        "light": light,
        "sun_direction_world": toward_sun.tolist(),
        "variants": list(OCEAN_VARIANTS),
        "shell": record["identity_key"],
        "ocean_module": surface_lighting["ocean_module"],
        "prepared": {"manifest": prepared["manifest"], "manifest_sha256": prepared["manifest_sha256"], "wind_utc": prepared["wind_utc"], "epoch_mode": prepared["epoch_mode"]},
        "selection": {"path": str(selection_path(attempt)), "sha256": sha256(selection_path(attempt))},
    }


def glint_measure(out_dir: Path, views: list[dict], points: list[dict], record: dict, units: float, attempt: Path) -> dict:
    """Per glint view, the ratio of each atmosphere-lit ocean to the generic ocean in the glint core, where the half vector lies within a few degrees of the local vertical, and on the water body away from it, beside the tabulated direct-beam transmittance and gain at the pixels' Sun zenith."""
    import cupy as cp
    from PIL import Image

    classes, manifest, ocean, _ = water_classes(attempt)
    core_deg = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_CORE_DEG", 3.0))
    body_deg = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_WATER_DEG", 30.0))
    # the glint core's ratio equals T while the tinted glint lobe dominates it; toward the horizon the untinted reflected-sky lobe and the capped water-body
    # gain keep a growing share of the core, so views past the gated zenith are reported with their departure, not gated
    tolerance = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_TOLERANCE", 0.02))
    gated_zenith_deg = float(knob("OBS_ATMOSPHERE_PROBE_GLINT_GATED_ZENITH_DEG", 80.0))
    percentile = float(knob("OBS_ATMOSPHERE_PROBE_PREVIEW_PERCENTILE", 99.5))
    surface = record["surface"]
    theta = np.asarray(surface["theta_deg"])
    table = {name: np.asarray(surface["ground"][name]) for name in ("transmittance_rgb", "g_rgb")}
    luma = cp.asarray(REC709_LUMA)
    sun = cp.asarray([1.0, 0.0, 0.0])
    result = {"core_deg": core_deg, "water_body_deg": body_deg, "tolerance": tolerance, "gated_zenith_deg": gated_zenith_deg, "views": {}, "sheets": {}}
    for geometry in sorted({view["name"].split("__")[0] for view in views}):
        view = next(v for v in views if v["name"] == f"{geometry}__{OCEAN_VARIANTS[0]}")
        depth = cp.asarray(np.load(out_dir / f"{geometry}__{OCEAN_VARIANTS[0]}__distance_to_camera.npy").astype(np.float64)) / units
        h, w = depth.shape
        position = cp.asarray(view["position"], dtype=cp.float64)
        forward = cp.asarray(view["look_at"], dtype=cp.float64) - position
        forward /= cp.linalg.norm(forward)
        right = cp.cross(forward, cp.asarray(view["up"], dtype=cp.float64))
        right /= cp.linalg.norm(right)
        true_up = cp.cross(right, forward)
        focal = view["focal_length_mm"] / view["horizontal_aperture_mm"] * w
        x = (cp.arange(w) + 0.5 - w / 2) / focal
        y = (h / 2 - cp.arange(h) - 0.5) / focal
        direction = forward[None, None] + x[None, :, None] * right[None, None] + y[:, None, None] * true_up[None, None]
        direction /= cp.linalg.norm(direction, axis=-1, keepdims=True)
        hit = cp.isfinite(depth) & (depth > 0) & (depth < float(cp.linalg.norm(position)) * 2)
        point = position[None, None] + direction * cp.where(hit, depth, 0.0)[..., None]
        normal = point / cp.linalg.norm(point, axis=-1, keepdims=True)
        half = sun[None, None] - direction
        half /= cp.linalg.norm(half, axis=-1, keepdims=True)
        half_deg = cp.degrees(cp.arccos(cp.clip(cp.sum(half * normal, axis=-1), -1.0, 1.0)))
        sun_deg = cp.degrees(cp.arccos(cp.clip(normal[..., 0], -1.0, 1.0)))
        lat = cp.degrees(cp.arcsin(cp.clip(normal[..., 2], -1.0, 1.0))).get()
        lon = cp.degrees(cp.arctan2(normal[..., 1], normal[..., 0])).get()
        water = hit & cp.asarray(sample_classes(classes, manifest, lon, lat) == ocean)
        base = cp.asarray(np.load(out_dir / f"{geometry}__{OCEAN_VARIANTS[0]}__HdrColor.npy").astype(np.float64))[..., :3]
        core = water & (half_deg < core_deg) & (sun_deg < 90.0)
        body = water & (half_deg > body_deg) & (sun_deg < 90.0) & ((base @ luma) > 0)
        rows = {}
        scale = 1.0 / max(float(cp.percentile((base @ luma)[hit], percentile)), 1e-30) if bool(hit.any()) else 1.0
        tiles = [preview(base.get(), scale)]
        for variant in OCEAN_VARIANTS[1:]:
            rgb = cp.asarray(np.load(out_dir / f"{geometry}__{variant}__HdrColor.npy").astype(np.float64))[..., :3]
            tiles.append(preview(rgb.get(), scale))
            ratio = rgb / cp.maximum(base, 1e-30)
            row = {}
            for name, mask, key in (("core", core, "transmittance_rgb"), ("water_body", body, "g_rgb")):
                pixels = int(mask.sum())
                if pixels == 0:
                    row[name] = {"pixels": 0}
                    continue
                zenith = float(cp.median(sun_deg[mask]))
                row[name] = {
                    "pixels": pixels,
                    "median_ratio_rgb": [float(cp.median(ratio[..., c][mask])) for c in range(3)],
                    "median_sun_zenith_deg": zenith,
                    f"table_{key}": [float(np.interp(zenith, theta, table[key][:, c])) for c in range(3)],
                }
                if name == "core":
                    departure = [measured / expected - 1.0 for measured, expected in zip(row[name]["median_ratio_rgb"], row[name][f"table_{key}"], strict=True)]
                    row[name]["relative_departure_rgb"] = departure
                    # the shell variant's view path attenuates the glint further, so only the lit ocean without the shell is held to T
                    row[name]["gated"] = variant == OCEAN_VARIANTS[1] and zenith <= gated_zenith_deg
                    row[name]["within_tolerance"] = all(abs(value) <= tolerance for value in departure) if row[name]["gated"] else None
            rows[variant] = row
        result["views"][geometry] = {"glint": next(point for point in points if glint_name(point) == geometry), "variants": rows}
        sheet = out_dir.parent / f"ocean_{geometry}.png"
        Image.fromarray(np.concatenate(tiles, axis=1)).save(sheet)
        result["sheets"][geometry] = {"path": str(sheet), "sha256": sha256(sheet), "columns": list(OCEAN_VARIANTS), "scale": f"linear scale mapping the {percentile}th percentile surface luma of {OCEAN_VARIANTS[0]} to one"}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True, help="allocated attempt root with the retained textures, solar photometry and kernels")
    parser.add_argument("--out", type=Path, default=None, help="receipt directory; defaults to <attempt>/outputs/validation/atmosphere_probe/<utc>")
    parser.add_argument("--width", type=int, default=int(knob("OBS_ATMOSPHERE_PROBE_WIDTH", 960)))
    parser.add_argument("--height", type=int, default=int(knob("OBS_ATMOSPHERE_PROBE_HEIGHT", 540)))
    parser.add_argument("--spp", type=int, default=int(knob("OBS_ATMOSPHERE_PROBE_SPP", 128)))
    parser.add_argument("--calibration-spp", type=int, default=int(knob("OBS_ATMOSPHERE_PROBE_CALIBRATION_SPP", 64)))
    parser.add_argument("--slab-m", type=float, default=float(knob("OBS_ATMOSPHERE_PROBE_SLAB_M", 10000.0)), help="physical slab thickness")
    parser.add_argument(
        "--slab-absorptions-per-m", default=str(knob("OBS_ATMOSPHERE_PROBE_SLAB_ABSORPTIONS_PER_M", "1e-5,3e-5,1e-4")), help="declared absorption ladder; the largest is unit optical depth over the default slab in inverse metres"
    )
    parser.add_argument("--thin-fraction", type=float, default=float(knob("OBS_ATMOSPHERE_PROBE_THIN_FRACTION", 0.5)), help="thickness fraction of the repeated largest-absorption slab")
    parser.add_argument("--calibration-units", default=str(knob("OBS_ATMOSPHERE_PROBE_CALIBRATION_UNITS", "1000")), help="stage metres per unit for the calibration stages")
    parser.add_argument("--top-altitude-m", type=float, default=float(knob("OBS_ATMOSPHERE_TOP_ALTITUDE_M", 100000.0)))
    parser.add_argument("--scale-height-m", type=float, default=float(knob("OBS_ATMOSPHERE_PROBE_SCALE_HEIGHT_M", 8000.0)), help="analytic test profile scale height")
    parser.add_argument("--wavelengths-nm", default=str(knob("OBS_ATMOSPHERE_PROBE_WAVELENGTHS_NM", "680,550,440")), help="probe test magnitudes: Rayleigh coefficients of standard air at these red, green, blue wavelengths")
    parser.add_argument(
        "--variants",
        default=str(knob("OBS_ATMOSPHERE_PROBE_VARIANTS", "none,shell,shell_pass")),
        help="none; shell binds the prepared scattering shell and shell_pass its pass-through boundary alone; lit lights the globe and clouds through the atmosphere without the shell and shell_lit does so under it; module_<Material> binds a --shell-module material on the shell and surface_<Material> a --surface-module material on the globe; medium and medium_noshadow bind the volume path",
    )
    parser.add_argument("--exposure-time-s", type=float, default=1.0 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0))
    parser.add_argument("--f-number", type=float, default=float(knob("OBS_EXPOSURE_FNUMBER", 16.0)))
    parser.add_argument("--iso", type=float, default=float(knob("OBS_EXPOSURE_ISO", 100.0)))
    parser.add_argument("--max-collisions", type=int, default=int(knob("OBS_ATMOSPHERE_PT_MAX_COLLISIONS", 256)), help="/rtx/pathtracing/ptvol/maxCollisionCount")
    parser.add_argument("--max-light-collisions", type=int, default=int(knob("OBS_ATMOSPHERE_PT_MAX_LIGHT_COLLISIONS", 128)), help="/rtx/pathtracing/ptvol/maxLightCollisionCount")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-earth", action="store_true")
    parser.add_argument("--author-only", action="store_true", help="author the stages and the plan, render nothing (structural check outside an allocation)")
    parser.add_argument("--measure-only", action="store_true", help="re-measure the retained Earth captures of the receipt under --out without rendering")
    parser.add_argument("--shell-module", type=Path, default=None, help="hand-written MDL module beside a copy or link of the prepared MBSDF; variants module_<Material> bind its materials on the prepared shell geometry")
    parser.add_argument("--surface-module", type=Path, default=None, help="MDL module whose materials take an albedo texture; variants surface_<Material> bind them to the globe without the shell")
    parser.add_argument("--launch-setting", action="append", default=[], metavar="PATH=JSON", help="extra carb setting for the render launch, value parsed as JSON; repeatable, read back after stage open")
    parser.add_argument("--ocean", action="store_true", help="render retained Earth terrain tiles with the generic and the atmosphere-lit ocean at glint views and measure the glint against the tabulated transmittance")
    parser.add_argument("--ocean-interpreter", type=Path, default=None, help="interpreter with rasterio and USD that authors the ocean stage; defaults to the attempt validation venv")
    parser.add_argument("--glint-sun-zeniths-deg", default=str(knob("OBS_ATMOSPHERE_PROBE_GLINT_SUN_ZENITHS_DEG", "30,60,75,85")), help="Sun zenith angles of the glint points")
    parser.add_argument("--author-ocean-stage", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    started = time.perf_counter()
    if args.author_ocean_stage is not None:
        # the ocean stage is authored under the interpreter that reads the ocean rasters; the rendering run reads its record
        from observatory.atmosphere import pck_radii_m

        pck = kernel_directory(args.attempt, json.loads((args.attempt / "outputs/config.json").read_text())) / "pck00011.tpc"
        record = author_ocean_stage(
            args.author_ocean_stage, args.attempt, radii_m=pck_radii_m(pck, 399), sun_radius_m=float(np.max(pck_radii_m(pck, 10))), units=float(knob("OBS_METERS_PER_UNIT", 1000.0))
        )
        atomic_json(args.author_ocean_stage.with_suffix(".json"), record)
        print(f"authored ocean stage={record['path']} tiles={record['tiles']} water_tiles={record['water_tiles']} variants={record['variants']}", flush=True)
        return 0
    if args.measure_only:
        if args.out is None:
            raise SystemExit("--measure-only needs --out naming a probe receipt directory")
        receipt = json.loads((args.out / "receipt.json").read_text())
        earth = receipt["earth"]
        earth["measurement"] = earth_measure(args.out / "earth", earth["views"], earth["variants"], float(knob("OBS_ATMOSPHERE_PROBE_PREVIEW_PERCENTILE", 99.5)))
        earth["measurement"]["remeasured"] = {"utc": datetime.now(UTC).isoformat(), "job_id": os.environ.get("SLURM_JOB_ID"), "implementation_sha256": sha256(__file__)}
        for name, row in earth["measurement"]["views"].items():
            print(f"earth {name} surface_mean_rgb={row['surface_mean_rgb']} ratio_to_baseline={row.get('ratio_to_baseline')}", flush=True)
        atomic_json(args.out / "receipt.json", receipt)
        print(f"atmosphere probe re-measured receipt={args.out / 'receipt.json'} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
        return 0
    package_root = Path(__file__).resolve().parents[2]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or (args.attempt / "outputs/validation/atmosphere_probe" / stamp)
    out.mkdir(parents=True, exist_ok=True)
    from observatory.atmosphere import mdl_path, pck_radii_m
    from observatory.atmosphere import shell_manifest as atmosphere_shell_record

    conventions_path = package_root / "config/observatory/spectral_conventions.json"
    conventions = json.loads(conventions_path.read_text())
    pck = kernel_directory(args.attempt, json.loads((args.attempt / "outputs/config.json").read_text())) / "pck00011.tpc"
    earth_radii = pck_radii_m(pck, 399)
    sun_radius = float(np.max(pck_radii_m(pck, 10)))
    wavelengths = [float(v) for v in args.wavelengths_nm.split(",")]
    temperature = float(knob("OBS_ATMOSPHERE_PROBE_REFERENCE_K", 288.15))
    pressure = float(knob("OBS_ATMOSPHERE_PROBE_REFERENCE_PA", 101325.0))
    rayleigh = standard_air_rayleigh_per_m(wavelengths, conventions, temperature, pressure).tolist()
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    medium = {
        "rayleigh_scattering": rayleigh,
        "rayleigh_scale_height_m": args.scale_height_m,
        "aerosol_scattering": [0.0, 0.0, 0.0],
        "aerosol_absorption": [0.0, 0.0, 0.0],
        "aerosol_scale_height_m": args.scale_height_m,
        "ozone_absorption": [0.0, 0.0, 0.0],
        "top_altitude_m": args.top_altitude_m,
        "coefficient_scale": 1.0,
        "anisotropy": 0.0,
    }
    launch_settings = {
        "/rtx/pathtracing/ptvol/enabled": True,
        "/rtx/pathtracing/ptvol/maxCollisionCount": args.max_collisions,
        "/rtx/pathtracing/ptvol/maxLightCollisionCount": args.max_light_collisions,
        # a variant switch must not render before the medium's material has compiled
        "/rtx/materialDb/syncLoads": True,
        "/rtx/hydra/materialSyncLoads": True,
    }
    from observatory.atmosphere import TEXTURE_STREAMING_SETTING, texture_streaming

    # the observatory launches with the same texture streaming choice
    launch_settings[TEXTURE_STREAMING_SETTING] = texture_streaming()
    for entry in args.launch_setting:
        path, _, value = entry.partition("=")
        if not path.startswith("/") or not value:
            raise SystemExit(f"--launch-setting needs PATH=JSON, got {entry!r}")
        launch_settings[path] = json.loads(value)
    receipt = {
        "schema": SCHEMA,
        "utc": datetime.now(UTC).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "mdl": {"path": str(mdl_path()), "sha256": sha256(mdl_path())},
        "radii": {"source": str(pck), "source_sha256": sha256(pck), "earth_m": earth_radii.tolist(), "sun_m": sun_radius},
        "medium": medium,
        "medium_basis": {
            "rayleigh": "standard-air Rayleigh coefficient at the probe wavelengths without the King correction, a test magnitude for renderer behaviour and not the scene's sourced atmosphere",
            "refractive_index": {"path": str(conventions_path), "sha256": sha256(conventions_path)},
            "wavelengths_nm": wavelengths,
            "reference_temperature_k": temperature,
            "reference_pressure_pa": pressure,
        },
        "launch_settings": launch_settings,
        "render": {"width": args.width, "height": args.height, "spp": args.spp, "calibration_spp": args.calibration_spp, "exposure_time_s": args.exposure_time_s, "f_number": args.f_number, "iso": args.iso},
        "status": "authoring",
    }
    print(f"atmosphere probe out={out} earth_radii_m={earth_radii.tolist()} rayleigh_per_m={[f'{v:.4g}' for v in rayleigh]} variants={variants} launch_settings={launch_settings}", flush=True)

    calibration_cases = []
    if not args.skip_calibration:
        camera_m = float(knob("OBS_ATMOSPHERE_PROBE_CALIBRATION_CAMERA_M", 60000.0))
        plate_half_m = float(knob("OBS_ATMOSPHERE_PROBE_PLATE_HALF_M", 20000.0))
        plate_nits = float(knob("OBS_ATMOSPHERE_PROBE_PLATE_NITS", 1000.0))
        slabs = calibration_ladder([float(v) for v in args.slab_absorptions_per_m.split(",")], args.slab_m, args.thin_fraction)
        for units in [float(v) for v in args.calibration_units.split(",")]:
            name = f"calibration_{int(units)}m_per_unit"
            record = author_calibration(out / f"{name}.usda", meters_per_unit=units, slabs=slabs, plate_half_m=plate_half_m, camera_m=camera_m, plate_nits=plate_nits)
            focal_mm = float(knob("OBS_ATMOSPHERE_PROBE_CALIBRATION_FOCAL_MM", 30.0))
            view = {"name": "plate", "position": [0.0, 0.0, record["camera_units"]], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "focal_length_mm": focal_mm, "horizontal_aperture_mm": 36.0}
            calibration_cases.append({"name": name, "stage": record, "view": view})
            print(f"authored {name} regions={record['regions_x_units']} camera_units={record['camera_units']:g}", flush=True)
        receipt["calibration"] = {"cases": calibration_cases, "slabs": slabs}
    earth = None
    if not args.skip_earth:
        units = float(knob("OBS_METERS_PER_UNIT", 1000.0))
        if any(value.startswith(("shell", "module_", "lit")) for value in variants) or bool(knob("OBS_ATMOSPHERE_PROBE_LIT_CLOUDS", 0)):
            record = atmosphere_shell_record(args.attempt)
            medium = {**medium, "shell_record": record, "shell_altitude_m": record["identity"]["parameters"]["shell_altitude_m"]}
            receipt["shell"] = {"manifest": record["identity_key"], "mbsdf": record["mbsdf"], "module": record["module"], "nadir": record["nadir"]}
            if any(value.startswith("module_") for value in variants):
                if args.shell_module is None:
                    raise SystemExit("module_<Material> variants need --shell-module")
                text = args.shell_module.read_text()
                test_module = {"path": str(args.shell_module.resolve()), "sha256": sha256(args.shell_module), "materials": re.findall(r"export material (\w+)\(", text)}
                medium["test_record"] = {**record, "module": test_module}
                receipt["test_module"] = test_module
        if any(value.startswith(("surface_", "clouds_")) for value in variants):
            if args.surface_module is None:
                raise SystemExit("surface_<Material> and clouds_<Material> variants need --surface-module")
            text = args.surface_module.read_text()
            medium = {**medium, "surface_test": {"path": str(args.surface_module.resolve()), "sha256": sha256(args.surface_module), "materials": re.findall(r"export material (\w+)\(", text)}}
            receipt["surface_test"] = medium["surface_test"]
        earth = author_earth(out / "earth.usda", args.attempt, radii_m=earth_radii, sun_radius_m=sun_radius, units=units, medium=medium, variants=variants)
        views = earth_views(earth_radii, units, variants)
        earth["views"] = views
        receipt["earth"] = earth
        print(f"authored earth stage={earth['path']} views={len(views)} variants={variants}", flush=True)
    ocean = None
    if args.ocean:
        units = float(knob("OBS_METERS_PER_UNIT", 1000.0))
        selection = glint_points(args.attempt, [float(v) for v in args.glint_sun_zeniths_deg.split(",")])
        interpreter = args.ocean_interpreter or args.attempt / "venv/bin/python"
        stage_path = out / "ocean.usda"
        print(f"authoring ocean stage={stage_path} interpreter={interpreter}", flush=True)
        subprocess.run([str(interpreter), str(Path(__file__).resolve()), "--attempt", str(args.attempt), "--author-ocean-stage", str(stage_path)], check=True)
        ocean = json.loads(stage_path.with_suffix(".json").read_text())
        ocean["glint_selection"] = selection
        ocean["views"] = glint_views(selection["points"], earth_radii, units)
        receipt["ocean"] = ocean
        print(f"authored ocean stage views={len(ocean['views'])} variants={ocean['variants']}", flush=True)
    atomic_json(out / "receipt.json", receipt)
    if args.author_only:
        receipt["status"] = "authored"
        atomic_json(out / "receipt.json", receipt)
        print(f"author-only: stages under {out}, nothing rendered", flush=True)
        return 0

    from dtlib import renderstage
    from observatory import inspector_capture

    knobs = dict(inspector_capture.registry().values())
    knobs["RENDER_DENOISER"] = False
    knobs["KIT_EXPERIENCE"] = str(knob("OBS_ATMOSPHERE_PROBE_EXPERIENCE", knobs["KIT_EXPERIENCE"]))
    receipt["kit_experience"] = knobs["KIT_EXPERIENCE"]
    knobs["EXPOSURE_F_NUMBER"] = args.f_number
    knobs["EXPOSURE_FILM_ISO"] = args.iso

    def capture(name, stage_path, views, spp, case_dir):
        print(f"render {name} views={len(views)} spp={spp} out={case_dir}", flush=True)
        result = renderstage.capture(
            name=f"atmosphere_{name}",
            stage_path=Path(stage_path),
            views=views,
            out_dir=case_dir,
            log_path=out / f"{name}.log",
            width=args.width,
            height=args.height,
            total_spp=spp,
            knobs=knobs,
            exposure_mode="fixed",
            exposure_time_s=args.exposure_time_s,
            render_category="controlled_variation",
            annotators="rgb,distance_to_camera,HdrColor",
            require_semantic_classes=0,
            max_unlabelled_fraction=1.0,
            timeout_s=float(knob("OBS_ATMOSPHERE_PROBE_TIMEOUT_S", 3600.0)),
            extra_flags=[
                "--no-exposure-probe",
                "--no-fail-on-saturated",
                "--variant-prim",
                "/World",
                "--variant-settle-updates",
                str(int(knob("OBS_ATMOSPHERE_PROBE_VARIANT_SETTLE_UPDATES", 60))),
            ],
            launch_settings=launch_settings,
        )
        errors = mdl_errors(out / f"{name}.log")
        receipt.setdefault("shader_diagnostics", {})[name] = shader_diagnostics_by_variant(out / f"{name}.log")
        if not result.ok:
            receipt["status"] = "failed"
            receipt["failure"] = f"{name}: {result.reason}"
            receipt.setdefault("mdl_errors", {})[name] = errors
            atomic_json(out / "receipt.json", receipt)
            raise RuntimeError(receipt["failure"])
        receipt.setdefault("mdl_errors", {})[name] = errors
        if errors:
            print(f"render {name} logged {len(errors)} material errors; first: {errors[0]}", flush=True)
        receipt.setdefault("captures", {})[name] = {"report": str(result.report_path), "elapsed_s": result.elapsed_s, "log": str(out / f"{name}.log")}
        atomic_json(out / "receipt.json", receipt)
        return result

    margin = float(knob("OBS_ATMOSPHERE_PROBE_REGION_MARGIN", 0.15))
    for case in calibration_cases:
        case_dir = out / case["name"]
        capture(case["name"], case["stage"]["path"], [case["view"]], args.calibration_spp, case_dir)
        case["measurement"] = calibration_measure(case_dir, case["stage"], case["view"]["focal_length_mm"], case["view"]["horizontal_aperture_mm"], margin)
        case["analysis"] = calibration_fit(case["stage"]["slabs"], case["measurement"]["transmittance"])
        print(f"calibration {case['name']} transmittance={case['measurement']['transmittance']} fit={case['analysis']}", flush=True)
        atomic_json(out / "receipt.json", receipt)
    if earth is not None:
        capture("earth", earth["path"], earth["views"], args.spp, out / "earth")
        earth["measurement"] = earth_measure(out / "earth", earth["views"], variants, float(knob("OBS_ATMOSPHERE_PROBE_PREVIEW_PERCENTILE", 99.5)))
        for name, row in earth["measurement"]["views"].items():
            print(f"earth {name} surface_fraction={row['surface_fraction']:.4f} surface_mean_rgb={row['surface_mean_rgb']} sky_mean_rgb={row['sky_mean_rgb']} sky_lit_fraction={row['sky_lit_fraction']}", flush=True)
    if ocean is not None:
        capture("ocean", ocean["path"], ocean["views"], args.spp, out / "ocean")
        shell_record = atmosphere_shell_record(args.attempt)
        if shell_record["identity_key"] != ocean["shell"]:
            raise RuntimeError("the atmosphere shell changed between authoring and measuring the ocean stage")
        ocean["measurement"] = glint_measure(out / "ocean", ocean["views"], ocean["glint_selection"]["points"], shell_record, float(ocean["meters_per_unit"]), args.attempt)
        for geometry, row in ocean["measurement"]["views"].items():
            for variant, parts in row["variants"].items():
                core, body = parts["core"], parts["water_body"]
                print(f"ocean {geometry} {variant} core_pixels={core['pixels']} core_ratio_rgb={core.get('median_ratio_rgb')} table_T_rgb={core.get('table_transmittance_rgb')} core_departure_rgb={core.get('relative_departure_rgb')} gated={core.get('gated')} within_tolerance={core.get('within_tolerance')} core_sun_zenith_deg={core.get('median_sun_zenith_deg')} water_ratio_rgb={body.get('median_ratio_rgb')} table_g_rgb={body.get('table_g_rgb')}", flush=True)
        gated = [parts["core"] for row in ocean["measurement"]["views"].values() for parts in row["variants"].values() if parts["core"].get("gated")]
        ocean["measurement"]["verdict"] = {"gated_views": len(gated), "passed": bool(gated) and all(core["within_tolerance"] for core in gated)}
        print(f"ocean glint verdict gated_views={len(gated)} tolerance={ocean['measurement']['tolerance']} gated_zenith_deg={ocean['measurement']['gated_zenith_deg']} passed={ocean['measurement']['verdict']['passed']}", flush=True)
        atomic_json(out / "receipt.json", receipt)
    glint_failed = bool(receipt.get("ocean")) and not receipt["ocean"]["measurement"]["verdict"]["passed"]
    receipt["status"] = "measured; ocean glint outside tolerance" if glint_failed else "measured"
    receipt["elapsed_s"] = time.perf_counter() - started
    atomic_json(out / "receipt.json", receipt)
    print(f"atmosphere probe {receipt['status']} receipt={out / 'receipt.json'} elapsed_s={receipt['elapsed_s']:.1f}", flush=True)
    return 1 if glint_failed else 0


if __name__ == "__main__":
    sys.exit(main())
