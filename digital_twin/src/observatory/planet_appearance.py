"""Native planet appearance gate: every body the film can frame at physical dimensions must carry a bound, sourced texture and render with surface detail, never a flat-shaded disc."""

import json
from pathlib import Path

import numpy as np

from observatory.common import knob

SCHEMA = "observatory-planet-gate-v1"

# runs inside the Kit process; __BODY__ and __OUT__ are substituted before dispatch
BINDING_SOURCE = r"""
import json
import omni.usd
import numpy as np
from pxr import UsdShade, UsdGeom
stage = omni.usd.get_context().get_stage()
name = "__BODY__"
prim = stage.GetPrimAtPath("/World/Bodies/" + name + "/Surface")
report = {"body": name, "prim": str(prim.GetPath()) if prim else None, "valid": bool(prim and prim.IsValid())}
if prim and prim.IsValid():
    binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    report["material"] = str(binding.GetPath()) if binding else None
    textures = []
    if binding:
        for child in binding.GetPrim().GetChildren():
            shader = UsdShade.Shader(child)
            if not shader:
                continue
            file_input = shader.GetInput("file")
            if file_input and file_input.Get() is not None:
                textures.append({"shader": str(child.GetPath()), "file": str(file_input.Get().resolvedPath or file_input.Get().path)})
            # an MDL material names its maps by parameter (the photosphere's continuum_contrast_map), not by a UsdUVTexture file input
            for shader_input in shader.GetInputs():
                if shader_input.GetBaseName() != "file" and str(shader_input.GetTypeName()) == "asset" and shader_input.Get() is not None:
                    textures.append({"shader": str(child.GetPath()), "input": shader_input.GetBaseName(), "file": str(shader_input.Get().resolvedPath or shader_input.Get().path)})
            for parameter in ("disk_center_luminance", "limb_coefficient"):
                value_input = shader.GetInput(parameter)
                if value_input and value_input.Get() is not None:
                    report[parameter] = float(value_input.Get())
    report["textures"] = textures
    light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    if name == "Sun" and light and light.IsValid():
        import carb
        report["rendermode"] = carb.settings.get_settings().get("/rtx/rendermode")
        report["fp32_targets"] = bool(carb.settings.get_settings().get("/rtx/rtpt/fp32Target"))
        scale = prim.GetAttribute("observatory:photosphereDisplayScale")
        report["display_scale"] = float(scale.Get()) if scale and scale.Get() is not None else None
        report["light_color"] = [float(c) for c in light.GetAttribute("inputs:color").Get()]
        report["light_visible"] = UsdGeom.Imageable(light).ComputeVisibility() != "invisible"
        secondary = UsdGeom.PrimvarsAPI(prim).GetPrimvar("invisibleToSecondaryRays")
        report["invisible_to_secondary_rays"] = bool(secondary.IsDefined() and secondary.Get())
    report["visible"] = UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
    terrain = stage.GetPrimAtPath("/World/Bodies/" + name + "/Terrain")
    report["terrain_root"] = bool(terrain and terrain.IsValid())
    if report["terrain_root"] and not report["visible"]:
        # Earth and the Moon render through streamed terrain tiles, each with its own colour texture; the hidden Surface prim is the fallback sphere
        tile_textures = []
        report["terrain_manifests"] = []
        report["ocean_meshes"] = []
        for tile in terrain.GetChildren():
            if UsdGeom.Imageable(tile).ComputeVisibility() == "invisible":
                continue
            manifest = tile.GetAttribute("observatory:terrainManifest")
            if manifest and manifest.Get():
                report["terrain_manifests"].append(str(manifest.Get()))
            for mesh in [tile] + list(tile.GetChildren()):
                if UsdGeom.Imageable(mesh).ComputeVisibility() == "invisible":
                    continue
                bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
                if mesh.GetName() == "Ocean" and mesh.IsA(UsdGeom.Mesh):
                    shape = UsdGeom.Mesh(mesh)
                    normals = np.asarray(shape.GetNormalsAttr().Get(), dtype=float)
                    points = shape.GetPointsAttr().Get()
                    valid_normals = normals.ndim == 2 and normals.shape[1] == 3 and bool(np.isfinite(normals).all())
                    report["ocean_meshes"].append({
                        "prim": str(mesh.GetPath()), "material": str(bound.GetPath()) if bound else None,
                        "points": len(points) if points is not None else 0,
                        "normals": len(normals) if normals.ndim else 0,
                        "interpolation": str(shape.GetNormalsInterpolation()), "finite": valid_normals,
                        "unit_length_max_error": float(np.max(np.abs(np.linalg.norm(normals, axis=1) - 1))) if valid_normals and len(normals) else None,
                    })
                if not bound:
                    continue
                for child in bound.GetPrim().GetChildren():
                    shader = UsdShade.Shader(child)
                    file_input = shader.GetInput("file") if shader else None
                    if file_input and file_input.Get() is not None:
                        tile_textures.append({"tile": str(tile.GetPath()), "shader": str(child.GetPath()), "file": str(file_input.Get().resolvedPath or file_input.Get().path)})
                    if shader:
                        for shader_input in shader.GetInputs():
                            if shader_input.GetBaseName() != "file" and str(shader_input.GetTypeName()) == "asset" and shader_input.Get() is not None:
                                tile_textures.append({"tile": str(tile.GetPath()), "shader": str(child.GetPath()), "input": shader_input.GetBaseName(), "file": str(shader_input.Get().resolvedPath or shader_input.Get().path)})
        report["textures"] = tile_textures
        report["source"] = "terrain tiles"
    else:
        report["source"] = "surface material"
print("PLANET BINDING " + json.dumps(report), flush=True)
"""

CAPTURE_SOURCE = r"""
import asyncio, json, os, time
import omni.kit.app
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
viewport = get_active_viewport()
path = "__OUT__"
capture = capture_viewport_to_file(viewport, path)
async def finish():
    started = time.monotonic()
    while not os.path.exists(path) and time.monotonic() - started < __STALL__:
        await omni.kit.app.get_app().next_update_async()
    print("PLANET CAPTURE " + json.dumps({"path": path, "exists": os.path.exists(path), "waited_s": time.monotonic() - started, "resolution": list(viewport.resolution)}), flush=True)
asyncio.ensure_future(finish())
"""


def binding_source(body):
    return BINDING_SOURCE.replace("__BODY__", body)


def capture_source(output, stall_s=None):
    stall = float(knob("OBS_PLANET_GATE_CAPTURE_STALL_S", 30.0) if stall_s is None else stall_s)
    return CAPTURE_SOURCE.replace("__OUT__", str(output)).replace("__STALL__", repr(stall))


def chromaticity(rgb):
    """Mean normalised colour of the given pixels, so exposure drops out and only the hue and saturation remain."""
    total = rgb.sum(axis=1, keepdims=True)
    keep = total[:, 0] > 0
    if not keep.any():
        return [1 / 3, 1 / 3, 1 / 3]
    return (rgb[keep] / total[keep]).mean(axis=0).tolist()


def hue_saturation(chroma):
    """Hue angle in degrees and saturation of a chromaticity, measured from the neutral point; the tone mapper scales saturation but keeps hue, a wrong texture changes hue."""
    r, g, _ = (float(c) - 1 / 3 for c in chroma)
    # project the chromaticity plane onto orthogonal axes so equal steps in any channel move equal angles
    x = r - 0.5 * g - 0.5 * (-r - g)
    y = (np.sqrt(3) / 2) * (g - (-r - g))
    return float(np.degrees(np.arctan2(y, x))), float(np.hypot(x, y))


def texture_statistics(image, disc_diameter_px=None):
    """The sourced texture's own colour and detail: chromaticity, luminance spread and the high-pass residual at the scale the rendered disc shows it; a featureless source (Uranus) is recorded as such rather than failed."""
    from scipy.ndimage import gaussian_filter

    full = np.asarray(image, dtype=np.float64)[..., :3]
    luminance_map = 0.2126 * full[..., 0] + 0.7152 * full[..., 1] + 0.0722 * full[..., 2]
    rgb = full.reshape(-1, 3)
    luminance = luminance_map.reshape(-1)
    lit = luminance > float(knob("OBS_PLANET_GATE_BACKGROUND_LUMINANCE", 8.0))
    rgb, luminance = rgb[lit], luminance[lit]
    # half the texture width spans the visible hemisphere; the render's high-pass sigma maps to the texture through that ratio
    sigma = float(knob("OBS_PLANET_GATE_HIGHPASS_SIGMA_PX", 3.0))
    scale = (full.shape[1] / 2.0) / float(disc_diameter_px) if disc_diameter_px else 1.0
    residual = luminance_map - gaussian_filter(luminance_map, sigma * max(scale, 1e-3))
    mean = max(float(luminance.mean()), 1e-6)
    return {
        "pixels": int(lit.sum()),
        "chromaticity": chromaticity(rgb),
        "luminance_std_over_mean": float(luminance.std() / mean),
        "highpass_residual_over_mean": float(residual.reshape(-1)[lit].std() / mean),
        "highpass_scale_texture_px_per_render_px": scale,
        "featureless": bool(luminance.std() / mean < float(knob("OBS_PLANET_GATE_FEATURELESS_STD", 0.05))),
    }


def disc_statistics(image):
    """Rendered disc evidence: body coverage, chromaticity, luminance spread and the high-frequency gradient energy a flat shade cannot produce."""
    rgb = np.asarray(image, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("planet capture must be an RGB image")
    rgb = rgb[..., :3]
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    floor = float(knob("OBS_PLANET_GATE_BACKGROUND_LUMINANCE", 8.0))
    body = luminance > floor
    fraction = float(body.mean())
    if body.sum() < knob("OBS_PLANET_GATE_MIN_BODY_PIXELS", 5000):
        return {
            "body_fraction": fraction,
            "body_pixels": int(body.sum()),
            "verdict": "no_body",
            "reason": "the body covers too few pixels to judge its surface",
        }
    lit = luminance[body]
    # limb darkening and the limb step are smooth or belong to every disc; texture is what survives a Gaussian high-pass inside an eroded body mask
    from scipy.ndimage import binary_erosion, gaussian_filter

    interior = binary_erosion(body, iterations=int(knob("OBS_PLANET_GATE_LIMB_ERODE_PX", 6)))
    if not interior.any():
        interior = body
    residual = luminance - gaussian_filter(luminance, float(knob("OBS_PLANET_GATE_HIGHPASS_SIGMA_PX", 3.0)))
    detail = float(residual[interior].std() / max(lit.mean(), 1e-6))
    rows = np.where(body.any(axis=1))[0]
    columns = np.where(body.any(axis=0))[0]
    return {
        "body_fraction": fraction,
        "body_pixels": int(body.sum()),
        "disc_diameter_px": float(max(rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1)),
        "mean_luminance": float(lit.mean()),
        "chromaticity": chromaticity(rgb[body]),
        "luminance_std_over_mean": float(lit.std() / max(lit.mean(), 1e-6)),
        "highpass_residual_over_mean": detail,
        "saturated_fraction": float((lit >= 250).mean()),
    }


def judge(rendered, texture, colour_waiver=None):
    """The rendered disc must show the sourced texture: the same hue within tolerance and no less than a fraction of its saturation (a coloured texture rendered grey, or a grey texture rendered coloured, fails), and unless the source itself is featureless, high-frequency contrast that is a fraction of what the texture carries at the rendered scale; a body whose accepted fallback material dominates its disc names that waiver and keeps the detail check."""
    hue_tolerance = float(knob("OBS_PLANET_GATE_HUE_TOL_DEG", 25.0))
    neutral = float(knob("OBS_PLANET_GATE_NEUTRAL_SATURATION", 0.03))
    saturation_fraction = float(knob("OBS_PLANET_GATE_SATURATION_FRACTION", 0.5))
    detail_fraction = float(knob("OBS_PLANET_GATE_DETAIL_FRACTION", 0.25))
    thresholds = {
        "hue_tolerance_deg": hue_tolerance,
        "neutral_saturation": neutral,
        "saturation_fraction_of_texture": saturation_fraction,
        "detail_fraction_of_texture_highpass": detail_fraction,
    }
    if rendered.get("verdict") == "no_body":
        return {"verdict": "failed", "problems": [rendered["reason"]], "thresholds": thresholds}
    problems = []
    texture_hue, texture_saturation = hue_saturation(texture["chromaticity"])
    disc_hue, disc_saturation = hue_saturation(rendered["chromaticity"])
    hue_difference = abs((disc_hue - texture_hue + 180.0) % 360.0 - 180.0)
    if colour_waiver:
        pass
    elif texture_saturation >= neutral:
        if hue_difference > hue_tolerance:
            problems.append(f"disc hue {disc_hue:.0f} deg differs from the texture's {texture_hue:.0f} deg by {hue_difference:.0f} deg")
        # a saturation loss smaller than the neutral threshold is within the tone mapper's reach on a pale map
        if disc_saturation < saturation_fraction * texture_saturation and texture_saturation - disc_saturation > neutral:
            problems.append(
                f"disc saturation {disc_saturation:.3f} is under {saturation_fraction} of the texture's {texture_saturation:.3f}: a grey render of a coloured map"
            )
    elif disc_saturation > max(neutral * 4, saturation_fraction * neutral + neutral):
        problems.append(f"disc saturation {disc_saturation:.3f} on a neutral texture ({texture_saturation:.3f}): a coloured render of a grey map")
    if not texture["featureless"]:
        floor = detail_fraction * texture["highpass_residual_over_mean"]
        if rendered["highpass_residual_over_mean"] < floor:
            problems.append(
                f"high-pass residual over mean {rendered['highpass_residual_over_mean']:.4f} under {detail_fraction} of the texture's {texture['highpass_residual_over_mean']:.4f} at the rendered scale: a flat shade"
            )
    return {
        "verdict": "passed" if not problems else "failed",
        "problems": problems,
        "hue_deg": {"texture": texture_hue, "disc": disc_hue, "difference": hue_difference},
        "saturation": {"texture": texture_saturation, "disc": disc_saturation},
        "texture_featureless": texture["featureless"],
        "colour_waiver": colour_waiver,
        "thresholds": thresholds,
    }


def earth_surface_statistics(image):
    """Count non-neutral blue and green/brown pixels inside the disc as appearance evidence, not semantic labels or reflectance."""
    rgb = np.asarray(image, dtype=np.float64)[..., :3]
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    floor = float(knob("OBS_PLANET_GATE_BACKGROUND_LUMINANCE", 8.0))
    bright = luminance > floor
    rows, columns = np.nonzero(bright)
    neutral = float(knob("OBS_PLANET_GATE_NEUTRAL_SATURATION", 0.03))
    radius_fraction = float(knob("OBS_PLANET_GATE_EARTH_INTERIOR_RADIUS", 0.8))
    if not len(rows):
        return {"interior_pixels": 0, "ocean_candidate_pixels": 0, "land_candidate_pixels": 0}
    yy, xx = np.indices(bright.shape)
    center_y, center_x = (rows.min() + rows.max()) / 2, (columns.min() + columns.max()) / 2
    radius = max(rows.max() - rows.min() + 1, columns.max() - columns.min() + 1) / 2
    interior = np.hypot(yy - center_y, xx - center_x) <= radius * radius_fraction
    chroma = rgb / np.maximum(rgb.sum(axis=2, keepdims=True), 1.0)
    colour = bright & interior & (np.ptp(chroma, axis=2) >= neutral)
    # The interior excludes the atmospheric rim; neutral cloud/glint pixels count as neither surface class.
    ocean = colour & (chroma[..., 2] - np.maximum(chroma[..., 0], chroma[..., 1]) >= neutral)
    land = colour & (np.maximum(chroma[..., 0], chroma[..., 1]) - chroma[..., 2] >= neutral)
    return {
        "interior_pixels": int(interior.sum()),
        "ocean_candidate_pixels": int(ocean.sum()),
        "land_candidate_pixels": int(land.sum()),
        "ocean_candidate_mean_luminance": float(luminance[ocean].mean()) if ocean.any() else None,
        "land_candidate_mean_luminance": float(luminance[land].mean()) if land.any() else None,
        "thresholds": {"luminance_floor": floor, "channel_chromaticity_margin": neutral, "interior_radius_fraction": radius_fraction},
    }


def judge_earth(image, texture, binding, sources):
    """Require sourced land/water bindings, smooth ocean normals and visible surface colours without claiming radiometric validation."""
    rendered = disc_statistics(image)
    appearance = earth_surface_statistics(image)
    minimum_fraction = float(knob("OBS_PLANET_GATE_EARTH_SURFACE_MIN_FRACTION", 0.01))
    minimum_pixels = int(knob("OBS_PLANET_GATE_EARTH_SURFACE_MIN_PIXELS", 50))
    normal_tolerance = float(knob("OBS_PLANET_GATE_EARTH_NORMAL_UNIT_TOL", 0.001))
    detail_fraction = float(knob("OBS_PLANET_GATE_DETAIL_FRACTION", 0.25))
    problems = []
    if rendered.get("verdict") == "no_body":
        problems.append(rendered["reason"])
    required = max(minimum_pixels, int(np.ceil(appearance["interior_pixels"] * minimum_fraction)))
    for name in ("ocean", "land"):
        detected = appearance[f"{name}_candidate_pixels"]
        if detected < required:
            problems.append(f"visible {name} colour candidates={detected} below required={required}: dark, absent or obscured surface; inspect a daylight view with both surfaces")
        if not sources.get(name):
            problems.append(f"no verified bound {name} texture evidence")
    if not sources.get("terrain_manifests"):
        problems.append("no source terrain manifest evidence")
    oceans = binding.get("ocean_meshes", [])
    if not oceans:
        problems.append("no visible ocean mesh with an audited material and smooth normals")
    for mesh in oceans:
        error = mesh.get("unit_length_max_error")
        if not (mesh.get("material") and mesh.get("points", 0) > 0 and mesh.get("normals") == mesh["points"] and mesh.get("interpolation") == "vertex" and mesh.get("finite") and error is not None and error <= normal_tolerance):
            problems.append(f"ocean mesh {mesh.get('prim')} lacks bound material and finite unit vertex normals matching its points")
    if texture and not texture["featureless"] and rendered.get("verdict") != "no_body" and rendered["highpass_residual_over_mean"] < detail_fraction * texture["highpass_residual_over_mean"]:
        problems.append("Earth surface detail is below the configured fraction of its sourced colour texture")
    return {
        "verdict": "failed" if problems else "passed", "problems": problems, "surface_appearance": appearance,
        "thresholds": {"minimum_surface_fraction": minimum_fraction, "minimum_surface_pixels": minimum_pixels, "required_candidate_pixels": required, "normal_unit_tolerance": normal_tolerance, "detail_fraction": detail_fraction},
        "qualification": "RGB appearance smoke check with sourced bindings, not semantic segmentation, radiometry, weather matching or BRDF validation; clouds, ice and view geometry can require another daylight view",
    }


def limb_profile(image):
    """Centre and limb luminance of a rendered disc and their ratio: limb darkening is the signature of a photosphere seen at physical scale, a flat emissive sphere has none."""
    rgb = np.asarray(image, dtype=np.float64)[..., :3]
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    body = luminance > float(knob("OBS_PLANET_GATE_BACKGROUND_LUMINANCE", 8.0))
    if body.sum() < knob("OBS_PLANET_GATE_MIN_BODY_PIXELS", 5000):
        return {"verdict": "no_body"}
    rows, columns = np.nonzero(body)
    center = np.array([rows.mean(), columns.mean()])
    radius = 0.5 * max(rows.max() - rows.min() + 1, columns.max() - columns.min() + 1)
    yy, xx = np.indices(luminance.shape)
    distance = np.hypot(yy - center[0], xx - center[1]) / radius
    inner = body & (distance <= float(knob("OBS_PLANET_GATE_SUN_CENTER_FRACTION", 0.15)))
    outer = body & (distance >= float(knob("OBS_PLANET_GATE_SUN_LIMB_INNER_FRACTION", 0.82))) & (distance <= float(knob("OBS_PLANET_GATE_SUN_LIMB_OUTER_FRACTION", 0.94)))
    if not inner.any() or not outer.any():
        return {"verdict": "no_body"}
    centre_luminance = float(luminance[inner].mean())
    limb_luminance = float(luminance[outer].mean())
    return {
        "centre_luminance": centre_luminance,
        "limb_luminance": limb_luminance,
        "limb_over_centre": limb_luminance / max(centre_luminance, 1e-6),
        "disc_radius_px": float(radius),
        "centre_pixels": int(inner.sum()),
        "limb_pixels": int(outer.sum()),
    }


def judge_sun(rendered, profile, binding):
    """The Sun disc must be an exposed photosphere: not blown out, darker at the limb than at the centre by a measurable ratio, textured above a floor, coloured like the calibrated finite light, with the light still the illuminant and the disc invisible to secondary rays."""
    max_saturated = float(knob("OBS_PLANET_GATE_SUN_MAX_SATURATED", 0.2))
    limb_min = float(knob("OBS_PLANET_GATE_SUN_LIMB_RATIO_MIN", 0.15))
    limb_max = float(knob("OBS_PLANET_GATE_SUN_LIMB_RATIO_MAX", 0.85))
    detail_min = float(knob("OBS_PLANET_GATE_SUN_DETAIL_MIN", 0.002))
    hue_tolerance = float(knob("OBS_PLANET_GATE_HUE_TOL_DEG", 25.0))
    neutral = float(knob("OBS_PLANET_GATE_NEUTRAL_SATURATION", 0.03))
    thresholds = {"max_saturated_fraction": max_saturated, "limb_over_centre": [limb_min, limb_max], "detail_min": detail_min, "hue_tolerance_deg": hue_tolerance}
    if rendered.get("verdict") == "no_body" or profile.get("verdict") == "no_body":
        return {"verdict": "failed", "problems": ["the Sun disc covers too few pixels to judge"], "thresholds": thresholds}
    problems = []
    if rendered["saturated_fraction"] > max_saturated:
        problems.append(f"saturated fraction {rendered['saturated_fraction']:.3f} over {max_saturated}: the disc is blown out at this exposure")
    limb_judged = True
    if not limb_min <= profile["limb_over_centre"] <= limb_max:
        problems.append(f"limb over centre luminance {profile['limb_over_centre']:.3f} outside [{limb_min}, {limb_max}]: no photospheric limb darkening")
    if not binding.get("fp32_targets", True):
        problems.append("fp16 render targets clamp the photosphere near 2e7 cd/m2 per channel; the session must run with OBS_FP32_RENDER_TARGETS=1")
    if rendered["highpass_residual_over_mean"] < detail_min:
        problems.append(f"high-pass residual over mean {rendered['highpass_residual_over_mean']:.4f} under {detail_min}: a featureless disc")
    light_colour = binding.get("light_color")
    hue = None
    if light_colour:
        light_hue, light_saturation = hue_saturation([c / sum(light_colour) for c in light_colour])
        disc_hue, disc_saturation = hue_saturation(rendered["chromaticity"])
        difference = abs((disc_hue - light_hue + 180.0) % 360.0 - 180.0)
        hue = {"light": light_hue, "disc": disc_hue, "difference": difference, "light_saturation": light_saturation, "disc_saturation": disc_saturation}
        if light_saturation >= neutral and difference > hue_tolerance:
            problems.append(f"disc hue {disc_hue:.0f} deg differs from the calibrated light's {light_hue:.0f} deg by {difference:.0f} deg")
    if binding.get("light_visible") is False:
        problems.append("the finite solar light is invisible: the photosphere would be the illuminant, which is not the validated energy owner")
    if binding.get("invisible_to_secondary_rays") is False:
        problems.append("the Sun disc is visible to secondary rays: its emission would light the scene beside the finite light")
    return {
        "verdict": "passed" if not problems else "failed",
        "problems": problems,
        "profile": profile,
        "limb_judged": limb_judged,
        "renderer": binding.get("rendermode"),
        "hue_deg": hue,
        "thresholds": thresholds,
    }


def colour_waivers():
    """Read explicitly supplied generic colour waivers; Earth's separate surface smoke check cannot be waived here."""
    raw = str(knob("OBS_PLANET_GATE_COLOUR_WAIVERS", ""))
    waivers = {}
    for item in raw.split(";"):
        if "=" in item:
            body, reason = item.split("=", 1)
            waivers[body.strip()] = reason.strip()
    return waivers


def read_image(path):
    from PIL import Image

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"))


def gate_record(bodies, results, attempt):
    return {
        "schema": SCHEMA,
        "bodies": bodies,
        "results": results,
        "passed": bool(bodies) and set(bodies) == set(results) and all(row["judgement"]["verdict"] == "passed" and row["binding"].get("textures") for row in results.values()),
        "attempt": str(attempt),
        "rule": "every framed body carries a bound texture shader with a resolvable file and its rendered disc shows the colour count and high-frequency contrast a flat shade cannot; thresholds are the OBS_PLANET_GATE_* knobs",
    }


def load_manifest(path):
    return json.loads(Path(path).read_text())
