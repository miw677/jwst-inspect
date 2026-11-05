"""Angle-dependent layered MDL materials for damage classes, built from measured n,k tables and checked against analytic Fresnel."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from dtlib import thinfilm

CHECK_ANGLES_DEG = (0.0, 60.0, 80.0, 85.0, 89.0)


def knob_int(name: str, default: int) -> int:
    """An integer knob from the environment with a documented default."""
    return int(os.environ.get(name, str(default)))


def _q(n: np.ndarray, sin_t: float) -> np.ndarray:
    """Normal wavevector component sqrt(n^2 - sin^2 theta) on the decaying branch."""
    q = np.sqrt(np.asarray(n, dtype=complex) ** 2 - sin_t**2)
    return np.where(q.imag < 0.0, -q, q)


def oblique_reflectance(metal: np.ndarray, film: np.ndarray | None, thickness_nm: float, wavelengths_nm: np.ndarray, theta_rad: float, *, ambient: float = 1.0) -> dict[str, np.ndarray]:
    """Unpolarised, s and p reflectance of a half-space under one film at incidence theta, by the characteristic Fresnel recursion."""
    sin_t = ambient * np.sin(theta_rad)
    n0 = np.full_like(np.asarray(metal, dtype=complex), ambient)
    n2 = np.asarray(metal, dtype=complex)
    n1 = n2 if film is None else np.asarray(film, dtype=complex)
    q0, q1, q2 = _q(n0, sin_t), _q(n1, sin_t), _q(n2, sin_t)
    lam = np.asarray(wavelengths_nm, dtype=float)
    phase = np.exp(2j * (2.0 * np.pi * q1 * (0.0 if film is None else thickness_nm) / lam))
    out: dict[str, np.ndarray] = {}
    for pol in ("s", "p"):
        # p form multiplied through by q_i q_j so grazing incidence (q0 = 0) stays finite
        if pol == "s":
            r01, r12 = (q0 - q1) / (q0 + q1), (q1 - q2) / (q1 + q2)
        else:
            r01 = (n1**2 * q0 - n0**2 * q1) / (n1**2 * q0 + n0**2 * q1)
            r12 = (n2**2 * q1 - n1**2 * q2) / (n2**2 * q1 + n1**2 * q2)
        r = (r01 + r12 * phase) / (1.0 + r01 * r12 * phase)
        out[pol] = np.abs(r) ** 2
    out["unpolarised"] = 0.5 * (out["s"] + out["p"])
    return out


def angle_check(metal: np.ndarray, film: np.ndarray | None, thickness_nm: float, wavelengths_nm: np.ndarray, *, angles_deg: tuple[float, ...] = CHECK_ANGLES_DEG, dielectric: np.ndarray | None = None) -> dict[str, Any]:
    """Residuals of the oblique solver against the closed forms it must reproduce at normal, grazing, bare and Brewster incidence."""
    wl = np.asarray(wavelengths_nm, dtype=float)
    normal_ref = thinfilm.overcoated_reflectance(metal, metal if film is None else film, 0.0 if film is None else thickness_nm, wl)
    rows = []
    for a in angles_deg:
        res = oblique_reflectance(metal, film, thickness_nm, wl, np.deg2rad(a))
        rows.append({"theta_deg": a, "R_mean": float(res["unpolarised"].mean()), "Rs_mean": float(res["s"].mean()), "Rp_mean": float(res["p"].mean())})
    at0 = oblique_reflectance(metal, film, thickness_nm, wl, 0.0)
    bare = oblique_reflectance(metal, None, 0.0, wl, 0.0)["unpolarised"]
    bulk = np.abs((1.0 - np.asarray(metal)) / (1.0 + np.asarray(metal))) ** 2
    grazing = oblique_reflectance(metal, film, thickness_nm, wl, np.pi / 2.0)["unpolarised"]
    zero_film = oblique_reflectance(metal, metal if film is None else film, 0.0, wl, np.deg2rad(60.0))["unpolarised"]
    bare60 = oblique_reflectance(metal, None, 0.0, wl, np.deg2rad(60.0))["unpolarised"]
    check = {
        "rows": rows,
        "max_abs_normal_vs_closed_form": float(np.max(np.abs(at0["unpolarised"] - normal_ref))),
        "max_abs_s_minus_p_at_normal": float(np.max(np.abs(at0["s"] - at0["p"]))),
        "max_abs_bare_vs_bulk_fresnel": float(np.max(np.abs(bare - bulk))),
        "max_abs_zero_thickness_vs_bare_at_60deg": float(np.max(np.abs(zero_film - bare60))),
        "max_abs_grazing_minus_one": float(np.max(np.abs(grazing - 1.0))),
    }
    if dielectric is not None:
        n_d = np.asarray(dielectric, dtype=complex).real
        brewster = np.arctan(n_d)
        rp = np.array([oblique_reflectance(np.array([n]), None, 0.0, np.array([wl[i]]), float(b))["p"][0] for i, (n, b) in enumerate(zip(n_d, brewster, strict=False))])
        check["max_rp_at_brewster_dielectric"] = float(np.max(rp))
    return check


def channel_bands(wavelengths_nm: np.ndarray, cmf: Any, illuminant: Any) -> np.ndarray:
    """Unit-area spectral weights per Rec.709 channel: the D65-weighted primary sensitivity over its principal positive lobe."""
    grid = np.asarray(wavelengths_nm, dtype=float)
    power = np.interp(grid, illuminant["wavelength_nm"], illuminant["power"])
    bars = np.stack([np.interp(grid, cmf["wavelength_nm"], cmf[c]) for c in ("xbar", "ybar", "zbar")])
    sens = (thinfilm.XYZ_TO_LINEAR_SRGB @ bars) * power
    bands = np.zeros_like(sens)
    for ch, row in enumerate(sens):
        # the red sensitivity has a second positive lobe in the blue; the band is the contiguous lobe around the peak
        positive = row > 0.0
        peak = int(np.argmax(row))
        edges = np.flatnonzero(~positive)
        lo = int(edges[edges < peak].max()) + 1 if (edges < peak).any() else 0
        hi = int(edges[edges > peak].min()) if (edges > peak).any() else len(row)
        bands[ch, lo:hi] = row[lo:hi]
    return bands / bands.sum(axis=1, keepdims=True)


def band_rgb(reflect: np.ndarray, bands: np.ndarray) -> list[float]:
    """Absolute per-channel reflectance, a convex average of the spectrum over each channel band, so it stays inside [min R, max R]."""
    return [float(v) for v in bands @ np.asarray(reflect, dtype=float)]


def class_angle_curve(metal: np.ndarray, film: np.ndarray | None, thickness_nm: float, wavelengths_nm: np.ndarray, cmf: Any, illuminant: Any, *, samples: int) -> dict[str, Any]:
    """Band reflectance sampled uniformly over theta in [0, pi/2], the input of measured_curve_factor, with the colorimetric gamut excess it avoids."""
    thetas = np.linspace(0.0, np.pi / 2.0, samples)
    bands = channel_bands(wavelengths_nm, cmf, illuminant)
    rgb, clipped = [], 0.0
    for t in thetas:
        res = oblique_reflectance(metal, film, thickness_nm, wavelengths_nm, float(t))["unpolarised"]
        rgb.append(band_rgb(res, bands))
        c = thinfilm.curve_to_linear_rgb(wavelengths_nm, res, cmf, illuminant)
        clipped = max(clipped, c["clipped_low"] + c["clipped_high"])
    return {"theta_rad": thetas.tolist(), "rgb_linear": rgb, "max_clipped": clipped}


def mdl_source(module_name: str, materials: dict[str, dict[str, Any]], *, smooth_variants: bool = True) -> str:
    """An MDL module exporting one measured_curve_factor over GGX material per class, a smooth specular twin per class and a unit-curve mirror for the angle check."""
    lines = ["mdl 1.6;", f"// {module_name}: damage-class reflectance from measured n,k by the oblique Fresnel recursion", "import ::df::*;", "import ::anno::*;", ""]

    def material(name: str, description: str, curve: list, base: str) -> list[str]:
        values = ", ".join(f"color({r:.6f}, {g:.6f}, {b:.6f})" for r, g, b in curve)
        return [f'export material {name}() [[ anno::description("{description}") ]] = material(', "    surface: material_surface(", "        scattering: df::measured_curve_factor(",
                f"            curve_values: color[]({values}),", f"            base: {base}", "        )", "    )", ");", ""]

    smooth = "df::specular_bsdf(tint: color(1.0), mode: df::scatter_reflect)"
    for name, spec in materials.items():
        # OmniPBR squares its perceptual roughness; GGX roughness_u takes the squared alpha directly
        a = float(spec["roughness"]) ** 2
        lines += material(name, spec["description"], spec["curve"], f"df::microfacet_ggx_smith_bsdf(roughness_u: {a:.6f}, roughness_v: {a:.6f}, tint: color(1.0), mode: df::scatter_reflect)")
        if smooth_variants:
            lines += material(f"{name}Smooth", f"{spec['description']}; specular base for the angle check", spec["curve"], smooth)
    if smooth_variants:
        samples = len(next(iter(materials.values()))["curve"])
        lines += material("UnitMirror", "unit curve over a specular base; the radiance reference of the angle check", [(1.0, 1.0, 1.0)] * samples, smooth)
    return "\n".join(lines)


def class_curves(class_specs: dict[str, dict[str, Any]], grid_nm: np.ndarray, cmf: Any, illuminant: Any, *, samples: int) -> dict[str, dict[str, Any]]:
    """Per-class complex indices, the oblique curve that feeds MDL, and the closed-form residuals of the solver on that class."""
    out = {}
    for cls, spec in class_specs.items():
        metal, metal_outside = thinfilm.complex_index(thinfilm.read_index(Path(spec["table"])), grid_nm)
        film, film_outside, thickness = None, 0.0, 0.0
        if spec.get("film_table"):
            film, film_outside = thinfilm.complex_index(thinfilm.read_index(Path(spec["film_table"])), grid_nm)
            thickness = float(spec["film_thickness_nm"])
        curve = class_angle_curve(metal, film, thickness, grid_nm, cmf, illuminant, samples=samples)
        normal_reflect = oblique_reflectance(metal, film, thickness, grid_nm, 0.0)["unpolarised"]
        colorimetric = thinfilm.curve_to_linear_rgb(grid_nm, normal_reflect, cmf, illuminant)
        unclipped = (thinfilm.XYZ_TO_LINEAR_SRGB @ np.asarray(colorimetric["xyz"])).tolist()
        out[cls] = {"metal": metal, "film": film, "thickness_nm": thickness, "curve": curve["rgb_linear"], "theta_rad": curve["theta_rad"], "max_clipped": curve["max_clipped"],
                    "check": angle_check(metal, film, thickness, grid_nm), "normal_rgb": curve["rgb_linear"][0], "normal_colorimetric_unclipped": unclipped,
                    "normal_luminous_reflectance": colorimetric["luminous_reflectance"], "outside_fraction": max(metal_outside, film_outside)}
    return out


def analytic_rgb(entry: dict[str, Any], theta_rad: float, grid_nm: np.ndarray, cmf: Any, illuminant: Any) -> list[float]:
    """Band reflectance of one class's unpolarised Fresnel reflectance at one incidence angle, straight from its n,k."""
    res = oblique_reflectance(entry["metal"], entry["film"], entry["thickness_nm"], grid_nm, float(theta_rad))["unpolarised"]
    return band_rgb(res, channel_bands(grid_nm, cmf, illuminant))


def fresnel_patch_stage(path: Path, mdl_path: Path, names: list[str], *, tile_m: float, gap_m: float, max_angle_deg: float, dome_intensity: float) -> dict[str, Any]:
    """A flat-patch stage: one tile per smooth class twin and one unit mirror side by side under a uniform dome, each tile long enough to fill the view at the largest angle."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    dome = UsdLux.DomeLight.Define(stage, "/World/Environment/Dome")
    dome.CreateIntensityAttr(float(dome_intensity))
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    length = float(tile_m) / np.cos(np.deg2rad(max_angle_deg))
    rel_mdl = os.path.relpath(mdl_path, path.parent)
    tiles = {}
    order = [*names, "UnitMirror"]
    for i, name in enumerate(order):
        x = (i - 0.5 * (len(order) - 1)) * (tile_m + gap_m)
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Tiles/{name}")
        hx, hy = 0.5 * tile_m, 0.5 * length
        mesh.CreatePointsAttr([Gf.Vec3f(x - hx, -hy, 0.0), Gf.Vec3f(x + hx, -hy, 0.0), Gf.Vec3f(x + hx, hy, 0.0), Gf.Vec3f(x - hx, hy, 0.0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateDoubleSidedAttr(False)
        mesh.GetPrim().CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([name])
        mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(rel_mdl), "mdl")
        shader.SetSourceAssetSubIdentifier(name, "mdl")
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        tiles[name] = {"prim": str(mesh.GetPath()), "center_m": [float(x), 0.0, 0.0], "material": str(mat.GetPath())}
    stage.GetRootLayer().customLayerData = {"jwst:fresnel_check": "coating_mdl_v2", "jwst:mdl": rel_mdl}
    stage.GetRootLayer().Save()
    return {"path": str(path), "tiles": tiles, "tile_length_m": length, "normal": [0.0, 0.0, 1.0], "row_center_m": [0.0, 0.0, 0.0]}


def patch_views(theta_deg: list[float], distance_m: float, span_m: float, model: dict[str, Any]) -> list[dict[str, Any]]:
    """Views from incidence theta in the y-z plane toward the row centre, framed so the tile row spans the image width."""
    views = []
    for t in theta_deg:
        r = np.deg2rad(t)
        pos = [0.0, -distance_m * np.sin(r), distance_m * np.cos(r)]
        # at normal incidence the view's up vector must not be parallel to the optical axis
        up = [0.0, 1.0, 0.0] if t < 1e-6 else [0.0, 0.0, 1.0]
        focal = float(model["horizontal_aperture_mm"]) * distance_m / span_m
        views.append({"name": f"theta_{t:g}", "position": pos, "look_at": [0.0, 0.0, 0.0], "up": up, "focal_length_mm": focal, "horizontal_aperture_mm": float(model["horizontal_aperture_mm"]),
                      "vertical_aperture_mm": float(model["vertical_aperture_mm"]), "tag": f"fresnel check theta {t:g} deg"})
    return views


def patch_measure(root: Path, view: dict[str, Any], tiles: dict[str, Any], roi_px: int) -> dict[str, Any]:
    """HdrColor of each tile around its centre's projection, over the unit mirror's, with the exact incidence angle at the tile centre."""
    import json

    sidecar = json.loads((Path(root) / f"{view['name']}.sidecar.json").read_text(encoding="utf-8"))
    hdr = np.load(Path(root) / sidecar["buffers"]["HdrColor"]["path"]).astype(np.float64)[..., :3]
    ids = np.load(Path(root) / sidecar["buffers"]["instance_id_segmentation"]["path"])
    labels = json.loads((Path(root) / sidecar["labels_json"]).read_text(encoding="utf-8"))["annotators"]["instance_id_segmentation"]["idToLabels"]
    transform = np.asarray(sidecar["camera_params"]["cameraViewTransform"], dtype=np.float64).reshape(4, 4)
    units = float(sidecar["camera_params"]["metersPerSceneUnit"])
    k = sidecar["camera_intrinsics"]
    cam = np.asarray(sidecar["position"], dtype=np.float64) * units
    rows = {}
    for name, tile in tiles.items():
        p = np.asarray(tile["center_m"], dtype=np.float64)
        c = np.r_[p / units, 1.0] @ transform
        u, v = k["cx"] - k["fx"] * c[0] / c[2], k["cy"] + k["fy"] * c[1] / c[2]
        iu, iv = int(np.floor(u)), int(np.floor(v))
        window = (slice(max(iv - roi_px, 0), iv + roi_px + 1), slice(max(iu - roi_px, 0), iu + roi_px + 1))
        wanted = {int(key) for key, prim in labels.items() if str(prim) == tile["prim"]}
        inside = np.isin(ids[window], list(wanted))
        to_cam = cam - p
        theta = float(np.degrees(np.arccos(np.clip(to_cam[2] / np.linalg.norm(to_cam), -1.0, 1.0))))
        rows[name] = {"u": float(u), "v": float(v), "pixels": int(inside.sum()), "window_pixels": int(inside.size), "theta_deg": theta,
                      "hdr_mean": hdr[window][inside].mean(axis=0).tolist() if inside.any() else None, "hdr_std": hdr[window][inside].std(axis=0).tolist() if inside.any() else None}
    return {"view": view["name"], "rows": rows, "denoiser": sidecar.get("denoiser"), "renderer": sidecar.get("renderer"), "total_spp": sidecar.get("total_spp"), "exposure": sidecar.get("exposure", {}).get("readback")}


def title_case(cls: str) -> str:
    """The TitleCase prim name damage_layer uses for a class."""
    return "".join(p.capitalize() for p in cls.split("_"))


def write_override_layer(path: Path, mdl_path: Path, written: dict[str, Any], class_specs: dict[str, dict[str, Any]], compose_over: list[str]) -> dict[str, Any]:
    """Author a layer that adds LooksV2 MDL materials and rebinds each damage class face subset to them, edited over the composition it will sit on so its ancestors stay overs."""
    from pxr import Gf, Sdf, Usd, UsdShade

    path = Path(path)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    session = Sdf.Layer.CreateAnonymous("material_compose")
    session.subLayerPaths = [str(path), *[str(p) for p in compose_over]]
    stage = Usd.Stage.Open(session)
    stage.SetEditTarget(Usd.EditTarget(layer))
    root = Sdf.Path(written["subtree_root"])
    patch = Sdf.Path(written["patch_prim"])
    rel_mdl = os.path.relpath(mdl_path, path.parent)
    bound = {}
    for cls, spec in class_specs.items():
        # intact faces have no subset of their own; they keep the host binding unless the host prim is rebound
        if cls == "intact_coating" or cls not in written["materials"]:
            continue
        name = title_case(cls)
        mat = UsdShade.Material.Define(stage, root.AppendChild("LooksV2").AppendChild(name))
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(rel_mdl), "mdl")
        shader.SetSourceAssetSubIdentifier(spec["mdl_name"], "mdl")
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        preview = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
        preview.CreateIdAttr("UsdPreviewSurface")
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec["curve"][0]))
        preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(spec.get("metallic", 1.0)))
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec["roughness"]))
        mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
        mat.GetPrim().CreateAttribute("damage:layerClass", Sdf.ValueTypeNames.String).Set(cls)
        subset = stage.OverridePrim(patch.AppendChild(f"{name}Faces"))
        UsdShade.MaterialBindingAPI.Apply(subset).Bind(mat)
        bound[cls] = {"material": str(mat.GetPath()), "subset": str(subset.GetPath()), "mdl_name": spec["mdl_name"]}
    layer.customLayerData = {"jwst:override": "coating_mdl_v2", "jwst:mdl": rel_mdl}
    layer.Save()
    return {"path": str(path), "bound": bound}
