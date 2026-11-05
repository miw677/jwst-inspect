"""Normalize a finite solar photosphere's modeled angular emission to retained illuminance."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .layout import package_root


def configure_solar_light_visibility(stage):
    """Keep the finite source camera-invisible to preserve validated distant illumination."""
    from pxr import Sdf, UsdGeom, UsdLux

    prim = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    if not prim or not prim.IsA(UsdLux.SphereLight):
        raise ValueError("solar illumination requires the existing calibrated SphereLight")
    light = UsdLux.SphereLight(prim)
    radius = light.GetRadiusAttr().Get()
    if radius is None or not np.isfinite(radius) or radius <= 0 or light.GetTreatAsPointAttr().Get():
        raise ValueError("solar illumination requires a finite non-point solar radius")
    if UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
        raise ValueError("solar illumination cannot override another solar illumination owner")
    prim.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    return {
        "path": str(prim.GetPath()),
        "visible_in_primary_ray": False,
        "radius_m": float(radius * UsdGeom.GetStageMetersPerUnit(stage)),
        "illumination_owner": "existing calibrated SphereLight",
        "native_appearance_validated": False,
        "surface_detail": "separate visible photosphere remains unvalidated",
        "qualification": "primary-ray visibility caused distance-dependent irradiance failure in matched native tests",
    }


def surface_luminance(illuminance_lux, reference_distance_m, radius_m, limb_coefficient):
    if not np.isfinite([illuminance_lux, reference_distance_m, radius_m, limb_coefficient]).all():
        raise ValueError("solar model parameters must be finite")
    if illuminance_lux <= 0 or reference_distance_m <= radius_m or radius_m <= 0 or not 0 <= limb_coefficient <= 1:
        raise ValueError("invalid finite-photosphere model parameters")
    exitance = illuminance_lux * (reference_distance_m / radius_m) ** 2
    return exitance / (np.pi * (1 - limb_coefficient / 3))


def luminance_at_cosine(center, mu, limb_coefficient):
    return center * (1 - limb_coefficient + limb_coefficient * np.asarray(mu))


def author(
    stage,
    material_path,
    mdl_path,
    illuminance_lux,
    reference_distance_m,
    radius_m,
    color,
    limb_coefficient,
    luminance_weights,
    contrast_path=None,
    contrast_normalization=1.0,
    display_scale=1.0,
):
    from pxr import Gf, Sdf, UsdShade

    center = surface_luminance(illuminance_lux, reference_distance_m, radius_m, limb_coefficient)
    if not np.isfinite(display_scale) or not 0 < display_scale <= 1:
        raise ValueError("photosphere display scale must lie in (0, 1]")
    color = np.asarray(color, dtype=float)
    normalization = float(np.dot(color, luminance_weights))
    if color.shape != (3,) or not np.isfinite(color).all() or np.any(color < 0) or not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("solar color must have finite nonnegative positive photopic luminance")
    if not np.isfinite(contrast_normalization) or contrast_normalization <= 0:
        raise ValueError("solar contrast normalization must be positive and finite")
    color = color / normalization
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(str(mdl_path)), "mdl")
    shader.SetSourceAssetSubIdentifier("SolarPhotosphere", "mdl")
    shader.CreateInput("disk_center_luminance", Sdf.ValueTypeNames.Float).Set(float(center * display_scale))
    shader.CreateInput("limb_coefficient", Sdf.ValueTypeNames.Float).Set(float(limb_coefficient))
    shader.CreateInput("solar_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("use_continuum_contrast", Sdf.ValueTypeNames.Bool).Set(contrast_path is not None)
    if contrast_normalization != 1.0:
        shader.CreateInput("contrast_normalization", Sdf.ValueTypeNames.Float).Set(float(contrast_normalization))
    if contrast_path is not None:
        shader.CreateInput("continuum_contrast_map", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(contrast_path)))
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material, {
        "disk_center_luminance_cd_m2": float(center),
        "display_scale": float(display_scale),
        "rendered_disk_center_luminance_cd_m2": float(center * display_scale),
        "limb_coefficient": float(limb_coefficient),
        "normalized_color": color.tolist(),
        "reference_illuminance_lux": float(illuminance_lux),
        "reference_distance_m": float(reference_distance_m),
        "radius_m": float(radius_m),
        "angular_model": "linear limb darkening; grey Eddington approximation when coefficient is 3/5",
        "continuum_contrast_map": str(contrast_path) if contrast_path is not None else None,
        "contrast_normalization": float(contrast_normalization),
        "spatial_model": "time-separated narrowband continuum reference, not broadband or simulation-date activity"
        if contrast_path is not None
        else "uniform photosphere; no observed surface structure",
    }


def contrast_statistics(values, row_chunk=None):
    """Integrate equal-angle source texels with exact spherical strip weights."""
    rows = knob("OBS_SOLAR_APPEARANCE_ROW_CHUNK", 64) if row_chunk is None else row_chunk
    if values.ndim != 2 or min(values.shape) < 2 or type(rows) is not int or rows <= 0:
        raise ValueError("solar contrast must be a two-dimensional grid with positive row chunks")
    height, width = values.shape
    edges = np.linspace(np.pi / 2, -np.pi / 2, height + 1)
    weights = np.sin(edges[:-1]) - np.sin(edges[1:])
    total = 0.0
    covered = 0.0
    count = 0
    for start in range(0, height, rows):
        block = np.asarray(values[start : start + rows], dtype=np.float64)
        valid = np.isfinite(block)
        if np.isinf(block).any() or np.any(block[valid] <= 0):
            raise ValueError("solar contrast contains nonpositive or infinite source values")
        w = weights[start : start + len(block), None]
        total += float(np.sum(np.where(valid, block, 1.0) * w))
        covered += float(np.sum(valid * w))
        count += int(valid.sum())
    return {
        "sphere_area_mean": total / (2 * width),
        "covered_area_fraction": covered / (2 * width),
        "covered_pixels": count,
        "shape": list(values.shape),
        "missing_value_for_rendering": 1.0,
        "normalization": "exact latitude-strip area weights; neutral unseen texels included, no extra features or radiance-scale reduction",
    }


def reference_irradiance(model, observer_body_m, values, row_chunk=None):
    """Integrate the retained contrast over the visible spherical surface in SI units."""
    observer = np.asarray(observer_body_m, dtype=np.float64)
    radius = float(model["radius_m"])
    distance = float(np.linalg.norm(observer))
    if observer.shape != (3,) or not np.isfinite(observer).all() or distance <= radius:
        raise ValueError("solar irradiance observer must lie outside the finite source")
    rows = knob("OBS_SOLAR_APPEARANCE_ROW_CHUNK", 64) if row_chunk is None else row_chunk
    if type(rows) is not int or rows <= 0 or values.ndim != 2:
        raise ValueError("invalid solar quadrature grid or chunk")
    height, width = values.shape
    longitude = (np.arange(width) + 0.5) * 2 * np.pi / width
    edges = np.linspace(np.pi / 2, -np.pi / 2, height + 1)
    strip = np.sin(edges[:-1]) - np.sin(edges[1:])
    total = 0.0
    for start in range(0, height, rows):
        block = np.asarray(values[start : start + rows], dtype=np.float64)
        valid = np.isfinite(block)
        if np.isinf(block).any() or np.any(block[valid] <= 0):
            raise ValueError("invalid source contrast in irradiance reference")
        latitude = np.pi / 2 - (np.arange(start, start + len(block)) + 0.5) * np.pi / height
        nx = np.cos(latitude[:, None]) * np.cos(longitude)
        ny = np.cos(latitude[:, None]) * np.sin(longitude)
        nz = np.broadcast_to(np.sin(latitude[:, None]), nx.shape)
        projected = nx * observer[0] + ny * observer[1] + nz * observer[2]
        separation = np.sqrt(distance**2 + radius**2 - 2 * radius * projected)
        emission = (projected - radius) / separation
        reception = (distance**2 - radius * projected) / (distance * separation)
        angular = luminance_at_cosine(model["disk_center_luminance_cd_m2"], np.maximum(emission, 0.0), model["limb_coefficient"])
        contrast = np.where(valid, block, 1.0) / model.get("contrast_normalization", 1.0)
        total += float(np.sum(angular * contrast * np.maximum(emission, 0.0) * reception / separation**2 * strip[start : start + len(block), None]))
    return total * radius**2 * 2 * np.pi / width


def _checked_json(path, digest=None):
    path = Path(path)
    if digest is not None and sha256(path) != digest:
        raise ValueError(f"solar source changed: {path}")
    return json.loads(path.read_text())


def prepare_appearance(attempt, stage_path, output_directory):
    """Prepare a source-qualified candidate layer without changing its scene or any renderer."""
    from pxr import Sdf, Usd, UsdGeom

    from .colorimetry import Colorimetry

    attempt = Path(attempt).resolve()
    stage_path = Path(stage_path).resolve()
    output = Path(output_directory).resolve()
    study = package_root()
    if not output.is_relative_to(attempt / "outputs") or output.exists():
        raise ValueError("solar appearance requires a new private attempt output directory")
    index = _checked_json(attempt / "outputs/solar/surface/latest.json")
    surface_path = Path(index["directory"]) / "manifest.json"
    surface = _checked_json(surface_path, index["manifest_sha256"])
    if surface["status"] != "complete":
        raise ValueError("solar surface is incomplete")
    source_path = Path(surface["source_manifest"])
    source = _checked_json(source_path, surface["identity"]["manifest_sha256"])
    if source["status"] != "complete":
        raise ValueError("solar observations are incomplete")
    records = [row for row in source["records"] if row["accepted"]]
    if not records:
        raise ValueError("solar observations contain no accepted records")
    print(f"Solar candidate verification start stage={stage_path} surface={surface_path} observations={len(records)}", flush=True)
    for row in records:
        if sha256(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError("original HMI observation checksum changed")
    for artifact in surface["artifacts"]:
        if sha256(surface_path.parent / artifact["path"]) != artifact["sha256"]:
            raise ValueError(f"solar surface artifact changed: {artifact['path']}")
    photo_index = _checked_json(attempt / "outputs/solar/photometry/latest.json")
    photometry = _checked_json(photo_index["path"], photo_index["sha256"])
    if photometry["status"] != "passed" or sha256(photometry["source"]["path"]) != photometry["source"]["sha256"]:
        raise ValueError("solar photometry or original spectrum is invalid")
    stage = Usd.Stage.Open(str(stage_path))
    light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    if stage.GetCompositionErrors() or not light or not stage.GetPrimAtPath("/World/Bodies/Sun/Surface"):
        raise ValueError("solar source scene lacks a valid finite emitter and visible surface")
    units = UsdGeom.GetStageMetersPerUnit(stage)
    radius = float(light.GetAttribute("inputs:radius").Get()) * units
    reference = float(light.GetAttribute("photometric:illuminance:distance").Get())
    illum = float(light.GetAttribute("photometric:illuminance").Get())
    weights = Colorimetry(attempt).rgb_to_xyz[1]
    if not np.isclose(illum, photometry["xyz_lux"][1], rtol=np.finfo(np.float32).eps, atol=0):
        raise ValueError("scene finite light does not match retained HSRS photometry")
    data = np.load(surface_path.parent / "contrast.npy", mmap_mode="r")
    statistics = contrast_statistics(data)
    if statistics["covered_pixels"] != surface["covered_pixels"] or statistics["shape"] != surface["shape"]:
        raise ValueError("solar surface shape or coverage differs from retained provenance")
    texture = surface_path.parent / "continuum_contrast.exr"
    mdl = study / "assets/materials/observatory/SolarPhotosphere.mdl"
    output.mkdir(parents=True)
    shutil.copyfile(mdl, output / mdl.name)
    layer = Usd.Stage.CreateNew(str(output / "photosphere_candidate.usda"))
    material_path = "/World/Looks/SolarObservedCandidate"
    material, model = author(
        layer,
        material_path,
        output / mdl.name,
        photometry["xyz_lux"][1],
        reference,
        radius,
        photometry["luminance_normalized_rec709"],
        3 / 5,
        weights,
        texture,
        statistics["sphere_area_mean"],
    )
    layer.OverridePrim("/World/Bodies/Sun/Surface").CreateRelationship("material:binding").SetTargets([material.GetPath()])
    layer.OverridePrim("/World/Bodies/Sun/Surface").CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("inherited")
    layer.OverridePrim("/World/Bodies/Sun/SolarRadiance").CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("invisible")
    inputs = [
        {"path": str(path), "sha256": sha256(path)}
        for path in (stage_path, surface_path, source_path, Path(photo_index["path"]), mdl, Path(__file__), study / "config/observatory/solar_sources.json")
    ]
    identity = hashlib.sha256(json.dumps({"inputs": inputs, "model": model, "statistics": statistics}, sort_keys=True).encode()).hexdigest()
    dates = [row["metadata"]["DATE-OBS"] for row in records]
    provenance = {
        "schema": "observatory-solar-appearance-v1",
        "identity": identity,
        "created_utc": utc(),
        "status": "candidate",
        "production_eligible": False,
        "mode": "HMI visible-continuum reference proxy",
        "band": "HMI continuum near Fe I 6173 Angstrom",
        "source_observation_start_utc": min(dates),
        "source_observation_end_utc": max(dates),
        "source_index": str(surface_path.parent / "source_index.npy"),
        "observation_index": str(surface_path.parent / "observation_index.csv"),
        "source_surface_manifest": str(surface_path),
        "source_surface_manifest_sha256": sha256(surface_path),
        "surface_statistics": statistics,
        "inputs": inputs,
        "base_stage": str(stage_path),
        "base_stage_sha256": sha256(stage_path),
        "meters_per_unit": units,
        "material_path": material_path,
        "model": model,
        "luminance_weights": weights.tolist(),
        "illumination_owner": "emissive photosphere only while candidate layer is active; original finite SphereLight visibility restored when removed",
        "rotation": "inherits authoritative IAU_SUN body transform; no texture scrolling or separate animation",
        "spatial_interpretation": "area-normalized HMI relative continuum shapes applied to HSRS reference radiance as an educational proxy; not observed broadband activity or a simulation-date measurement",
        "missing_coverage": "neutral contrast before area normalization; original NaN/source-index masks and source dates retained",
        "gates": {
            "native_material_compile": "not_run",
            "textured_surface_radiance": "not_run",
            "independent_textured_irradiance": "not_run",
            "realtime_full_radiance": "known_unresolved",
        },
    }
    layer.GetRootLayer().customLayerData = {
        "solarAppearanceIdentity": identity,
        "solarObservationMode": provenance["mode"],
        "sourceObservationStartUtc": min(dates),
        "sourceObservationEndUtc": max(dates),
        "productionEligible": False,
    }
    layer.GetRootLayer().Save()
    provenance["files"] = [{"path": str(path), "sha256": sha256(path)} for path in (output / mdl.name, output / "photosphere_candidate.usda")]
    provenance["layer"] = str(output / "photosphere_candidate.usda")
    atomic_json(output / "manifest.json", provenance)
    print(
        f"Solar candidate ready identity={identity} coverage={statistics['covered_area_fraction']} normalization={statistics['sphere_area_mean']} manifest={output / 'manifest.json'}",
        flush=True,
    )
    return output / "manifest.json"


def bind_photosphere(stage, attempt, light_path="/World/Bodies/Sun/SolarRadiance", surface_path="/World/Bodies/Sun/Surface"):
    """Bind the HMI-textured emissive photosphere to the Sun disc as a camera-only surface: the disc shows the observed continuum at the luminance the scene's finite light implies, while that light stays the sole illuminant (D-294)."""
    from pxr import Sdf, UsdGeom, UsdShade

    from .colorimetry import Colorimetry

    attempt = Path(attempt).resolve()
    index_path = attempt / "outputs/solar/surface/latest.json"
    if not index_path.is_file():
        # a retained complete surface without its index would silently leave the uniform placeholder on the Sun (D-apmc5-834)
        retained = [m for m in sorted((attempt / "outputs/solar/surface").glob("*/manifest.json")) if json.loads(m.read_text()).get("status") == "complete"]
        if retained:
            raise ValueError(f"a complete solar surface is retained at {retained[-1].parent} but {index_path} is absent; rerun src/observatory/cli/data/prepare_solar_surface.py --attempt {attempt} <its observation manifest> to rewrite the index from its verified cache")
        return None
    index = _checked_json(index_path)
    surface_manifest_path = Path(index["directory"]) / "manifest.json"
    surface = _checked_json(surface_manifest_path, index["manifest_sha256"])
    if surface["status"] != "complete":
        raise ValueError("solar surface is incomplete; prepare_solar_surface must finish before the photosphere is bound")
    texture = surface_manifest_path.parent / "continuum_contrast.exr"
    artifact = next(row for row in surface["artifacts"] if row["path"] == "continuum_contrast.exr")
    if sha256(texture) != artifact["sha256"]:
        raise ValueError("solar continuum texture changed since its manifest was written")
    light = stage.GetPrimAtPath(light_path)
    disc = stage.GetPrimAtPath(surface_path)
    if not light or not disc:
        raise ValueError("the Sun needs its finite light and its surface before the photosphere is bound")
    units = UsdGeom.GetStageMetersPerUnit(stage)
    radius_m = float(light.GetAttribute("inputs:radius").Get()) * units
    reference_m = float(light.GetAttribute("photometric:illuminance:distance").Get())
    illuminance = float(light.GetAttribute("photometric:illuminance").Get())
    color = np.asarray(light.GetAttribute("inputs:color").Get(), dtype=float)
    weights = Colorimetry(attempt).rgb_to_xyz[1]
    statistics = contrast_statistics(np.load(surface_manifest_path.parent / "contrast.npy", mmap_mode="r"))
    if statistics["covered_pixels"] != surface["covered_pixels"] or statistics["shape"] != surface["shape"]:
        raise ValueError("solar surface shape or coverage differs from retained provenance")
    source = package_root() / "assets/materials/observatory/SolarPhotosphere.mdl"
    # the stage binds the attempt's own content-addressed copy, so a published scene resolves the module inside its package, not in the checkout that built it
    mdl = attempt / "outputs/solar/photosphere" / sha256(source)[:16] / source.name
    if not mdl.is_file():
        mdl.parent.mkdir(parents=True, exist_ok=True)
        staged = mdl.with_name(mdl.name + ".tmp")
        shutil.copyfile(source, staged)
        staged.replace(mdl)
    if sha256(mdl) != sha256(source):
        raise ValueError(f"retained photosphere module {mdl} differs from its source {source}")
    limb = knob("OBS_SOLAR_LIMB_COEFFICIENT", 0.6)
    # the renderer clamps emissive surfaces per channel near 6e8 cd/m2 even on fp32 targets (session 260199c3 probes, D-294); the disc emits at this fraction of its luminance so the limb law and the continuum contrast stay representable, and the finite light keeps the physical energy
    display_scale = knob("OBS_PHOTOSPHERE_DISPLAY_SCALE", 0.125)
    material, model = author(
        stage, "/World/Looks/SolarPhotosphere", mdl, illuminance, reference_m, radius_m, color, limb, weights, texture, statistics["sphere_area_mean"], display_scale
    )
    UsdShade.MaterialBindingAPI.Apply(disc).Bind(material)
    # camera rays see the emissive disc; shadow, reflection and diffuse rays do not, so the disc adds no light to the scene and the finite light is not doubled
    UsdGeom.PrimvarsAPI(disc).CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    disc.CreateAttribute("observatory:photosphere", Sdf.ValueTypeNames.String).Set("HMI continuum reference mosaic; emission camera-only; illuminant is SolarRadiance")
    disc.CreateAttribute("observatory:photosphereDisplayScale", Sdf.ValueTypeNames.Float).Set(float(display_scale))
    disc.CreateAttribute("observatory:photosphereSurfaceManifest", Sdf.ValueTypeNames.String).Set(str(surface_manifest_path))
    disc.CreateAttribute("observatory:photosphereSurfaceSha256", Sdf.ValueTypeNames.String).Set(index["manifest_sha256"])
    record = {
        "material": str(material.GetPath()),
        "mdl": str(mdl),
        "mdl_sha256": sha256(mdl),
        "texture": str(texture),
        "texture_sha256": artifact["sha256"],
        "surface_manifest": str(surface_manifest_path),
        "surface_manifest_sha256": index["manifest_sha256"],
        "covered_area_fraction": statistics["covered_area_fraction"],
        "contrast_normalization": statistics["sphere_area_mean"],
        "model": model,
        "energy_ownership": "SolarRadiance remains the illuminant; the disc emission is invisible to secondary rays",
        "display_scale": float(display_scale),
        "display_scale_reason": "RTX clamps emissive surface radiance per channel (near 2e7 cd/m2 on fp16 targets, near 6e8 cd/m2 on fp32 targets, measured on session 260199c3); the disc is emitted at this fraction of its luminance so texture and limb law survive, and the finite light carries the physical energy",
        "renderer_limits": "RealTimePathTracing renders the EDF directional factor as diffuse emission (no limb darkening); PathTracing shows the limb law (limb over centre 0.79 measured at one eighth luminance)",
        "coverage": "unseen texels carry neutral contrast under the same limb law; source dates per texel in the surface observation index",
        "band": "HMI continuum near Fe I 6173 Angstrom; a reference appearance, not simulation-date activity",
    }
    print(f"Solar photosphere bound material={record['material']} texture={texture} coverage={statistics['covered_area_fraction']:.4f} disk_center_cd_m2={model['disk_center_luminance_cd_m2']:.4g}", flush=True)
    return record


def load_appearance(path):
    """Verify a prepared material outside the Kit thread before authoring or calibration."""
    result = _checked_json(path)
    if result.get("schema") != "observatory-solar-appearance-v1" or result.get("status") != "candidate":
        raise ValueError("unsupported solar appearance candidate")
    for row in result["files"] + result["inputs"]:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"solar candidate dependency changed: {row['path']}")
    surface = _checked_json(result["source_surface_manifest"], result["source_surface_manifest_sha256"])
    for row in surface["artifacts"]:
        if sha256(Path(result["source_surface_manifest"]).parent / row["path"]) != row["sha256"]:
            raise ValueError("solar surface dependency changed")
    result["manifest_path"] = str(Path(path).resolve())
    result["manifest_sha256"] = sha256(path)
    return result


def author_appearance(stage, path, candidate, limb_coefficient=None):
    model = candidate["model"]
    coefficient = model["limb_coefficient"] if limb_coefficient is None else limb_coefficient
    mdl = next(row["path"] for row in candidate["files"] if row["path"].endswith(".mdl"))
    material, result = author(
        stage,
        path,
        mdl,
        model["reference_illuminance_lux"],
        model["reference_distance_m"],
        model["radius_m"],
        model["normalized_color"],
        coefficient,
        candidate["luminance_weights"],
        model["continuum_contrast_map"],
        model["contrast_normalization"],
    )
    result["appearance_identity"] = candidate["identity"]
    result["appearance_manifest_sha256"] = candidate["manifest_sha256"]
    result["observation_mode"] = candidate["mode"]
    return material, result


def matched_appearance_gate(candidate_path, surface_directory, irradiance_directories):
    """Require source-matched surface and irradiance evidence for each renderer."""
    candidate = load_appearance(candidate_path)
    captures = {"surface": [], "irradiance": []}
    evidence = []
    for kind, directory in [("surface", Path(surface_directory))] + [("irradiance", Path(path)) for path in irradiance_directories]:
        manifest_path = directory / "manifest.json"
        analysis_path = directory / ("texture_analysis.json" if kind == "surface" else "analysis.json")
        manifest = _checked_json(manifest_path)
        analysis = _checked_json(analysis_path)
        if manifest.get("status") != "captures complete" or analysis.get("manifest_sha256") != sha256(manifest_path):
            raise ValueError("solar acceptance evidence is incomplete or refers to changed captures")
        if (directory / "failure.json").exists() or (directory / "interruption.json").exists():
            raise ValueError("solar acceptance evidence contains a failure or interruption")
        if analysis.get("status") != "passed" or not analysis.get("cases") or not all(row.get("passed") for row in analysis["cases"]):
            raise ValueError(f"{kind} solar calibration gate failed: {analysis_path}")
        if len(analysis["cases"]) != len(manifest["captures"]):
            raise ValueError("solar calibration did not evaluate every capture")
        for row in manifest["captures"]:
            model = row["model"]
            if model.get("appearance_identity") != candidate["identity"] or model.get("appearance_manifest_sha256") != candidate["manifest_sha256"]:
                raise ValueError("surface and irradiance evidence have different candidate identities")
            for key in (
                "disk_center_luminance_cd_m2",
                "radius_m",
                "reference_distance_m",
                "reference_illuminance_lux",
                "limb_coefficient",
                "contrast_normalization",
                "continuum_contrast_map",
            ):
                if model.get(key) != candidate["model"][key]:
                    raise ValueError(f"solar evidence altered source model: {key}")
            if row.get("diagnostic_radiance_scale") != 1.0 or sha256(row["path"]) != row["sha256"]:
                raise ValueError("solar evidence requires unchanged full-radiance native captures")
            mdl = next(item for item in candidate["files"] if item["path"].endswith(".mdl"))
            if row.get("mdl_sha256", manifest.get("mdl_sha256")) != mdl["sha256"] or row.get("standard_emission_inputs"):
                raise ValueError("solar evidence compiled another material or substituted its inputs")
            if kind == "irradiance" and row.get("irradiance_reference", {}).get("appearance_identity") != candidate["identity"]:
                raise ValueError("textured solar irradiance lacks an independent source-matched reference")
            renderer = row.get("renderer", row["renderer_settings"].get("/rtx/rendermode"))
            captures[kind].append((renderer, row))
        evidence.extend({"path": str(path), "sha256": sha256(path)} for path in (manifest_path, analysis_path))
    verdicts = {}
    for renderer in ("PathTracing", "RealTimePathTracing"):
        surfaces = [row for mode, row in captures["surface"] if mode == renderer]
        flux = [row for mode, row in captures["irradiance"] if mode == renderer]
        directions = {
            tuple(np.round(np.asarray(row["camera_to_sun_m"]) / np.linalg.norm(row["camera_to_sun_m"]), decimals=knob("OBS_SOLAR_GATE_DIRECTION_DECIMALS", 8)))
            for row in surfaces
        }
        distances = [row["distance_m"] for row in flux]
        reference = candidate["model"]["reference_distance_m"]
        verdicts[renderer] = {
            "surface_directions": len(directions),
            "irradiance_distances_m": distances,
            "passed": len(directions) >= knob("OBS_SOLAR_GATE_MIN_DIRECTIONS", 3)
            and bool(distances)
            and min(distances) < reference
            and max(distances) > reference
            and any(np.isclose(value, reference, rtol=np.finfo(np.float32).eps, atol=0) for value in distances),
        }
    return {
        "schema": "observatory-solar-appearance-gate-v1",
        "status": "passed" if all(row["passed"] for row in verdicts.values()) else "incomplete",
        "appearance_identity": candidate["identity"],
        "appearance_manifest_sha256": candidate["manifest_sha256"],
        "renderers": verdicts,
        "evidence": evidence,
        "scope": "matched native radiance and irradiance only; HMI contrast remains a dated narrowband proxy, never simulation-date broadband truth",
    }


class SolarAppearanceMode:
    """Attach one verified appearance layer while retaining the original illumination owner."""

    def __init__(self, stage, candidate):
        self.stage = stage
        self.candidate = candidate
        self.active = False

    def activate(self):
        from pxr import Sdf, UsdGeom, UsdShade

        if self.active:
            return self.state()
        if Path(self.stage.GetRootLayer().realPath) != Path(self.candidate["base_stage"]):
            raise ValueError("solar candidate belongs to a different base scene")
        light = self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
        surface = self.stage.GetPrimAtPath("/World/Bodies/Sun/Surface")
        if not light or not surface or UsdGeom.Imageable(light).ComputeVisibility() == "invisible":
            raise ValueError("candidate requires the original visible finite solar illuminator")
        session = self.stage.GetSessionLayer()
        identifier = self.candidate["layer"]
        if identifier in session.subLayerPaths:
            raise ValueError("solar candidate layer is already controlled elsewhere")
        with Sdf.ChangeBlock():
            session.subLayerPaths.insert(0, identifier)
        try:
            bound = UsdShade.MaterialBindingAPI(surface).ComputeBoundMaterial()[0]
            if (
                str(bound.GetPath()) != self.candidate["material_path"]
                or UsdGeom.Imageable(light).ComputeVisibility() != "invisible"
                or UsdGeom.Imageable(surface).ComputeVisibility() == "invisible"
            ):
                raise RuntimeError("stronger scene opinions prevent single-emitter candidate ownership")
        except Exception:
            session.subLayerPaths.remove(identifier)
            raise
        self.active = True
        return self.state()

    def restore(self):
        if self.active:
            layers = self.stage.GetSessionLayer().subLayerPaths
            identifier = self.candidate["layer"]
            if identifier not in layers:
                raise RuntimeError("solar appearance ownership was changed externally")
            layers.remove(identifier)
            self.active = False
        return self.state()

    def state(self):
        return {
            "active": self.active,
            "mode": self.candidate["mode"] if self.active else "original scene material and calibrated sphere light",
            "identity": self.candidate["identity"],
            "production_eligible": False,
            "observation_start_utc": self.candidate["source_observation_start_utc"],
            "observation_end_utc": self.candidate["source_observation_end_utc"],
            "gates": dict(self.candidate["gates"]),
        }


class SolarCameraAppearanceProbe:
    """Author a reversible capability hypothesis without declaring renderer ray isolation."""

    def __init__(self, stage, candidate, opinions, material_path):
        from pxr import Usd, UsdGeom, UsdLux

        self.stage = stage
        self.candidate = candidate
        self.opinions = opinions
        self.material_path = material_path
        self.enabled = False
        self.authored = False
        self.surface = stage.GetPrimAtPath("/World/Bodies/Sun/Surface")
        self.light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
        self.target = Usd.EditTarget(stage.GetSessionLayer())
        if not self.surface or not self.surface.IsA(UsdGeom.Mesh) or not self.light or not self.light.IsA(UsdLux.SphereLight):
            raise ValueError("solar camera probe requires the retained Surface mesh and finite SphereLight")
        if Path(stage.GetRootLayer().realPath) != Path(candidate["base_stage"]) or UsdGeom.GetStageMetersPerUnit(stage) != candidate["meters_per_unit"]:
            raise ValueError("solar camera probe source stage or units differ")
        radius = float(UsdLux.SphereLight(self.light).GetRadiusAttr().Get()) * candidate["meters_per_unit"]
        model = candidate["model"]
        values = [
            (radius, model["radius_m"]),
            (self.light.GetAttribute("photometric:illuminance").Get(), model["reference_illuminance_lux"]),
            (self.light.GetAttribute("photometric:illuminance:distance").Get(), model["reference_distance_m"]),
        ]
        if UsdLux.SphereLight(self.light).GetTreatAsPointAttr().Get() or any(
            a is None or not np.isfinite(a) or not np.isclose(a, b, rtol=np.finfo(np.float32).eps, atol=0) for a, b in values
        ):
            raise ValueError("solar camera probe cannot alter retained radius or source photometry")
        if self.light.GetAttribute("visibleInPrimaryRay").Get() is not False or UsdGeom.Imageable(self.light).ComputeVisibility() == "invisible":
            raise ValueError("solar camera probe requires the active primary-invisible calibrated source")
        if stage.GetPrimAtPath(material_path):
            raise ValueError("solar camera probe material path is already owned")
        points = np.asarray(UsdGeom.Mesh(self.surface).GetPointsAttr().Get(), dtype=float) * candidate["meters_per_unit"]
        lengths = np.linalg.norm(points, axis=-1) if points.ndim == 2 else np.array([])
        if (
            not lengths.size
            or not np.isfinite(lengths).all()
            or not np.allclose(lengths, model["radius_m"], rtol=knob("OBS_SOLAR_PROBE_RADIUS_ROUNDOFF_ULPS", 8.0) * np.finfo(np.float32).eps, atol=0)
        ):
            raise ValueError("solar camera probe Surface does not preserve the source spherical radius")
        self.light_before = self.light_contract()
        self.geometry_before = self.geometry_contract()

    def light_contract(self):
        return {
            "attributes": {
                attr.GetName(): {"type": str(attr.GetTypeName()), "value": repr(attr.Get()), "samples": [(t, repr(attr.Get(t))) for t in attr.GetTimeSamples()]}
                for attr in self.light.GetAttributes()
            },
            "relationships": {rel.GetName(): list(map(str, rel.GetTargets())) for rel in self.light.GetRelationships()},
        }

    def geometry_contract(self):
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh(self.surface)
        return {
            attr.GetName(): hashlib.sha256(repr((str(attr.GetTypeName()), attr.Get(), [(t, attr.Get(t)) for t in attr.GetTimeSamples()])).encode()).hexdigest()
            for attr in (
                mesh.GetPointsAttr(),
                mesh.GetNormalsAttr(),
                mesh.GetFaceVertexCountsAttr(),
                mesh.GetFaceVertexIndicesAttr(),
                mesh.GetExtentAttr(),
                mesh.GetSubdivisionSchemeAttr(),
            )
        }

    def author(self):
        from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

        if self.authored:
            raise RuntimeError("solar camera probe has already authored its owned opinions")
        self.opinions.retain_namespace(self.surface, "collection:lightLink:", self.target)
        for name in ("visibility", "material:binding", "primvars:invisibleToSecondaryRays"):
            self.opinions.retain(self.surface.GetPath().AppendProperty(name), self.target)
        missing = Sdf.Path(self.material_path)
        while missing.GetParentPath() != Sdf.Path.absoluteRootPath and not self.stage.GetPrimAtPath(missing.GetParentPath()):
            missing = missing.GetParentPath()
        self.opinions.retain(missing, self.target, prim=True)
        layer = self.target.GetLayer()
        surface_path = self.surface.GetPath()
        mapped = self.target.MapToSpecPath(surface_path)
        existing = layer.GetPrimAtPath(mapped)
        prepared = Usd.Stage.CreateInMemory()
        surface = prepared.OverridePrim(surface_path)
        temporary = prepared.GetRootLayer()
        prepared_spec = temporary.GetPrimAtPath(surface_path)
        if existing and existing.HasInfo("apiSchemas"):
            prepared_spec.SetInfo("apiSchemas", existing.GetInfo("apiSchemas"))
        material, self.model = author_appearance(prepared, self.material_path, self.candidate)
        UsdShade.MaterialBindingAPI.Apply(surface).Bind(material)
        UsdLux.MeshLightAPI.Apply(surface)
        link = UsdLux.LightAPI(surface).GetLightLinkCollectionAPI()
        link.CreateIncludeRootAttr(False)
        link.CreateIncludesRel().SetTargets([])
        link.CreateExcludesRel().SetTargets([])
        UsdGeom.PrimvarsAPI(surface).CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
        surface.CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set(UsdGeom.Tokens.invisible)
        properties = [(prop.path, self.target.MapToSpecPath(prop.path)) for prop in prepared_spec.properties]
        material_path = Sdf.Path(self.material_path)
        mapped_material = self.target.MapToSpecPath(material_path)
        apis = prepared_spec.GetInfo("apiSchemas")
        # Publish complete light opinions through Sdf only; downstream USD reads wait until the block exits.
        with Sdf.ChangeBlock():
            spec = Sdf.CreatePrimInLayer(layer, mapped)
            self.opinions.retain_metadata(spec, "apiSchemas")
            Sdf.CreatePrimInLayer(layer, mapped_material.GetParentPath())
            if not Sdf.CopySpec(temporary, material_path, layer, mapped_material):
                raise RuntimeError("solar probe material publication failed")
            for source, target in properties:
                if not Sdf.CopySpec(temporary, source, layer, target):
                    raise RuntimeError(f"solar probe opinion publication failed: {target}")
            spec.SetInfo("apiSchemas", apis)
        self.authored = True
        return self.verify()

    def set_enabled(self, value):
        from pxr import Sdf, UsdGeom

        if not self.authored or type(value) is not bool:
            raise ValueError("solar camera probe requires authored opinions and an explicit boolean state")
        self.opinions.override_attribute(
            self.surface, "visibility", Sdf.ValueTypeNames.Token, str(UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible)
        )
        self.enabled = value
        return self.verify()

    def verify(self, full=True):
        from pxr import UsdGeom, UsdLux, UsdShade

        expected = "inherited" if self.enabled else "invisible"
        link = UsdLux.LightAPI(self.surface).GetLightLinkCollectionAPI()
        query = link.ComputeMembershipQuery()
        receivers = [str(prim.GetPath()) for prim in self.stage.Traverse() if prim.IsA(UsdGeom.Gprim)] if full else []
        included = [path for path in receivers if query.IsPathIncluded(path)]
        if self.light_contract() != self.light_before or (full and self.geometry_contract() != self.geometry_before):
            raise RuntimeError("solar camera probe changed source illumination or physical mesh geometry")
        if UsdGeom.Imageable(self.light).ComputeVisibility() == "invisible" or UsdGeom.Imageable(self.surface).ComputeVisibility() != expected:
            raise RuntimeError("solar camera probe visibility or source ownership changed")
        if (
            not self.surface.HasAPI(UsdLux.MeshLightAPI)
            or link.GetIncludeRootAttr().Get() is not False
            or link.GetIncludesRel().GetTargets()
            or link.GetExcludesRel().GetTargets()
            or included
        ):
            raise RuntimeError("solar camera probe receiver collection is no longer empty")
        if (
            self.surface.GetAttribute("primvars:invisibleToSecondaryRays").Get() is not True
            or str(UsdShade.MaterialBindingAPI(self.surface).ComputeBoundMaterial()[0].GetPath()) != self.material_path
        ):
            raise RuntimeError("solar camera probe material or secondary-ray opinion changed")
        return {
            "enabled": self.enabled,
            "surface_path": str(self.surface.GetPath()),
            "material_path": self.material_path,
            "appearance_identity": self.candidate["identity"],
            "appearance_manifest_sha256": self.candidate["manifest_sha256"],
            "model": self.model,
            "target_layer": self.target.GetLayer().identifier,
            "light_link_include_root": False,
            "light_link_includes": [],
            "light_link_excludes": [],
            "checked_receivers": len(receivers),
            "invisible_to_secondary_rays": True,
            "calibrated_light_unchanged": True,
            "geometry_unchanged": True,
            "production_eligible": False,
            "renderer_isolation_proven": False,
            "qualification": "API-backed hypothesis only; native energy, occlusion and appearance gates remain mandatory",
        }


def camera_probe_fixture(kind, center, distance, half_width):
    """Return explicit diagnostic receiver geometry in physical coordinates."""
    center = np.asarray(center, dtype=float)
    w = float(half_width)
    if (
        kind not in ("diffuse", "specular", "indirect", "occluded")
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite([distance, w]).all()
        or min(distance, w) <= 0
    ):
        raise ValueError("invalid solar camera probe fixture")
    camera_ratio = knob("OBS_SOLAR_PROBE_CAMERA_PATCH_RADII", 3.0)
    blocker_offset = knob("OBS_SOLAR_PROBE_BLOCKER_OFFSET_RADII", 2.0)
    bounce_offset = np.array([knob("OBS_SOLAR_PROBE_BOUNCE_X_RADII", 6.0), knob("OBS_SOLAR_PROBE_BOUNCE_Y_RADII", 4.0), 0.0])
    location = center + np.array([0.0, -distance, 0.0])
    normal = np.array([1.0, 0.0, 0.0]) if kind == "indirect" else np.array([0.0, 1.0, 0.0])
    camera = location + w * (
        np.array([camera_ratio, 0.0, 0.0])
        if kind == "indirect"
        else np.array([camera_ratio, 1.0, 0.0])
        if kind == "occluded"
        else np.array([0.0, camera_ratio, 0.0])
    )
    patches = [
        {
            "role": "receiver",
            "center_m": location.tolist(),
            "normal": normal.tolist(),
            "half_width_m": w,
            "material": "specular" if kind == "specular" else "diffuse",
        }
    ]
    if kind == "occluded":
        patches.append(
            {
                "role": "blocker",
                "center_m": (location + [0.0, blocker_offset * w, 0.0]).tolist(),
                "normal": [0.0, 1.0, 0.0],
                "half_width_m": knob("OBS_SOLAR_PROBE_OCCLUDER_PATCH_RADII", 4.0) * w,
                "material": "black",
            }
        )
    if kind == "indirect":
        bounce = location + w * bounce_offset
        sunward = center - bounce
        sunward /= np.linalg.norm(sunward)
        towards_receiver = location - bounce
        towards_receiver /= np.linalg.norm(towards_receiver)
        bounce_normal = sunward + towards_receiver
        bounce_normal /= np.linalg.norm(bounce_normal)
        patches.extend(
            [
                {
                    "role": "blocker",
                    "center_m": (location + [0.0, blocker_offset * w, 0.0]).tolist(),
                    "normal": [0.0, 1.0, 0.0],
                    "half_width_m": knob("OBS_SOLAR_PROBE_INDIRECT_BLOCKER_RADII", 2.0) * w,
                    "material": "black",
                },
                {
                    "role": "bounce",
                    "center_m": bounce.tolist(),
                    "normal": bounce_normal.tolist(),
                    "half_width_m": knob("OBS_SOLAR_PROBE_BOUNCE_PATCH_RADII", 2.0) * w,
                    "material": "diffuse",
                },
            ]
        )
    if any(not np.isfinite(np.asarray(patch["normal"])).all() or not np.isfinite(patch["half_width_m"]) or patch["half_width_m"] <= 0 for patch in patches):
        raise ValueError("invalid solar probe fixture dimensions")
    return {
        "kind": kind,
        "distance_m": distance,
        "patches": patches,
        "eye_m": camera.tolist(),
        "target_m": location.tolist(),
        "qualification": "isolated diagnostic geometry; indirect fixture includes an occluding baffle and diffuse bounce patch, not a physical observatory object",
    }


def camera_probe_pair_metrics(baseline, visible, characteristic):
    """Apply unchanged irradiance tolerances to matched raw receiver pixels."""
    baseline = np.asarray(baseline, dtype=float)
    visible = np.asarray(visible, dtype=float)
    if (
        baseline.ndim != 2
        or baseline.shape != visible.shape
        or not baseline.size
        or not np.isfinite(baseline).all()
        or not np.isfinite(visible).all()
        or not np.isfinite(characteristic)
        or characteristic <= 0
    ):
        raise ValueError("invalid matched solar probe arrays or characteristic radiance")
    grid = knob("OBS_SOLAR_IRRADIANCE_BLOCK_GRID", 16)
    delta = (visible - baseline) / characteristic
    blocks = np.array(
        [part.mean() for row in np.array_split(delta, min(grid, len(delta)), axis=0) for part in np.array_split(row, min(grid, delta.shape[1]), axis=1)]
    )
    error = abs(float(delta.mean()))
    stderr = float(blocks.std(ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else float("inf")
    bound = error + knob("OBS_SOLAR_IRRADIANCE_CONFIDENCE_SIGMAS", 3.0) * stderr
    rms = float(np.sqrt(np.mean(delta**2)))
    rtol = knob("OBS_SOLAR_IRRADIANCE_MEAN_REL_TOL", 0.03)
    rms_tol = knob("OBS_SOLAR_IRRADIANCE_PIXEL_RMS_TOL", 0.1)
    return {
        "baseline_mean": float(baseline.mean()),
        "visible_mean": float(visible.mean()),
        "characteristic_luminance": characteristic,
        "mean_difference_bound": bound,
        "mean_tolerance": rtol,
        "pixel_difference_rms": rms,
        "pixel_rms_tolerance": rms_tol,
        "passed": bool(bound <= rtol and rms <= rms_tol),
        "scope": "finite sampling comparison; does not prove mathematically zero emission",
    }


def surface_probe_directions(value):
    """Validate independent source-view directions without choosing astronomical content."""
    vectors = np.asarray(value, dtype=float)
    if (
        vectors.ndim != 2
        or vectors.shape[1] != 3
        or len(vectors) < knob("OBS_SOLAR_GATE_MIN_DIRECTIONS", 3)
        or not np.isfinite(vectors).all()
        or np.any(np.linalg.norm(vectors, axis=1) == 0)
    ):
        raise ValueError("solar surface acceptance requires finite independent viewing directions")
    vectors = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    if np.linalg.matrix_rank(vectors) < 3 or len(np.unique(vectors, axis=0)) != len(vectors):
        raise ValueError("solar surface directions must span three dimensions without duplicates")
    return vectors


def surface_probe_distance(radius, apertures, focal_length):
    """Fit the complete physical disc inside the narrower unchanged camera aperture."""
    fraction = knob("OBS_SOLAR_SURFACE_DISC_FRACTION", 0.8)
    apertures = np.asarray(apertures, dtype=float)
    if (
        apertures.shape != (2,)
        or not np.isfinite(apertures).all()
        or np.any(apertures <= 0)
        or not np.isfinite([radius, focal_length, fraction]).all()
        or min(radius, focal_length) <= 0
        or not 0 < fraction < 1
    ):
        raise ValueError("solar full-disc framing requires positive optics and a fraction strictly within the viewport")
    return float(radius / np.sin(np.arctan(apertures.min() / (2 * focal_length)) * fraction))


def surface_mesh_envelope(points, counts, indices, radius):
    """Bound every triangulation of the retained spherical mesh by concentric shells."""
    points = np.asarray(points, dtype=float)
    counts = np.asarray(counts)
    indices = np.asarray(indices)
    radius = float(radius)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not np.isfinite(radius)
        or radius <= 0
        or np.any(~np.isin(counts, [3, 4]))
        or counts.sum() != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(points))
    ):
        raise ValueError("invalid retained solar mesh envelope")
    from itertools import combinations

    planes = []
    offset = 0
    for count in counts:
        face = points[indices[offset : offset + count]]
        offset += count
        for ids in combinations(range(count), 3):
            triangle = face[list(ids)]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = np.linalg.norm(normal)
            if length > np.finfo(float).eps * radius**2:
                planes.append(abs(float(normal @ triangle[0])) / length)
    if not planes:
        raise ValueError("solar mesh has no nondegenerate faces")
    return {
        "outer_radius_m": float(max(radius, np.linalg.norm(points, axis=1).max())),
        "inner_radius_m": float(min(planes)),
        "source_radius_m": radius,
        "method": "minimum face-plane radius over every triangle of each retained face; no terrain or size alteration",
    }


def solar_surface_depth_metrics(depth, capture, envelope):
    """Check full resolved silhouette, near-side range and a declared foreground plane."""
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError("solar depth must be a two-dimensional buffer")
    height, width = depth.shape
    center = np.asarray(capture["camera_to_sun_m"], dtype=float)
    radius = envelope["outer_radius_m"]
    inner = envelope["inner_radius_m"]
    distance = np.linalg.norm(center)
    if depth.ndim != 2 or depth.dtype != np.float32 or np.isnan(depth).any() or np.any(depth <= 0) or not 0 < inner <= radius < distance:
        raise ValueError("invalid solar depth buffer or physical envelope")
    x, y = np.meshgrid((np.arange(width) + 0.5) / width - 0.5, 0.5 - (np.arange(height) + 0.5) / height)
    apertures = np.array([capture["horizontal_aperture"], capture["vertical_aperture"]]) / capture["focal_length"]
    rays = np.stack([x * apertures[0], y * apertures[1], -np.ones_like(x)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays @ np.asarray(capture["camera_rotation"]).T
    projection = rays @ center
    disc = projection**2 - (distance**2 - radius**2)
    inside_disc = projection**2 - (distance**2 - inner**2)
    angles = np.arccos(np.clip(projection / distance, -1, 1))
    pixel_guard = np.linalg.norm(apertures / [width, height]) * knob("OBS_SOLAR_SURFACE_EDGE_GUARD_PIXELS", 1.0)
    camera_center = center @ np.asarray(capture["camera_rotation"])
    axis_angles = np.arctan2(abs(camera_center[:2]), -camera_center[2])
    half_fov = np.arctan(apertures / 2)
    if camera_center[2] >= 0 or np.any(axis_angles + np.arcsin(radius / distance) + pixel_guard >= half_fov):
        raise ValueError("solar full disc extends beyond the viewport")
    body = (angles < np.arcsin(inner / distance) - pixel_guard) & (projection > 0)
    outside = angles > np.arcsin(radius / distance) + pixel_guard
    finite = np.isfinite(depth)
    plane = np.zeros(depth.shape, dtype=bool)
    plane_edge = np.zeros_like(plane)
    expected_plane = np.zeros(depth.shape)
    fixture = capture["fixture"]
    patch = fixture.get("foreground_plane")
    if fixture["occulted"] != bool(patch):
        raise ValueError("solar foreground fixture differs from declared occultation")
    if patch:
        eye = np.asarray(fixture["eye_m"])
        normal = np.asarray(patch["normal"])
        delta = np.asarray(patch["center_m"]) - eye
        denominator = rays @ normal
        expected_plane = np.divide(delta @ normal, denominator, out=np.full(depth.shape, np.inf), where=denominator != 0)
        axis = np.eye(3)[np.argmin(abs(normal))]
        u = np.cross(normal, axis)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        points = rays * expected_plane[:, :, None] - delta
        extent = np.maximum(abs(points @ u), abs(points @ v))
        half = patch["half_width_m"]
        margin = abs(expected_plane) * pixel_guard
        plane = (expected_plane > 0) & (extent < half - margin)
        plane_edge = (expected_plane > 0) & (extent <= half + margin) & ~plane
    body &= ~(plane | plane_edge)
    outside &= ~(plane | plane_edge)
    if not body.any() or not outside.any() or patch and not plane.any():
        raise ValueError("solar depth view does not resolve the complete body and foreground context")
    ulps = knob("OBS_SOLAR_SURFACE_DEPTH_ULPS", 16.0)
    allowed = knob("OBS_SOLAR_SURFACE_MAX_INVALID_PIXELS", 0)
    if not np.isfinite(ulps) or ulps <= 0 or not np.isfinite(pixel_guard) or pixel_guard <= 0 or type(allowed) is not int or allowed < 0:
        raise ValueError("solar depth tolerances must be finite and nonnegative")
    tolerance = ulps * np.finfo(np.float32).eps * distance
    lower = projection - np.sqrt(np.maximum(0, disc))
    upper = projection - np.sqrt(np.maximum(0, inside_disc))
    body_bad = body & (~finite | (depth < lower - tolerance) | (depth > upper + tolerance))
    plane_bad = plane & (~finite | (abs(depth - expected_plane) > tolerance))
    outside_bad = outside & finite
    counts = {
        "body_pixels": int(body.sum()),
        "outside_pixels": int(outside.sum()),
        "plane_pixels": int(plane.sum()),
        "geometry_edge_pixels_excluded": int((~(body | outside | plane)).sum()),
        "invalid_body_pixels": int(body_bad.sum()),
        "invalid_plane_pixels": int(plane_bad.sum()),
        "unexpected_outside_pixels": int(outside_bad.sum()),
    }
    return {
        **counts,
        "passed": sum(counts[k] for k in ("invalid_body_pixels", "invalid_plane_pixels", "unexpected_outside_pixels")) <= allowed,
        "allowed_invalid_pixels": allowed,
        "depth_roundoff_m": float(tolerance),
        "edge_guard_rad": float(pixel_guard),
        "analytic_radius_rad": float(np.arcsin(radius / distance)),
        "source_mesh_envelope": envelope,
        "scope": "all resolved near-side pixels and foreground plane; geometric tessellation and one-pixel edge uncertainty are explicit; depth is renderer truth, not a range sensor",
    }


def analyze_camera_probe(directory):
    """Compare retained raw pairs without converting schema availability into acceptance."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = _checked_json(manifest_path)
    if (
        manifest.get("schema") != "observatory-solar-camera-probe-v1"
        or manifest.get("status") != "captures complete"
        or not manifest.get("restored_at")
        or not manifest.get("physical_snapshot_preserved")
        or (directory / "failure.json").exists()
    ):
        raise ValueError("solar camera probe captures or restoration are incomplete")
    for source in manifest["sources"]:
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("solar probe executed source changed")
    groups = {}
    pixels = {}
    fraction = knob("OBS_SOLAR_IRRADIANCE_REGION", 0.4)
    if not 0 < fraction <= 1:
        raise ValueError("solar probe analysis region must be in (0,1]")
    for row in manifest["captures"]:
        if type(row["enabled"]) is not bool:
            raise ValueError("solar probe state must be explicitly boolean")
        hdr = row["native_hdr"]
        record = hdr["npy"]
        data = np.load(record["path"], allow_pickle=False)
        if sha256(row["path"]) != row["sha256"] or sha256(record["path"]) != record["sha256"] or not hdr["pair"]["file_matches_native_after_dtype_conversion"]:
            raise ValueError("solar probe raw/file capture integrity failed")
        if data.ndim != 3 or data.shape[-1] not in (3, 4) or not np.isfinite(data).all():
            raise ValueError("invalid solar probe raw RGB")
        raw = hdr["raw"]
        raw_bytes = Path(raw["path"]).read_bytes()
        if (
            sha256(raw["path"]) != raw["sha256"]
            or len(raw_bytes) != hdr["buffer_size"]
            or data.shape != tuple(hdr["shape"])
            or data.dtype.str != hdr["dtype"]
            or data.tobytes() != raw_bytes
        ):
            raise ValueError("solar probe callback byte identity failed")
        key = (row["renderer"], row["fixture"]["kind"], row["distance_m"], row["fixture"].get("occulted", False))
        pair = groups.setdefault(key, {})
        if row["enabled"] in pair:
            raise ValueError("duplicate solar probe capture state")
        if (
            row["model"].get("appearance_identity") != manifest["candidate"]["identity"]
            or row["model"].get("appearance_manifest_sha256") != manifest["candidate"]["sha256"]
            or row["probe"].get("renderer_isolation_proven") is not False
        ):
            raise ValueError("solar probe candidate identity or qualification changed")
        pair[row["enabled"]] = row
        pixels[id(row)] = data[:, :, :3].astype(np.float64) @ np.asarray(row["luminance_weights"])
    expected = {
        (mode, kind, distance, False)
        for mode in manifest["renderers"]
        for distance in manifest["distances_m"]
        for kind in ("diffuse", "specular", "indirect", "occluded")
    }
    primary = {key for key in groups if key[1] == "photosphere"}
    if set(groups) - primary != expected or any(set(pair) != {False, True} for pair in groups.values()):
        raise ValueError("solar probe receiver matrix or matched pairs are incomplete")
    rows = []
    for key, pair in groups.items():
        before, after = pair[False], pair[True]
        for name in ("renderer_settings", "fixture", "linear_exposure_scale", "camera_to_sun_m", "camera_rotation", "model"):
            if before[name] != after[name]:
                raise ValueError(f"solar probe matched controls differ: {name}")
        a, b = pixels[id(before)], pixels[id(after)]
        h, w = a.shape
        y0, y1 = int(h * (1 - fraction) / 2), int(h * (1 + fraction) / 2)
        x0, x1 = int(w * (1 - fraction) / 2), int(w * (1 + fraction) / 2)
        region_a = a[y0:y1, x0:x1]
        region_b = b[y0:y1, x0:x1]
        if key[1] == "photosphere":
            continue
        reference_key = (key[0], "diffuse", key[2], False)
        reference_row = groups[reference_key][False]
        reference_pixels = pixels[id(reference_row)]
        rh, rw = reference_pixels.shape
        reference_mean = float(
            reference_pixels[int(rh * (1 - fraction) / 2) : int(rh * (1 + fraction) / 2), int(rw * (1 - fraction) / 2) : int(rw * (1 + fraction) / 2)].mean()
        )
        signal = float(region_a.mean())
        characteristic = reference_mean if key[1] == "occluded" else signal
        if characteristic <= 0:
            raise ValueError("solar probe baseline has no positive receiver signal")
        metric = camera_probe_pair_metrics(region_a, region_b, characteristic)
        if key[1] == "diffuse":
            model = manifest["model"]
            expected_luminance = (
                model["reference_illuminance_lux"]
                * (model["reference_distance_m"] / key[2]) ** 2
                * manifest["reflectance"]
                / np.pi
                * before["linear_exposure_scale"]
            )
            absolute = camera_probe_pair_metrics(np.full_like(region_a, expected_luminance), region_a, expected_luminance)
            metric["baseline_irradiance"] = absolute
            metric["passed"] &= absolute["passed"]
        if key[1] == "occluded":
            metric["occlusion_passed"] = bool(max(signal, float(region_b.mean())) / reference_mean <= knob("OBS_SOLAR_IRRADIANCE_MEAN_REL_TOL", 0.03))
            metric["passed"] &= metric["occlusion_passed"]
        if key[1] == "indirect":
            metric["indirect_signal_passed"] = bool(signal / reference_mean > knob("OBS_SOLAR_PROBE_MIN_INDIRECT_SIGNAL_REL", 1e-6))
            metric["passed"] &= metric["indirect_signal_passed"]
        metric.update(renderer=key[0], kind=key[1], distance_m=key[2], captures=[before["path"], after["path"]])
        rows.append(metric)
    primary_rows = []
    for mode in manifest["renderers"]:
        matching = [key for key in primary if key[0] == mode]
        if len(matching) != 2 or {key[3] for key in matching} != {False, True}:
            raise ValueError("solar probe primary visibility/occultation matrix is incomplete")
        clear = groups[next(key for key in matching if not key[3])][True]
        blocked = groups[next(key for key in matching if key[3])][True]
        if (
            clear["distance_m"] != blocked["distance_m"]
            or clear["camera_rotation"] != blocked["camera_rotation"]
            or clear["linear_exposure_scale"] != blocked["linear_exposure_scale"]
        ):
            raise ValueError("solar probe primary occultation views differ")
        radiance = pixels[id(clear)]
        obscured = pixels[id(blocked)]
        h, w = radiance.shape
        x, y = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, 0.5 - (np.arange(h) + 0.5) / h)
        rays = np.stack(
            [x * clear["horizontal_aperture"] / clear["focal_length"], y * clear["vertical_aperture"] / clear["focal_length"], -np.ones_like(x)], axis=-1
        )
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        rays = rays @ np.asarray(clear["camera_rotation"]).T
        center = np.asarray(clear["camera_to_sun_m"])
        projection = rays @ center
        radius = manifest["model"]["radius_m"]
        disc = projection**2 - (center @ center - radius**2)
        travel = projection - np.sqrt(np.maximum(0, disc))
        normal = (rays * travel[:, :, None] - center) / radius
        mu = -(normal * rays).sum(axis=-1)
        selected = (disc > 0) & (mu > knob("OBS_SOLAR_PROBE_OCCULTED_MIN_COSINE", 0.95))
        if not selected.any():
            raise ValueError("solar probe lacks resolved central source pixels")
        visible = float(radiance[selected].mean())
        hidden = float(obscured[selected].mean())
        passed = visible > 0 and hidden / visible <= knob("OBS_SOLAR_IRRADIANCE_MEAN_REL_TOL", 0.03)
        primary_rows.append(
            {
                "renderer": mode,
                "visible_center_mean": visible,
                "occulted_center_mean": hidden,
                "selected_pixels": int(selected.sum()),
                "passed": bool(passed),
                "qualification": "central body occultation only; full opacity, angular size, HMI registration and limb radiance remain independent gates",
            }
        )
    complete_renderers = set(manifest["renderers"]) == {"PathTracing", "RealTimePathTracing"}
    reference = manifest["model"]["reference_distance_m"]
    distances = manifest["distances_m"]
    complete_distances = bool(min(distances) < reference < max(distances) and reference in distances)
    passed = bool(rows and primary_rows and all(row["passed"] for row in rows + primary_rows))
    complete = passed and complete_renderers and complete_distances
    return {
        "schema": "observatory-solar-camera-probe-analysis-v1",
        "status": "incomplete" if passed else "failed",
        "energy_and_occultation_status": ("passed" if complete else "incomplete") if passed else "failed",
        "capability_subset_passed": passed,
        "both_renderers": complete_renderers,
        "complete_distance_context": complete_distances,
        "production_eligible": False,
        "manifest_sha256": sha256(manifest_path),
        "cases": rows,
        "primary_occultation": primary_rows,
        "remaining_gates": ["source-projected HMI radiance and limb response", "true angular size and opaque source/sensor depth", "native visual review"],
        "scope": "paired raw-buffer diagnostics with unchanged thresholds; passing finite comparisons does not prove a zero-energy shader contract or validate production photosphere",
    }
