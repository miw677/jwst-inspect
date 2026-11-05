"""Prepare dated wind roughness and author separate water-leaving and Fresnel terms."""

import hashlib
import json
import threading
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from .common import atomic_json, knob, sha256, utc
from .layout import package_root
from .ocean_wind import OceanWind

_UV_NOTICE_LOCK = threading.Lock()
_UV_NOTICE_SENT = False


@contextmanager
def uv_raster(path, *args, **kwargs):
    global _UV_NOTICE_SENT
    with _UV_NOTICE_LOCK:
        if not _UV_NOTICE_SENT:
            print(
                f"UV texture raster path={path} georeferencing=explicit mesh UVs and manifest coordinates; missing GeoTIFF transform is expected, geographic source warnings remain enabled",
                flush=True,
            )
            _UV_NOTICE_SENT = True
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
        image = rasterio.open(path, *args, **kwargs)
    try:
        yield image
    finally:
        image.close()


def model_parameters():
    result = {
        "ior": knob("OBS_OCEAN_IOR", 1.333),
        "slope_intercept": knob("OBS_OCEAN_SLOPE_INTERCEPT", 0.003),
        "slope_per_m_s": knob("OBS_OCEAN_SLOPE_PER_M_S", 0.00512),
        "slope_upwind_per_m_s": knob("OBS_OCEAN_SLOPE_UPWIND_PER_M_S", 0.00316),
        "slope_crosswind_intercept": knob("OBS_OCEAN_SLOPE_CROSSWIND_INTERCEPT", 0.003),
        "slope_crosswind_per_m_s": knob("OBS_OCEAN_SLOPE_CROSSWIND_PER_M_S", 0.00192),
        "slope_variance_floor": knob("OBS_OCEAN_SLOPE_VARIANCE_FLOOR", 1e-6),
        "sky_diffuse_fraction": knob("OBS_OCEAN_SKY_DIFFUSE_FRACTION", 0.046),
        "sky_rayleigh_reference_nm": knob("OBS_OCEAN_SKY_RAYLEIGH_REFERENCE_NM", 550.0),
        "mask_threshold": knob("OBS_OCEAN_MASK_THRESHOLD", 0.5),
    }
    if (
        not np.isfinite(list(result.values())).all()
        or result["ior"] <= 1
        or result["slope_intercept"] <= 0
        or result["slope_per_m_s"] < 0
        or result["slope_upwind_per_m_s"] < 0
        or result["slope_crosswind_intercept"] < 0
        or result["slope_crosswind_per_m_s"] < 0
        or result["slope_variance_floor"] <= 0
        or not 0 <= result["sky_diffuse_fraction"] < 1
        or result["sky_rayleigh_reference_nm"] <= 0
        or not 0 <= result["mask_threshold"] <= 1
    ):
        raise ValueError("invalid dielectric/slope model parameters")
    return result


def fresnel(cosine, ior):
    cosine = np.asarray(cosine, dtype=float)
    if not np.isfinite(ior) or ior <= 1 or not np.isfinite(cosine).all() or np.any((cosine < 0) | (cosine > 1)):
        raise ValueError("Fresnel inputs require air-to-water IOR and physical incidence cosines")
    transmitted = np.sqrt(1 - (1 - cosine * cosine) / (ior * ior))
    perpendicular = ((cosine - ior * transmitted) / (cosine + ior * transmitted)) ** 2
    parallel = ((ior * cosine - transmitted) / (ior * cosine + transmitted)) ** 2
    return (perpendicular + parallel) / 2


def beckmann_alpha(speed_m_s, parameters=None):
    p = model_parameters() if parameters is None else parameters
    speed = np.asarray(speed_m_s, dtype=float)
    if not np.isfinite(speed).all() or np.any(speed < 0):
        raise ValueError("slope model requires finite nonnegative wind speed")
    return np.sqrt(p["slope_intercept"] + p["slope_per_m_s"] * speed)


def beckmann_alpha_components(speed_m_s, parameters=None):
    """Anisotropic Cox-Munk slope standard deviations (upwind, crosswind); the published component fits sum near the total slope law within their stated regression scatter."""
    p = model_parameters() if parameters is None else parameters
    speed = np.asarray(speed_m_s, dtype=float)
    if not np.isfinite(speed).all() or np.any(speed < 0):
        raise ValueError("slope model requires finite nonnegative wind speed")
    floor = p["slope_variance_floor"]
    upwind = np.sqrt(np.maximum(p["slope_upwind_per_m_s"] * speed, floor))
    crosswind = np.sqrt(np.maximum(p["slope_crosswind_intercept"] + p["slope_crosswind_per_m_s"] * speed, floor))
    return upwind, crosswind


def beckmann_ndf(cosine, alpha):
    cosine, alpha = np.broadcast_arrays(np.asarray(cosine, dtype=float), np.asarray(alpha, dtype=float))
    if np.any(alpha <= 0) or not np.isfinite(alpha).all() or np.any((cosine < 0) | (cosine > 1)) or not np.isfinite(cosine).all():
        raise ValueError("invalid Beckmann inputs")
    safe = np.maximum(cosine, np.finfo(float).tiny)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        value = np.exp(-(1 - safe * safe) / (alpha * alpha * safe * safe)) / (np.pi * alpha * alpha * safe**4)
    return np.where(cosine > 0, np.nan_to_num(value), 0.0)


def reference_brdf(incoming, outgoing, alpha, rho, ior):
    from scipy.special import erf

    incoming, outgoing = np.broadcast_arrays(np.asarray(incoming, dtype=float), np.asarray(outgoing, dtype=float))
    if incoming.shape[-1] != 3 or np.any(incoming[..., 2] <= 0) or np.any(outgoing[..., 2] <= 0):
        raise ValueError("BRDF directions must lie in the upper hemisphere")
    incoming = incoming / np.linalg.norm(incoming, axis=-1, keepdims=True)
    outgoing = outgoing / np.linalg.norm(outgoing, axis=-1, keepdims=True)
    half = incoming + outgoing
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    ci = incoming[..., 2]
    co = outgoing[..., 2]

    def mask(cosine):
        a = cosine / (alpha * np.sqrt(np.maximum(1 - cosine * cosine, np.finfo(float).tiny)))
        with np.errstate(over="ignore"):
            return 2 / (1 + erf(a) + np.exp(-a * a) / (a * np.sqrt(np.pi)))

    specular = fresnel(np.clip(np.sum(incoming * half, axis=-1), 0, 1), ior) * beckmann_ndf(half[..., 2], alpha) * mask(ci) * mask(co) / (4 * ci * co)
    tint = np.clip(np.asarray(rho) / (1 - fresnel(1.0, ior)), 0, 1)
    diffuse = (1 - np.maximum(fresnel(ci, ior), fresnel(co, ior))) * tint / np.pi
    return specular + diffuse


_RAYLEIGH_MEMO = {}


def rayleigh_sky(root, parameters):
    """Reflected-skylight radiance factor: the retained solar reference spectrum weighted by the Rayleigh cross-section, integrated through the retained colour-matching table, at luminance equal to the configured clear-sky diffuse fraction."""
    fraction = parameters["sky_diffuse_fraction"]
    if fraction == 0:
        return {
            "status": "disabled",
            "radiance_rgb": [0.0, 0.0, 0.0],
            "diffuse_fraction": 0.0,
            "note": "OBS_OCEAN_SKY_DIFFUSE_FRACTION=0 disables the reflected-skylight lobe without loading the solar spectrum",
        }
    index = json.loads((Path(root) / "outputs/solar/photometry/latest.json").read_text())
    if sha256(index["path"]) != index["sha256"]:
        raise ValueError("solar photometry index changed")
    source = json.loads(Path(index["path"]).read_text())["source"]
    key = (source["sha256"], float(parameters["sky_rayleigh_reference_nm"]))
    if key in _RAYLEIGH_MEMO:
        chromaticity, out_of_gamut, elapsed = _RAYLEIGH_MEMO[key]
        print(f"Rayleigh sky memo hit spectrum_sha256={source['sha256'][:12]} reference_nm={key[1]}", flush=True)
    else:
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("retained solar reference spectrum changed")
        print(f"Rayleigh sky derivation start spectrum={source['path']} bytes={source['bytes']} reference_nm={key[1]}", flush=True)
        started = time.perf_counter()
        from .colorimetry import Colorimetry

        table = np.loadtxt(source["path"], delimiter=",", skiprows=1)
        wavelength, flux = table[:, 0], table[:, 1]
        keep = np.isfinite(wavelength) & np.isfinite(flux) & (flux >= 0)
        wavelength, flux = wavelength[keep], flux[keep]
        weighted = flux * (key[1] / wavelength) ** 4
        colour = Colorimetry(root)
        xyz, _ = colour.integrate(weighted, np.zeros_like(weighted), wavelength)
        rgb, flags = colour.display_rgb(xyz)
        if bool(np.asarray(flags["invalid_photopic_flux"])) or xyz[1] <= 0:
            raise ValueError("Rayleigh-weighted solar spectrum produced no photopic flux")
        chromaticity = (np.asarray(rgb, dtype=float) / xyz[1]).tolist()
        out_of_gamut = bool(np.asarray(flags["out_of_gamut"]))
        elapsed = round(time.perf_counter() - started, 3)
        _RAYLEIGH_MEMO[key] = (chromaticity, out_of_gamut, elapsed)
        print(f"Rayleigh sky derived chromaticity={[f'{v:.4f}' for v in chromaticity]} fraction={fraction} elapsed_s={elapsed}", flush=True)
    return {
        "status": "derived",
        "radiance_rgb": (np.asarray(chromaticity) * fraction).tolist(),
        "chromaticity_rgb_luminance_one": chromaticity,
        "diffuse_fraction": float(fraction),
        "rayleigh_reference_nm": key[1],
        "solar_spectrum": {"path": source["path"], "sha256": source["sha256"], "url": source.get("url")},
        "out_of_gamut": out_of_gamut,
        "derivation": "single-scatter Rayleigh sky: retained TSIS-1 HSRS irradiance weighted by (reference/wavelength)^4, integrated to display primaries at luminance one, scaled by the diffuse fraction; the material reflects it through a Fresnel-curved lobe so the term is strongest at grazing incidence and absent at night",
        "diffuse_fraction_basis": "sea-level Rayleigh optical depth near 0.0973 at 550 nm (Bodhaine et al. 1999, doi:10.1175/1520-0426(1999)016<1854:ORODC>2.0.CO;2); zenith single-scatter loss 1-exp(-tau) with half the symmetric phase function directed downward gives the 0.046 default",
        "elapsed_s": elapsed,
    }


def tile_wind_uv(manifest, shape, wind):
    height, width = shape
    size = manifest["texture_pixels"]
    gutter_x = (width - size) / 2
    gutter_y = (height - size) / 2
    if size <= 0 or min(gutter_x, gutter_y) < 0:
        raise ValueError("ocean texture dimensions differ from tile metadata")
    west, south, east, north = manifest["bounds_deg"]
    lon0, lat0 = wind["coordinate_origin_deg"]
    dx, dy = wind["coordinate_spacing_deg"]
    rows, columns = wind["shape"]
    scale = np.array([(east - west) * width / (size * dx * columns), (north - south) * height / (size * dy * rows)])
    offset = np.array([((west - lon0) / dx + 0.5) / columns, ((south - lat0) / dy + 0.5) / rows]) - scale * np.array([gutter_x / width, gutter_y / height])
    return offset, scale


class OceanMaterial:
    def __init__(self, root, output_directory=None, color_manifest=None, wind_manifest=None):
        self.root = Path(root).resolve()
        self.output = Path(output_directory).resolve() if output_directory else self.root / "outputs/ocean/material"
        if not self.output.is_relative_to(self.root / "outputs"):
            raise ValueError("ocean material cache must remain inside the selected attempt outputs")
        self.wind = OceanWind(root, manifest_path=wind_manifest)
        self.parameters = model_parameters()
        if color_manifest is None:
            index = json.loads((self.root / "outputs/ocean/color/latest.json").read_text())
            path = Path(index["directory"]) / "manifest.json"
        else:
            path = Path(color_manifest)
            index = {"directory": str(path.parent), "sha256": sha256(path)}
        if sha256(path) != index["sha256"]:
            raise ValueError("water-leaving color manifest changed")
        self.color = json.loads(path.read_text())
        self.color_identity = {
            "path": str(path),
            "sha256": index["sha256"],
            "source_manifest": self.color["source_manifest"],
            "reference_period": self.color["reference_period"],
            "provider": self.color.get("provider", "cci"),
            "observation_coverage": self.color.get("source_time_coordinate"),
            "uncertainty": self.color.get("uncertainty"),
        }
        self.color_texture = None

    def prepare(self, simulation_utc, reference_utc=None):
        simulation = np.datetime64(simulation_utc, "us")
        epoch = np.datetime64(reference_utc, "us") if reference_utc is not None else simulation
        if np.isnat(simulation) or np.isnat(epoch):
            raise ValueError("ocean material requires an explicit finite UTC epoch")
        if epoch < self.wind.times[0] or epoch > self.wind.times[-1]:
            raise ValueError(
                f"ocean wind unavailable at {epoch}; retained centers are {self.wind.times[0]} to {self.wind.times[-1]}; supply additional observations or an explicit labeled reference_utc"
            )
        identity = {
            "wind": self.wind.identity,
            "epoch_utc": str(epoch),
            "parameters": self.parameters,
            "source_sha256": sha256(__file__),
            "wind_sampler_sha256": sha256(Path(__file__).with_name("ocean_wind.py")),
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = self.output / key
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            result = json.loads(manifest_path.read_text())
            if result["identity"] != identity or sha256(result["texture"]) != result["texture_sha256"]:
                raise ValueError("cached ocean parameter texture identity changed")
            print(
                f"Ocean material cache hit path={manifest_path} created_at={result['created_at']} age_s={time.time() - manifest_path.stat().st_mtime:.1f}",
                flush=True,
            )
        else:
            print(
                f"Ocean material preparation start utc={epoch} source={self.wind.identity['directory']} native_shape={len(self.wind.latitude)}x{len(self.wind.longitude)}",
                flush=True,
            )
            longitude, latitude = np.meshgrid(self.wind.longitude, self.wind.latitude)
            sample = self.wind.sample(epoch, longitude, latitude)
            valid = sample["valid"]
            upwind = np.zeros(valid.shape, dtype=np.float32)
            crosswind = np.zeros(valid.shape, dtype=np.float32)
            direction = np.zeros(valid.shape, dtype=np.float32)
            upwind[valid], crosswind[valid] = beckmann_alpha_components(sample["speed_m_s"][valid], self.parameters)
            components = sample["east_north_m_s"]
            direction[valid] = np.arctan2(components[..., 1][valid], components[..., 0][valid])
            sky = rayleigh_sky(self.root, self.parameters)
            field = np.stack((upwind, valid.astype(np.float32), direction, crosswind))[:, ::-1, :]
            directory.mkdir(parents=True, exist_ok=True)
            texture = directory / "wind_parameters.tif"
            temporary = texture.with_suffix(".partial.tif")
            with uv_raster(
                temporary,
                "w",
                driver="GTiff",
                width=len(self.wind.longitude),
                height=len(self.wind.latitude),
                count=len(field),
                dtype="float32",
                compress="deflate",
            ) as image:
                image.write(field)
            temporary.replace(texture)
            result = {
                "status": "prepared",
                "created_at": utc(),
                "identity": identity,
                "texture": str(texture),
                "texture_sha256": sha256(texture),
                "shape": list(valid.shape),
                "coordinate_origin_deg": [float(self.wind.longitude[0]), float(self.wind.latitude[0])],
                "coordinate_spacing_deg": [float(np.diff(self.wind.longitude)[0]), float(np.diff(self.wind.latitude)[0])],
                "time_centers_utc": sample["time_centers_utc"],
                "later_weight": sample["later_weight"],
                "source_blocks": sample["source_blocks"],
                "valid_cells": int(valid.sum()),
                "missing_cells": int((~valid).sum()),
                "alpha_range": ([float(np.hypot(upwind[valid], crosswind[valid]).min()), float(np.hypot(upwind[valid], crosswind[valid]).max())] if valid.any() else None),
                "alpha_upwind_range": ([float(upwind[valid].min()), float(upwind[valid].max())] if valid.any() else None),
                "alpha_crosswind_range": ([float(crosswind[valid].min()), float(crosswind[valid].max())] if valid.any() else None),
                "wind_speed_range_m_s": ([float(sample["speed_m_s"][valid].min()), float(sample["speed_m_s"][valid].max())] if valid.any() else None),
                "sky_reflection": sky,
                "limitations": [
                    "U10 convention follows OSAv1.0; the original Cox-Munk observations used a different wind height",
                    "Hourly assimilated winds do not determine instantaneous wave geometry or whitecaps",
                    "The linear slope fit is extrapolated wherever retained winds exceed its empirical regime",
                    "Alpha and direction texture filtering is an appearance approximation rather than vector interpolation at each shading point",
                    "The published upwind and crosswind component fits sum to 0.003 + 0.00508 U against the 0.003 + 0.00512 U total, inside the Cox-Munk regression scatter; the components are authored, the total remains the isotropic fallback",
                    "The reflected-skylight lobe is a single Rayleigh term with no aerosols, clouds or polarization in the reflected sky",
                ],
                "channels": [
                    "Beckmann upwind alpha = square root of upwind mean-square slope",
                    "wind-valid support",
                    "upwind direction, radians counterclockwise from east toward north",
                    "Beckmann crosswind alpha = square root of crosswind mean-square slope",
                ],
                "interpolation": "time-interpolated vector speed at every original MERRA-2 grid node; texture filtering interpolates alpha and direction, not a new wind observation",
                "model": "anisotropic Cox-Munk U10 convention (upwind and crosswind Gaussian slope variances with the wind direction); single-scatter Beckmann-Smith masking; no swell, whitecaps or wave elevations",
                "model_source": ["https://doi.org/10.5194/gmd-11-321-2018", "https://doi.org/10.1364/JOSA.44.000838"],
                "scope": "prepared material inputs; native MDL compilation, radiometry and visual acceptance pending",
            }
            atomic_json(manifest_path, result)
            print(
                f"Ocean material prepared path={manifest_path} valid_cells={result['valid_cells']} missing_cells={result['missing_cells']} texture_sha256={result['texture_sha256']}",
                flush=True,
            )
        return {
            **result,
            "manifest": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "simulation_utc": str(simulation),
            "wind_utc": str(epoch),
            "epoch_mode": "explicit reference" if reference_utc is not None else "simulation epoch",
            "water_leaving": self.color_identity,
        }

    def prepare_tile(self, tile_manifest):
        from PIL import Image

        from .ocean_texture import OceanTexture

        directory = Path(tile_manifest["directory"])
        original = directory / "manifest.json"
        if tile_manifest.get("body") != "Earth" or json.loads(original.read_text()) != tile_manifest:
            raise ValueError("ocean color binding requires an unchanged retained Earth tile manifest")
        records = {Path(row["path"]).name: row for row in tile_manifest["files"]}
        for row in records.values():
            if sha256(row["path"]) != row["sha256"]:
                raise ValueError("retained terrain tile changed before ocean color binding")
        if self.color_texture is None:
            self.color_texture = OceanTexture(self.root, self.color_identity["path"])
        identity = {
            "tile_manifest": str(original),
            "tile_sha256": sha256(original),
            "color": self.color_texture.identity,
            "missing": self.color_texture.missing,
            "source_sha256": sha256(__file__),
            "sampler_sha256": sha256(Path(__file__).with_name("ocean_texture.py")),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        out = self.output / "color_tiles" / key
        path = out / "manifest.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["identity"] != identity or any(sha256(row["path"]) != row["sha256"] for row in result["artifacts"]):
                raise ValueError("ocean color binding cache changed")
            print(f"Ocean tile color cache hit tile={tile_manifest['tile']} path={path} age_s={time.time() - path.stat().st_mtime:.1f}", flush=True)
        else:
            out.mkdir(parents=True, exist_ok=True)
            with Image.open(records["color.png"]["path"]) as image:
                pixels = np.asarray(image.convert("RGB"))
            with Image.open(records["ocean.png"]["path"]) as image:
                water = np.asarray(image)
            height, width = pixels.shape[:2]
            size = tile_manifest["texture_pixels"]
            gutter = (width - size) / 2
            if height != width or gutter < 0 or water.shape != (height, width):
                raise ValueError("ocean tile color dimensions or gutter differ")
            west, south, east, north = tile_manifest["bounds_deg"]
            step = (east - west) / size
            longitude = west + (np.arange(width) - gutter + 0.5) * step
            latitude = np.clip(north - (np.arange(height) - gutter + 0.5) * step, -90, 90)
            color, coverage = self.color_texture.sample(*np.meshgrid(longitude, latitude), pixels)
            texture = out / "ocean_color.tif"
            temporary = texture.with_suffix(".partial.tif")
            with uv_raster(temporary, "w", driver="GTiff", width=width, height=height, count=3, dtype="float32", compress="deflate", predictor=3) as image:
                image.write(np.moveaxis(color, -1, 0))
            temporary.replace(texture)
            support = out / "ocean_coverage.npy"
            temporary = support.with_suffix(".partial.npy")
            np.save(temporary, coverage)
            temporary.replace(support)
            result = {
                "schema": "observatory-ocean-tile-color-v1",
                "identity": identity,
                "created_at": utc(),
                "color": str(texture),
                "artifacts": [{"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size} for p in (texture, support)],
                "ocean_color": {
                    "source": self.color_texture.identity,
                    "reference_period": self.color["reference_period"],
                    "provider": self.color.get("provider", "cci"),
                    "observation_coverage": self.color.get("source_time_coordinate"),
                    "uncertainty": self.color.get("uncertainty"),
                    "missing_mode": self.color_texture.missing,
                    "mean_measured_coverage_on_water": float(coverage[water > 0].mean()) if np.any(water > 0) else None,
                    "model": self.color["material"],
                    "fallback": "Blue Marble imagery appearance proxy, not measured reflectance"
                    if self.color_texture.missing == "reference_imagery"
                    else "unobserved: no water-leaving term modeled",
                },
                "geometry": "original mesh, masks, imagery, bounds and UVs preserved byte for byte; only source-bound ocean color and coverage are new",
            }
            atomic_json(path, result)
            print(f"Ocean tile color prepared tile={tile_manifest['tile']} path={path} source={self.color_identity['provider']}", flush=True)
        return {
            **tile_manifest,
            "ocean_color": result["ocean_color"],
            "water_leaving_binding": {"manifest": str(path), "sha256": sha256(path), "color": result["color"], "artifacts": result["artifacts"]},
        }

    def close(self):
        self.wind.close()
        if self.color_texture is not None:
            self.color_texture.close()


def author(stage, material_path, tile_manifest, prepared, mdl_path=None):
    from pxr import Gf, Sdf, UsdShade

    if prepared["status"] != "prepared":
        raise ValueError("ocean wind parameters are not prepared")
    if sha256(prepared["manifest"]) != prepared["manifest_sha256"] or sha256(prepared["texture"]) != prepared["texture_sha256"]:
        raise ValueError("prepared ocean parameters changed")
    directory = Path(tile_manifest["directory"])
    color = directory / "ocean_color.tif"
    mask = directory / "ocean.png"
    binding = tile_manifest.get("water_leaving_binding")
    records = tile_manifest["files"]
    if binding:
        if sha256(binding["manifest"]) != binding["sha256"]:
            raise ValueError("ocean tile color binding manifest changed")
        declared = json.loads(Path(binding["manifest"]).read_text())
        if declared["color"] != binding["color"] or declared["artifacts"] != binding["artifacts"] or declared["ocean_color"] != tile_manifest["ocean_color"]:
            raise ValueError("ocean tile color binding differs from its retained manifest")
        if sha256(directory / "manifest.json") != declared["identity"]["tile_sha256"]:
            raise ValueError("ocean tile geometry source manifest changed")
        color = Path(binding["color"])
        records = records + binding["artifacts"]
    for path in (color, mask):
        record = next(row for row in records if Path(row["path"]) == path)
        if sha256(path) != record["sha256"]:
            raise ValueError(f"ocean tile input changed: {path}")
    if tile_manifest["ocean_color"]["source"]["sha256"] != prepared["water_leaving"]["sha256"]:
        raise ValueError("tile and material water-leaving sources differ")
    with uv_raster(color) as image:
        offset, scale = tile_wind_uv(tile_manifest, (image.height, image.width), prepared)
    mdl = Path(mdl_path) if mdl_path is not None else package_root() / "assets/materials/observatory/OceanSurface.mdl"
    if not mdl.is_file():
        raise FileNotFoundError(mdl)
    p = prepared["identity"]["parameters"]
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/WindSurface")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
    shader.SetSourceAssetSubIdentifier("OceanSurface", "mdl")
    for name, path in [("water_leaving", color), ("ocean_mask", mask), ("wind_parameters", Path(prepared["texture"]))]:
        attribute = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
        attribute.Set(Sdf.AssetPath(str(path)))
        attribute.GetAttr().SetColorSpace("raw")
    for name, value in [("ior", p["ior"]), ("mask_threshold", p["mask_threshold"])]:
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
    shader.CreateInput("wind_uv_offset", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*offset))
    shader.CreateInput("wind_uv_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale))
    sky = prepared.get("sky_reflection")
    if sky is None:
        raise ValueError("prepared ocean parameters lack the reflected-skylight derivation; re-run OceanMaterial.prepare with the current source")
    shader.CreateInput("sky_radiance", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in sky["radiance_rgb"]]))
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    record = {
        "material": "OceanSurface",
        "mdl_path": str(mdl),
        "mdl_sha256": sha256(mdl),
        "parameters": p,
        "prepared_manifest": prepared["manifest"],
        "prepared_manifest_sha256": prepared["manifest_sha256"],
        "simulation_utc": prepared["simulation_utc"],
        "wind_utc": prepared["wind_utc"],
        "epoch_mode": prepared["epoch_mode"],
        "wind_time_centers_utc": prepared["time_centers_utc"],
        "water_leaving": prepared["water_leaving"],
        "color_reference_period": tile_manifest["ocean_color"]["reference_period"],
        "color_missing_mode": tile_manifest["ocean_color"]["missing_mode"],
        "measured_color_coverage": tile_manifest["ocean_color"]["mean_measured_coverage_on_water"],
        "water_leaving_model": "Lambert-equivalent normal-incidence normalization; Fresnel-layer base tint rho/(1-F0), bounded to passive [0,1]; directional water-column radiative transfer is not recovered from Rrs",
        "surface_model": prepared["model"],
        "sky_reflection": {key: sky[key] for key in ("status", "radiance_rgb", "diffuse_fraction") if key in sky},
        "missing_wind_policy": "no invented roughness; incomplete filtered support suppresses glint, skylight and retains labeled water-leaving appearance",
        "acceptance": "native compilation, radiometry, glint and renderer equivalence pending",
    }
    material.GetPrim().CreateAttribute("observatory:oceanMaterial", Sdf.ValueTypeNames.String).Set(json.dumps(record, sort_keys=True))
    return material, record
