"""Inspector material families: deterministic texture sets and one Material per family with an MDL default and a UsdPreviewSurface fallback."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdShade

from dtlib import materials as material_lib

SCHEMA = "inspector-material-set-v2"
CHANNEL_SPACES = {"basecolor": "sRGB", "roughness": "raw", "metallic": "raw", "normal": "raw", "ao": "raw"}


def knob(name: str, default: Any) -> Any:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return type(default)(raw) if isinstance(default, int | float) else raw


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def effective_configuration(config_path: Path) -> dict[str, Any]:
    """Load the material configuration with OBS_INSPECTOR_MATERIAL_<FAMILY>_<KEY> overrides applied to numeric fields."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    prefix = config["override_prefix"]
    for family, spec in config["families"].items():
        for key, value in list(spec.items()):
            if isinstance(value, int | float) and not isinstance(value, bool):
                spec[key] = type(value)(os.environ.get(f"{prefix}{family.upper()}_{key.upper()}", value))
    return config


def measured_colours(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read the CIE linear colours the published measured layer carries for the metal families marked measured."""
    layer = Path(config["measured_source_layer"])
    stage = Usd.Stage.Open(str(layer))
    if stage is None:
        raise RuntimeError(f"measured layer did not open: {layer}")
    out = {}
    digest = sha256(layer)
    for family, prim_path in config["measured_families"].items():
        prim = stage.GetPrimAtPath(prim_path)
        if not prim:
            raise RuntimeError(f"measured material prim absent: {prim_path} in {layer}")
        rgb = prim.GetAttribute("material:cieLinearRgb").Get()
        out[family] = {"rgb_linear": [float(c) for c in rgb], "table": prim.GetAttribute("material:opticalConstantsTable").Get(), "derived_reflectance": float(prim.GetAttribute("material:derivedReflectance").Get()), "source_layer": str(layer), "source_layer_sha256": digest, "source_prim": prim_path}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# deterministic textures: random grids come from the host generator (seeded, small); upsampling, compositing, normal
# derivation and encoding run on the array module selected by INSPECTOR_TEXTURE_DEVICE (auto, cuda, cpu)


def array_module(device: str | None = None) -> tuple[Any, str]:
    """Return (xp, device_name): CuPy on a visible CUDA device, numpy otherwise; a forced cuda request fails loudly when no device is granted."""
    choice = (device or os.environ.get("INSPECTOR_TEXTURE_DEVICE", "auto")).lower()
    if choice == "cpu":
        return np, "cpu"
    try:
        import cupy

        count = cupy.cuda.runtime.getDeviceCount()
        if count > 0:
            props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
            return cupy, f"cuda:{props['name'].decode() if isinstance(props['name'], bytes) else props['name']}"
        raise RuntimeError("no CUDA device visible")
    except Exception as exc:  # noqa: BLE001
        if choice == "cuda":
            raise RuntimeError(f"INSPECTOR_TEXTURE_DEVICE=cuda but no CUDA device is usable here ({exc}); run inside a scheduled allocation") from exc
        return np, f"cpu (cuda unavailable: {type(exc).__name__})"


def to_host(xp: Any, array: Any) -> np.ndarray:
    return xp.asnumpy(array) if xp is not np else np.asarray(array)


def value_noise(rng: np.random.Generator, size: int, octaves: int = 5, base: int = 8, persistence: float = 0.55, xp: Any = np) -> Any:
    """Fractal value noise in [0, 1] built by bilinear upsampling of seeded host random grids on the array module."""
    total = xp.zeros((size, size), dtype=xp.float32)
    amplitude = 1.0
    norm = 0.0
    cells = base
    for _ in range(octaves):
        grid = xp.asarray(rng.random((cells + 1, cells + 1), dtype=np.float32))
        total += amplitude * bilinear_upsample(grid, size, xp)
        norm += amplitude
        amplitude *= persistence
        cells = min(cells * 2, size)
    return total / norm


def bilinear_upsample(grid: Any, size: int, xp: Any = np) -> Any:
    cells = int(grid.shape[0]) - 1
    coords = xp.linspace(0.0, cells, size, endpoint=False, dtype=xp.float32)
    i0 = xp.floor(coords).astype(xp.int64)
    f = coords - i0
    i1 = xp.minimum(i0 + 1, cells)
    top = grid[i0[:, None], i0[None, :]] * (1 - f[None, :]) + grid[i0[:, None], i1[None, :]] * f[None, :]
    bottom = grid[i1[:, None], i0[None, :]] * (1 - f[None, :]) + grid[i1[:, None], i1[None, :]] * f[None, :]
    return top * (1 - f[:, None]) + bottom * f[:, None]


def height_to_normal(height: Any, strength: float, xp: Any = np) -> Any:
    """Tangent-space normal map (OpenGL convention, +Y up) from a height field."""
    dx = xp.roll(height, -1, axis=1) - xp.roll(height, 1, axis=1)
    dy = xp.roll(height, -1, axis=0) - xp.roll(height, 1, axis=0)
    n = xp.stack([-dx * strength, dy * strength, xp.ones_like(height)], axis=-1)
    n /= xp.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(xp.float32)


def pattern_height(pattern: str, rng: np.random.Generator, size: int, xp: Any = np) -> Any:
    if pattern == "flat":
        return xp.zeros((size, size), dtype=xp.float32)
    if pattern == "orange_peel":
        return value_noise(rng, size, octaves=4, base=64, persistence=0.5, xp=xp) * 0.6 + value_noise(rng, size, octaves=2, base=6, xp=xp) * 0.4
    if pattern == "brushed":
        line = value_noise(rng, size, octaves=6, base=4, persistence=0.7, xp=xp)
        streaks = xp.repeat(xp.asarray(rng.random((size, 1), dtype=np.float32)), size, axis=1)
        return xp.clip(0.75 * streaks + 0.25 * line, 0.0, 1.0)
    if pattern == "speckle":
        return value_noise(rng, size, octaves=6, base=32, persistence=0.6, xp=xp)
    if pattern == "wrinkle":
        low = value_noise(rng, size, octaves=3, base=5, persistence=0.6, xp=xp)
        mid = value_noise(rng, size, octaves=4, base=24, persistence=0.5, xp=xp)
        return xp.clip(0.65 * low + 0.35 * mid, 0.0, 1.0)
    if pattern == "cell_grid":
        return value_noise(rng, size, octaves=3, base=16, persistence=0.5, xp=xp)
    if pattern == "label":
        return xp.zeros((size, size), dtype=xp.float32)
    raise ValueError(f"unknown texture pattern {pattern!r}")


def linear_to_srgb(x: Any, xp: Any = np) -> Any:
    x = xp.clip(x, 0.0, 1.0)
    return xp.where(x <= 0.0031308, x * 12.92, 1.055 * xp.power(x, 1 / 2.4) - 0.055)


def texture_set(family: str, spec: dict[str, Any], base_linear: list[float], *, size: int, seed: int, font_path: str, xp: Any = np) -> dict[str, np.ndarray]:
    """Base colour (sRGB encoded), roughness, metallic, normal and ambient occlusion maps for one family, returned on the host."""
    rng = np.random.default_rng(seed + int(hashlib.sha256(family.encode()).hexdigest(), 16) % 100000)
    pattern = spec["pattern"]
    if pattern == "label":
        base = np.asarray(base_linear, dtype=np.float32)
        image = Image.new("RGB", (size, size // 6), tuple(int(round(float(c) * 255)) for c in linear_to_srgb(base)))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(font_path, int(size * 0.11))
        text = spec["text"]
        box = draw.textbbox((0, 0), text, font=font)
        draw.text(((image.width - (box[2] - box[0])) / 2 - box[0], (image.height - (box[3] - box[1])) / 2 - box[1]), text, fill=tuple(int(round(float(c) * 255)) for c in linear_to_srgb(np.asarray(spec["text_linear"]))), font=font)
        srgb = np.asarray(image, dtype=np.float32) / 255.0
        rough = np.full(image.size[::-1], float(spec["roughness"]), dtype=np.float32)
        return {"basecolor": srgb, "roughness": rough, "metallic": np.full_like(rough, float(spec["metallic"])), "normal": height_to_normal(np.zeros_like(rough), 0.0), "ao": np.ones_like(rough)}
    height = pattern_height(pattern, rng, size, xp)
    base = xp.asarray(np.asarray(base_linear, dtype=np.float32))
    colour = xp.broadcast_to(base, (size, size, 3)).copy()
    variation = value_noise(rng, size, octaves=4, base=12, persistence=0.55, xp=xp)
    colour *= (0.94 + 0.12 * variation)[..., None]
    grime = float(spec.get("grime", 0.0))
    if grime > 0:
        low = value_noise(rng, size, octaves=2, base=4, persistence=0.5, xp=xp)
        colour *= (1.0 - grime * low)[..., None]
    if pattern == "cell_grid":
        # dark grid lines every eighth of the tile and a slight sheen between them
        yy, xx = xp.mgrid[0:size, 0:size]
        line = ((xx % (size // 8)) < max(2, size // 256)) | ((yy % (size // 8)) < max(2, size // 256))
        colour[line] *= 0.35
    rough = xp.clip(float(spec["roughness"]) + (height - 0.5) * 2.0 * float(spec["roughness_variation"]), 0.02, 1.0).astype(xp.float32)
    metallic = xp.full((size, size), float(spec["metallic"]), dtype=xp.float32)
    normal = height_to_normal(height, float(spec["normal_strength"]) * 4.0, xp)
    ao = xp.clip(0.85 + 0.15 * value_noise(rng, size, octaves=3, base=6, xp=xp), 0.0, 1.0).astype(xp.float32)
    maps = {"basecolor": linear_to_srgb(colour, xp).astype(xp.float32), "roughness": rough, "metallic": metallic, "normal": normal, "ao": ao}
    return {name: to_host(xp, array) for name, array in maps.items()}


def write_map(path: Path, array: np.ndarray, *, compression: int) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)
    image = Image.fromarray(data if data.ndim == 3 else data, mode="RGB" if data.ndim == 3 else "L")
    temporary = path.with_suffix(".partial.png")
    image.save(temporary, format="PNG", compress_level=compression)
    temporary.replace(path)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path), "width": int(data.shape[1]), "height": int(data.shape[0]), "channels": int(data.shape[2]) if data.ndim == 3 else 1}


# ---------------------------------------------------------------------------------------------------------------------
# authoring


def blackbody_linear_rgb(kelvin: float) -> tuple[float, float, float]:
    """Linear sRGB of a blackbody at the given temperature, normalised to unit maximum; the CIE 1931 matching is integrated over 380 to 780 nm."""
    wavelengths_nm = np.arange(380.0, 781.0, 5.0)
    metres = wavelengths_nm * 1e-9
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    radiance = (2 * h * c**2 / metres**5) / (np.exp(h * c / (metres * k * kelvin)) - 1.0)
    # Wyman, Sloan and Shirley (2013) analytic fit of the CIE 1931 2 degree observer
    def g(x, mu, s1, s2):
        s = np.where(x < mu, s1, s2)
        return np.exp(-0.5 * ((x - mu) / s) ** 2)

    xbar = 1.056 * g(wavelengths_nm, 599.8, 37.9, 31.0) + 0.362 * g(wavelengths_nm, 442.0, 16.0, 26.7) - 0.065 * g(wavelengths_nm, 501.1, 20.4, 26.2)
    ybar = 0.821 * g(wavelengths_nm, 568.8, 46.9, 40.5) + 0.286 * g(wavelengths_nm, 530.9, 16.3, 31.1)
    zbar = 1.217 * g(wavelengths_nm, 437.0, 11.8, 36.0) + 0.681 * g(wavelengths_nm, 459.0, 26.0, 13.8)
    xyz = np.array([(radiance * bar).sum() for bar in (xbar, ybar, zbar)])
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(m @ xyz, 0.0, None)
    rgb = rgb / rgb.max()
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def unit_luminance(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """The same chromaticity scaled to a Rec. 709 luminance of one, so a colour times a luminance carries that luminance."""
    y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return (rgb[0] / y, rgb[1] / y, rgb[2] / y)


def author_family(stage: Usd.Stage, looks_root: str, family: str, spec: dict[str, Any], base_linear: list[float], textures: dict[str, dict[str, Any]], texture_prefix: str, provenance: dict[str, Any]) -> UsdShade.Material:
    """One Material with the mdl variant (OmniPBR, OmniPBR_ClearCoat or OmniSurface) and the preview fallback, textured in both."""
    model = spec["model"]
    rough = float(spec["roughness"])
    metallic = float(spec["metallic"])
    rel = {channel: f"{texture_prefix}/{record['path']}" for channel, record in textures.items()}
    if model == "glass":
        # OmniSurfaceBase in the pinned Isaac 6.1.0 image: specular transmission with a refracting (not thin-walled) solid, no diffuse lobe
        module, identifier = "OmniSurface.mdl", "OmniSurface"
        inputs = [
            ("diffuse_reflection_weight", Sdf.ValueTypeNames.Float, 0.0),
            ("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*base_linear)),
            ("metalness", Sdf.ValueTypeNames.Float, metallic),
            # a uniform cover takes the configured roughness itself; OmniSurface reads a roughness image's alpha by default, which is 1 for an opaque map and frosts the glass
            ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, rough),
            ("specular_reflection_ior", Sdf.ValueTypeNames.Float, float(spec["ior"])),
            # OmniSurfaceBase zeroes the transmission weight unless this uniform is set
            ("enable_specular_transmission", Sdf.ValueTypeNames.Bool, True),
            ("specular_transmission_weight", Sdf.ValueTypeNames.Float, float(spec["transmission"])),
            ("specular_transmission_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*base_linear)),
            ("thin_walled", Sdf.ValueTypeNames.Bool, False),
        ]
    elif model == "anisotropic":
        module, identifier = "OmniSurface.mdl", "OmniSurface"
        inputs = [
            ("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*base_linear)),
            ("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["basecolor"])),
            ("metalness", Sdf.ValueTypeNames.Float, metallic),
            ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, rough),
            ("specular_reflection_roughness_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["roughness"])),
            # OmniImage alpha_red: the roughness sits in the map's grey channel; the default mode reads alpha, 1 for an opaque map
            ("specular_reflection_roughness_image_alpha_mode", Sdf.ValueTypeNames.Int, 1),
            ("specular_reflection_anisotropy", Sdf.ValueTypeNames.Float, float(spec["anisotropy"])),
            ("geometry_normal_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["normal"])),
            ("geometry_normal_strength", Sdf.ValueTypeNames.Float, float(spec["normal_strength"])),
        ]
    else:
        module = "OmniPBR_ClearCoat.mdl" if model == "clearcoat" else "OmniPBR.mdl"
        identifier = "OmniPBR_ClearCoat" if model == "clearcoat" else "OmniPBR"
        inputs = [
            ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*base_linear)),
            ("diffuse_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["basecolor"])),
            ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, rough),
            ("reflectionroughness_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["roughness"])),
            ("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 1.0),
            ("metallic_constant", Sdf.ValueTypeNames.Float, metallic),
            ("metallic_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["metallic"])),
            ("metallic_texture_influence", Sdf.ValueTypeNames.Float, 1.0),
            ("normalmap_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["normal"])),
            ("bump_factor", Sdf.ValueTypeNames.Float, 1.0),
            ("ao_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel["ao"])),
            ("ao_to_diffuse", Sdf.ValueTypeNames.Float, 1.0),
            ("enable_emission", Sdf.ValueTypeNames.Bool, False),
        ]
        if spec.get("emission"):
            emission = spec["emission"]
            colour = blackbody_linear_rgb(float(emission["colour_temperature_k"]))
            if "luminance_cd_m2" in emission:
                # OmniPBRBase feeds emissive_intensity to a diffuse EDF as radiant exitance, so a Lambertian luminance L is an exitance of pi L (OmniSurfaceBase applies the same pi in its nit mode)
                colour = unit_luminance(colour)
                intensity = math.pi * float(emission["luminance_cd_m2"])
            else:
                intensity = float(emission.get("intensity", knob("OBS_INSPECTOR_LENS_EMISSIVE_INTENSITY", 40.0)))
            inputs = [row for row in inputs if row[0] != "enable_emission"] + [
                ("enable_emission", Sdf.ValueTypeNames.Bool, True),
                ("emissive_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*colour)),
                ("emissive_intensity", Sdf.ValueTypeNames.Float, intensity),
            ]
        if model == "clearcoat":
            inputs += [
                ("enable_clearcoat", Sdf.ValueTypeNames.Bool, True),
                ("clearcoat_weight", Sdf.ValueTypeNames.Float, float(spec["clearcoat"])),
                ("clearcoat_reflection_roughness", Sdf.ValueTypeNames.Float, float(spec["clearcoat_roughness"])),
            ]
    path = f"{looks_root}/{family}"
    material = material_lib.author_material(stage, path, mdl_module=module, mdl_identifier=identifier, mdl_inputs=inputs, preview_color=tuple(base_linear), preview_roughness=rough, preview_metallic=metallic)
    # colour spaces on the texture inputs of the mdl variant
    vset = material.GetPrim().GetVariantSets().GetVariantSet(material_lib.VARIANT_SET)
    vset.SetVariantSelection(material_lib.MDL_VARIANT)
    with vset.GetVariantEditContext():
        shader = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/MdlSurface"))
        for name, channel in (("diffuse_texture", "basecolor"), ("diffuse_reflection_color_image", "basecolor"), ("reflectionroughness_texture", "roughness"), ("specular_reflection_roughness_image", "roughness"), ("metallic_texture", "metallic"), ("normalmap_texture", "normal"), ("geometry_normal_image", "normal"), ("ao_texture", "ao")):
            attr = shader.GetInput(name)
            if attr:
                attr.GetAttr().SetColorSpace(CHANNEL_SPACES[channel])
    # textured preview fallback
    vset.SetVariantSelection(material_lib.PREVIEW_VARIANT)
    with vset.GetVariantEditContext():
        preview = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/PreviewSurface"))
        reader = UsdShade.Shader.Define(stage, f"{path}/PreviewUV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel, target, out_type in (("basecolor", "diffuseColor", Sdf.ValueTypeNames.Float3), ("roughness", "roughness", Sdf.ValueTypeNames.Float), ("metallic", "metallic", Sdf.ValueTypeNames.Float), ("normal", "normal", Sdf.ValueTypeNames.Float3)):
            tex = UsdShade.Shader.Define(stage, f"{path}/Preview_{channel}")
            tex.CreateIdAttr("UsdUVTexture")
            file_input = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
            file_input.Set(Sdf.AssetPath(rel[channel]))
            file_input.GetAttr().SetColorSpace(CHANNEL_SPACES[channel])
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            if channel == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            output = "rgb" if out_type == Sdf.ValueTypeNames.Float3 else "r"
            tex.CreateOutput(output, out_type)
            preview.CreateInput(target, out_type).ConnectToSource(tex.ConnectableAPI(), output)
        if model == "clearcoat":
            preview.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(spec["clearcoat"]))
            preview.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(spec["clearcoat_roughness"]))
        if model == "glass":
            # UsdPreviewSurface has no transmission lobe; a low opacity with the glass IOR is its interchange approximation
            preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(spec["preview_opacity"]))
            preview.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(spec["ior"]))
        if spec.get("emission", {}).get("luminance_cd_m2") is not None:
            # the renderer reads a preview emissive colour as luminance in cd/m2
            glow = np.asarray(unit_luminance(blackbody_linear_rgb(float(spec["emission"]["colour_temperature_k"])))) * float(spec["emission"]["luminance_cd_m2"])
            preview.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*glow.tolist()))
    vset.SetVariantSelection(material_lib.MDL_VARIANT)
    prim = material.GetPrim()
    prim.CreateAttribute("material:mdlModule", Sdf.ValueTypeNames.String).Set(module)
    prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(rough)
    prim.CreateAttribute("material:roughnessIsConfigured", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("material:basis", Sdf.ValueTypeNames.String).Set(str(spec["basis"]))
    prim.CreateAttribute("material:appearanceModel", Sdf.ValueTypeNames.String).Set(model)
    for key, value in provenance.items():
        prim.CreateAttribute(f"material:{key}", Sdf.ValueTypeNames.String).Set(str(value))
    return material


def author_material_set(stage: Usd.Stage, looks_root: str, output_dir: Path, config_path: Path, *, resolution: int, atlas_resolution: int, texture_prefix: str = "./textures", luminances: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Generate every family's textures under output_dir/textures and author the materials under looks_root; an emitting family that names a luminance source takes its luminance from the geometry derivation passed in."""
    started = time.perf_counter()
    config = effective_configuration(config_path)
    measured = measured_colours(config)
    textures_dir = Path(output_dir) / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)
    seed = int(knob("DT_SEED", int(config["seed"])))
    xp, device = array_module()
    records: dict[str, Any] = {}
    texture_rows: list[dict[str, Any]] = []
    synthesis_s = 0.0
    print(f"[MATERIALS start] families={len(config['families'])} resolution={resolution} atlas={atlas_resolution} seed={seed} device={device} out={textures_dir}", flush=True)
    for family, spec in config["families"].items():
        t0 = time.perf_counter()
        source = spec.get("emission", {}).get("luminance_source")
        if source is not None:
            if source not in (luminances or {}):
                raise ValueError(f"material family {family} takes its luminance from {source!r}, which the asset build did not derive")
            spec = {**spec, "emission": {**spec["emission"], "luminance_cd_m2": float(luminances[source]["luminance_cd_m2"])}}
        if spec["base_linear"] == "measured":
            base = measured[family]["rgb_linear"]
            provenance = {"colourSource": "measured", "opticalConstantsTable": measured[family]["table"], "derivedReflectance": measured[family]["derived_reflectance"], "measuredSourceLayer": measured[family]["source_layer"], "measuredSourceLayerSha256": measured[family]["source_layer_sha256"]}
        else:
            base = [float(c) for c in spec["base_linear"]]
            provenance = {"colourSource": "appearance_assumption"}
        size = atlas_resolution if spec.get("atlas") else resolution
        t_synth = time.perf_counter()
        maps = texture_set(family, spec, base, size=size, seed=seed, font_path=config["font"], xp=xp)
        synthesis_s += time.perf_counter() - t_synth
        written = {}
        for channel, array in maps.items():
            record = write_map(textures_dir / f"{family.lower()}_{channel}.png", array, compression=int(config["png_compression"]))
            record.update({"family": family, "channel": channel, "color_space": CHANNEL_SPACES[channel]})
            written[channel] = record
            texture_rows.append(record)
        author_family(stage, looks_root, family, spec, base, written, texture_prefix, provenance)
        records[family] = {"model": spec["model"], "base_linear": base, "roughness": float(spec["roughness"]), "metallic": float(spec["metallic"]), "resolution": size, "textures": {c: r["path"] for c, r in written.items()}, "provenance": provenance, "basis": spec["basis"]}
        if source is not None:
            records[family]["emission"] = {"luminance_source": source, **luminances[source]}
        print(f"[MATERIALS family] name={family} model={spec['model']} size={size} maps={len(written)} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
    summary = {"schema": SCHEMA, "config": str(config_path), "config_sha256": sha256(config_path), "looks_root": looks_root, "resolution": resolution, "atlas_resolution": atlas_resolution, "seed": seed, "device": device, "synthesis_s": round(synthesis_s, 2), "families": records, "textures": texture_rows, "measured": measured, "elapsed_s": round(time.perf_counter() - started, 2)}
    print(f"[MATERIALS done] families={len(records)} textures={len(texture_rows)} device={device} synthesis_s={summary['synthesis_s']} elapsed_s={summary['elapsed_s']}", flush=True)
    return summary
