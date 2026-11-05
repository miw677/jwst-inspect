"""Prepare a stage for Hydra Storm: the image's USD build reads no OpenEXR, so the star dome is converted to Radiance HDR and rebound in a wrapper."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux

# Hio in the image's omni.usd.libs registers Hio_StbImage alone: bmp, jpg, jpeg, png, tga, hdr (its hio plugInfo.json)
STORM_TEXTURE_FORMATS = (".bmp", ".jpg", ".jpeg", ".png", ".tga", ".hdr")
CHUNK_ROWS = 512
# Storm's colour output is float16, whose ceiling (65504) the 132,100 lux sun exceeds on a lit diffuse surface, so every
# light is scaled by this power of two in the wrapper and the capture scales colour back; shading is linear in intensity
EXPOSURE_OFFSET_STOPS = float(os.environ.get("DT_STORM_EXPOSURE_OFFSET_STOPS", "-16"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def unreadable_textures(stage: Usd.Stage) -> list[dict[str, str]]:
    """Every image-valued attribute whose file Storm's image reader on this build cannot open; shader implementation assets (info:*, such as an MDL module) are not images and are skipped."""
    found = []
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset or attribute.GetName().startswith("info:"):
                continue
            value = attribute.Get()
            if value and value.path and Path(value.path).suffix.lower() not in STORM_TEXTURE_FORMATS:
                found.append({"prim": str(prim.GetPath()), "attribute": attribute.GetName(), "path": value.resolvedPath or value.path})
    return found


def convert_to_hdr(source: Path, cache_dir: Path) -> dict[str, Any]:
    """Convert an image to Radiance HDR at its full size with OpenImageIO, measuring the RGBE round trip over every row."""
    import OpenImageIO as oiio

    source_sha = _sha256(source)
    out = cache_dir / f"{source.stem}_{source_sha[:12]}.hdr"
    record_path = out.with_suffix(".json")
    if out.exists() and record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        print(f"[STORM texture cache hit] path={out} source_sha256={source_sha[:12]} age_h={(time.time() - out.stat().st_mtime) / 3600:.2f}", flush=True)
        return record
    started = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[STORM texture convert] source={source} bytes={source.stat().st_size:,} to={out}", flush=True)
    image = oiio.ImageBuf(str(source))
    spec = image.spec()
    if image.has_error:
        raise RuntimeError(f"OpenImageIO could not read {source}: {image.geterror()}")
    rgb = oiio.ImageBufAlgo.channels(image, (0, 1, 2)) if spec.nchannels > 3 else image
    temporary = out.with_suffix(".tmp.hdr")
    if not rgb.write(str(temporary)):
        raise RuntimeError(f"OpenImageIO could not write {temporary}: {rgb.geterror()}")
    temporary.replace(out)
    written = oiio.ImageBuf(str(out))
    worst_relative, sum_relative, counted = 0.0, 0.0, 0
    for top in range(0, spec.height, CHUNK_ROWS):
        roi = oiio.ROI(0, spec.width, top, min(spec.height, top + CHUNK_ROWS), 0, 1, 0, 3)
        a = np.asarray(rgb.get_pixels(oiio.FLOAT, roi), dtype=np.float64)
        b = np.asarray(written.get_pixels(oiio.FLOAT, roi), dtype=np.float64)
        significant = np.abs(a) > 1e-6
        if significant.any():
            relative = np.abs(b[significant] - a[significant]) / np.abs(a[significant])
            worst_relative = max(worst_relative, float(relative.max()))
            sum_relative += float(relative.sum())
            counted += int(significant.sum())
    record = {
        "source": str(source), "source_sha256": source_sha, "source_bytes": source.stat().st_size,
        "source_format": spec.format.__str__(), "width": spec.width, "height": spec.height, "channels_source": spec.nchannels,
        "derived": str(out), "derived_sha256": _sha256(out), "derived_bytes": out.stat().st_size, "encoding": "Radiance RGBE",
        "roundtrip_relative_error": {"max": worst_relative, "mean": sum_relative / counted if counted else None, "samples": counted, "threshold_abs": 1e-6},
        "reader": f"OpenImageIO {oiio.__version__}", "elapsed_s": round(time.perf_counter() - started, 1),
        "reason": "the image's Hio registers no OpenEXR reader, so Storm refuses the release dome texture",
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[STORM texture done] {out.name} {spec.width}x{spec.height} bytes={record['derived_bytes']:,} roundtrip_max_rel={worst_relative:.4g} mean_rel={record['roundtrip_relative_error']['mean']:.4g} elapsed_s={record['elapsed_s']}", flush=True)
    return record


def author_storm_stage(base_stage: Path, out_usda: Path, *, cache_dir: Path, exposure_offset_stops: float = EXPOSURE_OFFSET_STOPS) -> dict[str, Any]:
    """Wrap a stage so every texture Storm cannot read is rebound to a converted copy and every light sits inside float16, carrying the base's units and up axis."""
    base = Usd.Stage.Open(str(base_stage))
    if base is None:
        raise RuntimeError(f"stage did not open: {base_stage}")
    unreadable = unreadable_textures(base)
    conversions = []
    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.subLayerPaths.append(str(base_stage))
    layer.defaultPrim = base.GetRootLayer().defaultPrim
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, UsdGeom.GetStageMetersPerUnit(base))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, UsdGeom.GetStageUpAxis(base))
    for entry in unreadable:
        record = convert_to_hdr(Path(entry["path"]), cache_dir)
        spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(entry["prim"]))
        spec.specifier = Sdf.SpecifierOver
        attribute = Sdf.AttributeSpec(spec, entry["attribute"], Sdf.ValueTypeNames.Asset)
        attribute.default = Sdf.AssetPath(record["derived"])
        conversions.append({**entry, **record})
    scale = 2.0 ** exposure_offset_stops
    lights = []
    for prim in base.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI) and not prim.IsA(UsdLux.BoundableLightBase) and not prim.IsA(UsdLux.NonboundableLightBase):
            continue
        intensity = UsdLux.LightAPI(prim).GetIntensityAttr()
        original = float(intensity.Get()) if intensity and intensity.Get() is not None else 1.0
        spec = Sdf.CreatePrimInLayer(layer, prim.GetPath())
        spec.specifier = Sdf.SpecifierOver
        attribute = Sdf.AttributeSpec(spec, "inputs:intensity", Sdf.ValueTypeNames.Float)
        attribute.default = original * scale
        lights.append({"prim": str(prim.GetPath()), "type": prim.GetTypeName(), "intensity": original, "storm_intensity": original * scale})
    layer.customLayerData = {"dt:stormWrapper": {"base": str(base_stage), "rebound": len(conversions), "exposureOffsetStops": exposure_offset_stops, "lights": len(lights)}}
    layer.Save()
    check = Usd.Stage.Open(str(out_usda))
    remaining = unreadable_textures(check)
    if remaining:
        raise RuntimeError(f"the Storm wrapper still carries unreadable textures: {remaining}")
    return {"path": str(out_usda), "base": str(base_stage), "rebound": conversions, "exposure_offset_stops": exposure_offset_stops, "radiance_scale": 1.0 / scale, "lights": lights, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(check), "up_axis": str(UsdGeom.GetStageUpAxis(check))}
