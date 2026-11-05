"""Source shader parameters to UsdPreviewSurface inputs, reading each authoring format's documented defaults for keys the file omits, and height maps to tangent-space normal maps."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from dtlib import surface_detail as sd


class UnsupportedShader(ValueError):
    """A recovered shader type the defaults file does not describe; its material stays unresolved."""


@dataclass(frozen=True)
class SurfaceInputs:
    """The constant inputs a library material carries, each with where its value came from."""

    shader_type: str
    source: str
    colour: tuple[float, float, float]
    roughness: float
    metallic: float
    specular: tuple[float, float, float] | None
    bases: dict[str, str]


def load_defaults(path: Path) -> dict[str, Any]:
    """Read the cited source-format defaults and refuse a shader type that names an undeclared source."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if int(payload.get("schema", 0)) != 1:
        raise ValueError(f"{path} declares schema {payload.get('schema')}, expected 1")
    for name, body in payload["shader_types"].items():
        if body.get("source") not in payload["sources"]:
            raise ValueError(f"{path}: shader type {name} names source {body.get('source')}, not declared")
    return payload


def _scalar(value: Any) -> float:
    return float(value[0] if isinstance(value, list | tuple) else value)


def _triple(value: Any) -> tuple[float, float, float]:
    values = [float(v) for v in (value if isinstance(value, list | tuple) else [value] * 3)]
    return (values[0], values[1], values[2])


def _read(parameters: dict[str, Any], entry: dict[str, Any], convert: Any) -> tuple[Any, str]:
    if "constant" in entry:
        return convert(entry["constant"]), "model_constant"
    value = parameters.get(entry["key"])
    if value is None:
        return convert(entry["default"]), "format_default"
    return convert(value), "authored"


def surface_inputs(record: dict[str, Any], defaults: dict[str, Any]) -> SurfaceInputs:
    """The colour, roughness, metallic and specular a recovered material carries, each marked authored, format default or model constant."""
    shader_type = str(record.get("shader_type", ""))
    body = defaults["shader_types"].get(shader_type)
    if body is None:
        raise UnsupportedShader(f"shader type {shader_type!r} of {record.get('shading_group')} has no conversion in the defaults file")
    parameters = record.get("shader_parameters", {})
    colour, colour_basis = _read(parameters, body["colour"], _triple)
    roughness, roughness_basis = _read(parameters, body["roughness"], _scalar)
    metallic, metallic_basis = _read(parameters, body["metallic"], _scalar)
    specular, specular_basis = (None, "absent")
    if "specular" in body:
        specular, specular_basis = _read(parameters, body["specular"], _triple)
    return SurfaceInputs(shader_type, body["source"], colour, roughness, metallic, specular, {"colour": colour_basis, "roughness": roughness_basis, "metallic": metallic_basis, "specular": specular_basis})


def is_reflection_image(image: str, pattern: str) -> bool:
    """True for a reflection-environment image, which is a lighting capture and never a height field."""
    return bool(re.search(pattern, Path(image).name))


def height_map_to_normal(source: Path, destination: Path, *, p99_tilt_deg: float, max_channel_spread: float) -> dict[str, Any]:
    """Convert a grayscale height map to a tangent-space normal map whose 99th-percentile tilt is the declared angle; refuse a map with colour content or no relief."""
    rgb = np.asarray(Image.open(source).convert("RGB"), dtype=np.float64) / 255.0
    spread = float(np.percentile(rgb.max(axis=-1) - rgb.min(axis=-1), 99))
    if spread > max_channel_spread:
        raise ValueError(f"{source} carries colour (99th-percentile channel spread {spread:.4f} against {max_channel_spread}); a height map is grayscale")
    height = rgb.mean(axis=-1)
    gy, gx = np.gradient(height)
    slope = np.hypot(gx, gy)
    p99 = float(np.percentile(slope, 99))
    if p99 <= 0.0:
        raise ValueError(f"height map {source} has no relief to convert")
    strength = float(np.tan(np.radians(p99_tilt_deg)) / p99)
    normal = sd.height_to_normal(height, strength)
    sd.write_png(destination, normal)
    tilt = np.degrees(np.arccos(np.clip(sd.decode_normal(normal)[..., 2], -1.0, 1.0)))
    return {"source": source.name, "normal_map": destination.name, "channel_spread": spread, "slope_p99_per_px": p99, "strength": strength, "tilt_p50_deg": float(np.percentile(tilt, 50)), "tilt_p99_deg": float(np.percentile(tilt, 99))}
