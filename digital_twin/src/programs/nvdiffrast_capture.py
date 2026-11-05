#!/usr/bin/env python
"""Render views of a stage through nvdiffrast's CUDA rasterizer with classic raster shading, the independent rasterizing lane of the G1-27 study.

Runs in the pinned raster-nvdiffrast environment (environment/raster-nvdiffrast.requirements.lock) on the allocated
device. Primary visibility is rasterized; shading is the UsdPreviewSurface model the stage's preview variant
declares (Lambert diffuse and a GGX specular lobe with Schlick Fresnel, metallic or specular workflow, colour,
roughness, metallic and tangent-space normal textures), lit by the stage's distant lights with no bounce light, no
reflections of the scene and no ambient term. Each distant light is read whole: intensity, exposure, colour and colour
temperature, its diffuse and specular multipliers, its angular size and normalize as the reference path tracer reads
them, and its shadow switch. A light with an angle is a disc: exact disc irradiance for diffuse, the disc's closest
point with an energy-normalized lobe for specular, and percentage-closer soft shadows sized by blocker distance. That
is the classic rasterization model the R2P comparison sets against the path tracer; every simplification, every
light input it does not model and every light type it does not render is named in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "nvdiffrast_capture_v1"
SSAA = int(os.environ.get("DT_NVDR_SSAA", "2"))
SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_SHADOW_MAP_PX", "8192"))
SHADOW_BIAS_TEXELS = float(os.environ.get("DT_NVDR_SHADOW_BIAS_TEXELS", "1.5"))
MIN_ROUGHNESS = float(os.environ.get("DT_NVDR_MIN_ROUGHNESS", "0.01"))
SHADOW_IMAGE_PX = int(os.environ.get("DT_NVDR_SHADOW_IMAGE_PX", "2048"))
PCSS_BLOCKER_TAPS = int(os.environ.get("DT_NVDR_PCSS_BLOCKER_TAPS", "32"))
PCSS_FILTER_TAPS = int(os.environ.get("DT_NVDR_PCSS_FILTER_TAPS", "64"))
# receiver-plane depth slope cap, so a surface edge-on to the light does not push its own taps to infinite depth
PCSS_MAX_SLOPE = float(os.environ.get("DT_NVDR_PCSS_MAX_SLOPE", "8"))
PCSS_BACKEND = os.environ.get("DT_NVDR_PCSS_BACKEND", "triton")
PCSS_BLOCK = int(os.environ.get("DT_NVDR_PCSS_BLOCK", "256"))
DISTANT_NORMALIZE_RULE = os.environ.get("DT_NVDR_DISTANT_NORMALIZE", "rtx")
# the omni:rtx:usdluxVersion from which the RTX build reads normalize and scales a distant light's intensity
RTX_USDLUX_VERSION = int(os.environ.get("DT_NVDR_RTX_USDLUX_VERSION", "2505"))
# irradiance at normal incidence per unit intensity of a normalized or zero-angle distant light under that version
RTX_USDLUX_IRRADIANCE_SCALE = float(os.environ.get("DT_NVDR_RTX_USDLUX_IRRADIANCE_SCALE", repr(1.0 / math.pi)))
DISC_SPECULAR = os.environ.get("DT_NVDR_DISC_SPECULAR", "rtx")
DISC_LOBE_K = float(os.environ.get("DT_NVDR_DISC_LOBE_K", "0.9"))
UNMODELLED_LIGHTS = os.environ.get("DT_NVDR_UNMODELLED_LIGHTS", "record")
# a bound material without a UsdPreviewSurface (an MDL-only material, as a flattened stage leaves) shades as grey displayColor clay
FALLBACK_MATERIALS = os.environ.get("DT_NVDR_FALLBACK_MATERIALS", "refuse")
TANGENT_FRAME = os.environ.get("DT_NVDR_TANGENT_FRAME", "vertex")
NORMAL_MAP_FILTER = os.environ.get("DT_NVDR_NORMAL_MAP_FILTER", "linear-mipmap-linear")
# azimuth steps of a tessellated implicit surface (Cube, Sphere, Cylinder, Cone, Capsule, Plane); a cylinder's chord error is radius (1 - cos(pi / steps))
IMPLICIT_SEGMENTS = int(os.environ.get("DT_NVDR_IMPLICIT_SEGMENTS", "64"))
# shaped point lights render through a calibration measured on the RTX lamp photometry fixture (lamp_photometry_v1); an uncalibrated cone is refused
SPOT_CALIBRATION = os.environ.get("DT_NVDR_SPOT_CALIBRATION", "")
SPOT_SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_SPOT_SHADOW_MAP_PX", "4096"))
SPOT_SHADOW_MARGIN_DEG = float(os.environ.get("DT_NVDR_SPOT_SHADOW_MARGIN_DEG", "2.0"))
SPOT_SHADOW_BIAS_M = float(os.environ.get("DT_NVDR_SPOT_SHADOW_BIAS_M", "0.02"))
SPOT_SIGNATURE_TOLERANCE = float(os.environ.get("DT_NVDR_SPOT_SIGNATURE_TOLERANCE", "1e-4"))
DEFAULT_IOR = 1.5
INV_PI = 1.0 / math.pi
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
LIGHT_INPUTS_MODELLED = (
    "inputs:intensity", "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature",
    "inputs:diffuse", "inputs:specular", "inputs:angle", "inputs:normalize", "inputs:shadow:enable",
)
# the calibration is per authored lumen of a point-like emitter, so a spot's radius and normalize do not enter its rendering
SPOT_INPUTS_MODELLED = (
    "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature", "inputs:diffuse", "inputs:specular",
    "inputs:shaping:cone:angle", "inputs:shaping:cone:softness", "inputs:shadow:enable",
)


def rtx_versioned(usdlux_version: int | None) -> bool:
    """Whether the RTX build reads a light under its versioned UsdLux semantics."""
    return usdlux_version is not None and usdlux_version >= RTX_USDLUX_VERSION


def normalize_scale(angle_deg: float, normalize: bool, usdlux_version: int | None, rule: str = DISTANT_NORMALIZE_RULE) -> tuple[float, str]:
    """The factor from a DistantLight's intensity times two to its exposure to its irradiance at normal incidence, with the reading that gave it."""
    if rule not in ("rtx", "usdlux", "irradiance"):
        raise ValueError(f"DT_NVDR_DISTANT_NORMALIZE={rule!r} is not one of rtx, usdlux, irradiance")
    if rule == "irradiance" or (rule == "rtx" and not rtx_versioned(usdlux_version)):
        return 1.0, "irradiance"
    base = RTX_USDLUX_IRRADIANCE_SCALE if rule == "rtx" else 1.0
    if angle_deg <= 0.0 or normalize:
        return base, "irradiance" if base == 1.0 else "irradiance, versioned scale"
    # the intensity is the disc's radiance, and a uniform disc of angular radius s delivers pi sin^2 s of it at normal incidence
    return base * math.pi * math.sin(math.radians(angle_deg) / 2.0) ** 2, "radiance" if base == 1.0 else "radiance, versioned scale"


def disc_specular_model(usdlux_version: int | None, mode: str = DISC_SPECULAR) -> str:
    """How a light with an angle shapes the specular lobe: a lobe widened by the disc, or the disc itself against the lobe."""
    if mode not in ("rtx", "lobe", "disc"):
        raise ValueError(f"DT_NVDR_DISC_SPECULAR={mode!r} is not one of rtx, lobe, disc")
    if mode != "rtx":
        return mode
    return "disc" if rtx_versioned(usdlux_version) else "lobe"


def disc_cosine_factor(torch: Any, cos_theta: Any, sin_half: float) -> Any:
    """Irradiance from a uniform disc over its irradiance at normal incidence, exact through the horizon, max(cos, 0) for a point source."""
    if sin_half <= 0.0:
        return cos_theta.clamp(min=0.0)
    s2 = sin_half * sin_half
    c = cos_theta.clamp(-1.0, 1.0)
    sin_t = torch.sqrt((1.0 - c * c).clamp(min=1e-12))
    x = math.sqrt(1.0 / s2 - 1.0)
    y = (-x * c / sin_t).clamp(-1.0, 1.0)
    sty = sin_t * torch.sqrt((1.0 - y * y).clamp(min=0.0))
    partial = ((c * torch.acos(y) - x * sty) * s2 + torch.atan(sty / x)) / (math.pi * s2)
    return torch.where(c * c > s2, c.clamp(min=0.0), partial.clamp(min=0.0))


def disc_specular_direction(torch: Any, reflected: Any, toward: Any, sin_half: float, cos_half: float) -> Any:
    """The direction inside the light's disc closest to the mirror direction: the mirror direction itself when it falls inside."""
    along = (reflected * toward).sum(-1, keepdim=True)
    side = reflected - along * toward
    edge = cos_half * toward + sin_half * side / torch.linalg.norm(side, dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.where(along >= cos_half, reflected, torch.nn.functional.normalize(edge, dim=-1))


def disc_lobe_alpha(torch: Any, alpha: Any, n_dot_v: Any, sin_half: float) -> Any:
    """The GGX alpha widened by the disc's half-vector radius, additively because the closest-point direction itself widens the lobe by that radius, so a mirror reflects the disc at its radiance."""
    return torch.clamp(alpha + sin_half / (2.0 * torch.sqrt(n_dot_v)), max=1.0)


def widened_lobe_alpha(torch: Any, alpha: Any, sin_half: float, k: float = DISC_LOBE_K) -> Any:
    """The GGX alpha of a lobe widened by a light's angular radius, in quadrature with the material's own."""
    return torch.clamp(torch.sqrt(alpha * alpha + (k * sin_half) ** 2), max=1.0)


def vogel_disc(count: int) -> list[tuple[float, float]]:
    """Points spread uniformly over the unit disc by the golden angle."""
    return [(math.sqrt((k + 0.5) / count) * math.cos(k * GOLDEN_ANGLE), math.sqrt((k + 0.5) / count) * math.sin(k * GOLDEN_ANGLE)) for k in range(count)]


try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _pcf(depth, x, y, reference, size, live):
        """Bilinear percentage-closer fraction of the map at texel coordinates that does not occlude the reference depths; a texel off the map occludes nothing."""
        x0 = tl.floor(x).to(tl.int32)
        y0 = tl.floor(y).to(tl.int32)
        wx = x - x0.to(tl.float32)
        wy = y - y0.to(tl.float32)
        x1 = x0 + 1
        y1 = y0 + 1
        ina = (x0 >= 0) & (x0 < size)
        inb = (x1 >= 0) & (x1 < size)
        jna = (y0 >= 0) & (y0 < size)
        jnb = (y1 >= 0) & (y1 < size)
        s00 = tl.load(depth + y0 * size + x0, mask=live & ina & jna, other=2.0)
        s10 = tl.load(depth + y0 * size + x1, mask=live & inb & jna, other=2.0)
        s01 = tl.load(depth + y1 * size + x0, mask=live & ina & jnb, other=2.0)
        s11 = tl.load(depth + y1 * size + x1, mask=live & inb & jnb, other=2.0)
        return ((1 - wx) * (1 - wy) * (reference <= s00).to(tl.float32) + wx * (1 - wy) * (reference <= s10).to(tl.float32)
                + (1 - wx) * wy * (reference <= s01).to(tl.float32) + wx * wy * (reference <= s11).to(tl.float32))

    @triton.jit
    def _pcss_kernel(depth, fx_ptr, fy_ptr, z_ptr, sa_ptr, sb_ptr, turn_ptr, blocker_taps, filter_taps, out_ptr, n, size, to_texel, radius, tan_half, bias, texel,
                     BLOCKERS: tl.constexpr, FILTERS: tl.constexpr, BLOCK: tl.constexpr):
        """Percentage-closer soft shadows for a block of points in one pass: cone-consistent blocker search, then the penumbra-sized filter."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = offs < n
        fx = tl.load(fx_ptr + offs, mask=live, other=0.0)
        fy = tl.load(fy_ptr + offs, mask=live, other=0.0)
        z = tl.load(z_ptr + offs, mask=live, other=0.0)
        sa = tl.load(sa_ptr + offs, mask=live, other=0.0)
        sb = tl.load(sb_ptr + offs, mask=live, other=0.0)
        turn = tl.load(turn_ptr + offs, mask=live, other=0.0)
        cos_t = tl.cos(turn)
        sin_t = tl.sin(turn)
        search = tl.maximum((z + 1.0) * radius * tan_half, texel)
        found = tl.zeros([BLOCK], dtype=tl.float32)
        total = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.range(0, BLOCKERS):
            px = tl.load(blocker_taps + 2 * k)
            py = tl.load(blocker_taps + 2 * k + 1)
            da = (px * cos_t - py * sin_t) * search
            db = (px * sin_t + py * cos_t) * search
            ix = libdevice.rint(fx + da * to_texel).to(tl.int32)
            iy = libdevice.rint(fy + db * to_texel).to(tl.int32)
            on_map = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
            stored = tl.load(depth + iy * size + ix, mask=live & on_map, other=2.0)
            inside = tl.sqrt(px * px + py * py) * search <= tl.maximum(z - stored, 0.0) * radius * tan_half
            blocks = (stored < z + sa * da + sb * db - bias) & inside
            found += blocks.to(tl.float32)
            total += tl.where(blocks, stored, 0.0)
        penumbra = tl.maximum(z - total / tl.maximum(found, 1.0), 0.0) * radius * tan_half
        soft = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.range(0, FILTERS):
            px = tl.load(filter_taps + 2 * k)
            py = tl.load(filter_taps + 2 * k + 1)
            da = (px * cos_t - py * sin_t) * penumbra
            db = (px * sin_t + py * cos_t) * penumbra
            soft += _pcf(depth, fx + da * to_texel, fy + db * to_texel, z + sa * da + sb * db - bias, size, live)
        hard = _pcf(depth, fx, fy, z - bias, size, live)
        visibility = tl.where((found > 0) & (penumbra >= texel), soft / FILTERS, hard)
        tl.store(out_ptr + offs, visibility, mask=live)



def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length; zero rows stay zero."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def world_normals(values: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Normals carried to world space by the inverse transpose of the linear part, for USD's row vectors (p' = p M), so they stay perpendicular to the transformed surface."""
    return np.asarray(values, dtype=np.float64) @ np.linalg.inv(np.asarray(matrix, dtype=np.float64)[:3, :3]).T


def corner_tangents(positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Per-corner (x, y, z, handedness) tangent frames from area-weighted dP/du and dP/dv summed per shared vertex and UV orientation, orthogonal to each corner's normal; zeros where st gives no tangent."""
    p = np.asarray(positions, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    usable = np.isfinite(det) & (area > 0) & (np.abs(det) > 1e-8 * ((d1 * d1).sum(1) + (d2 * d2).sum(1)))
    orientation = np.where(det < 0, -1.0, 1.0)[:, None]
    weight = np.where(usable, area, 0.0)[:, None]
    face_u = _unit((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * orientation) * weight
    face_v = _unit((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * orientation) * weight
    keys = np.asarray(vertices, dtype=np.int64) * 2 + (orientation > 0)
    shared, inverse = np.unique(keys.reshape(-1), return_inverse=True)
    inverse = inverse.reshape(-1)
    sum_u, sum_v = np.zeros((len(shared), 3)), np.zeros((len(shared), 3))
    np.add.at(sum_u, inverse, np.repeat(face_u, 3, axis=0))
    np.add.at(sum_v, inverse, np.repeat(face_v, 3, axis=0))
    normal = _unit(np.asarray(normals, dtype=np.float64).reshape(-1, 3))
    raw = sum_u[inverse]
    tangent = raw - normal * (raw * normal).sum(1, keepdims=True)
    valid = np.linalg.norm(tangent, axis=1) > 1e-6 * np.linalg.norm(raw, axis=1)
    tangent = np.where(valid[:, None], _unit(tangent), 0.0)
    side = (np.cross(normal, tangent) * sum_v[inverse]).sum(1)
    handedness = np.where(valid, np.where(side < 0, -1.0, 1.0), 0.0)
    return np.concatenate([tangent, handedness[:, None]], axis=1).reshape(len(p), 3, 4).astype(np.float32)


def _axis_frame(axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The unit axis of an implicit surface and two perpendicular directions with u x v = axis."""
    eye = np.eye(3)
    a = {"X": 0, "Y": 1, "Z": 2}[str(axis)]
    return eye[a], eye[(a + 1) % 3], eye[(a + 2) % 3]


def _revolve(profiles: list[list[tuple[float, float, float, float]]], axis: str, segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points, face counts, indices and per-point normals of meridian profiles (radius, height, normal radial, normal axial) turned about an axis, one quad strip per profile segment."""
    a, u, v = _axis_frame(axis)
    theta = np.arange(segments) * (2.0 * math.pi / segments)
    radial = np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v
    points, normals, indices, base = [], [], [], 0
    for profile in profiles:
        rows = np.asarray(profile, dtype=np.float64)
        points.append((rows[:, 0, None, None] * radial[None] + rows[:, 1, None, None] * a).reshape(-1, 3))
        normals.append(_unit((rows[:, 2, None, None] * radial[None] + rows[:, 3, None, None] * a).reshape(-1, 3)))
        ring = np.arange(len(rows) - 1)[:, None] * segments
        k = np.arange(segments)[None]
        quad = np.stack([ring + k, ring + (k + 1) % segments, ring + segments + (k + 1) % segments, ring + segments + k], axis=-1).reshape(-1, 4)
        indices.append(quad + base)
        base += len(rows) * segments
    faces = np.concatenate(indices)
    return np.concatenate(points), np.full(len(faces), 4, dtype=np.int64), faces.reshape(-1), np.concatenate(normals)


def implicit_surface(prim: Any, segments: int = IMPLICIT_SEGMENTS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """An implicit UsdGeom surface as polygons with outward per-point normals in the prim's own space, or None for a prim that is not one or whose shape the arm does not tessellate."""
    from pxr import UsdGeom

    get = lambda name: prim.GetAttribute(name).Get()  # noqa: E731
    if prim.IsA(UsdGeom.Cube):
        h = float(get("size")) / 2.0
        points, normals, indices = [], [], []
        for axis in "XYZ":
            a, u, v = _axis_frame(axis)
            for sign in (1.0, -1.0):
                corners = [sign * h * a + h * (cu * u + cv * v) for cu, cv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                indices.append(np.arange(4) + len(points) if sign > 0 else np.arange(4)[::-1] + len(points))
                points.extend(corners)
                normals.extend([sign * a] * 4)
        faces = np.stack(indices)
        return np.asarray(points), np.full(len(faces), 4, dtype=np.int64), faces.reshape(-1), np.asarray(normals)
    if prim.IsA(UsdGeom.Sphere):
        r = float(get("radius"))
        phi = np.linspace(-math.pi / 2.0, math.pi / 2.0, max(segments // 2, 2) + 1)
        return _revolve([[(r * math.cos(p), r * math.sin(p), math.cos(p), math.sin(p)) for p in phi]], "Z", segments)
    if prim.IsA(UsdGeom.Plane):
        a, u, v = _axis_frame(get("axis"))
        w, length = float(get("width")) / 2.0, float(get("length")) / 2.0
        points = np.asarray([cu * w * u + cv * length * v for cu, cv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        return points, np.array([4], dtype=np.int64), np.arange(4), np.repeat(a[None], 4, axis=0)
    axis = get("axis")
    h = float(get("height")) / 2.0
    if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Cylinder_1) or prim.IsA(UsdGeom.Cone):
        if prim.IsA(UsdGeom.Cone):
            rb, rt = float(get("radius")), 0.0
        elif prim.IsA(UsdGeom.Cylinder_1):
            rb, rt = float(get("radiusBottom")), float(get("radiusTop"))
        else:
            rb = rt = float(get("radius"))
        # the side's outward normal leans toward the axis by the slope of its meridian
        nr, nz = 2.0 * h, rb - rt
        profiles = [[(0.0, -h, 0.0, -1.0), (rb, -h, 0.0, -1.0)], [(rb, -h, nr, nz), (rt, h, nr, nz)]]
        if rt > 0.0:
            profiles.append([(rt, h, 0.0, 1.0), (0.0, h, 0.0, 1.0)])
        return _revolve(profiles, axis, segments)
    if prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Capsule_1):
        if prim.IsA(UsdGeom.Capsule_1) and float(get("radiusBottom")) != float(get("radiusTop")):
            return None
        r = float(get("radius")) if prim.IsA(UsdGeom.Capsule) else float(get("radiusBottom"))
        cap = np.linspace(0.0, math.pi / 2.0, max(segments // 4, 2) + 1)
        meridian = [(r * math.cos(-p), -h + r * math.sin(-p), math.cos(p), -math.sin(p)) for p in cap[::-1]]
        meridian += [(r * math.cos(p), h + r * math.sin(p), math.cos(p), math.sin(p)) for p in cap]
        return _revolve([meridian], axis, segments)
    return None


def source_is_srgb(space: str | None, path: str) -> tuple[bool, str]:
    """Whether a UsdUVTexture decodes its file as sRGB under the UsdPreviewSurface sourceColorSpace rule, with the reason."""
    if space == "sRGB":
        return True, "sRGB"
    if space == "raw":
        return False, "raw"
    if path.lower().endswith(".exr"):
        return False, "auto: floating-point file"
    from PIL import Image

    # auto: the file's own colour metadata decides, and without any an 8-bit image with three or four channels is sRGB
    with Image.open(path) as image:
        mode, info = image.mode, dict(image.info)
    if "srgb" in info or "icc_profile" in info:
        return True, "auto: sRGB metadata"
    if info.get("gamma") is not None:
        gamma = float(info["gamma"])
        return abs(gamma - 1.0 / 2.2) < abs(gamma - 1.0), f"auto: gamma {gamma:g}"
    return mode in ("RGB", "RGBA", "P"), f"auto: {mode} without colour metadata"


def mip_chain(texture: Any) -> list[Any]:
    """Mip levels 1, 2, ... of a [1, H, W, C] texture down to 1 x 1, each the 2 x 2 box average of the level above, sizes halving and rounding down as nvdiffrast checks a custom mip stack."""
    import torch

    levels, level = [], texture
    while level.shape[1] > 1 or level.shape[2] > 1:
        kernel = (2 if level.shape[1] > 1 else 1, 2 if level.shape[2] > 1 else 1)
        level = torch.nn.functional.avg_pool2d(level.permute(0, 3, 1, 2), kernel).permute(0, 2, 3, 1).contiguous()
        levels.append(level)
    return levels


def perturb_normal(normal: Any, tangent: Any, handedness: Any, texel: Any) -> Any:
    """Shading normals from decoded tangent-space texels: the interpolated tangent made orthogonal to the normal, the bitangent the handedness times normal x tangent; a pixel without a usable tangent keeps its normal."""
    import torch

    along = tangent - normal * (tangent * normal).sum(-1, keepdim=True)
    length = along.norm(dim=-1, keepdim=True)
    along = along / length.clamp(min=1e-12)
    sign = torch.where(handedness < 0, -1.0, 1.0)[:, None]
    across = torch.linalg.cross(normal, along) * sign
    perturbed = along * texel[:, 0:1] + across * texel[:, 1:2] + normal * texel[:, 2:3]
    size = perturbed.norm(dim=-1, keepdim=True)
    valid = (length > 1e-6) & (size > 1e-6) & torch.isfinite(perturbed).all(-1, keepdim=True)
    return torch.where(valid, perturbed / size.clamp(min=1e-12), normal)


def write_buffer(stem: Path, array: np.ndarray, *, compress: bool) -> Path:
    """Write one buffer as .npy, or as a compressed .npz holding it under 'array' when asked; the digest is always of the array itself."""
    if compress:
        path = stem.with_suffix(".npz")
        np.savez_compressed(path, array=array)
        return path
    path = stem.with_suffix(".npy")
    np.save(path, array)
    return path


def run_digest(path: Path) -> str:
    """sha256 of a file on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class TextureRef:
    path: str
    output: str
    scale: tuple[float, float, float, float]
    bias: tuple[float, float, float, float]
    srgb: bool
    colour_space: str = ""


def _input_value(shader: Any, name: str, default: Any) -> tuple[Any, TextureRef | None]:
    """A UsdPreviewSurface input as a constant, or the UsdUVTexture it is connected to."""
    from pxr import UsdShade

    shader_input = shader.GetInput(name)
    if not shader_input:
        return default, None
    if shader_input.HasConnectedSource():
        source, output, _ = shader_input.GetConnectedSource()
        texture = UsdShade.Shader(source.GetPrim())
        if texture.GetIdAttr().Get() == "UsdUVTexture":
            file_input = texture.GetInput("file")
            asset = file_input.Get() if file_input else None
            if asset is None:
                return default, None

            def vec(input_name: str, fallback: tuple[float, ...]) -> tuple[float, ...]:
                value = texture.GetInput(input_name).Get() if texture.GetInput(input_name) else None
                return tuple(float(v) for v in value) if value is not None else fallback

            space = texture.GetInput("sourceColorSpace").Get() if texture.GetInput("sourceColorSpace") else "auto"
            path = asset.resolvedPath or asset.path
            srgb, reason = source_is_srgb(space, path)
            return default, TextureRef(path, str(output), vec("scale", (1.0, 1.0, 1.0, 1.0)), vec("bias", (0.0, 0.0, 0.0, 0.0)), srgb, reason)
        return default, None
    value = shader_input.Get()
    return (default if value is None else value), None


def _material(shader: Any) -> dict[str, Any]:
    """The UsdPreviewSurface parameters the raster lane shades with, constants and textures apart."""
    fields = {
        "diffuseColor": (0.18, 0.18, 0.18), "emissiveColor": (0.0, 0.0, 0.0), "specularColor": (0.0, 0.0, 0.0),
        "roughness": 0.5, "metallic": 0.0, "opacity": 1.0, "ior": DEFAULT_IOR, "useSpecularWorkflow": 0, "normal": (0.0, 0.0, 1.0),
        "clearcoat": 0.0,
    }
    material: dict[str, Any] = {"textures": {}}
    for name, default in fields.items():
        value, texture = _input_value(shader, name, default)
        material[name] = tuple(float(v) for v in value) if isinstance(value, tuple | list) or hasattr(value, "__len__") else float(value)
        if texture is not None:
            material["textures"][name] = texture
    return material


def extract(stage_path: Path) -> dict[str, Any]:
    """Every visible rendered mesh of the composed stage, de-indexed to triangle corners in world space, with materials, labels and lights."""
    from pxr import Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    positions, normals, tangents, uvs, has_uv, material_ids, instance_ids, casters = [], [], [], [], [], [], [], []
    materials: list[dict[str, Any]] = []
    material_index: dict[str, int] = {}
    instances: list[dict[str, Any]] = []
    classes: dict[str, int] = {}
    skipped: dict[str, int] = {"invisible": 0, "purpose": 0, "no_points": 0, "implicit_untessellated": 0}
    implicit_counts: dict[str, int] = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        is_mesh = prim.IsA(UsdGeom.Mesh)
        if not is_mesh and not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            skipped["invisible"] += 1
            continue
        if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            skipped["purpose"] += 1
            continue
        if is_mesh:
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            normal_values, interpolation = mesh.GetNormalsAttr().Get(), mesh.GetNormalsInterpolation()
            primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
            if primvar and primvar.HasAuthoredValue():
                normal_values, interpolation = primvar.ComputeFlattened(), primvar.GetInterpolation()
            left_handed = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        else:
            surface = implicit_surface(prim)
            if surface is None:
                skipped["implicit_untessellated"] += 1
                continue
            points, counts, indices, normal_values = surface
            interpolation, left_handed = UsdGeom.Tokens.vertex, False
            implicit_counts[prim.GetTypeName()] = implicit_counts.get(prim.GetTypeName(), 0) + 1
        if points is None or counts is None or indices is None or not len(points) or not len(counts) or not len(indices):
            skipped["no_points"] += 1
            continue
        points = np.asarray(points, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int64)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.c_[points, np.ones(len(points))] @ matrix
        world = world[:, :3] / world[:, 3:4]
        # fan triangulation over corner indices, so face-varying data indexes the same corners
        offsets = np.r_[0, np.cumsum(counts)[:-1]]
        corner_list, face_list = [], []
        for face, (start, count) in enumerate(zip(offsets, counts, strict=True)):
            for k in range(1, int(count) - 1):
                corner_list.append((start, start + k, start + k + 1))
                face_list.append(face)
        if not corner_list:
            continue
        corners = np.asarray(corner_list, dtype=np.int64)
        faces = np.asarray(face_list, dtype=np.int64)
        tri_pos = world[indices[corners]]
        if normal_values is not None and len(normal_values):
            values = world_normals(normal_values, matrix)
            if interpolation == UsdGeom.Tokens.faceVarying:
                tri_n = values[corners]
            elif interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                tri_n = values[indices[corners]]
            elif interpolation == UsdGeom.Tokens.uniform:
                tri_n = np.repeat(values[faces][:, None, :], 3, axis=1)
            else:
                tri_n = np.broadcast_to(values[0], tri_pos.shape).copy()
        else:
            face_normal = np.cross(tri_pos[:, 1] - tri_pos[:, 0], tri_pos[:, 2] - tri_pos[:, 0])
            tri_n = np.repeat(face_normal[:, None, :], 3, axis=1)
        if left_handed:
            tri_n = -tri_n
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st") if is_mesh else None
        st_rows = None
        if st and st.HasAuthoredValue():
            st_values, st_interp = np.asarray(st.ComputeFlattened(), dtype=np.float64), st.GetInterpolation()
            if st_interp == UsdGeom.Tokens.faceVarying:
                tri_uv, st_rows = st_values[corners], corners
            elif st_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                tri_uv, st_rows = st_values[indices[corners]], indices[corners]
            else:
                tri_uv = np.zeros((len(corners), 3, 2))
            uv_flag = 1.0
        else:
            tri_uv = np.zeros((len(corners), 3, 2))
            uv_flag = 0.0
        key = _register_material(prim, prim, materials, material_index)
        tri_material = np.full(len(corners), material_index[key], dtype=np.int64)
        subset_materials = []
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            subset_key = _register_material(prim, subset.GetPrim(), materials, material_index)
            in_subset = np.isin(faces, np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64))
            tri_material[in_subset] = material_index[subset_key]
            subset_materials.append({"subset": str(subset.GetPath()), "material": subset_key, "triangles": int(in_subset.sum())})
        for index in np.unique(tri_material):
            materials[int(index)]["triangles"] += int((tri_material == index).sum())
        tri_tangent = np.zeros((len(corners), 3, 4), dtype=np.float32)
        if st_rows is not None and any("normal" in materials[int(index)]["textures"] for index in np.unique(tri_material)):
            # corners that share a mesh point and its st value share one tangent frame
            rows = np.c_[indices[corners].reshape(-1, 1), tri_uv.reshape(-1, 2) + 0.0]
            _, vertices = np.unique(rows, axis=0, return_inverse=True)
            tri_tangent = corner_tangents(tri_pos, tri_n, tri_uv, vertices.reshape(corners.shape))
        labels = prim.GetAttribute("semantics:labels:class").Get() if prim.GetAttribute("semantics:labels:class") else None
        label = str(labels[0]) if labels else "UNLABELLED"
        if label not in classes:
            classes[label] = len(classes) + 1
        instance = len(instances)
        # RTX's per-prim primvar; a prim that sets it is left out of the shadow map exactly as RTX leaves it out of shadow rays
        no_cast = UsdGeom.PrimvarsAPI(prim).GetPrimvar("doNotCastShadows")
        casts = not (no_cast and no_cast.HasAuthoredValue() and bool(no_cast.Get()))
        instances.append({"prim": str(prim.GetPath()), "class": label, "material": key, "subset_materials": subset_materials, "triangles": int(len(corners)), "casts_shadows": casts})
        casters.append(np.full(len(corners), casts))
        positions.append(tri_pos)
        normals.append(tri_n)
        tangents.append(tri_tangent)
        uvs.append(tri_uv)
        has_uv.append(np.full(len(corners), uv_flag))
        material_ids.append(tri_material)
        instance_ids.append(np.full(len(corners), instance))
    lights, unmodelled_lights = [], []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if prim.IsA(UsdLux.DistantLight):
            lights.append(_distant_light(prim, cache))
        elif (prim.IsA(UsdLux.SphereLight) or prim.IsA(UsdLux.DiskLight)) and prim.HasAPI(UsdLux.ShapingAPI):
            lights.append(_spot_light(prim, cache))
        else:
            unmodelled_lights.append(_unmodelled_light(prim))
    if not positions:
        raise RuntimeError(f"no visible rendered mesh in {stage_path}; skipped {skipped}")
    return {
        "positions": np.concatenate(positions).astype(np.float32),
        "normals": np.concatenate(normals).astype(np.float32),
        "tangents": np.concatenate(tangents).astype(np.float32),
        "uvs": np.concatenate(uvs).astype(np.float32),
        "has_uv": np.concatenate(has_uv).astype(np.float32),
        "material_ids": np.concatenate(material_ids).astype(np.int64),
        "instance_ids": np.concatenate(instance_ids).astype(np.int64),
        "casts_shadows": np.concatenate(casters).astype(bool),
        "materials": materials, "instances": instances, "classes": classes, "lights": lights, "unmodelled_lights": unmodelled_lights, "skipped": skipped, "implicit": implicit_counts,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
    }


def _plain(value: Any) -> Any:
    """A USD attribute value as JSON can hold it."""
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "__len__") and not isinstance(value, str):
        return [_plain(v) for v in value]
    return value if isinstance(value, bool | int | float | str) or value is None else str(value)


def _authored_inputs(prim: Any) -> dict[str, Any]:
    """Every input the light authors, by name."""
    return {attr.GetName(): _plain(attr.Get()) for attr in prim.GetAttributes() if attr.GetName().startswith("inputs:") and attr.HasAuthoredValue()}


def _distant_light(prim: Any, cache: Any) -> dict[str, Any]:
    """One DistantLight read whole: direction, irradiance at normal incidence in linear RGB, multipliers, disc size and shadow switch, with any input it does not model."""
    from pxr import UsdLux

    light = UsdLux.DistantLight(prim)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    toward = matrix[2, :3] / np.linalg.norm(matrix[2, :3])
    intensity = float(light.GetIntensityAttr().Get())
    exposure = float(light.GetExposureAttr().Get())
    color = np.asarray(light.GetColorAttr().Get(), dtype=np.float64)
    temperature = None
    if bool(light.GetEnableColorTemperatureAttr().Get()):
        temperature = float(light.GetColorTemperatureAttr().Get())
        color = color * np.asarray(UsdLux.BlackbodyTemperatureAsRgb(temperature), dtype=np.float64)
    angle = float(light.GetAngleAttr().Get())
    normalize_attr = light.GetNormalizeAttr()
    normalize = bool(normalize_attr.Get())
    version_attr = prim.GetAttribute("omni:rtx:usdluxVersion")
    version = int(version_attr.Get()) if version_attr and version_attr.HasAuthoredValue() else None
    scale, reading = normalize_scale(angle, normalize, version)
    shadow_attr = prim.GetAttribute("inputs:shadow:enable")
    shadow_enable = bool(shadow_attr.Get()) if shadow_attr and shadow_attr.HasAuthoredValue() else True
    authored = _authored_inputs(prim)
    half = math.radians(max(angle, 0.0)) / 2.0
    return {
        "prim": str(prim.GetPath()), "toward_light": toward.tolist(),
        "irradiance": (intensity * 2.0 ** exposure * scale * color).tolist(),
        "intensity": intensity, "exposure": exposure, "color": color.tolist(), "color_temperature_k": temperature,
        "diffuse": float(light.GetDiffuseAttr().Get()), "specular": float(light.GetSpecularAttr().Get()),
        "angle_deg": angle, "half_angle_rad": half, "normalize": normalize, "normalize_authored": normalize_attr.HasAuthoredValue(),
        "usdlux_version": version, "normalize_rule": DISTANT_NORMALIZE_RULE, "intensity_reading": reading, "normalize_scale": scale,
        "specular_model": disc_specular_model(version) if angle > 0.0 else "point", "lobe_k": DISC_LOBE_K,
        "shadow_enable": shadow_enable,
        "authored_inputs": authored, "ignored_inputs": {name: value for name, value in authored.items() if name not in LIGHT_INPUTS_MODELLED},
    }


def _unmodelled_light(prim: Any) -> dict[str, Any]:
    """A light type the arm does not render, with whether it would light a surface at all."""
    authored = _authored_inputs(prim)
    get = lambda name, fallback: prim.GetAttribute(name).Get() if prim.GetAttribute(name) else fallback  # noqa: E731
    lights_surfaces = float(get("inputs:intensity", 1.0) or 0.0) != 0.0 and (float(get("inputs:diffuse", 1.0)) != 0.0 or float(get("inputs:specular", 1.0)) != 0.0)
    return {"prim": str(prim.GetPath()), "type": prim.GetTypeName(), "lights_surfaces": lights_surfaces, "authored_inputs": authored}


def _spot_light(prim: Any, cache: Any) -> dict[str, Any]:
    """One shaped point light (a SphereLight or DiskLight with ShapingAPI): position, beam axis, cone, photometric power, colour authoring, multipliers and shadow switch, with any input it does not model."""
    from pxr import Gf, UsdLux

    light = UsdLux.LightAPI(prim)
    shaping = UsdLux.ShapingAPI(prim)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    axis = -matrix[2, :3] / np.linalg.norm(matrix[2, :3])
    schemas = prim.GetMetadata("apiSchemas")
    photometric = bool(schemas) and "PhotometricAreaLightAPI" in list(schemas.GetAddedOrExplicitItems())
    power = prim.GetAttribute("photometric:power").Get() if photometric and prim.GetAttribute("photometric:power") else None
    temperature = float(prim.GetAttribute("inputs:colorTemperature").Get()) if prim.GetAttribute("inputs:enableColorTemperature") and prim.GetAttribute("inputs:enableColorTemperature").Get() else None
    color = np.asarray(light.GetColorAttr().Get() or Gf.Vec3f(1, 1, 1), dtype=np.float64)
    shadow_attr = prim.GetAttribute("inputs:shadow:enable")
    authored = _authored_inputs(prim)
    return {
        "prim": str(prim.GetPath()), "kind": "spot", "position": matrix[3, :3].tolist(), "axis": axis.tolist(), "cone_deg": float(shaping.GetShapingConeAngleAttr().Get()), "softness": float(shaping.GetShapingConeSoftnessAttr().Get() or 0.0),
        "photometric_power_lm": float(power) if power is not None else None, "exposure": float(light.GetExposureAttr().Get() or 0.0), "color": color.tolist(), "color_temperature_k": temperature, "treat_as_point": bool(prim.GetAttribute("treatAsPoint").Get()),
        "diffuse": float(light.GetDiffuseAttr().Get()), "specular": float(light.GetSpecularAttr().Get()),
        "shadow_enable": bool(shadow_attr.Get()) if shadow_attr and shadow_attr.HasAuthoredValue() else True,
        "authored_inputs": authored, "ignored_inputs": {name: value for name, value in authored.items() if name not in SPOT_INPUTS_MODELLED},
    }


def load_spot_calibration(path: str) -> dict[str, Any]:
    """The RTX spot calibration record (rtx-spot-calibration-v1) a lamp photometry run wrote; refused when absent."""
    if not path:
        raise RuntimeError("the stage carries shaped point lights and DT_NVDR_SPOT_CALIBRATION names no calibration record; the raster lane does not guess their intensity")
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema") != "rtx-spot-calibration-v1" or not record.get("entries"):
        raise RuntimeError(f"{path} is not an rtx-spot-calibration-v1 record with entries")
    record["path"] = path
    return record


def match_spot_calibration(record: dict[str, Any], light: dict[str, Any]) -> dict[str, Any]:
    """The calibration entry measured for one cone angle, softness and colour authoring, refused when that light was never measured."""
    def close(a: float | None, b: float | None) -> bool:
        return (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) <= SPOT_SIGNATURE_TOLERANCE * max(1.0, abs(float(b))))

    for entry in record["entries"]:
        if close(entry["cone_deg"], light["cone_deg"]) and close(entry["softness"], light["softness"]) and close(entry.get("color_temperature_k"), light["color_temperature_k"]) and all(close(a, b) for a, b in zip(entry["authored_color"], light["color"], strict=True)):
            return entry
    raise RuntimeError(f"no RTX calibration for {light['prim']} (cone {light['cone_deg']}, softness {light['softness']}, colour temperature {light['color_temperature_k']}, colour {light['color']}) in {record['path']}; measured: {[(e['cone_deg'], e['softness'], e.get('color_temperature_k'), e['authored_color']) for e in record['entries']]}")


def _material_fallback(color: tuple[float, float, float]) -> dict[str, Any]:
    return {"diffuseColor": tuple(float(c) for c in color), "emissiveColor": (0.0, 0.0, 0.0), "specularColor": (0.0, 0.0, 0.0), "roughness": 0.5, "metallic": 0.0, "opacity": 1.0, "ior": DEFAULT_IOR, "useSpecularWorkflow": 0.0, "normal": (0.0, 0.0, 1.0), "clearcoat": 0.0, "textures": {}}


def fallback_materials(scene: dict[str, Any], policy: str = FALLBACK_MATERIALS) -> dict[str, int]:
    """Triangles per bound material that has no UsdPreviewSurface, refused unless the policy records them."""
    if policy not in ("refuse", "record"):
        raise ValueError(f"DT_NVDR_FALLBACK_MATERIALS={policy!r} is not refuse or record")
    fallback = {material["path"]: material["triangles"] for material in scene["materials"] if material["source"].startswith("fallback") and material["triangles"]}
    for path, triangles in fallback.items():
        print(f"[NVDR fallback material] material={path} triangles={triangles:,} shaded_as=displayColor policy={policy}", flush=True)
    if fallback and policy == "refuse":
        raise RuntimeError(f"{len(fallback)} bound materials carry no UsdPreviewSurface and would shade {sum(fallback.values()):,} triangles as grey displayColor: {sorted(fallback)[:8]}; select the preview variant before flattening a stage, or set DT_NVDR_FALLBACK_MATERIALS=record to render them as clay")
    return fallback


def _register_material(mesh_prim: Any, binding_prim: Any, materials: list[dict[str, Any]], material_index: dict[str, int]) -> str:
    """Key of the material bound to the mesh or one of its GeomSubsets, added once; a binding with no UsdPreviewSurface shades as the mesh's displayColor and is marked a fallback."""
    from pxr import UsdGeom, UsdShade

    bound, _ = UsdShade.MaterialBindingAPI(binding_prim).ComputeBoundMaterial()
    key = str(bound.GetPath()) if bound else "__display_color__"
    if key not in material_index:
        shader = bound.ComputeSurfaceSource()[0] if bound else None
        if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            spec = _material(shader)
            spec["source"] = "UsdPreviewSurface"
        else:
            color = UsdGeom.Gprim(mesh_prim).GetDisplayColorAttr().Get()
            spec = _material_fallback(tuple(color[0]) if color else (0.18, 0.18, 0.18))
            spec["source"] = "fallback: bound material has no UsdPreviewSurface surface" if bound else "displayColor: no bound material"
        spec["path"] = key
        spec["triangles"] = 0
        material_index[key] = len(materials)
        materials.append(spec)
    return key


class Renderer:
    """The scene on the device and the raster pipeline over it."""

    def __init__(self, scene: dict[str, Any], device: Any) -> None:
        import nvdiffrast.torch as dr
        import torch
        from PIL import Image

        self.torch, self.dr, self.device = torch, dr, device
        self.context = dr.RasterizeCudaContext(device=device)
        triangles = scene["positions"].shape[0]
        self.triangles = triangles
        self.pos = torch.from_numpy(scene["positions"].reshape(-1, 3)).to(device)
        self.nrm = torch.from_numpy(scene["normals"].reshape(-1, 3)).to(device)
        self.tan = torch.from_numpy(scene["tangents"].reshape(-1, 4)).to(device)
        self.uv = torch.from_numpy(scene["uvs"].reshape(-1, 2)).to(device)
        self.tri = torch.arange(triangles * 3, dtype=torch.int32, device=device).reshape(-1, 3)
        self.tri_material = torch.from_numpy(scene["material_ids"]).to(device)
        self.tri_instance = torch.from_numpy(scene["instance_ids"]).to(device)
        self.tri_has_uv = torch.from_numpy(scene["has_uv"]).to(device)
        self.tri_shadow = self.tri[torch.from_numpy(scene["casts_shadows"]).to(device)].contiguous()
        instance_class = torch.tensor([scene["classes"][entry["class"]] for entry in scene["instances"]], dtype=torch.int64, device=device)
        self.tri_class = instance_class[self.tri_instance]
        materials = scene["materials"]
        self.materials = materials

        def column(name: str, width: int) -> Any:
            values = [m[name] if isinstance(m[name], tuple) else (m[name],) for m in materials]
            return torch.tensor([list(v)[:width] + [0.0] * (width - len(v)) for v in values], dtype=torch.float32, device=device)

        self.mat_diffuse, self.mat_emissive, self.mat_specular = column("diffuseColor", 3), column("emissiveColor", 3), column("specularColor", 3)
        self.mat_roughness, self.mat_metallic, self.mat_ior = column("roughness", 1)[:, 0], column("metallic", 1)[:, 0], column("ior", 1)[:, 0]
        self.mat_spec_workflow = column("useSpecularWorkflow", 1)[:, 0]
        if TANGENT_FRAME not in ("vertex", "screen"):
            raise ValueError(f"DT_NVDR_TANGENT_FRAME={TANGENT_FRAME!r} is not vertex or screen")
        if NORMAL_MAP_FILTER not in ("linear-mipmap-linear", "linear"):
            raise ValueError(f"DT_NVDR_NORMAL_MAP_FILTER={NORMAL_MAP_FILTER!r} is not linear-mipmap-linear or linear")
        self.textures: dict[str, Any] = {}
        self.normal_textures: dict[tuple[str, bool], dict[str, Any]] = {}
        self.texture_uses: list[tuple[int, str, TextureRef]] = []
        for index, material in enumerate(materials):
            for name, ref in material["textures"].items():
                if name == "normal":
                    if (ref.path, ref.srgb) not in self.normal_textures:
                        self.normal_textures[(ref.path, ref.srgb)] = self._normal_texture(ref)
                elif ref.path not in self.textures:
                    image = np.asarray(Image.open(ref.path).convert("RGBA"), dtype=np.float32) / 255.0
                    self.textures[ref.path] = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
                self.texture_uses.append((index, name, ref))
        self.lights = [light for light in scene["lights"] if light.get("kind", "distant") == "distant"]
        self.light_terms = [{
            "toward": torch.tensor(light["toward_light"], dtype=torch.float32, device=device),
            "irradiance": torch.tensor(light["irradiance"], dtype=torch.float32, device=device),
            "diffuse": float(light["diffuse"]), "specular": float(light["specular"]),
            "sin_half": math.sin(light["half_angle_rad"]), "cos_half": math.cos(light["half_angle_rad"]), "tan_half": math.tan(light["half_angle_rad"]),
            "specular_model": light["specular_model"],
        } for light in self.lights]
        self.instances = scene["instances"]
        self.stage_up = [0.0, 0.0, 1.0] if scene["up_axis"] == "Z" else [0.0, 1.0, 0.0]
        bounds = scene["positions"].reshape(-1, 3)
        self.bounds_min = torch.from_numpy(bounds.min(axis=0)).to(device)
        self.bounds_max = torch.from_numpy(bounds.max(axis=0)).to(device)
        self.blocker_taps = vogel_disc(PCSS_BLOCKER_TAPS)
        self.filter_taps = vogel_disc(PCSS_FILTER_TAPS)
        if PCSS_BACKEND not in ("triton", "torch"):
            raise ValueError(f"DT_NVDR_PCSS_BACKEND={PCSS_BACKEND!r} is not triton or torch")
        if PCSS_BACKEND == "triton" and triton is None:
            raise RuntimeError("DT_NVDR_PCSS_BACKEND=triton but triton does not import in this environment; the pinned raster environment carries it")
        self.blocker_tap_table = torch.tensor(self.blocker_taps, dtype=torch.float32, device=device).reshape(-1).contiguous()
        self.filter_tap_table = torch.tensor(self.filter_taps, dtype=torch.float32, device=device).reshape(-1).contiguous()
        self.shadow = [self._shadow_map(light) if light["shadow_enable"] else None for light in self.lights]
        spot_lights = [light for light in scene["lights"] if light.get("kind") == "spot"]
        self.spot_calibration = load_spot_calibration(SPOT_CALIBRATION) if spot_lights else None
        self.spots = [self._spot(light) for light in spot_lights]

    def _spot(self, light: dict[str, Any]) -> dict[str, Any]:
        """A shaped point light's on-axis intensity and angular profile from the RTX calibration, and its perspective shadow map."""
        torch = self.torch
        entry = match_spot_calibration(self.spot_calibration, light)
        if light["photometric_power_lm"] is None:
            raise RuntimeError(f"spot light {light['prim']} carries no photometric power; the calibration is per authored lumen")
        on_axis = float(entry["cd_per_lm"]) * light["photometric_power_lm"] * 2.0 ** light["exposure"]
        position = torch.tensor(light["position"], dtype=torch.float32, device=self.device)
        forward = torch.nn.functional.normalize(torch.tensor(light["axis"], dtype=torch.float32, device=self.device), dim=0)
        helper = torch.tensor([0.0, 0.0, 1.0], device=self.device) if abs(float(forward[2])) < 0.9 else torch.tensor([1.0, 0.0, 0.0], device=self.device)
        right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
        up = torch.linalg.cross(right, forward)
        # the map spans every angle the measured profile lights, so a point off it is one the spot does not reach
        support = max((deg for deg, rel in zip(entry["profile_deg"], entry["profile_rel"], strict=True) if rel > 0.0), default=0.0)
        half = math.radians(min(max(light["cone_deg"] + SPOT_SHADOW_MARGIN_DEG, support), 85.0))
        rel = self.pos - position
        x, y, z = rel @ right, rel @ up, rel @ forward
        corners = torch.stack([self.bounds_min, self.bounds_max])
        far = float(torch.linalg.norm(corners - position[None], dim=-1).max()) * 1.01
        near = max(far * 1e-6, 1e-3)
        clip = torch.stack([x / math.tan(half), y / math.tan(half), ((far + near) / (far - near)) * z - 2 * far * near / (far - near), z], dim=-1)
        rast, _ = self.dr.rasterize(self.context, clip[None].contiguous(), self.tri_shadow, resolution=[SPOT_SHADOW_MAP_PX, SPOT_SHADOW_MAP_PX])
        distance, _ = self.dr.interpolate(torch.linalg.norm(rel, dim=-1)[None, :, None].contiguous(), rast, self.tri_shadow)
        stored = torch.where(rast[0, ..., 3] > 0, distance[0, ..., 0], torch.full_like(distance[0, ..., 0], float("inf")))
        profile_deg = torch.tensor(entry["profile_deg"], dtype=torch.float32, device=self.device)
        profile_rel = torch.tensor(entry["profile_rel"], dtype=torch.float32, device=self.device)
        color = torch.tensor(entry["rendered_rgb"], dtype=torch.float32, device=self.device)
        if not light["shadow_enable"]:
            stored = torch.full_like(stored, float("inf"))
        return {"prim": light["prim"], "position": position, "forward": forward, "right": right, "up": up, "tan_half": math.tan(half), "distance": stored, "on_axis_cd": on_axis, "color": color, "profile_deg": profile_deg, "profile_rel": profile_rel, "calibration": entry,
                "diffuse": float(light["diffuse"]), "specular": float(light["specular"])}

    def _spot_visibility(self, spot: dict[str, Any], points: Any) -> Any:
        """Shadow-map visibility of world points from a spot light: lit when no caster lies nearer the light along the same ray."""
        torch = self.torch
        rel = points - spot["position"]
        z = rel @ spot["forward"]
        u = (rel @ spot["right"]) / (z.clamp(min=1e-6) * spot["tan_half"])
        v = (rel @ spot["up"]) / (z.clamp(min=1e-6) * spot["tan_half"])
        size = SPOT_SHADOW_MAP_PX
        xs = ((u * 0.5 + 0.5) * size).long().clamp(0, size - 1)
        ys = ((v * 0.5 + 0.5) * size).long().clamp(0, size - 1)
        inside = (z > 0) & (u.abs() <= 1) & (v.abs() <= 1)
        stored = spot["distance"][ys, xs]
        return (inside & (torch.linalg.norm(rel, dim=-1) <= stored + SPOT_SHADOW_BIAS_M)).float()

    def _spot_profile(self, spot: dict[str, Any], theta_deg: Any) -> Any:
        """Relative intensity at angles from the beam axis, linearly interpolated in the measured profile and zero beyond it."""
        torch = self.torch
        grid, values = spot["profile_deg"], spot["profile_rel"]
        index = torch.searchsorted(grid, theta_deg.contiguous()).clamp(1, len(grid) - 1)
        x0, x1 = grid[index - 1], grid[index]
        y0, y1 = values[index - 1], values[index]
        weight = ((theta_deg - x0) / (x1 - x0).clamp(min=1e-9)).clamp(0.0, 1.0)
        interpolated = y0 + weight * (y1 - y0)
        return torch.where(theta_deg > grid[-1], torch.zeros_like(interpolated), interpolated)

    def _shadow_map(self, light: dict[str, Any], casters: Any = None) -> dict[str, Any]:
        """An orthographic depth map from the light over the scene bounds, rasterized from the given casting triangles or all of them."""
        torch = self.torch
        casters = self.tri_shadow if casters is None else casters
        toward = torch.tensor(light["toward_light"], dtype=torch.float32, device=self.device)
        forward = -toward
        helper = torch.tensor([0.0, 0.0, 1.0], device=self.device) if abs(float(forward[2])) < 0.9 else torch.tensor([1.0, 0.0, 0.0], device=self.device)
        right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
        up = torch.linalg.cross(right, forward)
        centre = (self.bounds_min + self.bounds_max) / 2
        radius = float(torch.linalg.norm(self.bounds_max - self.bounds_min) / 2) * 1.01
        rel = self.pos - centre
        x, y, z = rel @ right, rel @ up, rel @ forward
        clip = torch.stack([x / radius, y / radius, z / radius, torch.ones_like(x)], dim=-1)
        rast, _ = self.dr.rasterize(self.context, clip[None].contiguous(), casters, resolution=[SHADOW_MAP_PX, SHADOW_MAP_PX])
        depth = torch.where(rast[0, ..., 3] > 0, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], 2.0))
        return {"right": right, "up": up, "forward": forward, "centre": centre, "radius": radius, "depth": depth, "texel_m": 2 * radius / SHADOW_MAP_PX}

    def _compare(self, shadow: dict[str, Any], fx: Any, fy: Any, reference: Any) -> Any:
        """Bilinear percentage-closer fraction of the shadow map at continuous texel coordinates that does not occlude the reference depths; a texel off the map occludes nothing."""
        torch = self.torch
        size = SHADOW_MAP_PX
        x0, y0 = torch.floor(fx).long(), torch.floor(fy).long()
        wx, wy = fx - x0, fy - y0
        total = torch.zeros_like(fx)
        for dx, dy, weight in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            xs, ys = x0 + dx, y0 + dy
            on_map = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
            stored = torch.where(on_map, shadow["depth"][ys.clamp(0, size - 1), xs.clamp(0, size - 1)], torch.full_like(fx, 2.0))
            total = total + weight * (reference <= stored).float()
        return total

    def _visibility(self, shadow: dict[str, Any], points: Any, term: dict[str, Any] | None = None, normal: Any = None, seed: Any = None) -> Any:
        """Shadow-map visibility of world points: 2x2 percentage-closer filtered for a point light, percentage-closer soft shadows sized by blocker distance for a disc."""
        torch = self.torch
        radius, texel, size = shadow["radius"], shadow["texel_m"], SHADOW_MAP_PX
        rel = points - shadow["centre"]
        u = (rel @ shadow["right"]) / radius
        v = (rel @ shadow["up"]) / radius
        z = (rel @ shadow["forward"]) / radius
        fx = (u * 0.5 + 0.5) * size - 0.5
        fy = (v * 0.5 + 0.5) * size - 0.5
        bias = SHADOW_BIAS_TEXELS * texel / radius
        hard = self._compare(shadow, fx, fy, z - bias)
        tan_half = 0.0 if term is None else term["tan_half"]
        # the widest penumbra any caster between the scene's light-side bound and the point could cast
        search_m = (z + 1.0) * radius * tan_half
        if tan_half <= 0.0 or normal is None or float(search_m.max()) < texel:
            return hard
        to_texel = 1.0 / texel
        facing = normal @ shadow["forward"]
        facing = torch.where(facing.abs() < 1e-6, torch.full_like(facing, -1e-6), facing)
        # depth change of the receiver's tangent plane per metre along the map axes, in map depth units
        slope_a = (-(normal @ shadow["right"]) / facing).clamp(-PCSS_MAX_SLOPE, PCSS_MAX_SLOPE) / radius
        slope_b = (-(normal @ shadow["up"]) / facing).clamp(-PCSS_MAX_SLOPE, PCSS_MAX_SLOPE) / radius
        # a per-point rotation of the tap pattern turns its banding into fine noise that supersampling averages; hashed, so it repeats exactly
        turn = ((seed * 2654435761) % (2**32)).float() * (2.0 * math.pi / 2**32) if seed is not None else torch.zeros_like(z)
        if PCSS_BACKEND == "triton":
            out = torch.empty_like(z)
            count = z.numel()
            grid = (triton.cdiv(count, PCSS_BLOCK),)
            _pcss_kernel[grid](shadow["depth"].contiguous(), fx.contiguous(), fy.contiguous(), z.contiguous(), slope_a.contiguous(), slope_b.contiguous(), turn.contiguous(),
                               self.blocker_tap_table, self.filter_tap_table, out, count, size, to_texel, radius, tan_half, bias, texel,
                               BLOCKERS=len(self.blocker_taps), FILTERS=len(self.filter_taps), BLOCK=PCSS_BLOCK)
            return out
        cos_t, sin_t = torch.cos(turn), torch.sin(turn)
        found = torch.zeros_like(z)
        depth_sum = torch.zeros_like(z)
        search_m = search_m.clamp(min=texel)
        for px, py in self.blocker_taps:
            da = (px * cos_t - py * sin_t) * search_m
            db = (px * sin_t + py * cos_t) * search_m
            ix, iy = torch.round(fx + da * to_texel).long(), torch.round(fy + db * to_texel).long()
            on_map = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
            stored = torch.where(on_map, shadow["depth"][iy.clamp(0, size - 1), ix.clamp(0, size - 1)], torch.full_like(z, 2.0))
            # a texel occludes part of the disc only inside the cone the disc subtends from the receiver at that texel's depth
            inside_cone = math.hypot(px, py) * search_m <= (z - stored).clamp(min=0.0) * radius * tan_half
            blocks = (stored < z + slope_a * da + slope_b * db - bias) & inside_cone
            found = found + blocks.float()
            depth_sum = depth_sum + torch.where(blocks, stored, torch.zeros_like(stored))
        blocker = depth_sum / found.clamp(min=1.0)
        penumbra_m = (z - blocker).clamp(min=0.0) * radius * tan_half
        soft = torch.zeros_like(z)
        for px, py in self.filter_taps:
            da = (px * cos_t - py * sin_t) * penumbra_m
            db = (px * sin_t + py * cos_t) * penumbra_m
            soft = soft + self._compare(shadow, fx + da * to_texel, fy + db * to_texel, z + slope_a * da + slope_b * db - bias)
        soft = soft / len(self.filter_taps)
        return torch.where((found > 0) & (penumbra_m >= texel), soft, hard)

    def _sample(self, ref: TextureRef, uv: Any) -> Any:
        """Bilinear, repeating texture lookup at USD st coordinates (origin bottom-left), scale and bias applied."""
        torch = self.torch
        image = self.textures[ref.path]
        wrapped = torch.remainder(uv, 1.0)
        grid = torch.stack([wrapped[:, 0] * 2 - 1, (1 - wrapped[:, 1]) * 2 - 1], dim=-1)[None, None]
        values = torch.nn.functional.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
        if ref.srgb:
            rgb = values[:, :3]
            values = torch.cat([torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4), values[:, 3:]], dim=-1)
        scale = torch.tensor(ref.scale, device=self.device)
        bias = torch.tensor(ref.bias, device=self.device)
        values = values * scale + bias
        channel = {"r": 0, "g": 1, "b": 2, "a": 3}.get(ref.output)
        return values[:, channel:channel + 1] if channel is not None else values[:, :3]

    def _normal_texture(self, ref: TextureRef) -> dict[str, Any]:
        """A normal texture as a [1, H, W, 3] device tensor with row 0 at the image's bottom so its v runs up like USD st, decoded before its mip chain is built as the GPU filters sRGB textures."""
        from PIL import Image

        if ref.output != "rgb":
            raise ValueError(f"a normal texture is read through its rgb output, not {ref.output!r}: {ref.path}")
        with Image.open(ref.path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        if ref.srgb:
            pixels = np.where(pixels <= 0.04045, pixels / 12.92, ((pixels + 0.055) / 1.055) ** 2.4).astype(np.float32)
        texture = self.torch.from_numpy(np.ascontiguousarray(pixels[::-1]))[None].to(self.device).contiguous()
        return {"tex": texture, "mip": mip_chain(texture) if NORMAL_MAP_FILTER == "linear-mipmap-linear" else [], "size": [int(pixels.shape[1]), int(pixels.shape[0])]}

    def _sample_normal(self, ref: TextureRef, st: Any, st_da: Any) -> Any:
        """Tangent-space normal texels at USD st, repeating, trilinear over the mip level the pixel's st footprint selects, scale and bias applied."""
        entry = self.normal_textures[(ref.path, ref.srgb)]
        uv = st.reshape(1, 1, -1, 2).contiguous()
        if entry["mip"]:
            values = self.dr.texture(entry["tex"], uv, uv_da=st_da.reshape(1, 1, -1, 4).contiguous(), mip=entry["mip"], filter_mode="linear-mipmap-linear", boundary_mode="wrap")[0, 0]
        else:
            values = self.dr.texture(entry["tex"], uv, filter_mode="linear", boundary_mode="wrap")[0, 0]
        return values * self.torch.tensor(ref.scale[:3], device=self.device) + self.torch.tensor(ref.bias[:3], device=self.device)

    @staticmethod
    def window_clip(clip: Any, window: tuple[int, int, int, int], width: int, height: int) -> Any:
        """Remap full-frame clip coordinates so one pixel window, given top row first, fills the viewport: an off-axis crop of the same projection."""
        x0, y0, w, h = window
        cx = -1.0 + (2 * x0 + w) / width
        # the rasterizer's rows run bottom first, so the window's top row y0 maps to the upper end of the ndc range
        cy = -1.0 + (2 * (height - y0) - h) / height
        out = clip.clone()
        out[:, 0] = (clip[:, 0] - cx * clip[:, 3]) / (w / width)
        out[:, 1] = (clip[:, 1] - cy * clip[:, 3]) / (h / height)
        return out

    @staticmethod
    def pixel_coords(clip: Any, width: int, height: int) -> Any:
        """Continuous image coordinates of clip-space points, x right and y down from the top-left corner, pixel centres at half-integers."""
        ndc = clip[:, :2] / clip[:, 3:4]
        x = (ndc[:, 0] + 1.0) * 0.5 * width
        y = height - (ndc[:, 1] + 1.0) * 0.5 * height
        return x, y

    def _clip(self, view: dict[str, Any], width: int, height: int, near: float, far: float) -> tuple[Any, Any, dict[str, float]]:
        torch = self.torch
        eye = np.asarray(view["position"], dtype=np.float64)
        target = np.asarray(view["look_at"], dtype=np.float64)
        up = np.asarray(view.get("up") or self.stage_up, dtype=np.float64)
        back = eye - target
        back /= np.linalg.norm(back)
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        true_up = np.cross(back, right)
        focal = float(view["focal_length_mm"])
        horizontal = float(view["horizontal_aperture_mm"])
        vertical = float(view.get("vertical_aperture_mm", horizontal * height / width))
        fx, fy = width * focal / horizontal, height * focal / vertical
        basis = torch.tensor(np.stack([right, true_up, back]), dtype=torch.float32, device=self.device)
        eye_t = torch.tensor(eye, dtype=torch.float32, device=self.device)
        cam = (self.pos - eye_t) @ basis.T
        x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]
        clip = torch.stack([(2 * fx / width) * x, (2 * fy / height) * y, ((far + near) / (near - far)) * z + (2 * far * near / (near - far)), -z], dim=-1)
        return clip, eye_t, {"fx": fx, "fy": fy, "cx": width / 2.0, "cy": height / 2.0, "focal_length_mm": focal, "horizontal_aperture_mm": horizontal, "vertical_aperture_mm": vertical}

    def render(self, view: dict[str, Any], width: int, height: int, near: float, far: float) -> dict[str, Any]:
        """One view: a pixel-centre geometry pass and a supersampled shading pass, each timed on the device."""
        torch, dr = self.torch, self.dr
        timings: dict[str, float] = {}
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push("rtx_render")
        clip, eye, intrinsics = self._clip(view, width, height, near, far)
        start.record()
        rast, _ = dr.rasterize(self.context, clip[None].contiguous(), self.tri, resolution=[height, width])
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        world, _ = dr.interpolate(self.pos[None], rast, self.tri)
        normal, _ = dr.interpolate(self.nrm[None], rast, self.tri)
        stop.record()
        torch.cuda.synchronize()
        timings["geometry_pass_ms"] = start.elapsed_time(stop)
        distance = torch.where(covered, torch.linalg.norm(world[0] - eye, dim=-1), torch.full_like(tri_id, float("inf"), dtype=torch.float32))
        safe = tri_id.clamp(min=0)
        instance = torch.where(covered, self.tri_instance[safe], torch.full_like(tri_id, -1))
        semantic = torch.where(covered, self.tri_class[safe], torch.zeros_like(tri_id))
        normals = torch.nn.functional.normalize(normal[0], dim=-1) * covered[..., None]
        start.record()
        color, coverage = self._shade(clip, eye, width * SSAA, height * SSAA)
        color = color.reshape(height, SSAA, width, SSAA, 3).mean(dim=(1, 3))
        coverage = coverage.reshape(height, SSAA, width, SSAA).mean(dim=(1, 3))
        stop.record()
        torch.cuda.synchronize()
        timings["shading_pass_ms"] = start.elapsed_time(stop)
        timings["total_ms"] = timings["geometry_pass_ms"] + timings["shading_pass_ms"]
        torch.cuda.nvtx.range_pop()
        rgba = torch.cat([color, coverage[..., None]], dim=-1)
        # nvdiffrast writes the bottom row first (OpenGL); every buffer is flipped to top row first
        return {
            "HdrColor": torch.flip(rgba, dims=[0]).cpu().numpy().astype(np.float32),
            "distance_to_camera": torch.flip(distance, dims=[0]).cpu().numpy().astype(np.float32),
            "normals": torch.flip(normals, dims=[0]).cpu().numpy().astype(np.float32),
            "instance_id": torch.flip(instance, dims=[0]).cpu().numpy().astype(np.int32),
            "semantic_id": torch.flip(semantic, dims=[0]).cpu().numpy().astype(np.int32),
            "intrinsics": intrinsics, "timing": timings,
        }

    def _host(self, tensor: Any, dtype: Any = np.float32) -> np.ndarray:
        """A device buffer flipped to top row first and copied to the host."""
        return self.torch.flip(tensor, dims=[0]).cpu().numpy().astype(dtype)

    def stage_buffers(self, view: dict[str, Any], width: int, height: int, near: float, far: float) -> dict[str, np.ndarray]:
        """The pipeline's intermediate buffers for one view: what the rasterizer resolved per pixel and what each shading term contributed."""
        torch, dr = self.torch, self.dr
        clip, eye, _ = self._clip(view, width, height, near, far)
        rast, _ = dr.rasterize(self.context, clip[None].contiguous(), self.tri, resolution=[height, width])
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        uv, _ = dr.interpolate(self.uv[None], rast, self.tri)
        centre, _ = self._shade(clip, eye, width, height)
        _, _, parts = self._shade(clip, eye, width * SSAA, height * SSAA, components=True)
        out = {
            "triangle_id": self._host(tri_id, np.int32),
            "barycentric": self._host(rast[0, ..., :2] * covered[..., None]),
            "ndc_depth": self._host(torch.where(covered, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], float("nan")))),
            "uv": self._host(uv[0] * covered[..., None]),
            "color_centre_sample": self._host(centre),
        }
        for name, value in parts.items():
            channels = value.shape[-1]
            reduced = value.reshape(height, SSAA, width, SSAA, channels).mean(dim=(1, 3))
            out[name] = self._host(reduced[..., 0] if channels == 1 else reduced)
        return out

    def shadow_images(self, max_px: int) -> list[dict[str, Any]]:
        """Each light's shadow map reduced for display by a min-pool, so a thin caster survives the reduction, with the light's frame."""
        torch = self.torch
        images = []
        for light, shadow in zip(self.lights, self.shadow, strict=True):
            if shadow is None:
                continue
            factor = max(1, math.ceil(SHADOW_MAP_PX / max_px))
            depth = shadow["depth"][None, None]
            reduced = -torch.nn.functional.max_pool2d(-depth, kernel_size=factor, stride=factor)[0, 0]
            images.append({"light": light["prim"], "depth": self._host(reduced), "reduction": factor, "texel_m": shadow["texel_m"] * factor, "right": shadow["right"].tolist(), "up": shadow["up"].tolist(), "forward": shadow["forward"].tolist()})
        return images

    def window(self, view: dict[str, Any], width: int, height: int, near: float, far: float, spec: dict[str, Any]) -> dict[str, np.ndarray]:
        """One pixel window rendered at K by K sub-samples per pixel, with the projected corners of every triangle that reaches it."""
        torch, dr = self.torch, self.dr
        x0, y0, w, h = (int(v) for v in spec["px"])
        k = int(spec["ssaa"])
        if k < 1 or k % 2 == 0:
            raise ValueError(f"window sub-samples per axis must be odd so one falls on the pixel centre, got {k}")
        if x0 < 0 or y0 < 0 or x0 + w > width or y0 + h > height:
            raise ValueError(f"window {spec['px']} leaves the {width}x{height} frame")
        clip, eye, _ = self._clip(view, width, height, near, far)
        local = self.window_clip(clip, (x0, y0, w, h), width, height)
        rast, _ = dr.rasterize(self.context, local[None].contiguous(), self.tri, resolution=[h * k, w * k])
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        instance = torch.where(covered, self.tri_instance[tri_id.clamp(min=0)], torch.full_like(tri_id, -1))
        color, _ = self._shade(local, eye, w * k, h * k)
        ids = torch.unique(tri_id[covered])
        corners = self.tri[ids].reshape(-1).long()
        x, y = self.pixel_coords(clip[corners], width, height)
        vertices = torch.stack([x, y], dim=-1).reshape(-1, 3, 2)
        behind = (clip[corners, 3] <= 0).reshape(-1, 3)
        return {
            "window_triangle_id": self._host(tri_id, np.int32), "window_instance_id": self._host(instance, np.int32), "window_color": self._host(color),
            "window_triangles": ids.cpu().numpy().astype(np.int32), "window_triangle_instance": self.tri_instance[ids].cpu().numpy().astype(np.int32),
            "window_vertices_px": vertices.cpu().numpy().astype(np.float32), "window_vertex_behind": behind.cpu().numpy(),
        }

    def build_up(self, view: dict[str, Any], width: int, height: int, near: float, far: float, spec: dict[str, Any], out_dir: Path, name: str) -> dict[str, Any]:
        """Draw the scene prim by prim in its stored order, writing the colour, depth and triangle-id frames after each step as the depth test resolves them."""
        from PIL import Image

        torch, dr = self.torch, self.dr
        steps, gain = int(spec["steps"]), float(spec["gain"])
        instance = self.tri_instance
        if bool((instance[1:] < instance[:-1]).any()):
            raise RuntimeError("triangles are not grouped by prim in stored order; a prefix would cut prims apart")
        total = self.triangles
        boundaries = (torch.nonzero(instance[1:] != instance[:-1]).reshape(-1) + 1).cpu().numpy().tolist() + [total]
        cuts = sorted({next(b for b in boundaries if b >= math.ceil(k * total / steps)) for k in range(1, steps + 1)})
        clip, eye, _ = self._clip(view, width, height, near, far)
        full, _ = dr.rasterize(self.context, clip[None].contiguous(), self.tri, resolution=[height, width])
        world, _ = dr.interpolate(self.pos[None], full, self.tri)
        full_distance = torch.linalg.norm(world[0] - eye, dim=-1)[full[0, ..., 3] > 0]
        d_near, d_far = float(full_distance.min()), float(full_distance.max())
        caster_first_corner = self.tri_shadow[:, 0]
        rows = []
        for step, cut in enumerate(cuts, start=1):
            started = time.perf_counter()
            tri = self.tri[:cut]
            casters = self.tri_shadow[caster_first_corner < 3 * cut].contiguous()
            shadows = [None if shadow is None else self._shadow_map(light, casters) if len(casters) else {**shadow, "depth": torch.full_like(shadow["depth"], 2.0)} for light, shadow in zip(self.lights, self.shadow, strict=True)]
            color, _ = self._shade(clip, eye, width * SSAA, height * SSAA, tri=tri, shadows=shadows)
            color = color.reshape(height, SSAA, width, SSAA, 3).mean(dim=(1, 3))
            rast, _ = dr.rasterize(self.context, clip[None].contiguous(), tri, resolution=[height, width])
            tri_id = rast[0, ..., 3].long() - 1
            covered = tri_id >= 0
            world, _ = dr.interpolate(self.pos[None], rast, tri)
            distance = torch.linalg.norm(world[0] - eye, dim=-1)
            shade = torch.where(covered, 255.0 * (1.0 - 0.85 * ((distance - d_near) / max(d_far - d_near, 1e-6)).clamp(0, 1)), torch.zeros_like(distance))
            # a multiplicative hash spreads neighbouring triangle ids over distinct colours
            hashed = (tri_id.clamp(min=0) * 2654435761) % (2 ** 32)
            palette = torch.stack([(hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255], dim=-1).float() * 0.75 + 48.0
            triangle_rgb = torch.where(covered[..., None], palette, torch.zeros_like(palette))
            display = torch.clamp(torch.round(color * gain * 255.0), 0, 255)
            files = {}
            for kind, image in (("color", display), ("depth", shade), ("triangle", triangle_rgb)):
                path = out_dir / f"{name}__buildup_{step:04d}_{kind}.png"
                Image.fromarray(self._host(image, np.uint8)).save(path, compress_level=3)
                files[kind] = path.name
            drawn = int(instance[cut - 1]) + 1
            rows.append({"step": step, "triangles": int(cut), "prims": drawn, "last_prim": self.instances[drawn - 1]["prim"], "last_class": self.instances[drawn - 1]["class"], "covered_fraction": float(covered.float().mean()), "casters": int(len(casters)), "step_s": time.perf_counter() - started, "files": files})
            if step == 1 or step % max(1, len(cuts) // 12) == 0 or step == len(cuts):
                print(f"[NVDR build-up] {step}/{len(cuts)} triangles={cut:,}/{total:,} prims={drawn}/{len(self.instances)} covered={rows[-1]['covered_fraction']:.3f} step_s={rows[-1]['step_s']:.2f}", flush=True)
        return {"steps": rows, "gain": gain, "display": "eight-bit, radiance times gain, clamped, no sRGB transfer, as dtlib.lanemetrics.display_from_linear", "depth_png": {"near_m": d_near, "far_m": d_far, "mapping": "255 * (1 - 0.85 * (d - near) / (far - near)) on covered pixels, 0 elsewhere"}, "triangle_png": "id * 2654435761 mod 2^32, bytes 2, 1, 0 scaled by 0.75 plus 48", "shadows": "rebuilt at each step from the casting triangles drawn so far"}

    def _shade(self, clip: Any, eye: Any, width: int, height: int, *, tri: Any = None, shadows: list[dict[str, Any]] | None = None, components: bool = False) -> tuple[Any, Any] | tuple[Any, Any, dict[str, Any]]:
        torch, dr = self.torch, self.dr
        tri = self.tri if tri is None else tri
        shadows = self.shadow if shadows is None else shadows
        rast, rast_db = dr.rasterize(self.context, clip[None].contiguous(), tri, resolution=[height, width], grad_db=True)
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        pixels = covered.reshape(-1)
        flat_tri = tri_id.reshape(-1)[pixels]
        world, world_da = dr.interpolate(self.pos[None], rast, tri, rast_db=rast_db, diff_attrs="all")
        normal, _ = dr.interpolate(self.nrm[None], rast, tri)
        uv, uv_da = dr.interpolate(self.uv[None], rast, tri, rast_db=rast_db, diff_attrs="all")
        p = world[0].reshape(-1, 3)[pixels]
        n = torch.nn.functional.normalize(normal[0].reshape(-1, 3)[pixels], dim=-1)
        st = uv[0].reshape(-1, 2)[pixels]
        view_dir = torch.nn.functional.normalize(eye - p, dim=-1)
        # two-sided: the shading normal faces the viewer, as the renderer shows back faces lit rather than culled
        n = torch.where(((n * view_dir).sum(-1, keepdim=True) < 0), -n, n)
        n_geometric = n
        material = self.tri_material[flat_tri]
        diffuse = self.mat_diffuse[material].clone()
        emissive = self.mat_emissive[material].clone()
        specular_color = self.mat_specular[material].clone()
        roughness = self.mat_roughness[material].clone()
        metallic = self.mat_metallic[material].clone()
        ior = self.mat_ior[material]
        spec_workflow = self.mat_spec_workflow[material] > 0.5
        tangent_normal = None
        st_da = uv_da[0].reshape(-1, 4)[pixels]
        for material_index, name, ref in self.texture_uses:
            mask = material == material_index
            if not bool(mask.any()):
                continue
            if name == "normal":
                if tangent_normal is None:
                    tangent_normal = torch.zeros_like(n)
                    tangent_normal[:, 2] = 1.0
                tangent_normal[mask] = self._sample_normal(ref, st[mask], st_da[mask])
                continue
            values = self._sample(ref, st[mask])
            if name == "diffuseColor":
                diffuse[mask] = values[:, :3] if values.shape[1] >= 3 else values.expand(-1, 3)
            elif name == "emissiveColor":
                emissive[mask] = values[:, :3] if values.shape[1] >= 3 else values.expand(-1, 3)
            elif name == "specularColor":
                specular_color[mask] = values[:, :3] if values.shape[1] >= 3 else values.expand(-1, 3)
            elif name == "roughness":
                roughness[mask] = values[:, 0]
            elif name == "metallic":
                metallic[mask] = values[:, 0]
        if tangent_normal is not None and TANGENT_FRAME == "vertex":
            frame, _ = dr.interpolate(self.tan[None], rast, tri)
            frame = frame[0].reshape(-1, 4)[pixels]
            front = torch.nn.functional.normalize(normal[0].reshape(-1, 3)[pixels], dim=-1)
            # the relief is perturbed on the front side and the whole normal flipped for a back face shown lit, so a bump stays a bump from behind
            facing = torch.where((front * view_dir).sum(-1, keepdim=True) < 0, -1.0, 1.0)
            n = facing * perturb_normal(front, frame[:, :3], frame[:, 3], tangent_normal)
        elif tangent_normal is not None:
            # cotangent frame from screen-space derivatives of position and st, kept as the v1 comparison
            dpdx, dpdy = world_da[0].reshape(-1, 6)[pixels][:, 0::2], world_da[0].reshape(-1, 6)[pixels][:, 1::2]
            dstdx, dstdy = st_da[:, 0::2], st_da[:, 1::2]
            dp2perp = torch.linalg.cross(dpdy, n)
            dp1perp = torch.linalg.cross(n, dpdx)
            tangent = dp2perp * dstdx[:, :1] + dp1perp * dstdy[:, :1]
            bitangent = dp2perp * dstdx[:, 1:2] + dp1perp * dstdy[:, 1:2]
            scale = torch.rsqrt(torch.clamp(torch.maximum((tangent * tangent).sum(-1), (bitangent * bitangent).sum(-1)), min=1e-30))[:, None]
            perturbed = tangent * scale * tangent_normal[:, :1] + bitangent * scale * tangent_normal[:, 1:2] + n * tangent_normal[:, 2:3]
            valid = torch.isfinite(perturbed).all(-1, keepdim=True) & ((perturbed * perturbed).sum(-1, keepdim=True) > 1e-12)
            n = torch.where(valid, torch.nn.functional.normalize(perturbed, dim=-1), n)
        alpha = torch.clamp(roughness, min=MIN_ROUGHNESS) ** 2
        f0_dielectric = (((1 - ior) / (1 + ior)) ** 2)[:, None].expand(-1, 3)
        f0 = torch.where(spec_workflow[:, None], specular_color, f0_dielectric * (1 - metallic[:, None]) + diffuse * metallic[:, None])
        diffuse_albedo = torch.where(spec_workflow[:, None], diffuse, diffuse * (1 - metallic[:, None]))
        radiance = emissive.clone()
        diffuse_radiance = torch.zeros_like(radiance)
        specular_radiance = torch.zeros_like(radiance)
        first_visibility = None
        n_dot_v = torch.clamp((n * view_dir).sum(-1), min=1e-4)
        reflected = 2.0 * n_dot_v[:, None] * n - view_dir
        a2 = alpha * alpha
        k = alpha / 2
        seed = torch.nonzero(pixels).reshape(-1)

        def specular_brdf(l_spec: Any, lobe_a2: Any, energy: Any) -> tuple[Any, Any]:
            spec_n_dot_l = (n * l_spec).sum(-1)
            clamped_n_dot_l = torch.clamp(spec_n_dot_l, min=1e-4)
            half = torch.nn.functional.normalize(view_dir + l_spec, dim=-1)
            n_dot_h = torch.clamp((n * half).sum(-1), min=0.0)
            v_dot_h = torch.clamp((view_dir * half).sum(-1), min=0.0)
            d = energy * lobe_a2 / (math.pi * (n_dot_h * n_dot_h * (lobe_a2 - 1) + 1) ** 2)
            g = (n_dot_v / (n_dot_v * (1 - k) + k)) * (clamped_n_dot_l / (clamped_n_dot_l * (1 - k) + k))
            fresnel = f0 + (1 - f0) * ((1 - v_dot_h) ** 5)[:, None]
            return fresnel * (d * g / (4 * n_dot_v * clamped_n_dot_l))[:, None], spec_n_dot_l

        for term, shadow in zip(self.light_terms, shadows, strict=True):
            l_dir, irradiance = term["toward"], term["irradiance"]
            diffuse_cos = disc_cosine_factor(torch, (n * l_dir).sum(-1), term["sin_half"])
            lobe_a2 = a2
            if term["specular_model"] == "disc":
                l_spec = disc_specular_direction(torch, reflected, l_dir, term["sin_half"], term["cos_half"])
                energy = (alpha / disc_lobe_alpha(torch, alpha, n_dot_v, term["sin_half"])) ** 2
            elif term["specular_model"] == "lobe":
                l_spec, energy = l_dir.expand_as(n), 1.0
                lobe_a2 = widened_lobe_alpha(torch, alpha, term["sin_half"]) ** 2
            else:
                l_spec, energy = l_dir.expand_as(n), 1.0
            spec, spec_n_dot_l = specular_brdf(l_spec, lobe_a2, energy)
            visibility = torch.ones_like(n_dot_v) if shadow is None else self._visibility(shadow, p, term, n_geometric, seed)
            diffuse_part = diffuse_albedo * INV_PI * (term["diffuse"] * diffuse_cos * visibility)[:, None] * irradiance
            specular_part = spec * (term["specular"] * spec_n_dot_l.clamp(min=0.0) * visibility)[:, None] * irradiance
            radiance = radiance + diffuse_part + specular_part
            if components:
                diffuse_radiance = diffuse_radiance + diffuse_part
                specular_radiance = specular_radiance + specular_part
                if first_visibility is None:
                    first_visibility = torch.where(diffuse_cos > 0, visibility, torch.zeros_like(visibility))
        for spot in self.spots:
            to_light = spot["position"] - p
            distance = torch.linalg.norm(to_light, dim=-1).clamp(min=1e-6)
            l_dir = to_light / distance[:, None]
            cos_axis = (-l_dir * spot["forward"]).sum(-1).clamp(-1.0, 1.0)
            intensity = spot["on_axis_cd"] * self._spot_profile(spot, torch.rad2deg(torch.arccos(cos_axis)))
            irradiance = (intensity / (distance * distance))[:, None] * spot["color"]
            spec, n_dot_l = specular_brdf(l_dir, a2, 1.0)
            weight = n_dot_l.clamp(min=0.0) * self._spot_visibility(spot, p)
            diffuse_part = diffuse_albedo * INV_PI * (spot["diffuse"] * weight)[:, None] * irradiance
            specular_part = spec * (spot["specular"] * weight)[:, None] * irradiance
            radiance = radiance + diffuse_part + specular_part
            if components:
                diffuse_radiance = diffuse_radiance + diffuse_part
                specular_radiance = specular_radiance + specular_part
        image = torch.zeros(height * width, 3, device=self.device)
        image[pixels] = radiance
        if not components:
            return image.reshape(height, width, 3), covered.float()

        def scatter(values: Any) -> Any:
            channels = values.shape[1] if values.dim() == 2 else 1
            full = torch.zeros(height * width, channels, device=self.device)
            full[pixels] = values.reshape(-1, channels)
            return full.reshape(height, width, channels)

        parts = {"albedo": scatter(diffuse_albedo), "emissive": scatter(emissive), "diffuse": scatter(diffuse_radiance), "specular": scatter(specular_radiance),
                 "shading_normal": scatter(n), "sun_visibility": scatter(first_visibility if first_visibility is not None else torch.zeros(len(p), device=self.device))}
        return image.reshape(height, width, 3), covered.float(), parts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views JSON; optional per view: buffers (true), window ({px: [x0, y0, w, h], ssaa: odd K}), build_up ({steps, gain}), write (buffer names kept), compress (npz)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--clipping", default=os.environ.get("DT_NVDR_CLIPPING", "0.5,2000"))
    parser.add_argument("--timed-renders", type=int, default=int(os.environ.get("DT_NVDR_TIMED_RENDERS", "5")))
    args = parser.parse_args(argv)
    import torch

    started_all = time.perf_counter()
    near, far = (float(part) for part in args.clipping.split(","))
    views = json.loads(args.views.read_text(encoding="utf-8"))
    device = torch.device("cuda", 0)
    properties = torch.cuda.get_device_properties(device)
    print(f"[NVDR start] stage={args.stage} views={len(views)} px={args.width}x{args.height} ssaa={SSAA} shadow_map_px={SHADOW_MAP_PX} device={properties.name} capability={properties.major}.{properties.minor} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)
    extract_started = time.perf_counter()
    scene = extract(args.stage)
    extract_s = time.perf_counter() - extract_started
    print(f"[NVDR scene] triangles={scene['positions'].shape[0]:,} instances={len(scene['instances'])} materials={len(scene['materials'])} textured_materials={sum(bool(m['textures']) for m in scene['materials'])} classes={len(scene['classes'])} lights={len(scene['lights'])} unmodelled_lights={len(scene['unmodelled_lights'])} implicit={scene['implicit'] or 'none'} implicit_segments={IMPLICIT_SEGMENTS} skipped={scene['skipped']} extract_s={extract_s:,.1f}", flush=True)
    for light in scene["lights"]:
        if light.get("kind") == "spot":
            print(f"[NVDR spot] prim={light['prim']} position={[round(c, 4) for c in light['position']]} axis={[round(c, 4) for c in light['axis']]} cone_deg={light['cone_deg']:g} softness={light['softness']:g} photometric_power_lm={light['photometric_power_lm']} exposure={light['exposure']:g} color_temperature_k={light['color_temperature_k']} treat_as_point={light['treat_as_point']} diffuse={light['diffuse']:g} specular={light['specular']:g} shadow={light['shadow_enable']} calibration={SPOT_CALIBRATION or 'none'} ignored_inputs={light['ignored_inputs'] or 'none'}", flush=True)
            continue
        print(f"[NVDR light] prim={light['prim']} irradiance_rgb={[round(c, 4) for c in light['irradiance']]} intensity={light['intensity']:g} exposure={light['exposure']:g} angle_deg={light['angle_deg']:g} normalize={light['normalize']} authored={light['normalize_authored']} usdlux_version={light['usdlux_version']} rule={light['normalize_rule']} reading={light['intensity_reading']} scale={light['normalize_scale']:.6g} diffuse={light['diffuse']:g} specular={light['specular']:g} specular_model={light['specular_model']} color_temperature_k={light['color_temperature_k']} shadow={light['shadow_enable']} ignored_inputs={light['ignored_inputs'] or 'none'}", flush=True)
    for light in scene["unmodelled_lights"]:
        print(f"[NVDR unmodelled light] prim={light['prim']} type={light['type']} lights_surfaces={light['lights_surfaces']} policy={UNMODELLED_LIGHTS}", flush=True)
    if UNMODELLED_LIGHTS not in ("record", "refuse"):
        raise ValueError(f"DT_NVDR_UNMODELLED_LIGHTS={UNMODELLED_LIGHTS!r} is not record or refuse")
    contributing = [light["prim"] for light in scene["unmodelled_lights"] if light["lights_surfaces"]]
    if contributing and UNMODELLED_LIGHTS == "refuse":
        raise RuntimeError(f"the stage lights surfaces with light types the raster arm does not render: {contributing}; DT_NVDR_UNMODELLED_LIGHTS=record renders without them and names them in the report")
    if not scene["lights"]:
        raise RuntimeError(f"the stage carries no visible distant or shaped point light; other lights found: {[(other['prim'], other['type']) for other in scene['unmodelled_lights']]}")
    subset_triangles = sum(entry["triangles"] for instance in scene["instances"] for entry in instance["subset_materials"])
    tangent_corners = int((np.abs(scene["tangents"][..., 3]) > 0).sum())
    print(f"[NVDR materials] materials={len(scene['materials'])} subset_bindings={sum(len(i['subset_materials']) for i in scene['instances'])} subset_triangles={subset_triangles:,} tangent_corners={tangent_corners:,} tangent_frame={TANGENT_FRAME} normal_map_filter={NORMAL_MAP_FILTER}", flush=True)
    for material in scene["materials"]:
        for name, ref in material["textures"].items():
            print(f"[NVDR texture] material={material['path']} input={name} file={Path(ref.path).name} srgb={ref.srgb} colour_space={ref.colour_space}", flush=True)
    fallback = fallback_materials(scene)
    upload_started = time.perf_counter()
    renderer = Renderer(scene, device)
    torch.cuda.synchronize()
    upload_s = time.perf_counter() - upload_started
    print(f"[NVDR device] upload_and_shadow_s={upload_s:,.2f} textures={len(renderer.textures)} shadow_texel_m={[round(s['texel_m'], 5) if s else None for s in renderer.shadow]} pcss_taps={PCSS_BLOCKER_TAPS}/{PCSS_FILTER_TAPS} pcss_backend={PCSS_BACKEND} allocated_mib={torch.cuda.memory_allocated() / 2**20:,.0f}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    captures = []
    shadow_records: list[dict[str, Any]] = []
    for index, view in enumerate(views, start=1):
        result = renderer.render(view, args.width, args.height, near, far)
        timed = [renderer.render(view, args.width, args.height, near, far)["timing"]["total_ms"] for _ in range(args.timed_renders)]
        record: dict[str, Any] = {"view": view["name"], "position": list(view["position"]), "look_at": list(view["look_at"]), "up": view.get("up"), "intrinsics": result["intrinsics"], "clipping_range": [near, far], "buffers": {}, "timing": {**result["timing"], "timed_total_ms": timed, "median_total_ms": float(np.median(timed)) if timed else None}}
        for name in ("HdrColor", "distance_to_camera", "normals", "instance_id", "semantic_id"):
            if view.get("write") and name not in view["write"]:
                continue
            array = result[name]
            path = write_buffer(args.out_dir / f"{view['name']}__{name}", array, compress=bool(view.get("compress")))
            record["buffers"][name] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": _digest(array)}
        color = result["HdrColor"][..., :3]
        record["color_stats"] = {"nonzero_fraction": float((color.max(axis=-1) > 0).mean()), "max": float(color.max()), "finite_depth_fraction": float(np.isfinite(result["distance_to_camera"]).mean())}

        def save(kind: str, arrays: dict[str, np.ndarray], view_name: str) -> dict[str, Any]:
            saved = {}
            for key, array in arrays.items():
                path = args.out_dir / f"{view_name}__{key}.npy"
                np.save(path, array)
                saved[key] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": _digest(array)}
            print(f"[NVDR {kind}] view={view_name} buffers={len(saved)} names={sorted(saved)}", flush=True)
            return saved

        if view.get("buffers"):
            record["stage_buffers"] = save("stage buffers", renderer.stage_buffers(view, args.width, args.height, near, far), view["name"])
            if not shadow_records:
                for light_index, image in enumerate(renderer.shadow_images(SHADOW_IMAGE_PX)):
                    path = args.out_dir / f"shadow_map_{light_index}.npy"
                    np.save(path, image.pop("depth"))
                    shadow_records.append({**image, "path": path.name, "sha256": run_digest(path)})
        if view.get("window"):
            spec = view["window"]
            record["window"] = {"px": list(spec["px"]), "ssaa": int(spec["ssaa"]), "buffers": save("window", renderer.window(view, args.width, args.height, near, far, spec), view["name"])}
        if view.get("build_up"):
            record["build_up"] = renderer.build_up(view, args.width, args.height, near, far, view["build_up"], args.out_dir, view["name"])
        captures.append(record)
        print(f"[NVDR view] {index}/{len(views)} name={view['name']} geometry_ms={result['timing']['geometry_pass_ms']:.2f} shading_ms={result['timing']['shading_pass_ms']:.2f} median_total_ms={record['timing']['median_total_ms'] if record['timing']['median_total_ms'] is None else round(record['timing']['median_total_ms'], 2)} finite_depth={record['color_stats']['finite_depth_fraction']:.3f} max={record['color_stats']['max']:.4g}", flush=True)
    materials = [{key: (value if key != "textures" else {name: vars(ref) for name, ref in value.items()}) for key, value in material.items()} for material in scene["materials"]]
    payload = {
        "schema": SCHEMA, "status": "MEASURED", "stage": str(args.stage), "width": args.width, "height": args.height,
        "renderer": "nvdiffrast RasterizeCudaContext", "device": {"name": properties.name, "capability": f"{properties.major}.{properties.minor}", "total_mib": properties.total_memory / 2**20},
        "model": {
            "revision": 2,
            "visibility": "rasterized, pixel centres, no culling",
            "shading": "UsdPreviewSurface: Lambert diffuse, GGX specular (alpha = roughness squared), Smith-Schlick geometry, Schlick Fresnel",
            "lights": "distant lights with intensity, exposure, colour, colour temperature, diffuse and specular multipliers, angle, normalize and shadow:enable applied; a light with an angle is a uniform disc for diffuse, sphere-cap irradiance through the horizon (Lagarde and de Rousiers, Moving Frostbite to PBR, 2014), and for shadows, percentage-closer soft shadows whose blocker search keeps only texels inside the cone the disc subtends from the receiver, with receiver-plane depth bias; its specular is the lobe model (GGX alpha widened in quadrature by lobe_k sin(half angle), at the disc centre) or the disc model (the disc point nearest the mirror direction, alpha widened additively by sin(half angle) / (2 sqrt(n.v)), energy (alpha / alpha')^2), per light under specular_model; prims with primvars:doNotCastShadows left out of the map",
            "normalize": {"rule": DISTANT_NORMALIZE_RULE, "rtx_usdlux_version": RTX_USDLUX_VERSION, "rtx_usdlux_irradiance_scale": RTX_USDLUX_IRRADIANCE_SCALE, "meaning": "irradiance: intensity times two to the exposure is the irradiance at normal incidence; radiance: it is the disc's radiance, so the irradiance is that times pi sin^2(half angle); under rtx a light without omni:rtx:usdluxVersion at or above the version reads irradiance whatever normalize says, and one with it is scaled by the versioned scale"},
            "disc_specular": {"mode": DISC_SPECULAR, "lobe_k": DISC_LOBE_K},
            "spot_lights": "SphereLight and DiskLight prims with ShapingAPI as point sources at the on-axis intensity per authored photometric lumen and the angular profile the RTX lamp photometry measured for their cone, softness and colour authoring (DT_NVDR_SPOT_CALIBRATION), inverse-square falloff, their diffuse and specular multipliers, a perspective shadow map over the profile's support, and the luma-normalised colour RTX rendered; an uncalibrated cone is refused",
            "spot_calibration": (renderer.spot_calibration or {}).get("path"),
            "spots": [{"prim": s["prim"], "on_axis_cd": s["on_axis_cd"], "cone_deg": s["calibration"]["cone_deg"], "softness": s["calibration"]["softness"], "cd_per_lm": s["calibration"]["cd_per_lm"]} for s in renderer.spots],
            "spot_shadow_map_px": SPOT_SHADOW_MAP_PX, "spot_shadow_bias_m": SPOT_SHADOW_BIAS_M, "spot_shadow_margin_deg": SPOT_SHADOW_MARGIN_DEG,
            "geometry": "meshes, and implicit Cube, Sphere, Cylinder, Cone, Capsule and Plane prims tessellated at implicit_segments azimuth steps with outward analytic normals; authored normals carried to world space by the inverse transpose of each prim's linear transform; each face shaded with the material bound to its materialBind GeomSubset, or the prim's otherwise",
            "textures": "sourceColorSpace read by the UsdPreviewSurface rule: sRGB and raw as tagged, auto from the file's colour metadata and otherwise sRGB for an eight-bit image with three or four channels; colour, roughness and metallic textures bilinear",
            "normal_maps": {"tangent_frame": TANGENT_FRAME, "filter": NORMAL_MAP_FILTER, "meaning": "vertex: per-vertex tangent frames from st, area weighted and split at UV seams and mirrored charts; screen: the cotangent frame from screen-space derivatives; linear-mipmap-linear: trilinear over the mip level the pixel's st footprint selects"},
            "shadow_map_edge": "a texel off the light's map occludes nothing",
            "fallback_materials_policy": FALLBACK_MATERIALS,
            "not_modelled": ["bounce light", "reflections of the scene and of the dome", "ambient or dome illumination", "light types other than DistantLight and shaped point lights (listed per stage under scene.unmodelled_lights)", "light inputs listed per light under ignored_inputs", "opacity and translucency", "clearcoat"],
            "ssaa": SSAA, "shadow_map_px": SHADOW_MAP_PX, "shadow_bias_texels": SHADOW_BIAS_TEXELS, "min_roughness": MIN_ROUGHNESS,
            "pcss_blocker_taps": PCSS_BLOCKER_TAPS, "pcss_filter_taps": PCSS_FILTER_TAPS, "pcss_max_slope": PCSS_MAX_SLOPE, "pcss_backend": PCSS_BACKEND, "pcss_block": PCSS_BLOCK,
            "triton": triton.__version__ if triton is not None else None, "unmodelled_lights_policy": UNMODELLED_LIGHTS,
        },
        "scene": {"triangles": int(scene["positions"].shape[0]), "instances": len(scene["instances"]), "materials": materials, "classes": scene["classes"], "lights": scene["lights"], "unmodelled_lights": scene["unmodelled_lights"], "skipped": scene["skipped"], "meters_per_unit": scene["meters_per_unit"], "up_axis": scene["up_axis"],
                  "subset_triangles": subset_triangles, "tangent_corners": tangent_corners, "fallback_materials": fallback, "implicit": scene["implicit"], "implicit_segments": IMPLICIT_SEGMENTS},
        "instances": scene["instances"],
        "timing": {"extract_s": extract_s, "upload_and_shadow_s": upload_s, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20},
        "captures": captures, "shadow_maps": shadow_records, "elapsed_s": time.perf_counter() - started_all,
    }
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(f"[NVDR done] views={len(captures)} report={args.report} peak_allocated_mib={payload['timing']['peak_allocated_mib']:,.0f} elapsed_s={payload['elapsed_s']:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
