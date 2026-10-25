#!/usr/bin/env python
"""Render views of a stage through nvdiffrast's CUDA rasterizer with classic raster shading: Group 3's g3-raster-v1.

Modified by Group 3 from Group 1's rasterized arm v1 (programs/nvdiffrast_capture.py, sha256 in DERIVED_FROM), the
independent rasterizing lane of the G1-27 study; this file is not a Group 1 certified lane. Runs in the pinned
raster-nvdiffrast environment (environment/raster-nvdiffrast.requirements.lock) on the allocated device. Primary
visibility is rasterized; shading is the UsdPreviewSurface model the stage's preview materials declare, per face
where GeomSubsets bind their own material (Lambert diffuse and a GGX specular lobe with Schlick Fresnel, metallic or
specular workflow, colour, roughness and metallic textures; tangent-space normal textures only when the Renderer is
asked for them, read through per-vertex mesh tangents and mip-mapped lookups, with shadows following the geometric
surface). Lights are the stage's distant lights, with their angular size widening the specular lobe and softening
shadows, and its sphere lights as cone-shaped point lamps, each light with its own diffuse and specular weight and a
rasterized shadow map. Dome lights only light the background in RTX and are left out; there is no bounce light, no
reflection of the scene and no ambient term unless one is calibrated. Every simplification is named in the report,
with the changes from arm v1. Renderer.set_frame moves the Inspector's triangles and lamps to a recorded pose, so one
process renders a whole flight (G2_benchmark.raster.render_flight, which takes the normal-map choice from the
material stage's receipt); Renderer.set_light_subset shades only chosen lights (by prim path), or none for the
emission-only baseline, for single-light calibration, shadow maps unchanged. main() keeps the arm's views-JSON
interface; a material stage's receipt sets its normal-map choice (stage_normal_maps), and DT_NVDR_NORMAL_MAPS only
that of a stage without one.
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

SCHEMA = "g3-raster-v1"
DERIVED_FROM = {"lane": "Group 1 rasterized arm v1, programs/nvdiffrast_capture.py",
                "sha256": "8735ba74582ee9d867039f0b5d3256dc9720df219e5d2f54a9b12623d79ca7b6"}
SSAA = int(os.environ.get("DT_NVDR_SSAA", "2"))
SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_SHADOW_MAP_PX", "8192"))
WIDE_SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_FILL_SHADOW_MAP_PX", "2048"))
SPOT_SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_SPOT_SHADOW_MAP_PX", "1024"))
INSPECTOR_SHADOW_MAP_PX = int(os.environ.get("DT_NVDR_INSPECTOR_SHADOW_MAP_PX", "1024"))
INSPECTOR_SHADOWS = os.environ.get("DT_NVDR_INSPECTOR_SHADOWS", "1") != "0"
SHADOW_BIAS_TEXELS = float(os.environ.get("DT_NVDR_SHADOW_BIAS_TEXELS", "1.5"))
# Soft shadows use one fixed PCF kernel per light (no blocker search): penumbra width at this blocker distance.
PENUMBRA_REFERENCE_M = float(os.environ.get("DT_NVDR_PENUMBRA_REF_M", "2.0"))
PCF_TAPS = int(os.environ.get("DT_NVDR_PCF_TAPS", "16"))
MIN_ROUGHNESS = float(os.environ.get("DT_NVDR_MIN_ROUGHNESS", "0.01"))
SHADOW_IMAGE_PX = int(os.environ.get("DT_NVDR_SHADOW_IMAGE_PX", "2048"))
WIDE_LIGHT_ANGLE_DEG = 1.0        # distant lights at least this wide (the fills) get the coarser shadow map
SHADOW_SLOPE_MAX = 2.0            # cap on tan(incidence) in the slope-scaled shadow bias
# A normal-mapped shading normal that turns away from the viewer is bent toward the view vector until n.v reaches this,
# as MDL renderers adapt such normals; unadapted, its specular goes through a clamped n.v and the texel turns black.
MIN_MAPPED_N_DOT_V = 0.02
SPOT_DEPTH_RANGE_M = (0.05, 1000.0)
SPOT_FRUSTUM_MARGIN_DEG = 1.0
HALF_MAX = 65504.0
DEFAULT_IOR = 1.5
INV_PI = 1.0 / math.pi
# Light constants a calibration may replace: a distant light with normalize=false gives intensity x its solid angle
# (UsdLux) unless a number is given; a photometric lamp's on-axis intensity is its power over the cone's solid angle.
DEFAULT_LIGHTING = {"distant_unnormalized_factor": "usdlux", "lamp_intensity_mode": "power_over_cone",
                    "ambient_rgb": (0.0, 0.0, 0.0)}
LAMP_INTENSITY_MODES = ("power_over_cone", "power_over_4pi")


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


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


# ========================================================================================================
# LIGHT RADIOMETRY: CALIBRATED CONSTANTS, DISTANT IRRADIANCE AND LAMP INTENSITY
# ========================================================================================================
def resolve_lighting(lighting: dict[str, Any] | None = None) -> dict[str, Any]:
    """The light constants with DEFAULT_LIGHTING filling the gaps, each value checked."""
    resolved = {**DEFAULT_LIGHTING, **(lighting or {})}
    unknown = sorted(set(resolved) - set(DEFAULT_LIGHTING))
    if unknown:
        raise ValueError(f"unknown lighting keys: {unknown}")
    factor = resolved["distant_unnormalized_factor"]
    if factor != "usdlux" and not (_number(factor) and factor >= 0):
        raise ValueError("distant_unnormalized_factor must be 'usdlux' or a finite number >= 0")
    mode = resolved["lamp_intensity_mode"]
    if isinstance(mode, dict):
        if set(mode) != {"candela"} or not (_number(mode["candela"]) and mode["candela"] >= 0):
            raise ValueError("lamp_intensity_mode {'candela': value} needs one finite value >= 0")
        mode = {"candela": float(mode["candela"])}
    elif mode not in LAMP_INTENSITY_MODES:
        raise ValueError(f"lamp_intensity_mode must be one of {LAMP_INTENSITY_MODES} or {{'candela': value}}")
    ambient = resolved["ambient_rgb"]
    if (not isinstance(ambient, (list, tuple)) or len(ambient) != 3
            or not all(_number(value) and value >= 0 for value in ambient)):
        raise ValueError("ambient_rgb must be three finite values >= 0")
    return {"distant_unnormalized_factor": factor if factor == "usdlux" else float(factor),
            "lamp_intensity_mode": mode, "ambient_rgb": tuple(float(value) for value in ambient)}


def distant_normalization(angle_deg: float, normalize: bool, unnormalized_factor: Any = "usdlux") -> float:
    """Irradiance at normal incidence per unit of a distant light's intensity x 2^exposure x colour.

    normalize=true keeps the power constant as the angle changes (factor 1). Otherwise UsdLux makes intensity a
    radiance, so the irradiance is intensity times the disc's solid angle 2 pi (1 - cos(angle / 2)), unless a
    calibrated number replaces it.
    """
    if normalize:
        return 1.0
    if unnormalized_factor == "usdlux":
        return 2.0 * math.pi * (1.0 - math.cos(math.radians(angle_deg) / 2.0))
    return float(unnormalized_factor)


def distant_irradiance(light: dict[str, Any], unnormalized_factor: Any = "usdlux") -> np.ndarray:
    """RGB irradiance at normal incidence of one parsed distant light."""
    scale = light["intensity"] * 2.0 ** light["exposure"]
    return scale * distant_normalization(light["angle_deg"], light["normalize"], unnormalized_factor) \
        * np.asarray(light["color"], dtype=np.float64)


def lamp_intensity(light: dict[str, Any], mode: Any = "power_over_cone") -> float:
    """On-axis intensity (irradiance x distance^2) of one parsed sphere lamp, before its colour.

    A photometric:power replaces intensity and exposure and is spread over the cone's solid angle or the full sphere;
    a lamp without one emits UsdLux radiance from its sphere's projected area (normalize divides the radiance by the
    surface area). A {'candela': value} mode is a measured constant.
    """
    if isinstance(mode, dict):
        return float(mode["candela"])
    if light["photometric_power"] is None:
        scale = 0.25 if light["normalize"] else math.pi * light["radius"] ** 2
        return light["intensity"] * 2.0 ** light["exposure"] * scale
    cone = light["cone_angle_deg"]
    if mode == "power_over_4pi" or cone is None or cone >= 180.0:
        return light["photometric_power"] / (4.0 * math.pi)
    return light["photometric_power"] / (2.0 * math.pi * (1.0 - math.cos(math.radians(cone))))


def inspector_can_shadow(toward_light: Any, inspector_centre: Any, inspector_radius: float, target_centre: Any,
                         target_radius: float) -> bool:
    """Whether the Inspector's bounding sphere can cast a distant light's shadow onto the target's bounding sphere.

    True when the two spheres overlap seen along the light and some Inspector point lies upstream of the target's
    far side.
    """
    travel = -np.asarray(toward_light, dtype=np.float64)
    travel /= np.linalg.norm(travel)
    offset = np.asarray(inspector_centre, dtype=np.float64) - np.asarray(target_centre, dtype=np.float64)
    along = float(offset @ travel)
    lateral = float(np.linalg.norm(offset - along * travel))
    return lateral < inspector_radius + target_radius and along - inspector_radius < target_radius


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vogel_disk(taps: int) -> np.ndarray:
    """Evenly spread PCF tap offsets inside the unit disc (golden-angle spiral)."""
    k = np.arange(taps, dtype=np.float64)
    radius = np.sqrt((k + 0.5) / taps)
    angle = k * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)


# ========================================================================================================
# NORMAL MAPS: MESH TANGENT FRAMES, MIP CHAINS AND THE TANGENT-SPACE PERTURBATION
# ========================================================================================================
def corner_tangents(positions: Any, normals: Any, uvs: Any, vertices: Any) -> np.ndarray:
    """Per-corner tangent frames (x, y, z, handedness) of one mesh's triangles, for tangent-space normal maps.

    positions and normals (T, 3, 3) and uvs (T, 3, 2) are the triangle corners in world space; vertices (T, 3)
    names the shared vertex of each corner (same mesh point, same st). Each triangle's dP/du and dP/dv, normalised
    and weighted by its world area, are summed per shared vertex and UV orientation, so a UV seam or a mirrored
    chart keeps its own frame. Each corner's sum is then made orthogonal to the corner's own normal (Gram-Schmidt);
    its handedness is +1 when dP/dv lies on the side of normal x tangent and -1 on a mirrored chart. A corner with
    no usable tangent (degenerate UVs, or a tangent along the normal) gets (0, 0, 0, 0) and keeps its normal.
    """
    p = np.asarray(positions, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    usable = np.isfinite(det) & (area > 0) & (np.abs(det) > 1e-8 * ((d1 * d1).sum(1) + (d2 * d2).sum(1)))
    orientation = np.where(det < 0, -1.0, 1.0)[:, None]
    # dP/du and dP/dv times det; the orientation restores their direction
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
    length = np.linalg.norm(tangent, axis=1)
    valid = length > 1e-6 * np.linalg.norm(raw, axis=1)
    tangent = np.where(valid[:, None], _unit(tangent), 0.0)
    side = (np.cross(normal, tangent) * sum_v[inverse]).sum(1)
    handedness = np.where(valid, np.where(side < 0, -1.0, 1.0), 0.0)
    return np.concatenate([tangent, handedness[:, None]], axis=1).reshape(len(p), 3, 4).astype(np.float32)


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length; zero rows stay zero."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def mip_chain(texture: Any) -> list[Any]:
    """Mip levels 1, 2, ... of a [1, H, W, C] texture tensor down to 1 x 1, each the 2 x 2 box average of the level
    above. Sizes halve and round down, the rule nvdiffrast checks a custom mip stack against; level 0 is the
    texture itself and is not in the list."""
    import torch

    levels, level = [], texture
    while level.shape[1] > 1 or level.shape[2] > 1:
        kernel = (2 if level.shape[1] > 1 else 1, 2 if level.shape[2] > 1 else 1)
        level = torch.nn.functional.avg_pool2d(level.permute(0, 3, 1, 2), kernel).permute(0, 2, 3, 1).contiguous()
        levels.append(level)
    return levels


def perturb_normal(normal: Any, tangent: Any, handedness: Any, texel: Any, scale: Any, bias: Any) -> Any:
    """Shading normals (N, 3) from tangent-space normal texels (N, 3).

    The texel decodes to texel x scale + bias (the material stage folds the MDL strength into both); the frame is
    the interpolated tangent made orthogonal to the unit normal (Gram-Schmidt) and the bitangent sign x normal x
    tangent, the sign from the interpolated handedness. The result is renormalised; a pixel without a usable tangent
    keeps its normal.
    """
    import torch

    decoded = texel[:, :3] * texel.new_tensor(scale[:3]) + texel.new_tensor(bias[:3])
    along = tangent - normal * (tangent * normal).sum(-1, keepdim=True)
    length = along.norm(dim=-1, keepdim=True)
    along = along / length.clamp(min=1e-12)
    sign = torch.where(handedness < 0, -1.0, 1.0)[:, None]
    across = torch.linalg.cross(normal, along) * sign
    perturbed = along * decoded[:, 0:1] + across * decoded[:, 1:2] + normal * decoded[:, 2:3]
    size = perturbed.norm(dim=-1, keepdim=True)
    valid = (length > 1e-6) & (size > 1e-6) & torch.isfinite(perturbed).all(-1, keepdim=True)
    return torch.where(valid, perturbed / size.clamp(min=1e-12), normal)


def visible_shading_normal(normal: Any, view_dir: Any, minimum: float) -> Any:
    """Unit shading normals (N, 3) bent into the visible hemisphere: where n.v < minimum, n' = normalize(n + v x
    (minimum - n.v)), whose n'.v = minimum / sqrt(1 - (n.v)^2 + minimum^2) is about minimum; other normals stay.

    A perturbed normal facing away from the viewer is one the viewer cannot see: unadapted, the Smith term and the
    half vector see it through a clamped n.v and its texel shades almost black; bent, it shades like a grazing view.
    """
    import torch

    n_dot_v = (normal * view_dir).sum(-1, keepdim=True)
    bent = torch.nn.functional.normalize(normal + view_dir * (minimum - n_dot_v), dim=-1)
    return torch.where(n_dot_v < minimum, bent, normal)


@dataclass
class TextureRef:
    path: str
    output: str
    scale: tuple[float, float, float, float]
    bias: tuple[float, float, float, float]
    srgb: bool


def _require_rgb_normal(ref: TextureRef) -> None:
    """Refuse a normal texture that is not read through its rgb output (raw or sRGB-decoded texels both are)."""
    if ref.output != "rgb":
        raise ValueError(f"a normal texture must be read through its rgb output: {ref.path}")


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
            srgb = space == "sRGB" or (space in ("auto", None) and name in ("diffuseColor", "emissiveColor") and not path.lower().endswith(".exr"))
            return default, TextureRef(path, str(output), vec("scale", (1.0, 1.0, 1.0, 1.0)), vec("bias", (0.0, 0.0, 0.0, 0.0)), srgb)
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


def extract(stage_path: Path, *, inspector_prim: str | None = None, tangents: bool = False) -> dict[str, Any]:
    """Every visible rendered mesh of the stage as world-space triangle corners, with materials, labels and lights.

    Authored normals go to world space by the inverse transpose of the mesh's world matrix. With tangents (normal
    maps), every corner also gets a world-space tangent frame from the mesh's st (corner_tangents; zero without st);
    otherwise scene['tangents'] is None and the shared-vertex search is skipped. A face in a materialBind GeomSubset
    takes that subset's material, every other face the mesh's. With inspector_prim, triangles under that prim are
    flagged so a renderer can move them to recorded poses, and the prim's stage world matrix is returned.
    """
    from pxr import Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    inspector_world = None
    if inspector_prim is not None:
        root = stage.GetPrimAtPath(inspector_prim)
        if not root:
            raise RuntimeError(f"Inspector prim {inspector_prim} is not in {stage_path}")
        inspector_world = np.asarray(cache.GetLocalToWorldTransform(root), dtype=np.float64)
    positions, normals, frames, uvs, has_uv, material_ids = [], [], [], [], [], []
    instance_ids, casters, inspector = [], [], []
    materials: list[dict[str, Any]] = []
    material_index: dict[str, int] = {}
    instances: list[dict[str, Any]] = []
    classes: dict[str, int] = {}
    skipped: dict[str, int] = {"invisible": 0, "purpose": 0, "no_points": 0}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            skipped["invisible"] += 1
            continue
        if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            skipped["purpose"] += 1
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            skipped["no_points"] += 1
            continue
        points = np.asarray(points, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int64)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.c_[points, np.ones(len(points))] @ matrix
        world = world[:, :3] / world[:, 3:4]
        normal_matrix = np.linalg.inv(matrix[:3, :3]).T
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
        normal_values, interpolation = mesh.GetNormalsAttr().Get(), mesh.GetNormalsInterpolation()
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
        if primvar and primvar.HasAuthoredValue():
            normal_values, interpolation = primvar.ComputeFlattened(), primvar.GetInterpolation()
        if normal_values is not None and len(normal_values):
            # row vectors: n_world = n @ inv(M)^T (arm v1 multiplied by inv(M), rotating normals the wrong way)
            values = np.asarray(normal_values, dtype=np.float64) @ normal_matrix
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
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            tri_n = -tri_n
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if st and st.HasAuthoredValue():
            st_values, st_interp = np.asarray(st.ComputeFlattened(), dtype=np.float64), st.GetInterpolation()
            if st_interp == UsdGeom.Tokens.faceVarying:
                tri_uv = st_values[corners]
            elif st_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                tri_uv = st_values[indices[corners]]
            else:
                tri_uv = np.zeros((len(corners), 3, 2))
            uv_flag = 1.0
            if tangents:
                # corners that share a mesh point and its st value share one tangent frame (-0.0 counts as 0.0)
                rows = np.column_stack([indices[corners].reshape(-1), tri_uv.reshape(-1, 2) + 0.0])
                _, vertices = np.unique(rows, axis=0, return_inverse=True)
                frames.append(corner_tangents(tri_pos, tri_n, tri_uv, vertices.reshape(corners.shape)))
        else:
            tri_uv = np.zeros((len(corners), 3, 2))
            uv_flag = 0.0
            if tangents:
                frames.append(np.zeros((len(corners), 3, 4), dtype=np.float32))
        key = _register_material(prim, prim, materials, material_index)
        tri_material = np.full(len(corners), material_index[key])
        subset_materials = []
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            subset_key = _register_material(prim, subset.GetPrim(), materials, material_index)
            in_subset = np.isin(faces, np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64))
            tri_material[in_subset] = material_index[subset_key]
            subset_materials.append({"subset": str(subset.GetPath()), "material": subset_key,
                                     "triangles": int(in_subset.sum())})
        labels = prim.GetAttribute("semantics:labels:class").Get() if prim.GetAttribute("semantics:labels:class") else None
        label = str(labels[0]) if labels else "UNLABELLED"
        if label not in classes:
            classes[label] = len(classes) + 1
        instance = len(instances)
        # RTX's per-prim primvar; a prim that sets it is left out of the shadow map exactly as RTX leaves it out of shadow rays
        no_cast = UsdGeom.PrimvarsAPI(prim).GetPrimvar("doNotCastShadows")
        casts = not (no_cast and no_cast.HasAuthoredValue() and bool(no_cast.Get()))
        on_inspector = inspector_prim is not None and _moves_with(prim, inspector_prim)
        instances.append({"prim": str(prim.GetPath()), "class": label, "material": key, "triangles": int(len(corners)),
                          "subset_materials": subset_materials, "casts_shadows": casts, "inspector": on_inspector})
        casters.append(np.full(len(corners), casts))
        inspector.append(np.full(len(corners), on_inspector))
        positions.append(tri_pos)
        normals.append(tri_n)
        uvs.append(tri_uv)
        has_uv.append(np.full(len(corners), uv_flag))
        material_ids.append(tri_material)
        instance_ids.append(np.full(len(corners), instance))
    lights, skipped_lights = [], {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            light, reason = _parse_light(prim, cache)
            if light is None:
                skipped_lights[str(prim.GetPath())] = reason
            else:
                lights.append(light)
    if not positions:
        raise RuntimeError(f"no visible rendered mesh in {stage_path}; skipped {skipped}")
    return {
        "positions": np.concatenate(positions).astype(np.float32),
        "normals": np.concatenate(normals).astype(np.float32),
        "tangents": np.concatenate(frames).astype(np.float32) if tangents else None,
        "uvs": np.concatenate(uvs).astype(np.float32),
        "has_uv": np.concatenate(has_uv).astype(np.float32),
        "material_ids": np.concatenate(material_ids).astype(np.int64),
        "instance_ids": np.concatenate(instance_ids).astype(np.int64),
        "casts_shadows": np.concatenate(casters).astype(bool),
        "inspector_tri": np.concatenate(inspector).astype(bool),
        "materials": materials, "instances": instances, "classes": classes, "lights": lights, "skipped": skipped,
        "skipped_lights": skipped_lights, "inspector_prim": inspector_prim,
        "inspector_world": None if inspector_world is None else inspector_world.tolist(),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
    }


def _moves_with(prim: Any, root_path: str) -> bool:
    """Whether a mesh lies under root_path and so follows the root's pose; a reset transform stack under it fails."""
    from pxr import UsdGeom

    if not str(prim.GetPath()).startswith(root_path + "/"):
        return False
    while str(prim.GetPath()) != root_path:
        if UsdGeom.Xformable(prim) and UsdGeom.Xformable(prim).GetResetXformStack():
            raise RuntimeError(f"{prim.GetPath()} resets its transform stack under {root_path}; "
                               "it would not follow the body pose")
        prim = prim.GetParent()
    return True


def _register_material(mesh_prim: Any, binding_prim: Any, materials: list[dict[str, Any]],
                       material_index: dict[str, int]) -> str:
    """Key of the material bound to binding_prim (the mesh or one of its GeomSubsets), added to the table once.

    A binding without a UsdPreviewSurface falls back to the mesh's displayColor, as in arm v1.
    """
    from pxr import UsdGeom, UsdShade

    bound, _ = UsdShade.MaterialBindingAPI(binding_prim).ComputeBoundMaterial()
    key = str(bound.GetPath()) if bound else "__display_color__"
    if key not in material_index:
        shader = bound.ComputeSurfaceSource()[0] if bound else None
        if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            spec = _material(shader)
        else:
            color = UsdGeom.Gprim(mesh_prim).GetDisplayColorAttr().Get()
            spec = _material_fallback(tuple(color[0]) if color else (0.18, 0.18, 0.18))
        spec["path"] = key
        material_index[key] = len(materials)
        materials.append(spec)
    return key


def _parse_light(prim: Any, cache: Any) -> tuple[dict[str, Any] | None, str | None]:
    """One light prim as a typed dict for shading, or None and the reason it is left out."""
    from pxr import UsdGeom, UsdLux

    if prim.IsA(UsdLux.DomeLight):
        return None, "dome light: lights only the background in RTX"
    kind = "distant" if prim.IsA(UsdLux.DistantLight) else "sphere" if prim.IsA(UsdLux.SphereLight) else None
    if kind is None:
        return None, f"unsupported light type {prim.GetTypeName()}"
    if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
        return None, "invisible"

    def value(name: str, default: Any) -> Any:
        attribute = prim.GetAttribute(name)
        found = attribute.Get() if attribute else None
        return default if found is None else found

    diffuse, specular = float(value("inputs:diffuse", 1.0)), float(value("inputs:specular", 1.0))
    if diffuse == 0.0 and specular == 0.0:
        return None, "diffuse and specular are both 0"
    color = np.asarray(value("inputs:color", (1.0, 1.0, 1.0)), dtype=np.float64)
    temperature = None
    if bool(value("inputs:enableColorTemperature", False)):
        # UsdLux's own blackbody table in linear Rec.709, normalized to luminance 1
        temperature = float(value("inputs:colorTemperature", 6500.0))
        color = color * np.asarray(UsdLux.BlackbodyTemperatureAsRgb(temperature), dtype=np.float64)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    light = {"prim": str(prim.GetPath()), "type": kind, "intensity": float(value("inputs:intensity", 1.0)),
             "exposure": float(value("inputs:exposure", 0.0)), "color": color.tolist(),
             "color_temperature_k": temperature, "diffuse": diffuse, "specular": specular,
             "normalize": bool(value("inputs:normalize", False)),
             "shadow_enable": bool(value("inputs:shadow:enable", True)), "world_matrix": matrix.tolist()}
    if kind == "distant":
        light["angle_deg"] = float(value("inputs:angle", 0.53))
        light["toward_light"] = (matrix[2, :3] / np.linalg.norm(matrix[2, :3])).tolist()
        return light, None
    # Kit authors PhotometricAreaLightAPI, which plain pxr does not register, so GetAppliedSchemas would drop it
    listed = prim.GetMetadata("apiSchemas")
    schemas = set(listed.GetAddedOrExplicitItems()) if listed else set()
    cone_attribute = prim.GetAttribute("inputs:shaping:cone:angle")
    shaped = "ShapingAPI" in schemas or bool(cone_attribute and cone_attribute.HasAuthoredValue())
    power = value("photometric:power", None) if "PhotometricAreaLightAPI" in schemas else None
    light.update({"radius": float(value("inputs:radius", 0.5)), "treat_as_point": bool(value("treatAsPoint", False)),
                  "cone_angle_deg": float(value("inputs:shaping:cone:angle", 90.0)) if shaped else None,
                  "cone_softness": float(value("inputs:shaping:cone:softness", 0.0)),
                  "focus": float(value("inputs:shaping:focus", 0.0)),
                  "photometric_power": None if power is None else float(power)})
    return light, None


def _material_fallback(color: tuple[float, float, float]) -> dict[str, Any]:
    return {"diffuseColor": tuple(float(c) for c in color), "emissiveColor": (0.0, 0.0, 0.0), "specularColor": (0.0, 0.0, 0.0), "roughness": 0.5, "metallic": 0.0, "opacity": 1.0, "ior": DEFAULT_IOR, "useSpecularWorkflow": 0.0, "normal": (0.0, 0.0, 1.0), "clearcoat": 0.0, "textures": {}}


def camera_frame(view: dict[str, Any], stage_up: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """A view's eye and camera axes (rows right, up, back; the camera looks down -back).

    A 'camera_to_world' USD row-vector matrix gives them directly (rows 0-2 are the camera's X, Y, Z axes, row 3 the
    eye); otherwise they are rebuilt from position, look_at and up as the arm always did.
    """
    if "camera_to_world" in view:
        matrix = np.asarray(view["camera_to_world"], dtype=np.float64)
        axes = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=1, keepdims=True)
        return matrix[3, :3].copy(), axes
    eye = np.asarray(view["position"], dtype=np.float64)
    target = np.asarray(view["look_at"], dtype=np.float64)
    up = np.asarray(view.get("up") or stage_up, dtype=np.float64)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    true_up = np.cross(back, right)
    return eye, np.stack([right, true_up, back])


class Renderer:
    """The scene on the device and the raster pipeline over it.

    normal_maps wires the materials' tangent-space normal textures; its owner is the caller (the material stage
    receipt, read by render_flight and by main() through stage_normal_maps).
    """

    def __init__(self, scene: dict[str, Any], device: Any, *, ssaa: int = SSAA, lighting: dict[str, Any] | None = None,
                 class_family: Any = None, normal_maps: bool = False) -> None:
        import nvdiffrast.torch as dr
        import torch
        from PIL import Image

        self.torch, self.dr, self.device = torch, dr, device
        self.ssaa = int(ssaa)
        self.normal_maps = bool(normal_maps)
        self.lighting = resolve_lighting(lighting)
        self.metres_per_unit = float(scene["meters_per_unit"])
        self.context = dr.RasterizeCudaContext(device=device)
        triangles = scene["positions"].shape[0]
        self.triangles = triangles
        self.pos = torch.from_numpy(scene["positions"].reshape(-1, 3)).to(device)
        self.nrm = torch.from_numpy(scene["normals"].reshape(-1, 3)).to(device)
        self.uv = torch.from_numpy(scene["uvs"].reshape(-1, 2)).to(device)
        self.tri = torch.arange(triangles * 3, dtype=torch.int32, device=device).reshape(-1, 3)
        self.tri_material = torch.from_numpy(scene["material_ids"]).to(device)
        self.tri_instance = torch.from_numpy(scene["instance_ids"]).to(device)
        self.tri_has_uv = torch.from_numpy(scene["has_uv"]).to(device)
        casts = torch.from_numpy(scene["casts_shadows"]).to(device)
        on_inspector = torch.from_numpy(scene["inspector_tri"]).to(device)
        self.tri_shadow = self.tri[casts].contiguous()
        # the Inspector moves every frame: its triangles cast only into their own maps, never into the static ones
        self.tri_static = self.tri[casts & ~on_inspector].contiguous()
        self.tri_inspector = self.tri[casts & on_inspector].contiguous()
        self.inspector_vertices = self.tri[on_inspector].reshape(-1).long()
        self.inspector_stage_pos = self.pos[self.inspector_vertices].clone()
        self.inspector_stage_nrm = self.nrm[self.inspector_vertices].clone()
        instance_class = torch.tensor([scene["classes"][entry["class"]] for entry in scene["instances"]], dtype=torch.int64, device=device)
        self.tri_class = instance_class[self.tri_instance]
        # class ID -> uint8 family ID for the mask buffer; without a table the renderer produces no mask
        self.class_family = (None if class_family is None
                             else torch.as_tensor(np.asarray(class_family, dtype=np.uint8), device=device))
        materials = scene["materials"]
        self.materials = materials

        def column(name: str, width: int) -> Any:
            values = [m[name] if isinstance(m[name], tuple) else (m[name],) for m in materials]
            return torch.tensor([list(v)[:width] + [0.0] * (width - len(v)) for v in values], dtype=torch.float32, device=device)

        self.mat_diffuse, self.mat_emissive, self.mat_specular = column("diffuseColor", 3), column("emissiveColor", 3), column("specularColor", 3)
        self.mat_roughness, self.mat_metallic, self.mat_ior = column("roughness", 1)[:, 0], column("metallic", 1)[:, 0], column("ior", 1)[:, 0]
        self.mat_spec_workflow = column("useSpecularWorkflow", 1)[:, 0]
        self.textures: dict[str, Any] = {}
        # normal maps on the device with rows flipped to USD st, each with its mip chain built once; files with the
        # same bytes (Group 1 ships identical maps under several names) and the same decode share one device copy
        self.normal_textures: dict[str, dict[str, Any]] = {}
        loaded_normals: dict[tuple[str, bool], dict[str, Any]] = {}
        self.texture_uses: list[tuple[int, str, TextureRef]] = []
        for index, material in enumerate(materials):
            for name, ref in material["textures"].items():
                if name == "normal":
                    if not self.normal_maps:
                        continue
                    _require_rgb_normal(ref)
                    if ref.path not in self.normal_textures:
                        digest = run_digest(Path(ref.path))
                        if (digest, ref.srgb) not in loaded_normals:
                            loaded_normals[digest, ref.srgb] = self._normal_texture(ref)
                        self.normal_textures[ref.path] = {**loaded_normals[digest, ref.srgb], "sha256": digest,
                                                          "srgb": ref.srgb}
                elif ref.path not in self.textures:
                    image = np.asarray(Image.open(ref.path).convert("RGBA"), dtype=np.float32) / 255.0
                    self.textures[ref.path] = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
                self.texture_uses.append((index, name, ref))
        # Normal maps alone need the st derivatives (their mip level) and the corner tangents (their frame), so
        # neither is computed nor uploaded without one.
        self.needs_derivatives = bool(self.normal_textures)
        self.tan = None
        if self.needs_derivatives:
            if scene.get("tangents") is None:
                raise ValueError("normal maps need the mesh tangents: extract the stage with tangents=True")
            self.tan = torch.from_numpy(scene["tangents"].reshape(-1, 4)).to(device)
            self.inspector_stage_tan = self.tan[self.inspector_vertices].clone()
        self.lights = scene["lights"]
        # prim paths of the lights that shade (None: all); set_light_subset owns it, shadow maps never depend on it
        self.active_lights: frozenset[str] | None = None
        self.instances = scene["instances"]
        self.stage_up = [0.0, 0.0, 1.0] if scene["up_axis"] == "Z" else [0.0, 1.0, 0.0]
        positions = scene["positions"]
        static = positions[~scene["inspector_tri"]] if (~scene["inspector_tri"]).any() else positions
        bounds = static.reshape(-1, 3)
        self.bounds_min = torch.from_numpy(bounds.min(axis=0)).to(device)
        self.bounds_max = torch.from_numpy(bounds.max(axis=0)).to(device)
        self.static_centre = (self.bounds_min + self.bounds_max) / 2
        self.static_centre_np = (bounds.min(axis=0) + bounds.max(axis=0)).astype(np.float64) / 2
        self.static_radius = float(torch.linalg.norm(self.bounds_max - self.bounds_min) / 2) * 1.01
        self.pcf_disk = _vogel_disk(PCF_TAPS)
        self.light_state = [self._light_state(light) for light in self.lights]
        self.shadows = [self._light_shadows(light, state, self.tri_static)
                        for light, state in zip(self.lights, self.light_state, strict=True)]
        self._update_inspector_shadows()

    def model(self) -> dict[str, Any]:
        """What this renderer models and leaves out, with every constant that shapes an image."""
        return {
            "schema": SCHEMA, "derived_from": DERIVED_FROM,
            "visibility": "rasterized, pixel centres, no culling",
            "shading": "UsdPreviewSurface: Lambert diffuse, GGX specular (alpha = roughness squared) widened by the "
                       "light's angular radius, Smith-Schlick geometry, Schlick Fresnel; per-light diffuse and "
                       "specular weights",
            "distant_lights": "angular size softens the cosine near the horizon and widens the specular lobe; "
                              "irradiance = intensity x 2^exposure x colour x (1 if normalize else "
                              "distant_unnormalized_factor)",
            "sphere_lights": "point lamps (radius only widens the lobe, and not with treatAsPoint), cone "
                             "smoothstep(cos(angle), cos(angle x (1 - softness))), inverse-square falloff, colour "
                             "temperature from UsdLux's blackbody table",
            "materials": "UsdPreviewSurface per mesh, per face where a materialBind GeomSubset binds its own",
            "shadows": "static orthographic maps over the non-Inspector scene from non-Inspector casters; per-frame "
                       "Inspector caster maps per distant light when it can shadow the scene; per-frame perspective "
                       "maps per lamp with the Inspector excluded as caster; fixed-kernel PCF of radius "
                       "tan(angle / 2) x penumbra_reference_m, no blocker search; prims with "
                       "primvars:doNotCastShadows are left out of every map, as RTX leaves them out of shadow rays",
            "changes_from_arm_v1": ["authored normals transformed by the inverse transpose (arm v1 used the inverse)",
                                    "per-face GeomSubset materials (arm v1 gave every face the mesh's material)",
                                    "receivers outside a shadow map are lit (arm v1 clamped to the edge texel)",
                                    "sphere lamps, per-light diffuse/specular weights, angular size, colour "
                                    "temperature and moving Inspector shadows",
                                    "light subsets that shade chosen lights only (or none, for the emission "
                                    "baseline), for single-light calibration",
                                    "normal maps read through per-vertex tangents from each mesh's st and trilinear "
                                    "mip-mapped lookups whose level follows the analytic st derivatives (arm v1: a "
                                    "screen-space cotangent frame and bilinear lookups without mipmaps, which "
                                    "streaked); the two-sided flip follows the perturbation, shadows follow the "
                                    "geometric normal and a mapped normal is kept in the visible hemisphere"],
            "not_modelled": ["bounce light", "reflections of the scene and of the dome", "dome illumination",
                             "contact-hardening (PCSS) penumbrae", "Inspector self-shadowing when its maps are skipped",
                             "opacity and translucency", "clearcoat",
                             "background: StarDome stars and the Sun disc (black background; RT/PT show both)"],
            "ssaa": self.ssaa, "shadow_map_px": SHADOW_MAP_PX, "wide_shadow_map_px": WIDE_SHADOW_MAP_PX,
            "spot_shadow_map_px": SPOT_SHADOW_MAP_PX, "inspector_shadow_map_px": INSPECTOR_SHADOW_MAP_PX,
            "inspector_shadows": INSPECTOR_SHADOWS, "normal_maps": self.normal_maps,
            "normal_mapping": None if not self.normal_textures else {
                "tangents": "per corner from the mesh st: area-weighted unit dP/du and dP/dv summed per shared "
                            "vertex and UV orientation, Gram-Schmidt against the corner normal, handedness from "
                            "dP/dv; interpolated and re-orthogonalised per pixel (not MikkTSpace)",
                "lookup": "nvdiffrast linear-mipmap-linear, repeat wrap, level from st derivatives; box-filtered mip "
                          "chain built once per texture",
                "decode": "texel x scale + bias of the UsdUVTexture (the material stage folds the MDL strength "
                          "into both), then renormalised; a texture whose sourceColorSpace is sRGB (how RTX reads "
                          "an MDL normal image without colorSpace metadata) is decoded per texel first",
                "shadows": "the shadow-map test and its slope-scaled bias use the interpolated (geometric) normal, "
                           "turned toward the viewer; a pixel takes a light only where that normal is above the "
                           "light's horizon band and the perturbed one gives a positive cosine",
                "view_hemisphere": f"a mapped normal with n.v below {MIN_MAPPED_N_DOT_V:g} (after the two-sided "
                                   "flip) is bent toward the view vector, n' = normalize(n + v (min - n.v)), so its "
                                   "n.v is about that minimum (MDL-style normal adaptation; unadapted such texels "
                                   "shade almost black)",
                "not_modelled": "normal variation below a shading sample (no Toksvig or LEAN roughness): the mip "
                                "average flattens it; nor the MDL's normal-induced roughness "
                                "(geometry_normal_roughness_strength, default 1, recorded per material in the "
                                "material stage receipt)",
                "textures": [{"path": path, "sha256": entry["sha256"], "srgb": entry["srgb"],
                              "size": entry["size"], "mip_levels": len(entry["mip"])}
                             for path, entry in self.normal_textures.items()],
                "device_copies": len({id(entry["tex"]) for entry in self.normal_textures.values()})},
            "shadow_bias_texels": SHADOW_BIAS_TEXELS, "penumbra_reference_m": PENUMBRA_REFERENCE_M,
            "pcf_taps": PCF_TAPS, "min_roughness": MIN_ROUGHNESS, "lighting": self.lighting,
            "light_subset": None if self.active_lights is None else sorted(self.active_lights),
        }

    def set_light_subset(self, prims: Any = None) -> None:
        """Shade only the lights with these prim paths from the next render on; None shades every light again.

        An empty subset shades no light, leaving emission and ambient: the baseline that a single light's render is
        measured against. Every light keeps its shadow maps, so a subset changes which lights add radiance and
        nothing else.
        """
        if prims is None:
            self.active_lights = None
            return
        chosen = frozenset(str(prim) for prim in prims)
        unknown = sorted(chosen - {light["prim"] for light in self.lights})
        if unknown:
            raise ValueError(f"a light subset names only the renderer's lights; unknown: {unknown}")
        self.active_lights = chosen

    def set_frame(self, inspector_delta: Any, light_world: dict[str, Any]) -> dict[str, float]:
        """Move the Inspector's triangles by a rigid row-vector delta and every light to its recorded world matrix.

        Distant lights normally never move; one that does gets its static map rebuilt. Lamp spot maps and Inspector
        caster maps are rebuilt every frame. Returns the pose and shadow update times in milliseconds, the number of
        static maps rebuilt and the number of Inspector caster maps now in use.
        """
        torch = self.torch
        started = time.perf_counter()
        delta = np.asarray(inspector_delta, dtype=np.float64)
        rotation = delta[:3, :3] if delta.shape == (4, 4) else None
        if (rotation is None or not np.allclose(delta[:, 3], (0, 0, 0, 1), atol=1e-6)
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0):
            raise ValueError("Inspector delta must be a rigid row-vector transform")
        if len(self.inspector_vertices):
            r = torch.tensor(rotation, dtype=torch.float32, device=self.device)
            t = torch.tensor(delta[3, :3], dtype=torch.float32, device=self.device)
            self.pos.index_copy_(0, self.inspector_vertices, self.inspector_stage_pos @ r + t)
            self.nrm.index_copy_(0, self.inspector_vertices, self.inspector_stage_nrm @ r)
            if self.tan is not None:
                # a proper rotation turns the tangent like the normal and keeps the handedness
                stage_tan = self.inspector_stage_tan
                self.tan.index_copy_(0, self.inspector_vertices, torch.cat([stage_tan[:, :3] @ r, stage_tan[:, 3:]], 1))
        moved = []
        for index, (light, state) in enumerate(zip(self.lights, self.light_state, strict=True)):
            if light["prim"] not in light_world:
                raise ValueError(f"no recorded world matrix for light {light['prim']}")
            matrix = np.asarray(light_world[light["prim"]], dtype=np.float64)
            if light["type"] == "sphere":
                state.update(position=self._tensor(matrix[3, :3]),
                             axis=self._tensor(-matrix[2, :3] / np.linalg.norm(matrix[2, :3])))
                moved.append(index)
                continue
            toward = matrix[2, :3] / np.linalg.norm(matrix[2, :3])
            if not np.allclose(toward, state["toward_np"], atol=1e-6):
                state.update(toward_np=toward, toward=self._tensor(toward))
                moved.append(index)
        self._synchronize()
        pose_ms = (time.perf_counter() - started) * 1e3
        started = time.perf_counter()
        for index in moved:
            self.shadows[index] = self._light_shadows(self.lights[index], self.light_state[index], self.tri_static)
        self._update_inspector_shadows()
        self._synchronize()
        return {"pose_update_ms": pose_ms, "shadow_update_ms": (time.perf_counter() - started) * 1e3,
                "static_maps_rebuilt": sum(self.lights[index]["type"] == "distant" for index in moved),
                "inspector_maps": sum(shadow.get("inspector") is not None for shadow in self.shadows)}

    def _tensor(self, values: Any) -> Any:
        return self.torch.tensor(np.asarray(values, dtype=np.float64), dtype=self.torch.float32, device=self.device)

    def _synchronize(self) -> None:
        if self.torch.device(self.device).type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _light_state(self, light: dict[str, Any]) -> dict[str, Any]:
        """A light's device-side direction or position and its radiometric constants under the calibrated lighting."""
        if light["type"] == "distant":
            half = math.radians(light["angle_deg"]) / 2.0
            toward = np.asarray(light["toward_light"], dtype=np.float64)
            irradiance = distant_irradiance(light, self.lighting["distant_unnormalized_factor"])
            return {"toward_np": toward, "toward": self._tensor(toward), "irradiance": self._tensor(irradiance),
                    "sin_half_angle": math.sin(half), "tan_half_angle": math.tan(half)}
        matrix = np.asarray(light["world_matrix"], dtype=np.float64)
        cone = light["cone_angle_deg"]
        intensity = lamp_intensity(light, self.lighting["lamp_intensity_mode"]) * np.asarray(light["color"])
        state = {"position": self._tensor(matrix[3, :3]),
                 "axis": self._tensor(-matrix[2, :3] / np.linalg.norm(matrix[2, :3])),
                 "intensity": self._tensor(intensity), "radius": 0.0 if light["treat_as_point"] else light["radius"],
                 "focus": light["focus"], "cos_outer": None, "cos_inner": None, "half_angle": None}
        if cone is not None:
            state.update(cos_outer=math.cos(math.radians(cone)),
                         cos_inner=math.cos(math.radians(cone * (1.0 - light["cone_softness"]))),
                         half_angle=math.radians(min(cone + SPOT_FRUSTUM_MARGIN_DEG, 80.0)))
        return state

    def _light_shadows(self, light: dict[str, Any], state: dict[str, Any], casters: Any) -> dict[str, Any]:
        """A light's maps from the given (non-Inspector) casters: a distant light's static map, a lamp's spot map.

        A distant light's Inspector map starts empty and is filled by _update_inspector_shadows.
        """
        if light["type"] == "sphere":
            return {"spot": self._spot_map(state, casters) if light["shadow_enable"] else None}
        if not light["shadow_enable"]:
            return {"static": None, "inspector": None}
        px = SHADOW_MAP_PX if light["angle_deg"] < WIDE_LIGHT_ANGLE_DEG else WIDE_SHADOW_MAP_PX
        static = self._shadow_map(state["toward"], casters, self.static_centre, self.static_radius, px,
                                  state["tan_half_angle"])
        return {"static": static, "inspector": None}

    def _update_inspector_shadows(self) -> None:
        """Rebuild each distant light's Inspector caster map where the Inspector can shadow the scene, else drop it."""
        sphere = self._inspector_sphere() if INSPECTOR_SHADOWS else None
        centre = None if sphere is None else sphere[0].cpu().numpy()
        for light, state, shadow in zip(self.lights, self.light_state, self.shadows, strict=True):
            if light["type"] != "distant" or not light["shadow_enable"]:
                continue
            shadow["inspector"] = None
            if sphere is not None and inspector_can_shadow(state["toward_np"], centre, sphere[1],
                                                           self.static_centre_np, self.static_radius):
                shadow["inspector"] = self._shadow_map(state["toward"], self.tri_inspector, sphere[0], sphere[1],
                                                       INSPECTOR_SHADOW_MAP_PX, state["tan_half_angle"])

    def _inspector_sphere(self) -> tuple[Any, float] | None:
        """Centre and radius of a sphere around the Inspector's current casting triangles, or None without any."""
        if not len(self.tri_inspector):
            return None
        lo, hi = self.torch.aminmax(self.pos[self.inspector_vertices], dim=0)
        return (lo + hi) / 2, float(self.torch.linalg.norm(hi - lo) / 2) * 1.01

    def _shadow_map(self, toward: Any, casters: Any, centre: Any, radius: float, px: int,
                    tan_half_angle: float) -> dict[str, Any] | None:
        """An orthographic depth map from a distant light over a bounding sphere, rasterized from the given casters.

        Depth is stored in stage units along the light's travel from the sphere centre, +inf where nothing casts; the
        PCF kernel spans the penumbra the light's angular radius gives at PENUMBRA_REFERENCE_M from the caster.
        """
        torch = self.torch
        if not len(casters):
            return None
        forward = -toward
        right, up = self._light_frame(forward)
        rel = self.pos - centre
        x, y, z = rel @ right, rel @ up, rel @ forward
        clip = torch.stack([x / radius, y / radius, z / radius, torch.ones_like(x)], dim=-1)
        rast, _ = self.dr.rasterize(self.context, clip[None].contiguous(), casters, resolution=[px, px])
        covered = rast[0, ..., 3] > 0
        depth = torch.where(covered, rast[0, ..., 2] * radius, torch.full_like(rast[0, ..., 2], float("inf")))
        texel = 2 * radius / px
        return {"kind": "ortho", "right": right, "up": up, "forward": forward, "centre": centre, "radius": radius,
                "depth": depth, "px": px, "texel_m": texel,
                "kernel_px": tan_half_angle * PENUMBRA_REFERENCE_M / self.metres_per_unit / texel}

    def _spot_map(self, state: dict[str, Any], casters: Any) -> dict[str, Any] | None:
        """A perspective depth map from a lamp over its cone, storing distance along the lamp axis; None if unshaped."""
        torch = self.torch
        if not len(casters) or state["half_angle"] is None:
            return None
        axis, position = state["axis"], state["position"]
        right, up = self._light_frame(axis)
        near, far = (value / self.metres_per_unit for value in SPOT_DEPTH_RANGE_M)
        tan_half = math.tan(state["half_angle"])
        rel = self.pos - position
        x, y, d = rel @ right, rel @ up, rel @ axis
        clip = torch.stack([x / tan_half, y / tan_half, ((far + near) * d - 2 * far * near) / (far - near), d], dim=-1)
        rast, _ = self.dr.rasterize(self.context, clip[None].contiguous(), casters,
                                    resolution=[SPOT_SHADOW_MAP_PX, SPOT_SHADOW_MAP_PX])
        distance, _ = self.dr.interpolate(d[None, :, None].contiguous(), rast, casters)
        far_away = torch.full_like(distance[0, ..., 0], float("inf"))
        depth = torch.where(rast[0, ..., 3] > 0, distance[0, ..., 0], far_away)
        return {"kind": "spot", "position": position, "right": right, "up": up, "axis": axis, "tan_half": tan_half,
                "near": near, "depth": depth, "px": SPOT_SHADOW_MAP_PX, "kernel_px": 0.0}

    def _light_frame(self, forward: Any) -> tuple[Any, Any]:
        """Right and up axes of a shadow map looking along forward."""
        torch = self.torch
        helper = torch.tensor([0.0, 0.0, 1.0] if abs(float(forward[2])) < 0.9 else [1.0, 0.0, 0.0], device=self.device)
        right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
        return right, torch.linalg.cross(right, forward)

    def _visibility(self, shadow: dict[str, Any] | None, points: Any, slope: Any) -> Any:
        """Shadow-map visibility of world points: lit outside the map, percentage-closer filtered inside it.

        The bias grows with the receiver's slope over the kernel, so a wide kernel does not shadow its own surface.
        """
        torch = self.torch
        if shadow is None:
            return torch.ones(len(points), device=self.device)
        size = shadow["px"]
        if shadow["kind"] == "ortho":
            rel = points - shadow["centre"]
            u = (rel @ shadow["right"]) / shadow["radius"]
            v = (rel @ shadow["up"]) / shadow["radius"]
            z = rel @ shadow["forward"]
            texel = shadow["texel_m"]
            inside = (u.abs() <= 1) & (v.abs() <= 1)
        else:
            rel = points - shadow["position"]
            z = rel @ shadow["axis"]
            reach = z.clamp(min=shadow["near"]) * shadow["tan_half"]
            u, v = (rel @ shadow["right"]) / reach, (rel @ shadow["up"]) / reach
            texel = 2 * reach / size
            inside = (z > shadow["near"]) & (u.abs() <= 1) & (v.abs() <= 1)
        kernel = shadow["kernel_px"]
        bias = texel * (SHADOW_BIAS_TEXELS + max(kernel, 1.0) * slope)
        fx = (u * 0.5 + 0.5) * size - 0.5
        fy = (v * 0.5 + 0.5) * size - 0.5
        total = torch.zeros_like(u)
        if kernel <= 1.0:
            x0, y0 = torch.floor(fx).long(), torch.floor(fy).long()
            wx, wy = fx - x0, fy - y0
            corners = ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy))
            for dx, dy, weight in corners:
                xs = (x0 + dx).clamp(0, size - 1)
                ys = (y0 + dy).clamp(0, size - 1)
                stored = shadow["depth"][ys, xs]
                total = total + weight * (z <= stored + bias).float()
        else:
            for ox, oy in (self.pcf_disk * kernel).tolist():
                xs = torch.round(fx + ox).long().clamp(0, size - 1)
                ys = torch.round(fy + oy).long().clamp(0, size - 1)
                total = total + (z <= shadow["depth"][ys, xs] + bias).float()
            total = total / len(self.pcf_disk)
        return torch.where(inside, total, torch.ones_like(total))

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
        """An 8-bit RGB normal texture as a [1, H, W, 3] device tensor whose row 0 is the image's bottom row, so
        nvdiffrast's v runs up like USD st, with its mip chain (mip_chain) built once. An sRGB-tagged texture is
        decoded per texel before the mip chain is built, as the GPU filters sRGB textures."""
        from PIL import Image

        _require_rgb_normal(ref)
        with Image.open(ref.path) as image:
            if image.mode not in ("RGB", "RGBA"):
                raise ValueError(f"a normal texture must be 8-bit RGB(A), not {image.mode}: {ref.path}")
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        if ref.srgb:
            pixels = np.where(pixels <= 0.04045, pixels / 12.92, ((pixels + 0.055) / 1.055) ** 2.4).astype(np.float32)
        texture = self.torch.from_numpy(np.ascontiguousarray(pixels[::-1]))[None].to(self.device).contiguous()
        return {"tex": texture, "mip": mip_chain(texture), "size": [int(pixels.shape[1]), int(pixels.shape[0])]}

    def _sample_normal(self, ref: TextureRef, st: Any, st_da: Any) -> Any:
        """Raw normal texels (N, 3) at USD st: trilinear and repeating, the mip level chosen from the image-space st
        derivatives st_da (N, 4: ds/dx, ds/dy, dt/dx, dt/dy)."""
        entry = self.normal_textures[ref.path]
        uv = st.reshape(1, 1, -1, 2).contiguous()
        if not entry["mip"]:   # a 1 x 1 texture has no mip level to choose
            return self.dr.texture(entry["tex"], uv, filter_mode="linear", boundary_mode="wrap")[0, 0]
        return self.dr.texture(entry["tex"], uv, uv_da=st_da.reshape(1, 1, -1, 4).contiguous(), mip=entry["mip"],
                               filter_mode="linear-mipmap-linear", boundary_mode="wrap")[0, 0]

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
        eye, axes = camera_frame(view, self.stage_up)
        focal = float(view["focal_length_mm"])
        horizontal = float(view["horizontal_aperture_mm"])
        vertical = float(view.get("vertical_aperture_mm", horizontal * height / width))
        fx, fy = width * focal / horizontal, height * focal / vertical
        basis = torch.tensor(axes, dtype=torch.float32, device=self.device)
        eye_t = torch.tensor(eye, dtype=torch.float32, device=self.device)
        cam = (self.pos - eye_t) @ basis.T
        x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]
        clip = torch.stack([(2 * fx / width) * x, (2 * fy / height) * y, ((far + near) / (near - far)) * z + (2 * far * near / (near - far)), -z], dim=-1)
        return clip, eye_t, {"fx": fx, "fy": fy, "cx": width / 2.0, "cy": height / 2.0, "focal_length_mm": focal, "horizontal_aperture_mm": horizontal, "vertical_aperture_mm": vertical}

    def render(self, view: dict[str, Any], width: int, height: int, near: float, far: float, *,
               gain: float | None = None, extras: bool = False) -> dict[str, Any]:
        """One view as device tensors, top row first: a pixel-centre geometry pass and a supersampled shading pass.

        Returns linear radiance 'color' (H, W, 3) and SSAA 'coverage'; the uint8 family 'mask' (0 background) when
        the renderer has a class-to-family table; with gain, 'hdr' = clamp(color x gain, 0, 65504) as float16; with
        extras, the arm's distance, normal, instance and class buffers. Both passes are timed on the device.
        """
        torch, dr = self.torch, self.dr
        timings: dict[str, float] = {}
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push("rtx_render")
        clip, eye, intrinsics = self._clip(view, width, height, near, far)
        start.record()
        rast, _ = dr.rasterize(self.context, clip[None].contiguous(), self.tri, resolution=[height, width])
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        safe = tri_id.clamp(min=0)
        pixel_buffers: dict[str, Any] = {}
        if self.class_family is not None:
            background = torch.zeros_like(tri_id, dtype=torch.uint8)
            pixel_buffers["mask"] = torch.where(covered, self.class_family[self.tri_class[safe]], background)
        if extras:
            world, _ = dr.interpolate(self.pos[None], rast, self.tri)
            normal, _ = dr.interpolate(self.nrm[None], rast, self.tri)
            far_away = torch.full_like(tri_id, float("inf"), dtype=torch.float32)
            distance = torch.linalg.norm(world[0] - eye, dim=-1)
            pixel_buffers["distance_to_camera"] = torch.where(covered, distance, far_away)
            pixel_buffers["normals"] = torch.nn.functional.normalize(normal[0], dim=-1) * covered[..., None]
            pixel_buffers["instance_id"] = torch.where(covered, self.tri_instance[safe], torch.full_like(tri_id, -1))
            pixel_buffers["semantic_id"] = torch.where(covered, self.tri_class[safe], torch.zeros_like(tri_id))
        stop.record()
        torch.cuda.synchronize()
        timings["geometry_pass_ms"] = start.elapsed_time(stop)
        start.record()
        ssaa = self.ssaa
        color, coverage = self._shade(clip, eye, width * ssaa, height * ssaa)
        color = color.reshape(height, ssaa, width, ssaa, 3).mean(dim=(1, 3))
        coverage = coverage.reshape(height, ssaa, width, ssaa).mean(dim=(1, 3))
        stop.record()
        torch.cuda.synchronize()
        timings["shading_pass_ms"] = start.elapsed_time(stop)
        timings["total_ms"] = timings["geometry_pass_ms"] + timings["shading_pass_ms"]
        torch.cuda.nvtx.range_pop()
        # nvdiffrast writes the bottom row first (OpenGL); every buffer is flipped to top row first
        buffers = {"color": color, "coverage": coverage, **pixel_buffers}
        out = {name: torch.flip(value, dims=[0]) for name, value in buffers.items()}
        if gain is not None:
            out["hdr"] = torch.clamp(out["color"] * gain, 0.0, HALF_MAX).half()
        out.update(intrinsics=intrinsics, timing=timings)
        return out

    def arm_buffers(self, result: dict[str, Any]) -> dict[str, np.ndarray]:
        """The arm's five host buffers from a render with extras: HdrColor RGBA (alpha = coverage), depth, IDs."""
        torch = self.torch
        rgba = torch.cat([result["color"], result["coverage"][..., None]], dim=-1)
        return {
            "HdrColor": rgba.cpu().numpy().astype(np.float32),
            "distance_to_camera": result["distance_to_camera"].cpu().numpy().astype(np.float32),
            "normals": result["normals"].cpu().numpy().astype(np.float32),
            "instance_id": result["instance_id"].cpu().numpy().astype(np.int32),
            "semantic_id": result["semantic_id"].cpu().numpy().astype(np.int32),
        }

    def _host(self, tensor: Any, dtype: Any = np.float32) -> np.ndarray:
        """A device buffer flipped to top row first and copied to the host."""
        return self.torch.flip(tensor, dims=[0]).cpu().numpy().astype(dtype)

    def stage_buffers(self, view: dict[str, Any], width: int, height: int, near: float, far: float) -> dict[str, np.ndarray]:
        """The pipeline's intermediate buffers for one view: what the rasterizer resolved per pixel and what each shading term contributed."""
        torch, dr = self.torch, self.dr
        ssaa = self.ssaa
        clip, eye, _ = self._clip(view, width, height, near, far)
        rast, _ = dr.rasterize(self.context, clip[None].contiguous(), self.tri, resolution=[height, width])
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        uv, _ = dr.interpolate(self.uv[None], rast, self.tri)
        centre, _ = self._shade(clip, eye, width, height)
        _, _, parts = self._shade(clip, eye, width * ssaa, height * ssaa, components=True)
        out = {
            "triangle_id": self._host(tri_id, np.int32),
            "barycentric": self._host(rast[0, ..., :2] * covered[..., None]),
            "ndc_depth": self._host(torch.where(covered, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], float("nan")))),
            "uv": self._host(uv[0] * covered[..., None]),
            "color_centre_sample": self._host(centre),
        }
        for name, value in parts.items():
            channels = value.shape[-1]
            reduced = value.reshape(height, ssaa, width, ssaa, channels).mean(dim=(1, 3))
            out[name] = self._host(reduced[..., 0] if channels == 1 else reduced)
        return out

    def shadow_images(self, max_px: int) -> list[dict[str, Any]]:
        """Each distant light's static map min-pooled for display, so a thin caster survives, with the light's frame."""
        torch = self.torch
        images = []
        for light, shadows in zip(self.lights, self.shadows, strict=True):
            shadow = shadows.get("static")
            if shadow is None:
                continue
            factor = max(1, math.ceil(shadow["px"] / max_px))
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
        ssaa = self.ssaa
        rows = []
        for step, cut in enumerate(cuts, start=1):
            started = time.perf_counter()
            tri = self.tri[:cut]
            casters = self.tri_shadow[caster_first_corner < 3 * cut].contiguous()
            shadows = [self._light_shadows(light, state, casters)
                       for light, state in zip(self.lights, self.light_state, strict=True)]
            color, _ = self._shade(clip, eye, width * ssaa, height * ssaa, tri=tri, shadows=shadows)
            color = color.reshape(height, ssaa, width, ssaa, 3).mean(dim=(1, 3))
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
        shadows = self.shadows if shadows is None else shadows
        rast, rast_db = dr.rasterize(self.context, clip[None].contiguous(), tri, resolution=[height, width],
                                     grad_db=self.needs_derivatives)
        world, _ = dr.interpolate(self.pos[None], rast, tri)
        if self.needs_derivatives:
            # analytic image-space st derivatives choose each normal map's mip level
            uv, uv_da = dr.interpolate(self.uv[None], rast, tri, rast_db=rast_db, diff_attrs="all")
        else:
            uv, _ = dr.interpolate(self.uv[None], rast, tri)
        tri_id = rast[0, ..., 3].long() - 1
        covered = tri_id >= 0
        pixels = covered.reshape(-1)
        flat_tri = tri_id.reshape(-1)[pixels]
        normal, _ = dr.interpolate(self.nrm[None], rast, tri)
        p = world[0].reshape(-1, 3)[pixels]
        n = torch.nn.functional.normalize(normal[0].reshape(-1, 3)[pixels], dim=-1)
        st = uv[0].reshape(-1, 2)[pixels]
        view_dir = torch.nn.functional.normalize(eye - p, dim=-1)
        # two-sided: the interpolated normal decides the side, as the renderer shows back faces lit rather than
        # culled; a normal map perturbs the authored side and the flip below turns the result toward the viewer
        backside = (n * view_dir).sum(-1, keepdim=True) < 0
        material = self.tri_material[flat_tri]
        diffuse = self.mat_diffuse[material].clone()
        emissive = self.mat_emissive[material].clone()
        specular_color = self.mat_specular[material].clone()
        roughness = self.mat_roughness[material].clone()
        metallic = self.mat_metallic[material].clone()
        ior = self.mat_ior[material]
        spec_workflow = self.mat_spec_workflow[material] > 0.5
        normal_uses = []
        for material_index, name, ref in self.texture_uses:
            mask = material == material_index
            if not bool(mask.any()):
                continue
            if name == "normal":
                normal_uses.append((mask, ref))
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
        # The geometric normal (interpolated, turned toward the viewer) decides shadowing: which pixels face a light
        # and the slope of the shadow bias. Without a normal map it is the shading normal itself (None here).
        n_geom = None
        if normal_uses:
            n_geom = torch.where(backside, -n, n)
            frames, _ = dr.interpolate(self.tan[None], rast, tri)
            frame = frames[0].reshape(-1, 4)[pixels]
            st_da = uv_da[0].reshape(-1, 4)[pixels]
            mapped = torch.zeros(len(n), dtype=torch.bool, device=n.device)
            for mask, ref in normal_uses:
                texel = self._sample_normal(ref, st[mask], st_da[mask])
                n[mask] = perturb_normal(n[mask], frame[mask, :3], frame[mask, 3], texel, ref.scale, ref.bias)
                mapped |= mask
        n = torch.where(backside, -n, n)
        if n_geom is not None:
            n = torch.where(mapped[:, None], visible_shading_normal(n, view_dir, MIN_MAPPED_N_DOT_V), n)
        alpha = torch.clamp(roughness, min=MIN_ROUGHNESS) ** 2
        f0_dielectric = (((1 - ior) / (1 + ior)) ** 2)[:, None].expand(-1, 3)
        f0 = torch.where(spec_workflow[:, None], specular_color, f0_dielectric * (1 - metallic[:, None]) + diffuse * metallic[:, None])
        diffuse_albedo = torch.where(spec_workflow[:, None], diffuse, diffuse * (1 - metallic[:, None]))
        radiance = emissive + diffuse_albedo * torch.tensor(self.lighting["ambient_rgb"], device=self.device)
        # the per-term buffers exist only for stage_buffers; a frame render does not pay for them
        diffuse_radiance = torch.zeros_like(radiance) if components else None
        specular_radiance = torch.zeros_like(radiance) if components else None
        first_visibility = None
        n_dot_v = torch.clamp((n * view_dir).sum(-1), min=1e-4)
        for light, state, shadow in zip(self.lights, self.light_state, shadows, strict=True):
            if self.active_lights is not None and light["prim"] not in self.active_lights:
                continue
            l_dir, irradiance, sin_half = self._incident(light, state, p)
            n_dot_l = (n * l_dir).sum(-1)
            cosine = self._horizon_cosine(n_dot_l, sin_half)
            spec = self._specular(n, view_dir, l_dir, n_dot_v, n_dot_l, alpha, f0, sin_half)
            lit = cosine > 0
            surface_dot_l = n_dot_l
            if n_geom is not None:
                # a wrinkle tilted toward the light neither lights the far side of its sheet nor lowers the bias
                surface_dot_l = (n_geom * l_dir).sum(-1)
                lit = lit & (self._horizon_cosine(surface_dot_l, sin_half) > 0)
            visibility = torch.zeros_like(cosine)
            if bool(lit.any()):
                visibility[lit] = self._light_visibility(light, shadow, p[lit], surface_dot_l[lit])
            weight = irradiance * (cosine * visibility)[:, None]
            diffuse_term = light["diffuse"] * diffuse_albedo * INV_PI * weight
            specular_term = light["specular"] * spec * weight
            radiance = radiance + diffuse_term + specular_term
            if components:
                diffuse_radiance = diffuse_radiance + diffuse_term
                specular_radiance = specular_radiance + specular_term
                if first_visibility is None:
                    first_visibility = visibility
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

    def _incident(self, light: dict[str, Any], state: dict[str, Any], p: Any) -> tuple[Any, Any, Any]:
        """Direction toward the light, normal-incidence irradiance and sine of its angular radius (per point or one)."""
        torch = self.torch
        if light["type"] == "distant":
            return state["toward"], state["irradiance"], state["sin_half_angle"]
        to_light = state["position"] - p
        distance = torch.linalg.norm(to_light, dim=-1).clamp(min=1e-6)
        l_dir = to_light / distance[:, None]
        falloff = 1.0 / (distance * distance)
        if state["cos_outer"] is not None:
            cos_axis = -(l_dir * state["axis"]).sum(-1)
            width = state["cos_inner"] - state["cos_outer"]
            if width > 1e-9:
                t = ((cos_axis - state["cos_outer"]) / width).clamp(0.0, 1.0)
                falloff = falloff * t * t * (3.0 - 2.0 * t)
            else:
                falloff = falloff * (cos_axis >= state["cos_outer"]).float()
            if state["focus"] > 0:
                falloff = falloff * cos_axis.clamp(min=0.0) ** state["focus"]
        sin_half = 0.0 if state["radius"] <= 0 else (state["radius"] / distance).clamp(max=1.0)
        return l_dir, state["intensity"] * falloff[:, None], sin_half

    def _horizon_cosine(self, n_dot_l: Any, sin_half: Any) -> Any:
        """Cosine factor of a light of angular radius asin(sin_half): n.l above its horizon band, quadratic in it."""
        if isinstance(sin_half, float) and sin_half <= 0.0:
            return n_dot_l.clamp(min=0.0)
        s = self.torch.as_tensor(sin_half, device=self.device).clamp(min=1e-6)
        return self.torch.where(n_dot_l >= s, n_dot_l, (n_dot_l + s).clamp(min=0.0) ** 2 / (4 * s))

    def _specular(self, n: Any, view_dir: Any, l_dir: Any, n_dot_v: Any, n_dot_l: Any, alpha: Any, f0: Any,
                  sin_half: Any) -> Any:
        """GGX x Smith-Schlick x Schlick Fresnel BRDF; the normalized GGX lobe widens with the light's angular size."""
        torch = self.torch
        half = torch.nn.functional.normalize(view_dir + l_dir, dim=-1)
        n_dot_h = torch.clamp((n * half).sum(-1), min=0.0)
        v_dot_h = torch.clamp((view_dir * half).sum(-1), min=0.0)
        a2 = alpha * alpha
        if not (isinstance(sin_half, float) and sin_half <= 0.0):
            a2 = a2 + 0.25 * sin_half * (3.0 * alpha + sin_half) / (v_dot_h + 0.001)
        d = a2 / (math.pi * (n_dot_h * n_dot_h * (a2 - 1) + 1) ** 2)
        k = alpha / 2
        n_dot_l = torch.clamp(n_dot_l, min=1e-4)
        g = (n_dot_v / (n_dot_v * (1 - k) + k)) * (n_dot_l / (n_dot_l * (1 - k) + k))
        fresnel = f0 + (1 - f0) * ((1 - v_dot_h) ** 5)[:, None]
        return fresnel * (d * g / (4 * n_dot_v * n_dot_l))[:, None]

    def _light_visibility(self, light: dict[str, Any], shadow: dict[str, Any], p: Any, n_dot_l: Any) -> Any:
        """Shadowing of lit points by one light: static x Inspector maps for a distant light, a lamp's spot map.

        n_dot_l is the geometric surface's cosine to the light (never a normal map's), which sets the slope bias.
        """
        cosine = n_dot_l.clamp(min=0.05, max=1.0)
        slope = (self.torch.sqrt(1.0 - cosine * cosine) / cosine).clamp(max=SHADOW_SLOPE_MAX)
        if light["type"] == "sphere":
            return self._visibility(shadow["spot"], p, slope)
        visibility = self._visibility(shadow["static"], p, slope)
        if shadow["inspector"] is not None:
            visibility = visibility * self._visibility(shadow["inspector"], p, slope)
        return visibility


def stage_normal_maps(stage: Path, requested: str | None = None) -> bool:
    """main()'s normal-map choice: a material stage's receipt decides (off by default), and DT_NVDR_NORMAL_MAPS
    ('0' or '1', passed as requested) may only agree with it; a stage without a receipt uses the variable."""
    from G2_benchmark.capture.material_stage import RECEIPT_FILE, stage_receipt

    if requested not in (None, "", "0", "1"):
        raise ValueError(f"DT_NVDR_NORMAL_MAPS must be 0 or 1, not {requested!r}")
    wanted = None if requested in (None, "") else requested == "1"
    if not (Path(stage).parent / RECEIPT_FILE).is_file():
        return bool(wanted)
    held = stage_receipt(stage)["normal_maps"]
    if wanted is not None and wanted != held:
        raise ValueError(f"DT_NVDR_NORMAL_MAPS={requested} disagrees with the material stage receipt "
                         f"(normal_maps={held}): {stage}")
    return bool(held)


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
    normal_maps = stage_normal_maps(args.stage, os.environ.get("DT_NVDR_NORMAL_MAPS"))
    import torch

    started_all = time.perf_counter()
    near, far = (float(part) for part in args.clipping.split(","))
    views = json.loads(args.views.read_text(encoding="utf-8"))
    device = torch.device("cuda", 0)
    properties = torch.cuda.get_device_properties(device)
    print(f"[NVDR start] stage={args.stage} views={len(views)} px={args.width}x{args.height} ssaa={SSAA} shadow_map_px={SHADOW_MAP_PX} device={properties.name} capability={properties.major}.{properties.minor} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)
    extract_started = time.perf_counter()
    scene = extract(args.stage, tangents=normal_maps)
    extract_s = time.perf_counter() - extract_started
    print(f"[NVDR scene] triangles={scene['positions'].shape[0]:,} instances={len(scene['instances'])} materials={len(scene['materials'])} textured_materials={sum(bool(m['textures']) for m in scene['materials'])} classes={len(scene['classes'])} lights={len(scene['lights'])} skipped={scene['skipped']} extract_s={extract_s:,.1f}", flush=True)
    if not scene["lights"]:
        raise RuntimeError("the stage carries no visible distant or sphere light that lights surfaces")
    upload_started = time.perf_counter()
    renderer = Renderer(scene, device, normal_maps=normal_maps)
    torch.cuda.synchronize()
    upload_s = time.perf_counter() - upload_started
    print(f"[NVDR device] upload_and_shadow_s={upload_s:,.2f} textures={len(renderer.textures)} shadow_texel_m={[round(s['static']['texel_m'], 5) for s in renderer.shadows if s.get('static')]} allocated_mib={torch.cuda.memory_allocated() / 2**20:,.0f}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    captures = []
    shadow_records: list[dict[str, Any]] = []
    for index, view in enumerate(views, start=1):
        result = renderer.render(view, args.width, args.height, near, far, extras=True)
        buffers = renderer.arm_buffers(result)
        timed = [renderer.render(view, args.width, args.height, near, far)["timing"]["total_ms"] for _ in range(args.timed_renders)]
        record: dict[str, Any] = {"view": view["name"], "position": view.get("position"), "look_at": view.get("look_at"), "up": view.get("up"), "camera_to_world": view.get("camera_to_world"), "intrinsics": result["intrinsics"], "clipping_range": [near, far], "buffers": {}, "timing": {**result["timing"], "timed_total_ms": timed, "median_total_ms": float(np.median(timed)) if timed else None}}
        for name in ("HdrColor", "distance_to_camera", "normals", "instance_id", "semantic_id"):
            if view.get("write") and name not in view["write"]:
                continue
            array = buffers[name]
            path = write_buffer(args.out_dir / f"{view['name']}__{name}", array, compress=bool(view.get("compress")))
            record["buffers"][name] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": _digest(array)}
        color = buffers["HdrColor"][..., :3]
        record["color_stats"] = {"nonzero_fraction": float((color.max(axis=-1) > 0).mean()), "max": float(color.max()), "finite_depth_fraction": float(np.isfinite(buffers["distance_to_camera"]).mean())}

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
        median = record["timing"]["median_total_ms"]
        median_text = "n/a" if median is None else f"{median:.2f}"
        print(f"[NVDR view] {index}/{len(views)} name={view['name']} geometry_ms={result['timing']['geometry_pass_ms']:.2f} shading_ms={result['timing']['shading_pass_ms']:.2f} median_total_ms={median_text} finite_depth={record['color_stats']['finite_depth_fraction']:.3f} max={record['color_stats']['max']:.4g}", flush=True)
    materials = [{key: (value if key != "textures" else {name: vars(ref) for name, ref in value.items()}) for key, value in material.items()} for material in scene["materials"]]
    payload = {
        "schema": SCHEMA, "status": "MEASURED", "stage": str(args.stage), "width": args.width, "height": args.height,
        "renderer": "nvdiffrast RasterizeCudaContext", "device": {"name": properties.name, "capability": f"{properties.major}.{properties.minor}", "total_mib": properties.total_memory / 2**20},
        "model": renderer.model(),
        "scene": {"triangles": int(scene["positions"].shape[0]), "instances": len(scene["instances"]), "materials": materials, "classes": scene["classes"], "lights": scene["lights"], "skipped_lights": scene["skipped_lights"], "skipped": scene["skipped"], "meters_per_unit": scene["meters_per_unit"], "up_axis": scene["up_axis"]},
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
