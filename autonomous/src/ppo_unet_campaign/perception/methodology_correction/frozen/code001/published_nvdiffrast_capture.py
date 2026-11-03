#!/usr/bin/env python
"""Render views of a stage through nvdiffrast's CUDA rasterizer with classic raster shading, the independent rasterizing lane of the G1-27 study.

Runs in the pinned raster-nvdiffrast environment (environment/raster-nvdiffrast.requirements.lock) on the allocated
device. Primary visibility is rasterized; shading is the UsdPreviewSurface model the stage's preview variant
declares (Lambert diffuse and a GGX specular lobe with Schlick Fresnel, metallic or specular workflow, colour,
roughness, metallic and tangent-space normal textures), lit by the stage's distant lights as delta lights with a
rasterized shadow map and no bounce light, no reflections of the scene and no ambient term. That is the classic
rasterization model the R2P comparison sets against the path tracer, and every simplification is named in the report.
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
DEFAULT_IOR = 1.5
INV_PI = 1.0 / math.pi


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


@dataclass
class TextureRef:
    path: str
    output: str
    scale: tuple[float, float, float, float]
    bias: tuple[float, float, float, float]
    srgb: bool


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


def extract(stage_path: Path) -> dict[str, Any]:
    """Every visible rendered mesh of the composed stage, de-indexed to triangle corners in world space, with materials, labels and lights."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    positions, normals, uvs, has_uv, material_ids, instance_ids, casters = [], [], [], [], [], [], []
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
            values = np.asarray(normal_values, dtype=np.float64) @ normal_matrix.T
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
        else:
            tri_uv = np.zeros((len(corners), 3, 2))
            uv_flag = 0.0
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        key = str(bound.GetPath()) if bound else "__display_color__"
        if key not in material_index:
            shader = bound.ComputeSurfaceSource()[0] if bound else None
            if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
                spec = _material(shader)
            else:
                color = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
                spec = _material_fallback(tuple(color[0]) if color else (0.18, 0.18, 0.18))
            spec["path"] = key
            material_index[key] = len(materials)
            materials.append(spec)
        labels = prim.GetAttribute("semantics:labels:class").Get() if prim.GetAttribute("semantics:labels:class") else None
        label = str(labels[0]) if labels else "UNLABELLED"
        if label not in classes:
            classes[label] = len(classes) + 1
        instance = len(instances)
        # RTX's per-prim primvar; a prim that sets it is left out of the shadow map exactly as RTX leaves it out of shadow rays
        no_cast = UsdGeom.PrimvarsAPI(prim).GetPrimvar("doNotCastShadows")
        casts = not (no_cast and no_cast.HasAuthoredValue() and bool(no_cast.Get()))
        instances.append({"prim": str(prim.GetPath()), "class": label, "material": key, "triangles": int(len(corners)), "casts_shadows": casts})
        casters.append(np.full(len(corners), casts))
        positions.append(tri_pos)
        normals.append(tri_n)
        uvs.append(tri_uv)
        has_uv.append(np.full(len(corners), uv_flag))
        material_ids.append(np.full(len(corners), material_index[key]))
        instance_ids.append(np.full(len(corners), instance))
    lights = []
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DistantLight):
            light = UsdLux.DistantLight(prim)
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            toward = matrix[2, :3] / np.linalg.norm(matrix[2, :3])
            intensity = float(light.GetIntensityAttr().Get() or 0.0) * 2.0 ** float(light.GetExposureAttr().Get() or 0.0)
            color = np.asarray(light.GetColorAttr().Get() or Gf.Vec3f(1, 1, 1), dtype=np.float64)
            lights.append({"prim": str(prim.GetPath()), "toward_light": toward.tolist(), "irradiance": (intensity * color).tolist(), "angle_deg": float(light.GetAngleAttr().Get() or 0.0), "normalize": bool(light.GetNormalizeAttr().Get())})
    if not positions:
        raise RuntimeError(f"no visible rendered mesh in {stage_path}; skipped {skipped}")
    return {
        "positions": np.concatenate(positions).astype(np.float32),
        "normals": np.concatenate(normals).astype(np.float32),
        "uvs": np.concatenate(uvs).astype(np.float32),
        "has_uv": np.concatenate(has_uv).astype(np.float32),
        "material_ids": np.concatenate(material_ids).astype(np.int64),
        "instance_ids": np.concatenate(instance_ids).astype(np.int64),
        "casts_shadows": np.concatenate(casters).astype(bool),
        "materials": materials, "instances": instances, "classes": classes, "lights": lights, "skipped": skipped,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
    }


def _material_fallback(color: tuple[float, float, float]) -> dict[str, Any]:
    return {"diffuseColor": tuple(float(c) for c in color), "emissiveColor": (0.0, 0.0, 0.0), "specularColor": (0.0, 0.0, 0.0), "roughness": 0.5, "metallic": 0.0, "opacity": 1.0, "ior": DEFAULT_IOR, "useSpecularWorkflow": 0.0, "normal": (0.0, 0.0, 1.0), "clearcoat": 0.0, "textures": {}}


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
        self.textures: dict[str, Any] = {}
        self.texture_uses: list[tuple[int, str, TextureRef]] = []
        for index, material in enumerate(materials):
            for name, ref in material["textures"].items():
                if ref.path not in self.textures:
                    image = np.asarray(Image.open(ref.path).convert("RGBA"), dtype=np.float32) / 255.0
                    self.textures[ref.path] = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
                self.texture_uses.append((index, name, ref))
        self.lights = scene["lights"]
        self.instances = scene["instances"]
        self.stage_up = [0.0, 0.0, 1.0] if scene["up_axis"] == "Z" else [0.0, 1.0, 0.0]
        bounds = scene["positions"].reshape(-1, 3)
        self.bounds_min = torch.from_numpy(bounds.min(axis=0)).to(device)
        self.bounds_max = torch.from_numpy(bounds.max(axis=0)).to(device)
        self.shadow = [self._shadow_map(light) for light in self.lights]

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

    def _visibility(self, shadow: dict[str, Any], points: Any) -> Any:
        """Shadow-map visibility of world points, 2x2 percentage-closer filtered."""
        torch = self.torch
        rel = points - shadow["centre"]
        u = (rel @ shadow["right"]) / shadow["radius"]
        v = (rel @ shadow["up"]) / shadow["radius"]
        z = (rel @ shadow["forward"]) / shadow["radius"]
        size = SHADOW_MAP_PX
        fx = (u * 0.5 + 0.5) * size - 0.5
        fy = (v * 0.5 + 0.5) * size - 0.5
        x0, y0 = torch.floor(fx).long(), torch.floor(fy).long()
        wx, wy = fx - x0, fy - y0
        bias = SHADOW_BIAS_TEXELS * shadow["texel_m"] / shadow["radius"]
        total = torch.zeros_like(u)
        for dx, dy, weight in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            xs = (x0 + dx).clamp(0, size - 1)
            ys = (y0 + dy).clamp(0, size - 1)
            stored = shadow["depth"][ys, xs]
            total = total + weight * (z <= stored + bias).float()
        return total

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
            factor = max(1, math.ceil(SHADOW_MAP_PX / max_px))
            depth = shadow["depth"][None, None]
            reduced = -torch.nn.functional.max_pool2d(-depth, kernel_size=factor, stride=factor)[0, 0]
            images.append({"light": light.get("path"), "depth": self._host(reduced), "reduction": factor, "texel_m": shadow["texel_m"] * factor, "right": shadow["right"].tolist(), "up": shadow["up"].tolist(), "forward": shadow["forward"].tolist()})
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
            shadows = [self._shadow_map(light, casters) if len(casters) else {**shadow, "depth": torch.full_like(shadow["depth"], 2.0)} for light, shadow in zip(self.lights, self.shadow, strict=True)]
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
        material = self.tri_material[flat_tri]
        diffuse = self.mat_diffuse[material].clone()
        emissive = self.mat_emissive[material].clone()
        specular_color = self.mat_specular[material].clone()
        roughness = self.mat_roughness[material].clone()
        metallic = self.mat_metallic[material].clone()
        ior = self.mat_ior[material]
        spec_workflow = self.mat_spec_workflow[material] > 0.5
        tangent_normal = None
        for material_index, name, ref in self.texture_uses:
            mask = material == material_index
            if not bool(mask.any()):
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
            elif name == "normal":
                if tangent_normal is None:
                    tangent_normal = torch.zeros_like(n)
                    tangent_normal[:, 2] = 1.0
                tangent_normal[mask] = values[:, :3]
        if tangent_normal is not None:
            # cotangent frame from screen-space derivatives of position and st, the method real-time rasterizers use without authored tangents
            dpdx, dpdy = world_da[0].reshape(-1, 6)[pixels][:, 0::2], world_da[0].reshape(-1, 6)[pixels][:, 1::2]
            dstdx, dstdy = uv_da[0].reshape(-1, 4)[pixels][:, 0::2], uv_da[0].reshape(-1, 4)[pixels][:, 1::2]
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
        for light, shadow in zip(self.lights, shadows, strict=True):
            l_dir = torch.tensor(light["toward_light"], dtype=torch.float32, device=self.device)
            irradiance = torch.tensor(light["irradiance"], dtype=torch.float32, device=self.device)
            n_dot_l = (n * l_dir).sum(-1)
            lit = n_dot_l > 0
            half = torch.nn.functional.normalize(view_dir + l_dir, dim=-1)
            n_dot_h = torch.clamp((n * half).sum(-1), min=0.0)
            v_dot_h = torch.clamp((view_dir * half).sum(-1), min=0.0)
            a2 = alpha * alpha
            d = a2 / (math.pi * (n_dot_h * n_dot_h * (a2 - 1) + 1) ** 2)
            k = alpha / 2
            g = (n_dot_v / (n_dot_v * (1 - k) + k)) * (torch.clamp(n_dot_l, min=1e-4) / (torch.clamp(n_dot_l, min=1e-4) * (1 - k) + k))
            fresnel = f0 + (1 - f0) * ((1 - v_dot_h) ** 5)[:, None]
            spec = fresnel * (d * g / (4 * n_dot_v * torch.clamp(n_dot_l, min=1e-4)))[:, None]
            brdf = diffuse_albedo * INV_PI + spec
            visibility = self._visibility(shadow, p)
            radiance = radiance + torch.where(lit[:, None], brdf * irradiance * (n_dot_l * visibility)[:, None], torch.zeros_like(brdf))
            if components:
                weight = torch.where(lit, n_dot_l * visibility, torch.zeros_like(n_dot_l))[:, None] * irradiance
                diffuse_radiance = diffuse_radiance + diffuse_albedo * INV_PI * weight
                specular_radiance = specular_radiance + spec * weight
                if first_visibility is None:
                    first_visibility = torch.where(lit, visibility, torch.zeros_like(visibility))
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
    print(f"[NVDR scene] triangles={scene['positions'].shape[0]:,} instances={len(scene['instances'])} materials={len(scene['materials'])} textured_materials={sum(bool(m['textures']) for m in scene['materials'])} classes={len(scene['classes'])} lights={len(scene['lights'])} skipped={scene['skipped']} extract_s={extract_s:,.1f}", flush=True)
    if not scene["lights"]:
        raise RuntimeError("the stage carries no visible distant light; the raster lane lights with distant lights alone")
    upload_started = time.perf_counter()
    renderer = Renderer(scene, device)
    torch.cuda.synchronize()
    upload_s = time.perf_counter() - upload_started
    print(f"[NVDR device] upload_and_shadow_s={upload_s:,.2f} textures={len(renderer.textures)} shadow_texel_m={[round(s['texel_m'], 5) for s in renderer.shadow]} allocated_mib={torch.cuda.memory_allocated() / 2**20:,.0f}", flush=True)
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
        print(f"[NVDR view] {index}/{len(views)} name={view['name']} geometry_ms={result['timing']['geometry_pass_ms']:.2f} shading_ms={result['timing']['shading_pass_ms']:.2f} median_total_ms={record['timing']['median_total_ms']:.2f} finite_depth={record['color_stats']['finite_depth_fraction']:.3f} max={record['color_stats']['max']:.4g}", flush=True)
    materials = [{key: (value if key != "textures" else {name: vars(ref) for name, ref in value.items()}) for key, value in material.items()} for material in scene["materials"]]
    payload = {
        "schema": SCHEMA, "status": "MEASURED", "stage": str(args.stage), "width": args.width, "height": args.height,
        "renderer": "nvdiffrast RasterizeCudaContext", "device": {"name": properties.name, "capability": f"{properties.major}.{properties.minor}", "total_mib": properties.total_memory / 2**20},
        "model": {"visibility": "rasterized, pixel centres, no culling", "shading": "UsdPreviewSurface: Lambert diffuse, GGX specular (alpha = roughness squared), Smith-Schlick geometry, Schlick Fresnel", "lights": "distant lights as delta lights with a rasterized orthographic shadow map, 2x2 PCF, prims with primvars:doNotCastShadows left out of the map", "not_modelled": ["bounce light", "reflections of the scene and of the dome", "ambient or dome illumination", "sun disc penumbra", "opacity and translucency", "clearcoat"], "ssaa": SSAA, "shadow_map_px": SHADOW_MAP_PX, "shadow_bias_texels": SHADOW_BIAS_TEXELS, "min_roughness": MIN_ROUGHNESS},
        "scene": {"triangles": int(scene["positions"].shape[0]), "instances": len(scene["instances"]), "materials": materials, "classes": scene["classes"], "lights": scene["lights"], "skipped": scene["skipped"], "meters_per_unit": scene["meters_per_unit"], "up_axis": scene["up_axis"]},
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
