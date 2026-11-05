#!/usr/bin/env python
"""Render views of a stage through Hydra Storm, the OpenGL rasterizer in the image's omni.usd.libs, headless on an EGL device context.

Runs inside the pinned Isaac Sim container as a step of an existing allocation, with the image's own USD. The
context is created through ctypes against the image's glvnd libEGL, so no Python OpenGL package is needed. Each
attempt on the way to a context is logged, and a failure names every attempt rather than the first. Colour is
read back linear from a float framebuffer, depth from the depth attachment, and eye-space position from Storm's
Peye output when the renderer offers it, so the rasterizer's geometry is compared with the ray tracer's on the
same cameras.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import nvtxranges

SCHEMA = "storm_capture_v1"
FLOAT16_MAX = 65504.0
RENDERER_PLUGIN = os.environ.get("DT_STORM_RENDERER_PLUGIN", "HdStormRendererPlugin")
# Storm's scene lights cast no shadows through this engine; this lights each distant light as a Glf simple light with a shadow map
SIMPLE_LIGHT_SHADOWS = os.environ.get("DT_STORM_SIMPLE_LIGHT_SHADOWS", "0") == "1"
SHADOW_RESOLUTION = int(os.environ.get("DT_STORM_SHADOW_RESOLUTION", "8192"))

EGL_SUCCESS = 0x3000
EGL_NONE = 0x3038
EGL_SURFACE_TYPE = 0x3033
EGL_PBUFFER_BIT = 0x0001
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_BIT = 0x0008
EGL_RED_SIZE, EGL_GREEN_SIZE, EGL_BLUE_SIZE, EGL_ALPHA_SIZE, EGL_DEPTH_SIZE = 0x3024, 0x3023, 0x3022, 0x3021, 0x3025
EGL_WIDTH, EGL_HEIGHT = 0x3057, 0x3056
EGL_OPENGL_API = 0x30A2
EGL_CONTEXT_MAJOR_VERSION, EGL_CONTEXT_MINOR_VERSION = 0x3098, 0x30FB
EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
EGL_CORE_BIT, EGL_COMPAT_BIT = 0x1, 0x2
EGL_PLATFORM_DEVICE_EXT = 0x313F
EGL_EXTENSIONS, EGL_VENDOR = 0x3055, 0x3053
EGL_DRM_DEVICE_FILE_EXT = 0x3233
EGL_CUDA_DEVICE_NV = 0x323A

GL_VENDOR, GL_RENDERER, GL_VERSION = 0x1F00, 0x1F01, 0x1F02
GL_FRAMEBUFFER, GL_RENDERBUFFER = 0x8D40, 0x8D41
GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT = 0x8CE0, 0x8D00
GL_RGBA32F, GL_DEPTH_COMPONENT32F = 0x8814, 0x8CAC
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_RGBA, GL_FLOAT, GL_DEPTH_COMPONENT = 0x1908, 0x1406, 0x1902
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_PACK_ALIGNMENT = 0x0D05


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class EglContext:
    """A headless OpenGL context on an EGL device, with every attempt that led to it recorded."""

    def __init__(self, width: int, height: int) -> None:
        self.attempts: list[dict[str, Any]] = []
        self.egl = ctypes.CDLL(os.environ.get("DT_STORM_LIBEGL", "libEGL.so.1"))
        self.gl = self._load_gl()
        self.egl.eglGetProcAddress.restype = ctypes.c_void_p
        self.egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        self.egl.eglGetError.restype = ctypes.c_int
        self.egl.eglQueryString.restype = ctypes.c_char_p
        self.egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.egl.eglGetDisplay.restype = ctypes.c_void_p
        self.egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self.egl.eglChooseConfig.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.egl.eglCreatePbufferSurface.restype = ctypes.c_void_p
        self.egl.eglCreatePbufferSurface.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.egl.eglBindAPI.argtypes = [ctypes.c_uint]
        self.egl.eglCreateContext.restype = ctypes.c_void_p
        self.egl.eglCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.egl.eglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.egl.eglTerminate.argtypes = [ctypes.c_void_p]
        self.width, self.height = width, height
        self.display = self.surface = self.context = None
        self.device_index: int | None = None
        self.device_info: dict[str, Any] = {}
        self._open()

    def _load_gl(self) -> ctypes.CDLL:
        errors = []
        for name in (os.environ.get("DT_STORM_LIBGL", ""), "libOpenGL.so.0", "libGL.so.1"):
            if not name:
                continue
            try:
                return ctypes.CDLL(name)
            except OSError as error:
                errors.append(f"{name}: {error}")
        raise RuntimeError(f"no OpenGL library loaded: {errors}")

    def _proc(self, name: str, restype: Any, argtypes: list[Any]) -> Any:
        address = self.egl.eglGetProcAddress(name.encode())
        if not address:
            return None
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    @staticmethod
    def _attribs(values: list[int]) -> Any:
        return (ctypes.c_int * (len(values) + 1))(*values, EGL_NONE)

    def _displays(self) -> list[tuple[str, Any, dict[str, Any]]]:
        """Candidate displays: every EGL device on the platform-device extension, then the default display."""
        candidates: list[tuple[str, Any, dict[str, Any]]] = []
        query_devices = self._proc("eglQueryDevicesEXT", ctypes.c_uint, [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)])
        platform_display = self._proc("eglGetPlatformDisplayEXT", ctypes.c_void_p, [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])
        query_device_string = self._proc("eglQueryDeviceStringEXT", ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_int])
        query_device_attrib = self._proc("eglQueryDeviceAttribEXT", ctypes.c_uint, [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long)])
        if query_devices is not None and platform_display is not None:
            devices = (ctypes.c_void_p * 16)()
            count = ctypes.c_int(0)
            if query_devices(16, devices, ctypes.byref(count)):
                for index in range(count.value):
                    info: dict[str, Any] = {"index": index}
                    if query_device_string is not None:
                        drm = query_device_string(devices[index], EGL_DRM_DEVICE_FILE_EXT)
                        info["drm_device"] = drm.decode() if drm else None
                    if query_device_attrib is not None:
                        value = ctypes.c_long(-1)
                        info["cuda_device"] = int(value.value) if query_device_attrib(devices[index], EGL_CUDA_DEVICE_NV, ctypes.byref(value)) else None
                    display = platform_display(EGL_PLATFORM_DEVICE_EXT, devices[index], None)
                    candidates.append((f"device_{index}", display, info))
            self.attempts.append({"step": "eglQueryDevicesEXT", "devices": count.value})
        else:
            self.attempts.append({"step": "eglQueryDevicesEXT", "error": "extension functions absent"})
        candidates.append(("default_display", self.egl.eglGetDisplay(ctypes.c_void_p(0)), {}))
        return candidates

    def _open(self) -> None:
        profiles = [("4.6_compat", 4, 6, EGL_COMPAT_BIT), ("4.5_core", 4, 5, EGL_CORE_BIT), ("4.5_compat", 4, 5, EGL_COMPAT_BIT)]
        for label, display, info in self._displays():
            record: dict[str, Any] = {"display": label, **info}
            if not display:
                record["error"] = "no display"
                self.attempts.append(record)
                continue
            major, minor = ctypes.c_int(), ctypes.c_int()
            if not self.egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
                record["error"] = f"eglInitialize failed 0x{self.egl.eglGetError():x}"
                self.attempts.append(record)
                continue
            record["egl_version"] = f"{major.value}.{minor.value}"
            vendor = self.egl.eglQueryString(display, EGL_VENDOR)
            record["egl_vendor"] = vendor.decode() if vendor else None
            config = ctypes.c_void_p()
            count = ctypes.c_int()
            attribs = self._attribs([EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_DEPTH_SIZE, 24, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT])
            if not self.egl.eglChooseConfig(display, attribs, ctypes.byref(config), 1, ctypes.byref(count)) or count.value < 1:
                record["error"] = f"eglChooseConfig found no pbuffer OpenGL config, 0x{self.egl.eglGetError():x}"
                self.attempts.append(record)
                self.egl.eglTerminate(display)
                continue
            surface = self.egl.eglCreatePbufferSurface(display, config, self._attribs([EGL_WIDTH, self.width, EGL_HEIGHT, self.height]))
            if not surface:
                record["error"] = f"eglCreatePbufferSurface failed 0x{self.egl.eglGetError():x}"
                self.attempts.append(record)
                self.egl.eglTerminate(display)
                continue
            if not self.egl.eglBindAPI(EGL_OPENGL_API):
                record["error"] = f"eglBindAPI(OpenGL) failed 0x{self.egl.eglGetError():x}"
                self.attempts.append(record)
                continue
            for profile, gl_major, gl_minor, mask in profiles:
                context = self.egl.eglCreateContext(display, config, None, self._attribs([EGL_CONTEXT_MAJOR_VERSION, gl_major, EGL_CONTEXT_MINOR_VERSION, gl_minor, EGL_CONTEXT_OPENGL_PROFILE_MASK, mask]))
                if not context:
                    self.attempts.append({**record, "profile": profile, "error": f"eglCreateContext failed 0x{self.egl.eglGetError():x}"})
                    continue
                if not self.egl.eglMakeCurrent(display, surface, surface, context):
                    self.attempts.append({**record, "profile": profile, "error": f"eglMakeCurrent failed 0x{self.egl.eglGetError():x}"})
                    continue
                self.gl.glGetString.restype = ctypes.c_char_p
                self.gl.glGetString.argtypes = [ctypes.c_uint]
                strings = {name: (self.gl.glGetString(code) or b"").decode() for name, code in (("vendor", GL_VENDOR), ("renderer", GL_RENDERER), ("version", GL_VERSION))}
                self.attempts.append({**record, "profile": profile, "made_current": True, **strings})
                self.display, self.surface, self.context = display, surface, context
                self.device_info = {**record, "profile": profile, **strings}
                print(f"[STORM egl] display={label} profile={profile} gl_vendor={strings['vendor']} gl_renderer={strings['renderer']} gl_version={strings['version']}", flush=True)
                return
            self.egl.eglTerminate(display)
        raise RuntimeError(f"no OpenGL context on any EGL display; attempts: {json.dumps(self.attempts)}")


class FloatTarget:
    """A float colour and depth framebuffer the engine presents into and the program reads back."""

    def __init__(self, gl: ctypes.CDLL, width: int, height: int) -> None:
        self.gl, self.width, self.height = gl, width, height
        for name, restype, argtypes in (
            ("glGenFramebuffers", None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
            ("glBindFramebuffer", None, [ctypes.c_uint, ctypes.c_uint]),
            ("glGenRenderbuffers", None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
            ("glBindRenderbuffer", None, [ctypes.c_uint, ctypes.c_uint]),
            ("glRenderbufferStorage", None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_int]),
            ("glFramebufferRenderbuffer", None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]),
            ("glCheckFramebufferStatus", ctypes.c_uint, [ctypes.c_uint]),
            ("glReadPixels", None, [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]),
            ("glPixelStorei", None, [ctypes.c_uint, ctypes.c_int]),
            ("glViewport", None, [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
            ("glClearColor", None, [ctypes.c_float] * 4),
            ("glClear", None, [ctypes.c_uint]),
            ("glFinish", None, []),
            ("glGetError", ctypes.c_uint, []),
        ):
            function = getattr(gl, name)
            function.restype = restype
            function.argtypes = argtypes
        self.fbo, self.color, self.depth = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        gl.glGenFramebuffers(1, ctypes.byref(self.fbo))
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        gl.glGenRenderbuffers(1, ctypes.byref(self.color))
        gl.glBindRenderbuffer(GL_RENDERBUFFER, self.color)
        gl.glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA32F, width, height)
        gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, self.color)
        gl.glGenRenderbuffers(1, ctypes.byref(self.depth))
        gl.glBindRenderbuffer(GL_RENDERBUFFER, self.depth)
        gl.glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, width, height)
        gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.depth)
        status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"float framebuffer incomplete, status 0x{status:x}")

    def bind_and_clear(self) -> None:
        self.gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        self.gl.glViewport(0, 0, self.width, self.height)
        self.gl.glClearColor(0.0, 0.0, 0.0, 0.0)
        self.gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Colour as float RGBA and window-space depth, both top row first."""
        self.gl.glFinish()
        self.gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        self.gl.glPixelStorei(GL_PACK_ALIGNMENT, 1)
        color = np.empty((self.height, self.width, 4), dtype=np.float32)
        depth = np.empty((self.height, self.width), dtype=np.float32)
        self.gl.glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_FLOAT, color.ctypes.data_as(ctypes.c_void_p))
        self.gl.glReadPixels(0, 0, self.width, self.height, GL_DEPTH_COMPONENT, GL_FLOAT, depth.ctypes.data_as(ctypes.c_void_p))
        error = self.gl.glGetError()
        if error:
            raise RuntimeError(f"glReadPixels raised GL error 0x{error:x}")
        return np.flipud(color).copy(), np.flipud(depth).copy()


def pinhole(view: dict[str, Any], width: int, height: int) -> dict[str, float]:
    """The pinhole intrinsics the view's focal length and horizontal aperture imply at this frame, square pixels unless the view declares a vertical aperture."""
    focal = float(view["focal_length_mm"])
    horizontal = float(view["horizontal_aperture_mm"])
    vertical = float(view.get("vertical_aperture_mm", horizontal * height / width))
    return {"fx": width * focal / horizontal, "fy": height * focal / vertical, "cx": width / 2.0, "cy": height / 2.0, "horizontal_aperture_mm": horizontal, "vertical_aperture_mm": vertical, "focal_length_mm": focal}


def eye_distance_from_depth(depth: np.ndarray, near: float, far: float, intrinsics: dict[str, float]) -> np.ndarray:
    """Distance to the camera centre from window-space depth of a standard perspective projection; background stays infinite."""
    z_ndc = depth.astype(np.float64) * 2.0 - 1.0
    z_eye = (2.0 * near * far) / (far + near - z_ndc * (far - near))
    height, width = depth.shape
    u = np.arange(width, dtype=np.float64) + 0.5
    v = np.arange(height, dtype=np.float64) + 0.5
    x = (u[None, :] - intrinsics["cx"]) / intrinsics["fx"]
    y = (v[:, None] - intrinsics["cy"]) / intrinsics["fy"]
    distance = z_eye * np.sqrt(1.0 + x * x + y * y)
    distance[depth >= 1.0] = np.inf
    return distance.astype(np.float32)


def semantic_class(prim: Any, attribute: str) -> str | None:
    """The first class token on a prim or its nearest labelled ancestor."""
    while prim and prim.IsValid():
        attr = prim.GetAttribute(attribute)
        if attr and attr.HasAuthoredValue():
            value = attr.Get()
            if value:
                return str(value[0])
        prim = prim.GetParent()
    return None


def read_labels(engine: Any, target: Any, render_once: Any, frustum: Any, root: Any, params: Any, stage: Any, *, covered: np.ndarray, width: int, height: int, renders: int, attribute: str) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Semantic class ids per pixel from Storm's primId output, each id resolved to its prim by a one-pixel pick through an interior pixel, with the raw codes."""
    from pxr import Gf, Sdf

    if not engine.SetRendererAov("primId"):
        raise RuntimeError("Storm refused the primId output it lists")
    for _ in range(renders):
        render_once()
    raw, _ = target.read()
    engine.SetRendererAov("color")
    raw_stats = {"min": [float(v) for v in np.nanmin(raw.reshape(-1, 4), axis=0)], "max": [float(v) for v in np.nanmax(raw.reshape(-1, 4), axis=0)], "distinct_rgba_over_frame": int(len(np.unique(raw.reshape(-1, 4), axis=0)))}
    codes8 = np.clip(np.rint(raw * 255.0), 0, 255).astype(np.uint32)
    codes = codes8[..., 0] | (codes8[..., 1] << 8) | (codes8[..., 2] << 16) | (codes8[..., 3] << 24)
    # an interior pixel shares its code with all four neighbours, so a pick through it cannot land on an edge of another prim
    interior = np.zeros_like(covered)
    interior[1:-1, 1:-1] = covered[1:-1, 1:-1] & (codes[1:-1, 1:-1] == codes[:-2, 1:-1]) & (codes[1:-1, 1:-1] == codes[2:, 1:-1]) & (codes[1:-1, 1:-1] == codes[1:-1, :-2]) & (codes[1:-1, 1:-1] == codes[1:-1, 2:])
    unique = np.unique(codes[covered])
    if covered.any() and len(unique) < 2:
        raise RuntimeError(f"primId output holds {len(unique)} distinct code over {int(covered.sum())} covered pixels (raw {raw_stats}); it does not separate prims as presented")
    classes: dict[str, int] = {}
    code_class = {}
    unresolved = []
    picks = 0
    pick_types: Any = None
    started = time.perf_counter()
    for code in unique:
        rows, cols = np.nonzero(interior & (codes == code))
        if rows.size == 0:
            unresolved.append({"code": int(code), "reason": "no interior pixel", "pixels": int((covered & (codes == code)).sum())})
            continue
        middle = rows.size // 2
        v, u = int(rows[middle]), int(cols[middle])
        ndc = Gf.Vec2d(2.0 * (u + 0.5) / width - 1.0, 1.0 - 2.0 * (v + 0.5) / height)
        narrowed = frustum.ComputeNarrowedFrustum(ndc, Gf.Vec2d(1.0 / width, 1.0 / height))
        hit = engine.TestIntersection(narrowed.ComputeViewMatrix(), narrowed.ComputeProjectionMatrix(), root, params)
        picks += 1
        if picks == 1:
            pick_types = [type(part).__name__ for part in hit] if isinstance(hit, tuple) else type(hit).__name__
        paths = [part for part in hit if isinstance(part, Sdf.Path) and not part.isEmpty] if isinstance(hit, tuple) else []
        if not paths:
            unresolved.append({"code": int(code), "reason": "pick missed", "pixel": [v, u]})
            continue
        prim = stage.GetPrimAtPath(paths[0])
        name = semantic_class(prim, attribute) if prim else None
        if name is None:
            unresolved.append({"code": int(code), "reason": "prim carries no class", "prim": str(paths[0])})
            continue
        code_class[int(code)] = classes.setdefault(name, len(classes) + 1)
    semantic = np.zeros(codes.shape, dtype=np.uint32)
    for code, class_id in code_class.items():
        semantic[covered & (codes == code)] = class_id
    record = {
        "method": "primId output grouped by code, each code resolved by TestIntersection through one interior pixel", "raw": raw_stats, "covered_pixels": int(covered.sum()), "pick_result_types": pick_types,
        "codes": int(len(unique)), "resolved": len(code_class), "unresolved": unresolved[:50], "unresolved_count": len(unresolved),
        "unresolved_pixels": int(sum(entry.get("pixels", 0) for entry in unresolved)), "picks": picks, "pick_s": time.perf_counter() - started,
        "classes": dict(classes), "labelled_fraction_of_covered": float((semantic[covered] > 0).mean()) if covered.any() else 0.0,
    }
    return semantic, record, codes


def simple_light_shadows(engine: Any, stage: Any) -> dict[str, Any]:
    """Move every visible distant light onto a Glf simple light with an orthographic shadow map over the stage, leaving the dome a scene light."""
    from pxr import Gf, Glf, Usd, UsdGeom, UsdLux, Vt

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    centre, radius = bounds.GetMidpoint(), max(bounds.GetSize().GetLength() / 2.0, 1e-3)
    lights, records = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdLux.DistantLight) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        light = UsdLux.DistantLight(prim)
        toward = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
        scale = float(light.GetIntensityAttr().Get() or 1.0) * 2.0 ** float(light.GetExposureAttr().Get() or 0.0)
        color = light.GetColorAttr().Get() or Gf.Vec3f(1.0, 1.0, 1.0)
        helper = Gf.Vec3d(0, 0, 1) if abs(toward[2]) < 0.9 else Gf.Vec3d(1, 0, 0)
        up = (helper - toward * Gf.Dot(helper, toward)).GetNormalized()
        view = Gf.Matrix4d().SetLookAt(centre + toward * radius * 2.0, centre, up)
        frustum = Gf.Frustum()
        frustum.SetOrthographic(-radius, radius, -radius, radius, radius * 0.5, radius * 3.5)
        simple = Glf.SimpleLight()
        simple.position = Gf.Vec4f(float(toward[0]), float(toward[1]), float(toward[2]), 0.0)
        simple.diffuse = Gf.Vec4f(float(color[0]) * scale, float(color[1]) * scale, float(color[2]) * scale, 1.0)
        simple.specular = simple.diffuse
        simple.ambient = Gf.Vec4f(0.0, 0.0, 0.0, 1.0)
        simple.hasShadow = True
        simple.shadowResolution = SHADOW_RESOLUTION
        matrix = view * frustum.ComputeProjectionMatrix()
        accepted = None
        for form, value in (("tuple", (matrix,)), ("Vt.Matrix4dArray", Vt.Matrix4dArray([matrix])), ("list", [matrix])):
            try:
                simple.shadowMatrices = value
                accepted = form
                break
            except Exception as error:  # noqa: BLE001 - the binding's accepted container type is found by trying each, and the failures are recorded
                print(f"[STORM simple lights] shadowMatrices refused {form}: {type(error).__name__}", flush=True)
        if accepted is None:
            print("[STORM simple lights] no shadow matrix set; the light task is left to compute its own", flush=True)
        lights.append(simple)
        # the scene light itself goes dark in the session layer, so the sun is not counted twice
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            light.GetIntensityAttr().Set(0.0)
        records.append({"prim": str(prim.GetPath()), "toward_light": [float(v) for v in toward], "intensity": scale, "color": [float(c) for c in color], "shadow_matrices_form": accepted})
    engine.SetLightingState(lights, Glf.SimpleMaterial(), Gf.Vec4f(0.0, 0.0, 0.0, 1.0))
    print(f"[STORM simple lights] lights={len(records)} shadow_px={SHADOW_RESOLUTION} scene_radius_m={radius:.3f}", flush=True)
    return {"enabled": True, "lights": records, "shadow_resolution": SHADOW_RESOLUTION, "scene_centre": [float(v) for v in centre], "scene_radius": radius}


def draw_modes() -> list[str]:
    """The draw modes this build's UsdImagingGL offers, read from its enum rather than assumed."""
    from pxr import UsdImagingGL

    enum = getattr(UsdImagingGL, "DrawMode", None)
    return sorted(name for name in dir(enum) if name.startswith("DRAW_")) if enum is not None else []


def draw_mode_pass(params: Any, render_once: Any, target: Any, name: str, *, renders: int, radiance_scale: float, buffers: dict[str, np.ndarray]) -> dict[str, Any]:
    """Render the view once more under a named draw mode, keeping the colour, and restore the shaded mode; a mode the build lacks is recorded, not substituted."""
    from pxr import UsdImagingGL

    offered = draw_modes()
    if name not in offered:
        print(f"[STORM draw mode] {name} refused: this build offers {offered}", flush=True)
        return {"requested": name, "applied": False, "offered": offered}
    original = params.drawMode
    params.drawMode = getattr(UsdImagingGL.DrawMode, name)
    try:
        for _ in range(renders):
            render_once()
        color, _ = target.read()
    finally:
        params.drawMode = original
        for _ in range(renders):
            render_once()
    color[..., :3] *= radiance_scale
    buffers[f"HdrColor_{name.lower()}"] = color
    print(f"[STORM draw mode] {name} applied nonzero={float((color[..., :3].max(axis=-1) > 0).mean()):.3f}", flush=True)
    return {"requested": name, "applied": True, "offered": offered, "buffer": f"HdrColor_{name.lower()}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views JSON v2 with focal_length_mm and horizontal_aperture_mm per view; optional per view: buffers (true), draw_mode (a UsdImagingGL DrawMode name), write (buffer names kept), compress (npz), labels (false skips the primId labels)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--clipping", default=os.environ.get("DT_STORM_CLIPPING", "0.5,2000"), help="NEAR,FAR in stage units; depth precision is set by NEAR")
    parser.add_argument("--max-renders", type=int, default=int(os.environ.get("DT_STORM_MAX_RENDERS", "64")), help="render calls per view before an unconverged engine is refused")
    parser.add_argument("--min-renders", type=int, default=int(os.environ.get("DT_STORM_MIN_RENDERS", "3")), help="render calls per view taken even when the engine reports convergence sooner")
    parser.add_argument("--timed-renders", type=int, default=int(os.environ.get("DT_STORM_TIMED_RENDERS", "5")), help="renders at the converged pose that are timed for cost")
    parser.add_argument("--peye", action=argparse.BooleanOptionalAction, default=True, help="also read Storm's eye-space position output when offered")
    parser.add_argument("--radiance-scale", type=float, default=1.0, help="factor colour is multiplied by after readback, the inverse of the light scale the Storm wrapper applied")
    parser.add_argument("--labels", action=argparse.BooleanOptionalAction, default=True, help="also read semantic classes from Storm's primId output")
    parser.add_argument("--label-attribute", default=os.environ.get("DT_STORM_LABEL_ATTRIBUTE", "semantics:labels:class"))
    args = parser.parse_args(argv)
    started_all = time.perf_counter()
    near, far = (float(part) for part in args.clipping.split(","))
    views = json.loads(args.views.read_text(encoding="utf-8"))
    print(f"[STORM start] stage={args.stage} views={len(views)} px={args.width}x{args.height} clipping={near},{far} plugin={RENDERER_PLUGIN}", flush=True)

    context = EglContext(args.width, args.height)
    target = FloatTarget(context.gl, args.width, args.height)

    from pxr import Gf, Usd, UsdGeom, UsdImagingGL, UsdLux

    stage = Usd.Stage.Open(str(args.stage))
    if stage is None:
        raise RuntimeError(f"stage did not open: {args.stage}")
    load_started = time.perf_counter()
    engine = UsdImagingGL.Engine()
    plugins = [str(p) for p in engine.GetRendererPlugins()]
    if RENDERER_PLUGIN not in plugins:
        raise RuntimeError(f"renderer plugin {RENDERER_PLUGIN} is not offered; plugins: {plugins}")
    if not engine.SetRendererPlugin(RENDERER_PLUGIN):
        raise RuntimeError(f"engine refused renderer plugin {RENDERER_PLUGIN}")
    features: dict[str, Any] = {"usd_version": ".".join(str(v) for v in Usd.GetVersion()), "renderer_plugins": plugins, "renderer_plugin": str(engine.GetCurrentRendererId()), "engine_methods": sorted(n for n in dir(engine) if not n.startswith("_"))}
    aovs = [str(a) for a in engine.GetRendererAovs()]
    features["renderer_aovs"] = aovs
    features["renderer_settings"] = [{"key": str(s.key), "name": str(s.name), "default": repr(s.defValue), "current": repr(engine.GetRendererSetting(s.key))} for s in engine.GetRendererSettingsList()]
    for name, call in (("SetEnableFloatPointDrawTarget", lambda: engine.SetEnableFloatPointDrawTarget(True)), ("SetColorCorrectionSettings", lambda: engine.SetColorCorrectionSettings("disabled", "", "", "", ""))):
        if hasattr(engine, name):
            try:
                call()
                features[name] = "applied"
            except Exception as error:  # noqa: BLE001 - recorded, the render decides whether it mattered
                features[name] = f"error: {error!r}"
        else:
            features[name] = "absent"
    params = UsdImagingGL.RenderParams()
    params.enableLighting = True
    params.enableSceneMaterials = True
    if hasattr(params, "enableSceneLights"):
        params.enableSceneLights = True
    params.clearColor = Gf.Vec4f(0.0, 0.0, 0.0, 0.0)
    params.frame = Usd.TimeCode.Default()
    params.showGuides = False
    params.showProxy = False
    params.showRender = True
    # reading this field raises on this build (its TfToken has no Python wrapper), so it is only ever written
    try:
        params.colorCorrectionMode = "disabled"
        features["params_color_correction"] = "disabled"
    except Exception as error:  # noqa: BLE001 - recorded; the engine-level setting above is the one that decides
        features["params_color_correction"] = f"error: {error!r}"
    features["render_params"] = sorted(n for n in dir(params) if not n.startswith("_"))
    features["draw_modes"] = draw_modes()
    features["simple_light_shadows"] = simple_light_shadows(engine, stage) if SIMPLE_LIGHT_SHADOWS else {"enabled": False}
    root = stage.GetPseudoRoot()
    up_axis = UsdGeom.GetStageUpAxis(stage)
    stage_up = Gf.Vec3d(0, 0, 1) if up_axis == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
    print(f"[STORM engine] usd={features['usd_version']} plugin={features['renderer_plugin']} aovs={aovs} float_target={features['SetEnableFloatPointDrawTarget']} color_correction={features['SetColorCorrectionSettings']}", flush=True)

    def render_once() -> float:
        target.bind_and_clear()
        started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            engine.Render(root, params)
            context.gl.glFinish()
        return time.perf_counter() - started

    # the sky Storm draws is tested once per launch: the dome's intensity is doubled in the session layer, and an unchanged sky means Storm ignores it
    domes = [UsdLux.DomeLight(prim) for prim in stage.Traverse() if prim.IsA(UsdLux.DomeLight)]
    if len(domes) > 1:
        raise RuntimeError(f"expected at most one dome light, found {[str(d.GetPath()) for d in domes]}")
    sky_test: dict[str, Any] = {"ignores_dome_intensity": None, "dome": str(domes[0].GetPath()) if domes else None}

    def test_sky(color: np.ndarray, sky: np.ndarray) -> dict[str, Any]:
        dome = domes[0]
        intensity = dome.GetIntensityAttr()
        original = float(intensity.Get())
        exposure = float(dome.GetExposureAttr().Get() or 0.0)
        before = float(np.median(color[sky, :3]))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            intensity.Set(original * 2.0)
            for _ in range(args.min_renders):
                render_once()
            doubled, _ = target.read()
            intensity.Set(original)
        for _ in range(args.min_renders):
            render_once()
        after = float(np.median(doubled[sky, :3]))
        ratio = after / before if before > 0 else float("nan")
        # the dome's scale before the Storm wrapper compensated its intensity for the half-float target
        return {"ignores_dome_intensity": bool(np.isfinite(ratio) and abs(ratio - 1.0) < abs(ratio - 2.0)), "sky_median_before": before, "sky_median_doubled": after, "ratio": ratio, "sky_scale": original * args.radiance_scale * 2.0 ** exposure}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    captures = []
    for index, view in enumerate(views, start=1):
        eye, look = Gf.Vec3d(*view["position"]), Gf.Vec3d(*view["look_at"])
        up = Gf.Vec3d(*view["up"]) if view.get("up") else stage_up
        world_to_camera = Gf.Matrix4d().SetLookAt(eye, look, up)
        intrinsics = pinhole(view, args.width, args.height)
        camera = Gf.Camera()
        camera.transform = world_to_camera.GetInverse()
        camera.focalLength = intrinsics["focal_length_mm"]
        camera.horizontalAperture = intrinsics["horizontal_aperture_mm"]
        camera.verticalAperture = intrinsics["vertical_aperture_mm"]
        camera.clippingRange = Gf.Range1f(near, far)
        frustum = camera.frustum
        engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix())
        engine.SetRenderViewport(Gf.Vec4d(0, 0, args.width, args.height))
        engine.SetRendererAov("color")
        renders = []
        converged = False
        for render_index in range(args.max_renders):
            renders.append(render_once())
            converged = bool(engine.IsConverged())
            if converged and render_index + 1 >= args.min_renders:
                break
        if not converged:
            raise RuntimeError(f"view {view['name']!r}: Storm reported no convergence after {args.max_renders} renders")
        timed = [render_once() for _ in range(args.timed_renders)]
        color, depth = target.read()
        saturated = float((color[..., :3] >= FLOAT16_MAX).any(axis=-1).mean())
        sky = ~(depth < 1.0)
        if sky.any() and domes and sky_test["ignores_dome_intensity"] is None:
            sky_test.update(test_sky(color, sky))
        color[..., :3] *= args.radiance_scale
        if sky.any() and sky_test["ignores_dome_intensity"]:
            # Storm draws the dome texture as the sky without the dome's intensity, so sky pixels take the dome's own scale, not the lights' compensation
            color[sky, :3] *= sky_test["sky_scale"] / args.radiance_scale
        record: dict[str, Any] = {"float16_saturated_fraction": saturated, "radiance_scale": args.radiance_scale, "sky": {**sky_test, "sky_fraction": float(sky.mean())}, "view": view["name"], "position": list(view["position"]), "look_at": list(view["look_at"]), "up": list(view["up"]) if view.get("up") else None, "intrinsics": intrinsics, "clipping_range": [near, far], "buffers": {}}
        distance = eye_distance_from_depth(depth, near, far, intrinsics)
        buffers: dict[str, np.ndarray] = {"HdrColor": color, "window_depth": depth, "distance_to_camera": distance}
        if args.peye and "Peye" in aovs and (not view.get("write") or "Peye" in view["write"]):
            if engine.SetRendererAov("Peye"):
                for _ in range(args.min_renders):
                    render_once()
                peye, _ = target.read()
                buffers["Peye"] = peye
                finite = np.isfinite(distance)
                peye_distance = np.linalg.norm(peye[..., :3].astype(np.float64), axis=-1)
                record["peye_against_depth"] = {"pixels": int(finite.sum()), "max_abs_difference_m": float(np.abs(peye_distance[finite] - distance[finite]).max()) if finite.any() else None}
            else:
                record["peye_refused"] = True
            engine.SetRendererAov("color")
        if view.get("buffers"):
            # the renderer's own intermediate outputs for this view: eye-space normals and, below, the raw prim codes
            if "Neye" in aovs and engine.SetRendererAov("Neye"):
                for _ in range(args.min_renders):
                    render_once()
                buffers["Neye"], _ = target.read()
            else:
                record["neye_refused"] = {"offered": "Neye" in aovs}
            engine.SetRendererAov("color")
        if view.get("draw_mode"):
            record["draw_mode"] = draw_mode_pass(params, render_once, target, str(view["draw_mode"]), renders=args.min_renders, radiance_scale=args.radiance_scale, buffers=buffers)
        if args.labels and "primId" in aovs and view.get("labels", True):
            semantic, record["labels"], codes = read_labels(engine, target, render_once, frustum, root, params, stage, covered=np.isfinite(distance), width=args.width, height=args.height, renders=args.min_renders, attribute=args.label_attribute)
            buffers["semantic_id"] = semantic
            if view.get("buffers"):
                buffers["prim_id_code"] = codes
            print(f"[STORM labels] view={view['name']} codes={record['labels']['codes']} resolved={record['labels']['resolved']} unresolved={record['labels']['unresolved_count']} classes={len(record['labels']['classes'])} labelled={record['labels']['labelled_fraction_of_covered']:.4f} pick_s={record['labels']['pick_s']:.1f}", flush=True)
        for name, array in buffers.items():
            if view.get("write") and name not in view["write"]:
                continue
            if view.get("compress"):
                path = args.out_dir / f"{view['name']}__{name}.npz"
                np.savez_compressed(path, array=array)
            else:
                path = args.out_dir / f"{view['name']}__{name}.npy"
                np.save(path, array)
            record["buffers"][name] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": _digest(array)}
        linear = color[..., :3]
        record["color_stats"] = {"nonzero_fraction": float((linear.max(axis=-1) > 0).mean()), "max": float(linear.max()), "mean": float(linear.mean()), "finite_depth_fraction": float(np.isfinite(distance).mean())}
        record["timing"] = {"renders_to_converge": len(renders), "first_render_s": renders[0], "converge_s": float(sum(renders)), "timed_render_s": timed, "median_render_s": float(np.median(timed)) if timed else None}
        captures.append(record)
        print(f"[STORM view] {index}/{len(views)} name={view['name']} renders_to_converge={len(renders)} median_render_s={record['timing']['median_render_s']} nonzero={record['color_stats']['nonzero_fraction']:.3f} max={record['color_stats']['max']:.4g} finite_depth={record['color_stats']['finite_depth_fraction']:.3f}", flush=True)

    load_s = time.perf_counter() - load_started
    payload = {"schema": SCHEMA, "status": "MEASURED", "stage": str(args.stage), "width": args.width, "height": args.height, "renderer": RENDERER_PLUGIN, "egl": {"device": context.device_info, "attempts": context.attempts}, "features": features, "captures": captures, "engine_and_views_s": load_s, "elapsed_s": time.perf_counter() - started_all}
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(f"[STORM done] views={len(captures)} report={args.report} elapsed_s={payload['elapsed_s']:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
