"""Persistent pixel-width annotations outside USD lighting, physics and sensor outputs."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import omni.ui as ui
import omni.ui.scene as sc
from omni.kit.viewport.utility import get_active_viewport_window

from .common import knob, sha256, utc
from .frames import frame_transform, label_layout, occulting_body, segment_chains
from .lagrange import l2_fraction, l2_position
from .orbit_context import (
    BranchHistory,
    EncounterHistory,
    TraveledPaths,
    accepted_inspector_position,
    curve_key,
    dated_ranges,
    distance_tolerance,
    frame_coordinates,
    level_indices,
    load_or_build_pyramid,
    marker_projection,
    pack_segments,
    path_importance,
    pixel_style,
    pyramid_identity_for,
    simplify_chain,
    year_window,
)
from .overlay_gpu import OverlayProjection
from .overlay_native import NativePathLines
from .overlay_usd import UsdPathCurves
from .presentation import presentation_palette, target_color, target_label


class Overlay:
    def __init__(self, runtime):
        self.runtime = runtime
        self.paths = dict(np.load(runtime.root / "outputs/reference_paths.npz"))
        manifest = runtime.root / "outputs/reference_paths.json"
        self.path_manifest = json.loads(manifest.read_text()) if manifest.is_file() else {}
        self.path_year = int(runtime.config["year"])
        self.history = BranchHistory(runtime.ref.names)
        # the traveled layer: every body's path since day zero, sampled from the reference the bodies move on (owner rule 2026-09-22, D-351)
        self.traveled = TraveledPaths(runtime.ref.names, knob("OBS_TRAVELED_CADENCE_S", 21600.0))
        self.solar_context = bool(knob("OBS_ORBIT_SOLAR_CONTEXT", 1))
        self.local_context = bool(knob("OBS_ORBIT_LOCAL_CONTEXT", 1))
        self.last = 0.0
        self.lines = {}
        self.labels = []
        self.leaders = []
        self.coordinate_cache = {}
        self.importance = {}
        self.coarse = {}
        self.coarse_tolerance = {}
        self.history_pyramid = {}
        self.clear_color = ui.color(0.0, 0.0, 0.0, 0.0)
        self.pyramid = {"status": "pending", "path": None, "curves": 0, "elapsed_s": None}
        self.pyramid_lock = threading.Lock()
        self.last_projection = None
        self.pending = None
        self.compute_elapsed = 0.0
        self.last_compute_s = 0.0
        self.prepared = None
        self.prepared_key = None
        self.geometry_generation = 0
        self.gpu_generation = -1
        self.projector = None
        # usd_curves renders the paths as scene ribbon meshes with fixed centre lines (D-apmc5-282); the debug-draw batch it replaced was rebuilt from a per-frame screen projection, so its vertices moved and it smeared under accumulation
        self.path_backend = str(knob("OBS_OVERLAY_PATH_BACKEND", "usd_curves"))
        if self.path_backend not in ("usd_curves", "native_depth", "registered_aov"):
            raise ValueError(f"unknown observatory path backend: {self.path_backend}")
        self.native_lines = NativePathLines() if self.path_backend == "native_depth" else None
        self.usd_paths = UsdPathCurves(runtime.stage) if self.path_backend == "usd_curves" else None
        self.usd_generation = -1
        self.usd_held = None
        self.frame_metrics = {"updates": 0, "depth_rejected": 0, "geometry_discarded": 0}
        # The worker prepares history geometry; current-camera projection stays on the CUDA presentation path.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-overlay")
        if bool(knob("OBS_OVERLAY_WORKER", 1)):
            # the worker holds the interpreter lock while it projects; a short switch interval bounds how long the render thread waits for it
            sys.setswitchinterval(float(knob("OBS_PY_SWITCH_INTERVAL_S", 0.0005)))
        self.visible_curves = 0
        self.design_curve_count = 0
        self.layout_warning = None
        self.viewport_window = get_active_viewport_window()
        self.frame = self.viewport_window.get_frame("Solar Observatory Annotations")
        with self.frame:
            identity = np.eye(4).ravel().tolist()
            self.scene_view = sc.SceneView(
                sc.CameraModel(identity, identity),
                aspect_ratio_policy=sc.AspectRatioPolicy.STRETCH,
                screen_aspect_ratio=runtime.view.resolution[0] / runtime.view.resolution[1],
                cache_draw_buffer=bool(knob("OBS_OVERLAY_CACHE_DRAW", 0)),
            )
        with self.scene_view.scene:
            self.content = sc.Transform()
        with self.content:
            with sc.Transform(
                transform=sc.Matrix44.get_translation_matrix(knob("OBS_PATH_LEGEND_X_NDC", -0.94), knob("OBS_PATH_LEGEND_Y_NDC", -0.92), 0.0)
            ) as self.legend_transform:
                self.design_legend = sc.Label(
                    "",
                    color=ui.color(1.0, 1.0, 1.0, knob("OBS_PATH_LEGEND_OPACITY", 0.85)),
                    size=knob("OBS_PATH_LEGEND_TEXT_PX", 12.0),
                    alignment=ui.Alignment.LEFT_BOTTOM,
                )
            for body in runtime.config["bodies"]:
                with sc.Transform() as transform:
                    label = sc.Label(
                        body["name"],
                        color=ui.color(*target_color(body["name"]), 1.0),
                        size=knob("OBS_MARKER_TEXT_PX", 14.0),
                        alignment=ui.Alignment.LEFT_BOTTOM,
                    )
                    self.labels.append((transform, label))
                self.leaders.append(
                    sc.Line(
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        color=ui.color(*target_color(body["name"]), knob("OBS_MARKER_LEADER_OPACITY", 0.6)),
                        thickness=knob("OBS_MARKER_LEADER_WIDTH_PX", 1.0),
                    )
                )
        self.depth_annotator = None
        self.settle_pending = False
        self.depth_reads = 0
        self.depth_empty_reads = 0
        self.depth_skipped_reads = 0
        self.depth_last_raw = None
        self.depth_report = None
        self.attach_depth()
        self.initialize_contexts()
        self.start_pyramid()

    def attach_depth(self):
        """Keep the image-plane depth render var on the viewport's render product and capture it from rendered frames, so the overlay can test every path against what the renderer drew."""
        if self.path_backend != "registered_aov" and not bool(knob("OBS_OVERLAY_DEPTH_DIAGNOSTICS", 0)):
            return
        if not bool(knob("OBS_ORBIT_OCCLUSION", 1)):
            return
        import omni.replicator.core as rep

        product = str(self.runtime.view.get_render_product_path())
        # attaching the annotator is what adds the depth render var to the viewport product; the frames themselves come from the viewport's own capture path
        annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        annotator.attach([product])
        self.depth_annotator = annotator
        self.depth_product = product
        self.depth_aov_names = [name for name in str(knob("OBS_OVERLAY_DEPTH_AOVS", "DistanceToImagePlaneSD,DistanceToImagePlane")).split(",") if name]
        self.depth_aovs_seen = None
        self.depth_eval_s = 0.0
        self.depth_request = False
        self.depth_capture_pending = False
        self.depth_latest = None
        self.runtime.activity.emit("overlay.depth_attached", annotator="distance_to_image_plane", render_product=product, aovs=self.depth_aov_names)

    def request_depth(self):
        """Schedule one AOV capture of the next rendered viewport frame; the callback stores the depth image."""
        if self.depth_capture_pending or self.depth_annotator is None:
            return
        recorder = getattr(self.runtime, "recorder", None)
        writer = getattr(recorder, "writer", None)
        # a scientific capture owns the frame while it is held; the overlay waits rather than competing for it
        if getattr(self.runtime, "capture_hold", None) or (writer is not None and getattr(writer, "pending", False)):
            self.depth_skipped_reads += 1
            return
        from omni.kit.widget.viewport.capture import RenderCapture

        overlay = self

        class DepthCapture(RenderCapture):
            def capture(self, aov_map, frame_info, hydra_texture, result_handle):
                overlay.depth_aovs_seen = sorted(str(key) for key in aov_map)
                self.registration = overlay.capture_registration(frame_info, request)
                return super().capture(aov_map, frame_info, hydra_texture, result_handle)

            def capture_aov(self, user_data, aov):
                self.deliver_aov_buffer(lambda *args: overlay._on_depth_buffer(*args, registration=self.registration), aov)

        request = self.depth_registration()
        self.depth_capture_started = time.perf_counter()
        self.depth_capture_pending = True
        self.runtime.view.schedule_capture(DepthCapture(self.depth_aov_names))

    def _on_depth_buffer(self, buffer, buffer_size, width, height, byte_format, registration):
        """Copy one delivered depth AOV into a numpy image (rows from the top); the buffer is only valid inside this call."""
        import ctypes

        self.depth_capture_pending = False
        self.depth_eval_s = time.perf_counter() - self.depth_capture_started
        self.depth_last_raw = {"buffer_size": int(buffer_size), "width": int(width), "height": int(height), "format": str(byte_format), "aovs": self.depth_aovs_seen}
        if not width or not height or not buffer_size:
            self.depth_empty_reads += 1
            return
        ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pointer = ctypes.pythonapi.PyCapsule_GetPointer(buffer, None)
        raw = (ctypes.c_byte * int(buffer_size)).from_address(pointer)
        channels = int(buffer_size) // (int(width) * int(height) * 4)
        if channels < 1 or int(buffer_size) != channels * int(width) * int(height) * 4:
            raise ValueError(f"depth AOV buffer of {buffer_size} bytes is not a float32 image of {width}x{height}")
        image = np.frombuffer(raw, dtype=np.float32).reshape(int(height), int(width), channels)[:, :, 0].copy()
        self.depth_reads += 1
        self.depth_request = False
        self.depth_latest = {"image": image, "shape": image.shape, **registration}
        self.depth_last_registration = registration
        self.depth_last_image = image
        if self.depth_report is None:
            finite = np.isfinite(image) & (image > 0)
            count = int(finite.sum())
            self.depth_report = {
                "shape": list(image.shape),
                "channels": channels,
                "format": str(byte_format),
                "rendered_pixels": count,
                "nearest_m": float(image[finite].min()) if count else None,
                "farthest_m": float(image[finite].max()) if count else None,
                "capture_s": self.depth_eval_s,
                "aovs": self.depth_aovs_seen,
            }
            self.runtime.activity.emit("overlay.depth_first_frame", **self.depth_report)

    def depth_frame(self):
        """Retain the last rendered depth until a matching newer frame replaces it."""
        if self.depth_annotator is None:
            return None
        return self.depth_latest

    def depth_registration(self):
        """Bind a request to the exact visual epoch and camera-relative scene basis."""
        r = self.runtime
        snapshot = getattr(r, "display_snapshot", r.snapshot)
        return {
            "scene": (snapshot["branch"], float(snapshot["et"]), np.asarray(r.origin).tobytes(), np.asarray(r.frame_r).tobytes(), float(r.units)),
            "camera_path": str(r.view.camera_path),
            "requested_s": time.perf_counter(),
            "eye": np.asarray(getattr(r, "display_eye", r.eye)).copy(),
            "rotation": np.asarray(getattr(r, "display_rotation", r.rotation)).copy(),
        }

    def capture_registration(self, frame_info, request):
        """Retain the renderer's camera matrices and frame identifiers beside its depth AOV."""
        current = self.depth_registration()
        view = np.asarray(frame_info.get("view"), dtype=np.float64)
        projection = np.asarray(frame_info.get("projection"), dtype=np.float64)
        if view.size == 16:
            view = view.reshape(4, 4)
        if projection.size == 16:
            projection = projection.reshape(4, 4)
        valid = request["scene"] == current["scene"] and request["camera_path"] == current["camera_path"]
        valid = valid and view.shape == (4, 4) and projection.shape == (4, 4)
        return {
            **request,
            "registered": bool(valid),
            "render_view": view,
            "render_projection": projection,
            "frame_number": frame_info.get("frame_number"),
            "swh_frame_number": frame_info.get("swh_frame_number"),
            "captured_s": time.perf_counter(),
            "identity": (frame_info.get("frame_number"), frame_info.get("swh_frame_number"), request["scene"], view.tobytes(), projection.tobytes()),
        }

    def matching_depth(self, view):
        """Reject unregistered epochs and camera matrices without blocking current-view annotations."""
        depth = self.depth_frame()
        if depth is None:
            self.frame_metrics["silhouette_valid"] = self.depth_annotator is None
            self.frame_metrics["depth_alignment"] = "disabled" if self.depth_annotator is None else "pending"
            return None
        current = self.depth_registration()
        valid = depth["registered"] and depth["scene"] == current["scene"] and depth["camera_path"] == current["camera_path"]
        r = self.runtime
        rotation = np.asarray(r.frame_r).T @ view["rotation"]
        camera = np.eye(4)
        camera[:3, :3] = rotation.T
        camera[3, :3] = (view["eye"] - r.origin) @ r.frame_r / r.units
        expected_view = np.linalg.inv(camera)
        matrix_error = float(np.max(np.abs(depth["render_view"] - expected_view))) if depth["render_view"].shape == (4, 4) else float("inf")
        expected_projection = np.asarray(r.view.projection, dtype=np.float64)
        projection_match = expected_projection.shape == (4, 4) and np.allclose(depth["render_projection"], expected_projection, rtol=0, atol=knob("OBS_OVERLAY_DEPTH_MATRIX_EPS", 1e-9))
        valid = valid and matrix_error <= knob("OBS_OVERLAY_DEPTH_MATRIX_EPS", 1e-9) and projection_match
        self.frame_metrics["depth_camera_matrix_error"] = matrix_error
        self.frame_metrics["silhouette_valid"] = bool(valid)
        self.frame_metrics["depth_alignment"] = "registered" if valid else "incompatible_rendered_frame"
        if not valid:
            self.frame_metrics["depth_rejected"] += 1
            return None
        return depth

    def path_source(self):
        """The reference path archive the overlay currently draws: the calendar's per-year artifact once loaded, else the attempt default."""
        manifest = getattr(self, "path_manifest", None) or {}
        return Path(manifest["path"]) if manifest.get("path") else self.runtime.root / "outputs/reference_paths.npz"

    def pyramid_identity(self):
        return pyramid_identity_for(self.path_source())

    def curve_keys(self):
        """Every (frame, name) curve the overlay can draw, so the pyramid covers each one before any film asks for it."""
        frames = list(self.runtime.config["frames"])
        return [(frame, body["name"]) for frame in frames for body in self.runtime.config["bodies"]]

    def start_pyramid(self):
        """Load or build the importance pyramid for the current path year in a worker thread; until it is ready curves draw at full resolution."""
        if bool(knob("OBS_ORBIT_PYRAMID", 1)) is False:
            self.pyramid = {"status": "disabled", "path": None, "curves": 0, "elapsed_s": None}
            return
        key, payload = self.pyramid_identity()
        directory = self.runtime.root / "outputs/paths_pyramid" / key
        with self.pyramid_lock:
            self.importance = {}
            self.coarse = {}
            self.coarse_tolerance = {}
            self.pyramid = {"status": "pending", "path": str(directory), "identity": payload, "curves": 0, "elapsed_s": None, "year": self.path_year}
        thread = threading.Thread(target=self._build_pyramid, args=(directory, payload, self.path_year), name="observatory-path-pyramid", daemon=True)
        thread.start()

    def _build_pyramid(self, directory, payload, year):
        started = time.perf_counter()
        try:
            loaded, source = load_or_build_pyramid(directory, payload, self.paths, year, self.curve_keys(), log=lambda line: print(line, flush=True))
            with self.pyramid_lock:
                if self.pyramid.get("year") != year:
                    return
                self.importance = loaded
                self.coarse = {key: self._coarse_indices(value) for key, value in loaded.items()}
                self.coarse_tolerance = {key: self._coarse_tolerance(value) for key, value in loaded.items()}
                self.pyramid.update(status="ready", curves=len(loaded), elapsed_s=time.perf_counter() - started, source=source)
            print(f"Path pyramid {source} year={year} curves={len(loaded)} elapsed_s={time.perf_counter() - started:.1f} path={directory}", flush=True)
        except Exception as exc:
            with self.pyramid_lock:
                self.pyramid.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_s=time.perf_counter() - started)
            self.runtime.activity.emit("annotations.pyramid.failed", message=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _coarse_tolerance(importance):
        """Chord error of the coarse sample level; computed once per loaded curve, never per redraw."""
        finite = importance[np.isfinite(importance)]
        return float(finite.max()) * knob("OBS_ORBIT_PYRAMID_COARSE_FRACTION", 1e-3) if len(finite) else 0.0

    @classmethod
    def _coarse_indices(cls, importance):
        return level_indices(importance, cls._coarse_tolerance(importance))

    def pyramid_ready(self, name, frame):
        with self.pyramid_lock:
            return (frame, self.path_year, name) in self.importance

    def history_indices(self, key, points, eye, origin, basis, pixel_scale):
        """Vertices of a growing sampled trail at the screen error: importance is computed once per completed block of the trail, the open block draws raw."""
        n = len(points)
        block = int(knob("OBS_HISTORY_PYRAMID_BLOCK", 128))
        if block < 3:
            raise ValueError("history pyramid block must hold at least three vertices")
        cached = self.history_pyramid.get(key)
        if cached is None or cached["block"] != block or cached["count"] > n:
            cached = self.history_pyramid[key] = {"block": block, "count": 0, "importance": np.zeros(0)}
        # every block that has closed since the last call gets its importance once; a block ends on the first vertex of the next so the chain stays joined
        while cached["count"] + block < n:
            start = cached["count"]
            segment = points[start : start + block + 1]
            extent = float(np.max(np.linalg.norm(segment - segment.mean(axis=0), axis=1)))
            importance = path_importance(segment, max(extent * knob("OBS_ORBIT_PYRAMID_FLOOR_FRACTION", 1e-7), np.finfo(float).tiny))
            cached["importance"] = np.concatenate((cached["importance"], importance[:-1]))
            cached["count"] = start + block
        count = cached["count"]
        if count < 3:
            return np.arange(n)
        sample = np.arange(0, count, max(1, count // int(knob("OBS_ORBIT_TOLERANCE_SAMPLES", 128))))
        world = points[sample] @ basis.T + origin
        tolerance = distance_tolerance(np.linalg.norm(world - eye, axis=1), sample, count, pixel_scale, knob("OBS_OVERLAY_NEAR_M", 0.001))
        prefix = level_indices(cached["importance"], tolerance)
        if n > count:
            return np.concatenate((prefix, np.arange(count, n)))
        return prefix

    def path_origin_for(self, runtime):
        """Day zero of the traveled layer: the earliest epoch shown since the last transport reset (the Reset scene seeks to liftoff, so its paths start there)."""
        if getattr(runtime, "path_origin_clear", False):
            self.path_origin = None
            runtime.path_origin_clear = False
        snapshot = getattr(runtime, "snapshot", None)
        if snapshot is None or "et" not in snapshot:
            return getattr(self, "path_origin", None)
        epoch = float(snapshot["et"])
        current = getattr(self, "path_origin", None)
        self.path_origin = epoch if current is None else min(current, epoch)
        return self.path_origin

    def year_window_et(self, runtime):
        """Ephemeris-time bounds of the displayed calendar year, cached per year since the conversion goes through the kernel pool."""
        year = int(runtime.year)
        cache = getattr(self, "year_window_cache", None)
        if cache is None:
            cache = self.year_window_cache = {}
        if year not in cache:
            cache[year] = (float(runtime.ref.epoch(f"{year}-01-01T00:00:00")), float(runtime.ref.epoch(f"{year + 1}-01-01T00:00:00")))
        return cache[year]

    def curve_indices(self, name, frame, part, eye, origin, basis, pixel_scale):
        """Vertices to draw for one curve range at the current view: coarsest pyramid level still under the screen error at the nearest point."""
        points = self.coordinates(name, frame)
        key = (frame, self.path_year, name)
        with self.pyramid_lock:
            importance = self.importance.get(key)
            coarse = self.coarse.get(key)
            coarse_tolerance = self.coarse_tolerance.get(key)
        start, stop, _ = part.indices(len(points))
        if importance is None or coarse is None or coarse_tolerance is None or stop - start < 3:
            return np.arange(start, stop)
        if start == 0 and stop == len(points):
            coarse_part = coarse
        else:
            coarse_part = coarse[np.searchsorted(coarse, start) : np.searchsorted(coarse, stop)]
        sample = coarse_part if len(coarse_part) >= 2 else np.array([start, stop - 1])
        world = points[sample] @ basis.T + origin
        # the coarse sample can miss the true nearest vertex by its own chord error, so its distances are slackened by that error
        distances = np.linalg.norm(world - eye, axis=1) - coarse_tolerance
        tolerance = distance_tolerance(distances, sample, len(points), pixel_scale, knob("OBS_OVERLAY_NEAR_M", 0.001))
        return level_indices(importance, tolerance, slice(start, stop))

    def static_indices(self, key, points, eye, origin, basis, pixel_scale):
        """Vertices of a fixed curve (a mission-design path) at the screen error; its importance is computed once and kept by key."""
        n = len(points)
        if n < 3:
            return np.arange(n)
        cached = self.static_pyramid.get(key)
        if cached is None or cached["count"] != n:
            extent = float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)))
            importance = path_importance(points, max(extent * knob("OBS_ORBIT_PYRAMID_FLOOR_FRACTION", 1e-7), np.finfo(float).tiny))
            cached = self.static_pyramid[key] = {"count": n, "importance": importance, "coarse": self._coarse_indices(importance)}
        sample = cached["coarse"] if len(cached["coarse"]) >= 2 else np.array([0, n - 1])
        world = points[sample] @ basis.T + origin
        tolerance = distance_tolerance(np.linalg.norm(world - eye, axis=1), sample, n, pixel_scale, knob("OBS_OVERLAY_NEAR_M", 0.001))
        return level_indices(cached["importance"], tolerance)

    def initialize_contexts(self):
        runtime = self.runtime
        if not hasattr(self, "static_pyramid"):
            self.static_pyramid = {}
        if not hasattr(self, "path_manifest"):
            self.path_manifest = {}
        if not hasattr(self, "history"):
            self.history = BranchHistory(runtime.ref.names)
        if not hasattr(self, "encounter_history"):
            self.encounter_history = EncounterHistory(runtime.ref.names)
        if not hasattr(self, "traveled"):
            self.traveled = TraveledPaths(runtime.ref.names, knob("OBS_TRAVELED_CADENCE_S", 21600.0))
        if not hasattr(self, "solar_context"):
            self.solar_context = bool(knob("OBS_ORBIT_SOLAR_CONTEXT", 1))
        if not hasattr(self, "local_context"):
            self.local_context = bool(knob("OBS_ORBIT_LOCAL_CONTEXT", 1))
        if len(self.labels) == len(runtime.ref.names):
            with self.content:
                with sc.Transform() as transform:
                    label = sc.Label(
                        "Sun-Earth L2 (circular)", color=ui.color(1.0, 1.0, 1.0, 1.0), size=knob("OBS_MARKER_TEXT_PX", 14.0), alignment=ui.Alignment.LEFT_BOTTOM
                    )
                    self.labels.append((transform, label))
                self.leaders.append(
                    sc.Line(
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        color=ui.color(1.0, 1.0, 1.0, knob("OBS_MARKER_LEADER_OPACITY", 0.6)),
                        thickness=knob("OBS_MARKER_LEADER_WIDTH_PX", 1.0),
                    )
                )
        if len(self.labels) == len(runtime.ref.names) + 1:
            color = target_color("VERITAS")
            with self.content:
                with sc.Transform(visible=False) as transform:
                    label = sc.Label("VERITAS H", color=ui.color(*color, 1.0), size=knob("OBS_MARKER_TEXT_PX", 14.0), alignment=ui.Alignment.LEFT_BOTTOM)
                    self.labels.append((transform, label))
                self.leaders.append(
                    sc.Line(
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        visible=False,
                        color=ui.color(*color, knob("OBS_MARKER_LEADER_OPACITY", 0.6)),
                        thickness=knob("OBS_MARKER_LEADER_WIDTH_PX", 1.0),
                    )
                )
        if not hasattr(self, "l2_fraction"):
            self.l2_fraction = l2_fraction(runtime.ref.body_mu[runtime.ref.indices["Earth"]], runtime.ref.body_mu[runtime.ref.indices["Sun"]])
        self.apply_palette()
        self.drain()
        self.coordinate_cache.clear()
        self.last_projection = None
        self.forget_geometry()

    def forget_geometry(self):
        """Drop the prepared geometry and invalidate the projector's copy with it, so no frame projects records whose reference frames the next preparation lacks."""
        # the calendar's new year dropped the geometry but left last year's records on the projector; the next camera move asked for a frame no longer in the transform table (KeyError 'heliocentric', session b43485cf)
        self.prepared = None
        self.prepared_key = None
        self.geometry_generation += 1

    def apply_palette(self):
        names = [*self.runtime.ref.names, "Sun", "VERITAS"]
        for index, (transform, label) in enumerate(self.labels):
            color = target_color(names[index])
            label.color = ui.color(*color, 1.0)
            self.leaders[index].color = ui.color(*color, knob("OBS_MARKER_LEADER_OPACITY", 0.6))
        self.palette_source = presentation_palette()["source"]

    def drain(self):
        """Finish or discard the in-flight worker frame before shared path or history state changes underneath it."""
        pending = self.pending
        if pending is None:
            return
        self.pending = None
        try:
            pending.result()
        except Exception:
            # the frame the worker was drawing belongs to the state being replaced; its failure is not this call's failure
            pass

    def load_paths(self, manifest):
        self.drain()
        if sha256(manifest["path"]) != manifest["sha256"]:
            raise ValueError("reference path artifact changed during transfer")
        paths = dict(np.load(manifest["path"], allow_pickle=False))
        if int(paths["year"]) != manifest["year"]:
            raise ValueError("reference path year differs from its manifest")
        self.paths = paths
        self.path_manifest = manifest
        self.path_year = manifest["year"]
        self.coordinate_cache.clear()
        self.history_pyramid.clear()
        self.last_projection = None
        self.forget_geometry()
        # a new calendar year is a new path set; its pyramid is loaded from the offline cache or built in the background
        self.start_pyramid()

    def coordinates(self, name, frame=None):
        from .orbit_context import coordinates

        r = self.runtime
        if r.year != self.path_year:
            raise ValueError(f"reference paths belong to {self.path_year}; requested {r.year}")
        frame = r.frame if frame is None else frame
        key = (frame, r.year, name)
        if key in self.coordinate_cache:
            return self.coordinate_cache[key]
        self.coordinate_cache[key] = coordinates(self.paths, name, frame)
        return self.coordinate_cache[key]

    def observe_snapshot(self, snapshot):
        changed = self.history.add(snapshot)
        encounter = getattr(self.runtime, "encounter", None)
        if encounter and encounter.packet and encounter.packet.get("active", False):
            # the initialization that wrote each branch's trail: the same encounter initialized again at the same epoch reuses the branch from another state
            # (sessions 43f6b4bd and 185ea3de halted); the directory changes before the new packet lands, so the check is per branch, not per directory
            lineage = getattr(encounter, "directory", None)
            branch = encounter.packet["branch"]
            lineages = self.__dict__.setdefault("encounter_lineages", {})
            if lineages.get(branch, lineage) != lineage:
                self.encounter_history.forget(branch)
            lineages[branch] = lineage
            changed = self.encounter_history.add(snapshot, encounter.packet, encounter.target) or changed
        return changed

    def set_contexts(self, solar=None, local=None):
        for name, value in (("solar_context", solar), ("local_context", local)):
            if value is not None:
                if not isinstance(value, bool):
                    raise ValueError("orbit context toggles require Boolean values")
                setattr(self, name, value)
        self.last_projection = None
        return self.state()

    def depth_marker_check(self):
        """Compare the kept depth image against the overlay's own camera-space depth at every on-screen body marker; the ratio near one proves the AOV shares the metre convention."""
        image = getattr(self, "depth_last_image", None)
        r = self.runtime
        if image is None or getattr(r, "snapshot", None) is None:
            return None
        from .frames import ndc_to_pixels

        aspect = image.shape[1] / image.shape[0]
        fov = 2 * np.arctan(r.camera.GetHorizontalApertureAttr().Get() / r.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        tan = np.tan(fov / 2)
        rows = []
        for i, name in enumerate(r.ref.names):
            if not r.snapshot["active"][i]:
                continue
            camera_space = (r.snapshot["states"][i, :3] - r.eye) @ r.rotation
            depth = -camera_space[2]
            if depth <= 0:
                continue
            ndc = camera_space[:2] / depth / np.array([tan * aspect, tan])
            if np.any(np.abs(ndc) > 1):
                continue
            column, row = ndc_to_pixels(ndc, image.shape)[0]
            window = image[max(0, int(row) - 2) : int(row) + 3, max(0, int(column) - 2) : int(column) + 3]
            finite = window[np.isfinite(window) & (window > 0)]
            rows.append(
                {
                    "body": name,
                    "pixel": [float(column), float(row)],
                    "overlay_depth_m": float(depth),
                    "aov_depth": float(finite.min()) if finite.size else None,
                    "ratio": float(finite.min() / depth) if finite.size else None,
                }
            )
        return rows

    def dump_depth(self):
        """Write the kept depth image, the colour render and the last projected chains beside the session logs for offline registration checks; the inspect tool `overlay_depth` calls it."""
        image = getattr(self, "depth_last_image", None)
        if image is None:
            return None
        from .frames import depth_bbox

        directory = self.runtime.root / "logs" / self.runtime.session / "overlay_depth"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{utc().replace(':', '').replace('-', '')}.npy"
        np.save(path, image)
        # the colour render itself, at render resolution, so depth and colour can be compared in one pixel space
        from omni.kit.viewport.utility import capture_viewport_to_file

        capture_viewport_to_file(self.runtime.view, str(path.with_suffix(".png")))
        projected = getattr(self, "last_projected", None)
        chains_path = None
        if projected is not None:
            chains_path = path.with_suffix(".chains.npz")
            np.savez(
                chains_path,
                **{f"c{i}": np.asarray(vertices, dtype=np.float64) for i, (vertices, *_) in enumerate(projected)},
                canvas=np.asarray(self.last_canvas, dtype=np.float64),
                # the colour and style of every chain, so a stray line can be traced to the body and style that drew it
                colors=np.asarray([int(color) for _, color, *_ in projected], dtype=np.int64),
                styles=np.asarray([style for _, _, style, _ in projected]),
            )
        return {
            "path": str(path),
            "chains": str(chains_path) if chains_path else None,
            "colour": str(path.with_suffix(".png")),
            "layout": getattr(self, "projection_layout", None),
            "bbox": depth_bbox(image),
            "eye": np.asarray(self.runtime.eye).tolist(),
            "rotation": np.asarray(self.runtime.rotation).tolist(),
        }

    def state(self):
        packet = getattr(getattr(self.runtime, "encounter", None), "packet", None)
        with self.pyramid_lock:
            pyramid = dict(self.pyramid)
        return {
            "pyramid": pyramid,
            "motion": dict(self.frame_metrics),
            "projection": dict(self.projector.metrics) if self.projector else None,
            "native_paths": dict(self.native_lines.metrics) if self.native_lines else dict(self.usd_paths.metrics) if self.usd_paths else None,
            "drawn_points": getattr(self, "last_drawn_points", None),
            "traveled": getattr(self, "last_traveled", None),
            "depth": {
                "attached": self.depth_annotator is not None,
                "render_product": getattr(self, "depth_product", None),
                "reads": self.depth_reads,
                "empty_reads": self.depth_empty_reads,
                "skipped_reads": self.depth_skipped_reads,
                "last_capture_s": getattr(self, "depth_eval_s", None),
                "capture_pending": getattr(self, "depth_capture_pending", None),
                "aovs_seen": getattr(self, "depth_aovs_seen", None),
                "marker_check": self.depth_marker_check(),
                "last_compute": getattr(self, "last_occlusion", None),
                "first_frame": self.depth_report,
                "last_raw": self.depth_last_raw,
                "frame_number": getattr(self, "depth_last_registration", {}).get("frame_number"),
                "swh_frame_number": getattr(self, "depth_last_registration", {}).get("swh_frame_number"),
            },
            "worker": {"enabled": bool(knob("OBS_OVERLAY_WORKER", 1)), "pending": self.pending is not None, "last_compute_s": self.last_compute_s},
            "presentation_palette": presentation_palette()["source"],
            "annotation_colors": presentation_palette()["targets"],
            "solar_context": self.solar_context,
            "local_context": self.local_context,
            "local_frame": "Earth-origin Sun-Earth rotating axes; circular L2 reference marker, not a gravitating body or exact equilibrium of the full force model",
            "path_year": self.path_year,
            "curves": self.path_manifest.get("curves", {}),
            "active_history": self.history.state(self.runtime.snapshot["branch"]),
            "inspector_history": self.encounter_history.state(packet["branch"]) if packet else None,
            "qualification": "all paths are viewport annotations; future reference and mission-design curves do not forecast the active dynamics branch",
        }

    def view_state(self):
        """Everything the worker needs to draw one frame, captured on the main thread: the immutable snapshot, the camera, the canvas and the flags."""
        r = self.runtime
        width, height = r.view.resolution
        canvas = np.array([self.scene_view.computed_width, self.scene_view.computed_height])
        if np.any(canvas <= 0):
            return None
        aspect = width / max(1, height)
        self.scene_view.screen_aspect_ratio = aspect
        canvas = np.array([min(canvas[0], canvas[1] * aspect), min(canvas[1], canvas[0] / aspect)])
        widget = np.array([self.scene_view.computed_width, self.scene_view.computed_height])
        corners = []
        for point in ((0.0, 0.0), (canvas[0] / widget[0], 0.0), (0.0, canvas[1] / widget[1])):
            start, direction = self.scene_view.get_ray_from_ndc(sc.Vector2(*point))
            start = np.array([start[i] for i in range(3)])
            direction = np.array([direction[i] for i in range(3)])
            if abs(direction[2]) <= np.finfo(float).eps:
                raise ValueError("annotation camera cannot intersect its drawing plane")
            corners.append(start - direction * start[2] / direction[2])
        center, right, top = corners
        scale = np.array([right[0] - center[0], top[1] - center[1], 1.0])
        self.content.transform = sc.Matrix44.get_translation_matrix(*center) * sc.Matrix44.get_scale_matrix(*scale)
        self.projection_layout = {
            "widget_pixels": widget.tolist(),
            "render_pixels": [width, height],
            "screen_pixels": canvas.tolist(),
            "center": center.tolist(),
            "scale": scale.tolist(),
        }
        fov = 2 * np.arctan(r.camera.GetHorizontalApertureAttr().Get() / r.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        encounter = getattr(r, "encounter", None)
        packet = getattr(r, "display_packet", getattr(encounter, "packet", None))
        snapshot = getattr(r, "display_snapshot", r.snapshot)
        eye = np.asarray(getattr(r, "display_eye", r.eye))
        rotation = np.asarray(getattr(r, "display_rotation", r.rotation))
        inspector_index = len(r.ref.names) + 1
        try:
            inspector_position = accepted_inspector_position(snapshot, packet)
        except (ValueError, KeyError, TypeError):
            self.labels[inspector_index][0].visible = False
            self.leaders[inspector_index].visible = False
            self.last_projection = None
            raise
        inspector_identity = (packet["branch"], packet["et"], inspector_position.tobytes()) if inspector_position is not None else None
        inspector_context = (packet["branch"], packet.get("state_kind"), getattr(encounter, "target", None)) if inspector_position is not None else None
        self.observe_snapshot(r.snapshot)
        identity = (
            snapshot["branch"], float(snapshot["et"]),
            inspector_identity,
            eye.tobytes(),
            rotation.tobytes(),
            r.frame,
            r.year,
            r.paths_visible,
            r.design_paths_visible,
            bool(self.frame.visible),
            np.asarray(r.origin).tobytes(),
            np.asarray(r.frame_r).tobytes(),
            float(r.units),
            self.solar_context,
            self.local_context,
            self.history.version,
            self.encounter_history.history.version,
            self.traveled.version,
            width,
            height,
            fov,
            *canvas,
        )
        return {
            "identity": identity,
            "snapshot": snapshot,
            "eye": eye.copy(),
            "rotation": rotation.copy(),
            "geometry_key": (id(r.snapshot), r.frame, r.year, r.paths_visible, r.design_paths_visible, self.solar_context, self.local_context, self.history.version, self.encounter_history.history.version, self.traveled.version, self.pyramid.get("status"), inspector_context),
            "context_key": (snapshot["branch"], r.frame, r.year, r.paths_visible, r.design_paths_visible, self.solar_context, self.local_context, inspector_context),
            "frame": r.frame,
            "solar_context": self.solar_context,
            "local_context": self.local_context,
            "paths_visible": r.paths_visible,
            "design_paths_visible": r.design_paths_visible,
            "design_records": list(r.design_paths.records) if r.design_paths_visible else [],
            "canvas": canvas,
            "aspect": aspect,
            "fov": fov,
            "packet": packet,
            # the displayed calendar year as ephemeris time; planet paths in the rotating frame draw this window only
            "year_window_et": self.year_window_et(r),
            # day zero of the traveled layer: the earliest epoch this session has shown since its last reset, so a rewind moves day zero back and a reset clears it
            "path_origin_et": self.path_origin_for(r),
            "encounter_target": getattr(encounter, "target", None),
            "inspector_position": inspector_position,
            "depth": None,
            "inspector_index": inspector_index,
            "knobs": {
                name: knob(name, default)
                for name, default in (
                    ("OBS_ORBIT_SCREEN_ERROR_PX", 0.5),
                    ("OBS_ORBIT_PYRAMID_SAFETY", 0.5),
                    ("OBS_OVERLAY_NEAR_M", 0.001),
                    ("OBS_ORBIT_OCCLUSION", 1),
                    ("OBS_PATH_LEGEND_VISIBLE", 0),
                    ("OBS_PATH_REFERENCE_CYCLES", 0),
                    ("OBS_TRAVELED_FILL_PER_FRAME", 2000),
                    ("OBS_OVERLAY_OCCLUSION_STEP_PX", 1.0),
                    ("OBS_OVERLAY_DEPTH_TOLERANCE", 0.01),
                    ("OBS_OVERLAY_DEPTH_FLOOR_M", 0.0),
                    ("OBS_ORBIT_DASH_GAP_PX", 5.0),
                    ("OBS_ORBIT_DESIGN_DOT_PX", 2.0),
                    ("OBS_ORBIT_FUTURE_DASH_PX", 8.0),
                    ("OBS_REFERENCE_PATH_OPACITY", 0.55),
                    ("OBS_ACTIVE_PATH_OPACITY", 1.0),
                    ("OBS_ACTIVE_ORBIT_WIDTH_PX", 2.5),
                    ("OBS_ORBIT_WIDTH_PX", 2.0),
                    ("OBS_DESIGN_PATH_OPACITY", 0.35),
                    ("OBS_MARKER_PROJECT_EPSILON_M", 1e-6),
                    ("OBS_OFFSCREEN_MARGIN", 0.92),
                    ("OBS_MARKER_TEXT_PX", 14.0),
                    ("OBS_MARKER_GLYPH_WIDTH_EM", 0.75),
                    ("OBS_MARKER_LABEL_GAP_PX", 5.0),
                    ("OBS_MARKER_LABEL_HYSTERESIS_PX", 24.0),
                    ("OBS_PATH_LEGEND_TEXT_PX", 12.0),
                    ("OBS_PATH_LEGEND_X_NDC", -0.94),
                    ("OBS_PATH_LEGEND_Y_NDC", -0.92),
                    ("OBS_PATH_LEGEND_LINE_HEIGHT", 1.25),
                )
            },
        }

    def prepare(self, view):
        """Prepare camera-independent path geometry while the presentation loop reprojects the resident curves."""
        r = self.runtime
        snapshot = view["snapshot"]
        eye, frame = view["eye"], view["frame"]
        canvas, fov = view["canvas"], view["fov"]
        k = view["knobs"]
        inspector_position = view["inspector_position"]
        packet = view["packet"]
        solar_context, local_context = view["solar_context"], view["local_context"]
        context_names = [frame] + (["heliocentric"] if solar_context else []) + (["sun_earth_rotating"] if local_context else [])
        context_names = list(dict.fromkeys(context_names))
        # the traveled layer fills from day zero to the shown epoch on this worker, a bounded number of samples per frame so a long jump draws itself in over a few frames
        origin = view["path_origin_et"]
        traveled_pending = 0
        if origin is not None and view["paths_visible"]:
            if self.traveled.origin != origin:
                self.traveled.reset(origin)
            self.traveled.extend(r.ref.states, float(snapshot["et"]), int(k["OBS_TRAVELED_FILL_PER_FRAME"]))
            traveled_pending = self.traveled.pending(float(snapshot["et"]))
        reference_cycles = bool(k["OBS_PATH_REFERENCE_CYCLES"])
        legend = (
            "Frames: "
            + ", ".join(context_names)
            + ("\nThin: source reference; bright: sampled active branch\nDashed: source after epoch; dotted: separate design\nPlanet paths: full dated cycles, no forced closure" if reference_cycles else "\nPaths: traveled since day zero; bright: sampled active branch; dotted: separate design")
        )
        if view["design_paths_visible"]:
            legend += "\n" + "\n".join(
                f"{record['body']} design: {record['manifest']['audit']['first']['utc'][:10]} to {record['manifest']['audit']['last']['utc'][:10]}"
                for record in view["design_records"]
            )
        design_curve_count = 0
        transforms = {}
        # 3D tolerance per metre of camera distance that keeps the projected curve under the screen error with a safety margin
        pixel_scale = k["OBS_ORBIT_SCREEN_ERROR_PX"] * k["OBS_ORBIT_PYRAMID_SAFETY"] / (canvas[1] / (2 * np.tan(fov / 2)))
        drawn_points = 0

        def transform_of(name):
            if name not in transforms:
                transforms[name] = frame_transform(name, snapshot["states"], r.ref.indices)
            return transforms[name]

        # Local-frame geometry stays camera-independent and moves to the device once per history update.
        gathered = []
        endpoints = {}

        def append_curve(points, color, style, curve_frame, simplified=False, importance=None, endpoint=None):
            if endpoint is not None:
                endpoints[len(gathered)] = endpoint
            gathered.append((np.asarray(points, dtype=np.float64).reshape(-1, 3).copy(), color, style, simplified, curve_frame, importance))

        if view["paths_visible"]:
            for curve_frame in context_names:
                for body in r.config["bodies"]:
                    name = body["name"]
                    if name == "Sun" and curve_frame == "heliocentric":
                        continue
                    if curve_frame == "sun_earth_rotating" and curve_frame != frame and name not in ("Earth", "Moon") and "spice_id" in body:
                        continue
                    if curve_frame == "heliocentric" and frame == "sun_earth_rotating" and "spice_id" in body:
                        # a planet's inertial cycle rotated into the rotating frame is not a path the planet follows there; its year arc from the rotating context is, and drawing both doubled the loop
                        continue
                    origin, basis = transform_of(curve_frame)
                    if not reference_cycles:
                        # traveled layer only: the path from day zero to now, closed at the body's present position; nothing lies ahead of the body
                        segments = self.traveled.segments(name, curve_frame, snapshot["et"])
                        for index, part in enumerate(segments):
                            chosen = np.arange(len(part))
                            drawn = part[chosen]
                            endpoint = None
                            if index == len(segments) - 1 and snapshot["active"][r.ref.indices[name]]:
                                endpoint = name
                                # the open end reaches the body itself, not the last cadence sample behind it
                                states = np.asarray(snapshot["states"], dtype=np.float64)
                                idx = r.ref.indices
                                now_point = frame_coordinates(
                                    states[idx[name], :3][None], states[idx["Sun"]][None], states[idx["Earth"]][None], states[idx["Moon"]][None], curve_frame
                                )
                                drawn = np.vstack((drawn, now_point))
                            drawn_points += len(drawn)
                            append_curve(drawn, ui.color(*target_color(body["name"]), k["OBS_ACTIVE_PATH_OPACITY"]), "active", curve_frame, simplified=True, endpoint=endpoint)
                        continue
                    points = self.coordinates(name, curve_frame)
                    key = curve_key(self.paths, name, curve_frame)
                    times = self.paths.get(key + "_et", self.paths["et"])
                    if "spice_id" in body and curve_frame == "sun_earth_rotating":
                        # a planet's full dated cycle in a frame that turns once a year is one loop per year of its period (Neptune 165); in the rotating frame a planet shows the displayed year's arc only
                        ranges = [("reference", year_window(times, *view["year_window_et"]))]
                    elif "spice_id" in body:
                        ranges = [("reference", slice(0, len(points)))]
                    else:
                        ranges = dated_ranges(times, snapshot["et"])
                    for style, part in ranges:
                        chosen = np.arange(len(points))[part]
                        with self.pyramid_lock:
                            importance = self.importance.get((curve_frame, self.path_year, name))
                        drawn_points += len(chosen)
                        append_curve(
                            points[chosen],
                            ui.color(*target_color(body["name"]), k["OBS_REFERENCE_PATH_OPACITY"]),
                            style,
                            curve_frame,
                            simplified=self.pyramid_ready(name, curve_frame),
                            importance=importance[chosen] if importance is not None else None,
                        )
                    for index, part in enumerate(self.history.segments(snapshot["branch"], name, curve_frame, snapshot["et"])):
                        chosen = np.arange(len(part))
                        drawn_points += len(chosen)
                        append_curve(part[chosen], ui.color(*target_color(body["name"]), k["OBS_ACTIVE_PATH_OPACITY"]), "active", curve_frame, simplified=True)
                if view["design_paths_visible"]:
                    origin, basis = transform_of(curve_frame)
                    for record in view["design_records"]:
                        body = r.ref.bodies[r.ref.indices[record["body"]]]
                        points = np.asarray(record["data"][curve_frame], dtype=np.float64)
                        self.static_indices((record["manifest"]["sha256"], curve_frame), points, eye, origin, basis, pixel_scale)
                        chosen = np.arange(len(points))
                        importance = self.static_pyramid.get((record["manifest"]["sha256"], curve_frame), {}).get("importance")
                        drawn_points += len(chosen)
                        append_curve(
                            points[chosen], ui.color(*target_color(body["name"]), k["OBS_DESIGN_PATH_OPACITY"]), "design", curve_frame, simplified=True, importance=importance
                        )
                        design_curve_count += 1
            if inspector_position is not None and packet.get("state_kind") == "recorded":
                # the recorded mission has no target-relative trail; its trajectory is the archived leg the design paths draw
                legend += f"\nVERITAS H: recorded mission archive; {packet['phase']} ({packet['segment']['owner']})"
            elif inspector_position is not None:
                color = ui.color(*target_color("VERITAS"), k["OBS_ACTIVE_PATH_OPACITY"])
                for curve_frame in context_names:
                    parts = self.encounter_history.segments(packet["branch"], curve_frame, packet["et"])
                    for index, part in enumerate(parts):
                        endpoint = "VERITAS" if index == len(parts) - 1 and len(part) else None
                        drawn = np.vstack((part, part[-1])) if endpoint else part
                        append_curve(drawn, color, "active", curve_frame, endpoint=endpoint)
                local = self.encounter_history.local_points(packet["branch"], packet["et"])
                if local_context and len(local) and view["encounter_target"] is not None:
                    append_curve(np.vstack((local, local[-1])), color, "active", ("target_origin", view["encounter_target"]), endpoint="VERITAS")
                legend += f"\nVERITAS H: accepted motion; local origin {view['encounter_target']}"
        return {
            "geometry_key": view["geometry_key"], "context_key": view["context_key"], "gathered": gathered, "endpoints": endpoints,
            "legend": legend, "design_curve_count": design_curve_count, "drawn_points": drawn_points,
            "traveled": {"origin_et": self.traveled.origin, "filled_to_et": self.traveled.filled_to(), "pending_samples": traveled_pending, "reference_cycles": reference_cycles},
            "prepared_s": time.perf_counter(), "et": float(snapshot["et"]),
        }

    def compute(self, view):
        """Project resident geometry against this frame's camera and lay out current-state labels."""
        r = self.runtime
        snapshot = view["snapshot"]
        eye, rotation = view["eye"], view["rotation"]
        canvas, aspect, fov = view["canvas"], view["aspect"], view["fov"]
        k = view["knobs"]
        inspector_position = view["inspector_position"]
        local_context = view["local_context"]
        prepared = self.prepared
        # the scene ribbons own their geometry; the screen projector serves only the overlay backends that draw projected lines
        if self.usd_paths is None and self.projector is None:
            self.projector = OverlayProjection(r.sky.device)
        if self.usd_paths is None and self.gpu_generation != self.geometry_generation:
            self.projector.set_geometry(prepared["gathered"] if prepared else [])
            self.gpu_generation = self.geometry_generation
        legend = prepared["legend"] if prepared else ""
        gathered = prepared["gathered"] if prepared else []
        design_curve_count = prepared["design_curve_count"] if prepared else 0
        drawn_points = prepared["drawn_points"] if prepared else 0
        # the scene ribbons keep the geometry they last drew until the next preparation lands, so a context change swaps their paths instead of blanking them for the updates in between
        holding = self.usd_paths is not None and prepared is None and self.usd_held is not None
        drawn = self.usd_held if holding else prepared
        transforms = {None: (np.zeros(3), np.eye(3))}
        for name in dict.fromkeys(record[4] for record in (drawn["gathered"] if drawn else []) if record[4] is not None):
            transforms[name] = (snapshot["states"][r.ref.indices[name[1]], :3], np.eye(3)) if isinstance(name, tuple) and name[0] == "target_origin" else frame_transform(name, snapshot["states"], r.ref.indices)
        pixel_scale = k["OBS_ORBIT_SCREEN_ERROR_PX"] * k["OBS_ORBIT_PYRAMID_SAFETY"] / (canvas[1] / (2 * np.tan(fov / 2)))
        endpoints = {index: inspector_position if name == "VERITAS" else snapshot["states"][r.ref.indices[name], :3] for index, name in prepared.get("endpoints", {}).items()} if prepared else {}
        chains, owners = [], []
        native_payload = None
        usd_frame = None
        if self.usd_paths is not None:
            # the scene ribbons keep their prepared centre lines; only their frame transforms, widths and open ends follow this frame
            named = {name: (inspector_position if name == "VERITAS" else snapshot["states"][r.ref.indices[name], :3]) for name in drawn.get("endpoints", {}).values()} if drawn else {}
            usd_frame = {
                "transforms": transforms,
                "endpoints": {name: position for name, position in named.items() if position is not None},
                "eye": eye,
                "frame_origin": np.asarray(r.origin, dtype=np.float64).copy(),
                "frame_basis": np.asarray(r.frame_r, dtype=np.float64).copy(),
                "units": float(r.units),
                "fov": float(fov),
                "canvas_height": float(canvas[1]),
                "widths": {"default": k["OBS_ORBIT_WIDTH_PX"], "active": k["OBS_ACTIVE_ORBIT_WIDTH_PX"]},
            }
            projected = []
            occlusion = {"backend": "usd_ribbon_mesh", "depth_present": "renderer_scene_geometry", "curves": len(gathered)}
            self.frame_metrics.update(silhouette_valid=None, depth_alignment="scene_geometry_same_render_pass")
        else:
            segments = self.projector.project(eye, rotation, fov, aspect, k["OBS_OVERLAY_NEAR_M"], pixel_scale, transforms, endpoints)
            for record, pieces in zip(gathered, segments, strict=True):
                for chain in segment_chains(pieces):
                    chains.append(chain)
                    owners.append(record)
        if self.usd_paths is None and self.native_lines is not None:
            native_payload = self.projector.native_lines(chains, owners, view, r.origin, r.frame_r, r.units)
            projected = []
            occlusion = {"backend": "native_renderer_depth", "depth_present": "renderer_owned", "chains_in": len(chains), "native_lines": len(native_payload[0])}
            self.frame_metrics.update(silhouette_valid=None, depth_alignment="native_same_render_pass", visual_validation="requires_native_mesh_capture")
        elif self.usd_paths is None:
            depth = view["depth"] if k["OBS_ORBIT_OCCLUSION"] else None
            visible = self.projector.occlude(chains, depth, k["OBS_OVERLAY_OCCLUSION_STEP_PX"], k["OBS_OVERLAY_DEPTH_TOLERANCE"], k["OBS_OVERLAY_DEPTH_FLOOR_M"]) if depth is not None else [[chain[:, :2]] for chain in chains]
            projected = []
            lengths = {"design": k["OBS_ORBIT_DESIGN_DOT_PX"]}
            for pieces, record in zip(visible, owners, strict=True):
                _, color, style, simplified, _, _ = record
                for chain in pieces:
                    reduced = chain if simplified else simplify_chain(chain, canvas, k["OBS_ORBIT_SCREEN_ERROR_PX"])
                    vertices, opacity = pack_segments(pixel_style(reduced, canvas, style, lengths.get(style, k["OBS_ORBIT_FUTURE_DASH_PX"]), k["OBS_ORBIT_DASH_GAP_PX"]))
                    if len(vertices):
                        projected.append((vertices, color, style, opacity))
            occlusion = {"depth_present": depth is not None, "frame_number": depth["frame_number"] if depth is not None else None, "chains_in": len(chains), "chains_out": sum(map(len, visible)), "chains_hidden": sum(not pieces for pieces in visible)}
        anchors = []
        sizes = []
        visible = []
        texts = {}
        markers = [(i, name, snapshot["states"][i, :3], bool(snapshot["active"][i])) for i, name in enumerate(r.ref.names)]
        markers.append((view["inspector_index"], "VERITAS", inspector_position, inspector_position is not None))
        celestial = {
            body["name"]: snapshot["orientations"][body["name"]]
            for body in r.ref.bodies
            if "spice_id" in body and snapshot["active"][r.ref.indices[body["name"]]]
        }
        text_px, glyph = k["OBS_MARKER_TEXT_PX"], k["OBS_MARKER_GLYPH_WIDTH_EM"]
        active_markers = {}
        for i, name, position, active in markers:
            active_markers[i] = active
            if not active:
                continue
            xy, behind = marker_projection(position, eye, rotation, fov, aspect, k["OBS_MARKER_PROJECT_EPSILON_M"], k["OBS_OFFSCREEN_MARGIN"])
            occluder = occulting_body(eye, position, snapshot["states"][:, :3], r.ref.radii, celestial, r.ref.names, name)
            texts[i] = target_label(name) + (" (behind)" if behind else f" (occulted by {occluder})" if occluder else "")
            anchors.append((xy + 1) * canvas / 2)
            sizes.append([len(texts[i]) * text_px * glyph, text_px])
            visible.append(i)
        l2_index = len(r.ref.names)
        l2_visible = bool(view["paths_visible"] and local_context)
        if l2_visible:
            xy, behind = marker_projection(
                l2_position(snapshot["states"], r.ref.indices, self.l2_fraction), eye, rotation, fov, aspect, k["OBS_MARKER_PROJECT_EPSILON_M"], k["OBS_OFFSCREEN_MARGIN"]
            )
            texts[l2_index] = "Sun-Earth L2 (circular)" + (" (behind)" if behind else "")
            anchors.append((xy + 1) * canvas / 2)
            sizes.append([len(texts[l2_index]) * text_px * glyph, text_px])
            visible.append(l2_index)
        result = {
            "identity": view["identity"],
            "legend": legend,
            # the path legend is Director text, not a viewport overlay: it draws only when the knob asks for it (the owner removed it from the live screen on 2026-09-22)
            "legend_visible": bool(view["paths_visible"]) and bool(k["OBS_PATH_LEGEND_VISIBLE"]),
            "projected": projected,
            "native_payload": native_payload,
            "usd_frame": usd_frame,
            "usd_holding": holding,
            "usd_prepared": prepared,
            "gathered": gathered,
            "prepared_endpoints": prepared.get("endpoints", {}) if prepared else {},
            "design_curve_count": design_curve_count,
            "drawn_points": drawn_points,
            "traveled": prepared["traveled"] if prepared else None,
            "canvas": canvas,
            "active_markers": active_markers,
            "l2_visible": l2_visible,
            "texts": texts,
            "visible": visible,
            "anchors": anchors,
            "padding": k["OBS_MARKER_LABEL_GAP_PX"],
            "locations": None,
            "layout_error": None,
            "reserved": [],
            "occlusion": occlusion,
        }
        if not visible:
            return result
        reserved = []
        if result["legend_visible"]:
            lines = legend.splitlines()
            font = k["OBS_PATH_LEGEND_TEXT_PX"]
            location = (np.array([k["OBS_PATH_LEGEND_X_NDC"], k["OBS_PATH_LEGEND_Y_NDC"]]) + 1) * canvas / 2
            size = np.array([max(map(len, lines), default=0) * font * glyph, len(lines) * font * k["OBS_PATH_LEGEND_LINE_HEIGHT"]])
            reserved.append((location, size))
        result["reserved"] = reserved
        try:
            held = getattr(self, "label_offsets", {})
            result["locations"] = label_layout(anchors, sizes, canvas, result["padding"], reserved, [held.get(i) for i in visible], k["OBS_MARKER_LABEL_HYSTERESIS_PX"])
        except ValueError as exc:
            result["locations"] = np.clip(anchors, result["padding"], canvas - result["padding"])
            result["layout_error"] = str(exc)
        return result

    def apply(self, result):
        """Push one computed frame into the scene objects; this is the only part that touches omni.ui.scene and it runs on the main thread."""
        r = self.runtime
        self.last_projection = result["identity"]
        self.last_occlusion = result.get("occlusion")
        self.last_projected = result["projected"]
        self.last_canvas = result["canvas"]
        self.legend_transform.visible = result["legend_visible"]
        self.design_legend.text = result["legend"]
        self.design_curve_count = result["design_curve_count"]
        projected = result["projected"]
        zones = getattr(r, "safety_overlay", None)
        try:
            extra = zones.lines() if zones is not None else ([], [], [], [])
        except (KeyError, ValueError, RuntimeError) as exc:
            # a zone the overlay cannot draw this frame is reported and skipped; the paths and the frame loop carry on
            r.activity.emit("zones.unavailable", message=f"{type(exc).__name__}: {exc}")
            extra = ([], [], [], [])
        if self.native_lines is not None:
            payload = result["native_payload"] if self.frame.visible else ([], [], [], [])
            # the controller's safety shells share the one native line batch with the paths, so a capture hides both together
            self.native_lines.update(tuple(list(a) + list(b) for a, b in zip(payload, extra, strict=True)))
        elif zones is not None:
            self.zone_batch().update(extra)
        if self.usd_paths is not None and result.get("usd_frame") is not None:
            frame = result["usd_frame"]
            if self.usd_generation != self.geometry_generation and not result["usd_holding"]:
                self.usd_paths.set_geometry(result["gathered"], result["prepared_endpoints"], frame["widths"])
                self.usd_generation = self.geometry_generation
                self.usd_held = result["usd_prepared"]
            # a camera route between targets crosses up to a million kilometres a frame, more than any facing one frame out of step can follow; the paths rest until it arrives
            transition = getattr(r, "transition", None)
            routing = transition is not None and transition.get("route") is not None and float(transition["route"].length) > float(knob("OBS_ORBIT_ROUTE_HIDE_M", 1e7))
            self.usd_paths.show(self.frame.visible)
            self.usd_paths.rest(routing)
            if self.usd_paths.trace_path:
                status = getattr(r, "display_status", {}) or {}
                self.usd_paths.trace_context = {"display_et": status.get("display_et") or float(r.display_snapshot["et"]), "authoritative_et": float(r.snapshot["et"]), "status": status.get("status"), "presentation_only": status.get("presentation_only"),
                                                "geometry_generation": self.geometry_generation, "rate": getattr(r, "rate", None)}
            if self.frame.visible:
                self.usd_paths.update(
                    frame["transforms"], frame["endpoints"], frame["eye"], frame["frame_origin"], frame["frame_basis"], frame["units"], frame["fov"], frame["canvas_height"],
                    r.camera.ComputeLinearExposureScale(),
                )
        clear = self.clear_color
        widths = {"active": knob("OBS_ACTIVE_ORBIT_WIDTH_PX", 2.5)}
        default_width = knob("OBS_ORBIT_WIDTH_PX", 2.0)
        # Fixed power-of-two capacities avoid creating a new UI curve for every changing clipped vertex count.
        used = {}
        for chain, color, style, opacity in projected:
            capacity = 1 << (len(chain) - 1).bit_length()
            pool_key = (color, float(widths.get(style, default_width)), capacity)
            pool = self.lines.setdefault(pool_key, [])
            index = used.get(pool_key, 0)
            used[pool_key] = index + 1
            positions = np.zeros((capacity, 3))
            positions[: len(chain), :2] = chain
            positions[len(chain) :, :2] = chain[-1]
            colors = [color if value else clear for value in opacity] + [clear] * (capacity - len(chain))
            if index >= len(pool):
                with self.content:
                    pool.append(sc.Curve(positions.tolist(), colors=colors, thicknesses=[pool_key[1]] * capacity, curve_type=sc.Curve.CurveType.LINEAR))
                continue
            line = pool[index]
            line.positions = positions.tolist()
            line.colors = colors
            line.visible = True
        for pool_key, pool in self.lines.items():
            for line in pool[used.get(pool_key, 0) :]:
                line.visible = False
        self.visible_curves = len(projected)
        self.frame_metrics["pooled_curves"] = sum(map(len, self.lines.values()))
        self.frame_metrics["pooled_vertices"] = sum(key[2] * len(pool) for key, pool in self.lines.items())
        self.last_drawn_points = result["drawn_points"]
        self.last_traveled = result.get("traveled")
        for i, active in result["active_markers"].items():
            self.labels[i][0].visible = active
            self.leaders[i].visible = False
        l2_index = len(r.ref.names)
        self.labels[l2_index][0].visible = result["l2_visible"]
        self.leaders[l2_index].visible = False
        for i, text in result["texts"].items():
            self.labels[i][1].text = text
        self.reserved_labels = result["reserved"]
        if result["layout_error"] is not None:
            if self.layout_warning != result["layout_error"]:
                r.activity.emit(
                    "annotations.warning",
                    message=result["layout_error"],
                    viewport_pixels=result["canvas"].tolist(),
                    prerequisite="enlarge the viewport to separate every context label",
                )
            self.layout_warning = result["layout_error"]
        else:
            self.layout_warning = None
        # a leader belongs to the frame that displaced its label; one left visible after the label settled or hid drew as a stray grey stroke on Neptune's loop
        shown = set(result["visible"]) if result["visible"] else set()
        for index, leader in enumerate(self.leaders):
            if index not in shown:
                leader.visible = False
        if not result["visible"]:
            return
        canvas = result["canvas"]
        padding = result["padding"]
        self.label_offsets = {i: np.asarray(location) - np.asarray(anchor) for i, anchor, location in zip(result["visible"], result["anchors"], result["locations"], strict=False)}
        for i, anchor, location in zip(result["visible"], result["anchors"], result["locations"], strict=False):
            xy = location * 2 / canvas - 1
            original = np.asarray(anchor) * 2 / canvas - 1
            self.labels[i][0].transform = sc.Matrix44.get_translation_matrix(float(xy[0]), float(xy[1]), 0.0)
            leader = self.leaders[i]
            leader.start = [float(original[0]), float(original[1]), 0.0]
            leader.end = [float(xy[0]), float(xy[1]), 0.0]
            leader.visible = bool(np.linalg.norm(location - anchor) > padding)

    def update(self):
        """Prepare histories asynchronously and project current camera movement every presentation update."""
        started = time.perf_counter()
        view = self.view_state()
        if view is None:
            return
        pending = self.pending
        if pending is not None and pending.done():
            self.pending = None
            prepared = pending.result()
            self.last_compute_s = self.compute_elapsed
            if prepared["context_key"] == view["context_key"]:
                self.prepared = prepared
                self.prepared_key = prepared["geometry_key"]
                self.geometry_generation += 1
            else:
                self.frame_metrics["geometry_discarded"] += 1
        if self.prepared is not None and self.prepared["context_key"] != view["context_key"]:
            self.forget_geometry()
        if self.pending is None and view["geometry_key"] != self.prepared_key:
            if bool(knob("OBS_OVERLAY_WORKER", 1)):
                self.pending = self.executor.submit(self._timed_compute, view)
            else:
                self.prepared = self._timed_compute(view)
                self.prepared_key = self.prepared["geometry_key"]
                self.geometry_generation += 1
        view["depth"] = self.matching_depth(view) if self.depth_annotator is not None else None
        if self.depth_annotator is not None and started - self.last >= 1 / knob("OBS_OVERLAY_DEPTH_HZ", 20.0):
            self.request_depth()
            self.last = started
        if view["identity"] == self.last_projection and self.gpu_generation == self.geometry_generation and not self.settle_pending:
            return
        self.apply(self.compute(view))
        self.settle_pending = view["depth"] is None and self.depth_annotator is not None
        self.frame_metrics.update(updates=self.frame_metrics["updates"] + 1, update_s=time.perf_counter() - started, geometry_age_s=started - self.prepared["prepared_s"] if self.prepared else None, geometry_et=self.prepared["et"] if self.prepared else None, display_et=float(view["snapshot"]["et"]))

    def _timed_compute(self, view):
        started = time.perf_counter()
        try:
            return self.prepare(view)
        finally:
            self.compute_elapsed = time.perf_counter() - started

    def zone_batch(self):
        """The native line batch the safety zones own when the paths are USD ribbons; with native path lines the zones ride in their batch instead."""
        if self.native_lines is not None:
            return None
        if getattr(self, "zone_lines", None) is None:
            self.zone_lines = NativePathLines()
        return self.zone_lines

    def suspend_native_lines(self):
        """Hide the rendered paths and the safety zones before a scientific capture can render its first frame."""
        zones = self.zone_lines.suspend() if getattr(self, "zone_lines", None) is not None else None
        if self.usd_paths is not None:
            return (self.usd_paths.suspend(), zones)
        return (self.native_lines.suspend() if self.native_lines is not None else None, zones)

    def restore_native_lines(self, token):
        """Restore the rendered paths and the safety zones after the matching scientific capture hold unwinds."""
        paths, zones = token
        if zones is not None:
            self.zone_lines.restore(zones)
        if self.usd_paths is not None:
            self.usd_paths.restore(paths)
            return
        if self.native_lines is not None:
            if not self.frame.visible:
                self.native_lines.update(([], [], [], []))
            self.native_lines.restore(paths)

    def close(self):
        if getattr(self, "zone_lines", None) is not None:
            self.zone_lines.close()
        if self.native_lines is not None:
            self.native_lines.close()
        if self.usd_paths is not None:
            self.usd_paths.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        if self.depth_annotator is not None:
            self.depth_annotator.detach()
            self.depth_annotator = None
        self.scene_view.scene.clear()
        self.frame.clear()
