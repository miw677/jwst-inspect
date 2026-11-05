"""Numerical parity checks against retained real observatory curves and rendered depth."""

import time

import numpy as np

from .common import knob
from .frames import depth_bbox, depth_hidden_chains, frame_transform, project_curves, segment_chains
from .orbit_context import pixel_style
from .overlay_gpu import OverlayProjection


def validate_current_overlay(runtime):
    """Compare the CUDA path against the reference equations using the running scene's actual inputs."""
    started = time.perf_counter()
    overlay = runtime.overlay
    view = overlay.view_state()
    prepared = overlay.prepared
    if view is None or prepared is None or not prepared["gathered"]:
        raise RuntimeError("overlay validation requires prepared real paths and a visible native viewport")
    records = prepared["gathered"]
    gpu = OverlayProjection(runtime.sky.device)
    gpu.set_geometry(records)
    transforms = {None: (np.zeros(3), np.eye(3))}
    for name in dict.fromkeys(record[4] for record in records if record[4] is not None):
        transforms[name] = (view["snapshot"]["states"][runtime.ref.indices[name[1]], :3], np.eye(3)) if isinstance(name, tuple) and name[0] == "target_origin" else frame_transform(name, view["snapshot"]["states"], runtime.ref.indices)
    k = view["knobs"]
    scale = k["OBS_ORBIT_SCREEN_ERROR_PX"] * k["OBS_ORBIT_PYRAMID_SAFETY"] / (view["canvas"][1] / (2 * np.tan(view["fov"] / 2)))
    endpoints = {index: view["inspector_position"] if name == "VERITAS" else view["snapshot"]["states"][runtime.ref.indices[name], :3] for index, name in prepared.get("endpoints", {}).items()}
    actual = gpu.project(view["eye"], view["rotation"], view["fov"], view["aspect"], k["OBS_OVERLAY_NEAR_M"], scale, transforms, endpoints)
    selected = []
    for index, (points, _, _, _, frame, importance) in enumerate(records):
        origin, basis = transforms[frame]
        world = points @ basis.T + origin
        if index in endpoints and len(world):
            world[-1] = endpoints[index]
        if len(world):
            distance = np.linalg.norm(world - view["eye"], axis=1).min()
            values = np.full(len(points), np.inf) if importance is None else np.array(importance, copy=True)
            values[0] = values[-1] = np.inf
            world = world[values >= max(distance, k["OBS_OVERLAY_NEAR_M"]) * scale]
        selected.append(world)
    expected = project_curves(selected, view["eye"], view["rotation"], view["fov"], view["aspect"], k["OBS_OVERLAY_NEAR_M"], depth=True)
    atol = knob("OBS_OVERLAY_VALIDATION_ATOL", 1e-8)
    rtol = knob("OBS_OVERLAY_VALIDATION_RTOL", 1e-10)
    curve_rows = []
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        if left.shape != right.shape:
            raise AssertionError(f"real curve {index} projection shape differs: CUDA={left.shape} reference={right.shape}")
        np.testing.assert_allclose(left, right, atol=atol, rtol=rtol)
        curve_rows.append({"curve": index, "segments": len(left), "max_ndc_error": float(np.max(np.abs(left[:, :, :2] - right[:, :, :2]))) if len(left) else 0.0})
    depth = overlay.matching_depth(view) if overlay.depth_annotator is not None else None
    native = None
    if overlay.native_lines is not None:
        chains, owners = [], []
        for record, segments in zip(records, actual, strict=True):
            for chain in segment_chains(segments):
                chains.append(chain)
                owners.append(record)
        payload = gpu.native_lines(chains, owners, view, runtime.origin, runtime.frame_r, runtime.units)
        expected_pixels = []
        dash_map = {"design": k["OBS_ORBIT_DESIGN_DOT_PX"], "reference_future": k["OBS_ORBIT_FUTURE_DASH_PX"]}
        for chain, record in zip(chains, owners, strict=True):
            for part in pixel_style(chain[:, :2], view["canvas"], record[2], dash_map.get(record[2], k["OBS_ORBIT_FUTURE_DASH_PX"]), k["OBS_ORBIT_DASH_GAP_PX"]):
                segments = np.stack((part[:-1], part[1:]), axis=1)
                expected_pixels.extend(segments[np.linalg.norm(part[1:] - part[:-1], axis=1) > 0])
        if len(payload[0]) != len(expected_pixels):
            raise AssertionError(f"native styled lines differ: CUDA={len(payload[0])} reference={len(expected_pixels)}")
        if expected_pixels:
            world = np.stack((payload[0], payload[1]), axis=1)
            ecliptic = world * runtime.units @ runtime.frame_r.T + runtime.origin
            camera = (ecliptic - view["eye"]) @ view["rotation"]
            tan = float(np.tan(view["fov"] / 2))
            actual_pixels = camera[:, :, :2] / -camera[:, :, 2:] / np.array([tan * view["aspect"], tan])
            error = np.abs(actual_pixels - expected_pixels) * view["canvas"] / 2
            maximum = float(np.max(error))
            limit = knob("OBS_OVERLAY_NATIVE_PIXEL_TOLERANCE", k["OBS_ORBIT_SCREEN_ERROR_PX"])
            if maximum > limit:
                raise AssertionError(f"native line projection error exceeds screen budget: detected={maximum} limit={limit}")
        else:
            maximum = 0.0
        native = {"status": "passed_numerical", "world_lines": len(payload[0]), "max_pixel_error": maximum, "renderer_depth_validation": "requires_native_mesh_occlusion_capture", "capture_exclusion_validation": "requires_scientific_recorder_capture", "current_state": dict(overlay.native_lines.metrics)}
    depth_rows = []
    if depth is not None:
        chains = [chain for segments in actual for chain in segment_chains(segments)]
        actual_hidden = gpu.occlude(chains, depth, k["OBS_OVERLAY_OCCLUSION_STEP_PX"], k["OBS_OVERLAY_DEPTH_TOLERANCE"], k["OBS_OVERLAY_DEPTH_FLOOR_M"])
        bbox = depth_bbox(depth["image"])
        for index, (chain, pieces) in enumerate(zip(chains, actual_hidden, strict=True)):
            expected_pieces = depth_hidden_chains(chain, depth["image"], bbox, k["OBS_OVERLAY_OCCLUSION_STEP_PX"], k["OBS_OVERLAY_DEPTH_TOLERANCE"], k["OBS_OVERLAY_DEPTH_FLOOR_M"])
            if len(pieces) != len(expected_pieces):
                raise AssertionError(f"real chain {index} depth pieces differ: CUDA={len(pieces)} reference={len(expected_pieces)}")
            for left, right in zip(pieces, expected_pieces, strict=True):
                np.testing.assert_allclose(left, right, atol=atol, rtol=rtol)
            depth_rows.append({"chain": index, "visible_pieces": len(pieces)})
    return {"status": "passed_numerical" if native is not None else "passed" if depth is not None else "incomplete", "native": native, "source": "running_native_scene", "et": float(view["snapshot"]["et"]), "curves": curve_rows, "depth_frame": depth["frame_number"] if depth is not None else None, "depth_validation": "passed" if depth is not None else "not_run_no_registered_depth", "depth_chains": depth_rows, "gpu": gpu.metrics, "elapsed_s": time.perf_counter() - started}
