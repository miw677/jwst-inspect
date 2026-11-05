#!/usr/bin/env python
"""Probe one RTX lane on the pinned build: what it holds, what it renders frame by frame at a still pose, and every renderer setting it carries.

Runs inside the pinned Isaac Sim container as a step of an existing allocation. Nothing the lane declares is
asserted at startup: a setting the build overwrites is the measurement, so the probe records what was declared,
what was held after startup, after the stage opened and on every captured frame, and dumps the renderer's whole
settings tree at each phase so an undocumented switch can be found and then tested by a run of its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import exposure as exposure_control
from programs import nvtxranges
from programs.capture_suite import CAMERA_PARAMS_ANNOTATOR, camera_intrinsics, jsonable, validate_views, write_json_atomic
from programs.devicemem import MemoryTracker
from programs.exposure import RENDERMODE_PATH, ExposureSettings
from programs.kit_app import load_contract, shutdown, start, warm_up

SCHEMA = "lane_probe_v1"
DEFAULT_DUMP_PREFIXES = "/rtx,/rtx-defaults,/rtx-transient,/persistent/rtx,/app/renderer,/renderer,/app/hydraEngine"
CAMERA_PATH = "/World/LaneProbeCamera"


def _digest(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def _difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """How far two frames of one annotator are apart, over every channel."""
    if first.shape != second.shape:
        return {"comparable": False, "reason": f"shapes differ, {first.shape} against {second.shape}"}
    left, right = first.astype(np.float64), second.astype(np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    # background depth is infinite in both frames; it is compared for agreement, not subtracted
    delta = np.where(finite, np.abs(left - right), np.where(np.isfinite(left) == np.isfinite(right), 0.0, np.inf))
    return {
        "comparable": True,
        "identical_bytes": _digest(first) == _digest(second),
        "max_abs_difference": float(delta.max()),
        "mean_abs_difference": float(delta.mean()),
        "changed_pixel_fraction": float((delta.max(axis=-1) > 0).mean()) if delta.ndim == 3 else float((delta > 0).mean()),
    }


def settings_tree(prefixes: list[str]) -> dict[str, Any]:
    """Every renderer setting under the given prefixes as Kit holds it now, flattened to path and value."""
    import carb.settings

    settings = carb.settings.get_settings()
    flat: dict[str, Any] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}/{key}")
        else:
            flat[path] = jsonable(node)

    for prefix in prefixes:
        walk(settings.get(prefix), prefix)
    return flat


def _set_typed(path: str, value: Any) -> None:
    import carb.settings

    settings = carb.settings.get_settings()
    if isinstance(value, bool):
        settings.set_bool(path, value)
    elif isinstance(value, int):
        settings.set_int(path, value)
    elif isinstance(value, float):
        settings.set_float(path, value)
    else:
        settings.set(path, value)


def probe(
    stage_path: Path,
    *,
    contract: dict[str, Any],
    views: list[dict[str, Any]],
    width: int,
    height: int,
    capture_frames: tuple[int, ...],
    annotators: tuple[str, ...],
    dump_prefixes: list[str],
    reassert: bool,
    warmup_steps: int,
    out_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Start the lane, open the stage, and render the frame ladder at every view with all readbacks recorded."""
    started_all = time.perf_counter()
    lane = dict(contract.get("lane") or {})
    declared_launch = dict(contract.get("launch_settings") or {})
    runtime_settings = dict(lane.get("runtime_settings") or {})
    observe_paths = list(contract.get("readback_paths") or [])
    requested_mode = contract.get("launch", {}).get("renderer")
    probe_contract = dict(contract)
    probe_contract["settings_expected"] = [entry for entry in contract.get("settings_expected", []) if entry["path"] not in {RENDERMODE_PATH, *declared_launch}]
    tracker = MemoryTracker("auto")
    app, kit_report = start(probe_contract, tag=f"lane_probe_{lane.get('id', requested_mode)}")

    import carb.settings
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom

    settings = carb.settings.get_settings()

    def observe() -> dict[str, Any]:
        return {path: jsonable(settings.get(path)) for path in dict.fromkeys([RENDERMODE_PATH, *declared_launch, *runtime_settings, *observe_paths])}

    phases: dict[str, dict[str, Any]] = {"after_start": observe()}
    dumps: dict[str, dict[str, Any]] = {"after_start": settings_tree(dump_prefixes)}
    print(f"[LANE start] lane={lane.get('id')} requested={requested_mode} held={settings.get(RENDERMODE_PATH)!r} aa_op={settings.get('/rtx/post/aa/op')!r} dump_keys={len(dumps['after_start'])}", flush=True)
    memory_baseline = tracker.baseline()

    load_started = time.perf_counter()
    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()
    stage_load_s = time.perf_counter() - load_started
    stage = omni.usd.get_context().get_stage()
    phases["after_open"] = observe()
    for path, value in runtime_settings.items():
        _set_typed(path, value)
    phases["after_runtime_write"] = observe()
    dumps["after_open"] = settings_tree(dump_prefixes)
    print(f"[LANE stage] path={stage_path} load_s={stage_load_s:,.2f} held={settings.get(RENDERMODE_PATH)!r} aa_op={settings.get('/rtx/post/aa/op')!r} runtime_written={len(runtime_settings)}", flush=True)

    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    xformable = UsdGeom.Xformable(camera.GetPrim())
    xformable.ClearXformOpOrder()
    pose_op = xformable.AddTransformOp()
    stage_up = Gf.Vec3d(0.0, 0.0, 1.0) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else Gf.Vec3d(0.0, 1.0, 0.0)
    near_far = contract.get("clipping_range_m")
    if near_far:
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(float(near_far[0]), float(near_far[1])))
    render_product = rep.create.render_product(CAMERA_PATH, (width, height))
    attached: dict[str, Any] = {}
    for name in (*annotators, CAMERA_PARAMS_ANNOTATOR):
        annotator = rep.AnnotatorRegistry.get_annotator(name)
        annotator.attach([render_product])
        attached[name] = annotator

    exposure_block = contract.get("exposure") or {}
    base = ExposureSettings(
        tonemap_op=int(exposure_block.get("tonemap_op", 1)),
        film_iso=float(exposure_block.get("film_iso", 100.0)),
        f_number=float(exposure_block.get("f_number", 5.0)),
        responsivity=float(exposure_block.get("responsivity", 1.0)),
        srgb_to_gamma=bool(exposure_block.get("srgb_to_gamma", True)),
        exposure_time_s=float(exposure_block.get("exposure_time_s", exposure_control.RTX_DEFAULT_EXPOSURE_TIME_S)),
    )

    def step_once() -> float:
        if reassert:
            for path, value in runtime_settings.items():
                _set_typed(path, value)
        started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            rep.orchestrator.step(rt_subframes=1)
        return time.perf_counter() - started

    def read(name: str) -> np.ndarray:
        raw = attached[name].get_data()
        if isinstance(raw, dict) and "data" in raw:
            return np.asarray(raw["data"])
        return np.asarray(raw)

    warmup = warm_up(step_once, lambda: read("rgb"), minimum_steps=warmup_steps, tag="LANE")
    phases["after_warmup"] = observe()
    out_dir.mkdir(parents=True, exist_ok=True)
    horizon = max(capture_frames)
    records: list[dict[str, Any]] = []
    for index, view in enumerate(views, start=1):
        eye, target = Gf.Vec3d(*view["position"]), Gf.Vec3d(*view["look_at"])
        up = Gf.Vec3d(*view["up"]) if "up" in view else stage_up
        pose_op.Set(Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())
        if "focal_length_mm" in view:
            camera.GetFocalLengthAttr().Set(float(view["focal_length_mm"]))
        if "horizontal_aperture_mm" in view:
            camera.GetHorizontalApertureAttr().Set(float(view["horizontal_aperture_mm"]))
        if "vertical_aperture_mm" in view:
            camera.GetVerticalApertureAttr().Set(float(view["vertical_aperture_mm"]))
        effective = base.with_time(float(view["exposure_time_s"])) if "exposure_time_s" in view else base
        exposure_readback = exposure_control.apply(effective)
        frames: list[dict[str, Any]] = []
        kept: dict[int, dict[str, np.ndarray]] = {}
        for frame_index in range(1, horizon + 1):
            step_s = step_once()
            entry: dict[str, Any] = {"frame": frame_index, "step_s": round(step_s, 5), "held": observe() if frame_index in capture_frames else None}
            if frame_index in capture_frames:
                buffers = {name: read(name) for name in annotators}
                kept[frame_index] = buffers
                entry["buffers"] = {}
                for name, array in buffers.items():
                    path = out_dir / f"{view['name']}__f{frame_index:03d}__{name}.npy"
                    np.save(path, array)
                    entry["buffers"][name] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "sha256": _digest(array), "nonzero": bool(array.any())}
            frames.append(entry)
        last = kept[max(kept)]
        convergence = []
        for frame_index in sorted(kept):
            row = {"frame": frame_index}
            for name in annotators:
                row[name] = _difference(kept[frame_index][name], last[name])
            convergence.append(row)
        camera_params = jsonable(dict(attached[CAMERA_PARAMS_ANNOTATOR].get_data()))
        record = {
            "view": view["name"],
            "position": list(view["position"]),
            "look_at": list(view["look_at"]),
            "up": list(view["up"]) if "up" in view else None,
            "exposure": {**effective.as_dict(), "readback": exposure_readback},
            "camera_params": camera_params,
            "camera_intrinsics": camera_intrinsics(camera_params, width, height),
            "focal_length_mm": float(camera.GetFocalLengthAttr().Get()),
            "horizontal_aperture_mm": float(camera.GetHorizontalApertureAttr().Get()),
            "vertical_aperture_mm": float(camera.GetVerticalApertureAttr().Get()),
            "frames": frames,
            "convergence_to_last": convergence,
            "device_memory": tracker.sample(f"view_{view['name']}"),
        }
        records.append(record)
        steps = [f["step_s"] for f in frames]
        rgb_last = last.get("rgb")
        print(f"[LANE view] {index}/{len(views)} name={view['name']} frames={horizon} median_step_s={float(np.median(steps)):.4f} first_step_s={steps[0]:.4f} rgb_nonzero={bool(rgb_last is not None and rgb_last.any())} aa_op={settings.get('/rtx/post/aa/op')!r} mode={settings.get(RENDERMODE_PATH)!r}", flush=True)

    phases["after_views"] = observe()
    dumps["after_views"] = settings_tree(dump_prefixes)
    result = {
        "schema": SCHEMA,
        "lane": lane,
        "requested_mode": requested_mode,
        "held_mode": settings.get(RENDERMODE_PATH),
        "mode_held": settings.get(RENDERMODE_PATH) == requested_mode,
        "launch_settings_declared": declared_launch,
        "launch_config": {key: value for key, value in contract.get("launch", {}).items() if key not in ("extra_args",)},
        "runtime_settings": runtime_settings,
        "reassert_every_frame": reassert,
        "phases": phases,
        "settings_dump_files": {},
        "stage": str(stage_path),
        "width": width,
        "height": height,
        "annotators": list(annotators),
        "capture_frames": list(capture_frames),
        "stage_load_s": round(stage_load_s, 3),
        "warmup": warmup,
        "views": records,
        "memory_baseline": memory_baseline,
        "memory_peak": tracker.peak(),
        "kit": kit_report,
        "nvtx": nvtxranges.summary(),
        "elapsed_s": round(time.perf_counter() - started_all, 3),
    }
    for phase, dump in dumps.items():
        dump_path = write_json_atomic(out_dir / f"settings_{phase}.json", dump)
        result["settings_dump_files"][phase] = dump_path.name
    write_json_atomic(report_path, result)
    print(f"[LANE done] lane={lane.get('id')} held_mode={result['held_mode']!r} mode_held={result['mode_held']} views={len(records)} report={report_path} elapsed_s={result['elapsed_s']:,.1f}", flush=True)
    shutdown(app)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views JSON v2, the same schema capture_suite reads")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--capture-frames", required=True, help="comma-separated frame indices at a still pose whose buffers are kept, for example 1,2,4,8,16")
    parser.add_argument("--annotators", default="rgb,HdrColor,distance_to_camera")
    parser.add_argument("--dump-prefixes", default=DEFAULT_DUMP_PREFIXES)
    parser.add_argument("--reassert", action=argparse.BooleanOptionalAction, default=False, help="write the lane's runtime settings again before every frame")
    parser.add_argument("--warmup-steps", type=int, default=2)
    args = parser.parse_args(argv)
    frames = tuple(sorted({int(part) for part in args.capture_frames.split(",") if part}))
    if not frames or frames[0] < 1:
        raise ValueError(f"--capture-frames needs positive frame indices, got {args.capture_frames!r}")
    views = validate_views(json.loads(args.views.read_text(encoding="utf-8")))
    annotators = tuple(part.strip() for part in args.annotators.split(",") if part.strip())
    if "rgb" not in annotators:
        raise ValueError("the rgb annotator is required: the warm-up waits on it")
    print(f"[LANE args] stage={args.stage} views={len(views)} px={args.width}x{args.height} frames={frames} annotators={annotators} reassert={args.reassert}", flush=True)
    probe(
        args.stage,
        contract=load_contract(args.contract),
        views=views,
        width=args.width,
        height=args.height,
        capture_frames=frames,
        annotators=annotators,
        dump_prefixes=[part for part in args.dump_prefixes.split(",") if part],
        reassert=args.reassert,
        warmup_steps=args.warmup_steps,
        out_dir=args.out_dir,
        report_path=args.report,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
