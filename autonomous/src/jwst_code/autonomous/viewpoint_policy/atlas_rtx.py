"""Render a viewpoint atlas with the RTX renderers the R2P harness compares: real time (its rasterized arm) and path
tracing at 128 samples per pixel, denoiser off, 4 bounces (Group 2's Factory settings), at every atlas pose.

The Kit session is G2_benchmark.raster.rtx_calibration's: the template capture's flattened scene opened with the live
capture's experience file, its recorded tone settings and its live sensor product's omni:rtx values, poses authored
with apply_pose_usd. Two ways to take the picture (--capture):
- viewport (default): the flights' own capture path (interface/group2/group2_capture.py), a hidden sensor viewport
  locked to its render result: renderer settings, three delivered frames, capture_viewport_to_file;
- annotator: the calibration session's Replicator render product and its LDR annotator.
Before the atlas, a parity check re-renders recorded frames of the template capture and compares them with that
flight's own rgb_rt.png and rgb_pt.png, so the atlas images are known to match (or how far they differ from) the
capture path. A restart keeps every pose already written.

    python -m autonomous.viewpoint_policy.atlas_rtx ATLAS --template CAPTURE_SOURCE [--parity-only] [--poses N]
The Isaac Lab environment's python, through Slurm with GPU slices (Kit).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
import uuid

import numpy as np

PT_SETTINGS = {"/rtx/pathtracing/optixDenoiser/enabled": False, "/rtx/pathtracing/spp": 128,
               "/rtx/pathtracing/totalSpp": 128, "/rtx/pathtracing/maxBounces": 4}
MODES = (("RealTimePathTracing", "rt_rgb", "rt"), ("PathTracing", "pt_rgb", "pt"))
CAPTURE_MAX_UPDATES = 10_000              # app updates one viewport capture may take before it is a failure


def parity(image: np.ndarray, original: np.ndarray) -> dict:
    """How a re-rendered 8-bit RGB frame differs from the recorded one: mean and 99th-percentile absolute difference
    and both means (a path-traced frame differs by its sampling noise; a systematic shift moves the means)."""
    if image.shape != original.shape:
        raise ValueError(f"Rendered {image.shape} and recorded {original.shape} frames differ in size")
    difference = np.abs(image.astype(np.int16) - original.astype(np.int16))
    return {"mad": float(difference.mean()), "p99_abs": float(np.percentile(difference, 99)),
            "mean_render": float(image.mean()), "mean_original": float(original.mean())}


def set_mode(session, mode, calibration, product=True):
    """Switch the global (and, with product, the Replicator render product's) render mode; path tracing takes the
    Factory's quality settings."""
    from pxr import Sdf

    session.settings.set_string("/rtx/rendermode", mode)
    if mode == "PathTracing":
        for key, value in PT_SETTINGS.items():
            if isinstance(value, bool):
                session.settings.set_bool(key, value)
            else:
                session.settings.set_int(key, value)
    if product:
        prim = session.stage.GetPrimAtPath(session.render_product.path)
        attribute = prim.GetAttribute(calibration.RENDER_PRODUCT_MODE_ATTRIBUTE) or prim.CreateAttribute(
            calibration.RENDER_PRODUCT_MODE_ATTRIBUTE, Sdf.ValueTypeNames.Token)
        attribute.Set(mode)
    for _ in range(session.args.settle_updates):
        session.app.update()


class AnnotatorCapture:
    """The calibration session's Replicator render product: render N subframes, read the LDR annotator."""

    def __init__(self, session, subframes):
        self.session, self.subframes = session, subframes

    def grab(self, path, mode):
        from PIL import Image

        receipt = self.session.render(self.subframes[mode])
        ldr, _ = self.session.read_images()
        Image.fromarray(np.ascontiguousarray(ldr[..., :3])).save(path, compress_level=1)
        return receipt["wall_s"]


class ViewportCapture:
    """The flights' capture path: a hidden sensor viewport on the camera, locked to its render result."""

    def __init__(self, session, camera_path, resolution, frames):
        import omni.kit.viewport.utility as vp
        from omni.kit.widget.viewport import ViewportWidget

        active = vp.get_active_viewport()
        self.session, self.camera_path, self.capture_to_file = session, camera_path, vp.capture_viewport_to_file
        self.frames = frames                # {mode: viewport notifications to wait for; the flights wait for 3}
        self.widget = ViewportWidget(usd_context_name=active.usd_context_name if active else "",
                                     camera_path=camera_path, resolution=tuple(resolution),
                                     viewport_api=f"atlas-sensor-{uuid.uuid4().hex}", visible=False)
        self.viewport = self.widget.viewport_api
        self.viewport.lock_to_render_result = True
        self.viewport.updates_enabled = False
        self.viewport.set_texture_resolution(tuple(resolution))

    def grab(self, path, mode):
        """As the flights capture: updates on only for this picture, so the frames waited for show the current pose
        (left on, the delivered frames can predate the pose change and the picture shows the previous pose)."""
        from interface.isaac.isaac_camera_display import drive_updates, wait_for_viewport_frames_steps

        started = time.monotonic()
        self.viewport.camera_path = self.camera_path
        self.viewport.updates_enabled = True
        try:
            drive_updates(wait_for_viewport_frames_steps(self.viewport, frames=self.frames[mode]),
                          self.session.app.update)
            capture = self.capture_to_file(self.viewport, str(path))
            future = asyncio.ensure_future(capture.wait_for_result())
            for _ in range(CAPTURE_MAX_UPDATES):
                if future.done():
                    break
                self.session.app.update()
            else:
                future.cancel()
                raise TimeoutError(f"Viewport capture did not complete: {path}")
            future.result()
        finally:
            self.viewport.updates_enabled = False
        _wait_for_png(path)
        return time.monotonic() - started


def _wait_for_png(path, timeout_s=60.0):
    """The PNG writer can finish after the capture future: wait until the file decodes completely."""
    from PIL import Image

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with Image.open(path) as image:
                image.load()
            return
        except (OSError, SyntaxError):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def main(argv=None) -> int:
    from PIL import Image

    from autonomous.evaluation.artifact_io import atomic_json
    from G2_benchmark.capture.source_index import archive_files, load_source
    from G2_benchmark.raster import rtx_calibration as C

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path, help="folder holding pose_rows.json (atlas_raster writes it)")
    parser.add_argument("--template", type=Path, required=True, help="the capture source the pose rows were built on")
    parser.add_argument("--poses", type=int, default=None, help="render only the first N atlas poses")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--parity-frames", type=int, nargs="+", default=[0, 31, 63])
    parser.add_argument("--capture", choices=("viewport", "annotator"), default="viewport")
    parser.add_argument("--rt-frames", type=int, default=3, help="viewport notifications waited for in real time")
    parser.add_argument("--pt-frames", type=int, default=3, help="viewport notifications waited for path tracing")
    parser.add_argument("--rt-subframes", type=int, default=4, help="annotator capture only")
    parser.add_argument("--pt-subframes", type=int, default=1, help="annotator capture only")
    parser.add_argument("--output-name", default="rtx")
    args = parser.parse_args(argv)
    out = args.atlas / args.output_name
    out.mkdir(parents=True, exist_ok=True)
    manifest, template_rows = load_source(args.template)
    by_id = {row["frame"]["frame_id"]: row for row in template_rows}
    rows = [] if args.parity_only else json.loads((args.atlas / "pose_rows.json").read_text(encoding="utf-8"))["rows"]
    rows = rows[:args.poses] if args.poses else rows
    session_args = argparse.Namespace(output=out, open_updates=60, settle_updates=8, timeout_s=900.0,
                                      rt_subframes=args.rt_subframes, warmup_steps=3)
    started = time.monotonic()
    app, runtime = C.start_app()
    exit_code = 1
    report = {"template": str(args.template), "capture": args.capture, "pt_settings": PT_SETTINGS,
              "viewport_frames": {"rt": args.rt_frames, "pt": args.pt_frames},
              "rt_subframes": args.rt_subframes, "pt_subframes": args.pt_subframes, "parity": {}, "poses": len(rows)}
    try:
        camera_path = template_rows[0]["frame"]["camera_prim"]
        session = C.RtxSession(app, session_args, manifest)
        session.prepare(args.template / manifest["scene_file"], camera_path, runtime)
        session.warm_up()
        released = args.capture == "viewport"
        if released:
            # The viewport takes the pictures: the session's Replicator product would render every frame a second
            # time at full resolution for nothing, so it goes before the first one.
            session.release()
            grabber = ViewportCapture(session, camera_path, manifest["resolution"],
                                      {"RealTimePathTracing": args.rt_frames, "PathTracing": args.pt_frames})
        else:
            grabber = AnnotatorCapture(session, {"RealTimePathTracing": args.rt_subframes,
                                                 "PathTracing": args.pt_subframes})
        raw_root = args.template.parent.parent / "raw"
        for mode, key, folder_name in MODES:
            set_mode(session, mode, C, product=not released)
            if args.capture == "annotator":
                session.render(grabber.subframes[mode])     # one throw-away render after a mode switch
            checks = []
            for frame_id in args.parity_frames:
                row = by_id[frame_id]
                session.set_frame_pose(row)
                path = out / f"parity_{mode}_{frame_id:06d}.png"
                path.unlink(missing_ok=True)
                wall = grabber.grab(path, mode)
                image = np.asarray(Image.open(path).convert("RGB"))
                original = np.asarray(Image.open(archive_files(row["frame"], raw_root)[key]).convert("RGB"))
                checks.append({"frame_id": frame_id, **parity(image, original), "wall_s": wall})
                print(f"[atlas rtx] parity {mode} frame {frame_id}: {json.dumps(checks[-1])}", flush=True)
            report["parity"][mode] = checks
            if args.parity_only:
                continue
            folder = out / folder_name
            folder.mkdir(exist_ok=True)
            walls = []
            for row in rows:
                target = folder / f"pose_{row['frame']['frame_id']:04d}.png"
                if target.is_file():                        # a restart keeps the finished poses
                    continue
                session.set_frame_pose(row)
                partial = target.with_name(target.stem + ".partial.png")
                partial.unlink(missing_ok=True)
                walls.append(grabber.grab(partial, mode))
                partial.replace(target)
                if len(walls) % 50 == 0:
                    print(f"[atlas rtx] {mode} {len(walls)}/{len(rows)} poses, median {np.median(walls):.2f} s",
                          flush=True)
            report[f"{mode}_median_s"] = float(np.median(walls)) if walls else None
        if not released:
            session.release()
        report.update(status="complete", wall_s=time.monotonic() - started, peak_host_rss_mib=C.peak_host_rss_mib())
        atomic_json(out / "report.json", report)
        exit_code = 0
    except BaseException as error:
        report.update(status="failed", error=repr(error), wall_s=time.monotonic() - started)
        atomic_json(out / "report.json", report)
        raise
    finally:
        app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
