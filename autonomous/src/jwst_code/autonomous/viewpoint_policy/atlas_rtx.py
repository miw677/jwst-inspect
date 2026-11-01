"""Render a viewpoint atlas with the RTX renderers the R2P harness compares: real time (its rasterized arm) and path
tracing at 128 samples per pixel, denoiser off, 4 bounces (Group 2's Factory settings), at every atlas pose.

The Kit session is G2_benchmark.raster.rtx_calibration's: the template capture's flattened scene opened with the live
capture's experience file, its recorded tone settings and its live sensor product's omni:rtx values, poses authored
with apply_pose_usd. Before the atlas, a parity check re-renders recorded frames of the template capture and compares
them with that flight's own rgb_rt.png and rgb_pt.png, so the atlas images are known to match the capture path.

    python -m autonomous.viewpoint_policy.atlas_rtx ATLAS --template CAPTURE_SOURCE [--parity-only] [--poses N]
The Isaac Lab environment's python, through Slurm with GPU slices (Kit).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

PT_SETTINGS = {"/rtx/pathtracing/optixDenoiser/enabled": False, "/rtx/pathtracing/spp": 128,
               "/rtx/pathtracing/totalSpp": 128, "/rtx/pathtracing/maxBounces": 4}
MODES = (("RealTimePathTracing", "rt_rgb", "rt"), ("PathTracing", "pt_rgb", "pt"))


def parity(image: np.ndarray, original: np.ndarray) -> dict:
    """How a re-rendered 8-bit RGB frame differs from the recorded one: mean and 99th-percentile absolute difference
    and both means (a path-traced frame differs by its sampling noise; a systematic shift moves the means)."""
    if image.shape != original.shape:
        raise ValueError(f"Rendered {image.shape} and recorded {original.shape} frames differ in size")
    difference = np.abs(image.astype(np.int16) - original.astype(np.int16))
    return {"mad": float(difference.mean()), "p99_abs": float(np.percentile(difference, 99)),
            "mean_render": float(image.mean()), "mean_original": float(original.mean())}


def set_mode(session, mode, calibration):
    """Switch the global and the render product's render mode; path tracing takes the Factory's quality settings."""
    from pxr import Sdf

    session.settings.set_string("/rtx/rendermode", mode)
    if mode == "PathTracing":
        for key, value in PT_SETTINGS.items():
            if isinstance(value, bool):
                session.settings.set_bool(key, value)
            else:
                session.settings.set_int(key, value)
    prim = session.stage.GetPrimAtPath(session.render_product.path)
    attribute = prim.GetAttribute(calibration.RENDER_PRODUCT_MODE_ATTRIBUTE) or prim.CreateAttribute(
        calibration.RENDER_PRODUCT_MODE_ATTRIBUTE, Sdf.ValueTypeNames.Token)
    attribute.Set(mode)
    for _ in range(session.args.settle_updates):
        session.app.update()


def render_rgb(session, subframes):
    receipt = session.render(subframes)
    ldr, _ = session.read_images()
    return np.ascontiguousarray(ldr[..., :3]), receipt["wall_s"]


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
    parser.add_argument("--rt-subframes", type=int, default=4)
    parser.add_argument("--pt-subframes", type=int, default=1)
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
    report = {"template": str(args.template), "pt_settings": PT_SETTINGS, "rt_subframes": args.rt_subframes,
              "pt_subframes": args.pt_subframes, "parity": {}, "poses": len(rows)}
    try:
        session = C.RtxSession(app, session_args, manifest)
        session.prepare(args.template / manifest["scene_file"], template_rows[0]["frame"]["camera_prim"], runtime)
        session.warm_up()
        raw_root = args.template.parent.parent / "raw"
        for mode, key, folder_name in MODES:
            subframes = args.rt_subframes if folder_name == "rt" else args.pt_subframes
            set_mode(session, mode, C)
            session.render(subframes)                       # one throw-away render after a mode switch
            checks = []
            for frame_id in args.parity_frames:
                row = by_id[frame_id]
                session.set_frame_pose(row)
                image, wall = render_rgb(session, subframes)
                original = np.asarray(Image.open(archive_files(row["frame"], raw_root)[key]).convert("RGB"))
                checks.append({"frame_id": frame_id, **parity(image, original), "wall_s": wall})
                Image.fromarray(image).save(out / f"parity_{mode}_{frame_id:06d}.png")
                print(f"[atlas rtx] parity {mode} frame {frame_id}: {json.dumps(checks[-1])}", flush=True)
            report["parity"][mode] = checks
            if args.parity_only:
                continue
            folder = out / folder_name
            folder.mkdir(exist_ok=True)
            walls = []
            for row in rows:
                session.set_frame_pose(row)
                image, wall = render_rgb(session, subframes)
                Image.fromarray(image).save(folder / f"pose_{row['frame']['frame_id']:04d}.png", compress_level=1)
                walls.append(wall)
                if len(walls) % 50 == 0:
                    print(f"[atlas rtx] {mode} {len(walls)}/{len(rows)} poses, median {np.median(walls):.2f} s",
                          flush=True)
            report[f"{mode}_median_s"] = float(np.median(walls)) if walls else None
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
