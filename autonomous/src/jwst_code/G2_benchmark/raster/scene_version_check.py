"""Paired renders for the scene-version check (Gwen, 2026-11-06): the same val frames of one Group 2 capture rendered
twice by the atlas's RTX session, once on the capture's own flattened scene (Group 1's jwst_inspect_scene v2, which the
team's asset lock pinned when the captures were made) and once with v4's changes applied on top of it in the session
layer: v3's detail normal-map inputs tagged raw and v4's silver-MLI blanket parts rebound to black Kapton MLI, exactly
as the two publications' DERIVATION.json records list them (matched by path suffix, since the capture mounts the
scene under its own root; every match must be unique). Real time (4 subframes) and path traced (128 samples, denoiser
off, 4 bounces), as the atlas renders.

Frames: the dataset's frames of the capture in one split (--split, default val), every --every-th of them in frame
order (deterministic); --versions v4 renders v4 alone (every frame of a split, for a v4 dataset).
Writes OUT/<capture>/{v2,v4}/{rt,pt}/frame_<id>.png and OUT/<capture>/renders.json (frames, settings, every
override applied with its from and to). The originals and the labels stay in the capture source.

Scored by G2_benchmark.eval.scene_version_score. First used 2026-11-06 on two val captures (every 10th frame, 48
frames): the changes show in the pixels, and no model's accuracy moved by more than about 1.3 points.

Usage (package root, Isaac Lab python, GPU):
  python -m G2_benchmark.raster.scene_version_check OUT CAPTURE_RUN --every K [--split val] [--versions v2 v4]
      [--g2-root DIR] [--dataset DIR] [--scenes DIR]
(--g2-root: the G2_model_output folder holding datasets/ and captures/sources/; default under default_output_root())
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture.scene_versions import SCENES, apply, corrections, unique_suffix  # noqa: F401 (its API)
from G2_benchmark.capture.source_index import load_source
from G2_benchmark.raster import rtx_calibration as C

def g2_root() -> Path:
    """The G2_model_output folder under the task storage root (pass --g2-root for another account's outputs)."""
    from interface.task_storage import default_output_root

    return Path(default_output_root()) / "G2_model_output"
PT_SETTINGS = {"/rtx/pathtracing/optixDenoiser/enabled": False, "/rtx/pathtracing/spp": 128,
               "/rtx/pathtracing/totalSpp": 128, "/rtx/pathtracing/maxBounces": 4}
MODES = {"rt": "RealTimePathTracing", "pt": "PathTracing"}


def set_mode(session, mode):
    from pxr import Sdf

    session.settings.set_string("/rtx/rendermode", mode)
    if mode == "PathTracing":
        for key, value in PT_SETTINGS.items():
            (session.settings.set_bool if isinstance(value, bool) else session.settings.set_int)(key, value)
    prim = session.stage.GetPrimAtPath(session.render_product.path)
    attribute = prim.GetAttribute(C.RENDER_PRODUCT_MODE_ATTRIBUTE) or prim.CreateAttribute(
        C.RENDER_PRODUCT_MODE_ATTRIBUTE, Sdf.ValueTypeNames.Token)
    attribute.Set(mode)
    for _ in range(session.args.settle_updates):
        session.app.update()


def apply_v4(stage, scenes: Path) -> list[dict]:
    """v3's tagged inputs and v4's rebinds, authored in the stage's current edit target (the session layer); the
    changes are capture.scene_versions' (the Raster material stage applies the same)."""
    return apply(stage, corrections("v4", scenes))


def val_frames(dataset: Path, capture: str, every: int, split: str = "val") -> list[int]:
    """The capture's frames of one split (its RT rows), every every-th of them in frame order."""
    rows = [r for r in csv.DictReader(open(dataset / "rows.csv", encoding="utf-8"))
            if r["split"] == split and r["renderer"] == "rt" and r["capture_run_id"] == capture]
    frames = sorted({int(r["frame_id"]) for r in rows})
    return frames[::every]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("capture")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--split", default="val", help="the dataset split whose frames are rendered (default val)")
    parser.add_argument("--versions", nargs="+", choices=("v2", "v4"), default=["v2", "v4"],
                        help="the scene versions rendered, in order (default both; v4 alone for a v4 dataset)")
    parser.add_argument("--g2-root", type=Path, help="G2_model_output folder (default: under default_output_root())")
    parser.add_argument("--dataset", type=Path, help="dataset folder (default: G2_ROOT/datasets/g2seg_v1)")
    parser.add_argument("--scenes", type=Path, default=SCENES)
    parser.add_argument("--rt-subframes", type=int, default=4)
    parser.add_argument("--pt-subframes", type=int, default=1)
    args = parser.parse_args()
    args.versions = sorted(set(args.versions))           # v2 before v4: v4's changes stay applied once made
    g2 = args.g2_root or g2_root()
    args.dataset = args.dataset or g2 / "datasets" / "g2seg_v1"
    source = g2 / "captures" / "sources" / args.capture
    out = args.out / args.capture
    out.mkdir(parents=True, exist_ok=True)
    manifest, rows = load_source(source)
    by_id = {row["frame"]["frame_id"]: row for row in rows}
    frames = val_frames(args.dataset, args.capture, args.every, args.split)
    missing = [f for f in frames if f not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} {args.split} frames are not in {source}: {missing[:5]}")
    session_args = argparse.Namespace(output=out, open_updates=60, settle_updates=8, timeout_s=900.0,
                                      rt_subframes=args.rt_subframes, warmup_steps=3)
    started = time.monotonic()
    app, runtime = C.start_app()
    exit_code = 1
    report = {"capture": args.capture, "split": args.split, "versions": args.versions, "frames": frames,
              "pt_settings": PT_SETTINGS, "scenes": str(args.scenes),
              "rt_subframes": args.rt_subframes, "pt_subframes": args.pt_subframes, "wall_s": {}}
    try:
        session = C.RtxSession(app, session_args, manifest)
        session.prepare(source / manifest["scene_file"], rows[0]["frame"]["camera_prim"], runtime)
        session.warm_up()
        for version in args.versions:
            if version == "v4":
                report["applied"] = apply_v4(session.stage, args.scenes)
                for _ in range(30):
                    app.update()
            for key, mode in MODES.items():
                subframes = args.rt_subframes if key == "rt" else args.pt_subframes
                set_mode(session, mode)
                session.render(subframes)                      # one throw-away render after a switch
                folder = out / version / key
                folder.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                for frame in frames:
                    session.set_frame_pose(by_id[frame])
                    session.render(subframes)
                    ldr, _ = session.read_images()
                    Image.fromarray(np.ascontiguousarray(ldr[..., :3])).save(folder / f"frame_{frame:06d}.png")
                report["wall_s"][f"{version}_{key}"] = round(time.monotonic() - t0, 1)
                print(f"[v4 check] {args.capture} {version} {key}: {len(frames)} frames, "
                      f"{report['wall_s'][f'{version}_{key}']} s", flush=True)
        session.release()
        report.update(status="complete", total_wall_s=round(time.monotonic() - started, 1))
        atomic_json(out / "renders.json", report)
        exit_code = 0
    except BaseException as error:
        report.update(status="failed", error=repr(error), total_wall_s=round(time.monotonic() - started, 1))
        atomic_json(out / "renders.json", report)
        raise
    finally:
        app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
