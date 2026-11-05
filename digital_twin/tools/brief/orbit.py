#!/usr/bin/env python3
"""Frame-locked hero orbits: one full turn of the camera about a published telescope scene, path traced at 4K under the configuration's lighting (per-frame camera lights over a background-only star field, or the scene's own when it names none), every frame at one exposure fitted on the hero frame, encoded with every frame kept.

The camera distance is fitted so the whole target stays inside the frame at every azimuth; the elevation and the number of frames are knobs. Run inside a GPU allocation; frames split into disjoint chunks, one Kit process each, and a rerun resumes finished frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))
sys.path.insert(0, str(PACKAGE / "tools/brief"))

from explode import encode, finished_frames, lighting_of, lit_views, render_knobs  # noqa: E402
from render_version_comparison import author_scene  # noqa: E402

from dtlib import renderstage  # noqa: E402
from dtlib.camerafit import fitted_view  # noqa: E402
from dtlib.framing import surface_bounds, triangles  # noqa: E402


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def world_bounds(stage: Usd.Stage, root: str) -> tuple[np.ndarray, np.ndarray]:
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(root)).ComputeAlignedRange()
    return np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", default="jwst,roman")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/brief/explode_v1.json", help="the pinned scenes and up axes, shared with the exploded views")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    args = parser.parse_args()
    started = time.time()
    spec_all = json.loads(args.config.read_text())
    width, height, total_spp = knob("BRIEF_STILL_WIDTH", 3840), knob("BRIEF_STILL_HEIGHT", 2160), knob("BRIEF_ORBIT_TOTAL_SPP", 64)
    frames, fps, elevation = knob("BRIEF_ORBIT_FRAMES", 360), knob("BRIEF_VIDEO_FPS", 30.0), knob("BRIEF_ORBIT_ELEVATION_DEG", 20.0)
    focal_mm, aperture_mm, fill = knob("BRIEF_FOCAL_MM", 35.0), knob("BRIEF_APERTURE_MM", 20.955), knob("BRIEF_ORBIT_FILL", 0.8)
    per_target = knob("BRIEF_ORBIT_WORKERS_PER_TARGET", 1)
    lighting = spec_all.get("orbit_lighting") and lighting_of({**spec_all, "lighting": spec_all["orbit_lighting"]})
    print(f"[ORBIT] lighting={lighting['kind'] if lighting else 'the scene own'} lights={len(lighting.get('lights', [])) if lighting else 0} stars={bool(lighting and lighting.get('stars'))}", flush=True)
    print(f"[ORBIT] start targets={args.targets} {width}x{height} spp={total_spp} frames={frames} fps={fps} elevation_deg={elevation} workers_per_target={per_target} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    plans, calibration = {}, {}
    for target in args.targets.split(","):
        spec = spec_all["targets"][target]
        stage = Usd.Stage.Open(spec["scene"])
        up = np.asarray(spec["up"], dtype=float)
        up /= np.linalg.norm(up)
        box_lo, box_hi = world_bounds(stage, spec["root"])
        lo, hi = surface_bounds(triangles(stage, [spec["root"]]))
        print(f"[ORBIT frame] {target} surface_extent={np.round(hi - lo, 2).tolist()} box_extent={np.round(box_hi - box_lo, 2).tolist()} percentile={knob('BRIEF_FRAME_PERCENTILE', 0.5)}", flush=True)
        helper = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        first = helper - (helper @ up) * up
        first /= np.linalg.norm(first)
        second = np.cross(up, first)
        views, directions = [], []
        # one distance for the whole turn, the largest any azimuth needs to keep the target's bounds inside fill of the frame, so the loop neither clips nor zooms
        for index in range(frames):
            azimuth = 2 * math.pi * index / frames
            directions.append(math.cos(math.radians(elevation)) * (math.cos(azimuth) * first + math.sin(azimuth) * second) + math.sin(math.radians(elevation)) * up)
        distance = max(fitted_view(f"o{i:04d}", d.tolist(), lo, hi, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=width / height, fill=fill, up=up)["distance_m"] for i, d in enumerate(directions))
        centre = (lo + hi) / 2
        for index, direction in enumerate(directions):
            views.append({"name": f"o{index:04d}", "position": [float(v) for v in centre + direction * distance], "look_at": [float(v) for v in centre], "up": [float(v) for v in up],
                          "focal_length_mm": focal_mm, "horizontal_aperture_mm": aperture_mm})
        print(f"[ORBIT views] {target} frames={frames} distance_m={distance:.2f} bounds={np.round(hi - lo, 2).tolist()} fill={fill}", flush=True)
        # the exposure is calibrated once for the set on the frame nearest the target's hero direction; an edge-on frame shows too little of the telescope for the ladder
        hero_dir = np.asarray(spec["view"], dtype=float) / np.linalg.norm(spec["view"])
        hero = int(np.argmax([d @ hero_dir for d in directions]))
        knobs, gates, config_hash = render_knobs(target)
        out = args.out_dir / target
        out.mkdir(parents=True, exist_ok=True)
        stage_path, lights_off = Path(spec["scene"]), []
        if lighting:
            # one camera-light variant per frame: the light keeps its offset from the camera all the way round, so the side the camera sees is lit
            (out / "usd").mkdir(parents=True, exist_ok=True)
            stage_path, lights_off = author_scene(out / "usd" / f"{target}_orbit_{lighting['kind']}.usda", Path(spec["scene"]), spec["root"], lighting, views, up)
            views = lit_views(lighting, views, lambda view: view["name"])
            print(f"[ORBIT scene] {target} stage={stage_path} variants={len(views)} lights_off={lights_off}", flush=True)
        base = {"stage_path": stage_path, "width": width, "height": height, "total_spp": total_spp, "knobs": knobs, "annotators": "rgb", "cache": None, **gates, "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0}
        plans[target] = {"spec": spec, "views": views, "out": out, "base": base, "config_hash": config_hash, "hero": hero, "lights_off": lights_off}
        report_path = out / "renders" / "still" / "capture_report.json"
        still_sidecar = report_path.parent / f"{views[hero]['name']}.sidecar.json"
        # the cached still stands only for the same hero frame from the same camera; a changed framing renders it again
        same_still = still_sidecar.is_file() and np.allclose(json.loads(still_sidecar.read_text())["position"], views[hero]["position"], atol=1e-6)
        if report_path.is_file() and json.loads(report_path.read_text()).get("status") == "MEASURED" and same_still and json.loads(report_path.read_text()).get("stage") == str(stage_path):
            print(f"[ORBIT cache hit] {target} still {report_path} age_s={time.time() - report_path.stat().st_mtime:.0f}", flush=True)
            continue
        calibration[target] = {**base, "annotators": "rgb,distance_to_camera", "cache_family": f"orbit_{target}", "name": f"orbit_{target}_still", "views": [views[hero]], "out_dir": out / "renders" / "still", "log_path": out / "capture_still.log",
                               "exposure_mode": "ladder", "exposure_time_s": float(str(knobs["EXPOSURE_LADDER"]).split(",")[0]), "exposure_scope": "set", "calibration_view": views[hero]["name"]}
    if calibration:
        results = renderstage.capture_many(calibration, workers=len(calibration))
        failed = {n: r.reason for n, r in results.items() if not r.ok}
        if failed:
            raise SystemExit(f"orbit still captures failed: {failed}")
    requests, stamp = {}, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for target, plan in plans.items():
        report = json.loads((plan["out"] / "renders" / "still" / "capture_report.json").read_text())
        plan["exposure_time_s"] = float(report["exposure"]["base"]["exposure_time_s"])
        done = finished_frames(plan["out"] / "renders", plan["exposure_time_s"], width, height, total_spp, plan["views"], plan["base"]["stage_path"])
        plan["frame_dir"] = {plan["hero"]: plan["out"] / "renders" / "still", **done}
        remaining = [i for i in range(frames) if i != plan["hero"] and i not in done]
        print(f"[ORBIT resume] {target} exposure_time_s={plan['exposure_time_s']} finished={len(done)} remaining={len(remaining)}", flush=True)
        for chunk, part in enumerate(np.array_split(np.asarray(remaining), min(per_target, max(1, len(remaining))))):
            if not len(part):
                continue
            folder = plan["out"] / "renders" / f"chunk_{stamp}_{chunk:02d}"
            requests[f"{target}__{chunk:02d}"] = {**plan["base"], "name": f"orbit_{target}_{chunk:02d}", "views": [plan["views"][int(i)] for i in part], "out_dir": folder, "log_path": folder.with_suffix(".log"),
                                                 "exposure_mode": "fixed", "exposure_time_s": plan["exposure_time_s"], "exposure_scope": "set", "calibration_view": None,
                                                 # the still's capture ran the exposure probe at this exposure on this stage; each orbit process reuses that verdict
                                                 "extra_flags": ["--no-exposure-probe"], "cache_family": f"orbit_{target}"}
            for i in part:
                plan["frame_dir"][int(i)] = folder
    if requests:
        results = renderstage.capture_many(requests, workers=len(requests))
        failed = {n: r.reason for n, r in results.items() if not r.ok}
        if failed:
            raise SystemExit(f"orbit captures failed: {failed}")
    for target, plan in plans.items():
        paths = [plan["frame_dir"][i] / f"o{i:04d}__rgb.png" for i in range(frames)]
        video = plan["out"] / f"{target}_orbit.mp4"
        encode(paths, video, fps)
        sidecar = {"schema": "brief-orbit-v1", "target": target, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "scene": plan["spec"]["scene"],
                   "lighting": {**lighting, "scene_lights_off": plan["lights_off"]} if lighting else "the scene's own", "stage": str(plan["base"]["stage_path"]), "frames": frames, "fps": fps, "elevation_deg": elevation, "width": width, "height": height, "total_spp": total_spp, "exposure_time_s": plan["exposure_time_s"], "sequence_exposure_probe": "reused from the still's capture report",
                   "config_hash": plan["config_hash"], "frame_locked": True, "video": str(video), "sha256": hashlib.sha256(video.read_bytes()).hexdigest()}
        (plan["out"] / f"{target}_orbit.sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
        print(f"[ORBIT done] {target} video={video} frames={frames}", flush=True)
    print(f"[ORBIT] finished elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
