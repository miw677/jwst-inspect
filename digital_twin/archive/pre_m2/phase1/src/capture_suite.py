# Capture suite for the Digital Twin check stages: one Slurm step renders hero frames, turntables, multi-annotator mosaics, and persistent render sweeps per a jobs JSON; two of these run in parallel, one per GPU lane.
# Runs inside the Isaac Sim container; follows the platform render helper patterns validated on this box (explicit app dims, path-tracing warm step plus scene dirty, sun-only lighting for path tracing, dome only for realtime).
import json
import math
import os
import shutil
import time

from isaacsim import SimulationApp

jobs_spec = json.loads(open(os.environ["CAPTURE_JOBS"]).read())
_max_w = max(j["width"] for j in jobs_spec["jobs"])
_max_h = max(j["height"] for j in jobs_spec["jobs"])
sim = SimulationApp({"headless": True, "width": _max_w, "height": _max_h})

import carb
import numpy as np
import omni.replicator.core as rep
import omni.usd
import Semantics
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux

settings = carb.settings.get_settings()
ctx = omni.usd.get_context()
out_root = jobs_spec["out_dir"]
min_mean = float(os.environ.get("CAPTURE_MIN_MEAN", "2"))
updates_between = int(os.environ.get("CAPTURE_UPDATES_BETWEEN", "30"))
warmup_updates = int(os.environ.get("CAPTURE_WARMUP_UPDATES", "120"))
focal_mm = float(os.environ.get("CAPTURE_CAM_FOCAL_MM", "35.0"))
h_aperture_mm = float(os.environ.get("CAPTURE_CAM_H_APERTURE_MM", "36.0"))
timings_name = os.environ.get("CAPTURE_TIMINGS_NAME", "capture_timings.json")
timings = []

def apply_semantics(stage, patterns):
    """Apply the Isaac semantics schema from authored semantic:class attributes and optional name patterns."""
    applied = 0
    for prim in stage.Traverse():
        label = None
        attr = prim.GetAttribute("semantic:class")
        if attr.IsValid() and attr.Get():
            label = attr.Get()
        else:
            name = prim.GetName().lower()
            for cls, subs in (patterns or {}).items():
                if any(s in name for s in subs):
                    label = cls
                    break
        if label:
            sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            sem.CreateSemanticTypeAttr()
            sem.CreateSemanticDataAttr()
            sem.GetSemanticTypeAttr().Set("class")
            sem.GetSemanticDataAttr().Set(label)
            applied += 1
    return applied

def aim_light(light_prim, travel_dir):
    """Orient a distant light so it travels along the given direction."""
    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*travel_dir))
    xf = UsdGeom.Xformable(light_prim)
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops else xf.AddTransformOp()
    op.Set(Gf.Matrix4d().SetRotate(rot))

for job in jobs_spec["jobs"]:
    t_job = time.time()
    name = job["name"]
    job_dir = os.path.join(out_root, name)
    shutil.rmtree(job_dir, ignore_errors=True)
    os.makedirs(job_dir)
    assert ctx.open_stage(job["stage"]), f"could not open {job['stage']}"
    stage = ctx.get_stage()
    if job["mode"] == "pt":
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", job["spp"])
        settings.set("/rtx/pathtracing/totalSpp", job["spp"])
    else:
        settings.set("/rtx/rendermode", "RaytracedLighting")
    applied = apply_semantics(stage, job.get("semantics_patterns")) if job.get("apply_semantics") else 0
    sun = UsdLux.DistantLight.Define(stage, "/World/_CaptureSun")
    sun.CreateIntensityAttr(float(job.get("sun_intensity", 1200)))
    sun.CreateAngleAttr(0.53)
    if job.get("sun_dir"):
        aim_light(sun.GetPrim(), [-job["sun_dir"][0], -job["sun_dir"][1], -job["sun_dir"][2]])
    else:
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45, 25, 0))
    fill = None
    if float(job.get("fill_intensity", 0)) > 0:
        # Presentation fill from the camera direction: with the physically correct epoch sun alone parts of the structure face away from the light and read black; the fill is documented in the sidecar and never enters validation renders.
        fill = UsdLux.DistantLight.Define(stage, "/World/_CaptureFill")
        fill.CreateIntensityAttr(float(job["fill_intensity"]))
        fill.CreateAngleAttr(5.0)
    rim = None
    if float(job.get("rim_intensity", 0)) > 0:
        # Presentation rim opposite the camera so the sunshield silhouette separates from the black sky.
        rim = UsdLux.DistantLight.Define(stage, "/World/_CaptureRim")
        rim.CreateIntensityAttr(float(job["rim_intensity"]))
        rim.CreateAngleAttr(5.0)
    if job["mode"] == "rt" and job.get("dome_texture") and os.path.exists(job["dome_texture"]):
        dome = UsdLux.DomeLight.Define(stage, "/World/_CaptureDome")
        dome.CreateIntensityAttr(float(job.get("dome_intensity", 1000)))
        dome.CreateTextureFileAttr(job["dome_texture"])
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    up = UsdGeom.GetStageUpAxis(stage)
    upv = Gf.Vec3d(0, 0, 1) if up == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)

    # Framing solve: bounding sphere of the frame target (the /World/Target subtree when present, guides excluded), distance from the authored field of view, so occupancy is constant and nothing crops.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    frame_prim = stage.GetPrimAtPath(job.get("frame_on", "/World/Target"))
    if not frame_prim or not frame_prim.IsValid():
        frame_prim = stage.GetPseudoRoot()
    box = cache.ComputeWorldBound(frame_prim).ComputeAlignedRange()
    center = Gf.Vec3d(box.GetMidpoint())
    radius = max(Gf.Vec3d(box.GetSize()).GetLength() / 2.0, 1e-3)
    v_aperture_mm = h_aperture_mm * job["height"] / job["width"]
    hfov = 2.0 * math.atan(h_aperture_mm / (2.0 * focal_mm))
    vfov = 2.0 * math.atan(v_aperture_mm / (2.0 * focal_mm))
    distance = radius / math.sin(min(hfov, vfov) / 2.0) * float(job.get("frame_margin", 1.12))
    cam = UsdGeom.Camera.Define(stage, "/World/_CaptureCam")
    cam.CreateFocalLengthAttr(focal_mm)
    cam.CreateHorizontalApertureAttr(h_aperture_mm)
    cam.CreateVerticalApertureAttr(v_aperture_mm)
    cam.CreateClippingRangeAttr(Gf.Vec2f(max(distance * 1e-4, 0.01), float(distance * 20)))
    cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
    for _ in range(warmup_updates):
        sim.update()
    rp = rep.create.render_product("/World/_CaptureCam", (job["width"], job["height"]))
    annots = {}
    for annot_name in job["annotators"]:
        annots[annot_name] = rep.AnnotatorRegistry.get_annotator(annot_name)
        annots[annot_name].attach([rp])
    rep.orchestrator.step(rt_subframes=int(os.environ.get("CAPTURE_WARM_SUBFRAMES", "4")))
    for prim in stage.Traverse():
        a = prim.GetAttribute("inputs:intensity")
        if "Light" in prim.GetTypeName() and a and a.Get():
            a.Set(float(a.Get()) * 1.0000001)
    for _ in range(updates_between):
        sim.update()
    elev = float(job["camera"].get("elev_deg", 20))
    start = float(job["camera"].get("orbit_start_deg", 35))
    span = float(job["camera"].get("orbit_span_deg", 0))

    def place_camera(az_deg):
        """Aim the solved camera (and any camera-following presentation lights) at the target from one azimuth."""
        az = math.radians(az_deg)
        el = math.radians(elev)
        if up == UsdGeom.Tokens.z:
            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
        else:
            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))
        eye = center + offset * distance
        cam_op.Set(Gf.Matrix4d().SetLookAt(eye, center, upv).GetInverse())
        if fill is not None:
            aim_light(fill.GetPrim(), [-offset[0], -offset[1], -offset[2]])
        if rim is not None:
            aim_light(rim.GetPrim(), [offset[0], offset[1], -offset[2]])

    if job.get("type") == "sweep":
        # Persistent-process render sweep: warm in-process frames timed per sample count; this is renderer cost, free of launch, container, and load overhead.
        place_camera(start)
        for _ in range(updates_between):
            sim.update()
        sweep_rows = []
        for spp in job["spp_list"]:
            settings.set("/rtx/pathtracing/spp", int(spp))
            settings.set("/rtx/pathtracing/totalSpp", int(spp))
            rep.orchestrator.step(rt_subframes=int(spp))
            for k in range(int(job["frames"])):
                t_frame = time.time()
                rep.orchestrator.step(rt_subframes=int(spp))
                frame_s = time.time() - t_frame
                sweep_rows.append({"spp": int(spp), "frame": k, "width": job["width"], "height": job["height"], "render_s": round(frame_s, 3)})
                print(f"sweep {name} spp {spp} frame {k + 1}/{job['frames']} in {frame_s:.2f}s", flush=True)
        arr = np.asarray(annots["rgb"].get_data())
        Image.fromarray(arr[..., :3]).save(os.path.join(job_dir, "rgb_f000.png"))
        with open(os.path.join(job_dir, "sweep_rows.json"), "w") as f:
            json.dump({"rows": sweep_rows}, f, indent=2)
        for annot in annots.values():
            annot.detach()
        timings.append({"job": name, "kind": "sweep", "frames": len(sweep_rows), "semantics_applied": applied, "wall_s": round(time.time() - t_job, 1)})
        print(f"capture job {name} done in {time.time() - t_job:.1f}s", flush=True)
        continue

    frames = int(job["frames"])
    frame_records = []
    for i in range(frames):
        t_frame = time.time()
        az_deg = start + span * i / max(frames, 1)
        place_camera(az_deg)
        for _ in range(updates_between):
            sim.update()
        rep.orchestrator.step(rt_subframes=job["spp"])
        for annot_name, annot in annots.items():
            data = annot.get_data()
            if isinstance(data, dict):
                np.save(os.path.join(job_dir, f"{annot_name}_f{i:03d}.npy"), np.asarray(data["data"]))
                with open(os.path.join(job_dir, f"{annot_name}_f{i:03d}_info.json"), "w") as f:
                    json.dump({k: (v if isinstance(v, (dict, list, str, int, float)) else str(v)) for k, v in data.get("info", {}).items()}, f)
            else:
                arr = np.asarray(data)
                np.save(os.path.join(job_dir, f"{annot_name}_f{i:03d}.npy"), arr)
                if annot_name == "rgb":
                    if arr.shape[-1] == 4:
                        alpha = arr[..., 3:4].astype(np.float32) / 255.0
                        rgb = (arr[..., :3].astype(np.float32) * alpha).astype(np.uint8)
                    else:
                        rgb = arr[..., :3]
                    mean = float(rgb.mean())
                    job_min_mean = float(job.get("min_mean", min_mean))
                    if job["mode"] == "pt" and mean < job_min_mean:
                        raise SystemExit(f"ERROR: capture {name} frame {i} came out empty (mean {mean:.2f})")
                    Image.fromarray(rgb).save(os.path.join(job_dir, f"rgb_f{i:03d}.png"))
        frame_records.append({"frame": i, "az_deg": round(az_deg, 2), "elev_deg": elev, "distance_units": round(distance, 3), "spp": job["spp"], "frame_s": round(time.time() - t_frame, 2)})
        print(f"capture {name} frame {i + 1}/{frames} in {time.time() - t_frame:.1f}s", flush=True)
    with open(os.path.join(job_dir, "frames_sidecar.json"), "w") as f:
        json.dump({"job": name, "camera": {"focal_mm": focal_mm, "h_aperture_mm": h_aperture_mm, "frame_margin": float(job.get("frame_margin", 1.12)), "center": [center[0], center[1], center[2]], "bound_radius_units": round(radius, 3)}, "frames": frame_records}, f, indent=2)
    for annot in annots.values():
        annot.detach()
    timings.append({"job": name, "kind": "capture", "frames": frames, "semantics_applied": applied, "wall_s": round(time.time() - t_job, 1)})
    print(f"capture job {name} done in {time.time() - t_job:.1f}s", flush=True)

with open(os.path.join(out_root, timings_name), "w") as f:
    json.dump({"timings": timings}, f, indent=2)
print("capture suite complete", flush=True)
sim.close()
