# What the renderer hands back, annotator by annotator, on exactly the stage, lighting and camera the latency
# probe uses. It exists because the probe's residency gate scored 48 consecutive frames of a sunlit asset as
# carrying no light at all, while the radiometric solve on the same build and the same container fitted the
# renderer's response to r2 = 0.9999997. Both cannot be true of the same renderer, so one of them is not
# measuring what it thinks it is, and the gate reads a different annotator from the solve: the gate reads the
# tonemapped LDR `rgb` buffer and the solve reads scene-linear `HdrColor`.
#
# Two causes fit the evidence and they call for opposite fixes, so this separates them rather than guessing:
#
#   the camera sees nothing        - framing, transform or clipping is wrong and every annotator is empty of
#                                    the asset, in which case the depth buffer below has no geometry in it
#   the LDR AOV is not produced    - the scene is lit, HdrColor carries it, and only the tonemapped buffer is
#                                    black, which makes this an application-configuration defect in the
#                                    experience this run derives rather than anything about the scene
#
# A depth annotator settles the first question without reference to any light, which is why it is here.
# Nothing in this file is a measurement and nothing it writes enters the run's evidence; it is a diagnostic.
import json
import math
import os
import time

import kit_app

spec = json.loads(open(os.environ["DIAG_SPEC"]).read())
out_path = os.environ["DIAG_OUT"]
print(f"aov diagnostic on {spec['stage']} at {spec['width']}x{spec['height']}, {spec['spp']} spp, "
      f"device {os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)

# The renderer the application is started in, which is the variable the sweep below exists to isolate: the
# first launch showed path tracing producing nothing at all until the real-time renderer had rendered once, so
# what the process starts as is a candidate cause rather than a detail.
start_renderer = os.environ.get("DIAG_START_RENDERER") or spec["render_mode"]
print(f"starting the application in {start_renderer}", flush=True)
sim, kit_report = kit_app.start({"width": int(spec["width"]), "height": int(spec["height"]),
                                 "renderer": start_renderer, "samples_per_pixel_per_frame": int(spec["spp"])},
                                "render_aov_diag")

import carb.settings
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdLux

settings = carb.settings.get_settings()
ctx = omni.usd.get_context()
rep.set_global_seed(int(spec["seed"]))
rep.orchestrator.set_capture_on_play(False)

assert ctx.open_stage(spec["stage_path"]), f"could not open {spec['stage_path']}"
stage = ctx.get_stage()


def aim_light(light_prim, travel_dir):
    """Orient a distant light so it travels along the given direction. Copied from the probe deliberately: a
    diagnostic that authored its lighting differently would answer a question nobody asked."""
    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*travel_dir))
    xf = UsdGeom.Xformable(light_prim)
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops else xf.AddTransformOp()
    op.Set(Gf.Matrix4d().SetRotate(rot))


def author_environment(root, cfg):
    """The probe's derived illumination: epoch sun, star-map dome, earthshine."""
    authored = {}
    sun = UsdLux.DistantLight.Define(stage, root + "/Sun")
    sun.CreateIntensityAttr(float(cfg["sun_intensity"]))
    sun.CreateAngleAttr(float(cfg["sun_angle_deg"]))
    sun_dir = [float(v) for v in cfg["sun_dir"]]
    aim_light(sun.GetPrim(), [-sun_dir[0], -sun_dir[1], -sun_dir[2]])
    authored["sun"] = {"intensity": float(cfg["sun_intensity"]), "direction_to_source": sun_dir}
    if float(cfg["dome_intensity"]) > 0 and cfg["dome_texture"] and os.path.exists(cfg["dome_texture"]):
        dome = UsdLux.DomeLight.Define(stage, root + "/Dome")
        dome.CreateIntensityAttr(float(cfg["dome_intensity"]))
        dome.CreateTextureFileAttr(cfg["dome_texture"])
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        authored["dome"] = {"intensity": float(cfg["dome_intensity"])}
    if float(cfg["earthshine_intensity"]) > 0:
        earth = UsdLux.DistantLight.Define(stage, root + "/Earthshine")
        earth.CreateIntensityAttr(float(cfg["earthshine_intensity"]))
        earth.CreateAngleAttr(float(cfg["earthshine_angle_deg"]))
        earth_dir = [float(v) for v in cfg["earth_dir"]]
        aim_light(earth.GetPrim(), [-earth_dir[0], -earth_dir[1], -earth_dir[2]])
        authored["earthshine"] = {"intensity": float(cfg["earthshine_intensity"])}
    return authored


environment = author_environment("/World/_Probe", spec)
print(f"environment authored: {sorted(environment)}", flush=True)

up = UsdGeom.GetStageUpAxis(stage)
upv = Gf.Vec3d(0, 0, 1) if up == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
frame_prim = stage.GetPrimAtPath(spec.get("frame_on", "/World/Target"))
if not frame_prim or not frame_prim.IsValid():
    frame_prim = stage.GetPseudoRoot()
box = cache.ComputeWorldBound(frame_prim).ComputeAlignedRange()
center = Gf.Vec3d(box.GetMidpoint())
radius = max(Gf.Vec3d(box.GetSize()).GetLength() / 2.0, 1e-3)
h_aperture_mm, focal_mm = float(spec["h_aperture_mm"]), float(spec["focal_mm"])
v_aperture_mm = h_aperture_mm * int(spec["height"]) / int(spec["width"])
hfov = 2.0 * math.atan(h_aperture_mm / (2.0 * focal_mm))
vfov = 2.0 * math.atan(v_aperture_mm / (2.0 * focal_mm))
distance = radius / math.sin(min(hfov, vfov) / 2.0) * float(spec["frame_margin"])
cam = UsdGeom.Camera.Define(stage, "/World/_ProbeCam")
cam.CreateFocalLengthAttr(focal_mm)
cam.CreateHorizontalApertureAttr(h_aperture_mm)
cam.CreateVerticalApertureAttr(v_aperture_mm)
near, far = max(distance * 1e-4, 0.01), float(distance * 20)
cam.CreateClippingRangeAttr(Gf.Vec2f(near, far))
cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()


def sun_relative_offset(az_deg, phase_deg, sun_dir):
    """Unit direction from the framing centre to the camera at a fixed Sun-target-camera phase angle."""
    s = Gf.Vec3d(*sun_dir).GetNormalized()
    ref = Gf.Vec3d(0, 0, 1) if abs(s[2]) < 0.9 else Gf.Vec3d(1, 0, 0)
    u = Gf.Cross(s, ref).GetNormalized()
    v = Gf.Cross(s, u).GetNormalized()
    p, a = math.radians(phase_deg), math.radians(az_deg)
    return (s * math.cos(p) + (u * math.cos(a) + v * math.sin(a)) * math.sin(p)).GetNormalized()


def view_offset(az_deg):
    if float(spec["phase_angle_deg"]) > 0:
        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])
    el, az = math.radians(float(spec["elev_deg"])), math.radians(az_deg)
    return (Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
            if up == UsdGeom.Tokens.z else
            Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el)))


def place_camera(az_deg):
    cam_op.Set(Gf.Matrix4d().SetLookAt(center + view_offset(az_deg) * distance, center, upv).GetInverse())


base_az = float(spec["az_deg"])
place_camera(base_az)
eye = center + view_offset(base_az) * distance
print(f"framing centre {tuple(round(v, 3) for v in center)} radius {radius:.3f}, camera at "
      f"{tuple(round(v, 3) for v in eye)} distance {distance:.3f}, clipping {near:.4f} to {far:.1f}", flush=True)

for _ in range(int(spec["warmup_updates"])):
    sim.update()

# Every annotator that could say something about this frame. Depth is the control: it is produced by the same
# render product from the same camera and owes nothing to any light, so geometry in it and nothing in the
# colour buffers is a lighting or AOV finding, while nothing in it is a framing finding.
WANTED = [("rgb", "the tonemapped 8-bit buffer the residency gate scores"),
          ("HdrColor", "the scene-linear buffer the radiometric solve and the written frame use"),
          ("LdrColor", "the other name this build may expose the tonemapped buffer under"),
          ("distance_to_image_plane", "depth: geometry here owes nothing to any light"),
          ("normals", "surface normals: also independent of the lighting")]

def make_products():
    """A render product with every annotator this asks about, and the annotators keyed by name."""
    product = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
    attached, missing = {}, {}
    for name, _why in WANTED:
        try:
            annotator = rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([product])
            attached[name] = annotator
        except Exception as exc:
            missing[name] = f"{type(exc).__name__}: {exc}"
    return product, attached, missing


product, annotators, unavailable = make_products()
print(f"annotators attached: {sorted(annotators)}" + (f"; unavailable: {unavailable}" if unavailable else ""), flush=True)


def describe(name, buffer):
    """One annotator's frame, said in the terms that separate empty from black from lit."""
    array = np.asarray(buffer)
    if array.size == 0:
        return {"annotator": name, "state": "no buffer", "shape": list(array.shape)}
    if array.dtype.names:
        return {"annotator": name, "state": "structured", "shape": list(array.shape), "fields": list(array.dtype.names)}
    values = array.astype(np.float64)
    finite = values[np.isfinite(values)]
    row = {"annotator": name, "shape": list(array.shape), "dtype": str(array.dtype),
           "min": float(finite.min()) if finite.size else None,
           "max": float(finite.max()) if finite.size else None,
           "mean": float(finite.mean()) if finite.size else None,
           "nonzero_fraction": float((values != 0).mean()),
           "finite_fraction": float(finite.size / values.size)}
    row["state"] = "empty of content" if row["max"] in (0.0, None) else "carries content"
    return row


def render(label, apply, subframes, frames=3):
    """Apply one renderer configuration and report what each annotator holds after it."""
    apply()
    readback = {key: settings.get(key) for key in
                ("/rtx/rendermode", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/spp",
                 "/rtx/pathtracing/optixDenoiser/enabled")}
    rows = []
    for frame in range(frames):
        started = time.time()
        rep.orchestrator.step(rt_subframes=int(subframes), delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        step_s = time.time() - started
        described = [describe(name, annotator.get_data()) for name, annotator in annotators.items()]
        rows.append({"frame": frame, "step_s": round(step_s, 4), "annotators": described})
        summary = ", ".join(f"{d['annotator']} {d.get('state')}"
                            + (f" max {d['max']:.6g}" if d.get("max") is not None else "") for d in described)
        print(f"[{label}] subframes {subframes} frame {frame} in {step_s:.3f}s: {summary}", flush=True)
    return {"label": label, "rt_subframes": int(subframes), "readback": readback, "frames": rows}


def recipe():
    """The framework's own path-traced recipe, which is what the probe calls."""
    rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["spp"]))


def by_settings(total_spp, per_iteration_spp, denoiser=True):
    """Path tracing configured through the settings the recipe writes, one at a time.

    The recipe sets the per-iteration sample count alongside the total. Replicator's own documentation warns
    that writing both stalls accumulation, and the probe carries a comment saying so, but the recipe reads back
    with both at the same value and this is the cheapest way to find out whether that is the cause."""
    def apply():
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/totalSpp", int(total_spp))
        settings.set("/rtx/pathtracing/spp", int(per_iteration_spp))
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", bool(denoiser))
    return apply


# The configurations, in the order that makes each one's result mean something. The realtime control sits in
# the middle rather than at the end: a path-traced configuration that works only after realtime has run is an
# initialisation ordering finding, and the last row is here to catch exactly that.
SWEEP = [(f"recipe first thing, in a process started as {start_renderer}", recipe, int(spec["rt_subframes"]))]
if start_renderer == "PathTracing":
    SWEEP += [
        ("recipe, one subframe per sample", recipe, int(spec["spp"])),
        ("settings: total 16, per iteration 1", by_settings(int(spec["spp"]), 1), 1),
        ("settings: total 16, per iteration 1, 16 subframes", by_settings(int(spec["spp"]), 1), int(spec["spp"])),
        ("settings: total 16, per iteration 1, denoiser off", by_settings(int(spec["spp"]), 1, denoiser=False), 1),
    ]
SWEEP += [
    ("realtime control", rep.settings.set_render_rtx_realtime, int(spec["rt_subframes"])),
    ("recipe again, after realtime has rendered", recipe, int(spec["rt_subframes"])),
]


report = {"stage": spec["stage"], "stage_path": spec["stage_path"], "environment": environment,
          "camera": {"centre": [round(float(v), 6) for v in center], "radius": round(float(radius), 6),
                     "eye": [round(float(v), 6) for v in eye], "distance": round(float(distance), 6),
                     "near": round(near, 6), "far": round(far, 3), "az_deg": base_az,
                     "phase_angle_deg": float(spec["phase_angle_deg"])},
          "annotators_unavailable": unavailable,
          "kit_report": kit_report}

# The settings that decide whether a tonemapped buffer exists at all, and the extensions that produce it. A
# black LDR AOV beside a lit HDR one is usually one of these being absent from a derived experience.
report["settings"] = {key: settings.get(key) for key in (
    "/rtx/rendermode", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/spp",
    "/rtx/post/tonemap/op", "/rtx/post/aa/op", "/rtx/post/histogram/enabled",
    "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/post/dlss/execMode",
    "/app/renderer/skipMaterialLoading", "/rtx/hydra/materialSyncLoads",
    "/omni/replicator/captureOnPlay")}
manager = omni.kit.app.get_app().get_extension_manager()
report["extensions"] = {name: bool(manager.is_extension_enabled(name)) for name in (
    "omni.kit.viewport.window", "omni.kit.widget.viewport", "omni.replicator.core",
    "omni.kit.material.library", "omni.hydra.rtx", "omni.rtx.settings.core")}
print(f"settings {json.dumps(report['settings'])}", flush=True)
print(f"extensions {json.dumps(report['extensions'])}", flush=True)

# The timing question is separate from the light question and is asked only when it is asked for. The steady
# series of the render baseline is three frames in test mode and twelve in full, and the two launches of one
# stage disagreed by 50 percent on medians of three while every warmup frame of both sat inside a 25 percent
# band. Either the series is still warming, which is what the bar says, or the steady distribution has a tail
# a three-frame median cannot see. Sixty frames at a tenth of a second each settles it for six seconds of GPU.
TIMING_FRAMES = int(os.environ.get("DIAG_TIMING_FRAMES", "0"))
if TIMING_FRAMES:
    prime = next(apply for label, apply, _ in SWEEP if label.startswith("realtime"))
    prime()
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    recipe()
    az, timing_rows = base_az, []
    for frame in range(TIMING_FRAMES):
        az += float(spec["view_step_deg"])
        place_camera(az)
        started = time.time()
        rep.orchestrator.step(rt_subframes=int(spec["rt_subframes"]), delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        elapsed = time.time() - started
        buffer = np.asarray(annotators["rgb"].get_data())
        timing_rows.append({"frame": frame, "az_deg": round(az, 3), "frame_s": round(elapsed, 5),
                            "brightest": float(buffer[..., :3].max()) if buffer.size else 0.0})
        print(f"timing frame {frame} at {az:.1f} deg: {elapsed:.4f}s", flush=True)
    times = sorted(row["frame_s"] for row in timing_rows)
    report["timing"] = {"frames": timing_rows, "median": times[len(times) // 2], "min": times[0], "max": times[-1]}
    print(f"--- {TIMING_FRAMES} steady frames: median {times[len(times) // 2]:.4f}s, "
          f"range {times[0]:.4f} to {times[-1]:.4f}s ---", flush=True)
    with open(out_path + ".tmp", "w") as handle:
        json.dump(report, handle, indent=2, default=str)
    os.replace(out_path + ".tmp", out_path)
    print(f"aov diagnostic written to {out_path}", flush=True)
    sim.close()
    raise SystemExit(0)

# What the capture's priming loop sees, which is the first thing this product is ever asked to draw. That loop
# stops at the first frame whose brightest pixel is above zero, and in the run it stopped on 3.4e-06 — the star
# dome alone, with none of the scene in it — then handed a product to the path tracer that drew nothing a gate
# would accept. The question is whether that frame is the start of a ramp or the whole of what real time will
# ever give here, so the frames are reported one by one against the run's own floor for a sunlit pixel.
PRIME_FRAMES = int(os.environ.get("DIAG_PRIME_FRAMES", "0"))
if PRIME_FRAMES:
    lit_floor = float(spec["lit_radiance_floor"])
    rep.settings.set_render_rtx_realtime(antialiasing=spec.get("rt_antialiasing", "FXAA"))
    prime_rows = []
    for frame in range(PRIME_FRAMES):
        started = time.time()
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        buffer = np.asarray(annotators["HdrColor"].get_data())
        brightest = float(buffer[..., :3].max()) if buffer.size else 0.0
        lit = float((buffer[..., :3].mean(axis=2) > lit_floor).mean()) if buffer.size else 0.0
        prime_rows.append({"frame": frame, "brightest": brightest, "lit_fraction": round(lit, 6),
                           "step_s": round(time.time() - started, 4),
                           "would_stop_the_runs_priming_loop": brightest > 0.0,
                           "carries_sunlight": brightest >= lit_floor})
        print(f"[priming ramp] real-time frame {frame}: brightest {brightest:.6g}, lit fraction {lit:.4f} "
              f"against a {lit_floor:.3g} floor, {time.time() - started:.3f}s", flush=True)
    report["priming_ramp"] = {"lit_radiance_floor": lit_floor, "frames": prime_rows}

report["sweep"] = [render(label, apply, subframes) for label, apply, subframes in SWEEP]

# Whether the priming is a property of the process or of the render product decides the whole shape of the
# fix. The probe destroys its product and creates a new one between the readiness gate, the launch frame and
# the steady series, precisely so no regime inherits another's accumulation. If a fresh product path-traces
# black until it too has been stepped in real time, then priming has to happen after every recreation, and a
# primed product cannot then be used for the cold launch number without saying so.
for annotator in annotators.values():
    annotator.detach()
product.destroy()
product, annotators, unavailable = make_products()
print("render product recreated; the process has already path-traced light through the one before it", flush=True)
report["after_recreation"] = [render("recipe on a freshly created product", recipe, int(spec["rt_subframes"]))]

# One line per configuration, which is the whole answer to why a lit scene came back black.
print("--- which configurations put light in the frame ---", flush=True)
for entry in report["sweep"] + report["after_recreation"]:
    hdr = next((a for f in entry["frames"] for a in f["annotators"] if a["annotator"] == "HdrColor"), {})
    brightest = max((a.get("max") or 0.0) for f in entry["frames"] for a in f["annotators"] if a["annotator"] == "HdrColor")
    print(f"  {entry['label']:<48} rendermode {entry['readback']['/rtx/rendermode']:<18} "
          f"total {entry['readback']['/rtx/pathtracing/totalSpp']} per iteration {entry['readback']['/rtx/pathtracing/spp']} "
          f"-> brightest scene-linear {brightest:.6g}", flush=True)

# The scene-linear frame of the last configuration that carried light, kept as the proof it did.
if "HdrColor" in annotators:
    np.save(f"{out_path}.hdr.npy", np.asarray(annotators["HdrColor"].get_data()))

with open(out_path + ".tmp", "w") as handle:
    json.dump(report, handle, indent=2, default=str)
os.replace(out_path + ".tmp", out_path)
print(f"aov diagnostic written to {out_path}", flush=True)
sim.close()
