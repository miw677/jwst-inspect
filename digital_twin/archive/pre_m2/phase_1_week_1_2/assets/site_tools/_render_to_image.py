# Helper for `jwst-gui render`: open a USD stage headless, add a sun + star dome
# if it has no lights, path-trace one frame from a framed camera, write a PNG.
# Runs inside the Isaac Sim container. Inputs from env (set by jwst-gui).
#
# Two paths live here. A stage that a study has published a render specification for is rendered by that
# study's own probe, from its own hash-pinned Kit experience, lighting, camera and exposure solve, so the
# picture a member gets is the picture the study measured. Every other stage gets the quick-look below, which
# frames a bounding box under a nominal sun: useful for seeing what is in a file, and calibrated against
# nothing. The two are never the same renderer, so this file never lets them be mistaken for each other.
import json
import os
import sys

GOVERNED_INDEX = os.environ.get("DT_P1_RENDER_INDEX", "/data/shared/project/etc/dt_p1_render_spec.json")


def governed_pointer():
    """The published render specification governing this stage, or None when the stage has none.

    DT_P1_RENDER_SPEC names one explicitly and is what a study's own run sets. Otherwise the site index is
    consulted and applies only to the stages it actually governs, so an unrelated stage keeps the quick-look
    it has always had rather than being rendered under someone else's calibration.
    """
    if os.environ.get("RENDER_QUICKLOOK") == "1":
        return None
    explicit = os.environ.get("DT_P1_RENDER_SPEC")
    if explicit:
        with open(explicit) as handle:
            return json.load(handle)
    if not os.path.exists(GOVERNED_INDEX):
        return None
    with open(GOVERNED_INDEX) as handle:
        pointer = json.load(handle)
    stage = os.path.realpath(os.environ["RENDER_STAGE"])
    return pointer if stage in {os.path.realpath(p) for p in pointer["stages"]} else None


_pointer = governed_pointer()
if _pointer is not None:
    with open(_pointer["spec"]) as _handle:
        _spec = json.load(_handle)
    _out = os.environ["RENDER_OUT"]
    _spec.update({"stage_path": os.environ["RENDER_STAGE"], "out_png": _out,
                  "repeat_png": _out + ".repeat.png", "record_path": _out + ".record.json"})
    _spec_path = _out + ".spec.json"
    with open(_spec_path, "w") as _handle:
        json.dump(_spec, _handle, indent=2)
    os.environ["LATENCY_SPEC"] = _spec_path
    os.environ["DT_P1_KIT_CONTRACT"] = _pointer["kit_contract"]
    print(f"governed render: run {_pointer['run_id']}, experience contract {_pointer['kit_contract']}, "
          f"renderer {_pointer['script']}, specification written to {_spec_path}", flush=True)
    # The study's probe replaces this process, so what runs from here is its bytes rather than a second
    # implementation of them, and its exit code is this command's exit code.
    os.execv(sys.executable, [sys.executable, _pointer["script"]])

print(f"quick-look render: {os.environ['RENDER_STAGE']} is governed by no published render specification, so "
      "this frame is a nominal-sun bounding-box view for seeing what is in a file. It is calibrated against "
      "nothing and no measurement should be taken from it.", flush=True)

from isaacsim import SimulationApp

# explicit app dims: on 6.0.1 a dimensionless headless app yields black
# render products (verified on this box 2026-07-07)
_w = int(os.environ.get("RENDER_W", "1920"))
_h = int(os.environ.get("RENDER_H", "1080"))
sim = SimulationApp({"headless": True, "width": _w, "height": _h})

import carb
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdLux

stage_path = os.environ["RENDER_STAGE"]
out_path = os.environ["RENDER_OUT"]
width = int(os.environ.get("RENDER_W", "1920"))
height = int(os.environ.get("RENDER_H", "1080"))
spp = int(os.environ.get("RENDER_SPP", "128"))
star = os.environ.get("RENDER_STARMAP", "/data/shared/raw/env_lighting/starmaps/starmap_2020_8k.exr")

ctx = omni.usd.get_context()
assert ctx.open_stage(stage_path), f"could not open {stage_path}"
stage = ctx.get_stage()
s = carb.settings.get_settings()
s.set("/rtx/rendermode", "PathTracing")
s.set("/rtx/pathtracing/spp", spp)
s.set("/rtx/pathtracing/totalSpp", spp)

# Bounds for framing; add lighting only if the stage carries none.
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
center = Gf.Vec3d(box.GetMidpoint())
diag = max(Gf.Vec3d(box.GetSize()).GetLength(), 1e-3)

# Always add a view sun + star dome unless disabled: path tracing weights
# authored stage lights very differently from the realtime renderer, and the
# NASA conversions carry only token lights (validated intensities for 6.0 PT).
if os.environ.get("RENDER_ADD_LIGHTS", "1") == "1":
    sun = UsdLux.DistantLight.Define(stage, "/World/_ViewSun")
    sun.CreateIntensityAttr(float(os.environ.get("RENDER_SUN", "1200")))
    sun.CreateAngleAttr(0.53)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45, 25, 0))
    # Dome lights (textured or not) black out path tracing on Isaac Sim 6.0.1
    # (verified on this box 2026-07-07): default is sun-only, dome opt-in for
    # realtime captures via RENDER_DOME > 0.
    dome_i = float(os.environ.get("RENDER_DOME", "0"))
    if dome_i > 0:
        dome = UsdLux.DomeLight.Define(stage, "/World/_ViewFill")
        dome.CreateIntensityAttr(dome_i)
        if os.environ.get("RENDER_DOME_TEXTURE", "0") == "1" and os.path.exists(star):
            dome.CreateTextureFileAttr(star)
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    print(f"added a view sun (dome intensity {dome_i}; RENDER_ADD_LIGHTS=0 keeps stage lights only)", flush=True)

up = UsdGeom.GetStageUpAxis(stage)
upv = Gf.Vec3d(0, 0, 1) if up == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
off = (Gf.Vec3d(0.7, -0.9, 0.5) if up == UsdGeom.Tokens.z else Gf.Vec3d(0.7, 0.5, 0.9)).GetNormalized()
# RENDER_ZOOM scales the camera standoff in bbox diagonals; 1.1 keeps the historical quick-look framing, larger values pull back for edge-clean validation renders.
zoom = float(os.environ.get("RENDER_ZOOM", "1.1"))
eye = center + off * diag * zoom
cam = UsdGeom.Camera.Define(stage, "/World/_ViewCam")
cam.CreateClippingRangeAttr(Gf.Vec2f(max(diag * 1e-4, 0.01), float(diag * 20)))
UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(eye, center, upv).GetInverse())

for _ in range(120):
    sim.update()

# Capture through the rgb annotator (the validated 6.0 path), accumulate the
# path-traced frame across subframes and steps, flatten alpha onto black
# (space background), verify content, save.
import numpy as _np
from PIL import Image

rp = rep.create.render_product("/World/_ViewCam", (width, height))
annot = rep.AnnotatorRegistry.get_annotator("rgb")
annot.attach([rp])
# 6.0.1 PT quirk (verified on this box 2026-07-07): the first accumulation on
# a fresh render product stays black until a scene edit invalidates it. Do a
# throwaway step, nudge a light attribute to dirty the scene, then capture.
steps = int(os.environ.get("RENDER_STEPS", "2"))
between = int(os.environ.get("RENDER_UPDATES_BETWEEN", "30"))
rep.orchestrator.step(rt_subframes=int(os.environ.get("RENDER_WARM_SUBFRAMES", "4")))
for lp in stage.Traverse():
    a = lp.GetAttribute("inputs:intensity")
    if "Light" in lp.GetTypeName() and a and a.Get():
        a.Set(float(a.Get()) * 1.0000001)
for _ in range(between):
    sim.update()
print("scene dirtied after warm step, capturing", flush=True)
for i in range(steps):
    rep.orchestrator.step(rt_subframes=spp)
    for _ in range(between):
        sim.update()
    print(f"render step {i+1}/{steps} done", flush=True)
arr = _np.asarray(annot.get_data())
print(f"capture shape={arr.shape} mean={float(arr.mean()):.2f}", flush=True)
if arr.shape[-1] == 4:
    alpha = arr[..., 3:4].astype(_np.float32) / 255.0
    rgb = (arr[..., :3].astype(_np.float32) * alpha).astype(_np.uint8)
else:
    rgb = arr[..., :3]
if rgb.size == 0:
    raise SystemExit(f"ERROR: render product returned no pixels (shape {arr.shape}); renderer startup race or cold shader cache, retry the render")
mean = float(rgb.mean())
min_mean = float(os.environ.get("RENDER_MIN_MEAN", "2"))
if mean < min_mean:
    raise SystemExit(f"ERROR: render came out empty (mean {mean:.2f} < {min_mean}); check lights/camera")
Image.fromarray(rgb).save(out_path)
print(f"wrote {out_path} (mean {mean:.2f})", flush=True)
sim.close()
