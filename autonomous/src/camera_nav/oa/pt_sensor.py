"""RTX PathTracing nav sensor (the original "PT" arm), shared by tools/render_route_pt.py and oa.loop.

Stage (as the recorded PT1622 / PT422 missions, see tools/render_route_pt.py docstring):
  * physical scene  : /root/o2/assets/mission_scene_flat.usdc (sha f92887d5...)
  * NAV appearance  : every Material subtree of /root/o2/scene/space_supported.usdc (sha b787d9f6...)
                      overlaid in an owned on-disk layer "Preview-NAV-appearance098.usda" with explicit
                      connection lists; original Inspector floodlights muted (inactive).
  * camera          : /World/Inspector/WideNavigationCamera 1232x1028, fx=fy=1066.9432974624285
  * profile         : PT128 (PersistentSensor settings), encoding shared_reinhard_srgb_v1 (HdrColor)
  * optional        : oa-v3 floods (4 SphereLights /World/Inspector/OAFlood{k} at the original
                      floodlight body poses, oa/lights.py), optional camera headlight.
Render only: the Isaac timeline is never played and never advanced (orchestrator.step delta_time=0);
the body pose is written to /World/Inspector (translate + orient) by the caller's clock.

Usage:
    app = start_app()                       # before other heavy imports
    s = PTNavSensor(app, work_dir, floods=1e8)
    s.prime(body_state)                     # handles the black-until-camera-moves warm-up
    rgb = s.capture_at(body_state)          # uint8 (1028, 1232, 3)
"""
import os
import time
from pathlib import Path

import numpy as np

O2 = Path("/root/o2")
PHYSICAL_SCENE = O2 / "assets/mission_scene_flat.usdc"
APPEARANCE_SCENE = O2 / "scene/space_supported.usdc"
CAMERA_PATH = "/World/Inspector/WideNavigationCamera"
W, H = 1232, 1028
FOCAL, HAP, VAP = 0.07361908752490756, 0.085008, 0.07093200000000001   # mission200-optics.json
MOUNT = (-0.31199999153614044, 0.274499995470047, 0.02499999984866008)
FLOODLIGHTS = [f"/World/Inspector/{s}ArmPivot/Arm/Floodlights/{b}/Pan/Tilt/Light"
               for s in ("Left", "Right") for b in ("Top", "Bottom")]


def start_app():
    from isaacsim import SimulationApp
    return SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'multi_gpu': False})


def pt_settings(profile):
    assert profile in ("PT128", "PT256", "PT512", "PT2048")
    total = int(profile[2:]); spp = min(128, total)
    return {'/rtx/rendermode': 'PathTracing', '/renderer/multiGpu/enabled': False,
            '/rtx/pathtracing/spp': spp, '/rtx/pathtracing/totalSpp': total,
            '/rtx/pathtracing/maxBounces': 8, '/rtx/pathtracing/maxSpecularAndTransmissionBounces': 8,
            '/rtx/pathtracing/optixDenoiser/enabled': True, '/rtx/pathtracing/optixDenoiser/blendFactor': 0.0,
            '/rtx/pathtracing/optixDenoiser/temporalMode/enabled': False,
            '/rtx/pathtracing/adaptiveSampling/enabled': False, '/rtx/pathtracing/cached/enabled': False,
            '/rtx/pathtracing/lightcache/cached/enabled': False, '/rtx/pathtracing/fireflyFilter/enabled': False,
            '/rtx/resetPtAccumOnAnimTimeChange': False, '/rtx/post/aa/op': 3, '/rtx/post/dlss/execMode': 0,
            '/rtx/post/tonemap/op': 1, '/rtx/post/tonemap/enableSrgbToGamma': False,
            '/rtx/post/tonemap/filmIso': 100., '/rtx/post/tonemap/fNumber': 5., '/rtx/post/tonemap/cameraShutter': 50.,
            '/rtx/post/tonemap/exposureTime': .02, '/rtx/post/tonemap/responsivity': 1.1026709079742432,
            '/rtx/post/tonemap/whiteScale': 1., '/rtx/post/tonemap/dither': 0., '/rtx/post/histogram/enabled': False,
            '/rtx/post/tonemap/ocio/enabled': False, '/rtx/post/colorcorr/enabled': False,
            '/rtx/post/colorgrad/enabled': False, '/rtx/post/bloom/enabled': False, '/rtx/post/dof/enabled': False}


def shared_reinhard_srgb(hdr):
    x = np.maximum(hdr[..., :3], 0); x = x / (1 + x)
    x = np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - .055)
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def build_appearance_layer(Sdf, Usd, UsdShade):
    """Overlay every Material subtree of space_supported.usdc (same paths) in an owned layer."""
    src_stage = Usd.Stage.Open(str(APPEARANCE_SCENE))
    src_layer = src_stage.GetRootLayer(); base = APPEARANCE_SCENE.parent
    layer = Sdf.Layer.CreateAnonymous("Preview-NAV-appearance098.usda")
    mats = [p.GetPath() for p in src_stage.Traverse() if p.IsA(UsdShade.Material)]
    for path in mats:
        assert src_layer.GetPrimAtPath(path), path
        Sdf.CreatePrimInLayer(layer, path.GetParentPath())
        assert Sdf.CopySpec(src_layer, path, layer, path), path
    fixed = []
    def absolutize(v):
        if isinstance(v, Sdf.AssetPath) and v.path.startswith(("./", "../")):
            fixed.append(v.path); return Sdf.AssetPath(os.path.normpath(str(base / v.path)))
        return v
    def visit(p):
        spec = layer.GetPropertyAtPath(p) if p.IsPropertyPath() else None
        if isinstance(spec, Sdf.AttributeSpec) and spec.default is not None:
            d = spec.default
            if isinstance(d, Sdf.AssetPath): spec.default = absolutize(d)
            elif spec.typeName == Sdf.ValueTypeNames.AssetArray:
                spec.default = Sdf.AssetPathArray([absolutize(x) for x in d])
    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    # Make every connection list explicit (an explicit empty list blocks the weaker
    # physical-scene MDL connection, e.g. outputs:mdl:surface -> MdlSurface), so the
    # composed materials equal the Preview (space_supported) materials exactly.
    explicit = 0
    for path in mats:
        for prim in Usd.PrimRange(src_stage.GetPrimAtPath(path)):
            for attr in prim.GetAttributes():
                spec = layer.GetAttributeAtPath(attr.GetPath())
                if spec is None: continue
                conns = list(attr.GetConnections())
                spec.connectionPathList.ClearEditsAndMakeExplicit()
                spec.connectionPathList.explicitItems = conns
                explicit += 1
    for lp in FLOODLIGHTS:   # original floodlights: muted, as in the original PT arm
        Sdf.CreatePrimInLayer(layer, lp).active = False
    missing = [f for f in set(fixed) if not (base / f).resolve().exists()]
    return layer, {"materials": len(mats), "asset_paths_absolutized": len(fixed), "explicit_connection_lists": explicit, "missing_assets": missing}


class PTNavSensor:
    def __init__(self, app, work_dir, profile="PT128", floods=0.0, flood_cone=35.0,
                 headlight=0.0, headlight_radius=0.05, log=print):
        import carb, omni.usd, omni.timeline, omni.replicator.core as rep
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
        t_start = time.time()
        self.app, self.rep, self.log = app, rep, log
        self.Gf = Gf
        self.timeline = omni.timeline.get_timeline_interface()
        work = Path(work_dir).resolve(); work.mkdir(parents=True, exist_ok=True)
        # Compose: wrapper stage sublayering the owned appearance layer (strongest) + physical scene.
        wrapper = work / "render-session.usda"
        st = Usd.Stage.CreateNew(str(wrapper))
        anon, aproof = build_appearance_layer(Sdf, Usd, UsdShade)
        appearance_path = work / "Preview-NAV-appearance098.usda"   # on disk: Kit open_stage drops anon content
        anon.Export(str(appearance_path)); aproof["layer_file"] = str(appearance_path)
        st.GetRootLayer().subLayerPaths.append(str(appearance_path))
        st.GetRootLayer().subLayerPaths.append(str(PHYSICAL_SCENE))
        UsdGeom.SetStageMetersPerUnit(st, 1.); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        st.SetDefaultPrim(st.GetPrimAtPath('/World')); st.GetRootLayer().Save()
        ctx = omni.usd.get_context(); ctx.open_stage(str(wrapper)); app.update()
        stage = self.stage = ctx.get_stage()
        used = {str(Path(l.realPath).resolve()) for l in stage.GetUsedLayers() if l.realPath}
        assert str(PHYSICAL_SCENE.resolve()) in used, "physical scene not composed"
        assert str(appearance_path) in used, "appearance layer not composed"
        # Verify composed material outputs equal the Preview source.
        src = Usd.Stage.Open(str(APPEARANCE_SCENE)); bad = []
        for sp in src.Traverse():
            if sp.IsA(UsdShade.Material):
                for an in ("outputs:surface", "outputs:mdl:surface"):
                    sa, da = sp.GetAttribute(an), stage.GetPrimAtPath(sp.GetPath()).GetAttribute(an)
                    if [str(x) for x in (sa.GetConnections() if sa else [])] != [str(x) for x in (da.GetConnections() if da else [])]:
                        bad.append(f"{sp.GetPath()}.{an} src={sa.GetConnections() if sa else None} dst={da.GetConnections() if da else None}")
        assert not bad, bad[:5]
        aproof["composed_material_outputs_match_preview_source"] = True
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.SetStartTimeCode(0); stage.SetEndTimeCode(100000); stage.SetTimeCodesPerSecond(60)
        body = stage.GetPrimAtPath('/World/Inspector')
        xf = UsdGeom.Xformable(body); xf.ClearXformOpOrder()
        self.op_t = xf.AddTranslateOp(); self.op_q = xf.AddOrientOp()
        # Wide nav camera: same local transform as the science camera mount (row-vector USD matrix).
        cam = UsdGeom.Camera.Define(stage, CAMERA_PATH)
        m = Gf.Matrix4d(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, MOUNT[0], MOUNT[1], MOUNT[2], 1)
        UsdGeom.Xformable(cam).MakeMatrixXform().Set(m)
        cam.CreateFocalLengthAttr(FOCAL); cam.CreateHorizontalApertureAttr(HAP); cam.CreateVerticalApertureAttr(VAP)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 1000000.))
        if floods > 0:
            # The original floodlight prims are instance proxies (edits ignored), so define
            # four equivalent lights under the body at the same body-frame poses (oa/lights.py),
            # emitting along body +y (the nav camera boresight). Originals stay muted.
            from oa.lights import flood_geometry
            for k, (pos_b, dir_b) in enumerate(flood_geometry()):
                assert abs(dir_b[1] - 1.0) < 1e-6, dir_b
                fl = UsdLux.SphereLight.Define(stage, f"/World/Inspector/OAFlood{k}")
                fl.CreateRadiusAttr(0.1188); fl.CreateIntensityAttr(floods)
                fl.CreateEnableColorTemperatureAttr(False)   # white, same as the FAST model
                fl.CreateNormalizeAttr(True)
                sh = UsdLux.ShapingAPI.Apply(fl.GetPrim())
                sh.CreateShapingConeAngleAttr(flood_cone); sh.CreateShapingConeSoftnessAttr(0.3)
                x = UsdGeom.Xformable(fl)
                x.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos_b])); x.AddRotateXOp().Set(90.0)
        if headlight > 0:
            hl = UsdLux.SphereLight.Define(stage, CAMERA_PATH + "/Headlight")
            hl.CreateRadiusAttr(headlight_radius); hl.CreateIntensityAttr(headlight)
            UsdGeom.Xformable(hl).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))  # just in front of the lens
        for _ in range(10): app.update()
        while True:   # wait for asset/MDL loading
            msg, files_loaded, total = ctx.get_stage_loading_status()
            if total == 0 or files_loaded >= total: break
            app.update()
        # Sensor (PersistentSensor, flight configuration: gate off, spp-toggle reset, HdrColor encoding).
        self.settings = settings = carb.settings.get_settings()
        self.product = rep.create.render_product(CAMERA_PATH, (W, H))
        self.hdr_ann = rep.AnnotatorRegistry.get_annotator('HdrColor'); self.hdr_ann.attach([self.product])
        rep.orchestrator.set_capture_on_play(False)
        self.expected = expected = pt_settings(profile)
        for k, v in expected.items(): settings.set(k, v)
        # Warm-up: the first frames after stage open produce no annotator data while RTX
        # compiles shaders / loads textures; some extensions also reset /rtx settings then.
        tw0 = time.time(); k = 0
        while True:
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            k += 1
            if np.asarray(self.hdr_ann.get_data()).size > 0: break
            if k % 20 == 0: log(f"warm-up: {k} steps, {time.time() - tw0:.0f}s, no annotator data yet")
            assert time.time() - tw0 < 1200, "renderer never produced data"
        log(f"warm-up: first annotator data after {k} steps / {time.time() - tw0:.1f}s")
        changed = {kk: settings.get(kk) for kk in expected if settings.get(kk) != expected[kk]}
        if changed: log(f"re-applying settings changed during warm-up: {changed}")
        for kk, v in expected.items(): settings.set(kk, v)
        self.steps = int(np.ceil(expected['/rtx/pathtracing/totalSpp'] / expected['/rtx/pathtracing/spp'])) + 2
        self.step_s = []; self.count = 0
        self.timeline_t0 = self.timeline.get_current_time()
        self.meta = {"profile": profile, "encoding": "shared_reinhard_srgb_v1",
                     "physical_scene": str(PHYSICAL_SCENE), "appearance_source": str(APPEARANCE_SCENE),
                     "appearance_layer": aproof, "camera": CAMERA_PATH, "steps_per_capture": self.steps,
                     "floods": floods, "flood_cone": flood_cone, "headlight": headlight, "settings": expected,
                     "setup_s": time.time() - t_start}

    def check(self):
        actual = {k: self.settings.get(k) for k in self.expected}
        assert actual == self.expected, {k: (self.expected[k], actual[k]) for k in self.expected if actual[k] != self.expected[k]}

    def set_pose(self, b):
        Gf = self.Gf
        self.op_t.Set(Gf.Vec3d(*b["actual_position_m"]))
        q = b["actual_quaternion_wxyz"]; self.op_q.Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))

    def capture(self):
        self.check()
        s = self.settings; spp = self.expected['/rtx/pathtracing/spp']
        s.set('/rtx/pathtracing/spp', 1); s.set('/rtx/pathtracing/spp', spp)
        self.step_s.clear()
        for _ in range(self.steps):
            ts = time.time()
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            self.step_s.append(round(time.time() - ts, 4))
        hdr = np.array(self.hdr_ann.get_data(), dtype=np.float32, copy=True)
        assert hdr.ndim == 3 and hdr.shape[:2] == (H, W), hdr.shape
        self.check()
        assert np.isfinite(hdr).all()
        assert self.timeline.get_current_time() == self.timeline_t0, "render advanced the Isaac timeline"
        self.count += 1; self.last_hdr = hdr          # kept for the renderer check (tools/qualify_pt.py)
        return shared_reinhard_srgb(hdr)

    def capture_at(self, body_state):
        self.set_pose(body_state)
        return self.capture()

    def prime(self, p0, min_n=4, timeout=120.):
        """Captures stay black until the camera pose has changed after the first render (the recorded
        PT arm shows the same: its two priming captures and frame 0 are all zero). Alternate p0 with a
        0.5 m offset copy until captures at p0 are non-black and stable. Leaves the pose at p0."""
        shifted = dict(p0, actual_position_m=[p0["actual_position_m"][0] + 0.5] + list(p0["actual_position_m"][1:]))
        prev, stable, tp = None, 0, time.time()
        for i in range(10000):
            self.set_pose(shifted); self.capture()
            self.set_pose(p0); img = self.capture(); mean = float(img.mean())
            stable = stable + 1 if (prev is not None and mean > 0 and abs(mean - prev) < 0.05) else 0
            self.log(f"prime {i}: mean={mean:.3f} ({time.time() - tp:.0f}s)")
            prev = mean
            if i + 1 >= min_n and stable >= 2: break
            if time.time() - tp > timeout:
                self.log("WARNING: priming timed out (first pose may see no target)"); break
        self.meta["prime_s"] = time.time() - tp; self.meta["prime_mean"] = prev
        return prev
