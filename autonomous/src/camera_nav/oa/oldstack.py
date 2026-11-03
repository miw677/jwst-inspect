"""Path setup and thin adapters around the UNCHANGED iteration-2 code in /root/o2.

Nothing here re-implements controller, PPO, actor, ledger, readiness or scoring math;
it only wires them together without the ROOT admission/pin wrappers.
"""
import hashlib, io, json, sys
from pathlib import Path
import numpy as np

O2 = Path('/root/o2')
CAMPAIGN = O2/'runtime/native63-working-v1/campaign'
WARP = '/isaac-sim/extscache/omni.warp.core-1.16.0+lx64'
ATLAS_DIR = O2/'resources/live-nav-mission200-assets-v1/atlas'
CATALOG = O2/'evaluation/evidence/atlas-v1/sample-catalog.json'
CHECKPOINT = O2/'flights/source-capsules/navigation-n10-original009-bounded-ppo-classic-dev000-001-D114-v1/portable/capsule/code/campaign/runtime/checkpoint.pt'
UNET_ROOT = O2/'resources/live-nav-mission200-assets-v1/capsule/work/ppo-unet-integration-20h'
SCIENCE_K = dict(width=2464, height=2056, fx=4637.68115942029, fy=4637.68115942029, cx=1232.0, cy=1028.0)
NAV_K = dict(width=1232, height=1028, fx=1066.9432974624285, fy=1066.9432974624285, cx=616.0, cy=514.0)
MOUNT_B = (-0.31199999153614044, 0.274499995470047, 0.02499999984866008)
R_B_C = ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.))
# truth1462 public/SCI-contract.json (field values only used for ledger identity checks)
SCIENCE_CONTRACT = {"adapted_model_sha256": "5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee",
    "backend_source": {"path": "resources/live-nav-mission200-source-v6/science_service.py", "sha256": "842244e52011d31d518dad5638743898db42caf6b4428923026a42f5e9718fdc"},
    "height": 2056, "schema": "mission200-SCI-commit-contract-v1",
    "semantic_adapter_sha256": "adee8d63a0356ce61a710111583b7571fcd27d934f3d1d6ab7fb17ee40af7ec6",
    "used_id_contract_sha256": "6fd0b3594c50f8b2b55fff536086e8def9494a694ed1ac79520605cf5acaa856", "width": 2464}
FULL_READINESS = dict(position_m=.35, speed_mps=.01, pointing_rad=.03, angular_speed_radps=.01, sigma_multiplier=3.)


def setup_paths():
    for p in [str(O2/'native-raster-deps'), str(O2), str(CAMPAIGN/'task'), str(CAMPAIGN), str(CAMPAIGN/'native'),
              str(O2/'runtime/native63-working-v1/source'), WARP]:
        if p not in sys.path: sys.path.insert(0, p)
    # keep /root/o2 ahead of the task dir so 'navigation', 'evaluation' resolve to o2 packages
    sys.path.remove(str(O2)); sys.path.insert(0, str(O2))


def sha_bytes(raw): return hashlib.sha256(raw).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())


def load_policy_producer(device='cpu'):
    """Original load_policy + original distribution expression; no admission wrapper."""
    import torch
    from image_policy import load_policy
    from navigation.full_frozen_ppo_producer_v1 import _original_distribution_bytes
    from navigation.full_ppo_public_adapter_v1 import CHECKPOINT_SHA
    raw = CHECKPOINT.read_bytes()
    if sha_bytes(raw) != CHECKPOINT_SHA: raise ValueError('checkpoint sha mismatch')
    model = load_policy(io.BytesIO(raw), device=device)
    if model.training or model.n_views != 192 or model.global_dim+192*model.view_dim != 6006: raise ValueError('bad policy ABI')
    state = dict(forwards=0)
    def producer(observation_f32_LE, *, control_tick=None, nav_identity=None):
        probs = _original_distribution_bytes(model, observation_f32_LE, torch=torch, np=np, device=device)
        state['forwards'] += 1
        return dict(probabilities_f32_LE=probs, forward_receipt_sha256=sha_bytes(observation_f32_LE+probs))
    producer.state = state
    return producer


class TargetGeometry:
    """Old CudaTargetGeometry (warp BVH over all target USD meshes, inspector excluded)."""
    def __init__(self, scene=O2/'scene/space_supported.usdc'):
        import torch
        from pxr import Usd
        from cuda_geometry import CudaTargetGeometry
        self.torch = torch
        self.g = CudaTargetGeometry(Usd.Stage.Open(str(scene)))
    def rays(self, origins, directions):
        t = self.torch
        d, f, _ = self.g.rays(t.as_tensor(np.array(origins), device='cuda', dtype=t.float32),
                              t.as_tensor(np.array(directions), device='cuda', dtype=t.float32))
        return d.cpu().numpy(), f.cpu().numpy()


class FastCamera:
    """Iteration-2 FAST classic raster (CachedRaster + frozen reinhard encoding), as PersistentRasterSensor."""
    def __init__(self):
        import os
        from render.cached_raster import CachedRaster
        cwd = os.getcwd(); os.chdir(O2/'scene')   # relative texture paths
        try: self.r = CachedRaster(O2/'scene/space_supported.usdc', O2/'render/vendor/published_nvdiffrast_capture.py')
        finally: os.chdir(cwd)
    def capture(self, body_state, K):
        from render.cached_raster import rotation, reinhard
        from render.sensor_service import FROZEN_RASTER_UNIT_SCALE, MOUNT_CENTER, R_BODY_CAMERA
        R = rotation(body_state['actual_quaternion_wxyz'])
        row = {'body_state': body_state, 'camera_position_m': (np.asarray(body_state['actual_position_m'])+R@MOUNT_CENTER).tolist(),
               'camera_to_world_rotation': (R@R_BODY_CAMERA).tolist(), 'intrinsics': dict(K)}
        _, res, _ = self.r.capture(row, K['width'], K['height'], physical_camera={'focal_length_mm': 16.0})
        return reinhard(res['HdrColor'], FROZEN_RASTER_UNIT_SCALE)


def load_unet():
    """Original pinned FP32 U-Net RGB adapter + semantic gate module (actor.unet / actor.semantic)."""
    import importlib.util, torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m); return m
    rgb = load(UNET_ROOT/'perception/rgb_adapter.py', 'oa_pinned_rgb_adapter')
    sem = load(UNET_ROOT/'ppo/semantic-adapter/semantic_adapter.py', 'oa_pinned_semantic_adapter')
    return rgb.FrozenRGBAdapter('adapted', 'cuda'), sem


class SciCamera(FastCamera):
    """FAST raster for SCI frames. profile='sun' = iteration-2 FAST scene as-is;
    profile='fixed2k' = oa.sci_fixed2k approximation of the truth runs' SCI lighting; gain scales radiance."""
    def __init__(self, profile='fixed2k', gain=1.0, dome=None):
        import os
        from render.cached_raster import CachedRaster
        self.profile = profile; self.gain = float(gain)
        if profile == 'sun':
            super().__init__(); return
        from oa import sci_fixed2k as F
        scene, mod = F.prepare()
        cwd = os.getcwd(); os.chdir(O2/'scene')
        try: self.r = CachedRaster(scene, mod)
        finally: os.chdir(cwd)
        self.r.renderer.dome_radiance = F.DOME if dome is None else float(dome)
    def capture(self, body_state, K):
        from render.cached_raster import rotation, reinhard
        from render.sensor_service import FROZEN_RASTER_UNIT_SCALE, MOUNT_CENTER, R_BODY_CAMERA
        R = rotation(body_state['actual_quaternion_wxyz'])
        row = {'body_state': body_state, 'camera_position_m': (np.asarray(body_state['actual_position_m'])+R@MOUNT_CENTER).tolist(),
               'camera_to_world_rotation': (R@R_BODY_CAMERA).tolist(), 'intrinsics': dict(K)}
        _, res, _ = self.r.capture(row, K['width'], K['height'], physical_camera={'focal_length_mm': 16.0})
        return reinhard(res['HdrColor'], FROZEN_RASTER_UNIT_SCALE*self.gain)


class NavFrameCamera(FastCamera):
    """1232x1028 FAST nav frames, same CachedRaster/encoding as tools/render_route.py.
    floods > 0: renderer built from tools/make_headlight_renderer.py's patched module and the four
    Inspector floodlights (oa/lights.py) placed at the TRUE body pose each frame (they are physical lights)."""
    def __init__(self, floods=0.0, cone_deg=35.0):
        self.floods = float(floods); self.cone = float(cone_deg)
        if self.floods <= 0:
            super().__init__(); return
        import os, sys as _s
        from render.cached_raster import CachedRaster
        _s.path.insert(0, '/root/v3/tools')
        from make_headlight_renderer import main as make_patched
        from oa.lights import flood_geometry
        dst = Path('/root/v3/data/nav-floods'); dst.mkdir(parents=True, exist_ok=True)
        mod = dst/'nvdiffrast_capture_floods.py'
        make_patched(O2/'render/vendor/published_nvdiffrast_capture.py', mod)
        self.geom = flood_geometry(O2)
        cwd = os.getcwd(); os.chdir(O2/'scene')
        try: self.r = CachedRaster(O2/'scene/space_supported.usdc', mod)
        finally: os.chdir(cwd)
    def capture(self, body_state, K):
        if self.floods > 0:
            from render.cached_raster import rotation
            from oa.lights import world_floods
            self.r.renderer.floods = world_floods(self.geom, body_state['actual_position_m'],
                                                  rotation(body_state['actual_quaternion_wxyz']), self.floods, self.cone)
        return super().capture(body_state, K)


class SharedRaster:
    """ONE CachedRaster (~5 GB of scene buffers) serving both products, to fit next to other GPU jobs.
    Module = unchanged renderer + tools/make_headlight_renderer.py floods patch + oa.sci_fixed2k dome patch;
    scene = oa.sci_fixed2k usda (FAST scene + Key/Opposing lights).
      nav(): lights = scene Sun only, no dome, optional floods  -> same as iteration-2 FAST nav frames
      sci(): all lights + dome (fixed2k approximation), no floods, radiance gain
    Shadow maps are rebuilt from renderer.lights on every CachedRaster.capture, so swapping the list is exact."""
    def __init__(self, floods=0.0, cone_deg=35.0, sci_gain=1.0, sci_profile='fixed2k'):
        import os, sys as _s
        from render.cached_raster import CachedRaster
        from oa import sci_fixed2k as F
        _s.path.insert(0, '/root/v3/tools')
        import make_headlight_renderer as MH
        scene, _ = F.prepare()
        src = (O2/'render/vendor/published_nvdiffrast_capture.py').read_text()
        assert src.count(F.ANCHOR) == 1 and MH.ANCHOR == F.ANCHOR
        text = src.replace(F.ANCHOR, MH.PATCH + F.ANCHOR)
        text = text.replace(F.ANCHOR, F.PATCH + F.ANCHOR)
        mod = F.OUT/'nvdiffrast_capture_shared.py'; mod.write_text(text)
        cwd = os.getcwd(); os.chdir(O2/'scene')
        try: self.r = CachedRaster(scene, mod)
        finally: os.chdir(cwd)
        R = self.r.renderer
        self.all_lights = list(R.lights)
        self.sun = [l for l in R.lights if l['prim'] == '/World/Environment/Sun']
        assert len(self.sun) == 1
        self.dome = F.DOME; self.floods = float(floods); self.cone = float(cone_deg)
        self.sci_gain = float(sci_gain); self.sci_profile = sci_profile
        if self.floods > 0:
            from oa.lights import flood_geometry
            self.fgeom = flood_geometry(O2)

    def _render(self, body_state, K, gain):
        from render.cached_raster import rotation, reinhard
        from render.sensor_service import FROZEN_RASTER_UNIT_SCALE, MOUNT_CENTER, R_BODY_CAMERA
        R = rotation(body_state['actual_quaternion_wxyz'])
        row = {'body_state': body_state, 'camera_position_m': (np.asarray(body_state['actual_position_m'])+R@MOUNT_CENTER).tolist(),
               'camera_to_world_rotation': (R@R_BODY_CAMERA).tolist(), 'intrinsics': dict(K)}
        _, res, _ = self.r.capture(row, K['width'], K['height'], physical_camera={'focal_length_mm': 16.0})
        out = reinhard(res['HdrColor'], FROZEN_RASTER_UNIT_SCALE*gain)
        del res
        return out

    def nav(self, body_state, K=None):
        from render.cached_raster import rotation
        R = self.r.renderer
        R.lights = list(self.sun); R.dome_radiance = None; R.floods = None
        if self.floods > 0:
            from oa.lights import world_floods
            R.floods = world_floods(self.fgeom, body_state['actual_position_m'], rotation(body_state['actual_quaternion_wxyz']), self.floods, self.cone)
        return self._render(body_state, K or NAV_K, 1.0)

    def sci(self, body_state, K=None):
        import torch
        R = self.r.renderer; R.floods = None
        if self.sci_profile == 'fixed2k':
            R.lights = list(self.all_lights); R.dome_radiance = self.dome
        else:
            R.lights = list(self.sun); R.dome_radiance = None
        out = self._render(body_state, K or SCIENCE_K, self.sci_gain)
        torch.cuda.empty_cache()
        return out
