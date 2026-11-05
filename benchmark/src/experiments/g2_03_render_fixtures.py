"""Render analytic G2-03 fixtures with the pinned Isaac Sim annotators."""
import hashlib
import json
import os
from pathlib import Path
import time
import math
import threading

import numpy as np
from PIL import Image
from isaacsim import SimulationApp


def knob(name, default):
    return os.environ.get('G2_03_' + name, str(default))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def serial(value):
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


root = Path(os.environ['G2_03_ATTEMPT_ROOT']).resolve()
if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('A Slurm GPU allocation is required')
if not root.is_relative_to(Path('/data/scratch') / os.environ['USER']):
    raise RuntimeError('Fixture output must be in personal scratch')
if (root / 'manifest.json').exists():
    raise RuntimeError('Completed fixture bundle exists; validate and reuse it instead')
root.mkdir(parents=True, exist_ok=True)
width, height = int(knob('WIDTH', 1920)), int(knob('HEIGHT', 1080))
seed = int(knob('SEED', 50))
distance = float(knob('DISTANCE_M', 10))
radius = float(knob('SPHERE_RADIUS_M', 2))
square = float(knob('SQUARE_M', 0.5))
rows, cols = int(knob('BOARD_ROWS', 6)), int(knob('BOARD_COLS', 8))
focal, aperture = float(knob('FOCAL_MM', 24)), float(knob('APERTURE_MM', 36))
near, far = float(knob('NEAR_M', 0.1)), float(knob('FAR_M', 100))
subframes = int(knob('SUBFRAMES', 16))
intensity = float(knob('LIGHT_INTENSITY', 1000))
started = time.monotonic()
print(f'fixture start job={os.environ["SLURM_JOB_ID"]} output={root} resolution={width}x{height} seed={seed}', flush=True)
app = SimulationApp({'headless': True, 'renderer': 'RealTimePathTracing', 'width': width, 'height': height, 'multi_gpu': False})
# Kit modules require the application to be initialized first.
import omni.replicator.core as rep
import omni.replicator.core.functional as functional
import omni.usd
import omni.kit.viewport.utility as viewport_utils
import carb
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

rep.set_global_seed(seed)
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
camera = UsdGeom.Camera.Define(stage, '/World/Camera')
camera.CreateFocalLengthAttr(focal)
camera.CreateHorizontalApertureAttr(aperture)
camera.CreateVerticalApertureAttr(aperture * height / width)
camera.CreateClippingRangeAttr(Gf.Vec2f(near, far))
camera_translation = camera.AddTranslateOp()
light = UsdLux.DistantLight.Define(stage, '/World/Light')
light.CreateIntensityAttr(intensity)
viewport = viewport_utils.get_active_viewport()
if viewport is None:
    raise RuntimeError('No active viewport in the pinned Kit application')
viewport.camera_path = str(camera.GetPath())
viewport.set_texture_resolution((width, height))
product = rep.create.render_product(str(camera.GetPath()), (width, height))
product.hydra_texture.set_updates_enabled(True)
settings = carb.settings.get_settings()
for setting in ('/app/renderer/enabled', '/rtx/rendermode', '/omni/replicator/captureOnPlay'):
    print(f'render setting={setting} value={settings.get(setting)}', flush=True)
annotators = {}
for name in ('rgb', 'distance_to_camera', 'distance_to_image_plane', 'semantic_segmentation', 'bounding_box_2d_tight', 'camera_params'):
    annotators[name] = rep.AnnotatorRegistry.get_annotator(name)
    annotators[name].attach([product])


def material(path, gray):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(gray))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


white = material('/World/White', float(knob('WHITE_ALBEDO', 0.8)))
black = material('/World/Black', float(knob('BLACK_ALBEDO', 0.02)))
plane = UsdGeom.Mesh.Define(stage, '/World/Plane')
half_x, half_y = cols * square / 2, rows * square / 2
plane.CreatePointsAttr([(-half_x, -half_y, -distance), (half_x, -half_y, -distance), (half_x, half_y, -distance), (-half_x, half_y, -distance)])
plane.CreateFaceVertexCountsAttr([4])
plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
plane.CreateSubdivisionSchemeAttr('none')
import torch
segments = int(knob('SPHERE_SEGMENTS', 256))
latitude = torch.linspace(0, math.pi, segments + 1, device='cuda', dtype=torch.float64)
longitude = torch.linspace(0, 2 * math.pi, 2 * segments + 1, device='cuda', dtype=torch.float64)
theta, phi = torch.meshgrid(latitude, longitude, indexing='ij')
vertices = torch.stack((radius * torch.sin(theta) * torch.cos(phi), radius * torch.cos(theta), radius * torch.sin(theta) * torch.sin(phi) - distance), dim=-1).reshape(-1, 3)
rr, cc = torch.meshgrid(torch.arange(segments, device='cuda'), torch.arange(2 * segments, device='cuda'), indexing='ij')
base = rr * (2 * segments + 1) + cc
triangles = torch.stack((base, base + 1, base + 2 * segments + 1, base + 1, base + 2 * segments + 2, base + 2 * segments + 1), dim=-1).reshape(-1, 3)
sphere = UsdGeom.Mesh.Define(stage, '/World/Sphere')
sphere.CreatePointsAttr(vertices.cpu().tolist())
sphere.CreateFaceVertexCountsAttr([3] * triangles.shape[0])
sphere.CreateFaceVertexIndicesAttr(triangles.reshape(-1).cpu().tolist())
sphere.CreateSubdivisionSchemeAttr('none')
sphere.CreateDoubleSidedAttr(True)
del vertices, triangles, theta, phi, rr, cc, base
torch.cuda.empty_cache()
board = UsdGeom.Xform.Define(stage, '/World/Board')
for row in range(rows):
    for col in range(cols):
        tile = UsdGeom.Mesh.Define(stage, f'/World/Board/Tile_{row}_{col}')
        x, y = (col - cols / 2) * square, (row - rows / 2) * square
        tile.CreatePointsAttr([(x, y, -distance), (x + square, y, -distance), (x + square, y + square, -distance), (x, y + square, -distance)])
        tile.CreateFaceVertexCountsAttr([4])
        tile.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        tile.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(tile.GetPrim()).Bind(white if (row + col) % 2 else black)
objects = {'plane': plane.GetPrim(), 'sphere': sphere.GetPrim(), 'checkerboard': board.GetPrim()}
for kind, prim in objects.items():
    functional.modify.semantics(prim, {'class': [kind]}, mode='replace')
configuration = {'width': width, 'height': height, 'seed': seed, 'distance_m': distance, 'sphere_radius_m': radius, 'sphere_segments': segments, 'square_m': square, 'board_rows': rows, 'board_cols': cols, 'focal_mm': focal, 'aperture_mm': aperture, 'near_m': near, 'far_m': far, 'subframes': subframes, 'light_intensity': intensity, 'depth_convention': 'radial_range_m', 'camera_convention': 'USD camera looks along -Z with +Y up; pixel edges origin top left', 'source_kind': 'simulated_physics', 'intended_use': 'analytic fixture labels, not flight sensor observations'}
exposure_path = '/rtx/post/tonemap/exposureTime'
exposure_time = settings.get(exposure_path)
if exposure_time is None:
    raise RuntimeError('Pinned renderer has no tonemap exposureTime setting')
shift_x, shift_y = float(knob('CAMERA_SHIFT_X_M', 0.5)), float(knob('CAMERA_SHIFT_Y_M', 0.25))
exposure_factor = float(knob('EXPOSURE_FACTOR', 2))
cases = {kind: {'object': kind, 'translation': [0, 0, 0], 'near_m': near, 'exposure_time': exposure_time} for kind in objects}
cases['translated'] = {'object': 'checkerboard', 'translation': [shift_x, shift_y, 0], 'near_m': near, 'exposure_time': exposure_time}
cases['clipped'] = {'object': 'plane', 'translation': [0, 0, 0], 'near_m': distance + float(knob('CLIP_OFFSET_M', 1)), 'exposure_time': exposure_time}
cases['exposure_low'] = {'object': 'checkerboard', 'translation': [0, 0, 0], 'near_m': near, 'exposure_time': exposure_time / exposure_factor}
cases['exposure_high'] = {'object': 'checkerboard', 'translation': [0, 0, 0], 'near_m': near, 'exposure_time': exposure_time * exposure_factor}
configuration['cases'] = cases
configuration['exposure_setting'] = exposure_path
save_json(root / 'preset.json', configuration)
for kind, case in cases.items():
    visible = objects[case['object']]
    camera_translation.Set(Gf.Vec3d(*case['translation']))
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(case['near_m'], far))
    settings.set(exposure_path, case['exposure_time'])
    print(f'fixture rendering kind={kind} elapsed_s={time.monotonic()-started:.3f}', flush=True)
    for prim in objects.values():
        UsdGeom.Imageable(prim).MakeVisible() if prim == visible else UsdGeom.Imageable(prim).MakeInvisible()
    for update in range(int(knob('SETTLE_UPDATES', 30))):
        app.update()
        if update % int(knob('SETTLE_LOG_UPDATES', 5)) == 0:
            print(f'fixture settle kind={kind} update={update} elapsed_s={time.monotonic()-started:.3f}', flush=True)
    rep.orchestrator.step(rt_subframes=subframes)
    target = root / kind
    target.mkdir(exist_ok=True)
    for name, annotator in annotators.items():
        value = annotator.get_data()
        print(f'annotator={name} shape={getattr(value, "shape", None)} keys={list(value) if isinstance(value, dict) else None}', flush=True)
        if name == 'rgb':
            Image.fromarray(value).save(target / 'rgb.png')
        elif name in ('distance_to_camera', 'distance_to_image_plane'):
            with (target / (name + '.npy.tmp')).open('wb') as handle:
                np.save(handle, value, allow_pickle=False)
            (target / (name + '.npy.tmp')).replace(target / (name + '.npy'))
        elif name == 'semantic_segmentation':
            with (target / 'mask.npy.tmp').open('wb') as handle:
                np.save(handle, value['data'], allow_pickle=False)
            (target / 'mask.npy.tmp').replace(target / 'mask.npy')
            save_json(target / 'mask_labels.json', serial(value['info']))
        else:
            save_json(target / (name + '.json'), serial(value))
    save_json(target / 'receipt.json', {'fixture': kind, 'elapsed_s': time.monotonic()-started, 'job_id': os.environ['SLURM_JOB_ID']})
    print(f'fixture saved kind={kind} output={target}', flush=True)
stage.GetRootLayer().Export(str(root / 'fixtures.usdc'))
files = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(root.rglob('*')) if p.is_file() and p.relative_to(root).parts[0] in {*cases, 'preset.json', 'fixtures.usdc'}]
save_json(root / 'manifest.json', {'files': files, 'job_id': os.environ['SLURM_JOB_ID'], 'elapsed_s': time.monotonic()-started, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
print(f'fixture complete elapsed_s={time.monotonic()-started:.3f} manifest={root / "manifest.json"}', flush=True)
app.close()
