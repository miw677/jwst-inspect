"""Audit the actual captured flight's authored composition without claiming live-state replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
dependency_source = ROOT/'autonomous/src/jwst_code'
dependency = ROOT/'benchmark/.native-runtime/readiness-consumer'
dependency_files = ('interface/__init__.py', 'interface/group1/__init__.py',
                    'interface/group1/asset_baseline.py', 'interface/group1/asset_lock.json',
                    'interface/runtime_assets.py', 'interface/runtime_assets.json')
dependency_hashes = {}
for name in dependency_files:
    source, target = dependency_source/name, dependency/name
    data = source.read_bytes()
    dependency_hashes[name] = hashlib.sha256(data).hexdigest()
    if target.exists():
        assert target.read_bytes() == data, f'Personal dependency copy changed: {name}'
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
sys.path.insert(0, str(dependency))
sys.path.insert(0, str(ROOT/'benchmark/src/generation'))
from pxr import Gf, Usd, UsdGeom
from interface.group1.asset_baseline import bind_scene_assets
from factory.frozen_raster import raster_gaps, sampled_layer, preview_snapshot, digest


def run(frame_path, output):
    started = time.monotonic()
    frame = json.loads(frame_path.read_text())
    source = Path(frame['scene']['source_usd'])
    # Copy authored scene wrappers before using the source-bound resolver in the personal checkout.
    copied = ROOT/'benchmark/.native-runtime'/('readiness-'+digest(source)[:12])
    copied.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for path in source.parent.glob('*.usda'):
        target = copied/path.name
        if target.exists():
            assert digest(target) == digest(path)
        else:
            shutil.copyfile(path, target)
        inventory[path.name] = digest(path)
    bound, keepalive = bind_scene_assets(copied/source.name)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mount = stage.DefinePrim('/World/envs/env_0', 'Xform')
    mount.GetReferences().AddReference(bound)
    inspector = UsdGeom.Xformable(stage.GetPrimAtPath(frame['scene']['inspector_prim']))
    assert inspector
    pose = frame['body_world_pose_xyzw_gt']
    matrix = Gf.Matrix4d(1)
    matrix.SetRotate(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6])))
    matrix.SetTranslateOnly(Gf.Vec3d(*pose[:3]))
    inspector.MakeMatrixXform().Set(matrix)
    camera = UsdGeom.Camera.Define(stage, '/World/ReadinessCamera')
    camera.MakeMatrixXform().Set(Gf.Matrix4d(*[v for row in frame['camera_world_transform_gt'] for v in row]))
    calibration = frame['camera_calibration']
    camera.GetFocalLengthAttr().Set(calibration['focal_length'])
    camera.GetHorizontalApertureAttr().Set(calibration['horizontal_aperture'])
    camera.GetVerticalApertureAttr().Set(calibration['vertical_aperture'])
    output.mkdir(exist_ok=False)
    # Retain composition arcs and material variants for a subsequent native capture test.
    bound_paths={layer.identifier:output/f'bound_{i}.usda' for i,layer in enumerate(keepalive)}
    def persist(text):
        for identifier,path in bound_paths.items():text=text.replace('@'+identifier+'@','@'+str(path)+'@')
        return text
    for layer in keepalive:bound_paths[layer.identifier].write_text(persist(layer.ExportToString()))
    (output/'source_composition.usda').write_text(persist(stage.GetRootLayer().ExportToString()))
    print(f'Inspecting actual flight composition source={source} step={frame["control_step"]}', flush=True)
    layer = sampled_layer(stage, 0)
    layer.Export(str(output/'authored_scene.usdc'))
    reread = Usd.Stage.Open(str(output/'authored_scene.usdc'))
    captured_gaps = raster_gaps(reread)
    prepared, preparation = preview_snapshot(stage, 0)
    prepared.Export(str(output/'raster_scene.usdc'))
    gaps = raster_gaps(Usd.Stage.Open(str(output/'raster_scene.usdc')))
    first = hashlib.sha256(layer.ExportToString().encode()).hexdigest()
    second = hashlib.sha256(sampled_layer(stage, 0).ExportToString().encode()).hexdigest()
    result = dict(scope='Authored composition compatibility audit only; not live PhysX/Fabric replay or a rendering result',
                  dependency_sha256=dependency_hashes, source_frame_sha256=digest(frame_path), source_scene_sha256=digest(source), wrapper_inventory=inventory,
                  source_step=frame['control_step'], captured_gap_counts=dict(Counter(x['reason'] for x in captured_gaps)), material_preparation=preparation,
                  image_quality_gating=False, remaining_model_warning_counts=dict(Counter(x['reason'] for x in gaps)),
                  gap_examples={reason: [x['prim'] for x in gaps if x['reason']==reason][:3] for reason in {x['reason'] for x in gaps}},
                  repeat_snapshot_text_equal=first==second, snapshot_sha256=digest(output/'authored_scene.usdc'),
                  factory_handoff_ready=False, elapsed_s=time.monotonic()-started)
    (output/'readiness.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.frame, args.out)
