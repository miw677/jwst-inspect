"""World-space triangles of the telescope for the video's 3D schematic, one id per mesh so the compositor can colour by part.

  python tools/schematic_geometry.py <out_dir> [--scene mission_scene_v2.usda]     (usd-core is enough; CPU only)

Writes geometry.npz (triangles, path_ids) and geometry.json (paths). The inspector and non-geometry roots are left out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

EXCLUDED = {'Inspector', 'Environment', 'Zones', 'MassByGroup', 'MassByClass', 'Looks', 'SemanticClasses', 'Target', 'PhysicsScene'}
SCENE = '/data/shared/assets/digital_twin/mission_scene/versions/v2/mission_scene_v2.usda'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--scene', default=SCENE); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(a.scene); cache = UsdGeom.XformCache(); tris, ids, paths = [], [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World'), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.removeprefix('/World/').split('/')[0] in EXCLUDED or not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        verts = np.asarray(mesh.GetPointsAttr().Get(), float); counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get()); index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        m = np.asarray(cache.GetLocalToWorldTransform(prim), float); verts = verts @ m[:3, :3] + m[3, :3]
        holes = set(mesh.GetHoleIndicesAttr().Get() or []); fan = []; offset = 0
        for f, c in enumerate(counts):
            face = index[offset:offset + c]; offset += c
            if f not in holes:
                fan.extend([[face[0], face[j], face[j + 1]] for j in range(1, int(c) - 1)])
        tris.append(verts[np.asarray(fan)].astype(np.float32)); ids.append(np.full(len(fan), len(paths), np.int32)); paths.append(path)
    np.savez_compressed(out / 'geometry.npz', triangles=np.concatenate(tris), path_ids=np.concatenate(ids))
    (out / 'geometry.json').write_text(json.dumps(dict(source_scene=a.scene, paths=paths, triangle_count=int(sum(map(len, tris))))))
    print(len(paths), 'meshes', sum(map(len, tris)), 'triangles')


if __name__ == '__main__':
    main()
