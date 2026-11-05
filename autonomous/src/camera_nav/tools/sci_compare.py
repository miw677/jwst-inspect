"""Same truth pose, two SCI images: truth1462 path-traced PNG vs FAST CachedRaster render.
Counts RGB-quality-accepted samples (feedback/quality.py) on the same truth visibility mask."""
import glob, json, sys
import numpy as np
from PIL import Image
from oa import oldstack as S
S.setup_paths()
from environment import Atlas
from geometry import visibility_mask
from feedback.quality import assess_capture_detailed
from render.cached_raster import rotation
ep = glob.glob('/root/data/m/t1462x/resources/*/LIVE*/episode')[0]
refs = [json.loads(l) for l in open(f'{ep}/private/SCI-capture-references.jsonl')]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
profile = sys.argv[2] if len(sys.argv) > 2 else "sun"; gain = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; dome = float(sys.argv[4]) if len(sys.argv) > 4 else None
atlas = Atlas(S.ATLAS_DIR); geom = S.TargetGeometry(); cam = S.SciCamera(profile, gain, dome); K = S.SCIENCE_K
mount = np.asarray(S.MOUNT_B); Rbc = np.asarray(S.R_B_C)
tot = np.zeros((2, 4)); vis_tot = np.zeros(4); means = [[], []]; blacks = [0, 0]
for i in range(n):
    b = refs[i]['body']; R = rotation(b['actual_quaternion_wxyz']); pos = np.asarray(b['actual_position_m'])+R@mount; rot = R@Rbc
    vis = visibility_mask(atlas.points, atlas.normals, pos, rot, K, atlas.config['view_quality'], geom.rays) & atlas.external
    imgs = dict(PT=np.asarray(Image.open(f'{ep}/private/SCI-historical-profile093/{i:02d}/original-sensor/000000.png').convert('RGB')),
                FAST=cam.capture(b, K))
    row = []
    for j, (name, rgb) in enumerate(imgs.items()):
        q = assess_capture_detailed(rgb, camera_position_m=pos, camera_rotation=rot, intrinsics=K, sample_positions_m=atlas.points,
            sample_groups=atlas.sample_groups, sample_weights_m2=atlas.sample_weights, geometric_mask=vis,
            component_ids=atlas.component_ids, capture_id=i, t_s=b['t_s'], view_id=0)
        acc = q['arrays']['accepted_mask']; means[j].append(float(rgb.mean())); blacks[j] += int((q['arrays']['reason'][vis] == 3).sum())
        per = [int((acc & (atlas.sample_groups == g)).sum()) for g in range(4)]; tot[j] += per
        reasons = np.bincount(q['arrays']['reason'][vis], minlength=8)
        row.append(f"{name}: mean={rgb.mean():5.1f} accepted={acc.sum():4d} per-comp={per} reasons={reasons.tolist()}")
    vis_tot += [int((vis & (atlas.sample_groups == g)).sum()) for g in range(4)]
    pass
    if "-v" in sys.argv: print(i, f"t={b['t_s']:.1f} visible={vis.sum()}", ' | '.join(row), flush=True)
print('components', atlas.component_ids); print('visible', vis_tot.tolist()); print('PT accepted', tot[0].tolist()); print('FAST accepted', tot[1].tolist()); print('mean brightness PT/FAST', np.mean(means[0]), np.mean(means[1]), 'quantized_black PT/FAST', blacks)
