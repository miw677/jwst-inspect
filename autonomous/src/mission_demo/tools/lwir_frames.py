"""Thermal zoom frames of the tears at the flown poses, with Group 1's LWIR scene (dtlib.lwir_scene), damaged and healthy.

  python tools/lwir_frames.py <run_dir> <out_dir>      (Group 1's jwst-dt environment, PYTHONPATH=<digital_twin>/src, one GPU)

The scene is rebuilt from the fault pack's release record exactly as damage_detection_v2 builds it: sealed CP3 thermal
record, recorded boundary case, rule of record, inspector v3 sheet, thermal zoom lens. Only the pose is new: the
inspector's logged TRUE pose at each revisit capture of a tear. Writes <out>/lwir.json and one npz per site
(apparent temperature, healthy and combined).
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

PACK = Path('/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3')
SCENE = PACK / 'combined/combined_full'
TEAM = Path('/data/groups/digital_twin')
V3 = Path('/data/groups/digital_twin/records/runs/inspector_physics/inspector_v3_build_v2__20261025T151157Z__apmc5__afe60d/attempt/outputs/runs/20261025T151202Z_inspector_v3_build_v2_full/package')
TEAR = 'membrane_or_panel_tear'


def rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('out'); a = ap.parse_args()
    from dtlib import lwir_scene
    run, out = Path(a.run), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = [json.loads(l) for l in open(run / 'trajectory.jsonl')]; tt = np.array([r['t'] for r in T])
    truth = json.loads((SCENE / 'truth/simulator_truth.json').read_text())
    family = {r['anomaly_key']: r['family_class'] for r in truth['simulator_truth']['damage_labels']}
    caps = [json.loads(l) for l in open(run / 'events.jsonl')]; caps = [e for e in caps if e.get('event') == 'revisit_capture' and family.get(e['key']) == TEAR]
    rec = json.loads((PACK / 'REPRODUCE.json').read_text())['lwir']; cp3 = Path(rec['cp3_record']) / 'attempt'
    thermal, combined, sheet = TEAM / 'config/thermal/sunshield_thermal_v1.yaml', TEAM / 'config/targets/jwst/anomaly_scene_combined_v1.yaml', V3 / 'inspector_spec_v1_2.yaml'
    case = dict(case=rec['boundary_case'], boundaries=rec['boundaries'], bracket_sha256=hashlib.sha256((cp3 / 'outputs/tables/bracket.csv').read_bytes()).hexdigest())
    bounds = lwir_scene.recorded_boundaries(case, cp3, thermal)
    L = lwir_scene.LwirScene(SCENE, truth, cp3, thermal, sheet, combined, rec['rule_of_record'], run_mode='full', boundaries=bounds)
    eng = json.loads((V3 / 'engineering_v3.json').read_text()); cam = {c['name']: c for c in eng['payload_v3']['cameras']}['ZoomLWIR']
    zs = yaml.safe_load(sheet.read_text())['sensors']['thermal_zoom']; zl = zs['lens']
    L.cfg = dataclasses.replace(L.cfg, lens=zl['selected'], focal_length_m=float(zl['focal_length_m']), f_number=float(zl['f_number']), transmission=float(zl['transmission']),
                                mtf_nyquist=float(zl['mtf_nyquist_on_axis']), focus_distance_m=float(zs['focus']['focus_distance_m']))
    cfg = L.cfg; rows = []
    for e in caps:
        r = T[int(np.argmin(np.abs(tt - e['t'])))]; R = rot(r['q']); p = np.asarray(r['p'], float)
        eye = p + R @ np.asarray(cam['position_body_m'], float); axis = R @ np.asarray(cam['optical_axis_body'], float); up = R @ np.asarray(cam['up_body'], float)
        site = np.asarray(L.records[e['key']]['centroid_world_m'], float); rng = float(np.linalg.norm(site - eye)); look = eye + axis * rng
        b = L.site_block(e['key'], eye, look, up, cfg.width, cfg.height, cfg.focal_length_m, cfg.pixel_pitch_m, rng, cfg.defocus_blur_px(rng), L.settings['psf_radius_px'])
        fr = {s: L.sensor_frames(s, eye, look, up, rng, [b]) for s in ('healthy', 'combined')}; v = L.verdict(fr, b)
        hk = np.asarray(fr['healthy']['clean']['apparent_k']).reshape(cfg.height, cfg.width); ck = np.asarray(fr['combined']['clean']['apparent_k']).reshape(cfg.height, cfg.width)
        np.savez_compressed(out / f"{e['key']}.npz", healthy=hk.astype(np.float32), combined=ck.astype(np.float32))
        rows.append(dict(key=e['key'], t=r['t'], file=f"{e['key']}.npz", range_m=rng, col=float(b['col']), row=float(b['row']), in_frame=bool(b['in_frame']), contrast_k=v['contrast_k'], threshold_k=v['threshold_k'],
                         noise_k=v['measured_noise_k'], status=v['status'], observable=bool(v['observable']), footprint_px=v['footprint_px']))
        print({k: rows[-1][k] for k in ('key', 'range_m', 'col', 'row', 'contrast_k', 'threshold_k', 'status', 'observable')}, flush=True)
    (out / 'lwir.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
