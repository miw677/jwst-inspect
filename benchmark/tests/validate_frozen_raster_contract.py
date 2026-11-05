"""Check draft camera conversion and native USD time baking against real captured camera records."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from pxr import Gf, Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/generation'))
from factory.frozen_raster import camera_view, sampled_layer


def validate(a, b):
    records = [json.loads(p.read_text()) for p in (a, b)]
    for record in records:
        assert record['matrix_convention'].startswith('USD row vectors;')
        assert record['freeze_check'] == 'passed'
    stage = Usd.Stage.CreateInMemory()
    camera = UsdGeom.Camera.Define(stage, '/CapturedCamera')
    transform = camera.AddTransformOp(opSuffix='capture')
    times = [float(r['control_step']) for r in records]
    assert times[0] != times[1], 'Choose distinct captured steps'
    for record, time_code in zip(records, times):
        transform.Set(Gf.Matrix4d(*[v for row in record['camera_world_transform_gt'] for v in row]), time_code)
    layer = sampled_layer(stage, times[1])
    frozen = Usd.Stage.Open(layer)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(frozen.GetPrimAtPath('/CapturedCamera'))
    observed = [[float(v) for v in row] for row in matrix]
    assert all(abs(observed[i][j]-records[1]['camera_world_transform_gt'][i][j]) < 1e-10 for i in range(4) for j in range(4))
    assert transform.GetNumTimeSamples() == 2, 'Live USD was mutated'
    assert not frozen.GetPrimAtPath('/CapturedCamera').GetAttribute(transform.GetName()).GetTimeSamples()
    calibration = dict(records[1]['camera_calibration'])
    # Native Camera schema defaults exercise centred projection without asserting historical offsets.
    calibration['horizontal_aperture_offset'] = camera.GetHorizontalApertureOffsetAttr().Get()
    calibration['vertical_aperture_offset'] = camera.GetVerticalApertureOffsetAttr().Get()
    resolution = records[1]['resolution']
    view, clipping = camera_view(observed, calibration, resolution, 1.0)
    assert view['position'] == observed[3][:3] and view['up'] == observed[1][:3]
    assert all(abs(view['look_at'][i]-(observed[3][i]-observed[2][i])) < 1e-10 for i in range(3))
    assert view['focal_length_mm']/view['horizontal_aperture_mm'] == calibration['focal_length']/calibration['horizontal_aperture']
    failed = 0
    for mutation in ('offset', 'missing_offset', 'reflection'):
        optics = dict(calibration)
        reflected = [r[:] for r in observed]
        if mutation == 'offset':
            optics['horizontal_aperture_offset'] = optics['horizontal_aperture']
        elif mutation == 'missing_offset':
            del optics['vertical_aperture_offset']
        else:
            reflected[0] = [-v for v in reflected[0]]
        try:
            camera_view(reflected, optics, resolution, 1.0)
        except ValueError:
            failed += 1
    assert failed == 3
    return dict(scope='Camera conversion and actual OpenUSD time-baking contract only; no live freeze or renderer qualification',
                source_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)],
                source_steps=[r['control_step'] for r in records], camera_roll_preserved=True,
                active_time_baked=True, source_stage_unchanged=True, rejected_invalid_contracts=failed,
                historical_aperture_offsets_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame-a', type=Path, required=True)
    parser.add_argument('--frame-b', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.frame_a, args.frame_b), indent=2))
