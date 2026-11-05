"""Map a published inspector camera reference to USD; no mission/approval claims."""
import hashlib
import math
from pathlib import Path
import yaml


def load_contract(path, meters_per_unit, mount='PortNavigation'):
    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    if spec['schema'] != 'inspector-spec-v1' or not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Unsupported spec or invalid scene scale')
    camera = spec['camera']; width,height = camera['resolution_pixels']
    if any(type(v) is not int or v <= 0 for v in (width,height)):
        raise ValueError('Resolution must contain positive integer dimensions')
    pitch = camera['pixel_pitch_m']; focal = camera['focal_length_m']
    selected = next((m for m in camera['mounts'] if m['name']==mount),None)
    if selected is None: raise ValueError('Unknown camera mount')
    values = [width,height,pitch,focal,camera['maximum_rate_hz'],*camera['resolved'].values()]
    if any(not math.isfinite(v) or v<=0 for v in values): raise ValueError('Invalid camera physical value')
    if camera['resolved']['near_clip_m'] >= camera['resolved']['far_clip_m']:
        raise ValueError('Near clipping distance must be less than far clipping distance')
    k = camera['intrinsics_pixels']
    expected = [[focal/pitch,0,width/2],[0,focal/pitch,height/2],[0,0,1]]
    if len(k)!=3 or any(len(row)!=3 for row in k) or any(not math.isclose(k[i][j],expected[i][j],rel_tol=1e-8,abs_tol=1e-8) for i in range(3) for j in range(3)):
        raise ValueError('Declared pinhole calibration disagrees with focal length, pitch and resolution')
    return {'version':'inspector_camera_mapping_v1','source':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'qualification':spec['qualification'],'resolution':[width,height],'intrinsics_pixels':k,
            'stage_meters_per_unit':meters_per_unit,'inspector_body_frame':spec['frame'],
            'mount_reference':selected,'mount_applied_to_flight_body':False,
            'pose_scope':'Independent target views; mount retained as reference, not an integrated inspector flight pose',
            'usd':{'focal_length':focal/(0.1*meters_per_unit),
                   'horizontal_aperture':width*pitch/(0.1*meters_per_unit),
                   'vertical_aperture':height*pitch/(0.1*meters_per_unit),
                   'focus_distance':camera['resolved']['focus_distance_m']/meters_per_unit,
                   'f_stop':camera['resolved']['f_number'],
                   'clipping_range':[camera['resolved']['near_clip_m']/meters_per_unit,camera['resolved']['far_clip_m']/meters_per_unit]},
            'capture_settings':{'/rtx/post/tonemap/filmIso':camera['resolved']['iso'],
                                '/rtx/post/tonemap/exposureTime':camera['resolved']['exposure_s'],
                                '/rtx/post/tonemap/fNumber':camera['resolved']['f_number']},
            'maximum_rate_hz':camera['maximum_rate_hz'],'unmodeled':camera['unmodeled'],
            'other_visible_sensors':camera['other_visible_sensors'],
            'observable_fields':spec['observable_fields'],'truth_only_fields':spec['truth_only_fields'],
            'pending':['operating rate and clock','delivery/staleness/dropout model','consumer input agreement','physical measurement validation','flight-body mount integration']}


def apply_camera(stage, camera_path, contract):
    from pxr import Gf, Sdf, UsdGeom
    camera=UsdGeom.Camera(stage.GetPrimAtPath(camera_path)); v=contract['usd']
    camera.CreateFocalLengthAttr(v['focal_length'])
    camera.CreateHorizontalApertureAttr(v['horizontal_aperture'])
    camera.CreateVerticalApertureAttr(v['vertical_aperture'])
    camera.CreateHorizontalApertureOffsetAttr(0);camera.CreateVerticalApertureOffsetAttr(0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*v['clipping_range']))
    camera.CreateFocusDistanceAttr(v['focus_distance']);camera.CreateFStopAttr(v['f_stop'])
    for attr,key in [('exposure:time','exposureTime'),('exposure:fStop','fNumber'),('exposure:iso','filmIso')]:
        camera.GetPrim().CreateAttribute(attr,Sdf.ValueTypeNames.Float).Set(contract['capture_settings']['/rtx/post/tonemap/'+key])
