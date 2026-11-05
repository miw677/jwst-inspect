"""CPU contracts for camera conversion, unchanged USD state and held publication."""
import copy
import json
from pathlib import Path
import sys

import pytest
from pxr import Gf, Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/generation'))
from factory.frozen_raster import FrozenRasterPacket, camera_view, digest, frozen_state_layer


@pytest.fixture
def optics():
    return dict(projection='perspective', focal_length=0.16,
                horizontal_aperture=0.085, vertical_aperture=0.085*2056/2464,
                horizontal_aperture_offset=0, vertical_aperture_offset=0,
                clipping_range=[0.1, 1000])


def test_camera_units_and_roll(optics):
    matrix=[[0,1,0,0],[-1,0,0,0],[0,0,1,0],[2,3,4,1]]
    view, clipping=camera_view(matrix,optics,[2464,2056],1.0)
    assert view['up']==[-1,0,0] and view['position']==[2,3,4]
    assert view['look_at']==[2,3,3]
    assert view['focal_length_mm']==pytest.approx(16)
    assert view['horizontal_aperture_mm']==pytest.approx(8.5)
    smaller,_=camera_view(matrix,optics,[2464,2056],0.01)
    assert smaller['focal_length_mm']==pytest.approx(0.16)
    assert clipping==[0.1,1000]


@pytest.mark.parametrize('fault',['nonorthogonal','reflection','offset','missing_offset','nan','units','aspect'])
def test_invalid_camera_rejected(optics,fault):
    matrix=[list(row) for row in Gf.Matrix4d(1)]
    units=1.0
    if fault=='nonorthogonal':matrix[0][0]=2
    elif fault=='reflection':matrix[0][0]=-1
    elif fault=='offset':optics['horizontal_aperture_offset']=0.1
    elif fault=='missing_offset':del optics['vertical_aperture_offset']
    elif fault=='nan':matrix[0][0]=float('nan')
    elif fault=='aspect':optics['vertical_aperture']=0.085*1080/1920
    else:units=0
    with pytest.raises(ValueError):camera_view(matrix,optics,[2464,2056],units)


@pytest.mark.parametrize('matrix_op',[False,True])
def test_signed_zero_is_equal_but_motion_is_not(matrix_op):
    stage=Usd.Stage.CreateInMemory();xform=UsdGeom.Xform.Define(stage,'/Body')
    op=xform.MakeMatrixXform() if matrix_op else xform.AddRotateXYZOp()
    def set_value(z):
        if matrix_op:
            m=Gf.Matrix4d(1);m.SetTranslate(Gf.Vec3d(z,0,0));op.Set(m)
        else:op.Set(Gf.Vec3f(z,0,0))
    set_value(0.0);before=frozen_state_layer(stage,0).ExportToString()
    set_value(-0.0);raw=stage.GetRootLayer().ExportToString()
    assert frozen_state_layer(stage,0).ExportToString()==before
    assert stage.GetRootLayer().ExportToString()==raw
    set_value(0.001);assert frozen_state_layer(stage,0).ExportToString()!=before


@pytest.fixture
def held(tmp_path):
    stage=Usd.Stage.CreateInMemory();camera=UsdGeom.Camera.Define(stage,'/Camera')
    camera.GetVerticalApertureAttr().Set(camera.GetHorizontalApertureAttr().Get())
    identity=dict(run_id='cpu-contract',episode_id=0,seed=50,control_step=1)
    packet=FrozenRasterPacket(stage=stage,directory=tmp_path/'packet',frame_id=0,
        camera_path='/Camera',resolution=[16,16],time_code=0,freeze_state={'paused':True},
        capture_identity=identity,require_held=True)
    rt=tmp_path/'rt.png';pt=tmp_path/'pt.png';rt.write_bytes(b'rt-contract');pt.write_bytes(b'pt-contract')
    packet.request_held_render(realtime_rgb=rt,pathtraced_rgb=pt)
    pending=packet.directory/'held_capture.json';request=json.loads(pending.read_text())
    result=packet.directory/'raster/result.json';result.parent.mkdir()
    result.write_text(json.dumps(dict(capture_mode='held',pair_sha256=digest(pending),
        render_started_ns=request['requested_ns'],render_finished_ns=request['requested_ns'])))
    packet.finish(stage=stage,freeze_state={'paused':True})
    frame=dict(identity,frame_id=0,freeze_check='passed',resolution=[16,16],
               camera_world_transform_gt=copy.deepcopy(packet.request['camera_world_transform']))
    return packet,frame,rt,pt


def test_held_seal_hashes(held):
    packet,frame,rt,pt=held
    packet.seal(frame_record=frame,realtime_rgb=rt,pathtraced_rgb=pt)
    marker=json.loads((packet.directory/'triplet_complete.json').read_text())
    assert marker['raster_result_sha256']==digest(packet.directory/'raster/result.json')
    assert marker['paired_capture_sha256']==digest(packet.directory/'paired_capture.json')
    assert marker['raster_finished_ns']<=marker['freeze_checked_ns']<=marker['sealed_ns']


@pytest.mark.parametrize('fault',['rt_hash','request_hash','result_binding','before_request','after_check','camera','identity','guard'])
def test_reject_before_publication(held,fault):
    packet,frame,rt,pt=held
    result_path=packet.directory/'raster/result.json';result=json.loads(result_path.read_text())
    if fault=='rt_hash':rt.write_bytes(b'changed')
    elif fault=='request_hash':(packet.directory/'request.json').write_text('{}')
    elif fault=='result_binding':result['pair_sha256']='wrong'
    elif fault=='before_request':result['render_started_ns']=0
    elif fault=='after_check':result['render_finished_ns']=packet.freeze_checked_ns+1
    elif fault=='camera':frame['camera_world_transform_gt'][3][0]+=1
    elif fault=='identity':frame['seed']+=1
    else:frame['freeze_check']='failed'
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError):packet.seal(frame_record=frame,realtime_rgb=rt,pathtraced_rgb=pt)
    assert not (packet.directory/'paired_capture.json').exists()
    assert not (packet.directory/'triplet_complete.json').exists()
