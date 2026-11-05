"""Group 2 camera, lighting and held Raster integration for the copied flight runtime."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
def json_safe(value):
    if hasattr(value, 'tolist'):return json_safe(value.tolist())
    if isinstance(value, dict):return {key:json_safe(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):return [json_safe(item) for item in value]
    return value
from interface.group2.g2_frozen_raster import FrozenRasterPacket

class CaptureControls:
    def __init__(self):
        self.config = json.loads((Path(__file__).resolve().parents[2]/'g2_capture_settings.json').read_text())

    def configure_camera(self, camera, resolution):
        from pxr import Usd
        stage=camera.GetPrim().GetStage()
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            camera.GetVerticalApertureAttr().Set(float(camera.GetHorizontalApertureAttr().Get())*resolution[1]/resolution[0])

    def apply_lighting(self, stage, record, output):
        from pxr import UsdLux
        mode=self.config['lighting'];fills=self.config['fills'];observed=[];found=set()
        names={'InspectionFill'+''.join(part.title() for part in key.split('_')):key for key in fills}
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdLux.LightAPI):continue
            attr=UsdLux.LightAPI(prim).GetIntensityAttr();original=attr.Get()
            if original is None:continue
            value=original
            if mode=='sun_only_candidate' and prim.GetName()!='Sun':value=0
            if mode=='fixed_fill_candidate' and prim.GetName() in names:
                key=names[prim.GetName()];found.add(key)
                baseline=prim.GetAttribute('g2:sourceIntensity')
                if not baseline:
                    from pxr import Sdf
                    baseline=prim.CreateAttribute('g2:sourceIntensity',Sdf.ValueTypeNames.Float)
                    baseline.Set(float(original))
                value=float(baseline.Get())*fills[key]
            if value!=original:attr.Set(value)
            observed.append({'path':str(prim.GetPath()),'intensity':float(value)})
        if mode=='fixed_fill_candidate' and found!=set(fills):raise ValueError('Flight scene lacks the configured six fill lights')
        record['g2_capture_settings']=self.config
        record['applied_lighting']=observed
        record['capture_adapter']='group2-owned-flight-v1'

    def capture_raster(self, owner, record):
        if 'raster' not in self.config['renderers']:return None
        root=owner.output/'raster'/f"frame_{record['frame_id']:04d}"
        record['resolution']=[owner.factory.width,owner.factory.height]
        identity={key:record[key] for key in ('run_id','episode_id','seed','control_step')}
        packet=FrozenRasterPacket(stage=owner.viewport.stage,directory=root,frame_id=record['frame_id'],
            camera_path=owner.camera_path,resolution=record['resolution'],
            time_code=owner.timeline.get_current_time()*owner.viewport.stage.GetTimeCodesPerSecond(),
            freeze_state=json_safe(owner.snapshot()),capture_identity=identity,require_held=True)
        for renderer in ('rt','pt'):
            shutil.copyfile(Path(owner.factory.output_dir)/f"rgb_{renderer}_{record['frame_id']:04d}.png",root/f'rgb_{renderer}.png')
        packet.request_held_render(realtime_rgb=root/'rgb_rt.png',pathtraced_rgb=root/'rgb_pt.png')
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH'):env.pop(key,None)
        subprocess.run([self.config['raster_python'],str(Path(__file__).with_name('g2_frozen_raster.py')),
            '--packet',str(root),'--arm',self.config['raster_arm'],'--python',self.config['raster_python'],'--in-freeze'],
            env=env,check=True)
        packet.finish(stage=owner.viewport.stage,freeze_state=json_safe(owner.snapshot()))
        return packet

    def seal(self, packet, record):
        if packet is None:return
        root=packet.directory
        packet.seal(frame_record=record,realtime_rgb=root/'rgb_rt.png',pathtraced_rgb=root/'rgb_pt.png')
        record['raster']={'backend':'nvdiffrast','packet':str(root),
            'completion':str(root/'triplet_complete.json'),'hdr':str(root/'raster'/f"frame_{record['frame_id']:04d}__HdrColor.npy"),
            'semantic_scope':'Backend-local IDs; use the paired RT family GT for component evaluation',
            'rgb_encoding_qualified':False}
