from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,time,importlib.util,sys,gc
import numpy as np,torch
from PIL import Image
from pxr import Usd,UsdGeom,Gf
import argparse
p=argparse.ArgumentParser();p.add_argument('--producer-sha256',required=True);p.add_argument('--mode',choices=['FINAL'],default='FINAL');a=p.parse_args();root=Path('/root/methodology-correction-20261019');sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();producer=root/'RASTER-FINAL-PRODUCER-121.json';assert sha(producer)==a.producer_sha256;contract=json.loads(producer.read_bytes());assert sha(Path(__file__))==contract['renderer_source_sha256'];assert sha(root/'SPLIT.json')==contract['split_sha256'];rows=json.loads((root/'SPLIT.json').read_bytes())['rows'];selected=[r for r in rows if (r['split'] in ['TRAIN','DEV'] if a.mode=='TRAIN-DEV' else r['split']=='FINAL')];assert len(selected)==(85 if a.mode=='TRAIN-DEV' else 20)
if a.mode=='FINAL':
 permit=json.loads((root/'FINAL-PERMIT033.json').read_bytes());assert permit['raster_producer_contract_sha256']==sha(producer);assert sha(root/'ALL-MODELS-FROZEN120.json')==permit['all_models_freeze_sha256'];f=json.loads((root/'ALL-MODELS-FROZEN120.json').read_bytes());assert len(f['models'])==permit['model_count'] and f['all_equal_updates'] and f['FINAL_images_GT_scores_opened']==0
assert datetime.now(timezone.utc)<datetime.fromisoformat(contract['science_freeze_latest_utc'].replace('Z','+00:00'));assert sha(root/'inputs/controls004/space_supported.usdc')==contract['scene_sha256'];out=root/'raster-data071'/a.mode;assert not out.exists();out.mkdir(parents=True);module=root/'code001/published_nvdiffrast_capture.py';assert sha(module)==contract['published_source_sha256'];
spec=importlib.util.spec_from_file_location('published',module);M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
def reject(color):raise RuntimeError('No fallback permitted')
M._material_fallback=reject;taxonomy=json.loads((root/'inputs/common/COMMON-SCENE-MANIFEST.json').read_bytes());ids=taxonomy['family_ids'];fine=taxonomy['fine_to_family'];gain=.0027699804183519082
def save(n,v):
    p=out/n;t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2));t.replace(p)
manifest=dict(source_sha256=sha(Path(__file__)),backend='nvdiffrast RasterizeCudaContext',published_source_sha256=sha(module),diagnostic_only=False,model_training_authorized=False,mode=a.mode,producer_contract_sha256=sha(producer),split_sha256=sha(root/'SPLIT.json'),scene_variant='space_supported',scene_sha256=contract['scene_sha256'],frames=[],completed=False,encoding='Unchanged fixed independent scalar gain then per-channel Reinhard and sRGB; no diagnostic-image fitting',gain=gain)
try:
    tasks=[dict(variant='space_supported',capture_index=r['capture_index'],split=r['split'],location_group=r['location_group'],fixture=False) for r in selected]
    for task in tasks:
        v=task['variant'];i=task['capture_index'];start=time.monotonic();save('status.json',dict(state='running',variant=v,capture_index=i,completed=len(manifest['frames']),total=len(tasks)))
        if task['fixture']:
            file=root/'inputs/controls004'/(v+'.usda');view=dict(position=[0,0,3],look_at=[0,0,2],up=[0,1,0],focal_length_mm=16,horizontal_aperture_mm=48,vertical_aperture_mm=16);w,h=384,128
        else:
            row=rows[i];folder=root/('inputs/raster-data-poses071-'+a.mode);folder.mkdir(exist_ok=True);file=folder/f'{v}-{i:06d}.usda';s=Usd.Stage.CreateNew(str(file));UsdGeom.SetStageMetersPerUnit(s,1.0);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z);s.GetRootLayer().subLayerPaths=['../controls004/'+v+'.usdc'];body=UsdGeom.Xformable(s.GetPrimAtPath('/World/Inspector'));body.ClearXformOpOrder();body.AddTranslateOp().Set(Gf.Vec3d(*row['body_state']['actual_position_m']));q=row['body_state']['actual_quaternion_wxyz'];body.AddOrientOp().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])));camera=UsdGeom.Camera.Define(s,'/World/Inspector/PortNavigationCamera');k=row['intrinsics'];camera.CreateFocalLengthAttr(.16);camera.CreateHorizontalApertureAttr(.16*k['width']/k['fx']);camera.CreateVerticalApertureAttr(.16*k['height']/k['fy']);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,1000000));world=np.eye(4);world[:3,:3]=np.asarray(row['camera_to_world_rotation']).T;world[3,:3]=row['camera_position_m'];parent=np.asarray(UsdGeom.Xformable(camera.GetPrim().GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()));UsdGeom.Xformable(camera).MakeMatrixXform().Set(Gf.Matrix4d(*(world@np.linalg.inv(parent)).reshape(-1).tolist()));s.SetDefaultPrim(s.GetPrimAtPath('/World'));s.GetRootLayer().Save();assert UsdGeom.GetStageMetersPerUnit(s)==1.0 and UsdGeom.GetStageUpAxis(s)==UsdGeom.Tokens.z;k=row['intrinsics'];w,h=k['width'],k['height'];rc=np.asarray(row['camera_to_world_rotation']);pos=np.asarray(row['camera_position_m']);view=dict(position=pos.tolist(),look_at=(pos-rc[:,2]).tolist(),up=rc[:,1].tolist(),focal_length_mm=16,horizontal_aperture_mm=16*w/k['fx'],vertical_aperture_mm=16*h/k['fy'])
        scene=M.extract(file);renderer=M.Renderer(scene,torch.device('cuda'));result=renderer.render(view,w,h,.01,1000000);dest=out/v/f'capture_{i:06d}';dest.mkdir(parents=True);hdr=np.asarray(result['HdrColor']);assert np.isfinite(hdr).all();np.save(dest/'HdrColor.npy',hdr);np.save(dest/'distance_to_camera.npy',result['distance_to_camera']);np.save(dest/'semantic_id.npy',result['semantic_id']);x=np.maximum(hdr[...,:3]*gain,0);x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);rgb=np.clip(np.rint(x*255),0,255).astype(np.uint8);Image.fromarray(rgb).save(dest/'rgb.png')
        if not task['fixture']:
            target=np.full((h,w),255,dtype=np.uint8);target[result['semantic_id']==0]=0
            for name,cid in scene['classes'].items():
                if name in fine:target[result['semantic_id']==cid]=ids[fine[name]]
                else:assert name.lower()=='unlabelled',name
            Image.fromarray(target).save(dest/'component_ids.png')
        record=dict(**task,meters_per_unit=UsdGeom.GetStageMetersPerUnit(s),up_axis=str(UsdGeom.GetStageUpAxis(s)),physical_units_match_source=True,linear_HDR_finite=True,wall_seconds=time.monotonic()-start,scene_sha256=sha(file),lights=scene['lights'],GPU_timing=result['timing'],files={p.name:dict(path=p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in dest.iterdir()});manifest['frames'].append(record);save('MANIFEST.json',manifest);del scene,renderer,result,hdr;gc.collect();torch.cuda.empty_cache()
    manifest['completed']=True;manifest['completed_utc']=datetime.now(timezone.utc).isoformat();save('MANIFEST.json',manifest);save('status.json',dict(state='complete',frames=len(tasks)));print(json.dumps(dict(completed=True,frames=len(tasks))))
except BaseException as e:save('status.json',dict(state='failed',error=type(e).__name__+': '+str(e),no_automatic_retry=True));raise
