from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,time,os,sys,shutil
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['MISSION'],required=True);p.add_argument('--producer-sha256',required=True);a=p.parse_args();root=Path('/root/methodology-correction-20261019');sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();producer=root/'MISSION-PT-PRODUCER-160.json';assert sha(producer)==a.producer_sha256;contract=json.loads(producer.read_bytes());assert contract['renderer_qualified'] is True
q=root/contract['qualification']['path'];assert sha(q)==contract['qualification']['sha256'] and json.loads(q.read_bytes())['renderer_qualified'] is True
assert sha(Path(__file__))==contract['rendering']['PT_source_sha256'];assert sha(root/'SPLIT.json')==contract['split_sha256'];assert sha(root/'MISSION-COHORT-134.json')==contract['mission_cohort_sha256'];rows=json.loads((root/'MISSION-COHORT-134.json').read_bytes())['rows'];initial=json.loads((root/'INITIAL-MISSION-160.json').read_bytes());assert initial['source_sha256']=='4bc60e8ad68d240b139adf8de1ab0c30041ba52b412b4e8bdc0706d208b31f15' and initial['mission_cohort_sha256']==contract['mission_cohort_sha256'];assert [f['capture_index'] for f in initial['frames']]==[0,1,2];selected=rows[3:];assert len(selected)==60;variant='space_supported';assert contract['rendering']['PT_total_spp']==2048 and sha(root/'inputs/controls004/space_supported.usdc')==contract['rendering']['scene_sha256']
if a.mode=='FINAL':
 permit=json.loads((root/'FINAL-PERMIT033.json').read_bytes());assert permit['PT_producer_contract_sha256']==sha(producer);f=root/'ALL-MODELS-FROZEN120.json';assert sha(f)==permit['all_models_freeze_sha256'];freeze=json.loads(f.read_bytes());assert len(freeze['models'])==permit['model_count'] and freeze['all_equal_updates'] and freeze['FINAL_images_GT_scores_opened']==0
assert datetime.now(timezone.utc)<datetime.fromisoformat(contract['experiment_freeze_latest_utc'].replace('Z','+00:00'))
out=root/'mission-pt134';assert not out.exists();out.mkdir(parents=True)
initial_records=[]
for old in initial['frames']:
    assert all(old[k]==contract['effective_profile'] for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps']) and old['camera_validation']['passed']
    for ref in old['files'].values():
        src=root/'initial-mission160/mission-pt134'/ref['path'];assert src.stat().st_size==ref['bytes'] and sha(src)==ref['sha256'];dest=out/ref['path'];assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    copied=dict(old);copied.update(capture_instance_id=56718928,capture_source_sha256=initial['source_sha256'],reused_completed_frame_without_rerender=True,wall_includes_sameGPU_contention=True);initial_records.append(copied)
runtime=json.loads((root/'pt-runtime162/READY.json').read_bytes());assert runtime['actual_graphics_frame_nonzero'];assert tuple(map(int,runtime['actual_driver'].split('.')))>=(595,91,7)
sys.path.insert(0,str(root/'code001'));os.environ['OMNI_KIT_ALLOW_ROOT']='1'
def save(n,v):
    p=out/n;t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2));t.replace(p)
save('status.json',dict(state='starting',variant=variant));from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'PathTracing','multi_gpu':False})
try:
    import numpy as np,carb,omni.usd,omni.timeline,omni.replicator.core as rep
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    from PIL import Image
    from camera_checks import serial,validate_camera_parameters
    from gt_tools import write_component_gt
    fixture=False;file=root/'inputs/controls004'/(variant+'.usdc');context=omni.usd.get_context();context.open_stage(str(file));app.update();stage=context.get_stage();assert stage;assert UsdGeom.GetStageMetersPerUnit(stage)==1.0 and UsdGeom.GetStageUpAxis(stage)==UsdGeom.Tokens.z
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        stage.SetStartTimeCode(0);stage.SetEndTimeCode(100000);stage.SetTimeCodesPerSecond(60)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    camera_path='/World/Camera' if fixture else '/World/Inspector/PortNavigationCamera';resolution=(384,128) if fixture else (rows[0]['intrinsics']['width'],rows[0]['intrinsics']['height']);settings=carb.settings.get_settings()
    if not fixture:
        camera=UsdGeom.Camera.Define(stage,camera_path);k=rows[0]['intrinsics'];camera.CreateFocalLengthAttr(.16);camera.CreateHorizontalApertureAttr(.16*k['width']/k['fx']);camera.CreateVerticalApertureAttr(.16*k['height']/k['fy']);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,1000000))
    config={'/rtx/rendermode':'PathTracing','/renderer/multiGpu/enabled':False,'/rtx/pathtracing/spp':32,'/rtx/pathtracing/maxBounces':8,'/rtx/pathtracing/maxSpecularAndTransmissionBounces':8,'/rtx/pathtracing/optixDenoiser/enabled':True,'/rtx/pathtracing/optixDenoiser/blendFactor':0.0,'/rtx/pathtracing/optixDenoiser/temporalMode/enabled':False,'/rtx/pathtracing/optixDenoiser/AOV':True,'/rtx/pathtracing/optixDenoiser/invocationMode':0,'/rtx/pathtracing/adaptiveSampling/enabled':False,'/rtx/pathtracing/cached/enabled':False,'/rtx/pathtracing/lightcache/cached/enabled':False,'/rtx/pathtracing/fireflyFilter/enabled':False,'/rtx/resetPtAccumOnAnimTimeChange':False,'/rtx/pathtracing/aa/op':0,'/rtx/pathtracing/aa/filterRadius':1.,'/rtx/post/aa/op':0,'/rtx/post/dlss/execMode':0,'/rtx/post/tonemap/op':1,'/rtx/post/tonemap/enableSrgbToGamma':False,'/rtx/post/tonemap/filmIso':100.,'/rtx/post/tonemap/fNumber':5.,'/rtx/post/tonemap/cameraShutter':50.,'/rtx/post/tonemap/exposureTime':.02,'/rtx/post/tonemap/responsivity':1.1026709079742432,'/rtx/post/tonemap/whiteScale':1.,'/rtx/post/tonemap/maxWhiteLuminance':1.,'/rtx/post/tonemap/cm2Factor':1.,'/rtx/post/tonemap/dither':0.,'/rtx/post/histogram/enabled':False,'/rtx/post/tonemap/ocio/enabled':False,'/rtx/post/colorcorr/enabled':False,'/rtx/post/colorgrad/enabled':False,'/rtx/post/bloom/enabled':False,'/rtx/post/dof/enabled':False}
    for k,v in config.items():settings.set(k,v)
    product=rep.create.render_product(camera_path,resolution);annotators={n:rep.AnnotatorRegistry.get_annotator(n,init_params={'colorize':True}) if n=='semantic_segmentation' else rep.AnnotatorRegistry.get_annotator(n) for n in ['rgb','HdrColor','CameraParams','semantic_segmentation','distance_to_camera']}
    for ann in annotators.values():ann.attach([product])
    for _ in range(2000):
        app.update()
        if context.get_stage_loading_status()[2]==0:break
    else:raise RuntimeError('Dependency load exceeded bound')
    timeline=omni.timeline.get_timeline_interface();rep.orchestrator.set_capture_on_play(False);timeline.play();timeline.commit();t0=timeline.get_current_time();manifest=dict(source_sha256=sha(Path(__file__)),variant=variant,scene_sha256=sha(file),mode=a.mode,producer_contract_sha256=sha(producer),split_sha256=sha(root/'SPLIT.json'),configuration={k:serial(settings.get(k)) for k in config},source_configuration=config,fixture=fixture,frames=initial_records,completed=False,physics_inactive=True,meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),up_axis=str(UsdGeom.GetStageUpAxis(stage)),encoding='Unchanged exposure then fixed HDR Reinhard+sRGB002; no image-dependent changes')
    expected=contract['effective_profile']
    def profile():
        actual={k:serial(settings.get(k)) for k in expected};assert actual==expected,dict(expected=expected,actual=actual);return actual
    manifest['runtime_migration']=dict(first_completed_frame_reused=3,remaining60_new_worker=56760237,actual_new_driver=runtime['actual_driver'],parent_algorithm_source_sha256=initial['source_sha256'],one_contention_attempt_preserved=True);manifest['mission_cohort_sha256']=sha(root/'MISSION-COHORT-134.json');manifest['expected_effective_profile']=expected;manifest['initial_effective_profile']=profile();manifest['component_HDR_convergence_not_claimed']=True
    for i in [r['capture_index'] for r in selected]:
        if not fixture:
            row=rows[i]
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                body=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Inspector'));body.ClearXformOpOrder();body.AddTranslateOp().Set(Gf.Vec3d(*row['body_state']['actual_position_m']));q=row['body_state']['actual_quaternion_wxyz'];body.AddOrientOp().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])));camera=UsdGeom.Camera(stage.GetPrimAtPath(camera_path));world=np.eye(4);world[:3,:3]=np.asarray(row['camera_to_world_rotation']).T;world[3,:3]=row['camera_position_m'];parent=np.asarray(UsdGeom.Xformable(camera.GetPrim().GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()));UsdGeom.Xformable(camera).MakeMatrixXform().Set(Gf.Matrix4d(*(world@np.linalg.inv(parent)).reshape(-1).tolist()))
        for repeat,target in enumerate([contract['rendering']['PT_total_spp']]):
            start=time.monotonic();save('status.json',dict(state='running',capture_index=i,target=target,repeat=repeat));settings.set('/rtx/pathtracing/spp',1);settings.set('/rtx/pathtracing/totalSpp',target);settings.set('/rtx/pathtracing/spp',32)
            before=profile()
            for _ in range(target//32+4):rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=False,wait_for_render=True)
            assert timeline.get_current_time()==t0;parameters=serial(annotators['CameraParams'].get_data());assert parameters['metersPerSceneUnit']==1.0;validation=None
            if not fixture:
                with np.errstate(divide='ignore',invalid='ignore'):validation=validate_camera_parameters(parameters,np.asarray(row['camera_position_m']),np.asarray(row['camera_to_world_rotation']),row['intrinsics'])
                assert validation['passed'],validation
            at_capture=profile()
            dest=out/f'capture_{i:06d}'/f'spp{target}-repeat{repeat}';dest.mkdir(parents=True);hdr=np.array(annotators['HdrColor'].get_data(),dtype=np.float32,copy=True);assert np.isfinite(hdr).all();np.save(dest/'HdrColor.npy',hdr);np.save(dest/'distance_to_camera.npy',np.asarray(annotators['distance_to_camera'].get_data()));rgb=np.asarray(annotators['rgb'].get_data());Image.fromarray(rgb[...,:3]).save(dest/'original_rgb.png');x=np.maximum(hdr[...,:3],0);x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);Image.fromarray(np.clip(np.rint(x*255),0,255).astype(np.uint8)).save(dest/'rgb.png')
            if not fixture:
                gt=dest/'GT';gt.mkdir();seg=annotators['semantic_segmentation'].get_data();write_component_gt(gt,seg['data'],seg['info']['idToLabels'],frame_id=i,resolution=resolution)
            for _ in range(4):rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=False,wait_for_render=True)
            extra=np.asarray(annotators['HdrColor'].get_data());delta=float(np.mean(np.abs(extra[...,:3]-hdr[...,:3])));counter={k:serial(settings.get(k)) for k in ['/rtx/pathtracing/currentSpp','/rtx/pathtracing/accumulatedSpp','/rtx/pathtracing/numSamples']};record=dict(effective_before_steps=before,effective_at_capture=at_capture,effective_after_extra_steps=profile(),capture_index=i,split=row['split'],location_group=row['location_group'],target_spp=target,repeat=repeat,render_steps=target//32+8,effective_spp_per_frame=settings.get('/rtx/pathtracing/spp'),effective_totalSpp=settings.get('/rtx/pathtracing/totalSpp'),independent_completed_counter=counter,extra4steps_HDR_MAE=delta,camera_validation=validation,camera_parameters=parameters,wall_seconds=time.monotonic()-start,files={p.relative_to(dest).as_posix():dict(path=p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in dest.rglob('*') if p.is_file()});record.update(capture_instance_id=56760237,capture_source_sha256=sha(Path(__file__)),capture_driver=runtime['actual_driver'],reused_completed_frame_without_rerender=False);manifest['frames'].append(record);save('MANIFEST.json',manifest)
    manifest.update(completed=True,completed_utc=datetime.now(timezone.utc).isoformat());save('MANIFEST.json',manifest);save('status.json',dict(state='complete',frames=len(manifest['frames'])));print(json.dumps(dict(completed=True,variant=variant,frames=len(manifest['frames']))))
except BaseException as e:save('status.json',dict(state='failed',error=type(e).__name__+': '+str(e),no_automatic_retry=True));raise
finally:app.close()
