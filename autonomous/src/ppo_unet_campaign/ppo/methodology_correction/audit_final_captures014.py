"""Independent held-out20 camera/pixel/raw checks after actual audited model freezes.

No model inference, tuning or label repair. Raw arrays are streamed from their
retained archives. This is technical input QA, separate from mask recounts.
"""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import argparse,ast,hashlib,io,json,sys,tarfile
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
NODE=HERE.parents[1]/'perception/methodology-correction-001'
sys.path.insert(0,str(HERE))
from independent_metrics012 import camera_check

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def stamp(s):return datetime.fromisoformat(s.replace('Z','+00:00'))

def producer_guard(source,launch,expected_sha):
    assert sha(source)==expected_sha
    text=source.read_text(encoding='utf-8');tree=ast.parse(text)
    guards=[n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
            and isinstance(n.test.left,ast.Attribute) and n.test.left.attr=='mode'
            and isinstance(n.test.left.value,ast.Name) and n.test.left.value.id=='a'
            and len(n.test.comparators)==1 and isinstance(n.test.comparators[0],ast.Constant)
            and n.test.comparators[0].value=='FINAL']
    assert len(guards)==1;guard=guards[0];segment=ast.get_source_segment(text,guard)
    assert all(token in segment for token in ['FINAL-PERMIT033.json','ALL-MODELS-FROZEN120.json','all_models_freeze_sha256','model_count','all_equal_updates','FINAL_images_GT_scores_opened'])
    outputs=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
             and n.func.attr=='mkdir' and isinstance(n.func.value,ast.Name) and n.func.value.id=='out']
    assert outputs and guard.end_lineno<min(outputs)
    receipt=read(launch);job=json.loads(receipt['stdout'])
    assert receipt['returncode']==0 and receipt['source_sha256']==job['source_sha256']==expected_sha
    assert 'FINAL' in job['args']
    return dict(source=ref(source),launch_receipt=ref(launch),permit_guard_precedes_output_creation=True,
                exact_guard_source=segment,actual_PID=job['pid'],actual_generation_start_timestamp_not_in_launch=True)
def checked(base,frame,key):
    r=frame['files'][key];q=PurePosixPath(r['path']);assert not q.is_absolute() and '..' not in q.parts
    p=base.joinpath(*q.parts);assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes'];return p

def raster_camera(wrapper,pose):
    sys.path.insert(0,str(HERE/'.runtime'))
    from pxr import Sdf,Gf
    layer=Sdf.Layer.FindOrOpen(str(wrapper));assert layer.pseudoRoot.GetInfo('metersPerUnit')==1 and layer.pseudoRoot.GetInfo('upAxis')=='Z'
    body=layer.GetPrimAtPath('/World/Inspector');cam=layer.GetPrimAtPath('/World/Inspector/PortNavigationCamera')
    t=body.attributes['xformOp:translate'].default;q=body.attributes['xformOp:orient'].default
    bt=Gf.Matrix4d(1);bt.SetRotate(Gf.Quatd(float(q.GetReal()),Gf.Vec3d(*q.GetImaginary())));bt.SetTranslateOnly(Gf.Vec3d(*t))
    actual=np.asarray(cam.attributes['xformOp:transform'].default)@np.asarray(bt)
    expected=np.eye(4);expected[:3,:3]=np.asarray(pose['camera_to_world_rotation']).T;expected[3,:3]=pose['camera_position_m']
    error=float(np.abs(actual-expected).max());assert error<1e-6
    k=pose['intrinsics'];fl=cam.attributes['focalLength'].default;ha=cam.attributes['horizontalAperture'].default;va=cam.attributes['verticalAperture'].default
    pixel_error=max(abs(fl*k['width']/ha-k['fx']),abs(fl*k['height']/va-k['fy']));assert pixel_error<.002
    return dict(wrapper_sha256=sha(wrapper),world_camera_matrix_max_error=error,intrinsic_pixel_error=pixel_error,units_one_metre_Z_up=True)

def audit_raw(archive,base,manifest,role):
    if manifest['mode']=='FINAL':prefix='pt-data117/FINAL/' if role=='pt' else 'raster-data071/FINAL/'
    else:
        assert manifest['mode']=='MISSION' and role=='raster'
        prefix='mission-raster134/'
    expected={prefix+r['path']:(f,key,r) for f in manifest['frames'] for key,r in f['files'].items() if key.endswith('.npy')}
    records=[];seen=set();members=None;all_seen=set()
    with tarfile.open(archive,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():continue
            q=PurePosixPath(entry.name);assert not q.is_absolute() and '..' not in q.parts
            data=tar.extractfile(entry).read()
            if entry.name=='MEMBERS.json':
                rows=json.loads(data)['files'];members={r['path']:r for r in rows};assert len(members)==len(rows);continue
            assert members is not None and entry.name in members
            mr=members[entry.name];digest=hashlib.sha256(data).hexdigest();assert digest==mr['sha256'] and len(data)==mr['bytes'];all_seen.add(entry.name)
            if not entry.name.endswith('.npy'):
                assert entry.name==prefix+'MANIFEST.json' and json.loads(data)==manifest;continue
            assert entry.name in expected and entry.name not in seen
            frame,key,r=expected[entry.name];assert digest==r['sha256'] and len(data)==r['bytes']
            arr=np.load(io.BytesIO(data),allow_pickle=False);del data
            gtkey='GT/component_ids.png' if role=='pt' else 'component_ids.png'
            gt=np.asarray(Image.open(checked(base,frame,gtkey)));fg=(gt>0)&(gt<10)
            record=dict(capture_index=frame['capture_index'],role=role,key=key,sha256=digest,shape=list(arr.shape),dtype=str(arr.dtype))
            if key=='HdrColor.npy':
                assert arr.shape==(2056,2464,4) and np.isfinite(arr).all()
                rgb=np.asarray(Image.open(checked(base,frame,'rgb.png')))
                x=np.maximum(arr[...,:3] if role=='pt' else arr[...,:3].astype(np.float64)*manifest['gain'],0)
                x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055)
                enc=np.clip(np.rint(x*255),0,255).astype(np.uint8)
                error=int(np.abs(enc.astype(np.int16)-rgb.astype(np.int16)).max())
                assert error==(0) if role=='pt' else error<=1
                record.update(all_HDR_finite=True,full_fixed_RGB_encoding_max_error_counts=error)
            elif key=='distance_to_camera.npy':
                assert arr.shape==gt.shape and np.isfinite(arr[fg]).all() and np.all(arr[fg]>0)
                record['all_foreground_depth_finite_positive']=True
            else:
                assert role=='raster' and key=='semantic_id.npy' and arr.shape==gt.shape
                record['unique_raw_semantic_ids']=np.unique(arr).tolist()
            records.append(record);seen.add(entry.name);print(manifest['mode'],'raw',role,frame['capture_index'],key,flush=True)
        assert seen==set(expected) and all_seen==set(members)
    assert len(records)==len(manifest['frames'])*(2 if role=='pt' else 3)
    return dict(archive=ref(archive),raw_arrays_checked=len(records),records=records,all_archive_members_verified=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['all-freeze','permit','training-audit','pt-root','raster-root','raster-wrappers','pt-raw','raster-raw','output']:
        p.add_argument('--'+name,type=Path,required=True)
    for name in ['freeze-sha256','permit-sha256','training-audit-sha256']:p.add_argument('--'+name,required=True)
    a=p.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    # These actual non-pixel gates are checked before opening any FINAL manifest/image.
    assert sha(a.all_freeze)==a.freeze_sha256 and sha(a.permit)==a.permit_sha256 and sha(a.training_audit)==a.training_audit_sha256
    freeze=read(a.all_freeze);permit=read(a.permit);audit=read(a.training_audit)
    assert audit['all_model_freeze_sha256']==permit['all_models_freeze_sha256']==a.freeze_sha256
    assert audit['all_selected_models_frozen_before_model_deadline'] and audit['CPU_only_no_inference']
    assert freeze['all_equal_updates'] and freeze['FINAL_images_GT_scores_opened']==0
    assert permit['models_and_all_settings_frozen_before_FINAL'] and permit['FINAL_outputs_previously_opened']==0
    assert permit['model_count']==len(freeze['models'])==len(audit['models'])
    assert stamp(freeze['frozen_utc'])<=stamp(permit['frozen_utc']) and all(m['updates']==1950 and m['epochs']==30 for m in freeze['models'])
    assert all(stamp(m['frozen_utc'])<stamp(permit['frozen_utc']) for m in freeze['models'])
    producer=NODE/'PT-DATA-PRODUCER-117.json';rproducer=NODE/'RASTER-FINAL-PRODUCER-121.json';split=NODE/'SPLIT.json'
    c=read(producer);rc=read(rproducer);s=read(split)
    assert sha(producer)==permit['PT_producer_contract_sha256'] and sha(rproducer)==permit['raster_producer_contract_sha256']
    assert sha(split)==c['split_sha256']==rc['split_sha256']=='8bdc13d05c6899167b1db81a0144a20652613955fcd87427453c5be0f187c707'
    pm=read(a.pt_root/'MANIFEST.json');rm=read(a.raster_root/'MANIFEST.json')
    for m,contract in [(pm,c),(rm,rc)]:
        assert m['completed'] and m['mode']=='FINAL' and [f['capture_index'] for f in m['frames']]==list(range(85,105))
        assert m['split_sha256']==sha(split) and m['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2'
    assert pm['producer_contract_sha256']==sha(producer) and rm['producer_contract_sha256']==sha(rproducer)
    assert pm['source_sha256']==c['rendering']['PT_source_sha256'] and rm['source_sha256']==rc['renderer_source_sha256']
    guards=[producer_guard(NODE/'render_PT_data117.remote.py',NODE/'PT-FINAL117-launch130/receipt.json',pm['source_sha256']),
            producer_guard(NODE/'render_raster_FINAL121.remote.py',NODE/'raster-FINAL121-launch130/receipt.json',rm['source_sha256'])]
    assert pm['meters_per_unit']==1 and pm['up_axis']=='Z' and pm['physics_inactive']
    frames=[]
    for pf,rf,pose in zip(pm['frames'],rm['frames'],s['rows'][85:105]):
        i=pose['capture_index'];assert pf['capture_index']==rf['capture_index']==i
        assert pf['split']==rf['split']==pose['split']=='FINAL' and pf['location_group']==rf['location_group']==pose['location_group']
        assert pf['target_spp']==pf['effective_totalSpp']==2048 and all(pf[k]==c['effective_profile'] for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps'])
        camera=camera_check(pf['camera_parameters'],pose);assert camera['original_tolerances_pass']
        wrapper=a.raster_wrappers/f'space_supported-{i:06d}.usda';assert sha(wrapper)==rf['scene_sha256'];rcheck=raster_camera(wrapper,pose)
        assert rf['meters_per_unit']==1 and rf['up_axis']=='Z'
        for base,f in [(a.pt_root,pf),(a.raster_root,rf)]:
            for key in f['files']:
                if not key.endswith('.npy'):checked(base,f,key)
        pt=np.asarray(Image.open(checked(a.pt_root,pf,'rgb.png')));r=np.asarray(Image.open(checked(a.raster_root,rf,'rgb.png')))
        gt=np.asarray(Image.open(checked(a.pt_root,pf,'GT/component_ids.png')));rg=np.asarray(Image.open(checked(a.raster_root,rf,'component_ids.png')))
        assert pt.shape==r.shape==(2056,2464,3) and gt.shape==rg.shape==(2056,2464)
        assert pt.dtype==r.dtype==gt.dtype==rg.dtype==np.uint8 and set(np.unique(gt)).issubset(set(range(10))|{255})
        frames.append(dict(capture_index=i,PT_camera=camera,raster_camera=rcheck,PT_RGB_sha256=pf['files']['rgb.png']['sha256'],raster_RGB_sha256=rf['files']['rgb.png']['sha256'],shared_GT_sha256=pf['files']['GT/component_ids.png']['sha256'],native_GT_mismatch_pixels=int((gt!=rg).sum()),class_counts=np.bincount(gt.ravel(),minlength=256)[:10].tolist(),ignore_pixels=int((gt==255).sum()),PT_exactly_black=bool(not pt.any()),raster_exactly_black=bool(not r.any()),all_pixels_retained=True))
    raw_pt=audit_raw(a.pt_raw,a.pt_root,pm,'pt');raw_r=audit_raw(a.raster_raw,a.raster_root,rm,'raster')
    result=dict(utc=datetime.now(timezone.utc).isoformat(),all20_camera_profile_units_compact_checks_pass=True,
        all100_raw_arrays_pass=True,all20_full_PT_RGB_encodings_exact=True,all20_full_raster_RGB_encodings_within_original_one_count=True,
        no_frame_class_or_disagreement_exclusions=True,frames=frames,PT_raw=raw_pt,raster_raw=raw_r,
        all_models_freeze=ref(a.all_freeze),FINAL_permit=ref(a.permit),independent_training_audit=ref(a.training_audit),
        PT_manifest=ref(a.pt_root/'MANIFEST.json'),raster_manifest=ref(a.raster_root/'MANIFEST.json'),
        generation_gate_opened_utc=permit['frozen_utc'],actual_generation_started_utc=None,
        actual_generation_start_availability='not_recorded',every_selected_model_frozen_before_gate=True,
        executed_FINAL_producer_guards=guards,executed_auditor_source=ref(Path(__file__)),
        visual_and_mask_recount_review_separate=True,model_inference_or_selection_or_new_flight=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),sha256=sha(a.output),all20_technical_pass=True)))
if __name__=='__main__':main()
