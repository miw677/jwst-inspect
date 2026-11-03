"""Independent incremental TRAIN/DEV compact checks, then final data binding.

Processes complete transferred frames only; existing receipts are immutable.
No fitting/qualification approval, inference or FINAL access. Raw HDR/depth
checks remain a separate streamed pass and must not be inferred from compact.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;BASE=HERE.parents[1];NODE=BASE/'perception/methodology-correction-001'
sys.path.insert(0,str(HERE));from independent_metrics012 import camera_check
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compact-root',type=Path,required=True);p.add_argument('--producer',type=Path,required=True);p.add_argument('--producer-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert a.output.resolve().is_relative_to(HERE.resolve());assert sha(a.producer)==a.producer_sha256
    producer=read(a.producer);assert producer['renderer_qualified'] is True and producer['rendering']['PT_total_spp']==2048
    assert producer['rendering']['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2'
    split_path=NODE/'SPLIT.json';assert sha(split_path)==producer['split_sha256'];split=read(split_path)
    manifest_path=a.compact_root/'MANIFEST.json';m=read(manifest_path);assert m['mode']=='TRAIN-DEV' and m['producer_contract_sha256']==a.producer_sha256 and m['split_sha256']==sha(split_path)
    assert m['scene_sha256']==producer['rendering']['scene_sha256'] and m['source_sha256']==producer['rendering']['PT_source_sha256'] and m['meters_per_unit']==1 and m['up_axis']=='Z' and m['physics_inactive']
    assert m['expected_effective_profile']==producer['effective_profile']==m['initial_effective_profile']
    expected=producer['effective_profile'];assert expected['/rtx/post/aa/op']==3 and expected['/rtx/pathtracing/optixDenoiser/enabled'] and expected['/rtx/pathtracing/optixDenoiser/AOV'] and expected['/rtx/pathtracing/optixDenoiser/blendFactor']==0
    assert expected['/rtx/pathtracing/optixDenoiser/temporalMode/enabled'] is False and expected['/rtx/pathtracing/optixDenoiser/invocationMode']==0 and expected['/rtx/pathtracing/fireflyFilter/enabled'] is False
    raster=read(HERE/'RASTER85-COMPACT-CHECK-009.json');raster_root=NODE/'raster071-compact-recovery079/retained/raster-data071/TRAIN-DEV/space_supported';ray_ref=read(HERE/'TRAINDEV-RAY-REFERENCE-008.json')
    ids=[r['capture_index'] for r in m['frames']];assert len(set(ids))==len(ids) and ids==list(range(len(ids))) and len(ids)<=85
    a.output.mkdir(parents=True,exist_ok=True);pending=[];audited=[];new=0
    for f in m['frames']:
        i=f['capture_index'];assert 0<=i<85;pose=split['rows'][i];assert f['split']==pose['split'] and f['location_group']==pose['location_group']
        assert f['target_spp']==f['effective_totalSpp']==2048 and f['effective_spp_per_frame']==32
        assert all(f[key]==expected for key in ['effective_before_steps','effective_at_capture','effective_after_extra_steps'])
        paths={name:a.compact_root/ref['path'] for name,ref in f['files'].items() if not name.endswith('.npy')}
        if any(not path.is_file() for path in paths.values()):pending.append(i);continue
        # Compare immutable complete frame record across cumulative manifests.
        record_hash=hashlib.sha256(json.dumps(f,sort_keys=True,separators=(',',':')).encode()).hexdigest();out=a.output/f'capture-{i:06d}.json'
        if out.exists():
            old=read(out);assert old['frame_record_sha256']==record_hash;audited.append(old);continue
        for name,path in paths.items():assert sha(path)==f['files'][name]['sha256'] and path.stat().st_size==f['files'][name]['bytes']
        image=Image.open(paths['rgb.png']);assert image.mode=='RGB';rgb=np.asarray(image);gt=np.asarray(Image.open(paths['GT/component_ids.png']))
        assert rgb.shape==(2056,2464,3) and gt.shape==(2056,2464) and rgb.dtype==gt.dtype==np.uint8 and set(np.unique(gt)).issubset(set(range(10))|{255})
        camera=camera_check(f['camera_parameters'],pose);assert camera['original_tolerances_pass']
        rgp=raster_root/f'capture_{i:06d}/component_ids.png';r=next(r for r in raster['frames'] if r['capture_index']==i);assert sha(rgp)==r['GT_sha256'];rg=np.asarray(Image.open(rgp));mismatch=int((rg!=gt).sum())
        valid=(gt<10)&(rg<10);join=np.bincount(rg[valid].astype(np.int64)*10+gt[valid].astype(np.int64),minlength=100).reshape(10,10);counts=np.bincount(gt.ravel(),minlength=256);maximum=rgb.max(2);fg=(gt>0)&(gt<9);bg=gt==0
        rays=[]
        for ray in ray_ref['rows']:
            if ray['capture_index']!=i:continue
            got=int(gt[ray['row'],ray['column']]);rays.append({'column':ray['column'],'row':ray['row'],'expected_ID':ray['expected_family_id_if_no_other_occluder'],'PT_native_ID':got,'match':got==ray['expected_family_id_if_no_other_occluder'],'expected_target_only':ray['expected_target_only']})
        row={'utc':datetime.now(timezone.utc).isoformat(),'capture_index':i,'split':pose['split'],'location_group':pose['location_group'],'frame_record_sha256':record_hash,'producer_sha256':a.producer_sha256,
          'RGB_sha256':f['files']['rgb.png']['sha256'],'GT_sha256':f['files']['GT/component_ids.png']['sha256'],'camera':camera,'all_effective_profiles_match':True,'class_counts':counts[:10].tolist(),'ignore_pixels':int(counts[255]),
          'native_PT_raster_GT_mismatch_pixels':mismatch,'native_PT_raster_GT_mismatch_fraction':mismatch/gt.size,'raster_rows_PT_columns_native_label_join':join.tolist(),'PT_ignore_raster_valid':int(((gt==255)&(rg<10)).sum()),'raster_ignore_PT_valid':int(((rg==255)&(gt<10)).sum()),
          'RGB_exactly_black':bool(not maximum.any()),'RGB_exact_nonzero_fraction':float((maximum>0).mean()),'foreground_pixels':int(fg.sum()),'foreground_exact_black_pixels':int((fg&(maximum==0)).sum()),'background_pixels':int(bg.sum()),'background_bright_ge240_pixels':int((bg&(maximum>=240)).sum()),
          'mean_RGB_counts':rgb.mean((0,1)).tolist(),'per_class_nonzero_RGB_pixels':[int(((gt==c)&(maximum>0)).sum()) for c in range(10)],'CAD_rays':rays,'raw_checks_pending':['HdrColor.npy','distance_to_camera.npy'],
          'technical_exclusion_applied':False,'shared_GT_not_repaired_or_silently_selected':True,'main_training_qualified':False}
        out.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n',encoding='utf-8');new+=1;audited.append(row)
    complete=bool(m['completed'] and ids==list(range(85)) and len(audited)==85 and not pending)
    result={'utc':datetime.now(timezone.utc).isoformat(),'observed_manifest_sha256':sha(manifest_path),'manifest_completed':m['completed'],'producer_sha256':a.producer_sha256,'frames_observed':len(ids),'complete_frames_checked':len(audited),'new_frames_checked_this_pass':new,'frames_transfer_pending':pending,'all85_compact_checks_complete':complete,
      'native_GT_mismatch_pixels_total':sum(x['native_PT_raster_GT_mismatch_pixels'] for x in audited),'all_fixed_CAD_rays_checked':sum(len(x['CAD_rays']) for x in audited),'CAD_ray_semantic_mismatches':[{'capture_index':x['capture_index'],**r} for x in audited for r in x['CAD_rays'] if not r['match']],
      'raw_HDR_depth_and_encoding_checks_complete':False,'independent_image_feature_review_complete':False,'validated_shared_GT_data_freeze_complete':False,'main_training_qualified':False,
      'scope':'TRAIN/DEV only, immutable per-frame source checks. Native PT/rasterGT disagreements retained without exclusions or label repair; shared-reference disposition requires explicit data acceptance. Partial/compact success alone does not clear fitting.'}
    # Mutable progress is intentionally separate from immutable frame receipts.
    (a.output/'PROGRESS.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
