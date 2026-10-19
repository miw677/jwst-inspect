"""Actual original-flight camera/source/label checks on transferred mission batches.

Mission indices are joined to cohort134, never SPLIT85. Migrated first three
frames retain their original source identity. No model, scores, actor or FINAL.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));from independent_metrics012 import camera_check
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['compact-root','producer','cohort','initial-manifest','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--producer-sha256',required=True);a=p.parse_args();assert a.output.resolve().is_relative_to(HERE.resolve()) and sha(a.producer)==a.producer_sha256
    c=read(a.producer);cohort=read(a.cohort);old=read(a.initial_manifest);assert sha(a.cohort)==c['mission_cohort_sha256']=='355c3bfe3de4899b9435a3725b5c989f055879dcf0c25cd9533665a22cf73825';assert c['renderer_qualified'] and c['rendering']['PT_total_spp']==2048
    assert old['source_sha256']==c['source_parent_sha256'] and old['mission_cohort_sha256']==sha(a.cohort) and [f['capture_index'] for f in old['frames']]==[0,1,2]
    m=read(a.compact_root/'MANIFEST.json');assert m['mode']=='MISSION' and m['producer_contract_sha256']==a.producer_sha256 and m['mission_cohort_sha256']==sha(a.cohort);assert m['source_sha256']==c['rendering']['PT_source_sha256'] and m['scene_sha256']==c['rendering']['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2';assert m['meters_per_unit']==1 and m['up_axis']=='Z' and m['physics_inactive'];assert m['initial_effective_profile']==m['expected_effective_profile']==c['effective_profile']
    ids=[f['capture_index'] for f in m['frames']];assert ids==list(range(len(ids))) and len(ids)<=63;a.output.mkdir(parents=True,exist_ok=True);audited=[];pending=[]
    for f in m['frames']:
        i=f['capture_index'];pose=cohort['rows'][i];assert f['split']==pose['split']=='MISSION' and f['location_group']==pose['location_group'];assert f['target_spp']==f['effective_totalSpp']==2048 and f['effective_spp_per_frame']==32 and all(f[k]==c['effective_profile'] for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps'])
        if i<3:
            assert f['capture_instance_id']==c['original_paused_instance_id'] and f['capture_source_sha256']==c['source_parent_sha256'] and f['reused_completed_frame_without_rerender']
            assert all(f[k]==v for k,v in old['frames'][i].items()), 'Copied prefix is byte/metadata-identical apart from explicit migration provenance'
        else:assert f['capture_instance_id']==c['new_owned_instance_id'] and f['capture_source_sha256']==c['rendering']['PT_source_sha256'] and not f['reused_completed_frame_without_rerender']
        files={k:a.compact_root/r['path'] for k,r in f['files'].items() if not k.endswith('.npy')}
        if any(not p.exists() for p in files.values()):pending.append(i);continue
        record_sha=hashlib.sha256(json.dumps(f,sort_keys=True,separators=(',',':')).encode()).hexdigest();out=a.output/f'capture-{i:06d}.json'
        if out.exists():
            previous=read(out);assert previous['frame_record_sha256']==record_sha;audited.append(previous);continue
        for name,path in files.items():assert sha(path)==f['files'][name]['sha256'] and path.stat().st_size==f['files'][name]['bytes']
        rgb=np.asarray(Image.open(files['rgb.png']));gt=np.asarray(Image.open(files['GT/component_ids.png']));assert rgb.shape==(2056,2464,3) and rgb.dtype==np.uint8 and gt.shape==(2056,2464) and gt.dtype==np.uint8 and set(np.unique(gt)).issubset(set(range(10))|{255});camera=camera_check(f['camera_parameters'],pose);assert camera['original_tolerances_pass'];counts=np.bincount(gt.ravel(),minlength=256)
        r={'utc':datetime.now(timezone.utc).isoformat(),'capture_index':i,'frame_record_sha256':record_sha,'cohort_sha256':sha(a.cohort),'producer_sha256':a.producer_sha256,'source_sha256':f['capture_source_sha256'],'capture_instance_id':f['capture_instance_id'],'reused_without_rerender':f['reused_completed_frame_without_rerender'],'actual_original_camera_check':camera,'all_effective_profiles_match':True,'RGB_sha256':f['files']['rgb.png']['sha256'],'GT_sha256':f['files']['GT/component_ids.png']['sha256'],'class_counts':counts[:10].tolist(),'ignore_pixels':int(counts[255]),'RGB_exactly_black':bool(not rgb.any()),'RGB_nonzero_fraction':float(np.any(rgb>0,axis=2).mean()),'raw_checks_pending':True,'paired_raster_and_model_predictions_pending':True,'qualified_actor_replay':False};out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');audited.append(r)
    result={'utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':sha(a.compact_root/'MANIFEST.json'),'frames_observed':len(ids),'frames_checked':len(audited),'transfer_pending':pending,'all63_PT_compact_complete':bool(m['completed'] and ids==list(range(63)) and len(audited)==63),'raw_and_paired_raster_and_prediction_review_required':True,'models_scores_actor_or_FINAL_consumed':False,'qualified_actor_replay':False};(a.output/'PROGRESS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
