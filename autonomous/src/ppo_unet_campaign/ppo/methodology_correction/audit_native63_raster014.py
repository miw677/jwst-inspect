"""Actual original63 raster camera/compact/raw checks, no models or FINAL reads."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
NODE=HERE.parents[1]/'perception/methodology-correction-001'
sys.path.insert(0,str(HERE))
from audit_final_captures014 import raster_camera,audit_raw,checked,sha,read,ref

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['compact-root','wrappers','archive','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--producer-sha256',required=True);a=p.parse_args()
    assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    producer=NODE/'MISSION-RASTER-PRODUCER-134.json';cohort=NODE/'MISSION-COHORT-134.json'
    assert sha(producer)==a.producer_sha256
    c=read(producer);poses=read(cohort)['rows'];m=read(a.compact_root/'MANIFEST.json')
    assert sha(cohort)==c['mission_cohort_sha256']==m['mission_cohort_sha256']=='355c3bfe3de4899b9435a3725b5c989f055879dcf0c25cd9533665a22cf73825'
    assert m['producer_contract_sha256']==sha(producer) and m['source_sha256']==c['renderer_source_sha256']
    assert m['published_source_sha256']==c['published_source_sha256']
    assert m['scene_sha256']==c['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2'
    assert m['completed'] and m['mode']=='MISSION' and len(poses)==63
    assert [f['capture_index'] for f in m['frames']]==list(range(63))
    rows=[]
    for f,pose in zip(m['frames'],poses):
        i=f['capture_index'];assert i==pose['capture_index'] and f['split']==pose['split']=='MISSION'
        assert f['location_group']==pose['location_group'] and f['meters_per_unit']==1 and f['up_axis']=='Z'
        wrapper=a.wrappers/f'space_supported-{i:06d}.usda';assert sha(wrapper)==f['scene_sha256']
        camera=raster_camera(wrapper,pose)
        for key in f['files']:
            if not key.endswith('.npy'):checked(a.compact_root,f,key)
        rgb=np.asarray(Image.open(checked(a.compact_root,f,'rgb.png')));gt=np.asarray(Image.open(checked(a.compact_root,f,'component_ids.png')))
        assert rgb.shape==(2056,2464,3) and gt.shape==(2056,2464) and rgb.dtype==gt.dtype==np.uint8
        assert set(np.unique(gt)).issubset(set(range(10))|{255})
        rows.append(dict(capture_index=i,camera=camera,RGB_sha256=f['files']['rgb.png']['sha256'],GT_sha256=f['files']['component_ids.png']['sha256'],class_counts=np.bincount(gt.ravel(),minlength=256)[:10].tolist(),ignore_pixels=int((gt==255).sum()),exactly_black=bool(not rgb.any()),all_pixels_retained=True))
    raw=audit_raw(a.archive,a.compact_root,m,'raster')
    result=dict(utc=datetime.now(timezone.utc).isoformat(),all63_raster_original_camera_units_compact_checks_pass=True,
        all189_raster_raw_arrays_pass=True,all63_full_raster_RGB_encodings_within_original_one_count=True,
        frames=rows,raw=raw,producer=ref(producer),cohort=ref(cohort),manifest=ref(a.compact_root/'MANIFEST.json'),
        PT_pairing_visual_and_model_predictions_require_separate_review=True,qualified_actor_replay=False,
        no_models_FINAL_inference_fit_or_new_flight=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),sha256=sha(a.output),all63_raster_technical_pass=True)))
if __name__=='__main__':main()
