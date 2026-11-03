"""Bind model-domain/seed metadata from actual freezes to a qualified Node bridge.

Creates only root-owned contract wrappers. No rendering, inference, score/GT
file reads, actor execution or changes to the owner-supplied source contract.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,copy
HERE=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def checked(r):
    p=Path(r['path']);assert p.is_absolute() and p.is_file() and sha(p)==r['sha256'];return p
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-contract',type=Path,required=True);p.add_argument('--source-sha256',required=True);p.add_argument('--all-freeze',type=Path,required=True);p.add_argument('--all-freeze-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists();assert sha(a.source_contract)==a.source_sha256 and sha(a.all_freeze)==a.all_freeze_sha256
    c=copy.deepcopy(read(a.source_contract));f=read(a.all_freeze);assert c['schema']=='qualified-paired-predictions-native63-fixed-trace-v1' and c['qualified'] and c['models_frozen_before_final_scores'];assert f['all_equal_updates'] and f['FINAL_images_GT_scores_opened']==0;seeds=f['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and 1<=len(seeds)<=3
    owner_qualification=checked(c['renderer_qualification']);assert read(owner_qualification)['qualified'] is True
    # A word match in the owner's bridge is insufficient. Require the actual
    # full structured root camera/image disposition and bind every stream RGB.
    review_path=checked(c['independent_actual63_review']);review=read(review_path)
    assert review_path.resolve().is_relative_to(HERE.resolve())
    assert review['schema']=='i4-native63-paired-camera-input-acceptance-v1'
    assert review['decision']=='ACCEPT_ALL63_PAIRED_ORIGINAL_CAMERA_INPUTS_FOR_FIXED_TRACE_REPLAY'
    assert review['all63_pairs_accepted'] is True and review['capture_indices']==list(range(63))
    assert review['mission_cohort_sha256']==c['mission_cohort_sha256']=='355c3bfe3de4899b9435a3725b5c989f055879dcf0c25cd9533665a22cf73825'
    assert review['all_original_cameras_units_sources_profiles_raw_and_visual_checks_pass'] is True
    assert review['no_pose_substitution_or_pixel_exclusions'] is True
    assert review['same_camera_runtime_portability_views10_31_62_accepted'] is True
    reviewed={r['capture_index']:r for r in review['frames']};assert set(reviewed)==set(range(63)) and len(review['frames'])==63
    models={m['weights_sha256']:m for m in f['models']};assert len(models)==len(f['models'])==len(c['models'])==2*len(seeds)
    a.output.mkdir(parents=True);keys=[]
    qualification=a.output/'RENDERER-AND-CAMERA-QUALIFIED.json'
    qualification.write_text(json.dumps({'qualified':True,'scope':'Root-accepted paired original63 camera inputs for descriptive fixed-trace replay only','source_qualification':ref(owner_qualification),'independent_actual63_camera_review':ref(review_path),'no_GT_or_accuracy_values_added':True},indent=2)+'\n',encoding='utf-8')
    c['renderer_qualification']=ref(qualification)
    for m in c['models']:
        checked(m['weights']);checked(m['manifest']);original_path=checked(m['freeze']);original=read(original_path);source=models[m['weights']['sha256']];assert original['original_model_freeze']==source and original['all_models_freeze_sha256']==a.all_freeze_sha256
        assert original['frozen'] and original['weights_sha256']==m['weights']['sha256'] and original['manifest_sha256']==m['manifest']['sha256'];assert source['updates']==1950 and source['epochs']==30
        m.update(seed=source['seed'],training_domain=source['domain'].lower());keys.append((m['seed'],m['training_domain']))
        minimal={'frozen':True,'weights_sha256':m['weights']['sha256'],'manifest_sha256':m['manifest']['sha256'],'source_frozen_wrapper':ref(original_path),'all_selected_model_freeze':ref(a.all_freeze),'seed':m['seed'],'training_domain':m['training_domain'],'note':'No labels or accuracy values are carried in this actor-facing freeze wrapper.'}
        path=a.output/(m['id']+'-FREEZE.json');assert path.resolve().is_relative_to(a.output.resolve());path.write_text(json.dumps(minimal,indent=2)+'\n',encoding='utf-8');m['freeze']=ref(path)
    assert len(set(keys))==len(keys) and set(keys)=={(s,d) for s in seeds for d in ['raster','pt']}
    assert len(c['streams'])==2*len(c['models'])
    for stream in c['streams']:
        assert [r['capture_index'] for r in stream['captures']]==list(range(63))
        for capture in stream['captures']:
            i=capture['capture_index'];assert capture['rgb']['sha256']==reviewed[i][stream['render_domain'].lower()+'_RGB_sha256']
            owner_camera=checked(capture['camera_qualification']);camera=read(owner_camera)
            assert camera['passed'] and camera['independent_I4_review_still_required'] is False
            assert checked(camera['independent_actual_camera_review'])==review_path
            # Keep descriptive GT/disagreement prose outside the actor-facing
            # qualification files. Their minimal wrappers contain identity only.
            path=a.output/f"camera-{stream['render_domain']}-{i:06d}.json"
            minimal={'passed':True,'capture_index':i,'render_domain':stream['render_domain'],
                'independent_I4_review_still_required':False,'independent_actual_camera_review':ref(review_path),
                'source_camera_qualification':ref(owner_camera),'no_GT_or_accuracy_values_added':True}
            if path.exists():assert read(path)==minimal
            else:path.write_text(json.dumps(minimal,indent=2)+'\n',encoding='utf-8')
            capture['camera_qualification']=ref(path)
    c.update(expected_seeds=seeds,root_metadata_enriched_utc=datetime.now(timezone.utc).isoformat(),owner_qualified_source=ref(a.source_contract),all_selected_model_freeze=ref(a.all_freeze),no_GT_or_score_file_added_to_actor_contract=True)
    path=a.output/'QUALIFIED-PAIRED-REPLAY-INPUTS.json';path.write_text(json.dumps(c,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps({'contract':str(path),'sha256':sha(path),'models':len(c['models']),'streams':len(c['streams']),'captures_per_stream':63,'actor_not_executed':True}))
if __name__=='__main__':main()
