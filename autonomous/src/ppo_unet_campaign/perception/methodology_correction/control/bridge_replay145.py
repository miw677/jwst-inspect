"""Local hash-exact actor contract only after actual independent63-camera acceptance."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,copy
p=argparse.ArgumentParser();p.add_argument('--i4-review',required=True);a=p.parse_args();h=Path(__file__).resolve().parent;workspace=h.parents[3];out=h/'paired-replay145';assert not out.exists();out.mkdir();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def ref(p):return dict(path=str(p.resolve()),sha256=sha(p))
review=(workspace/a.i4_review).resolve();review.relative_to(workspace/'work/ppo-unet-integration-20h/ppo/methodology-correction-001');text=review.read_text(encoding='utf8');accepted=json.loads(text)
assert accepted['schema']=='i4-native63-paired-camera-input-acceptance-v1'
assert accepted['decision']=='ACCEPT_ALL63_PAIRED_ORIGINAL_CAMERA_INPUTS_FOR_FIXED_TRACE_REPLAY'
for field in ['all63_pairs_accepted','all_original_cameras_units_sources_profiles_raw_and_visual_checks_pass','no_pose_substitution_or_pixel_exclusions','same_camera_runtime_portability_views10_31_62_accepted']:assert accepted[field] is True
assert accepted['capture_indices']==list(range(63)) and accepted['mission_cohort_sha256']==sha(h/'MISSION-COHORT-134.json')
assert len(accepted['frames'])==63 and [f['capture_index'] for f in accepted['frames']]==list(range(63))
reviewed={f['capture_index']:f for f in accepted['frames']}
for name in ['training132-retained','mission140-retained','mission139-raster-compact']:assert (h/name/'COMPLETE.json').exists()
assert (h/'mission177-recovery/COMPLETE.json').exists();source=h/'mission140-retained/retained/mission-predictions140/INPUTS.json';contract=read(source);assert contract['qualified'] is False and contract['models_frozen_before_final_scores'];cohort=read(h/'MISSION-COHORT-134.json');assert contract['mission_cohort_sha256']==sha(h/'MISSION-COHORT-134.json')
roots={'portable126':h/'training132-retained/retained','mission-predictions140':h/'mission140-retained/retained','mission-raster134':h/'mission139-raster-compact/retained','mission-pt134':h/'mission138-aggregate'}
def local(old):
 q=Path(old['path']);assert not q.is_absolute() and '..' not in q.parts and q.parts[0] in roots;file=roots[q.parts[0]]/q;assert sha(file)==old['sha256'];return ref(file)
contract=copy.deepcopy(contract)
for model in contract['models']:
 for key in ['weights','manifest','freeze']:model[key]=local(model[key])
for stream in contract['streams']:
 assert [c['capture_index'] for c in stream['captures']]==list(range(63))
 for capture,pose in zip(stream['captures'],cohort['rows']):
  assert all(capture[k]==pose[k] for k in ['camera_position_m','camera_to_world_rotation','intrinsics'])
  assert capture['rgb']['sha256']==reviewed[capture['capture_index']][stream['render_domain'].lower()+'_RGB_sha256']
  for key in ['rgb','mask','provenance']:capture[key]=local(capture[key])
  old=local(capture['camera_qualification']);camera=read(Path(old['path']));assert camera['passed'] is True;camera.update(independent_I4_review_still_required=False,independent_actual_camera_review=ref(review),independent_review_text=text,original_camera_receipt=old);path=out/f"camera-{stream['render_domain']}-{capture['capture_index']:06d}.json"
  if path.exists():assert read(path)==camera
  else:path.write_text(json.dumps(camera,indent=2),encoding='utf8')
  capture['camera_qualification']=ref(path)
qualification=dict(qualified=True,scope='ExactacceptedcontrolledsharedPreview_sourceSun_raster_vsOptiX2048_AA3_atall63historicalactualcameras;offlinefixedtrajectoryonly',renderer_acceptance=ref(h/'RENDERER-ACCEPTED-117.json'),independent_actual63_camera_review=ref(review),mission_cohort=ref(h/'MISSION-COHORT-134.json'),actual_all63_review_text=text,no_original_native_illumination_or_closed_loop_equivalence_claim=True);q=out/'RENDERER-AND-CAMERA-QUALIFIED.json';q.write_text(json.dumps(qualification,indent=2),encoding='utf8');contract.update(qualified=True,renderer_qualification=ref(q),qualified_utc=datetime.now(timezone.utc).isoformat(),qualification_pending=None,original_remote_inputs=ref(source),independent_actual63_review=ref(review));path=out/'QUALIFIED-PAIRED-REPLAY-INPUTS.json';path.write_text(json.dumps(contract,indent=2),encoding='utf8');(out/'COMPLETE.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),contract=ref(path),models=len(contract['models']),streams=len(contract['streams']),captures_per_stream=63,no_GT_or_scores_in_actor_contract=True),indent=2),encoding='utf8');print(json.dumps(ref(path)))
