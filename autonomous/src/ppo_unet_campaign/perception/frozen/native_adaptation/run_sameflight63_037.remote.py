"""All63 paired replay and actual on-board frozen-model measurement; one exclusive output."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import json,hashlib,subprocess,tarfile,os,sys,shutil,time,copy
base=Path('/root/ppo-unet-integration-20h/showcase57');root=base/'sameflight63-037';meta=root/'metadata';pairs=root/'pairs';sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def persist(n,d):
 p=root/n;t=p.with_suffix('.pending');t.write_text(json.dumps(d,indent=2));t.replace(p)
def status(phase,state='running',**kw):persist('status.json',dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,state=state,**kw))
if '--run' not in sys.argv:
 assert not root.exists();assert datetime.now(timezone.utc).isoformat()<'2026-10-18T14:10:00'
 import xml.etree.ElementTree as ET
 gpu=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],text=True)).find('gpu');assert not gpu.findall('./processes/process_info') and gpu.findtext('uuid')=='GPU-f6a99269-86ef-f0b0-9a91-e2ddeef87f64';assert shutil.disk_usage(base).free>10*2**30
 archive=base/'incoming/sameflight63-037.tar.gz';assert sha(archive)==sys.argv[sys.argv.index('--archive-sha256')+1];root.mkdir();meta.mkdir()
 with tarfile.open(archive) as t:
  for m in t.getmembers():assert m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts
  t.extractall(meta,filter='data')
 for r in json.loads((meta/'EXECUTION-INPUTS.json').read_bytes())['files']:assert sha(meta/r['path'])==r['sha256']
 gate=json.loads((meta/'EVALUATION-GATE.json').read_bytes());q=json.loads((meta/'QUALIFIED-HANDOFF.json').read_bytes());assert q['qualified_full_flight'] and q['secured_raw_archive'] and q['GPU_free_handoff'] and q['captures']==63
 for m in gate['models']:assert sha(Path(m['checkpoint']))==m['sha256']
 native=json.loads((meta/'ONBOARD-INPUTS.json').read_bytes());assert sha(Path(native['remote_native_mission_root'])/'captures.json')==native['source_captures_sha256']==q['source_captures_sha256']
 env=os.environ|json.loads((base/'readiness.json').read_bytes())['environment'];env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ALLOW_ROOT='1')
 with (root/'controller.log').open('x') as log:p=subprocess.Popen(['/isaac-sim/python.sh','-B',str(Path(__file__)),'--run'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 persist('job.json',dict(pid=p.pid,instance_id=56510916,captures=63,diagnostics=0,automatic_retry=False,qualified_handoff_sha256=sha(meta/'QUALIFIED-HANDOFF.json'),metadata_archive_sha256=sha(archive),no_new_training_or_selection=True,stop_utc='2026-10-18T15:15:00+00:00'));print(json.dumps(dict(pid=p.pid,output=str(root),all63=True)));raise SystemExit()
gate=json.loads((meta/'EVALUATION-GATE.json').read_bytes());ga=['--evaluation-gate',str(meta/'EVALUATION-GATE.json'),'--evaluation-gate-sha256',sha(meta/'EVALUATION-GATE.json')]
def run(phase,args,g=True,timeout=180):
 status(phase)
 with (root/(phase+'.log')).open('x') as log:p=subprocess.run(['/isaac-sim/python.sh','-B',*map(str,args),*(ga if g else [])],stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
 assert p.returncode==0,(phase,p.returncode)
try:
 for r in json.loads((base/'RUNTIME-INPUTS.json').read_bytes())['files']:assert sha(base/r['path'])==r['sha256']
 run('render_all63',[meta/'render_sameflight63_037.py','--poses',meta/'POSES.json','--output',pairs,'--scene',base/'assets/bundle/mission_scene_flat.usdc','--spec',base/'assets/bundle/inspector_spec.yaml','--native-source',base/'inputs/runtime/native/source','--live-helper',base/'inputs/runtime/native/live_capture.py','--canonical-source',base/'inputs/runtime','--frames','63','--repeat-pairs','0','--pt-spp','128','--pt-max-bounces','8','--acquisition-steps','4','--rt-subframes','4','--aa-mode','4'],timeout=1200)
 rendered=json.loads((pairs/'render-manifest.json').read_bytes());assert rendered['completed'] and [(f['capture_index'],f['repetition']) for f in rendered['frames']]==[(i,0) for i in range(63)];poses=json.loads((meta/'POSES.json').read_bytes())['pairs'];sys.path.insert(0,str(meta));from lighting_pose_invariant_024 import verify as verify_lights
 anchor=json.loads((base/'flightmatched57-013/result/pairs/state-pairing-000000-rt.json').read_bytes());anchor_pose=json.loads((base/'flightmatched57-013/metadata/poses.json').read_bytes())['pairs'][0];checks=[];references=[]
 for frame,pose in zip(rendered['frames'],poses):
  i=frame['capture_index'];assert i==pose['capture_index']
  for a in ['rt','pt']:
   assert frame['arms'][a]['camera_validation']['passed'];s=json.loads((pairs/f'state-pairing-{i:06d}-repeat0-{a}.json').read_bytes());checks.append(dict(capture_index=i,arm=a,**verify_lights(anchor,anchor_pose,s,pose)))
  for rec in frame['shared_GT']['files'].values():assert sha(pairs/rec['path'])==rec['sha256']
  references.append(dict(capture_index=i,shared_GT=frame['shared_GT'],original_RGB_sha256=pose['source_rgb_sha256'],native_sidecar_sha256=pose['source_sidecar_sha256']))
 (pairs/'FROZEN-REFERENCE-GT.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),reference_policy='One registered semantic reference frozen before either model score; no label update or favorable-view removal',frames=references,source_pose_manifest_sha256=sha(meta/'POSES.json'),render_manifest_sha256=sha(pairs/'render-manifest.json')),indent=2));evaluated=copy.deepcopy(rendered);evaluated.update(reference_GT_frozen=True,frozen_GT_manifest_sha256=sha(pairs/'FROZEN-REFERENCE-GT.json'));(pairs/'evaluation-fixed-GT-manifest.json').write_text(json.dumps(evaluated,indent=2));persist('PHYSICAL-LIGHTING-CAMERA-CHECKS.json',dict(rows=checks,all126_pass=True))
 original=json.loads((meta/'ONBOARD-INPUTS.json').read_bytes());native=Path(original['remote_native_mission_root']);target=root/'onboard-inputs';target.mkdir();rows=[]
 for row,frame in zip(original['frames'],rendered['frames']):
  i=row['capture_index'];assert i==frame['capture_index'];folder=target/f'capture_{i:06d}';folder.mkdir();bound=copy.deepcopy(row)
  for key in ['RGB','camera_sidecar','cached_candidate_mask','cached_candidate_receipt']:
   rec=row[key];src=native/rec['source_path'];assert sha(src)==rec['sha256'];dest=folder/Path(rec['source_path']).name;shutil.copyfile(src,dest);bound[key]=dict(path=dest.relative_to(target).as_posix(),sha256=rec['sha256'])
  bound['GT']={}
  for key in ['component_gt','component_labels']:
   rec=frame['shared_GT']['files'][key];src=pairs/rec['path'];assert sha(src)==rec['sha256'];dest=folder/('GT-'+Path(rec['path']).name);shutil.copyfile(src,dest);bound['GT'][key]=dict(path=dest.relative_to(target).as_posix(),sha256=rec['sha256'])
  rows.append(bound)
 (target/'INPUTS.json').write_text(json.dumps(dict(frames=rows,source_captures_sha256=original['source_captures_sha256'],source_trace_sha256=original['source_trace_sha256'],frozen_GT_manifest_sha256=sha(pairs/'FROZEN-REFERENCE-GT.json'),ground_truth_registration='Same immutable scene/spec; all63recorded world cameras/K and126paired strict gates; analytic physical lighting/material checks; no label fit/update. Rendering-derived reference, not physical annotation.'),indent=2))
 for model in gate['models']:
  run('score_'+model['id'],[meta/'evaluate_sameflight63_037.py','--pairs',pairs/'evaluation-fixed-GT-manifest.json','--trainer',base/'inputs/trainer/perception_baseline.py','--metrics',base/'inputs/trainer/metrics.py','--contract',base/'inputs/semantic_contract.json','--checkpoint',model['checkpoint'],'--checkpoint-sha256',model['sha256'],'--model-env','UNET_NORM=batch','--model-env','GN_GROUPS=8','--model-id',model['id'],'--output',root/model['id']]);d=json.loads((root/model['id']/'paired-evaluation.json').read_bytes());assert d['completed'] and len(d['frames'])==63
 run('score_actual_onboard63',[meta/'score_actual_onboard63_037.py','--inputs',target/'INPUTS.json','--trainer',base/'inputs/trainer/perception_baseline.py','--metrics',base/'inputs/trainer/metrics.py','--contract',base/'inputs/semantic_contract.json','--baseline',base/'inputs/adapted.pt','--output',root/'actual-onboard'],False)
 assert json.loads((root/'actual-onboard/ACTUAL-ONBOARD-RESULTS.json').read_bytes())['completed'];status('all63_paired_and_actual_onboard_complete','complete',primary_captures=63,cached_deployed_candidate_reused=True,new_training_or_model_selection=False)
except BaseException as exc:status('failed','failed',error=f'{type(exc).__name__}: {exc}');raise
finally:
 files=[p for p in sorted(root.rglob('*')) if p.is_file() and p.name not in ['OUTPUTS.json','evidence.tar.gz','retention.json']];persist('OUTPUTS.json',dict(files=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files],all_attempts_preserved=True))
 with tarfile.open(root/'evidence.tar.gz','x:gz') as t:
  for p in files:t.add(p,arcname=p.relative_to(root).as_posix())
  t.add(root/'OUTPUTS.json',arcname='OUTPUTS.json')
 persist('retention.json',dict(archive_sha256=sha(root/'evidence.tar.gz'),archive_bytes=(root/'evidence.tar.gz').stat().st_size,custodian_deposition=False))
