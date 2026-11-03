"""Bind completed accepted85 data and reviewed prefix policy before a single fit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,json,hashlib,subprocess,sys,base64
p=argparse.ArgumentParser();p.add_argument('--i4-review',required=True);p.add_argument('--role',choices=['pt','raster'],default='raster');a=p.parse_args()
h=Path(__file__).resolve().parent;workspace=h.parents[3];out=h/'fit-start124';assert not out.exists();out.mkdir()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8')
def cloud(*args):
 r=subprocess.run([sys.executable,str(h/'cloud.py'),a.role,*args],capture_output=True,text=True);save('operation-%03d.json'%len(list(out.glob('operation-*'))),dict(args=list(args),returncode=r.returncode,stdout=r.stdout[-2200:],stderr=r.stderr[-1200:]));assert r.returncode==0,'Outcome requires exact read-only diagnosis; no automatic retry';return r
try:
 review=(workspace/a.i4_review).resolve();review.relative_to(workspace/'work/ppo-unet-integration-20h/ppo/methodology-correction-001');text=review.read_text(encoding='utf8');i4=json.loads(text)
 assert i4['schema']=='i4-matched85-independent-data-acceptance-v1' and i4['decision']=='ACCEPT_ALL85_MATCHED_TRAINDEV_DATA_FOR_FRESH_FIXED_PROTOCOL'
 assert i4['all85_data_accepted'] is True and i4['main_training_qualified'] is True
 assert datetime.now(timezone.utc)<datetime(2026,10,19,19,43,tzinfo=timezone.utc),'Do not start first900s pair too near20UTC'
 results=out/'QA119-RESULTS.json';r=subprocess.run([sys.executable,str(h/'cloud.py'),'pt','download','/root/methodology-correction-20261019/data-QA119/RESULTS.json','--destination',str(results)],capture_output=True,text=True);save('QA-download.json',dict(returncode=r.returncode,stderr=r.stderr[-1500:]));assert r.returncode==0;qa=json.loads(results.read_bytes());assert qa['all85pairs_technical_checks_pass'] and qa['corrected_scene_and_camera_units_verified'] and qa['unrepaired_or_unmatched_exclusions']==0 and [r['capture_index'] for r in qa['rows']]==list(range(85))
 assert qa['producer_sha256']==sha(h/'PT-DATA-PRODUCER-117.json');assert qa['split_sha256']==sha(h/'SPLIT.json')
 assert i4['PT_producer_sha256']==qa['producer_sha256'] and i4['split_sha256']==qa['split_sha256']
 assert i4['PT_manifest_sha256']==qa['PT_manifest_sha256'] and i4['raster_manifest_sha256']==qa['raster_manifest_sha256']
 # This external independent actual-data disposition is read explicitly by the agent before invocation.
 acceptance=dict(utc=datetime.now(timezone.utc).isoformat(),main_training_qualified=True,all85pairs_technical_checks_pass=True,corrected_scene_and_camera_units_verified=True,independent_image_semantic_review_accepted=True,unrepaired_or_unmatched_exclusions=0,scope_amendment_sha256=sha(h/'SPLIT-PROTOCOL-SCOPE-AMENDMENT-056.json'),QA119_results_sha256=sha(results),independent_I4=dict(path=str(review.relative_to(workspace)),sha256=sha(review),actual_review_text=text),renderer_qualification_sha256=sha(h/'RENDERER-ACCEPTED-117.json'),producer_sha256=qa['producer_sha256'],PT_manifest_sha256=qa['PT_manifest_sha256'],raster_manifest_sha256=qa['raster_manifest_sha256'],no_FINAL_access=True,all85_rows_included=True)
 q=h/'TRAINING-ACCEPTED-124.json';assert not q.exists();q.write_text(json.dumps(acceptance,indent=2),encoding='utf8')
 index=h/'train-dev-data033.json';assert not index.exists();index.write_text(json.dumps(dict(completed=True,rows=qa['rows'],data_quality_acceptance=dict(path=q.name,sha256=sha(q))),indent=2),encoding='utf8')
 policy=h/'TRAINING-TIME-PREFIX-AMENDMENT-120.json';prefixreview=workspace/'work/ppo-unet-integration-20h/r2p-methodology-correction/review/TRAINING-PREFIX-REVIEW-015.md';assert 'Scientifically acceptable' in prefixreview.read_text(encoding='utf8')
 contract=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),main_training_qualified=True,predeclared_protocol_sha256=sha(h/'PROTOCOL.json'),qualification=dict(path=q.name,sha256=sha(q)),split_sha256=sha(h/'SPLIT.json'),training_source_sha256=sha(h/'train_matched120.remote.py'),constructor_sha256='312507c07ed59252aeb048c46c65e96a74a13fc5199c11b9b8fb385abb0ff6b0',scope_amendment=dict(path='SPLIT-PROTOCOL-SCOPE-AMENDMENT-056.json',sha256=sha(h/'SPLIT-PROTOCOL-SCOPE-AMENDMENT-056.json')),clock_only_prefix_policy=dict(path=policy.name,sha256=sha(policy),review_path=str(prefixreview.relative_to(workspace)),review_sha256=sha(prefixreview)),all_model_and_recipe_freeze_latest_utc='2026-10-19T20:00:00Z',FINAL_images_GT_predictions_scores_opened=0,primary_contrast='PTtarget PTtrained minus rastertrained;all4cells/allcompletepairedseeds;no positive outcome requirement',all_selected_models_frozen_before_FINAL=True)
 analysis=h/'ANALYSIS-PREDECLARATION-131.json';analysisdata=json.loads(analysis.read_bytes());assert analysisdata['FINAL_images_GT_predictions_scores_opened']==0
 for name,pin in analysisdata['sources'].items():assert sha(h/name)==pin
 contract['analysis_predeclaration']=dict(path=analysis.name,sha256=sha(analysis));contract['inference_source_sha256']=sha(h/'inference126.py');contract['all_selected_models_same_runtime_role']=a.role
 contract['offline_mission_analysis']=dict(cohort_path='MISSION-COHORT-134.json',cohort_sha256=sha(h/'MISSION-COHORT-134.json'),prediction_source_sha256=sha(h/'predict_mission140.remote.py'),all63_exact_original_cameras=True,all_selected_models_both_renderers=True,never_used_for_checkpoint_or_recipe_selection=True,no_GT_or_accuracy_input_to_actor=True,original_actor_quality_thresholds_and_trajectory_frozen=True)
 protocol=h/'PROTOCOL-FROZEN033.json';assert not protocol.exists();protocol.write_text(json.dumps(contract,indent=2),encoding='utf8');ast.parse((h/'train_matched120.remote.py').read_text(encoding='utf8'))
 uploads=[q,index,policy,analysis,protocol,h/'inference126.py',h/'train_matched120.remote.py']
 if a.role=='raster':uploads.extend([h/'RENDERER-ACCEPTED-117.json',h/'PT-DATA-PRODUCER-117.json'])
 for f in uploads:cloud('upload',str(f))
 script="""from pathlib import Path
import json,os,subprocess,hashlib,time
r=Path('/root/methodology-correction-20261019');training_job=r/'matched-training120-job.json';assert not training_job.exists() and not (r/'matched-training120').exists()
for name in ['PT-data117','data-QA119','mission-raster134']:
 producer_job=r/(name+'-job.json')
 if producer_job.exists():
  d=json.loads(producer_job.read_bytes());p=Path('/proc')/str(d['pid']);assert not p.exists() or p.joinpath('stat').read_text().split()[2]=='Z','Producer/QA still running'
assert json.loads((r/'pt-data117/TRAIN-DEV/MANIFEST.json').read_bytes())['completed']
env=os.environ.copy()
for k in ['PYTHONPATH','PYTHONHOME']:env.pop(k,None)
env.update(PYTHONNOUSERSITE='1',LD_LIBRARY_PATH='/isaac-sim/kit/python/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
exe=MODEL_EXE;args=[exe,str(r/'train_matched120.remote.py'),'--protocol-sha256',PROTOCOL,'--data-sha256',DATA]
with (r/'matched-training120.log').open('x') as log:p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
training_job.write_text(json.dumps(dict(pid=p.pid,args=args,protocol_sha256=PROTOCOL,data_sha256=DATA,clean_model_environment=True),indent=2));print(training_job.read_text())
""".replace('PROTOCOL',repr(sha(protocol))).replace('DATA',repr(sha(index))).replace('MODEL_EXE',repr('/root/methodology-correction-20261019/model-runtime110/venv/bin/python' if a.role=='pt' else 'python3'))
 # Replace only explicit sentinel values; lower-case record keys remain intact.
 carrier=h/'launch_fit124.remote.py';assert not carrier.exists();carrier.write_text(script,encoding='utf8');ast.parse(script);r=cloud('python-chunked',str(carrier));save('COMPLETE.json',dict(utc=datetime.now(timezone.utc).isoformat(),training_single_launch=True,protocol_sha256=sha(protocol),data_sha256=sha(index),FINAL_access=False))
 print('Matched training single launch accepted; inspect exact job/status for progress',flush=True)
except BaseException as e:save('FAILED.json',dict(utc=datetime.now(timezone.utc).isoformat(),error=type(e).__name__+': '+str(e),no_automatic_retry=True));raise
