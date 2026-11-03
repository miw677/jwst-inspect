"""Incremental CPU checks overlap fixed TRAIN/DEV rendering; no model or FINAL reads."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,time,hashlib,os
import numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--producer-sha256',required=True);a=p.parse_args();root=Path('/root/methodology-correction-20261019');out=root/'data-QA119';assert not out.exists();out.mkdir();os.nice(15);sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(n,v):
 p=out/n;t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
try:
 producer=root/'PT-DATA-PRODUCER-117.json';assert sha(producer)==a.producer_sha256;c=json.loads(producer.read_bytes());assert c['renderer_qualified'];split=root/'SPLIT.json';assert sha(split)==c['split_sha256'];poses=[r for r in json.loads(split.read_bytes())['rows'] if r['split'] in ['TRAIN','DEV']];assert len(poses)==85
 rb=root/'inputs/raster071-staged/raster-data071/TRAIN-DEV';rm=json.loads((rb/'MANIFEST.json').read_bytes());assert rm['completed'] and len(rm['frames'])==85 and rm['split_sha256']==sha(split);pb=root/'pt-data117/TRAIN-DEV';rows=[];counts={s:np.zeros(10,dtype=np.int64) for s in ['TRAIN','DEV']};visible={s:np.zeros(10,dtype=np.int64) for s in counts};sheet=Image.new('RGB',(1920,17*230),'#151a20');draw=ImageDraw.Draw(sheet);end=datetime(2026,10,19,19,35,tzinfo=timezone.utc).timestamp()
 while len(rows)<85:
  assert time.time()<end,'DataQA deadline: retain partialdata,no silentfit';mf=pb/'MANIFEST.json'
  if not mf.exists():save('status.json',dict(state='waiting_first_completed_frame'));time.sleep(15);continue
  m=json.loads(mf.read_bytes());assert m['producer_contract_sha256']==sha(producer) and m['source_sha256']==c['rendering']['PT_source_sha256'] and m['scene_sha256']==c['rendering']['scene_sha256'] and m['meters_per_unit']==1.0 and m['up_axis']=='Z'
  for f in m['frames'][len(rows):]:
   i=len(rows);pose=poses[i];r=rm['frames'][i];assert f['capture_index']==r['capture_index']==pose['capture_index']==i and f['split']==r['split']==pose['split'] and f['location_group']==r['location_group']==pose['location_group'];assert f['camera_validation']['passed'] and f['camera_parameters']['metersPerSceneUnit']==1.0 and f['target_spp']==f['effective_totalSpp']==2048
   assert all(f[k]==c['effective_profile'] for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps']);assert r['meters_per_unit']==1.0 and r['up_axis']=='Z'
   def file(base,frame,key):
    v=frame['files'][key];q=Path(v['path']);assert not q.is_absolute() and '..' not in q.parts;p=base/q;assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'];return p
   pr=file(pb,f,'rgb.png');pg=file(pb,f,'GT/component_ids.png');ph=file(pb,f,'HdrColor.npy');rr=file(rb,r,'rgb.png');rg=file(rb,r,'component_ids.png');pi=Image.open(pr);ri=Image.open(rr);gi=Image.open(pg);assert pi.mode==ri.mode=='RGB' and gi.mode=='L' and pi.size==ri.size==(pose['intrinsics']['width'],pose['intrinsics']['height']);pt=np.asarray(pi);gt=np.asarray(gi);rgt=np.asarray(Image.open(rg));hdr=np.load(ph,mmap_mode='r');assert hdr.shape[:2]==gt.shape==rgt.shape and np.isfinite(hdr).all() and set(np.unique(gt)).issubset({*range(10),255})
   x=np.maximum(hdr[...,:3],0);x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);enc=np.clip(np.rint(x*255),0,255).astype(np.uint8);error=int(np.abs(enc.astype(np.int16)-pt.astype(np.int16)).max());assert error<=1
   valid=gt!=255;n=np.bincount(gt[valid],minlength=10);assert n[1:9].sum()>0;counts[pose['split']]+=n;visible[pose['split']]+=(n>0);record=dict(capture_index=i,split=pose['split'],location_group=pose['location_group'],raster_RGB=dict(path=rr.relative_to(root).as_posix(),sha256=sha(rr)),PT_RGB=dict(path=pr.relative_to(root).as_posix(),sha256=sha(pr)),shared_GT=dict(path=pg.relative_to(root).as_posix(),sha256=sha(pg)),native_raster_GT=dict(path=rg.relative_to(root).as_posix(),sha256=sha(rg)),native_GT_mismatch_pixels=int((gt!=rgt).sum()),class_counts=n.tolist(),ignore_pixels=int((~valid).sum()),HDR_finite=True,display_max_error_counts=error,camera_units_profile_pass=True,PT_RGB_nonblack_fraction=float(np.any(pt>5,axis=2).mean()),no_dark_view_or_class_exclusion=True);rows.append(record)
   col=i%5;row=i//5;draw.text((col*384+4,row*230+2),f"{i} {pose['split']} R / PT",fill='white')
   for offset,img in [(0,ri),(192,pi)]:
    t=img.copy();t.thumbnail((190,205));sheet.paste(t,(col*384+offset,row*230+22))
   save('LIVE.json',dict(completed=len(rows),total=85,last_capture=i,rows=rows,class_counts={s:v.tolist() for s,v in counts.items()}));save('status.json',dict(state='checking_completed_frames',completed=len(rows),total=85));del hdr,enc,x
  if len(rows)<85:time.sleep(10)
 while not json.loads(mf.read_bytes())['completed']:assert time.time()<end;time.sleep(5)
 for s in counts:assert all(counts[s][k]>0 for k in [1,3,4])
 sheet.save(out/'ALL85-R-PT.png');save('RESULTS.json',dict(utc=datetime.now(timezone.utc).isoformat(),all85pairs_technical_checks_pass=True,corrected_scene_and_camera_units_verified=True,independent_image_semantic_review_accepted=False,unrepaired_or_unmatched_exclusions=0,rows=rows,GT_counts={s:v.tolist() for s,v in counts.items()},views_with_visible_class={s:v.tolist() for s,v in visible.items()},PT_manifest_sha256=sha(mf),raster_manifest_sha256=sha(rb/'MANIFEST.json'),producer_sha256=sha(producer),split_sha256=sha(split),native_GT_differences_reported_no_erosion_or_relabeling=True,no_FINAL_or_model_reads=True));save('status.json',dict(state='complete',all85technical_pass=True,independent_semantic_acceptance_and_training_freeze_pending=True))
except BaseException as e:save('status.json',dict(state='failed',error=type(e).__name__+': '+str(e),no_automatic_retry=True,no_pose_drop_or_silent_fit=True));raise
