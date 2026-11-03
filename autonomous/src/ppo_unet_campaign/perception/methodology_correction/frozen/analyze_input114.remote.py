from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,tarfile
import numpy as np
from PIL import Image,ImageDraw
root=Path('/root/methodology-correction-20261019');base=root/'pt-optix087';out=root/'PT-input114';sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(n,v):
 p=out/n;t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def manifest(tag):
 m=json.loads((base/tag/'MANIFEST.json').read_bytes());assert m['completed'] and m['meters_per_unit']==1.0 and m['up_axis']==('Y' if m['fixture'] else 'Z');expected=m['expected_effective_profile'];assert expected['/rtx/post/aa/op']==3 and expected['/rtx/pathtracing/optixDenoiser/AOV'] is True
 for r in m['frames']:
  assert all(r[k]==expected for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps']);assert r['effective_totalSpp']==r['target_spp'] and r['effective_spp_per_frame']==32
  if not m['fixture']:assert r['camera_validation']['passed'] and r['camera_parameters']['metersPerSceneUnit']==1.0
  for f in r['files'].values():
   p=base/tag/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
 return m
def path(tag,row,key):return base/tag/row['files'][key]['path']
def compare(ta,a,tb,b):
 ra=np.asarray(Image.open(path(ta,a,'rgb.png'))).astype(np.float32);rb=np.asarray(Image.open(path(tb,b,'rgb.png'))).astype(np.float32);ha=np.load(path(ta,a,'HdrColor.npy'))[...,:3];hb=np.load(path(tb,b,'HdrColor.npy'))[...,:3];ga=np.asarray(Image.open(path(ta,a,'GT/component_ids.png')));gb=np.asarray(Image.open(path(tb,b,'GT/component_ids.png')));regions={};labels={1:'mirror',2:'structure',3:'sunshield',4:'bus',5:'solar_array',6:'antenna',7:'sensor',8:'mli',9:'inspector'}
 masks=[('body',np.isin(gb,range(1,9)))]+[(v,gb==k) for k,v in labels.items()]+[('background',gb==0)]
 for label,mask in masks:
  count=int(mask.sum())
  if not count:regions[label]=dict(pixels=0,RGB_MAE=None,RGB_P99=None,HDR_relative_L1=None,passed=None);continue
  d=np.abs(ra[mask]-rb[mask]);aa=ha[mask].astype(np.float64);bb=hb[mask].astype(np.float64);rel=float(np.abs(aa-bb).sum()/max(1e-6,np.abs(bb).sum()));mae=float(d.mean());p99=float(np.percentile(d,99));ok=(mae<=2 and rel<=.05 and p99<=20) if label=='body' else (mae<=3 if label!='background' else None);regions[label]=dict(pixels=count,RGB_MAE=mae,RGB_P99=p99,HDR_relative_L1=rel,HDR_absolute_difference_mean=float(np.abs(aa-bb).mean()),HDR_reference_mean_RGB=bb.mean(axis=0).tolist(),HDR_reference_abs_sum=float(np.abs(bb).sum()),component_HDR_diagnostic_only=label not in ['body','background'],old10percent_HDR_pass=rel<=.10,proposed15percent_HDR_pass=rel<=.15,passed=ok)
 def prep(rgb,gt):
  h,w=gt.shape;scale=min(1920/w,1080/h);nw,nh=round(w*scale),round(h*scale);left,top=(1920-nw)//2,(1080-nh)//2;canvas=Image.new('RGB',(1920,1080),0);canvas.paste(Image.fromarray(rgb.astype(np.uint8)).resize((nw,nh),Image.Resampling.BICUBIC),(left,top));target=np.full((1080,1920),255,dtype=np.uint8);target[top:top+nh,left:left+nw]=np.asarray(Image.fromarray(gt).resize((nw,nh),Image.Resampling.NEAREST));return np.asarray(canvas).astype(np.float32),target
 ia,ig=prep(ra,gb);ib,jg=prep(rb,gb);assert np.array_equal(ig,jg);input_regions={};lost=[]
 for label,mask in [('body',np.isin(jg,range(1,9)))]+[(v,jg==k) for k,v in labels.items()]:
  n=int(mask.sum())
  if not n:
   input_regions[label]=dict(pixels=0,RGB_MAE=None,RGB_P99=None,passed=None)
   if label in regions and regions[label]['pixels']>0:lost.append(label)
   continue
  d=np.abs(ia[mask]-ib[mask]);mae=float(d.mean());p99=float(np.percentile(d,99));input_regions[label]=dict(pixels=n,RGB_MAE=mae,RGB_P99=p99,passed=mae<=(2 if label=='body' else 3) and (p99<=20 if label=='body' else True))
 passed=bool(np.array_equal(ga,gb) and all(v['passed'] is True for k,v in regions.items() if k!='background' and v['pixels']>0) and all(v['passed'] for v in input_regions.values() if v['pixels']>0))
 return dict(capture_index=a['capture_index'],A=dict(condition=ta,spp=a['target_spp']),B=dict(condition=tb,spp=b['target_spp']),GT_mismatch_pixels=int((ga!=gb).sum()),regions=regions,exact_letterboxed_model_input_regions=input_regions,native_visible_classes_lost_on_nearest_resize=lost,no_class_or_view_exclusion=True,post_diagnostic_model_input_amendment=True,component_radiometric_convergence_not_claimed=True,passed=passed)
def full_analysis():
 names=['worst087','others112','reset112','fixture1000_112','fixture10000_112','fixture1000_reset112','fixture10000_reset112'];ms={n:manifest(n) for n in names};records={n:{(r['capture_index'],r['target_spp']):r for r in m['frames']} for n,m in ms.items()};comparisons=[];index=[]
 for i in [0,10,31,62]:
  tag='worst087' if i==10 else 'others112';low=records[tag][(i,1024)];high=records[tag][(i,2048)];reset=records['reset112'][(i,2048)];comparisons.extend([compare(tag,low,tag,high),compare(tag,high,'reset112',reset)]);index.append(dict(capture_index=i,low=dict(condition=tag,row=low),high=dict(condition=tag,row=high),reset=dict(condition='reset112',row=reset)))
 fixtures={}
 for intensity in [1000,10000]:
  tag=f'fixture{intensity}_112';reset=f'fixture{intensity}_reset112';low=records[tag][(intensity,1024)];high=records[tag][(intensity,2048)];again=records[reset][(intensity,2048)];comparisons_f=[];patches={}
  for setting,t,r in [('low',tag,low),('high',tag,high),('reset',reset,again)]:
   hdr=np.load(path(t,r,'HdrColor.npy'))[...,:3];patches[setting]={n:hdr[56:72,x-8:x+8].mean(axis=(0,1)).tolist() for n,x in [('gray',128),('red',171),('blue',213),('metal',256)]}
  for ta,a,tb,b in [(tag,low,tag,high),(tag,high,reset,again)]:
   ha=np.load(path(ta,a,'HdrColor.npy'))[...,:3].astype(np.float64);hb=np.load(path(tb,b,'HdrColor.npy'))[...,:3].astype(np.float64);ra=np.asarray(Image.open(path(ta,a,'rgb.png'))).astype(np.float32);rb=np.asarray(Image.open(path(tb,b,'rgb.png'))).astype(np.float32);rows=[]
   for label,x in [('gray',128),('red',171),('blue',213),('metal',256)]:
    d=np.abs(ra[56:72,x-8:x+8]-rb[56:72,x-8:x+8]);rel=float(np.abs(ha[56:72,x-8:x+8]-hb[56:72,x-8:x+8]).sum()/max(1e-6,np.abs(hb[56:72,x-8:x+8]).sum()));mae=float(d.mean());p99=float(np.percentile(d,99));rows.append(dict(patch=label,RGB_MAE=mae,RGB_P99=p99,HDR_relative_L1=rel,passed=mae<=2 and p99<=20 and rel<=.05))
   comparisons_f.append(dict(A=a['target_spp'],B=b['target_spp'],independent_context_reset=ta!=tb,patches=rows,passed=all(v['passed'] for v in rows)))
  fixtures[str(intensity)]=dict(patches=patches,comparisons=comparisons_f,passed=all(v['passed'] for v in comparisons_f))
 panel=Image.new('RGB',(1920,1290),'#17212b');draw=ImageDraw.Draw(panel)
 for y,setting in enumerate(['low','high','reset']):
  for x,i in enumerate([0,10,31,62]):
   r=next(v for v in index if v['capture_index']==i)[setting];im=Image.open(path(r['condition'],r['row'],'rgb.png')).convert('RGB');im.thumbnail((476,400));panel.paste(im,(480*x,430*y+25));draw.text((480*x+5,430*y+5),f"{setting} {r['row']['target_spp']} samples view{i}",fill='white')
 panel.save(out/'SHARED-PREVIEW-ALL12.png');save('INDEX.json',dict(rows=index,source_root='pt-optix087',no_FINAL_or_primary_model_reads=True));save('IMAGE-RESULTS.json',dict(utc=datetime.now(timezone.utc).isoformat(),comparisons=comparisons,fixtures=fixtures,all_subject_image_checks_pass=all(r['passed'] for r in comparisons),all_fixture_patch_checks_pass=all(v['passed'] for v in fixtures.values()),all_per_capture_profiles_recorded_and_equal_expected=True,effective_postAA=3,not_isolated_denoiser_effect=True,original512_1024_failure_preserved=True,original10percent_failure_preserved=True,post_diagnostic_model_input_amendment=True,component15percent_gate_adopted=False,classifier_and_independent_review_pending=True,main_training_qualified=False));return all(r['passed'] for r in comparisons) and all(v['passed'] for v in fixtures.values())
def seal():
 sources=[root/n for n in ['render_pt_recovery087.remote.py','queue_recovery100.remote.py','analyze_recovery100.remote.py','FINITE-RECOVERY-CONTRACT-087.json','REVIEW-LAUNCH-GATE-100.json','LOGISTICAL-AMENDMENT-100.json'] if (root/n).is_file()];frames=[p for p in base.rglob('*') if p.is_file()];meta=[p for p in out.iterdir() if p.is_file() and p.suffix in ['.json','.log','.png'] and p.name not in ['status.json','MEMBERS.json']]
 for label,files in [('compact',[p for p in frames if p.suffix!='.npy']+sources+meta),('raw',[p for p in frames if p.suffix=='.npy' or p.name=='MANIFEST.json'])]:
  files=sorted(set(files));records=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files];members=out/(label+'-MEMBERS.json');members.write_text(json.dumps(dict(files=records),indent=2));archive=root/('PT-recovery087-'+label+'.tar.gz');assert not archive.exists()
  with tarfile.open(archive,'x:gz',compresslevel=1) as tar:
   tar.add(members,arcname='MEMBERS.json')
   for p in files:tar.add(p,arcname=p.relative_to(root).as_posix())
  save(label+'-ARCHIVE.json',dict(path=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),members=len(records)))
