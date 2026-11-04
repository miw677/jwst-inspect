"""Frozen all-model × both-renderer evaluation; every native pixel/frame retained."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,sys,time,statistics
import numpy as np,torch
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--freeze-sha256',required=True);p.add_argument('--final-data-sha256',required=True);p.add_argument('--portable-index-sha256',required=True);a=p.parse_args();root=Path('/root/methodology-correction-20261019');out=root/'final-score127';assert not out.exists();out.mkdir();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(n,v):
 p=out/n;t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def summary(cm):
 z=np.asarray(cm,dtype=np.int64);u=z.sum(0)+z.sum(1)-np.diag(z);iou=np.divide(np.diag(z),u,out=np.zeros(10,dtype=np.float64),where=u>0);return dict(core=float(iou[[3,1,4]].mean()) if all(u[k]>0 for k in [1,3,4]) else None,bus=float(iou[4]) if u[4]>0 else None,IoU_per_class=[float(v) if u[i]>0 else None for i,v in enumerate(iou)],GT_support=z.sum(1).tolist(),predicted_support=z.sum(0).tolist(),background_as_foreground_pixels=int(z[0,1:].sum()),foreground_as_background_pixels=int(z[1:,0].sum()))
try:
 fp=root/'ALL-MODELS-FROZEN120.json';dp=root/'final-QA129/final-data129.json';ip=root/'portable126/INDEX.json';assert sha(fp)==a.freeze_sha256 and sha(dp)==a.final_data_sha256 and sha(ip)==a.portable_index_sha256;freeze=json.loads(fp.read_bytes());data=json.loads(dp.read_bytes());index=json.loads(ip.read_bytes());assert freeze['all_equal_updates'] and freeze['FINAL_images_GT_scores_opened']==0 and index['all_ownDEV_native_ID_parity_pass'];assert data['completed'] and data['all20technical_pass'] and data['all_models_freeze_sha256']==index['all_models_freeze_sha256']==a.freeze_sha256;assert len(freeze['models'])==len(index['models'])==data['model_count'] and [r['capture_index'] for r in data['rows']]==list(range(85,105));assert datetime.now(timezone.utc)<datetime(2026,10,19,22,tzinfo=timezone.utc)
 # Fixed before FINAL results: seed50 examples85,91,98,104; show both domains and both training arms.
 examples=[85,91,98,104];palette=np.array([[0,0,0],[255,210,40],[220,50,47],[55,175,255],[240,80,180],[100,220,100],[165,110,245],[245,145,45],[60,210,200],[180,180,180]],dtype=np.uint8);palette255=np.vstack([palette,np.zeros((245,3),dtype=np.uint8),np.array([[255,255,255]],dtype=np.uint8)]);panel=Image.new('RGB',(6*384,4*350),'#18212a');draw=ImageDraw.Draw(panel);sys.path.insert(0,str(root));from inference126 import Segmenter;torch.set_num_threads(4);cells=[];frames=[];start=time.monotonic()
 for model,portable in zip(freeze['models'],index['models']):
  name=f"seed{model['seed']}-{model['domain']}";assert portable['name']==name and portable['weights_sha256']==model['weights_sha256'];segmenter=Segmenter(root/portable['manifest'],portable['manifest_sha256'],'cuda')
  for domain in ['raster','PT']:
   total=np.zeros((10,10),dtype=np.int64);dest=out/name/domain;dest.mkdir(parents=True);records=[]
   for row in data['rows']:
    save('status.json',dict(state='running',model=name,target_domain=domain,capture_index=row['capture_index']));rgbfile=root/row[domain+'_RGB']['path'];gtfile=root/row['shared_GT']['path'];assert sha(rgbfile)==row[domain+'_RGB']['sha256'] and sha(gtfile)==row['shared_GT']['sha256'];rgb=np.asarray(Image.open(rgbfile).convert('RGB'));gt=np.asarray(Image.open(gtfile));pred=segmenter.observe(rgb)['ids'];assert pred.shape==gt.shape and pred.dtype==np.uint8 and pred.max()<10;valid=gt!=255;cm=np.bincount(gt[valid].astype(np.int64)*10+pred[valid].astype(np.int64),minlength=100).reshape(10,10);assert int(cm.sum())==int(valid.sum());total+=cm;path=dest/f"{row['capture_index']:06d}.png";Image.fromarray(pred).save(path);record=dict(seed=model['seed'],training_domain=model['domain'],target_domain=domain,capture_index=row['capture_index'],location_group=row['location_group'],RGB_sha256=sha(rgbfile),shared_GT_sha256=sha(gtfile),prediction=path.relative_to(root).as_posix(),prediction_sha256=sha(path),confusion=cm.tolist(),summary=summary(cm));records.append(record);frames.append(record)
    if model['seed']==50 and row['capture_index'] in examples:
     iy=examples.index(row['capture_index']);offset=0 if domain=='raster' else 3
     items=[(offset,rgb,'RGB'),(offset+1,palette255[gt],'shared native GT'),(offset+2,palette[pred],model['domain']+' trained pred')]
     # Separate fixed training-arm panels avoid overwriting one model's predictions.
     for ix,image,label in items:
      thumb=Image.fromarray(image);thumb.thumbnail((380,310));target=out/(f'example-{row["capture_index"]}-{domain}-{model["domain"]}-'+label.replace(' ','_')+'.png');Image.fromarray(image).save(target)
   cell=dict(seed=model['seed'],training_domain=model['domain'],target_domain=domain,weights_sha256=model['weights_sha256'],selected_epoch=model['selected_epoch'],updates=model['updates'],confusion=total.tolist(),summary=summary(total),frames=records);save(name+'-'+domain+'.json',cell);cells.append(cell)
  del segmenter;torch.cuda.empty_cache()
 contrasts=[]
 for seed in freeze['selected_seed_prefix']:
  get=lambda train,target:next(c for c in cells if c['seed']==seed and c['training_domain']==train and c['target_domain']==target)
  a1=get('PT','PT');b1=get('raster','PT');contrasts.append(dict(seed=seed,PT_target_core_PTtrained_minus_rastertrained=a1['summary']['core']-b1['summary']['core'],PT_target_bus_PTtrained_minus_rastertrained=a1['summary']['bus']-b1['summary']['bus'],per_class_PT_target_IoU_difference=[x-y if x is not None and y is not None else None for x,y in zip(a1['summary']['IoU_per_class'],b1['summary']['IoU_per_class'])]))
 values=[r['PT_target_core_PTtrained_minus_rastertrained'] for r in contrasts];save('RESULTS.json',dict(utc=datetime.now(timezone.utc).isoformat(),all_models_freeze_sha256=sha(fp),final_data_sha256=sha(dp),portable_index_sha256=sha(ip),source_sha256=sha(Path(__file__)),planned_seeds=[50,51,52],actual_seed_prefix=freeze['selected_seed_prefix'],model_count=len(freeze['models']),all4cells_per_seed=cells,per_seed_primary_contrasts=contrasts,contrast_descriptive=dict(mean=statistics.mean(values),minimum=min(values),maximum=max(values),population_SD=statistics.pstdev(values)),all_frames=frames,all20FINAL_included=True,ignore255_only=True,models_or_recipes_selected_from_FINAL=False,winning_seed_selection=False,no_independent_pixel_or_frame_CI=True,wall_seconds=time.monotonic()-start,scope=data['scope'],radiometric_physical_nativeMDL_or_PPO_improvement_claim=False));save('status.json',dict(state='complete',cells=len(cells),predictions=len(frames),all20_included=True))
except BaseException as e:save('status.json',dict(state='failed',error=type(e).__name__+': '+str(e),no_automatic_retry=True));raise
