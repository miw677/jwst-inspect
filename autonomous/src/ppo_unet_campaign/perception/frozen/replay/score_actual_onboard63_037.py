"""Actual archived63 RGB: new frozen legacy inference, cached deployed candidate masks."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,importlib.util,os,sys,time
p=argparse.ArgumentParser()
for k in ['inputs','trainer','metrics','contract','baseline','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();assert not a.output.exists();sha=lambda f:hashlib.file_digest(f.open('rb'),'sha256').hexdigest();d=json.loads(a.inputs.read_bytes());assert [r['capture_index'] for r in d['frames']]==list(range(63))
assert sha(a.baseline)=='17645545a64751c78e69e1dc6cb91d78c15025d9e214a2af84c157101907c9cc'
assert sha(a.trainer)=='5b7dab53b58d1e60bfb8794ba29d5179876e83899ead76a74fb111acbf564310' and sha(a.metrics)=='ca0274b8654876d510a3ac5f8b9a0e5533d96f3c2f9a59603f55298fd33655d9'
for k in ['UNET_NORM','UNET_GROUPS','GN_GROUPS','NORM','EMA_DECAY','EMA_ENABLED']:os.environ.pop(k,None)
os.environ.update(DATASET=str(a.output),OUT=str(a.output),SPLITS='',B3_MANIFEST='',CONTRACT_PATH=str(a.contract),TAXONOMY='group2',DATASET_LAYOUT='factory',MODEL='unet',MLFLOW_ENABLED='0',RESUME='0',IMG_W='1920',IMG_H='1080',AMP='off',TF32='0',CUDNN_BENCHMARK='0',CHANNELS_LAST='0',DEV_ONLY='1',UNET_NORM='batch',GN_GROUPS='8')
sys.path.insert(0,str(a.trainer.parent))
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
M=load('metrics',a.metrics);PB=load('onboard_perception_baseline',a.trainer)
import numpy as np,torch
from PIL import Image,__version__ as pillow
import torch.nn.functional as F
assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
net=PB.UNet(PB.NUM_CLASSES).float();net.load_state_dict(torch.load(a.baseline,map_location='cpu',weights_only=True),strict=True);net.to('cuda').eval()
classes=dict(PB.NAME2ID);names={v:k for k,v in classes.items()};totals={n:M.Confusion(PB.NUM_CLASSES) for n in ['baseline_mixed004','candidate_cached_deployed']};rows=[];a.output.mkdir();base=a.inputs.parent;started=time.monotonic()
def bound(rec):
 f=(base/rec['path']).resolve();f.relative_to(base.resolve());assert sha(f)==rec['sha256'];return f
def summarize(pred,target):
 valid=target!=255;counts=np.bincount((target[valid].astype(np.int64)*PB.NUM_CLASSES+pred[valid]).ravel(),minlength=PB.NUM_CLASSES**2);cm=M.Confusion(PB.NUM_CLASSES);cm.m=counts.reshape(PB.NUM_CLASSES,PB.NUM_CLASSES).tolist();return cm,M.summarize(cm,names,PB.CORE_CLASSES)
with torch.no_grad():
 for row in d['frames']:
  i=row['capture_index'];rgb=bound(row['RGB']);side=json.loads(bound(row['camera_sidecar']).read_bytes());assert side['camera_parameter_validation']['passed'] and side['image_sha256']==row['RGB']['sha256']
  labels=json.loads(bound(row['GT']['component_labels']).read_bytes());raw=np.asarray(Image.open(bound(row['GT']['component_gt'])));target=np.full(raw.shape,255,dtype=np.uint8)
  for name,cid in labels['class_ids'].items():target[raw==cid]=classes[name]
  cached=json.loads(bound(row['cached_candidate_receipt']).read_bytes());pred=cached['prediction'];assert pred['source_png_sha256']==row['RGB']['sha256'] and pred['weights_sha256']=='5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee' and pred['manifest_sha256']=='626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9' and pred['class_ids']==classes
  ids=np.asarray(Image.open(bound(row['cached_candidate_mask'])));assert ids.shape==target.shape and hashlib.sha256(ids.tobytes()).hexdigest()==cached['gate']['prediction_mask_sha256']
  cm,summary=summarize(ids,target);totals['candidate_cached_deployed'].merge(cm);rec=dict(capture_index=i,RGB_sha256=row['RGB']['sha256'],GT_sha256=row['GT']['component_gt']['sha256'],candidate_cached_deployed=dict(summary=summary,confusion=cm.m,mask_file_sha256=row['cached_candidate_mask']['sha256'],mask_pixel_sha256=cached['gate']['prediction_mask_sha256']))
  image=Image.open(rgb).convert('RGB');assert image.size==(target.shape[1],target.shape[0]);image=image.resize((1920,1080));x=torch.from_numpy(np.array(image,dtype=np.float32)/255).permute(2,0,1)[None].to('cuda');logits=net(x).float();logits=F.interpolate(logits,size=target.shape,mode='bilinear',align_corners=False);ids=logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
  cm,summary=summarize(ids,target);totals['baseline_mixed004'].merge(cm);f=a.output/f'baseline_mixed004_{i:06d}.png';Image.fromarray(ids).save(f);rec['baseline_mixed004']=dict(summary=summary,confusion=cm.m,prediction=f.name,prediction_sha256=sha(f));rows.append(rec)
  with (a.output/f'scores_{i:06d}.json').open('x') as f:json.dump(rec,f,indent=2)
result=dict(completed=True,dataset_role='descriptive_baseline_mixed004_recorded_onboard_RGB',primary_captures=63,frames=rows,classes=classes,core_classes=list(PB.CORE_CLASSES),pooled={n:M.summarize(cm,names,PB.CORE_CLASSES) for n,cm in totals.items()},pooled_confusions={n:cm.m for n,cm in totals.items()},
 inputs_sha256=sha(a.inputs),metrics_sha256=sha(a.metrics),trainer_sha256=sha(a.trainer),baseline_weights_sha256=sha(a.baseline),candidate_weights_sha256='5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee',candidate_masks_reused_without_inference=True,baseline_forward_per_baseline_mixed004_RGB=1,RGB_GT_or_candidate_mask_regenerated=False,
 preprocessing='Delivered mixed004: identical paired evaluator PIL RGB/default RGB bicubic1920x1080,float32/255 CHW,FP32/TF32off,native bilinear align_cornersFalse thenargmax; candidate: exact cached deployed portable masks and source receipts, no rerun.',runtime=dict(torch=torch.__version__,numpy=np.__version__,Pillow=pillow,CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name()),wall_seconds=time.monotonic()-started,
 scope='Actual archived onboard simulator RGB, frozen reference GT registered by source/pose/K and geometry checks. One prospectively initialized, qualified native mission; descriptive whole-flight perception, not independent adaptation selection or proof of improved closed-loop/physical performance.')
with (a.output/'ACTUAL-ONBOARD-RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(dict(completed=True,frames=63,pooled_core={n:s['mIoU_core'] for n,s in result['pooled'].items()},candidate_inference_reused=True)),flush=True)
