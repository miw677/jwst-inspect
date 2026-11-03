"""Three paired seeds, equal updates, own-domain DEV; FINAL inputs never opened."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,sys,time,random,subprocess,shutil
p=argparse.ArgumentParser();p.add_argument('--protocol-sha256',required=True);p.add_argument('--data-sha256',required=True);a=p.parse_args()
root=Path('/root/methodology-correction-20261019');out=root/'matched-training120';assert not out.exists();out.mkdir()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(name,data):
 path=out/name;tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)
def state(phase,**data):save('status.json',dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**data))
try:
 import numpy as np, torch
 import torch.nn.functional as F
 from PIL import Image,__version__ as pillow
 protocol=root/'PROTOCOL-FROZEN033.json';assert sha(protocol)==a.protocol_sha256;contract=json.loads(protocol.read_bytes());assert contract['main_training_qualified'] is True
 assert sha(root/'PROTOCOL.json')==contract['predeclared_protocol_sha256'];pre=json.loads((root/'PROTOCOL.json').read_bytes());assert pre['seeds']==[50,51,52] and pre['updates_per_model']==1950 and not pre['early_stopping']
 qualification=root/contract['qualification']['path'];assert sha(qualification)==contract['qualification']['sha256'];assert json.loads(qualification.read_bytes())['main_training_qualified'] is True
 splitpath=root/'SPLIT.json';assert sha(splitpath)==pre['split_sha256'];split=json.loads(splitpath.read_bytes());index=root/'train-dev-data033.json';assert sha(index)==a.data_sha256;data=json.loads(index.read_bytes());assert data['completed'] and len(data['rows'])==85
 assert sha(Path(__file__))==contract['training_source_sha256'];constructor=root/'train-code033/unet_model.py';assert sha(constructor)==contract['constructor_sha256'];sys.path.insert(0,str(constructor.parent));from unet_model import UNet
 architecture=dict(id='unet-32-64-128-256-transpose-v1',channels=[32,64,128,256],input_channels=3,num_classes=10,norm='group',groups=8)
 assert torch.cuda.is_available() and torch.cuda.device_count()==1;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 deadline=datetime.fromisoformat(contract['all_model_and_recipe_freeze_latest_utc'].replace('Z','+00:00')).timestamp();assert time.time()<deadline
 def checked(record):
  q=Path(record['path']);assert not q.is_absolute() and '..' not in q.parts;p=root/q;assert sha(p)==record['sha256'];return p
 acceptance=checked(data['data_quality_acceptance']);qa=json.loads(acceptance.read_bytes());assert qa['all85pairs_technical_checks_pass'] and qa['corrected_scene_and_camera_units_verified'] and qa['independent_image_semantic_review_accepted'];assert qa['unrepaired_or_unmatched_exclusions']==0
 amendment=checked(contract['scope_amendment']);scope=json.loads(amendment.read_bytes());assert scope['parent_split_sha256']==sha(splitpath) and scope['no_new_FINAL_RGB_GT_predictions_scores_opened'];assert qa['scope_amendment_sha256']==sha(amendment)
 assert [r['capture_index'] for r in data['rows']]==list(range(85))
 # Aspect ratio remains identical in both domains. Native GT stays unmodified for all DEV scoring.
 def prepare(image):
  w,h=image.size;scale=min(1920/w,1080/h);nw,nh=round(w*scale),round(h*scale);left,top=(1920-nw)//2,(1080-nh)//2
  canvas=Image.new('RGB',(1920,1080),0);canvas.paste(image.convert('RGB').resize((nw,nh),Image.Resampling.BICUBIC),(left,top));x=torch.from_numpy(np.array(canvas,dtype=np.float32)/255).permute(2,0,1)[None].cuda();return x,(left,top,nw,nh)
 cache=[];counts=np.zeros(10,dtype=np.int64);bindings=[]
 for row in data['rows']:
  i=row['capture_index'];s=split['rows'][i];assert i<85 and row['split']==s['split'] and row['location_group']==s['location_group'] and row['split'] in ['TRAIN','DEV']
  gtfile=checked(row['shared_GT']);raw=np.array(Image.open(gtfile),copy=True);assert set(np.unique(raw)).issubset({*range(10),255});xs={};box=None
  for domain in ['raster','PT']:
   image=Image.open(checked(row[domain+'_RGB']));assert image.mode=='RGB' and image.size==(raw.shape[1],raw.shape[0]);x,b=prepare(image);assert box is None or box==b;box=b;xs[domain]=x
  left,top,nw,nh=box
  if row['split']=='TRAIN':
   counts+=np.bincount(raw[raw!=255],minlength=10);small=np.asarray(Image.fromarray(raw).resize((nw,nh),Image.Resampling.NEAREST));target=np.full((1080,1920),255,dtype=np.uint8);target[top:top+nh,left:left+nw]=small;y=torch.as_tensor(target,dtype=torch.long,device='cuda')
  else:y=torch.as_tensor(raw,dtype=torch.long,device='cuda')
  cache.append(dict(row=row,x=xs,y=y,box=box));bindings.append(dict(capture_index=i,split=row['split'],location_group=row['location_group'],letterbox=list(box),raster_RGB_sha256=row['raster_RGB']['sha256'],PT_RGB_sha256=row['PT_RGB']['sha256'],GT_sha256=row['shared_GT']['sha256']));state('loading_only_TRAIN_DEV',state='running',loaded=len(cache),total=85)
 train=[r for r in cache if r['row']['split']=='TRAIN'];dev=[r for r in cache if r['row']['split']=='DEV'];assert len(train)==65 and len(dev)==20
 freq=counts/counts.sum();present=freq>0;weights=np.ones(10,dtype=np.float32);weights[present]=np.clip(np.median(freq[present])/freq[present],.1,10);cw=torch.as_tensor(weights,device='cuda');save('input-binding.json',dict(rows=bindings,native_TRAIN_GT_counts=counts.tolist(),shared_class_weights=weights.tolist(),FINAL_inputs_opened=0))
 def tensor_hash(state_dict):
  h=hashlib.sha256()
  for k,t in sorted(state_dict.items()):h.update(k.encode());h.update(str(t.dtype).encode());h.update(json.dumps(list(t.shape)).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 def summary(cm):
  z=cm.cpu().numpy() if isinstance(cm,torch.Tensor) else np.asarray(cm);u=z.sum(0)+z.sum(1)-np.diag(z);assert all(u[c]>0 for c in [1,3,4]);iou=np.divide(np.diag(z),u,out=np.zeros(10,dtype=np.float64),where=u>0);return dict(core=float(iou[[3,1,4]].mean()),bus=float(iou[4]),IoU_per_class=[float(v) if u[i]>0 else None for i,v in enumerate(iou)])
 def evaluate(net,domain,export=None):
  net.eval();total=torch.zeros((10,10),dtype=torch.long,device='cuda');rows=[]
  if export:export.mkdir()
  with torch.inference_mode():
   for r in dev:
    left,top,nw,nh=r['box'];logits=net(r['x'][domain]).float()[...,top:top+nh,left:left+nw];logits=F.interpolate(logits,size=tuple(r['y'].shape),mode='bilinear',align_corners=False);pred=logits.argmax(1)[0];y=r['y'];valid=y!=255;cm=torch.bincount(y[valid]*10+pred[valid],minlength=100).reshape(10,10);total+=cm;record=dict(capture_index=r['row']['capture_index'],confusion=cm.cpu().tolist())
    if export:
     p=export/f"{r['row']['capture_index']:06d}.png";Image.fromarray(pred.to(torch.uint8).cpu().numpy()).save(p);record.update(prediction=p.relative_to(out).as_posix(),prediction_sha256=sha(p))
    rows.append(record)
  return dict(confusion=total.cpu().tolist(),summary=summary(total),frames=rows)
 runtime=dict(torch=torch.__version__,CUDA=torch.version.cuda,numpy=np.__version__,Pillow=pillow,python=sys.version,GPU=torch.cuda.get_device_name(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),AMP=False,TF32_matmul=torch.backends.cuda.matmul.allow_tf32,TF32_cudnn=torch.backends.cudnn.allow_tf32,all_selected_same_host_and_runtime=True)
 save('run-manifest.json',dict(protocol_sha256=sha(protocol),data_sha256=sha(index),training_source_sha256=sha(Path(__file__)),constructor_sha256=sha(constructor),architecture=architecture,runtime=runtime,FINAL_inputs_opened=0));freezes=[];completed_seeds=[];pair_walls=[]
 for seed in [50,51,52]:
  estimated_pair_seconds=max(pair_walls)*1.35 if pair_walls else 900
  if time.time()+estimated_pair_seconds+90>=deadline:
   save('SEED-BUDGET-STOP.json',dict(utc=datetime.now(timezone.utc).isoformat(),next_seed=seed,completed_seed_prefix=completed_seeds,estimated_pair_seconds=estimated_pair_seconds,reason='Clock/throughputonly,beforestartingnextpair;noaccuracyselection',all_started_pairs_complete=True));break
  pair_start=time.monotonic()
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);initial={k:v.detach().cpu().clone() for k,v in UNet(architecture).state_dict().items()};initial_hash=tensor_hash(initial);generator=torch.Generator().manual_seed(seed);orders=[torch.randperm(65,generator=generator).tolist() for _ in range(30)];save(f'seed{seed}-orders.json',dict(seed=seed,orders=orders,initial_tensor_sha256=initial_hash));torch.save(initial,out/f'seed{seed}-initial.pt')
  for domain in ['raster','PT']:
   modeldir=out/f'seed{seed}-{domain}';modeldir.mkdir();checkpoints=modeldir/'checkpoints';checkpoints.mkdir();torch.cuda.reset_peak_memory_stats();net=UNet(architecture);net.load_state_dict(initial,strict=True);assert tensor_hash(net.state_dict())==initial_hash;net=net.float().cuda();optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);history=[];best=None;updates=0;start=time.monotonic()
   for epoch,order in enumerate(orders,1):
    assert time.time()+max(30,history[-1]['epoch_wall_seconds']*1.2 if history else 30)<deadline,'Fixed experiment freeze: retain incomplete pair; no unequal-budget confirmatory comparison'
    then=time.monotonic();net.train();loss_sum=0.
    for step,j in enumerate(order,1):
     r=train[j];optimizer.zero_grad(set_to_none=True);logits=net(r['x'][domain]);loss=F.cross_entropy(logits,r['y'][None],weight=cw,ignore_index=255);assert torch.isfinite(loss).item();loss.backward();optimizer.step();loss_sum+=float(loss.detach());updates+=1;del loss,logits
     if step%5==0:state('training',state='running',seed=seed,domain=domain,epoch=epoch,step=step,updates=updates)
    torch.cuda.synchronize();training_wall=time.monotonic()-then;state('own_domain_DEV',state='running',seed=seed,domain=domain,epoch=epoch);val=evaluate(net,domain);key=(val['summary']['core'],val['summary']['bus'],-epoch);checkpoint=checkpoints/f'epoch-{epoch:03d}.pt';torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},checkpoint);record=dict(epoch=epoch,updates=updates,loss=loss_sum/65,train_wall_seconds=training_wall,training_images_per_second=65/training_wall,epoch_wall_seconds=time.monotonic()-then,validation=val,selection_key=list(key),checkpoint=checkpoint.relative_to(out).as_posix(),checkpoint_sha256=sha(checkpoint));history.append(record)
    with (modeldir/'epoch-metrics.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
    if best is None or key>tuple(best['selection_key']):best=record
    torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,protocol_sha256=sha(protocol),seed=seed,domain=domain),modeldir/'last-resume.pt');state('epoch_complete',state='running',seed=seed,domain=domain,epoch=epoch,core=key[0],bus=key[1]);print(json.dumps(dict(seed=seed,domain=domain,epoch=epoch,core=key[0],wall_seconds=record['epoch_wall_seconds'])),flush=True)
   assert updates==1950 and len(history)==30;selected=modeldir/'selected-model.pt';shutil.copyfile(out/best['checkpoint'],selected);net.load_state_dict(torch.load(selected,map_location='cpu',weights_only=True),strict=True);replay=evaluate(net,domain,modeldir/'selected-DEV-masks');assert replay['confusion']==best['validation']['confusion'];(modeldir/'SELECTED-DEV-REPLAY.json').write_text(json.dumps(replay,indent=2));freeze=dict(seed=seed,domain=domain,frozen_utc=datetime.now(timezone.utc).isoformat(),weights=selected.relative_to(out).as_posix(),weights_sha256=sha(selected),selected_epoch=best['epoch'],selected_DEV=best['validation']['summary'],selection='Own-domain DEV core, bus, earliest; all30epochs considered',updates=updates,epochs=30,initial_tensor_sha256=initial_hash,view_order_sha256=sha(out/f'seed{seed}-orders.json'),protocol_sha256=sha(protocol),FINAL_inputs_opened=0,DEV_confusion_replay_exact=True,wall_seconds=time.monotonic()-start,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated());(modeldir/'MODEL-FREEZE.json').write_text(json.dumps(freeze,indent=2));freezes.append(freeze);del net,optimizer;torch.cuda.empty_cache()
  completed_seeds.append(seed);pair_walls.append(time.monotonic()-pair_start)
 assert completed_seeds==[50,51,52][:len(completed_seeds)] and len(completed_seeds)>=1 and len(freezes)==2*len(completed_seeds) and all(f['updates']==1950 for f in freezes)
 assert time.time()<deadline,'Allselectedmodel/settingsfreezemustprecede20UTC'
 for seed in completed_seeds:assert len({f['initial_tensor_sha256'] for f in freezes if f['seed']==seed})==1 and len({f['view_order_sha256'] for f in freezes if f['seed']==seed})==1
 save('ALL-MODELS-FROZEN.json',dict(selected_seed_prefix=completed_seeds,planned_seeds=[50,51,52],seed_count_stopped_only_by_clock_not_accuracy=True,no_winner_seed_selection=True,frozen_utc=datetime.now(timezone.utc).isoformat(),models=freezes,all_equal_updates=True,paired_initial_states_and_orders_match=True,FINAL_images_GT_scores_opened=0,source_sha256=sha(Path(__file__)),protocol_sha256=sha(protocol),data_sha256=sha(index)));state('all_selected_models_frozen',state='complete',models=len(freezes),FINAL_inputs_opened=0)
except BaseException as e:state('failed_preserve_all_checkpoints_no_automatic_restart',state='failed',error=type(e).__name__+': '+str(e));raise
