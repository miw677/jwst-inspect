"""One predeclared native-appearance fit; same optimization body as004."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib,subprocess,tarfile,time,threading,importlib.util,shutil,random
base=Path('/root/ppo-unet-integration-20h/showcase57');root=base/'native-adaptation025';inputs=root/'metadata';data_inputs=inputs;out=root/'training001'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
protocol_pin=sys.argv[sys.argv.index('--protocol-sha256')+1]
assert not out.exists();out.mkdir()
def persist(name,value):
 p=out/name;t=p.with_suffix('.pending');t.write_text(json.dumps(value,indent=2,allow_nan=False));t.replace(p)
def state(phase,**extra):persist('status.json',dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),**extra))
protocol=json.loads((inputs/'PROTOCOL.json').read_bytes());recipe=protocol['recipe'];classes=protocol['classes'];nc=len(classes);core=protocol['core_classes'];id2name={v:k for k,v in classes.items()}
assert sha(inputs/'PROTOCOL.json')==protocol_pin
stop=threading.Event();telemetry_thread=None
try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image,__version__ as pillow_version
    assert torch.__version__=='2.11.0+cu128' and torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    random.seed(recipe['seed']);np.random.seed(recipe['seed']);torch.manual_seed(recipe['seed']);torch.cuda.manual_seed_all(recipe['seed'])
    generator=torch.Generator().manual_seed(recipe['seed'])
    prop=torch.cuda.get_device_properties(0);uuid=str(prop.uuid);uuid=uuid if uuid.startswith('GPU-') else 'GPU-'+uuid
    def telemetry():
        with (out/'gpu-telemetry.csv').open('x') as stream:
            while not stop.is_set():
                r=subprocess.run(['nvidia-smi','-i',uuid,'--query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                stream.write(r.stdout);stream.flush();stop.wait(float(os.getenv('ADAPT_TELEMETRY_S','5')))
    telemetry_thread=threading.Thread(target=telemetry,daemon=True);telemetry_thread.start()
    def module(name,path):
        s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
    architecture=module('adaptation_constructor',data_inputs/'unet_model.py');metrics=module('canonical_metrics',data_inputs/'metrics.py')
    weights=base/'inputs/adapted.pt';assert sha(weights)==recipe['init_weights_sha256']
    net=architecture.UNet(recipe['architecture']).float();net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True);net.to('cuda')
    def bn_digest():
        h=hashlib.sha256()
        for n,b in net.named_buffers():
            if any(x in n for x in ('running_mean','running_var','num_batches_tracked')):h.update(n.encode());h.update(b.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    initial_bn=bn_digest()
    manifest=dict(protocol_sha256=protocol_pin,protocol=protocol,source_sha256=sha(Path(__file__)),constructor_sha256=sha(data_inputs/'unet_model.py'),metrics_sha256=sha(data_inputs/'metrics.py'),
        initial_weights_sha256=sha(weights),GPU_uuid=uuid,GPU=prop.name,GPU_physical_memory_mib=prop.total_memory/2**20,
        runtime=dict(torch=torch.__version__,numpy=np.__version__,Pillow=pillow_version,CUDA=torch.version.cuda,python=sys.version),
        effective_GPU_processes=1,preparation_workers=1,input_cache='one deterministic PIL preprocessing pass, then persistent per-image CUDA tensors preserving HWC-derivedNCHW strides',
        CPU_fidelity_reason='Pinned PIL/NumPy preparation matches archived inference exactly; all model/loss/native confusion/pixel reductions execute on owned CUDA',
        initial_BN_buffer_sha256=initial_bn,new_evaluation_outcomes_opened=False)
    persist('run-manifest.json',manifest);state('verifying_and_preloading_fixed_development_data',state='running')
    verified={}
    def resolve(r):
        p=Path(r['path']);p=p if p.is_absolute() else data_inputs/p
        assert p.resolve().is_relative_to(inputs.resolve()) or p.resolve().is_relative_to(data_inputs.resolve()) or p.resolve().is_relative_to((base/'native-adaptation020/development-pairs').resolve()),p
        if str(p) not in verified:
            assert sha(p)==r['sha256'],p;verified[str(p)]=r['sha256']
        return p
    def target(image,labels):
        assert image.mode=='L' and labels['ignore_id']==255 and set(labels['class_ids']).issubset(classes)
        raw=torch.as_tensor(np.array(image,copy=True),device='cuda',dtype=torch.long)
        lut=torch.full((256,),255,device='cuda',dtype=torch.long)
        for name,i in labels['class_ids'].items():lut[i]=classes[name]
        known=torch.zeros((256,),device='cuda',dtype=torch.bool);known[255]=True
        for i in labels['class_ids'].values():known[i]=True
        assert bool(known[raw].all());return lut[raw]
    def rgb_tensor(image):
        image=image.convert('RGB')
        if image.size!=tuple(recipe['input']):image=image.resize(tuple(recipe['input']))
        return torch.from_numpy(np.array(image,dtype=np.float32)/255.0).permute(2,0,1)[None].to('cuda')
    training=[];validation=[];native_counts=torch.zeros(nc,device='cuda',dtype=torch.long);sampled_counts=native_counts.clone();hist=torch.zeros(256,device='cuda',dtype=torch.long)
    stride=int(os.getenv('ADAPT_WEIGHT_STRIDE','4'));assert stride==4
    for i,r in enumerate(protocol['train']):
        rgb_path=resolve(r['rgb']);gt_path=resolve(r['GT']);labels=json.loads(resolve(r['labels']).read_bytes())
        with Image.open(rgb_path) as image,Image.open(gt_path) as gt:
            assert image.size==gt.size
            y=target(gt,labels);valid=y!=255
            native_counts+=torch.bincount(y[valid],minlength=nc)
            sampled=y[::stride,::stride];sampled_counts+=torch.bincount(sampled[sampled!=255],minlength=nc)
            foreground=(y!=classes['background'])&valid
            pixels=torch.as_tensor(np.array(image.convert('RGB'),copy=True),device='cuda')
            hist+=torch.bincount(pixels[foreground].long().reshape(-1),minlength=256)
            x=rgb_tensor(image);yt=target(gt.resize(tuple(recipe['input']),Image.Resampling.NEAREST),labels)
        training.append((x,yt,r));del y,valid,foreground,pixels,sampled
        if (i+1)%int(os.getenv('ADAPT_PRELOAD_PROGRESS','10'))==0:state('preloading_training',state='running',loaded=i+1,total=len(protocol['train']))
    gt_cache={}
    for r in protocol['validation']:
        rgb_path=resolve(r['rgb']);gt_path=resolve(r['GT']);labels=json.loads(resolve(r['labels']).read_bytes())
        with Image.open(rgb_path) as image:
            if r['GT']['sha256'] not in gt_cache:
                with Image.open(gt_path) as gt:gt_cache[r['GT']['sha256']]=target(gt,labels)
            y=gt_cache[r['GT']['sha256']];assert image.size==(y.shape[1],y.shape[0]);x=rgb_tensor(image)
        validation.append((x,y,r))
    counts=sampled_counts.cpu().numpy();freq=counts/max(1,counts.sum());present=freq>0;cw=np.ones(nc,dtype=np.float32);cw[present]=np.clip(np.median(freq[present])/freq[present],.1,10.)
    weight_tensor=torch.as_tensor(cw,device='cuda');native=native_counts.cpu().tolist();hist_cpu=hist.cpu().tolist()
    persist('domain-diagnosis.json',dict(prior_domain=protocol['domain_diagnosis'],actual_native_training_GT_counts={n:native[c] for n,c in classes.items()},
        actual_native_training_GT_fractions={n:native[c]/sum(native) for n,c in classes.items()},sampled_training_class_counts={n:int(counts[c]) for n,c in classes.items()},
        class_weights={n:float(cw[c]) for n,c in classes.items()},foreground_RGB_channel_histogram=hist_cpu,
        foreground_saturated_channel_fraction=sum(hist_cpu[250:])/max(1,sum(hist_cpu)),taxonomy_validated=True,
        training_source='fixed50T42_nativeappearance_bothmodes',validation_source='separate_original_development031_12paired',independent_evaluation_opened=False))
    torch.cuda.synchronize();cache_gb=torch.cuda.memory_allocated()/2**30
    persist('input-cache.json',dict(training_images=len(training),validation_images=len(validation),GPU_cache_gb=cache_gb,first_input_stride=list(training[0][0].stride()),
        all_input_hashes_verified=len(verified),classes=classes,class_weights={n:float(cw[c]) for n,c in classes.items()}))
    opt=torch.optim.AdamW(net.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'])
    def eval_model(export=None):
        net.eval();totals={a:torch.zeros((nc,nc),device='cuda',dtype=torch.long) for a in ('rt','pt')};rows=[]
        if export:export.mkdir()
        with torch.inference_mode():
            for x,y,r in validation:
                logits=net(x).float();logits=F.interpolate(logits,size=tuple(y.shape),mode='bilinear',align_corners=False);pred=logits.argmax(1)[0];valid=y!=255
                cm=torch.bincount(y[valid]*nc+pred[valid],minlength=nc*nc).reshape(nc,nc);totals[r['arm']]+=cm
                one=metrics.Confusion(nc);one.m=cm.cpu().tolist();row=dict(capture_index=r['capture_index'],arm=r['arm'],confusion=one.m,summary=metrics.summarize(one,id2name,core),RGB_sha256=r['rgb']['sha256'],GT_sha256=r['GT']['sha256'])
                if export:
                    name=str(r['capture_index'])+'-'+r['arm']+'-prediction.png';Image.fromarray(pred.to(torch.uint8).cpu().numpy()).save(export/name);row.update(prediction=name,prediction_sha256=sha(export/name))
                rows.append(row);del logits,pred,valid,cm
        pooled={};confusions={}
        for arm,cm in totals.items():
            one=metrics.Confusion(nc);one.m=cm.cpu().tolist();pooled[arm]=metrics.summarize(one,id2name,core);confusions[arm]=one.m
        return dict(pooled=pooled,pooled_confusion=confusions,frames=rows)
    initial_validation=eval_model();persist('INITIAL-VALIDATION.json',initial_validation)
    checkpoints=out/'checkpoints';checkpoints.mkdir();best=None;early_best=-float('inf');stale=0;history=[];started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,recipe['max_epochs']+1):
        net.train()
        for layer in net.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        torch.cuda.synchronize();epoch_start=time.monotonic();loss_total=0.
        for step,index in enumerate(torch.randperm(len(training),generator=generator).tolist(),1):
            x,y,r=training[index];opt.zero_grad(set_to_none=True);logits=net(x)
            loss=F.cross_entropy(logits,y[None],weight=weight_tensor,ignore_index=255);assert bool(torch.isfinite(loss))
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),recipe['gradient_clip_norm']);opt.step();loss_total+=float(loss.detach())
            del logits,loss
            if step%int(os.getenv('ADAPT_PROGRESS_STEPS','10'))==0:state('training',state='running',epoch=epoch,step=step,total=len(training),mean_loss=loss_total/step)
        torch.cuda.synchronize();train_wall=time.monotonic()-epoch_start;state('development_validation',state='running',epoch=epoch)
        val_start=time.monotonic();evaluation=eval_model();torch.cuda.synchronize();val_wall=time.monotonic()-val_start
        cores=[evaluation['pooled'][a]['mIoU_core'] for a in ('rt','pt')];buses=[evaluation['pooled'][a]['per_class']['bus']['IoU'] for a in ('rt','pt')]
        key=(min(cores),sum(cores)/len(cores),min(buses),-epoch)
        checkpoint=checkpoints/f'epoch-{epoch:03d}.pt';torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},checkpoint)
        entry=dict(epoch=epoch,training_loss=loss_total/len(training),train_wall_seconds=train_wall,validation_wall_seconds=val_wall,
            effective_training_images_per_second=len(training)/train_wall,validation=evaluation,checkpoint=checkpoint.relative_to(out).as_posix(),checkpoint_sha256=sha(checkpoint),selection_key=list(key))
        history.append(entry)
        with (out/'epoch-metrics.jsonl').open('a') as stream:stream.write(json.dumps(entry)+'\n')
        if best is None or key>tuple(best['selection_key']):best=entry;persist('best-so-far.json',entry)
        if min(cores)>early_best+float(os.getenv('ADAPT_EARLY_MIN_IMPROVEMENT','0.001')):early_best=min(cores);stale=0
        else:stale+=1
        pending=out/'last-resume.pending.pt';torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,generator_state=generator.get_state(),protocol_sha256=protocol_pin),pending);pending.replace(out/'last-resume.pt')
        assert bn_digest()==initial_bn,'Frozen BN buffers changed'
        state('epoch_complete',state='running',epoch=epoch,RTPT_core=cores[0],PT_core=cores[1],RTPT_bus=buses[0],PT_bus=buses[1],stale_epochs=stale,peak_GPU_allocated_gb=torch.cuda.max_memory_allocated()/2**30)
        print(json.dumps(dict(epoch=epoch,RTPT_core=cores[0],PT_core=cores[1],training_loss=entry['training_loss'],stale_epochs=stale)),flush=True)
        if stale>=int(os.getenv('ADAPT_EARLY_PATIENCE','5')):break
    selected=out/'selected-model.pt';shutil.copyfile(out/best['checkpoint'],selected);net.load_state_dict(torch.load(selected,map_location='cpu',weights_only=True),strict=True)
    replay=eval_model(out/'selected-validation-masks');assert replay['pooled_confusion']==best['validation']['pooled_confusion'],'Selected checkpoint replay differs'
    persist('selected-validation.json',replay)
    reference=initial_validation['pooled'];candidate=replay['pooled']
    promoted=all(candidate[a]['mIoU_core']>=reference[a]['mIoU_core']+.02 and candidate[a]['per_class']['bus']['IoU']>=reference[a]['per_class']['bus']['IoU'] for a in ('rt','pt'))
    selection=dict(schema='development-selected-adaptation-v1',selected_epoch=best['epoch'],checkpoint_sha256=sha(selected),protocol_sha256=protocol_pin,
        development_promising=promoted,primary_reference_replaced=False,independent_confirmation_required=True,independent_evaluation_outcomes_opened=False,
        baseline=reference,adapted=candidate,epochs_completed=len(history),stopping_reason='patience' if stale>=5 else 'max20',
        frozen_BN_buffer_sha256=bn_digest(),native_validation_replay_exact=True,all_checkpoints_retained=True,wall_seconds=time.monotonic()-started,
        peak_GPU_allocated_gb=torch.cuda.max_memory_allocated()/2**30)
    persist('SELECTION-FREEZE.json',selection);assert sha(inputs/'PROTOCOL.json')==protocol_pin
    state('adaptation_complete_selected_weights_frozen',state='complete',development_promising=promoted,selected_epoch=best['epoch'],checkpoint_sha256=sha(selected))
except BaseException as exc:
    state('failed_no_automatic_retry',state='failed',error=f'{type(exc).__name__}: {exc}');raise
finally:
    stop.set()
    if telemetry_thread:telemetry_thread.join()
    paths=[p for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('OUTPUTS.json','evidence.tar.gz','retention.json')]
    records=[dict(path=p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in paths]
    persist('OUTPUTS.json',dict(files=records,protocol_sha256=protocol_pin,all_failed_and_completed_checkpoints_preserved=True))
    with tarfile.open(out/'evidence.tar.gz','x:gz') as t:
        for p in paths:t.add(p,arcname=p.relative_to(out).as_posix())
        t.add(out/'OUTPUTS.json',arcname='OUTPUTS.json')
    persist('retention.json',dict(archive_sha256=sha(out/'evidence.tar.gz'),archive_bytes=(out/'evidence.tar.gz').stat().st_size,custodian_deposition=False))
