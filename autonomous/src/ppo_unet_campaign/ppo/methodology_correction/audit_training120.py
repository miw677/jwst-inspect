"""Audit transferred fresh matched fits; never train, infer, or open FINAL inputs."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,os,sys,io,tarfile
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from independent_metrics012 import summary,confusion,audit_selection
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def tensor_hash(tensors):
    h=hashlib.sha256()
    for k,t in sorted(tensors.items()):h.update(k.encode());h.update(str(t.dtype).encode());h.update(json.dumps(list(t.shape)).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['training-root','frozen-protocol','data-index','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--training-archive',type=Path);p.add_argument('--training-archive-sha256')
    p.add_argument('--protocol-sha256',required=True);p.add_argument('--data-sha256',required=True);a=p.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    assert sha(a.frozen_protocol)==a.protocol_sha256 and sha(a.data_index)==a.data_sha256
    protocol=read(a.frozen_protocol);assert protocol['main_training_qualified'];data=read(a.data_index);assert data['completed'] and [r['capture_index'] for r in data['rows']]==list(range(85))
    assert (a.training_archive is None)==(a.training_archive_sha256 is None)
    if a.training_archive:assert sha(a.training_archive)==a.training_archive_sha256
    tree=a.training_root;run=read(tree/'run-manifest.json');freeze_path=tree/'ALL-MODELS-FROZEN.json';freeze=read(freeze_path)
    assert run['protocol_sha256']==freeze['protocol_sha256']==a.protocol_sha256 and run['data_sha256']==freeze['data_sha256']==a.data_sha256
    assert run['training_source_sha256']==freeze['source_sha256']==protocol['training_source_sha256'];assert run['constructor_sha256']==protocol['constructor_sha256'] and run['FINAL_inputs_opened']==freeze['FINAL_images_GT_scores_opened']==0
    seeds=freeze['selected_seed_prefix'];assert 1<=len(seeds)<=3 and seeds==[50,51,52][:len(seeds)] and len(freeze['models'])==2*len(seeds)
    assert freeze['planned_seeds']==[50,51,52] and freeze['all_equal_updates'] and freeze['paired_initial_states_and_orders_match'] and freeze['no_winner_seed_selection'] and freeze['seed_count_stopped_only_by_clock_not_accuracy']
    deadline=datetime.fromisoformat(protocol['all_model_and_recipe_freeze_latest_utc'].replace('Z','+00:00'));assert datetime.fromisoformat(freeze['frozen_utc'].replace('Z','+00:00'))<deadline
    binding=read(tree/'input-binding.json');assert binding['FINAL_inputs_opened']==0 and len(binding['rows'])==85
    pooled=np.zeros(10,np.int64);gt={}
    for row,b in zip(data['rows'],binding['rows']):
        i=row['capture_index'];assert b['capture_index']==i and b['split']==row['split'] and b['location_group']==row['location_group'];assert b['letterbox']==[313,0,1294,1080]
        assert b['raster_RGB_sha256']==row['raster_RGB']['sha256'] and b['PT_RGB_sha256']==row['PT_RGB']['sha256'] and b['GT_sha256']==row['shared_GT']['sha256']
        gp=a.data_root/row['shared_GT']['path'];assert sha(gp)==row['shared_GT']['sha256'];g=np.asarray(Image.open(gp));assert g.shape==(2056,2464)
        if row['split']=='TRAIN':pooled+=np.bincount(g[g!=255],minlength=10)
        else:gt[i]=g
    assert len(gt)==20;np.testing.assert_array_equal(pooled,binding['native_TRAIN_GT_counts']);freq=pooled/pooled.sum();present=freq>0;cw=np.ones(10,np.float32);cw[present]=np.clip(np.median(freq[present])/freq[present],.1,10);np.testing.assert_array_equal(cw,np.asarray(binding['shared_class_weights'],np.float32))
    os.environ['CUDA_VISIBLE_DEVICES']='';import torch
    torch.set_num_threads(2);models=[];initial_hashes=[]
    for seed in seeds:
        orders_path=tree/f'seed{seed}-orders.json';orders=read(orders_path);assert orders['seed']==seed and len(orders['orders'])==30 and all(sorted(o)==list(range(65)) for o in orders['orders'])
        generator=torch.Generator().manual_seed(seed);assert orders['orders']==[torch.randperm(65,generator=generator).tolist() for _ in range(30)]
        initial_path=tree/f'seed{seed}-initial.pt'
        if initial_path.exists():
            initial=torch.load(initial_path,map_location='cpu',weights_only=True);initial_method='Actual transferred initial tensor file'
            initial_provenance=dict(path=str(initial_path.resolve()),sha256=sha(initial_path),bytes=initial_path.stat().st_size)
        elif a.training_archive:
            member=f'matched-training120/seed{seed}-initial.pt';found=False;members=None
            with tarfile.open(a.training_archive,'r|gz') as archive:
                for entry in archive:
                    if entry.name=='MEMBERS.json':
                        members={r['path']:r for r in json.load(archive.extractfile(entry))['files']}
                    elif entry.name==member:
                        assert members is not None and member in members
                        payload=archive.extractfile(entry).read();record=members[member]
                        assert len(payload)==record['bytes'] and hashlib.sha256(payload).hexdigest()==record['sha256']
                        initial=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True);found=True;break
            assert found,'Exact saved initial tensor member missing'
            initial_method='Actual saved initial tensors streamed from independently hash-bound retained archive; no duplicate extraction or cross-runtime RNG reconstruction'
            initial_provenance=dict(archive=dict(path=str(a.training_archive.resolve()),sha256=a.training_archive_sha256,bytes=a.training_archive.stat().st_size),member=member,member_sha256=record['sha256'],member_bytes=record['bytes'])
        else:
            # Node retains initial/checkpoint files compressed to avoid redundant
            # disk use. Independently regenerate the fixed CPU initialization;
            # exact tensor-hash equality is mandatory, never approximate parity.
            constructor=tree.parent/'train-code033/unet_model.py';assert sha(constructor)==protocol['constructor_sha256'];sys.path.insert(0,str(constructor.parent));from unet_model import UNet
            torch.manual_seed(seed);initial={k:v.detach().cpu().clone() for k,v in UNet(run['architecture']).state_dict().items()};initial_method='Exact CPU reconstruction from pinned constructor and seed; saved initial tensors remain retained compressed'
            initial_provenance=dict(constructor_path=str(constructor.resolve()),constructor_sha256=sha(constructor),seed=seed,exact_saved_tensor_hash_equality_required=True)
        initial_sha=tensor_hash(initial);assert initial_sha==orders['initial_tensor_sha256'];assert all(torch.isfinite(t).all().item() for t in initial.values());initial_hashes.append(initial_sha)
        for domain in ['raster','PT']:
            base=tree/f'seed{seed}-{domain}';f=read(base/'MODEL-FREEZE.json');globalf=next(x for x in freeze['models'] if x['seed']==seed and x['domain']==domain);assert f==globalf and f['FINAL_inputs_opened']==0 and f['DEV_confusion_replay_exact'] and f['protocol_sha256']==a.protocol_sha256
            assert f['initial_tensor_sha256']==initial_sha and f['view_order_sha256']==sha(orders_path);history=[json.loads(line) for line in (base/'epoch-metrics.jsonl').read_text().splitlines() if line.strip()];selection=audit_selection(history,f)
            for epoch in history:
                assert epoch['updates']==epoch['epoch']*65 and np.isfinite(epoch['loss']) and epoch['loss']>=0
                rows=epoch['validation']['frames'];assert [r['capture_index'] for r in rows]==list(gt);pooled_cm=np.zeros((10,10),np.int64)
                for r in rows:pooled_cm+=np.asarray(r['confusion'],np.int64)
                np.testing.assert_array_equal(pooled_cm,epoch['validation']['confusion'])
            selected=tree/f['weights'];assert sha(selected)==f['weights_sha256'];tensors=torch.load(selected,map_location='cpu',weights_only=True);assert set(tensors)==set(initial) and all(tensors[k].shape==initial[k].shape and torch.isfinite(tensors[k]).all().item() for k in initial);changed=[k for k in initial if not torch.equal(initial[k],tensors[k])];assert changed
            replay_path=base/'SELECTED-DEV-REPLAY.json';replay=read(replay_path);cm=np.zeros((10,10),np.int64);assert [r['capture_index'] for r in replay['frames']]==list(gt)
            for row in replay['frames']:
                pp=tree/row['prediction'];assert sha(pp)==row['prediction_sha256'];got=confusion(gt[row['capture_index']],np.asarray(Image.open(pp)));np.testing.assert_array_equal(got,row['confusion']);cm+=got
            np.testing.assert_array_equal(cm,replay['confusion']);np.testing.assert_array_equal(cm,history[f['selected_epoch']-1]['validation']['confusion']);s=summary(cm);assert abs(s['core']-f['selected_DEV']['core'])<1e-12 and abs(s['bus']-f['selected_DEV']['bus'])<1e-12
            models.append({'seed':seed,'domain':domain,'MODEL_FREEZE_sha256':sha(base/'MODEL-FREEZE.json'),'weights_sha256':f['weights_sha256'],'initial_tensor_sha256':initial_sha,'sample_order_sha256':sha(orders_path),'architecture_sha256':hashlib.sha256(json.dumps(run['architecture'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),'selected_epoch':f['selected_epoch'],'selection_audit':selection,'all30_epoch_frame_and_pooled_confusions_consistent':True,'all20_actual_selected_DEV_prediction_confusions_recounted':True,'fresh_initial_and_selected_tensors_finite':True,'initial_verification_method':initial_method,'initial_provenance':initial_provenance,'changed_initial_tensors':len(changed),'selected_DEV_recount':s,'fit_wall_seconds':f['wall_seconds'],'epoch_training_wall_seconds':sum(r['train_wall_seconds'] for r in history),'epoch_other_wall_seconds':sum(r['epoch_wall_seconds']-r['train_wall_seconds'] for r in history),'frozen_utc':f['frozen_utc']});print('model audited',seed,domain,flush=True)
    assert len(set(initial_hashes))==len(seeds)
    result={'utc':datetime.now(timezone.utc).isoformat(),'executed_auditor_source_sha256':sha(Path(__file__)),'local_torch_version':torch.__version__,'CPU_only_no_inference':True,'training_manifest_sha256':sha(tree/'run-manifest.json'),'all_model_freeze_sha256':sha(freeze_path),'protocol_sha256':a.protocol_sha256,'data_sha256':a.data_sha256,'selected_seed_prefix':seeds,'models':models,'shared_TRAIN_counts_and_median_frequency_weights_recomputed':True,'all_selected_models_frozen_before_model_deadline':True,'all_started_failed_incomplete_attempts_require_separate_status_reconciliation':True,'FINAL_access_by_checker':False,'new_flight_or_navigation_gain_claim':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps({'models_checked':len(models),'seed_prefix':seeds,'receipt_sha256':sha(a.output)}))
if __name__=='__main__':main()
