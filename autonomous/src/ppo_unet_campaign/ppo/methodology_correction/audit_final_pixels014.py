"""Recount every actual FINAL prediction from a pinned local scoring index.

Run only after all selected complete model/settings freezes and FINAL permit
exist. No inference, training, selection, rendering or aggregate filtering.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from independent_metrics012 import confusion,summary
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def pointer(document,path):
    assert path.startswith('/')
    for token in path[1:].split('/'):
        token=token.replace('~1','/').replace('~0','~');document=document[int(token)] if isinstance(document,list) else document[token]
    return document
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path,required=True);p.add_argument('--index-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(a.index)==a.index_sha256 and a.index.resolve().is_relative_to(HERE.resolve()) and a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists();index=read(a.index);assert index['schema']=='root-matched-final-recount-index-v1'
    def checked(ref):
        q=Path(ref['path']);q=q if q.is_absolute() else a.index.parent/q;assert q.is_file() and q.stat().st_size==ref['bytes'] and sha(q)==ref['sha256'];return q
    freeze=read(checked(index['all_models_freeze']));permit=read(checked(index['FINAL_permit']));protocol=read(checked(index['frozen_protocol']));assert protocol['main_training_qualified'] and freeze['all_equal_updates'] and freeze['FINAL_images_GT_scores_opened']==0
    assert permit['all_models_freeze_sha256']==index['all_models_freeze']['sha256'] and permit['model_count']==len(freeze['models']);seeds=freeze['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and 1<=len(seeds)<=3
    assert freeze['protocol_sha256']==index['frozen_protocol']['sha256'] and len(freeze['models'])==2*len(seeds)
    models={(f['seed'],f['domain'].lower()):f for f in freeze['models']};assert set(models)=={(s,d) for s in seeds for d in ['raster','pt']}
    for f in models.values():assert f['updates']==1950 and f['epochs']==30 and f['FINAL_inputs_opened']==0
    expected={(s,d,t) for s in seeds for d in ['raster','pt'] for t in ['raster','pt']};cells=index['cells'];assert {(c['seed'],c['training_domain'],c['evaluation_domain']) for c in cells}==expected and len(cells)==len(expected)
    assert index['FINAL_view_ids']==list(range(85,105));GT_hashes={};input_hashes={};results=[]
    for c in cells:
        key=(c['seed'],c['training_domain'],c['evaluation_domain']);assert c['weights']['sha256']==models[key[:2]]['weights_sha256'];checked(c['weights']);source=read(checked(c['score_receipt']));assert [f['capture_index'] for f in c['frames']]==index['FINAL_view_ids'];cm=np.zeros((10,10),np.int64);rows=[];ignored=0
        for f in c['frames']:
            i=f['capture_index'];gp=checked(f['GT']);pp=checked(f['prediction']);rp=checked(f['RGB']);GT_hashes.setdefault(i,f['GT']['sha256']);input_hashes.setdefault((key[2],i),f['RGB']['sha256']);assert GT_hashes[i]==f['GT']['sha256'] and input_hashes[(key[2],i)]==f['RGB']['sha256']
            gt=np.asarray(Image.open(gp));pred=np.asarray(Image.open(pp));rgb=Image.open(rp);assert gt.shape==pred.shape==(2056,2464) and rgb.mode=='RGB' and rgb.size==(2464,2056)
            got=confusion(gt,pred);np.testing.assert_array_equal(got,pointer(source,f['reported_confusion_pointer']));cm+=got;ignored+=int((gt==255).sum());rows.append({'capture_index':i,'GT_sha256':f['GT']['sha256'],'RGB_sha256':f['RGB']['sha256'],'prediction_sha256':f['prediction']['sha256'],'confusion':got.tolist(),'summary':summary(got,require_core=False),'ignore_pixels':int((gt==255).sum())})
        np.testing.assert_array_equal(cm,pointer(source,c['pooled_confusion_pointer']));s=summary(cm);classes=[]
        for cid in range(10):
            support=int(cm[cid].sum());predicted=int(cm[:,cid].sum());intersection=int(cm[cid,cid]);union=support+predicted-intersection
            classes.append({'class_id':cid,'name':['background','mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli','inspector'][cid],'support_px':support,'predicted_px':predicted,'intersection_px':intersection,'union_px':union,'false_positive_px':predicted-intersection,'IoU':None if not union else intersection/union,'precision':None if not predicted else intersection/predicted,'recall':None if not support else intersection/support})
        target_iou=[s['IoU_per_class'][cid] for cid in range(1,9) if s['IoU_per_class'][cid] is not None]
        results.append({'seed':key[0],'training_domain':key[1],'evaluation_domain':key[2],'weights_sha256':c['weights']['sha256'],'score_receipt_sha256':c['score_receipt']['sha256'],'view_ids':index['FINAL_view_ids'],'view_count':20,'valid_pixels':int(cm.sum()),'ignored_pixels':ignored,'confusion':cm.tolist(),'core_IoU':s['core'],'all_foreground_IoU':float(np.mean(target_iou)),'all_foreground_definition':'Macro IoU over visible/supported union target classes1..8; inspector9 is not spacecraft foreground. All10 class metrics including false positives remain reported.','background_to_sunshield_fraction':s['background_predicted_sunshield_fraction'],'class_metrics':classes,'frames':rows});print('FINAL cell recounted',*key,flush=True)
    bykey={(c['seed'],c['training_domain'],c['evaluation_domain']):c for c in results};support=[{r['class_id']:r['support_px'] for r in c['class_metrics']} for c in results];assert all(s==support[0] for s in support);deltas=[{'seed':s,'difference_pp':100*(bykey[(s,'pt','pt')]['core_IoU']-bykey[(s,'raster','pt')]['core_IoU'])} for s in seeds]
    result={'utc':datetime.now(timezone.utc).isoformat(),'index_sha256':a.index_sha256,'all_model_freeze_sha256':index['all_models_freeze']['sha256'],'FINAL_permit_sha256':index['FINAL_permit']['sha256'],'all_expected_cells_recounted':True,'all20_FINAL_views_retained':True,'all_shared_GT_supports_exactly_match':True,'selected_seed_prefix':seeds,'cells':results,'primary_contrasts':deltas,'primary_mean_difference_pp':float(np.mean([r['difference_pp'] for r in deltas])),'CPU_pixel_arithmetic_only':True,'model_inference_or_fit_or_new_flight':False,'not_independent_scene_or_physical_camera_validation':True,'descriptive_best_worst_selection_performed':False,'report_scientific_acceptance_requires_separate_review':True}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps({'cells':len(results),'prediction_masks_recounted':20*len(results),'receipt_sha256':sha(a.output)}))
if __name__=='__main__':main()
