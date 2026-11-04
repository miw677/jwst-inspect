"""Recount saved FINAL masks and shared native GT; no inference, fitting or renderer."""
from pathlib import Path,PurePosixPath
import argparse,json,hashlib,statistics
import numpy as np
from PIL import Image
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def path(root,name):
 q=PurePosixPath(name);assert not q.is_absolute() and '..' not in q.parts;return root/q
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['results','data','predictions-root','gt-root']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--results-sha256',required=True);a=p.parse_args();assert sha(a.results)==a.results_sha256;result=json.loads(a.results.read_bytes());assert sha(a.data)==result['final_data_sha256'];data=json.loads(a.data.read_bytes());assert data['completed'] and data['all20technical_pass'];assert [r['capture_index'] for r in data['rows']]==list(range(85,105));assert data['all_models_freeze_sha256']==result['all_models_freeze_sha256'];assert result['all20FINAL_included'] and not result['models_or_recipes_selected_from_FINAL'];seeds=result['actual_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and 1<=len(seeds)<=3 and result['model_count']==2*len(seeds)
 gt={};cells={};seen=set();lookup={r['capture_index']:r for r in data['rows']};frames=result['all_frames'];assert len(frames)==80*len(seeds)
 for row in frames:
  i=row['capture_index'];assert i in lookup and row['seed'] in seeds and row['training_domain'] in ['raster','PT'] and row['target_domain'] in ['raster','PT'];key=(row['seed'],row['training_domain'],row['target_domain']);identity=(*key,i);assert identity not in seen;seen.add(identity);ref=lookup[i]['shared_GT'];assert row['shared_GT_sha256']==ref['sha256']
  if i not in gt:
   f=path(a.gt_root,ref['path']);assert sha(f)==ref['sha256']
   with Image.open(f) as image:g=np.array(image,copy=True)
   assert g.dtype==np.uint8 and g.ndim==2 and set(np.unique(g)).issubset({*range(10),255});gt[i]=g
  g=gt[i];f=path(a.predictions_root,row['prediction']);assert sha(f)==row['prediction_sha256']
  with Image.open(f) as image:pred=np.array(image,copy=True)
  assert pred.shape==g.shape and pred.dtype==np.uint8 and pred.max()<10;valid=g!=255;cm=np.bincount(g[valid].astype(np.int64)*10+pred[valid].astype(np.int64),minlength=100).reshape(10,10);given=np.asarray(row['confusion']);assert given.dtype.kind in 'iu' and np.array_equal(cm,given),identity;assert int(cm.sum())==int(valid.sum());cells.setdefault(key,np.zeros((10,10),dtype=np.int64));cells[key]+=cm
 cores={};buses={}
 for row in result['all4cells_per_seed']:
  key=(row['seed'],row['training_domain'],row['target_domain']);cm=cells[key];assert np.array_equal(cm,np.asarray(row['confusion']));union=cm.sum(0)+cm.sum(1)-np.diag(cm);assert all(union[k]>0 for k in [1,3,4]);iou=np.divide(np.diag(cm),union,out=np.zeros(10,dtype=np.float64),where=union>0);core=float(iou[[1,3,4]].mean());assert abs(core-row['summary']['core'])<1e-12 and abs(float(iou[4])-row['summary']['bus'])<1e-12
  for i,value in enumerate(row['summary']['IoU_per_class']):assert (value is None and union[i]==0) or (value is not None and union[i]>0 and abs(value-float(iou[i]))<1e-12)
  cores[key]=core;buses[key]=float(iou[4])
 assert len(cells)==4*len(seeds);contrasts=[]
 for row in result['per_seed_primary_contrasts']:
  seed=row['seed'];value=cores[(seed,'PT','PT')]-cores[(seed,'raster','PT')];assert abs(value-row['PT_target_core_PTtrained_minus_rastertrained'])<1e-12;assert abs(buses[(seed,'PT','PT')]-buses[(seed,'raster','PT')]-row['PT_target_bus_PTtrained_minus_rastertrained'])<1e-12;contrasts.append(value)
 desc=result['contrast_descriptive']
 for name,value in [('mean',statistics.mean(contrasts)),('minimum',min(contrasts)),('maximum',max(contrasts)),('population_SD',statistics.pstdev(contrasts))]:assert abs(desc[name]-value)<1e-12
 print(json.dumps(dict(all_frame_and_pooled_integer_confusions_exact=True,frames=len(frames),all20_FINAL_included_per_cell=True,cells=len(cells),paired_seed_prefix=seeds,core_bus_per_class_and_primary_contrasts_match=True,no_new_inference_or_selection=True)))
if __name__=='__main__':main()
