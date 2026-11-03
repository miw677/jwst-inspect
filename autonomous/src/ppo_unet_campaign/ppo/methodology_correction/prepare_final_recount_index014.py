"""Bind actual Node127 score rows to local pixels for independent recount.

Only execute after all selected models/settings freeze and FINAL permit.
Path mapping resolves retained custody locations; no scientific values are
invented and this index cannot qualify a report or replace the pixel audit.
"""
from pathlib import Path,PurePosixPath
import argparse,json,hashlib
HERE=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):return {'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['all-freeze','protocol','permit','score-receipt','final-data','portable-index','path-map','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--freeze-sha256',required=True);p.add_argument('--permit-sha256',required=True);a=p.parse_args()
    assert a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists()
    assert sha(a.all_freeze)==a.freeze_sha256 and sha(a.permit)==a.permit_sha256
    freeze=read(a.all_freeze);permit=read(a.permit);protocol=read(a.protocol)
    assert protocol['main_training_qualified'] and freeze['protocol_sha256']==sha(a.protocol) and freeze['all_equal_updates'] and freeze['FINAL_images_GT_scores_opened']==0
    assert permit['all_models_freeze_sha256']==a.freeze_sha256 and permit['model_count']==len(freeze['models'])
    seeds=freeze['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and 1<=len(seeds)<=3 and len(freeze['models'])==2*len(seeds)
    assert all(f['updates']==1950 and f['epochs']==30 and f['FINAL_inputs_opened']==0 for f in freeze['models'])
    data=read(a.final_data);score=read(a.score_receipt);portable=read(a.portable_index)
    assert data['completed'] and data['all20technical_pass'] and data['all_models_freeze_sha256']==score['all_models_freeze_sha256']==portable['all_models_freeze_sha256']==a.freeze_sha256
    assert score['final_data_sha256']==sha(a.final_data) and score['portable_index_sha256']==sha(a.portable_index) and score['actual_seed_prefix']==seeds and score['all20FINAL_included'] and not score['winning_seed_selection']
    assert portable['all_ownDEV_native_ID_parity_pass'] and [r['capture_index'] for r in data['rows']]==list(range(85,105))
    mapping=read(a.path_map);assert mapping and all(Path(v).is_absolute() for v in mapping.values())
    def local(remote):
        q=PurePosixPath(remote);assert not q.is_absolute() and '..' not in q.parts and '\\' not in remote
        matches=[key for key in mapping if remote==key or remote.startswith(key.rstrip('/')+'/')];assert matches,remote;key=max(matches,key=len);base=Path(mapping[key]).resolve();tail=PurePosixPath(remote[len(key):].lstrip('/'));result=base.joinpath(*tail.parts).resolve();assert result.is_relative_to(base) and result.is_file();return result
    bymodel={f"seed{f['seed']}-{f['domain']}":f for f in freeze['models']};ports={r['name']:r for r in portable['models']};assert set(ports)==set(bymodel);weights={}
    for name,model in bymodel.items():
        manifest=local(ports[name]['manifest']);assert sha(manifest)==ports[name]['manifest_sha256'];m=read(manifest);r=m['files']['weights'];q=PurePosixPath(r['path']);assert not q.is_absolute() and '..' not in q.parts;path=manifest.parent.joinpath(*q.parts).resolve();assert path.is_relative_to(manifest.parent.resolve()) and sha(path)==r['sha256']==model['weights_sha256'];weights[name]=ref(path)
    cells=[];expected={(s,d,t) for s in seeds for d in ['raster','pt'] for t in ['raster','pt']}
    for j,c in enumerate(score['all4cells_per_seed']):
        name=f"seed{c['seed']}-{c['training_domain']}";assert name in bymodel and c['weights_sha256']==weights[name]['sha256'];rows=[];assert [f['capture_index'] for f in c['frames']]==list(range(85,105))
        for k,(f,row) in enumerate(zip(c['frames'],data['rows'])):
            assert f['capture_index']==row['capture_index'] and f['shared_GT_sha256']==row['shared_GT']['sha256'] and f['RGB_sha256']==row[c['target_domain']+'_RGB']['sha256'];gp=local(row['shared_GT']['path']);rp=local(row[c['target_domain']+'_RGB']['path']);pp=local(f['prediction']);assert sha(gp)==f['shared_GT_sha256'] and sha(rp)==f['RGB_sha256'] and sha(pp)==f['prediction_sha256']
            rows.append({'capture_index':f['capture_index'],'GT':ref(gp),'RGB':ref(rp),'prediction':ref(pp),'reported_confusion_pointer':f'/all4cells_per_seed/{j}/frames/{k}/confusion'})
        cells.append({'seed':c['seed'],'training_domain':c['training_domain'].lower(),'evaluation_domain':c['target_domain'].lower(),'weights':weights[name],'score_receipt':ref(a.score_receipt),'pooled_confusion_pointer':f'/all4cells_per_seed/{j}/confusion','frames':rows})
    assert len(cells)==len(expected) and {(c['seed'],c['training_domain'],c['evaluation_domain']) for c in cells}==expected
    result={'schema':'root-matched-final-recount-index-v1','all_models_freeze':ref(a.all_freeze),'FINAL_permit':ref(a.permit),'frozen_protocol':ref(a.protocol),'FINAL_view_ids':list(range(85,105)),'cells':cells,'source_data_index':ref(a.final_data),'portable_index':ref(a.portable_index),'local_path_map':ref(a.path_map),'independent_pixel_recount_pending':True,'report_accepted':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'index':str(a.output),'sha256':sha(a.output),'cells':len(cells),'pixel_recount_still_required':True}))
if __name__=='__main__':main()
