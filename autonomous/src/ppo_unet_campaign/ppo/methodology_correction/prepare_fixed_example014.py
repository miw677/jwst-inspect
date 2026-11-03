"""Display the prospectively fixed FINAL85 example from actual audited pixels.

Palette/diagnostic masks only. No ranking, inference, label repair or changes
to source RGB, masks or metrics. All frozen seeds and four cells are included.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
NODE=HERE.parents[1]/'perception/methodology-correction-001'
PALETTE=[[0,0,0],[255,210,40],[220,50,47],[55,175,255],[240,80,180],[100,220,100],[165,110,245],[245,145,45],[60,210,200],[180,180,180]]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['index','pixel-audit','technical-audit','output-dir']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['index-sha256','pixel-audit-sha256','technical-audit-sha256']:p.add_argument('--'+name,required=True)
    a=p.parse_args();assert not a.output_dir.exists() and a.output_dir.resolve().is_relative_to(HERE.resolve())
    assert sha(a.index)==a.index_sha256 and sha(a.pixel_audit)==a.pixel_audit_sha256 and sha(a.technical_audit)==a.technical_audit_sha256
    index=read(a.index);audit=read(a.pixel_audit);technical=read(a.technical_audit)
    assert audit['index_sha256']==a.index_sha256 and audit['all_expected_cells_recounted'] and audit['all20_FINAL_views_retained']
    assert technical['all20_camera_profile_units_compact_checks_pass'] and technical['all100_raw_arrays_pass']
    assert technical['all_models_freeze']['sha256']==audit['all_model_freeze_sha256']
    prepath=NODE/'ANALYSIS-PREDECLARATION-131.json';assert sha(prepath)=='89aaca5b8f92133c4cf06478b05db682764221004a9029f53ffef348a8381075'
    pre=read(prepath);assert 85 in pre['fixed_examples']['FINAL_indices'] and pre['fixed_examples']['seed']==50
    seeds=audit['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)]
    cells={(c['seed'],c['training_domain'],c['evaluation_domain']):c for c in index['cells']}
    assert set(cells)=={(s,d,t) for s in seeds for d in ['raster','pt'] for t in ['raster','pt']}
    frames={key:next(f for f in c['frames'] if f['capture_index']==85) for key,c in cells.items()}
    for f in frames.values():
        for field in ['RGB','GT','prediction']:
            r=f[field];assert sha(Path(r['path']))==r['sha256']
    a.output_dir.mkdir(parents=True)
    classmap=a.output_dir/'class-map.json';classmap.write_text(json.dumps(dict(class_names=['background','mirror','structure','sunshield','bus','solar','antenna','sensor','insulation','inspector'],palette_RGB=PALETTE,ignore255_RGB=[255,255,255],display_is_palette_only=True),indent=2)+'\n')
    palette=np.zeros((256,3),np.uint8);palette[:10]=PALETTE;palette[255]=255
    def display(r,name):
        source=Path(r['path']);ids=np.asarray(Image.open(source));assert ids.shape==(2056,2464) and ids.dtype==np.uint8 and set(np.unique(ids)).issubset(set(range(10))|{255})
        out=a.output_dir/name;Image.fromarray(palette[ids]).save(out)
        return dict(raw_ids=ref(source),display_png=ref(out),class_map=ref(classmap),display_source_sha256=sha(source),display_is_palette_only=True)
    common=frames[(50,'pt','pt')];reference=display(common['GT'],'reference-85.png');predictions=[]
    for key,f in sorted(frames.items()):
        seed,train,target=key;assert f['GT']['sha256']==common['GT']['sha256']
        mask=display(f['prediction'],f'seed{seed}-{train}-on-{target}-85.png')
        predictions.append(dict(seed=seed,training_domain=train,evaluation_domain=target,weights_sha256=cells[key]['weights']['sha256'],input_RGB_sha256=f['RGB']['sha256'],GT_sha256=f['GT']['sha256'],prediction=mask))
    gt=np.asarray(Image.open(common['GT']['path']));pred=np.asarray(Image.open(common['prediction']['path']))
    target=(gt>0)&(gt<9);correct=target&(gt==pred);missed=target&(gt!=pred)
    assert int(correct.sum()+missed.sum())==int(target.sum())
    ok=np.zeros((*gt.shape,3),np.uint8);ok[correct]=palette[gt[correct]]
    bad=np.zeros_like(ok);bad[missed]=[255,70,70]
    cp=a.output_dir/'correct-target-regions-85.png';mp=a.output_dir/'missed-or-confused-target-regions-85.png'
    Image.fromarray(ok).save(cp);Image.fromarray(bad).save(mp)
    derivation=a.output_dir/'DISPLAY-DERIVATION.json'
    derivation.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source_GT=common['GT'],source_prediction=common['prediction'],seed=50,training_domain='pt',evaluation_domain='pt',correct_definition='Native GT IDs1..8 with prediction equal to GT; original class palette shown, other pixels black',missed_or_confused_definition='Native GT IDs1..8 with prediction different from GT, including predicted background; shown red, other pixels black',correct_target_pixels=int(correct.sum()),missed_or_confused_target_pixels=int(missed.sum()),target_pixels=int(target.sum()),background_false_positives='Reported separately in full all-class confusion counts; not included in these target-only illustrations',no_source_pixels_labels_or_aggregate_scores_changed=True),indent=2)+'\n')
    raster=frames[(50,'pt','raster')]['RGB'];pt=common['RGB']
    example=dict(view_id=85,selection_frozen_utc=pre['predeclared_utc'],purpose='fixed',selection_rule='fixed_FINAL85_or94_before_outcomes',ranking_scores=None,no_training_or_aggregate_filtering=True,camera_receipt=ref(a.technical_audit),raster_RGB=raster,pt_RGB=pt,reference=reference,predictions=predictions,region_comparison=dict(correct_regions_png=ref(cp),missed_or_confused_regions_png=ref(mp),source_prediction_sha256=common['prediction']['sha256'],source_GT_sha256=common['GT']['sha256'],display_derivation_receipt=ref(derivation)))
    result=dict(examples=[example],selection_predeclaration=ref(prepath),pixel_audit=ref(a.pixel_audit),index=ref(a.index),actual_visual_review_pending=True,report_accepted=False)
    output=a.output_dir/'FIXED-EXAMPLE-SUPPLEMENT.json';output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(output=str(output),sha256=sha(output),predictions=len(predictions),no_new_inference_or_score=True)))
if __name__=='__main__':main()
