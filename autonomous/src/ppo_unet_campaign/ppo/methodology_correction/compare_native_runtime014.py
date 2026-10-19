"""Compare already-required native10/31/62 outputs to same-camera qualified2048.

No new render, inference, ladder, threshold change, label repair or exclusions.
One arriving view cannot qualify the remaining portability panel.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,io,json,sys,tarfile
import numpy as np
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
NODE=HERE.parents[1]/'perception/methodology-correction-001'
sys.path.insert(0,str(HERE))
from independent_metrics012 import decoded_pair,camera_check

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def raw(archive,member,digest):
    with tarfile.open(archive,'r|gz') as t:
        for entry in t:
            if entry.name!=member:continue
            data=t.extractfile(entry).read();assert hashlib.sha256(data).hexdigest()==digest
            return np.load(io.BytesIO(data),allow_pickle=False)
    raise AssertionError('Expected bound HDR member missing: '+member)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--view',type=int,choices=[10,31,62],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve());i=a.view
    compact=HERE/'inputs/PT-review122';index=read(compact/'PT-input114/INDEX.json')
    row=next(r for r in index['rows'] if r['capture_index']==i)['high'];oldf=row['row']
    oldbase=compact/'pt-optix087'/row['condition'];oldmanifest=read(oldbase/'MANIFEST.json')
    newbase=NODE/'mission138-aggregate/mission-pt134';nm=read(newbase/'MANIFEST.json')
    newf=next(f for f in nm['frames'] if f['capture_index']==i)
    proof=read(HERE/f'native161-independent014/compact/capture-{i:06d}.json')
    assert proof['producer_sha256']=='1ded9eace42a54e633139d90b8e277eb645d06c78f05f947a6803ca12ef635f4'
    assert newf['capture_instance_id']==56760237 and not newf['reused_completed_frame_without_rerender']
    assert newf['capture_source_sha256']=='7991690da4ce8e3c76f65cf4f685d3c40827e35b441f99354ce31705cbe18990'
    cohort=read(NODE/'MISSION-COHORT-134.json');pose=cohort['rows'][i]
    original=read(HERE.parents[1]/'ppo/raster-repair-001/handoff-v1/POSES.json')['pairs'][i]
    assert all(pose[k]==original[k] for k in ['camera_position_m','camera_to_world_rotation','intrinsics'])
    cameras=[camera_check(f['camera_parameters'],pose) for f in [oldf,newf]]
    assert all(r['original_tolerances_pass'] for r in cameras)
    assert oldmanifest['scene_sha256']==nm['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2'
    profile=read(NODE/'MISSION-PT-PRODUCER-160.json')['effective_profile']
    for f in [oldf,newf]:
        assert f['target_spp']==f['effective_totalSpp']==2048
        assert all(f[k]==profile for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps'])
    def image(base,f,key):
        r=f['files'][key];path=base/r['path'];assert sha(path)==r['sha256'];return np.asarray(Image.open(path))
    oldrgb=image(oldbase,oldf,'rgb.png');newrgb=image(newbase,newf,'rgb.png')
    oldgt=image(oldbase,oldf,'GT/component_ids.png');newgt=image(newbase,newf,'GT/component_ids.png')
    oldkey='pt-optix087/'+row['condition']+'/'+oldf['files']['HdrColor.npy']['path']
    # These are the same retained archives already independently checked in013.
    oldarchive=NODE/('PT-recovery087-raw.tar.gz' if row['condition']=='worst087' else 'panel-remaining-raw123.tar.gz')
    start=(i//10)*10;end=min(start+10,63)-1
    custody=NODE/f'mission138-{start:03d}-{end:03d}-raw/LOCAL-VERIFIED.json'
    retained=read(custody)['archive'];newarchive=NODE/retained['path'];assert newarchive.stat().st_size==retained['bytes'] and sha(newarchive)==retained['sha256']
    rawproof=read(HERE/f'native161-independent014/raw/capture-{i:06d}-HdrColor.npy.json')
    assert rawproof['all_HDR_finite'] and rawproof['full_fixed_RGB_encoding_mismatch_channels']==0
    oldhdr=raw(oldarchive,oldkey,oldf['files']['HdrColor.npy']['sha256'])
    newhdr=raw(newarchive,'mission-pt134/'+newf['files']['HdrColor.npy']['path'],newf['files']['HdrColor.npy']['sha256'])
    got=decoded_pair(newrgb,oldrgb,newgt,oldgt,newhdr,oldhdr)
    got.update(capture_index=i,utc=datetime.now(timezone.utc).isoformat(),same_original_camera_join_verified=True,
        original_qualified_camera=cameras[0],dedicated_camera=cameras[1],all_effective_profiles_identical=True,
        qualification_index=ref(compact/'PT-input114/INDEX.json'),new_producer=ref(NODE/'MISSION-PT-PRODUCER-160.json'),
        new_compact_proof=ref(HERE/f'native161-independent014/compact/capture-{i:06d}.json'),
        old_RGB_sha256=oldf['files']['rgb.png']['sha256'],new_RGB_sha256=newf['files']['rgb.png']['sha256'],
        old_HDR_sha256=oldf['files']['HdrColor.npy']['sha256'],new_HDR_sha256=newf['files']['HdrColor.npy']['sha256'],
        raw_archives=[ref(oldarchive),ref(newarchive)],new_raw_custody=ref(custody),
        unchanged_body_HDR5_RGB2_P9920_all_visible_RGB3=True,all_small_components_dark_views_and_mismatches_retained=True,
        requested_portability_view_ids=[10,31,62],complete_three_view_runtime_portability_qualification=False,
        new_render_or_inference_or_FINAL_access=False,feature_review_pending=True,component_HDR_diagnostic_only=True)
    sheet=Image.new('RGB',(1600,710),'#111820');draw=ImageDraw.Draw(sheet)
    for x,rgb,label in [(0,oldrgb,'Qualified original-runtime2048'),(800,newrgb,'Ordinary dedicated-runtime2048')]:
        im=Image.fromarray(rgb);im.thumbnail((795,665));sheet.paste(im,(x,30));draw.text((x+6,8),f'Original flight camera{i}: '+label,fill='white')
    png=a.output.with_suffix('.png');assert not png.exists();sheet.save(png);got['plain_comparison_sheet']=ref(png)
    a.output.write_text(json.dumps(got,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(view=i,GT_mismatch_pixels=got['GT_mismatch_pixels'],body_HDR_relative_L1=got['HDR']['body']['relative_L1'],native_body=got['native_RGB']['body'],model_body=got['model_input_RGB']['body'],numeric_pair_pass=got['retained_pair_numeric_hard_gates_pass'],full_panel_pending=True,receipt_sha256=sha(a.output))))
if __name__=='__main__':main()
