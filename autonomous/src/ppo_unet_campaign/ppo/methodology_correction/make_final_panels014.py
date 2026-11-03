"""Display every actually audited FINAL pair without ranking or pixel changes."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(p):
    p=Path(p);return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--technical-audit',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    assert not a.output_dir.exists() and a.output_dir.resolve().is_relative_to(HERE.resolve())
    audit=read(a.technical_audit);assert audit['all20_camera_profile_units_compact_checks_pass'] and audit['all100_raw_arrays_pass']
    paths=[Path(audit[k]['path']) for k in ['PT_manifest','raster_manifest']]
    for path,key in zip(paths,['PT_manifest','raster_manifest']):assert sha(path)==audit[key]['sha256']
    pm,rm=map(read,paths);assert [f['capture_index'] for f in pm['frames']]==[f['capture_index'] for f in rm['frames']]==list(range(85,105))
    palette=np.zeros((256,3),np.uint8);palette[:10]=[[0,0,0],[255,210,40],[220,50,47],[55,175,255],[240,80,180],[100,220,100],[165,110,245],[245,145,45],[60,210,200],[180,180,180]];palette[255]=255
    a.output_dir.mkdir();sheets=[]
    def load(root,f,key):
        r=f['files'][key];q=root/r['path'];assert sha(q)==r['sha256'];return np.asarray(Image.open(q)),r['sha256']
    for start in [0,10]:
        sheet=Image.new('RGB',(1920,805),'#111820');draw=ImageDraw.Draw(sheet);rows=[]
        for j in range(10):
            k=start+j;pf,rf=pm['frames'][k],rm['frames'][k];i=pf['capture_index']
            pt,ph=load(paths[0].parent,pf,'rgb.png');r,rh=load(paths[1].parent,rf,'rgb.png')
            gt,gh=load(paths[0].parent,pf,'GT/component_ids.png');rg,rgh=load(paths[1].parent,rf,'component_ids.png')
            diff=np.zeros((*gt.shape,3),np.uint8);diff[gt!=rg]=[255,50,50];count=int((gt!=rg).sum())
            assert count==audit['frames'][k]['native_GT_mismatch_pixels']
            x=(j%5)*384;y=(j//5)*380
            for array,label,dx,dy in [(r,f'{i} raster',0,0),(pt,f'{i} PT',192,0),(palette[gt],'Unmodified PT reference IDs',0,185),(diff,f'All native GT differences: {count}',192,185)]:
                image=Image.fromarray(array);image.thumbnail((190,160));sheet.paste(image,(x+dx,y+dy+20));draw.text((x+dx+2,y+dy+3),label,fill='white')
            rows.append(dict(capture_index=i,raster_RGB_sha256=rh,PT_RGB_sha256=ph,shared_GT_sha256=gh,native_raster_GT_sha256=rgh,native_GT_mismatch_pixels=count))
        for cid,label in enumerate(['background','mirror','structure','sunshield','bus','solar','antenna','sensor','insulation','inspector']):
            x=cid*192;draw.rectangle((x+4,768,x+16,780),fill=tuple(int(v) for v in palette[cid]));draw.text((x+22,768),label,fill='white')
        path=a.output_dir/f'FINAL-{85+start}-{94+start}-paired-plain-and-labels.png';sheet.save(path)
        sheets.append(dict(sheet=ref(path),frames=rows))
    result=dict(technical_audit=ref(a.technical_audit),all20_indices=list(range(85,105)),plain_RGB_without_contrast_changes=True,
        no_view_class_or_pixel_exclusions=True,sheets=sheets,visual_review_pending=True)
    out=a.output_dir/'PANELS.json';out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(ref(out)))
if __name__=='__main__':main()
