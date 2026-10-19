"""Stream actual TRAIN/DEV raw batches against a pinned producer and compact manifest.

No extraction, inference, rendering, fitting, FINAL reads or data qualification.
Immutable per-array receipts preserve incremental progress; all mismatches fail.
"""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import argparse,io,json,hashlib,tarfile
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['archive','compact-root','producer','output']:p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--producer-sha256',required=True);p.add_argument('--archive-prefix',default='pt-data117/TRAIN-DEV');a=p.parse_args()
    assert a.output.resolve().is_relative_to(HERE.resolve()) and sha(a.producer)==a.producer_sha256
    producer=read(a.producer);assert producer['renderer_qualified'] is True and producer['rendering']['PT_total_spp']==2048
    m=read(a.compact_root/'MANIFEST.json');assert m['mode']=='TRAIN-DEV' and m['producer_contract_sha256']==a.producer_sha256
    assert m['source_sha256']==producer['rendering']['PT_source_sha256'] and m['scene_sha256']==producer['rendering']['scene_sha256'] and m['split_sha256']==producer['split_sha256']
    assert m['meters_per_unit']==1 and m['up_axis']=='Z' and m['physics_inactive']
    expected=producer['effective_profile'];frames={};refs={}
    for f in m['frames']:
        i=f['capture_index'];assert 0<=i<85 and i not in frames and f['split'] in ['TRAIN','DEV']
        assert f['target_spp']==f['effective_totalSpp']==2048 and all(f[k]==expected for k in ['effective_before_steps','effective_at_capture','effective_after_extra_steps'])
        frames[i]=f
        for key in ['HdrColor.npy','distance_to_camera.npy']:
            ref=f['files'][key];refs[a.archive_prefix.rstrip('/')+'/'+ref['path']]=(i,key,ref)
    a.output.mkdir(parents=True,exist_ok=True);array_checks=[];archive_members=[];lookup=None
    rays=read(HERE/'TRAINDEV-RAY-REFERENCE-008.json')['rows']
    with tarfile.open(a.archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile():continue
            relative=PurePosixPath(member.name);assert not relative.is_absolute() and '..' not in relative.parts and '\\' not in member.name
            data=tar.extractfile(member).read()
            if member.name=='MEMBERS.json':
                payload= json.loads(data);rows=payload['files'] if isinstance(payload,dict) else payload;lookup={r['path']:r for r in rows};assert len(lookup)==len(rows);continue
            assert lookup is not None and member.name in lookup
            row=lookup[member.name];digest=hashlib.sha256(data).hexdigest();assert digest==row['sha256'] and len(data)==row['bytes'];archive_members.append(member.name)
            if not member.name.endswith('.npy'):
                assert member.name.endswith('MANIFEST.json')
                old=json.loads(data);assert old['mode']=='TRAIN-DEV' and old['producer_contract_sha256']==a.producer_sha256
                # Batch snapshots may precede the cumulative local manifest.
                for f in old['frames']:assert f==frames[f['capture_index']]
                continue
            assert member.name in refs,member.name
            i,key,ref=refs[member.name];assert digest==ref['sha256'] and len(data)==ref['bytes']
            record_path=a.output/f'capture-{i:06d}-{key}.json'
            if record_path.exists():
                old=read(record_path);assert old['raw_sha256']==digest and old['producer_sha256']==a.producer_sha256;array_checks.append(old);continue
            arr=np.load(io.BytesIO(data),allow_pickle=False);del data
            f=frames[i];gtpath=a.compact_root/f['files']['GT/component_ids.png']['path'];assert sha(gtpath)==f['files']['GT/component_ids.png']['sha256'];gt=np.asarray(Image.open(gtpath));assert gt.shape==(2056,2464)
            record={'utc':datetime.now(timezone.utc).isoformat(),'capture_index':i,'split':f['split'],'raw_key':key,'raw_sha256':digest,'raw_bytes':ref['bytes'],'shape':list(arr.shape),'dtype':str(arr.dtype),'producer_sha256':a.producer_sha256,'main_training_qualified':False}
            if key=='HdrColor.npy':
                assert arr.shape==(2056,2464,4) and arr.dtype==np.float32 and np.isfinite(arr).all()
                rgbpath=a.compact_root/f['files']['rgb.png']['path'];assert sha(rgbpath)==f['files']['rgb.png']['sha256'];rgb=np.asarray(Image.open(rgbpath))
                x=np.maximum(arr[...,:3],0);x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);encoded=np.clip(np.rint(x*255),0,255).astype(np.uint8);mismatch=int((encoded!=rgb).sum());assert mismatch==0
                record.update(all_HDR_finite=True,fixed_full_RGB_encoding_mismatch_channels=mismatch,RGB_sha256=f['files']['rgb.png']['sha256'],HDR_RGB_min=float(arr[...,:3].min()),HDR_RGB_max=float(arr[...,:3].max()))
            else:
                assert arr.shape==(2056,2464) and np.issubdtype(arr.dtype,np.floating);mask=(gt>0)&(gt<10);assert np.isfinite(arr[mask]).all() and np.all(arr[mask]>0);checks=[]
                for ray in rays:
                    if ray['capture_index']!=i:continue
                    native=float(arr[ray['row'],ray['column']]);hit=ray['expected_target_only'];want=None if hit is None else hit['distance_to_camera_m'];error=None if want is None else abs(native-want)
                    checks.append({'row':ray['row'],'column':ray['column'],'native_GT_ID':int(gt[ray['row'],ray['column']]),'expected_ID':ray['expected_family_id_if_no_other_occluder'],'native_distance_to_camera_m':native if np.isfinite(native) else None,'expected_target_only_distance_m':want,'absolute_error_m':error if error is None or np.isfinite(error) else None})
                record.update(all_foreground_depth_finite_positive=True,CAD_ray_depth_checks=checks,depth_note='Distance-to-camera, not optical-axis depth. All ray differences retained; final semantic/geometry acceptance uses the unchanged source tolerances.')
            record_path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8');array_checks.append(record);print('raw array checked',i,key,flush=True)
        assert lookup is not None and set(archive_members)==set(lookup)
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'archive':str(a.archive),'archive_sha256':sha(a.archive),'archive_bytes':a.archive.stat().st_size,'archive_members_verified':len(archive_members),'arrays_checked_in_batch':len(array_checks),'capture_indices':sorted({r['capture_index'] for r in array_checks}),'producer_sha256':a.producer_sha256,'manifest_sha256':sha(a.compact_root/'MANIFEST.json'),'no_raw_disk_duplication':True,'no_FINAL_access':True,'main_training_qualified':False}
    out=a.output/('batch-'+receipt['archive_sha256']+'.json');assert not out.exists();out.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt))
if __name__=='__main__':main()
