"""Stream actual native63 mission raw arrays after their compact camera checks.

No raw extraction, labels to actor, model inference, fitting or FINAL access.
TRAIN/DEV and native-flight pose namespaces are deliberately separate.
"""
from pathlib import Path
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
    for name in ['archive','compact-root','compact-checks','producer','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--producer-sha256',required=True);a=p.parse_args();assert a.output.resolve().is_relative_to(HERE.resolve()) and sha(a.producer)==a.producer_sha256;c=read(a.producer);m=read(a.compact_root/'MANIFEST.json');assert m['mode']=='MISSION' and m['producer_contract_sha256']==a.producer_sha256 and m['mission_cohort_sha256']==c['mission_cohort_sha256']=='355c3bfe3de4899b9435a3725b5c989f055879dcf0c25cd9533665a22cf73825';assert m['source_sha256']==c['rendering']['PT_source_sha256'] and c['rendering']['PT_total_spp']==2048
    frames={f['capture_index']:f for f in m['frames']};lookup={}
    for i,f in frames.items():
        assert 0<=i<63 and f['split']=='MISSION'
        for key in ['HdrColor.npy','distance_to_camera.npy']:lookup['mission-pt134/'+f['files'][key]['path']]=(i,key,f['files'][key])
    a.output.mkdir(parents=True,exist_ok=True);members=None;seen=[];arrays=[]
    with tarfile.open(a.archive,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():continue
            data=tar.extractfile(entry).read()
            if entry.name=='MEMBERS.json':members={r['path']:r for r in json.loads(data)['files']};continue
            assert members is not None and entry.name in members;expected=members[entry.name];digest=hashlib.sha256(data).hexdigest();assert len(data)==expected['bytes'] and digest==expected['sha256'];seen.append(entry.name)
            if not entry.name.endswith('.npy'):
                assert entry.name=='mission-pt134/MANIFEST.json';snap=json.loads(data);assert snap['producer_contract_sha256']==a.producer_sha256
                for f in snap['frames']:assert f==frames[f['capture_index']]
                continue
            assert entry.name in lookup;i,key,r=lookup[entry.name];assert digest==r['sha256'] and len(data)==r['bytes'];f=frames[i];proof=read(a.compact_checks/f'capture-{i:06d}.json');assert proof['frame_record_sha256']==hashlib.sha256(json.dumps(f,sort_keys=True,separators=(',',':')).encode()).hexdigest() and proof['producer_sha256']==a.producer_sha256 and proof['actual_original_camera_check']['original_tolerances_pass'];out=a.output/f'capture-{i:06d}-{key}.json'
            if out.exists():old=read(out);assert old['raw_sha256']==digest and old['producer_sha256']==a.producer_sha256;arrays.append(old);continue
            arr=np.load(io.BytesIO(data),allow_pickle=False);del data;gp=a.compact_root/f['files']['GT/component_ids.png']['path'];assert sha(gp)==f['files']['GT/component_ids.png']['sha256'];gt=np.asarray(Image.open(gp));record={'utc':datetime.now(timezone.utc).isoformat(),'capture_index':i,'dataset_role':'original_native63_corrected_input_analysis','raw_key':key,'raw_sha256':digest,'shape':list(arr.shape),'dtype':str(arr.dtype),'producer_sha256':a.producer_sha256,'capture_source_sha256':f['capture_source_sha256'],'capture_instance_id':f['capture_instance_id'],'reused_without_rerender':f['reused_completed_frame_without_rerender'],'qualified_actor_replay':False}
            if key=='HdrColor.npy':
                assert arr.shape==(2056,2464,4) and arr.dtype==np.float32 and np.isfinite(arr).all();rp=a.compact_root/f['files']['rgb.png']['path'];assert sha(rp)==f['files']['rgb.png']['sha256'];rgb=np.asarray(Image.open(rp));x=np.maximum(arr[...,:3],0);x=x/(1+x);x=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);encoded=np.clip(np.rint(255*x),0,255).astype(np.uint8);assert np.array_equal(encoded,rgb);record.update(all_HDR_finite=True,full_fixed_RGB_encoding_mismatch_channels=0)
            else:
                assert arr.shape==gt.shape==(2056,2464);fg=(gt>0)&(gt<10);assert np.isfinite(arr[fg]).all() and np.all(arr[fg]>0);record['all_foreground_depth_finite_positive']=True
            out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');arrays.append(record);print('native63 raw checked',i,key,flush=True)
        assert members is not None and set(seen)==set(members)
    result={'utc':datetime.now(timezone.utc).isoformat(),'archive_sha256':sha(a.archive),'archive_bytes':a.archive.stat().st_size,'members_verified':len(seen),'raw_arrays_checked':len(arrays),'capture_indices':sorted({r['capture_index'] for r in arrays}),'producer_sha256':a.producer_sha256,'no_raw_disk_duplication':True,'paired_raster_prediction_visual_acceptance_pending':True,'qualified_actor_replay':False};out=a.output/('batch-'+result['archive_sha256']+'.json');assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
