"""Validate retained triplet files and make display-only Raster previews, without appearance thresholds."""
import argparse,hashlib,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from generation.factory.raster_integrity import validate_buffers
import numpy as np
from PIL import Image,ImageDraw

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(root):
 inputs=json.loads((root/'inputs.json').read_text())
 target=json.loads((root/'active_target.json').read_text())['target'] if (root/'active_target.json').exists() else len(inputs)
 expected_mode=json.loads((root/'active_target.json').read_text()).get('capture_mode') if (root/'active_target.json').exists() else None
 receipts=sorted((root/'rtx').glob('*/receipt.json'));rows=[]
 for receipt in receipts:
  record=json.loads(receipt.read_text());index=record['frame']['frame_id'];packet=root/'packets'/f'raster_packet_{index:04d}';result=packet/'raster/result.json'
  if not result.exists():continue
  result=json.loads(result.read_text());request=json.loads((packet/'request.json').read_text());pair=json.loads((packet/'paired_capture.json').read_text());report=json.loads((packet/'raster/capture.json').read_text())
  assert pair['request_sha256']==sha(packet/'request.json')
  assert request['capture_identity']==pair['capture_identity']
  assert record['frame']['camera_world_transform_gt']==request['camera_world_transform']
  for name,expected in record['rgb_sha256'].items():
   path=receipt.parent/name;assert sha(path)==expected
   with Image.open(path) as image:image.load();assert list(image.size)==request['resolution']
  validate_buffers(packet,result,request['resolution'])
  if expected_mode is not None:assert record.get('capture_mode')==expected_mode
  if record.get('capture_mode')=='held':
   complete=json.loads((packet/'triplet_complete.json').read_text())
   assert complete['owner_freeze_check']=='passed' and complete['capture_mode']=='held'
   assert all(complete['freeze_started_ns']<=x['captured_ns']<=complete['raster_requested_ns'] for x in record['observed'])
   assert complete['raster_result_sha256']==sha(packet/'raster/result.json')
   assert complete['paired_capture_sha256']==sha(packet/'paired_capture.json')
   assert complete['freeze_started_ns']<=complete['raster_requested_ns']<=complete['raster_started_ns']<=complete['raster_finished_ns']<=complete['freeze_checked_ns']<=complete['sealed_ns']
  rows.append(dict(frame_id=index,capture_mode=record.get('capture_mode','deferred'),source_frame_sha256=record['frame']['source_frame_sha256'],receipt_sha256=sha(receipt),raster_result_sha256=sha(packet/'raster/result.json')))
 assert {r['frame_id'] for r in rows}==set(range(target)), f'Incomplete triplets: {len(rows)}/{target}'
 print(f'Triplets validated count={len(rows)} target={target}',flush=True)
 temporary=root/'validation.tmp';temporary.write_text(json.dumps(dict(valid_triplets=len(rows),target_triplets=target,capture_mode=expected_mode or ('held' if all(r['capture_mode']=='held' for r in rows) else 'deferred'),appearance_gating=False,rows=rows),indent=2));temporary.replace(root/'validation.json')
 count=min(int(os.environ.get('TRIPLET_PREVIEW_COUNT','3')),len(rows))
 if not count:return
 selected=[rows[round(i*(len(rows)-1)/max(count-1,1))]['frame_id'] for i in range(count)]
 width=int(os.environ.get('TRIPLET_PREVIEW_WIDTH','640'));height=round(width*2056/2464);label=32
 sheet=Image.new('RGB',(width*3,(height+label)*count),'#151515');draw=ImageDraw.Draw(sheet)
 previews=root/'previews';previews.mkdir(exist_ok=True)
 settings=[]
 export_ids=[r['frame_id'] for r in rows] if os.environ.get('TRIPLET_EXPORT_ALL_PREVIEWS','0')=='1' else selected
 for index in export_ids:
  packet=root/'packets'/f'raster_packet_{index:04d}';raw=np.load(packet/'raster'/f'frame_{index:04d}__HdrColor.npy')[...,:3]
  positive=raw[raw>0];scale=float(np.quantile(positive,float(os.environ.get('TRIPLET_PREVIEW_QUANTILE','0.99')))) if positive.size else 1.0
  scale=max(scale,float(np.finfo(np.float32).tiny));rgb=np.clip(np.log1p(np.maximum(raw,0)/scale)/np.log(2),0,1)
  preview=previews/f'raster_{index:04d}_display.png';Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(preview)
  paths=[preview,root/'rtx'/f'{index:04d}'/f'rgb_rt_{index:04d}.png',root/'rtx'/f'{index:04d}'/f'rgb_pt_{index:04d}.png']
  if index in selected:
   row=selected.index(index)
   for col,(title,path) in enumerate(zip(('Raster: display-only log preview','RT','PT'),paths)):
    with Image.open(path) as image:image=image.convert('RGB');image.thumbnail((width,height));sheet.paste(image,(col*width,row*(height+label)+label))
    draw.text((col*width+8,row*(height+label)+8),f'{index:04d} | {title}',fill='white')
  settings.append(dict(frame_id=index,raster_display_scale=scale,transform='clip(log1p(max(HdrColor,0)/scale)/log(2),0,1); viewing only; no calibrated RGB claim',files={str(p.relative_to(root)):sha(p) for p in paths}))
 sheet.save(previews/'triplets.png');(previews/'triplets.sidecar.json').write_text(json.dumps(dict(rows=settings,appearance_gating=False),indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);run(p.parse_args().run)
