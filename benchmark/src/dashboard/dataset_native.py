"""Opt-in Factory callbacks for dashboard captures; ordinary generation is unchanged."""
import json
from pathlib import Path
import time

def install(factory,stage,config):
 root=Path(config.get('dashboard_capture')['run'])
 request=json.loads((root/'request.json').read_text())
 original=factory.generate_frame
 if 'raster' in request['renderers']:
  import omni.timeline
  from pxr import UsdGeom
  pair=factory._capture_counterfactual_pair_annotator
  def capture_pair(frame_id,camera_path,realtime_rgb,lineage=None):
   from factory.frozen_raster import install as save
   timeline=omni.timeline.get_timeline_interface();timeline.pause()
   def state():
    return {'scope':'paused static randomized Factory view','timeline_playing':timeline.is_playing(),
      'time':timeline.get_current_time(),'camera':[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(camera_path))],
      'resolution':[factory.width,factory.height]}
   before=state();identity={'run_id':root.name,'episode_id':0,'seed':request['seed'],'control_step':frame_id}
   packet=factory.begin_frozen_raster(frame_id,camera_path,time_code=0,freeze_state=before,capture_identity=identity)
   pair(frame_id,camera_path,realtime_rgb,lineage)
   rt=Path(factory.output_dir)/f'rgb_rt_{frame_id:04d}.png';pt=Path(factory.output_dir)/f'rgb_pt_{frame_id:04d}.png'
   packet.request_held_render(realtime_rgb=rt,pathtraced_rgb=pt)
   started=time.monotonic()
   while not (packet.directory/'raster/result.json').is_file():
    if (packet.directory/'held_worker_error.json').exists():raise RuntimeError('Raster worker failed; see held_worker_error.json')
    if state()!=before:raise ValueError('Factory state changed during held Raster capture')
    if time.monotonic()-started>900:raise TimeoutError('Raster capture exceeded stall limit')
    time.sleep(.05)
   packet.finish(stage=stage,freeze_state=state())
   packet.seal(frame_record=dict(identity,frame_id=frame_id,resolution=before['resolution'],camera_world_transform_gt=before['camera'],freeze_check='passed'),realtime_rgb=rt,pathtraced_rgb=pt)
  factory._capture_counterfactual_pair_annotator=capture_pair
 def generate_frame(camera_path,frame_id,metadata):
  began=time.monotonic()
  result=original(camera_path=camera_path,frame_id=frame_id,metadata=metadata)
  with (root/'frame_timings.jsonl').open('a') as stream:stream.write(json.dumps({'frame_id':frame_id,'elapsed_s':time.monotonic()-began})+'\n')
  temporary=root/'progress.tmp'
  temporary.write_text(json.dumps({'rendered':frame_id+1,'target':request['budget'],'dataset':str(factory.output_dir),'phase':'capturing'}));temporary.replace(root/'progress.json')
  return result
 factory.generate_frame=generate_frame
 print('Dashboard Factory capture enabled: independently randomized views with native GT',flush=True)
