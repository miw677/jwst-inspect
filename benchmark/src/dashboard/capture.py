"""Explicitly enabled, bounded randomized Factory capture."""
from .camera_distance import validate_distance,validate_framing
from .lighting_probe import LightingProbe,validate_request

class DatasetCapture(LightingProbe):
 def validate(self,data):
  allowed={'resolution','lighting','fills','experiment','exposure_ev','seed','budget','viewpoint_source','renderers','camera_distance_m','camera_framing'}
  if not isinstance(data,dict) or set(data)-allowed:raise ValueError('Unknown capture setting')
  if data.get('viewpoint_source')!='randomized':raise ValueError('Flight capture is not connected; use randomized views for this Factory runner')
  if type(data.get('seed')) is not int or not 0<=data['seed']<=4294967295:raise ValueError('Seed must be an integer from 0 to 4294967295')
  renderers=data.get('renderers')
  if not isinstance(renderers,list) or len(set(renderers))!=len(renderers) or set(renderers)-{'raster','rt','pt'} or not {'rt','pt'}<=set(renderers):raise ValueError('Factory dataset capture requires matched RT and PT; Raster is optional')
  maximum=self.config['max_raster_frames'] if 'raster' in renderers else self.config['max_frames']
  if type(data.get('budget')) is not int or not 1<=data['budget']<=maximum:raise ValueError('This measured capture runner supports 1–'+str(maximum)+' views for these outputs')
  common={k:v for k,v in data.items() if k in {'resolution','lighting','fills','experiment','exposure_ev'}}
  common['pose']=0
  result=validate_request(common,self.config);result.pop('pose')
  result.update(seed=data['seed'],budget=data['budget'],renderers=renderers,viewpoint_source='randomized')
  distance=validate_distance(data.get('camera_distance_m'))
  if distance is not None:result['camera_distance_m']=distance
  framing=validate_framing(data.get('camera_framing'))
  if framing!='template':result['camera_framing']=framing
  return result
 def public(self):
  return {'enabled':self.enabled,'token':self.token if self.enabled else None,'max_frames':self.config['max_frames'],
    'max_raster_frames':self.config['max_raster_frames'],'supported_sources':['randomized'],'max_pixels':self.config['max_pixels']}
 def status(self):
  result=super().status()
  if self.current:
   import json
   from pathlib import Path
   root=Path(self.current['directory'])
   request=json.loads((root/'request.json').read_text())
   result['progress']={'rendered':0,'target':request['budget'],'phase':'initializing'}
   if (root/'native.log').is_file():result['log_tail']+='\nRenderer log:\n'+(root/'native.log').read_text(errors='replace')[-2500:]
   path=root/'progress.json'
   if path.is_file():
    try:result['progress']=json.loads(path.read_text())
    except (ValueError,OSError):pass
  return result
