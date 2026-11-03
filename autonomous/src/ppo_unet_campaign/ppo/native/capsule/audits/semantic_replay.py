"""Second ledger only; historical audit state and every original check stay separate."""
from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
from PIL import Image
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())

class SemanticReplay:
 def __init__(self,historical,run,readiness,compare):
  self.run=Path(run);self.readiness=readiness;self.compare=compare;snapshot=self.run/'source-snapshot';manifest=read(snapshot/'manifest.json');entry=next(x for x in manifest if x['name']=='semantic_adapter.py');path=snapshot/entry['path'];assert sha(path)==entry['sha256']
  spec=importlib.util.spec_from_file_location('bound_semantic_postflight_adapter',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);self.module=module;self.state=module.controller_copy(historical);self.checked=0
  self.binding=read(self.run/'semantic-feedback/binding.json');assert self.binding['model']=='adapted' and self.binding['device']==read(self.run/'arguments.json')['semantic_device'] and self.binding['device'] in ['cpu','cuda'] and self.binding['semantic_GT_consumed'] is False and self.binding['semantic_adapter_sha256']==sha(path)
  for name,key in [('native_semantic_hook.py','native_hook_sha256'),('rgb_adapter.py','rgb_adapter_sha256')]:
   entry=next(x for x in manifest if x['name']==name);assert sha(snapshot/entry['path'])==entry['sha256']==self.binding[key]
 def observation(self,historical,row,decision):
  self.state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s']);self.compare(self.readiness(self.state,row),decision['last_readiness'])
  np.testing.assert_allclose(historical.observation(),decision['historical_quality_observation'],rtol=0,atol=1e-7)
  assert decision['semantic_feedback_binding']==self.binding and decision['feedback_mode']=='enabled'
  return self.state.observation()
 def increment(self):self.state.decisions+=1
 def arrive(self,action):self.state.arrive(action)
 def returned(self,row):
  self.state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s']);self.state.finish_return()
 def capture(self,index,mask,assessment,provenance,capture,row):
  self.state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s']);self.compare(self.readiness(self.state,row),capture['last_readiness'])
  directory=self.run/'semantic-feedback'/f'{index:06d}';saved=read(directory/'receipt.json');prediction=saved['prediction'];ids=np.asarray(Image.open(directory/'predicted_component_ids.png'));rgbpath=self.run/capture['image'];rgb=np.asarray(Image.open(rgbpath).convert('RGB'));frame=read(rgbpath.with_suffix('.json'))
  assert sha(rgbpath)==prediction['source_png_sha256']==capture['image_sha256'];assert hashlib.sha256(rgb.tobytes()).hexdigest()==prediction['rgb_pixel_sha256']
  assert prediction['runtime']['device']==self.binding['device'] and prediction['weights_sha256']=='5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee' and prediction['manifest_sha256']=='626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9'
  gated=self.module.gate_assessment(assessment,mask,ids,prediction,points=self.state.atlas.points,position=frame['camera_position_m'],rotation=frame['camera_to_world_rotation'],intrinsics=frame['intrinsics'],frame_id=provenance['frame_id'],source_png_sha256=sha(rgbpath),capture_time_s=row['t_s'])
  arrays=np.load(directory/'controller-assessment.npz',allow_pickle=False)
  for key in ['accepted','uncertain','rejected','quality','reason_codes']:np.testing.assert_array_equal(getattr(gated,key),arrays[key])
  assert not np.any(gated.accepted&~assessment.accepted)
  actual=self.module.commit_controller_feedback(self.state,mask,gated,provenance)
  recorded=saved['controller_receipt'];assert recorded==capture['semantic_feedback']['controller_receipt']
  assert set(actual)==set(recorded)
  if actual['capture_readiness'] is not None:assert set(actual['capture_readiness'])==set(recorded['capture_readiness'])
  self.compare(actual['capture_readiness'],recorded['capture_readiness'])
  for key in actual:
   if key!='capture_readiness':assert actual[key]==recorded[key],key
  self.checked+=1
 def report(self):return dict(scope='Separately versioned dual-ledger auditor; original auditor not claimed passed',semantic_captures_checked=self.checked,semantic_binding=self.binding,semantic_adapter_sha256=sha(self.module.__file__),bridge_sha256=sha(__file__),historical_scoring_preserved=True,semantic_GT=False)
