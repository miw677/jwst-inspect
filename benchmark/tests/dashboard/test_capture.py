import copy
import unittest
from dashboard.config import load_config
from dashboard.capture import DatasetCapture

class CaptureTests(unittest.TestCase):
 def setUp(self):
  self.capture=DatasetCapture(load_config()['dataset_capture'])
  self.request=dict(resolution=[1920,1080],lighting='recorded',fills={},experiment='review',exposure_ev=None,seed=50,budget=100,viewpoint_source='randomized',renderers=['rt','pt'])
 def test_default_request(self):self.assertEqual(self.capture.validate(self.request)['budget'],100)
 def test_unsupported_or_unsafe_requests(self):
  for change in [dict(budget=0),dict(budget=101),dict(seed=True),dict(seed=-1),dict(viewpoint_source='existing_flight'),dict(renderers=['raster']),dict(command='arbitrary'),dict(exposure_ev=1),dict(renderers=['rt','pt','raster'],budget=41)]:
   with self.subTest(change=change),self.assertRaises(ValueError):self.capture.validate(dict(self.request,**change))
 def test_camera_distance_is_optional_and_strictly_validated(self):
  self.assertNotIn('camera_distance_m',self.capture.validate(self.request))
  self.assertEqual(self.capture.validate(dict(self.request,camera_distance_m={'min':20,'max':45}))['camera_distance_m'],{'min':20.0,'max':45.0})
  for value in ({'min':0,'max':45},{'min':45,'max':20},{'min':True,'max':45},{'min':20,'max':float('inf')},{'min':float('nan'),'max':45},{'min':20},[20,45],{'min':20,'max':45,'mode':'arbitrary'}):
   with self.subTest(value=value),self.assertRaises(ValueError):self.capture.validate(dict(self.request,camera_distance_m=value))
 def test_distance_updates_native_cameras_and_rejects_disabled_sampling(self):
  from dashboard.camera_distance import apply_distance
  cfg={'randomization':{'cameras':{'enabled':True,'strategy':'engineering_constrained','distance':{'mode':'relative_to_target','min_scale':1.5,'max_scale':4}}}}
  original=copy.deepcopy(cfg);apply_distance(cfg,None);self.assertEqual(cfg,original)
  apply_distance(cfg,{'min':60,'max':75});self.assertEqual(cfg['randomization']['cameras']['distance'],{'mode':'absolute_m','min':60.0,'max':75.0})
  for cfg in ({},{'randomization':{'cameras':{'enabled':False,'strategy':'engineering_constrained'}}},{'randomization':{'cameras':{'enabled':True,'strategy':'other'}}}):
   with self.assertRaisesRegex(ValueError,'engineering_constrained'):apply_distance(cfg,{'min':20,'max':45})
 def test_partial_target_is_explicit_and_retains_clipping_and_occupancy(self):
  from dashboard.camera_distance import apply_camera_policy
  cfg={'randomization':{'cameras':{'enabled':True,'strategy':'engineering_constrained','distance':{'mode':'relative_to_target'},'validation':{'enabled':True,'clipping':{'enabled':True,'near_margin':1,'far_margin':5},'framing':{'enabled':True,'require_fully_visible':True,'min_occupancy':.2,'max_occupancy':.85}}}}}
  original=copy.deepcopy(cfg);apply_camera_policy(cfg,None);self.assertEqual(cfg,original)
  apply_camera_policy(cfg,{'min':20,'max':45},'partial_target')
  checks=cfg['randomization']['cameras']['validation']
  self.assertEqual(checks['clipping'],original['randomization']['cameras']['validation']['clipping'])
  self.assertTrue(checks['enabled']);self.assertTrue(checks['framing']['enabled']);self.assertEqual(checks['framing']['min_occupancy'],.2)
  self.assertFalse(checks['framing']['require_fully_visible']);self.assertEqual(checks['framing']['max_occupancy'],1.)
  broken=copy.deepcopy(original);broken['randomization']['cameras']['validation']['clipping']['enabled']=False
  with self.assertRaisesRegex(ValueError,'clipping'):apply_camera_policy(broken,{'min':20,'max':45},'partial_target')
  for value in ('off',False,{'enabled':False}):
   with self.subTest(value=value),self.assertRaises(ValueError):self.capture.validate(dict(self.request,camera_framing=value))
 def test_optional_raster_within_measured_bound(self):
  self.assertIn('raster',self.capture.validate(dict(self.request,renderers=['rt','pt','raster'],budget=2))['renderers'])

class FactoryHookContractTests(unittest.TestCase):
 def test_config_get_contract_and_progress_callback(self):
  import json,tempfile
  from pathlib import Path
  from dashboard.dataset_native import install
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);(root/'request.json').write_text(json.dumps({'renderers':['rt','pt'],'budget':2}))
   class Config:
    def get(self,key):return {'run':str(root)}
   class Factory:
    output_dir=str(root/'dataset')
    def generate_frame(self,**kwargs):self.observed=kwargs;return 'original-result'
   factory=Factory();install(factory,None,Config())
   self.assertEqual(factory.generate_frame('camera',0,{'seed':50}),'original-result')
   self.assertEqual(factory.observed['metadata'],{'seed':50})
   self.assertEqual(json.loads((root/'progress.json').read_text())['rendered'],1)
