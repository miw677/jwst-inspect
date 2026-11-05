"""Validate the bounded execution boundary without submitting scheduler jobs."""
import json
from http.client import HTTPConnection
import threading
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from dashboard.app import make_server
from dashboard.config import load_config
from dashboard.lighting_probe import validate_request, LightingProbe
from dashboard.service import Dashboard

class ProbeTests(unittest.TestCase):
 def setUp(self):
  self.config=load_config()['lighting_probe']
  self.request={'resolution':[1920,1080],'lighting':'recorded','fills':{},'pose':0,'experiment':'review','exposure_ev':None}
 def test_request_bounds_and_arbitrary_fields(self):
  self.assertEqual(validate_request(self.request,self.config)['resolution'],[1920,1080])
  for changes in ({'resolution':[3840,2160]},{'resolution':[True,1080]},{'pose':1},{'exposure_ev':1},{'command':'whoami'},{'resolution':[1000,1080]}):
   with self.subTest(changes=changes),self.assertRaises(ValueError):validate_request(dict(self.request,**changes),self.config)
 def test_fills_require_complete_finite_set(self):
  d=dict(self.request,lighting='fixed_fill_candidate',fills={'positive_x':float('nan')})
  with self.assertRaises(ValueError):validate_request(d,self.config)
 def test_single_job_and_experiment_output_boundary(self):
  with tempfile.TemporaryDirectory() as directory:
   config=dict(self.config,output_root=str(Path(directory)/'scene_check/lighting_probes'),pins=[])
   probe=LightingProbe(config,enabled=True)
   with patch('dashboard.lighting_probe.command',side_effect=['test-plan','12345']) as submit,patch.object(probe,'status',return_value={'state':'queued'}):
    probe.submit(self.request)
    run=Path(probe.current['directory'])
    self.assertEqual(run.parent,Path(directory)/'scene_check/review')
    self.assertTrue((run/'request.json').is_file())
    with self.assertRaisesRegex(ValueError,'already queued or running'):probe.submit(self.request)
    self.assertEqual(submit.call_count,2)
 def test_origin_token_and_other_posts(self):
  class Probe:
   enabled=True;token='test-token'
   def submit(self,data):return {'state':'queued'}
  server=make_server(Dashboard(),probe=Probe())
  thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
  try:
   port=server.server_port
   def post(path,origin,token):
    conn=HTTPConnection('127.0.0.1',port);conn.request('POST',path,json.dumps(self.request),{'Content-Type':'application/json','Origin':origin,'X-Probe-Token':token});r=conn.getresponse();r.read();conn.close();return r.status
   self.assertEqual(post('/api/probe','http://foreign.example','test-token'),403)
   self.assertEqual(post('/api/probe',f'http://127.0.0.1:{port}','wrong'),403)
   self.assertEqual(post('/api/probe',f'http://127.0.0.1:{port}','test-token'),202)
   self.assertEqual(post('/api/train',f'http://127.0.0.1:{port}','test-token'),405)
  finally:server.shutdown();server.server_close();thread.join()
