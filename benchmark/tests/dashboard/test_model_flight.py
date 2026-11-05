"""Check model and flight exports without submitting compute jobs."""
import io,json,tempfile,unittest,zipfile,os
from pathlib import Path
from unittest.mock import patch
from dashboard.config import load_config
from dashboard.flight_capture import prepare,export as flight_export
from dashboard.model_export import validate,issues,export as model_export,preflight

class FlightExportTests(unittest.TestCase):
 def setUp(self):
  self.config=load_config(overlay=os.environ.get('G2_DASHBOARD_REVIEW'))
  self.request={'name':'flight-check','viewpoint_source':'new_flight','renderers':['rt','pt'],'lighting_condition':'recorded','exposure_offset_ev':None,'resolution':[1920,1080],'capture_interval_steps':50,'episode_steps':100,'seed':50,'policy':'scripted','playbook':{'id':'whole-spacecraft'}}
 def test_flight_uses_group3_entrypoint_and_capture_contract(self):
  d=prepare(self.request,self.config)
  self.assertIn('--capture',d['argv']);self.assertIn('--no-u2-handoff',d['argv']);self.assertEqual(d['argv'][d['argv'].index('--group2-option')+1],'B')
  with patch('subprocess.Popen')as start:
   z=zipfile.ZipFile(io.BytesIO(flight_export(self.request,self.config)))
   compile(z.read('submit.py'),'submit.py','exec');start.assert_not_called()
 def test_cold_start_and_warning_reserve_cover_existing_personal_config(self):
  timing=self.config['flight_capture']['timing']
  timing.pop('cold_start_seconds',None);timing.pop('scheduler_reserve_seconds',None)
  d=prepare(self.request,self.config)
  self.assertEqual(d['time_limit_minutes'],10)
  self.assertGreaterEqual(d['time_limit_minutes']*60-120,(180+2*60+100*.1)*1.5)
  self.assertEqual(d['timing_basis']['cold_start_seconds'],180)
  self.assertNotIn('cold_start_seconds',timing)
 def test_timing_overrides_preserve_capture_count_and_round_up(self):
  self.config['flight_capture']['timing'].update(cold_start_seconds=240,scheduler_reserve_seconds=150)
  d=prepare(self.request,self.config)
  self.assertEqual(d['time_limit_minutes'],12)
  self.assertEqual(d['requested_captures'],2)
  self.assertEqual(d['argv'][d['argv'].index('--gpu-time-limit')+1],'12')
 def test_unsupported_outputs_are_not_silently_dropped(self):
  for change in ({'camera_framing':'partial_target'},{'camera_distance_m':{'min':20,'max':45}},{'renderers':['raster']},{'lighting_condition':'fixed_fill_candidate'},{'capture_interval_steps':15},{'episode_steps':0}):
   with self.subTest(change=change),self.assertRaises(ValueError):prepare(dict(self.request,**change),self.config)
 def test_recorded_flight_pins_and_new_run_semantics(self):
  from dashboard.setup_catalog import load_setup
  flights=load_setup(self.config)['flights']
  if not flights:self.skipTest('No enrolled flight records')
  f=flights[0]
  d=prepare(dict(self.request,viewpoint_source='existing_flight',flight_record={'id':f['id'],'manifest_sha256':f['manifest_sha256']}),self.config)
  self.assertEqual(d['saved_config']['controller'],f['policy']);self.assertTrue(d['output_name'].startswith('flight_'))
  with self.assertRaises(ValueError):prepare(dict(self.request,viewpoint_source='existing_flight',flight_record={'id':f['id'],'manifest_sha256':'wrong'}),self.config)

class ModelExportTests(unittest.TestCase):
 def setUp(self):
  self.config=load_config()
  self.d={'schema_version':'g2_model_setup_v2','experiment':'model-review','mode':'train','architecture':'deeplabv3','variant':'resnet50','initialization':'random','weights':{'path':'','sha256':''},'dataset':{'path':'/not/read/by/export','layout':'factory','renderer':'rt','prior_use':'development'},'split':{'source':'proposal','path':'','grouping':'frame','group_map':'','counts':{'train':70,'val':15,'test':15}},'input':{'width':1920,'height':1080,'normalization':'rgb_div_255','taxonomy':'group2'},'recipe':{'epochs':30,'batch':1,'lr':.001,'schedule':'cosine','warmup':1,'class_weights':'none','augmentation':'none','precision':'off'},'seed':50,'evaluation_role':'val','resources':{'plan':'','cpus':8,'memory_gib':64,'hours':4}}
 def test_architecture_and_initialization_remain_independent(self):
  self.assertEqual(validate(self.d)['initialization'],'random')
  for initialization in ('random','backbone','checkpoint'):self.assertEqual(validate(dict(self.d,initialization=initialization))['initialization'],initialization)
  self.assertTrue(any('no pretrained-backbone' in x for x in issues(dict(self.d,architecture='unet',variant='compact_unet',initialization='backbone'))))
 def test_export_preserves_proposal_and_does_not_read_custom_data(self):
  z=zipfile.ZipFile(io.BytesIO(model_export(self.d,self.config)))
  self.assertIn('model.sbatch',z.namelist());self.assertEqual(json.loads(z.read('settings.json'))['split']['counts']['train'],70)
  self.assertTrue(json.loads(z.read('model-job.json'))['pending'])
 def test_bad_counts_and_missing_checkpoint_are_refused(self):
  with self.assertRaises(ValueError):validate(dict(self.d,seed=True))
  self.assertTrue(any('checkpoint' in x for x in issues(dict(self.d,mode='finetune'))))
 def test_group_leakage_and_counts_checked_without_mutation(self):
  with tempfile.TemporaryDirectory()as directory:
   root=Path(directory);split=root/'splits.json';split.write_text(json.dumps({'0000':'train','0001':'val'}));groups=root/'groups.json';groups.write_text(json.dumps({'0000':'flight-a','0001':'flight-a'}))
   for frame in ('0000','0001'):
    for name in (f'rgb_rt_{frame}.png',f'semantic_segmentation_{frame}.png',f'segmentation_classes_{frame}.json'):(root/name).write_text('fixture for membership-only test')
   d=dict(self.d,dataset=dict(self.d['dataset'],path=str(root)),split={'source':'custom','path':str(split),'grouping':'flight','group_map':str(groups),'counts':{'train':1,'val':1,'test':0}},resources=dict(self.d['resources'],plan='/not/reached'))
   before=split.read_bytes()
   with self.assertRaisesRegex(ValueError,'crosses split'):preflight({'settings':d,'source_pins':{},'runtime':self.config['model_workspace']['runtime']})
   self.assertEqual(split.read_bytes(),before)
