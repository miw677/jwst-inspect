"""Verify export boundaries, chunk identity and failure-safe resume without GPU jobs."""
import argparse
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from dashboard.config import load_config
from dashboard.slurm_export import chunks, export_bundle, execute, normalize

class SlurmExportTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()['dataset_capture']
        self.request=dict(resolution=[1920,1080],lighting='recorded',fills={},experiment='review',exposure_ev=None,seed=50,budget=10000,viewpoint_source='randomized',renderers=['rt','pt'])
    def test_campaign_partition_and_seed_identity(self):
        parts=chunks(self.request,self.config)
        self.assertEqual(sum(r['budget'] for r in parts),10000)
        self.assertTrue(all(r['budget']<=self.config['max_frames'] for r in parts))
        self.assertEqual([r['seed'] for r in parts],list(range(50,50+len(parts))))
        raster=chunks(dict(self.request,renderers=['rt','pt','raster']),self.config)
        self.assertTrue(all(r['budget']<=self.config['max_raster_frames'] for r in raster))
        wrapped=chunks(dict(self.request,seed=4294967295,budget=101),self.config)
        self.assertEqual(wrapped[1]['seed'],0)
    def test_export_still_rejects_unsupported_settings(self):
        for change in ({'budget':10001},{'budget':True},{'viewpoint_source':'existing_flight'},{'exposure_ev':1},{'resolution':[3840,2160]},{'renderers':['raster']},{'command':'arbitrary'}):
            with self.subTest(change=change),self.assertRaises(ValueError):normalize(dict(self.request,**change),self.config)
    def test_distance_is_bound_to_every_chunk_and_export(self):
        request=dict(self.request,camera_distance_m={'min':20,'max':45},camera_framing='partial_target')
        self.assertTrue(all(p['camera_distance_m']==request['camera_distance_m'] for p in chunks(request,self.config)))
        self.assertTrue(all(p['camera_framing']=='partial_target' for p in chunks(request,self.config)))
        package=zipfile.ZipFile(io.BytesIO(export_bundle(request,self.config)))
        self.assertEqual(json.loads(package.read('campaign.json'))['request']['camera_distance_m'],request['camera_distance_m'])
    def test_zip_is_settings_and_launcher_without_submission(self):
        with patch('dashboard.lighting_probe.command') as scheduler:
            archive=zipfile.ZipFile(io.BytesIO(export_bundle(self.request,self.config)))
            self.assertEqual(set(archive.namelist()),{'settings.json','campaign.json','submit.sh','README.txt'})
            self.assertEqual(json.loads(archive.read('campaign.json'))['request']['budget'],10000)
            script=archive.read('submit.sh').decode()
            self.assertIn('dashboard.slurm_export',script)
            self.assertNotIn('X-Probe-Token',archive.read('campaign.json').decode())
            scheduler.assert_not_called()
    def test_submit_chain_resume_and_no_duplicate_submission(self):
        package={'request':dict(self.request,budget=201),'runtime':self.config}
        calls=[]
        def submit(manager,request,dependency=None):
            index=len(calls);calls.append((request,dependency))
            return {'id':str(index),'job_id':str(800+index),'output':f'/tmp/test-campaign/{index}'}
        with tempfile.TemporaryDirectory() as directory:
            bundle=Path(directory);(bundle/'campaign.json').write_text('{}')
            with patch('dashboard.slurm_export.read_package',return_value=package),patch('dashboard.slurm_export.DatasetCapture.submit') as submit_mock,patch('dashboard.slurm_export.Path.mkdir'),patch('dashboard.slurm_export.inspect_attempt',return_value={'state':'completed'}):
                submit_mock.side_effect=lambda request,dependency=None:submit(None,request,dependency)
                execute(argparse.Namespace(plan=False,status=False,resume=False),bundle)
                self.assertEqual([dep for _,dep in calls],[None,'800','801'])
                with self.assertRaisesRegex(ValueError,'Already submitted'):execute(argparse.Namespace(plan=False,status=False,resume=False),bundle)
                execute(argparse.Namespace(plan=False,status=False,resume=True),bundle)
                self.assertEqual(len(calls),3)
                with patch('dashboard.slurm_export.inspect_attempt',return_value={'state':'running'}):
                    with self.assertRaisesRegex(ValueError,'queued/running'):execute(argparse.Namespace(plan=False,status=False,resume=True),bundle)
    def test_ambiguous_submission_prevents_blind_retry(self):
        package={'request':dict(self.request,budget=2),'runtime':self.config}
        with tempfile.TemporaryDirectory() as directory:
            bundle=Path(directory);(bundle/'campaign.json').write_text('{}')
            with patch('dashboard.slurm_export.read_package',return_value=package),patch('dashboard.slurm_export.DatasetCapture.submit') as submit_mock,patch('dashboard.slurm_export.Path.mkdir'):
                submit_mock.side_effect=TimeoutError('unknown scheduler outcome')
                with self.assertRaises(TimeoutError):execute(argparse.Namespace(plan=False,status=False,resume=False),bundle)
                self.assertTrue(json.loads((bundle/'submission.json').read_text())['submission_uncertain'])
                with self.assertRaisesRegex(ValueError,'uncertain'):execute(argparse.Namespace(plan=False,status=False,resume=True),bundle)

    def test_export_endpoint_origin_and_no_scheduler_side_effect(self):
        from dashboard.app import make_server
        from dashboard.capture import DatasetCapture
        from dashboard.service import Dashboard
        from http.client import HTTPConnection
        import threading
        capture=DatasetCapture(self.config);capture.enabled=True
        server=make_server(Dashboard(),capture=capture)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            port=server.server_port
            def post(origin,token):
                conn=HTTPConnection('127.0.0.1',port)
                conn.request('POST','/api/capture/export',json.dumps({'request':self.request}),{'Content-Type':'application/json','Origin':origin,'X-Probe-Token':token})
                response=conn.getresponse();data=response.read();status=response.status;conn.close();return status,data
            with patch('dashboard.lighting_probe.command') as scheduler:
                self.assertEqual(post('http://foreign.example',capture.token)[0],403)
                self.assertEqual(post(f'http://127.0.0.1:{port}','wrong')[0],403)
                status,data=post(f'http://127.0.0.1:{port}',capture.token)
                self.assertEqual(status,200)
                self.assertEqual(json.loads(zipfile.ZipFile(io.BytesIO(data)).read('campaign.json'))['request']['budget'],10000)
                scheduler.assert_not_called()
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_dependency_is_passed_to_sbatch_and_not_browser_settings(self):
        from dashboard.capture import DatasetCapture
        with tempfile.TemporaryDirectory() as directory:
            capture=DatasetCapture(dict(self.config,pins=[],output_root=str(Path(directory)/'tracking')),enabled=True)
            with patch('dashboard.lighting_probe.command',side_effect=['test-plan','12345']) as command,patch.object(capture,'status',return_value={'state':'queued'}):
                capture.submit(dict(self.request,budget=2),dependency='12344')
                submitted=command.call_args.args[0]
                self.assertIn('--dependency=afterok:12344',submitted)
                self.assertIn('--kill-on-invalid-dep=yes',submitted)
            with self.assertRaises(ValueError):capture.validate(dict(self.request,budget=2,dependency='12344'))
