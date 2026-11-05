"""Regression cases from PR 235 review; synthetic data only."""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import patch
from PIL import Image
from dashboard.catalog import load_catalog
from dashboard.config import digest,load_config
from dashboard.results import load_reports
from dashboard.splits import access
from dashboard.service import Dashboard
from dashboard.app import make_server
from dashboard.flight_validation import population
from dashboard.flight_capture import FlightCapture

class ReviewFixes(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.d={'id':'fixture','label':'Fixture','format':'factory','root':str(self.root),'access':'development_review','scope':'synthetic'}
        self.config=load_config();self.config.update(data_roots=[str(self.root)],datasets=[self.d],registries=[],metric_reports=[],setup_sources={})
        for frame in ('0000','0001'):
            for prefix in ('rgb_rt_','rgb_pt_','semantic_segmentation_'):
                Image.new('L' if prefix.startswith('semantic') else 'RGB',(32,24)).save(self.root/(prefix+frame+'.png'))
    def write(self,name,value):
        path=self.root/name;path.write_text(json.dumps(value));return str(path),digest(path)
    def split(self,value):
        self.d['split_file'],self.d['split_sha256']=self.write('split.json',value)
    def catalog(self):return load_catalog(self.config,{})
    def test_prediction_cannot_replace_canonical_slot(self):
        self.split({'0000':'train','0001':'final_hidden'})
        self.d['prediction_index'],self.d['prediction_sha256']=self.write('predictions.json',{'0000':{'rt':'rgb_rt_0001.png'}})
        items,_,errors=self.catalog();self.assertFalse(items);self.assertTrue(errors)
    def test_prediction_alias_rejected(self):
        target=self.root/'prediction_rt_0000.png';target.symlink_to(self.root/'rgb_rt_0001.png')
        self.d['prediction_index'],self.d['prediction_sha256']=self.write('predictions.json',{'0000':{'prediction_rt':{'path':target.name,'frame':'0000','renderer':'rt','sha256':digest(target)}}})
        self.assertTrue(self.catalog()[2])
    def test_empty_split_withholds_content(self):
        self.split({});items,_,errors=self.catalog()
        self.assertFalse(errors);self.assertTrue(all(x['public']['protected'] and not x['assets'] for x in items.values()))
    def test_conflicting_registry_split_rejected(self):
        d=dict(self.d,registry='reg',family_id='fam')
        with self.assertRaisesRegex(ValueError,'Contradictory'):
            access(d,{'reg':{'families':[{'family_id':'fam','role':'train'}]}},'val')
    def test_factory_independent_frame_splits_preserved(self):
        self.split({'0000':'train','0001':'val'})
        items,_,errors=self.catalog();self.assertFalse(errors)
        self.assertEqual({x['public']['role'] for x in items.values()},{'train','val'})
    def test_missing_rt_stays_in_inventory(self):
        (self.root/'rgb_rt_0000.png').unlink()
        items,_,errors=self.catalog();self.assertFalse(errors)
        self.assertIn('rt',items['fixture:0000']['public']['missing'])
    def test_dimensions_mismatch_rejected(self):
        Image.new('RGB',(16,12)).save(self.root/'rgb_pt_0000.png')
        self.assertTrue(self.catalog()[2])
    def report(self,data,**extra):
        path,sha=self.write('report.json',data)
        self.config['metric_reports']=[dict(id='report',label='report',path=path,sha256=sha,scope='original aggregate',access='development_review',dataset_id='fixture',**extra)]
    def dashboard(self):
        path,_=self.write('config.json',{k:v for k,v in self.config.items() if not k.startswith('_')});return Dashboard(path)
    def test_protected_report_rows_never_serialized(self):
        self.report({'mIoU_core':.5,'per_frame':[{'role':'final_hidden','marker':'DO_NOT_EXPOSE'}]})
        d=self.dashboard()
        self.assertNotIn('DO_NOT_EXPOSE',json.dumps(d.summary()))
        self.assertEqual(d.state['reports'][0]['data']['mIoU_core'],.5)
        server=make_server(d);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            for route in ('/api/summary','/api/run?dataset=fixture','/api/export?dataset=fixture'):
                c=HTTPConnection('127.0.0.1',server.server_port);c.request('GET',route);response=c.getresponse()
                self.assertEqual(response.status,200);self.assertNotIn(b'DO_NOT_EXPOSE',response.read());c.close()
        finally:server.shutdown();server.server_close();thread.join()
    def test_nested_aggregate_row_rejected(self):
        self.report({'per_class_IoU':{'component':{'marker':'DO_NOT_EXPOSE'}}})
        reports,errors=load_reports(self.config);self.assertFalse(reports);self.assertTrue(errors)
    def test_report_split_mismatch_rejected(self):
        self.split({'0000':'train','0001':'val'})
        self.report({'mIoU_core':.5},split_sha256='a'*64)
        self.assertTrue(load_reports(self.config)[1])
    def test_report_provenance_unresolved_not_certified(self):
        self.report({'mIoU_core':.5})
        self.assertEqual(load_reports(self.config)[0][0]['binding_status'],'unresolved')
    def test_prediction_mapping_mismatch_withheld(self):
        image=self.root/'prediction_rt_0000.png';Image.new('L',(32,24)).save(image)
        self.d.update(gt_class_mapping_sha256='a'*64,prediction_class_mapping_sha256='b'*64)
        self.d['prediction_index'],self.d['prediction_sha256']=self.write('predictions.json',{'0000':{'prediction_rt':{'path':image.name,'frame':'0000','renderer':'rt','sha256':digest(image)}}})
        with self.assertRaisesRegex(ValueError,'class-map'):
            self.dashboard().image('fixture:0000','rt','prediction_rt')
    def test_integer_gt_unknown_labels_rejected(self):
        path,sha=self.write('segmentation_classes_0000.json',{'classes':{'1':{'name':'bus'}}})
        self.d['gt_class_mapping_sha256']=sha
        with self.assertRaisesRegex(ValueError,'labels'):
            self.dashboard().image('fixture:0000','rt','gt')
    def test_failed_flight_is_not_completed(self):
        output=self.root/'output';frame=output/'group2/optionB/auto_capture/run/episode_1/step_00000000/frame.json'
        frame.parent.mkdir(parents=True);frame.write_text(json.dumps({'capture_status':'failed','freeze_check':'failed'}))
        prepared={'experiment':'fixture','output_name':str(output),'requested_captures':100}
        (self.root/'flight.json').write_text(json.dumps(prepared));(self.root/'exit.json').write_text('{"returncode":0}');(self.root/'flight.log').write_text('')
        runner=FlightCapture.__new__(FlightCapture);runner.current={'directory':str(self.root),'id':'test','pid':os.getpid()};runner.processes={}
        status=runner.status();self.assertEqual(status['state'],'failed');self.assertEqual(status['progress']['rendered'],0)
    def test_partial_and_early_stop_are_distinct(self):
        prepared={'experiment':'fixture','output_name':str(self.root/'output'),'requested_captures':100}
        (self.root/'flight.json').write_text(json.dumps(prepared));(self.root/'flight.log').write_text('')
        runner=FlightCapture.__new__(FlightCapture);runner.current={'directory':str(self.root),'id':'test','pid':os.getpid()};runner.processes={}
        for record,expected in (({'returncode':0},'partial'),({'returncode':0,'termination_reason':'early_stop'},'stopped_early')):
            (self.root/'exit.json').write_text(json.dumps(record));self.assertEqual(runner.status()['state'],expected)

    def test_complete_flight_requires_assets_and_exact_schedule(self):
        output=self.root/'flight'
        parent=output/'group2/optionB/auto_capture/run/episode_1/step_00000000';parent.mkdir(parents=True)
        frame={'frame_id':0,'control_step':0,'resolution':[32,24],'freeze_check':'passed','semantic_gt_verified':True}
        (parent/'frame.json').write_text(json.dumps(frame))
        for name in ('rgb_rt.png','rgb_pt.png','semantic_segmentation.png','component_ids.png'):
            Image.new('RGB',(32,24)).save(parent/name)
        for name in ('class_mapping.json','component_labels.json'):(parent/name).write_text('{}')
        prepared={'requested_captures':1,'controls':{'resolution':[32,24],'renderers':['rt','pt']},'argv':['--max-steps','50','--group2-capture-every','50']}
        self.assertTrue(population(output,prepared)['complete'])
        prepared['controls']['renderers'].append('raster')
        self.assertFalse(population(output,prepared)['complete'])
        prepared['controls']['renderers'].remove('raster')
        (parent/'rgb_pt.png').unlink()
        self.assertEqual(population(output,prepared)['valid'],0)

    def test_ui_null_score_and_metadata_label(self):
        import subprocess
        from dashboard.config import ROOT
        script=ROOT/'src/dashboard/views/app.js'
        first_line=script.read_text().splitlines()[0]
        subprocess.run(['node','-e',first_line+"; if (!Number.isNaN(metricNumber(null)) || !Number.isNaN(metricNumber(undefined)) || metricNumber(0)!==0) process.exit(1);"],check=True)
        self.assertIn('Export metadata JSON',(ROOT/'src/dashboard/views/index.html').read_text())
