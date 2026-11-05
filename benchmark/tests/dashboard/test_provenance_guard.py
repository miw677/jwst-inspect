"""Keep malformed report provenance out of every public serialization path."""
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from PIL import Image
from dashboard.app import make_server
from dashboard.config import digest,load_config
from dashboard.dataset_binding import dataset_binding
from dashboard.service import Dashboard


class ProvenanceGuard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.images=self.root/'dataset';self.images.mkdir()
        self.empty=self.root/'empty';self.empty.mkdir()
        for frame in ('0000','0001'):
            for prefix in ('rgb_rt_','rgb_pt_','semantic_segmentation_'):
                Image.new('RGB',(32,24)).save(self.images/(prefix+frame+'.png'))
            self.write(self.images/f'segmentation_classes_{frame}.json',{})
        split=self.root/'split.json';self.write(split,{'0000':'final_hidden','0001':'train'})
        self.dataset={'id':'fixture','label':'Synthetic','format':'factory','root':str(self.images),
            'scope':'Synthetic report protection check','access':'development_review',
            'split_file':str(split),'split_sha256':digest(split)}
        self.marker='PROTECTED_FIXTURE_SCORE'
        self.protected={'per_frame':[{'frame':'0000','role':'final_hidden','score':0.123,'marker':self.marker}]}

    def write(self,path,data):
        path.write_text(json.dumps(data));return path

    def test_nested_fingerprint_rejected_before_every_return(self):
        contexts=((None,{}),(dict(self.dataset,format='flight'),{}),
            (self.dataset,{'renderer':None}),(self.dataset,{'renderer':'RealTimePathTracing'}),
            (dict(self.dataset,root=str(self.empty)),{}),(self.dataset,{'num_frames':3}),
            (self.dataset,{'num_frames':2}))
        for dataset,extra in contexts:
            with self.subTest(dataset=dataset,extra=extra):
                data={'renderer':'rt','dataset_fingerprint':self.protected,**extra}
                with self.assertRaisesRegex(ValueError,'Invalid report provenance dataset_fingerprint') as caught:
                    dataset_binding(data,dataset,[self.root])
                self.assertNotIn(self.marker,str(caught.exception))

    def test_invalid_provenance_scalars_rejected(self):
        values={
            'dataset_fingerprint':(self.protected,[self.marker],123,True,'','g'*16,'a'*16+'\n'),
            'dataset_content_sha256':(self.protected,[self.marker],123,False,'','a'*63,'a'*64+'\n'),
            'dataset':(self.protected,[self.marker],123,False),
            'renderer':(self.protected,[self.marker],123,False),
            'num_frames':(self.protected,[self.marker],True,False,-1,1.5,'3')}
        for field,invalid in values.items():
            for value in invalid:
                with self.subTest(field=field,value=value):
                    with self.assertRaisesRegex(ValueError,'Invalid report provenance '+field):
                        dataset_binding({field:value},None,[self.root])

    def test_valid_unresolved_provenance_has_only_public_scalars(self):
        public_fields={'status','reason','recorded_fingerprint','observed_fingerprint',
            'content_sha256','population','producer_location_recorded'}
        data={'renderer':'rt','num_frames':3,'dataset_fingerprint':'a'*16,
            'dataset_content_sha256':None,'dataset':str(self.images),**self.protected}
        for dataset,extra in ((None,{}),(dict(self.dataset,format='flight'),{}),
                (self.dataset,{'renderer':None}),(dict(self.dataset,root=str(self.empty)),{}),
                (self.dataset,{}),(self.dataset,{'num_frames':2,'dataset_fingerprint':None})):
            with self.subTest(dataset=dataset,extra=extra):
                provenance,notes=dataset_binding(dict(data,**extra),dataset,[self.root])
                self.assertEqual(provenance['status'],'unresolved');self.assertTrue(notes)
                self.assertLessEqual(set(provenance),public_fields)
                self.assertTrue(all(value is None or type(value) in (str,int,bool) for value in provenance.values()))
                self.assertNotIn(self.marker,json.dumps(provenance))
                self.assertNotIn(str(self.images),json.dumps(provenance))

    def dashboard(self,data):
        report=self.write(self.root/'report.json',data)
        config={key:value for key,value in load_config().items() if not key.startswith('_')}
        config.update(data_roots=[str(self.root)],datasets=[self.dataset],registries=[],setup_sources={},
            metric_reports=[{'id':'report','label':'Synthetic report','dataset_id':'fixture',
                'path':str(report),'sha256':digest(report),'scope':'Permitted synthetic aggregate','access':'development_review'}])
        return Dashboard(self.write(self.root/'config.json',config))

    def test_nested_and_original_payloads_cannot_escape_service_or_api(self):
        for fingerprint,report_count in ((self.protected,0),('a'*16,1)):
            with self.subTest(fingerprint=fingerprint):
                data={'renderer':'rt','num_frames':3,'dataset_fingerprint':fingerprint,
                    'mIoU_core':0.5,'extra':self.protected,**self.protected}
                dashboard=self.dashboard(data)
                self.assertEqual(len(dashboard.state['reports']),report_count)
                if report_count:
                    self.assertEqual(dashboard.state['reports'][0]['data']['mIoU_core'],0.5)
                    self.assertEqual(dashboard.state['reports'][0]['binding_status'],'unresolved')
                    self.assertFalse(dashboard.state['errors'])
                else:
                    self.assertIn('Invalid report provenance dataset_fingerprint',dashboard.state['errors'][0])
                for value in (dashboard.summary(),dashboard.run('fixture'),dashboard.export('fixture')):
                    self.assertNotIn(self.marker,json.dumps(value))
                self.assertNotIn(self.marker.encode(),dashboard.export_bytes('fixture'))
                with self.assertRaises(PermissionError):dashboard.image('fixture:0000','rt')
                server=make_server(dashboard)
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    for route in ('/api/summary','/api/run?dataset=fixture','/api/export?dataset=fixture'):
                        connection=HTTPConnection('127.0.0.1',server.server_port)
                        try:
                            connection.request('GET',route);response=connection.getresponse()
                            self.assertEqual(response.status,200)
                            self.assertNotIn(self.marker.encode(),response.read())
                        finally:connection.close()
                finally:server.shutdown();server.server_close();thread.join()
