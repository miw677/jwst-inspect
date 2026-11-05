"""Follow-up review: native valid controls plus damaged-record reproductions."""
import ast,hashlib,json,os,shutil,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from dashboard.config import ROOT,digest,load_config
from dashboard.flight_validation import population
from dashboard.service import Dashboard
from dashboard.catalog import load_catalog
from dashboard.results import load_reports

class Followup(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def write(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data));return digest(path)
    def flight(self):
        out=self.root/'flight';parent=out/'group2/optionB/auto_capture/run/episode_1/step_00000000';parent.mkdir(parents=True)
        frame={'frame_id':0,'control_step':0,'resolution':[32,24],'freeze_check':'passed','semantic_gt_verified':True}
        for name in ('rgb_rt.png','rgb_pt.png','semantic_segmentation.png','component_ids.png'):
            Image.new('RGB',(32,24)).save(parent/name)
        for name in ('class_mapping.json','component_labels.json'):self.write(parent/name,{})
        packet=out/'packet';(packet/'raster').mkdir(parents=True)
        for name in ('rgb_rt.png','rgb_pt.png'):shutil.copy2(parent/name,packet/name)
        pair={'frame_id':0,'pair':{renderer:{'path':str(packet/name),'sha256':digest(packet/name)} for renderer,name in (('realtime','rgb_rt.png'),('pathtraced','rgb_pt.png'))}}
        self.write(packet/'request.json',{'frame_id':0,'resolution':[32,24]});self.write(packet/'paired_capture.json',pair)
        buffers={}
        for name in ('HdrColor','distance_to_camera','normals','instance_id','semantic_id'):
            array=np.zeros((24,32,4) if name=='HdrColor' else (24,32),dtype='float32' if name in ('HdrColor','distance_to_camera','normals') else 'int32')
            path=packet/'raster'/f'frame_0000__{name}.npy';np.save(path,array)
            buffers[name]={'path':path.name,'shape':list(array.shape),'dtype':str(array.dtype)}
        report={'schema':'nvdiffrast_capture_v1','width':32,'height':24,'captures':[{'buffers':buffers}]}
        report_sha=self.write(packet/'raster/capture.json',report)
        result={'report_sha256':report_sha,'output_sha256':{k:digest(packet/'raster'/v['path']) for k,v in buffers.items()}}
        self.write(packet/'raster/result.json',result)
        receipt={'frame_id':0,'capture_mode':'held','owner_freeze_check':'passed','request_sha256':digest(packet/'request.json'),'paired_capture_sha256':digest(packet/'paired_capture.json'),'raster_result_sha256':digest(packet/'raster/result.json')}
        for i,k in enumerate(('freeze_started_ns','raster_requested_ns','raster_started_ns','raster_finished_ns','freeze_checked_ns','sealed_ns')):receipt[k]=i+1
        self.write(packet/'triplet_complete.json',receipt)
        frame['raster']={'backend':'nvdiffrast','packet':str(packet),'completion':str(packet/'triplet_complete.json'),'hdr':str(packet/'raster/frame_0000__HdrColor.npy')}
        self.write(parent/'frame.json',frame)
        prepared={'requested_captures':1,'controls':{'resolution':[32,24],'renderers':['rt','pt','raster']}}
        return out,parent,packet,prepared
    def test_required_buffers_and_sealed_published_rgb(self):
        out,parent,packet,prepared=self.flight()
        self.assertTrue(population(out,prepared)['complete'])
        targets=[packet/'raster/frame_0000__semantic_id.npy',packet/'rgb_rt.png',parent/'rgb_rt.png']
        for target in targets:
            original=target.read_bytes()
            if target.suffix=='.npy':target.unlink()
            else:Image.new('RGB',(32,24),'red').save(target)
            result=population(out,prepared);self.assertFalse(result['complete']);self.assertTrue(result['errors'])
            target.write_bytes(original)
        self.assertTrue(population(out,prepared)['complete'])
    def test_cli_packet_validation_detects_buffer_and_published_damage(self):
        from generation.factory.raster_integrity import validate_packet
        out,parent,packet,prepared=self.flight()
        published={'realtime':parent/'rgb_rt.png','pathtraced':parent/'rgb_pt.png'}
        validate_packet(packet,[32,24],0,published)
        for target in (packet/'raster/frame_0000__semantic_id.npy',parent/'rgb_pt.png'):
            original=target.read_bytes();target.write_bytes(b'damaged')
            with self.assertRaises(ValueError):validate_packet(packet,[32,24],0,published)
            target.write_bytes(original)
        validate_packet(packet,[32,24],0,published)
    def test_non_object_frame_is_reported(self):
        out,parent,packet,prepared=self.flight();self.write(parent/'frame.json',[])
        result=population(out,prepared);self.assertEqual(result['valid'],0);self.assertIn('JSON object',result['errors'][0])
    def config(self,dataset):
        c={k:v for k,v in load_config().items() if not k.startswith('_')}
        c.update(data_roots=[str(self.root)],datasets=[dataset],metric_reports=[],registries=[],setup_sources={});return c
    def test_native_flight_gt_writer_overlay(self):
        sys.path.insert(0,str(ROOT.parent/'autonomous/src/jwst_code'))
        from interface.group2.component_gt import write_component_gt
        root=self.root/'native';frame=root/'step_00000000';frame.mkdir(parents=True)
        pixels=np.zeros((24,32,4),dtype=np.uint8);pixels[:,:,3]=255
        write_component_gt(frame,pixels,{'(0, 0, 0, 255)':{'class':'BACKGROUND'}},frame_id=0,resolution=[32,24])
        self.write(frame/'frame.json',{'frame_id':0,'control_step':0,'resolution':[32,24]})
        for name in ('rgb_rt.png','rgb_pt.png'):Image.new('RGB',(32,24)).save(frame/name)
        d={'id':'native','label':'Native','format':'flight','root':str(root),'access':'development_review','scope':'test','gt_class_mapping_sha256':digest(frame/'component_labels.json')}
        config=self.root/'config.json';self.write(config,self.config(d));dashboard=Dashboard(config)
        self.assertIn('gt',dashboard.items['native:step_00000000']['public']['allowed_overlays'])
        self.assertTrue(dashboard.image('native:step_00000000','rt','gt')[0].startswith(b'\x89PNG'))
        mapping=json.loads((frame/'component_labels.json').read_text());mapping['frame_id']=2
        self.write(frame/'component_labels.json',mapping);d['gt_class_mapping_sha256']=digest(frame/'component_labels.json')
        self.write(config,self.config(d));self.assertTrue(Dashboard(config).state['errors'])
    def factory(self,name):
        root=self.root/name;root.mkdir()
        for prefix in ('rgb_rt_','rgb_pt_','semantic_segmentation_'):Image.new('RGB',(32,24)).save(root/(prefix+'0000.png'))
        self.write(root/'segmentation_classes_0000.json',{})
        return {'id':'factory','label':'Factory','format':'factory','root':str(root),'access':'development_review','scope':'test'}
    def test_raw_raster_size_valid_and_invalid(self):
        d=self.factory('dataset');raw=self.root/'raw';raw.mkdir();array=raw/'frame_0000__HdrColor.npy'
        index=raw/'index.csv';index.write_text('frame_index,archive_member_prefix\n0,frame_0000__\n')
        contract=raw/'display.json';self.write(contract,{'gain':1})
        pairing=raw/'pairing.json';self.write(pairing,{'status':'matched','selected_root':d['root'],'raster_root':str(raw),'index_sha256':digest(index),'frame_ids':[0]})
        d['raster_source']={'root':str(raw)}
        for key,path in (('index',index),('display_contract',contract),('pairing_receipt',pairing)):
            d['raster_source'][key]=str(path);d['raster_source'][key+'_sha256']=digest(path)
        np.save(array,np.zeros((24,32,4),dtype=np.float32));self.assertFalse(load_catalog(self.config(d),{})[2])
        np.save(array,np.zeros((12,16,4),dtype=np.float32));self.assertTrue(load_catalog(self.config(d),{})[2])
    def test_producer_dataset_fingerprint_and_content_identity(self):
        a=self.factory('a');b=self.factory('b')
        Image.fromarray(np.random.default_rng(50).integers(0,255,(24,32,3),dtype=np.uint8)).save(Path(b['root'])/'rgb_rt_0000.png')
        source=ast.parse((ROOT/'src/perception/perception_baseline.py').read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='dataset_fingerprint')
        env={'hashlib':hashlib,'os':os};exec(compile(ast.Module(body=[fn],type_ignores=[]),'producer','exec'),env)
        files=[Path(a['root'])/name for name in ('rgb_rt_0000.png','semantic_segmentation_0000.png','segmentation_classes_0000.json')]
        fp=env['dataset_fingerprint']([(*map(str,files),'train')])
        data={'dataset':a['root'],'dataset_fingerprint':fp,'renderer':'rt','num_frames':1,'mIoU_core':.5}
        fields=('model_sha256','configuration_sha256','split_sha256','class_mapping_sha256','scoring_population_sha256')
        for key in fields:
            data[key]='a'*64
            a['gt_class_mapping_sha256' if key=='class_mapping_sha256' else key]='a'*64
            b['gt_class_mapping_sha256' if key=='class_mapping_sha256' else key]='a'*64
        report=self.root/'report.json';sha=self.write(report,data)
        c=self.config(a);c['metric_reports']=[{'id':'r','label':'r','access':'development_review','scope':'aggregate','dataset_id':'factory','path':str(report),'sha256':sha}]
        c['metric_reports'][0].update({key:'a'*64 for key in fields})
        rows,errors=load_reports(c);self.assertFalse(errors);self.assertEqual(rows[0]['dataset_provenance']['observed_fingerprint'],fp)
        self.assertEqual(rows[0]['binding_status'],'unresolved')
        self.assertNotIn(a['root'],json.dumps(rows))
        strong=hashlib.sha256()
        for path in files:strong.update(f'{path.name}:{digest(path)}|'.encode())
        data['dataset_content_sha256']=strong.hexdigest();c['metric_reports'][0]['sha256']=self.write(report,data)
        self.assertEqual(load_reports(c)[0][0]['binding_status'],'verified')
        c['datasets']=[b];self.assertTrue(load_reports(c)[1])
