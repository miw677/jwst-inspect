"""Bind native per-frame maps while retaining legacy Factory overlays and protected access."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from dashboard.config import ROOT, digest, load_config
from dashboard.service import Dashboard


class NativeMaps(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        sys.path.insert(0,str(ROOT.parent/'autonomous/src/jwst_code'))
        from interface.group2.component_gt import FINE_TO_FAMILY, write_component_gt
        self.frames=[]
        for ordinal,step in enumerate((0,50)):
            folder=self.root/f'step_{step:08d}';folder.mkdir()
            pixels=np.full((24,32,4),255,dtype=np.uint8)
            write_component_gt(folder,pixels,{'(255, 255, 255, 255)':{'class':next(iter(FINE_TO_FAMILY))}},frame_id=ordinal+7,resolution=(32,24))
            self.write(folder/'frame.json',{'frame_id':ordinal+7,'control_step':step,'resolution':[32,24]})
            for arm in ('rt','pt'):Image.new('RGB',(32,24),(90,90,90)).save(folder/f'rgb_{arm}.png')
            self.frames.append(folder)
        self.dataset={'id':'native','label':'Synthetic native maps','format':'flight','root':str(self.root),'access':'development_review','scope':'Synthetic tests only'}
        self.pins()

    def write(self,path,data):
        path.write_text(json.dumps(data));return digest(path)

    def pins(self):
        self.dataset['gt_class_mapping_sha256_by_frame']={folder.name:digest(folder/'component_labels.json') for folder in self.frames}

    def dashboard(self):
        config={k:v for k,v in load_config().items() if not k.startswith('_')}
        config.update(data_roots=[str(self.root)],datasets=[self.dataset],metric_reports=[],registries=[],setup_sources={})
        path=self.root/'config.json';self.write(path,config)
        return Dashboard(path)

    def overlay(self,dashboard,folder):
        return dashboard.image('native:'+folder.name,'rt','gt')[0]

    def test_distinct_native_frames_each_bind_their_map(self):
        dashboard=self.dashboard()
        self.assertFalse(dashboard.state['errors'])
        self.assertEqual(len(set(self.dataset['gt_class_mapping_sha256_by_frame'].values())),2)
        for folder in self.frames:
            row=dashboard.items['native:'+folder.name]['public']
            self.assertIn('gt',row['allowed_overlays'])
            self.assertEqual(row['gt_class_mapping_sha256'],digest(folder/'component_labels.json'))
            self.assertEqual(Image.open(io.BytesIO(self.overlay(dashboard,folder))).size,(32,24))

    def test_legacy_scalar_pin_still_serves_its_matching_frame(self):
        pins=self.dataset.pop('gt_class_mapping_sha256_by_frame')
        self.dataset['gt_class_mapping_sha256']=pins[self.frames[0].name]
        self.assertTrue(self.overlay(self.dashboard(),self.frames[0]))

    def test_missing_frame_pin_withholds_overlay(self):
        self.dataset['gt_class_mapping_sha256_by_frame'].pop(self.frames[1].name)
        dashboard=self.dashboard()
        self.assertNotIn('gt',dashboard.items['native:'+self.frames[1].name]['public']['allowed_overlays'])
        self.assertTrue(self.overlay(dashboard,self.frames[0]))
        with self.assertRaisesRegex(ValueError,'matching pinned'):
            self.overlay(dashboard,self.frames[1])

    def test_conflicting_and_unknown_pins_rejected(self):
        self.dataset['gt_class_mapping_sha256']=digest(self.frames[0]/'component_labels.json')
        with self.assertRaisesRegex(ValueError,'Invalid dashboard configuration'):
            self.dashboard()
        self.dataset.pop('gt_class_mapping_sha256')
        self.dataset['gt_class_mapping_sha256_by_frame']['step_99999999']='a'*64
        self.assertIn('unknown capture',self.dashboard().state['errors'][0])

    def test_invalid_native_identity_dimensions_and_ids_rejected(self):
        path=self.frames[1]/'component_labels.json';original=json.loads(path.read_text())
        frame_path=self.frames[1]/'frame.json';frame=json.loads(frame_path.read_text())
        for mutation in ('frame','map-resolution','record-resolution','ids','step','missing-step','record-type'):
            with self.subTest(mutation=mutation):
                mapping=copy.deepcopy(original);record=copy.deepcopy(frame)
                if mutation=='frame':mapping['frame_id']=record['control_step']
                elif mutation=='map-resolution':mapping['resolution']=[16,12]
                elif mutation=='record-resolution':record['resolution']=[16,12]
                elif mutation=='ids':mapping['class_ids']['mirror']=42
                elif mutation=='step':record['control_step']=51
                elif mutation=='missing-step':record.pop('control_step')
                else:record=[]
                self.write(path,mapping);self.write(frame_path,record);self.pins()
                dashboard=self.dashboard()
                self.assertTrue(dashboard.state['errors']);self.assertFalse(dashboard.items)

    def test_unknown_or_missing_native_schema_never_uses_generic_classes(self):
        path=self.frames[0]/'component_labels.json';original=json.loads(path.read_text())
        for schema in ('unsupported',None):
            with self.subTest(schema=schema):
                mapping=copy.deepcopy(original);mapping['classes']={'1':{'name':'fixture'}}
                if schema is None:mapping.pop('schema')
                else:mapping['schema']=schema
                self.write(path,mapping);self.pins()
                self.assertIn('Unsupported native',self.dashboard().state['errors'][0])

    def test_changed_map_and_frame_are_checked_when_served(self):
        dashboard=self.dashboard();path=self.frames[0]/'component_labels.json'
        original=path.read_bytes();path.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError,'matching pinned'):
            self.overlay(dashboard,self.frames[0])
        path.write_bytes(original)
        frame_path=self.frames[0]/'frame.json';record=json.loads(frame_path.read_text());record['control_step']=50
        self.write(frame_path,record)
        with self.assertRaisesRegex(ValueError,'control-step identity'):
            self.overlay(dashboard,self.frames[0])

    def test_native_colorized_mask_cannot_bypass_schema_validation(self):
        Image.new('RGB',(32,24)).save(self.frames[0]/'component_ids.png')
        self.assertIn('integer component IDs',self.dashboard().state['errors'][0])

    def test_native_map_cannot_resolve_outside_dataset(self):
        outside=tempfile.TemporaryDirectory();self.addCleanup(outside.cleanup)
        path=self.frames[0]/'component_labels.json';target=Path(outside.name)/path.name
        target.write_bytes(path.read_bytes());path.unlink();path.symlink_to(target)
        self.assertIn('outside configured roots',self.dashboard().state['errors'][0])

    def test_protected_native_content_does_not_read_maps_or_pixels(self):
        split=self.root/'split.json';self.dataset['split_file']=str(split)
        self.dataset['split_sha256']=self.write(split,{folder.name:'final_hidden' for folder in self.frames})
        for folder in self.frames:(folder/'component_labels.json').unlink()
        with patch('dashboard.catalog.Image.open',side_effect=AssertionError('Protected image read')):
            dashboard=self.dashboard()
        self.assertFalse(dashboard.state['errors'])
        for folder in self.frames:
            row=dashboard.items['native:'+folder.name]['public']
            self.assertTrue(row['protected']);self.assertFalse(row['slots']);self.assertFalse(row['allowed_overlays'])
            with self.assertRaises(PermissionError):self.overlay(dashboard,folder)

    def test_legacy_factory_integer_and_colorized_maps(self):
        self.dataset.update(format='factory')
        self.dataset.pop('gt_class_mapping_sha256_by_frame')
        for arm in ('rt','pt'):Image.new('RGB',(32,24),(90,90,90)).save(self.root/f'rgb_{arm}_0000.png')
        path=self.root/'segmentation_classes_0000.json'
        Image.new('L',(32,24),1).save(self.root/'semantic_segmentation_0000.png')
        self.dataset['gt_class_mapping_sha256']=self.write(path,{'classes':{'1':{'name':'fixture'}}})
        self.assertTrue(self.dashboard().image('native:0000','rt','gt')[0])
        self.dataset.pop('gt_class_mapping_sha256')
        Image.new('RGBA',(32,24),(255,0,0,255)).save(self.root/'semantic_segmentation_0000.png')
        self.write(path,{'colorized':True,'classes':{'(255, 0, 0, 255)':{'contract_id':1}}})
        self.assertTrue(self.dashboard().image('native:0000','rt','gt')[0])
        self.dataset['gt_class_mapping_sha256_by_frame']={}
        dashboard=self.dashboard();self.assertFalse(dashboard.items['native:0000']['public']['allowed_overlays'])
        with self.assertRaisesRegex(ValueError,'matching pinned'):dashboard.image('native:0000','rt','gt')

    def test_factory_unknown_explicit_schema_rejected(self):
        self.dataset.update(format='factory');self.dataset.pop('gt_class_mapping_sha256_by_frame')
        for arm in ('rt','pt'):Image.new('RGB',(32,24)).save(self.root/f'rgb_{arm}_0000.png')
        Image.new('L',(32,24),1).save(self.root/'semantic_segmentation_0000.png')
        self.dataset['gt_class_mapping_sha256']=self.write(self.root/'segmentation_classes_0000.json',{'schema':'unsupported','classes':{'1':{}}})
        self.assertIn('Unsupported class-map schema',self.dashboard().state['errors'][0])
