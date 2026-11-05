"""CPU regression coverage; does not claim renderer replay equivalence."""
import ast
import copy
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import jsonschema

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/generation'))
from factory.checkpoints import PATTERNS, mark_complete, complete_frame, verify_resume, digest
from factory.experiment import ExperimentManager

class CheckpointTests(unittest.TestCase):
    def test_incomplete_and_corrupt_frames_are_not_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for pattern in PATTERNS:
                path = root / pattern.format(0)
                path.write_text('{}' if path.suffix == '.json' else 'nonempty-test-bytes')
            self.assertFalse(complete_frame(root, 0))
            mark_complete(root, 0)
            self.assertTrue(complete_frame(root, 0))
            (root / 'rgb_pt_0000.png').write_text('changed')
            self.assertFalse(complete_frame(root, 0))
            (root / 'rgb_pt_0000.png').unlink()
            with self.assertRaises(FileNotFoundError): mark_complete(root, 0)

    def test_resume_identity_and_seed_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'run_test'; run.mkdir()
            saved = dict(experiment_id='e', config_sha256='c', scene_sha256='s', created_utc='now')
            (run / 'run_manifest.json').write_text(json.dumps(saved))
            cfg = {'randomization': {'seed':50, 'frame_indexed_reseed':True}, 'renderer':{'mode':'counterfactual'}}
            self.assertEqual(verify_resume(run,'e','c','s',cfg),saved)
            with self.assertRaises(ValueError): verify_resume(run,'e','changed','s',cfg)
            cfg['randomization']['frame_indexed_reseed']=False
            with self.assertRaises(ValueError): verify_resume(run,'e','c','s',cfg)

    def test_actual_manager_reuses_run_and_preserves_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); scene=root/'scene.usda';scene.write_text('#usda 1.0')
            data={'project':{'root':temp},'scene':{'usd':str(scene)},'output':{'root':str(root/'out')},
                  'randomization':{'seed':50,'frame_indexed_reseed':True},'renderer':{'mode':'counterfactual'}}
            def manager():
                cfg=copy.deepcopy(data)
                return ExperimentManager(SimpleNamespace(data=cfg,get=cfg.get))
            first=manager();first.create_run();first.save_run_manifest()
            before=(first.run_dir/'run_manifest.json').read_bytes()
            with patch.dict('os.environ',{'FACTORY_RESUME_RUN_ID':first.run_id}):
                second=manager();second.create_run();second.save_run_manifest()
            self.assertEqual(first.run_dir,second.run_dir)
            self.assertEqual(before,(second.run_dir/'run_manifest.json').read_bytes())
            with patch.dict('os.environ',{'FACTORY_RESUME_RUN_ID':'../escape'}):
                with self.assertRaises(ValueError): manager().create_run()

    def test_frame_streams_independent_of_prior_calls(self):
        # Execute the real randomization manager with Isaac-only managers stubbed.
        tree=ast.parse((ROOT/'src/generation/factory/randomization.py').read_text())
        tree.body=[node for node in tree.body if not isinstance(node,(ast.Import,ast.ImportFrom))]
        ns={'random':random};exec(compile(tree,'randomization.py','exec'),ns)
        cls=ns['RandomizationManager']
        cfg={'randomization':{'seed':50,'frame_indexed_reseed':True}}
        def sample(manager, frame):
            manager.randomize(None,{},frame_index=frame)
            return ([manager.material_rng.random(),manager.light_rng.random(),manager.camera_rng.random(),random.random()],copy.deepcopy(manager.get_record()))
        uninterrupted=cls(SimpleNamespace(get=cfg.get))
        for i in range(7): expected=sample(uninterrupted,i)
        resumed=cls(SimpleNamespace(get=cfg.get))
        self.assertEqual(expected,sample(resumed,6))
        self.assertNotEqual(expected,sample(resumed,7))

class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.schema=json.loads((ROOT/'interface/synthetic_schema_v2.json').read_text())
        jsonschema.Draft7Validator.check_schema(self.schema)
    def validator(self,name):
        selected=dict(self.schema,**{'$ref':'#/definitions/'+name});selected.pop('oneOf')
        return jsonschema.Draft7Validator(selected)
    def test_component_ids_are_not_coarse_families(self):
        valid=json.loads((ROOT/'interface/fixtures/schema_v2/segmentation_valid.json').read_text())
        check=self.validator('SegmentationClasses');check.validate(valid)
        invalid=json.loads((ROOT/'interface/fixtures/schema_v2/segmentation_invalid_id.json').read_text())
        with self.assertRaises(jsonschema.ValidationError):check.validate(invalid)
        invalid['classes']['(1,2,3,255)']['class']='optical_telescope'
        with self.assertRaises(jsonschema.ValidationError):check.validate(invalid)
    def test_pair_must_claim_matching_state(self):
        pair={'frame_id':0,'counterfactual':True,'camera':'/Camera','resolution':[1024,1024],
              'realtime':{'renderer':'RT','rgb':'rt.png'},'pathtraced':{'renderer':'PT','samples_per_pixel':128,'rgb':'pt.png'},
              'controls':{'same_randomized_state':True,'same_camera':True,'renderer_only_difference':True}}
        check=self.validator('CounterfactualPair');check.validate(pair)
        pair['controls']['same_randomized_state']=False
        with self.assertRaises(jsonschema.ValidationError):check.validate(pair)


def load_validator():
    spec=importlib.util.spec_from_file_location('schema_checker', ROOT/'src/validation/validate_schema_v2.py')
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    return validator


def build_fixture(temp):
    """A minimal dataset that validates clean, returned so a test can spoil one field."""
    if True:
            run=Path(temp);ds=run/'dataset';ds.mkdir()
            contract=run/'contract.json';contract.write_text(json.dumps({'schema_version':'semantic_labels_v1','background_id':0,'classes':{'secondary_mirror':{'id':2,'group2_mask':'mirror'}}}))
            material=run/'material_library.json'
            material.write_text(json.dumps({'schema':'material_library_v1','materials':[{'material':'gold_mirror','path':'/Looks/gold','applies_to_class':'primary_mirror_segment'}]}))
            inventory={'/World/Mesh':{'class':'secondary_mirror','renderer_labels':['secondary_mirror'],'bindings':{'/World/Mesh|full':'/Looks/gold'},'subset_indices':{},'subset_family_type':''}}
            for name in ['ingestion_live.json','ingestion_source.json']:(run/name).write_text(json.dumps(inventory))
            scene=run/'scene.usda';scene.write_text('#usda 1.0')
            dc=dict(scene_version='jwst_inspect_scene_v1_1',semantic_version='semantic_labels_v1',
                    scene_sha256=digest(scene),semantic_sha256=digest(contract),source_scene=str(scene),semantic_contract=str(contract),seed_strategy='frame_indexed_v1')
            dc.update(material_library=str(material),material_version='material_library_v1',material_sha256=digest(material))
            cfg={'dataset_contract':dc,'dataset':{'frames':1},'randomization':{'seed':50},'camera':{'resolution':{'width':32,'height':32}}}
            pair={'frame_id':0,'counterfactual':True,'camera':'/Camera','resolution':[32,32],
                  'realtime':{'renderer':'RT','rgb':str(ds/'rgb_rt_0000.png')},
                  'pathtraced':{'renderer':'PT','samples_per_pixel':128,'rgb':str(ds/'rgb_pt_0000.png')},
                  'controls':{'same_randomized_state':True,'same_camera':True,'renderer_only_difference':True}}
            frame={'materials':{},'lights':{},'cameras':{'/Camera':{'camera_path':'/Camera','position':[1,2,3],'look_at':[0,0,0]}},
                   'experiment':{'experiment_id':'exp','run_id':'run','seed':50,'renderer_mode':'counterfactual','camera_path':'/Camera',
                                 'counterfactual':{'realtime':{'renderer':'RT'},'pathtraced':{'renderer':'PT','samples_per_pixel':128}}},
                   'frame_id':0,'schema_version':'synthetic_schema_v2','dataset_contract':dc,
                   'frame_indexed_reseed':{'strategy':'frame_indexed_v1','frame_index':0,'frame_seed_base':50}}
            frame['material_bindings']={'path':'../ingestion_live.json','sha256':digest(run/'ingestion_live.json'),'scope':'authored_materials_preserved_no_material_randomization'}
            manifest={'experiment_id':'exp','run_id':'run','seed':50,'created_utc':'2026-09-20T00:00:00Z','dataset_directory':str(ds),'config_sha256':'a'*64,'scene_sha256':digest(scene)}
            sidecar={'colorized':True,'classes':{'(1,2,3,255)':{'class':'secondary_mirror','contract_id':2,'group2_mask':'mirror'}}}
            for path,value in [(run/'run_manifest.json',manifest),(ds/'frame_0000.json',frame),(ds/'counterfactual_pair_0000.json',pair),(ds/'segmentation_classes_0000.json',sidecar)]:path.write_text(json.dumps(value))
            return dict(run=run,ds=ds,cfg=cfg,frame=frame,sidecar=sidecar)


class DatasetValidationTests(unittest.TestCase):
    def test_real_validator_accepts_fixture_and_rejects_bad_frame_identity(self):
        validator=load_validator()
        with tempfile.TemporaryDirectory() as temp:
            f=build_fixture(temp);ds,cfg,frame=f['ds'],f['cfg'],f['frame']
            self.assertEqual(validator.validate(ds,cfg)['status'],'pass')
            frame['frame_id']=1;(ds/'frame_0000.json').write_text(json.dumps(frame))
            report=validator.validate(ds,cfg)
            self.assertEqual(report['status'],'fail')
            self.assertIn('0: frame identity/contract mismatch',report['failures'])


class ContractDriftTests(unittest.TestCase):
    """The sidecar is checked twice, and the two checks cover different things.

    The JSON Schema enumerates every class as a const class/id/mask triple, so a
    misspelled or wrongly-numbered label is already rejected there. What the schema
    cannot see is the *contract file*: a class the schema permits may be missing from
    semantic_labels_v1.json, or declared there with a different id. That is drift between
    two documents that must agree, and it is what the Python check is for.
    """

    def test_misspelled_class_is_rejected_by_the_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            f=build_fixture(temp)
            f['sidecar']['classes']['(1,2,3,255)']['class']='secondary_mirrorr'
            (f['ds']/'segmentation_classes_0000.json').write_text(json.dumps(f['sidecar']))
            report=load_validator().validate(f['ds'],f['cfg'])
            self.assertEqual(report['status'],'fail')

    def test_class_the_schema_allows_but_the_contract_omits_is_reported(self):
        """Schema-valid, contract-absent: the case the schema alone cannot catch."""
        with tempfile.TemporaryDirectory() as temp:
            f=build_fixture(temp)
            f['sidecar']['classes']['(1,2,3,255)']={'class':'thermal_blanket','contract_id':10,
                                                    'group2_mask':'mli'}
            (f['ds']/'segmentation_classes_0000.json').write_text(json.dumps(f['sidecar']))
            report=load_validator().validate(f['ds'],f['cfg'])
            self.assertEqual(report['status'],'fail')
            self.assertIn('0: class not in semantic contract: thermal_blanket',report['failures'])

    def test_contract_declaring_a_different_id_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            f=build_fixture(temp)
            contract=Path(json.loads((f['ds']/'frame_0000.json').read_text())
                          ['dataset_contract']['semantic_contract'])
            labels=json.loads(contract.read_text())
            labels['classes']['secondary_mirror']['id']=7
            contract.write_text(json.dumps(labels))
            report=load_validator().validate(f['ds'],f['cfg'])
            self.assertEqual(report['status'],'fail')
            self.assertTrue(any('contract hash mismatch' in x or 'component ID/family mismatch' in x
                                for x in report['failures']),report['failures'])

    def test_background_tokens_are_not_treated_as_undeclared(self):
        for token,cid in (('BACKGROUND',0),('UNLABELLED',None)):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as temp:
                f=build_fixture(temp)
                f['sidecar']['classes']['(1,2,3,255)']={'class':token,'contract_id':cid,
                                                        'group2_mask':None}
                (f['ds']/'segmentation_classes_0000.json').write_text(json.dumps(f['sidecar']))
                report=load_validator().validate(f['ds'],f['cfg'])
                self.assertEqual(report['status'],'pass',report['failures'])


class CheckpointRobustnessTests(unittest.TestCase):
    def test_artifacts_as_a_list_returns_false_rather_than_raising(self):
        """A list of the right names passes the set comparison, then hits .items()."""
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for pattern in PATTERNS:
                path=root/pattern.format(0)
                path.write_text('{}' if path.suffix=='.json' else 'nonempty-test-bytes')
            mark_complete(root,0)
            record=json.loads((root/'checkpoint_0000.json').read_text())
            record['artifacts']=sorted(record['artifacts'])
            (root/'checkpoint_0000.json').write_text(json.dumps(record))
            self.assertFalse(complete_frame(root,0))

if __name__=='__main__':unittest.main()
