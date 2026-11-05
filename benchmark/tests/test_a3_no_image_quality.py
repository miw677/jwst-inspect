"""A3 capture orchestration must not invoke the separate image-quality checker."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rgb_trial',ROOT/'src/experiments/rgb_capture_study.py')
trial=importlib.util.module_from_spec(spec);spec.loader.exec_module(trial)

class A3QualityScopeTests(unittest.TestCase):
    def test_quality_checker_is_not_called_when_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bundle=root/'fresh30/bundle';bundle.mkdir(parents=True)
            run=root/'fresh30/outputs/experiments/test/runs/run_test'
            dataset=run/'dataset';dataset.mkdir(parents=True)
            (run/'launch_result.json').write_text(json.dumps({'status':'pass'}))
            for mode in ('rt','pt'):
                (dataset/f'rgb_{mode}_0000_capture_settings.json').write_text(json.dumps({'settings_retained':True}))
            (root/'fresh30/request.json').write_text(json.dumps({'options':{'enabled':True},'parameters':{'frames':1,'resolution':'2464x2056','poll_seconds':1},'check_image_quality':False}))
            with patch.object(trial.subprocess,'check_output',return_value='123'), patch.object(trial,'wait_job',return_value='123|COMPLETED|0:0|00:00:01'), patch.object(trial.subprocess,'run') as command:
                result=trial.run_trial(ROOT.parent,root,'fresh30',{'enabled':True},{'frames':1,'resolution':'2464x2056','poll_seconds':1},check_image_quality=False)
            command.assert_not_called()
            self.assertFalse(result['quality_checked'])
            self.assertEqual(result['quality_status'],'not_run_out_of_scope')
            self.assertFalse((root/'fresh30/quality.json').exists())

    def test_cached_quality_scope_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);attempt=root/'fresh30';attempt.mkdir()
            (attempt/'result.json').write_text(json.dumps({'options':{},'parameters':{},'run':'existing','quality_checked':False}))
            with self.assertRaisesRegex(ValueError,'quality-assessment scope'):
                trial.run_trial(ROOT.parent,root,'fresh30',{}, {},check_image_quality=True)

    def test_reattach_cannot_change_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);attempt=root/'fresh30';attempt.mkdir()
            receipt={'options':{},'parameters':{'frames':30},'check_image_quality':False}
            source=json.dumps(receipt)
            (attempt/'request.json').write_text(source)
            (attempt/'job.json').write_text('{"job_id":"123"}')
            with self.assertRaisesRegex(ValueError,'request differs'):
                trial.run_trial(ROOT.parent,root,'fresh30',{}, {'frames':31},check_image_quality=False)
            self.assertEqual((attempt/'request.json').read_text(),source)
            self.assertFalse((attempt/'capture_options.json').exists())

    def test_prepared_bundle_requires_original_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'fresh30/bundle').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'original request receipt'):
                trial.run_trial(ROOT.parent,root,'fresh30',{}, {},check_image_quality=False)

    def test_reattach_requires_original_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);attempt=root/'fresh30';attempt.mkdir()
            (attempt/'job.json').write_text('{"job_id":"123"}')
            with self.assertRaisesRegex(ValueError,'original request receipt'):
                trial.run_trial(ROOT.parent,root,'fresh30',{}, {},check_image_quality=False)

if __name__=='__main__':unittest.main()
