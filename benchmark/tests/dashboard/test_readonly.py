"""Exercise the real read-only service and retained development artifacts."""
import copy
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from dashboard.app import make_server
from dashboard.config import ROOT, contained, digest, load_config
from dashboard.service import Dashboard

class ConfigurationTests(unittest.TestCase):
    def test_empty_default_is_usable(self):
        dashboard = Dashboard()
        self.assertEqual(dashboard.state['mode'], 'read_only')
        self.assertFalse(dashboard.state['errors'])
        self.assertFalse(dashboard.items)
        self.assertTrue(any(r['verified'] for r in dashboard.state['references']))

    def test_overlay_cannot_enable_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'local.json'
            path.write_text('{"mode":"execute"}')
            with self.assertRaisesRegex(ValueError, 'data only'):
                load_config(overlay=path)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'escape').symlink_to(ROOT)
            with self.assertRaisesRegex(ValueError, 'outside configured roots'):
                contained(root / 'escape/configs/split_registry.json', [root])

    def test_only_loopback_is_supported(self):
        with self.assertRaisesRegex(ValueError, '127.0.0.1'):
            make_server(Dashboard(), host='0.0.0.0')

@unittest.skipUnless(os.environ.get('G2_DASHBOARD_REVIEW'), 'Set G2_DASHBOARD_REVIEW to a permitted real-data overlay')
class RetainedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overlay = Path(os.environ['G2_DASHBOARD_REVIEW'])
        cls.dashboard = Dashboard(overlay=cls.overlay)
        cls.server = make_server(cls.dashboard)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def request(self, path, host=None, method='GET'):
        port = self.server.server_port
        conn = HTTPConnection('127.0.0.1', port)
        conn.request(method, path, headers={'Host': host or f'127.0.0.1:{port}'})
        response = conn.getresponse(); content = response.read(); status = response.status
        conn.close()
        return status, content

    def test_real_inventory_and_registry_validation(self):
        state = self.dashboard.summary()
        self.assertFalse(state['errors'])
        self.assertTrue(state['families'])
        self.assertTrue(any(i['public']['slots'] for i in self.dashboard.items.values()))
        from jsonschema import Draft202012Validator
        Draft202012Validator(json.loads((ROOT / 'interface/dashboard_index_v1.schema.json').read_text())).validate(state)

    def test_real_png_is_served_unchanged(self):
        item = next(i for i in self.dashboard.items.values() if 'rt' in i['assets'])
        expected = item['assets']['rt'].read_bytes()
        actual, sha = self.dashboard.image(item['public']['id'], 'rt')
        self.assertEqual(actual, expected)
        self.assertEqual(sha, hashlib.sha256(expected).hexdigest())
        self.assertTrue(actual.startswith(b'\x89PNG'))

    def test_real_colorized_gt_overlay(self):
        item = next(i for i in self.dashboard.items.values() if 'gt' in i['assets'])
        content, sha = self.dashboard.image(item['public']['id'], 'rt', 'gt')
        from PIL import Image
        import io
        with Image.open(io.BytesIO(content)) as overlay:
            with Image.open(item['assets']['rt']) as source:
                self.assertEqual(overlay.size, source.size)
        self.assertEqual(len(sha), 64)
        self.assertNotEqual(content, item['assets']['rt'].read_bytes())

    def test_v2_raster_counterpart_display(self):
        candidates = [i for i in self.dashboard.items.values() if i.get('raster_source') and 'raster' in i['assets']]
        if not candidates:
            self.skipTest('Review overlay does not attach PR223 raw Raster')
        item = candidates[0]
        before = digest(item['assets']['raster'])
        content, sha = self.dashboard.image(item['public']['id'], 'raster')
        from PIL import Image
        import io
        with Image.open(io.BytesIO(content)) as raster:
            with Image.open(item['assets']['rt']) as rt:
                self.assertEqual(raster.size, rt.size)
        self.assertEqual(before, digest(item['assets']['raster']))
        self.assertTrue(item['public']['raster_display']['index_sha256'])
        self.assertEqual(len(sha), 64)

    def test_protected_legacy_frames_have_no_pixels(self):
        item = next(i for i in self.dashboard.items.values() if i['public']['protected'])
        self.assertFalse(item['assets'])
        self.assertFalse(item['public']['slots'])
        from urllib.parse import urlencode
        status, _ = self.request('/api/image?' + urlencode({'id': item['public']['id'], 'slot': 'rt'}))
        self.assertEqual(status, 403)
        for row in self.dashboard.export()['frames']:
            if row['protected']:
                self.assertFalse(row['slots'])

    def test_unknown_split_membership_is_preserved_withheld(self):
        unknown = [i for i in self.dashboard.items.values() if 'missing from selected split' in i['public']['access_reason']]
        self.assertTrue(unknown)
        self.assertTrue(all(i['public']['protected'] and not i['assets'] for i in unknown))

    def test_reports_and_splits_belong_to_selected_run(self):
        for dataset in self.dashboard.state['datasets']:
            context = self.dashboard.run(dataset['id'])
            self.assertEqual(context['dataset']['id'], dataset['id'])
            self.assertEqual(sum(context['split_counts'].values()), context['total'])
            for report in context['reports']:
                self.assertEqual(report['dataset_id'], dataset['id'])
        reports = [r for r in self.dashboard.state['reports'] if r.get('dataset_id')]
        self.assertTrue(reports)
        linked = reports[0]['dataset_id']
        other = next(d['id'] for d in self.dashboard.state['datasets'] if d['id'] != linked)
        self.assertFalse(self.dashboard.run(other)['reports'])

    def test_selected_run_export_excludes_other_runs(self):
        dataset = self.dashboard.state['datasets'][0]['id']
        export = self.dashboard.export(dataset)
        self.assertEqual(export['run']['dataset']['id'], dataset)
        self.assertTrue(all(row['dataset'] == dataset for row in export['frames']))
        self.assertTrue(all(report.get('dataset_id') == dataset for report in export['run']['reports']))
        self.assertNotIn('datasets', export)
        self.assertEqual(self.request('/api/run?dataset=does-not-exist')[0], 400)

    def test_generation_workspace_does_not_add_execution(self):
        self.assertEqual(self.dashboard.state['generation_workspace']['status'], 'capture_and_export')
        self.assertEqual(self.request('/api/generate', method='POST')[0], 405)
        policies = self.dashboard.state['generation_workspace']['policies']
        self.assertTrue(policies)
        self.assertTrue(all(policy['id'] and policy['label'] for policy in policies))

    def test_guided_choices_are_bound_to_recorded_sources(self):
        setup = self.dashboard.state['setup']
        self.assertTrue(setup['locked_scene']['verified'])
        self.assertFalse(setup['locked_scene']['editable'])
        self.assertFalse(setup['errors'])
        self.assertTrue(setup['flights'])
        reference = next(f for f in setup['flights'] if f['id'] == setup['defaults']['reference_flight'])
        self.assertEqual(setup['defaults']['seed'], reference['seed'])
        self.assertEqual(setup['defaults']['capture_interval_steps'], reference['capture_interval_steps'])
        self.assertIn(reference['capture_interval_steps'], setup['capture_intervals'])
        for flight in setup['flights']:
            self.assertEqual(digest(flight['manifest']), flight['manifest_sha256'])
            self.assertTrue(Path(flight['telemetry']).is_file())

    def test_internal_scope_is_not_app_data(self):
        self.assertNotIn('deferred_scope', self.dashboard.summary())
        html = (ROOT / 'src/dashboard/views/index.html').read_text()
        self.assertNotIn('Deferred D2 / D5', html)
        self.assertNotIn('id="deferred"', html)

    def test_model_setup_reuses_pinned_recorded_profiles(self):
        setup = self.dashboard.state['setup']
        self.assertTrue(setup['models'])
        self.assertTrue(setup['recipes'])
        self.assertEqual(self.dashboard.state['model_workspace']['status'], 'design_in_progress')
        for model in setup['models']:
            self.assertEqual(len(model['checkpoint_sha256']), 64)
            self.assertEqual(len(model['class_mapping_sha256']), 64)
        self.assertEqual(self.request('/api/train', method='POST')[0], 405)

    def test_original_metrics_are_unchanged(self):
        for report in self.dashboard.state['reports']:
            from dashboard.results import aggregate
            self.assertEqual(report['data'], aggregate(json.loads(Path(report['source']).read_text())))
            self.assertEqual(report['sha256'], digest(report['source']))
            self.assertIn('not a score', report['warning'])

    def test_http_refusals_and_export(self):
        self.assertEqual(self.request('/api/summary', host='untrusted.invalid')[0], 403)
        self.assertEqual(self.request('/api/frames?offset=-1')[0], 400)
        self.assertEqual(self.request('/api/frames?limit=0')[0], 400)
        self.assertEqual(self.request('/../../etc/passwd')[0], 404)
        self.assertEqual(self.request('/api/summary', method='POST')[0], 405)
        status, body = self.request('/api/export')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['config_sha256'], self.dashboard.state['config_sha256'])

    def test_invalid_registry_binding_fails_closed(self):
        source = json.loads(self.overlay.read_text())
        source['datasets'] = [copy.deepcopy(source['datasets'][0])]
        source['datasets'][0].update(registry='missing-registry', family_id='missing-family')
        with tempfile.TemporaryDirectory() as directory:
            overlay = Path(directory) / 'local.json'
            overlay.write_text(json.dumps(source))
            dashboard = Dashboard(overlay=overlay)
            self.assertTrue(dashboard.items)
            self.assertTrue(all(i['public']['protected'] and not i['assets'] for i in dashboard.items.values()))

    def test_corrupted_registry_hash_is_not_accepted(self):
        source = json.loads(self.overlay.read_text())
        source['datasets'] = []
        source['registries'][0]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as directory:
            overlay = Path(directory) / 'local.json'; overlay.write_text(json.dumps(source))
            dashboard = Dashboard(overlay=overlay)
            self.assertTrue(any('hash mismatch' in error for error in dashboard.state['errors']))

if __name__ == '__main__':
    unittest.main()
