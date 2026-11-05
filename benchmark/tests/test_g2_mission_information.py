"""Check the mission-information boundary against the actual source contracts."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('mission_information', ROOT/'src/validation/mission_information.py')
MISSION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MISSION)


class MissionInformationTests(unittest.TestCase):
    def setUp(self):
        self.document = MISSION.build(ROOT)

    def test_default_context_matches_source_and_has_no_model_priors(self):
        context = MISSION.consumer_context(self.document, root=ROOT)
        self.assertFalse(context['target_telemetry_enabled'])
        self.assertEqual(context['model_priors'], {})
        for name, prior in self.document['priors'].items():
            source = MISSION.load(ROOT/prior['source']['path'])
            self.assertEqual(context['metadata'][name], MISSION.resolve(source, prior['source']['pointer']))

    def test_missing_extra_or_changed_prior_is_refused(self):
        name = next(iter(self.document['priors']))
        for mode in ('missing', 'extra', 'value', 'access', 'source'):
            changed = copy.deepcopy(self.document)
            if mode == 'missing':
                del changed['priors'][name]
            elif mode == 'extra':
                changed['priors']['true_camera_pose'] = copy.deepcopy(changed['priors'][name])
            elif mode == 'value':
                changed['priors'][name]['value'] = None
            elif mode == 'access':
                changed['priors'][name]['access'] = 'model_input'
            else:
                changed['priors'][name]['source']['sha256'] = ''
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                MISSION.consumer_context(changed, root=ROOT)

    def test_every_forbidden_feature_is_refused_even_as_a_prior(self):
        for name in self.document['forbidden_features']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                MISSION.consumer_context(self.document, model_priors={name: None}, root=ROOT)

    def test_calibration_metadata_cannot_be_promoted(self):
        context = MISSION.consumer_context(self.document, root=ROOT)
        with self.assertRaises(ValueError):
            MISSION.consumer_context(self.document, model_priors=context['metadata'], root=ROOT)

    def test_switch_cannot_enable_unavailable_target_channel(self):
        for switch in (True, 1, 0, 'false', None):
            with self.subTest(switch=switch), self.assertRaises(ValueError):
                MISSION.consumer_context(self.document, target_enabled=switch, root=ROOT)
        changed = copy.deepcopy(self.document)
        changed['target_telemetry']['enabled_by_default'] = True
        with self.assertRaises(ValueError):
            MISSION.consumer_context(changed, root=ROOT)

    def test_empty_model_priors_are_explicit_and_detached(self):
        for invalid in (False, [], '', 0):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                MISSION.consumer_context(self.document, model_priors=invalid, root=ROOT)
        context = MISSION.consumer_context(self.document, model_priors={}, root=ROOT)
        context['metadata'].clear()
        self.assertTrue(self.document['priors'])


if __name__ == '__main__':
    unittest.main()
