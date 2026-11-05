"""The same class pixels must serialize identically across annotator palettes."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/generation'))
from factory.class_labels import canonicalize_colorized_mask


class CanonicalSegmentationTests(unittest.TestCase):
    def test_equivalent_classes_get_identical_mask_and_sidecar(self):
        a = np.array([[[1, 2, 3, 255], [4, 5, 6, 255]],
                      [[0, 0, 0, 0], [1, 2, 3, 255]]], dtype=np.uint8)
        b = np.array([[[8, 9, 10, 255], [7, 6, 5, 255]],
                      [[0, 0, 0, 0], [8, 9, 10, 255]]], dtype=np.uint8)
        labels_a = {'(1, 2, 3, 255)': {'class': 'solar_array,satellite'},
                    '(4, 5, 6, 255)': {'class': 'sunshield'},
                    '(0, 0, 0, 0)': {'class': 'BACKGROUND'}}
        labels_b = {'(8, 9, 10, 255)': {'class': 'satellite,solar_array'},
                    '(7, 6, 5, 255)': {'class': 'sunshield'},
                    '(0, 0, 0, 0)': {'class': 'BACKGROUND'}}
        mask_a, mapping_a = canonicalize_colorized_mask(a, labels_a)
        mask_b, mapping_b = canonicalize_colorized_mask(b, labels_b)
        np.testing.assert_array_equal(mask_a, mask_b)
        self.assertEqual(mapping_a, mapping_b)
        self.assertEqual(tuple(mask_a[1, 0]), (0, 0, 0, 0))
        self.assertIn('satellite,solar_array', [item['class'] for item in mapping_a.values()])

    def test_unmapped_color_fails(self):
        pixels = np.array([[[1, 2, 3, 255]]], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'absent from idToLabels'):
            canonicalize_colorized_mask(pixels, {})


if __name__ == '__main__':
    unittest.main()
