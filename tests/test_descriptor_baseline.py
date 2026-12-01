import unittest
import numpy as np

from descriptor_baseline import descriptors, fit


class DescriptorTests(unittest.TestCase):
    def test_patch_means_and_population_deviations(self):
        pixels = np.zeros((1, 1, 64, 64))
        pixels[:, :, :16, :16] = 1
        features = descriptors(pixels, [{"index": 0}])
        self.assertEqual(features.shape, (1, 32))
        np.testing.assert_array_equal(features[0], [1] + [0] * 31)

    def test_holdout_rows_rejected_before_accessing_pixels(self):
        with self.assertRaisesRegex(ValueError, "only training"):
            fit(None, [{"partition": "test"}])
