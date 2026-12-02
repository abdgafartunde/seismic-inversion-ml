import itertools
import unittest

import numpy as np

from seismic_inversion_ml.inversion.layers import project_flat_layers


class LayerProjectionTests(unittest.TestCase):
    def test_optimal_segmentation_after_pooling(self):
        raw = np.array([1500.0, 1400.0, 1600.0, 1700.0, 2100.0, 2150.0, 2500.0])
        pooled = np.array([1450.0, 1450.0, 1600.0, 1700.0, 2100.0, 2150.0, 2500.0])
        field = np.c_[raw - 50, raw + 50]
        result = project_flat_layers(field, min_thickness=2, segment_cost=10000.0)
        np.testing.assert_array_equal(result[:, 0], result[:, 1])
        self.assertTrue(np.all(np.diff(result[:, 0]) >= 0))

        def score(segments):
            return sum(((s - s.mean()) ** 2).sum() for s in segments) + 10000.0 * (
                len(segments) - 1
            )

        candidates = []
        for n in range(3):
            for breaks in itertools.combinations(range(1, len(raw)), n):
                parts = np.split(pooled, breaks)
                if min(map(len, parts)) >= 2:
                    candidates.append(score(parts))
        actual = np.sum((result[:, 0] - pooled) ** 2) + 10000.0 * np.count_nonzero(
            np.diff(result[:, 0])
        )
        self.assertAlmostEqual(actual, min(candidates))
        np.testing.assert_array_equal(project_flat_layers(result, min_thickness=2), result)

    def test_minimum_and_constant_cases(self):
        field = np.full((6, 3), 1900.0)
        np.testing.assert_array_equal(project_flat_layers(field, min_thickness=6), field)
        for data, minimum, cost in [(field, 7, 1.0), (field, 1, -1.0), (field * np.nan, 1, 0.0)]:
            with self.assertRaises(ValueError):
                project_flat_layers(data, min_thickness=minimum, segment_cost=cost)
