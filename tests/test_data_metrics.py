import unittest

import numpy as np

from seismic_inversion_ml.data import layered_anomaly, relative_noise
from seismic_inversion_ml.evaluation import velocity_metrics, waveform_residual
from seismic_inversion_ml.physics import Grid


class DataMetricsTests(unittest.TestCase):
    def test_refined_model_samples_match_coarse_physical_grid(self):
        kwargs = dict(
            background=2000.0,
            layer_increment=300.0,
            layer_depth=100.0,
            layer_width=20.0,
            anomaly_increment=200.0,
            anomaly_center=(110.0, 120.0),
            anomaly_width=(20.0, 30.0),
        )
        coarse = layered_anomaly(Grid(21, 25, 10.0, 10.0), **kwargs)
        fine = layered_anomaly(Grid(41, 49, 5.0, 5.0), **kwargs)
        np.testing.assert_array_equal(coarse, fine[::2, ::2])

    def test_noise_and_metrics(self):
        obs = np.arange(24, dtype=float).reshape(2, 6, 2)
        noisy = relative_noise(obs, 0.01, 42)
        self.assertAlmostEqual(waveform_residual(noisy, obs)["relative_l2"], 0.01, places=14)
        np.testing.assert_array_equal(noisy, relative_noise(obs, 0.01, 42))
        self.assertIsNone(waveform_residual(np.ones(2), np.zeros(2))["relative_l2"])
        with self.assertRaises(ValueError):
            relative_noise(np.zeros(2), 0.1, 42)
        truth = np.array([[2000.0, 2200.0]])
        pred = np.array([[2100.0, 2000.0]])
        result = velocity_metrics(pred, truth)
        self.assertEqual(result["mae_m_s"], 150.0)
        self.assertAlmostEqual(result["rmse_m_s"], np.sqrt(25000.0))
        self.assertAlmostEqual(result["relative_l2"], np.sqrt(50000.0 / 8840000.0))
        with self.assertRaises(ValueError):
            velocity_metrics(pred, np.zeros_like(truth))
