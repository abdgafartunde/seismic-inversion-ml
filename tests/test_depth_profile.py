"""Regression checks for depth-restricted FWI and layer-specific metrics."""

import unittest

import numpy as np

from seismic_inversion_ml.evaluation.structure import layer_interface_metrics
from seismic_inversion_ml.hybrid.refinement import prepare_shared_objectives
from seismic_inversion_ml.inversion.depth import DepthProfileObjective
from seismic_inversion_ml.physics import Grid
from seismic_inversion_ml.physics.openfwi import OpenFWIAcousticSolver


class DepthProfileTests(unittest.TestCase):
    def test_gradient_matches_2d_chain_rule_and_finite_differences(self):
        nt = 45
        solver = OpenFWIAcousticSolver(
            Grid(5, 6, 10.0, 10.0, 3),
            dt=0.001,
            nt=nt,
            sources_zx=[[0, 1], [0, 4]],
            receivers_zx=[[0, 0], [0, 2], [2, 3], [4, 5]],
            wavelet=np.exp(-(((np.arange(nt) - 4) / 2.0) ** 2)),
            max_velocity=3300.0,
            temperature=10.0,
            reflection=0.8,
        )
        ref = np.full(solver.grid.shape, 2000.0)
        truth = ref.copy()
        truth[2:] += 300.0
        obs = solver.forward(truth**-2).data
        base = prepare_shared_objectives(
            solver,
            obs,
            ref,
            reference_velocity=2000.0,
            velocity_bounds=(1500.0, 3300.0),
            frequencies=[80.0],
            alpha=0.01,
            preprocessing={"balance": True},
        )[0][1]
        reduced = DepthProfileObjective(base)
        point = np.linspace(1.03, 0.86, solver.grid.shape[0])
        ev = reduced.evaluate(point)
        g, illum = reduced.gradient(ev, illumination=True)
        g2, i2 = base.gradient(ev, illumination=True)
        np.testing.assert_allclose(g, g2.sum(axis=1))
        np.testing.assert_allclose(illum, i2.sum(axis=1))
        for seed in [17, 41, 73]:
            d = np.random.default_rng(seed).normal(size=point.shape)
            for h in [3e-5, 1e-5]:
                fd = (
                    reduced.evaluate(point + h * d, save=False).value
                    - reduced.evaluate(point - h * d, save=False).value
                ) / (2 * h)
                np.testing.assert_allclose(fd, g @ d, rtol=1e-6, atol=1e-8)
        with self.assertRaises(ValueError):
            reduced.evaluate(np.ones(solver.grid.shape))
        with self.assertRaises(ValueError):
            reduced.evaluate(np.zeros_like(point))

    def test_position_contrast_and_within_layer_variation(self):
        true = np.array([[1800.0] * 4 + [2200.0] * 4 + [3000.0] * 4]).T
        exact = layer_interface_metrics(true, true)
        self.assertEqual(exact["matched_fraction"], 1)
        self.assertEqual(exact["peak_precision"], 1)
        self.assertEqual(exact["matched_displacement_m"], 0)
        self.assertEqual(exact["contrast_mae_m_s"], 0)
        self.assertEqual(exact["within_layer_variation_m_s_per_step"], 0)
        shifted = true.copy()
        shifted[4] = 1800
        m = layer_interface_metrics(shifted, true)
        self.assertEqual(m["matches"], 2)
        self.assertEqual(m["matched_displacement_m"], 5)
        self.assertEqual(m["contrast_mae_m_s"], 100)
        self.assertGreater(m["within_layer_variation_m_s_per_step"], 0)
        missing = layer_interface_metrics(np.full_like(true, 2000), true)
        self.assertEqual(missing["matched_fraction"], 0)
        self.assertIsNone(missing["matched_displacement_m"])
        self.assertEqual(missing["contrast_mae_m_s"], 600)
        self.assertIsNone(missing["peak_precision"])
        with self.assertRaises(ValueError):
            layer_interface_metrics(true[:-1], true)
