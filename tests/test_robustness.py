"""Check the complete anchored gradient, mask-aware initialization and perturbation."""

import unittest

import numpy as np

from seismic_inversion_ml.data.perturbations import perturb_gather
from seismic_inversion_ml.hybrid.anchored import AnchoredObjective
from seismic_inversion_ml.hybrid.refinement import prepare_shared_objectives
from seismic_inversion_ml.inversion import velocity_to_theta
from seismic_inversion_ml.inversion.initialization import surface_calibrated_mean
from seismic_inversion_ml.physics import Grid
from seismic_inversion_ml.physics.openfwi import OpenFWIAcousticSolver


class RobustnessTests(unittest.TestCase):
    def test_anchored_objective_derivative(self):
        nt = 45
        s = OpenFWIAcousticSolver(
            Grid(5, 6, 10.0, 10.0, 3),
            dt=0.001,
            nt=nt,
            sources_zx=[[0, 1], [0, 4]],
            receivers_zx=[[0, 0], [0, 2], [0, 4], [2, 3], [4, 5]],
            wavelet=np.exp(-(((np.arange(nt) - 4) / 2.0) ** 2)),
            max_velocity=3300.0,
            temperature=10.0,
            reflection=0.8,
        )
        ref = np.full(s.grid.shape, 2000.0)
        truth = ref.copy()
        truth[2:] = 2350.0
        observed = s.forward(truth**-2).data
        mask = np.ones_like(observed)
        mask[1] = 0
        base = prepare_shared_objectives(
            s,
            observed * mask,
            ref,
            reference_velocity=2000.0,
            velocity_bounds=(1500.0, 3300.0),
            frequencies=[80.0],
            alpha=0.01,
            preprocessing={"balance": True, "mute": mask},
        )[0][1]
        anchor = velocity_to_theta(ref, 2000.0)
        obj = AnchoredObjective(base, anchor, 0.2, 10.0)
        zero = AnchoredObjective(base, anchor, 0.0, 10.0)
        self.assertEqual(obj.evaluate(anchor).value, base.evaluate(anchor).value)
        with self.assertRaises(ValueError):
            obj.gradient(base.evaluate(anchor))
        for seed in (17, 41, 73):
            rng = np.random.default_rng(seed)
            t = anchor + 0.05 * rng.normal(size=anchor.shape)
            direction = rng.normal(size=t.shape)
            g = obj.gradient(obj.evaluate(t))
            np.testing.assert_allclose(
                zero.gradient(zero.evaluate(t)), base.gradient(base.evaluate(t)), rtol=1e-13
            )
            derivative = np.vdot(g, direction)
            for step in (1e-4, 3e-5, 1e-5):
                fd = (
                    obj.evaluate(t + step * direction, save=False).value
                    - obj.evaluate(t - step * direction, save=False).value
                ) / (2 * step)
                np.testing.assert_allclose(fd, derivative, rtol=1e-5, atol=1e-8)
        with self.assertRaises(ValueError):
            obj.anchor[0, 0] = 2

    def test_missing_shots_do_not_affect_calibration(self):
        rng = np.random.default_rng(17)
        obs = rng.normal(size=(5, 700, 70))
        ref = np.full((70, 70), 2000.0)
        keep = np.array([True, False, True, False, True])
        a, info = surface_calibrated_mean(obs, ref, shot_keep=keep)
        obs[~keep] = 12345
        b, info2 = surface_calibrated_mean(obs, ref, shot_keep=keep)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(info, info2)

    def test_noise_and_acquisition_support(self):
        clean = np.random.default_rng(2).normal(size=(5, 40, 8))
        keep = np.array([True, False, True, False, True])
        for retained in (np.ones(5, dtype=bool), keep):
            observed = perturb_gather(clean, shot_keep=retained)
            np.testing.assert_array_equal(observed, clean * retained[:, None, None])
            noisy = perturb_gather(clean, noise_fraction=0.05, shot_keep=retained, seed=79)
            noise = noisy - observed
            self.assertAlmostEqual(np.linalg.norm(noise) / np.linalg.norm(observed), 0.05)
            self.assertAlmostEqual(noise[retained].mean(), 0.0)
            self.assertTrue(np.all(noisy[~retained] == 0.0))
            more = perturb_gather(clean, noise_fraction=0.1, shot_keep=retained, seed=79)
            np.testing.assert_allclose(more - observed, 2 * noise, atol=1e-14)
        for data, options in (
            (clean, {"shot_keep": np.zeros(5, dtype=bool)}),
            (clean, {"noise_fraction": -0.1}),
            (np.zeros_like(clean), {"noise_fraction": 0.1}),
            (np.ones((1, 1, 1)), {"noise_fraction": 0.1}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                perturb_gather(data, **options)

    def test_velocity_bounds_checked_at_objective_construction(self):
        s = OpenFWIAcousticSolver(
            Grid(5, 6, 10.0, 10.0, 3),
            dt=0.001,
            nt=20,
            sources_zx=[[0, 1]],
            receivers_zx=[[0, 1], [2, 1]],
            wavelet=np.ones(20),
            min_velocity=1500.0,
            max_velocity=3300.0,
            temperature=10.0,
            reflection=0.8,
        )
        reference = np.full(s.grid.shape, 2000.0)
        data = s.forward(reference**-2).data
        for bounds, valid in [
            ((1000.0, 3300.0), False),
            ((1500.0, 3400.0), False),
            ((1500.0, 3300.0), True),
            ((1600.0, 3300.0), True),
        ]:
            kwargs = dict(
                reference_velocity=2000.0,
                velocity_bounds=bounds,
                frequencies=(80.0,),
                alpha=0.01,
                preprocessing={},
            )
            with self.subTest(bounds=bounds):
                if valid:
                    obj = prepare_shared_objectives(s, data, reference, **kwargs)[0][1]
                    self.assertEqual(obj.velocity_bounds, bounds)
                else:
                    with self.assertRaisesRegex(ValueError, "solver velocity range"):
                        prepare_shared_objectives(s, data, reference, **kwargs)
