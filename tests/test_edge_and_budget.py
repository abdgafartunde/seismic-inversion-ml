import unittest

import numpy as np
from test_physics import tiny_solver

from seismic_inversion_ml.inversion import DataTransform, FWIObjective, projected_gradient
from seismic_inversion_ml.physics import AcousticSolver, Grid, PointMap


class AdditionalVerification(unittest.TestCase):
    def test_bilinear_interpolation_linear_field_and_first_step(self):
        grid = Grid(5, 7, 7.5, 10.0, 2)
        x = (np.arange(grid.padded_shape[1]) - grid.padding) * grid.dx
        z = (np.arange(grid.padded_shape[0]) - grid.padding) * grid.dz
        coords = np.array([[[11.3, 12.7], [60.0, 30.0], [0.0, 0.0]]])
        point = PointMap(grid, coords)
        field = (3 + 2 * x[None, :] - 0.7 * z[:, None])[None, :, :]
        np.testing.assert_allclose(
            point.sample(field), 3 + 2 * coords[..., 0] - 0.7 * coords[..., 1], atol=1e-13
        )
        wave = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        solver = AcousticSolver(
            grid,
            dt=0.001,
            nt=5,
            sources=[[11.3, 12.7]],
            receivers=[[11.3, 12.7]],
            wavelet=wave,
            background_velocity=2000.0,
            max_velocity=2000.0,
        )
        u = solver.forward(np.full(grid.shape, 2000.0**-2), save=True).states
        # First pressure update: exact injected unit source integral divided by m.
        expected = solver.dt**2 * 2000.0**2 / (grid.dx * grid.dz)
        self.assertAlmostEqual(float(np.sum(u[2])), expected, places=14)

    def test_stationary_and_adjoint_budget(self):
        solver = tiny_solver()
        initial = np.ones(solver.grid.shape)
        c0 = 2000.0
        obs = solver.forward(initial / c0**2).data
        objective = FWIObjective(
            solver,
            obs,
            DataTransform(obs, solver.dt, taper_fraction=0, relative=False),
            reference_velocity=c0,
            velocity_bounds=(1600.0, 3000.0),
            reference_model=initial,
            alpha=0.03,
        )
        stationary = projected_gradient(objective, initial, iterations=10, max_forward=10)
        self.assertEqual(stationary.status, "stationary")
        self.assertEqual(stationary.forward_calls, 1)
        wrong = initial.copy()
        wrong[3:5, 4:7] *= 0.92
        budget = projected_gradient(
            objective, wrong, iterations=10, max_forward=10, max_adjoint=1, tolerance=1e-15
        )
        self.assertEqual(budget.status, "evaluation_budget")
        self.assertEqual(budget.adjoint_calls, 1)
        self.assertEqual(budget.forward_calls, 1)
        with self.assertRaises(ValueError):
            objective.evaluate(np.full(initial.shape, 0.01))

    def test_full_band_unscaled_gradient(self):
        s = tiny_solver()
        base = np.ones(s.grid.shape)
        theta = base.copy()
        theta[3:8, 4:8] *= 0.9
        obs = s.forward(base / 2000.0**2).data
        obj = FWIObjective(
            s,
            obs,
            DataTransform(obs, s.dt, taper_fraction=0, relative=False),
            reference_velocity=2000.0,
            velocity_bounds=(1600.0, 3000.0),
            reference_model=base,
            alpha=0.01,
        )
        e = obj.evaluate(theta)
        grad = obj.gradient(e)
        h = np.random.default_rng(999).normal(size=theta.shape)
        h /= np.max(abs(h))
        step = 1e-5
        finite = (
            obj.evaluate(theta + step * h, save=False).value
            - obj.evaluate(theta - step * h, save=False).value
        ) / (2 * step)
        exact = float(np.vdot(grad, h))
        self.assertGreater(abs(exact), 1e-8)
        self.assertLess(abs(finite - exact) / abs(exact), 1e-6)
