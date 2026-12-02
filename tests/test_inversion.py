"""Verify preprocessing adjoints, objective derivatives, bounds, and continuation."""

import unittest

import numpy as np
from test_physics import dot_error, tiny_solver

from seismic_inversion_ml.inversion import (
    BandFilter,
    DataTransform,
    FWIObjective,
    Stage,
    multiscale_inversion,
    projected_gradient,
    smoothness,
    theta_to_velocity,
    velocity_to_theta,
)
from seismic_inversion_ml.physics import AcousticSolver, Grid, ricker_wavelet


def toy_problem():
    grid = Grid(21, 29, 10.0, 10.0, 10)
    dt, nt = 0.0015, 241
    solver = AcousticSolver(
        grid,
        dt=dt,
        nt=nt,
        sources=[[30, 10], [140, 10], [250, 10]],
        receivers=np.array(
            [[x, 10.0] for x in np.linspace(0, 280, 15)]
            + [[x, 190.0] for x in np.linspace(0, 280, 15)]
        ),
        wavelet=ricker_wavelet(nt, dt, 13.0, delay=0.11),
        background_velocity=2000,
        max_velocity=2800,
    )
    true = np.full(grid.shape, 2000.0)
    true[9:, :] = 2250.0
    initial = np.ones(grid.shape)
    obs = solver.forward(true**-2).data
    return solver, true, initial, obs


class PreprocessingTests(unittest.TestCase):
    def test_filter_and_composite_transpose(self):
        rng = np.random.default_rng(37)
        shape = (2, 251, 5)
        x, y = rng.normal(size=shape), rng.normal(size=shape)
        mute = rng.uniform(0.2, 1, shape)
        for lo, hi in ((None, None), (None, 20), (5, 30)):
            band = BandFilter(shape[1], 0.002, low_hz=lo, high_hz=hi)
            self.assertLess(dot_error(band.apply(x), y, x, band.transpose(y)), 1e-13)
            w = DataTransform(
                x,
                0.002,
                low_hz=lo,
                high_hz=hi,
                taper_fraction=0.09,
                mute=mute,
                balance=True,
                rms_floor=0.25,
            )
            self.assertLess(dot_error(w.apply(x), y, x, w.transpose(y)), 1e-13)
            self.assertAlmostEqual(float(np.linalg.norm(w.apply(x))), 1.0)
            self.assertLessEqual(np.max(w.gain), 4 + 1e-12)

    def test_frequency_selection_and_invalid_input(self):
        nt = 1000
        dt = 0.002
        t = dt * np.arange(nt)
        lo = np.sin(2 * np.pi * 8 * t)[None, :, None]
        hi = np.sin(2 * np.pi * 50 * t)[None, :, None]
        band = BandFilter(nt, dt, high_hz=20)
        self.assertGreater(np.linalg.norm(band.apply(lo)) / np.linalg.norm(lo), 0.95)
        self.assertLess(np.linalg.norm(band.apply(hi)) / np.linalg.norm(hi), 0.08)
        with self.assertRaises(ValueError):
            BandFilter(nt, dt, high_hz=250)
        with self.assertRaises(ValueError):
            DataTransform(np.zeros_like(lo), dt)
        with self.assertRaises(ValueError):
            DataTransform(lo, dt, mute=np.full(lo.shape, -1.0))

    def test_regularization_and_conversion(self):
        rng = np.random.default_rng(88)
        x = rng.normal(size=(6, 8))
        h = rng.normal(size=x.shape)
        _, g = smoothness(x, 8, 12)
        eps = 1e-5
        fd = (smoothness(x + eps * h, 8, 12)[0] - smoothness(x - eps * h, 8, 12)[0]) / (2 * eps)
        self.assertAlmostEqual(fd, float(np.vdot(g, h)), places=10)
        c = np.array([[1500.0, 2300.0, 3000.0]])
        np.testing.assert_allclose(
            theta_to_velocity(velocity_to_theta(c, 2000.0), 2000.0), c, rtol=1e-14
        )


class InversionTests(unittest.TestCase):
    def test_complete_gradient_taylor(self):
        solver = tiny_solver(nt=201)
        ref = np.ones(solver.grid.shape)
        true = ref.copy()
        true[5:, 4:12] *= 0.78
        obs = solver.forward(true / 2000.0**2).data
        rng = np.random.default_rng(2026)
        theta = ref + 0.06 * rng.normal(size=ref.shape)
        mute = np.ones_like(obs)
        mute[:, :15, :] = np.linspace(0, 1, 15)[None, :, None]
        transform = DataTransform(
            obs, solver.dt, low_hz=3, high_hz=25, taper_fraction=0.08, mute=mute, balance=True
        )
        objective = FWIObjective(
            solver,
            obs,
            transform,
            reference_velocity=2000,
            velocity_bounds=(1600, 3000),
            reference_model=ref,
            alpha=0.08,
        )
        ev = objective.evaluate(theta)
        g = objective.gradient(ev)
        self.assertGreater(np.linalg.norm(g), 1e-6)
        steps = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7])
        for seed in (41, 52, 63):
            h = np.random.default_rng(seed).normal(size=theta.shape)
            h /= np.max(np.abs(h))
            d = float(np.vdot(g, h))
            self.assertGreater(abs(d), 1e-6)
            fd = []
            rem = []
            for t in steps:
                plus = objective.evaluate(theta + t * h, save=False).value
                minus = objective.evaluate(theta - t * h, save=False).value
                fd.append(abs((plus - minus) / (2 * t) - d) / abs(d))
                rem.append(abs(plus - ev.value - t * d))
            fd = np.array(fd)
            rem = np.array(rem)
            orders = np.log(rem[:-1] / rem[1:]) / np.log(steps[:-1] / steps[1:])
            passes = fd < 1e-5
            good = (orders >= 1.8) & (orders <= 2.2)
            print(
                f"V4 seed {seed}: best central difference {fd.min():.3g}; Taylor orders {orders[:5]}"
            )
            self.assertTrue(np.any(passes[:-1] & passes[1:]))
            self.assertTrue(np.any(good[:-1] & good[1:]))

    def test_classical_and_frequency_continuation(self):
        solver, _true, initial, obs = toy_problem()
        objective = FWIObjective(
            solver,
            obs,
            DataTransform(obs, solver.dt, taper_fraction=0.05),
            reference_velocity=2000,
            velocity_bounds=(1600, 2800),
            reference_model=initial,
            alpha=0.02,
        )
        result = projected_gradient(
            objective, initial, iterations=6, max_forward=30, tolerance=1e-10
        )
        vals = np.array([v.objective for v in result.history])
        print("V5 initial/final objective, status:", vals[0], vals[-1], result.status)
        self.assertLess(vals[-1], 0.95 * vals[0])
        self.assertTrue(np.all(np.diff(vals) < 0))
        self.assertTrue(
            np.all((result.theta >= objective.bounds[0]) & (result.theta <= objective.bounds[1]))
        )
        self.assertLessEqual(result.forward_calls, 30)
        self.assertLessEqual(result.adjoint_calls, 7)
        self.assertGreaterEqual(result.history[-1].stationarity, 0)
        stages = (Stage(7.0, 2, 12, 0.02), Stage(12.0, 2, 12, 0.02), Stage(18.0, 2, 12, 0.02))
        results = multiscale_inversion(
            solver,
            obs,
            initial,
            stages,
            reference_velocity=2000,
            velocity_bounds=(1600, 2800),
            reference_model=initial,
            tolerance=1e-10,
            balance=True,
        )
        self.assertEqual(len(results), 3)
        for stage in results:
            hist = np.array([v.objective for v in stage.result.history])
            self.assertTrue(np.all(np.diff(hist) < 0))
            self.assertLessEqual(stage.result.forward_calls, stage.stage.max_forward)
        with self.assertRaises(ValueError):
            multiscale_inversion(
                solver,
                obs,
                initial,
                stages[::-1],
                reference_velocity=2000,
                velocity_bounds=(1600, 2800),
                reference_model=initial,
            )
        budget = projected_gradient(objective, initial, iterations=5, max_forward=1)
        self.assertEqual(budget.status, "evaluation_budget")
        self.assertEqual(budget.forward_calls, 1)
        zero = projected_gradient(objective, initial, iterations=0, max_forward=1)
        self.assertEqual(zero.status, "iteration_limit")
        self.assertEqual(len(zero.history), 1)
