"""Optional accelerated recurrence and convergence-based optimizer regressions."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from seismic_inversion_ml.inversion import DataTransform, FWIObjective
from seismic_inversion_ml.inversion.initialization import surface_calibrated_mean
from seismic_inversion_ml.physics import Grid
from seismic_inversion_ml.physics.openfwi import OpenFWIAcousticSolver


@unittest.skipUnless(importlib.util.find_spec("numba"), "optional Numba not installed")
class CompiledRevisionTests(unittest.TestCase):
    def test_optional_kernels_match_numpy(self):
        from seismic_inversion_ml.physics.openfwi_numba import NumbaOpenFWISolver

        rng = np.random.default_rng(15)
        opts = dict(
            dt=0.001,
            nt=65,
            sources_zx=[[0, 0], [4, 5]],
            receivers_zx=[[0, 0], [0, 0], [4, 5], [1, 2]],
            wavelet=rng.normal(size=(2, 65)),
            max_velocity=3300.0,
            temperature=10.0,
            reflection=0.8,
        )
        grid = Grid(4, 5, 10.0, 10.0, 3)
        ref = OpenFWIAcousticSolver(grid, **opts)
        comp = NumbaOpenFWISolver(grid, **opts)
        m = rng.uniform(1900, 2500, size=grid.shape) ** -2
        f = ref.forward(m, save=True)
        g = comp.forward(m, save=True)
        np.testing.assert_allclose(f.data, g.data, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f.states, g.states, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(g.data, comp.forward(m).data)
        y = rng.normal(size=f.data.shape)
        gr, ir = ref.adjoint(f, y, illumination=True)
        gc, ic = comp.adjoint(g, y, illumination=True)
        self.assertLess(np.linalg.norm(gc - gr) / np.linalg.norm(gr), 1e-10)
        self.assertLess(np.linalg.norm(ic - ir) / np.linalg.norm(ir), 1e-10)
        dm = rng.normal(size=grid.shape) * 1e-8
        lhs = np.vdot(comp.linearized(g, dm), y)
        rhs = np.vdot(dm, gc)
        self.assertLess(abs(lhs - rhs) / (abs(lhs) + abs(rhs)), 1e-10)
        obs = ref.forward(m * 0.92).data
        theta = m * 2000**2
        obj = FWIObjective(
            comp,
            obs,
            DataTransform(obs, 0.001, high_hz=80, balance=True),
            reference_velocity=2000,
            velocity_bounds=(1500, 3300),
            reference_model=theta,
            alpha=0.01,
        )
        ev = obj.evaluate(theta)
        grad = obj.gradient(ev)
        h = rng.normal(size=theta.shape)
        h /= np.max(abs(h))
        d = np.vdot(grad, h)
        eps = 1e-5
        fd = (obj.evaluate(theta + eps * h).value - obj.evaluate(theta - eps * h).value) / (2 * eps)
        self.assertLess(abs(fd - d) / abs(d), 1e-5)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy not installed")
class ConvergenceTests(unittest.TestCase):
    def test_box_stationarity_and_cost(self):
        from seismic_inversion_ml.inversion.convergence import converged_lbfgsb

        class Quadratic:
            bounds = (0.0, 1.0)
            gradient_forward_cost = 0
            target = np.array([[2.0, 0.3], [-1.0, 0.8]])

            def validate(self, x):
                a = np.asarray(x)
                if np.any(a < 0) or np.any(a > 1):
                    raise ValueError("bounds")
                return a

            def evaluate(self, x, save=True):
                v = float(0.5 * np.sum((x - self.target) ** 2))
                return SimpleNamespace(value=v, data_value=v, reg_value=0.0, theta=x)

            def gradient(self, e, illumination=False):
                g = e.theta - self.target
                return (g, np.ones_like(g)) if illumination else g

        q = Quadratic()
        theta, r = converged_lbfgsb(q, np.full((2, 2), 0.5), gradient_relative_tol=0.001)
        np.testing.assert_allclose(theta, np.clip(q.target, 0, 1), atol=1e-6)
        self.assertEqual(r["status"], "projected_gradient_tolerance")
        self.assertEqual(r["forward_calls"], r["adjoint_calls"])
        self.assertEqual(r["forward_calls"], len(r["evaluations"]))
        self.assertTrue(
            all(
                b["objective"] <= a["objective"]
                for a, b in zip(r["history"][:-1], r["history"][1:], strict=True)
            )
        )

    def test_surface_initializer(self):
        mean = np.full((70, 70), 2200.0)
        t = np.arange(700)
        d = np.zeros((5, 700, 70))
        for k, s in enumerate((0, 17, 34, 52, 69)):
            for r in range(70):
                peak = 80 + 10 * abs(r - s) / 1800 / 0.001
                d[k, :, r] = np.exp(-(((t - peak) / 3) ** 2))
        m, info = surface_calibrated_mean(d, mean)
        self.assertLess(abs(info["surface_estimate_m_s"] - 1800), 80)
        self.assertLess(abs(m[0, 0] - 1800), 80)
        self.assertLess(abs(m[-1, 0] - 2200), 40)
