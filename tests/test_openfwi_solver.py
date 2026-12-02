"""Independent verification of model-dependent OpenFWI propagation and transpose."""

import unittest

import numpy as np

from seismic_inversion_ml.inversion import DataTransform, FWIObjective, projected_gradient
from seismic_inversion_ml.physics import Grid
from seismic_inversion_ml.physics.openfwi import (
    EdgeExtension,
    OpenFWIAcousticSolver,
    periodic_stencil,
    soft_minimum,
)


def tiny(*, nt=55, mode=None, **options):
    t = np.arange(nt)
    w = np.stack([np.exp(-(((t - 4) / 2.0) ** 2)), 0.7 * np.exp(-(((t - 6) / 2.5) ** 2))])
    return OpenFWIAcousticSolver(
        Grid(4, 5, 10.0, 10.0, 3),
        dt=0.001,
        nt=nt,
        sources_zx=[[0, 0], [4, 5]],
        receivers_zx=[[0, 0], [0, 0], [1, 3], [4, 5]],
        wavelet=w,
        max_velocity=3300.0,
        min_velocity=1500.0,
        temperature=15.0,
        reflection=0.8,
        **options,
    )


def rel(a, b):
    return abs(a - b) / max(abs(a) + abs(b), np.finfo(float).tiny)


class OpenFWITests(unittest.TestCase):
    def test_extension_stencil_and_smooth_minimum(self):
        rng = np.random.default_rng(51)
        grid = Grid(3, 5, 10.0, 10.0, 2)
        ext = EdgeExtension(grid)
        u = rng.normal(size=grid.shape)
        v = rng.normal(size=grid.padded_shape)
        np.testing.assert_array_equal(ext.apply(u), np.pad(u, 2, mode="edge"))
        self.assertLess(rel(np.vdot(ext.apply(u), v), np.vdot(u, ext.transpose(v))), 1e-13)
        y = rng.normal(size=v.shape)
        self.assertLess(
            rel(np.vdot(periodic_stencil(v), y), np.vdot(v, periodic_stencil(y))), 1e-13
        )
        speed = np.full(grid.shape, 2000.0)
        speed[1:, 2:] = 2500
        val, w = soft_minimum(speed, 0.1)
        self.assertTrue(speed.min() <= val <= speed.min() + 0.1 * np.log(speed.size))
        h = rng.normal(size=speed.shape)
        fd = (
            soft_minimum(speed + 1e-5 * h, 0.1)[0] - soft_minimum(speed - 1e-5 * h, 0.1)[0]
        ) / 2e-5
        self.assertAlmostEqual(fd, np.vdot(w, h), places=7)

    def test_dense_independent_state_and_derivative(self):
        s = tiny(nt=8).single_shot(1)
        rng = np.random.default_rng(42)
        c = rng.uniform(1900, 2400, size=s.grid.shape)
        c[0, :2] = 1950  # tied minimum scenario covered separately below
        m = c**-2
        f = s.forward(m, save=True)
        nz, nx = s.grid.padded_shape
        n = nz * nx
        nt = s.nt
        h = s.grid.dx
        # Construct full matrix via periodic point relationships, independent of np.roll.
        L = np.zeros((n, n))
        for z in range(nz):
            for x in range(nx):
                i = z * nx + x
                L[i, i] = -5
                for shift, weight in ((-2, -1 / 12), (-1, 4 / 3), (1, 4 / 3), (2, -1 / 12)):
                    L[i, ((z + shift) % nz) * nx + x] += weight
                    L[i, z * nx + (x + shift) % nx] += weight
        mp = np.pad(m, s.grid.padding, mode="edge").ravel()
        a = (s.dt / h) ** 2 / mp
        exp = np.exp(-(c - c.min()) / s.temperature)
        vmin = c.min() - s.temperature * np.log(exp.mean())
        beta = s.beta_profile.ravel() * vmin
        A = np.eye(nt * n)
        rhs = np.zeros((nt, n))
        source = s.source_z[0] * nx + s.source_x[0]
        for k in range(nt):
            sl = slice(k * n, (k + 1) * n)
            if k >= 1:
                A[sl, slice((k - 1) * n, k * n)] = -np.diag(2 - beta) - a[:, None] * L
            if k >= 2:
                A[sl, slice((k - 2) * n, (k - 1) * n)] = np.diag(1 - beta)
            rhs[k, source] = a[source] * h * h * s.wavelet[0, k]
        dense = np.zeros((nt + 2, n))
        dense[2:] = np.linalg.solve(A, rhs.ravel()).reshape(nt, n)
        np.testing.assert_allclose(f.states[:, 0].reshape(nt + 2, n), dense, rtol=1e-11, atol=1e-12)
        rec = s.rec_z * nx + s.rec_x
        np.testing.assert_allclose(f.data[0], dense[2:, rec], rtol=1e-11, atol=1e-12)
        # Dense J from all independent physical parameter impulses.
        rhs_j = np.zeros((nt, n, m.size))
        w = exp / exp.sum()
        for i in range(m.size):
            dm = np.zeros_like(m)
            dm.flat[i] = 1
            da = -a * np.pad(dm, s.grid.padding, mode="edge").ravel() / mp
            dbeta = s.beta_profile.ravel() * np.sum(-0.5 * w * c**3 * dm)
            for k in range(nt):
                B = L @ dense[k + 1]
                B[source] += h * h * s.wavelet[0, k]
                rhs_j[k, :, i] = da * B - dbeta * (dense[k + 1] - dense[k])
        J = (
            np.linalg.solve(A, rhs_j.reshape(nt * n, m.size))
            .reshape(nt, n, m.size)[:, rec]
            .reshape(nt * len(rec), m.size)
        )
        dm = rng.normal(size=m.shape) * 1e-8
        y = rng.normal(size=f.data.shape)
        np.testing.assert_allclose(
            s.linearized(f, dm).ravel(), J @ dm.ravel(), rtol=1e-10, atol=1e-9
        )
        g = s.adjoint(f, y)
        error = np.linalg.norm(g.ravel() - J.T @ y.ravel()) / np.linalg.norm(J.T @ y.ravel())
        print("OpenFWI dense adjoint relative error", error)
        self.assertLess(error, 1e-11)

    def test_gradient_taylor_and_shotwise(self):
        s = tiny()
        rng = np.random.default_rng(418)
        ref = np.ones(s.grid.shape)
        theta = ref.copy()
        theta[2:] *= 0.85  # tied minima at physical top, differentiable sponge
        target = theta.copy()
        target[2:] *= 0.9
        observed = s.forward(target / 2000**2).data
        transform = DataTransform(observed, s.dt, high_hz=65, balance=True, taper_fraction=0.04)
        opts = dict(
            reference_velocity=2000.0,
            velocity_bounds=(1500.0, 3300.0),
            reference_model=ref,
            alpha=0.02,
        )
        full = FWIObjective(s, observed, transform, wavefield_mode="full", **opts)
        stream = FWIObjective(s, observed, transform, wavefield_mode="shotwise", **opts)
        f = full.evaluate(theta)
        q = stream.evaluate(theta)
        self.assertAlmostEqual(f.value, q.value, places=13)
        g, illum = full.gradient(f, illumination=True)
        g2, i2 = stream.gradient(q, illumination=True)
        np.testing.assert_allclose(g, g2, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(illum, i2, rtol=1e-11)
        for seed in (41, 52, 63):
            h = rng.normal(size=theta.shape)
            h /= np.max(abs(h))
            dm = h / 2000**2
            tangent = s.linearized(f.forward, dm)
            y = np.random.default_rng(seed).normal(size=tangent.shape)
            jt = s.adjoint(f.forward, y)
            self.assertLess(rel(np.vdot(tangent, y), np.vdot(dm, jt)), 1e-10)
            exact = float(np.vdot(g2, h))
            steps = np.array([1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
            fd = []
            rem = []
            for step in steps:
                plus = stream.evaluate(theta + step * h, save=False).value
                minus = stream.evaluate(theta - step * h, save=False).value
                fd.append(abs((plus - minus) / (2 * step) - exact) / abs(exact))
                rem.append(abs(plus - q.value - step * exact))
            orders = np.log(np.array(rem[:-1]) / rem[1:]) / np.log(steps[:-1] / steps[1:])
            print("OpenFWI complete gradient", seed, "FD", min(fd), "orders", orders[:4])
            self.assertTrue(np.any((np.array(fd[:-1]) < 1e-5) & (np.array(fd[1:]) < 1e-5)))
            good = (orders >= 1.8) & (orders <= 2.2)
            self.assertTrue(np.any(good[:-1] & good[1:]))
        result = projected_gradient(stream, theta, iterations=2, max_forward=8)
        self.assertLess(result.history[-1].objective, result.history[0].objective)
        self.assertEqual(result.recomputation_forwards, result.adjoint_calls)

    def test_configuration_memory_and_hard_min(self):
        s = OpenFWIAcousticSolver.flatvel_a()
        self.assertEqual(s.data_shape, (5, 1000, 70))
        np.testing.assert_array_equal(s.receivers_zx[:, 1], np.arange(70))
        np.testing.assert_array_equal(s.sources_zx[:, 1], [0, 17, 34, 52, 69])
        legacy = OpenFWIAcousticSolver.legacy_flatvel_a()
        np.testing.assert_array_equal(
            OpenFWIAcousticSolver.phase4_flatvel_a().receivers_zx, legacy.receivers_zx
        )
        np.testing.assert_array_equal(
            legacy.receivers_zx - s.receivers_zx, np.tile([0, 1], (70, 1))
        )
        self.assertLess(s.shot_storage_mb, 768)
        self.assertGreater(s.storage_mb, 768)
        with self.assertRaises(MemoryError):
            s.forward(np.full(s.grid.shape, 2000.0**-2), save=True)
        with self.assertRaises(AttributeError):
            s.dt = 0.2
        with self.assertRaises(ValueError):
            s.beta_profile.setflags(write=True)
        r = tiny(hard_min_replay=True)
        m = np.full(r.grid.shape, 2000.0**-2)
        f = r.forward(m, save=True)
        with self.assertRaises(ValueError):
            r.adjoint(f, f.data)
        with self.assertRaises(ValueError):
            OpenFWIAcousticSolver(
                Grid(4, 5, 10.0, 10.0, 3),
                dt=0.01,
                nt=8,
                sources_zx=[[0, 0]],
                receivers_zx=[[0, 0]],
                wavelet=np.ones(8),
                max_velocity=3300,
                min_velocity=1500,
                reflection=0.8,
            )
