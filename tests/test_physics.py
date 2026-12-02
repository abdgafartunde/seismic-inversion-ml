"""Numerical verification of the forward and transpose wave operators."""

import unittest

import numpy as np

from seismic_inversion_ml.physics import AcousticSolver, Grid, PointMap, laplacian, ricker_wavelet


def tiny_solver(*, nt=147, damping=True, **options):
    dt = 0.001
    return AcousticSolver(
        Grid(12, 15, 12.0, 10.0, 4),
        dt=dt,
        nt=nt,
        sources=[[12.5, 13.0], [118.0, 14.0]],
        receivers=[
            [[21.3, 31.2], [90.2, 54.0], [140, 132]],
            [[18.2, 5.0], [87.4, 70.0], [0.0, 132]],
        ],
        wavelet=ricker_wavelet(nt, dt, 16.0, delay=0.065),
        background_velocity=2000,
        max_velocity=3200,
        damping=damping,
        **options,
    )


def dot_error(a, b, x, y):
    return abs(float(np.vdot(a, b) - np.vdot(x, y))) / (
        np.linalg.norm(a) * np.linalg.norm(b)
        + np.linalg.norm(x) * np.linalg.norm(y)
        + np.finfo(float).tiny
    )


def manufactured_errors():
    """Analytic sine eigenfunction × t³, exact starter; joint space/time refinement."""
    errors = []
    for n in (15, 31, 63):
        h = 1 / (n + 1)
        dt = h / 4
        nt = 2 * (n + 1) + 1
        grid = Grid(n, n, h, h)
        coord = np.arange(1, n + 1) * h
        shape = (np.sin(np.pi * coord)[:, None] * np.sin(np.pi * coord)[None, :])[None, :, :]
        # c=1, eta=0, q = (6t + 2*pi²*t³) sin(pi x) sin(pi z).
        solver = AcousticSolver(
            grid,
            dt=dt,
            nt=nt,
            sources=[[0, 0]],
            receivers=[[0, 0]],
            wavelet=np.zeros(nt),
            background_velocity=1,
            max_velocity=1,
        )

        def forcing(i, dt=dt, shape=shape):
            t = i * dt
            return (6 * t + 2 * np.pi**2 * t**3) * shape

        u = solver.propagate_distributed(
            np.ones(grid.shape),
            forcing,
            initial_zero=np.zeros_like(shape),
            initial_one=dt**3 * shape,
        )
        t = (np.arange(nt) * dt)[:, None, None, None]
        expected = t**3 * shape[None]
        errors.append(float(np.linalg.norm(u - expected) / np.linalg.norm(expected)))
    return errors


def propagation_metrics():
    """Homogeneous point-source direct arrivals and late reflections vs fine large domain."""
    nt, dt, c = 451, 0.001, 2000.0
    points = [[260.0, 150.0], [340.0, 150.0]]
    source = [[200.0, 150.0]]

    def gather(grid, dt, nt, damping):
        solver = AcousticSolver(
            grid,
            dt=dt,
            nt=nt,
            sources=source,
            receivers=points,
            wavelet=ricker_wavelet(nt, dt, 12.0, delay=0.12),
            background_velocity=c,
            max_velocity=c,
            damping=damping,
        )
        return solver.forward(np.full(grid.shape, c**-2)).data[0]

    coarse = Grid(31, 41, 10.0, 10.0, 16)
    sponge = gather(coarse, dt, nt, True)
    undamped = gather(coarse, dt, nt, False)
    # Fine, larger computational domain. Reflections from the exterior
    # cannot reach these receivers in the selected recording window.
    ref = gather(Grid(61, 81, 5.0, 5.0, 100), dt / 2, 2 * (nt - 1) + 1, False)[::2]
    direct = slice(70, 230)
    late = slice(250, None)
    norm = np.linalg.norm(ref[direct])
    direct_error = float(np.linalg.norm(sponge[direct] - ref[direct]) / norm)
    # Differential peak lag is more meaningful than a 2D absolute pulse peak.
    p = np.argmax(np.abs(sponge[direct]), axis=0) + direct.start
    q = np.argmax(np.abs(ref[direct]), axis=0) + direct.start
    return {
        "direct_relative_error": direct_error,
        "sponge_late_error": float(np.linalg.norm(sponge[late] - ref[late]) / norm),
        "undamped_late_error": float(np.linalg.norm(undamped[late] - ref[late]) / norm),
        "coarse_peak_lag_s": float((p[1] - p[0]) * dt),
        "fine_peak_lag_s": float((q[1] - q[0]) * dt),
        "geometric_lag_s": 0.04,
    }


class PhysicsTests(unittest.TestCase):
    def test_manufactured_second_order(self):
        errors = manufactured_errors()
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        print("V1 refinement relative errors:", errors, "orders:", orders.tolist())
        self.assertTrue(np.all(orders >= 1.8))

    def test_point_map_and_laplacian_transpose(self):
        grid = Grid(5, 8, 7.5, 10.0, 3)
        points = [[[2.1, 1.5], [70, 30], [2.1, 1.5]], [[0, 30], [34.7, 19.5], [70, 0]]]
        point = PointMap(grid, points)
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            field = rng.normal(size=(2, *grid.padded_shape))
            values = rng.normal(size=(2, 3))
            self.assertLess(
                dot_error(point.sample(field), values, field, point.scatter(values)), 1e-13
            )
            other = rng.normal(size=field.shape)
            self.assertLess(
                dot_error(
                    laplacian(field, grid.dx, grid.dz),
                    other,
                    field,
                    laplacian(other, grid.dx, grid.dz),
                ),
                1e-13,
            )
        self.assertTrue(np.allclose(point.sample(np.ones((2, *grid.padded_shape))), 1))
        self.assertAlmostEqual(float(np.sum(point.scatter(np.ones((2, 3))))), 6.0)

    def test_jacobian_adjoint_and_tangent(self):
        solver = tiny_solver()
        model = np.full(solver.grid.shape, 2000.0**-2)
        model[5:, :] *= 0.85
        result = solver.forward(model, save=True)
        errors = []
        for seed in (12, 23, 34):
            rng = np.random.default_rng(seed)
            dm = model * rng.normal(size=model.shape)
            y = rng.normal(size=solver.data_shape)
            y[:, -1] *= 3  # explicitly exercise final-sample contribution
            tangent = solver.linearized(result, dm)
            gradient = solver.adjoint(result, y)
            err = dot_error(tangent, y, dm, gradient)
            errors.append(err)
            self.assertGreater(np.linalg.norm(tangent), 1e-6)
            self.assertLess(err, 1e-8)
            eps = 2e-5
            finite_diff = (
                solver.forward(model + eps * dm).data - solver.forward(model - eps * dm).data
            ) / (2 * eps)
            self.assertLess(np.linalg.norm(finite_diff - tangent) / np.linalg.norm(tangent), 1e-6)
        print("V3 tangent/transpose normalized discrepancies:", errors)

    def test_forward_saved_and_unsaved_match(self):
        solver = tiny_solver()
        m = np.full(solver.grid.shape, 2000.0**-2)
        saved = solver.forward(m, save=True)
        plain = solver.forward(m)
        np.testing.assert_array_equal(saved.data, plain.data)
        np.testing.assert_array_equal(saved.states[:2], 0)
        for n in (0, 1, 2, solver.nt - 1):
            np.testing.assert_allclose(
                saved.data[:, n], solver.receivers.sample(saved.states[n]), rtol=0, atol=0
            )
        self.assertIsNone(plain.states)
        self.assertGreater(np.linalg.norm(saved.data), 0)
        with self.assertRaises(ValueError):
            solver.adjoint(plain, saved.data)
        with self.assertRaises(ValueError):
            tiny_solver().adjoint(saved, saved.data)

    def test_propagation_and_sponge(self):
        metrics = propagation_metrics()
        print("V2 propagation:", metrics)
        self.assertLess(metrics["direct_relative_error"], 0.16)
        self.assertLess(abs(metrics["coarse_peak_lag_s"] - metrics["fine_peak_lag_s"]), 0.0021)
        self.assertLess(abs(metrics["fine_peak_lag_s"] - metrics["geometric_lag_s"]), 0.005)
        self.assertLess(metrics["sponge_late_error"], metrics["undamped_late_error"])

    def test_discrete_energy_identity(self):
        grid = Grid(12, 17, 11.0, 9.0, 4)
        nt = 100
        dt = 0.001
        physical = np.full(grid.shape, 2000.0**-2)
        physical[4:9, 4:12] = 2400.0**-2
        m = grid.extend(physical, 2000.0**-2)
        rng = np.random.default_rng(700)
        initial = rng.normal(size=(1, *grid.padded_shape))
        next_level = initial + 0.15 * rng.normal(size=initial.shape)
        for damping in (False, True):
            solver = AcousticSolver(
                grid,
                dt=dt,
                nt=nt,
                sources=[[10, 10]],
                receivers=[[20, 20]],
                wavelet=np.zeros(nt),
                background_velocity=2000.0,
                max_velocity=2400.0,
                damping=damping,
            )
            u = solver.propagate_distributed(
                physical,
                lambda _: np.zeros_like(initial),
                initial_zero=initial,
                initial_one=next_level,
            )
            velocity = np.diff(u, axis=0) / dt
            energy = 0.5 * np.sum(m * velocity**2, axis=(1, 2, 3)) - 0.5 * np.sum(
                solver._lap(u[1:]) * u[:-1], axis=(1, 2, 3)
            )
            dissipated = np.sum(solver.eta * (u[2:] - u[:-2]) ** 2, axis=(1, 2, 3)) / (4 * dt)
            defect = np.max(abs(np.diff(energy) + dissipated)) / energy[0]
            self.assertGreater(float(np.min(energy)), 0.0)
            self.assertLess(defect, 1e-12)
            if damping:
                self.assertLess(energy[-1], 0.98 * energy[0])
            else:
                self.assertLess(np.max(abs(energy - energy[0])) / energy[0], 1e-12)
            print(
                f"V2 discrete energy damping={damping}: defect {defect:.3g}, final/initial {energy[-1] / energy[0]:.6g}"
            )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Grid(8, 0, 10, 10)
        with self.assertRaises(ValueError):
            PointMap(Grid(3, 3, 1, 1), [[[3.0, 1.0]]])
        args = dict(
            nt=5,
            dt=0.001,
            sources=[[0.0, 0.0]],
            receivers=[[1.0, 1.0]],
            wavelet=np.zeros(5),
            background_velocity=2000,
            max_velocity=3000,
        )
        with self.assertRaises(ValueError):
            AcousticSolver(Grid(8, 8, 2.0, 2.0), **args)
        with self.assertRaises(ValueError):
            AcousticSolver(Grid(8, 8, 10.0, 10.0), **(args | {"wavelet": np.ones(5)}))
        solver = AcousticSolver(Grid(8, 8, 10.0, 10.0), **args)
        for invalid in (
            np.zeros(solver.grid.shape),
            np.full(solver.grid.shape, 4000.0**-2),
            np.full(solver.grid.shape, np.nan),
        ):
            with self.assertRaises(ValueError):
                solver.forward(invalid)
        limited = AcousticSolver(Grid(8, 8, 10.0, 10.0), **args, memory_limit_mb=0.001)
        with self.assertRaises(MemoryError):
            limited.forward(np.full((8, 8), 2000.0**-2), save=True)


if __name__ == "__main__":
    unittest.main()
