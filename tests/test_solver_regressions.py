"""Solver, optimization and CPU example regression tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_physics import tiny_solver

from examples.classical_fwi import git_provenance
from seismic_inversion_ml.data import OPENFWI_VEL_SPEC
from seismic_inversion_ml.inversion import (
    DataTransform,
    FWIObjective,
    Stage,
    multiscale_inversion,
    projected_gradient,
)
from seismic_inversion_ml.physics import AcousticSolver, Grid, laplacian


def problem(**options):
    solver = tiny_solver(nt=147, space_order=4, **options)
    ref = np.ones(solver.grid.shape)
    truth = ref.copy()
    truth[4:9, 4:12] = 0.82
    obs = solver.forward(truth / 2000.0**2).data
    return solver, ref, obs


def objective(solver, ref, obs, mode="auto"):
    return FWIObjective(
        solver,
        obs,
        DataTransform(obs, solver.dt, high_hz=25, balance=True),
        reference_velocity=2000,
        velocity_bounds=(1600, 3000),
        reference_model=ref,
        alpha=0.02,
        wavefield_mode=mode,
    )


class RevisionTests(unittest.TestCase):
    def test_tutorial_provenance_in_source_archive_and_without_git(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("subprocess.check_output", side_effect=FileNotFoundError) as git:
                self.assertEqual(git_provenance(root), (None, None))
                git.assert_not_called()
                (root / ".git").mkdir()
                self.assertEqual(git_provenance(root), (None, None))
                git.assert_called_once()

    def test_configuration_and_ownership(self):
        s, ref, obs = problem()
        obj = objective(s, ref, obs)
        e = obj.evaluate(ref)
        for instance, name, replacement in [
            (s, "dt", 0.004),
            (s, "eta", np.zeros_like(s.eta)),
            (s.sources, "coordinates", None),
            (obj, "alpha", 3),
            (obj.transform, "gain", 3),
        ]:
            with self.assertRaises(AttributeError):
                setattr(instance, name, replacement)
        for a in (
            s.eta,
            s.wavelet,
            s.sources.coordinates,
            e.forward.model,
            e.forward.data,
            e.forward.states,
        ):
            with self.assertRaises(ValueError):
                a.setflags(write=True)
        with self.assertRaises(ValueError):
            s.single_shot(0).adjoint(e.forward, obs[:1])
        with self.assertRaises(ValueError):
            s.forward(ref.astype(complex) / 2000**2)
        with self.assertRaises(ValueError):
            FWIObjective(
                s,
                obs * 2,
                obj.transform,
                reference_velocity=2000,
                velocity_bounds=(1600, 3000),
                reference_model=ref,
            )

    def test_fourth_order_matrix_and_convergence(self):
        rng = np.random.default_rng(89)
        for nz, nx in ((2, 2), (3, 5), (5, 7)):
            dx, dz = 7.0, 11.0

            def matrix(n, h):
                a = (-2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)) / h**2
                return a, a - h**2 / 12 * (a @ a)

            for order, (z, x) in zip(
                (2, 4), zip(matrix(nz, dz), matrix(nx, dx), strict=True), strict=True
            ):
                L = np.kron(z, np.eye(nx)) + np.kron(np.eye(nz), x)
                f = rng.normal(size=(nz, nx))
                np.testing.assert_allclose(
                    laplacian(f, dx, dz, order).ravel(), L @ f.ravel(), atol=1e-15
                )
                self.assertTrue(np.all(np.linalg.eigvalsh(L) < 0))
        errors = []
        for n in (15, 31, 63):
            h = 1 / (n + 1)
            p = np.sin(np.pi * h * np.arange(1, n + 1))
            f = np.outer(p, p)
            errors.append(
                np.linalg.norm(laplacian(f, h, h, 4) + 2 * np.pi**2 * f) / np.linalg.norm(f)
            )
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        print("Fourth-order spatial rates:", orders)
        self.assertTrue(np.all(orders > 3.8))

    def test_independent_dense_forward_and_adjoint(self):
        rng = np.random.default_rng(552)
        for order in (2, 4):
            for pad in (0, 1, 2):
                grid = Grid(3, 4, 12.0, 10.0, pad)
                nt, dt = 9, 0.001
                wavelet = rng.normal(size=nt)
                wavelet[0] = 0
                solver = AcousticSolver(
                    grid,
                    dt=dt,
                    nt=nt,
                    sources=[[10, 12]],
                    receivers=[[0, 0], [20, 12], [30, 24]],
                    wavelet=wavelet,
                    background_velocity=2000,
                    max_velocity=3000,
                    space_order=order,
                )
                m = rng.uniform(1800, 2500, size=grid.shape) ** -2
                result = solver.forward(m, save=True)
                nz, nx = grid.padded_shape
                n = nz * nx

                def axis_operator(count, h, order=order):
                    l2 = (-2 * np.eye(count) + np.eye(count, k=1) + np.eye(count, k=-1)) / h**2
                    return l2 if order == 2 else l2 - h**2 / 12 * (l2 @ l2)

                L = np.kron(axis_operator(nz, grid.dz), np.eye(nx)) + np.kron(
                    np.eye(nz), axis_operator(nx, grid.dx)
                )
                padded = np.full((nz, nx), 2000.0**-2)
                padded[grid.physical] = m
                M = np.diag(padded.ravel() / dt**2)
                H = np.diag(solver.eta.ravel() / (2 * dt))
                A = np.zeros(((nt - 2) * n, (nt - 2) * n))
                rhs = np.zeros((nt - 2, n))
                for k in range(nt - 2):
                    sl = slice(k * n, (k + 1) * n)
                    A[sl, sl] = M + H
                    if k >= 1:
                        A[sl, slice((k - 1) * n, k * n)] = -2 * M - L
                    if k >= 2:
                        A[sl, slice((k - 2) * n, (k - 1) * n)] = M - H
                    rhs[k, (pad + 1) * nx + pad + 1] = wavelet[k + 1] / (grid.dx * grid.dz)
                U = np.zeros((nt, n))
                U[2:] = np.linalg.solve(A, rhs.ravel()).reshape(nt - 2, n)
                np.testing.assert_allclose(
                    result.states[:, 0].reshape(nt, n), U, rtol=1e-12, atol=1e-12
                )
                receiver_nodes = [
                    pad * nx + pad,
                    (pad + 1) * nx + pad + 2,
                    (pad + 2) * nx + pad + 3,
                ]
                np.testing.assert_allclose(
                    result.data[0], U[:, receiver_nodes], rtol=1e-12, atol=1e-12
                )
                y = rng.normal(size=result.data.shape)
                q = np.zeros_like(U)
                q[:, receiver_nodes] = y[0]
                lagrange = np.linalg.solve(A.T, q[2:].ravel()).reshape(nt - 2, n)
                dense_grad = -np.sum(lagrange * (U[2:] - 2 * U[1:-1] + U[:-2]) / dt**2, axis=0)
                dense_grad = dense_grad.reshape(nz, nx)[grid.physical]
                actual = solver.adjoint(result, y)
                rel = np.linalg.norm(actual - dense_grad) / np.linalg.norm(dense_grad)
                self.assertLess(rel, 1e-12)
                print(f"Dense order={order}, pad={pad}, adjoint relative discrepancy {rel:.3g}")

    def test_fourth_order_shotwise_gradient_and_budget(self):
        s, ref, obs = problem()
        full, stream = objective(s, ref, obs, "full"), objective(s, ref, obs, "shotwise")
        rng = np.random.default_rng(342)
        theta = ref + 0.03 * rng.normal(size=ref.shape)
        e1, e2 = full.evaluate(theta), stream.evaluate(theta)
        self.assertIsNone(e2.forward.states)
        self.assertAlmostEqual(e1.value, e2.value, places=13)
        g1, i1 = full.gradient(e1, illumination=True)
        g2, i2 = stream.gradient(e2, illumination=True)
        np.testing.assert_allclose(g1, g2, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(i1, i2, rtol=1e-12, atol=1e-14)
        h = rng.normal(size=theta.shape)
        h /= np.linalg.norm(h)
        fd = (
            stream.evaluate(theta + 1e-4 * h).value - stream.evaluate(theta - 1e-4 * h).value
        ) / 2e-4
        exact = np.vdot(g2, h)
        self.assertLess(abs(fd - exact) / abs(exact), 1e-5)
        print("Shotwise fourth-order directional error:", abs(fd - exact) / abs(exact))
        with self.assertRaises(ValueError):
            projected_gradient(stream, theta, max_forward=1)
        r = projected_gradient(stream, theta, iterations=3, max_forward=2)
        self.assertEqual((r.forward_calls, r.adjoint_calls, r.recomputation_forwards), (2, 1, 1))
        self.assertEqual(r.status, "evaluation_budget")
        limited, ref, obs = problem(memory_limit_mb=0.8)
        self.assertEqual(objective(limited, ref, obs).wavefield_mode, "shotwise")
        with self.assertRaises(MemoryError):
            objective(limited, ref, obs, "full")

    def test_all_stages_validated_before_forward(self):
        s, ref, obs = problem()
        kwargs = dict(reference_velocity=2000, velocity_bounds=(1600, 3000), reference_model=ref)
        with patch.object(
            AcousticSolver, "forward", side_effect=AssertionError("unexpected forward")
        ):
            with self.assertRaises(ValueError):
                multiscale_inversion(s, obs, ref, [Stage(20, 1, 3), Stage(600, 1, 3)], **kwargs)
            with self.assertRaises(ValueError):
                multiscale_inversion(
                    s,
                    obs,
                    ref,
                    [Stage(20, 1, 3), Stage(30, 1, 1)],
                    wavefield_mode="shotwise",
                    **kwargs,
                )

    def test_trial_and_failure_reporting(self):
        s, ref, obs = problem()
        obj = objective(s, ref, obs)
        result = projected_gradient(
            obj, ref, iterations=3, max_forward=12, max_change=100, max_backtracks=0, armijo=0.99
        )
        self.assertEqual(result.status, "line_search_failed")
        self.assertEqual(result.trials[-1].status, "armijo_rejected")
        self.assertIsNotNone(result.failure_reason)
        self.assertEqual(result.forward_calls, 2)
        self.assertEqual(result.trials[-1].forward_calls, 2)

    def test_openfwi_candidate_dimensions(self):
        spec = OPENFWI_VEL_SPEC
        s = spec.candidate_solver(2000)
        self.assertEqual(s.data_shape, (5, 1001, 70))
        self.assertEqual(s.grid.padded_shape, (310, 310))
        self.assertLess(s.shot_storage_mb, s.memory_limit_mb)
        self.assertGreater(s.storage_mb, s.memory_limit_mb)
        self.assertLess(s.cfl, 0.8)
        with self.assertRaises(MemoryError):
            s.forward(np.full(spec.grid.shape, 2000.0**-2), save=True)
        d = np.broadcast_to(np.arange(1001)[None, :, None], s.data_shape)
        np.testing.assert_array_equal(
            spec.align_recording(d, sample_start=1)[0, :, 0], np.arange(1, 1001)
        )
        with self.assertRaises(ValueError):
            spec.align_recording(d, sample_start=2)

    def test_cli_failure_record(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{")
            out = Path(tmp) / "output"
            result = subprocess.run(
                [
                    sys.executable,
                    str(root / "examples/classical_fwi.py"),
                    "--config",
                    str(path),
                    "--output",
                    str(out),
                ],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                json.loads((out / "run_status.json").read_text())["phase"], "configuration"
            )
