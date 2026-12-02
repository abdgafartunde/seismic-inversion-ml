# Running the verification suite

From the repository root with the project installed, run

```sh
python -m unittest discover -s tests -v
```

The tests generate small wavefields, gathers and velocity models on the CPU. The core suite checks wave propagation, tangent and adjoint identities, preprocessing, objective gradients, constrained inversion, and data and model metrics. The OpenFWI checks exercise both the recording geometry and the derivatives of the numerical wave solver. The robustness tests cover zero-mean noise on retained shots, missing shots in the surface-velocity estimate, and gradients of the anchored objective.

Installing the optional Devito, SciPy, Numba and PyTorch dependencies enables their corresponding tests. The test runner reports each unavailable dependency as a skip. The learning tests use temporary synthetic data and CPU inference to verify checkpoint loading and normalization. For a full reconstruction with plots, follow the [CPU tutorial](../README.md).
