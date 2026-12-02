# Reconstruct a velocity model on a CPU

The example simulates waves in a known layered model, adds noise to the receiver traces and tries to recover the model by fitting those traces. The default survey has receivers near the top and bottom. The grid used to generate the observations is finer than the grid used for inversion.

From a source checkout or an extracted source archive, install the example dependencies and choose a new output directory.

```sh
python -m pip install -e '.[examples]'
python examples/classical_fwi.py --config configs/classical_independent.json --output results/first-run
```

Open `results/first-run/comparison.png` to compare the known model, the uniform starting model and both final reconstructions. In the reference run, velocity mean absolute error fell from 172.91 m/s to 35.03 m/s with the highest frequency band alone and to 20.11 m/s with frequencies added progressively.

`summary.json` contains the model and waveform errors, optimizer histories, and source and configuration checksums. `arrays.npz` contains the model grids and seismograms. A successful run writes `{"status": "complete"}` to `run_status.json`. The tutorial runs with NumPy and Matplotlib on a CPU and generates all its own observations.

To study limited depth coverage, repeat the command with [the surface-only configuration](../configs/classical_surface.json) and a different output directory. The [learned and hybrid workflows](../scripts/README.md) use OpenFWI recordings. [Benchmark results](../docs/BENCHMARKS.md)
