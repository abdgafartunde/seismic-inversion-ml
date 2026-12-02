# Learned and hybrid inversion

These commands train a velocity predictor, apply it to a held-out seismic gather, and refine the prediction using full-waveform inversion. The example uses the OpenFWI Vel-A acquisition. For a CPU tutorial that generates its own data, see the [classical example](../examples/README.md).

## Train the predictor

From the repository root, install the optional dependencies in an activated Python environment. Training uses PyTorch. Hybrid refinement runs on the CPU with NumPy, SciPy and Numba.

```sh
python -m pip install -e '.[learned,fwi]'
```

Obtain the official FlatVel-A gather and velocity pairs for shards 1–5 and 49. Set `FLATVEL_ROOT` to the directory containing their `data/` and `model/` folders. The example below assumes the data are under `data/FlatVel-A`. The training command verifies the file sizes, hashes, array shapes and selected sample IDs. [Data access and attribution](../docs/DATA.md) · [Split manifest and file checksums](../data/manifests/flatvel_matched.json)

```sh
export FLATVEL_ROOT=data/FlatVel-A
python scripts/train_learned.py --dataset-root "$FLATVEL_ROOT" --output results/learned
```

The default recipe uses 2,000 training examples, 250 validation examples and 64 test examples. It fits normalization over the first 700 time samples of the training gathers and selects a checkpoint for each of three seeds by validation loss. The run writes `seed-17.pt`, `seed-41.pt`, `seed-73.pt`, `training_mean.npy` and a report with the held-out errors. Choose a new output directory for each command. [Training configuration](../configs/learned_flatvel.json)

For the full recipe, use a CUDA-capable PyTorch installation and allow several gigabytes of host memory for the training arrays. Each seed has a 900-second training limit. To run a smaller CPU experiment, supply an appropriately sized configuration and its matching manifest with `--config`, `--manifest` and `--device cpu`. The public manifest retains the original sample order, shard checksums and checkpoint identity. The commands generate new weights. Results can vary with the hardware and PyTorch version.

## Predict one velocity map

The first held-out case is row 269 of shard 49. Extract the raw five-shot gather and run inference on the CPU. A gather must have shape `(5, 1000, 70)`, with axes for shot, time and receiver. The checkpoint applies its training window and normalization automatically.

```sh
python - <<'PYTHON'
import os
from pathlib import Path
import numpy as np

shard = np.load(Path(os.environ["FLATVEL_ROOT"]) / "data/data49.npy", mmap_mode="r")
with Path("results/gather-269.npy").open("xb") as output:
    np.save(output, shard[269])
PYTHON
python scripts/predict_velocity.py --checkpoint results/learned/seed-17.pt \
  --manifest data/manifests/flatvel_matched.json --gather results/gather-269.npy \
  --output results/prediction-269
```

The output `velocity.npy` has shape `(1, 70, 70)`, with axes for channel, depth and horizontal distance and values in metres per second. The accompanying `summary.json` records the time window and hashes for the inputs and output. A compatible checkpoint that you already have can also be used.

## Refine the prediction

Use the same gather and the mean velocity from the training run. The initial model is the learned prediction. The regularizer uses a separate reference model built by calibrating the training mean to near-offset arrivals in the gather. The calibrated Vel-A solver fits the observed window at 8, 12 and 18 Hz. It requires the Vel-A source, receiver and sampling conventions. [Method details](../docs/METHODS.md)

```sh
NUMBA_NUM_THREADS=2 python scripts/refine_velocity.py --gather results/gather-269.npy \
  --prediction results/prediction-269 --training-mean results/learned/training_mean.npy \
  --output results/hybrid-269
```

The refinement allows up to 12 joint objective and gradient evaluations per frequency and budgets 1,024 MiB for saved wavefields. The first call also compiles the CPU kernels. `velocity.npy` contains the refined velocity in m/s. Inspect `summary.json` for the completion status, per-frequency stopping reasons, and relative waveform error before and after refinement. A smaller waveform error can accompany a larger velocity error at depth. [Benchmark results](../docs/BENCHMARKS.md)
