# Data and attribution

The CPU tutorial generates its own velocity model, acquisition and observations. It runs with the example dependencies and requires no data download. The benchmark uses two independently distributed OpenFWI datasets. FlatVel-A contains horizontally layered models, and CurveVel-A contains curved layers. Both consist of synthetic acoustic recordings. [CPU tutorial](../examples/README.md) · [OpenFWI dataset catalogue and downloads](https://openfwi-lanl.github.io/docs/data.html)

## Reading a benchmark case

Keep the gather and velocity files for each family together beneath that family's directory. For shard 49, the pair is `data/data49.npy` and `model/model49.npy`. The two arrays have shapes `(500, 5, 1000, 70)` and `(500, 1, 70, 70)`. A gather is ordered by shot, time and receiver. A velocity image is ordered by depth and horizontal distance, with 10 m spacing on both axes. Each row in one file corresponds to the same row in the other.

To verify the acquisition, run the following from the directory containing your downloaded `CurveVel-A` folder, using a Python environment with the toolkit installed. The example uses row 13 of shard 49 and simulates the full recording. Its expected relative waveform error is approximately 0.00309%.

```python
from pathlib import Path

import numpy as np

from seismic_inversion_ml.physics.openfwi import OpenFWIAcousticSolver

root = Path("CurveVel-A")
gathers = np.load(root / "data/data49.npy", mmap_mode="r", allow_pickle=False)
models = np.load(root / "model/model49.npy", mmap_mode="r", allow_pickle=False)
observed = gathers[13].astype(np.float64)
velocity = models[13, 0].astype(np.float64)

solver = OpenFWIAcousticSolver.vel_a()
predicted = solver.forward_shotwise(velocity**-2).data
relative_error = np.linalg.norm(predicted - observed) / np.linalg.norm(observed)
print(f"Full-record waveform error: {100 * relative_error:.5f}%")
```

## Training and evaluation splits

OpenFWI lists shards 1–48 for training and 49–60 for held-out evaluation in each Vel-A family. The upstream lists label the second group `val`. For this toolkit's comparisons, the 2,000 training examples and separate 250 examples used to select checkpoints came from FlatVel-A shards 1–5. The 64-model recording-window assessment used unseen rows from FlatVel-A shard 49. The curved-layer comparison used rows 13, 137, 287 and 453 of CurveVel-A shard 49, with rows 0 and 1 reserved for acquisition calibration. All row indices are zero-based. [Official file lists](https://github.com/lanl/OpenFWI/tree/main/split_files) · [Benchmark evidence](../benchmarks/README.md)

The repository distributes source code and numerical results. To run learned inference or recreate a particular hybrid reconstruction, supply the corresponding trained checkpoint with its saved normalization and the matching input gather. Raw OpenFWI shards are available from the authors. This toolkit's evaluated network weights are separate from the published source. [Installation](../README.md) · [Inference interface](METHODS.md)

## Attribution and terms

The OpenFWI authors are Chengyuan Deng, Shihang Feng, Hanchen Wang, Xitong Zhang, Peng Jin, Yinan Feng, Qili Zeng, Yinpeng Chen and Youzuo Lin. Cite their NeurIPS 2022 dataset paper when using the benchmark. The catalogue lists the OpenFWI data under Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International. The toolkit's original source code is distributed under the MIT license. [Dataset paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/27d3ef263c7cb8d542c4f9815a49b69b-Abstract-Datasets_and_Benchmarks.html) · [Dataset catalogue](https://openfwi-lanl.github.io/docs/data.html) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Toolkit license](../LICENSE)
