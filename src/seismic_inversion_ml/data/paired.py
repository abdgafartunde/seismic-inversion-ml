"""Paired, memory-mapped datasets and explicit train/validation/test manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

GATHER_SHAPE = (5, 1000, 70)
VELOCITY_SHAPE = (1, 70, 70)
OFFICIAL_SOURCE = "https://openfwi-lanl.github.io/docs/data.html"
SYNTHETIC = "synthetic-layered-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _safe_path(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    path = (root / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(root):
        raise ValueError("shard path must stay within dataset root")
    return path


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_pair(root, entry, verify_hash=True):
    result = []
    for key, shape in (("gather", GATHER_SHAPE), ("velocity", VELOCITY_SHAPE)):
        info = entry[key]
        path = _safe_path(root, info["path"])
        if verify_hash and (
            path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]
        ):
            raise ValueError(f"shard checksum/size mismatch: {info['path']}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            a.ndim != 4
            or a.shape[1:] != shape
            or a.dtype not in (np.dtype("float32"), np.dtype("float64"))
        ):
            raise ValueError(f"invalid {key} shape or dtype: {a.shape}, {a.dtype}")
        if list(a.shape) != info["shape"] or str(a.dtype) != info["dtype"]:
            raise ValueError("manifest and file metadata differ")
        result.append(a)
    if len(result[0]) != len(result[1]) or not len(result[0]):
        raise ValueError("paired shard sample count differs or is empty")
    return tuple(result)


def build_manifest(root, config):
    """Select IDs before learning, using actual local paired arrays and hashes."""
    root = Path(root)
    name = config["dataset"]
    if name not in ("FlatVel-A", SYNTHETIC):
        raise ValueError("unsupported dataset family")
    train_shards, test_shards = config["train_shards"], config["test_shards"]
    if (
        not train_shards
        or not test_shards
        or len(set(train_shards + test_shards)) != len(train_shards + test_shards)
    ):
        raise ValueError("shard partitions must be nonempty and disjoint")
    if name == "FlatVel-A" and (
        not all(1 <= s <= 48 for s in train_shards) or not all(49 <= s <= 60 for s in test_shards)
    ):
        raise ValueError("FlatVel-A shards must respect official train/test partitions")
    rng = np.random.default_rng(config["selection_seed"])
    shards, pools = {}, {"development": [], "test": []}
    for role, numbers in (("development", train_shards), ("test", test_shards)):
        for shard in numbers:
            _positive_int(shard, "shard number")
            entry = {"partition": role}
            for key, folder, prefix in (("gather", "data", "data"), ("velocity", "model", "model")):
                rel = f"{folder}/{prefix}{shard}.npy"
                path = _safe_path(root, rel)
                a = np.load(path, mmap_mode="r", allow_pickle=False)
                entry[key] = {
                    "path": rel,
                    "shape": list(a.shape),
                    "dtype": str(a.dtype),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            x, _ = _read_pair(root, entry, verify_hash=False)
            if name == "FlatVel-A" and len(x) != 500:
                raise ValueError("official FlatVel-A shard must have 500 paired rows")
            shards[str(shard)] = entry
            pools[role].extend(f"{shard}:{i}" for i in range(len(x)))
    n_train = _positive_int(config["training_samples"], "training_samples")
    n_val = _positive_int(config["validation_samples"], "validation_samples")
    n_test = _positive_int(config["test_samples"], "test_samples")
    if n_train + n_val > len(pools["development"]) or n_test > len(pools["test"]):
        raise ValueError("requested selection exceeds shard capacity")
    dev = rng.permutation(pools["development"])[: n_train + n_val].tolist()
    test = rng.permutation(pools["test"])[:n_test].tolist()
    manifest = {
        "schema": 1,
        "dataset": name,
        "source": OFFICIAL_SOURCE if name == "FlatVel-A" else "local reference synthetic generator",
        "license": "CC-BY-NC-SA-4.0" if name == "FlatVel-A" else "MIT",
        "selection_seed": config["selection_seed"],
        "velocity_units": "m/s",
        "gather_axes": ["shot", "time", "receiver"],
        "velocity_axes": ["channel", "depth", "distance"],
        "velocity_bounds_m_s": config["velocity_bounds_m_s"],
        "shards": shards,
        "splits": {"train": dev[:n_train], "validation": dev[n_train:], "test": test},
    }
    PairedDataset(root, manifest, verify_hash=False).audit()
    return manifest


class PairedDataset:
    """Read-only paired arrays; all split IDs verified before use."""

    def __init__(self, root, manifest, *, verify_hash=True):
        self.manifest = json.loads(json.dumps(manifest, allow_nan=False))
        if self.manifest["schema"] != 1 or self.manifest["dataset"] not in ("FlatVel-A", SYNTHETIC):
            raise ValueError("unsupported manifest")
        if (
            manifest["velocity_units"] != "m/s"
            or manifest["gather_axes"] != ["shot", "time", "receiver"]
            or manifest["velocity_axes"] != ["channel", "depth", "distance"]
        ):
            raise ValueError("manifest units or axis convention mismatch")
        self.bounds = tuple(float(v) for v in manifest["velocity_bounds_m_s"])
        if len(self.bounds) != 2 or not (0 < self.bounds[0] < self.bounds[1] < np.inf):
            raise ValueError("invalid velocity bounds")
        self.arrays = {}
        for shard, entry in self.manifest["shards"].items():
            if str(int(shard)) != shard or int(shard) <= 0:
                raise ValueError("invalid shard identity")
            if entry["partition"] not in ("development", "test"):
                raise ValueError("invalid shard partition")
            for key, folder, prefix in (("gather", "data", "data"), ("velocity", "model", "model")):
                if entry[key]["path"] != f"{folder}/{prefix}{shard}.npy":
                    raise ValueError("paired file names must match shard identity")
            if manifest["dataset"] == "FlatVel-A":
                valid = (
                    1 <= int(shard) <= 48
                    if entry["partition"] == "development"
                    else 49 <= int(shard) <= 60
                )
                if not valid:
                    raise ValueError("official split violation")
            self.arrays[shard] = _read_pair(root, entry, verify_hash=verify_hash)
            if manifest["dataset"] == "FlatVel-A" and len(self.arrays[shard][0]) != 500:
                raise ValueError("official shard must contain 500 rows")
        self.splits = {}
        seen = set()
        if set(manifest["splits"]) != {"train", "validation", "test"}:
            raise ValueError("three named splits required")
        for split, ids in manifest["splits"].items():
            if not ids:
                raise ValueError("empty split")
            for sample in ids:
                shard, row = self._parse(sample)
                if sample in seen:
                    raise ValueError("duplicate or overlapping sample IDs")
                seen.add(sample)
                partition = manifest["shards"][shard]["partition"]
                if partition != ("test" if split == "test" else "development"):
                    raise ValueError("sample in wrong partition")
                if row >= len(self.arrays[shard][0]):
                    raise ValueError("sample row outside shard")
            self.splits[split] = tuple(ids)

    @staticmethod
    def _parse(sample):
        shard, raw = sample.split(":")
        row = int(raw)
        if row < 0 or str(row) != raw:
            raise ValueError("invalid row identity")
        return shard, row

    def sample(self, sample_id):
        shard, row = self._parse(sample_id)
        x, v = self.arrays[shard]
        if row >= len(x):
            raise ValueError("sample row outside shard")
        x, v = np.array(x[row], dtype=np.float32), np.array(v[row], dtype=np.float32)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(v).all()
            or np.any(v < self.bounds[0])
            or np.any(v > self.bounds[1])
        ):
            raise ValueError(f"invalid sample: {sample_id}")
        return x, v

    def audit(self):
        """Verify only the frozen selected rows (full bytes hashed separately)."""
        for ids in self.splits.values():
            for sample_id in ids:
                self.sample(sample_id)
        return {split: len(ids) for split, ids in self.splits.items()}
