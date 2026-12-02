"""Train and evaluate a seismic velocity predictor from a paired dataset manifest."""

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from seismic_inversion_ml.data.normalization import Normalization
from seismic_inversion_ml.data.paired import PairedDataset, canonical_hash, sha256_file
from seismic_inversion_ml.learned.model import CompactInversionNet
from seismic_inversion_ml.learned.workflow import assess, device_for_training, overfit, train

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/manifests/flatvel_matched.json"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/learned_flatvel.json")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Override the training device in the configuration",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "runs": []}
    summary = a.output / "summary.json"

    def save():
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(summary)

    save()
    try:
        cfg = json.loads(a.config.read_text())
        manifest = json.loads(a.manifest.read_text())
        if cfg["manifest_sha256"] != canonical_hash(manifest):
            raise ValueError("manifest digest differs from the training configuration")
        if (
            cfg["dataset"] != manifest["dataset"]
            or cfg["selection_seed"] != manifest["selection_seed"]
            or list(cfg["velocity_bounds_m_s"]) != manifest["velocity_bounds_m_s"]
        ):
            raise ValueError("config and manifest differ")
        for role, key in (("development", "train_shards"), ("test", "test_shards")):
            actual = sorted(int(k) for k, v in manifest["shards"].items() if v["partition"] == role)
            if actual != sorted(cfg[key]):
                raise ValueError("manifest shard partition differs from frozen configuration")
        for split, key in (
            ("train", "training_samples"),
            ("validation", "validation_samples"),
            ("test", "test_samples"),
        ):
            if len(manifest["splits"][split]) != cfg[key]:
                raise ValueError("split count differs")
        for k in (
            "batch_size",
            "epochs",
            "overfit_samples",
            "overfit_steps",
            "max_wall_seconds_per_run",
        ):
            if not isinstance(cfg[k], int) or isinstance(cfg[k], bool) or cfg[k] < 1:
                raise ValueError("invalid positive integer " + k)
        if (
            cfg["overfit_samples"] > cfg["training_samples"]
            or len(set(cfg["training_seeds"])) != len(cfg["training_seeds"])
            or not cfg["training_seeds"]
        ):
            raise ValueError("invalid sample or seed request")
        if not 0 < cfg["learning_rate"] < 1 or not 0 < cfg["overfit_max_loss_ratio"] < 1:
            raise ValueError("invalid learning settings")
        report.update(
            {
                "config": cfg,
                "manifest_sha256": canonical_hash(manifest),
                "config_sha256": sha256_file(a.config),
                "source_sha256": {
                    str(p.relative_to(ROOT)): sha256_file(p)
                    for p in sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve()]
                },
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "platform": platform.platform(),
                "architecture": CompactInversionNet.architecture,
                "trainable_parameters": sum(p.numel() for p in CompactInversionNet().parameters()),
            }
        )
        requested = a.device or cfg["device"]
        if requested not in ("cpu", "cuda"):
            raise ValueError("choose cpu or cuda for training")
        device = torch.device("cpu") if requested == "cpu" else device_for_training(requested)
        report["device"] = str(device)
        start = time.perf_counter()
        ds = PairedDataset(a.dataset_root, manifest)
        report["audit"] = ds.audit()
        norm, mean = Normalization.fit(ds, record_nt=cfg.get("record_nt"))
        report["normalization"] = asdict(norm)
        report["data_preparation_seconds"] = time.perf_counter() - start
        np.save(a.output / "training_mean.npy", mean)
        report["overfit"] = overfit(ds, norm, cfg, a.output, device)
        save()
        if not report["overfit"]["passed"]:
            report["status"] = "overfit_gate_failed"
            save()
            return 2
        # Complete all validation-based checkpoint selections before any held-out assessment.
        for seed in cfg["training_seeds"]:
            report["runs"].append(train(ds, norm, cfg, a.output, device, seed))
            save()
        for run in report["runs"]:
            run["assessment"] = assess(ds, norm, mean, a.output, device, run)
            save()
        report["status"] = (
            "complete"
            if all(r["assessment"]["metrics"]["n_failed"] == 0 for r in report["runs"])
            else "assessment_failed"
        )
        save()
        return 0 if report["status"] == "complete" else 2
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
