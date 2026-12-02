"""Reproduce controlled CPU classical FWI comparisons from versioned JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from seismic_inversion_ml import __version__
from seismic_inversion_ml.data import layered_anomaly, relative_noise
from seismic_inversion_ml.evaluation import velocity_metrics, waveform_residual
from seismic_inversion_ml.inversion import (
    FAILURE_STATUSES,
    BandFilter,
    DataTransform,
    FWIObjective,
    Stage,
    prepare_multiscale,
    projected_gradient,
    run_prepared_multiscale,
    theta_to_velocity,
    validate_frequency_schedule,
    velocity_to_theta,
)
from seismic_inversion_ml.physics import AcousticSolver, Grid, ricker_wavelet

ROOT = Path(__file__).resolve().parents[1]


def build_solver(cfg, refine=1):
    g = cfg["grid"]
    p = g["padding"]
    grid = Grid(
        (g["nz"] - 1) * refine + 1,
        (g["nx"] - 1) * refine + 1,
        g["dz"] / refine,
        g["dx"] / refine,
        (p + 1) * refine - 1 if p else 0,
    )
    nt = (cfg["nt"] - 1) * refine + 1
    dt = cfg["dt_s"] / refine
    xs = np.linspace(0, grid.extent[0], cfg["receivers_per_line"])
    receivers = np.array([[x, z] for z in cfg["receiver_line_depths_m"] for x in xs])
    return AcousticSolver(
        grid,
        dt=dt,
        nt=nt,
        sources=cfg["sources_xz_m"],
        receivers=receivers,
        wavelet=ricker_wavelet(nt, dt, cfg["wavelet_hz"], delay=cfg["wavelet_delay_s"]),
        background_velocity=cfg["background_m_s"],
        max_velocity=cfg["velocity_bounds_m_s"][1],
        reflection=cfg["sponge_reflection"],
        space_order=cfg.get("space_order", 2),
        memory_limit_mb=cfg.get("memory_limit_mb", 768.0),
    )


def run(cfg):
    tic = time.perf_counter()
    solver = build_solver(cfg)
    grid = solver.grid
    c0 = cfg["background_m_s"]
    bounds = tuple(cfg["velocity_bounds_m_s"])
    stages = validate_frequency_schedule((Stage(**d) for d in cfg["stages"]), solver.nt, solver.dt)
    true = layered_anomaly(grid, background=c0, **cfg["model"])
    initial = np.full(grid.shape, c0)
    theta = velocity_to_theta(initial, c0)
    refinement = cfg["observation_refinement"]
    if not isinstance(refinement, int) or refinement not in (1, 2):
        raise ValueError("controlled examples support observation refinement 1 or 2")
    generator = solver if refinement == 1 else build_solver(cfg, refinement)
    truth_fine = layered_anomaly(generator.grid, background=c0, **cfg["model"])
    clean = generator.forward(truth_fine**-2).data[:, ::refinement, :]
    observed = relative_noise(clean, cfg["noise_relative_l2"], cfg["noise_seed"])
    reference_coarse = solver.forward(true**-2).data
    init_data = solver.forward(initial**-2).data
    preprocess = cfg["preprocessing"]
    opts = cfg["optimizer"]
    prepared = prepare_multiscale(
        solver,
        observed,
        theta,
        stages,
        reference_velocity=c0,
        velocity_bounds=bounds,
        reference_model=theta,
        wavefield_mode=cfg.get("wavefield_mode", "auto"),
        **preprocess,
        **opts,
    )
    final_band = stages[-1]
    common = DataTransform(
        observed, solver.dt, high_hz=final_band.high_hz, low_hz=final_band.low_hz, **preprocess
    )
    single_obj = FWIObjective(
        solver,
        observed,
        common,
        reference_velocity=c0,
        velocity_bounds=bounds,
        reference_model=theta,
        alpha=final_band.alpha,
        wavefield_mode=cfg.get("wavefield_mode", "auto"),
    )
    max_forward = sum(s.max_forward for s in stages)
    max_adjoint = sum(s.iterations + 1 for s in stages)
    # Report, rather than hide, frequency resolution and the energy actually
    # present in the observed pass bands. Padding is not extra resolution.
    stage_diagnostics = []
    for stage in stages:
        filt = BandFilter(solver.nt, solver.dt, low_hz=stage.low_hz, high_hz=stage.high_hz)
        windowed = common.taper * observed
        stage_diagnostics.append(
            {
                "high_hz": stage.high_hz,
                "nyquist_hz": 0.5 / solver.dt,
                "joint_record_frequency_spacing_hz": 1 / (solver.nt * solver.dt),
                "points_per_wavelength_at_lower_velocity_bound": bounds[0]
                / (max(grid.dx, grid.dz) * stage.high_hz)
                if stage.high_hz
                else None,
                "filtered_windowed_observation_l2_fraction": float(
                    np.linalg.norm(filt.apply(windowed)) / np.linalg.norm(windowed)
                ),
            }
        )
    setup_s = time.perf_counter() - tic
    t = time.perf_counter()
    single = projected_gradient(
        single_obj,
        theta,
        iterations=max_adjoint - 1,
        max_forward=max_forward,
        max_adjoint=max_adjoint,
        **opts,
    )
    single_time = time.perf_counter() - t
    t = time.perf_counter()
    continuation = run_prepared_multiscale(prepared, theta, **opts)
    continuation_time = time.perf_counter() - t
    multi = continuation[-1].result
    c_single = theta_to_velocity(single.theta, c0)
    c_multi = theta_to_velocity(multi.theta, c0)
    d_single = solver.forward(c_single**-2).data
    d_multi = solver.forward(c_multi**-2).data

    def summarize(c, d):
        return {
            "velocity": velocity_metrics(c, true),
            "raw_waveform": waveform_residual(d, observed),
            "common_band_relative_residual": float(np.linalg.norm(common.apply(d - observed))),
        }

    def hist(res):
        return [asdict(v) for v in res.history]

    schedule_completed = len(continuation) == len(stages) and all(
        s.result.status not in FAILURE_STATUSES for s in continuation
    )

    def outcome(res):
        return {
            "status": res.status,
            "failure_reason": res.failure_reason,
            "history": hist(res),
            "trials": [asdict(t) for t in res.trials],
            "forward_calls": res.forward_calls,
            "adjoint_calls": res.adjoint_calls,
            "wavefield_mode": res.wavefield_mode,
            "recomputation_forwards": res.recomputation_forwards,
        }

    summary = {
        "run_status": "complete"
        if schedule_completed and single.status not in FAILURE_STATUSES
        else "method_failure",
        "case": cfg["case"],
        "configuration": cfg,
        "setup_seconds": setup_s,
        "survey_shots": solver.n_shot,
        "cfl": solver.cfl,
        "space_order": solver.space_order,
        "one_shot_wavefield_mib": solver.shot_storage_mb,
        "saved_wavefield_mib": solver.storage_mb,
        "observation_grid": list(generator.grid.shape),
        "same_grid_inverse_crime": refinement == 1,
        "observation_noise_relative_actual": waveform_residual(observed, clean)["relative_l2"],
        "coarse_truth_discrepancy": waveform_residual(reference_coarse, clean)["relative_l2"],
        "budget": {
            "max_forward_per_method": max_forward,
            "max_adjoint_per_method": max_adjoint,
            "units": "whole-survey calls; common diagnostic solves excluded",
        },
        "frequency_diagnostics": stage_diagnostics,
        "initial": summarize(initial, init_data),
        "single_band": summarize(c_single, d_single)
        | {
            **outcome(single),
            "seconds": single_time,
        },
        "multiscale": summarize(c_multi, d_multi)
        | {
            "status": multi.status,
            "failure_reason": multi.failure_reason,
            "stages_attempted": len(continuation),
            "stages_completed": sum(s.result.status not in FAILURE_STATUSES for s in continuation),
            "schedule_completed": schedule_completed,
            "wavefield_mode": multi.wavefield_mode,
            "recomputation_forwards": sum(s.result.recomputation_forwards for s in continuation),
            "forward_calls": sum(s.result.forward_calls for s in continuation),
            "adjoint_calls": sum(s.result.adjoint_calls for s in continuation),
            "seconds": continuation_time,
            "stages": [
                {
                    "stage": asdict(s.stage),
                    **outcome(s.result),
                }
                for s in continuation
            ],
        },
    }
    arrays = {
        "truth": true,
        "initial": initial,
        "single": c_single,
        "multi": c_multi,
        "observed": observed,
        "clean": clean,
        "data_initial": init_data,
        "data_single": d_single,
        "data_multi": d_multi,
        "data_coarse_truth": reference_coarse,
    }
    return summary, arrays


def render(summary, arrays, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = summary["configuration"]
    g = cfg["grid"]
    x = (g["nx"] - 1) * g["dx"]
    z = (g["nz"] - 1) * g["dz"]
    extent = (-g["dx"] / 2, x + g["dx"] / 2, z + g["dz"] / 2, -g["dz"] / 2)
    vmin = min(float(np.min(arrays[k])) for k in ("truth", "initial", "single", "multi"))
    vmax = max(float(np.max(arrays[k])) for k in ("truth", "initial", "single", "multi"))
    error_max = max(float(np.max(np.abs(arrays[k] - arrays["truth"]))) for k in ("single", "multi"))
    fig, axes = plt.subplots(
        2, 4, figsize=(15, 8), layout="constrained", gridspec_kw={"height_ratios": [1, 1]}
    )
    detail = (
        "same-grid smoke case"
        if summary["same_grid_inverse_crime"]
        else f"refined-grid observations, {100 * cfg['noise_relative_l2']:g}% noise"
    )
    geometry = (
        "surface-only" if len(cfg["receiver_line_depths_m"]) == 1 else "top and bottom receivers"
    )
    fig.suptitle(
        ("Partial run | " if summary["run_status"] != "complete" else "")
        + "Classical acoustic FWI | "
        + detail
        + " | "
        + geometry,
        fontsize=15,
        fontweight="bold",
    )
    for ax, key, title in zip(
        axes[0],
        ("truth", "initial", "single", "multi"),
        ("True velocity", "Initial model", "Single highest band", "Low-to-high frequency"),
        strict=True,
    ):
        im = ax.imshow(
            arrays[key], extent=extent, vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal"
        )
        ax.set_title(title)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Depth (m)")
        ax.set_xlim(0, x)
        ax.set_ylim(z, 0)
        if key != "truth":
            m = summary[
                {"initial": "initial", "single": "single_band", "multi": "multiscale"}[key]
            ]["velocity"]["mae_m_s"]
            ax.set_title(f"{title}\nMAE {m:.1f} m/s")
    fig.colorbar(im, ax=axes[0].tolist(), location="right", label="Velocity (m/s)", shrink=0.78)
    for ax, key, title in zip(
        axes[1, :2], ("single", "multi"), ("Single-band error", "Multiscale error"), strict=True
    ):
        im_err = ax.imshow(
            arrays[key] - arrays["truth"],
            extent=extent,
            cmap="RdBu_r",
            vmin=-error_max,
            vmax=error_max,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Depth (m)")
        ax.set_xlim(0, x)
        ax.set_ylim(z, 0)
    fig.colorbar(
        im_err, ax=axes[1, :2].tolist(), location="right", label="Error (m/s)", shrink=0.78
    )
    ax = axes[1, 2]
    tt = np.arange(cfg["nt"]) * cfg["dt_s"]
    shot = min(1, arrays["observed"].shape[0] - 1)
    nr = cfg["receivers_per_line"]
    receiver = nr + nr // 2 if len(cfg["receiver_line_depths_m"]) > 1 else (3 * nr) // 4
    for key, label, style in [
        ("observed", "Observed", "k-"),
        ("data_initial", "Initial", "0.55"),
        ("data_single", "Single", "tab:orange"),
        ("data_multi", "Multiscale", "tab:blue"),
    ]:
        ax.plot(
            tt,
            arrays[key][shot, :, receiver],
            color=style if style != "k-" else "black",
            label=label,
            lw=1.1,
        )
    ax.set_title("One recorded trace")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure (model units)")
    ax.legend(fontsize=8)
    ax = axes[1, 3]
    h = summary["single_band"]["history"]
    ax.semilogy(
        [v["forward_calls"] for v in h],
        [v["objective"] / max(h[0]["objective"], np.finfo(float).tiny) for v in h],
        label="Highest band",
        color="0.25",
        linestyle="--",
    )
    offset = 0
    for stage in summary["multiscale"]["stages"]:
        h = stage["history"]
        ax.semilogy(
            [offset + v["forward_calls"] for v in h],
            [v["objective"] / max(h[0]["objective"], np.finfo(float).tiny) for v in h],
            label=f"≤{stage['stage']['high_hz']:g} Hz",
        )
        offset += stage["forward_calls"]
    ax.set_title("Within-stage objective reduction")
    ax.set_xlabel("Cumulative survey forwards")
    ax.set_ylabel("Objective / stage initial")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    phase = "configuration"
    (args.output / "run_status.json").write_text(json.dumps({"status": "running"}) + "\n")
    try:
        cfg = json.loads(args.config.read_text())
        phase = "simulation"
        summary, arrays = run(cfg)
        phase = "artifacts"
        write_artifacts(args, summary, arrays)
    except Exception as exc:
        failure = {
            "status": "failed",
            "phase": phase,
            "type": type(exc).__name__,
            "message": str(exc),
        }
        (args.output / "run_status.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise
    (args.output / "run_status.json").write_text(
        json.dumps({"status": summary["run_status"]}, indent=2) + "\n"
    )
    return 0 if summary["run_status"] == "complete" else 2


def git_provenance(root):
    # An extracted source archive may itself be inside an unrelated checkout.
    if not (root / ".git").exists():
        return None, None
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return revision, bool(status.strip())


def write_artifacts(args, summary, arrays):

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    src_files = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__)]
    revision, dirty = git_provenance(ROOT)
    summary["provenance"] = {
        "config_sha256": digest(args.config),
        "source_sha256": {str(p.resolve().relative_to(ROOT)): digest(p) for p in src_files},
        "git_revision": revision,
        "git_worktree_dirty": dirty,
        "package_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "precision": "float64 CPU",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    render(summary, arrays, args.output / "comparison.png")
    for method in ("initial", "single_band", "multiscale"):
        d = summary[method]
        print(
            method,
            "MAE",
            round(d["velocity"]["mae_m_s"], 3),
            "raw relative residual",
            round(d["raw_waveform"]["relative_l2"], 5),
            "common band",
            round(d["common_band_relative_residual"], 5),
            "forward",
            d.get("forward_calls"),
            "adjoint",
            d.get("adjoint_calls"),
            "status",
            d.get("status"),
        )
    print("Output:", args.output)


if __name__ == "__main__":
    raise SystemExit(main())
