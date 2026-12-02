"""Recalculate benchmark summaries from physical-unit measurements using the standard library."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


def show_means(label, rows, fields):
    values = [fmean(row[field] for row in rows) * scale for field, scale in fields]
    print(label, *(f"{value:.2f}" for value in values), sep="  ")


def main():
    data = json.loads(Path(__file__).with_name("measurements.json").read_text())
    cpu = data["synthetic_cpu"]["velocity_mae_m_s"]
    print("CPU example, velocity MAE (m/s):")
    for name, value in cpu.items():
        print(f"{name}  {value:.2f}")

    waves = data["full_record_waveform"]
    passed = sum(
        row["relative_l2"] <= 0.001
        and row["cosine"] >= 0.9999
        and row["median_absolute_peak_lag_samples"] <= 1
        for row in waves
    )
    largest = 100 * max(row["relative_l2"] for row in waves)
    print(f"\nFull-record waveforms: {passed}/{len(waves)} passed, maximum {largest:.5f}%")
    print(dict(Counter(row["family"] for row in waves)))

    flat = data["flat_training_window"]
    seeds_by_case = defaultdict(dict)
    for row in flat:
        case = seeds_by_case[row["id"]]
        if row["seed"] in case:
            raise ValueError("duplicate training window result")
        case[row["seed"]] = row["early_training_mae_m_s"] - row["full_training_mae_m_s"]
    if len(seeds_by_case) != 64 or any(
        set(case) != {17, 41, 73} for case in seeds_by_case.values()
    ):
        raise ValueError("expected 64 paired cases with three training seeds per case")
    print("\nFlat-layer learned inversion, velocity MAE and deep MAE (m/s):")
    for policy in ("full_training", "early_training"):
        show_means(policy, flat, [(policy + "_mae_m_s", 1), (policy + "_deep_mae_m_s", 1)])
    print("Cases improved:", sum(fmean(case.values()) < 0 for case in seeds_by_case.values()))

    print("\nFlat-layer classical inversion, velocity MAE (m/s):")
    reductions = defaultdict(dict)
    for model in ("unrestricted", "depth_profile"):
        subset = [
            row
            for row in data["flat_classical"]
            if row["model"] == model and row["policy"] == "practical_stopping"
        ]
        show_means(model, subset, [("mae_m_s", 1)])
        for row in subset:
            reductions[row["id"]][model] = row["mae_m_s"]
    gains = [r["unrestricted"] - r["depth_profile"] for r in reductions.values()]
    print("Cases improved:", sum(gain > 0 for gain in gains))
    print(f"Largest share of total improvement: {100 * max(gains) / sum(gains):.1f}%")

    print("\nCurveVel-A, velocity MAE and deep MAE (m/s), late waveform error (%):")
    curve = data["curved_transfer"]
    for method in ("classical", "learned", "hybrid", "early_trained_learned"):
        subset = [r for r in curve if r["method"] == method]
        show_means(
            method,
            subset,
            [("mae_m_s", 1), ("deep_mae_m_s", 1), ("late_waveform_relative_l2", 100)],
        )
    baseline = {(r["id"], r["seed"]): r["mae_m_s"] for r in curve if r["method"] == "learned"}
    hybrids = [r for r in curve if r["method"] == "hybrid"]
    print(
        "Hybrid seed–model pairs improved:",
        sum(r["mae_m_s"] < baseline[r["id"], r["seed"]] for r in hybrids),
    )

    for condition, noisy in [("clean", False), ("5% in-band noise", True)]:
        subset = [r for r in data["flat_layer_noise"] if bool(r["raw_noise_relative_l2"]) == noisy]
        print(f"\nFlatVel-A ({condition}), MAE (m/s), recall (%) and clean waveform error (%):")
        for name in ("learned", "hybrid", "projected_hybrid"):
            show_means(
                name,
                [r[name] for r in subset],
                [("mae_m_s", 1), ("interface_recall", 100), ("clean_waveform_relative_l2", 100)],
            )
        print(
            "Projected hybrid cases improved over learned:",
            sum(r["projected_hybrid"]["mae_m_s"] < r["learned"]["mae_m_s"] for r in subset),
        )


if __name__ == "__main__":
    main()
