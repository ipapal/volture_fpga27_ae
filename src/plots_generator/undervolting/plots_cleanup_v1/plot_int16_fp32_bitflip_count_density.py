#!/usr/bin/env python3
"""Compare erroneous-value bit-flip-count densities for int16 and FP32."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from plot_int16_bitflip_count_histogram import (
    configure_matplotlib,
    read_histograms,
    voltage_sort_key,
)


def load_datatype_frame(
    processed_root: str,
    *,
    data_bits: int,
    benchmark_regex: str,
    compute_repeat: int,
    input_distributions: list[str] | None,
    voltages: list[str] | None,
):
    selection = SimpleNamespace(
        benchmark_regex=benchmark_regex,
        compute_repeat=compute_repeat,
        input_distribution=input_distributions,
        voltage=voltages,
        data_bits=data_bits,
    )
    return read_histograms(Path(processed_root).expanduser().resolve(), selection)


def aggregate_density(frame, datatype: str, data_bits: int, voltages: list[str]):
    import numpy as np
    import pandas as pd

    selected = frame[frame["voltage"].isin(voltages)]
    counts = selected.groupby("bitflip_count")["sample_count"].sum()
    summary = pd.DataFrame({"bitflip_count": range(1, data_bits + 1)})
    summary["sample_count"] = (
        summary["bitflip_count"].map(counts).fillna(0).astype("int64")
    )
    total = int(summary["sample_count"].sum())
    if total == 0:
        raise ValueError(f"no erroneous {datatype} samples remain after filtering")
    summary["density"] = np.divide(summary["sample_count"], total)
    summary["total_erroneous_samples"] = total
    summary["datatype"] = datatype
    summary["voltage_count"] = len(voltages)
    summary["voltages"] = ",".join(voltages)
    return summary


def plot_comparison(path: Path, int16_summary, fp32_summary, log_y: bool) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    # colors = sns.color_palette("YlGnBu", n_colors=5)
    colors = sns.color_palette("bwr", n_colors=2)
    # panels = (
    #     ("int16", 16, int16_summary, colors[2]),
    #     ("FP32", 32, fp32_summary, colors[4]),
    # )
    panels = (
        ("int16", 16, int16_summary, colors[0], "xxx"),
        ("FP32", 32, fp32_summary, colors[1], "///"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 0.6), sharey=False)

    for ax, (label, data_bits, rows, color, hatch) in zip(axes, panels):
        ax.bar(
            rows["bitflip_count"],
            rows["density"],
            # width=0.82,
            width=1.0,
            color=color,
            edgecolor="black",
            hatch=hatch,
            linewidth=0.8,
        )
        ax.set_title(f"{label} Datatype", fontweight="bold")
        ax.set_xlim(0.45, data_bits + 0.55)
        ax.set_xticks(
            [1, 4, 8, 12, 16] if data_bits == 16 else [1, 8, 16, 24, 32]
        )
        ax.tick_params(axis="x", labelrotation=0, length=2)
        # ax.grid(True, axis="y", linewidth=0.4, linestyle="--")
        ax.grid(True, linestyle="--")
        # ax.grid(False, axis="x")
        if log_y:
            ax.set_yscale("log")

    # fig.supylabel("Density", x=0.015, fontsize=10, fontweight="bold")
    fig.supylabel("Density", fontweight="bold")
    # Position below the rendered tick labels with a fixed six-point gap.
    # A fixed figure-relative position overlaps ticks when figsize is short.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_bottom = min(
        tick.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
        for ax in axes
        for tick in ax.get_xticklabels()
        if tick.get_visible()
    )
    label_gap = (6.0 / 72.0) / fig.get_figheight()
    fig.supxlabel(
        "Bit Flips per Erroneous Value",
        y=tick_bottom - label_gap,
        va="top",
        fontweight="bold",
    )
    # fig.subplots_adjust(left=0.09, right=0.995, bottom=0.22, top=0.86, wspace=0.30)
    path.parent.mkdir(parents=True, exist_ok=True)
    # fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int16-processed", required=True)
    parser.add_argument("--fp32-processed", required=True)
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--int16-benchmark-regex", default=".*")
    parser.add_argument("--fp32-benchmark-regex", default=".*")
    parser.add_argument("--int16-compute-repeat", type=int, default=512)
    parser.add_argument("--fp32-compute-repeat", type=int, default=512)
    parser.add_argument("--int16-input-distribution", action="append")
    parser.add_argument("--fp32-input-distribution", action="append")
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument(
        "--output-name",
        default="int16_fp32_bitflip_count_density.pdf",
    )
    parser.add_argument(
        "--csv-name",
        default="int16_fp32_bitflip_count_density.csv",
    )
    return parser


def main() -> int:
    import pandas as pd

    args = build_parser().parse_args()
    if args.voltage_count <= 0:
        raise ValueError("--voltage-count must be positive")
    configure_matplotlib()
    int16_frame = load_datatype_frame(
        args.int16_processed,
        data_bits=16,
        benchmark_regex=args.int16_benchmark_regex,
        compute_repeat=args.int16_compute_repeat,
        input_distributions=args.int16_input_distribution,
        voltages=args.voltage,
    )
    fp32_frame = load_datatype_frame(
        args.fp32_processed,
        data_bits=32,
        benchmark_regex=args.fp32_benchmark_regex,
        compute_repeat=args.fp32_compute_repeat,
        input_distributions=args.fp32_input_distribution,
        voltages=args.voltage,
    )

    common_voltages = sorted(
        set(int16_frame["voltage"]) & set(fp32_frame["voltage"]),
        key=voltage_sort_key,
    )
    if args.voltage:
        missing = [voltage for voltage in args.voltage if voltage not in common_voltages]
        if missing:
            raise ValueError(f"voltage(s) not available for both datatypes: {', '.join(missing)}")
        voltages = args.voltage
    else:
        voltages = common_voltages[: args.voltage_count]
    if not voltages:
        raise ValueError("int16 and FP32 selections have no voltage levels in common")

    int16_summary = aggregate_density(int16_frame, "int16", 16, voltages)
    fp32_summary = aggregate_density(fp32_frame, "FP32", 32, voltages)
    summary = pd.concat([int16_summary, fp32_summary], ignore_index=True)
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_path = plots_dir / args.output_name
    csv_path = plots_dir / "csv" / args.csv_name
    plot_comparison(output_path, int16_summary, fp32_summary, args.log_y)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(f"Completed: {len(voltages)} matched voltage levels ({', '.join(voltages)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
