#!/usr/bin/env python3
"""Plot the number of flipped bits within an erroneous int16 value."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_benchmark_labels import benchmark_label_from_context, voltage_label_from_context
from plots_cleanup_v1.plot_memory_input_distribution_bitflips import (
    input_distribution_from_context,
)


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"),
    )


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return (0, float(match.group(0))) if match else (1, str(value))


def display_voltage(value: object) -> str:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return f"{float(match.group(0)):g}V" if match else str(value)


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def read_histograms(processed_root: Path, args: argparse.Namespace):
    import pandas as pd
    import pyarrow.parquet as pq

    benchmark_pattern = re.compile(args.benchmark_regex)
    voltage_filter = set(args.voltage) if args.voltage else None
    input_filter = set(args.input_distribution) if args.input_distribution else None
    frames = []
    missing_summaries = 0

    for metadata_path in sorted(processed_root.rglob("metadata.json")):
        if "__reference__" in metadata_path.parent.name:
            continue
        if not (metadata_path.parent / "_SUCCESS").exists():
            continue
        summary_path = metadata_path.parent / "bitflip_count_summary.parquet"
        if not summary_path.exists():
            missing_summaries += 1
            continue

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        benchmark = str(benchmark_label_from_context(context, metadata))
        if not benchmark_pattern.search(benchmark):
            continue
        compute_repeat = int(
            context.get("directory_compute_repeat", context.get("compute_repeat", 0))
        )
        if args.compute_repeat is not None and compute_repeat != args.compute_repeat:
            continue
        input_distribution = input_distribution_from_context(context, metadata)
        if input_filter is not None and input_distribution not in input_filter:
            continue
        voltage = str(voltage_label_from_context(context, metadata))
        if voltage_filter is not None and voltage not in voltage_filter:
            continue

        frame = pq.read_table(
            summary_path,
            columns=["bitflip_count", "sample_count"],
        ).to_pandas()
        if (frame["bitflip_count"] > args.data_bits).any():
            raise ValueError(
                f"bit-flip counts exceed the configured {args.data_bits}-bit width "
                f"in {summary_path}"
            )
        frame["benchmark"] = benchmark
        frame["voltage"] = voltage
        frame["compute_repeat"] = compute_repeat
        frame["input_distribution"] = input_distribution
        frames.append(frame)

    if not frames:
        detail = (
            f"; {missing_summaries} completed experiments lack "
            "bitflip_count_summary.parquet and must be reprocessed"
            if missing_summaries
            else ""
        )
        raise FileNotFoundError(f"no matching exact bit-flip-count summaries found{detail}")
    return pd.concat(frames, ignore_index=True)


def aggregate_histograms(frame, data_bits: int):
    import numpy as np
    import pandas as pd

    grouped = (
        frame.groupby(["voltage", "bitflip_count"], as_index=False)["sample_count"]
        .sum()
        .astype({"bitflip_count": int, "sample_count": "int64"})
    )
    voltages = sorted(grouped["voltage"].unique().tolist(), key=voltage_sort_key)
    complete = pd.MultiIndex.from_product(
        [voltages, range(1, data_bits + 1)], names=["voltage", "bitflip_count"]
    ).to_frame(index=False)
    grouped = complete.merge(grouped, how="left").fillna({"sample_count": 0})
    grouped["sample_count"] = grouped["sample_count"].astype("int64")
    totals = grouped.groupby("voltage")["sample_count"].transform("sum")
    grouped["probability"] = np.divide(
        grouped["sample_count"],
        totals,
        out=np.zeros(len(grouped), dtype=float),
        where=totals.to_numpy() > 0,
    )
    # Integer Hamming-distance bins have unit width, so PDF density equals mass / 1.
    grouped["density"] = grouped["probability"]
    grouped["total_erroneous_samples"] = totals.astype("int64")
    return grouped, voltages


def plot_histogram(
    path: Path,
    summary,
    voltages: list[str],
    data_bits: int,
    datatype_label: str,
    log_y: bool,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white", context="paper")
    plt.rcParams["font.family"] = "Serif"
    colors = sns.color_palette("YlGnBu", n_colors=max(3, len(voltages) + 1))[1:]
    fig, axes = plt.subplots(
        1,
        len(voltages),
        figsize=(max(4.0, 2.0 * len(voltages)), 2.6),
        sharex=True,
        sharey=False,
        squeeze=False,
    )

    for index, voltage in enumerate(voltages):
        ax = axes[0, index]
        rows = summary[summary["voltage"] == voltage]
        ax.bar(
            rows["bitflip_count"],
            rows["density"],
            width=0.82,
            color=colors[index],
            edgecolor="black",
            linewidth=0.35,
        )
        ax.set_title(display_voltage(voltage), fontweight="bold")
        ax.set_xlim(0.45, data_bits + 0.55)
        x_ticks = [1, 4, 8, 12, 16] if data_bits == 16 else [1, 8, 16, 24, 32]
        ax.set_xticks(x_ticks)
        ax.tick_params(axis="x", labelrotation=0, length=2)
        ax.grid(True, axis="y", linestyle="--")
        ax.grid(False, axis="x")
        if log_y:
            ax.set_yscale("log")

    fig.supxlabel(
        f"Bit Flips per Erroneous {datatype_label} Value",
        fontsize=10,
        fontweight="bold",
    )
    fig.supylabel("Density", x=-0.015, fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.25, top=0.86, wspace=0.30)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser(
    default_data_bits: int = 16,
    default_datatype_label: str = "int16",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_root")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--compute-repeat", type=int, default=512)
    parser.add_argument("--input-distribution", action="append")
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument("--data-bits", type=int, choices=(16, 32), default=default_data_bits)
    parser.add_argument("--datatype-label", default=default_datatype_label)
    parser.add_argument(
        "--output-name",
        default=None,
    )
    parser.add_argument(
        "--csv-name",
        default=None,
    )
    return parser


def main(
    default_data_bits: int = 16,
    default_datatype_label: str = "int16",
) -> int:
    args = build_parser(default_data_bits, default_datatype_label).parse_args()
    if args.voltage_count <= 0:
        raise ValueError("--voltage-count must be positive")
    configure_matplotlib()
    frame = read_histograms(Path(args.processed_root).expanduser().resolve(), args)
    summary, voltages = aggregate_histograms(frame, args.data_bits)
    if not args.voltage:
        voltages = voltages[: args.voltage_count]
        summary = summary[summary["voltage"].isin(voltages)].copy()
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_prefix = safe_filename(args.datatype_label).lower()
    output_name = args.output_name or f"{output_prefix}_bitflip_count_histogram_by_voltage.pdf"
    csv_name = args.csv_name or f"{output_prefix}_bitflip_count_histogram_by_voltage.csv"
    output_path = plots_dir / output_name
    csv_path = plots_dir / "csv" / csv_name
    plot_histogram(
        output_path,
        summary,
        voltages,
        args.data_bits,
        args.datatype_label,
        args.log_y,
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")

    benchmark_dir_name = f"{output_prefix}_bitflip_count_histograms_by_benchmark"
    benchmark_output_dir = plots_dir / benchmark_dir_name
    benchmark_csv_dir = plots_dir / "csv" / benchmark_dir_name
    benchmark_count = 0
    for benchmark in sorted(frame["benchmark"].unique().tolist()):
        benchmark_frame = frame[frame["benchmark"] == benchmark]
        benchmark_summary, benchmark_voltages = aggregate_histograms(
            benchmark_frame, args.data_bits
        )
        if not args.voltage:
            benchmark_voltages = [
                voltage for voltage in voltages if voltage in set(benchmark_voltages)
            ]
            benchmark_summary = benchmark_summary[
                benchmark_summary["voltage"].isin(benchmark_voltages)
            ].copy()
        if not benchmark_voltages:
            continue
        benchmark_id = safe_filename(benchmark)
        benchmark_path = benchmark_output_dir / f"{benchmark_id}.pdf"
        benchmark_csv_path = benchmark_csv_dir / f"{benchmark_id}.csv"
        plot_histogram(
            benchmark_path,
            benchmark_summary,
            benchmark_voltages,
            args.data_bits,
            args.datatype_label,
            args.log_y,
        )
        benchmark_csv_path.parent.mkdir(parents=True, exist_ok=True)
        benchmark_summary.to_csv(benchmark_csv_path, index=False)
        print(f"Wrote: {benchmark_path}")
        print(f"Wrote: {benchmark_csv_path}")
        benchmark_count += 1
    print(
        f"Completed: {len(voltages)} voltages, "
        f"{benchmark_count} benchmarks, "
        f"{int(summary['sample_count'].sum())} erroneous {args.datatype_label} samples"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
