#!/usr/bin/env python3
"""Plot CDFs of the first array-wide bitflip iteration by voltage."""

from __future__ import annotations

import argparse
import csv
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
from plots_cleanup_v1.benchmark_labels import (
    BENCHMARK_GROUP_LINESTYLES,
    BENCHMARK_GROUP_MARKERS,
    benchmark_color_palette,
    benchmark_group,
    benchmark_legend_label,
)


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib")
    )


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    text = str(value)
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if match:
        return (0, float(match.group(0)))
    return (1, text)


def completed_metadata_paths(
    processed_root: Path, required_summary: str = "iteration_aie_by_aie.parquet"
) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / required_summary).exists()
        and "__reference__" not in path.parent.name
    )


def read_contexts(
    processed_root: Path,
    benchmark_regex: str,
    required_summary: str = "iteration_aie_by_aie.parquet",
) -> list[dict[str, object]]:
    pattern = re.compile(benchmark_regex)
    contexts = []
    for metadata_path in completed_metadata_paths(processed_root, required_summary):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        capture_metadata = metadata.get("metadata", {})
        benchmark = str(benchmark_label_from_context(context, metadata))
        if not pattern.search(benchmark):
            continue
        contexts.append(
            {
                "metadata_path": metadata_path,
                "experiment": str(metadata["experiment"]),
                "benchmark": benchmark,
                "legend_label": benchmark_legend_label(benchmark),
                "benchmark_group": benchmark_group(benchmark),
                "voltage": str(voltage_label_from_context(context, metadata)),
                "compute_repeat": int(
                    context.get("directory_compute_repeat", context.get("compute_repeat", 0))
                ),
                "seed": int(context.get("directory_seed", context.get("seed", 0))),
                "pl_iters": int(capture_metadata.get("pl_iters", 0)),
            }
        )
    return contexts


def select_voltages(contexts: list[dict[str, object]], args: argparse.Namespace) -> list[str]:
    available = sorted({str(context["voltage"]) for context in contexts}, key=voltage_sort_key)
    if args.voltage:
        missing = [voltage for voltage in args.voltage if voltage not in available]
        if missing:
            raise ValueError(f"requested voltage(s) not found: {', '.join(missing)}")
        return args.voltage
    if args.voltage_count > 0:
        return available[: args.voltage_count]
    return available


def read_lifetimes(
    contexts: list[dict[str, object]], selected_voltages: list[str], batch_size: int
) -> list[dict[str, object]]:
    import numpy as np
    import pyarrow.parquet as pq

    selected = set(selected_voltages)
    lifetime_rows: list[dict[str, object]] = []
    for context in contexts:
        if str(context["voltage"]) not in selected:
            continue
        pl_iters = int(context["pl_iters"])
        if pl_iters <= 0:
            raise ValueError(f"missing positive pl_iters in {context['metadata_path']}")

        first_failure = np.iinfo(np.int64).max
        parquet_path = Path(context["metadata_path"]).parent / "iteration_aie_by_aie.parquet"
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=[
                "host_run",
                "pl_iteration",
                "error_records",
            ],
        ):
            host_run = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pl_iteration = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            error_records = batch.column(2).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if len(error_records) == 0:
                continue
            flattened_iteration = host_run * pl_iters + pl_iteration + 1
            failed_mask = error_records > 0
            if np.any(failed_mask):
                first_failure = min(first_failure, int(flattened_iteration[failed_mask].min()))

        if first_failure != np.iinfo(np.int64).max:
            lifetime_rows.append(
                {
                    "experiment": context["experiment"],
                    "benchmark": context["benchmark"],
                    "legend_label": context["legend_label"],
                    "benchmark_group": context["benchmark_group"],
                    "voltage": context["voltage"],
                    "compute_repeat": context["compute_repeat"],
                    "seed": context["seed"],
                    "time": int(first_failure),
                    "first_bitflip_iteration": int(first_failure),
                    "event": 1,
                }
            )
    return lifetime_rows


def summarize_cdf(lifetime_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    import pandas as pd

    frame = pd.DataFrame.from_records(lifetime_rows)
    frame = frame[frame["event"] == 1].copy()
    if frame.empty:
        raise ValueError("no experiments with bit flips remain after voltage filtering")
    cdf_rows: list[dict[str, object]] = []
    for (benchmark, voltage), group in frame.groupby(["benchmark", "voltage"], sort=False):
        label = str(group["legend_label"].iloc[0])
        group_name = str(group["benchmark_group"].iloc[0])
        total = len(group)
        cdf_rows.append(
            {
                "benchmark": benchmark,
                "legend_label": label,
                "benchmark_group": group_name,
                "voltage": voltage,
                "iteration": 0,
                "first_bitflip_events": 0,
                "cumulative_affected_experiments": 0,
                "total_affected_experiments": total,
                "cdf": 0.0,
            }
        )
        counts = group.groupby("time").size().sort_index()
        cumulative = 0
        for iteration, events in counts.items():
            events = int(events)
            cumulative += events
            cdf_rows.append(
                {
                    "benchmark": benchmark,
                    "legend_label": label,
                    "benchmark_group": group_name,
                    "voltage": voltage,
                    "iteration": int(iteration),
                    "first_bitflip_events": events,
                    "cumulative_affected_experiments": cumulative,
                    "total_affected_experiments": total,
                    "cdf": cumulative / total,
                }
            )
    return cdf_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_cdfs(path: Path, cdf_rows: list[dict[str, object]]) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="white", context="paper")
    plt.rcParams["font.family"] = "Serif"
    frame = pd.DataFrame.from_records(cdf_rows)
    benchmarks = sorted(frame["benchmark"].unique())
    voltages = sorted(frame["voltage"].unique(), key=voltage_sort_key)
    palette = benchmark_color_palette([str(benchmark) for benchmark in benchmarks])
    label_palette = {
        benchmark_legend_label(str(benchmark)): palette[str(benchmark)] for benchmark in benchmarks
    }
    label_order = [benchmark_legend_label(str(benchmark)) for benchmark in benchmarks]
    maximum_iteration = int(frame["iteration"].max())
    plot_limit = max(1, int(maximum_iteration * 1.02) + 1)

    fig, axes = plt.subplots(
        1,
        len(voltages),
        figsize=(7.2, 2.25),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(h_pad=0.12, hspace=0.04, w_pad=0.02, wspace=0.03)
    if len(voltages) == 1:
        axes = [axes]

    legend_handles = {}
    for ax, voltage in zip(axes, voltages):
        voltage_frame = frame[frame["voltage"] == voltage]
        for group in BENCHMARK_GROUP_MARKERS:
            linestyle = BENCHMARK_GROUP_LINESTYLES[group]
            group_frame = voltage_frame[voltage_frame["benchmark_group"] == group]
            for benchmark in benchmarks:
                rows = group_frame[group_frame["benchmark"] == benchmark].sort_values("iteration")
                if rows.empty:
                    continue
                label = benchmark_legend_label(str(benchmark))
                x_values = rows["iteration"].tolist()
                y_values = rows["cdf"].tolist()
                x_values.append(plot_limit)
                y_values.append(y_values[-1])
                (line,) = ax.plot(
                    x_values,
                    y_values,
                    color=label_palette[label],
                    linestyle=linestyle,
                    linewidth=1.15,
                    drawstyle="steps-post",
                    label=label,
                )
                legend_handles.setdefault(label, line)
        ax.set_title(str(voltage), fontsize=7)
        ax.grid(True, axis="both", alpha=0.8, linestyle="--", linewidth=0.35)
        ax.tick_params(axis="x", labelrotation=35, labelsize=6, length=2, pad=1)
        ax.tick_params(axis="y", labelsize=6, length=2, pad=1)
        ax.set_xlim(0, plot_limit)
        ax.set_ylim(0, 1.02)

    axes[0].set_ylabel("CDF", fontweight="bold", fontsize=7)
    fig.supxlabel("Iterations until first bit flip in any AIE", fontweight="bold", fontsize=7)
    handles = [legend_handles[label] for label in label_order if label in legend_handles]
    labels = [label for label in label_order if label in legend_handles]
    legend_cols = max(1, (len(labels) + 2) // 3)
    fig.legend(
        handles,
        labels,
        fontsize=5.2,
        ncols=legend_cols,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        columnspacing=0.45,
        handlelength=1.4,
        handletextpad=0.25,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir", help="Root containing processed iteration/AIE summaries.")
    parser.add_argument("--plots-dir", required=True, help="Output directory for generated PDFs.")
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append", help="Explicit voltage label. Can be repeated.")
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--output-name", default="aie_first_bitflip_cdf_by_voltage.pdf")
    parser.add_argument("--csv-name", default="aie_first_bitflip_cdf_by_voltage.csv")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    configure_matplotlib()
    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    contexts = read_contexts(processed_root, args.benchmark_regex)
    if not contexts:
        raise FileNotFoundError(
            f"no completed iteration_aie_by_aie.parquet summaries found below: {processed_root}"
        )
    selected_voltages = select_voltages(contexts, args)
    lifetimes = read_lifetimes(contexts, selected_voltages, args.batch_size)
    cdf_rows = summarize_cdf(lifetimes)
    output_path = plots_root / args.output_name
    csv_path = plots_root / "csv" / args.csv_name
    write_csv(csv_path, cdf_rows)
    plot_cdfs(output_path, cdf_rows)
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(
        "Completed: "
        f"{len({row['benchmark'] for row in cdf_rows})} benchmarks, "
        f"{len(selected_voltages)} voltages, "
        f"{len(lifetimes)} affected experiment configurations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
