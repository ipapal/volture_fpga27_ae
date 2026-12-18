#!/usr/bin/env python3
"""Plot 3D AIE bar maps of the earliest bitflip iteration by benchmark and voltage."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from plot_aie_first_bitflip_cdf_by_voltage import (
    configure_matplotlib,
    read_contexts,
    select_voltages,
    voltage_sort_key,
)
from plots_cleanup_v1.benchmark_labels import benchmark_legend_label


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def display_voltage_label(value: object) -> str:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return f"{float(match.group(0)):g}V" if match else str(value)


def configure_plot_style() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"


def read_first_bitflips(
    contexts: list[dict[str, object]], selected_voltages: list[str], batch_size: int
) -> list[dict[str, object]]:
    import numpy as np
    import pyarrow.parquet as pq

    selected = set(selected_voltages)
    aggregate: dict[tuple[str, str, int, int], dict[str, int]] = {}
    experiment_counts: dict[tuple[str, str], int] = {}
    for context in contexts:
        voltage = str(context["voltage"])
        if voltage not in selected:
            continue
        benchmark = str(context["benchmark"])
        experiment_counts[(benchmark, voltage)] = experiment_counts.get((benchmark, voltage), 0) + 1
        pl_iters = int(context["pl_iters"])
        if pl_iters <= 0:
            raise ValueError(f"missing positive pl_iters in {context['metadata_path']}")

        first_failure = np.full(400, np.iinfo(np.int64).max, dtype=np.int64)
        aie_columns = np.full(400, -1, dtype=np.int64)
        aie_rows = np.full(400, -1, dtype=np.int64)
        parquet_path = Path(context["metadata_path"]).parent / "iteration_aie_by_aie.parquet"
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=[
                "host_run",
                "pl_iteration",
                "aie",
                "aie_column",
                "aie_row",
                "error_records",
            ],
        ):
            host_run = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pl_iteration = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie = batch.column(2).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie_column = batch.column(3).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie_row = batch.column(4).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            error_records = batch.column(5).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if len(aie) == 0:
                continue
            required_size = int(aie.max()) + 1
            if required_size > len(first_failure):
                extra = required_size - len(first_failure)
                first_failure = np.concatenate(
                    [first_failure, np.full(extra, np.iinfo(np.int64).max, dtype=np.int64)]
                )
                aie_columns = np.concatenate([aie_columns, np.full(extra, -1, dtype=np.int64)])
                aie_rows = np.concatenate([aie_rows, np.full(extra, -1, dtype=np.int64)])
            flattened_iteration = host_run * pl_iters + pl_iteration + 1
            failed = error_records > 0
            np.minimum.at(first_failure, aie[failed], flattened_iteration[failed])
            aie_columns[aie] = aie_column
            aie_rows[aie] = aie_row

        for aie_id in np.flatnonzero(first_failure != np.iinfo(np.int64).max):
            column = int(aie_columns[aie_id])
            row = int(aie_rows[aie_id])
            key = (benchmark, voltage, column, row)
            entry = aggregate.setdefault(
                key,
                {"first_bitflip_iteration": int(first_failure[aie_id]), "affected_experiments": 0},
            )
            entry["first_bitflip_iteration"] = min(
                entry["first_bitflip_iteration"], int(first_failure[aie_id])
            )
            entry["affected_experiments"] += 1

    rows = []
    for (benchmark, voltage, column, row), values in aggregate.items():
        total_experiments = experiment_counts[(benchmark, voltage)]
        rows.append(
            {
                "benchmark": benchmark,
                "legend_label": benchmark_legend_label(benchmark),
                "voltage": voltage,
                "aie_column": column,
                "aie_row": row,
                "first_bitflip_iteration": values["first_bitflip_iteration"],
                "affected_experiments": values["affected_experiments"],
                "total_experiments": total_experiments,
                "affected_experiment_fraction": values["affected_experiments"] / total_experiments,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            str(row["benchmark"]),
            voltage_sort_key(row["voltage"]),
            int(row["aie_row"]),
            int(row["aie_column"]),
        ),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_benchmark(
    path: Path,
    benchmark: str,
    rows: list[dict[str, object]],
    voltages: list[str],
    maximum_iteration: int,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import colors

    figure_width = max(4.3, 1.24 * len(voltages))
    # fig = plt.figure(figsize=(figure_width, 1.8))
    
    fig = plt.figure(figsize=(8, 2))
    
    axes = [fig.add_subplot(1, len(voltages), index + 1, projection="3d") for index in range(len(voltages))]
    norm = colors.Normalize(vmin=1, vmax=max(1, maximum_iteration))

    cmap = plt.get_cmap("icefire")
    # cmap = plt.get_cmap("ocean")

    for ax, voltage in zip(axes, voltages):
        voltage_rows = [row for row in rows if str(row["voltage"]) == voltage]
        if voltage_rows:
            x = np.asarray([row["aie_row"] for row in voltage_rows], dtype=float)
            y = np.asarray([row["aie_column"] for row in voltage_rows], dtype=float)
            z = np.asarray([row["first_bitflip_iteration"] for row in voltage_rows], dtype=float)
            # bar_width = 0.72
            bar_width = 0.9
            ax.bar3d(
                x - bar_width / 2,
                y - bar_width / 2,
                np.zeros_like(z),
                np.full_like(z, bar_width),
                np.full_like(z, bar_width),
                z,
                color=cmap(norm(z)),
                edgecolor="none",
                # edgecolor="black",
                # linewidth=0.1,
                linewidth=0.0,
                shade=False,
                zsort="average",
            )
        # ax.set_title(display_voltage_label(voltage), fontsize=6.5, y=0.94, pad=-2)
        ax.set_title(display_voltage_label(voltage), y=0.94, pad=-2, fontsize=9,fontweight="bold")
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 49.5)
        ax.set_zlim(0, maximum_iteration * 1.02)
        ax.set_xticks([0, 2, 4, 6, 7])
        ax.set_yticks([0, 10, 20, 30, 40, 49])
        z_ticks = np.linspace(0, maximum_iteration, 6)
        ax.set_zticks(z_ticks)
        ax.set_zticklabels([])
        ax.tick_params(axis="x", labelsize=8, pad=-3, width=0.4, length=1.5)
        ax.tick_params(axis="y", labelsize=8, pad=-1, width=0.4, length=1.5)
        ax.tick_params(axis="z", labelsize=8, pad=-2, width=0.4, length=1.5)
        ax.set_xlabel("")
        ax.text2D(
            0.0,
            -0.08,
            "Row",
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="top",
            clip_on=False,
        )
        # ax.set_ylabel("Column", fontsize=5, fontweight="bold", labelpad=4)
        ax.set_ylabel("Column", fontweight="bold", fontsize=8, labelpad=4)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((1, 1, 1, 0))
            axis.pane.set_edgecolor("#A8A8A8")
            axis.pane.set_linewidth(0.4)
            axis._axinfo["axisline"]["linewidth"] = 0.4
            axis._axinfo["axisline"]["color"] = "#808080"
            axis._axinfo["grid"]["linewidth"] = 0.3
            axis._axinfo["grid"]["color"] = "#C8C8C8"
        ax.set_box_aspect((8, 50, 18), zoom=1.15)
        ax.view_init(elev=23, azim=-62)
        ax.grid(True)

    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cbar = fig.colorbar(
        scalar,
        ax=axes,
        # fraction=0.018,
        fraction=0.035,  # larger = wider
        pad=0.025,
        shrink=0.64,
        # aspect=16,
        aspect=12,       # smaller = wider/thicker
        anchor=(0.0, 0.5),
    )
    pos = cbar.ax.get_position()
    cbar.ax.set_position([
        pos.x0 + 0.03,  # shift right
        pos.y0,
        pos.width,
        pos.height,
    ])
    
    # cbar.set_label("First bit-flip \niteration", fontsize=9, fontweight="bold")
    cbar.set_label("1st bitflip iteration", fontsize=9, fontweight="bold")
    cbar.ax.tick_params(labelsize=4.5, length=1.5)
    fig.suptitle(benchmark_legend_label(benchmark), fontsize=9, fontweight="bold", y=0.92)
    # fig.subplots_adjust(left=0.01, right=0.89, bottom=0.25, top=0.82, wspace=0.0)
    fig.subplots_adjust(wspace=-0.39)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append")
    # parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--benchmark-regex", default=".*mac16")
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--output-dir-name", default="aie_first_bitflip_3d_heatmaps")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    configure_matplotlib()
    configure_plot_style()
    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    contexts = read_contexts(processed_root, args.benchmark_regex)
    if not contexts:
        raise FileNotFoundError(f"no completed iteration summaries found below: {processed_root}")
    selected_voltages = select_voltages(contexts, args)
    rows = read_first_bitflips(contexts, selected_voltages, args.batch_size)
    if not rows:
        raise ValueError("no AIE bit flips found after filtering")

    output_dir = plots_root / args.output_dir_name
    csv_path = plots_root / "csv" / args.output_dir_name / "summary.csv"
    write_csv(csv_path, rows)
    maximum_iteration = max(int(row["first_bitflip_iteration"]) for row in rows)
    benchmarks = sorted({str(context["benchmark"]) for context in contexts})
    generated_benchmarks = 0
    for benchmark in benchmarks:
        benchmark_rows = [row for row in rows if str(row["benchmark"]) == benchmark]
        available_voltages = [
            voltage
            for voltage in selected_voltages
            if any(
                str(context["benchmark"]) == benchmark and str(context["voltage"]) == voltage
                for context in contexts
            )
        ]
        output_path = output_dir / f"aie_first_bitflip_3d_{safe_filename(benchmark_legend_label(benchmark))}.pdf"
        plot_benchmark(output_path, benchmark, benchmark_rows, available_voltages, maximum_iteration)
        generated_benchmarks += 1
        print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(
        f"Completed: {generated_benchmarks} benchmarks, {len(selected_voltages)} voltages, "
        f"{len(rows)} affected AIE coordinates"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
