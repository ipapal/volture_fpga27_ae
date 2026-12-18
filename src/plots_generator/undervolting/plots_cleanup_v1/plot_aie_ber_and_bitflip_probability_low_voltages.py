#!/usr/bin/env python3
"""Plot stacked BER, bit-flip-probability, and MRE AIE heatmaps by voltage."""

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
from plots_cleanup_v1.benchmark_labels import benchmark_legend_label


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"),
    )


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    text = str(value)
    match = re.search(r"[-+]?\d*\.?\d+", text)
    return (0, float(match.group(0))) if match else (1, text)


def display_voltage_label(value: object) -> str:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return f"{float(match.group(0)):g}V" if match else str(value)


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def completed_metadata_paths(processed_root: Path, include_mre: bool) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "aie_summary.parquet").exists()
        and (not include_mre or (path.parent / "aie_simd_lane.parquet").exists())
        and "__reference__" not in path.parent.name
    )


def read_aggregated_frame(
    processed_root: Path,
    voltage_filter: set[str] | None,
    include_mre: bool,
):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    frames = []
    for metadata_path in completed_metadata_paths(processed_root, include_mre):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        voltage = voltage_label_from_context(context, metadata)
        if voltage_filter is not None and voltage not in voltage_filter:
            continue
        summary = pq.read_table(
            metadata_path.parent / "aie_summary.parquet",
            columns=[
                "aie_column",
                "aie_row",
                "bit_errors",
                "observed_bits",
                "error_records",
                "observed_records",
            ],
        ).to_pandas()
        if include_mre:
            mre = (
                pq.read_table(
                    metadata_path.parent / "aie_simd_lane.parquet",
                    columns=["aie_column", "aie_row", "relative_error_sum", "samples"],
                )
                .to_pandas()
                .groupby(["aie_column", "aie_row"], as_index=False)
                .agg(
                    relative_error_sum=("relative_error_sum", "sum"),
                    samples=("samples", "sum"),
                )
            )
            summary = summary.merge(
                mre, on=["aie_column", "aie_row"], how="outer"
            ).fillna(0)
        else:
            summary["relative_error_sum"] = 0.0
            summary["samples"] = 0
        summary["voltage"] = voltage
        summary["benchmark"] = benchmark_label_from_context(context, metadata)
        frames.append(summary)

    if not frames:
        raise FileNotFoundError(
            f"no completed processed AIE summaries found below: {processed_root}"
        )

    frame = pd.concat(frames, ignore_index=True)
    grouped = aggregate_frame(frame, ["benchmark", "voltage", "aie_column", "aie_row"])
    return grouped


def aggregate_frame(frame, group_fields: list[str]):
    import numpy as np

    grouped = frame.groupby(group_fields, as_index=False).agg(
        bit_errors=("bit_errors", "sum"),
        observed_bits=("observed_bits", "sum"),
        error_records=("error_records", "sum"),
        observed_records=("observed_records", "sum"),
        relative_error_sum=("relative_error_sum", "sum"),
        samples=("samples", "sum"),
    )
    grouped["ber"] = np.where(
        grouped["observed_bits"] > 0,
        grouped["bit_errors"] / grouped["observed_bits"],
        0.0,
    )
    grouped["error_probability"] = np.where(
        grouped["observed_records"] > 0,
        grouped["error_records"] / grouped["observed_records"],
        0.0,
    )
    grouped["mean_relative_error"] = np.where(
        grouped["samples"] > 0,
        grouped["relative_error_sum"] / grouped["samples"],
        0.0,
    )
    grouped["x"] = grouped["aie_column"]
    grouped["y"] = grouped["aie_row"]
    return grouped


def aggregate_across_benchmarks(frame):
    grouped = aggregate_frame(frame, ["voltage", "aie_column", "aie_row"])
    grouped["benchmark"] = "all_workloads"
    return grouped


def write_summary_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def thin_heatmap_ticks(ax, all_x: list[object], all_y: list[object]) -> None:
    x_ticks = [index for index in range(len(all_x)) if index % 10 == 0 or index == len(all_x) - 1]
    y_ticks = [index for index in range(len(all_y)) if index % 4 == 0 or index == len(all_y) - 1]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(all_x[index]) for index in x_ticks])
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([str(all_y[index]) for index in y_ticks])


def plot_stacked_heatmaps(
    path: Path,
    frame,
    voltages: list[str],
    *,
    ber_cmap: str,
    probability_cmap: str,
    mre_cmap: str,
    ber_floor: float,
    probability_floor: float,
    mre_floor: float,
    origin: str,
    annotate: bool,
    colorbar_mode: str,
    include_mre: bool,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    from plot_aie_heatmaps_by_voltage_by_kernel import (
        axis_label,
        draw_heatmap,
        heatmap_norm,
    )

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    all_x = sorted(frame["x"].dropna().unique().tolist())
    all_y = sorted(frame["y"].dropna().unique().tolist())
    ber_norm = heatmap_norm(frame["ber"], log_color=False, ber_floor=ber_floor)
    probability_norm = heatmap_norm(
        frame["error_probability"],
        log_color=True,
        ber_floor=probability_floor,
    )
    mre_norm = heatmap_norm(
        frame["mean_relative_error"],
        log_color=True,
        ber_floor=mre_floor,
    )

    metric_rows = [
        ("ber", "ber", ber_norm, ber_floor, False, ber_cmap, "BER"),
        (
            "error-probability",
            "error_probability",
            probability_norm,
            probability_floor,
            True,
            probability_cmap,
            "P(bit flip)",
        ),
    ]
    if include_mre:
        metric_rows.append(
            (
                "mre",
                "mean_relative_error",
                mre_norm,
                mre_floor,
                True,
                mre_cmap,
                "MRE",
            )
        )

    panel_colorbar_width = 0.48 * len(voltages) if colorbar_mode == "panel" else 0.0
    figure_width = max(
        6.0,
        min(14.0, 2.0 * len(voltages) + 0.75 + panel_colorbar_width),
    )
    available_width = figure_width - 0.9 - panel_colorbar_width
    panel_width = available_width / len(voltages)
    heatmap_height = panel_width * len(all_y) / len(all_x)
    colorbar_height = 0.0
    figure_height = max(
        1.25 + colorbar_height,
        len(metric_rows) * heatmap_height + 0.58 + colorbar_height,
    )
    fig, axes = plt.subplots(
        len(metric_rows),
        len(voltages),
        figsize=(figure_width, figure_height),
        sharex=True,
        sharey=True,
        layout="compressed",
        squeeze=False,
    )
    fig.get_layout_engine().set(wspace=0.015, hspace=0.0, w_pad=0.005, h_pad=0.005)

    def compact_colorbar_label(value: float) -> str:
        if value == 0:
            return "0"
        return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e")

    row_mappables = []
    for row_index, (
        metric,
        metric_field,
        shared_norm,
        floor,
        log_color,
        cmap,
        row_label,
    ) in enumerate(metric_rows):
        for column_index, voltage in enumerate(voltages):
            ax = axes[row_index, column_index]
            rows = frame[frame["voltage"] == voltage]
            norm = (
                heatmap_norm(rows[metric_field], log_color=log_color, ber_floor=floor)
                if colorbar_mode == "panel"
                else shared_norm
            )
            draw_heatmap(
                ax=ax,
                rows=rows,
                all_x=all_x,
                all_y=all_y,
                norm=norm,
                ber_floor=floor,
                log_color=log_color,
                annotate=annotate,
                cmap=cmap,
                origin=origin,
                colorbar=False,
                metric=metric,
            )
            if row_index == 0:
                ax.set_title(
                    display_voltage_label(voltage),
                    fontsize=10,
                    fontweight="bold",
                )
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            elif row_index == len(metric_rows) - 1:
                ax.set_xlabel("")
            else:
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            ax.set_ylabel("")
            thin_heatmap_ticks(ax, all_x, all_y)
            ax.tick_params(axis="both", rotation=0, labelsize=6, length=2)
            ax.set_facecolor("white")
            if colorbar_mode == "shared" and column_index == 0 and ax.collections:
                row_mappables.append((row_index, ax.collections[0], row_label))
            elif colorbar_mode == "panel" and ax.collections:
                colorbar = fig.colorbar(
                    ax.collections[0],
                    ax=ax,
                    location="right",
                    orientation="vertical",
                    fraction=0.15,
                    pad=0.015,
                    aspect=7,
                )
                if column_index == len(voltages) - 1:
                    colorbar.set_label(
                        row_label,
                        fontsize=7,
                        fontweight="bold",
                        labelpad=2,
                    )
                colorbar.outline.set_linewidth(0.3)
                colorbar.ax.tick_params(labelsize=5.5, length=1.5, width=0.3)
                colorbar.set_ticks([norm.vmin, norm.vmax])
                colorbar.set_ticklabels(
                    [compact_colorbar_label(norm.vmin), compact_colorbar_label(norm.vmax)]
                )

    if colorbar_mode == "shared":
        if len(row_mappables) != len(metric_rows):
            raise ValueError("all heatmap rows must contain data")
        for row_index, mappable, label in row_mappables:
            colorbar = fig.colorbar(
                mappable,
                ax=axes[row_index, :],
                location="right",
                orientation="vertical",
                fraction=0.06,
                pad=0.02,
            )
            colorbar.ax.set_title(label, fontsize=5, fontweight="bold", pad=2)
            colorbar.ax.tick_params(labelsize=6, length=2)

    fig.supylabel(axis_label("row"), x=0.012, fontsize=10, fontweight="bold")
    fig.supxlabel(axis_label("column"), fontsize=10, fontweight="bold")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def render_all(
    output_dir: Path,
    selected,
    selected_per_workload,
    voltages: list[str],
    output_stem: str,
    aggregate_only: bool = False,
    **plot_options,
) -> list[Path]:
    written = []
    output_path = output_dir / f"{output_stem}.pdf"
    plot_stacked_heatmaps(output_path, selected, voltages, **plot_options)
    written.append(output_path)
    if aggregate_only:
        return written

    for benchmark in sorted(selected_per_workload["benchmark"].unique().tolist()):
        benchmark_rows = selected_per_workload[selected_per_workload["benchmark"] == benchmark]
        benchmark_voltages = [
            voltage
            for voltage in voltages
            if not benchmark_rows[benchmark_rows["voltage"] == voltage].empty
        ]
        if not benchmark_voltages:
            continue
        benchmark_label = benchmark_legend_label(str(benchmark))
        benchmark_path = output_dir / "per_workload" / f"{safe_filename(benchmark_label)}.pdf"
        plot_stacked_heatmaps(
            benchmark_path,
            benchmark_rows,
            benchmark_voltages,
            **plot_options,
        )
        written.append(benchmark_path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir", help="Root containing preprocessed Parquet aggregates.")
    parser.add_argument("--plots-dir", required=True, help="Output directory for generated PDFs.")
    parser.add_argument("--voltage-count", type=int, default=2)
    parser.add_argument("--voltage", action="append", help="Explicit voltage; can be repeated.")
    parser.add_argument("--ber-cmap", default="Reds")
    parser.add_argument("--probability-cmap", default="YlGnBu")
    parser.add_argument("--mre-cmap", default="viridis")
    parser.add_argument("--ber-floor", type=float, default=1e-14)
    parser.add_argument("--probability-floor", type=float, default=1e-12)
    parser.add_argument("--mre-floor", type=float, default=1e-12)
    parser.add_argument("--origin", choices=("lower", "upper"), default="lower")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument(
        "--without-mre",
        action="store_true",
        help="Plot only BER and bit-flip probability heatmap rows.",
    )
    parser.add_argument(
        "--colorbar-mode",
        choices=("shared", "panel", "both"),
        default="both",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.voltage_count <= 0:
        raise ValueError("--voltage-count must be positive")
    if args.ber_floor <= 0 or args.probability_floor <= 0 or args.mre_floor <= 0:
        raise ValueError("color-scale floors must be positive")

    configure_matplotlib()
    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    voltage_filter = set(args.voltage) if args.voltage else None
    include_mre = not args.without_mre
    frame = read_aggregated_frame(processed_root, voltage_filter, include_mre)
    available_voltages = sorted(frame["voltage"].unique().tolist(), key=voltage_sort_key)
    if args.voltage:
        missing = [voltage for voltage in args.voltage if voltage not in available_voltages]
        if missing:
            raise ValueError(f"requested voltage(s) not found: {', '.join(missing)}")
        voltages = args.voltage
    else:
        voltages = available_voltages[: args.voltage_count]

    selected_per_workload = frame[frame["voltage"].isin(voltages)].copy()
    selected = aggregate_across_benchmarks(selected_per_workload)
    output_stem = (
        "aie_ber_bitflip_probability_mre_low_voltages"
        if include_mre
        else "aie_ber_bitflip_probability_low_voltages"
    )
    output_dir = plots_root / output_stem
    csv_dir = plots_root / "csv" / output_stem
    write_summary_csv(csv_dir / "summary.csv", selected)
    write_summary_csv(csv_dir / "per_workload_summary.csv", selected_per_workload)

    plot_options = {
        "ber_cmap": args.ber_cmap,
        "probability_cmap": args.probability_cmap,
        "mre_cmap": args.mre_cmap,
        "ber_floor": args.ber_floor,
        "probability_floor": args.probability_floor,
        "mre_floor": args.mre_floor,
        "origin": args.origin,
        "annotate": args.annotate,
        "include_mre": include_mre,
    }
    written = []
    colorbar_variants = {
        "shared": ("shared", "shared_colorbar"),
        "panel": ("panel", "per_heatmap_colorbar"),
    }
    selected_modes = (
        colorbar_variants.values()
        if args.colorbar_mode == "both"
        else (colorbar_variants[args.colorbar_mode],)
    )
    for colorbar_mode, directory_name in selected_modes:
        written.extend(
            render_all(
                output_dir / directory_name,
                selected,
                selected_per_workload,
                voltages,
                output_stem,
                aggregate_only=args.aggregate_only,
                colorbar_mode=colorbar_mode,
                **plot_options,
            )
        )
    for path in written:
        print(f"Wrote: {path}")
    print(f"Wrote: {csv_dir / 'summary.csv'}")
    print(f"Wrote: {csv_dir / 'per_workload_summary.csv'}")
    print(
        f"Completed: {len(voltages)} voltages, "
        f"{len(selected_per_workload['benchmark'].unique())} workloads"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
