#!/usr/bin/env python3
"""Generate normalized AIE-topology heatmaps per voltage and per kernel.

For each voltage, this script emits:
  1. one heatmap per kernel_id, with compute_repeat/seed/experiments aggregated; and
  2. one additional all-kernels average heatmap.

It also emits stacked PDFs with one heatmap row per voltage for easier comparison.
Use --combined-only to omit the individual voltage PDFs.

The BER entry script compares flipped bits against observed bits. The error
entry script counts corrupted output records while normalizing record exposure.

The default all-kernels average is observed-bit-weighted:
    BER = sum(bit_errors) / sum(observed_bits)
This is usually the statistically correct campaign-level BER. Use
--average-mode arithmetic to average the already-aggregated per-kernel BERs instead.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from matplotlib.colors import LogNorm, Normalize

from plot_benchmark_labels import benchmark_label_from_context


X_FIELD_CANDIDATES = (
    "aie_col",
    "aie_column",
    "tile_col",
    "tile_column",
    "physical_col",
    "physical_column",
    "column",
)
Y_FIELD_CANDIDATES = (
    "aie_row",
    "tile_row",
    "physical_row",
    "row",
    "channel",
)
ERRORS_PER_MILLION_RECORDS = "errors_per_million_records"


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    text = str(value)
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if match:
        return (0, float(match.group(0)))
    return (1, text)


def metadata_context(metadata_path: Path) -> dict[str, object]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context = metadata["context"]
    return {
        "experiment": str(metadata["experiment"]),
        "voltage": str(context["voltage_set"]),
        "kernel_id": int(
            context.get("workload_kernel_id", context.get("directory_kernel_id", context["kernel_id"]))
        ),
        "workload": str(context.get("workload", metadata.get("workload", ""))),
        "benchmark": benchmark_label_from_context(context, metadata),
        "compute_repeat": int(
            context.get("directory_compute_repeat", context["compute_repeat"])
        ),
        "seed": int(context.get("directory_seed", context["seed"])),
    }


def read_aie_summary(metadata_path: Path) -> pd.DataFrame:
    context = metadata_context(metadata_path)
    summary_path = metadata_path.parent / "aie_summary.parquet"
    frame = pq.read_table(summary_path).to_pandas()
    for key, value in context.items():
        frame[key] = value
    frame["source_dir"] = str(metadata_path.parent)
    return frame


def select_field(
    frame: pd.DataFrame,
    requested: str,
    candidates: tuple[str, ...],
    axis_name: str,
) -> str:
    if requested != "auto":
        if requested not in frame.columns:
            available = ", ".join(str(column) for column in frame.columns)
            raise ValueError(
                f"--{axis_name}-field={requested!r} is not available. Columns: {available}"
            )
        return requested

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    available = ", ".join(str(column) for column in frame.columns)
    raise ValueError(
        f"Could not auto-detect {axis_name}-axis AIE location field. "
        f"Tried: {', '.join(candidates)}. Columns: {available}"
    )


def aggregate_weighted(
    frame: pd.DataFrame,
    group_fields: list[str],
    x_field: str,
    y_field: str,
) -> pd.DataFrame:
    required = [*group_fields, x_field, y_field, "bit_errors", "observed_bits"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    aggregations: dict[str, tuple[str, str]] = {
        "bit_errors": ("bit_errors", "sum"),
        "observed_bits": ("observed_bits", "sum"),
        "experiments": ("experiment", "nunique"),
        "kernels": ("kernel_id", "nunique"),
    }
    if "observed_records" in frame.columns:
        aggregations["records"] = ("observed_records", "sum")
        if "error_records" in frame.columns:
            aggregations["error_records"] = ("error_records", "sum")
            aggregations["observed_records"] = ("observed_records", "sum")
    else:
        aggregations["records"] = ("observed_bits", "size")

    grouped = (
        frame.groupby([*group_fields, x_field, y_field], as_index=False)
        .agg(**aggregations)
    )
    grouped["ber"] = np.where(
        grouped["observed_bits"] > 0,
        grouped["bit_errors"] / grouped["observed_bits"],
        0.0,
    )
    if "error_records" in grouped.columns:
        grouped["error_probability"] = np.where(
            grouped["observed_records"] > 0,
            grouped["error_records"] / grouped["observed_records"],
            0.0,
        )
        grouped[ERRORS_PER_MILLION_RECORDS] = grouped["error_probability"] * 1_000_000
    return grouped.rename(columns={x_field: "x", y_field: "y"})


def aggregate_all_kernels_average(
    frame: pd.DataFrame,
    x_field: str,
    y_field: str,
    average_mode: str,
) -> pd.DataFrame:
    if average_mode == "weighted":
        grouped = aggregate_weighted(frame, ["voltage"], x_field, y_field)
        grouped["average_mode"] = "weighted_observed_bits"
        return grouped

    per_kernel = aggregate_weighted(frame, ["voltage", "kernel_id"], x_field, y_field)
    aggregations: dict[str, tuple[str, str]] = {
        "ber": ("ber", "mean"),
        "bit_errors": ("bit_errors", "sum"),
        "observed_bits": ("observed_bits", "sum"),
        "experiments": ("experiments", "sum"),
        "kernels": ("kernel_id", "nunique"),
        "records": ("records", "sum"),
    }
    if "error_records" in per_kernel.columns:
        aggregations["error_records"] = ("error_records", "sum")
        aggregations["observed_records"] = ("observed_records", "sum")
        aggregations["error_probability"] = ("error_probability", "mean")
    grouped = per_kernel.groupby(["voltage", "x", "y"], as_index=False).agg(**aggregations)
    if "error_records" in grouped.columns:
        grouped[ERRORS_PER_MILLION_RECORDS] = grouped["error_probability"] * 1_000_000
    grouped["average_mode"] = "arithmetic_mean_of_kernel_bers"
    return grouped


def write_summary_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def finite_positive_values(values: pd.Series) -> np.ndarray:
    array = values.to_numpy(dtype=float)
    return array[np.isfinite(array) & (array > 0)]


def heatmap_norm(values: pd.Series, *, log_color: bool, ber_floor: float):
    positive = finite_positive_values(values)
    if log_color and positive.size:
        vmin = min(float(positive.min()), ber_floor)
        vmax = float(positive.max())
        if vmax <= vmin:
            vmax = vmin * 10.0
        return LogNorm(vmin=vmin, vmax=vmax)

    finite = values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if finite.size:
        vmin = min(float(finite.min()), 0.0)
        vmax = float(finite.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        return Normalize(vmin=vmin, vmax=vmax)
    return Normalize(vmin=0.0, vmax=1.0)


def metric_field(metric: str) -> str:
    if metric == "ber":
        return "ber"
    if metric == "error-probability":
        return "error_probability"
    if metric == "mre":
        return "mean_relative_error"
    return ERRORS_PER_MILLION_RECORDS


def metric_label(metric: str) -> str:
    if metric == "ber":
        return "BER"
    if metric == "error-probability":
        return "Probability of >=1 bit flip per record"
    if metric == "mre":
        return "MRE"
    return "Errors per million observed records"


def metric_floor(metric: str, ber_floor: float) -> float:
    return ber_floor * 1_000_000 if metric == "errors-per-million-records" else ber_floor


def add_plot_metric(
    frame: pd.DataFrame,
    *,
    metric: str,
    log_color: bool,
    ber_floor: float,
) -> pd.DataFrame:
    plotted = frame.copy()
    field = metric_field(metric)
    plotted["plot_value"] = np.where(
        plotted[field] > 0,
        plotted[field],
        metric_floor(metric, ber_floor) if log_color else 0.0,
    )
    return plotted


def axis_label(field: str) -> str:
    return "AIE " + field.replace("_", " ")


def heatmap_matrices(
    rows: pd.DataFrame,
    *,
    all_x: list[int | float],
    all_y: list[int | float],
    ber_floor: float,
    log_color: bool,
    metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    plot_rows = add_plot_metric(
        rows,
        metric=metric,
        log_color=log_color,
        ber_floor=ber_floor,
    )
    field = metric_field(metric)
    matrix = (
        plot_rows.pivot(index="y", columns="x", values="plot_value")
        .reindex(index=all_y, columns=all_x)
    )
    true_values = (
        plot_rows.pivot(index="y", columns="x", values=field)
        .reindex(index=all_y, columns=all_x)
    )
    return matrix, true_values


def draw_heatmap(
    ax,
    rows: pd.DataFrame,
    *,
    all_x: list[int | float],
    all_y: list[int | float],
    norm,
    ber_floor: float,
    log_color: bool,
    annotate: bool,
    cmap: str | None,
    origin: str,
    colorbar: bool,
    metric: str,
) -> None:
    matrix, true_values = heatmap_matrices(
        rows,
        all_x=all_x,
        all_y=all_y,
        ber_floor=ber_floor,
        log_color=log_color,
        metric=metric,
    )

    heatmap_kwargs = {
        "data": matrix,
        "ax": ax,
        "norm": norm,
        "cbar": colorbar,
        "cbar_kws": {"label": metric_label(metric)},
        "linewidths": 0,
        "linecolor": "none",
        "rasterized": True,
        "square": True,
    }
    if cmap:
        heatmap_kwargs["cmap"] = cmap
    if annotate:
        annotations = true_values.map(lambda value: "" if pd.isna(value) else f"{value:.1e}")
        heatmap_kwargs["annot"] = annotations
        heatmap_kwargs["fmt"] = ""
        heatmap_kwargs["annot_kws"] = {"fontsize": 6}

    sns.heatmap(**heatmap_kwargs)

    if origin == "lower":
        ax.invert_yaxis()


def plot_heatmap(
    rows: pd.DataFrame,
    title: str,
    path: Path,
    *,
    all_x: list[int | float],
    all_y: list[int | float],
    x_field: str,
    y_field: str,
    norm,
    ber_floor: float,
    log_color: bool,
    annotate: bool,
    cmap: str | None,
    origin: str,
    metric: str,
) -> None:
    fig_width = max(5.2, min(13.0, 0.50 * len(all_x) + 2.5))
    fig_height = max(3.8, min(9.5, 0.38 * len(all_y) + 1.8))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    draw_heatmap(
        ax,
        rows,
        all_x=all_x,
        all_y=all_y,
        norm=norm,
        ber_floor=ber_floor,
        log_color=log_color,
        annotate=annotate,
        cmap=cmap,
        origin=origin,
        colorbar=True,
        metric=metric,
    )

    ax.set_xlabel(axis_label(x_field))
    ax.set_ylabel(axis_label(y_field))
    if log_color:
        title += f"\nzero-BER cells clipped to {ber_floor:.0e} for log color scale"
    # ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    # for spine in ax.spines.values():
    #     spine.set_visible(True)
    #     spine.set_linewidth(0.9)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def plot_combined_heatmaps(
    voltage_rows: list[tuple[object, pd.DataFrame]],
    path: Path,
    *,
    all_x: list[int | float],
    all_y: list[int | float],
    x_field: str,
    y_field: str,
    norm,
    ber_floor: float,
    log_color: bool,
    annotate: bool,
    cmap: str | None,
    origin: str,
    metric: str,
) -> None:
    fig_width = max(5.8, min(13.5, 0.50 * len(all_x) + 3.1))
    heatmap_height = max(2.0, 0.38 * len(all_y) + 0.8)
    fig_height = max(3.8, heatmap_height * len(voltage_rows) + 1.2)
    fig, axes = plt.subplots(
        len(voltage_rows),
        1,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        squeeze=False,
    )
    fig.set_constrained_layout_pads(hspace=0.0, h_pad=0.01)

    for index, (voltage, rows) in enumerate(voltage_rows):
        ax = axes[index, 0]
        draw_heatmap(
            ax,
            rows,
            all_x=all_x,
            all_y=all_y,
            norm=norm,
            ber_floor=ber_floor,
            log_color=log_color,
            annotate=annotate,
            cmap=cmap,
            origin=origin,
            colorbar=False,
            metric=metric,
        )
        ax.set_title(f"Voltage {voltage}", fontsize=10)
        ax.set_ylabel(axis_label(y_field))
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
        if index == len(voltage_rows) - 1:
            ax.set_xlabel(axis_label(x_field))
        else:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)

    scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar_mappable.set_array([])
    fig.colorbar(
        scalar_mappable,
        ax=axes[0, 0],
        location="top",
        orientation="horizontal",
        label=metric_label(metric),
        fraction=0.08,
        pad=0.08,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def build_parser(metric: str) -> argparse.ArgumentParser:
    description = (
        "Generate observed-bit-weighted BER heatmaps per voltage and per kernel."
        if metric == "ber"
        else "Generate bit-flip probability heatmaps per voltage and per kernel."
        if metric == "error-probability"
        else "Generate normalized error-record heatmaps per voltage and per kernel."
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("processed_dir", help="Root containing preprocessed Parquet aggregates.")
    parser.add_argument("--plots-dir", required=True, help="Output directory for heatmap PDFs.")
    parser.add_argument("--x-field", default="auto", help="AIE x-axis field. Default: auto.")
    parser.add_argument("--y-field", default="auto", help="AIE y-axis field. Default: auto.")
    parser.add_argument(
        "--group-by",
        choices=("kernel", "workload"),
        default="kernel",
        help="Group heatmaps by numeric kernel ID or workload directory label.",
    )
    parser.add_argument("--kernel-id", type=int, action="append", help="Optional kernel ID filter. Can be repeated.")
    parser.add_argument("--workload", action="append", help="Optional workload label filter. Can be repeated.")
    parser.add_argument("--compute-repeat", type=int, action="append", help="Optional compute-repeat filter. Can be repeated.")
    parser.add_argument("--ber-floor", type=float, default=1e-12, help="BER-equivalent floor used only for plotting zeros on a log color scale.")
    parser.add_argument("--linear-color", action="store_true", help="Use linear color scale instead of log color scale.")
    parser.add_argument("--local-color-scale", action="store_true", help="Use a separate color scale for each generated PDF.")
    parser.add_argument("--annotate", action="store_true", help="Annotate cells with true metric values.")
    parser.add_argument("--cmap", default=None, help="Optional Matplotlib colormap name, e.g. viridis, magma, rocket.")
    parser.add_argument("--origin", choices=("lower", "upper"), default="lower", help="Place smaller y rows at bottom or top. Default: lower.")
    parser.add_argument("--combined-only", action="store_true", help="Write only stacked multi-voltage PDFs, omitting individual voltage PDFs.")
    parser.add_argument(
        "--detailed-by-compute-repeat-seed",
        action="store_true",
        help="Also write stacked PDFs grouped by compute repeat, seed, and kernel ID.",
    )
    parser.add_argument(
        "--average-mode",
        choices=("weighted", "arithmetic"),
        default="weighted",
        help="How to form the all-kernels average. Default: weighted.",
    )
    return parser


def main(*, metric: str) -> int:
    args = build_parser(metric).parse_args()
    if args.ber_floor <= 0:
        raise ValueError("--ber-floor must be positive")

    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(plots_root / ".matplotlib"))

    metadata_paths = sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "aie_summary.parquet").exists()
    )
    if not metadata_paths:
        raise FileNotFoundError(f"no completed processed experiments found below: {processed_root}")

    frame = pd.concat([read_aie_summary(path) for path in metadata_paths], ignore_index=True)

    if args.kernel_id:
        frame = frame[frame["kernel_id"].isin(args.kernel_id)]
    if args.workload:
        frame = frame[frame["workload"].isin(args.workload)]
    if args.compute_repeat:
        frame = frame[frame["compute_repeat"].isin(args.compute_repeat)]
    use_benchmark_labels = False
    if args.group_by == "workload":
        missing_workload = frame["workload"].isna() | (frame["workload"] == "")
        if missing_workload.any():
            raise ValueError(
                "some processed experiments do not contain workload metadata; "
                "rerun preprocessing with process_output_errors_by_workload.py"
            )
        use_benchmark_labels = True
    elif not (frame["workload"].isna() | (frame["workload"] == "")).any():
        use_benchmark_labels = True
    if use_benchmark_labels:
        frame["kernel_id"] = frame["benchmark"]
    if frame.empty:
        raise ValueError("no AIE summary rows remain after applying filters")

    x_field = select_field(frame, args.x_field, X_FIELD_CANDIDATES, "x")
    y_field = select_field(frame, args.y_field, Y_FIELD_CANDIDATES, "y")

    group_label = "benchmark" if use_benchmark_labels else "kernel"
    group_prefix = "benchmark" if use_benchmark_labels else "kernel"
    average_label = "benchmarks" if use_benchmark_labels else "kernels"

    per_kernel = aggregate_weighted(frame, ["voltage", "kernel_id"], x_field, y_field)
    per_kernel["scope"] = per_kernel["kernel_id"].map(lambda value: f"{group_prefix}_{value}")
    per_kernel["average_mode"] = "per_kernel_weighted_observed_bits"

    all_kernels = aggregate_all_kernels_average(frame, x_field, y_field, args.average_mode)
    all_kernels["kernel_id"] = "all"
    all_kernels["scope"] = f"all_{average_label}_average"

    summary_name = (
        "aie_ber_heatmaps_by_voltage_kernel"
        if metric == "ber"
        else "aie_bitflip_probability_heatmaps_by_voltage_kernel"
        if metric == "error-probability"
        else "aie_error_heatmaps_by_voltage_kernel"
    )
    summary_dir = plots_root / summary_name
    write_summary_csv(summary_dir / "per_kernel_summary.csv", per_kernel)
    write_summary_csv(summary_dir / "all_kernels_average_summary.csv", all_kernels)
    write_summary_csv(
        summary_dir / "combined_summary.csv",
        pd.concat([per_kernel, all_kernels], ignore_index=True),
    )

    all_x = sorted(pd.concat([per_kernel["x"], all_kernels["x"]]).dropna().unique().tolist())
    all_y = sorted(pd.concat([per_kernel["y"], all_kernels["y"]]).dropna().unique().tolist())
    voltages = sorted(frame["voltage"].dropna().unique().tolist(), key=voltage_sort_key)
    kernels = sorted(frame["kernel_id"].dropna().unique().tolist())
    log_color = not args.linear_color
    cmap = args.cmap or "Reds"
    field = metric_field(metric)
    if field not in per_kernel.columns or field not in all_kernels.columns:
        raise ValueError(
            f"metric {metric!r} is unavailable because the processed summaries "
            "do not contain error_records and observed_records"
        )
    floor = metric_floor(metric, args.ber_floor)

    global_for_norm = pd.concat([per_kernel[[field]], all_kernels[[field]]], ignore_index=True)
    global_for_norm = add_plot_metric(
        global_for_norm,
        metric=metric,
        log_color=log_color,
        ber_floor=args.ber_floor,
    )
    global_norm = heatmap_norm(global_for_norm["plot_value"], log_color=log_color, ber_floor=floor)

    output_dir = summary_dir / "pdf"
    plots_written = 0
    avg_label = (
        f"weighted average across all {average_label}"
        if args.average_mode == "weighted"
        else f"arithmetic mean across {average_label}"
    )

    for voltage in voltages:
        voltage_text = str(voltage)

        for kernel in kernels:
            rows = per_kernel[
                (per_kernel["voltage"] == voltage)
                & (per_kernel["kernel_id"] == kernel)
            ].copy()
            if rows.empty:
                continue

            if args.local_color_scale:
                local_rows = add_plot_metric(rows[[field]], metric=metric, log_color=log_color, ber_floor=args.ber_floor)
                norm = heatmap_norm(local_rows["plot_value"], log_color=log_color, ber_floor=floor)
            else:
                norm = global_norm

            path = (
                output_dir
                / f"{group_prefix}_{safe_filename(kernel)}"
                / f"{safe_filename(voltage_text)}.pdf"
            )
            if not args.combined_only:
                plot_heatmap(
                    rows,
                    f"Per-AIE {metric_label(metric)} topology heatmap - voltage {voltage_text}, {group_label} {kernel}",
                    path,
                    all_x=all_x,
                    all_y=all_y,
                    x_field=x_field,
                    y_field=y_field,
                    norm=norm,
                    ber_floor=args.ber_floor,
                    log_color=log_color,
                    annotate=args.annotate,
                    cmap=cmap,
                    origin=args.origin,
                    metric=metric,
                )
                plots_written += 1
                print(f"Wrote: {path}")

        avg_rows = all_kernels[all_kernels["voltage"] == voltage].copy()
        if avg_rows.empty:
            continue

        if args.local_color_scale:
            local_rows = add_plot_metric(avg_rows[[field]], metric=metric, log_color=log_color, ber_floor=args.ber_floor)
            norm = heatmap_norm(local_rows["plot_value"], log_color=log_color, ber_floor=floor)
        else:
            norm = global_norm

        path = output_dir / f"all_{average_label}_average" / f"{safe_filename(voltage_text)}.pdf"
        if not args.combined_only:
            plot_heatmap(
                avg_rows,
                f"Per-AIE {metric_label(metric)} topology heatmap — voltage {voltage_text}, {avg_label}",
                path,
                all_x=all_x,
                all_y=all_y,
                x_field=x_field,
                y_field=y_field,
                norm=norm,
                ber_floor=args.ber_floor,
                log_color=log_color,
                annotate=args.annotate,
                cmap=cmap,
                origin=args.origin,
                metric=metric,
            )
            plots_written += 1
            print(f"Wrote: {path}")

    combined_output_dir = summary_dir / "combined_pdf"
    for kernel in kernels:
        rows = per_kernel[per_kernel["kernel_id"] == kernel].copy()
        voltage_rows = [
            (voltage, rows[rows["voltage"] == voltage].copy())
            for voltage in voltages
            if not rows[rows["voltage"] == voltage].empty
        ]
        if args.local_color_scale:
            local_rows = add_plot_metric(rows[[field]], metric=metric, log_color=log_color, ber_floor=args.ber_floor)
            norm = heatmap_norm(local_rows["plot_value"], log_color=log_color, ber_floor=floor)
        else:
            norm = global_norm

        path = combined_output_dir / f"{group_prefix}_{safe_filename(kernel)}.pdf"
        plot_combined_heatmaps(
            voltage_rows,
            path,
            all_x=all_x,
            all_y=all_y,
            x_field=x_field,
            y_field=y_field,
            norm=norm,
            ber_floor=args.ber_floor,
            log_color=log_color,
            annotate=args.annotate,
            cmap=cmap,
            origin=args.origin,
            metric=metric,
        )
        plots_written += 1
        print(f"Wrote: {path}")

    if args.local_color_scale:
        local_rows = add_plot_metric(all_kernels[[field]], metric=metric, log_color=log_color, ber_floor=args.ber_floor)
        norm = heatmap_norm(local_rows["plot_value"], log_color=log_color, ber_floor=floor)
    else:
        norm = global_norm
    voltage_rows = [
        (voltage, all_kernels[all_kernels["voltage"] == voltage].copy())
        for voltage in voltages
        if not all_kernels[all_kernels["voltage"] == voltage].empty
    ]
    path = combined_output_dir / f"all_{average_label}_average.pdf"
    plot_combined_heatmaps(
        voltage_rows,
        path,
        all_x=all_x,
        all_y=all_y,
        x_field=x_field,
        y_field=y_field,
        norm=norm,
        ber_floor=args.ber_floor,
        log_color=log_color,
        annotate=args.annotate,
        cmap=cmap,
        origin=args.origin,
        metric=metric,
    )
    plots_written += 1
    print(f"Wrote: {path}")

    if args.detailed_by_compute_repeat_seed:
        detailed = aggregate_weighted(
            frame,
            ["voltage", "kernel_id", "compute_repeat", "seed"],
            x_field,
            y_field,
        )
        detailed_output_dir = summary_dir / "by_compute_repeat_seed"
        write_summary_csv(detailed_output_dir / "summary.csv", detailed)
        compute_repeats = sorted(detailed["compute_repeat"].dropna().unique().tolist())
        seeds = sorted(detailed["seed"].dropna().unique().tolist())
        for compute_repeat in compute_repeats:
            for seed in seeds:
                group_rows = detailed[
                    (detailed["compute_repeat"] == compute_repeat)
                    & (detailed["seed"] == seed)
                ].copy()
                if group_rows.empty:
                    continue
                for kernel in kernels:
                    rows = group_rows[group_rows["kernel_id"] == kernel].copy()
                    if rows.empty:
                        continue
                    voltage_rows = [
                        (voltage, rows[rows["voltage"] == voltage].copy())
                        for voltage in voltages
                        if not rows[rows["voltage"] == voltage].empty
                    ]
                    if args.local_color_scale:
                        local_rows = add_plot_metric(
                            rows[[field]],
                            metric=metric,
                            log_color=log_color,
                            ber_floor=args.ber_floor,
                        )
                        norm = heatmap_norm(
                            local_rows["plot_value"],
                            log_color=log_color,
                            ber_floor=floor,
                        )
                    else:
                        norm = global_norm
                    path = (
                        detailed_output_dir
                        / f"compute_repeat_{safe_filename(compute_repeat)}"
                        / f"seed_{safe_filename(seed)}"
                        / f"{group_prefix}_{safe_filename(kernel)}.pdf"
                    )
                    plot_combined_heatmaps(
                        voltage_rows,
                        path,
                        all_x=all_x,
                        all_y=all_y,
                        x_field=x_field,
                        y_field=y_field,
                        norm=norm,
                        ber_floor=args.ber_floor,
                        log_color=log_color,
                        annotate=args.annotate,
                        cmap=cmap,
                        origin=args.origin,
                        metric=metric,
                    )
                    plots_written += 1
                    print(f"Wrote: {path}")

    print(f"Wrote summaries: {summary_dir}")
    print(
        f"Completed: {plots_written} PDFs for {len(voltages)} voltages and "
        f"{len(kernels)} {average_label} from {len(metadata_paths)} experiments "
        f"using x={x_field!r}, y={y_field!r}, metric={metric!r}, "
        f"average_mode={args.average_mode!r}"
    )
    return 0
