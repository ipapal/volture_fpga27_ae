#!/usr/bin/env python3
"""Compare 10-column variable-placement int16 campaigns across AIE x offsets."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

from plot_aie_first_bitflip_cdf_by_voltage import (
    configure_matplotlib,
    read_contexts,
    select_voltages,
    voltage_sort_key,
)
from plot_benchmark_total_bitflips_by_voltage import (
    context_selected,
    display_voltage_label,
)
from plots_cleanup_v1.benchmark_labels import benchmark_group, benchmark_legend_label


VARIANT_ORDER = ["x0", "x10", "x20", "x30", "x40"]
GROUP_ORDER = ["agu", "su", "vu"]
GROUP_LABELS = {"agu": "AGU", "su": "Scalar", "vu": "Vector", "other": "Other"}


def compact_voltage_label(voltage: object) -> str:
    return display_voltage_label(voltage).rstrip("V")


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def placement_offset(variant: str) -> int:
    match = re.search(r"x(\d+)$", variant)
    return int(match.group(1)) if match else 0


def placement_label(variant: str) -> str:
    if variant in VARIANT_ORDER:
        return f"Placement {VARIANT_ORDER.index(variant)}"
    return str(variant)


def parse_variant(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=/path/to/processed_dir")
    name, path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("variant name cannot be empty")
    return name, Path(path).expanduser().resolve()


def selected_variant_items(args: argparse.Namespace) -> list[tuple[str, Path]]:
    items = args.processed
    ordered = sorted(
        items,
        key=lambda item: (
            VARIANT_ORDER.index(item[0]) if item[0] in VARIANT_ORDER else len(VARIANT_ORDER),
            item[0],
        ),
    )
    available: list[tuple[str, Path]] = []
    for name, path in ordered:
        if not path.exists():
            message = f"processed directory for {name} does not exist: {path}"
            if args.allow_missing:
                print(f"Skipping: {message}")
                continue
            raise FileNotFoundError(message)
        available.append((name, path))
    if not available:
        raise FileNotFoundError("no processed placement variants are available")
    return available


def read_variant_rows(
    variant: str,
    processed_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    import pyarrow.parquet as pq

    contexts = read_contexts(
        processed_dir,
        args.benchmark_regex,
        required_summary="aie_summary.parquet",
    )
    if not contexts:
        raise FileNotFoundError(f"no completed aie_summary.parquet files below {processed_dir}")
    selected_voltages = set(select_voltages(contexts, args))
    rows: list[dict[str, object]] = []
    for context in contexts:
        if str(context["voltage"]) not in selected_voltages or not context_selected(context, args):
            continue
        summary_path = Path(context["metadata_path"]).parent / "aie_summary.parquet"
        summary = pq.read_table(
            summary_path,
            columns=[
                "aie_column",
                "aie_row",
                "bit_errors",
                "observed_bits",
                "error_records",
                "observed_records",
            ],
        ).to_pandas()
        benchmark = str(context["benchmark"])
        group = benchmark_group(benchmark)
        summary["variant"] = variant
        summary["variant_order"] = VARIANT_ORDER.index(variant) if variant in VARIANT_ORDER else 999
        summary["placement_x_offset"] = placement_offset(variant)
        summary["physical_aie_column"] = summary["aie_column"] + summary["placement_x_offset"]
        summary["processed_dir"] = str(processed_dir)
        summary["experiment"] = str(context["experiment"])
        summary["benchmark"] = benchmark
        summary["legend_label"] = benchmark_legend_label(benchmark)
        summary["benchmark_group"] = group
        summary["group_label"] = GROUP_LABELS.get(group, group)
        summary["voltage"] = str(context["voltage"])
        summary["voltage_label"] = display_voltage_label(context["voltage"])
        summary["compute_repeat"] = int(context["compute_repeat"])
        summary["seed"] = int(context["seed"])
        rows.extend(summary.to_dict("records"))
    if not rows:
        raise ValueError(f"no rows remain for {variant} after filtering")
    return pd.DataFrame.from_records(rows)


def aggregate_summary(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "variant",
        "variant_order",
        "benchmark_group",
        "group_label",
        "benchmark",
        "legend_label",
        "voltage",
        "voltage_label",
        "compute_repeat",
    ]
    grouped = (
        frame.groupby(group_columns, as_index=False)
        .agg(
            bit_errors=("bit_errors", "sum"),
            observed_bits=("observed_bits", "sum"),
            error_records=("error_records", "sum"),
            observed_records=("observed_records", "sum"),
            active_aies=("observed_bits", lambda values: int((values > 0).sum())),
            affected_aies=("bit_errors", lambda values: int((values > 0).sum())),
            experiments=("experiment", "nunique"),
        )
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped["bitflip_probability"] = grouped["error_records"] / grouped[
        "observed_records"
    ].where(grouped["observed_records"] > 0, pd.NA)
    grouped["affected_aie_fraction"] = grouped["affected_aies"] / grouped[
        "active_aies"
    ].where(grouped["active_aies"] > 0, pd.NA)
    return grouped.fillna(0.0)


def aggregate_group_summary(summary: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "variant",
        "variant_order",
        "benchmark_group",
        "group_label",
        "voltage",
        "voltage_label",
        "compute_repeat",
    ]
    grouped = (
        summary.groupby(group_columns, as_index=False)
        .agg(
            bit_errors=("bit_errors", "sum"),
            observed_bits=("observed_bits", "sum"),
            error_records=("error_records", "sum"),
            observed_records=("observed_records", "sum"),
            active_aies=("active_aies", "sum"),
            affected_aies=("affected_aies", "sum"),
            experiments=("experiments", "sum"),
        )
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped["bitflip_probability"] = grouped["error_records"] / grouped[
        "observed_records"
    ].where(grouped["observed_records"] > 0, pd.NA)
    grouped["affected_aie_fraction"] = grouped["affected_aies"] / grouped[
        "active_aies"
    ].where(grouped["active_aies"] > 0, pd.NA)
    return grouped.fillna(0.0)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def variant_palette(variants: list[str]):
    import seaborn as sns

    return dict(zip(variants, sns.color_palette("mako", n_colors=len(variants))))


def complete_spatial_grid(rows: pd.DataFrame, columns: list[int], aie_rows: list[int]) -> pd.DataFrame:
    """Fill unobserved physical AIE locations with zero BER for stable heatmap panels."""
    grid = pd.MultiIndex.from_product(
        [aie_rows, columns],
        names=["y", "x"],
    ).to_frame(index=False)
    if rows.empty:
        grid["ber"] = 0.0
        return grid
    merged = grid.merge(rows[["x", "y", "ber"]], on=["x", "y"], how="left")
    merged["ber"] = merged["ber"].fillna(0.0)
    return merged


def add_unallocated_hatch(ax, rows: pd.DataFrame, columns: list[int], aie_rows: list[int]) -> None:
    from matplotlib.patches import Rectangle

    allocated_columns = set()
    if not rows.empty:
        allocated_columns = set(rows.loc[rows["observed_bits"] > 0, "x"].astype(int))

    run_start: int | None = None
    for x_index, column in enumerate([*columns, None]):
        is_unallocated = column is not None and column not in allocated_columns
        if is_unallocated and run_start is None:
            run_start = x_index
        elif not is_unallocated and run_start is not None:
            ax.add_patch(
                Rectangle(
                    (run_start, 0),
                    x_index - run_start,
                    len(aie_rows),
                    facecolor="none",
                    edgecolor="#9a9a9a",
                    hatch="///",
                    linewidth=0.0,
                    zorder=3,
                )
            )
            run_start = None


def add_shared_heatmap_colorbar(fig, axes, mappable, label: str) -> None:
    axes = list(axes)
    x1 = max(ax.get_position().x1 for ax in axes)
    y0 = min(ax.get_position().y0 for ax in axes)
    y1 = max(ax.get_position().y1 for ax in axes)
    cax = fig.add_axes([x1 + 0.012, y0, 0.0075, y1 - y0])
    cbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    cbar.set_label(label, fontsize=8, fontweight="bold", labelpad=2)
    cbar.outline.set_linewidth(0.3)
    cbar.ax.tick_params(labelsize=6, length=2, width=0.3)


def plot_group_metric_lines(path: Path, frame: pd.DataFrame, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    variants = sorted(frame["variant"].unique(), key=lambda value: (VARIANT_ORDER.index(value) if value in VARIANT_ORDER else 999, value))
    groups = [group for group in GROUP_ORDER if group in set(frame["benchmark_group"])]
    palette = variant_palette(variants)
    fig, axes = plt.subplots(1, len(groups), figsize=(max(4.8, 1.85 * len(groups)), 1.9), sharey=True)
    if len(groups) == 1:
        axes = [axes]

    metric_plot = f"{args.metric}_plot"
    plot_frame = frame.copy()
    plot_frame[metric_plot] = plot_frame[args.metric].clip(lower=args.metric_floor)
    for ax, group in zip(axes, groups):
        group_frame = plot_frame[plot_frame["benchmark_group"] == group].copy()
        voltages = sorted(group_frame["voltage"].unique(), key=voltage_sort_key)
        labels = [compact_voltage_label(voltage) for voltage in voltages]
        for variant in variants:
            variant_frame = group_frame[group_frame["variant"] == variant].copy()
            variant_frame["voltage_order"] = variant_frame["voltage"].map(voltage_sort_key)
            variant_frame = variant_frame.sort_values("voltage_order")
            ax.plot(
                [compact_voltage_label(voltage) for voltage in variant_frame["voltage"]],
                variant_frame[metric_plot],
                marker="o",
                markersize=3,
                linewidth=1.2,
                color=palette[variant],
                label=variant,
            )
        ax.set_title(GROUP_LABELS[group], fontweight="bold")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_xlabel("Voltage", fontweight="bold")
        ax.grid(True, axis="y", which="both", linestyle="--", linewidth=0.45)
        ax.grid(False, axis="x")
        ax.tick_params(axis="x", which="major", bottom=True, top=False, length=3, direction="out")
        ax.tick_params(axis="y", width=0.45, length=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    axes[0].set_ylabel(args.metric_label, fontweight="bold")
    if args.y_scale == "symlog":
        axes[0].set_yscale("symlog", linthresh=args.metric_floor * 10, linscale=0.7)
    else:
        axes[0].set_yscale(args.y_scale)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=len(variants),
        frameon=False,
        columnspacing=0.8,
        handlelength=1.2,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.25, top=0.76, wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_metric_bars(path: Path, frame: pd.DataFrame, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    selected = frame.copy()
    if args.bar_voltage:
        selected = selected[selected["voltage"] == args.bar_voltage]
    if args.bar_compute_repeat:
        selected = selected[selected["compute_repeat"] == args.bar_compute_repeat]
    if selected.empty:
        print("Skipping benchmark bar plot: no rows remain after bar filters")
        return

    selected[f"{args.metric}_plot"] = selected[args.metric].clip(lower=args.metric_floor)
    variants = sorted(selected["variant"].unique(), key=lambda value: (VARIANT_ORDER.index(value) if value in VARIANT_ORDER else 999, value))
    benchmarks = sorted(selected["benchmark"].unique(), key=lambda value: benchmark_legend_label(value))
    palette = variant_palette(variants)

    fig, ax = plt.subplots(figsize=(6.2, 2.35))
    sns.barplot(
        data=selected,
        x="benchmark",
        y=f"{args.metric}_plot",
        hue="variant",
        order=benchmarks,
        hue_order=variants,
        palette=palette,
        estimator="sum",
        errorbar=None,
        saturation=1,
        edgecolor="black",
        linewidth=0.65,
        ax=ax,
    )
    ax.set_xticks(range(len(benchmarks)), [benchmark_legend_label(value) for value in benchmarks], rotation=45, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel(args.metric_label, fontweight="bold")
    ax.grid(True, axis="y", which="both", linestyle="--", linewidth=0.45)
    ax.grid(False, axis="x")
    if args.y_scale == "symlog":
        ax.set_yscale("symlog", linthresh=args.metric_floor * 10, linscale=0.7)
    else:
        ax.set_yscale(args.y_scale)
    ax.tick_params(axis="x", which="major", bottom=True, top=False, length=3, direction="out")
    ax.tick_params(axis="y", width=0.45, length=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.26),
        ncol=len(variants),
        frameon=False,
        columnspacing=0.75,
        handlelength=0.85,
        handleheight=0.75,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.32, top=0.78)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_spatial_heatmaps(path: Path, frame: pd.DataFrame, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    from plot_aie_heatmaps_by_voltage_by_kernel import (
        axis_label,
        draw_heatmap,
        heatmap_norm,
        metric_label,
    )

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    selected = frame.copy()
    if args.heatmap_voltage:
        selected = selected[selected["voltage"] == args.heatmap_voltage]
    if args.heatmap_compute_repeat:
        selected = selected[selected["compute_repeat"] == args.heatmap_compute_repeat]
    if selected.empty:
        print("Skipping spatial heatmap: no rows remain after heatmap filters")
        return

    grouped = (
        selected.groupby(["variant", "variant_order", "aie_row", "physical_aie_column"], as_index=False)
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped = grouped.fillna(0.0)
    grouped["x"] = grouped["physical_aie_column"]
    grouped["y"] = grouped["aie_row"]
    variants = sorted(grouped["variant"].unique(), key=lambda value: (VARIANT_ORDER.index(value) if value in VARIANT_ORDER else 999, value))
    columns = list(range(int(grouped["physical_aie_column"].min()), int(grouped["physical_aie_column"].max()) + 1))
    rows = list(range(int(grouped["aie_row"].min()), int(grouped["aie_row"].max()) + 1))
    norm = heatmap_norm(grouped["ber"], log_color=True, ber_floor=args.metric_floor)

    fig, axes = plt.subplots(
        1,
        len(variants),
        figsize=(max(5.0, 1.45 * len(variants)), 1.5),
        sharey=True,
    )
    if len(variants) == 1:
        axes = [axes]
    tick_columns = [column for column in columns if column % 10 == 0]
    if columns[-1] not in tick_columns:
        tick_columns.append(columns[-1])
    tick_positions = [columns.index(column) + 0.5 for column in tick_columns]
    mappable = None
    for ax, variant in zip(axes, variants):
        variant_frame = grouped[grouped["variant"] == variant]
        variant_plot_frame = complete_spatial_grid(variant_frame, columns, rows)
        draw_heatmap(
            ax=ax,
            rows=variant_plot_frame,
            all_x=columns,
            all_y=rows,
            norm=norm,
            ber_floor=args.metric_floor,
            log_color=True,
            annotate=False,
            cmap=args.heatmap_cmap,
            origin="lower",
            colorbar=False,
            metric="ber",
        )
        if ax.collections:
            mappable = ax.collections[0]
        add_unallocated_hatch(ax, variant_frame, columns, rows)
        ax.set_title(placement_label(variant), fontsize=8, fontweight="bold", pad=1)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(column) for column in tick_columns])
        ax.set_yticks([index + 0.5 for index in range(0, len(rows), 2)])
        ax.set_yticklabels([str(row) for row in rows[::2]])
        ax.tick_params(axis="both", rotation=0, labelsize=6, length=2)
        ax.set_facecolor("white")
    fig.supylabel(axis_label("row"), x=0.028, fontsize=10, fontweight="bold")
    fig.supxlabel(axis_label("column"), y=0.13, fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.075, right=0.9, bottom=0.18, top=0.79, wspace=0.08)
    if mappable is not None:
        add_shared_heatmap_colorbar(fig, axes, mappable, metric_label("ber"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def plot_spatial_heatmaps_for_voltages(
    output_dir: Path,
    frame: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    from plot_aie_heatmaps_by_voltage_by_kernel import (
        axis_label,
        draw_heatmap,
        heatmap_norm,
        metric_label,
    )

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    selected = frame.copy()
    if args.heatmap_compute_repeat:
        selected = selected[selected["compute_repeat"] == args.heatmap_compute_repeat]
    if selected.empty:
        print("Skipping per-voltage spatial heatmaps: no rows remain after filters")
        return

    grouped = (
        selected.groupby(["variant", "variant_order", "voltage", "aie_row", "physical_aie_column"], as_index=False)
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped = grouped.fillna(0.0)
    grouped["x"] = grouped["physical_aie_column"]
    grouped["y"] = grouped["aie_row"]

    variants = sorted(
        grouped["variant"].unique(),
        key=lambda value: (
            VARIANT_ORDER.index(value) if value in VARIANT_ORDER else 999,
            value,
        ),
    )
    voltages = sorted(grouped["voltage"].unique(), key=voltage_sort_key)
    columns = list(range(int(grouped["physical_aie_column"].min()), int(grouped["physical_aie_column"].max()) + 1))
    rows = list(range(int(grouped["aie_row"].min()), int(grouped["aie_row"].max()) + 1))
    norm = heatmap_norm(grouped["ber"], log_color=True, ber_floor=args.metric_floor)
    output_dir.mkdir(parents=True, exist_ok=True)

    tick_columns = [column for column in columns if column % 10 == 0]
    if columns[-1] not in tick_columns:
        tick_columns.append(columns[-1])
    x_tick_positions = [columns.index(column) for column in tick_columns]
    x_tick_labels = [str(column) for column in tick_columns]

    for voltage in voltages:
        voltage_frame = grouped[grouped["voltage"] == voltage]
        fig, axes = plt.subplots(
            1,
            len(variants),
            # figsize=(max(7.2, 1.9 * len(variants)), 2.35),
            figsize=(max(7.2, 1.9 * len(variants)), 1.5),
            sharey=True,
        )
        if len(variants) == 1:
            axes = [axes]
        mappable = None
        for ax, variant in zip(axes, variants):
            variant_frame = voltage_frame[voltage_frame["variant"] == variant]
            if variant_frame.empty or int(variant_frame["observed_bits"].sum()) == 0:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                )
            variant_plot_frame = complete_spatial_grid(variant_frame, columns, rows)
            draw_heatmap(
                ax=ax,
                rows=variant_plot_frame,
                all_x=columns,
                all_y=rows,
                norm=norm,
                ber_floor=args.metric_floor,
                log_color=True,
                annotate=False,
                cmap=args.heatmap_cmap,
                origin="lower",
                colorbar=False,
                metric="ber",
            )
            if ax.collections:
                mappable = ax.collections[0]
            add_unallocated_hatch(ax, variant_frame, columns, rows)
            ax.set_title(placement_label(variant), fontsize=8, fontweight="bold", pad=1)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([position + 0.5 for position in x_tick_positions])
            ax.set_xticklabels(x_tick_labels)
            ax.set_yticks([index + 0.5 for index in range(0, len(rows), 2)])
            ax.set_yticklabels([str(row) for row in rows[::2]])
            ax.tick_params(axis="both", rotation=0, labelsize=6, length=2)
            ax.set_facecolor("white")
        fig.suptitle(f"{compact_voltage_label(voltage)} V", fontsize=10, fontweight="bold", y=0.86)
        fig.supylabel(axis_label("row"), x=0.028, fontsize=10, fontweight="bold")
        fig.supxlabel(axis_label("column"), y=0.13, fontsize=10, fontweight="bold")
        fig.subplots_adjust(left=0.075, right=0.9, bottom=0.18, top=0.74, wspace=0.08)
        if mappable is not None:
            add_shared_heatmap_colorbar(fig, axes, mappable, metric_label("ber"))
        output_path = output_dir / f"{args.output_prefix}_spatial_ber_{safe_filename(voltage)}.pdf"
        fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)
        print(f"Wrote: {output_path}")


def plot_spatial_heatmaps_by_benchmark_for_voltages(
    output_dir: Path,
    frame: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    from plot_aie_heatmaps_by_voltage_by_kernel import (
        axis_label,
        draw_heatmap,
        heatmap_norm,
        metric_label,
    )

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    selected = frame.copy()
    if args.heatmap_compute_repeat:
        selected = selected[selected["compute_repeat"] == args.heatmap_compute_repeat]
    if selected.empty:
        print("Skipping per-benchmark spatial heatmaps: no rows remain after filters")
        return

    grouped = (
        selected.groupby(
            [
                "benchmark",
                "legend_label",
                "variant",
                "variant_order",
                "voltage",
                "aie_row",
                "physical_aie_column",
            ],
            as_index=False,
        )
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped = grouped.fillna(0.0)
    grouped["x"] = grouped["physical_aie_column"]
    grouped["y"] = grouped["aie_row"]

    variants = sorted(
        grouped["variant"].unique(),
        key=lambda value: (
            VARIANT_ORDER.index(value) if value in VARIANT_ORDER else 999,
            value,
        ),
    )
    voltages = sorted(grouped["voltage"].unique(), key=voltage_sort_key)
    benchmarks = sorted(grouped["benchmark"].unique(), key=benchmark_legend_label)
    columns = list(range(int(grouped["physical_aie_column"].min()), int(grouped["physical_aie_column"].max()) + 1))
    rows = list(range(int(grouped["aie_row"].min()), int(grouped["aie_row"].max()) + 1))
    norm = heatmap_norm(grouped["ber"], log_color=True, ber_floor=args.metric_floor)
    output_dir.mkdir(parents=True, exist_ok=True)

    tick_columns = [column for column in columns if column % 10 == 0]
    if columns[-1] not in tick_columns:
        tick_columns.append(columns[-1])
    x_tick_positions = [columns.index(column) for column in tick_columns]
    x_tick_labels = [str(column) for column in tick_columns]

    for benchmark in benchmarks:
        benchmark_frame = grouped[grouped["benchmark"] == benchmark]
        benchmark_dir = output_dir / safe_filename(benchmark_legend_label(benchmark))
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        for voltage in voltages:
            voltage_frame = benchmark_frame[benchmark_frame["voltage"] == voltage]
            fig, axes = plt.subplots(
                1,
                len(variants),
                figsize=(max(7.2, 1.9 * len(variants)), 1.5),
                sharey=True,
            )
            if len(variants) == 1:
                axes = [axes]
            mappable = None
            for ax, variant in zip(axes, variants):
                variant_frame = voltage_frame[voltage_frame["variant"] == variant]
                if variant_frame.empty or int(variant_frame["observed_bits"].sum()) == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "No data",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=7,
                        fontweight="bold",
                    )
                variant_plot_frame = complete_spatial_grid(variant_frame, columns, rows)
                draw_heatmap(
                    ax=ax,
                    rows=variant_plot_frame,
                    all_x=columns,
                    all_y=rows,
                    norm=norm,
                    ber_floor=args.metric_floor,
                    log_color=True,
                    annotate=False,
                    cmap=args.heatmap_cmap,
                    origin="lower",
                    colorbar=False,
                    metric="ber",
                )
                if ax.collections:
                    mappable = ax.collections[0]
                add_unallocated_hatch(ax, variant_frame, columns, rows)
                ax.set_title(placement_label(variant), fontsize=8, fontweight="bold", pad=1)
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_xticks([position + 0.5 for position in x_tick_positions])
                ax.set_xticklabels(x_tick_labels)
                ax.set_yticks([index + 0.5 for index in range(0, len(rows), 2)])
                ax.set_yticklabels([str(row) for row in rows[::2]])
                ax.tick_params(axis="both", rotation=0, labelsize=6, length=2)
                ax.set_facecolor("white")
            
            # ---------------------------------------------------------------- #
            # ---------------------------------------------------------------- #
            # ---------------------------------------------------------------- #
            title = f"{benchmark_legend_label(benchmark)}  {compact_voltage_label(voltage)} V"
            # fig.suptitle(title, fontsize=10, fontweight="bold", y=0.86)
            # ---------------------------------------------------------------- #
            # ---------------------------------------------------------------- #
            # ---------------------------------------------------------------- #
            
            
            
            fig.supylabel(axis_label("row"), x=0.028, fontsize=10, fontweight="bold")
            fig.supxlabel(axis_label("column"), y=0.13, fontsize=10, fontweight="bold")
            fig.subplots_adjust(left=0.075, right=0.9, bottom=0.18, top=0.74, wspace=0.08)
            if mappable is not None:
                add_shared_heatmap_colorbar(fig, axes, mappable, metric_label("ber"))
            output_path = benchmark_dir / (
                f"{args.output_prefix}_spatial_ber_"
                f"{safe_filename(benchmark)}_{safe_filename(voltage)}.pdf"
            )
            fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
            plt.close(fig)
            print(f"Wrote: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed",
        required=True,
        type=parse_variant,
        action="append",
        help="processed placement variant as NAME=/path; repeat to compare several",
    )
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--compute-repeat", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--experiment-regex")
    parser.add_argument(
        "--metric",
        choices=("ber", "bitflip_probability", "affected_aie_fraction"),
        default="ber",
    )
    parser.add_argument("--metric-floor", type=float, default=1e-14)
    parser.add_argument("--y-scale", choices=("linear", "log", "symlog"), default="log")
    parser.add_argument("--bar-voltage", help="voltage for benchmark bar plot, e.g. VCCINT_0.6V")
    parser.add_argument("--bar-compute-repeat", type=int, default=512)
    parser.add_argument("--heatmap-voltage", help="voltage for spatial heatmaps, e.g. VCCINT_0.6V")
    parser.add_argument("--heatmap-compute-repeat", type=int, default=512)
    parser.add_argument("--heatmap-cmap", default="Reds")
    parser.add_argument(
        "--skip-per-voltage-heatmaps",
        action="store_true",
        help="do not emit one side-by-side spatial heatmap PDF per voltage",
    )
    parser.add_argument(
        "--skip-per-benchmark-heatmaps",
        action="store_true",
        help="do not emit one side-by-side spatial heatmap PDF per benchmark and voltage",
    )
    parser.add_argument("--output-prefix", default="variable_placement")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.metric_floor <= 0:
        raise ValueError("--metric-floor must be positive")

    metric_labels = {
        "ber": "BER",
        "bitflip_probability": "P(any bitflip)",
        "affected_aie_fraction": "Affected AIE Fraction",
    }
    args.metric_label = metric_labels[args.metric]

    configure_matplotlib()
    frames = [
        read_variant_rows(variant, processed_dir, args)
        for variant, processed_dir in selected_variant_items(args)
    ]
    per_aie = pd.concat(frames, ignore_index=True)
    summary = aggregate_summary(per_aie)
    group_summary = aggregate_group_summary(summary)

    plots_dir = Path(args.plots_dir).expanduser().resolve()
    csv_dir = plots_dir / "csv"
    write_csv(csv_dir / f"{args.output_prefix}_per_aie.csv", per_aie)
    write_csv(csv_dir / f"{args.output_prefix}_benchmark_summary.csv", summary)
    write_csv(csv_dir / f"{args.output_prefix}_group_summary.csv", group_summary)

    plot_group_metric_lines(
        plots_dir / f"{args.output_prefix}_{args.metric}_by_group_voltage.pdf",
        group_summary,
        args,
    )
    plot_benchmark_metric_bars(
        plots_dir / f"{args.output_prefix}_{args.metric}_by_benchmark.pdf",
        summary,
        args,
    )
    plot_spatial_heatmaps(
        plots_dir / f"{args.output_prefix}_spatial_ber_heatmaps.pdf",
        per_aie,
        args,
    )
    if not args.skip_per_voltage_heatmaps:
        plot_spatial_heatmaps_for_voltages(
            plots_dir / f"{args.output_prefix}_spatial_ber_by_voltage",
            per_aie,
            args,
        )
    if not args.skip_per_benchmark_heatmaps:
        plot_spatial_heatmaps_by_benchmark_for_voltages(
            plots_dir / f"{args.output_prefix}_spatial_ber_by_benchmark_voltage",
            per_aie,
            args,
        )

    print(f"Wrote outputs under: {plots_dir}")
    print(
        f"Compared {per_aie['variant'].nunique()} placement variant(s), "
        f"{per_aie['benchmark'].nunique()} benchmark(s), "
        f"{per_aie['voltage'].nunique()} voltage(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
