#!/usr/bin/env python3
"""Plot separate AGU, Scalar, and Vector power-gain PDFs with voltage regions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from plot_power_gains_by_group import (
    add_power_gain_vs_reference,
    build_parser as build_power_parser,
    configure_matplotlib,
    display_voltage_label,
    read_trace_rows,
    summarize_benchmark_voltage,
    voltage_sort_key,
    voltage_value,
    write_csv,
)


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plots_cleanup_v1.benchmark_labels import benchmark_group


DEFAULT_REGION_CSV = (
    Path(__file__).resolve().parents[2]
    / "plots_cleanup_1"
    / "20260712_112758_int16_0"
    / "csv"
    / "benchmark_voltage_regions_inferred_regions.csv"
)

GROUP_LABELS = {
    "agu": "AGU",
    "su": "Scalar",
    "vu": "Vector",
}


def read_csv_rows(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional_float(value: object) -> float | None:
    if value is None or str(value) == "":
        return None
    return float(value)


def worst_case_region_bounds(region_rows: list[dict[str, object]]) -> dict[str, float]:
    crash_to_values = [
        optional_float(row.get("highest_tested_empty_voltage"))
        for row in region_rows
        if optional_float(row.get("highest_tested_empty_voltage")) is not None
    ]
    if not crash_to_values:
        crash_to_values = [
            optional_float(row.get("crash_region_to"))
            for row in region_rows
            if optional_float(row.get("crash_region_to")) is not None
        ]
    critical_to_values = [
        optional_float(row.get("bitflip_region_to"))
        for row in region_rows
        if optional_float(row.get("bitflip_region_to")) is not None
    ]
    if not crash_to_values:
        raise ValueError(
            "region CSV does not contain highest_tested_empty_voltage or crash_region_to values"
        )
    if not critical_to_values:
        raise ValueError("region CSV does not contain any bitflip_region_to values")

    crash_to = max(crash_to_values)
    critical_to = max(critical_to_values)
    if critical_to < crash_to:
        raise ValueError(
            f"highest critical boundary ({critical_to}) is below crash boundary ({crash_to})"
        )
    return {
        "crash_to": crash_to,
        "critical_to": critical_to,
    }


def x_coordinate_for_voltage(voltage: float, plotted_voltages: list[object]) -> float:
    voltage_values = [voltage_value(value) for value in plotted_voltages]
    if len(voltage_values) == 1:
        return 0.0
    if voltage <= voltage_values[0]:
        step = voltage_values[1] - voltage_values[0]
        return -0.5 if step == 0 else (voltage - voltage_values[0]) / step
    for index, (left, right) in enumerate(zip(voltage_values, voltage_values[1:])):
        if left <= voltage <= right:
            if right == left:
                return float(index)
            return index + (voltage - left) / (right - left)
    step = voltage_values[-1] - voltage_values[-2]
    return len(voltage_values) - 1 if step == 0 else len(voltage_values) - 1 + (
        voltage - voltage_values[-1]
    ) / step


def add_voltage_region_background(
    ax,
    plotted_voltages: list[object],
    bounds: dict[str, float],
):
    import seaborn as sns
    from matplotlib.patches import Patch

    crash_color, critical_color, operating_color = sns.color_palette("RdYlGn", 3)
    x_min = -0.5
    x_max = len(plotted_voltages) - 0.5
    crash_x = x_coordinate_for_voltage(bounds["crash_to"], plotted_voltages)
    critical_x = x_coordinate_for_voltage(bounds["critical_to"], plotted_voltages)

    spans = [
        (x_min, min(crash_x, x_max), crash_color),
        (max(crash_x, x_min), min(critical_x, x_max), critical_color),
        (max(critical_x, x_min), x_max, operating_color),
    ]
    for left, right, color in spans:
        if right > left:
            ax.axvspan(left, right, color=color, alpha=1.0, zorder=0, linewidth=0)

    return [
        Patch(facecolor=crash_color, edgecolor="black", linewidth=0.7, alpha=1.0, label="Crash"),
        Patch(facecolor=critical_color, edgecolor="black", linewidth=0.7, alpha=1.0, label="Critical"),
        Patch(facecolor=operating_color, edgecolor="black", linewidth=0.7, alpha=1.0, label="Operating"),
    ]


def plot_group_power_gains_with_voltage_regions(
    path: Path,
    rows: list[dict[str, object]],
    args: argparse.Namespace,
    region_bounds: dict[str, float],
    panel=None,
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    frame = pd.DataFrame.from_records(rows)
    frame["power_gain_percent"] = frame["power_gain_percent"].astype(float)
    power_voltages = [
        voltage
        for voltage in sorted(frame["voltage"].unique(), key=voltage_sort_key)
        if str(voltage) != args.reference_voltage
    ]
    extra_voltage_ticks = [
        f"{float(voltage):.12g}V"
        for voltage in (region_bounds["crash_to"], region_bounds["critical_to"])
    ]
    voltages = sorted({*power_voltages, *extra_voltage_ticks}, key=voltage_sort_key)
    plotted_power_voltages = set(power_voltages)
    reference_voltage = voltage_value(args.reference_voltage)
    theoretical_gain = [
        (1.0 - (voltage_value(voltage) / reference_voltage) ** 2) * 100.0
        for voltage in voltages
    ]
    summary = (
        frame.groupby("voltage", sort=False)["power_gain_percent"]
        .agg(mean_value="mean", min_value="min", max_value="max")
        .reindex(voltages)
        .reset_index()
    )
    synthetic_line_voltages = set()
    crash_voltage = float(region_bounds["crash_to"])
    measured_rows_by_voltage = {
        voltage_value(row["voltage"]): row
        for _, row in summary.iterrows()
        if row["voltage"] in plotted_power_voltages
    }
    if crash_voltage not in measured_rows_by_voltage and len(measured_rows_by_voltage) >= 2:
        measured_voltage_values = sorted(measured_rows_by_voltage)
        lower_voltage, upper_voltage = measured_voltage_values[:2]
        lower_row = measured_rows_by_voltage[lower_voltage]
        upper_row = measured_rows_by_voltage[upper_voltage]
        denominator = upper_voltage - lower_voltage
        if denominator != 0:
            crash_label = f"{crash_voltage:.12g}V"
            crash_index = summary.index[summary["voltage"] == crash_label]
            if len(crash_index) == 1:
                ratio = (crash_voltage - lower_voltage) / denominator
                for column in ("mean_value", "min_value", "max_value"):
                    lower_value = float(lower_row[column])
                    upper_value = float(upper_row[column])
                    summary.loc[crash_index[0], column] = lower_value + (
                        upper_value - lower_value
                    ) * ratio
                synthetic_line_voltages.add(crash_label)

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    line_color = sns.color_palette("bone", 4)[2]
    if panel is None:
        fig, ax = plt.subplots(figsize=(4.9, 1.4))
    else:
        ax = panel
    x_values = range(len(voltages))
    measured_mask = [
        voltage in plotted_power_voltages or voltage in synthetic_line_voltages
        for voltage in summary["voltage"]
    ]
    measured_x_values = [
        x_value for x_value, is_measured in zip(x_values, measured_mask) if is_measured
    ]
    measured_summary = summary[measured_mask]

    region_handles = add_voltage_region_background(ax, voltages, region_bounds)
    ax.fill_between(
        measured_x_values,
        measured_summary["min_value"].astype(float),
        measured_summary["max_value"].astype(float),
        color=line_color,
        alpha=0.22,
        linewidth=0,
        zorder=2,
    )
    measured_line = ax.plot(
        measured_x_values,
        measured_summary["mean_value"].astype(float),
        color=line_color,
        marker="o",
        markersize=8,
        markeredgecolor="black",
        label="Measured",
        zorder=3,
    )[0]
    for x_value, mean_value in zip(measured_x_values, measured_summary["mean_value"].astype(float)):
        ax.annotate(
            f"{mean_value:.1f}",
            (x_value, mean_value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="black",
            zorder=4,
        )

    legend_handles = [measured_line]
    if not args.hide_theoretical:
        theoretical_line = ax.plot(
            x_values,
            theoretical_gain,
            color="mediumorchid",
            linestyle="--",
            marker="o",
            markersize=7,
            markeredgecolor="black",
            label="Theoretical",
            zorder=3,
        )[0]
        legend_handles.append(theoretical_line)

    ax.set_xticks(
        list(x_values),
        [display_voltage_label(voltage) for voltage in voltages],
        rotation=90,
        ha="center",
    )
    ax.set_xlim(-0.5, len(voltages) - 0.5)
    ax.margins(x=0)
    ax.set_xlabel("Voltage [V]", fontweight="bold")
    ax.set_ylabel("Power \nReduction [%]", fontweight="bold")
    ax.grid(True, linestyle="--", zorder=1)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.legend(
        handles=[*legend_handles, *region_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.27 if panel is None else 1.40),
        frameon=False,
        ncols=5,
        handlelength=1.0,
        handleheight=0.55,
        columnspacing=0.8,
        borderpad=0.2,
        labelspacing=0.2,
    )

    if panel is not None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def rows_for_group(rows: list[dict[str, object]], group: str) -> list[dict[str, object]]:
    return [
        row
        for row in rows
        if benchmark_group(str(row.get("benchmark", ""))) == group
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = build_power_parser()
    parser.description = __doc__
    parser.set_defaults(
        output_name="power_gains_by_group_with_voltage_regions",
        csv_name="power_gains_by_group_with_voltage_regions",
    )
    parser.add_argument(
        "--voltage-regions-csv",
        default=str(DEFAULT_REGION_CSV),
        help="CSV from plot_benchmark_voltage_regions.py with inferred benchmark regions.",
    )
    parser.add_argument(
        "--power-gains-csv",
        help="Optional precomputed power-gain CSV. If omitted, trace CSVs are read like the original script.",
    )
    parser.add_argument(
        "--hide-theoretical",
        "--no-theoretical-curve",
        action="store_true",
        help="Do not draw the theoretical power-reduction curve.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_matplotlib()

    if args.power_gains_csv:
        gain_rows = read_csv_rows(Path(args.power_gains_csv).expanduser())
    else:
        trace_rows = read_trace_rows(args)
        summary_rows = summarize_benchmark_voltage(trace_rows)
        gain_rows = add_power_gain_vs_reference(summary_rows, args.reference_voltage)
    if not gain_rows:
        raise ValueError("no power-gain rows to plot")

    region_rows = read_csv_rows(Path(args.voltage_regions_csv).expanduser())
    plots_dir = Path(args.plots_dir)
    outputs = []

    import matplotlib.pyplot as plt
    # The paper places three equal-width panel PDFs on one line.
    combined = plt.figure(figsize=(14.7, 2.45))
    for index, group in enumerate(("agu", "su", "vu")):
        group_gain_rows = rows_for_group(gain_rows, group)
        group_region_rows = rows_for_group(region_rows, group)
        if not group_gain_rows:
            raise ValueError(f"no power-gain rows found for group {group!r}")
        if not group_region_rows:
            raise ValueError(f"no voltage-region rows found for group {group!r}")

        output_path = plots_dir / f"{args.output_name}_{group}.pdf"
        csv_path = plots_dir / "csv" / f"{args.csv_name}_{group}.csv"
        write_csv(csv_path, group_gain_rows)
        region_bounds = worst_case_region_bounds(group_region_rows)
        plot_group_power_gains_with_voltage_regions(
            output_path,
            group_gain_rows,
            args,
            region_bounds,
        )
        ax = combined.add_axes([(0.86 + index * 4.9) / 14.7, 0.88 / 2.45,
                                4.9 * 0.775 / 14.7, 1.4 * 0.77 / 2.45])
        plot_group_power_gains_with_voltage_regions(
            output_path, group_gain_rows, args, region_bounds, panel=ax
        )
        ax.text(0.5, -0.75, f"({chr(97 + index)}) {group.upper()} Benchmarks.",
                ha="center", va="top", transform=ax.transAxes, family="serif")
        outputs.append(
            (
                GROUP_LABELS[group],
                output_path,
                csv_path,
                region_bounds["crash_to"],
                region_bounds["critical_to"],
            )
        )

    combined.savefig(plots_dir / "figure8.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(combined)
    for title, output_path, csv_path, crash_to, critical_to in outputs:
        print(
            f"wrote {title}: {output_path} and {csv_path}; "
            f"crash boundary = {crash_to:.3g} V, critical boundary = {critical_to:.3g} V"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
