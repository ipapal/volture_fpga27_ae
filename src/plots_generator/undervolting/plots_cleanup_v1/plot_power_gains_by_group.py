#!/usr/bin/env python3
"""Plot AGU/Scalar/Vector power gains versus nominal voltage."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plots_cleanup_v1.benchmark_labels import benchmark_group, benchmark_legend_label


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


def voltage_value(value: object) -> float:
    sort_kind, sort_value = voltage_sort_key(value)
    if sort_kind != 0:
        raise ValueError(f"cannot parse numeric voltage from {value!r}")
    return float(sort_value)


def display_voltage_label(value: object) -> str:
    return str(value).removesuffix("V")


def compute_repeat_sort_key(value: object) -> tuple[int, int | str]:
    text = str(value)
    match = re.search(r"\d+", text)
    if match:
        return (0, int(match.group(0)))
    return (1, text)


def mean_csv_column(path: Path, column_name: str) -> tuple[float, int]:
    total = 0.0
    count = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column_name not in reader.fieldnames:
            fields = ", ".join(reader.fieldnames or [])
            raise ValueError(f"{path} does not contain column {column_name!r}; available: {fields}")
        for row in reader:
            value = row.get(column_name, "")
            if value == "":
                continue
            total += float(value)
            count += 1
    if count == 0:
        raise ValueError(f"{path} has no numeric samples in column {column_name!r}")
    return total / count, count


def path_context(campaign_dir: Path, power_csv: Path, reference_voltage: str) -> dict[str, object]:
    relative = power_csv.relative_to(campaign_dir)
    parts = relative.parts
    if len(parts) < 8:
        raise ValueError(f"unexpected power CSV layout under campaign root: {power_csv}")

    benchmark = parts[0]
    voltage_dir = parts[6]
    voltage = reference_voltage if voltage_dir == "reference" else voltage_dir.removeprefix("VCCINT_")
    return {
        "campaign": campaign_dir.name,
        "benchmark": benchmark,
        "legend_label": benchmark_legend_label(benchmark),
        "compute_repeat": parts[4],
        "input_distribution": parts[5],
        "voltage": voltage,
        "voltage_dir": voltage_dir,
        "seed": parts[7],
        "power_csv": str(power_csv),
    }


def selected(context: dict[str, object], args: argparse.Namespace) -> bool:
    if not re.search(args.benchmark_regex, str(context["benchmark"])):
        return False
    if args.compute_repeat and str(context["compute_repeat"]) not in set(args.compute_repeat):
        return False
    if args.input_regex and not re.search(args.input_regex, str(context["input_distribution"])):
        return False
    if args.seed and str(context["seed"]) not in set(args.seed):
        return False
    if args.min_voltage is not None:
        voltage_key = voltage_sort_key(context["voltage"])
        if voltage_key[0] == 0 and float(voltage_key[1]) < args.min_voltage:
            return False
    return True


def read_trace_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    campaign_dirs = []
    seen_dirs = set()
    for value in [args.campaign_dir, *args.additional_campaign_dir]:
        campaign_dir = Path(value).expanduser().resolve()
        if campaign_dir in seen_dirs:
            continue
        seen_dirs.add(campaign_dir)
        campaign_dirs.append(campaign_dir)

    rows: list[dict[str, object]] = []
    for campaign_dir in campaign_dirs:
        for power_csv in sorted(campaign_dir.rglob("*.power.csv")):
            context = path_context(campaign_dir, power_csv, args.reference_voltage)
            if not selected(context, args):
                continue
            mean_power, samples = mean_csv_column(power_csv, args.power_column)
            rows.append(
                {
                    **context,
                    "power_column": args.power_column,
                    "trace_mean_power_w": mean_power,
                    "samples": samples,
                }
            )
    if not rows:
        joined_dirs = ", ".join(str(path) for path in campaign_dirs)
        raise ValueError(f"no power CSV files matched under: {joined_dirs}")
    return rows


def summarize_benchmark_voltage(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["campaign"]),
                str(row["benchmark"]),
                str(row["voltage"]),
                str(row["compute_repeat"]),
            )
        ].append(row)

    summary_rows: list[dict[str, object]] = []
    for (campaign, benchmark, voltage, compute_repeat), group in grouped.items():
        weighted_sum = sum(float(row["trace_mean_power_w"]) * int(row["samples"]) for row in group)
        total_samples = sum(int(row["samples"]) for row in group)
        mean_power = weighted_sum / total_samples
        summary_rows.append(
            {
                "campaign": campaign,
                "benchmark": benchmark,
                "legend_label": benchmark_legend_label(benchmark),
                "voltage": voltage,
                "compute_repeat": compute_repeat,
                "mean_power_w": mean_power,
                "trace_count": len(group),
                "samples": total_samples,
                "power_column": str(group[0]["power_column"]),
            }
        )
    return sorted(
        summary_rows,
        key=lambda row: (
            str(row["campaign"]),
            voltage_sort_key(row["voltage"]),
            compute_repeat_sort_key(row["compute_repeat"]),
            str(row["benchmark"]),
        ),
    )


def add_power_gain_vs_reference(
    rows: list[dict[str, object]],
    reference_voltage: str,
) -> list[dict[str, object]]:
    references = {
        (
            str(row["campaign"]),
            str(row["benchmark"]),
            str(row["compute_repeat"]),
        ): float(row["mean_power_w"])
        for row in rows
        if str(row["voltage"]) == reference_voltage
    }
    gain_rows: list[dict[str, object]] = []
    missing_references: set[tuple[str, str, str]] = set()
    for row in rows:
        key = (
            str(row["campaign"]),
            str(row["benchmark"]),
            str(row["compute_repeat"]),
        )
        reference_power = references.get(key)
        if reference_power is None:
            missing_references.add(key)
            continue
        if reference_power <= 0:
            raise ValueError(f"non-positive reference power for {key}: {reference_power}")
        mean_power = float(row["mean_power_w"])
        gain_rows.append(
            {
                **row,
                "reference_voltage": reference_voltage,
                "reference_power_w": reference_power,
                "power_gain_percent": (reference_power - mean_power) / reference_power * 100.0,
            }
        )
    if missing_references:
        examples = ", ".join(
            f"{campaign}/{benchmark}/{cr}"
            for campaign, benchmark, cr in sorted(missing_references)[:5]
        )
        raise ValueError(f"missing {reference_voltage} reference power for {examples}")
    return gain_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_power_gains_by_group(
    path: Path,
    rows: list[dict[str, object]],
    args: argparse.Namespace,
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    frame = pd.DataFrame.from_records(rows)
    frame["benchmark_group"] = frame["benchmark"].map(benchmark_group)
    group_order = [group for group in ("agu", "su", "vu") if group in set(frame["benchmark_group"])]
    group_titles = {"agu": "AGU", "su": "SU", "vu": "VU"}
    voltages = [
        voltage
        for voltage in sorted(frame["voltage"].unique(), key=voltage_sort_key)
        if str(voltage) != args.reference_voltage
    ]
    reference_voltage_value = voltage_value(args.reference_voltage)

    # sns.set_theme(style="white", context="paper")
    # plt.rcParams["font.family"] = "Serif"
    
    # sns.set_theme(style="white", context="talk")
    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    
    fig, axes = plt.subplots(
        1,
        len(group_order),
        # figsize=(6.3, 1.9),
        figsize=(6.0, 1.1),
        sharex=True,
        sharey=False,
    )
    if len(group_order) == 1:
        axes = [axes]
    line_color = sns.color_palette("mako", 4)[2]

    for ax, group in zip(axes, group_order):
        group_voltages = [
            voltage
            for voltage in voltages
            if group != "vu" or voltage_value(voltage) >= 0.61
        ]
        voltage_labels = [display_voltage_label(voltage) for voltage in group_voltages]
        voltage_positions = {voltage: index for index, voltage in enumerate(group_voltages)}
        theoretical_gain_percent = [
            (1.0 - (voltage_value(voltage) / reference_voltage_value) ** 2) * 100.0
            for voltage in group_voltages
        ]
        subset = frame[frame["benchmark_group"] == group]
        summary = (
            subset.groupby("voltage", sort=False)["power_gain_percent"]
            .agg(mean_value="mean", min_value="min", max_value="max")
            .reindex(group_voltages)
            .reset_index()
        )
        x_values = [voltage_positions[voltage] for voltage in summary["voltage"]]
        mean_values = summary["mean_value"].astype(float).to_numpy()
        min_values = summary["min_value"].astype(float).to_numpy()
        max_values = summary["max_value"].astype(float).to_numpy()

        ax.fill_between(x_values, min_values, max_values, color=line_color, alpha=0.22, linewidth=0)
        ax.plot(
            x_values,
            mean_values,
            color=line_color,
            # marker="o",
            marker="s",
            markeredgecolor="black",
            # markersize=2.8,
            # linewidth=1.1,
            label="Measured",
        )
        ax.plot(
            range(len(group_voltages)),
            theoretical_gain_percent,
            color="black",
            linestyle="--",
            linewidth=1.0,
            # label=r"$1 - (V/V_{nom})^2$",
            label="Theoretical",
        )
        ax.set_title(group_titles[group], fontweight="bold")
        # ax.set_xticks(range(len(voltages)), voltage_labels, rotation=0, ha="center")
        ax.set_xticks(range(len(group_voltages)), voltage_labels, rotation=90, ha="center")
        ax.set_xlabel("Voltage [V]", fontweight="bold")
        # ax.grid(True, axis="y", linestyle="--", linewidth=0.4)
        # ax.grid(True, axis="y", linestyle="--")
        ax.grid(True, linestyle="--")
        # ax.grid(False, axis="x")
        ax.tick_params(axis="both", width=0.45, length=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    axes[0].legend(loc="best", frameon=False, fontsize=6)
    axes[0].set_ylabel("Power gain\nwrt. Nominal\n Voltage [%]", fontweight="bold") 
    # fig.subplots_adjust(left=0.08, right=0.995, bottom=0.28, top=0.9, wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir")
    parser.add_argument(
        "--additional-campaign-dir",
        action="append",
        default=[],
        help="Additional power campaign directory; can be repeated.",
    )
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--power-column", default="PL_Power")
    parser.add_argument("--reference-voltage", default="0.8V")
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--compute-repeat", action="append")
    parser.add_argument("--input-regex")
    parser.add_argument("--seed", action="append")
    parser.add_argument("--min-voltage", type=float, default=0.6)
    parser.add_argument("--output-name", default="power_gains_by_group.pdf")
    parser.add_argument("--csv-name", default="power_gains_by_group.csv")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_matplotlib()
    trace_rows = read_trace_rows(args)
    summary_rows = summarize_benchmark_voltage(trace_rows)
    gain_rows = add_power_gain_vs_reference(summary_rows, args.reference_voltage)
    plots_dir = Path(args.plots_dir)
    write_csv(plots_dir / "csv" / args.csv_name, gain_rows)
    plot_power_gains_by_group(plots_dir / args.output_name, gain_rows, args)
    print(
        f"wrote {plots_dir / args.output_name} and {plots_dir / 'csv' / args.csv_name} "
        f"from {len(trace_rows)} traces across {len(gain_rows)} benchmark-voltage-CR points"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
