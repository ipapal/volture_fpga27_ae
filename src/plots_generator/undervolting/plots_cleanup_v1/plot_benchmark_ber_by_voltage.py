#!/usr/bin/env python3
"""Plot grouped pooled BER by benchmark and voltage."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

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
from plots_cleanup_v1.benchmark_labels import benchmark_legend_label


def read_totals(
    contexts: list[dict[str, object]],
    selected_voltages: list[str],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    selected = set(selected_voltages)
    aggregate: dict[tuple[str, str], dict[str, int]] = {}
    for context in contexts:
        voltage = str(context["voltage"])
        if voltage not in selected or not context_selected(context, args):
            continue
        benchmark = str(context["benchmark"])
        summary = pq.read_table(
            Path(context["metadata_path"]).parent / "aie_summary.parquet",
            columns=["bit_errors", "observed_bits"],
        )
        values = aggregate.setdefault(
            (benchmark, voltage),
            {"bit_errors": 0, "observed_bits": 0, "experiments": 0},
        )
        values["bit_errors"] += sum(int(value) for value in summary["bit_errors"].to_pylist())
        values["observed_bits"] += sum(int(value) for value in summary["observed_bits"].to_pylist())
        values["experiments"] += 1

    rows: list[dict[str, object]] = []
    for (benchmark, voltage), values in aggregate.items():
        observed_bits = values["observed_bits"]
        pooled_ber = values["bit_errors"] / observed_bits if observed_bits else 0.0
        rows.append(
            {
                "benchmark": benchmark,
                "legend_label": benchmark_legend_label(benchmark),
                "voltage": voltage,
                "experiments": values["experiments"],
                "total_bitflips": values["bit_errors"],
                "observed_bits": observed_bits,
                "pooled_ber": pooled_ber,
                "ber_plot": pooled_ber,
            }
        )
    return sorted(
        rows,
        key=lambda row: (str(row["benchmark"]), voltage_sort_key(row["voltage"])),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_grouped_bars(path: Path, rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from matplotlib.patches import Patch

    benchmarks = sorted({str(row["benchmark"]) for row in rows})
    voltages = sorted({str(row["voltage"]) for row in rows}, key=voltage_sort_key)
    lookup = {(str(row["benchmark"]), str(row["voltage"])): row for row in rows}

    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    palette = sns.color_palette("mako", len(voltages))

    x = np.arange(len(benchmarks), dtype=float)
    group_width = 0.85
    slot_width = group_width / len(voltages)
    maximum_ber = max(float(row["ber_plot"]) for row in rows)
    plot_rows = []
    for benchmark in benchmarks:
        for voltage in voltages:
            row = lookup.get((benchmark, voltage))
            plot_rows.append(
                {
                    "benchmark": benchmark,
                    "voltage": voltage,
                    "ber_plot": float(row["ber_plot"]) if row else 0.0,
                }
            )

    fig, ax = plt.subplots(figsize=(5.8, 2.0))
    sns.barplot(
        data=pd.DataFrame(plot_rows),
        x="benchmark",
        y="ber_plot",
        hue="voltage",
        order=benchmarks,
        hue_order=voltages,
        palette=palette,
        estimator="sum",
        errorbar=None,
        saturation=1,
        width=group_width,
        gap=0,
        edgecolor="black",
        linewidth=0.8,
        ax=ax,
    )

    # Hide zero-height bars, including their outlines. Keep their voltage slots
    # so measured zeros remain distinct from missing experiments (Crash).
    for patch in ax.patches:
        if patch.get_height() == 0:
            patch.set_visible(False)

    for voltage_index, voltage in enumerate(voltages):
        missing_indices = np.asarray(
            [index for index, benchmark in enumerate(benchmarks) if (benchmark, voltage) not in lookup],
            dtype=int,
        )
        offset = (voltage_index - (len(voltages) - 1) / 2) * slot_width
        positions = x[missing_indices] + offset
        ax.bar(
            positions,
            np.full(len(missing_indices), maximum_ber),
            width=slot_width,
            color="white",
            edgecolor="#C62828",
            linewidth=0.7,
            hatch="/////",
            label="_nolegend_",
            zorder=3,
        )
        ax.bar(
            positions,
            np.full(len(missing_indices), maximum_ber),
            width=slot_width,
            color="none",
            edgecolor="black",
            linewidth=0.5,
            label="_nolegend_",
            zorder=4,
        )

    if args.y_scale == "symlog":
        ax.set_yscale("symlog", linthresh=args.ber_floor * 10, linscale=0.7)
    else:
        ax.set_yscale(args.y_scale)
    plot_top = ax.get_ylim()[1]
    for patch in ax.patches:
        if patch.get_hatch() == "/////" or (
            patch.get_facecolor()[3] == 0 and patch.get_height() == maximum_ber
        ):
            patch.set_height(plot_top)
    ax.set_ylim(top=plot_top)

    labels = [benchmark_legend_label(benchmark) for benchmark in benchmarks]
    # ax.set_xticks(x, labels, rotation=32, ha="right")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_xlim(-0.65, len(benchmarks) - 0.35)
    ax.set_xlabel("")
    # ax.set_ylabel("BER", fontsize=7, fontweight="bold")
    ax.set_ylabel("BER", fontweight="bold")
    ax.grid(True, axis="y", which="both", linestyle="--")
    ax.grid(False, axis="x")
    # ax.tick_params(axis="x", labelsize=6, width=0.45, length=2)
    # ax.tick_params(axis="y", labelsize=6, width=0.45, length=2)
    ax.tick_params(
        axis="x",
        which="major",
        bottom=True,
        top=False,
        length=3,
        width=1.0,
        direction="out",
        pad=4,
    )
    ax.tick_params(axis="y", width=0.45, length=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    voltage_handles = [
        Patch(facecolor=palette[index], edgecolor="black", linewidth=0.8)
        for index, _voltage in enumerate(voltages)
    ]
    voltage_labels = [display_voltage_label(voltage) for voltage in voltages]
    ax.legend(
        [*voltage_handles, Patch(facecolor="white", edgecolor="#C62828", hatch="/////")],
        [*voltage_labels, "Crash"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.28),
        ncol=len(voltages) + 1,
        frameon=False,
        # fontsize=6,
        # title_fontsize=6.5,
        columnspacing=0.65,
        handlelength=0.75,
        handleheight=0.75,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.29, top=0.84)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--compute-repeat", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--experiment-regex")
    parser.add_argument(
        "--ber-floor", type=float, default=1e-14,
        help="Scale parameter for the symlog linear region; does not clip BER values.",
    )
    parser.add_argument("--y-scale", choices=("linear", "log", "symlog"), default="log")
    parser.add_argument("--output-name", default="benchmark_ber_by_voltage.pdf")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.ber_floor <= 0:
        raise ValueError("--ber-floor must be positive")

    configure_matplotlib()
    contexts = read_contexts(
        Path(args.processed_dir).expanduser().resolve(),
        args.benchmark_regex,
        required_summary="aie_summary.parquet",
    )
    if not contexts:
        raise FileNotFoundError(f"no completed summaries found below: {args.processed_dir}")
    selected_voltages = select_voltages(contexts, args)
    rows = read_totals(contexts, selected_voltages, args)
    if not rows:
        raise ValueError("no experiments remain after filtering")

    plots_root = Path(args.plots_dir).expanduser().resolve()
    output_path = plots_root / args.output_name
    csv_path = plots_root / "csv" / Path(args.output_name).with_suffix(".csv")
    plot_grouped_bars(output_path, rows, args)
    write_csv(csv_path, rows)
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(
        f"Completed: {sum(int(row['experiments']) for row in rows)} experiments, "
        f"{len({row['benchmark'] for row in rows})} benchmarks, "
        f"{len({row['voltage'] for row in rows})} voltages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
