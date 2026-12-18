#!/usr/bin/env python3
"""Plot six AGU/VU input-distribution BER panels from saved summary CSVs.

This script only plots: it does not preprocess traces or import other project
plotting scripts. Zero BER is displayed at BER_FLOOR on the logarithmic axis.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AGU_CSV = REPO_ROOT / "plots_cleanup_1/20260712_112758_int16_0/csv/memory_input_distribution_bitflips.csv"
DEFAULT_VU_CSV = REPO_ROOT / "plots_cleanup_1/20260712_112758_int16_0_old/csv/vector_input_distribution_bitflips.csv"
DEFAULT_OUTPUT = REPO_ROOT / "plots_cleanup_1/agu_vu_input_distribution_standalone/agu_vu_input_distribution_ber.pdf"

# Edit these arrays to change panel order or displayed benchmark names.
AGU_BENCHMARKS = [
    ("long_memory_01_i16_store4_long_1i1o", "store4"),
    ("long_memory_02_i16_load_store4_long_1i1o", "ld/st4"),
    ("long_memory_04_i16_agu_stride_walk_1i1o", "stride_1i1o"),
]
VU_BENCHMARKS = [
    ("long_vector_00_i16_add32_long_2i1o", "add32"),
    ("long_vector_03_i16_mac16_gemmstyle_long_2i1o", "mac16"),
    ("long_vector_04_i16_msc16_gemmstyle_long_2i1o", "msc16"),
]
FIGSIZE = (4.5, 1.35)

MARKER_SIZE = 5.5  # Marker size in points, for both plots and legends
PLOT_LINEWIDTH = 1.1


AGU_PALETTE = "mako"
VU_PALETTE = "flare"
BER_FLOOR = 1e-12
INPUT_ORDER = ["const_0", "const_1", "const_max", "checkerboard", "uniform", "normal", "skewed"]
INPUT_MARKERS = ["o", "s", "D", "^", "v", "P", "X"]


def read_summary(path: Path, benchmarks: list[tuple[str, str]]) -> list[dict]:
    selected = {name for name, _ in benchmarks}
    rows = []
    seen = set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"benchmark", "input_label", "voltage_value", "ber"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            if row["benchmark"] not in selected:
                continue
            voltage, ber = float(row["voltage_value"]), float(row["ber"])
            if not math.isfinite(voltage) or not math.isfinite(ber) or not 0 <= ber <= 1:
                raise ValueError(f"{path}: invalid voltage/BER in {row}")
            key = (row["benchmark"], row["input_label"], voltage)
            if key in seen:
                raise ValueError(f"{path}: duplicate benchmark/input/voltage {key}")
            seen.add(key)
            rows.append({"benchmark": row["benchmark"], "input": row["input_label"], "voltage": voltage, "ber": ber})
    missing_benchmarks = selected - {row["benchmark"] for row in rows}
    if missing_benchmarks:
        raise ValueError(f"{path}: no data for {sorted(missing_benchmarks)}")
    return rows


def plot(agu_rows: list[dict], vu_rows: list[dict], output: Path) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_agu_vu_matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import seaborn as sns

    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    # plt.rcParams.update({"font.family": "serif", "axes.linewidth": 0.5, "axes.edgecolor": "black"})
    plt.rcParams.update({"font.family": "serif", "axes.linewidth": 0.5, "axes.edgecolor": "black"})
    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.08, 1, 1, 1],
                           left=0.085, right=0.99, bottom=0.27, top=0.67, wspace=0.10)
    axes = []
    ticks = sorted({row["voltage"] for row in agu_rows + vu_rows})
    all_inputs = sorted({row["input"] for row in agu_rows + vu_rows})
    input_order = [label for label in INPUT_ORDER if label in all_inputs]
    input_order += [label for label in all_inputs if label not in input_order]
    markers = {label: INPUT_MARKERS[index % len(INPUT_MARKERS)] for index, label in enumerate(input_order)}

    for group, benchmarks, rows, palette_name, columns in [
        ("AGU", AGU_BENCHMARKS, agu_rows, AGU_PALETTE, [0, 1, 2]),
        ("VU", VU_BENCHMARKS, vu_rows, VU_PALETTE, [4, 5, 6]),
    ]:
        inputs = [label for label in input_order if any(row["input"] == label for row in rows)]
        colors = dict(zip(inputs, sns.color_palette(palette_name, n_colors=len(inputs))))
        group_axes = []
        for column, (benchmark, title) in zip(columns, benchmarks):
            ax = fig.add_subplot(grid[0, column], sharey=axes[0] if axes else None)
            axes.append(ax)
            group_axes.append(ax)
            for label in inputs:
                points = sorted((row for row in rows if row["benchmark"] == benchmark and row["input"] == label),
                                key=lambda row: row["voltage"])
                if not points:
                    continue
                ax.plot([row["voltage"] for row in points], [max(row["ber"], BER_FLOOR) for row in points],
                        color=colors[label], marker=markers[label], linewidth=PLOT_LINEWIDTH, markersize=MARKER_SIZE,
                        markeredgecolor="black", markeredgewidth=0.2)
            ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
            ax.set_yscale("log")
            ax.set_xticks(ticks, [f"{value:g}" for value in ticks])
            ax.tick_params(axis="x", labelrotation=90, labelsize=6.5, length=2, pad=1.5)
            ax.tick_params(axis="y", labelsize=6.5, length=2, pad=1.5, labelleft=len(axes) == 1)
            
            ax.grid(True, axis="both", linestyle="--", linewidth=0.8, alpha=1.0)
            
        left = group_axes[0].get_position().x0
        right = group_axes[-1].get_position().x1
        center = (left + right) / 2
        fig.text(center, 0.01, "Voltage [V]", ha="center", va="bottom", fontsize=7, fontweight="bold")
        handles = [Line2D([], [], color=colors[label], marker=markers[label], linewidth=0.9,
                          markersize=MARKER_SIZE, markeredgecolor="black", markeredgewidth=0.2, label=label)
                   for label in inputs]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(center, 0.86),
                   ncols=len(inputs), frameon=False, fontsize=5.2,
                   handlelength=0.8, handletextpad=0.2, columnspacing=0.35, borderaxespad=0)

    axes[0].set_ylabel("BER", fontsize=8, fontweight="bold")
    maximum = max(row["ber"] for row in agu_rows + vu_rows)
    axes[0].set_ylim(BER_FLOOR / 2, max(maximum * 2, BER_FLOOR * 10))
    # fig.text(0.99, 0.01, r"Zero BER shown at $10^{-12}$", ha="right", va="bottom", fontsize=6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agu-csv", type=Path, default=DEFAULT_AGU_CSV)
    parser.add_argument("--vu-csv", type=Path, default=DEFAULT_VU_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(f"[1/3] Reading AGU summary: {args.agu_csv}", flush=True)
    agu_rows = read_summary(args.agu_csv, AGU_BENCHMARKS)
    print(f"[2/3] Reading VU summary: {args.vu_csv}", flush=True)
    vu_rows = read_summary(args.vu_csv, VU_BENCHMARKS)
    print(f"[3/3] Plotting 3 AGU + 3 VU benchmarks ({len(agu_rows) + len(vu_rows)} summary rows)", flush=True)
    plot(agu_rows, vu_rows, args.output)
    print(f"Wrote: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
