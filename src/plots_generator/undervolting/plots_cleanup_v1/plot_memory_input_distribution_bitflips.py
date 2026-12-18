#!/usr/bin/env python3
"""Compare benchmark bit flips across input data distributions."""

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


INPUT_DISTRIBUTION_LABELS = {
    "inpconstant_zeroes": "const_0",
    "inpconstant_all_ones": "const_1",
    "inpconstant_max_i16": "const_max",
    "inpcheckerboard_common_max512": "checkerboard",
    "inpuniform_common_max512": "uniform",
    "inpnormal_common_max512": "normal",
    "inpskewed_common_max512": "skewed",
}

INPUT_DISTRIBUTION_MARKERS = {
    "const_0": "o",
    "const_1": "s",
    "const_max": "D",
    "checkerboard": "^",
    "uniform": "v",
    "normal": "P",
    "skewed": "X",
}


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"))


def parse_voltage(value: object) -> float | None:
    text = str(value).strip()
    match = re.search(r"VCCINT_([-+]?\d*\.?\d+)V", text)
    if match:
        return float(match.group(1))
    return float(text) if re.fullmatch(r"[-+]?\d*\.?\d+", text) else None


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    parsed = parse_voltage(value)
    if parsed is not None:
        return (0, parsed)
    return (1, str(value))


def input_distribution_from_context(context: dict[str, object], metadata: dict[str, object]) -> str:
    raw = str(context.get("voltage_set", metadata.get("experiment", "")))
    for part in raw.split("__"):
        if part.startswith("inp"):
            return part
    input_dir = str(metadata.get("input_dir", ""))
    for part in Path(input_dir).name.split("__"):
        if part.startswith("inp"):
            return part
    return "unknown_input"


def input_distribution_label(value: str) -> str:
    return INPUT_DISTRIBUTION_LABELS.get(value, value.removeprefix("inp"))


def compact_benchmark_title(benchmark: str) -> str:
    label = benchmark_legend_label(benchmark)
    replacements = [
        ("agu_i16_", ""),
        ("su_i32_", ""),
        ("su_u32_", ""),
        ("vu_i16_", ""),
        ("_long_1i1o", ""),
        ("_long_2i1o", ""),
        ("long_memory_", "mem_"),
        ("long_scalar_", "scalar_"),
        ("long_vector_", "vector_"),
        ("i16_", ""),
        ("i32_", ""),
        ("u32_", ""),
    ]
    for old, new in replacements:
        label = label.replace(old, new)
    label = label.replace("load_store4", "ld/st4")
    label = label.replace("stride_walk", "stride")
    label = label.replace("addr_update8", "addr_upd8")
    label = label.replace("update8_traffic", "upd8_traf")
    label = label.replace("shift_arith", "sh_arith")
    label = label.replace("shift_logic", "sh_logic")
    label = label.replace("cmp_select", "cmp_sel")
    label = label.replace("gemmstyle", "")
    label = label.replace("__", "_").strip("_")
    return label


def completed_metadata_paths(processed_root: Path) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "aie_summary.parquet").exists()
        and "__reference__" not in path.parent.name
    )


def read_rows(
    processed_root: Path, benchmark_regex: str, include_mre: bool = False
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, object]] = []
    pattern = re.compile(benchmark_regex)
    for metadata_path in completed_metadata_paths(processed_root):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        benchmark = benchmark_label_from_context(context, metadata)
        if not pattern.search(str(benchmark)):
            continue
        voltage = voltage_label_from_context(context, metadata)
        input_distribution = input_distribution_from_context(context, metadata)
        compute_repeat = int(context.get("directory_compute_repeat", context["compute_repeat"]))
        seed = int(context.get("directory_seed", context["seed"]))
        table = pq.read_table(
            metadata_path.parent / "aie_summary.parquet",
            columns=[
                "aie_column",
                "aie_row",
                "error_records",
                "observed_records",
                "bit_errors",
                "observed_bits",
            ],
        ).to_pandas()
        mre_by_aie: dict[tuple[int, int], tuple[float, int]] = {}
        if include_mre:
            mre_path = metadata_path.parent / "aie_simd_lane.parquet"
            if not mre_path.exists():
                raise FileNotFoundError(f"missing MRE summary: {mre_path}")
            mre_table = pq.read_table(
                mre_path,
                columns=["aie_column", "aie_row", "relative_error_sum", "samples"],
            ).to_pandas()
            for (aie_column, aie_row), group in mre_table.groupby(["aie_column", "aie_row"]):
                mre_by_aie[(int(aie_column), int(aie_row))] = (
                    float(group["relative_error_sum"].sum()),
                    int(group["samples"].sum()),
                )
        for row in table.itertuples(index=False):
            relative_error_sum, samples = mre_by_aie.get(
                (int(row.aie_column), int(row.aie_row)), (0.0, 0)
            )
            rows.append(
                {
                    "experiment": str(metadata["experiment"]),
                    "benchmark": benchmark,
                    "benchmark_label": benchmark_legend_label(str(benchmark)),
                    "input_distribution": input_distribution,
                    "input_label": input_distribution_label(input_distribution),
                    "voltage": voltage,
                    "voltage_value": parse_voltage(voltage),
                    "compute_repeat": compute_repeat,
                    "seed": seed,
                    "aie_column": int(row.aie_column),
                    "aie_row": int(row.aie_row),
                    "error_records": int(row.error_records),
                    "observed_records": int(row.observed_records),
                    "bit_errors": int(row.bit_errors),
                    "observed_bits": int(row.observed_bits),
                    "relative_error_sum": relative_error_sum,
                    "samples": samples,
                }
            )
    return rows


def summarize(rows: list[dict[str, object]]):
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame.from_records(rows).dropna(subset=["voltage_value"])
    if frame.empty:
        raise ValueError("no numeric voltage labels found after filtering")
    grouped_aie = (
        frame.groupby(
            [
                "benchmark",
                "benchmark_label",
                "input_distribution",
                "input_label",
                "voltage",
                "voltage_value",
                "aie_column",
                "aie_row",
            ],
            as_index=False,
        )
        .agg(
            error_records=("error_records", "sum"),
            observed_records=("observed_records", "sum"),
            bit_errors=("bit_errors", "sum"),
            observed_bits=("observed_bits", "sum"),
            relative_error_sum=("relative_error_sum", "sum"),
            samples=("samples", "sum"),
        )
    )
    summary = (
        grouped_aie.assign(active_aie=lambda data: data["bit_errors"] > 0)
        .groupby(
            ["benchmark", "benchmark_label", "input_distribution", "input_label", "voltage", "voltage_value"],
            as_index=False,
        )
        .agg(
            active_aies=("active_aie", "sum"),
            observed_aies=("active_aie", "count"),
            error_records=("error_records", "sum"),
            observed_records=("observed_records", "sum"),
            bit_errors=("bit_errors", "sum"),
            observed_bits=("observed_bits", "sum"),
            relative_error_sum=("relative_error_sum", "sum"),
            samples=("samples", "sum"),
        )
    )
    summary["bitflip_probability"] = np.where(
        summary["observed_records"] > 0,
        summary["error_records"] / summary["observed_records"],
        0.0,
    )
    summary["ber"] = np.where(
        summary["observed_bits"] > 0,
        summary["bit_errors"] / summary["observed_bits"],
        0.0,
    )
    summary["mre"] = np.where(
        summary["samples"] > 0,
        summary["relative_error_sum"] / summary["samples"],
        0.0,
    )
    summary["active_aie_fraction"] = summary["active_aies"] / summary["observed_aies"].replace(0, np.nan)
    return summary.sort_values(["benchmark", "input_label", "voltage_value"])


def write_csv(path: Path, frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def metric_label(metric: str, floor: float) -> str:
    labels = {
        "bitflip_probability": f"P(any bit flip)",
        "ber": f"BER",
        "mre": "MRE",
        "active_aies": "#AIEs with at least 1 bit flip",
        "active_aie_fraction": "Fraction of AIEs with at least 1 bit flip",
        "bit_errors": "# bit flips",
    }
    return labels[metric]


def voltage_tick_label(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def plot_by_benchmark(path: Path, summary, *, metric: str, floor: float, palette_name: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white", context="paper")
    plt.rcParams["font.family"] = "Serif"
    plt.rcParams["axes.linewidth"] = 0.5

    frame = summary.copy()
    plot_column = f"{metric}_plot"
    if metric in {"bitflip_probability", "ber", "mre", "bit_errors"}:
        frame[plot_column] = frame[metric].clip(lower=floor)
    else:
        frame[plot_column] = frame[metric]
    benchmarks = sorted(frame["benchmark"].unique())
    inputs = sorted(frame["input_label"].unique())
    voltage_ticks = sorted(frame["voltage_value"].dropna().unique())
    voltage_tick_labels = [voltage_tick_label(float(value)) for value in voltage_ticks]
    palette = dict(zip(inputs, sns.color_palette(palette_name, n_colors=max(1, len(inputs)))))
    fallback_markers = ["o", "s", "D", "^", "v", "P", "X", "*", "<", ">"]
    markers = {
        input_label: INPUT_DISTRIBUTION_MARKERS.get(
            input_label,
            fallback_markers[index % len(fallback_markers)],
        )
        for index, input_label in enumerate(inputs)
    }

    cols = len(benchmarks)
    rows = 1
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.2, 1.18),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.43, top=0.68, wspace=0.08)
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    legend_handles = {}
    for ax, benchmark in zip(axes_list, benchmarks):
        bench_frame = frame[frame["benchmark"] == benchmark]
        for input_label in inputs:
            rows_for_input = bench_frame[bench_frame["input_label"] == input_label].sort_values("voltage_value")
            if rows_for_input.empty:
                continue
            (line,) = ax.plot(
                rows_for_input["voltage_value"],
                rows_for_input[plot_column],
                color=palette[input_label],
                linewidth=0.85,
                marker=markers[input_label],
                markersize=3.0,
                markeredgecolor="black",
                markeredgewidth=0.2,
                label=input_label,
            )
            legend_handles.setdefault(input_label, line)
        # ax.set_title(compact_benchmark_title(str(benchmark)), fontsize=5.0)
        ax.set_title(compact_benchmark_title(str(benchmark)), fontsize=6, fontweight="bold")

        ax.set_xlabel("Voltage [V]", fontweight="bold", fontsize=5.3)
        ax.set_xticks(voltage_ticks)
        ax.set_xticklabels(voltage_tick_labels)
        ax.grid(True, axis="both", alpha=0.65, linestyle="--", linewidth=0.6)
        # ax.tick_params(axis="x", labelrotation=35, labelsize=4.8, length=1.4, pad=0.7)
        ax.tick_params(axis="x", labelrotation=90, labelsize=4.8, length=1.4, pad=0.7)
        ax.tick_params(axis="y", labelsize=4.8, length=1.4, pad=0.7)
        if metric in {"bitflip_probability", "ber", "mre", "bit_errors"}:
            ax.set_yscale("log")

    for ax in axes_list[len(benchmarks):]:
        ax.set_visible(False)

    axes_list[0].set_ylabel(metric_label(metric, floor), fontweight="bold", fontsize=6)
    handles = [legend_handles[label] for label in inputs if label in legend_handles]
    labels = [label for label in inputs if label in legend_handles]
    fig.legend(
        handles,
        labels,
        fontsize=5.0,
        ncols=min(len(labels), 7),
        frameon=False,
        # frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        # columnspacing=0.38,
        # handlelength=1.0,
        # handletextpad=0.18,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir", help="Root containing preprocessed Parquet aggregates.")
    parser.add_argument("--plots-dir", required=True, help="Output directory for generated PDFs.")
    parser.add_argument("--benchmark-regex", default=r"^long_memory_")
    parser.add_argument("--floor", type=float, default=1e-12)
    parser.add_argument("--output-name", default="memory_input_distribution_bitflips.pdf")
    parser.add_argument("--ber-output-name", default="memory_input_distribution_ber.pdf")
    parser.add_argument("--mre-output-name")
    parser.add_argument("--csv-name", default="memory_input_distribution_bitflips.csv")
    parser.add_argument("--palette", default="mako", help="Seaborn color palette for input distributions.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.floor <= 0:
        raise ValueError("--floor must be positive")
    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    configure_matplotlib()

    rows = read_rows(processed_root, args.benchmark_regex, include_mre=bool(args.mre_output_name))
    if not rows:
        raise FileNotFoundError(
            f"no completed AIE summaries found below {processed_root} matching {args.benchmark_regex!r}"
        )
    summary = summarize(rows)
    csv_path = plots_root / "csv" / args.csv_name
    output_path = plots_root / args.output_name
    ber_output_path = plots_root / args.ber_output_name
    write_csv(csv_path, summary)
    plot_by_benchmark(output_path, summary, metric="bitflip_probability", floor=args.floor, palette_name=args.palette)
    plot_by_benchmark(ber_output_path, summary, metric="ber", floor=args.floor, palette_name=args.palette)
    if args.mre_output_name:
        mre_output_path = plots_root / args.mre_output_name
        plot_by_benchmark(
            mre_output_path,
            summary,
            metric="mre",
            floor=args.floor,
            palette_name=args.palette,
        )

    print(f"Wrote: {output_path}")
    print(f"Wrote: {ber_output_path}")
    if args.mre_output_name:
        print(f"Wrote: {mre_output_path}")
    print(f"Wrote: {csv_path}")
    print(
        "Completed: "
        f"{len(summary['benchmark'].unique())} benchmarks, "
        f"{len(summary['input_label'].unique())} input distributions, "
        f"{len(summary['voltage'].unique())} voltages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
