#!/usr/bin/env python3
"""Plot operating, critical, and crash voltage regions per benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plots_cleanup_v1.benchmark_labels import benchmark_legend_label
from plot_benchmark_labels import benchmark_label_from_context, voltage_label_from_context


JOB_DIR_RE = re.compile(
    r"^(?P<voltage_set>.+)__f(?P<frequency_mhz>[^_]+)__k(?P<kernel_id>-?\d+)"
    r"__cr(?P<compute_repeat>-?\d+)__s(?P<seed>-?\d+)$"
)


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_voltage(value: object) -> float:
    match = re.search(r"VCCINT_([-+]?\d*\.?\d+)V", str(value))
    if match:
        return float(match.group(1))
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    if match is None:
        raise ValueError(f"could not parse voltage from: {value!r}")
    return float(match.group(0))


def voltage_sort_key(value: float) -> float:
    return float(value)


def next_higher_voltage(voltages: list[float], voltage: float) -> float | None:
    return next((candidate for candidate in voltages if candidate > voltage), None)


def midpoint_after(voltages: list[float], voltage: float, upper_bound: float) -> float:
    higher = next_higher_voltage(voltages, voltage)
    return (voltage + higher) / 2.0 if higher is not None else upper_bound


def context_from_success(metadata_path: Path) -> tuple[str, float]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context = metadata["context"]
    benchmark = benchmark_label_from_context(context, metadata)
    voltage_label = voltage_label_from_context(context, metadata)
    return benchmark, parse_voltage(voltage_label)


def context_from_empty(processed_root: Path, empty_path: Path) -> tuple[str, float]:
    experiment_dir = empty_path.parent
    relative = experiment_dir.relative_to(processed_root)
    if len(relative.parts) < 4:
        raise ValueError(f"unexpected processed _EMPTY path layout: {empty_path}")
    benchmark = relative.parts[0]
    match = JOB_DIR_RE.match(experiment_dir.name)
    voltage_source = match.group("voltage_set") if match else relative.parts[-2]
    return benchmark, parse_voltage(voltage_source)


def read_total_bit_errors(summary_path: Path) -> int:
    import pyarrow.parquet as pq

    summary = pq.read_table(summary_path, columns=["bit_errors"])
    return sum(int(value) for value in summary["bit_errors"].to_pylist())


def collect_processed_evidence(processed_root: Path) -> tuple[list[dict[str, object]], list[str], list[float]]:
    evidence: dict[tuple[str, float], dict[str, object]] = defaultdict(
        lambda: {
            "attempted_runs": 0,
            "empty_runs": 0,
            "completed_runs": 0,
            "operating_runs": 0,
            "critical_runs": 0,
            "total_bitflips": 0,
        }
    )

    for success_path in processed_root.rglob("_SUCCESS"):
        if "__reference__" in success_path.parent.name:
            continue
        metadata_path = success_path.parent / "metadata.json"
        summary_path = success_path.parent / "aie_summary.parquet"
        if not metadata_path.exists() or not summary_path.exists():
            continue
        benchmark, voltage = context_from_success(metadata_path)
        bit_errors = read_total_bit_errors(summary_path)
        row = evidence[(benchmark, voltage)]
        row["benchmark"] = benchmark
        row["voltage"] = voltage
        row["attempted_runs"] += 1
        row["completed_runs"] += 1
        row["total_bitflips"] += bit_errors
        if bit_errors > 0:
            row["critical_runs"] += 1
        else:
            row["operating_runs"] += 1

    for empty_path in processed_root.rglob("_EMPTY"):
        if "__reference__" in empty_path.parent.name:
            continue
        benchmark, voltage = context_from_empty(processed_root, empty_path)
        row = evidence[(benchmark, voltage)]
        row["benchmark"] = benchmark
        row["voltage"] = voltage
        row["attempted_runs"] += 1
        row["empty_runs"] += 1

    rows = sorted(evidence.values(), key=lambda row: (str(row["benchmark"]), float(row["voltage"])))
    benchmarks = sorted({str(row["benchmark"]) for row in rows})
    voltages = sorted({float(row["voltage"]) for row in rows}, key=voltage_sort_key)
    return rows, benchmarks, voltages


def infer_regions(
    evidence_rows: list[dict[str, object]],
    benchmarks: list[str],
    _voltages: list[float],
    *,
    lower_bound: float,
    upper_bound: float,
) -> list[dict[str, object]]:
    rows_by_benchmark: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in evidence_rows:
        rows_by_benchmark[str(row["benchmark"])].append(row)

    regions = []
    for benchmark in benchmarks:
        rows = rows_by_benchmark[benchmark]
        benchmark_voltages = sorted(
            {float(row["voltage"]) for row in rows},
            key=voltage_sort_key,
        )
        crash_voltages = [
            float(row["voltage"])
            for row in rows
            if int(row["empty_runs"]) > 0 and int(row["completed_runs"]) == 0
        ]
        critical_voltages = [
            float(row["voltage"])
            for row in rows
            if int(row["critical_runs"]) > 0
        ]
        lowest_critical = min(critical_voltages) if critical_voltages else None
        highest_critical = max(critical_voltages) if critical_voltages else None
        highest_crash = max(crash_voltages) if crash_voltages else None

        inferred_crash_from_lowest_tested = False
        if highest_crash is not None:
            crash_limit = midpoint_after(benchmark_voltages, highest_crash, upper_bound)
        else:
            crash_limit = min(benchmark_voltages) if benchmark_voltages else lower_bound
            inferred_crash_from_lowest_tested = bool(benchmark_voltages)

        if lowest_critical is None or highest_critical is None:
            critical_start = crash_limit
            critical_end = crash_limit
        else:
            critical_start = crash_limit if highest_crash is not None and highest_crash < lowest_critical else lowest_critical
            critical_end = max(highest_critical, critical_start)

        normal_limit = critical_end if critical_voltages else crash_limit
        regions.append(
            {
                "benchmark": benchmark,
                "crash_region_from": lower_bound,
                "crash_region_to": crash_limit,
                "bitflip_region_from": critical_start,
                "bitflip_region_to": critical_end,
                "normal_region_from": normal_limit,
                "normal_region_to": upper_bound,
                "lowest_tested_voltage": min(benchmark_voltages) if benchmark_voltages else "",
                "highest_tested_voltage": max(benchmark_voltages) if benchmark_voltages else "",
                "highest_tested_empty_voltage": max(crash_voltages) if crash_voltages else "",
                "crash_region_inferred_from_lowest_tested_voltage": inferred_crash_from_lowest_tested,
                "lowest_tested_critical_voltage": lowest_critical if lowest_critical is not None else "",
                "highest_tested_critical_voltage": max(critical_voltages) if critical_voltages else "",
            }
        )
    return regions


def build_error_voltage_bounds(
    evidence_rows: list[dict[str, object]],
    benchmarks: list[str],
) -> list[dict[str, object]]:
    rows_by_benchmark: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in evidence_rows:
        rows_by_benchmark[str(row["benchmark"])].append(row)

    bounds = []
    for benchmark in benchmarks:
        rows = rows_by_benchmark[benchmark]
        tested_voltages = sorted({float(row["voltage"]) for row in rows})
        critical_rows = [row for row in rows if int(row["critical_runs"]) > 0]
        critical_voltages = sorted({float(row["voltage"]) for row in critical_rows})
        bounds.append(
            {
                "benchmark": benchmark,
                "lowest_tested_voltage": min(tested_voltages) if tested_voltages else "",
                "highest_tested_voltage": max(tested_voltages) if tested_voltages else "",
                "lowest_error_voltage": min(critical_voltages) if critical_voltages else "",
                "highest_error_voltage": max(critical_voltages) if critical_voltages else "",
                "error_voltage_count": len(critical_voltages),
                "total_bitflips_at_error_voltages": sum(
                    int(row["total_bitflips"]) for row in critical_rows
                ),
            }
        )
    return bounds


def plot_regions(
    path: Path,
    regions: list[dict[str, object]],
    *,
    lower_bound: float,
    upper_bound: float,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    labels = [benchmark_legend_label(str(row["benchmark"])) for row in regions]
    x_positions = list(range(len(regions)))
    crash = [float(row["crash_region_to"]) - lower_bound for row in regions]
    critical = [
        float(row["bitflip_region_to"]) - float(row["bitflip_region_from"])
        for row in regions
    ]
    operating = [upper_bound - float(row["normal_region_from"]) for row in regions]

    # sns.set_theme(style="white")
    
    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    
    palette = sns.color_palette("RdYlGn", 3)
    # fig_width = max(5.4, min(7.2, 0.27 * len(labels) + 1.9)
    # fig, ax = plt.subplots(figsize=(fig_width, 3.55), constrained_layout=True)

    # fig, ax = plt.subplots(figsize=(7, 2.55), constrained_layout=True)
    fig, ax = plt.subplots(figsize=(6.1, 2.4), constrained_layout=True)

    linewidth_const = 1.0

    width_const = 0.6

    ax.bar(
        x_positions,
        crash,
        bottom=lower_bound,
        color=palette[0],
        edgecolor="black",
        hatch="///",
        linewidth=linewidth_const,
        label="Crash",
        width=width_const,
    )
    ax.bar(
        x_positions,
        critical,
        bottom=[float(row["bitflip_region_from"]) for row in regions],
        color=palette[1],
        edgecolor="black",
        hatch="\\\\\\",
        linewidth=linewidth_const,
        label="Critical",
        width=width_const,
    )
    ax.bar(
        x_positions,
        operating,
        bottom=[float(row["normal_region_from"]) for row in regions],
        color=palette[2],
        edgecolor="black",
        hatch="..",
        linewidth=linewidth_const,
        label="Operating",
        width=width_const,
    )

    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(lower_bound, upper_bound)
    ax.set_xticks(x_positions)
    # ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    # ax.set_xlabel("Benchmark")
    ax.set_ylabel("Voltage [V]", fontweight="bold")
    ax.grid(True, axis="y", linestyle='--')
    ax.grid(False, axis="x")
    # ax.tick_params(axis="y", labelsize=8, length=3)
    ax.tick_params(axis="y", length=3)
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
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)
    ax.legend(
        loc="upper right",
        frameon=True,
        # frameon=False,
        shadow=True,
        # fontsize=7,
        # title_fontsize=7,
        ncols=3,
        # handlelength=1.3,
        # columnspacing=0.8,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces_dir", help="Unused legacy argument kept for Makefile compatibility.")
    parser.add_argument("--processed-dir", required=True, help="Root containing processed Parquet aggregates.")
    parser.add_argument("--plots-dir", required=True, help="Output directory for generated PDFs.")
    parser.add_argument("--min-voltage", type=float, default=0.50)
    parser.add_argument(
        "--max-voltage",
        type=float,
        default=0.80,
        help="Upper plot bound.",
    )
    parser.add_argument("--output-name", default="benchmark_voltage_regions.pdf")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    processed_root = Path(args.processed_dir).expanduser().resolve()
    plots_root = Path(args.plots_dir).expanduser().resolve()
    configure_matplotlib()

    evidence_rows, benchmarks, voltages = collect_processed_evidence(processed_root)
    if not evidence_rows:
        raise FileNotFoundError(f"no processed experiment evidence found below: {processed_root}")
    upper_bound = args.max_voltage
    if args.min_voltage >= upper_bound:
        raise ValueError("--min-voltage must be lower than the upper plot bound")

    regions = infer_regions(
        evidence_rows,
        benchmarks,
        voltages,
        lower_bound=args.min_voltage,
        upper_bound=upper_bound,
    )
    error_bounds = build_error_voltage_bounds(evidence_rows, benchmarks)
    plot_path = plots_root / args.output_name
    csv_dir = plots_root / "csv"
    write_csv(csv_dir / "benchmark_voltage_regions_voltage_evidence.csv", evidence_rows)
    write_csv(csv_dir / "benchmark_voltage_regions_inferred_regions.csv", regions)
    write_csv(csv_dir / "benchmark_voltage_regions_error_voltage_bounds.csv", error_bounds)
    plot_regions(
        plot_path,
        regions,
        lower_bound=args.min_voltage,
        upper_bound=upper_bound,
    )

    print(f"Wrote: {plot_path}")
    print(f"Wrote: {csv_dir / 'benchmark_voltage_regions_voltage_evidence.csv'}")
    print(f"Wrote: {csv_dir / 'benchmark_voltage_regions_inferred_regions.csv'}")
    print(f"Wrote: {csv_dir / 'benchmark_voltage_regions_error_voltage_bounds.csv'}")
    print(
        "Regions: crash = processed _EMPTY/no generated data; critical = at least one bit flip; "
        "operating = no observed bit flips"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
