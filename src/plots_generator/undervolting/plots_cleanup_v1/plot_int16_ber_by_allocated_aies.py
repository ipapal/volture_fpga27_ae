#!/usr/bin/env python3
"""Plot pooled int16 BER by allocated AIE count, with one line per voltage."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from plot_aie_first_bitflip_cdf_by_voltage import configure_matplotlib, voltage_sort_key
from plot_benchmark_labels import benchmark_label_from_context, voltage_label_from_context
from plot_benchmark_total_bitflips_by_voltage import display_voltage_label


def completed_metadata_paths(processed_root: Path) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "aie_summary.parquet").exists()
        and "__reference__" not in path.parent.name
    )


def infer_allocated_aies(metadata: dict[str, object], processed_root: Path) -> int:
    raw_metadata = metadata.get("metadata", {})
    if isinstance(raw_metadata, dict):
        columns = raw_metadata.get("num_columns")
        rows = raw_metadata.get("aies_per_column")
        if columns is not None and rows is not None:
            return int(columns) * int(rows)

    for text in (metadata.get("input_dir", ""), metadata.get("workload_traces_root", ""), processed_root):
        match = re.search(r"int16_(\d+)c\b", str(text))
        if match:
            return int(match.group(1)) * 8
    raise ValueError(f"could not infer allocated AIE count for {metadata.get('experiment', processed_root)}")


def input_distribution_from_context(context: dict[str, object]) -> str:
    voltage_set = str(context.get("voltage_set", ""))
    match = re.search(r"__(?P<input>[^_]+(?:_[^_]+)*)__VCCINT_", voltage_set)
    if match:
        return match.group("input")
    experiment = str(context.get("experiment_directory", ""))
    parts = experiment.split("__")
    return parts[1] if len(parts) > 2 else ""


def context_selected(context: dict[str, object], args: argparse.Namespace) -> bool:
    benchmark = str(context.get("workload") or context.get("benchmark") or "")
    if args.benchmark_regex and not re.search(args.benchmark_regex, benchmark):
        return False
    if args.input_distribution_regex and not re.search(
        args.input_distribution_regex, input_distribution_from_context(context)
    ):
        return False
    if args.compute_repeat and int(context.get("directory_compute_repeat", context["compute_repeat"])) not in set(
        args.compute_repeat
    ):
        return False
    if args.seed and int(context.get("directory_seed", context["seed"])) not in set(args.seed):
        return False
    if args.experiment_regex and not re.search(args.experiment_regex, str(context.get("experiment_directory", ""))):
        return False
    return True


def comparison_key(context: dict[str, object], benchmark: str) -> tuple[str, str, int, int]:
    return (
        benchmark,
        input_distribution_from_context(context),
        int(context.get("directory_compute_repeat", context["compute_repeat"])),
        int(context.get("directory_seed", context["seed"])),
    )


def read_experiment_rows(processed_roots: list[Path], args: argparse.Namespace) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, object]] = []
    for processed_root in processed_roots:
        for metadata_path in completed_metadata_paths(processed_root):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            context = dict(metadata["context"])
            context.setdefault("experiment_directory", metadata.get("experiment", metadata_path.parent.name))
            if not context_selected(context, args):
                continue

            voltage = voltage_label_from_context(context, metadata)
            if args.voltage and voltage not in set(args.voltage):
                continue
            allocated_aies = infer_allocated_aies(metadata, processed_root)
            benchmark = benchmark_label_from_context(context, metadata)
            key = comparison_key(context, benchmark)
            summary = pq.read_table(
                metadata_path.parent / "aie_summary.parquet",
                columns=["bit_errors", "observed_bits"],
            )
            rows.append(
                {
                    "allocated_aies": allocated_aies,
                    "voltage": voltage,
                    "benchmark": benchmark,
                    "comparison_key": key,
                    "bit_errors": sum(int(value) for value in summary["bit_errors"].to_pylist()),
                    "observed_bits": sum(int(value) for value in summary["observed_bits"].to_pylist()),
                    "processed_root": str(processed_root),
                }
            )
    return rows


def filter_common_workloads(rows: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    if args.common_workloads == "none":
        return rows

    allocations = sorted({int(row["allocated_aies"]) for row in rows})
    if not allocations:
        return rows

    if args.common_workloads == "global":
        by_allocation = {
            allocation: {
                row["comparison_key"]
                for row in rows
                if int(row["allocated_aies"]) == allocation
            }
            for allocation in allocations
        }
        common = set.intersection(*by_allocation.values()) if by_allocation else set()
        return [row for row in rows if row["comparison_key"] in common]

    filtered: list[dict[str, object]] = []
    for voltage in sorted({str(row["voltage"]) for row in rows}, key=voltage_sort_key):
        voltage_rows = [row for row in rows if str(row["voltage"]) == voltage]
        voltage_allocations = sorted({int(row["allocated_aies"]) for row in voltage_rows})
        if args.require_complete_allocations and voltage_allocations != allocations:
            continue
        by_allocation = {
            allocation: {
                row["comparison_key"]
                for row in voltage_rows
                if int(row["allocated_aies"]) == allocation
            }
            for allocation in voltage_allocations
        }
        common = set.intersection(*by_allocation.values()) if by_allocation else set()
        filtered.extend(row for row in voltage_rows if row["comparison_key"] in common)
    return filtered


def pool_rows(rows: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    aggregate: dict[tuple[int, str], dict[str, object]] = {}
    for row in rows:
        allocated_aies = int(row["allocated_aies"])
        voltage = str(row["voltage"])
        benchmark = str(row["benchmark"])
        key = (allocated_aies, voltage)
        values = aggregate.setdefault(
            key,
            {
                "allocated_aies": allocated_aies,
                "voltage": voltage,
                "bit_errors": 0,
                "observed_bits": 0,
                "experiments": 0,
                "benchmarks": set(),
                "processed_roots": set(),
            },
        )
        values["bit_errors"] = int(values["bit_errors"]) + int(row["bit_errors"])
        values["observed_bits"] = int(values["observed_bits"]) + int(row["observed_bits"])
        values["experiments"] = int(values["experiments"]) + 1
        values["benchmarks"].add(benchmark)  # type: ignore[union-attr]
        values["processed_roots"].add(str(row["processed_root"]))  # type: ignore[union-attr]

    pooled_rows: list[dict[str, object]] = []
    for values in aggregate.values():
        observed_bits = int(values["observed_bits"])
        bit_errors = int(values["bit_errors"])
        pooled_rows.append(
            {
                "allocated_aies": int(values["allocated_aies"]),
                "voltage": str(values["voltage"]),
                "experiments": int(values["experiments"]),
                "benchmarks": len(values["benchmarks"]),
                "processed_roots": len(values["processed_roots"]),
                "bit_errors": bit_errors,
                "observed_bits": observed_bits,
                "pooled_ber": bit_errors / observed_bits if observed_bits else 0.0,
                "ber_plot": max(bit_errors / observed_bits, args.ber_floor) if observed_bits else args.ber_floor,
            }
        )
    return sorted(pooled_rows, key=lambda row: (voltage_sort_key(row["voltage"]), int(row["allocated_aies"])))


def read_pooled_rows(processed_roots: list[Path], args: argparse.Namespace) -> list[dict[str, object]]:
    experiment_rows = read_experiment_rows(processed_roots, args)
    experiment_rows = filter_common_workloads(experiment_rows, args)
    return pool_rows(experiment_rows, args)


def select_voltages(rows: list[dict[str, object]], args: argparse.Namespace) -> list[str]:
    available = sorted({str(row["voltage"]) for row in rows}, key=voltage_sort_key)
    if args.voltage:
        missing = [voltage for voltage in args.voltage if voltage not in available]
        if missing:
            raise ValueError(f"requested voltage(s) not found: {', '.join(missing)}")
        return args.voltage
    return available[: args.voltage_count] if args.voltage_count > 0 else available


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_lines(path: Path, rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    # sns.set_theme(style="white", context="paper")
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    frame = pd.DataFrame.from_records(rows)
    voltages = select_voltages(rows, args)
    frame = frame[frame["voltage"].isin(voltages)].copy()
    allocations = sorted(frame["allocated_aies"].unique().tolist())
    palette = dict(zip(voltages, sns.color_palette(args.palette, n_colors=len(voltages))))
    marker_cycle = ("o", "s", "^", "D", "P", "X", "v", "<", ">")
    markers = {
        voltage: marker_cycle[index % len(marker_cycle)]
        for index, voltage in enumerate(voltages)
    }

    # fig, ax = plt.subplots(figsize=(4.8, 1.4))
    fig, ax = plt.subplots(figsize=(1.3, 2))


    for voltage in voltages:
        voltage_frame = frame[frame["voltage"] == voltage].sort_values("allocated_aies")
        if voltage_frame.empty:
            continue
        ax.plot(
            voltage_frame["allocated_aies"],
            voltage_frame["ber_plot"],
            color=palette[voltage],
            marker=markers[voltage],
            # linewidth=1.45,
            # markersize=3.5,
            markeredgecolor="black",
            label=display_voltage_label(str(voltage)),
        )

    if args.y_scale == "symlog":
        ax.set_yscale("symlog", linthresh=args.ber_floor * 10, linscale=0.7)
    else:
        ax.set_yscale(args.y_scale)
    # ax.set_xticks(allocations, rotation=30)
    ax.set_xticks(allocations)
    ax.set_xlabel("#AIEs allocated", fontweight="bold")
    ax.set_ylabel("BER", fontweight="bold")
    
    # ax.grid(True, axis="y", which="both", linestyle="--", linewidth=0.45, alpha=0.75)
    # ax.grid(True, axis="x", which="major", linestyle=":", linewidth=0.35, alpha=0.55)
    
    ax.grid(True, which="major", linestyle="--")
    
    ax.tick_params(axis="both", labelsize=9, width=0.55, length=2.5)
    ax.tick_params(axis="both", width=0.55, length=2.5)

    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.44),
        
        # ncol=min(len(voltages), 6),
        ncol=2,


        frameon=False,
        columnspacing=0.75,
        handlelength=1.25,
        handletextpad=0.35,
        # fontsize=6.5,
    )
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.20, top=0.80)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_processed_dir", help="Processed int16 root for the full 400-AIE baseline.")
    parser.add_argument(
        "--allocation-processed-dir",
        action="append",
        required=True,
        help="Processed root for one allocation-sweep campaign. Can be repeated.",
    )
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument("--input-distribution-regex")
    parser.add_argument(
        "--common-workloads",
        choices=("per-voltage", "global", "none"),
        default="per-voltage",
        help=(
            "Filter workloads before pooling. per-voltage keeps only workloads "
            "present at every allocation for each voltage; global keeps workloads "
            "present in every allocation regardless of voltage."
        ),
    )
    parser.add_argument(
        "--allow-incomplete-voltage-allocations",
        dest="require_complete_allocations",
        action="store_false",
        help="Keep voltage lines even when not every allocation level has data.",
    )
    parser.set_defaults(require_complete_allocations=True)
    parser.add_argument("--compute-repeat", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--experiment-regex")
    parser.add_argument("--ber-floor", type=float, default=1e-14)
    parser.add_argument("--y-scale", choices=("linear", "log", "symlog"), default="log")
    # parser.add_argument("--palette", default="mako")
    
    # parser.add_argument("--palette", default="inferno")
    parser.add_argument("--palette", default="spring")
    
    parser.add_argument("--output-name", default="int16_ber_by_allocated_aies.pdf")
    parser.add_argument("--csv-name", default="int16_ber_by_allocated_aies.csv")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.ber_floor <= 0:
        raise ValueError("--ber-floor must be positive")
    configure_matplotlib()

    processed_roots = [
        *[Path(path).expanduser().resolve() for path in args.allocation_processed_dir],
        Path(args.full_processed_dir).expanduser().resolve(),
    ]
    rows = read_pooled_rows(processed_roots, args)
    if not rows:
        raise FileNotFoundError("no completed BER summaries found after filtering")

    selected = set(select_voltages(rows, args))
    rows = [row for row in rows if str(row["voltage"]) in selected]
    plots_root = Path(args.plots_dir).expanduser().resolve()
    write_csv(plots_root / "csv" / args.csv_name, rows)
    plot_lines(plots_root / args.output_name, rows, args)
    print(
        f"Completed: {len(rows)} allocation-voltage rows, "
        f"{len({row['allocated_aies'] for row in rows})} allocation levels, "
        f"{len({row['voltage'] for row in rows})} voltages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
