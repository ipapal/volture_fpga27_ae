#!/usr/bin/env python3
"""Plot FP32 field-normalized bit-flip probability."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from plot_fp32_reference_undervolted_distributions import (
    selected_experiments,
    voltage_sort_key,
)


FIELD_ORDER = ["sign", "exponent", "fraction"]
FIELD_LABELS = {
    "sign": "Sign\n(1 bit)",
    "exponent": "Exponent\n(8 bits)",
    "fraction": "Fraction\n(23 bits)",
}
FIELD_HATCHES = {
    "sign": "...",
    "exponent": "////",
    "fraction": "\\\\\\\\",
}


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"),
    )


def bit_field(bit_position: int) -> str:
    if bit_position == 31:
        return "sign"
    if 23 <= bit_position <= 30:
        return "exponent"
    if 0 <= bit_position <= 22:
        return "fraction"
    raise ValueError(f"invalid FP32 bit position: {bit_position}")


def read_experiment_field_rows(experiment: dict[str, object]) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    summary_path = Path(experiment["output_dir"]) / "bit_position_summary.parquet"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing {summary_path}")

    table = pq.read_table(
        summary_path,
        columns=["bit_position", "bit_errors", "observed_bits"],
    ).to_pandas()
    table["field"] = table["bit_position"].map(bit_field)

    grouped = (
        table.groupby("field", as_index=False, observed=True)
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
    )

    rows = []
    for row in grouped.itertuples(index=False):
        observed_bits = int(row.observed_bits)
        bit_errors = int(row.bit_errors)
        rows.append(
            {
                "benchmark": experiment["benchmark"],
                "benchmark_id": experiment["benchmark_id"],
                "compute_repeat": experiment["compute_repeat"],
                "input_distribution": experiment["distribution"],
                "voltage": experiment["voltage"],
                "field": row.field,
                "field_label": FIELD_LABELS[row.field],
                "bit_errors": bit_errors,
                "observed_bits": observed_bits,
                "bitflip_probability": (
                    bit_errors / observed_bits if observed_bits > 0 else 0.0
                ),
            }
        )
    return rows


def collect_rows(experiments: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    total = len(experiments)
    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{total}] {experiment['benchmark_id']} | "
            f"CR{experiment['compute_repeat']} | {experiment['voltage']} | "
            f"{experiment['distribution']}",
            flush=True,
        )
        rows.extend(read_experiment_field_rows(experiment))
    if not rows:
        raise ValueError("no FP32 field bit-position rows found")
    return pd.DataFrame.from_records(rows)


def aggregate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["field", "field_label"], as_index=False, observed=True)
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
    )
    grouped["bitflip_probability"] = np.where(
        grouped["observed_bits"] > 0,
        grouped["bit_errors"] / grouped["observed_bits"],
        0.0,
    )
    order = {field: index for index, field in enumerate(FIELD_ORDER)}
    return grouped.sort_values("field", key=lambda values: values.map(order))


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def plot_bar(path: Path, aggregate: pd.DataFrame, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    labels = [FIELD_LABELS[field] for field in FIELD_ORDER]
    palette = dict(zip(labels, sns.color_palette("mako", n_colors=len(labels))))

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    sns.barplot(
        data=aggregate,
        x="field_label",
        y="bitflip_probability",
        hue="field_label",
        order=labels,
        hue_order=labels,
        palette=palette,
        legend=False,
        saturation=1.0,
        edgecolor="black",
        linewidth=0.8,
        ax=ax,
    )
    for patch, field in zip(ax.patches, FIELD_ORDER):
        patch.set_hatch(FIELD_HATCHES[field])
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)

    if args.log_y:
        positive = aggregate.loc[aggregate["bitflip_probability"] > 0, "bitflip_probability"]
        floor = max(float(positive.min()) / 3.0, 1e-18) if not positive.empty else 1e-18
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)

    ax.set_xlabel("FP32 Field", fontweight="bold")
    ax.set_ylabel("Bit-Flip\nProbability", fontweight="bold", labelpad=2)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.65)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_root")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument(
        "--compute-repeat",
        type=int,
        action="append",
        help="include this compute repeat; repeat the option to select several",
    )
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument(
        "--linear-y",
        action="store_true",
        help="use a linear y-axis instead of the default log y-axis",
    )
    parser.add_argument(
        "--output-name",
        default="fp32_field_bitflip_probability_bar.pdf",
    )
    parser.add_argument(
        "--csv-name",
        default="fp32_field_bitflip_probability_bar.csv",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.voltage_count <= 0:
        raise ValueError("voltage count must be positive")
    args.log_y = not args.linear_y

    configure_matplotlib()
    processed_root = Path(args.processed_root).expanduser().resolve()
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    experiments, available_voltages = selected_experiments(processed_root, args, summaries_only=True)
    selected_voltages = sorted(
        {str(experiment["voltage"]) for experiment in experiments},
        key=voltage_sort_key,
    )
    print(
        f"Selected {len(experiments)} experiments across "
        f"{len(selected_voltages)} voltage(s): {', '.join(selected_voltages)}"
    )
    if len(available_voltages) != len(selected_voltages):
        print(f"Available voltages considered: {', '.join(available_voltages)}")

    per_experiment = collect_rows(experiments)
    aggregate = aggregate_rows(per_experiment)

    output_path = plots_dir / args.output_name
    csv_path = plots_dir / "csv" / args.csv_name
    detail_path = plots_dir / "csv" / args.csv_name.replace(".csv", "_per_experiment.csv")

    write_csv(csv_path, aggregate)
    write_csv(detail_path, per_experiment)
    plot_bar(output_path, aggregate, args)

    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
