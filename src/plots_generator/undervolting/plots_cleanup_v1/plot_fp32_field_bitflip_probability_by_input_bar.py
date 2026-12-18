#!/usr/bin/env python3
"""Plot FP32 field-normalized bit-flip probability split by input data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from plot_datatype_ber_mre_correlation_by_input_distribution import (
    FAMILY_COLORS,
    INPUT_LABELS,
)
from plot_fp32_field_bitflip_probability_bar import (
    FIELD_LABELS,
    FIELD_ORDER,
    configure_matplotlib,
    read_experiment_field_rows,
)
from plot_fp32_reference_undervolted_distributions import (
    selected_experiments,
    voltage_sort_key,
)


INPUT_DISTRIBUTION_LABELS = {
    "inpcheckerboard_fp32_minmax_true": "checkerboard",
    "inpconstant_fp32_highexp_highmant": "const_high_e_m",
    "inpconstant_fp32_lowexp_highmant": "const_low_e_high_m",
    "inpconstant_fp32_lowexp_lowmant": "const_low_e_m",
    "inpnormal_fp32_large_max512": "normal_large",
    "inpnormal_fp32_low_max512": "normal_low",
    "inpskewed_fp32_large_max512": "skewed_large",
    "inpskewed_fp32_low_max512": "skewed_low",
    "inpuniform_fp32_large_max512": "uniform_large",
    "inpuniform_fp32_low_max512": "uniform_low",
}
INPUT_DISTRIBUTION_ORDER = list(INPUT_DISTRIBUTION_LABELS.values())
LEGEND_LABELS = [
    ("normal_large", "N (large)"),
    ("normal_low", "N (low)"),
    ("skewed_large", "S (large)"),
    ("skewed_low", "S (low)"),
    ("uniform_large", "U (large)"),
    ("uniform_low", "U (low)"),
]
INPUT_GROUP_HATCHES = [
    "//",
    "\\\\",
    "..",
    "xx",
    "**",
    "oo",
    # "//////",
    # "++++",
    # "----",
]


def input_group(experiment: dict[str, object], group_by: str) -> tuple[str, str]:
    distribution = str(experiment["distribution"])
    family, input_label = INPUT_LABELS.get(
        distribution,
        ("Other", distribution.removeprefix("inp")),
    )
    if group_by == "distribution":
        label = INPUT_DISTRIBUTION_LABELS.get(distribution, input_label.lower().replace(" ", "_"))
        return label, label
    return family, family


def collect_rows(experiments: list[dict[str, object]], group_by: str) -> pd.DataFrame:
    rows = []
    total = len(experiments)
    for index, experiment in enumerate(experiments, start=1):
        group, group_label = input_group(experiment, group_by)
        print(
            f"[{index}/{total}] {experiment['benchmark_id']} | "
            f"CR{experiment['compute_repeat']} | {experiment['voltage']} | "
            f"{experiment['distribution']} -> {group_label}",
            flush=True,
        )
        for row in read_experiment_field_rows(experiment):
            row["input_group"] = group
            row["input_group_label"] = group_label
            rows.append(row)
    if not rows:
        raise ValueError("no FP32 field bit-position rows found")
    return pd.DataFrame.from_records(rows)


def aggregate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["input_group", "input_group_label", "field"], as_index=False, observed=True)
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
    )
    grouped["field_label"] = grouped["field"].map(FIELD_LABELS)
    grouped["bitflip_probability"] = np.where(
        grouped["observed_bits"] > 0,
        grouped["bit_errors"] / grouped["observed_bits"],
        0.0,
    )
    field_order = {field: index for index, field in enumerate(FIELD_ORDER)}
    input_order = {
        value: index
        for index, value in enumerate([*FAMILY_COLORS, *INPUT_DISTRIBUTION_ORDER])
    }
    grouped["input_order"] = grouped["input_group"].map(input_order).fillna(999).astype(int)
    grouped["field_order"] = grouped["field"].map(field_order).astype(int)
    return grouped.sort_values(
        ["input_order", "field_order", "input_group"],
    )


def filter_input_groups(aggregate: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if not args.require_all_fields_bitflips:
        return aggregate

    required_fields = set(FIELD_ORDER)
    kept_groups = []
    for input_group, group in aggregate.groupby("input_group", sort=False):
        fields_with_bitflips = set(group.loc[group["bit_errors"] > 0, "field"])
        if required_fields.issubset(fields_with_bitflips):
            kept_groups.append(input_group)

    filtered = aggregate[aggregate["input_group"].isin(kept_groups)].copy()
    if filtered.empty:
        raise ValueError("no input distributions have bit flips in every FP32 field")
    dropped = sorted(set(aggregate["input_group"]) - set(kept_groups))
    if dropped:
        print(
            "Dropped input distribution(s) without bit flips in every field: "
            + ", ".join(dropped),
            flush=True,
        )
    return filtered


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def plot_grouped_bar(path: Path, aggregate: pd.DataFrame, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.patches import Patch

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"

    preferred_groups = [*FAMILY_COLORS, *INPUT_DISTRIBUTION_ORDER]
    groups = [group for group in preferred_groups if group in set(aggregate["input_group"])]
    remaining = sorted(set(aggregate["input_group"]) - set(groups))
    groups.extend(remaining)
    labels = [FIELD_LABELS[field] for field in FIELD_ORDER]
    group_palette = {
        group: FAMILY_COLORS.get(group, color)
        for group, color in zip(groups, sns.color_palette("mako", n_colors=len(groups)))
    }
    group_hatches = {
        group: hatch
        for group, hatch in zip(
            groups,
            INPUT_GROUP_HATCHES,
        )
    }

    # fig, ax = plt.subplots(figsize=(7.4, 3.9))
    fig, ax = plt.subplots(figsize=(3.3, 1.3))
    sns.barplot(
        data=aggregate,
        x="field_label",
        y="bitflip_probability",
        hue="input_group",
        order=labels,
        hue_order=groups,
        palette=group_palette,
        legend=False,
        saturation=1.0,
        edgecolor="black",
        linewidth=0.8,
        ax=ax,
    )

    for patch_index, patch in enumerate(ax.patches):
        group = groups[min(patch_index // len(labels), len(groups) - 1)]
        patch.set_hatch(group_hatches[group])
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)

    if args.log_y:
        positive = aggregate.loc[aggregate["bitflip_probability"] > 0, "bitflip_probability"]
        floor = max(float(positive.min()) / 3.0, 1e-18) if not positive.empty else 1e-18
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)

    ax.set_xlabel("FP32 Field", fontweight="bold")
    ax.set_ylabel("Bit-Flip\nProbability", fontweight="bold", labelpad=2)
    # ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.65)
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", which="major", bottom=True, top=False, length=3, direction="out")
    ax.tick_params(axis="y", width=0.45, length=2)
    # for spine in ax.spines.values():
    #     spine.set_linewidth(0.5)

    legend_labels = dict(LEGEND_LABELS)
    handles = [
        Patch(
            facecolor=group_palette[group],
            edgecolor="black",
            linewidth=0.8,
            hatch=group_hatches[group],
            label=legend_labels.get(group, group),
        )
        for group in groups
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        # bbox_to_anchor=(0.5, 1.32),
        bbox_to_anchor=(0.5, 1.51),
        # ncol=min(len(handles), 5),
        # ncol=2,
        ncol=3,
        frameon=False,
        columnspacing=0.6,
        handlelength=1.0,
        handleheight=0.8,
        handletextpad=0.35,
    )
    # fig.subplots_adjust(left=0.13, right=0.995, bottom=0.17, top=0.66)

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
        "--group-by",
        choices=("family", "distribution"),
        default="distribution",
        help="group by broad input family or individual input distribution",
    )
    parser.add_argument(
        "--linear-y",
        action="store_true",
        help="use a linear y-axis instead of the default log y-axis",
    )
    parser.add_argument(
        "--include-zero-field-groups",
        dest="require_all_fields_bitflips",
        action="store_false",
        help="include input distributions even if one or more FP32 fields have zero bit flips",
    )
    parser.set_defaults(require_all_fields_bitflips=True)
    parser.add_argument(
        "--output-name",
        default="fp32_field_bitflip_probability_by_input_bar.pdf",
    )
    parser.add_argument(
        "--csv-name",
        default="fp32_field_bitflip_probability_by_input_bar.csv",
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

    per_experiment = collect_rows(experiments, args.group_by)
    aggregate = aggregate_rows(per_experiment)
    plot_aggregate = filter_input_groups(aggregate, args)

    output_path = plots_dir / args.output_name
    csv_path = plots_dir / "csv" / args.csv_name
    detail_path = plots_dir / "csv" / args.csv_name.replace(".csv", "_per_experiment.csv")

    write_csv(csv_path, plot_aggregate)
    write_csv(detail_path, per_experiment)
    plot_grouped_bar(output_path, plot_aggregate, args)

    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
