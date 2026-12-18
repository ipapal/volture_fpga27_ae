#!/usr/bin/env python3
"""Plot only int16 and FP32 BER-versus-MRE Pearson scatter panels."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_datatype_ber_mre_correlation_by_input_distribution import (
    FAMILY_COLORS,
    add_metrics,
    configure_matplotlib,
    read_metrics,
)


def plot_scatter(path: Path, frame, max_points_per_family: int) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    families = list(FAMILY_COLORS)
    # colors = sns.color_palette("mako", n_colors=len(families) + 2)[1:-1]
    colors = sns.color_palette("gnuplot2", n_colors=len(families) + 2)[1:-1]
    family_colors = dict(zip(families, colors))
    family_markers = dict(zip(families, ("o", "s", "^", "D", "X")))
    datatypes = [value for value in ("int16", "fp32") if value in set(frame["datatype"])]
    fig, axes = plt.subplots(
        1,
        len(datatypes),
        figsize=(6.2, 2.6),
        squeeze=False,
    )
    legend_handles = {}

    for column, datatype in enumerate(datatypes):
        ax = axes[0, column]
        datatype_frame = frame[frame["datatype"] == datatype]
        for family in families:
            rows = datatype_frame[datatype_frame["input_family"] == family]
            if rows.empty:
                continue
            if len(rows) > max_points_per_family:
                rows = rows.sample(max_points_per_family, random_state=17)
            points = ax.scatter(
                rows["ber"],
                rows["mre"],
                # s=8,
                s=12,
                linewidths=0.2,
                # rasterized=True,
                color=family_colors[family],
                marker=family_markers[family],
                label=family,
            )
            legend_handles.setdefault(family, points)

        pearson = np.log10(datatype_frame["ber"]).corr(
            np.log10(datatype_frame["mre"]), method="pearson"
        )
        ax.set_title(
            rf"{datatype.upper()} Datatype  ($\rho$={pearson:.2f})",
            fontweight="bold",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("BER", fontweight="bold")
        ax.grid(True, which="both", linestyle="--", linewidth=0.45)
        if column == 0:
            ax.set_ylabel("MRE", fontweight="bold")

    labels = [family for family in families if family in legend_handles]
    fig.legend(
        [legend_handles[label] for label in labels],
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncols=len(labels),
        frameon=False,
        markerscale=3.2,
        handletextpad=0.35,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.18, top=0.74, wspace=0.23)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int16-processed", required=True)
    parser.add_argument("--fp32-processed", required=True)
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--max-points-per-family", type=int, default=12000)
    parser.add_argument(
        "--output-name",
        default="ber_mre_pearson_scatter_by_datatype.pdf",
    )
    parser.add_argument(
        "--csv-name",
        default="ber_mre_pearson_scatter_by_datatype.csv",
    )
    return parser


def main() -> int:
    import pandas as pd

    args = build_parser().parse_args()
    if args.max_points_per_family <= 0:
        raise ValueError("--max-points-per-family must be positive")
    configure_matplotlib()
    frame = add_metrics(
        pd.concat(
            [
                read_metrics(Path(args.int16_processed).expanduser().resolve(), "int16"),
                read_metrics(Path(args.fp32_processed).expanduser().resolve(), "fp32"),
            ],
            ignore_index=True,
        )
    )
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_path = plots_dir / args.output_name
    csv_path = plots_dir / "csv" / args.csv_name
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    plot_scatter(output_path, frame, args.max_points_per_family)
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(
        f"Completed: {len(frame)} affected AIE samples, "
        f"{frame['input_distribution'].nunique()} input distributions"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
