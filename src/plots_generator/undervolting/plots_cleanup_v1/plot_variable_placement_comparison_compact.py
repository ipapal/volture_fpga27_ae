#!/usr/bin/env python3
"""Plot all variable-placement BER heatmaps in one IEEE-column-width row."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plot_variable_placement_comparison as base
from plot_aie_heatmaps_by_voltage_by_kernel import draw_heatmap


def prepare_spatial_rows(frame: pd.DataFrame, args) -> pd.DataFrame:
    selected = frame.copy()
    if args.heatmap_compute_repeat:
        selected = selected[selected["compute_repeat"] == args.heatmap_compute_repeat]
    if args.heatmap_voltage:
        selected = selected[selected["voltage"] == args.heatmap_voltage]
    if selected.empty:
        raise ValueError("no rows remain after the heatmap filters")

    grouped = (
        selected.groupby(
            [
                "benchmark",
                "legend_label",
                "variant",
                "variant_order",
                "voltage",
                "aie_row",
                "physical_aie_column",
            ],
            as_index=False,
        )
        .agg(bit_errors=("bit_errors", "sum"), observed_bits=("observed_bits", "sum"))
        .copy()
    )
    grouped["ber"] = grouped["bit_errors"] / grouped["observed_bits"].where(
        grouped["observed_bits"] > 0, pd.NA
    )
    grouped = grouped.fillna(0.0)
    grouped["x"] = grouped["physical_aie_column"]
    grouped["y"] = grouped["aie_row"]
    return grouped


def plot_ieee_single_row(
    output_dir: Path,
    frame: pd.DataFrame,
    args,
) -> list[Path]:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogFormatterMathtext

    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 6,
            "axes.linewidth": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    grouped = prepare_spatial_rows(frame, args)
    variants = sorted(
        grouped["variant"].unique(),
        key=lambda value: (
            base.VARIANT_ORDER.index(value)
            if value in base.VARIANT_ORDER
            else len(base.VARIANT_ORDER),
            value,
        ),
    )
    benchmarks = sorted(grouped["benchmark"].unique(), key=base.benchmark_legend_label)
    voltages = sorted(grouped["voltage"].unique(), key=base.voltage_sort_key)
    norm = LogNorm(vmin=args.ber_min, vmax=args.ber_max)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for benchmark in benchmarks:
        benchmark_rows = grouped[grouped["benchmark"] == benchmark]
        for voltage in voltages:
            plot_rows = benchmark_rows[benchmark_rows["voltage"] == voltage]
            present_variants = [
                variant
                for variant in variants
                if not plot_rows[plot_rows["variant"] == variant].empty
            ]
            if not present_variants:
                continue

            fig, axes = plt.subplots(
                1,
                len(present_variants),
                sharey=True,
                figsize=(args.figure_width, args.figure_height),
                gridspec_kw={"wspace": 0.075},
            )
            if len(present_variants) == 1:
                axes = [axes]

            active_rows = sorted(
                plot_rows.loc[plot_rows["observed_bits"] > 0, "aie_row"]
                .astype(int)
                .unique()
                .tolist()
            )
            mappable = None
            for index, (ax, variant) in enumerate(zip(axes, present_variants)):
                variant_rows = plot_rows[plot_rows["variant"] == variant]
                allocated = variant_rows[variant_rows["observed_bits"] > 0]
                active_columns = sorted(
                    allocated["physical_aie_column"].astype(int).unique().tolist()
                )
                if not active_columns:
                    raise ValueError(f"{variant} has no active AIE columns")

                panel_rows = base.complete_spatial_grid(
                    variant_rows,
                    active_columns,
                    active_rows,
                )
                draw_heatmap(
                    ax=ax,
                    rows=panel_rows,
                    all_x=active_columns,
                    all_y=active_rows,
                    norm=norm,
                    ber_floor=args.ber_min,
                    log_color=True,
                    annotate=False,
                    cmap=args.heatmap_cmap,
                    origin="upper",
                    colorbar=False,
                    metric="ber",
                )
                mappable = ax.collections[0]
                # Keep every tile as a vector rectangle. Rasterizing a small,
                # tightly packed QuadMesh can introduce diagonal PDF artifacts.
                mappable.set_rasterized(False)

                placement = (
                    base.VARIANT_ORDER.index(variant)
                    if variant in base.VARIANT_ORDER
                    else index
                )
                ax.set_title(f"P{placement}", fontsize=6.2, fontweight="bold", pad=1.5)
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_xticks([0.5, len(active_columns) - 0.5])
                endpoint_labels = ax.set_xticklabels(
                    [str(active_columns[0]), str(active_columns[-1])],
                    fontsize=4.8,
                )
                endpoint_labels[0].set_horizontalalignment("left")
                endpoint_labels[-1].set_horizontalalignment("right")
                ax.tick_params(axis="x", length=1.2, width=0.3, pad=1)
                if index != 0:
                    ax.tick_params(axis="y", left=False, labelleft=False)
                ax.set_facecolor("white")

            row_tick_indices = list(range(0, len(active_rows), 2))
            axes[0].set_yticks([row_index + 0.5 for row_index in row_tick_indices])
            axes[0].set_yticklabels(
                [str(active_rows[row_index]) for row_index in row_tick_indices],
                fontsize=4.8,
            )
            axes[0].tick_params(axis="y", length=1.2, width=0.3, pad=1)

            # draw_heatmap uses the conventional image origin. Invert the
            # shared axis once so AIE row 0 is at the bottom in every panel.
            axes[0].invert_yaxis()

            fig.subplots_adjust(
                left=0.095,
                right=0.995,
                bottom=0.205,
                top=0.705,
            )
            fig.supxlabel(
                "Physical AIE column",
                x=0.545,
                y=0.035,
                fontsize=6.2,
                fontweight="bold",
            )
            fig.supylabel(
                "AIE row",
                x=0.03,
                y=0.45,
                fontsize=6.2,
                fontweight="bold",
            )

            if mappable is not None:
                cax = fig.add_axes([0.325, 0.855, 0.5, 0.027])
                cbar = fig.colorbar(
                    mappable,
                    cax=cax,
                    orientation="horizontal",
                    ticks=[args.ber_min, 1e-10, 1e-6, args.ber_max],
                    format=LogFormatterMathtext(),
                )
                cbar.ax.xaxis.set_ticks_position("top")
                cbar.outline.set_linewidth(0.3)
                cbar.ax.tick_params(labelsize=4.8, length=1.5, width=0.3, pad=1)
                fig.text(
                    0.285,
                    0.869,
                    "BER",
                    ha="right",
                    va="center",
                    fontsize=6.2,
                    fontweight="bold",
                )

            output_path = output_dir / (
                f"{args.output_prefix}_ieee_single_row_"
                f"{base.safe_filename(benchmark)}_{base.safe_filename(voltage)}.pdf"
            )
            fig.savefig(output_path, format="pdf")
            plt.close(fig)
            written.append(output_path)
            print(f"Wrote: {output_path}")

    return written


def build_parser():
    parser = base.build_parser()
    parser.description = __doc__
    parser.add_argument(
        "--ber-min",
        type=float,
        default=1e-14,
        help="common lower BER color limit; zero-BER cells are clipped to this value",
    )
    parser.add_argument(
        "--ber-max",
        type=float,
        default=1e-4,
        help="common upper BER color limit",
    )
    parser.add_argument(
        "--figure-width",
        type=float,
        default=3.5,
        help="figure width in inches; 3.5 fits one IEEE double-column-template column",
    )
    parser.add_argument("--figure-height", type=float, default=1.18)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0 < args.ber_min < args.ber_max:
        raise ValueError("expected 0 < --ber-min < --ber-max")
    if args.figure_width <= 0 or args.figure_height <= 0:
        raise ValueError("figure dimensions must be positive")

    base.configure_matplotlib()
    frames = [
        base.read_variant_rows(variant, processed_dir, args)
        for variant, processed_dir in base.selected_variant_items(args)
    ]
    per_aie = pd.concat(frames, ignore_index=True)
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_dir = plots_dir / f"{args.output_prefix}_ieee_single_row"
    written = plot_ieee_single_row(output_dir, per_aie, args)
    print(f"Wrote {len(written)} IEEE single-row plot(s) under: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
