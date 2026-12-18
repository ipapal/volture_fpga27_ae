"""Reconstruct the two cropped MAC0 heatmaps from the VCK190 summaries.

Adapted from mq1_revised_figures/plot_aie_ber_heatmap.py and
scripts/plot_aie_ber_first_bitflip_combined_heatmaps.py. Keep the manuscript
color scales and write the unclipped measurements to CSV.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
import seaborn as sns

from plot_aie_ber_and_bitflip_probability_low_voltages import read_aggregated_frame
from plot_aie_first_bitflip_3d_heatmaps import read_contexts, read_first_bitflips

MAC0 = "long_vector_03_i16_mac16_gemmstyle_long_2i1o"
VOLTAGES = ("VCCINT_0.62V", "VCCINT_0.63V", "VCCINT_0.64V")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir", type=Path)
    parser.add_argument("--plots-dir", type=Path, required=True)
    parser.add_argument("--figure", choices=["11a", "12a"], required=True)
    args = parser.parse_args()
    root = args.processed_dir / MAC0
    ber = args.figure == "11a"
    summary = "aie_summary.parquet" if ber else "iteration_aie_by_aie.parquet"
    contexts = read_contexts(root, f"^{MAC0}$", summary)
    for voltage in VOLTAGES:
        captures = [c for c in contexts if c["voltage"] == voltage]
        if len(captures) != 9:
            raise ValueError(f"{voltage} needs 9 MAC0 captures, found {len(captures)}")
    if ber:
        rows = read_aggregated_frame(root, set(VOLTAGES), False)
        metric = "ber"
        norm = LogNorm(1e-14, 1e-8, clip=True)
        cmap = "Reds"
        ticks = [1e-14, 1e-12, 1e-10, 1e-8]
    else:
        rows = pd.DataFrame(read_first_bitflips(contexts, list(VOLTAGES), 131072))
        metric = "first_bitflip_iteration"
        norm = Normalize(1, 5000)
        cmap = plt.get_cmap("icefire").with_extremes(bad="#f1f1f1")
        ticks = [1, 2000, 4000, 5000]
    csv_dir = args.plots_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(csv_dir / f"{metric}.csv", index=False)

    sns.set_theme(style="white")
    plt.rcParams.update({"font.family": "serif", "font.size": 6, "axes.linewidth": 0.3,
                         "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif"})
    width = 241 if ber else 245
    fig = plt.figure(figsize=(width / 72, 55 / 72))
    for index, voltage in enumerate(VOLTAGES):
        ax = fig.add_axes([(21 + 63.49 * index) / width, 24.5 / 55, 60.7 / width, 24.3 / 55])
        matrix = (rows.loc[rows.voltage == voltage]
                  .pivot(index="aie_row", columns="aie_column", values=metric)
                  .reindex(index=range(8), columns=range(50)))
        if ber and matrix.isna().any().any():
            raise ValueError(f"Missing BER measurements at {voltage}")
        values = matrix.clip(lower=1e-14) if ber else matrix
        mesh = ax.pcolormesh(values, cmap=cmap, norm=norm, linewidth=0)
        ax.set_title(voltage.split("_")[1], fontsize=5.8, fontweight="bold", pad=1.3)
        columns = [0, 10, 20, 30, 40, 49]
        ax.set_xticks(np.array(columns) + 0.5, columns, rotation=90)
        ax.set_yticks([0.5, 4.5, 7.5], [0, 4, 7], rotation=90, va="center")
        ax.tick_params(length=0, pad=1.5, labelsize=4.4, labelleft=index == 0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([215 / width, 24.5 / 55, 4 / width, 24.3 / 55])
    bar = fig.colorbar(mesh, cax=cax, ticks=ticks)
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(labelsize=4.7, length=1, width=0.25, pad=1.3)
    bar.set_label("BER" if ber else "1st bitflip\niteration", fontsize=5.8,
                  fontweight="bold", labelpad=0.5 if ber else 0)
    fig.text(134 / width, -0.012, "AIE column", fontsize=6, weight="bold", ha="center", va="bottom")
    fig.text(0, 0.53, "AIE row", fontsize=6, weight="bold", rotation=90, va="center")
    fig.savefig(args.plots_dir / f"figure{args.figure}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
