#!/usr/bin/env python3
"""Plot the MAC board comparison with Seaborn's native violin/inner-box style."""

import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_seaborn_comparison_matplotlib"))

from plot_mac_bitflip_probability import (
    BOARD_LABELS, load_board,
)

FIGSIZE = (0.9, 1.5)
ARCHITECTURE_LABELS = {"VCK190": "AIE", "VEK280": "AIE-ML"}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vck190-processed", type=Path, required=True)
    parser.add_argument("--vek280-processed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    frames, sources = [], []
    for board, root in zip(BOARD_LABELS, [args.vck190_processed, args.vek280_processed]):
        print(f"Reading {board} measurements...", flush=True)
        frame, source = load_board(root, board)
        frames.append(frame)
        sources.append(source)
    df = pd.concat(frames, ignore_index=True)

    # Keep the established figure styling; use Seaborn for the violin/inner box.
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"font.family": "serif", 
                        #  "axes.linewidth": 0.5, "axes.edgecolor": "black"}
                        })
    
    # palette = dict(zip(BOARD_LABELS, sns.color_palette("bwr", n_colors=2)))
    palette = dict(zip(BOARD_LABELS, sns.color_palette("rainbow", n_colors=2)))
    
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.violinplot(
        data=df,
        x="board",
        y="probability",
        hue="board",
        order=BOARD_LABELS,
        hue_order=BOARD_LABELS,
        palette=palette,
        legend=False,
        inner="box",
        linewidth=1.25,
        cut=0,  # Keep density tails within the observed probability range.
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("P(≥1 bit flip)", fontsize=8, fontweight="bold")
    ax.set_ylim(-0.025, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    positions = ax.get_xticks()
    ax.set_xticks(positions, [ARCHITECTURE_LABELS[source["board"]] for source in sources],
                #   fontsize=8, fontweight="bold")
                  fontsize=8)
    ax.tick_params(axis="y", labelsize=7, length=2, pad=2)
    ax.tick_params(axis="x", length=0, pad=3)
    # ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    ax.grid(axis="y", linestyle="--", linewidth=1.0, alpha=1)
    
    # for position, source in zip(positions, sources):
    #     ax.text(position, 1.07, f"{source['decoded_blocks']} blocks", fontsize=6.5, ha="center", va="center")
    
    # ax.set_title("MAC | CR512 | 5,000 iterations", fontsize=8, fontweight="bold", pad=4)
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.34, top=0.85)
    # fig.text(0.5, 0.02, "Inputs: " + "; ".join(labels), ha="center", fontsize=6.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    df.to_csv(args.output.with_suffix(".csv"), index=False)
    args.output.with_suffix(".json").write_text(json.dumps({
        "metric": "error_records / observed_records per decoded block",
        "boards": sources, "style": "Serif, white background, black borders and dashed grid; Seaborn native violin with inner box",
        "cut": 0,
        "comparison_limitations": "Input ranges, block sizes, batching and MAC implementations differ between boards.",
    }, indent=2) + "\n")
    print(f"Wrote: {args.output}", flush=True)


if __name__ == "__main__":
    main()
