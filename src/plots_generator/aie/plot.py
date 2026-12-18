#!/usr/bin/env python3
"""Render the two paper figures from INT16 single-tile profile counts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import seaborn as sns

from collect import CATEGORIES, REPEATS, SLOTS, benchmarks, read_csv


def load_data(path, figure):
    repeats = (512,) if figure == "figure5" else REPEATS
    rows = read_csv(path)
    indexed = {(r["experiment_id"], int(r["repeat"])): r for r in rows}
    if len(indexed) != len(rows) or len(rows) != 22 * len(repeats):
        raise ValueError(f"Expected {22 * len(repeats)} unique INT16 profiles in {path}")
    data = []
    for row, label in benchmarks():
        counts, used = {}, {}
        for repeat in repeats:
            item = indexed[row["experiment_id"], repeat]
            if item["label"] != label:
                raise ValueError(f"Label mismatch for {label} at CR{repeat}")
            counts[repeat] = int(item["dynamic_commands"])
            used[repeat] = 100 * int(item["dynamic_non_nop_commands"]) / counts[repeat]
        detail = indexed[row["experiment_id"], 512]
        record = dict(label=label, counts=counts, used=used)
        if figure != "figure6":
            record["mix"] = {key: 100 * int(detail["op_" + key]) / int(detail["dynamic_non_nop_commands"])
                             for key in CATEGORIES}
        if figure != "figure5":
            record["slots"] = {key: 100 * int(detail["slot_" + key]) / int(detail["bundles"])
                               for key in SLOTS}
        data.append(record)
    return data


def operation_mix(data, out):
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    categories = [k for k in CATEGORIES if any(item["mix"][k] for item in data)]
    colors = sns.color_palette("Set3", n_colors=len(categories)).as_hex()
    positions = np.arange(len(data)) * 1.35
    fig, ax = plt.subplots(figsize=(7, 3))
    bottom = np.zeros(len(data))
    for category, color in zip(categories, colors):
        heights = [item["mix"][category] for item in data]
        label = "MUL/MAC" if category == "mul_mac" else category.upper().replace("_", " ")
        ax.bar(positions, heights, bottom=bottom, width=.90, label=label,
               color=color, edgecolor="black", linewidth=.45)
        bottom += heights
    ax.set_ylim(0, 100)
    ax.set_ylabel("Operation [%]", fontweight="bold")
    ax.set_xticks(positions, [item["label"] for item in data], rotation=35, ha="right")
    ax.set_xlim(positions[0] - .57, positions[-1] + .57)
    ax.margins(x=0)
    ax.grid(True, axis="y", linestyle="--", alpha=1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=5, frameon=False,
              columnspacing=.7, handlelength=1., handletextpad=.4)
    fig.subplots_adjust(bottom=.36, left=.065, right=.995, top=.78)
    fig.savefig(out, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def count_format(value, _position):
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def stacked(data, out):
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "serif"
    fig = plt.figure(figsize=(6.2, 4))
    grid = fig.add_gridspec(3, 1, height_ratios=[.75, .55, .8], hspace=.24, wspace=.025)
    count_ax = fig.add_subplot(grid[0, 0])
    util_ax = fig.add_subplot(grid[1, 0], sharex=count_ax)
    slot_ax = fig.add_subplot(grid[2, 0], sharex=count_ax)
    colors = sns.color_palette("twilight_shifted", n_colors=len(REPEATS))
    hatches = ("...", "///", "\\\\")
    width = .82 * .65 / len(REPEATS)
    handles = []
    for index, repeat in enumerate(REPEATS):
        centers = np.arange(len(data)) + (index - (len(REPEATS) - 1) / 2) * width
        heights = [item["counts"][repeat] for item in data]
        count_ax.bar(centers, heights, width=width, color=colors[index],
                     edgecolor="black", linewidth=.45, hatch=hatches[index])
        handles.append(Patch(facecolor=colors[index], edgecolor="black",
                             hatch=hatches[index], label=f"cr{repeat}"))
    count_ax.set_yscale("log")
    count_ax.yaxis.set_major_formatter(FuncFormatter(count_format))
    count_ax.set_ylabel("#Instr.", fontweight="bold")
    count_ax.legend(handles=handles, loc="lower right", ncol=len(REPEATS),
                    frameon=True, facecolor="white", framealpha=1., fontsize=8)

    # The original bootstrap samples the three compute-repeat settings.
    xs, ys = [], []
    for index, item in enumerate(data):
        for value in item["used"].values():
            xs.append(index)
            ys.append(value)
    sns.barplot(x=xs, y=ys, order=list(range(len(data))), ax=util_ax,
                color=sns.color_palette("inferno", n_colors=1)[0],
                edgecolor="black", linewidth=.6, width=.7, seed=0, errorbar=("ci", 95))
    util_ax.set_ylabel("VLIW\nUtil. [%]", fontweight="bold")
    util_ax.set_xlabel("")
    util_ax.yaxis.set_major_locator(MaxNLocator(nbins=3))

    matrix = np.array([[item["slots"][key] for item in data] for key in SLOTS])
    image = slot_ax.imshow(matrix, origin="upper", aspect="auto", interpolation="nearest",
                           extent=(-.5, len(data) - .5, len(SLOTS) - .5, -.5),
                           cmap="PuBuGn", vmin=0, vmax=100, rasterized=True)
    for boundary in np.arange(.5, len(data) - .5, 1):
        slot_ax.axvline(boundary, color="white", linewidth=.6)
    slot_ax.set_yticks(range(len(SLOTS)), list(SLOTS.values()))
    for (y, x), value in np.ndenumerate(matrix):
        label = f"{value:.0f}"
        if label == "0":
            continue
        red, green, blue, _ = image.cmap(image.norm(value))
        luminance = .2126 * red + .7152 * green + .0722 * blue
        slot_ax.text(x, y, label, ha="center", va="center",
                     color="white" if luminance < .5 else "black", fontsize=6)
    slot_ax.set_xticks(range(len(data)), [item["label"] for item in data])
    plt.setp(slot_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    panel_titles = (
        (count_ax, "(a) Dynamically executed instructions"),
        (util_ax, "(b) Aggregate VLIW utilization"),
        (slot_ax, "(c) Per-slot VLIW utilization [%]"),
    )
    for ax, title in panel_titles:
        ax.set_xlim(-.5, len(data) - .5)
        ax.tick_params(axis="both", pad=2, length=2)
        ax.set_title(title, loc="center", pad=4, fontsize=10, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(.6)
    for ax in (count_ax, util_ax):
        ax.tick_params(axis="x", labelbottom=False, bottom=False)
        ax.grid(axis="y", linestyle="--", linewidth=.4, alpha=.6)
        ax.set_axisbelow(True)
    slot_ax.tick_params(axis="x", which="major", bottom=True, top=False,
                        direction="out", length=3, width=.7, color="black")
    fig.subplots_adjust(left=.13, right=.92, bottom=.20, top=.92)
    fig.savefig(out, bbox_inches="tight", pad_inches=.025, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("figure5", "figure6"))
    parser.add_argument("counts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load_data(args.counts, args.figure)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figure != "figure6":
        path = args.out / "figure5.pdf"
        operation_mix(data, path)
        print(f"Wrote Figure 5 to {path}")
    if args.figure != "figure5":
        path = args.out / "figure6.pdf"
        stacked(data, path)
        print(f"Wrote Figure 6 to {path}")


if __name__ == "__main__":
    main()
