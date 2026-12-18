#!/usr/bin/env python3
"""Simulate FP32 error impact when flips are restricted to one FP32 field."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns


FIELD_BITS = {
    "sign": np.array([31], dtype=np.uint8),
    "exponent": np.arange(23, 31, dtype=np.uint8),
    "fraction": np.arange(0, 23, dtype=np.uint8),
}
FIELD_LABELS = {
    "sign": "Sign",
    "exponent": "Exponent",
    "fraction": "Fraction",
}
FIELD_ORDER = ["sign", "exponent", "fraction"]

DEFAULT_OUT = Path("src/datatype_exploration/plots/fp32_field_error_up_to_k4.pdf")
DEFAULT_CSV = Path("src/datatype_exploration/results/fp32_field_error_up_to_k4.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--sample-per-group", type=int, default=50_000)
    parser.add_argument("--max-flips", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--annotate-max",
        action="store_true",
        help="annotate maximum values on Sign and Fraction violins (default: disabled)",
    )
    parser.add_argument(
        "--distribution",
        choices=["normal", "uniform", "loguniform", "bituniform"],
        default="normal",
    )
    parser.add_argument("--magnitude", type=float, default=1.0)
    parser.add_argument(
        "--plot-kind",
        choices=["violin", "box"],
        default="violin",
    )
    parser.add_argument(
        "--metric",
        choices=["rel_err", "abs_err"],
        default="rel_err",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="plot metric directly instead of log10(metric)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    return parser.parse_args()


def configure_style() -> None:
    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    # plt.rcParams.update(
    #     {
    #         "figure.dpi": 150,
    #         "savefig.bbox": "tight",
    #         "axes.spines.top": False,
    #         "axes.spines.right": False,
    #     }
    # )


def finite_fp32(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    values = values[np.isfinite(values)]
    values = values[values != np.float32(0.0)]
    return values


def generate_values(args: argparse.Namespace, rng: np.random.Generator) -> np.ndarray:
    if args.distribution == "normal":
        values = rng.normal(0.0, args.magnitude, size=args.samples)
    elif args.distribution == "uniform":
        values = rng.uniform(-args.magnitude, args.magnitude, size=args.samples)
    elif args.distribution == "loguniform":
        signs = rng.choice(np.array([-1.0, 1.0]), size=args.samples)
        log_abs = rng.uniform(-args.magnitude, args.magnitude, size=args.samples)
        values = signs * np.power(10.0, log_abs)
    elif args.distribution == "bituniform":
        bits = rng.integers(1, np.iinfo(np.uint32).max, size=args.samples, dtype=np.uint32)
        values = bits.view(np.float32)
    else:
        raise ValueError(f"unsupported distribution: {args.distribution}")
    return finite_fp32(values)


def random_masks_for_field(
    rng: np.random.Generator,
    samples: int,
    field: str,
    flips: int,
) -> np.ndarray:
    bits = FIELD_BITS[field]
    selected = np.empty((samples, flips), dtype=np.uint8)
    for index in range(samples):
        selected[index] = rng.choice(bits, size=flips, replace=False)

    masks = np.zeros(samples, dtype=np.uint32)
    for column in range(flips):
        masks |= np.left_shift(np.uint32(1), selected[:, column].astype(np.uint32))
    return masks


def metric_values(
    original: np.ndarray,
    masks: np.ndarray,
    metric: str,
    linear: bool,
) -> np.ndarray:
    original_bits = original.view(np.uint32)
    with np.errstate(invalid="ignore"):
        corrupted = np.bitwise_xor(original_bits, masks).view(np.float32).astype(np.float64)
    original64 = original.astype(np.float64)
    corrupted = np.nan_to_num(
        corrupted,
        nan=np.finfo(np.float32).max,
        posinf=np.finfo(np.float32).max,
        neginf=-np.finfo(np.float32).max,
    )

    if metric == "rel_err":
        values = np.abs(corrupted - original64) / np.abs(original64)
    elif metric == "abs_err":
        values = np.abs(corrupted - original64)
    else:
        raise ValueError(f"unsupported metric: {metric}")

    values = values[np.isfinite(values)]
    if not linear:
        values = values[values > 0.0]
        values = np.log10(values)
    return values


def collect_rows(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(args.seed)
    print(
        f"Generating {args.samples:,} FP32 values: distribution={args.distribution}, "
        f"magnitude={args.magnitude}, seed={args.seed}...",
        flush=True,
    )
    original = generate_values(args, rng)
    if original.size == 0:
        raise ValueError("generated dataset has no finite nonzero FP32 values")
    print(f"Retained {original.size:,} finite nonzero FP32 values.", flush=True)

    rows = []
    summary_rows = []
    total_groups = sum(min(args.max_flips, len(FIELD_BITS[field])) for field in FIELD_ORDER)
    group_index = 0
    for field in FIELD_ORDER:
        field_max_flips = min(args.max_flips, len(FIELD_BITS[field]))
        for flips in range(1, field_max_flips + 1):
            group_index += 1
            prefix = f"[{group_index}/{total_groups}] {FIELD_LABELS[field]}, flips={flips}"
            print(f"{prefix}: generating {original.size:,} random bit-flip masks...", flush=True)
            masks = random_masks_for_field(rng, original.size, field, flips)
            print(f"{prefix}: computing {args.metric}...", flush=True)
            values = metric_values(original, masks, args.metric, args.linear)
            if values.size > args.sample_per_group:
                indices = rng.choice(values.size, size=args.sample_per_group, replace=False)
                values = values[indices]

            summary_rows.append(
                {
                    "field": field,
                    "field_label": FIELD_LABELS[field],
                    "flips": flips,
                    "samples": int(values.size),
                    "median": float(np.median(values)),
                    "p90": float(np.percentile(values, 90.0)),
                    "p99": float(np.percentile(values, 99.0)),
                }
            )
            rows.extend(
                {
                    "field": field,
                    "field_label": FIELD_LABELS[field],
                    "flips": str(flips),
                    "value": value,
                }
                for value in values
            )
            print(f"{prefix}: complete; retained {values.size:,} metric samples.", flush=True)

    print(f"Building data tables from {len(rows):,} samples...", flush=True)
    return pd.DataFrame.from_records(rows), pd.DataFrame.from_records(summary_rows)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    print(f"Writing {len(frame):,} rows to {path}...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Wrote: {path}", flush=True)


def plot(path: Path, frame: pd.DataFrame, args: argparse.Namespace) -> None:
    print(f"Rendering {args.plot_kind} plot from {len(frame):,} samples...", flush=True)
    order = [FIELD_LABELS[field] for field in FIELD_ORDER]
    hue_order = [str(flips) for flips in range(1, args.max_flips + 1)]
    # palette = dict(zip(hue_order, sns.color_palette("mako", n_colors=args.max_flips)))
    palette = dict(zip(hue_order, sns.color_palette("cool", n_colors=args.max_flips)))
    plot_width = 0.82

    # fig, ax = plt.subplots(figsize=(4, 2.4))
    # fig, ax = plt.subplots(figsize=(2.6, 2.4))
    fig, ax = plt.subplots(figsize=(2.9, 1.3))
    common = {
        "data": frame,
        "x": "field_label",
        "y": "value",
        "hue": "flips",
        "order": order,
        "hue_order": hue_order,
        "palette": palette,
        "ax": ax,
    }
    if args.plot_kind == "violin":
        sns.violinplot(
            **common,
            cut=0,
            inner="quartile",
            density_norm="width",
            width=plot_width,
            linewidth=0.8,
            saturation=1.0,
        )
    else:
        sns.boxplot(
            **common,
            showfliers=False,
            width=plot_width,
            linewidth=0.8,
            saturation=1.0,
        )

    mark_invalid_sign_flips(ax, args.max_flips, plot_width)
    if args.plot_kind == "violin" and args.annotate_max:
        annotate_short_violin_maxima(ax, frame, args.max_flips, plot_width)

    ylabel = "Relative Error" if args.metric == "rel_err" else "Absolute Error"
    if not args.linear:
        # ylabel = f"log10({ylabel})"
        ylabel = f"log10(Rel. Error)"
        # ylabel = f"Rel. Error \n (log)"
        # ylabel = f"Rel. Error \n (log)"
        
        
    ax.set_xlabel("FP32 Field w/ Bit Flips", fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--")
    legend_handles = [
        Patch(facecolor=palette[str(flips)], edgecolor="black", linewidth=0.4)
        for flips in range(1, args.max_flips + 1)
    ]
    legend = ax.legend(
        legend_handles,
        hue_order,
        # title="Flipped bits",
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=args.max_flips,
        handlelength=0.8,
        handleheight=0.8,
        handletextpad=0.35,
        columnspacing=0.65,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_width, _, _ = renderer.get_text_width_height_descent(
        "#BitFlips", legend.get_texts()[0].get_fontproperties(), ismath=False,
    )
    title_space = title_width + 6 * fig.dpi / 72
    legend.set_bbox_to_anchor((0.5 + title_space / (2 * ax.bbox.width), 1.02))
    fig.canvas.draw()
    legend_bounds = legend.get_window_extent(renderer)
    title_position = ax.transAxes.inverted().transform(
        (legend_bounds.x0, (legend_bounds.y0 + legend_bounds.y1) / 2)
    )
    ax.annotate(
        "#BitFlips",
        xy=title_position,
        xycoords="axes fraction",
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=legend.get_texts()[0].get_fontsize(),
        annotation_clip=False,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving PDF: {path}...", flush=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote: {path}", flush=True)


def annotate_short_violin_maxima(
    ax: plt.Axes,
    frame: pd.DataFrame,
    max_flips: int,
    plot_width: float,
) -> None:
    """Label each Sign/Fraction violin's maximum in the plotted scale."""
    hue_step = plot_width / max_flips
    for field in ("sign", "fraction"):
        field_x = FIELD_ORDER.index(field)
        field_rows = frame.loc[frame["field"] == field]
        for flips in range(1, max_flips + 1):
            values = field_rows.loc[field_rows["flips"].astype(str) == str(flips), "value"]
            if values.empty:
                continue
            maximum = float(values.max())
            violin_x = field_x + (flips - 1 - (max_flips - 1) / 2) * hue_step
            offset = 4 + (10 * ((flips - 1) % 2) if field == "fraction" else 0)
            ax.annotate(
                f"{maximum:.2f}",
                xy=(violin_x, maximum),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
                arrowprops={"arrowstyle": "-", "color": "0.4", "linewidth": 0.5},
            )


def mark_invalid_sign_flips(
    ax: plt.Axes,
    max_flips: int,
    plot_width: float,
) -> None:
    invalid_flips = [
        flips
        for flips in range(2, max_flips + 1)
        if flips > len(FIELD_BITS["sign"])
    ]
    if not invalid_flips:
        return

    y_min, y_max = ax.get_ylim()
    y_value = y_min + 0.06 * (y_max - y_min)
    hue_step = plot_width / max_flips
    sign_x = 0.0
    invalid_x = [
        sign_x + (flips - 1 - (max_flips - 1) / 2.0) * hue_step
        for flips in invalid_flips
    ]
    ax.scatter(
        invalid_x,
        [y_value] * len(invalid_x),
        marker="x",
        s=42,
        linewidths=1.4,
        color="#C62828",
        zorder=5,
        label="_nolegend_",
    )


def main() -> int:
    args = parse_args()
    if args.samples <= 0 or args.sample_per_group <= 0:
        raise ValueError("sample counts must be positive")
    if args.max_flips <= 0:
        raise ValueError("--max-flips must be positive")
    if args.magnitude <= 0:
        raise ValueError("--magnitude must be positive")

    configure_style()
    frame, summary = collect_rows(args)
    write_csv(args.csv, frame)
    write_csv(args.csv.with_name(args.csv.stem + "_summary.csv"), summary)
    plot(args.out, frame, args)

    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
